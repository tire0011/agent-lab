#!/usr/bin/env python3
"""Measure the NICE knob of scripts/nexus-llama-model.sh on the VM (#986).

Deferred review follow-up of #984, measuring the #976 knob for #699: for
each NICE value (default: 0, then -5) apply ``nexus-llama-model tune
NICE=<value>`` and run ``scripts/bench_local_speed.py`` three times, each
time with a pytest file running concurrently (the VM's 2 vCPUs are shared
with the test run). Then apply the 10 % rule from #699 (generation speed up
by more than 10 % and nothing else worse - see modules/nice_knob_bench.py),
leave the winning NICE value applied and write the numbers as JSON plus a
Markdown report ready to post on issue #699:

    sudo python3 scripts/measure_nice_knob.py \
        --url http://127.0.0.1:8080 --out /var/tmp/nice-bench-$(date +%s)

    python3 scripts/measure_nice_knob.py --url http://127.0.0.1:8080 \
        --nice-values 0 -5 --runs 3 --pytest-file tests/test_benchmark.py \
        --out /tmp/nice-bench --tune-cmd "sudo nexus-llama-model" \
        --bench-cmd "python3 scripts/bench_local_speed.py --url {url}" \
        --load-cmd "python3 -m pytest {pytest_file} -q"

Run it while Nexus is otherwise idle: every tune restarts llama-server.
Only the Python standard library is used.

NICE is only ever switched through Nexus' own tune operation
(``sudo nexus-llama-model tune NICE=...``, #987: it snapshots and rolls back
outside the checkout) - never by writing the systemd drop-in directly. After
every switch the harness confirms that ``systemctl is-active llama-server``
is ``active`` and that the health endpoint answers (``--check-cmd``, #999)
before it measures anything; a failed check stops the measurement and restores
NICE=0.

Failure handling (review of the first attempt):

- The concurrent pytest load is always terminated and reaped, whatever
  happens to the bench next to it (exception, timeout, unparsable output,
  Ctrl-C/SIGTERM) and also when waiting for the load itself times out.
- The load must actually run and pass: the pytest file has to exist before
  anything is tuned, and a nonzero load exit code (failed tests, no tests
  collected, missing file) is an operational failure - such a run never
  enters the 10 % decision.
- Any failure after the first tune (a refused tune, bench, load, parse,
  output write or the final winner tune) rolls llama-server back to the
  known safe baseline NICE=0 before the error is reported. The load cleanup
  runs before the rollback, so it also happens when the rollback fails.
  A load cleanup failure aborts the measurement. When the bench or load
  also failed, the cleanup failure is reported separately. Cleanup signals
  the whole process group even when the load's main process already exited.
- The output directory must be absent or empty, so a second run cannot mix
  its files with an earlier (possibly crashed) one; ``summary.json`` is
  written last and atomically, it is the "measurement completed" marker.
- After every tune switch (each NICE value, the final winner tune and rollback),
  ``--check-cmd`` verifies that llama-server is active and its health
  endpoint answers before any bench runs (#999). A nonzero check exit or
  a raised check exception is an operational failure like any other
  post-tune failure: the concurrent load is cleaned up and NICE=0 is
  restored.

Exit codes: 0 when the measurement completed (whatever the verdict; the
verdict is in summary.json and report.md), 1 on an operational failure after
which NICE=0 was restored (or nothing was tuned yet), 2 when the rollback to
NICE=0 itself failed (check llama-server by hand), 130 when interrupted
(rolled back like a failure).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from modules.nice_knob_bench import (  # noqa: E402
    RUNS_PER_SETTING,
    RunSample,
    SettingSummary,
    render_markdown_report,
    ten_percent_rule,
)

DEFAULT_NICE_VALUES = (0, -5)
DEFAULT_PYTEST_FILE = "tests/test_benchmark.py"
# The known safe value every failure rolls back to: no renice at all.
SAFE_NICE = 0
# #999: after every switch, llama-server must be active and its health
# endpoint must answer before measuring; a nonzero exit aborts the run.
DEFAULT_CHECK_CMD = (
    "bash -c 'set -e; "
    'test "$(systemctl is-active llama-server)" = active; '
    "curl --fail --silent --show-error {url}/health >/dev/null'"
)

LOAD_TIMEOUT_SECONDS = 3600
LOAD_STOP_GRACE_SECONDS = 10

# A callable that applies one NICE value and returns (returncode, output).
TuneFn = Callable[[int], tuple[int, str]]
# A callable that runs one bench and returns (returncode, stdout).
BenchFn = Callable[[str], tuple[int, str]]
# The concurrent load: start returns a handle, wait returns its returncode
# (and may raise, e.g. on a timeout), stop terminates and reaps it. stop must
# be safe to call on a handle that already exited.
LoadStartFn = Callable[[], Any]
LoadWaitFn = Callable[[Any], int]
LoadStopFn = Callable[[Any], None]
# A callable that verifies llama-server health after a switch and returns
# (returncode, output); #999 requires this after every tune, before measuring.
CheckFn = Callable[[str], tuple[int, str]]


class MeasurementError(RuntimeError):
    """An operational failure; ``rollback_error`` is set when restoring
    NICE=0 failed as well (the VM state is then unknown)."""

    def __init__(self, message: str, *, rollback_error: str | None = None,
                 rolled_back: bool = False):
        super().__init__(message)
        self.rollback_error = rollback_error
        self.rolled_back = rolled_back


def _prepare_out_dir(out_dir: Path) -> None:
    if out_dir.exists():
        if not out_dir.is_dir():
            raise MeasurementError(f"--out {out_dir} exists and is not a directory")
        if any(out_dir.iterdir()):
            raise MeasurementError(
                f"--out {out_dir} is not empty (an earlier run?); use a fresh directory")
    out_dir.mkdir(parents=True, exist_ok=True)


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _run_one(label: str, *, bench: BenchFn, load_start: LoadStartFn,
             load_wait: LoadWaitFn, load_stop: LoadStopFn
             ) -> tuple[dict[str, Any], int]:
    """Run and validate one sample, always cleaning up the started load."""
    handle = load_start()
    run_error = None
    try:
        rc, bench_out = bench(label)
        load_rc = load_wait(handle)
        if load_rc != 0:
            raise MeasurementError(
                f"concurrent pytest load for '{label}' failed (exit {load_rc}); "
                "the run is not valid under load and is not used")
        if not bench_out.strip():
            raise MeasurementError(f"bench '{label}' produced no output (exit {rc})")
        try:
            doc = json.loads(bench_out)
        except json.JSONDecodeError as exc:
            raise MeasurementError(f"bench '{label}' output is not JSON (exit {rc}): {exc}") from exc
        if not isinstance(doc, dict):
            raise MeasurementError(f"bench '{label}' output is not a JSON object (exit {rc})")
        # bench_local_speed.py exits 1 when prompts failed; that is a measured
        # result (counted as a regression by the 10 % rule). Any other nonzero
        # exit is an operational failure, even if partial results were printed.
        failed = ((doc.get("summary") or {}).get("all") or {}).get("failed") or 0
        if rc != 0 and not (rc == 1 and failed):
            raise MeasurementError(f"bench '{label}' failed (exit {rc})")
        return doc, load_rc
    except BaseException as exc:
        run_error = exc
        raise
    finally:
        try:
            load_stop(handle)
        except Exception as exc:
            if run_error is None:
                raise
            print(f"warning: stopping the concurrent load for '{label}' failed: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr)
        except BaseException:
            # An interruption takes precedence, but the CLI must still report
            # any earlier error because it only prints the interruption status.
            if run_error is not None:
                print(f"run '{label}' failed before cleanup was interrupted: "
                      f"{type(run_error).__name__}: {run_error}", file=sys.stderr)
            raise


def _rollback(tune: TuneFn, check: CheckFn | None) -> str | None:
    """Restore SAFE_NICE; returns an error description or None on success."""
    try:
        rc, output = tune(SAFE_NICE)
    except BaseException as exc:  # noqa: BLE001 - report, never mask the original error
        return f"rollback tune NICE={SAFE_NICE} raised {type(exc).__name__}: {exc}"
    if rc != 0:
        return f"rollback tune NICE={SAFE_NICE} failed (exit {rc}): {output.strip()[:500]}"
    try:
        _verify_healthy(check, SAFE_NICE)
    except BaseException as exc:
        return f"rollback health verification failed: {type(exc).__name__}: {exc}"
    return None


def _verify_healthy(check: CheckFn | None, nice: int) -> None:
    """#999: after every switch, confirm the service is active and the
    health endpoint answers before measuring; a failure is an operational
    failure and the caller's rollback restores NICE=0."""
    if check is None:
        return
    rc, output = check(f"after tune NICE={nice}")
    if rc != 0:
        raise MeasurementError(
            f"llama-server health check failed after tune NICE={nice} (exit {rc}): "
            f"{output.strip()[:500]}")


def run_measurement(*, url: str, nice_values: list[int], runs: int, out_dir: Path,
                    pytest_file: str, tune: TuneFn, bench: BenchFn,
                    load_start: LoadStartFn, load_wait: LoadWaitFn,
                    load_stop: LoadStopFn, load_cwd: Path | None = None,
                    check: CheckFn | None = None) -> dict[str, Any]:
    """Run the whole measurement; returns the summary document.

    The callables are injected so tests can drive this without a VM; the
    CLI builds them from subprocesses. ``check`` (when given) runs after
    every successful tune - each NICE value, the final winner tune and rollback -
    and must confirm llama-server is active and healthy before measuring
    (#999). Raises MeasurementError on an operational failure; any
    exception (including KeyboardInterrupt) after the first tune attempt
    first rolls back to NICE=0.
    """
    if len(nice_values) < 2:
        raise MeasurementError("need at least two NICE values (baseline and candidate)")
    if runs < 1:
        raise MeasurementError("runs must be at least 1")
    pytest_path = Path(pytest_file)
    if not pytest_path.is_absolute():
        pytest_path = (load_cwd or Path.cwd()) / pytest_path
    if not pytest_path.is_file():
        raise MeasurementError(f"pytest file {pytest_path} does not exist; nothing was tuned")
    _prepare_out_dir(out_dir)

    tuned = False  # set before the first tune: a failed tune may be half-applied
    try:
        summaries: list[SettingSummary] = []
        last_applied: int | None = None
        for value in nice_values:
            tuned = True
            rc, output = tune(value)
            if rc != 0:
                raise MeasurementError(
                    f"tune NICE={value} failed (exit {rc}): {output.strip()[:500]}")
            _verify_healthy(check, value)
            last_applied = value
            samples: list[RunSample] = []
            for i in range(1, runs + 1):
                label = f"nice={value} run={i}"
                doc, load_rc = _run_one(
                    label, bench=bench, load_start=load_start,
                    load_wait=load_wait, load_stop=load_stop)
                doc["label"] = label
                doc["concurrent_pytest"] = {"file": pytest_file, "returncode": load_rc,
                                            "load_stop_error": None}
                _write_atomic(out_dir / f"nice-{value}-run-{i}.json",
                              json.dumps(doc, indent=2) + "\n")
                samples.append(RunSample.from_bench_json(doc, pytest_returncode=load_rc))
            summaries.append(SettingSummary.from_samples(value, samples))
        verdict = ten_percent_rule(summaries[0], summaries[1])
        # Apply the winner: leave the decided NICE value configured.
        if last_applied != verdict.winner_nice:
            rc, output = tune(verdict.winner_nice)
            if rc != 0:
                raise MeasurementError(
                    f"tune NICE={verdict.winner_nice} failed (exit {rc}): {output.strip()[:500]}")
            _verify_healthy(check, verdict.winner_nice)
        summary = {
            "url": url,
            "pytest_file": pytest_file,
            "runs_per_setting": runs,
            "applied_nice": verdict.winner_nice,
            "settings": [
                {
                    "nice": s.nice,
                    "output_tokens_per_second": {"mean": s.output_mean, "values": s.output_values},
                    "prompt_tokens_per_second_mean": s.prompt_mean,
                    "wall_seconds_mean": s.wall_mean,
                    "failed_total": s.failed_total,
                    "mem_available_after_min_mib": s.mem_available_min,
                    "llama_server_rss_after_max_mib": s.rss_max,
                    "pytest_returncodes": s.pytest_returncodes,
                }
                for s in summaries
            ],
            "verdict": {
                "gen_improvement": verdict.gen_improvement,
                "threshold": verdict.threshold,
                "keep": verdict.keep,
                "winner_nice": verdict.winner_nice,
                "regressions": verdict.regressions,
                "unknown": verdict.unknown,
            },
        }
        report = render_markdown_report(verdict, url=url, runs_per_setting=runs,
                                        pytest_file=pytest_file)
        try:
            _write_atomic(out_dir / "report.md", report)
            # summary.json last: its presence marks a completed measurement.
            _write_atomic(out_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
        except BaseException:
            # A report without a summary would look like a result; drop it.
            try:
                (out_dir / "report.md").unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return summary
    except BaseException as exc:
        if not tuned:
            raise
        rollback_error = _rollback(tune, check)
        if isinstance(exc, MeasurementError):
            exc.rollback_error = rollback_error
            exc.rolled_back = rollback_error is None
            raise
        if isinstance(exc, Exception):
            raise MeasurementError(f"{type(exc).__name__}: {exc}",
                                   rollback_error=rollback_error,
                                   rolled_back=rollback_error is None) from exc
        # KeyboardInterrupt / SystemExit: keep the type, attach the outcome.
        exc.rollback_error = rollback_error  # type: ignore[attr-defined]
        raise


def _subprocess_tune(tune_cmd: str) -> TuneFn:
    def tune(value: int) -> tuple[int, str]:
        proc = subprocess.run(shlex.split(tune_cmd) + ["tune", f"NICE={value}"],
                              capture_output=True, text=True, timeout=600)
        return proc.returncode, (proc.stdout + proc.stderr)
    return tune


def _subprocess_bench(bench_cmd: str, url: str) -> BenchFn:
    def bench(label: str) -> tuple[int, str]:
        cmd = shlex.split(bench_cmd.replace("{url}", url)) + ["--label", label]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        return proc.returncode, proc.stdout
    return bench


def _subprocess_check(check_cmd: str, url: str) -> CheckFn:
    def check(label: str) -> tuple[int, str]:
        cmd = shlex.split(check_cmd.replace("{url}", url))
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return proc.returncode, (proc.stdout + proc.stderr)
    return check


def _signal_group(proc: subprocess.Popen, sig: int) -> bool:
    """Signal the dedicated group, returning False if it has disappeared."""
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        return False
    return True


def _group_has_live_members(pgid: int) -> bool:
    """Linux killpg(0) also finds groups containing only unreaped zombies."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            stat = (entry / "stat").read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            continue  # process exited during the scan
        # The command name can contain spaces and parentheses.
        state, _, group = stat.rsplit(b")", 1)[1].split()[:3]
        if int(group) == pgid and state not in (b"Z", b"X"):
            return True
    return False


def _wait_for_group(proc: subprocess.Popen, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        leader_exited = proc.poll() is not None
        if not _signal_group(proc, 0) or (
            leader_exited and not _group_has_live_members(proc.pid)
        ):
            proc.poll()
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.05, remaining))


def _kill_group(proc: subprocess.Popen) -> None:
    _signal_group(proc, signal.SIGKILL)
    if not _wait_for_group(proc, 5):
        raise MeasurementError(f"live processes remain in load group {proc.pid} after SIGKILL")


def stop_process(proc: subprocess.Popen, *, grace: float = LOAD_STOP_GRACE_SECONDS) -> None:
    """Stop the dedicated load group and reap its leader, with bounded waits."""
    try:
        _signal_group(proc, signal.SIGTERM)
        if not _wait_for_group(proc, grace):
            _kill_group(proc)
    except KeyboardInterrupt:
        # A first interruption during cleanup skips the remaining grace period.
        # Finish terminating the load before rolling back and reporting it.
        try:
            _kill_group(proc)
        except Exception as exc:
            print(f"warning: stopping interrupted load group {proc.pid} failed: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise


def _subprocess_load(load_cmd: str, pytest_file: str, cwd: Path,
                     timeout: float = LOAD_TIMEOUT_SECONDS
                     ) -> tuple[LoadStartFn, LoadWaitFn, LoadStopFn]:
    def load_start() -> subprocess.Popen:
        cmd = shlex.split(load_cmd.replace("{pytest_file}", pytest_file))
        # Own session/process group so stop_process can take its children too.
        return subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)

    def load_wait(handle: subprocess.Popen) -> int:
        # A TimeoutExpired propagates; run_measurement's finally stops the load.
        return handle.wait(timeout=timeout)

    return load_start, load_wait, stop_process


def _raise_keyboard_interrupt(signum, frame):  # pragma: no cover - signal glue
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL")
    parser.add_argument("--nice-values", type=int, nargs="+", default=list(DEFAULT_NICE_VALUES),
                        help="baseline first, candidate second (default: 0 -5)")
    parser.add_argument("--runs", type=int, default=RUNS_PER_SETTING,
                        help=f"bench runs per NICE value (default {RUNS_PER_SETTING})")
    parser.add_argument("--pytest-file", default=DEFAULT_PYTEST_FILE,
                        help=f"pytest file run concurrently with each bench (default {DEFAULT_PYTEST_FILE}); "
                             "relative paths are resolved against --load-cwd")
    parser.add_argument("--load-cwd", type=Path, default=_REPO_ROOT,
                        help="working directory of the concurrent load (default: the repo root)")
    parser.add_argument("--load-timeout", type=float, default=LOAD_TIMEOUT_SECONDS,
                        help=f"seconds to wait for the load after each bench (default {LOAD_TIMEOUT_SECONDS})")
    parser.add_argument("--out", type=Path, required=True,
                        help="output directory for JSON and report.md (must be absent or empty)")
    parser.add_argument("--tune-cmd", default="sudo nexus-llama-model",
                        help="command template for the tune; 'tune NICE=<v>' is appended")
    parser.add_argument("--bench-cmd",
                        default=f"python3 {_REPO_ROOT / 'scripts' / 'bench_local_speed.py'} --url {{url}}",
                        help="bench command template; {url} is replaced, --label is appended")
    parser.add_argument("--load-cmd", default="python3 -m pytest {pytest_file} -q",
                        help="concurrent load command template; {pytest_file} is replaced")
    parser.add_argument("--check-cmd", default=DEFAULT_CHECK_CMD,
                        help="#999: health check run after every tune switch, before any "
                             "bench; {url} is replaced; a nonzero exit aborts the run and "
                             "restores NICE=0 (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if len(args.nice_values) < 2:
        parser.error("--nice-values needs at least a baseline and a candidate")
    load_start, load_wait, load_stop = _subprocess_load(
        args.load_cmd, args.pytest_file, args.load_cwd, timeout=args.load_timeout)
    # SIGTERM (systemd, timeout(1)) takes the same cleanup/rollback path as Ctrl-C.
    previous_sigterm = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    try:
        summary = run_measurement(
            url=args.url, nice_values=args.nice_values, runs=args.runs, out_dir=args.out,
            pytest_file=args.pytest_file, tune=_subprocess_tune(args.tune_cmd),
            bench=_subprocess_bench(args.bench_cmd, args.url),
            load_start=load_start, load_wait=load_wait, load_stop=load_stop,
            load_cwd=args.load_cwd, check=_subprocess_check(args.check_cmd, args.url))
    except MeasurementError as exc:
        print(f"measurement failed: {exc}", file=sys.stderr)
        if exc.rollback_error:
            print(f"ROLLBACK FAILED, llama-server NICE state unknown: {exc.rollback_error}",
                  file=sys.stderr)
            return 2
        if exc.rolled_back:
            print(f"rolled back to NICE={SAFE_NICE}", file=sys.stderr)
        return 1
    except KeyboardInterrupt as exc:
        rollback_error = getattr(exc, "rollback_error", None)
        print("measurement interrupted", file=sys.stderr)
        if rollback_error:
            print(f"ROLLBACK FAILED, llama-server NICE state unknown: {rollback_error}",
                  file=sys.stderr)
            return 2
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
    verdict = summary["verdict"]
    improvement = verdict["gen_improvement"]
    pct = f"{improvement * 100:+.1f} %" if improvement is not None else "n/a"
    print(f"gen tok/s change under NICE={args.nice_values[1]}: {pct}; "
          f"decision: {'keep' if verdict['keep'] else 'revert to'} NICE={verdict['winner_nice']}")
    print((args.out / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
