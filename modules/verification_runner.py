"""The verification test subprocess runner.

``run_verification_test_monitored`` streams the test output, records every
test start and result to a per-test log, keeps a test heartbeat, and runs a
watchdog that decides on progress instead of total runtime (#209): a run goes
on while tests keep starting and finishing, and is aborted when progress
stops, naming the test it stopped on. A large absolute cap (90 minutes by
default) only guards against an orphaned process. GitHub CI verification does
not use this.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from modules.coding_worker import unprivileged_command
from modules.test_progress import (
    EVENT_END,
    EVENT_START,
    FAILING_RESULTS,
    ProgressTracker,
    UnittestStreamParser,
    format_stall_diagnostics,
    parse_failed_test_ids,
    parse_total_tests,
)
from modules.test_run_log import VerificationTestLog, prune_test_logs
from modules.verification_env import build_verification_test_env

logger = logging.getLogger("nexus.verification_runner")

# How long the suite may go without any test starting or finishing before it
# counts as stalled; sized against the slowest single test, not the suite.
DEFAULT_STALL_TIMEOUT_SECONDS = 900  # 15 minutes
# Floor for the configured stall timeout: below a few minutes a genuinely slow
# single test would be killed as a stall, which is the failure mode this whole
# change exists to remove.
MIN_STALL_TIMEOUT_SECONDS = 120

# The watchdog wakes roughly once a minute: often enough to notice a stall
# promptly, rare enough that the heartbeat it publishes to the global Nexus
# log is one entry per minute rather than a flood.
DEFAULT_WATCHDOG_INTERVAL_SECONDS = 60.0
MIN_WATCHDOG_INTERVAL_SECONDS = 1.0

# Final fail-safe only - see the module docstring.
DEFAULT_SAFETY_CAP_SECONDS = 90 * 60
MIN_SAFETY_CAP_SECONDS = 30 * 60

STALL_TIMEOUT_ENV_VAR = "NEXUS_TEST_STALL_SECONDS"
WATCHDOG_INTERVAL_ENV_VAR = "NEXUS_TEST_WATCHDOG_INTERVAL_SECONDS"
SAFETY_CAP_ENV_VAR = "NEXUS_TEST_SAFETY_CAP_SECONDS"

# Grace period between asking the test process group to terminate and killing
# it outright, so an aborted run still gets a chance to flush its output.
_TERMINATE_GRACE_SECONDS = 10.0

_READ_CHUNK_BYTES = 65536


def _coerce_number(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True, slots=True)
class WatchdogConfig:
    """Progress rules for one monitored verification run.

    Built directly (tests use sub-second intervals) or via :meth:`resolve`,
    which clamps environment values to a floor.
    """

    stall_timeout_seconds: float = DEFAULT_STALL_TIMEOUT_SECONDS
    check_interval_seconds: float = DEFAULT_WATCHDOG_INTERVAL_SECONDS
    safety_cap_seconds: float = DEFAULT_SAFETY_CAP_SECONDS

    @classmethod
    def resolve(
        cls,
        *,
        stall_timeout_seconds: object = None,
        check_interval_seconds: object = None,
        safety_cap_seconds: object = None,
        env: Mapping[str, str] | None = None,
    ) -> "WatchdogConfig":
        """Build a config from explicit values, the environment, or defaults.

        Floors apply to environment values only, so a typo like
        ``NEXUS_TEST_STALL_SECONDS=5`` cannot bring back a short fixed timeout;
        explicit arguments are trusted (tests). The safety cap always stays
        above the stall timeout.
        """
        source: Mapping[str, str] = os.environ if env is None else env
        stall = _resolve_seconds(
            stall_timeout_seconds,
            source.get(STALL_TIMEOUT_ENV_VAR),
            default=DEFAULT_STALL_TIMEOUT_SECONDS,
            floor=MIN_STALL_TIMEOUT_SECONDS,
        )
        interval = _resolve_seconds(
            check_interval_seconds,
            source.get(WATCHDOG_INTERVAL_ENV_VAR),
            default=DEFAULT_WATCHDOG_INTERVAL_SECONDS,
            floor=MIN_WATCHDOG_INTERVAL_SECONDS,
        )
        cap = _resolve_seconds(
            safety_cap_seconds,
            source.get(SAFETY_CAP_ENV_VAR),
            default=DEFAULT_SAFETY_CAP_SECONDS,
            floor=MIN_SAFETY_CAP_SECONDS,
        )
        return cls(stall, interval, max(cap, stall * 2))


def _resolve_seconds(
    explicit: object,
    from_env: object,
    *,
    default: float,
    floor: float,
) -> float:
    """Explicit value as given; otherwise the environment, clamped, or the default."""
    value = _coerce_number(explicit)
    if value is not None and value > 0:
        return value
    value = _coerce_number(from_env)
    if value is not None and value > 0:
        return max(floor, value)
    return default


class HungTest(Exception):
    """A maintenance test run stopped making progress."""


# Abort reasons, in the order the watchdog checks them.
ABORT_SAFETY_CAP = "safety_cap_exceeded"
ABORT_STALLED = "stalled"


@dataclass(slots=True)
class VerificationRunResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    exception: BaseException | None
    duration_ms: int
    #: Set when the watchdog aborted the run because progress stopped.
    stalled: bool = False
    #: Set when the absolute safety cap - not progress - ended the run.
    safety_cap_exceeded: bool = False
    #: Set when the test process was killed by a signal instead of exiting.
    process_died: bool = False
    #: Human-readable stall report; present whenever the watchdog aborted.
    stall_diagnostics: str | None = None
    #: Final test heartbeat snapshot, for logging and failure analysis.
    progress: dict[str, Any] | None = None
    #: Path of the dedicated per-test log for this run, when one was written.
    test_log_path: str | None = None
    #: Total tests reported by the suite itself, when it got that far.
    tests_total: int | None = None
    #: Canonical unittest IDs which failed, errored, or were running at a stall.
    failed_test_ids: list[str] | None = None
    #: The test the watchdog found running when it aborted the run, if any.
    aborted_test_id: str | None = None
    #: Canonical unittest IDs the runner saw start. Baseline rechecks use them
    #: so that loader errors, bad selectors or zero-test runs never exculpate
    #: an experiment.
    observed_test_ids: list[str] | None = None

    @property
    def output(self) -> str:
        return (self.stdout or "") + (self.stderr or "")


SLOW_TEST_SECONDS = 10.0
_SLOW_TEST_SITE = str(Path(__file__).resolve().parent / "slow_test_site")


def slow_test_stacks_path(test_log_path: str | Path) -> Path:
    """Where a run's slow-test stacks go: next to its test log."""
    return Path(test_log_path).with_suffix(".slow-stacks.txt")


def _enable_slow_test_stacks(env: dict[str, str], test_log_path: str | Path) -> None:
    """A test running longer than ``SLOW_TEST_SECONDS`` dumps its stacks once (#794)."""
    env["NEXUS_SLOW_TEST_STACKS"] = str(slow_test_stacks_path(test_log_path))
    env.setdefault("NEXUS_SLOW_TEST_SECONDS", str(SLOW_TEST_SECONDS))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (_SLOW_TEST_SITE, env.get("PYTHONPATH", "")) if p)


def run_verification_test_monitored(
    command: Sequence[str],
    *,
    cwd: str,
    run_id: str,
    config: WatchdogConfig | None = None,
    expected_total: int | None = None,
    on_heartbeat: Callable[[dict[str, Any]], None] | None = None,
    test_log_dir: str | Path | None = None,
    prune_logs: bool = True,
    on_process: Callable[[subprocess.Popen | None], None] | None = None,
    tests_only_progress: bool = False,
    test_env: Mapping[str, str] | None = None,
    restrict_privileges: bool = False,
) -> VerificationRunResult:
    """Run the verification tests under a progress-aware watchdog.

    *on_heartbeat* is called once per watchdog tick with the test heartbeat,
    so the caller can log a summary that keeps the global Nexus heartbeat
    alive. A failing callback is logged and never propagates.
    Enable *restrict_privileges* for experiment code executed on the host.
    """
    config = config or WatchdogConfig.resolve()
    started = time.perf_counter()
    test_log = VerificationTestLog(run_id, log_dir=test_log_dir)
    if prune_logs:
        prune_test_logs(test_log_dir)

    parser = UnittestStreamParser()
    tracker = ProgressTracker(expected_total=expected_total)
    failed_test_ids: set[str] = set()
    observed_test_ids: set[str] = set()
    stdout_chunks: list[str] = []

    env = build_verification_test_env() if test_env is None else dict(test_env)
    # Without this the child's stderr can sit in a block buffer when it is a
    # pipe, and "no progress" would then mean "no flush" - the watchdog would
    # abort healthy runs.
    env["PYTHONUNBUFFERED"] = "1"
    _enable_slow_test_stacks(env, test_log.path)

    test_log.log_run_event(
        "test_run_started", "Verification test run started",
        command=list(command), cwd=str(cwd),
        stall_timeout_seconds=config.stall_timeout_seconds,
        safety_cap_seconds=config.safety_cap_seconds,
        check_interval_seconds=config.check_interval_seconds,
        expected_total=expected_total,
    )

    try:
        original_argv = list(command)
        argv = unprivileged_command(original_argv) if restrict_privileges else original_argv
        if argv is not original_argv:
            # Preserve spawn failure reporting even though the launcher itself
            # can start and would otherwise return an ordinary test exit code.
            directory = Path(cwd).absolute()
            executable = str(directory / command[0]) if "/" in command[0] else command[0]
            search_path = os.pathsep.join(str(directory / entry) for entry in os.get_exec_path(env))
            if shutil.which(executable, path=search_path) is None:
                raise FileNotFoundError(f"test executable unavailable: {command[0]}")
        process = subprocess.Popen(  # noqa: S603 - fixed argv, never a shell
            argv, cwd=cwd, shell=False, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True,
        )
        if on_process is not None:
            on_process(process)
    except (OSError, subprocess.SubprocessError) as exc:
        test_log.log_run_event("test_run_spawn_failed", f"failed to run test command: {exc}")
        return VerificationRunResult(
            None, "", f"failed to run test command: {exc}", False, exc,
            int((time.perf_counter() - started) * 1000),
            test_log_path=str(test_log.path),
        )

    parser_lock = threading.Lock()

    def _drain_stderr() -> None:
        for chunk in _iter_chunks(process.stderr):
            with parser_lock:
                events = parser.feed(chunk)
            tracker.note_activity()
            for event in events:
                tracker.record(event)
                if event.kind == EVENT_START:
                    observed_test_ids.add(event.test_id)
                if event.kind == EVENT_END and event.result in FAILING_RESULTS:
                    failed_test_ids.add(event.test_id)
                _log_test_event(test_log, event)

    def _drain_stdout() -> None:
        for chunk in _iter_chunks(process.stdout):
            stdout_chunks.append(chunk)
            tracker.note_activity()

    readers = [
        threading.Thread(target=_drain_stderr, name=f"verif-stderr-{test_log.run_id}", daemon=True),
        threading.Thread(target=_drain_stdout, name=f"verif-stdout-{test_log.run_id}", daemon=True),
    ]
    for reader in readers:
        reader.start()

    abort_reason: str | None = None
    stall_snapshot: dict[str, Any] | None = None
    while True:
        try:
            process.wait(timeout=config.check_interval_seconds)
            break
        except subprocess.TimeoutExpired:
            pass

        with parser_lock:
            current_test = parser.current_test
        snapshot = tracker.snapshot(
            current_test_running=current_test,
            **_process_state(process),
        )
        test_log.write_heartbeat(snapshot)
        _notify(on_heartbeat, snapshot)

        if snapshot["elapsed_seconds"] >= config.safety_cap_seconds:
            abort_reason, stall_snapshot = ABORT_SAFETY_CAP, snapshot
            break
        if tracker.seconds_since_progress(tests_only=tests_only_progress) >= config.stall_timeout_seconds:
            abort_reason, stall_snapshot = ABORT_STALLED, snapshot
            break

    if abort_reason is not None:
        if tests_only_progress and sys.platform == "linux":
            _kill_process_tree(process.pid)
            try:
                process.wait(timeout=_TERMINATE_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                logger.error("verification test process %s survived SIGKILL", process.pid)
        else:
            _terminate(process)

    for reader in readers:
        reader.join(timeout=_TERMINATE_GRACE_SECONDS)
    for stream in (process.stdout, process.stderr):
        try:
            if stream is not None:
                stream.close()
        except OSError:  # pragma: no cover - the process is already gone
            pass

    with parser_lock:
        parser.flush()
        stderr_text = parser.filtered_output
    stdout_text = "".join(stdout_chunks)
    # A reported "Ran 0 tests" is a real total (0), not a missing one: the `or`
    # chain would drop it, and #989's vacuous-subset fallback depends on seeing
    # the 0 on Python < 3.12, where that run exits 0 instead of 5.
    total_tests = parse_total_tests(stderr_text)
    if total_tests is None:
        total_tests = parse_total_tests(stdout_text)
    tracker.set_total_tests(total_tests)

    exit_code = process.returncode
    # The closing report is authoritative once the suite got that far; the live
    # events only have to stand in for a run that was aborted before it.
    reported_failures = parse_failed_test_ids(stderr_text)
    if total_tests is not None and (reported_failures or exit_code == 0):
        failed_test_ids = reported_failures
    if on_process is not None:
        on_process(None)
    # A negative return code means a signal, not a verdict: the suite never
    # got to decide anything. Reporting it as an exit status would let an
    # OOM-killed or externally terminated run be filed as "tests failed".
    process_died = abort_reason is None and exit_code is not None and exit_code < 0
    duration_ms = int((time.perf_counter() - started) * 1000)
    final_snapshot = tracker.snapshot(**_process_state(process))
    test_log.write_heartbeat(final_snapshot)

    diagnostics: str | None = None
    aborted_test_id: str | None = None
    if process_died:
        diagnostics = format_stall_diagnostics(
            final_snapshot,
            title=f"Test process died: killed by signal {-exit_code}",
        )
        stderr_text += f"\n[{diagnostics}]\n"
        test_log.log_run_event("test_process_died", diagnostics, **final_snapshot)
    elif abort_reason is not None:
        title = (
            "Test run stalled" if abort_reason == ABORT_STALLED
            else "Test run hit the absolute safety cap"
        )
        diagnostics = format_stall_diagnostics(stall_snapshot or final_snapshot, title=title)
        stderr_text += f"\n[{diagnostics}]\n"
        test_log.log_run_event(abort_reason, diagnostics, **(stall_snapshot or final_snapshot))
        current_test = (stall_snapshot or final_snapshot).get("current_test")
        if current_test:
            aborted_test_id = str(current_test)
            failed_test_ids.add(aborted_test_id)
    else:
        test_log.log_run_event(
            "test_run_finished",
            f"Verification test run finished with exit code {exit_code}",
            exit_code=exit_code, duration_ms=duration_ms, **final_snapshot,
        )

    return VerificationRunResult(
        None if (abort_reason is not None or process_died) else exit_code,
        stdout_text,
        stderr_text,
        abort_reason is not None,
        None,
        duration_ms,
        stalled=abort_reason == ABORT_STALLED,
        safety_cap_exceeded=abort_reason == ABORT_SAFETY_CAP,
        process_died=process_died,
        stall_diagnostics=diagnostics,
        progress=final_snapshot,
        test_log_path=str(test_log.path),
        tests_total=total_tests,
        failed_test_ids=sorted(failed_test_ids),
        aborted_test_id=aborted_test_id,
        observed_test_ids=sorted(observed_test_ids),
    )


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


def _iter_chunks(stream: Any):
    """Yield decoded chunks as soon as the pipe has any bytes.

    ``os.read``, not ``readline``: unittest writes the running test's name
    without a newline at start.
    """
    if stream is None:
        return
    fileno = stream.fileno()
    while True:
        try:
            raw = os.read(fileno, _READ_CHUNK_BYTES)
        except (OSError, ValueError):
            return
        if not raw:
            return
        yield raw.decode("utf-8", errors="replace")


def _process_state(process: subprocess.Popen) -> dict[str, Any]:
    """PID, liveness and, where available, CPU/memory from ``/proc`` (absence is no error)."""
    alive = process.poll() is None
    state: dict[str, Any] = {"pid": process.pid, "process_alive": alive}
    if not alive:
        return state
    try:
        stat_fields = Path(f"/proc/{process.pid}/stat").read_text(encoding="utf-8").rsplit(") ", 1)
        fields = stat_fields[1].split()
        ticks = os.sysconf("SC_CLK_TCK") or 100
        # utime + stime, fields 14 and 15 of proc(5), i.e. index 11 and 12 here.
        state["cpu_seconds"] = round((int(fields[11]) + int(fields[12])) / ticks, 2)
        state["process_state"] = fields[0]
        state["rss_bytes"] = int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError, AttributeError):
        # Not Linux, or the process exited between poll and read. Neither is a
        # problem: liveness alone already answers the important question.
        pass
    return state


def _signal(pid: int, sig: int, *, group: bool = False) -> None:
    try:
        (os.killpg if group else os.kill)(pid, sig)
    except ProcessLookupError:
        pass


def _kill_process_tree(pid: int) -> None:
    # Descendants can have their own sessions. Freeze each generation before
    # walking the Linux process tree so it cannot spawn more children.
    _signal(pid, signal.SIGSTOP, group=True)
    groups = {pid}
    descendants = {pid}
    pending = [pid]
    try:
        while pending:
            parent = pending.pop()
            for task in Path(f"/proc/{parent}/task").glob("*"):
                try:
                    children = (task / "children").read_text().split()
                except OSError:
                    continue
                for child in map(int, children):
                    if child in descendants:
                        continue
                    try:
                        own_group = os.getpgid(child) == child
                    except ProcessLookupError:
                        continue
                    if own_group:
                        groups.add(child)
                    _signal(child, signal.SIGSTOP, group=own_group)
                    descendants.add(child)
                    pending.append(child)
    finally:
        for child in descendants - groups:
            _signal(child, signal.SIGKILL)
        for group in groups:
            _signal(group, signal.SIGKILL, group=True)


def _terminate(process: subprocess.Popen) -> None:
    """Stop the test process group, escalating to SIGKILL after a grace period.

    The group, not the process: ``unittest`` runs are free to spawn children,
    and killing only the parent is how orphans that outlive the run are made.
    """
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except (OSError, AttributeError):
        process.terminate()
    try:
        process.wait(timeout=_TERMINATE_GRACE_SECONDS)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (OSError, AttributeError):
        process.kill()
    try:
        process.wait(timeout=_TERMINATE_GRACE_SECONDS)
    except subprocess.TimeoutExpired:  # pragma: no cover - unkillable process
        logger.error("verification test process %s survived SIGKILL", process.pid)


def _log_test_event(test_log: VerificationTestLog, event) -> None:
    if event.kind == EVENT_START:
        test_log.log_test_start(event.test_id, at=event.at)
    elif event.kind == EVENT_END:
        test_log.log_test_end(
            event.test_id,
            result=event.result or "unknown",
            started_at=event.started_at,
            at=event.at,
            duration_ms=event.duration_ms,
        )


def _notify(callback: Callable[[dict[str, Any]], None] | None, snapshot: dict[str, Any]) -> None:
    if callback is None:
        return
    try:
        callback(snapshot)
    except Exception:  # noqa: BLE001 - a heartbeat must not break the run
        logger.exception("verification heartbeat callback failed")
