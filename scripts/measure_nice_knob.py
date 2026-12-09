#!/usr/bin/env python3
"""Measure the NICE knob of scripts/nexus-llama-model.sh on the VM (#986).

Deferred review follow-up of #984, measuring the #976 knob for #699: for
each NICE value (default: 0, then -5) apply ``nexus-llama-model tune
NICE=<value>`` and run ``scripts/bench_local_speed.py`` three times, each
time with a pytest file running concurrently (the VM's 2 vCPUs are shared
with the test run). Then apply the 10 % rule from #699 (generation speed up
by at least 10 % and nothing else worse - see modules/nice_knob_bench.py),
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
Only the Python standard library is used. Exit code 0 when the measurement
completed (whatever the verdict), 1 on an operational failure (a refused
tune, a bench that produced no JSON); the verdict is in summary.json and
report.md.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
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

# A callable that applies one NICE value and returns (returncode, output).
TuneFn = Callable[[int], tuple[int, str]]
# A callable that runs one bench and returns (returncode, stdout).
BenchFn = Callable[[str], tuple[int, str]]
# The concurrent load: start returns a handle, wait returns its returncode.
LoadStartFn = Callable[[], Any]
LoadWaitFn = Callable[[Any], int]


def run_measurement(*, url: str, nice_values: list[int], runs: int, out_dir: Path,
                    pytest_file: str, tune: TuneFn, bench: BenchFn,
                    load_start: LoadStartFn, load_wait: LoadWaitFn) -> dict[str, Any]:
    """Run the whole measurement; returns the summary document.

    The callables are injected so tests can drive this without a VM; the
    CLI builds them from subprocesses. For each NICE value the tune is
    applied first, then ``runs`` bench iterations, each with the load
    started before the bench and awaited after it.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[SettingSummary] = []
    last_applied: int | None = None
    for value in nice_values:
        rc, output = tune(value)
        if rc != 0:
            raise RuntimeError(f"tune NICE={value} failed (exit {rc}): {output.strip()[:500]}")
        last_applied = value
        samples: list[RunSample] = []
        for i in range(1, runs + 1):
            label = f"nice={value} run={i}"
            handle = load_start()
            rc, bench_out = bench(label)
            load_rc = load_wait(handle)
            if rc != 0 and not bench_out.strip():
                raise RuntimeError(f"bench '{label}' produced no output (exit {rc})")
            doc = json.loads(bench_out)
            doc["label"] = label
            doc["concurrent_pytest"] = {"file": pytest_file, "returncode": load_rc}
            run_path = out_dir / f"nice-{value}-run-{i}.json"
            run_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            samples.append(RunSample.from_bench_json(doc, pytest_returncode=load_rc))
        summaries.append(SettingSummary.from_samples(value, samples))
    if len(summaries) < 2:
        raise RuntimeError("need at least two NICE values (baseline and candidate)")
    verdict = ten_percent_rule(summaries[0], summaries[1])
    # Apply the winner: leave the decided NICE value configured.
    if last_applied != verdict.winner_nice:
        rc, output = tune(verdict.winner_nice)
        if rc != 0:
            raise RuntimeError(
                f"tune NICE={verdict.winner_nice} failed (exit {rc}): {output.strip()[:500]}")
    summary = {
        "url": url,
        "pytest_file": pytest_file,
        "runs_per_setting": runs,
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
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report = render_markdown_report(verdict, url=url, runs_per_setting=runs,
                                    pytest_file=pytest_file)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    return summary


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


def _subprocess_load(load_cmd: str, pytest_file: str) -> tuple[LoadStartFn, LoadWaitFn]:
    def load_start() -> subprocess.Popen:
        cmd = shlex.split(load_cmd.replace("{pytest_file}", pytest_file))
        return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    def load_wait(handle: subprocess.Popen) -> int:
        return handle.wait(timeout=3600)
    return load_start, load_wait


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL")
    parser.add_argument("--nice-values", type=int, nargs="+", default=list(DEFAULT_NICE_VALUES),
                        help="baseline first, candidate second (default: 0 -5)")
    parser.add_argument("--runs", type=int, default=RUNS_PER_SETTING,
                        help=f"bench runs per NICE value (default {RUNS_PER_SETTING})")
    parser.add_argument("--pytest-file", default=DEFAULT_PYTEST_FILE,
                        help=f"pytest file run concurrently with each bench (default {DEFAULT_PYTEST_FILE})")
    parser.add_argument("--out", type=Path, required=True, help="output directory for JSON and report.md")
    parser.add_argument("--tune-cmd", default="sudo nexus-llama-model",
                        help="command template for the tune; 'tune NICE=<v>' is appended")
    parser.add_argument("--bench-cmd",
                        default=f"python3 {_REPO_ROOT / 'scripts' / 'bench_local_speed.py'} --url {{url}}",
                        help="bench command template; {url} is replaced, --label is appended")
    parser.add_argument("--load-cmd", default="python3 -m pytest {pytest_file} -q",
                        help="concurrent load command template; {pytest_file} is replaced")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if len(args.nice_values) < 2:
        parser.error("--nice-values needs at least a baseline and a candidate")
    load_start, load_wait = _subprocess_load(args.load_cmd, args.pytest_file)
    try:
        summary = run_measurement(
            url=args.url, nice_values=args.nice_values, runs=args.runs, out_dir=args.out,
            pytest_file=args.pytest_file, tune=_subprocess_tune(args.tune_cmd),
            bench=_subprocess_bench(args.bench_cmd, args.url),
            load_start=load_start, load_wait=load_wait)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"measurement failed: {exc}", file=sys.stderr)
        return 1
    verdict = summary["verdict"]
    improvement = verdict["gen_improvement"]
    pct = f"{improvement * 100:+.1f} %" if improvement is not None else "n/a"
    print(f"gen tok/s change under NICE={args.nice_values[1]}: {pct}; "
          f"decision: {'keep' if verdict['keep'] else 'revert to'} NICE={verdict['winner_nice']}")
    print((args.out / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
