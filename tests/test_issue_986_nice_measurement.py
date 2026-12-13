"""Review follow-up for #984 (#986): measuring the NICE knob on the VM.

#986 defers the measurement that #976 could only be merged without: run
``scripts/bench_local_speed.py`` three times each with NICE=0 and NICE=-5
while a pytest file runs concurrently, apply the 10 % rule from #699 and
post the numbers there. The measurement itself needs the VM, so this repo
gets the repeatable harness: ``scripts/measure_nice_knob.py`` orchestrates
tune/bench/pytest on the VM and ``modules/nice_knob_bench.py`` holds the
pure decision logic (parse one bench JSON, summarize the runs of one NICE
setting, apply the 10 % rule, render the #699 Markdown table).

Covered here: parsing and summarizing bench output; the 10 % rule (exactly
+10 % reverts, +9.9 % reverts, any regression - prompt tok/s, failed prompts,
less available memory, higher RSS - reverts, missing values are unknown,
not regressions); the report table; and the full orchestration with fake
tune/bench/load callables (tune order, 3 runs per setting, the load started
before and awaited after every bench, the winner applied at the end, all
output files written), plus end-to-end CLI runs with fake commands.

Review of the first attempt (all blocking findings are covered here):
1. the concurrent load is stopped and reaped on every failure path - bench
   exception/timeout, unparsable output, Ctrl-C, load timeout - also with
   real processes (process group, SIGKILL escalation, SIGTERM to the CLI);
2. a nonzero load exit or a missing pytest file is an operational failure
   and never enters the decision;
3. every failure after the first tune (candidate/baseline tune, bench, load,
   parse, run-file/report/summary write, final winner tune) rolls back to
   NICE=0, and a failing rollback is reported (exit 2) with the load still
   cleaned up;
plus repeated and crashed-then-repeated runs (a non-empty --out is refused
before anything is tuned; summary.json is the atomic completion marker).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.nice_knob_bench import (  # noqa: E402
    RunSample,
    SettingSummary,
    render_markdown_report,
    ten_percent_rule,
)
from scripts import measure_nice_knob  # noqa: E402
from scripts.measure_nice_knob import (  # noqa: E402
    SAFE_NICE,
    MeasurementError,
    run_measurement,
    stop_process,
)

MEASURE_SCRIPT = ROOT / "scripts" / "measure_nice_knob.py"


def bench_doc(out_tps, prompt_tps=5.0, wall=45.0, failed=0, mem=4000.0, rss=4800.0):
    return {
        "summary": {
            "all": {"output_tokens_per_second": out_tps, "prompt_tokens_per_second": prompt_tps,
                    "wall_seconds": wall, "failed": failed},
            "edit": {"output_tokens_per_second": out_tps},
        },
        "memory": {"before": {"mem_available_mib": 4100.0, "llama_server_rss_mib": 4700.0},
                   "after": {"mem_available_mib": mem, "llama_server_rss_mib": rss}},
        "results": [],
    }


def samples(nice, out_tps, *, prompt_tps=5.0, failed=0, mem=4000.0, rss=4800.0, runs=3):
    return [RunSample.from_bench_json(bench_doc(out_tps[i % len(out_tps)], prompt_tps=prompt_tps,
                                                failed=failed, mem=mem, rss=rss),
                                      pytest_returncode=0)
            for i in range(runs)]


class RunSampleParsingTests(unittest.TestCase):
    def test_parses_the_all_summary_and_memory_after(self):
        sample = RunSample.from_bench_json(bench_doc(2.95, prompt_tps=5.08, wall=45.2,
                                                     mem=3900.0, rss=4775.0),
                                           pytest_returncode=0)
        self.assertEqual(sample.output_tokens_per_second, 2.95)
        self.assertEqual(sample.prompt_tokens_per_second, 5.08)
        self.assertEqual(sample.wall_seconds, 45.2)
        self.assertEqual(sample.failed, 0)
        self.assertEqual(sample.mem_available_after_mib, 3900.0)
        self.assertEqual(sample.llama_server_rss_after_mib, 4775.0)
        self.assertEqual(sample.pytest_returncode, 0)

    def test_missing_values_become_none(self):
        sample = RunSample.from_bench_json({"summary": {"all": {"failed": 1}}})
        self.assertIsNone(sample.output_tokens_per_second)
        self.assertIsNone(sample.mem_available_after_mib)
        self.assertEqual(sample.failed, 1)


class SettingSummaryTests(unittest.TestCase):
    def test_aggregates_the_runs(self):
        summary = SettingSummary.from_samples(-5, samples(-5, [3.3, 3.4, 3.5]))
        self.assertAlmostEqual(summary.output_mean, 3.4)
        self.assertEqual(summary.output_values, [3.3, 3.4, 3.5])
        self.assertEqual(summary.failed_total, 0)
        self.assertEqual(summary.pytest_returncodes, [0, 0, 0])

    def test_all_missing_output_gives_none_mean(self):
        summary = SettingSummary.from_samples(0, [RunSample.from_bench_json({"summary": {"all": {}}})])
        self.assertIsNone(summary.output_mean)
        self.assertEqual(summary.output_values, [])


class TenPercentRuleTests(unittest.TestCase):
    def baseline(self, out=3.0, **kw):
        return SettingSummary.from_samples(0, samples(0, [out] * 3, **kw))

    def candidate(self, out=3.3, **kw):
        return SettingSummary.from_samples(-5, samples(-5, [out] * 3, **kw))

    def test_exactly_ten_percent_reverts(self):
        verdict = ten_percent_rule(self.baseline(3.0), self.candidate(3.3))
        self.assertAlmostEqual(verdict.gen_improvement, 0.10)
        self.assertFalse(verdict.keep)
        self.assertEqual(verdict.winner_nice, 0)
        self.assertEqual(verdict.regressions, [])

    def test_float_rounding_cannot_turn_a_tie_into_a_win(self):
        self.assertFalse(ten_percent_rule(self.baseline(1.0), self.candidate(1.1)).keep)
        self.assertTrue(ten_percent_rule(self.baseline(1.0), self.candidate(1.1000000001)).keep)

    def test_below_ten_percent_reverts(self):
        verdict = ten_percent_rule(self.baseline(3.0), self.candidate(3.29))
        self.assertLess(verdict.gen_improvement, 0.10)
        self.assertFalse(verdict.keep)
        self.assertEqual(verdict.winner_nice, 0)

    def test_prompt_regression_reverts(self):
        verdict = ten_percent_rule(self.baseline(3.0), self.candidate(3.5, prompt_tps=4.5))
        self.assertFalse(verdict.keep)
        self.assertTrue(any("prompt tok/s" in r for r in verdict.regressions))

    def test_failed_prompts_revert(self):
        verdict = ten_percent_rule(self.baseline(3.0), self.candidate(3.5, failed=1))
        self.assertFalse(verdict.keep)
        self.assertTrue(any("failed" in r for r in verdict.regressions))

    def test_less_available_memory_reverts(self):
        verdict = ten_percent_rule(self.baseline(3.0, mem=4000.0),
                                   self.candidate(3.5, mem=3000.0))
        self.assertFalse(verdict.keep)
        self.assertTrue(any("MemAvailable" in r for r in verdict.regressions))

    def test_higher_rss_reverts(self):
        verdict = ten_percent_rule(self.baseline(3.0, rss=4800.0),
                                   self.candidate(3.5, rss=6000.0))
        self.assertFalse(verdict.keep)
        self.assertTrue(any("RSS" in r for r in verdict.regressions))

    def test_missing_memory_is_unknown_not_a_regression(self):
        base = self.baseline(3.0)
        cand_runs = samples(-5, [3.5] * 3)
        for r in cand_runs:
            r.mem_available_after_mib = None
            r.llama_server_rss_after_mib = None
        verdict = ten_percent_rule(base, SettingSummary.from_samples(-5, cand_runs))
        self.assertTrue(verdict.keep)
        self.assertEqual(verdict.regressions, [])
        self.assertTrue(any("MemAvailable" in u or "RSS" in u for u in verdict.unknown))

    def test_missing_generation_rate_cannot_keep(self):
        base = SettingSummary.from_samples(0, [RunSample.from_bench_json({"summary": {"all": {}}})])
        verdict = ten_percent_rule(base, self.candidate(3.5))
        self.assertFalse(verdict.keep)
        self.assertIsNone(verdict.gen_improvement)
        self.assertTrue(verdict.unknown)

    def test_uneven_runs_use_available_values(self):
        verdict = ten_percent_rule(self.baseline(3.0),
                                   SettingSummary.from_samples(-5, samples(-5, [3.2, 3.4], runs=2)))
        self.assertAlmostEqual(verdict.gen_improvement, (3.3 - 3.0) / 3.0)


class ReportTests(unittest.TestCase):
    def test_table_and_decision_are_rendered(self):
        verdict = ten_percent_rule(SettingSummary.from_samples(0, samples(0, [2.9, 3.0, 3.1])),
                                   SettingSummary.from_samples(-5, samples(-5, [3.3, 3.4, 3.5])))
        report = render_markdown_report(verdict, url="http://127.0.0.1:8080",
                                        runs_per_setting=3, pytest_file="tests/test_benchmark.py")
        self.assertIn("tests/test_benchmark.py", report)
        self.assertIn("| 0 | 2.900 / 3.000 / 3.100 | 3.000 |", report)
        self.assertIn("| -5 | 3.300 / 3.400 / 3.500 | 3.400 |", report)
        self.assertIn("+13.3 %", report)
        self.assertIn("**Decision: keep NICE=-5.**", report)

    def test_revert_decision_is_rendered_with_regressions(self):
        verdict = ten_percent_rule(SettingSummary.from_samples(0, samples(0, [3.0] * 3)),
                                   SettingSummary.from_samples(-5, samples(-5, [3.1] * 3, prompt_tps=4.0)))
        report = render_markdown_report(verdict, url="http://x", runs_per_setting=3,
                                        pytest_file="tests/t.py")
        self.assertIn("prompt tok/s got worse", report)
        self.assertIn("**Decision: revert to NICE=0.**", report)


class FakeWorld:
    """Injected tune/bench/load callables recording the event order."""

    def __init__(self, out_by_nice, prompt_tps=5.0):
        self.out_by_nice = out_by_nice
        self.prompt_tps = prompt_tps
        self.events: list[tuple] = []
        self.applied: int | None = None
        self.running_loads: set[int] = set()
        self.load_rc = 0

    def tune(self, value):
        self.events.append(("tune", value))
        self.applied = value
        return 0, f"tuned: NICE={value}"

    def bench(self, label):
        self.events.append(("bench", label))
        return 0, json.dumps(bench_doc(self.out_by_nice[self.applied],
                                       prompt_tps=self.prompt_tps))

    def load_start(self):
        handle = len(self.events)
        self.events.append(("load_start", handle))
        self.running_loads.add(handle)
        return handle

    def load_wait(self, handle):
        self.events.append(("load_wait", handle))
        self.running_loads.discard(handle)
        return self.load_rc

    def load_stop(self, handle):
        self.events.append(("load_stop", handle))
        self.running_loads.discard(handle)

    def tunes(self):
        return [e[1] for e in self.events if e[0] == "tune"]


class RunMeasurementTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "out"

    def _run(self, world, *, pytest_file="tests/test_benchmark.py", out=None, runs=3,
             nice_values=(0, -5)):
        return run_measurement(url="http://127.0.0.1:8080", nice_values=list(nice_values),
                               runs=runs, out_dir=out or self.out, pytest_file=pytest_file,
                               tune=world.tune, bench=world.bench,
                               load_start=world.load_start, load_wait=world.load_wait,
                               load_stop=world.load_stop, load_cwd=ROOT)

    def test_measures_both_settings_and_reverts_below_ten_percent(self):
        world = FakeWorld({0: 3.0, -5: 3.2})  # +6.7 %: revert
        summary = self._run(world)
        # Tune order: baseline, candidate, then the winner (back to 0).
        self.assertEqual(world.tunes(), [0, -5, 0])
        # Every bench is wrapped in load_start ... load_wait, load_stop; 3 per setting.
        kinds = [e[0] for e in world.events]
        self.assertEqual(kinds.count("bench"), 6)
        self.assertEqual(kinds.count("load_start"), 6)
        self.assertEqual(kinds.count("load_wait"), 6)
        self.assertEqual(kinds.count("load_stop"), 6)
        for i, event in enumerate(world.events):
            if event[0] == "bench":
                self.assertEqual(world.events[i - 1][0], "load_start")
                self.assertEqual(world.events[i + 1][0], "load_wait")
                self.assertEqual(world.events[i + 2][0], "load_stop")
        self.assertEqual(world.running_loads, set())
        verdict = summary["verdict"]
        self.assertFalse(verdict["keep"])
        self.assertEqual(verdict["winner_nice"], 0)
        self.assertEqual(summary["applied_nice"], 0)
        self.assertAlmostEqual(verdict["gen_improvement"], (3.2 - 3.0) / 3.0)
        self.assertEqual(len(summary["settings"]), 2)
        self.assertAlmostEqual(summary["settings"][1]["output_tokens_per_second"]["mean"], 3.2)

    def test_keeps_the_candidate_above_ten_percent(self):
        world = FakeWorld({0: 3.0, -5: 3.4})  # above +10 %: keep, no final tune
        summary = self._run(world)
        self.assertEqual(world.tunes(), [0, -5])
        self.assertTrue(summary["verdict"]["keep"])
        self.assertEqual(summary["verdict"]["winner_nice"], -5)
        self.assertEqual(summary["applied_nice"], -5)

    def test_writes_run_files_summary_and_report(self):
        world = FakeWorld({0: 3.0, -5: 3.4})
        self._run(world)
        for value in ("0", "-5"):
            for i in (1, 2, 3):
                path = self.out / f"nice-{value}-run-{i}.json"
                self.assertTrue(path.exists(), path)
                doc = json.loads(path.read_text())
                self.assertEqual(doc["concurrent_pytest"]["returncode"], 0)
                self.assertIn("nice=", doc["label"])
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(summary["pytest_file"], "tests/test_benchmark.py")
        report = (self.out / "report.md").read_text()
        self.assertIn("**Decision: keep NICE=-5.**", report)
        self.assertEqual([p.name for p in self.out.iterdir() if p.name.startswith(".")], [])

    def test_bench_rc1_with_failed_prompts_is_a_measured_regression(self):
        world = FakeWorld({0: 3.0, -5: 3.5})
        def bench(label):
            world.events.append(("bench", label))
            failed = 1 if world.applied == -5 else 0
            return failed, json.dumps(bench_doc(world.out_by_nice[world.applied], failed=failed))
        world.bench = bench
        summary = self._run(world)
        self.assertFalse(summary["verdict"]["keep"])
        self.assertTrue(any("failed" in r for r in summary["verdict"]["regressions"]))
        self.assertEqual(world.tunes(), [0, -5, 0])


class FailureHandlingTests(unittest.TestCase):
    """Review findings 1-3: load cleanup, failed loads, rollback to NICE=0."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.out = self.tmp / "out"

    def _run(self, world, *, pytest_file="tests/test_benchmark.py", out=None):
        return run_measurement(url="http://x", nice_values=[0, -5], runs=3,
                               out_dir=out or self.out, pytest_file=pytest_file,
                               tune=world.tune, bench=world.bench,
                               load_start=world.load_start, load_wait=world.load_wait,
                               load_stop=world.load_stop, load_cwd=ROOT)

    def _bench_failing_on(self, world, nice, exc_or_result, run=1):
        original = world.bench
        def bench(label):
            if label == f"nice={nice} run={run}":
                world.events.append(("bench", label))
                if isinstance(exc_or_result, BaseException):
                    raise exc_or_result
                return exc_or_result
            return original(label)
        world.bench = bench

    def assert_rolled_back(self, world, ctx=None):
        self.assertEqual(world.tunes()[-1], SAFE_NICE)
        self.assertEqual(world.running_loads, set(), "load process left running")
        self.assertFalse((self.out / "summary.json").exists())
        self.assertFalse((self.out / "report.md").exists())
        if ctx is not None:
            self.assertTrue(ctx.exception.rolled_back)
            self.assertIsNone(ctx.exception.rollback_error)

    # -- finding 1: the load is always stopped and reaped ------------------
    def test_bench_exception_stops_load_and_rolls_back(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        self._bench_failing_on(world, -5, OSError("bench crashed"), run=2)
        with self.assertRaises(MeasurementError) as ctx:
            self._run(world)
        self.assertIn("bench crashed", str(ctx.exception))
        self.assertEqual(world.tunes(), [0, -5, 0])
        self.assert_rolled_back(world, ctx)
        # The failed bench's load was stopped without being waited for.
        stops = [e for e in world.events if e[0] == "load_stop"]
        self.assertEqual(len(stops), 5)

    def test_bench_timeout_stops_load_and_rolls_back(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        self._bench_failing_on(world, 0, subprocess.TimeoutExpired(["bench"], 3600))
        with self.assertRaises(MeasurementError):
            self._run(world)
        self.assertEqual(world.tunes(), [0, 0])
        self.assert_rolled_back(world)

    def test_unparsable_bench_output_stops_load_and_rolls_back(self):
        for output in ("not json", "[1, 2]", ""):
            with self.subTest(output=output):
                world = FakeWorld({0: 3.0, -5: 3.3})
                self._bench_failing_on(world, -5, (0, output))
                out = self.tmp / f"out-{abs(hash(output))}"
                self.out = out
                with self.assertRaises(MeasurementError):
                    self._run(world, out=out)
                self.assert_rolled_back(world)

    def test_crashed_bench_with_partial_prompt_failures_is_not_a_sample(self):
        world = FakeWorld({0: 3.0, -5: 3.4})
        self._bench_failing_on(world, -5, (-9, json.dumps(bench_doc(3.4, failed=1))))
        with self.assertRaisesRegex(MeasurementError, "exit -9") as ctx:
            self._run(world)
        self.assert_rolled_back(world, ctx)

    def test_bench_nonzero_without_failed_prompts_is_an_error(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        self._bench_failing_on(world, -5, (2, json.dumps(bench_doc(3.4))))
        with self.assertRaises(MeasurementError) as ctx:
            self._run(world)
        self.assertIn("exit 2", str(ctx.exception))
        self.assert_rolled_back(world, ctx)

    def test_interrupt_during_bench_stops_load_rolls_back_and_reraises(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        self._bench_failing_on(world, -5, KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt) as ctx:
            self._run(world)
        self.assertIsNone(getattr(ctx.exception, "rollback_error", None))
        self.assertEqual(world.tunes(), [0, -5, 0])
        self.assert_rolled_back(world)

    def test_load_wait_timeout_stops_load_and_rolls_back(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        def load_wait(handle):
            world.events.append(("load_wait", handle))
            raise subprocess.TimeoutExpired(["pytest"], 3600)
        world.load_wait = load_wait
        with self.assertRaises(MeasurementError):
            self._run(world)
        self.assertEqual(world.events[-2][0], "load_stop")
        self.assertEqual(world.tunes(), [0, 0])
        self.assert_rolled_back(world)

    # -- finding 2: a failed or missing load cannot pass -------------------
    def test_nonzero_load_is_an_operational_failure(self):
        for rc in (1, 2, 4, 5):  # failed tests, interrupted, usage/no file, no tests
            with self.subTest(rc=rc):
                world = FakeWorld({0: 3.0, -5: 3.5})
                world.load_rc = rc
                out = self.tmp / f"out-rc{rc}"
                self.out = out
                with self.assertRaises(MeasurementError) as ctx:
                    self._run(world, out=out)
                self.assertIn(f"exit {rc}", str(ctx.exception))
                # Stopped at the first run: never reached the candidate.
                self.assertEqual(world.tunes(), [0, 0])
                self.assertEqual([e for e in world.events if e[0] == "bench"],
                                 [("bench", "nice=0 run=1")])
                self.assertFalse((out / "nice-0-run-1.json").exists())
                self.assert_rolled_back(world, ctx)

    def test_load_failing_only_under_candidate_cannot_keep_it(self):
        world = FakeWorld({0: 3.0, -5: 3.5})
        def load_wait(handle):
            world.events.append(("load_wait", handle))
            world.running_loads.discard(handle)
            return 1 if world.applied == -5 else 0
        world.load_wait = load_wait
        with self.assertRaises(MeasurementError):
            self._run(world)
        self.assertEqual(world.tunes(), [0, -5, 0])
        self.assert_rolled_back(world)

    def test_missing_pytest_file_fails_before_any_tune(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        with self.assertRaises(MeasurementError) as ctx:
            self._run(world, pytest_file="tests/does_not_exist_986.py")
        self.assertIn("does not exist", str(ctx.exception))
        self.assertEqual(world.events, [])
        self.assertFalse(ctx.exception.rolled_back)

    # -- finding 3: rollback to NICE=0 on every failure --------------------
    def test_refused_candidate_tune_rolls_back(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        original = world.tune
        world.tune = lambda v: (2, "refused") if v == -5 else original(v)
        with self.assertRaises(MeasurementError) as ctx:
            self._run(world)
        self.assertEqual(world.tunes(), [0, 0])
        self.assert_rolled_back(world, ctx)

    def test_tune_raising_rolls_back(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        original = world.tune
        def tune(v):
            if v == -5:
                world.events.append(("tune", v))
                raise subprocess.TimeoutExpired(["nexus-llama-model"], 600)
            return original(v)
        world.tune = tune
        with self.assertRaises(MeasurementError) as ctx:
            self._run(world)
        self.assertEqual(world.tunes(), [0, -5, 0])
        self.assert_rolled_back(world, ctx)

    def test_refused_baseline_tune_still_attempts_rollback(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        world.tune = lambda v: (world.events.append(("tune", v)), (1, "boom"))[1]
        with self.assertRaises(MeasurementError) as ctx:
            self._run(world)
        self.assertEqual(world.tunes(), [0, 0])
        self.assertIn("rollback tune NICE=0 failed", ctx.exception.rollback_error)
        self.assertFalse(ctx.exception.rolled_back)

    def test_final_winner_tune_failure_rolls_back(self):
        # NICE=-5 measured as no better: the final tune back to 0 fails once;
        # the rollback retries NICE=0.
        world = FakeWorld({0: 3.0, -5: 3.0})
        original = world.tune
        calls = []
        def tune(v):
            calls.append(v)
            if len(calls) == 3:
                world.events.append(("tune", v))
                return 1, "restart failed"
            return original(v)
        world.tune = tune
        with self.assertRaises(MeasurementError) as ctx:
            self._run(world)
        self.assertEqual(world.tunes(), [0, -5, 0, 0])
        self.assert_rolled_back(world, ctx)

    def test_kept_last_value_needs_no_final_tune(self):
        # Baseline -5, candidate 0 kept: it is already applied, no extra tune.
        world = FakeWorld({-5: 3.0, 0: 3.4})
        summary = run_measurement(url="http://x", nice_values=[-5, 0], runs=1,
                                  out_dir=self.out, pytest_file="tests/test_benchmark.py",
                                  tune=world.tune, bench=world.bench,
                                  load_start=world.load_start, load_wait=world.load_wait,
                                  load_stop=world.load_stop, load_cwd=ROOT)
        self.assertEqual(summary["applied_nice"], 0)
        self.assertEqual(world.tunes(), [-5, 0])

    def test_output_write_failure_rolls_back_and_leaves_no_partial_result(self):
        for failing in ("report.md", "summary.json"):
            with self.subTest(failing=failing):
                world = FakeWorld({0: 3.0, -5: 3.5})  # keep -5 ...
                out = self.tmp / f"out-{failing}"
                self.out = out
                real = measure_nice_knob._write_atomic
                def write(path, text, _failing=failing):
                    if path.name == _failing:
                        raise OSError("disk full")
                    return real(path, text)
                with mock.patch.object(measure_nice_knob, "_write_atomic", write):
                    with self.assertRaises(MeasurementError) as ctx:
                        self._run(world, out=out)
                self.assertIn("disk full", str(ctx.exception))
                self.assertEqual(world.tunes(), [0, -5, 0])  # ... but rolled back
                self.assert_rolled_back(world, ctx)

    def test_run_file_write_failure_rolls_back(self):
        world = FakeWorld({0: 3.0, -5: 3.5})
        real = measure_nice_knob._write_atomic
        def write(path, text):
            if path.name == "nice--5-run-2.json":
                raise OSError("read-only file system")
            return real(path, text)
        with mock.patch.object(measure_nice_knob, "_write_atomic", write):
            with self.assertRaises(MeasurementError):
                self._run(world)
        self.assertEqual(world.tunes(), [0, -5, 0])
        self.assert_rolled_back(world)

    def test_rollback_failure_is_reported_and_load_still_cleaned_up(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        self._bench_failing_on(world, -5, OSError("bench crashed"))
        original = world.tune
        def tune(v):
            if world.tunes() == [0, -5]:  # the rollback
                world.events.append(("tune", v))
                raise RuntimeError("systemctl hung")
            return original(v)
        world.tune = tune
        with self.assertRaises(MeasurementError) as ctx:
            self._run(world)
        self.assertIn("bench crashed", str(ctx.exception))
        self.assertIn("systemctl hung", ctx.exception.rollback_error)
        self.assertFalse(ctx.exception.rolled_back)
        self.assertEqual(world.running_loads, set())
        self.assertEqual(world.tunes(), [0, -5, 0])

    def test_interrupt_during_rollback_is_reported_not_swallowed_silently(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        self._bench_failing_on(world, -5, KeyboardInterrupt())
        original = world.tune
        def tune(v):
            if world.tunes() == [0, -5]:
                world.events.append(("tune", v))
                raise KeyboardInterrupt()
            return original(v)
        world.tune = tune
        with self.assertRaises(KeyboardInterrupt) as ctx:
            self._run(world)
        self.assertIn("KeyboardInterrupt", ctx.exception.rollback_error)
        self.assertEqual(world.running_loads, set())

    # -- repeated / crashed-then-repeated runs ------------------------------
    def test_second_run_into_the_same_out_dir_is_refused_before_tuning(self):
        first = FakeWorld({0: 3.0, -5: 3.3})
        self._run(first)
        before = {p.name: p.read_text() for p in self.out.iterdir()}
        second = FakeWorld({0: 3.0, -5: 2.0})
        with self.assertRaises(MeasurementError) as ctx:
            self._run(second)
        self.assertIn("not empty", str(ctx.exception))
        self.assertEqual(second.events, [])
        self.assertEqual({p.name: p.read_text() for p in self.out.iterdir()}, before)

    def test_rerun_after_a_crash_needs_a_fresh_dir_and_then_succeeds(self):
        crashed = FakeWorld({0: 3.0, -5: 3.3})
        self._bench_failing_on(crashed, -5, KeyboardInterrupt(), run=2)
        with self.assertRaises(KeyboardInterrupt):
            self._run(crashed)
        # Halfway: baseline run files exist, no completion marker.
        self.assertTrue((self.out / "nice-0-run-3.json").exists())
        self.assertFalse((self.out / "summary.json").exists())
        with self.assertRaises(MeasurementError):
            self._run(FakeWorld({0: 3.0, -5: 3.3}))
        fresh = self.tmp / "out2"
        rerun = FakeWorld({0: 3.0, -5: 3.4})
        summary = self._run(rerun, out=fresh)
        self.assertTrue(summary["verdict"]["keep"])
        self.assertTrue((fresh / "summary.json").exists())

    def test_out_path_that_is_a_file_is_refused(self):
        self.out.write_text("x")
        world = FakeWorld({0: 3.0, -5: 3.3})
        with self.assertRaises(MeasurementError):
            self._run(world)
        self.assertEqual(world.events, [])


class RealProcessCleanupTests(unittest.TestCase):
    """The subprocess load helpers against real processes."""

    @staticmethod
    def _alive(pid):
        try:
            stat = Path(f"/proc/{pid}/stat").read_bytes()
        except FileNotFoundError:
            return False
        return stat.rsplit(b")", 1)[1].split()[0] not in (b"Z", b"X")

    def test_stop_process_kills_the_group_and_reaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / "child.pid"
            proc = subprocess.Popen(
                ["bash", "-c", f"sleep 60 & echo $! > {pidfile}; wait"],
                start_new_session=True)
            deadline = time.monotonic() + 10
            while not pidfile.exists() or not pidfile.read_text().strip():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.05)
            child = int(pidfile.read_text())
            stop_process(proc, grace=5)
            self.assertIsNotNone(proc.returncode)  # reaped
            deadline = time.monotonic() + 5
            while self._alive(child) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(self._alive(child), "grandchild of the load survived")

    def test_stop_process_escalates_to_sigkill(self):
        proc = subprocess.Popen(
            [sys.executable, "-c",
             "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
             "print('ready', flush=True); time.sleep(60)"],
            stdout=subprocess.PIPE, start_new_session=True)
        self.addCleanup(proc.stdout.close)
        proc.stdout.readline()
        stop_process(proc, grace=0.3)
        self.assertEqual(proc.returncode, -signal.SIGKILL)

    def test_stop_process_is_idempotent(self):
        proc = subprocess.Popen(["true"], start_new_session=True)
        proc.wait()
        stop_process(proc)
        stop_process(proc)
        self.assertEqual(proc.returncode, 0)

    def test_load_wait_timeout_kills_the_real_load(self):
        start, wait, stop = measure_nice_knob._subprocess_load(
            "sleep 60", "tests/test_benchmark.py", ROOT, timeout=0.2)
        handles = []
        def load_start():
            handles.append(start())
            return handles[-1]
        tunes = []
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(MeasurementError):
                run_measurement(url="http://x", nice_values=[0, -5], runs=1,
                                out_dir=Path(tmp) / "out", pytest_file="tests/test_benchmark.py",
                                tune=lambda v: (tunes.append(v), (0, ""))[1],
                                bench=lambda label: (0, json.dumps(bench_doc(3.0))),
                                load_start=load_start, load_wait=wait, load_stop=stop,
                                load_cwd=ROOT)
        self.assertEqual(len(handles), 1)
        self.assertIsNotNone(handles[0].returncode)
        self.assertEqual(tunes, [0, 0])


class CliTests(unittest.TestCase):
    """End-to-end through main() with fake tune/bench/load commands."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmpdir = Path(tmp.name)
        self.state = self.tmpdir / "state"
        self.state.mkdir()
        self.bin = self.tmpdir / "bin"
        self.bin.mkdir()
        self.out = self.tmpdir / "out"
        # fake-tune records every call; FAKE_FAIL_NICE makes that value fail.
        (self.bin / "fake-tune").write_text(
            "#!/usr/bin/env bash\n"
            'v="${2#NICE=}"\n'
            'echo "$v" >> "$FAKE_STATE/tunes"\n'
            'if [[ "${FAKE_FAIL_NICE:-x}" == "$v" ]]; then echo "refused" >&2; exit 1; fi\n'
            'echo "$v" > "$FAKE_STATE/nice"\n'
            'echo "tuned: $2"\n')
        (self.bin / "fake-bench").write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys, time\n"
            "state = os.environ['FAKE_STATE']\n"
            "nice = int(open(state + '/nice').read())\n"
            "if os.environ.get('FAKE_BENCH_SLEEP'):\n"
            "    open(state + '/bench-started', 'w').close()\n"
            "    time.sleep(float(os.environ['FAKE_BENCH_SLEEP']))\n"
            "out = {0: 3.0, -5: 3.4}[nice]\n"
            "print(json.dumps({'summary': {'all': {\n"
            "    'output_tokens_per_second': out, 'prompt_tokens_per_second': 5.0,\n"
            "    'wall_seconds': 40.0, 'failed': 0}},\n"
            "    'memory': {'after': {'mem_available_mib': 4000,\n"
            "                          'llama_server_rss_mib': 4800}}}))\n")
        for f in (self.bin / "fake-tune", self.bin / "fake-bench"):
            f.chmod(0o755)

    def _cmd(self, *extra, load_cmd="true", check_cmd="true"):
        return [sys.executable, str(MEASURE_SCRIPT), "--url", "http://127.0.0.1:8080",
                "--out", str(self.out), "--tune-cmd", str(self.bin / "fake-tune"),
                "--bench-cmd", str(self.bin / "fake-bench"), "--load-cmd", load_cmd,
                "--check-cmd", check_cmd, *extra]

    def _env(self, **extra):
        return {**os.environ, "FAKE_STATE": str(self.state), **extra}

    def _tunes(self):
        path = self.state / "tunes"
        return path.read_text().split() if path.exists() else []

    def test_cli_runs_the_measurement_and_prints_the_report(self):
        result = subprocess.run(self._cmd(), capture_output=True, text=True, timeout=60,
                                env=self._env())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("+13.3 %", result.stdout)
        self.assertIn("keep NICE=-5", result.stdout)
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertTrue(summary["verdict"]["keep"])
        self.assertEqual(summary["verdict"]["winner_nice"], -5)
        self.assertEqual((self.state / "nice").read_text().strip(), "-5")
        self.assertTrue((self.out / "report.md").exists())

    def test_cli_missing_pytest_file_exits_1_without_tuning(self):
        result = subprocess.run(self._cmd("--pytest-file", "tests/nope_986.py"),
                                capture_output=True, text=True, timeout=60, env=self._env())
        self.assertEqual(result.returncode, 1)
        self.assertIn("does not exist", result.stderr)
        self.assertEqual(self._tunes(), [])

    def test_cli_failed_load_exits_1_and_restores_nice_0(self):
        result = subprocess.run(self._cmd(load_cmd="false"), capture_output=True, text=True,
                                timeout=60, env=self._env())
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("concurrent pytest load", result.stderr)
        self.assertIn("rolled back to NICE=0", result.stderr)
        self.assertEqual((self.state / "nice").read_text().strip(), "0")
        self.assertFalse((self.out / "summary.json").exists())

    def test_cli_failed_rollback_exits_2(self):
        # NICE=0 always refused: the baseline tune fails and so does the rollback.
        result = subprocess.run(self._cmd(), capture_output=True, text=True, timeout=60,
                                env=self._env(FAKE_FAIL_NICE="0"))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("ROLLBACK FAILED", result.stderr)
        self.assertEqual(self._tunes(), ["0", "0"])

    def test_cli_second_run_into_same_out_dir_exits_1_without_tuning(self):
        first = subprocess.run(self._cmd(), capture_output=True, text=True, timeout=60,
                               env=self._env())
        self.assertEqual(first.returncode, 0, first.stderr)
        tunes_after_first = self._tunes()
        second = subprocess.run(self._cmd(), capture_output=True, text=True, timeout=60,
                                env=self._env())
        self.assertEqual(second.returncode, 1)
        self.assertIn("not empty", second.stderr)
        self.assertEqual(self._tunes(), tunes_after_first)

    def test_cli_sigterm_stops_the_load_and_restores_nice_0(self):
        pidfile = self.tmpdir / "load.pid"
        load_cmd = f"bash -c 'echo $$ > {pidfile}; exec sleep 60'"
        proc = subprocess.Popen(self._cmd(load_cmd=load_cmd), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True,
                                env=self._env(FAKE_BENCH_SLEEP="30"))
        try:
            deadline = time.monotonic() + 20
            while not ((self.state / "bench-started").exists() and pidfile.exists()
                       and pidfile.read_text().strip()):
                self.assertLess(time.monotonic(), deadline, "bench never started")
                time.sleep(0.05)
            load_pid = int(pidfile.read_text())
            proc.send_signal(signal.SIGTERM)
            _, stderr = proc.communicate(timeout=60)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        self.assertEqual(proc.returncode, 130, stderr)
        self.assertIn("interrupted", stderr)
        self.assertEqual(self._tunes(), ["0", "0"])
        self.assertEqual((self.state / "nice").read_text().strip(), "0")
        self.assertFalse(RealProcessCleanupTests._alive(load_pid), "load survived SIGTERM")
        self.assertFalse((self.out / "summary.json").exists())

if __name__ == "__main__":
    unittest.main()
