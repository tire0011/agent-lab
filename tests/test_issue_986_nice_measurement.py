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
+10 % keeps, +9.9 % reverts, any regression - prompt tok/s, failed prompts,
less available memory, higher RSS - reverts, missing values are unknown,
not regressions); the report table; and the full orchestration with fake
tune/bench/load callables (tune order, 3 runs per setting, the load started
before and awaited after every bench, the winner applied at the end, all
output files written), plus one end-to-end CLI run with fake commands.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.nice_knob_bench import (  # noqa: E402
    RunSample,
    SettingSummary,
    render_markdown_report,
    ten_percent_rule,
)
from scripts.measure_nice_knob import run_measurement  # noqa: E402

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

    def test_exactly_ten_percent_keeps(self):
        verdict = ten_percent_rule(self.baseline(3.0), self.candidate(3.3))
        self.assertAlmostEqual(verdict.gen_improvement, 0.10)
        self.assertTrue(verdict.keep)
        self.assertEqual(verdict.winner_nice, -5)
        self.assertEqual(verdict.regressions, [])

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

    def tune(self, value):
        self.events.append(("tune", value))
        self.applied = value
        return 0, f"tuned: NICE={value}"

    def bench(self, label):
        self.events.append(("bench", label))
        return 0, json.dumps(bench_doc(self.out_by_nice[self.applied],
                                       prompt_tps=self.prompt_tps))

    def load_start(self):
        self.events.append(("load_start",))
        return len(self.events)

    def load_wait(self, handle):
        self.events.append(("load_wait", handle))
        return 0


class RunMeasurementTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "out"

    def _run(self, world):
        return run_measurement(url="http://127.0.0.1:8080", nice_values=[0, -5], runs=3,
                               out_dir=self.out, pytest_file="tests/test_benchmark.py",
                               tune=world.tune, bench=world.bench,
                               load_start=world.load_start, load_wait=world.load_wait)

    def test_measures_both_settings_and_reverts_below_ten_percent(self):
        world = FakeWorld({0: 3.0, -5: 3.2})  # +6.7 %: revert
        summary = self._run(world)
        # Tune order: baseline, candidate, then the winner (back to 0).
        self.assertEqual([e for e in world.events if e[0] == "tune"],
                         [("tune", 0), ("tune", -5), ("tune", 0)])
        # Every bench is wrapped in load_start ... load_wait, 3 per setting.
        kinds = [e[0] for e in world.events]
        self.assertEqual(kinds.count("bench"), 6)
        self.assertEqual(kinds.count("load_start"), 6)
        self.assertEqual(kinds.count("load_wait"), 6)
        for i, event in enumerate(world.events):
            if event[0] == "bench":
                self.assertEqual(world.events[i - 1][0], "load_start")
                self.assertEqual(world.events[i + 1][0], "load_wait")
        verdict = summary["verdict"]
        self.assertFalse(verdict["keep"])
        self.assertEqual(verdict["winner_nice"], 0)
        self.assertAlmostEqual(verdict["gen_improvement"], (3.2 - 3.0) / 3.0)
        self.assertEqual(len(summary["settings"]), 2)
        self.assertAlmostEqual(summary["settings"][1]["output_tokens_per_second"]["mean"], 3.2)

    def test_keeps_the_candidate_at_ten_percent_or_more(self):
        world = FakeWorld({0: 3.0, -5: 3.3})  # exactly +10 %: keep, no final tune
        summary = self._run(world)
        self.assertEqual([e for e in world.events if e[0] == "tune"],
                         [("tune", 0), ("tune", -5)])
        self.assertTrue(summary["verdict"]["keep"])
        self.assertEqual(summary["verdict"]["winner_nice"], -5)

    def test_writes_run_files_summary_and_report(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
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

    def test_refused_tune_aborts(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        world.tune = lambda value: (2, "refused: NICE must be -5..0")
        with self.assertRaises(RuntimeError):
            self._run(world)

    def test_bench_without_output_aborts(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        world.bench = lambda label: (1, "")
        with self.assertRaises(RuntimeError):
            self._run(world)


class CliTests(unittest.TestCase):
    """End-to-end through main() with fake tune/bench/load commands."""

    def test_cli_runs_the_measurement_and_prints_the_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            state = tmpdir / "state"
            state.mkdir()
            bin_dir = tmpdir / "bin"
            bin_dir.mkdir()
            (bin_dir / "fake-tune").write_text(
                "#!/usr/bin/env bash\n"
                'echo "${2#NICE=}" > "$FAKE_STATE/nice"\n'
                'echo "tuned: $2"\n')
            (bin_dir / "fake-bench").write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "out = {0: 3.0, -5: 3.4}[int(open(os.environ['FAKE_STATE'] + '/nice').read())]\n"
                "print(json.dumps({'summary': {'all': {\n"
                "    'output_tokens_per_second': out, 'prompt_tokens_per_second': 5.0,\n"
                "    'wall_seconds': 40.0, 'failed': 0}},\n"
                "    'memory': {'after': {'mem_available_mib': 4000,\n"
                "                          'llama_server_rss_mib': 4800}}}))\n")
            for f in (bin_dir / "fake-tune", bin_dir / "fake-bench"):
                f.chmod(0o755)
            out = tmpdir / "out"
            env = {**os.environ, "FAKE_STATE": str(state)}
            result = subprocess.run(
                [sys.executable, str(MEASURE_SCRIPT), "--url", "http://127.0.0.1:8080",
                 "--out", str(out), "--tune-cmd", str(bin_dir / "fake-tune"),
                 "--bench-cmd", str(bin_dir / "fake-bench"), "--load-cmd", "true"],
                capture_output=True, text=True, timeout=60, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("+13.3 %", result.stdout)
            self.assertIn("keep NICE=-5", result.stdout)
            summary = json.loads((out / "summary.json").read_text())
            self.assertTrue(summary["verdict"]["keep"])
            self.assertEqual(summary["verdict"]["winner_nice"], -5)
            self.assertEqual((state / "nice").read_text().strip(), "-5")
            self.assertTrue((out / "report.md").exists())


if __name__ == "__main__":
    unittest.main()
