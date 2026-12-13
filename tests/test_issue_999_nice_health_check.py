"""Post-switch health verification for the NICE measurement (#999).

Issue #999 (review follow-up for #997) requires the measurement harness to
switch NICE only through Nexus' own tune operation and to confirm after EVERY
switch that ``systemctl is-active llama-server`` is ``active`` and the health
endpoint answers before measuring - stopping and restoring NICE=0 when it
does not. ``scripts/measure_nice_knob.py`` implements this as the ``check``
callable / ``--check-cmd`` step that runs after every successful tune (each
NICE value and the final winner tune). A failed check is an operational
failure: no bench of that setting runs, no summary is written, and the
existing rollback path restores NICE=0.

Covered here: the check runs after every tune (and only there), before the
benches of that setting; a nonzero check after the baseline, the candidate or
the final winner tune aborts and rolls back to NICE=0; a raised check exception
is wrapped like any other post-tune failure; ``check=None`` keeps the old
behavior; and end-to-end CLI runs with a failing/passing ``--check-cmd``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.measure_nice_knob import (  # noqa: E402
    MeasurementError,
    run_measurement,
)
from tests.test_issue_986_nice_measurement import (  # noqa: E402
    CliTests,
    FakeWorld,
)


class PostSwitchCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "out"

    def _run(self, world, check):
        return run_measurement(url="http://x", nice_values=[0, -5], runs=3,
                               out_dir=self.out, pytest_file="tests/test_benchmark.py",
                               tune=world.tune, bench=world.bench,
                               load_start=world.load_start, load_wait=world.load_wait,
                               load_stop=world.load_stop, load_cwd=ROOT, check=check)

    def _recording_check(self, world, fail_on=None, fail_result=(1, "inactive")):
        calls = []
        def check(label):
            world.events.append(("check", label))
            calls.append(label)
            if fail_on is not None and label == fail_on:
                return fail_result
            return 0, "ok"
        return check, calls

    def test_check_runs_after_every_tune_before_the_benches_of_that_setting(self):
        world = FakeWorld({0: 3.0, -5: 3.3})  # exactly +10 %: revert, final tune back to 0
        check, calls = self._recording_check(world)
        summary = self._run(world, check)
        self.assertEqual(world.tunes(), [0, -5, 0])
        self.assertEqual(calls, ["after tune NICE=0", "after tune NICE=-5",
                                 "after tune NICE=0"])
        self.assertFalse(summary["verdict"]["keep"])
        # Every tune is immediately followed by its check, before any bench.
        kinds = [e[0] for e in world.events]
        for i, event in enumerate(world.events):
            if event[0] == "tune":
                self.assertEqual(kinds[i + 1], "check")
        self.assertLess(kinds.index("check"), kinds.index("bench"))

        self.assertEqual(summary["applied_nice"], 0)
        self.assertEqual(kinds.count("load_stop"), 6)
        report = (self.out / "report.md").read_text()
        self.assertIn("> +10 %", report)
        self.assertIn("revert to NICE=0", report)

    def test_candidate_crash_or_interrupt_cleans_up_before_verified_rollback(self):
        for error in (KeyboardInterrupt, RuntimeError):
            with self.subTest(error=error):
                self.out = self.out.parent / error.__name__
                world = FakeWorld({0: 3.0, -5: 3.4})
                check, calls = self._recording_check(world)
                bench = world.bench

                def fail_halfway(label):
                    if label == "nice=-5 run=2":
                        raise error()
                    return bench(label)

                world.bench = fail_halfway
                expected = KeyboardInterrupt if error is KeyboardInterrupt else MeasurementError
                with self.assertRaises(expected):
                    self._run(world, check)
                self.assertFalse(world.running_loads)
                self.assertEqual([e[0] for e in world.events[-3:]], ["load_stop", "tune", "check"])
                self.assertEqual(world.tunes(), [0, -5, 0])
                self.assertEqual(calls[-1], "after tune NICE=0")
                self.assertFalse((self.out / "summary.json").exists())
                with self.assertRaisesRegex(MeasurementError, "not empty"):
                    self._run(world, check)
                self.assertEqual(world.tunes(), [0, -5, 0])

    def test_no_check_after_a_winner_tune_that_is_already_applied(self):
        world = FakeWorld({0: 3.0, -5: 3.4})  # above +10 %: keep, no final tune
        check, calls = self._recording_check(world)
        summary = self._run(world, check)
        self.assertEqual(world.tunes(), [0, -5])
        self.assertEqual(calls, ["after tune NICE=0", "after tune NICE=-5"])
        self.assertTrue(summary["verdict"]["keep"])

    def test_failed_check_after_baseline_tune_aborts_before_any_bench_and_rolls_back(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        check, calls = self._recording_check(world, fail_on="after tune NICE=0",
                                              fail_result=(3, "inactive"))
        with self.assertRaises(MeasurementError) as ctx:
            self._run(world, check)
        self.assertIn("health check failed after tune NICE=0 (exit 3)", str(ctx.exception))
        self.assertIn("inactive", str(ctx.exception))
        self.assertEqual(calls, ["after tune NICE=0"] * 2)
        self.assertEqual(world.tunes(), [0, 0])  # rolled back to the safe baseline
        self.assertEqual([e for e in world.events if e[0] == "bench"], [])
        self.assertFalse((self.out / "summary.json").exists())
        self.assertFalse(ctx.exception.rolled_back)
        self.assertIn("rollback health verification failed", ctx.exception.rollback_error)

    def test_failed_check_after_candidate_tune_rolls_back(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        check, _ = self._recording_check(world, fail_on="after tune NICE=-5",
                                         fail_result=(1, "connection refused"))
        with self.assertRaises(MeasurementError) as ctx:
            self._run(world, check)
        self.assertIn("after tune NICE=-5", str(ctx.exception))
        self.assertIn("connection refused", str(ctx.exception))
        self.assertEqual(world.tunes(), [0, -5, 0])
        # Only the baseline benches ran; the candidate never measured.
        self.assertEqual([e[1] for e in world.events if e[0] == "bench"],
                         [f"nice=0 run={i}" for i in (1, 2, 3)])
        self.assertFalse((self.out / "summary.json").exists())
        self.assertTrue(ctx.exception.rolled_back)

    def test_failed_check_after_the_final_winner_tune_rolls_back(self):
        world = FakeWorld({0: 3.0, -5: 3.0})  # no gain: winner 0, final tune back to 0
        state = {"n": 0}
        def check(label):
            world.events.append(("check", label))
            state["n"] += 1
            return (1, "still starting") if state["n"] == 3 else (0, "ok")
        with self.assertRaises(MeasurementError) as ctx:
            self._run(world, check)
        self.assertIn("after tune NICE=0", str(ctx.exception))
        # baseline, candidate, failed winner tune, rollback tune.
        self.assertEqual(world.tunes(), [0, -5, 0, 0])
        self.assertFalse((self.out / "summary.json").exists())
        self.assertFalse((self.out / "report.md").exists())
        self.assertTrue(ctx.exception.rolled_back)

    def test_check_exception_is_wrapped_and_rolls_back(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        def check(label):
            raise OSError("curl exploded")
        with self.assertRaises(MeasurementError) as ctx:
            self._run(world, check)
        self.assertIn("OSError", str(ctx.exception))
        self.assertIn("curl exploded", str(ctx.exception))
        self.assertEqual(world.tunes(), [0, 0])
        self.assertFalse(ctx.exception.rolled_back)
        self.assertIn("curl exploded", ctx.exception.rollback_error)

    def test_check_none_keeps_the_pre_999_behavior(self):
        world = FakeWorld({0: 3.0, -5: 3.2})
        summary = self._run(world, None)
        self.assertEqual(world.tunes(), [0, -5, 0])
        self.assertFalse(summary["verdict"]["keep"])
        self.assertNotIn("check", [e[0] for e in world.events])


class CliHealthCheckTests(CliTests):
    """End-to-end through main() with a fake health check command."""

    def test_cli_unhealthy_rollback_exits_2(self):
        result = subprocess.run(self._cmd(check_cmd="false"), capture_output=True,
                                text=True, timeout=60, env=self._env())
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("health check failed after tune NICE=0", result.stderr)
        self.assertIn("rollback health verification failed", result.stderr)
        self.assertEqual((self.state / "nice").read_text().strip(), "0")
        self.assertEqual(self._tunes(), ["0", "0"])
        self.assertFalse((self.out / "summary.json").exists())

    def test_cli_check_receives_the_url_and_runs_after_every_tune(self):
        # A check command that fails unless {url} was substituted correctly.
        check_cmd = 'test "{url}/health" = "http://127.0.0.1:8080/health"'
        result = subprocess.run(self._cmd(check_cmd=check_cmd), capture_output=True,
                                text=True, timeout=60, env=self._env())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("keep NICE=-5", result.stdout)
        self.assertEqual((self.state / "nice").read_text().strip(), "-5")
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertTrue(summary["verdict"]["keep"])

    def test_cli_failing_check_on_the_second_switch_rolls_back(self):
        # Fails only when llama-server was tuned to NICE=-5.
        check_cmd = ('bash -c \'if grep -qx -- -5 "$FAKE_STATE/nice"; then '
                     'echo "not healthy" >&2; exit 1; fi\'')
        result = subprocess.run(self._cmd(check_cmd=check_cmd), capture_output=True,
                                text=True, timeout=60, env=self._env())
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("health check failed after tune NICE=-5", result.stderr)
        self.assertIn("not healthy", result.stderr)
        self.assertIn("rolled back to NICE=0", result.stderr)
        self.assertEqual(self._tunes(), ["0", "-5", "0"])
        self.assertFalse((self.out / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
