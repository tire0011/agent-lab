"""Process-group cleanup and error handling regressions for #997."""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import measure_nice_knob  # noqa: E402
from scripts.measure_nice_knob import (  # noqa: E402
    SAFE_NICE,
    MeasurementError,
    run_measurement,
    stop_process,
)
from tests.test_issue_986_nice_measurement import FakeWorld  # noqa: E402


class StopProcessGroupTests(unittest.TestCase):
    """stop_process must signal the group even if the leader already exited."""

    def _start_group(self, *, leader_exits=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pidfile = Path(tmp.name) / "child.pid"
        child_script = """
import os
import signal
import sys
import time
from pathlib import Path

signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(60)
"""
        proc = subprocess.Popen(
            ["bash", "-c",
             '"$1" -c "$2" "$3" & ' + ("exit 0" if leader_exits else "wait"),
             "bash", sys.executable, child_script, str(pidfile)],
            start_new_session=True,
        )
        self.addCleanup(stop_process, proc, grace=0)
        deadline = time.monotonic() + 5
        while not pidfile.exists() or not pidfile.read_text():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        return proc, int(pidfile.read_text())

    def _assert_child_exited(self, child):
        try:
            stat = Path(f"/proc/{child}/stat").read_bytes()
        except FileNotFoundError:
            return
        self.assertIn(stat.rsplit(b")", 1)[1].split()[0], (b"Z", b"X"))

    def test_kills_children_that_outlived_the_main_process(self):
        proc, child = self._start_group(leader_exits=True)
        self.assertEqual(proc.wait(timeout=5), 0)
        stop_process(proc, grace=0.1)
        self._assert_child_exited(child)
        stop_process(proc, grace=0.1)

    def test_escalates_when_leader_exits_during_grace(self):
        proc, child = self._start_group()
        self.assertIsNone(proc.poll())
        stop_process(proc, grace=0.1)
        self.assertEqual(proc.returncode, -signal.SIGTERM)
        self._assert_child_exited(child)

    def test_interrupt_during_grace_kills_group_and_propagates(self):
        proc, child = self._start_group()
        real_sleep = time.sleep
        with patch.object(measure_nice_knob.time, "sleep") as sleep:
            def interrupt_once(delay):
                if sleep.call_count == 1:
                    raise KeyboardInterrupt
                real_sleep(delay)
            sleep.side_effect = interrupt_once
            with self.assertRaises(KeyboardInterrupt):
                stop_process(proc)
        self.assertIsNotNone(proc.returncode)
        self._assert_child_exited(child)

    def test_signalling_permission_error_propagates(self):
        proc = subprocess.Popen(["true"], start_new_session=True)
        proc.wait(timeout=5)
        for denied_signal in (signal.SIGTERM, 0, signal.SIGKILL):
            with self.subTest(denied_signal=denied_signal):
                def killpg(pgid, sig):
                    self.assertEqual(pgid, proc.pid)
                    if sig == denied_signal:
                        raise PermissionError("group access denied")
                with patch.object(measure_nice_knob.os, "killpg", side_effect=killpg), \
                     patch.object(measure_nice_knob, "_group_has_live_members", return_value=True):
                    with self.assertRaisesRegex(PermissionError, "group access denied"):
                        stop_process(proc, grace=0)

    def test_live_group_after_kill_deadline_is_an_error(self):
        proc = subprocess.Popen(["true"], start_new_session=True)
        proc.wait(timeout=5)
        with patch.object(measure_nice_knob.os, "killpg") as killpg, \
             patch.object(measure_nice_knob, "_group_has_live_members", return_value=True), \
             patch.object(measure_nice_knob.time, "monotonic", side_effect=[0, 0, 0, 5]):
            with self.assertRaisesRegex(MeasurementError, "live processes remain"):
                stop_process(proc, grace=0)
        killpg.assert_any_call(proc.pid, signal.SIGKILL)

    def test_reaps_an_exited_leader_without_children_without_waiting(self):
        proc = subprocess.Popen(["true"], start_new_session=True)
        proc.wait()
        started = time.monotonic()
        stop_process(proc)  # no group left: must not sleep the grace period
        stop_process(proc)  # idempotent
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(proc.returncode, 0)


class LoadStopErrorTests(unittest.TestCase):
    """A load_stop failure must not mask the run's own error (#997)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.out = self.tmp / "out"

    def _call(self, world, *, out=None):
        """Run the measurement; returns (summary or exception, captured stderr)."""
        stderr = io.StringIO()
        try:
            with contextlib.redirect_stderr(stderr):
                summary = run_measurement(url="http://x", nice_values=[0, -5], runs=3,
                                          out_dir=out or self.out,
                                          pytest_file="tests/test_benchmark.py",
                                          tune=world.tune, bench=world.bench,
                                          load_start=world.load_start, load_wait=world.load_wait,
                                          load_stop=world.load_stop, load_cwd=ROOT)
        except BaseException as exc:  # noqa: BLE001 - the outcome is asserted by the caller
            return exc, stderr.getvalue()
        return summary, stderr.getvalue()

    def _failing_bench(self, world, nice, exc, run=2):
        original = world.bench
        def bench(label):
            if label == f"nice={nice} run={run}":
                world.events.append(("bench", label))
                raise exc
            return original(label)
        world.bench = bench

    def _raising_load_stop(self, world, exc):
        def load_stop(handle):
            world.events.append(("load_stop", handle))
            world.running_loads.discard(handle)
            raise exc
        world.load_stop = load_stop

    def test_stop_error_does_not_mask_the_bench_error_and_rolls_back(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        self._failing_bench(world, 0, OSError("bench crashed"), run=1)
        self._raising_load_stop(world, RuntimeError("stop blew up"))
        result, stderr = self._call(world)
        # The reported root cause is the bench error, not the stop error.
        self.assertIsInstance(result, MeasurementError)
        self.assertIn("bench crashed", str(result))
        self.assertNotIn("stop blew up", str(result))
        # The stop error was logged separately.
        self.assertIn("stop blew up", stderr)
        # Rollback semantics are intact.
        self.assertEqual(world.tunes(), [0, SAFE_NICE])
        self.assertTrue(result.rolled_back)
        self.assertIsNone(result.rollback_error)
        self.assertEqual(world.running_loads, set())
        self.assertFalse((self.out / "summary.json").exists())

    def test_stop_error_does_not_mask_the_load_wait_error(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        def load_wait(handle):
            world.events.append(("load_wait", handle))
            raise subprocess.TimeoutExpired(["pytest"], 3600)
        world.load_wait = load_wait
        self._raising_load_stop(world, RuntimeError("stop blew up"))
        result, stderr = self._call(world)
        self.assertIsInstance(result, MeasurementError)
        self.assertIn("TimeoutExpired", str(result))
        self.assertNotIn("stop blew up", str(result))
        self.assertIn("stop blew up", stderr)
        self.assertEqual(world.tunes(), [0, SAFE_NICE])
        self.assertEqual(world.running_loads, set())

    def test_stop_error_on_a_successful_sample_aborts_and_rolls_back(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        self._raising_load_stop(world, RuntimeError("stop blew up"))
        result, _ = self._call(world)
        self.assertIsInstance(result, MeasurementError)
        self.assertIn("stop blew up", str(result))
        self.assertTrue(result.rolled_back)
        self.assertEqual(world.tunes(), [0, SAFE_NICE])
        self.assertEqual(list(self.out.iterdir()), [])

    def test_stop_error_does_not_mask_nonzero_returncodes(self):
        for load_rc, expected in ((7, "concurrent pytest load"), (0, "bench 'nice=0 run=1'")):
            with self.subTest(load_rc=load_rc):
                world = FakeWorld({0: 3.0, -5: 3.3})
                world.bench = lambda label: (8, "{}")
                world.load_wait = lambda handle: load_rc
                self._raising_load_stop(world, RuntimeError("stop blew up"))
                result, stderr = self._call(world)
                self.assertIsInstance(result, MeasurementError)
                self.assertIn(expected, str(result))
                self.assertIn(f"exit {load_rc or 8}", str(result))
                self.assertIn("stop blew up", stderr)
                self.assertTrue(result.rolled_back)

    def test_interrupt_during_cleanup_aborts_and_rolls_back(self):
        for bench_fails in (False, True):
            with self.subTest(bench_fails=bench_fails):
                world = FakeWorld({0: 3.0, -5: 3.3})
                if bench_fails:
                    self._failing_bench(world, 0, OSError("bench crashed"), run=1)
                self._raising_load_stop(world, KeyboardInterrupt("signal 15"))
                result, stderr = self._call(world)
                self.assertIsInstance(result, KeyboardInterrupt)
                self.assertIsNone(result.rollback_error)
                self.assertEqual(world.tunes(), [0, SAFE_NICE])
                self.assertEqual(list(self.out.iterdir()), [])
                if bench_fails:
                    self.assertIn("bench crashed", stderr)

    def test_clean_runs_record_a_null_load_stop_error(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        summary, stderr = self._call(world)
        self.assertIsInstance(summary, dict)
        self.assertTrue(summary["verdict"]["keep"])
        self.assertNotIn("warning", stderr)
        doc = json.loads((self.out / "nice--5-run-1.json").read_text())
        self.assertIsNone(doc["concurrent_pytest"]["load_stop_error"])


if __name__ == "__main__":
    unittest.main()
