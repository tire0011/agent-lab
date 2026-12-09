"""Review follow-up for #986 (#997): harden ``scripts/measure_nice_knob.py``.

The review of PR #995 found two reliability gaps in the measurement harness,
both fixed here:

1. ``stop_process`` returned as soon as the main load process had exited,
   without signalling its process group - pytest children still running
   after a successful ``load_wait`` (or after a crash of the main process)
   were left behind. It now signals the whole group via ``os.killpg`` even
   when ``proc.poll() is not None`` and still reaps the main process.
2. ``_run_one`` let a ``load_stop`` exception raised in the ``finally``
   block replace the original bench/load error. The stop error is now
   caught, logged to stderr and recorded as ``load_stop_error`` in the
   run's ``concurrent_pytest`` metadata; the original error and the rollback
   to NICE=0 are preserved.

The third review point - running the measurement itself on the VM (three
runs each with NICE=0 and NICE=-5 under concurrent pytest) and posting
``report.md`` on #699 - needs the merged change plus VM access and is not
part of this repo change.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.measure_nice_knob import (  # noqa: E402
    SAFE_NICE,
    MeasurementError,
    run_measurement,
    stop_process,
)
from tests.test_issue_986_nice_measurement import FakeWorld  # noqa: E402


class StopProcessGroupTests(unittest.TestCase):
    """stop_process must signal the group even if the leader already exited."""

    @staticmethod
    def _alive(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    @staticmethod
    def _wait_dead(pid, timeout=5):
        deadline = time.monotonic() + timeout
        while StopProcessGroupTests._alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        return not StopProcessGroupTests._alive(pid)

    def test_kills_children_that_outlived_the_main_process(self):
        # bash backgrounds a sleep and exits immediately; the sleep stays in
        # bash's process group. The old stop_process returned early here and
        # the sleep survived.
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / "child.pid"
            proc = subprocess.Popen(
                ["bash", "-c", f"sleep 60 & echo $! > {pidfile}"],
                start_new_session=True)
            deadline = time.monotonic() + 10
            while not pidfile.exists() or not pidfile.read_text().strip():
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.05)
            child = int(pidfile.read_text())
            proc.wait(timeout=10)  # the main process is gone ...
            self.assertIsNotNone(proc.poll())
            self.assertTrue(self._alive(child), "test setup: child should be running")
            stop_process(proc, grace=5)
            self.assertIsNotNone(proc.returncode)  # still reaped
            self.assertTrue(self._wait_dead(child), "child of the exited load survived")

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
        self._failing_bench(world, -5, OSError("bench crashed"))
        self._raising_load_stop(world, RuntimeError("stop blew up"))
        result, stderr = self._call(world)
        # The reported root cause is the bench error, not the stop error.
        self.assertIsInstance(result, MeasurementError)
        self.assertIn("bench crashed", str(result))
        self.assertNotIn("stop blew up", str(result))
        # The stop error was logged separately.
        self.assertIn("stop blew up", stderr)
        # Rollback semantics are intact.
        self.assertEqual(world.tunes(), [0, -5, SAFE_NICE])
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

    def test_stop_error_on_a_successful_run_is_recorded_not_fatal(self):
        world = FakeWorld({0: 3.0, -5: 3.3})
        self._raising_load_stop(world, RuntimeError("stop blew up"))
        summary, stderr = self._call(world)
        # The measurement still completes and decides normally.
        self.assertIsInstance(summary, dict)
        self.assertTrue(summary["verdict"]["keep"])
        self.assertIn("stop blew up", stderr)
        self.assertEqual(world.running_loads, set())
        # Every run file records the stop error in its metadata.
        for value in ("0", "-5"):
            for i in (1, 2, 3):
                doc = json.loads((self.out / f"nice-{value}-run-{i}.json").read_text())
                self.assertEqual(doc["concurrent_pytest"]["returncode"], 0)
                self.assertIn("stop blew up", doc["concurrent_pytest"]["load_stop_error"])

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
