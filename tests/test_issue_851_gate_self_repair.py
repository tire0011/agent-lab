"""#851 (part 2a of #730): repeated timing-check host blocker detection and the
persisted switch-off state in modules/gate_self_repair.py.

Temp databases only; no network, no git, no paid calls.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from modules import gate_self_repair as gate
from modules.run_store import get_setting, init_db
from modules.timing_check import TIMING_SENSITIVE_PREFIX

ROOT = Path(__file__).resolve().parents[1]

TEST_A = "tests/test_a.py::test_budget"
TEST_B = "tests/test_b.py::test_clock"
HINT = "; hint: rerun with the local repair"


def timing_error(*test_ids: str, hint: str = HINT) -> str:
    return f"{TIMING_SENSITIVE_PREFIX}{', '.join(test_ids)}{hint}"


def add_experiment(
    conn,
    experiment_id: str,
    status: str,
    *,
    error: str | None = None,
    created_at: str = "2026-09-01T00:00:00+00:00",
    ended_at: str | None = None,
) -> None:
    conn.execute(
        """INSERT INTO experiments (id, goal, status, created_at, ended_at, error)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (experiment_id, f"goal of {experiment_id}", status, created_at, ended_at, error),
    )
    conn.commit()


class SignatureTests(unittest.TestCase):
    def test_non_timing_errors_have_no_signature(self) -> None:
        self.assertIsNone(gate.timing_failure_signature(None))
        self.assertIsNone(gate.timing_failure_signature(""))
        self.assertIsNone(gate.timing_failure_signature("some other failure"))
        # A fail-closed check is a needs_review review, not a failure.
        self.assertIsNone(
            gate.timing_failure_signature("timing check failed closed: error: no verdict")
        )

    def test_flagged_ids_are_the_signature(self) -> None:
        self.assertEqual(
            gate.timing_failure_signature(timing_error(TEST_A)), TEST_A
        )
        self.assertEqual(
            gate.timing_failure_signature(timing_error(TEST_A, TEST_B)), f"{TEST_A},{TEST_B}"
        )

    def test_order_hint_and_duplicates_are_normalized(self) -> None:
        self.assertEqual(
            gate.timing_failure_signature(timing_error(TEST_B, TEST_A, hint="; hint: other")),
            gate.timing_failure_signature(timing_error(TEST_A, TEST_B)),
        )
        self.assertEqual(
            gate.timing_failure_signature(timing_error(TEST_A, TEST_A)), TEST_A
        )

    def test_empty_flag_list_is_not_a_failure(self) -> None:
        self.assertIsNone(gate.timing_failure_signature(f"{TIMING_SENSITIVE_PREFIX}"))
        self.assertIsNone(gate.timing_failure_signature(f"{TIMING_SENSITIVE_PREFIX}; hint: x"))


class GateSelfRepairTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="nexus-851-")
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "db.sqlite")
        self.conn = init_db(self.db_path)
        self.addCleanup(self.conn.close)

    def add(self, experiment_id: str, status: str, **kwargs) -> None:
        add_experiment(self.conn, experiment_id, status, **kwargs)

    def add_finished(
        self, experiment_id: str, *, error: str | None, ended_at: str, status: str = "failed"
    ) -> None:
        self.add(experiment_id, status, error=error, created_at=ended_at, ended_at=ended_at)

    def add_three_identical(self, error: str | None = None) -> None:
        error = error if error is not None else timing_error(TEST_A)
        for index in range(1, 4):
            self.add_finished(
                f"exp{index}", error=error, ended_at=f"2026-09-01T00:00:0{index}+00:00"
            )


class DetectionTests(GateSelfRepairTestCase):
    def test_three_identical_failures_trigger(self) -> None:
        self.add_three_identical()
        detection = gate.detect_repeated_blocker(self.conn)
        self.assertTrue(detection.triggered)
        self.assertEqual(detection.signature, TEST_A)
        # Newest first.
        self.assertEqual(detection.experiment_ids, ("exp3", "exp2", "exp1"))
        self.assertEqual(detection.statuses, ("failed", "failed", "failed"))

    def test_same_failure_with_different_order_still_triggers(self) -> None:
        self.add_finished("e1", error=timing_error(TEST_A, TEST_B), ended_at="2026-09-01T00:00:01+00:00")
        self.add_finished("e2", error=timing_error(TEST_B, TEST_A, hint="; hint: other"), ended_at="2026-09-01T00:00:02+00:00")
        self.add_finished("e3", error=timing_error(TEST_A, TEST_B), ended_at="2026-09-01T00:00:03+00:00")
        detection = gate.detect_repeated_blocker(self.conn)
        self.assertTrue(detection.triggered)
        self.assertEqual(detection.signature, f"{TEST_A},{TEST_B}")

    def test_differing_failures_do_not_trigger(self) -> None:
        self.add_finished("e1", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:01+00:00")
        self.add_finished("e2", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:02+00:00")
        self.add_finished("e3", error=timing_error(TEST_B), ended_at="2026-09-01T00:00:03+00:00")
        detection = gate.detect_repeated_blocker(self.conn)
        self.assertFalse(detection.triggered)
        self.assertIsNone(detection.signature)
        # The scanned window is still reported.
        self.assertEqual(detection.experiment_ids, ("e3", "e2", "e1"))

    def test_non_timing_outcomes_do_not_trigger(self) -> None:
        self.add_finished("e1", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:01+00:00")
        self.add_finished("e2", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:02+00:00")
        # A fail-closed timing check (needs_review) is not a failure...
        self.add_finished(
            "e3", status="needs_review",
            error="timing check failed closed: these tests fail on this host without drift too",
            ended_at="2026-09-01T00:00:03+00:00",
        )
        self.assertFalse(gate.detect_repeated_blocker(self.conn).triggered)
        # ...and neither is a success or an unrelated error.
        self.add_finished("e4", status="succeeded", error=None, ended_at="2026-09-01T00:00:04+00:00")
        self.add_finished("e5", error="some other failure", ended_at="2026-09-01T00:00:05+00:00")
        self.assertFalse(gate.detect_repeated_blocker(self.conn).triggered)

    def test_fewer_than_three_finished_do_not_trigger(self) -> None:
        self.add_finished("e1", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:01+00:00")
        self.add_finished("e2", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:02+00:00")
        detection = gate.detect_repeated_blocker(self.conn)
        self.assertFalse(detection.triggered)
        self.assertEqual(detection.experiment_ids, ("e2", "e1"))

    def test_non_finished_experiments_are_ignored(self) -> None:
        # Two finished with the same failure plus one still running: only two
        # finished outcomes exist, so no trigger.
        self.add_finished("e1", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:01+00:00")
        self.add_finished("e2", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:02+00:00")
        self.add("e3", "verifying", error=timing_error(TEST_A), created_at="2026-09-01T00:00:03+00:00")
        self.assertFalse(gate.detect_repeated_blocker(self.conn).triggered)
        # A running experiment on top of three identical finished ones changes
        # nothing: the window is the last three *finished*.
        self.add("e4", "queued", error=timing_error(TEST_B), created_at="2026-09-01T00:00:04+00:00")
        self.add_finished("e5", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:05+00:00")
        detection = gate.detect_repeated_blocker(self.conn)
        self.assertTrue(detection.triggered)
        self.assertEqual(detection.experiment_ids, ("e5", "e2", "e1"))

    def test_only_the_last_three_finished_count(self) -> None:
        # An older, different failure is outside the window.
        self.add_finished("old", error=timing_error(TEST_B), ended_at="2026-08-31T00:00:00+00:00")
        self.add_three_identical()
        self.assertTrue(gate.detect_repeated_blocker(self.conn).triggered)
        # A newer, different failure breaks the run of three.
        self.add_finished("new", error=timing_error(TEST_B), ended_at="2026-09-02T00:00:00+00:00")
        self.assertFalse(gate.detect_repeated_blocker(self.conn).triggered)

    def test_window_is_configurable(self) -> None:
        self.add_finished("e1", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:01+00:00")
        self.add_finished("e2", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:02+00:00")
        self.assertTrue(gate.detect_repeated_blocker(self.conn, window=2).triggered)
        self.assertFalse(gate.detect_repeated_blocker(self.conn, window=4).triggered)


class PersistenceTests(GateSelfRepairTestCase):
    NOW = "2026-09-01T12:00:00+00:00"

    def test_trigger_persists_the_switch_off_state(self) -> None:
        self.add_three_identical()
        result = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(result.triggered)
        self.assertEqual(result.signature, TEST_A)
        self.assertEqual(result.experiment_ids, ("exp3", "exp2", "exp1"))
        self.assertTrue(result.switched_off)
        self.assertTrue(result.changed)

        self.assertTrue(gate.is_switched_off(self.conn))
        state = gate.read_switch_off_state(self.conn)
        self.assertIsNotNone(state)
        self.assertEqual(state["switched_off"], True)
        self.assertEqual(state["signature"], TEST_A)
        self.assertEqual(state["experiment_ids"], ["exp3", "exp2", "exp1"])
        self.assertEqual(state["detected_at"], self.NOW)
        # The raw setting row carries the same JSON record and timestamp.
        row = self.conn.execute(
            "SELECT value, updated_at FROM service_settings WHERE key = ?", (gate.SETTING_KEY,)
        ).fetchone()
        self.assertEqual(json.loads(row[0]), state)
        self.assertEqual(row[1], self.NOW)

    def test_state_persists_across_connections_and_processes(self) -> None:
        self.add_three_identical()
        gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.conn.close()

        # A second connection (another instance) sees the state.
        other = init_db(self.db_path)
        try:
            self.assertTrue(gate.is_switched_off(other))
        finally:
            other.close()

        # A separate process sees it too.
        code = (
            "import sys\n"
            "from modules.run_store import init_db\n"
            "from modules.gate_self_repair import is_switched_off\n"
            "conn = init_db(sys.argv[1])\n"
            "try:\n"
            "    print('off' if is_switched_off(conn) else 'on')\n"
            "finally:\n"
            "    conn.close()\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code, self.db_path],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "off")

    def test_no_trigger_leaves_no_state(self) -> None:
        self.add_finished("e1", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:01+00:00")
        result = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertFalse(result.triggered)
        self.assertFalse(result.switched_off)
        self.assertFalse(result.changed)
        self.assertFalse(gate.is_switched_off(self.conn))
        self.assertIsNone(get_setting(self.conn, gate.SETTING_KEY))

    def test_repeated_call_is_idempotent_while_triggered(self) -> None:
        self.add_three_identical()
        first = gate.check_and_persist_conn(self.conn, now=self.NOW)
        second = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(first.changed)
        self.assertTrue(second.triggered)
        self.assertTrue(second.switched_off)
        self.assertFalse(second.changed)
        self.assertTrue(gate.is_switched_off(self.conn))

    def test_reset_when_the_window_no_longer_repeats(self) -> None:
        self.add_three_identical()
        gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(gate.is_switched_off(self.conn))

        # A newer, differently-failing finished experiment ends the run of three.
        self.add_finished("e4", error=timing_error(TEST_B), ended_at="2026-09-01T00:00:04+00:00")
        result = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertFalse(result.triggered)
        self.assertFalse(result.switched_off)
        self.assertTrue(result.changed)
        self.assertFalse(gate.is_switched_off(self.conn))
        self.assertIsNone(get_setting(self.conn, gate.SETTING_KEY))

        # A non-trigger after the reset changes nothing.
        again = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertFalse(again.changed)

    def test_explicit_clear_switch_off(self) -> None:
        self.add_three_identical()
        gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(gate.clear_switch_off(self.conn))
        self.assertFalse(gate.is_switched_off(self.conn))
        self.assertFalse(gate.clear_switch_off(self.conn))

    def test_corrupt_setting_counts_as_not_switched_off_and_is_overwritten(self) -> None:
        self.conn.execute(
            "INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)",
            (gate.SETTING_KEY, "not json", self.NOW),
        )
        self.conn.commit()
        self.assertFalse(gate.is_switched_off(self.conn))
        self.assertIsNone(gate.read_switch_off_state(self.conn))

        # A non-trigger keeps the corrupt row untouched (it is not "on").
        self.add_finished("e1", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:01+00:00")
        result = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertFalse(result.changed)

        # A trigger overwrites it with a valid record.
        self.add_three_identical()
        result = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(result.triggered)
        self.assertTrue(gate.is_switched_off(self.conn))
        self.assertEqual(gate.read_switch_off_state(self.conn)["signature"], TEST_A)

    def test_db_path_entry_points(self) -> None:
        self.add_three_identical()
        result = gate.check_and_persist(self.db_path, now=self.NOW)
        self.assertTrue(result.triggered)
        self.assertTrue(result.switched_off)
        self.assertTrue(gate.is_switched_off_at(self.db_path))

        # Fresh database: nothing finished, nothing switched off.
        empty = str(Path(self.tmp.name) / "empty.sqlite")
        result = gate.check_and_persist(empty, now=self.NOW)
        self.assertFalse(result.triggered)
        self.assertFalse(gate.is_switched_off_at(empty))


if __name__ == "__main__":
    unittest.main()
