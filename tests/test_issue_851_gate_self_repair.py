"""#851 (part 2a of #730): repeated timing-check host blocker detection and the
persisted switch-off state in modules/gate_self_repair.py.

Covers the merge-blocking review findings: status-``failed`` requirement,
unambiguous node-id signatures, one write transaction for scan+read+update,
single-DELETE clear, retry idempotence with accurate ``changed``, strict record
validation, and positive-window validation - plus interruption, crash,
failure-halfway, repeated execution, and concurrent/out-of-order scans.

Temp databases only; no network, no git, no paid calls.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from modules import gate_self_repair as gate
from modules.run_store import get_setting, init_db
from modules.timing_check import TIMING_SENSITIVE_PREFIX

ROOT = Path(__file__).resolve().parents[1]

TEST_A = "tests/test_a.py::test_budget"
TEST_B = "tests/test_b.py::test_clock"
SEMI_1 = "tests/test_clock.py::test_clock[slow;1]"
SEMI_2 = "tests/test_clock.py::test_clock[slow;2]"
COMMA_PARAM = "tests/test_clock.py::test_clock[slow,1]"
HINT = "; hint: rerun with the local repair"


def sig(*test_ids: str) -> str:
    """The expected signature format: JSON array of the sorted complete node ids."""
    return json.dumps(sorted(set(test_ids)), separators=(",", ":"))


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
        self.assertEqual(gate.timing_failure_signature(timing_error(TEST_A)), sig(TEST_A))
        self.assertEqual(
            gate.timing_failure_signature(timing_error(TEST_A, TEST_B)), sig(TEST_A, TEST_B)
        )

    def test_order_hint_and_duplicates_are_normalized(self) -> None:
        self.assertEqual(
            gate.timing_failure_signature(timing_error(TEST_B, TEST_A, hint="; hint: other")),
            gate.timing_failure_signature(timing_error(TEST_A, TEST_B)),
        )
        self.assertEqual(
            gate.timing_failure_signature(timing_error(TEST_A, TEST_A)), sig(TEST_A)
        )

    def test_empty_flag_list_is_not_a_failure(self) -> None:
        self.assertIsNone(gate.timing_failure_signature(f"{TIMING_SENSITIVE_PREFIX}"))
        self.assertIsNone(gate.timing_failure_signature(f"{TIMING_SENSITIVE_PREFIX}; hint: x"))

    def test_semicolon_in_parameter_id_keeps_node_ids_distinct(self) -> None:
        # Review finding 2: splitting at the first semicolon collapsed
        # test_clock[slow;1] and test_clock[slow;2] onto one signature.
        self.assertEqual(gate.timing_failure_signature(timing_error(SEMI_1)), sig(SEMI_1))
        self.assertEqual(gate.timing_failure_signature(timing_error(SEMI_2)), sig(SEMI_2))
        self.assertNotEqual(
            gate.timing_failure_signature(timing_error(SEMI_1)),
            gate.timing_failure_signature(timing_error(SEMI_2)),
        )

    def test_comma_in_parameter_id_is_not_a_separator(self) -> None:
        self.assertEqual(gate.timing_failure_signature(timing_error(COMMA_PARAM)), sig(COMMA_PARAM))

    def test_ambiguous_legacy_errors_give_no_signature(self) -> None:
        # An id containing the ", " joiner splits into unbalanced bracket
        # pieces: the id boundaries are unrecoverable, so count as none.
        self.assertIsNone(
            gate.timing_failure_signature(timing_error("tests/test_x.py::test_x[a, b]"))
        )
        # More than one hint marker: same ambiguity.
        self.assertIsNone(
            gate.timing_failure_signature(f"{TIMING_SENSITIVE_PREFIX}{TEST_A}; hint: one; hint: two")
        )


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
        self.assertEqual(detection.signature, sig(TEST_A))
        # Newest first.
        self.assertEqual(detection.experiment_ids, ("exp3", "exp2", "exp1"))
        self.assertEqual(detection.statuses, ("failed", "failed", "failed"))

    def test_same_failure_with_different_order_still_triggers(self) -> None:
        self.add_finished("e1", error=timing_error(TEST_A, TEST_B), ended_at="2026-09-01T00:00:01+00:00")
        self.add_finished("e2", error=timing_error(TEST_B, TEST_A, hint="; hint: other"), ended_at="2026-09-01T00:00:02+00:00")
        self.add_finished("e3", error=timing_error(TEST_A, TEST_B), ended_at="2026-09-01T00:00:03+00:00")
        detection = gate.detect_repeated_blocker(self.conn)
        self.assertTrue(detection.triggered)
        self.assertEqual(detection.signature, sig(TEST_A, TEST_B))

    def test_parameter_ids_with_semicolons_do_not_collapse(self) -> None:
        # The newest window mixes [slow;1] and [slow;2]: the old signature
        # truncated both at the semicolon and wrongly triggered; the complete
        # node ids stay distinct, so it must not.
        self.add_finished("e1", error=timing_error(SEMI_2), ended_at="2026-09-01T00:00:01+00:00")
        self.add_finished("e2", error=timing_error(SEMI_1), ended_at="2026-09-01T00:00:02+00:00")
        self.add_finished("e3", error=timing_error(SEMI_1), ended_at="2026-09-01T00:00:03+00:00")
        self.assertFalse(gate.detect_repeated_blocker(self.conn).triggered)
        # The two [slow;1] runs alone do trigger, with the complete node id.
        detection = gate.detect_repeated_blocker(self.conn, window=2)
        self.assertTrue(detection.triggered)
        self.assertEqual(detection.signature, sig(SEMI_1))
        self.assertEqual(detection.experiment_ids, ("e3", "e2"))

    def test_differing_failures_do_not_trigger(self) -> None:
        self.add_finished("e1", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:01+00:00")
        self.add_finished("e2", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:02+00:00")
        self.add_finished("e3", error=timing_error(TEST_B), ended_at="2026-09-01T00:00:03+00:00")
        detection = gate.detect_repeated_blocker(self.conn)
        self.assertFalse(detection.triggered)
        self.assertIsNone(detection.signature)
        # The scanned window is still reported.
        self.assertEqual(detection.experiment_ids, ("e3", "e2", "e1"))

    def test_needs_review_with_timing_prefix_breaks_the_streak(self) -> None:
        # Review finding 1: verification.py can move a timing failure to
        # needs_review when the GitHub diagnostics update raises, keeping the
        # timing prefix in the combined error. Status must be failed.
        combined = (
            f"{TIMING_SENSITIVE_PREFIX}{TEST_A}{HINT}; "
            "GitHub verification update failed: boom"
        )
        self.add_finished("e1", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:01+00:00")
        self.add_finished("e2", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:02+00:00")
        self.add_finished(
            "e3", status="needs_review", error=combined, ended_at="2026-09-01T00:00:03+00:00"
        )
        detection = gate.detect_repeated_blocker(self.conn)
        self.assertFalse(detection.triggered)
        # The needs_review row stays in the window and breaks the streak.
        self.assertEqual(detection.experiment_ids, ("e3", "e2", "e1"))
        self.assertEqual(detection.statuses, ("needs_review", "failed", "failed"))

    def test_other_terminal_statuses_break_the_streak(self) -> None:
        for status in ("succeeded", "timed_out", "cancelled", "interrupted", "rejected"):
            with self.subTest(status=status):
                with tempfile.TemporaryDirectory(prefix="nexus-851-status-") as tmp:
                    conn = init_db(str(Path(tmp) / "db.sqlite"))
                    try:
                        add_experiment(conn, "e1", "failed", error=timing_error(TEST_A),
                                       created_at="2026-09-01T00:00:01+00:00",
                                       ended_at="2026-09-01T00:00:01+00:00")
                        add_experiment(conn, "e2", "failed", error=timing_error(TEST_A),
                                       created_at="2026-09-01T00:00:02+00:00",
                                       ended_at="2026-09-01T00:00:02+00:00")
                        add_experiment(conn, "e3", status, error=timing_error(TEST_A),
                                       created_at="2026-09-01T00:00:03+00:00",
                                       ended_at="2026-09-01T00:00:03+00:00")
                        detection = gate.detect_repeated_blocker(conn)
                        self.assertFalse(detection.triggered)
                        self.assertEqual(detection.experiment_ids, ("e3", "e2", "e1"))
                    finally:
                        conn.close()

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
        # ...and neither is an unrelated error on a failed run.
        self.add_finished("e4", error="some other failure", ended_at="2026-09-01T00:00:04+00:00")
        self.add_finished("e5", status="succeeded", error=None, ended_at="2026-09-01T00:00:05+00:00")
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

    def test_invalid_windows_raise_value_error(self) -> None:
        # Review finding 6: window=0 or negative must not IndexError.
        self.add_three_identical()
        for bad in (0, -1, -100, 2.5, "3", None, True):
            with self.subTest(window=bad):
                with self.assertRaises(ValueError):
                    gate.detect_repeated_blocker(self.conn, window=bad)
                with self.assertRaises(ValueError):
                    gate.finished_experiments(self.conn, bad)
                with self.assertRaises(ValueError):
                    gate.check_and_persist_conn(self.conn, window=bad)
                with self.assertRaises(ValueError):
                    gate.check_and_persist(self.db_path, window=bad)


class PersistenceTests(GateSelfRepairTestCase):
    NOW = "2026-09-01T12:00:00+00:00"

    def test_trigger_persists_the_switch_off_state(self) -> None:
        self.add_three_identical()
        result = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(result.triggered)
        self.assertEqual(result.signature, sig(TEST_A))
        self.assertEqual(result.experiment_ids, ("exp3", "exp2", "exp1"))
        self.assertTrue(result.switched_off)
        self.assertTrue(result.changed)

        self.assertTrue(gate.is_switched_off(self.conn))
        state = gate.read_switch_off_state(self.conn)
        self.assertIsNotNone(state)
        self.assertEqual(state["switched_off"], True)
        self.assertEqual(state["signature"], sig(TEST_A))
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

    def test_identical_retry_preserves_the_record(self) -> None:
        # Review finding 4: a retry with identical evidence must not rewrite
        # detected_at/updated_at, and changed must stay False.
        self.add_three_identical()
        first = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(first.changed)
        later = "2026-09-02T09:30:00+00:00"
        second = gate.check_and_persist_conn(self.conn, now=later)
        self.assertTrue(second.triggered)
        self.assertTrue(second.switched_off)
        self.assertFalse(second.changed)
        state = gate.read_switch_off_state(self.conn)
        self.assertEqual(state["detected_at"], self.NOW)
        row = self.conn.execute(
            "SELECT value, updated_at FROM service_settings WHERE key = ?", (gate.SETTING_KEY,)
        ).fetchone()
        self.assertEqual(row[1], self.NOW)
        self.assertEqual(json.loads(row[0]), state)

    def test_different_qualifying_window_overwrites_and_reports_changed(self) -> None:
        # Review finding 4: a different qualifying window replaces the record
        # and changed must report the update.
        self.add_three_identical()
        first = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(first.changed)
        self.add_finished("exp4", error=timing_error(TEST_A), ended_at="2026-09-01T00:00:04+00:00")
        later = "2026-09-02T09:30:00+00:00"
        second = gate.check_and_persist_conn(self.conn, now=later)
        self.assertTrue(second.triggered)
        self.assertTrue(second.changed)
        state = gate.read_switch_off_state(self.conn)
        self.assertEqual(state["experiment_ids"], ["exp4", "exp3", "exp2"])
        self.assertEqual(state["detected_at"], later)
        row = self.conn.execute(
            "SELECT updated_at FROM service_settings WHERE key = ?", (gate.SETTING_KEY,)
        ).fetchone()
        self.assertEqual(row[0], later)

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

    def test_explicit_clear_switch_off_uses_one_delete(self) -> None:
        self.add_three_identical()
        gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(gate.clear_switch_off(self.conn))
        self.assertFalse(gate.is_switched_off(self.conn))
        # Nothing left to remove: the second call reports False.
        self.assertFalse(gate.clear_switch_off(self.conn))

    def test_clear_switch_off_removes_a_corrupt_row_too(self) -> None:
        self.conn.execute(
            "INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)",
            (gate.SETTING_KEY, "not json", self.NOW),
        )
        self.conn.commit()
        self.assertTrue(gate.clear_switch_off(self.conn))
        self.assertIsNone(get_setting(self.conn, gate.SETTING_KEY))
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
        self.assertTrue(result.changed)
        self.assertTrue(gate.is_switched_off(self.conn))
        self.assertEqual(gate.read_switch_off_state(self.conn)["signature"], sig(TEST_A))

    def test_read_rejects_incomplete_records(self) -> None:
        # Review finding 5: only complete, valid records count as switched off.
        valid = {
            "switched_off": True,
            "signature": sig(TEST_A),
            "experiment_ids": ["e1"],
            "detected_at": self.NOW,
        }
        bad_values = [
            "not json",
            "[]",
            "null",
            json.dumps({"switched_off": True}),
            json.dumps({"switched_off": True, "signature": sig(TEST_A)}),
            json.dumps({**valid, "signature": ""}),
            json.dumps({**valid, "signature": None}),
            json.dumps({**valid, "experiment_ids": []}),
            json.dumps({**valid, "experiment_ids": ["e1", 5]}),
            json.dumps({**valid, "experiment_ids": "e1"}),
            json.dumps({**valid, "detected_at": ""}),
            json.dumps({k: v for k, v in valid.items() if k != "detected_at"}),
            json.dumps({k: v for k, v in valid.items() if k != "signature"}),
            json.dumps({k: v for k, v in valid.items() if k != "experiment_ids"}),
            json.dumps({**valid, "switched_off": False}),
            json.dumps({**valid, "switched_off": "yes"}),
        ]
        for raw in bad_values:
            with self.subTest(raw=raw):
                self.conn.execute(
                    "INSERT OR REPLACE INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)",
                    (gate.SETTING_KEY, raw, self.NOW),
                )
                self.conn.commit()
                self.assertIsNone(gate.read_switch_off_state(self.conn))
                self.assertFalse(gate.is_switched_off(self.conn))
        # The complete record is accepted.
        self.conn.execute(
            "INSERT OR REPLACE INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)",
            (gate.SETTING_KEY, json.dumps(valid), self.NOW),
        )
        self.conn.commit()
        self.assertEqual(gate.read_switch_off_state(self.conn), valid)
        self.assertTrue(gate.is_switched_off(self.conn))

    def test_persist_switch_off_rejects_non_triggered_detections(self) -> None:
        # Review finding 5: a non-triggered detection must never be written.
        with self.assertRaises(ValueError):
            gate.persist_switch_off(self.conn, gate.BlockerDetection(False))
        self.assertIsNone(get_setting(self.conn, gate.SETTING_KEY))
        with self.assertRaises(ValueError):
            gate.persist_switch_off(
                self.conn, gate.BlockerDetection(True, None, ("e1",), ("failed",))
            )
        self.assertIsNone(get_setting(self.conn, gate.SETTING_KEY))
        # A valid triggered detection is written.
        record = gate.persist_switch_off(
            self.conn,
            gate.BlockerDetection(True, sig(TEST_A), ("e3", "e2", "e1"), ("failed",) * 3),
            now=self.NOW,
        )
        self.assertTrue(gate.is_switched_off(self.conn))
        self.assertEqual(gate.read_switch_off_state(self.conn), record)

    def test_db_path_entry_points(self) -> None:
        self.add_three_identical()
        result = gate.check_and_persist(self.db_path, now=self.NOW)
        self.assertTrue(result.triggered)
        self.assertTrue(result.switched_off)
        self.assertTrue(result.changed)
        self.assertTrue(gate.is_switched_off_at(self.db_path))

        # Running the path entry point twice is idempotent.
        again = gate.check_and_persist(self.db_path, now="2026-09-03T00:00:00+00:00")
        self.assertTrue(again.triggered)
        self.assertFalse(again.changed)

        # Fresh database: nothing finished, nothing switched off.
        empty = str(Path(self.tmp.name) / "empty.sqlite")
        result = gate.check_and_persist(empty, now=self.NOW)
        self.assertFalse(result.triggered)
        self.assertFalse(result.changed)
        self.assertFalse(gate.is_switched_off_at(empty))


class RobustnessTests(GateSelfRepairTestCase):
    """Interruption, crash, failure-halfway, repeated and concurrent execution."""

    NOW = "2026-09-01T12:00:00+00:00"

    def _abort_all_settings_writes(self) -> None:
        for event in ("INSERT", "UPDATE", "DELETE"):
            self.conn.execute(
                f"CREATE TRIGGER abort_settings_{event} BEFORE {event} ON service_settings "
                "BEGIN SELECT RAISE(ABORT, 'blocked'); END"
            )
        self.conn.commit()

    def _drop_abort_triggers(self) -> None:
        for event in ("INSERT", "UPDATE", "DELETE"):
            self.conn.execute(f"DROP TRIGGER IF EXISTS abort_settings_{event}")
        self.conn.commit()

    def test_failure_halfway_rolls_back_and_keeps_the_old_state(self) -> None:
        # Review finding 3: scan, read, and update in one transaction with
        # rollback on failure. A write that fails halfway must leave the
        # previously persisted state untouched.
        self.add_three_identical()
        gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(gate.is_switched_off(self.conn))

        self._abort_all_settings_writes()
        # The window no longer repeats, so this scan would clear the record;
        # the DELETE aborts and the whole transaction rolls back.
        self.add_finished("e4", error=timing_error(TEST_B), ended_at="2026-09-01T00:00:04+00:00")
        with self.assertRaises(sqlite3.IntegrityError):
            gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertFalse(self.conn.in_transaction)
        self.assertTrue(gate.is_switched_off(self.conn))
        self.assertEqual(gate.read_switch_off_state(self.conn)["detected_at"], self.NOW)

        # After the failure is gone the same scan succeeds and clears.
        self._drop_abort_triggers()
        result = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertFalse(result.triggered)
        self.assertTrue(result.changed)
        self.assertFalse(gate.is_switched_off(self.conn))

    def test_failed_write_leaves_no_partial_state_on_a_fresh_gate(self) -> None:
        self.add_three_identical()
        self._abort_all_settings_writes()
        with self.assertRaises(sqlite3.IntegrityError):
            gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertFalse(self.conn.in_transaction)
        self.assertIsNone(get_setting(self.conn, gate.SETTING_KEY))
        self.assertFalse(gate.is_switched_off(self.conn))
        # The connection is still usable.
        self._drop_abort_triggers()
        result = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(result.triggered)
        self.assertTrue(gate.is_switched_off(self.conn))

    def test_interruption_during_the_scan_rolls_back(self) -> None:
        self.add_three_identical()
        with mock.patch.object(
            gate, "finished_experiments", side_effect=KeyboardInterrupt
        ):
            with self.assertRaises(KeyboardInterrupt):
                gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertFalse(self.conn.in_transaction)
        self.assertIsNone(get_setting(self.conn, gate.SETTING_KEY))
        # A later, uninterrupted run works.
        result = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(result.triggered)
        self.assertTrue(gate.is_switched_off(self.conn))

    def test_runs_inside_a_caller_transaction_via_savepoint(self) -> None:
        self.add_three_identical()
        # Open a caller transaction first; the gate must nest, not commit it.
        self.conn.execute(
            "INSERT INTO service_settings (key, value, updated_at) VALUES ('other', 'x', 't')"
        )
        self.assertTrue(self.conn.in_transaction)
        result = gate.check_and_persist_conn(self.conn, now=self.NOW)
        self.assertTrue(result.changed)
        self.assertTrue(gate.is_switched_off(self.conn))
        self.conn.commit()
        self.assertTrue(gate.is_switched_off_at(self.db_path))

    def test_failure_inside_a_caller_transaction_rolls_back_only_the_gate(self) -> None:
        self.add_three_identical()
        self.conn.execute(
            "INSERT INTO service_settings (key, value, updated_at) VALUES ('other', 'x', 't')"
        )
        with mock.patch.object(gate, "finished_experiments", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                gate.check_and_persist_conn(self.conn, now=self.NOW)
        # The caller's transaction survives; the gate wrote nothing.
        self.assertTrue(self.conn.in_transaction)
        self.assertIsNone(get_setting(self.conn, gate.SETTING_KEY))
        self.assertEqual(get_setting(self.conn, "other"), "x")
        self.conn.rollback()

    def test_concurrent_scans_serialize_on_one_write_transaction(self) -> None:
        # Review finding 3: two scans at once must not interleave; exactly one
        # persists the record, the other sees the identical record.
        self.add_three_identical()
        results: list[gate.GateSelfRepairResult] = []
        barrier = threading.Barrier(2)

        def worker() -> None:
            conn = init_db(self.db_path)
            try:
                barrier.wait(timeout=10)
                results.append(gate.check_and_persist_conn(conn, now=self.NOW))
            finally:
                conn.close()

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(result.triggered for result in results))
        self.assertEqual(sorted(result.changed for result in results), [False, True])
        state = gate.read_switch_off_state(self.conn)
        self.assertIsNotNone(state)
        self.assertEqual(state["detected_at"], self.NOW)
        self.assertEqual(state["experiment_ids"], ["exp3", "exp2", "exp1"])

    def test_out_of_order_scan_cannot_interleave_with_a_held_write_lock(self) -> None:
        # Review finding 3: while one connection holds the write transaction,
        # another scan fails cleanly instead of persisting a stale outcome.
        self.add_three_identical()
        blocker = init_db(self.db_path)
        other = init_db(self.db_path)
        try:
            blocker.execute("BEGIN IMMEDIATE")
            self.assertTrue(blocker.in_transaction)
            other.execute("PRAGMA busy_timeout = 150")
            with self.assertRaises(sqlite3.OperationalError):
                gate.check_and_persist_conn(other, now=self.NOW)
            # Nothing was persisted while the lock was held.
            blocker.rollback()
            self.assertFalse(gate.is_switched_off_at(self.db_path))
            # Once the lock is released the scan runs and persists normally.
            result = gate.check_and_persist_conn(other, now=self.NOW)
            self.assertTrue(result.triggered)
            self.assertTrue(result.changed)
            self.assertTrue(gate.is_switched_off_at(self.db_path))
        finally:
            other.close()
            blocker.close()


if __name__ == "__main__":
    unittest.main()
