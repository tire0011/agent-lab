"""Parser + revert decision (#1025) and per-merge rerun state in SQLite (#1026)."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

import modules.run_store as run_store
from modules.main_ci_rerun import (
    claim_rerun,
    decide,
    failing_tests,
    pending,
    record_decision,
)

# Real-format Actions log excerpt: GitHub timestamp prefix, ANSI color codes
# around the verdict, and pytest's " - reason" suffix on FAILED lines.
REAL_LOG = "\n".join(
    [
        "2026-08-13T10:00:01.1234567Z Run python -m pytest tests/ -q",
        "2026-08-13T10:00:02.0000001Z \x1b[32m================ test session starts \x1b[0m",
        "2026-08-13T10:00:03.5Z \x1b[31mFAILED\x1b[0m tests/test_api.py::test_health - assert 500 == 200",
        "2026-08-13T10:00:03.6Z FAILED tests/test_mailbox.py::test_task_bridge - AssertionError: queued != running",
        "2026-08-13T10:00:03.7Z \x1b[31mFAILED\x1b[0m tests/test_api.py::test_secure_health[param] - KeyError: 'AGENT_API_KEY'",
        "2026-08-13T10:00:03.8Z \x1b[32m3 failed\x1b[0m, 120 passed in 12.34s",
        "2026-08-13T10:00:03.9Z ::error::Some tests failed",
    ]
)


class FailingTestsTests(unittest.TestCase):
    def test_parses_real_format_log(self):
        self.assertEqual(
            failing_tests(REAL_LOG),
            {
                "tests/test_api.py::test_health",
                "tests/test_mailbox.py::test_task_bridge",
                "tests/test_api.py::test_secure_health[param]",
            },
        )

    def test_ignores_non_failed_lines(self):
        log = (
            "2026-08-13T10:00:01.0Z PASSED tests/test_ok.py::test_fine\n"
            "2026-08-13T10:00:02.0Z FAILED not-a-test-id - no tests/ prefix\n"
            "random noise FAILED tests/x.py::test_y trailing\n"
        )
        self.assertEqual(failing_tests(log), set())

    def test_plain_line_without_timestamp(self):
        self.assertEqual(
            failing_tests("FAILED tests/test_a.py::test_b - boom"),
            {"tests/test_a.py::test_b"},
        )

    def test_empty_log(self):
        self.assertEqual(failing_tests(""), set())


class DecideTests(unittest.TestCase):
    FIRST = {"tests/test_a.py::test_1", "tests/test_b.py::test_2"}

    def test_wait_when_rerun_not_completed(self):
        self.assertEqual(decide(self.FIRST, None, None), "wait")
        self.assertEqual(decide(self.FIRST, "in_progress", None), "wait")
        self.assertEqual(decide(self.FIRST, "cancelled", None), "wait")

    def test_keep_flaky_when_rerun_succeeded(self):
        self.assertEqual(decide(self.FIRST, "success", set()), "keep_flaky")

    def test_revert_when_rerun_failed_with_intersection(self):
        rerun = {"tests/test_a.py::test_1", "tests/test_c.py::test_3"}
        self.assertEqual(decide(self.FIRST, "failure", rerun), "revert")

    def test_revert_when_either_set_empty(self):
        self.assertEqual(decide(set(), "failure", {"tests/test_a.py::test_1"}), "revert")
        self.assertEqual(decide(self.FIRST, "failure", set()), "revert")
        self.assertEqual(decide(self.FIRST, "failure", None), "revert")

    def test_keep_flaky_when_rerun_failed_disjoint(self):
        rerun = {"tests/test_c.py::test_3"}
        self.assertEqual(decide(self.FIRST, "failure", rerun), "keep_flaky")


class RerunStateTests(unittest.TestCase):
    """main_ci_reruns table: once-only claim, pending filter, decisions (#1026)."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = str(Path(self.temp_dir.name) / "agent.db")
        self.connections: list[sqlite3.Connection] = []

    def tearDown(self) -> None:
        for conn in self.connections:
            conn.close()

    def _init_db(self) -> sqlite3.Connection:
        conn = run_store.init_db(self.db_path)
        self.connections.append(conn)
        return conn

    def _row(self, conn: sqlite3.Connection, sha: str) -> tuple | None:
        return conn.execute(
            "SELECT merge_sha, run_id, rerun_requested_at, first_failed, state, decided_at "
            "FROM main_ci_reruns WHERE merge_sha = ?",
            (sha,),
        ).fetchone()

    def test_init_db_creates_main_ci_reruns_table(self):
        conn = self._init_db()
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        self.assertIn("main_ci_reruns", tables)

    def test_claim_twice_returns_false_the_second_time(self):
        conn = self._init_db()
        failed = {"tests/test_a.py::test_1", "tests/test_b.py::test_2"}
        self.assertTrue(claim_rerun(conn, "sha-1", 101, failed))
        # A second claim for the same merge SHA is refused, even with a
        # different run id and failure set: the first row wins.
        self.assertFalse(claim_rerun(conn, "sha-1", 102, {"tests/test_c.py::test_3"}))
        row = self._row(conn, "sha-1")
        self.assertIsNotNone(row)
        self.assertEqual(row[1], "101")
        self.assertEqual(json.loads(row[3]), sorted(failed))
        self.assertEqual(row[4], "pending")
        self.assertIsNone(row[5])

    def test_pending_lists_only_undecided_rows(self):
        conn = self._init_db()
        claim_rerun(conn, "sha-a", 1, {"tests/test_a.py::test_1"})
        claim_rerun(conn, "sha-b", 2, {"tests/test_b.py::test_2"})
        record_decision(conn, "sha-a", "reverted")
        rows = pending(conn)
        self.assertEqual([row["merge_sha"] for row in rows], ["sha-b"])
        self.assertEqual(rows[0]["run_id"], "2")
        self.assertEqual(rows[0]["first_failed"], {"tests/test_b.py::test_2"})
        self.assertTrue(rows[0]["rerun_requested_at"])

    def test_record_decision_persists_across_connections(self):
        conn = self._init_db()
        claim_rerun(conn, "sha-x", 7, {"tests/test_x.py::test_1"})
        conn.close()

        conn2 = self._init_db()
        self.assertTrue(record_decision(conn2, "sha-x", "kept_flaky"))
        # The decision is durable: a fresh connection sees it, the row leaves
        # pending(), and the claim stays once-only.
        conn3 = self._init_db()
        self.assertEqual(pending(conn3), [])
        self.assertFalse(claim_rerun(conn3, "sha-x", 8, set()))
        row = self._row(conn3, "sha-x")
        self.assertEqual(row[4], "kept_flaky")
        self.assertIsNotNone(row[5])

    def test_record_decision_only_applies_to_pending_rows(self):
        conn = self._init_db()
        claim_rerun(conn, "sha-y", 9, set())
        self.assertTrue(record_decision(conn, "sha-y", "reverted"))
        # Already decided: a second decision cannot overwrite the first.
        self.assertFalse(record_decision(conn, "sha-y", "kept_flaky"))
        self.assertEqual(self._row(conn, "sha-y")[4], "reverted")
        # Unknown merge SHA: nothing to decide.
        self.assertFalse(record_decision(conn, "sha-missing", "reverted"))

    def test_record_decision_rejects_unknown_state(self):
        conn = self._init_db()
        claim_rerun(conn, "sha-z", 10, set())
        with self.assertRaises(ValueError):
            record_decision(conn, "sha-z", "pending")
        self.assertEqual(self._row(conn, "sha-z")[4], "pending")

    def test_concurrent_claims_produce_exactly_one_true(self):
        self._init_db().close()  # create the schema first
        results: list[bool] = []
        errors: list[BaseException] = []
        barrier = threading.Barrier(2)

        def claim_from_own_connection() -> None:
            conn = run_store.init_db(self.db_path)
            try:
                barrier.wait(timeout=10)
                results.append(claim_rerun(conn, "sha-race", 55, {"tests/test_r.py::test_1"}))
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)
            finally:
                conn.close()

        threads = [threading.Thread(target=claim_from_own_connection) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(sum(results), 1)


if __name__ == "__main__":
    unittest.main()
