"""Pending main-CI rerun rows are revisited every tick (#1033): attempt 2 is
fetched, decided on, and recorded once; the tick passes its run-store
connection so the normal path sees the rows."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import modules.run_store as run_store
from modules.main_ci_rerun import claim_rerun, mark_post_failed
from modules.main_guard import process_pending

NEXUS = "Do something (#410)\n\nCloses #410\n\nNexus-Experiment: 58cb72de"
RUN42 = "repos/{owner}/{repo}/actions/runs/42"
ATTEMPT2 = f"{RUN42}/attempts/2"
JOBS2 = f"{ATTEMPT2}/jobs?per_page=100"
JOB_LOG = "repos/{owner}/{repo}/actions/jobs/1002/logs"
ATTEMPT_OK = json.dumps({"status": "completed", "conclusion": "success"})
ATTEMPT_FAIL = json.dumps({"status": "completed", "conclusion": "failure"})
ATTEMPT_RUNNING = json.dumps({"status": "in_progress", "conclusion": None})
JOBS_FAIL = json.dumps({"total_count": 1, "jobs": [
    {"id": 1002, "name": "tests", "status": "completed", "conclusion": "failure"}]})
JOBS_OK = json.dumps({"total_count": 1, "jobs": [
    {"id": 1001, "name": "tests", "status": "completed", "conclusion": "success"}]})
LOG_A = "2026-08-13T11:00:01.0Z FAILED tests/test_a.py::test_1 - assert 1 == 2\n"
LOG_B = "2026-08-13T11:05:01.0Z FAILED tests/test_b.py::test_9 - assert 3 == 4\n"


class PendingRunner:
    """gh api answers keyed by path; git/gh write commands succeed unless
    fail_on; open revert PRs are tracked across calls like on GitHub."""

    def __init__(self, head_sha="abc123", head_message=NEXUS, attempt=(0, ATTEMPT_FAIL),
                 jobs=(0, JOBS_FAIL), logs=None, fail_on=None, runs_conclusion="success",
                 head_error=False):
        self.head_sha, self.head_message = head_sha, head_message
        self.attempt, self.jobs, self.logs = attempt, jobs, logs or {}
        self.fail_on, self.runs_conclusion, self.head_error = fail_on, runs_conclusion, head_error
        self.open_prs = []
        self.calls = []

    def _fails(self, argv):
        return self.fail_on is not None and argv[: len(self.fail_on)] == list(self.fail_on)

    def __call__(self, argv, **_kwargs):
        argv = list(argv)
        self.calls.append(argv)
        if argv[:2] == ["gh", "api"]:
            path = argv[2]
            if path.endswith("commits/main"):
                if self.head_error:
                    return subprocess.CompletedProcess(argv, 500, "", "boom")
                out = json.dumps({"sha": self.head_sha, "commit": {"message": self.head_message}})
                return subprocess.CompletedProcess(argv, 0, out, "")
            if path in (ATTEMPT2, JOBS2):
                code, out = self.attempt if path == ATTEMPT2 else self.jobs
                return subprocess.CompletedProcess(argv, code, out, "" if code == 0 else "err")
            if path == JOB_LOG:
                return subprocess.CompletedProcess(argv, 0, self.logs.get("1002", ""), "")
            if "actions/workflows" in path:
                out = json.dumps({"workflow_runs": [
                    {"head_sha": self.head_sha, "status": "completed",
                     "conclusion": self.runs_conclusion}]})
                return subprocess.CompletedProcess(argv, 0, out, "")
            return subprocess.CompletedProcess(argv, 404, "", "not found")
        if argv[:3] == ["git", "rev-parse", "origin/main"]:
            return subprocess.CompletedProcess(argv, 0, self.head_sha + "\n", "")
        if argv[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(argv, 0, json.dumps(self.open_prs), "")
        if argv[:3] == ["gh", "pr", "create"] and not self._fails(argv):
            self.open_prs.append({"number": 4242})
        if self._fails(argv):
            return subprocess.CompletedProcess(argv, 1, "", "boom")
        return subprocess.CompletedProcess(argv, 0, "", "")

    def ran(self, *prefix):
        return any(c[: len(prefix)] == list(prefix) for c in self.calls)

    def count(self, *prefix):
        return sum(c[: len(prefix)] == list(prefix) for c in self.calls)


class ProcessPendingTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.conn = run_store.init_db(str(Path(self.temp_dir.name) / "agent.db"))
        self.addCleanup(self.conn.close)

    def _claim(self, sha="abc123", run_id=42, failed=None):
        claim_rerun(self.conn, sha, run_id, failed or {"tests/test_a.py::test_1"})

    def _state(self, sha="abc123"):
        row = self.conn.execute(
            "SELECT state FROM main_ci_reruns WHERE merge_sha = ?", (sha,)).fetchone()
        return row[0]

    def test_incomplete_rerun_waits_and_stays_pending(self):
        self._claim()
        runner = PendingRunner(attempt=(0, ATTEMPT_RUNNING))
        self.assertEqual(process_pending(self.conn, runner, "/repo"), [])
        self.assertEqual(self._state(), "pending")

    def test_a_row_whose_post_failed_reverts_at_once_without_waiting(self):
        # #1040: the rerun POST is known to have failed, so there is no
        # attempt 2 to wait for - even a still-running attempt 2 must not
        # delay the revert.
        self._claim()
        mark_post_failed(self.conn, "abc123")
        runner = PendingRunner(attempt=(0, ATTEMPT_RUNNING), logs={"1002": LOG_A})
        messages = process_pending(self.conn, runner, "/repo")
        self.assertIn("Reverted Nexus merge abc123", messages[0])
        self.assertEqual(self._state(), "reverted")
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertTrue(runner.ran("gh", "issue", "reopen", "410"))

    def test_a_post_failed_row_is_never_reverted_once_main_advanced(self):
        self._claim()
        mark_post_failed(self.conn, "abc123")
        runner = PendingRunner(head_sha="def456", attempt=(0, ATTEMPT_RUNNING),
                                logs={"1002": LOG_A})
        messages = process_pending(self.conn, runner, "/repo")
        self.assertIn("no longer the tip", messages[0])
        self.assertEqual(self._state(), "reverted")
        self.assertFalse(runner.ran("git", "revert"))

    def test_flaky_rerun_is_kept_and_the_event_names_both_runs(self):
        self._claim()
        runner = PendingRunner(attempt=(0, ATTEMPT_FAIL), jobs=(0, JOBS_FAIL),
                               logs={"1002": LOG_B})
        self.assertEqual(process_pending(self.conn, runner, "/repo"), [])
        self.assertEqual(self._state(), "kept_flaky")
        event = self.conn.execute(
            "SELECT entity_id, message FROM activity_log WHERE event = 'flaky_main_ci'"
        ).fetchone()
        self.assertEqual(event[0], "abc123")
        self.assertIn("tests/test_a.py::test_1", event[1])
        self.assertIn("tests/test_b.py::test_9", event[1])

    def test_a_failed_decision_write_leaves_no_flaky_event_behind(self):
        self._claim()
        runner = PendingRunner(attempt=(0, ATTEMPT_OK), jobs=(0, JOBS_OK))
        with mock.patch("modules.main_ci_rerun.set_decision",
                        side_effect=sqlite3.Error("db down")):
            self.assertEqual(process_pending(self.conn, runner, "/repo"), [])
        self.assertEqual(self._state(), "pending")
        count = self.conn.execute(
            "SELECT COUNT(*) FROM activity_log WHERE event = 'flaky_main_ci'").fetchone()[0]
        self.assertEqual(count, 0)

    def test_repeated_failure_reverts_the_tip_merge_and_reopens_the_issue(self):
        self._claim()
        runner = PendingRunner(logs={"1002": LOG_A})
        messages = process_pending(self.conn, runner, "/repo")
        self.assertIn("Reverted Nexus merge abc123", messages[0])
        self.assertEqual(self._state(), "reverted")
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertTrue(runner.ran("gh", "issue", "reopen", "410"))

    def test_main_advanced_while_pending_reports_without_reverting(self):
        self._claim()
        runner = PendingRunner(head_sha="def456", logs={"1002": LOG_A})
        messages = process_pending(self.conn, runner, "/repo")
        self.assertIn("no longer the tip", messages[0])
        self.assertEqual(self._state(), "reverted")
        self.assertFalse(runner.ran("git", "revert"))

    def test_undecided_after_two_hours_is_treated_as_revert(self):
        self._claim()
        runner = PendingRunner(attempt=(0, ATTEMPT_RUNNING), logs={"1002": LOG_A})
        later = datetime.now(timezone.utc) + timedelta(hours=3)
        messages = process_pending(self.conn, runner, "/repo", now=later)
        self.assertIn("Reverted Nexus merge abc123", messages[0])
        self.assertEqual(self._state(), "reverted")

    def test_a_failed_revert_keeps_the_row_pending(self):
        self._claim()
        runner = PendingRunner(logs={"1002": LOG_A}, fail_on=["git", "push"])
        messages = process_pending(self.conn, runner, "/repo")
        self.assertIn("automatic revert failed", messages[0])
        self.assertEqual(self._state(), "pending")

    def test_a_failed_revert_is_retried_and_reuses_the_open_pr(self):
        self._claim()
        runner = PendingRunner(logs={"1002": LOG_A}, fail_on=["gh", "pr", "merge"])
        messages = process_pending(self.conn, runner, "/repo")
        self.assertIn("automatic revert failed", messages[0])
        self.assertEqual(self._state(), "pending")
        self.assertEqual(runner.count("gh", "pr", "create"), 1)
        runner.fail_on = None
        messages = process_pending(self.conn, runner, "/repo")
        self.assertIn("Reverted Nexus merge abc123", messages[0])
        self.assertEqual(self._state(), "reverted")
        self.assertEqual(runner.count("gh", "pr", "create"), 1)
        self.assertEqual(runner.count("gh", "pr", "merge"), 2)

    def test_a_tip_lookup_error_keeps_the_row_pending_without_crashing(self):
        self._claim()
        runner = PendingRunner(logs={"1002": LOG_A}, head_error=True)
        self.assertEqual(process_pending(self.conn, runner, "/repo"), [])
        self.assertEqual(self._state(), "pending")
        self.assertFalse(runner.ran("git", "revert"))

    def test_a_sqlite_error_reading_rows_never_crashes_the_tick(self):
        self._claim()
        self.conn.execute("DROP TABLE main_ci_reruns")
        runner = PendingRunner(logs={"1002": LOG_A})
        self.assertEqual(process_pending(self.conn, runner, "/repo"), [])

    def test_a_failed_record_after_revert_keeps_the_row_pending(self):
        self._claim()
        runner = PendingRunner(logs={"1002": LOG_A})
        with mock.patch("modules.main_ci_rerun.record_decision",
                        side_effect=sqlite3.Error("db down")):
            messages = process_pending(self.conn, runner, "/repo")
        self.assertIn("Reverted Nexus merge abc123", messages[0])
        self.assertTrue(runner.ran("gh", "issue", "reopen", "410"))
        self.assertEqual(self._state(), "pending")


class TickWiringTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = str(Path(self.temp_dir.name) / "agent.db")

    def _state(self, sha="abc123"):
        conn = run_store.init_db(self.db_path)
        try:
            row = conn.execute(
                "SELECT state FROM main_ci_reruns WHERE merge_sha = ?", (sha,)).fetchone()
            return row[0]
        finally:
            conn.close()

    def test_the_tick_path_with_an_empty_database_is_inert(self):
        from nexus_tick import _guard_main_with_store

        run_store.init_db(self.db_path).close()
        runner = PendingRunner(runs_conclusion="success")
        self.assertIsNone(_guard_main_with_store(self.db_path, "/repo", runner=runner))
        self.assertFalse(runner.ran("git", "revert"))

    def test_the_tick_path_revisits_a_pending_claim(self):
        from nexus_tick import _guard_main_with_store

        conn = run_store.init_db(self.db_path)
        claim_rerun(conn, "abc123", 42, {"tests/test_a.py::test_1"})
        conn.close()
        runner = PendingRunner(attempt=(0, ATTEMPT_OK), jobs=(0, JOBS_OK),
                               runs_conclusion="success")
        self.assertIsNone(_guard_main_with_store(self.db_path, "/repo", runner=runner))
        self.assertEqual(self._state(), "kept_flaky")


if __name__ == "__main__":
    unittest.main()
