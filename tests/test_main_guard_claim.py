"""At a red Nexus tip the guard claims the rerun and POSTs it instead of
reverting at once when it has a run-store connection (#1034): the claim is
atomic, so the rerun is requested exactly once across ticks, a failed POST
falls back to an immediate revert, and without a connection the legacy
immediate revert still runs."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import modules.run_store as run_store
from modules.main_ci_rerun import pending
from modules.main_guard import guard_main

NEXUS = "Do something (#410)\n\nCloses #410\n\nNexus-Experiment: 58cb72de"
RUN42 = "repos/{owner}/{repo}/actions/runs/42"
ATTEMPT1 = f"{RUN42}/attempts/1"
ATTEMPT2 = f"{RUN42}/attempts/2"
JOBS1 = f"{ATTEMPT1}/jobs?per_page=100"
JOBS2 = f"{ATTEMPT2}/jobs?per_page=100"
JOB_LOG = "repos/{owner}/{repo}/actions/jobs/1002/logs"
RERUN_POST = f"{RUN42}/rerun-failed-jobs"
ATTEMPT1_FAIL = json.dumps({"status": "completed", "conclusion": "failure"})
ATTEMPT2_RUNNING = json.dumps({"status": "in_progress", "conclusion": None})
ATTEMPT2_OK = json.dumps({"status": "completed", "conclusion": "success"})
JOBS_FAIL = json.dumps({"total_count": 1, "jobs": [
    {"id": 1002, "name": "tests", "status": "completed", "conclusion": "failure"}]})
JOBS_OK = json.dumps({"total_count": 1, "jobs": [
    {"id": 1001, "name": "tests", "status": "completed", "conclusion": "success"}]})
LOG_A = "2026-08-13T11:00:01.0Z FAILED tests/test_a.py::test_1 - assert 1 == 2\n"


class ClaimRunner:
    """gh api answers keyed by path; the rerun POST succeeds unless
    post_fails; open revert PRs are tracked across calls like on GitHub."""

    def __init__(self, head_sha="abc123", head_message=NEXUS, runs_conclusion="failure",
                 attempt2=(0, ATTEMPT2_RUNNING), jobs2=(0, JOBS_OK), post_fails=False):
        self.head_sha, self.head_message = head_sha, head_message
        self.runs_conclusion = runs_conclusion
        self.attempt2, self.jobs2, self.post_fails = attempt2, jobs2, post_fails
        self.open_prs = []
        self.calls = []

    def __call__(self, argv, **_kwargs):
        argv = list(argv)
        self.calls.append(argv)
        if argv[:2] == ["gh", "api"]:
            path = argv[4] if argv[2] == "-X" else argv[2]
            if path.endswith("commits/main"):
                out = json.dumps({"sha": self.head_sha, "commit": {"message": self.head_message}})
                return subprocess.CompletedProcess(argv, 0, out, "")
            if "actions/workflows" in path:
                out = json.dumps({"workflow_runs": [
                    {"id": 42, "head_sha": self.head_sha, "status": "completed",
                     "conclusion": self.runs_conclusion}]})
                return subprocess.CompletedProcess(argv, 0, out, "")
            if path == ATTEMPT1:
                return subprocess.CompletedProcess(argv, 0, ATTEMPT1_FAIL, "")
            if path == JOBS1:
                return subprocess.CompletedProcess(argv, 0, JOBS_FAIL, "")
            if path == JOB_LOG:
                return subprocess.CompletedProcess(argv, 0, LOG_A, "")
            if path == ATTEMPT2:
                code, out = self.attempt2
                return subprocess.CompletedProcess(argv, code, out, "" if code == 0 else "err")
            if path == JOBS2:
                code, out = self.jobs2
                return subprocess.CompletedProcess(argv, code, out, "" if code == 0 else "err")
            if path == RERUN_POST:
                code = 1 if self.post_fails else 0
                return subprocess.CompletedProcess(argv, code, "", "" if code == 0 else "boom")
            return subprocess.CompletedProcess(argv, 404, "", "not found")
        if argv[:3] == ["git", "rev-parse", "origin/main"]:
            return subprocess.CompletedProcess(argv, 0, self.head_sha + "\n", "")
        if argv[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(argv, 0, json.dumps(self.open_prs), "")
        if argv[:3] == ["gh", "pr", "create"]:
            self.open_prs.append({"number": 4242})
        return subprocess.CompletedProcess(argv, 0, "", "")

    def ran(self, *prefix):
        return any(c[: len(prefix)] == list(prefix) for c in self.calls)

    def count(self, *prefix):
        return sum(c[: len(prefix)] == list(prefix) for c in self.calls)


class ClaimRerunTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = str(Path(self.temp_dir.name) / "agent.db")
        self.conn = run_store.init_db(self.db_path)
        self.addCleanup(self.conn.close)

    def _state(self, sha="abc123"):
        row = self.conn.execute(
            "SELECT state FROM main_ci_reruns WHERE merge_sha = ?", (sha,)).fetchone()
        return row[0] if row else None

    def test_the_rerun_is_requested_only_once_across_two_ticks(self):
        from nexus_tick import _guard_main_with_store

        runner = ClaimRunner()
        for _ in range(2):
            self.assertIsNone(_guard_main_with_store(self.db_path, "/repo", runner=runner))
        self.assertEqual(runner.count("gh", "api", "-X", "POST"), 1)
        self.assertFalse(runner.ran("git", "revert"))
        self.assertEqual(self._state(), "pending")
        self.assertEqual(pending(self.conn)[0]["first_failed"], {"tests/test_a.py::test_1"})

    def test_a_failed_rerun_post_reverts_at_once_and_records_the_decision(self):
        runner = ClaimRunner(post_fails=True)
        with closing(sqlite3.connect(self.db_path)) as reader:
            def check_before_revert(argv, **kwargs):
                if argv[:2] == ["git", "revert"]:
                    row = reader.execute("SELECT state FROM main_ci_reruns").fetchone()
                    self.assertEqual(row, ("reverted",))
                return runner(argv, **kwargs)

            message = guard_main("/repo", runner=check_before_revert, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertTrue(runner.ran("gh", "issue", "reopen", "410"))
        self.assertEqual(self._state(), "reverted")
        self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(runner.count("git", "revert"), 1)

    def test_decision_commit_failure_rolls_back_without_reverting(self):
        runner = ClaimRunner(post_fails=True)
        deny = True

        def deny_commit(action, operation, *_):
            if deny and action == sqlite3.SQLITE_TRANSACTION and operation == "COMMIT":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        def fail_commit_after_post(argv, **kwargs):
            if argv[-1] == RERUN_POST:
                self.conn.set_authorizer(deny_commit)
            return runner(argv, **kwargs)

        message = guard_main("/repo", runner=fail_commit_after_post, conn=self.conn)
        deny = False
        self.assertIn("automatic revert was deferred", message)
        self.assertFalse(self.conn.in_transaction)
        self.assertEqual(self._state(), "pending")
        self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(runner.count("gh", "api", "-X", "POST"), 1)
        self.assertFalse(runner.ran("gh", "pr", "create"))

    def test_already_decided_row_cannot_trigger_another_revert(self):
        runner = ClaimRunner(post_fails=True)
        with mock.patch("modules.main_ci_rerun.record_decision", return_value=False):
            self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        self.assertFalse(runner.ran("git", "revert"))

    def _post_failed_flag(self, sha="abc123"):
        row = self.conn.execute(
            "SELECT post_failed FROM main_ci_reruns WHERE merge_sha = ?", (sha,)).fetchone()
        return row[0] if row else None

    def test_a_failed_post_with_a_failed_decision_write_reverts_on_the_next_tick(self):
        runner = ClaimRunner(post_fails=True)
        with mock.patch("modules.main_ci_rerun.record_decision", return_value=False):
            self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        # The POST failed and the reverted write did not commit: the row stays
        # pending but is marked post_failed, so the next tick reverts at once
        # instead of waiting out the rerun timeout (#1040).
        self.assertEqual(self._state(), "pending")
        self.assertEqual(self._post_failed_flag(), 1)
        self.assertFalse(runner.ran("git", "revert"))
        # Attempt 2 is still running; without the mark the row would just wait.
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertTrue(runner.ran("gh", "issue", "reopen", "410"))
        self.assertEqual(runner.count("gh", "api", "-X", "POST"), 1)
        self.assertEqual(self._state(), "reverted")

    def test_a_raised_decision_write_still_marks_the_failed_post_for_the_next_tick(self):
        runner = ClaimRunner(post_fails=True)
        with mock.patch("modules.main_ci_rerun.record_decision",
                        side_effect=sqlite3.Error("db down")):
            message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("automatic revert was deferred", message)
        self.assertEqual(self._state(), "pending")
        self.assertEqual(self._post_failed_flag(), 1)
        self.assertFalse(runner.ran("git", "revert"))
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertEqual(self._state(), "reverted")
        self.assertEqual(runner.count("gh", "api", "-X", "POST"), 1)

    def test_unreadable_first_attempt_failures_are_logged_and_claimed_empty(self):
        runner = ClaimRunner()
        with mock.patch("modules.main_ci_rerun.fetch_attempt", return_value=("failure", None)):
            with self.assertLogs("modules.main_guard", level="WARNING") as logs:
                self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        self.assertTrue(any("attempt 1 unreadable" in line for line in logs.output))
        # Fail safe is preserved: the empty first_failed reverts on any
        # attempt-2 failure, and the POST still went out exactly once.
        self.assertEqual(pending(self.conn)[0]["first_failed"], set())
        self.assertEqual(runner.count("gh", "api", "-X", "POST"), 1)
        self.assertEqual(self._state(), "pending")

    def test_a_missing_first_attempt_is_logged_as_unreadable(self):
        runner = ClaimRunner()
        with mock.patch("modules.main_ci_rerun.fetch_attempt", return_value=(None, None)):
            with self.assertLogs("modules.main_guard", level="WARNING") as logs:
                guard_main("/repo", runner=runner, conn=self.conn)
        self.assertTrue(any("attempt 1 unreadable" in line for line in logs.output))

    def test_readable_first_attempt_failures_are_not_logged(self):
        runner = ClaimRunner()
        with self.assertNoLogs("modules.main_guard", level="WARNING"):
            guard_main("/repo", runner=runner, conn=self.conn)
        self.assertEqual(pending(self.conn)[0]["first_failed"], {"tests/test_a.py::test_1"})

    def test_interruption_after_claim_recovers_via_pending_timeout(self):
        runner = ClaimRunner()
        with mock.patch("modules.main_ci_rerun.request_rerun", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                guard_main("/repo", runner=runner, conn=self.conn)
        self.assertEqual(self._state(), "pending")
        with self.conn:
            self.conn.execute("UPDATE main_ci_reruns SET rerun_requested_at = '2000-01-01'")
        self.assertIn("Reverted Nexus merge", guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(self._state(), "reverted")
        self.assertFalse(runner.ran("gh", "api", "-X", "POST"))

    def test_without_a_conn_the_legacy_immediate_revert_runs(self):
        runner = ClaimRunner()
        message = guard_main("/repo", runner=runner)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertEqual(runner.count("gh", "api", "-X", "POST"), 0)
        self.assertIsNone(self._state())

    def test_red_then_rerun_then_green_attempt_two_keeps_flaky_without_a_revert_pr(self):
        runner = ClaimRunner(attempt2=(0, ATTEMPT2_OK), jobs2=(0, JOBS_OK))
        self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(runner.count("gh", "api", "-X", "POST"), 1)
        self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(self._state(), "kept_flaky")
        self.assertFalse(runner.ran("gh", "pr", "create"))
        event = self.conn.execute(
            "SELECT event FROM activity_log WHERE entity_id = 'abc123'").fetchone()
        self.assertEqual(event[0], "flaky_main_ci")


if __name__ == "__main__":
    unittest.main()
