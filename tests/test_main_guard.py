"""A Nexus merge that turned main red is reverted, and pending main-CI rerun
rows are revisited every tick (#1033)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import modules.run_store as run_store
from modules.main_ci_rerun import claim_rerun
from modules.main_guard import guard_main, process_pending


class FakeRunner:
    def __init__(self, message, conclusion="failure", fail_on=None):
        self.message, self.conclusion, self.fail_on = message, conclusion, fail_on
        self.calls = []

    def __call__(self, argv, **_kwargs):
        self.calls.append(argv)
        out, code = "", 0
        if argv[:2] == ["gh", "api"] and argv[2].endswith("commits/main"):
            out = json.dumps({"sha": "abc123", "commit": {"message": self.message}})
        elif argv[:2] == ["gh", "api"]:
            out = json.dumps({"workflow_runs": [
                {"head_sha": "abc123", "status": "completed", "conclusion": self.conclusion}
            ]})
        if self.fail_on and argv[:2] == self.fail_on:
            code = 1
        return subprocess.CompletedProcess(argv, code, out, "")

    def ran(self, *prefix):
        return any(c[: len(prefix)] == list(prefix) for c in self.calls)


NEXUS = "Do something (#410)\n\nCloses #410\n\nNexus-Experiment: 58cb72de"


class MainGuardTests(unittest.TestCase):
    def test_red_nexus_merge_is_reverted_and_its_issue_reopened(self):
        runner = FakeRunner(NEXUS)
        message = guard_main("/repo", runner=runner)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertTrue(runner.ran("gh", "issue", "reopen", "410"))

    def test_the_revert_lands_through_a_pull_request_never_a_direct_push(self):
        runner = FakeRunner(NEXUS)
        guard_main("/repo", runner=runner)
        pushes = [c for c in runner.calls if c[:2] == ["git", "push"]]
        self.assertEqual(pushes, [["git", "push", "--force", "origin", "HEAD:refs/heads/nexus/revert-abc123"]])
        self.assertTrue(runner.ran("gh", "pr", "create", "--base", "main", "--head", "nexus/revert-abc123"))
        self.assertTrue(runner.ran("gh", "pr", "merge", "nexus/revert-abc123", "--squash"))
        order = [c[:3] for c in runner.calls]
        self.assertLess(order.index(["gh", "pr", "create"]), order.index(["gh", "pr", "merge"]))

    def test_a_failed_pr_merge_is_reported_and_the_issue_stays_closed(self):
        runner = FakeRunner(NEXUS, fail_on=["gh", "pr"])
        self.assertIn("automatic revert failed", guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("gh", "issue", "reopen"))

    def test_green_main_is_left_alone(self):
        runner = FakeRunner(NEXUS, conclusion="success")
        self.assertIsNone(guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("git", "revert"))

    def test_a_human_commit_is_never_reverted(self):
        runner = FakeRunner("Human fix (#466)")
        self.assertIsNone(guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("git", "revert"))

    def test_a_failed_revert_is_reported(self):
        runner = FakeRunner(NEXUS, fail_on=["git", "push"])
        self.assertIn("automatic revert failed", guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("gh", "issue", "reopen"))


# --- process_pending: pending rerun rows revisited every tick (#1033) -----

RUN42 = "repos/{owner}/{repo}/actions/runs/42"
ATTEMPT2 = f"{RUN42}/attempts/2"
JOBS2 = f"{ATTEMPT2}/jobs"
JOB_LOG = "repos/{owner}/{repo}/actions/jobs/1002/logs"
ATTEMPT_OK = json.dumps({"status": "completed", "conclusion": "success"})
ATTEMPT_FAIL = json.dumps({"status": "completed", "conclusion": "failure"})
ATTEMPT_RUNNING = json.dumps({"status": "in_progress", "conclusion": None})
JOBS_FAIL = json.dumps({"total_count": 1, "jobs": [
    {"id": 1002, "name": "tests", "status": "completed", "conclusion": "failure"}]})
JOBS_OK = json.dumps({"total_count": 1, "jobs": [
    {"id": 1001, "name": "tests", "status": "completed", "conclusion": "success"}]})
LOG_1002 = "2026-08-13T11:00:01.0Z FAILED tests/test_a.py::test_1 - assert 1 == 2\n"


class PendingRunner:
    """gh api answers keyed by path; git/gh write commands succeed unless fail_on."""

    def __init__(self, head_sha="abc123", head_message=NEXUS, attempt=(0, ATTEMPT_FAIL),
                 jobs=(0, JOBS_FAIL), logs=None, fail_on=None, runs_conclusion="success"):
        self.head_sha, self.head_message = head_sha, head_message
        self.attempt, self.jobs, self.logs = attempt, jobs, logs or {}
        self.fail_on, self.runs_conclusion = fail_on, runs_conclusion
        self.calls = []

    def __call__(self, argv, **_kwargs):
        self.calls.append(argv)
        if argv[:2] == ["gh", "api"]:
            path = argv[2]
            if path.endswith("commits/main"):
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
        if self.fail_on and argv[:2] == self.fail_on:
            return subprocess.CompletedProcess(argv, 1, "", "boom")
        out = "[]" if argv[:3] == ["gh", "pr", "list"] else ""
        return subprocess.CompletedProcess(argv, 0, out, "")

    def ran(self, *prefix):
        return any(c[: len(prefix)] == list(prefix) for c in self.calls)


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

    def test_flaky_rerun_is_kept_and_logged(self):
        self._claim()
        runner = PendingRunner(attempt=(0, ATTEMPT_OK), jobs=(0, JOBS_OK))
        self.assertEqual(process_pending(self.conn, runner, "/repo"), [])
        self.assertEqual(self._state(), "kept_flaky")
        event = self.conn.execute(
            "SELECT entity_id, message FROM activity_log WHERE event = 'flaky_main_ci'"
        ).fetchone()
        self.assertEqual(event[0], "abc123")
        self.assertIn("tests/test_a.py::test_1", event[1])

    def test_repeated_failure_reverts_the_tip_merge_and_reopens_the_issue(self):
        self._claim()
        runner = PendingRunner(logs={"1002": LOG_1002})
        messages = process_pending(self.conn, runner, "/repo")
        self.assertIn("Reverted Nexus merge abc123", messages[0])
        self.assertEqual(self._state(), "reverted")
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertTrue(runner.ran("gh", "issue", "reopen", "410"))

    def test_main_advanced_while_pending_reports_without_reverting(self):
        self._claim()
        runner = PendingRunner(head_sha="def456", logs={"1002": LOG_1002})
        messages = process_pending(self.conn, runner, "/repo")
        self.assertIn("no longer the tip", messages[0])
        self.assertEqual(self._state(), "reverted")
        self.assertFalse(runner.ran("git", "revert"))

    def test_undecided_after_two_hours_is_treated_as_revert(self):
        self._claim()
        runner = PendingRunner(attempt=(0, ATTEMPT_RUNNING), logs={"1002": LOG_1002})
        later = datetime.now(timezone.utc) + timedelta(hours=3)
        messages = process_pending(self.conn, runner, "/repo", now=later)
        self.assertIn("Reverted Nexus merge abc123", messages[0])
        self.assertEqual(self._state(), "reverted")

    def test_a_failed_revert_keeps_the_row_pending(self):
        self._claim()
        runner = PendingRunner(logs={"1002": LOG_1002}, fail_on=["git", "push"])
        messages = process_pending(self.conn, runner, "/repo")
        self.assertIn("automatic revert failed", messages[0])
        self.assertEqual(self._state(), "pending")

    def test_a_failed_revert_is_retried_on_the_next_tick(self):
        self._claim()
        process_pending(self.conn, PendingRunner(logs={"1002": LOG_1002}, fail_on=["git", "push"]), "/repo")
        self.assertEqual(self._state(), "pending")
        messages = process_pending(self.conn, PendingRunner(logs={"1002": LOG_1002}), "/repo")
        self.assertIn("Reverted Nexus merge abc123", messages[0])
        self.assertEqual(self._state(), "reverted")

    def test_guard_main_processes_pending_rows_first_when_conn_is_given(self):
        self._claim()
        runner = PendingRunner(attempt=(0, ATTEMPT_OK), jobs=(0, JOBS_OK))
        self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(self._state(), "kept_flaky")


if __name__ == "__main__":
    unittest.main()
