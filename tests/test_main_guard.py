"""A Nexus merge that turned main red is reverted; with a database the failed CI
is rerun once and pending decisions are revisited every tick (#1027)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import modules.run_store as run_store
from modules.main_ci_rerun import claim_rerun, pending
from modules.main_guard import guard_main
from modules.run_store import list_activity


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


# Real-format Actions log excerpt: GitHub timestamp prefix, ANSI color codes,
# and pytest's " - reason" suffix on FAILED lines.
LOG_FIRST = "\n".join(
    [
        "2026-12-11T10:00:01.1234567Z Run python -m pytest tests/ -q",
        "2026-12-11T10:00:03.5Z \x1b[31mFAILED\x1b[0m tests/test_api.py::test_health - assert 500 == 200",
        "2026-12-11T10:00:03.6Z FAILED tests/test_mailbox.py::test_task_bridge - AssertionError",
        "2026-12-11T10:00:03.8Z \x1b[32m2 failed\x1b[0m, 120 passed in 12.34s",
    ]
)
LOG_RERUN_SAME = "\n".join(
    [
        "2026-12-11T11:00:03.5Z \x1b[31mFAILED\x1b[0m tests/test_api.py::test_health - assert 500 == 200",
        "2026-12-11T11:00:03.8Z \x1b[32m1 failed\x1b[0m, 121 passed in 11.00s",
    ]
)
LOG_RERUN_DISJOINT = "\n".join(
    [
        "2026-12-11T11:00:03.5Z \x1b[31mFAILED\x1b[0m tests/test_other.py::test_flaky_env - TimeoutError",
    ]
)

FIRST_FAILED = {"tests/test_api.py::test_health", "tests/test_mailbox.py::test_task_bridge"}


class ActionsRunner:
    """Fake runner serving real-format Actions JSON and log text.

    Serves the tip commit, the workflow runs for a head sha, failed jobs of a
    run (and of its attempt 2), job logs, and the rerun-failed-jobs POST;
    every other git/gh call succeeds.
    """

    def __init__(
        self,
        head_sha="abc123",
        message=NEXUS,
        runs=None,
        run_jobs=None,
        attempt2=None,
        attempt2_jobs=None,
        logs=None,
        post_fails=False,
    ):
        self.head_sha = head_sha
        self.message = message
        self.runs = runs if runs is not None else [
            {"id": 101, "head_sha": head_sha, "status": "completed", "conclusion": "failure"}
        ]
        self.run_jobs = run_jobs if run_jobs is not None else {
            "jobs": [{"id": 9001, "status": "completed", "conclusion": "failure"}]
        }
        self.attempt2 = attempt2
        self.attempt2_jobs = attempt2_jobs
        self.logs = logs if logs is not None else {9001: LOG_FIRST, 9002: LOG_RERUN_SAME}
        self.post_fails = post_fails
        self.calls = []
        self.rerun_posts = []

    def __call__(self, argv, **_kwargs):
        self.calls.append(list(argv))
        if argv[:2] == ["gh", "api"] and len(argv) > 2 and argv[2] == "-X":
            self.rerun_posts.append(argv[-1])
            if self.post_fails:
                return subprocess.CompletedProcess(argv, 1, "", "POST failed")
            return subprocess.CompletedProcess(argv, 0, "", "")
        if argv[:2] == ["gh", "api"]:
            path = argv[2]
            if path.endswith("/commits/main"):
                out = json.dumps({"sha": self.head_sha, "commit": {"message": self.message}})
            elif "/actions/jobs/" in path and path.endswith("/logs"):
                job_id = int(path.split("/actions/jobs/")[1].split("/")[0])
                if job_id not in self.logs:
                    return subprocess.CompletedProcess(argv, 1, "", "no such log")
                return subprocess.CompletedProcess(argv, 0, self.logs[job_id], "")
            elif "/attempts/2/jobs" in path:
                if self.attempt2_jobs is None:
                    return subprocess.CompletedProcess(argv, 1, "", "404")
                out = json.dumps(self.attempt2_jobs)
            elif path.endswith("/attempts/2"):
                if self.attempt2 is None:
                    return subprocess.CompletedProcess(argv, 1, "", "404")
                out = json.dumps(self.attempt2)
            elif "/actions/runs/" in path and "/jobs" in path:
                out = json.dumps(self.run_jobs)
            elif "/actions/workflows/" in path:
                out = json.dumps({"workflow_runs": self.runs})
            else:
                return subprocess.CompletedProcess(argv, 1, "", f"unexpected path {path}")
            return subprocess.CompletedProcess(argv, 0, out, "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    def ran(self, *prefix):
        return any(c[: len(prefix)] == list(prefix) for c in self.calls)


class MainGuardRerunTests(unittest.TestCase):
    """Rerun-once claim and per-tick pending decisions (#1027)."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = str(Path(self.temp_dir.name) / "agent.db")
        self.conn = run_store.init_db(self.db_path)
        self.addCleanup(self.conn.close)

    def _row(self, sha):
        return self.conn.execute(
            "SELECT state, run_id FROM main_ci_reruns WHERE merge_sha = ?", (sha,)
        ).fetchone()

    def test_red_tip_is_rerun_once_and_never_reverted(self):
        runner = ActionsRunner(attempt2={"id": 102, "status": "in_progress"})
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Requested a rerun", message)
        self.assertEqual(len(runner.rerun_posts), 1)
        self.assertIn("runs/101/rerun-failed-jobs", runner.rerun_posts[0])
        self.assertFalse(runner.ran("git", "revert"))
        self.assertEqual(self._row("abc123")[0], "pending")

        # Next tick: the claim is once-only, so no second POST and no revert
        # while attempt 2 is still running (decide -> wait).
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIsNone(message)
        self.assertEqual(len(runner.rerun_posts), 1)
        self.assertFalse(runner.ran("git", "revert"))
        self.assertEqual(self._row("abc123")[0], "pending")

    def test_rerun_post_failure_falls_back_to_revert(self):
        runner = ActionsRunner(post_fails=True)
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertEqual(len(runner.rerun_posts), 1)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertEqual(self._row("abc123")[0], "reverted")

    def test_flaky_failure_is_kept_and_logged_with_test_names(self):
        runner = ActionsRunner(attempt2={"id": 102, "status": "completed", "conclusion": "success"})
        guard_main("/repo", runner=runner, conn=self.conn)
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Kept Nexus merge abc123", message)
        self.assertFalse(runner.ran("git", "revert"))
        self.assertEqual(self._row("abc123")[0], "kept_flaky")
        events = list_activity(self.conn, entity_type="merge", entity_id="abc123")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "flaky_main_ci")
        self.assertIn("tests/test_api.py::test_health", events[0]["message"])
        self.assertIn("tests/test_mailbox.py::test_task_bridge", events[0]["message"])
        # Decided once: a third tick does nothing.
        self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(len(runner.rerun_posts), 1)

    def test_rerun_with_disjoint_failures_is_kept_flaky(self):
        runner = ActionsRunner(
            attempt2={"id": 102, "status": "completed", "conclusion": "failure"},
            attempt2_jobs={"jobs": [{"id": 9003, "status": "completed", "conclusion": "failure"}]},
            logs={9001: LOG_FIRST, 9003: LOG_RERUN_DISJOINT},
        )
        guard_main("/repo", runner=runner, conn=self.conn)
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Kept Nexus merge abc123", message)
        self.assertEqual(self._row("abc123")[0], "kept_flaky")
        self.assertFalse(runner.ran("git", "revert"))

    def test_repeated_failure_is_reverted_at_the_tip(self):
        runner = ActionsRunner(
            attempt2={"id": 102, "status": "completed", "conclusion": "failure"},
            attempt2_jobs={"jobs": [{"id": 9002, "status": "completed", "conclusion": "failure"}]},
        )
        guard_main("/repo", runner=runner, conn=self.conn)
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertTrue(runner.ran("gh", "issue", "reopen", "410"))
        self.assertEqual(self._row("abc123")[0], "reverted")
        self.assertEqual(pending(self.conn), [])

    def test_missing_rerun_logs_fail_safe_to_revert(self):
        runner = ActionsRunner(
            attempt2={"id": 102, "status": "completed", "conclusion": "failure"},
            attempt2_jobs=None,  # jobs endpoint 404s -> logs missing
        )
        guard_main("/repo", runner=runner, conn=self.conn)
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertTrue(runner.ran("git", "revert"))
        self.assertEqual(self._row("abc123")[0], "reverted")

    def test_main_advanced_while_pending_reports_instead_of_reverting(self):
        runner = ActionsRunner(
            head_sha="def456",
            message="Human fix (#500)",
            runs=[{"id": 201, "head_sha": "def456", "status": "completed", "conclusion": "success"}],
            attempt2={"id": 102, "status": "completed", "conclusion": "failure"},
            attempt2_jobs={"jobs": [{"id": 9002, "status": "completed", "conclusion": "failure"}]},
        )
        claim_rerun(self.conn, "abc123", 101, FIRST_FAILED)
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("main has moved on", message)
        self.assertIn("abc123", message)
        self.assertFalse(runner.ran("git", "revert"))
        self.assertEqual(self._row("abc123")[0], "reverted")

    def test_pending_row_older_than_two_hours_is_reverted(self):
        runner = ActionsRunner(attempt2={"id": 102, "status": "in_progress"})
        claim_rerun(self.conn, "abc123", 101, FIRST_FAILED)
        old = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
        with self.conn:
            self.conn.execute(
                "UPDATE main_ci_reruns SET rerun_requested_at = ? WHERE merge_sha = 'abc123'",
                (old,),
            )
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertEqual(self._row("abc123")[0], "reverted")


if __name__ == "__main__":
    unittest.main()
