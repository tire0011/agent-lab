"""A Nexus merge that turned main red is reverted; with a database the failed CI
is rerun once and pending decisions are revisited every tick (#1027)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import modules.run_store as run_store
from modules.main_ci_rerun import claim_rerun, ensure_schema, pending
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
        head_fails=False,
        fail_steps=(),
        raise_steps=(),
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
        # Switches flipped between ticks to model a failure on one tick only.
        self.head_fails = head_fails
        self.fail_steps = [list(p) for p in fail_steps]
        self.raise_steps = [list(p) for p in raise_steps]
        self.calls = []
        self.rerun_posts = []

    def __call__(self, argv, **_kwargs):
        self.calls.append(list(argv))
        for prefix in self.raise_steps:
            if list(argv[: len(prefix)]) == prefix:
                raise subprocess.TimeoutExpired(argv, 120)
        for prefix in self.fail_steps:
            if list(argv[: len(prefix)]) == prefix:
                return subprocess.CompletedProcess(argv, 1, "", "step failed")
        if argv[:2] == ["gh", "api"] and len(argv) > 2 and argv[2] == "-X":
            self.rerun_posts.append(argv[-1])
            if self.post_fails:
                return subprocess.CompletedProcess(argv, 1, "", "POST failed")
            return subprocess.CompletedProcess(argv, 0, "", "")
        if argv[:2] == ["gh", "api"]:
            path = argv[2]
            if path.endswith("/commits/main"):
                if self.head_fails:
                    return subprocess.CompletedProcess(argv, 1, "", "HTTP 502")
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

    def count(self, *prefix):
        return sum(1 for c in self.calls if c[: len(prefix)] == list(prefix))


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


REPEATED = dict(
    attempt2={"id": 102, "status": "completed", "conclusion": "failure"},
    attempt2_jobs={"jobs": [{"id": 9002, "status": "completed", "conclusion": "failure"}]},
)


class MainGuardRetryAndFailureTests(unittest.TestCase):
    """Review fixes of #1027: failed reverts retried, unknown tip, DB errors."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = str(Path(self.temp_dir.name) / "agent.db")
        self.conn = run_store.init_db(self.db_path)
        self.addCleanup(self.conn.close)

    def _state(self, sha="abc123"):
        row = self.conn.execute(
            "SELECT state FROM main_ci_reruns WHERE merge_sha = ?", (sha,)
        ).fetchone()
        return row[0] if row else None

    def _age(self, sha="abc123", hours=3):
        old = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        with self.conn:
            self.conn.execute(
                "UPDATE main_ci_reruns SET rerun_requested_at = ? WHERE merge_sha = ?",
                (old, sha),
            )

    # (1) A failed revert is never stored as done and is retried.

    def test_failed_revert_of_repeated_failure_stays_pending_and_is_retried(self):
        runner = ActionsRunner(fail_steps=[("git", "push")], **REPEATED)
        guard_main("/repo", runner=runner, conn=self.conn)  # claim + POST
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("automatic revert failed", message)
        self.assertEqual(self._state(), "pending")
        self.assertEqual(runner.count("git", "revert"), 1)  # once per tick

        runner.fail_steps = []
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertEqual(runner.count("git", "revert"), 2)
        self.assertEqual(self._state(), "reverted")
        self.assertEqual(len(runner.rerun_posts), 1)  # rerun still requested once

    def test_failed_revert_after_post_failure_is_retried_next_tick(self):
        runner = ActionsRunner(post_fails=True, fail_steps=[("gh", "pr", "merge")])
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("automatic revert failed", message)
        self.assertEqual(self._state(), "pending")
        self.assertTrue(pending(self.conn)[0]["revert_due"])

        # Next tick: no attempt 2 exists (the POST failed), but revert_due
        # forces the revert without waiting for the 2 h timeout and without
        # a second rerun POST.
        runner.fail_steps = []
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertEqual(self._state(), "reverted")
        self.assertEqual(len(runner.rerun_posts), 1)
        self.assertEqual(runner.count("git", "revert"), 2)

    def test_failed_revert_after_timeout_is_retried_next_tick(self):
        runner = ActionsRunner(attempt2={"id": 102, "status": "in_progress"},
                               fail_steps=[("git", "fetch")])
        claim_rerun(self.conn, "abc123", 101, FIRST_FAILED)
        self._age()
        self.assertIn("automatic revert failed", guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(self._state(), "pending")
        runner.fail_steps = []
        self.assertIn("Reverted Nexus merge abc123", guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(self._state(), "reverted")

    def test_revert_step_raising_keeps_row_pending_and_guard_does_not_raise(self):
        runner = ActionsRunner(raise_steps=[("gh", "pr", "create")], **REPEATED)
        guard_main("/repo", runner=runner, conn=self.conn)
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("automatic revert failed", message)
        self.assertEqual(self._state(), "pending")
        self.assertTrue(runner.ran("git", "worktree", "remove"))

    def test_revert_landed_but_decision_not_stored_is_recorded_without_second_revert(self):
        # Crash/DB error between a successful revert and record_decision: the
        # row stays pending, the tip is now the revert commit.
        runner = ActionsRunner(**REPEATED)
        guard_main("/repo", runner=runner, conn=self.conn)
        with patch("modules.main_guard.record_decision",
                   side_effect=sqlite3.OperationalError("database is locked")):
            message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertEqual(self._state(), "pending")

        runner.head_sha = "rev999"
        runner.message = "Revert Nexus merge abc123: Do something (#410) (#411)"
        runner.runs = [{"id": 301, "head_sha": "rev999", "status": "completed", "conclusion": "success"}]
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("already reverted", message)
        self.assertEqual(self._state(), "reverted")
        self.assertEqual(runner.count("git", "revert"), 1)

    # (2) Unknown tip: revert decisions are deferred, never "main moved on".

    def test_unknown_tip_defers_a_timed_out_revert(self):
        runner = ActionsRunner(head_fails=True, attempt2={"id": 102, "status": "in_progress"})
        claim_rerun(self.conn, "abc123", 101, FIRST_FAILED)
        self._age()
        self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(self._state(), "pending")
        self.assertFalse(runner.ran("git", "revert"))

        runner.head_fails = False
        self.assertIn("Reverted Nexus merge abc123", guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(self._state(), "reverted")

    def test_unknown_tip_defers_a_repeated_failure(self):
        runner = ActionsRunner(**REPEATED)
        guard_main("/repo", runner=runner, conn=self.conn)
        runner.head_fails = True
        message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertTrue(message is None or "moved on" not in message)
        self.assertEqual(self._state(), "pending")

    def test_unknown_tip_still_keeps_a_flaky_merge(self):
        runner = ActionsRunner(attempt2={"id": 102, "status": "completed", "conclusion": "success"})
        guard_main("/repo", runner=runner, conn=self.conn)
        runner.head_fails = True
        self.assertIn("Kept Nexus merge abc123", guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(self._state(), "kept_flaky")

    # (3) SQLite errors never escape guard_main.

    def test_schema_error_falls_back_to_immediate_revert(self):
        runner = ActionsRunner()
        with patch("modules.main_guard.ensure_schema",
                   side_effect=sqlite3.OperationalError("database is locked")):
            message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertEqual(runner.rerun_posts, [])

    def test_pending_query_error_falls_back_to_immediate_revert(self):
        runner = ActionsRunner()
        with patch("modules.main_guard.pending",
                   side_effect=sqlite3.OperationalError("database is locked")):
            message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)

    def test_claim_error_falls_back_to_immediate_revert(self):
        runner = ActionsRunner()
        with patch("modules.main_guard.claim_rerun",
                   side_effect=sqlite3.OperationalError("database is locked")):
            message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertEqual(runner.rerun_posts, [])

    def test_closed_connection_does_not_raise(self):
        runner = ActionsRunner()
        conn = run_store.init_db(self.db_path)
        conn.close()
        message = guard_main("/repo", runner=runner, conn=conn)
        self.assertIn("Reverted Nexus merge abc123", message)

    def test_record_error_after_post_failure_revert_does_not_raise(self):
        runner = ActionsRunner(post_fails=True)
        with patch("modules.main_guard.record_decision",
                   side_effect=sqlite3.OperationalError("database is locked")):
            message = guard_main("/repo", runner=runner, conn=self.conn)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertEqual(self._state(), "pending")

    def test_flaky_activity_and_decision_commit_together(self):
        runner = ActionsRunner(attempt2={"id": 102, "status": "completed", "conclusion": "success"})
        guard_main("/repo", runner=runner, conn=self.conn)
        with patch("modules.main_guard.record_decision",
                   side_effect=sqlite3.OperationalError("database is locked")):
            guard_main("/repo", runner=runner, conn=self.conn)
        self.assertEqual(self._state(), "pending")
        self.assertEqual(list_activity(self.conn, entity_type="merge", entity_id="abc123"), [])
        # The next tick records it once.
        guard_main("/repo", runner=runner, conn=self.conn)
        self.assertEqual(self._state(), "kept_flaky")
        self.assertEqual(len(list_activity(self.conn, entity_type="merge", entity_id="abc123")), 1)

    # Interrupted between claim and POST, and running twice.

    def test_crash_between_claim_and_post_waits_then_reverts_on_timeout(self):
        runner = ActionsRunner()  # attempt 2 never appears
        claim_rerun(self.conn, "abc123", 101, FIRST_FAILED)
        self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        self.assertEqual(runner.rerun_posts, [])  # never a second claim/POST
        self.assertFalse(runner.ran("git", "revert"))
        self._age()
        self.assertIn("Reverted Nexus merge abc123", guard_main("/repo", runner=runner, conn=self.conn))

    def test_second_connection_does_not_rerun_twice(self):
        runner = ActionsRunner(attempt2={"id": 102, "status": "in_progress"})
        other = run_store.init_db(self.db_path)
        self.addCleanup(other.close)
        guard_main("/repo", runner=runner, conn=self.conn)
        guard_main("/repo", runner=runner, conn=other)
        self.assertEqual(len(runner.rerun_posts), 1)

    def test_pre_1027_table_without_revert_due_is_migrated(self):
        legacy = sqlite3.connect(str(Path(self.temp_dir.name) / "legacy.db"))
        self.addCleanup(legacy.close)
        legacy.execute(
            "CREATE TABLE main_ci_reruns (merge_sha TEXT PRIMARY KEY, run_id TEXT NOT NULL, "
            "rerun_requested_at TEXT NOT NULL, first_failed TEXT NOT NULL, "
            "state TEXT NOT NULL DEFAULT 'pending', decided_at TEXT NULL)"
        )
        legacy.execute(
            "INSERT INTO main_ci_reruns VALUES ('old1', '7', ?, '[]', 'pending', NULL)",
            (datetime.now(timezone.utc).isoformat(),),
        )
        legacy.commit()
        ensure_schema(legacy)
        ensure_schema(legacy)  # idempotent
        self.assertEqual(pending(legacy)[0]["revert_due"], False)


if __name__ == "__main__":
    unittest.main()
