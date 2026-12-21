"""#1140: follow-up fixes from the 2026-12-20 weekly review (Wochenreview).

Covers the remaining gaps identified by the read-only analysis at HEAD d90ea83:

1. **Planning-path db_path** (#1140 finding: 89 rejected Claude calls): the
   production planning helpers ``nexus_tick._explore_with_claude`` and
   ``nexus_tick._planner`` resolve a None db_path to the persistent
   DEFAULT_DB_PATH, so the ClaudeWorker cooldown lookup/persistence in
   ``modules/claude_worker.py`` is never bypassed. The regression test
   simulates a weekly-limit rejection with exit code zero, invokes the
   planning helper repeatedly against one temp SQLite DB, asserts exactly one
   subprocess launch before reset, verifies persistence across a fresh worker
   instance, and confirms eligibility after the reset time.
2. **Local draft not_called outcome** (#1140 finding: 28/28 too_slow): covered
   by the updated ``tests/test_issue_1138_local_draft.py`` and
   ``tests/test_issue_815_local_drafts.py``; the schema migration widening the
   local_drafts CHECK constraint is tested here.
3. **Weekly review safeguards** (#1140 finding: empty :memory: database,
   save-before-publish): verified complete by the existing
   ``tests/test_issue_1150_weekly_review_followup.py`` and
   ``tests/test_weekly_review.py``; the in-memory guard and publish-before-save
   ordering are re-verified here against the current code.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

_LIMIT_NOTICE = "You've hit your weekly limit · resets 12pm (UTC)"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _completed_proc(stdout="", stderr="", returncode=0):
    proc = MagicMock(spec=subprocess.CompletedProcess)
    proc.stdout = stdout
    proc.stderr = stderr
    proc.returncode = returncode
    return proc


def _result_json(**overrides) -> str:
    payload = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "session_id": "sid-abc",
        "result": "Hello world",
        "num_turns": 1,
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }
    payload.update(overrides)
    return json.dumps(payload)


# ---------------------------------------------------------------------------
# 1. Planning-path db_path resolution
# ---------------------------------------------------------------------------

class PlanningDbPathResolutionTests(unittest.TestCase):
    """#1140: _explore_with_claude and _planner never pass None db_path.

    The 89 rejected Claude calls on 2026-12-15/16 happened because planning
    invocations could reach ClaudeWorker with db_path=None, bypassing the
    persisted cooldown lookup (_cooldown_until) and persistence
    (_enforce_limit) in modules/claude_worker.py.
    """

    def test_explore_with_claude_resolves_none_db_path_to_default(self):
        """A None db_path must become the persistent DEFAULT_DB_PATH."""
        import nexus_tick
        from modules.run_store import DEFAULT_DB_PATH

        captured = {}

        class FakeWorker:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def run(self, **kwargs):
                from modules.coding_worker import WorkerResult
                return WorkerResult(
                    success=True, exit_code=0, stdout="", stderr="", runtime_ms=1,
                    timed_out=False, stdout_truncated=False, stderr_truncated=False,
                    thread_id=None, final_message="plan", usage=None, task="t",
                    working_dir="/tmp", sandbox="read-only", error=None,
                    provider="claude",
                )

        with patch.dict(os.environ, {"AGENT_API_KEY": "test-key"}), \
                patch("modules.claude_worker.ClaudeWorker", FakeWorker):
            nexus_tick._explore_with_claude("/tmp", "prompt", db_path=None)

        self.assertEqual(captured.get("db_path"), DEFAULT_DB_PATH)
        self.assertIsNotNone(captured.get("db_path"))

    def test_explore_with_claude_keeps_explicit_db_path(self):
        """An explicit db_path passes through unchanged."""
        import nexus_tick

        captured = {}

        class FakeWorker:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def run(self, **kwargs):
                from modules.coding_worker import WorkerResult
                return WorkerResult(
                    success=True, exit_code=0, stdout="", stderr="", runtime_ms=1,
                    timed_out=False, stdout_truncated=False, stderr_truncated=False,
                    thread_id=None, final_message="plan", usage=None, task="t",
                    working_dir="/tmp", sandbox="read-only", error=None,
                    provider="claude",
                )

        with patch.dict(os.environ, {"AGENT_API_KEY": "test-key"}), \
                patch("modules.claude_worker.ClaudeWorker", FakeWorker):
            nexus_tick._explore_with_claude("/tmp", "prompt", db_path="/tmp/explicit.db")

        self.assertEqual(captured.get("db_path"), "/tmp/explicit.db")

    def test_planner_resolves_none_db_path_for_explore_and_store(self):
        """_planner resolves None once; both explore and IssuePlanner get it."""
        import nexus_tick
        from modules.run_store import DEFAULT_DB_PATH

        captured_explore = {}
        captured_planner = {}

        def fake_explore(repo_root, prompt, db_path=None):
            captured_explore["db_path"] = db_path
            return "plan"

        class FakePlanner:
            def __init__(self, complete, *, explore=None, shadow=None, rates=None, db_path=None):
                captured_planner["db_path"] = db_path
                captured_planner["explore"] = explore

        with patch("modules.nexus_planner.IssuePlanner", FakePlanner), \
                patch.object(nexus_tick, "_explore_with_claude", fake_explore), \
                patch("modules.llama_cpp_client.LlamaCppClient"), \
                patch("modules.local_model_rates.LocalModelRates"):
            planner = nexus_tick._planner("/tmp", db_path=None)
            # Invoke the explore lambda the planner captured.
            captured_planner["explore"]("prompt")

        self.assertEqual(captured_explore.get("db_path"), DEFAULT_DB_PATH)
        self.assertEqual(captured_planner.get("db_path"), DEFAULT_DB_PATH)


# ---------------------------------------------------------------------------
# 2. Planning-path cooldown regression (the 89-rejected-calls scenario)
# ---------------------------------------------------------------------------

class PlanningCooldownRegressionTests(unittest.TestCase):
    """#1140: the full cooldown flow through the planning-path worker.

    Simulates the incident: a weekly-limit rejection with exit code zero.
    After one rejection the cooldown is persisted; repeated invocations
    against the same DB never launch a second subprocess before the reset; a
    fresh worker instance (new process) also skips; after the reset time the
    provider is eligible again.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        from modules.run_store import init_db
        init_db(self.db_path).close()
        self.stdout = _result_json()
        self.stderr = ""
        self.returncode = 0

    def _worker(self, **kwargs):
        from modules.claude_worker import ClaudeWorker
        kwargs.setdefault("claude_bin", "/fake/claude")
        kwargs.setdefault("db_path", self.db_path)
        return ClaudeWorker(**kwargs)

    def _fake_run(self, cmd, **kwargs):
        if len(cmd) > 1 and cmd[1] == "auth":
            return _completed_proc(stdout=json.dumps({
                "loggedIn": True, "authMethod": "claude.ai", "subscriptionType": "pro",
            }))
        return _completed_proc(
            stdout=self.stdout, stderr=self.stderr, returncode=self.returncode,
        )

    def _cooldown_value(self):
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT value FROM service_settings "
                "WHERE key = 'provider_cooldown_until.claude'"
            ).fetchone()
        return row[0] if row else None

    def _set_cooldown(self, *, minutes: int = 60) -> str:
        until = datetime.now(timezone.utc) + timedelta(minutes=minutes)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO service_settings (key, value, updated_at) "
                "VALUES (?, ?, ?)",
                ("provider_cooldown_until.claude", until.isoformat(), _now_iso()),
            )
        return until.isoformat()

    def test_weekly_limit_rejection_cools_down_planning_calls(self):
        """Exit-zero weekly-limit rejection: one launch, then pre-flight skips.

        This is the exact incident shape from 2026-12-15/16: the CLI exits 0
        with the limit notice as the result text. The worker must convert it
        to a failure, persist the cooldown, and skip all subsequent calls
        before the reset - including from a fresh worker instance.
        """
        # The CLI answers with a standalone limit notice and exit code 0.
        self.stdout = _result_json(result=_LIMIT_NOTICE)

        with patch("subprocess.run", side_effect=self._fake_run) as mock_run:
            # First planning call: reaches the CLI, gets the rejection.
            first = self._worker().run("plan", self.tmp.name, phase="planning")
            self.assertFalse(first.success)
            self.assertIn("limit", first.error)
            launches_after_first = mock_run.call_count
            self.assertGreaterEqual(launches_after_first, 1)

            # Cooldown was persisted.
            self.assertIsNotNone(self._cooldown_value())

            # Repeated planning calls against the same DB: no new subprocess.
            for _ in range(5):
                result = self._worker().run("plan", self.tmp.name, phase="planning")
                self.assertFalse(result.success)
                self.assertIn("cooldown", result.error)
            self.assertEqual(mock_run.call_count, launches_after_first)

            # A fresh worker instance (simulating a new process) also skips.
            fresh = self._worker()
            result = fresh.run("plan", self.tmp.name, phase="planning")
            self.assertFalse(result.success)
            self.assertIn("cooldown", result.error)
            self.assertEqual(mock_run.call_count, launches_after_first)

    def test_planning_eligible_after_cooldown_reset(self):
        """After the reset time passes, planning calls reach the CLI again."""
        # Set a cooldown that has already expired.
        self._set_cooldown(minutes=-5)

        with patch("subprocess.run", side_effect=self._fake_run) as mock_run:
            result = self._worker().run("plan", self.tmp.name, phase="planning")
            self.assertTrue(result.success)
            self.assertGreaterEqual(mock_run.call_count, 1)

    def test_explore_with_claude_enforces_cooldown_end_to_end(self):
        """_explore_with_claude with an explicit temp DB enforces the cooldown.

        Patches ClaudeWorker._execute to simulate the CLI returning a
        weekly-limit rejection with exit code zero, verifying the planning
        helper passes db_path through and the cooldown flow works end-to-end:
        one rejection, then pre-flight skips with no subprocess launch.
        """
        import nexus_tick
        from modules.claude_worker import ClaudeWorker
        from modules.coding_worker import WorkerResult

        execute_count = {"n": 0}

        def fake_execute(self, cmd, task, working_dir, timeout_seconds, sandbox,
                         stall_seconds=None, on_process=None, on_heartbeat=None,
                         on_stdout_line=None, live_usage=None):
            execute_count["n"] += 1
            # Simulate the CLI exiting 0 with the limit notice as the result.
            return WorkerResult(
                success=True, exit_code=0, stdout=_result_json(result=_LIMIT_NOTICE),
                stderr="", runtime_ms=100, timed_out=False,
                stdout_truncated=False, stderr_truncated=False,
                thread_id="sid-abc", final_message=_LIMIT_NOTICE,
                usage={"input_tokens": 1, "output_tokens": 1},
                task=task, working_dir=working_dir, sandbox=sandbox,
                error=None, provider="claude",
            )

        with patch.dict(os.environ, {"AGENT_API_KEY": "test-key"}), \
                patch.object(ClaudeWorker, "_execute", fake_execute):
            # First call: reaches _execute, gets the rejection, cooldown persisted.
            with self.assertRaises(RuntimeError):
                nexus_tick._explore_with_claude(self.tmp.name, "plan", db_path=self.db_path)
            self.assertEqual(execute_count["n"], 1)
            self.assertIsNotNone(self._cooldown_value())

            # Subsequent calls: pre-flight skip, _execute never reached.
            for _ in range(3):
                with self.assertRaises(RuntimeError):
                    nexus_tick._explore_with_claude(self.tmp.name, "plan", db_path=self.db_path)
            self.assertEqual(execute_count["n"], 1)

            # A fresh worker instance (new process) also skips pre-flight.
            with self.assertRaises(RuntimeError):
                nexus_tick._explore_with_claude(self.tmp.name, "plan", db_path=self.db_path)
            self.assertEqual(execute_count["n"], 1)


# ---------------------------------------------------------------------------
# 3. Schema migration: local_drafts CHECK constraint widened for not_called
# ---------------------------------------------------------------------------

class LocalDraftsNotCalledMigrationTests(unittest.TestCase):
    """#1140: the local_drafts CHECK constraint accepts not_called.

    Tables created before #1140 have the old CHECK without not_called; the
    migration rebuilds them. New tables include not_called from the start.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")

    def _old_schema(self, conn):
        """Create local_drafts with the pre-#1140 CHECK constraint.

        Uses the exact SQL text the production code had before #1140, so the
        stored sqlite_master entry matches what _widen_local_drafts_outcome_check
        expects.
        """
        conn.executescript(
            """
        CREATE TABLE IF NOT EXISTS local_drafts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            issue INTEGER NOT NULL,
            main_sha TEXT NOT NULL,
            outcome TEXT NOT NULL DEFAULT 'running'
                CHECK (outcome IN ('running', 'interrupted', 'applied_tests_pass',
                                   'applied_tests_fail', 'edit_format', 'too_slow',
                                   'no_diff', 'error')),
            changed_files_json TEXT NULL,
            seconds REAL NOT NULL DEFAULT 0,
            test_ids_json TEXT NULL,
            diff_path TEXT NULL,
            reason TEXT NULL,
            created_at TEXT NOT NULL,
            finished_at TEXT NULL,
            claim_token TEXT NULL,
            owner_host TEXT NULL,
            owner_pid INTEGER NULL,
            owner_started TEXT NULL,
            lease_expires_at TEXT NULL,
            worktree_path TEXT NULL,
            UNIQUE(issue, main_sha)
        );

        CREATE INDEX IF NOT EXISTS idx_local_drafts_created
            ON local_drafts(created_at DESC, id DESC);
        """
        )

    def test_fresh_table_accepts_not_called(self):
        from modules.run_store.schema import _migrate_local_drafts
        conn = sqlite3.connect(self.db_path)
        try:
            _migrate_local_drafts(conn)
            conn.execute(
                "INSERT INTO local_drafts (issue, main_sha, outcome, created_at) "
                "VALUES (1, 'abc', 'not_called', ?)",
                (_now_iso(),),
            )
            conn.commit()
            row = conn.execute(
                "SELECT outcome, reason FROM local_drafts WHERE issue = 1"
            ).fetchone()
            self.assertEqual(row[0], "not_called")
        finally:
            conn.close()

    def test_migration_widens_old_check_and_preserves_rows(self):
        from modules.run_store.schema import _migrate_local_drafts
        conn = sqlite3.connect(self.db_path)
        try:
            self._old_schema(conn)
            conn.execute(
                "INSERT INTO local_drafts (issue, main_sha, outcome, created_at) "
                "VALUES (1, 'abc', 'too_slow', ?)",
                (_now_iso(),),
            )
            conn.commit()

            # not_called is rejected by the old CHECK.
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO local_drafts (issue, main_sha, outcome, created_at) "
                    "VALUES (2, 'def', 'not_called', ?)",
                    (_now_iso(),),
                )
            conn.rollback()

            # Migration widens the CHECK.
            _migrate_local_drafts(conn)

            # not_called is now accepted.
            conn.execute(
                "INSERT INTO local_drafts (issue, main_sha, outcome, reason, created_at) "
                "VALUES (2, 'def', 'not_called', 'local_too_slow', ?)",
                (_now_iso(),),
            )
            conn.commit()

            # Old rows preserved.
            rows = conn.execute(
                "SELECT issue, outcome FROM local_drafts ORDER BY issue"
            ).fetchall()
            self.assertEqual(rows, [(1, "too_slow"), (2, "not_called")])
        finally:
            conn.close()

    def test_migration_is_idempotent(self):
        from modules.run_store.schema import _migrate_local_drafts
        conn = sqlite3.connect(self.db_path)
        try:
            self._old_schema(conn)
            _migrate_local_drafts(conn)
            _migrate_local_drafts(conn)
            conn.execute(
                "INSERT INTO local_drafts (issue, main_sha, outcome, created_at) "
                "VALUES (1, 'abc', 'not_called', ?)",
                (_now_iso(),),
            )
            conn.commit()
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# 4. Weekly review safeguards re-verification
# ---------------------------------------------------------------------------

class WeeklyReviewSafeguardTests(unittest.TestCase):
    """#1140: re-verify the empty-db guard and publish-before-save ordering.

    The #1150 fix added _is_in_memory and the publish-before-save ordering;
    these tests confirm both are still in place and correct.
    """

    def setUp(self):
        # conftest.py sets NEXUS_WEEKLY_REVIEW=0 to keep the suite from
        # starting real coding agents; these tests opt in explicitly.
        env = patch.dict(os.environ, {"NEXUS_WEEKLY_REVIEW": "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_in_memory_database_is_refused(self):
        from modules import weekly_review
        self.assertTrue(weekly_review._is_in_memory(":memory:"))
        self.assertTrue(weekly_review._is_in_memory("  :memory:  "))
        self.assertTrue(weekly_review._is_in_memory("file::memory:?cache=shared"))
        self.assertFalse(weekly_review._is_in_memory("/var/lib/nexus/agent.db"))
        self.assertFalse(weekly_review._is_in_memory("file:/tmp/agent.db?mode=ro"))

    def test_run_returns_none_for_in_memory_db(self):
        from modules import weekly_review
        result = weekly_review.run(":memory:", "/tmp", lambda t, b: None)
        self.assertIsNone(result)

    def test_last_at_written_only_after_publish(self):
        """A failed review (all reviewers error) must not consume the week."""
        from modules import weekly_review

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_path = str(Path(tmp.name) / "agent.db")

        def failing_runner(prompt, root):
            raise RuntimeError("reviewer exploded")

        runners = {name: failing_runner for name in ("codex", "claude", "mistral", "azure")}
        result = weekly_review.run(db_path, "/tmp", lambda t, b: None, runners=runners)
        self.assertIsNotNone(result)
        self.assertIn("failed", result)

        # last_at must NOT be set - the week is not consumed.
        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT value FROM service_settings WHERE key = ?",
                (weekly_review.LAST_AT,),
            ).fetchone()
            self.assertIsNone(row)
        finally:
            conn.close()

    def test_last_at_written_after_successful_publish(self):
        """A published report sets last_at, last_model and last_report."""
        from modules import weekly_review

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_path = str(Path(tmp.name) / "agent.db")
        published = []

        def ok_runner(prompt, root):
            return "Everything looks fine."

        runners = {name: ok_runner for name in ("codex", "claude", "mistral", "azure")}
        result = weekly_review.run(
            db_path, "/tmp", lambda t, b: published.append((t, b)), runners=runners,
        )
        self.assertIsNotNone(result)
        self.assertIn("issue", result)
        self.assertEqual(len(published), 1)

        conn = sqlite3.connect(db_path)
        try:
            for key in (weekly_review.LAST_AT, weekly_review.LAST_MODEL, weekly_review.LAST_REPORT):
                row = conn.execute(
                    "SELECT value FROM service_settings WHERE key = ?", (key,),
                ).fetchone()
                self.assertIsNotNone(row, f"{key} should be set after publish")
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
