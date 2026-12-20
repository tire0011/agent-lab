"""#1131: follow-up fixes from the 2026-12-20 weekly review.

Three problems, three fixes:

1. **Git repeat lock** (#1131 suggestion 1): after two identical host-blocker
   errors, dispatch stays locked for 30 minutes even when the git health
   check passes - the health check only exercises local git, not the remote
   fetch path that actually broke on 2026-12-18 (25 experiments, 3 hours).

2. **Worker-boundary limit detection** (#1131 suggestion 2): ClaudeWorker
   detects a usage limit in its own output and persists the cooldown via
   ``note_provider_limit``. Callers like the weekly review invoke the worker
   directly and never reach the implementation service's limit handling; on
   2026-12-15/16 Claude was called 89 times after its weekly limit was
   already exhausted.

3. **Weekly review :memory: guard + cooldown skip** (#1131 suggestion 3):
   ``weekly_review.run`` refuses ``:memory:`` databases outright and skips
   reviewers whose provider is cooling down after a usage limit.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules.git_worktree_health import HOST_BLOCKER_ERROR_PREFIX
from modules.nexus_initiative import (
    _HOST_BLOCKER_REPEAT_LOCK,
    _HOST_BLOCKER_REPEAT_THRESHOLD,
)
from tests.test_nexus_initiative import InitiativeFixture


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _old_iso(minutes: int = 10) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()


_SAME_ERROR = f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails after worktree heal: fatal: bad object worktrees/main1/HEAD"


# ---------------------------------------------------------------------------
# 1. Git repeat lock: 30 minutes even when the health check passes
# ---------------------------------------------------------------------------

class GitRepeatLockTests(unittest.TestCase):
    """#1131: a mandatory 30-minute lock after repeated identical git errors."""

    def setUp(self):
        self.fx = InitiativeFixture()

    def _add_failed_experiment(self, exp_id: str, error: str, *, ended: str | None = None) -> None:
        conn = sqlite3.connect(self.fx.db_path)
        conn.execute(
            "INSERT INTO experiments (id, goal, status, error, ended_at, created_at) "
            "VALUES (?, ?, 'failed', ?, ?, ?)",
            (exp_id, f"Goal for {exp_id}", error, ended or _now_iso(), _now_iso()),
        )
        conn.commit()
        conn.close()

    def _service(self, **kwargs):
        svc = self.fx.service(**kwargs)
        self.addCleanup(svc.close)
        return svc

    def test_lock_constant_is_30_minutes(self):
        self.assertEqual(_HOST_BLOCKER_REPEAT_LOCK, timedelta(minutes=30))

    def test_recent_identical_failures_lock_even_when_git_healthy(self):
        # Two identical failures 10 and 9 minutes ago: outside the 5-minute
        # cooldown, inside the 30-minute repeat lock. The health check passes,
        # but dispatch must still be locked.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(10))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(9))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=True) as check:
            reason = svc._host_blocked()
        self.assertIsNotNone(reason)
        self.assertIn("repeat lock", reason)
        # The health check must NOT have been reached: the lock applies first.
        check.assert_not_called()

    def test_lock_expires_after_30_minutes(self):
        # Two identical failures 31 and 30 minutes ago: the repeat lock has
        # expired, so the health check decides.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(31))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(30))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=True):
            reason = svc._host_blocked()
        self.assertIsNone(reason)

    def test_lock_expires_then_unhealthy_git_still_blocks(self):
        # After the 30-minute lock expires, an unhealthy git still blocks.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(31))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(30))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=False):
            reason = svc._host_blocked()
        self.assertIsNotNone(reason)
        self.assertIn("persistently broken", reason)

    def test_single_recent_failure_uses_short_cooldown_not_repeat_lock(self):
        # One failure within the 5-minute cooldown: the #1115 path, not the
        # #1131 repeat lock.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(2))
        svc = self._service()
        reason = svc._host_blocked()
        self.assertIsNotNone(reason)
        self.assertIn("host blocker", reason)
        self.assertNotIn("repeat lock", reason)

    def test_tick_respects_repeat_lock(self):
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(10))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(9))
        svc = self._service(
            issue_lister=lambda: [
                {"number": 1131, "title": "work", "body": "",
                 "author": {"login": "tire0011"}}
            ],
        )
        with patch.object(svc, "_git_health_check", return_value=True):
            decision = svc.tick()
        from modules.nexus_initiative import DECISION_HOST_BLOCKER
        self.assertEqual(decision.decision, DECISION_HOST_BLOCKER)
        self.assertFalse(decision.acted)


# ---------------------------------------------------------------------------
# 2. Worker-boundary limit detection in claude_worker
# ---------------------------------------------------------------------------

class ClaudeWorkerLimitDetectionTests(unittest.TestCase):
    """#1131: ClaudeWorker detects limits in its output and persists cooldowns."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        # Ensure the service_settings table exists.
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS service_settings "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )

    def _make_result(self, *, error=None, final_message=None, stderr="", stdout="", success=False):
        from modules.coding_worker import WorkerResult
        return WorkerResult(
            success=success,
            exit_code=0 if success else 1,
            stdout=stdout,
            stderr=stderr,
            runtime_ms=100,
            timed_out=False,
            stdout_truncated=False,
            stderr_truncated=False,
            thread_id=None,
            final_message=final_message,
            usage=None,
            task="test",
            working_dir="/tmp",
            sandbox="read-only",
            error=error,
            provider="claude",
        )

    def _cooldown_value(self):
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT value FROM service_settings WHERE key = 'provider_cooldown_until.claude'"
            ).fetchone()
        return row[0] if row else None

    def test_limit_in_error_field_sets_cooldown(self):
        from modules.claude_worker import ClaudeWorker
        worker = ClaudeWorker(db_path=self.db_path)
        result = self._make_result(error="You've hit your weekly limit · resets 12pm (UTC)")
        worker._note_limit_from_result(result, None, "test")
        self.assertIsNotNone(self._cooldown_value())

    def test_limit_in_final_message_sets_cooldown(self):
        # Claude can exit 0 while reporting the limit in the result message.
        from modules.claude_worker import ClaudeWorker
        worker = ClaudeWorker(db_path=self.db_path)
        result = self._make_result(
            success=True,
            final_message="You've hit your weekly limit · resets 12pm (UTC)",
        )
        worker._note_limit_from_result(result, None, "test")
        self.assertIsNotNone(self._cooldown_value())

    def test_limit_in_stderr_sets_cooldown(self):
        from modules.claude_worker import ClaudeWorker
        worker = ClaudeWorker(db_path=self.db_path)
        result = self._make_result(stderr="Error: You've hit your weekly limit")
        worker._note_limit_from_result(result, None, "test")
        self.assertIsNotNone(self._cooldown_value())

    def test_normal_output_sets_no_cooldown(self):
        from modules.claude_worker import ClaudeWorker
        worker = ClaudeWorker(db_path=self.db_path)
        result = self._make_result(success=True, final_message="All done, tests pass.")
        worker._note_limit_from_result(result, None, "test")
        self.assertIsNone(self._cooldown_value())

    def test_no_db_path_sets_no_cooldown(self):
        from modules.claude_worker import ClaudeWorker
        worker = ClaudeWorker(db_path=None)
        result = self._make_result(error="You've hit your weekly limit")
        # Must not raise even without a db_path.
        worker._note_limit_from_result(result, None, "test")

    def test_cooldown_survives_store_error(self):
        from modules.claude_worker import ClaudeWorker
        worker = ClaudeWorker(db_path="/nonexistent/dir/agent.db")
        result = self._make_result(error="You've hit your weekly limit")
        # Must not raise; best effort.
        worker._note_limit_from_result(result, None, "test")


# ---------------------------------------------------------------------------
# 3. Weekly review :memory: guard and provider cooldown skip
# ---------------------------------------------------------------------------

class WeeklyReviewMemoryGuardTests(unittest.TestCase):
    """#1131: weekly_review.run refuses :memory: databases."""

    def setUp(self):
        # conftest.py sets NEXUS_WEEKLY_REVIEW=0; re-enable so the :memory:
        # guard itself is exercised, not just the enabled() short-circuit.
        env = patch.dict(os.environ, {"NEXUS_WEEKLY_REVIEW": "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_memory_db_returns_none_without_calling_runners(self):
        from modules import weekly_review
        runner = MagicMock(return_value="report")
        result = weekly_review.run(
            ":memory:", "/tmp",
            lambda title, body: None,
            runners={"codex": runner, "claude": runner, "mistral": runner, "azure": runner},
        )
        self.assertIsNone(result)
        runner.assert_not_called()

    def test_memory_db_does_not_open_issue(self):
        from modules import weekly_review
        opened = []
        result = weekly_review.run(
            ":memory:", "/tmp",
            lambda title, body: opened.append((title, body)),
            runners={"codex": MagicMock(return_value="report")},
        )
        self.assertIsNone(result)
        self.assertEqual(opened, [])


class WeeklyReviewCooldownSkipTests(unittest.TestCase):
    """#1131: weekly_review.run skips reviewers whose provider is cooling down."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS service_settings "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
        # conftest.py sets NEXUS_WEEKLY_REVIEW=0; re-enable for these tests.
        env = patch.dict(os.environ, {"NEXUS_WEEKLY_REVIEW": "1"})
        env.start()
        self.addCleanup(env.stop)

    def _cool(self, provider: str, *, hours: int = 4) -> datetime:
        until = datetime.now(timezone.utc) + timedelta(hours=hours)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO service_settings VALUES (?, ?, ?)",
                (f"provider_cooldown_until.{provider}", until.isoformat(), until.isoformat()),
            )
        return until

    def test_cooling_down_reviewer_is_skipped(self):
        from modules import weekly_review
        self._cool("codex")
        codex_runner = MagicMock(return_value="codex report")
        claude_runner = MagicMock(return_value="claude report")
        opened = []
        result = weekly_review.run(
            self.db_path, "/tmp",
            lambda title, body: opened.append((title, body)),
            runners={"codex": codex_runner, "claude": claude_runner, "mistral": None, "azure": None},
        )
        # Codex is cooling down, so Claude must be used instead.
        codex_runner.assert_not_called()
        claude_runner.assert_called_once()
        self.assertIsNotNone(result)
        self.assertIn("claude", result)

    def test_all_cooling_down_reports_failure(self):
        from modules import weekly_review
        self._cool("codex")
        self._cool("claude")
        self._cool("mistral")
        codex_runner = MagicMock(return_value="report")
        result = weekly_review.run(
            self.db_path, "/tmp",
            lambda title, body: None,
            runners={"codex": codex_runner, "claude": codex_runner, "mistral": codex_runner, "azure": None},
        )
        codex_runner.assert_not_called()
        self.assertIsNotNone(result)
        self.assertIn("failed", result)
        self.assertIn("cooling down", result)

    def test_azure_not_affected_by_provider_cooldowns(self):
        # Azure is not an external coding provider; its cooldown key would
        # never be set by note_provider_limit. It must still run as fallback.
        from modules import weekly_review
        self._cool("codex")
        self._cool("claude")
        self._cool("mistral")
        azure_runner = MagicMock(return_value="azure report")
        opened = []
        result = weekly_review.run(
            self.db_path, "/tmp",
            lambda title, body: opened.append((title, body)),
            runners={"codex": None, "claude": None, "mistral": None, "azure": azure_runner},
        )
        azure_runner.assert_called_once()
        self.assertIsNotNone(result)
        self.assertIn("azure", result)


if __name__ == "__main__":
    unittest.main()
