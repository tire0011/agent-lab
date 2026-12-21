"""#1131: follow-up fixes from the 2026-12-20 weekly review, review round 2.

The first attempt (experiment f71a0374) was blocked by review with five
findings; this file covers their fixes and the robustness cases around them:

1. **Pre-flight cooldown enforcement** (finding 1): ClaudeWorker refuses to
   start any subprocess while a persisted limit cooldown is active, so direct
   callers (outlook, nexus_reviewer, weekly review) cannot keep invoking
   Claude during a confirmed cooldown. The skipped call fails with an
   overload-recognizable error so callers use their fallback - without
   reading as a *new* limit, which would re-note and extend the cooldown.
2. **Narrow limit detection** (finding 2): only confirmed provider errors and
   recognizable standalone rejection notices count. Successful output that
   discusses or quotes limits - a review of this very issue - must not cool
   Claude down.
3. **Rejections fail** (finding 3): a genuine limit response with exit code 0
   and no error flag is converted into a failed WorkerResult, so the weekly
   review cannot publish the rejection as the week's report.
4. **Every signature counts** (finding 4): the git repeat lock checks all
   qualifying signatures through the latest applicable expiry; the most
   frequent signature cannot mask a recent repeat of another one.
5. **Full lock duration** (finding 5): qualifying pairs are evaluated
   relative to their occurrence times, so failures 50 minutes apart keep the
   full 30-minute lock instead of unlocking after ~10 minutes.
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
_DIFFERENT_ERROR = f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails after worktree heal: fatal: bad object worktrees/other/HEAD"

_LIMIT_NOTICE = "You've hit your weekly limit · resets 12pm (UTC)"


# ---------------------------------------------------------------------------
# 1+4+5. Git repeat lock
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

    # --- review finding 5: the lock keeps its full duration ------------------

    def test_failures_50_minutes_apart_keep_the_full_lock(self):
        # Review finding 5: with a now-relative one-hour window the first
        # failure drops out ~10 minutes after the second and the mandatory
        # lock would end early. Evaluated pair-relative, the lock runs the
        # full 30 minutes from the second failure: 11 minutes after it,
        # dispatch must still be locked even though the first failure is
        # already 61 minutes old and outside any now-relative window.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(61))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(11))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=True) as check:
            reason = svc._host_blocked()
        self.assertIsNotNone(reason)
        self.assertIn("repeat lock", reason)
        check.assert_not_called()

    def test_pair_with_gap_over_the_repeat_window_does_not_lock(self):
        # Pin the pair-relative semantics: identical failures further apart
        # than the repeat window are not a "repeat" and lock nothing.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(100))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(10))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=True) as check:
            reason = svc._host_blocked()
        self.assertIsNone(reason)
        check.assert_not_called()

    # --- review finding 4: every qualifying signature counts -----------------

    def test_recent_repeat_of_another_signature_is_not_masked(self):
        # Review finding 4: three older failures of signature A must not mask
        # two recent failures of signature B. The old code checked the lock
        # only for the most frequent signature (A, whose lock had expired)
        # and then let the passing health check resume dispatch.
        for i, minutes in enumerate((55, 54, 53)):
            self._add_failed_experiment(f"a{i}", _SAME_ERROR, ended=_old_iso(minutes))
        self._add_failed_experiment("b0", _DIFFERENT_ERROR, ended=_old_iso(10))
        self._add_failed_experiment("b1", _DIFFERENT_ERROR, ended=_old_iso(9))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=True) as check:
            reason = svc._host_blocked()
        self.assertIsNotNone(reason)
        self.assertIn("repeat lock", reason)
        check.assert_not_called()

    def test_lock_holds_through_the_latest_expiry_across_signatures(self):
        # The reverse direction: the frequent signature carries the active
        # lock, the other an expired one - the lock holds via the latest
        # applicable expiry.
        for i, minutes in enumerate((12, 11, 10)):
            self._add_failed_experiment(f"a{i}", _SAME_ERROR, ended=_old_iso(minutes))
        self._add_failed_experiment("b0", _DIFFERENT_ERROR, ended=_old_iso(55))
        self._add_failed_experiment("b1", _DIFFERENT_ERROR, ended=_old_iso(54))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=True) as check:
            reason = svc._host_blocked()
        self.assertIsNotNone(reason)
        self.assertIn("repeat lock", reason)
        check.assert_not_called()

    # --- robustness -----------------------------------------------------------

    def test_lock_decision_is_stable_across_repeated_checks(self):
        # Twice-run safety: the guard is read-only; repeated checks during
        # the lock give the same decision (the reason string embeds the
        # remaining time, so only the decision is compared).
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(10))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(9))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=True):
            first = svc._host_blocked()
            second = svc._host_blocked()
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertIn("repeat lock", first)
        self.assertIn("repeat lock", second)

    def test_unparseable_timestamps_do_not_lock_or_crash(self):
        # Crash safety: a malformed row is skipped, not raised.
        self._add_failed_experiment("e1", _SAME_ERROR, ended="not-a-timestamp")
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(10))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=True) as check:
            reason = svc._host_blocked()
        self.assertIsNone(reason)
        check.assert_not_called()


# ---------------------------------------------------------------------------
# 2+3. Worker-boundary limit handling in claude_worker
# ---------------------------------------------------------------------------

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


def _worker_result(**overrides):
    from modules.coding_worker import WorkerResult

    defaults = dict(
        success=True, exit_code=0, stdout="", stderr="", runtime_ms=100,
        timed_out=False, stdout_truncated=False, stderr_truncated=False,
        thread_id=None, final_message=None, usage=None, task="test",
        working_dir="/tmp", sandbox="read-only", error=None, provider="claude",
    )
    defaults.update(overrides)
    return WorkerResult(**defaults)


class _ClaudeWorkerDbTests(unittest.TestCase):
    """Shared fixture: a real (temporary) run store and a fake CLI runner."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        from modules.run_store import init_db

        init_db(self.db_path).close()
        # What the fake main CLI call answers; tests override these.
        self.stdout = _result_json()
        self.stderr = ""
        self.returncode = 0

    def _worker(self, **kwargs):
        from modules.claude_worker import ClaudeWorker

        kwargs.setdefault("claude_bin", "/fake/claude")
        kwargs.setdefault("db_path", self.db_path)
        return ClaudeWorker(**kwargs)

    def _fake_run(self, cmd, **kwargs):
        # The auth-status probe and the main call share the mocked runner.
        if len(cmd) > 1 and cmd[1] == "auth":
            return _completed_proc(stdout=json.dumps({
                "loggedIn": True, "authMethod": "claude.ai", "subscriptionType": "pro",
            }))
        return _completed_proc(
            stdout=self.stdout, stderr=self.stderr, returncode=self.returncode,
        )

    def _set_cooldown(self, *, minutes: int = 60) -> str:
        until = datetime.now(timezone.utc) + timedelta(minutes=minutes)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO service_settings (key, value, updated_at) "
                "VALUES (?, ?, ?)",
                ("provider_cooldown_until.claude", until.isoformat(), _now_iso()),
            )
        return until.isoformat()

    def _cooldown_value(self):
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT value FROM service_settings "
                "WHERE key = 'provider_cooldown_until.claude'"
            ).fetchone()
        return row[0] if row else None


class ClaudeWorkerCooldownEnforcementTests(_ClaudeWorkerDbTests):
    """Review finding 1: the persisted cooldown is enforced before launch."""

    def test_active_cooldown_skips_the_call_without_any_subprocess(self):
        self._set_cooldown()
        with patch("subprocess.run", side_effect=self._fake_run) as mock_run:
            result = self._worker().run("task", self.tmp.name)
        # Not even the auth-status probe may run: the check precedes every
        # subprocess.
        mock_run.assert_not_called()
        self.assertFalse(result.success)
        self.assertIn("cooldown", result.error)

    def test_skipped_call_reads_as_overload_not_as_a_new_limit(self):
        # The implementation service falls back to another provider only for
        # overload errors; the weekly review and outlook fall back on any
        # failure. The error must not read as a *new* limit, or downstream
        # handling would re-note and extend the persisted cooldown.
        from modules.coding_provider import is_provider_limit, is_provider_overload

        self._set_cooldown()
        with patch("subprocess.run", side_effect=self._fake_run):
            result = self._worker().run("task", self.tmp.name)
        self.assertFalse(result.success)
        self.assertTrue(is_provider_overload(result.error))
        self.assertFalse(is_provider_limit(result.error))

    def test_expired_cooldown_does_not_skip(self):
        self._set_cooldown(minutes=-5)
        with patch("subprocess.run", side_effect=self._fake_run) as mock_run:
            result = self._worker().run("task", self.tmp.name)
        self.assertTrue(result.success)
        self.assertTrue(mock_run.called)

    def test_no_db_path_means_no_cooldown_check(self):
        with patch("subprocess.run", side_effect=self._fake_run) as mock_run:
            result = self._worker(db_path=None).run("task", self.tmp.name)
        self.assertTrue(result.success)
        self.assertTrue(mock_run.called)

    def test_unreadable_cooldown_store_does_not_stop_the_run(self):
        # Crash safety: a broken store must not turn the pre-flight check
        # into a pipeline crash.
        with patch("subprocess.run", side_effect=self._fake_run) as mock_run, \
                patch("modules.claude_worker.provider_cooldowns",
                      side_effect=OSError("db gone")):
            result = self._worker().run("task", self.tmp.name)
        self.assertTrue(result.success)
        self.assertTrue(mock_run.called)

    def test_repeated_skips_never_start_a_process_and_never_extend_the_cooldown(self):
        # Twice-run safety: the 2026-12-15/16 incident was 89 rejected calls;
        # skipped calls must neither reach the CLI nor re-note (extend) the
        # persisted cooldown.
        stored = self._set_cooldown()
        with patch("subprocess.run", side_effect=self._fake_run) as mock_run:
            first = self._worker().run("task", self.tmp.name)
            second = self._worker().run("task", self.tmp.name)
        mock_run.assert_not_called()
        self.assertFalse(first.success)
        self.assertFalse(second.success)
        self.assertEqual(self._cooldown_value(), stored)


class ClaudeWorkerLimitDetectionTests(_ClaudeWorkerDbTests):
    """Review findings 2+3: narrow detection; rejections become failures."""

    def test_successful_output_discussing_limits_sets_no_cooldown(self):
        # Review finding 2: a review quoting this issue's limit line must not
        # disable Claude. The final message discusses the limit at length.
        self.stdout = _result_json(result=(
            "Wochenreview: 89 Aufrufe scheiterten mit 'You've hit your weekly "
            "limit' zwischen 15.12. und 16.12. Die Planung meldete den Fehler "
            "86 mal, das Review 2 mal. Empfehlung: Cooldowns vor jedem Start "
            "durchsetzen und den Anbieter bis zum Ruecksetzzeitpunkt "
            "ueberspringen."
        ))
        with patch("subprocess.run", side_effect=self._fake_run):
            result = self._worker().run("task", self.tmp.name)
        self.assertTrue(result.success)
        self.assertIsNone(self._cooldown_value())

    def test_streamed_tool_output_quoting_limits_sets_no_cooldown(self):
        # The stdout of a successful run is never scanned: a streamed
        # assistant event can quote the limit line while the final result is
        # an ordinary report.
        quote = json.dumps({
            "type": "assistant",
            "message": {
                "id": "m1",
                "content": [
                    {"type": "text",
                     "text": "Issue #1131 says: You've hit your weekly limit"},
                    {"type": "tool_use", "name": "Read", "input": {}},
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        })
        self.stdout = quote + "\n" + _result_json(result="Review report, all fine.")
        with patch("subprocess.run", side_effect=self._fake_run):
            result = self._worker().run("task", self.tmp.name)
        self.assertTrue(result.success)
        self.assertEqual(result.final_message, "Review report, all fine.")
        self.assertIsNone(self._cooldown_value())

    def test_standalone_rejection_with_exit_zero_fails_and_cools_down(self):
        # Review findings 2+3: the genuine shape from the incident - exit 0,
        # no is_error flag, the result text is nothing but the notice. It must
        # be converted into a FAILED result and persist the cooldown.
        self.stdout = _result_json(result=_LIMIT_NOTICE)
        with patch("subprocess.run", side_effect=self._fake_run):
            result = self._worker().run("task", self.tmp.name)
        self.assertFalse(result.success)
        self.assertIn("limit", result.error)
        self.assertIsNotNone(self._cooldown_value())

    def test_error_flagged_limit_response_fails_and_cools_down(self):
        self.stdout = _result_json(is_error=True, subtype="error", result=_LIMIT_NOTICE)
        with patch("subprocess.run", side_effect=self._fake_run):
            result = self._worker().run("task", self.tmp.name)
        self.assertFalse(result.success)
        self.assertIsNotNone(self._cooldown_value())

    def test_failed_run_with_standalone_notice_on_stderr_cools_down(self):
        self.returncode = 1
        self.stdout = ""
        self.stderr = f"Error: {_LIMIT_NOTICE}"
        with patch("subprocess.run", side_effect=self._fake_run):
            result = self._worker().run("task", self.tmp.name)
        self.assertFalse(result.success)
        self.assertIsNotNone(self._cooldown_value())

    def test_failed_run_quoting_limits_in_a_transcript_sets_no_cooldown(self):
        # A failed run whose output merely discusses limits is not a
        # confirmed rejection either.
        self.returncode = 1
        self.stdout = _result_json(result=(
            "Partial transcript: the issue text contains 'You've hit your "
            "weekly limit' among many other lines of evidence and analysis."
        ))
        with patch("subprocess.run", side_effect=self._fake_run):
            result = self._worker().run("task", self.tmp.name)
        self.assertFalse(result.success)
        self.assertIsNone(self._cooldown_value())

    def test_normal_success_sets_no_cooldown(self):
        with patch("subprocess.run", side_effect=self._fake_run):
            result = self._worker().run("task", self.tmp.name)
        self.assertTrue(result.success)
        self.assertIsNone(self._cooldown_value())

    def test_cooldown_store_error_still_fails_the_rejection(self):
        # Crash safety: if persisting the cooldown fails, the run must not
        # crash - and the rejection must still surface as a failure so
        # callers fall back.
        self.stdout = _result_json(result=_LIMIT_NOTICE)
        with patch("subprocess.run", side_effect=self._fake_run), \
                patch("modules.claude_worker.note_provider_limit",
                      side_effect=OSError("db gone")):
            result = self._worker().run("task", self.tmp.name)
        self.assertFalse(result.success)
        self.assertIn("limit", result.error)

    def test_rejection_then_next_call_is_skipped_pre_flight(self):
        # End-to-end for the incident: after one genuine rejection the next
        # call never reaches the CLI - the 89-rejected-calls loop cannot
        # repeat.
        self.stdout = _result_json(result=_LIMIT_NOTICE)
        with patch("subprocess.run", side_effect=self._fake_run) as mock_run:
            first = self._worker().run("task", self.tmp.name)
            self.assertFalse(first.success)
            calls_after_first = mock_run.call_count
            second = self._worker().run("task", self.tmp.name)
        self.assertFalse(second.success)
        self.assertIn("cooldown", second.error)
        self.assertEqual(mock_run.call_count, calls_after_first)

    def test_enforce_limit_is_idempotent_on_an_already_converted_result(self):
        # Twice-run safety for the enforcement step itself: re-processing an
        # already converted rejection must not change the result or extend
        # the cooldown.
        from modules.claude_worker import ClaudeWorker

        worker = self._worker()
        rejection = _worker_result(final_message=_LIMIT_NOTICE)
        first = worker._enforce_limit(rejection, None, "test")
        stored = self._cooldown_value()
        second = worker._enforce_limit(first, None, "test")
        self.assertFalse(first.success)
        self.assertFalse(second.success)
        self.assertEqual(first.error, second.error)
        self.assertEqual(self._cooldown_value(), stored)


# ---------------------------------------------------------------------------
# 3. The weekly review cannot publish a limit rejection
# ---------------------------------------------------------------------------

class WeeklyReviewRejectionTests(unittest.TestCase):
    """Review finding 3: a limit rejection must not become the week's report."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        from modules.run_store import init_db

        init_db(self.db_path).close()
        # conftest.py sets NEXUS_WEEKLY_REVIEW=0; re-enable so the review path
        # itself is exercised.
        env = patch.dict(os.environ, {"NEXUS_WEEKLY_REVIEW": "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_run_claude_raises_on_a_converted_rejection(self):
        from modules.claude_worker import ClaudeWorker
        from modules import weekly_review

        rejection = _worker_result(final_message=_LIMIT_NOTICE)
        with patch.object(ClaudeWorker, "_execute", return_value=rejection), \
                patch("modules.claude_worker.claude_subscription_active",
                      return_value=True):
            with self.assertRaises(RuntimeError):
                weekly_review._run_claude("prompt", self.tmp.name, self.db_path)
        # The cooldown was persisted at the worker boundary.
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT value FROM service_settings "
                "WHERE key = 'provider_cooldown_until.claude'"
            ).fetchone()
        self.assertIsNotNone(row)

    def test_weekly_review_falls_back_and_publishes_no_rejection(self):
        from modules.claude_worker import ClaudeWorker
        from modules import weekly_review

        # Claude is tried first (the last review ran on codex), hits its
        # limit; the review must fall back to the next explorer and must not
        # publish the rejection text as the report.
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO service_settings (key, value, updated_at) "
                "VALUES (?, ?, ?)",
                ("nexus.weekly_review.last_model", "codex", _now_iso()),
            )
        rejection = _worker_result(final_message=_LIMIT_NOTICE)
        mistral_runner = MagicMock(return_value="Mistral report.")
        opened = []
        with patch.object(ClaudeWorker, "_execute", return_value=rejection), \
                patch("modules.claude_worker.claude_subscription_active",
                      return_value=True):
            line = weekly_review.run(
                self.db_path, self.tmp.name,
                lambda title, body: opened.append((title, body)),
                runners={
                    "claude": lambda prompt, root: weekly_review._run_claude(
                        prompt, root, self.db_path),
                    "mistral": mistral_runner,
                    "codex": None,
                    "azure": None,
                },
            )
        self.assertIsNotNone(line)
        self.assertIn("mistral", line)
        mistral_runner.assert_called_once()
        self.assertEqual(len(opened), 1)
        self.assertIn("Mistral report.", opened[0][1])
        self.assertNotIn("weekly limit", opened[0][1])


# ---------------------------------------------------------------------------
# Weekly review :memory: guard and provider cooldown skip (round 1, unchanged)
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
