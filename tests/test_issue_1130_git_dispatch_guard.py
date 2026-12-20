"""#1130: persistent dispatch guard after repeated identical git failures.

On 2026-12-18, 25 experiments failed within three hours with the same
``git fetch --no-tags failed: fatal: bad object worktrees/main1/HEAD``
error. The #1115 fix added a 5-minute cooldown after a single host blocker,
but that was not enough: once the cooldown expired, the next tick dispatched
another experiment into the same broken git.

This test covers the #1130 guard: after two identical host-blocker errors,
dispatch stays paused until a local git health check succeeds.

#1143 follow-up: only failures within the repeat age window count toward the
"identical failures" threshold, so ancient rows cannot keep the guard (and
its health check) engaged forever.

#1131 follow-up: a mandatory 30-minute repeat lock applies after repeated
identical failures even when the health check passes. Tests that exercise the
health-check path therefore use timestamps outside the 30-minute lock window;
tests for the lock itself live in test_issue_1131_watchreview_followup.py.
"""

from __future__ import annotations

import sqlite3
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from modules.git_worktree_health import HOST_BLOCKER_ERROR_PREFIX
from modules.nexus_initiative import (
    DECISION_HOST_BLOCKER,
    _HOST_BLOCKER_REPEAT_THRESHOLD,
    _host_blocker_signature,
)
from tests.test_nexus_initiative import InitiativeFixture


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _old_iso(minutes: int = 10) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()


_SAME_ERROR = f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails after worktree heal: fatal: bad object worktrees/main1/HEAD"
_DIFFERENT_ERROR = f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails after worktree heal: fatal: bad object worktrees/other/HEAD"


class HostBlockerSignatureTests(unittest.TestCase):
    def test_same_error_produces_same_signature(self):
        a = _host_blocker_signature(_SAME_ERROR)
        b = _host_blocker_signature(_SAME_ERROR)
        self.assertEqual(a, b)

    def test_different_errors_produce_different_signatures(self):
        a = _host_blocker_signature(_SAME_ERROR)
        b = _host_blocker_signature(_DIFFERENT_ERROR)
        self.assertNotEqual(a, b)

    def test_whitespace_is_collapsed(self):
        a = _host_blocker_signature(f"{HOST_BLOCKER_ERROR_PREFIX}git  fetch\n\tfails")
        b = _host_blocker_signature(f"{HOST_BLOCKER_ERROR_PREFIX}git fetch fails")
        self.assertEqual(a, b)


class GitDispatchGuardTests(unittest.TestCase):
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

    # --- single blocker: the #1115 cooldown still applies -------------------

    def test_single_recent_blocker_blocks_within_cooldown(self):
        self._add_failed_experiment("e1", _SAME_ERROR)
        svc = self._service()
        reason = svc._host_blocked()
        self.assertIsNotNone(reason)
        self.assertIn("host blocker", reason)

    def test_single_old_blocker_does_not_block(self):
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(10))
        svc = self._service()
        self.assertIsNone(svc._host_blocked())

    # --- two identical blockers: the #1130 guard -----------------------------

    def test_two_identical_blockers_pause_dispatch_when_git_unhealthy(self):
        # Both blockers are old enough to be outside the 5-minute cooldown
        # and outside the #1131 30-minute repeat lock, so the health check
        # decides.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(31))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(30))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=False):
            reason = svc._host_blocked()
        self.assertIsNotNone(reason)
        self.assertIn("persistently broken", reason)

    def test_two_identical_blockers_resume_when_git_healthy(self):
        # Outside the #1131 30-minute repeat lock, so the health check decides.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(31))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(30))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=True):
            reason = svc._host_blocked()
        self.assertIsNone(reason)

    def test_two_different_blockers_do_not_trigger_the_guard(self):
        # Different error signatures are not "identical failures".
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(10))
        self._add_failed_experiment("e2", _DIFFERENT_ERROR, ended=_old_iso(9))
        svc = self._service()
        self.assertIsNone(svc._host_blocked())

    def test_three_identical_blockers_pause_dispatch(self):
        # Outside the #1131 30-minute repeat lock, so the health check decides.
        for i in range(3):
            self._add_failed_experiment(f"e{i}", _SAME_ERROR, ended=_old_iso(31 + i))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=False):
            reason = svc._host_blocked()
        self.assertIsNotNone(reason)
        self.assertIn("3 identical failures", reason)

    # --- #1143: the repeat count is bounded by age ---------------------------

    def test_ancient_identical_blockers_do_not_trigger_the_guard(self):
        # #1143: identical failures older than the repeat window must not keep
        # the guard engaged - otherwise a health check failing for an
        # unrelated reason would pause dispatch indefinitely.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(60 * 3))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(60 * 2))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=False) as check:
            reason = svc._host_blocked()
        self.assertIsNone(reason)
        check.assert_not_called()

    def test_one_recent_plus_one_ancient_identical_does_not_trigger(self):
        # Only failures inside the window count toward the repeat threshold.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(10))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(60 * 5))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=False) as check:
            reason = svc._host_blocked()
        self.assertIsNone(reason)
        check.assert_not_called()

    def test_unparseable_ended_at_does_not_count_toward_the_repeat(self):
        self._add_failed_experiment("e1", _SAME_ERROR, ended="not-a-timestamp")
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(10))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=False) as check:
            reason = svc._host_blocked()
        self.assertIsNone(reason)
        check.assert_not_called()

    # --- tick integration ----------------------------------------------------

    def test_tick_stops_dispatch_when_git_persistently_broken(self):
        # Outside the #1131 30-minute repeat lock, so the health check decides.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(31))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(30))
        svc = self._service(
            issue_lister=lambda: [
                {"number": 1130, "title": "work", "body": "",
                 "author": {"login": "tire0011"}}
            ],
        )
        with patch.object(svc, "_git_health_check", return_value=False):
            decision = svc.tick()
        self.assertEqual(decision.decision, DECISION_HOST_BLOCKER)
        self.assertFalse(decision.acted)
        self.assertEqual(self.fx.controller.issues, [])

    def test_tick_proceeds_when_git_health_check_passes(self):
        # Outside the #1131 30-minute repeat lock, so the health check decides.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(31))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(30))
        svc = self._service(
            issue_lister=lambda: [
                {"number": 1130, "title": "work", "body": "",
                 "author": {"login": "tire0011"}}
            ],
        )
        with patch.object(svc, "_git_health_check", return_value=True):
            decision = svc.tick()
        self.assertNotEqual(decision.decision, DECISION_HOST_BLOCKER)

    # --- crash / interruption safety -----------------------------------------

    def test_git_health_check_failure_to_run_means_not_healthy(self):
        # If the health check itself crashes (e.g. git binary missing), the
        # guard must treat this as "not healthy" and keep dispatch paused.
        # Outside the #1131 30-minute repeat lock, so the health check decides.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(31))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(30))
        svc = self._service()
        with patch("subprocess.run", side_effect=OSError("git not found")):
            reason = svc._host_blocked()
        self.assertIsNotNone(reason)
        self.assertIn("persistently broken", reason)

    def test_health_check_runs_twice_gives_same_result(self):
        # Double-run safety: calling _host_blocked() twice must be stable.
        # Outside the #1131 30-minute repeat lock, so the health check decides.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(31))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(30))
        svc = self._service()
        with patch.object(svc, "_git_health_check", return_value=False):
            first = svc._host_blocked()
            second = svc._host_blocked()
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertEqual(first, second)

    def test_interrupted_health_check_does_not_corrupt_state(self):
        # The guard is read-only: it must not write anything that a crash
        # could leave in an inconsistent state.
        # Outside the #1131 30-minute repeat lock, so the health check decides.
        self._add_failed_experiment("e1", _SAME_ERROR, ended=_old_iso(31))
        self._add_failed_experiment("e2", _SAME_ERROR, ended=_old_iso(30))
        svc = self._service()
        with patch.object(svc, "_git_health_check", side_effect=RuntimeError("crash")):
            # A crash in the health check must not propagate.
            reason = svc._host_blocked()
        # The guard treats a crashed health check as "not healthy".
        self.assertIsNotNone(reason)


if __name__ == "__main__":
    unittest.main()
