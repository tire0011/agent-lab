"""Tests for the #1115 host-blocker classification.

A fetch that still fails after the worktree-admin heal raises
:class:`HostBlockerError`; the experiment is recorded with the
``host blocker: `` prefix. The initiative must not count that as an issue
attempt and must stop starting new experiments while the host blocker is
active.
"""

from __future__ import annotations

import sqlite3
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from modules.git_worktree_health import HOST_BLOCKER_ERROR_PREFIX
from modules.nexus_initiative import (
    DECISION_HOST_BLOCKER,
    _is_host_blocker,
    _is_pipeline_crash,
)
from tests.test_nexus_initiative import InitiativeFixture


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class HostBlockerClassificationTests(unittest.TestCase):
    def setUp(self):
        self.fx = InitiativeFixture()

    def _add_failed_experiment(self, exp_id: str, error: str, *, issue: int = 1115,
                               ended: str | None = None) -> None:
        conn = sqlite3.connect(self.fx.db_path)
        conn.execute(
            "INSERT INTO experiments (id, goal, status, error, ended_at, created_at) "
            "VALUES (?, ?, 'failed', ?, ?, ?)",
            (exp_id, f"Goal for {exp_id}", error, ended or _now_iso(), _now_iso()),
        )
        conn.execute(
            "INSERT INTO github_experiment_links (experiment_id, issue_number) VALUES (?, ?)",
            (exp_id, issue),
        )
        conn.commit()
        conn.close()

    def _service(self, **kwargs):
        svc = self.fx.service(**kwargs)
        self.addCleanup(svc.close)
        return svc

    # --- _is_host_blocker ---------------------------------------------------

    def test_is_host_blocker_matches_prefix(self):
        self.assertTrue(_is_host_blocker(
            "failed", f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails after worktree heal"
        ))

    def test_is_host_blocker_rejects_other_errors(self):
        self.assertFalse(_is_host_blocker("failed", "tests failed: assertion error"))
        self.assertFalse(_is_host_blocker("failed", ""))
        self.assertFalse(_is_host_blocker("succeeded", f"{HOST_BLOCKER_ERROR_PREFIX}x"))

    def test_host_blocker_is_not_a_pipeline_crash(self):
        # The two prefixes are distinct: a host blocker must not be swept into
        # the pipeline-crash counter (#467).
        error = f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails"
        self.assertTrue(_is_host_blocker("failed", error))
        self.assertFalse(_is_pipeline_crash("failed", error))

    # --- _issue_attempts ----------------------------------------------------

    def test_host_blocker_is_not_counted_as_an_attempt(self):
        self._add_failed_experiment(
            "e1", f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails after worktree heal"
        )
        svc = self._service()

        blocked, exhausted = svc._issue_attempts()

        self.assertNotIn(1115, blocked)
        self.assertNotIn(1115, exhausted)

    def test_host_blocker_does_not_exhaust_attempts(self):
        # Two host blockers must not exhaust the issue's attempts (unlike two
        # real failures, which would).
        for i in range(3):
            self._add_failed_experiment(
                f"e{i}", f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails (attempt {i})"
            )
        svc = self._service()

        blocked, exhausted = svc._issue_attempts()

        self.assertNotIn(1115, blocked)
        self.assertNotIn(1115, exhausted)

    def test_real_failure_next_to_host_blocker_still_counts(self):
        self._add_failed_experiment(
            "e1", f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails"
        )
        self._add_failed_experiment("e2", "tests failed: assertion error")
        svc = self._service()

        blocked, exhausted = svc._issue_attempts()

        # One real failure is below the attempt limit, so the issue is not
        # blocked - but the host blocker must not have added to the count.
        self.assertNotIn(1115, blocked)

    # --- _host_blocked / tick ------------------------------------------------

    def test_host_blocked_returns_reason_for_recent_blocker(self):
        self._add_failed_experiment(
            "e1", f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails after worktree heal"
        )
        svc = self._service()

        reason = svc._host_blocked()

        self.assertIsNotNone(reason)
        self.assertIn("host blocker", reason)

    def test_host_blocked_returns_none_when_cooldown_passed(self):
        old = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
        self._add_failed_experiment(
            "e1", f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails", ended=old
        )
        svc = self._service()

        self.assertIsNone(svc._host_blocked())

    def test_host_blocked_returns_none_without_blockers(self):
        svc = self._service()
        self.assertIsNone(svc._host_blocked())

    def test_tick_stops_starting_experiments_during_host_blocker(self):
        self._add_failed_experiment(
            "e1", f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails after worktree heal"
        )
        svc = self._service(
            issue_lister=lambda: [
                {"number": 1115, "title": "work", "body": "",
                 "author": {"login": "tire0011"}}
            ],
        )

        decision = svc.tick()

        self.assertEqual(decision.decision, DECISION_HOST_BLOCKER)
        self.assertFalse(decision.acted)
        self.assertEqual(self.fx.controller.issues, [])

    def test_tick_proceeds_when_host_blocker_cooldown_passed(self):
        old = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
        self._add_failed_experiment(
            "e1", f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails", ended=old
        )
        svc = self._service(
            issue_lister=lambda: [
                {"number": 1115, "title": "work", "body": "",
                 "author": {"login": "tire0011"}}
            ],
        )

        decision = svc.tick()

        self.assertNotEqual(decision.decision, DECISION_HOST_BLOCKER)


if __name__ == "__main__":
    unittest.main()
