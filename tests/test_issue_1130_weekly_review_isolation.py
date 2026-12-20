"""#1130: a test tick must never trigger a real weekly review model call.

The weekly review spends a real (paid or subscription) model call and opens
a GitHub issue. tests/conftest.py disables it via NEXUS_WEEKLY_REVIEW=0, but
a direct ``python -m unittest`` run does not load conftest.py - and on a
fresh or ``:memory:`` database the review is always due, so a test that
starts the tick could start a real review. The tick therefore guards
``_weekly_review`` itself: only the production database may start one.
"""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import nexus_tick
from modules.run_store import DEFAULT_DB_PATH


class WeeklyReviewGuardTests(unittest.TestCase):
    def test_an_in_memory_db_never_reaches_the_review(self):
        with patch("modules.weekly_review.run") as run:
            nexus_tick._weekly_review(":memory:", "/nonexistent-repo")
        run.assert_not_called()

    def test_a_throwaway_db_never_reaches_the_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("modules.weekly_review.run") as run:
                nexus_tick._weekly_review(str(Path(tmp) / "agent.db"), tmp)
        run.assert_not_called()

    def test_the_production_db_still_reaches_the_review(self):
        with patch("modules.weekly_review.run", return_value=None) as run:
            nexus_tick._weekly_review(DEFAULT_DB_PATH, "/nonexistent-repo")
        run.assert_called_once()


class _Service:
    """Minimal stand-in for the initiative service (cf. test_issue_358)."""

    controller = None

    def __init__(self):
        self.finished = threading.Event()
        self.closed = False

    def abandoned_work(self):
        return []

    def tick(self):
        self.finished.set()
        return SimpleNamespace(acted=False, candidate=None, decision="idle", detail="")

    def close(self):
        self.closed = True


class TickIsolationTests(unittest.TestCase):
    def test_a_memory_db_tick_cannot_reach_the_weekly_review(self):
        # The #1130 scenario end to end: a test starts the tick on :memory:
        # without conftest.py having disabled the review. The review call is
        # the tripwire - it must never be reached.
        service = _Service()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(nexus_tick, "_build_service", return_value=service), \
                patch.object(nexus_tick, "_reconcile_stale_claims"), \
                patch.object(nexus_tick, "_recover_interrupted_local_drafts"), \
                patch.object(nexus_tick, "_guard_main_with_store", return_value=None), \
                patch.object(nexus_tick, "_health_check", return_value=None), \
                patch.object(nexus_tick, "_sweep_stalled_experiments"), \
                patch.object(nexus_tick, "_retire_parked_experiments"), \
                patch.object(nexus_tick, "_cleanup_expired_worktrees"), \
                patch.object(nexus_tick, "_prune_test_tmp"), \
                patch.object(nexus_tick, "_prune_old_logs"), \
                patch.object(nexus_tick, "_update_clis"), \
                patch.object(nexus_tick, "_outlook"), \
                patch.object(nexus_tick, "_shadow_replay"), \
                patch.object(nexus_tick, "_stall_alarm", return_value=None), \
                patch.object(nexus_tick, "_notify"), \
                patch("modules.nexus_status_issue.update_for"), \
                patch("modules.weekly_review.run") as review_run:
            self.assertEqual(
                nexus_tick.main(["--db-path", ":memory:", "--repo-root", tmp]), 0)
        review_run.assert_not_called()
        self.assertTrue(service.closed)


if __name__ == "__main__":
    unittest.main()
