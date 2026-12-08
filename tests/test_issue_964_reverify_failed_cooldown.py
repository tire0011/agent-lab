"""#964: two failed re-verifications park the experiment for a day on every main SHA.

The weekly review (#943) found an experiment killed at least six times by the
45-minute watchdog in two days, adding about 285 test minutes: every verdict
other than ``skipped:issue_closed`` kept only the per-main-SHA rule, so each
new commit on ``main`` reselected the same failing branch. ``parked_candidates()``
now also excludes an experiment that has at least two ``reverifications`` rows
with a ``still_blocked:...`` or ``reverify_timeout`` verdict whose newest row is
younger than ``FAILED_REVERIFY_COOLDOWN`` (24 h, ``NEXUS_REVERIFY_FAILED_COOLDOWN_S``),
across all main SHAs. A single failed row, rows older than the cooldown, and
``skipped:issue_closed`` (which keeps its own #807 cooldown) are unaffected.
"""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from modules.experiment_service.reverify import (
    FAILED_REVERIFY_COOLDOWN, parked_candidates,
)
from tests import test_issue_718_reverify_parked as base_718

_OLD_SHA = "a" * 40
_NEW_SHA = "f" * 40


class FailedReverifyCooldownTests(unittest.TestCase):
    # Reuse the #718 repository/service setup, not its test methods.
    tearDown = base_718.ReverifyParkedTests.tearDown

    def setUp(self) -> None:
        base_718.ReverifyParkedTests.setUp(self)
        # reverifications is UNIQUE(experiment_id, main_commit_sha), so every
        # inserted row needs its own SHA unless one is given explicitly.
        self._sha_counter = 0

    def _insert(self, verdict: str, created_at: datetime, main_sha: str | None = None) -> None:
        if main_sha is None:
            self._sha_counter += 1
            main_sha = f"{self._sha_counter:040x}"
        self.service._conn.execute(
            """INSERT INTO reverifications
               (experiment_id, issue_number, main_commit_sha, verdict, created_at, finished_at)
               VALUES ('exp', 964, ?, ?, ?, ?)""",
            (main_sha, verdict, created_at.isoformat(), created_at.isoformat()),
        )
        self.service._conn.commit()

    # ---- the review's blocking case -------------------------------------

    def test_two_recent_still_blocked_rows_skip_a_new_main_sha(self) -> None:
        self.service.add("missing")
        now = datetime.now(timezone.utc)
        self._insert("still_blocked:timing check failed closed: still failing",
                     now - timedelta(hours=1))
        self._insert("still_blocked:push failed", now - timedelta(hours=2))

        self.assertEqual(parked_candidates(self.service, _NEW_SHA), [])
        # The cheap "any parked work?" probe the worker runs before fetching
        # also sees nothing, so no fetch happens on every tick.
        self.assertEqual(parked_candidates(self.service, ""), [])

    def test_a_single_still_blocked_row_is_still_selected(self) -> None:
        self.service.add("missing")
        now = datetime.now(timezone.utc)
        self._insert("still_blocked:timing check failed closed: still failing",
                     now - timedelta(hours=1))

        self.assertEqual(parked_candidates(self.service, _NEW_SHA), ["exp"])

    def test_two_rows_older_than_the_cooldown_select_the_experiment_again(self) -> None:
        self.service.add("missing")
        now = datetime.now(timezone.utc)
        old = now - FAILED_REVERIFY_COOLDOWN - timedelta(minutes=1)
        self._insert("still_blocked:first failure", old)
        self._insert("still_blocked:second failure", old - timedelta(hours=1))

        self.assertEqual(parked_candidates(self.service, _NEW_SHA), ["exp"])

    def test_excluded_until_the_cooldown_ends(self) -> None:
        self.service.add("missing")
        newest = datetime.now(timezone.utc) - timedelta(hours=1)
        self._insert("still_blocked:first failure", newest - timedelta(hours=2))
        self._insert("still_blocked:second failure", newest)

        almost = newest + FAILED_REVERIFY_COOLDOWN - timedelta(seconds=1)
        self.assertEqual(parked_candidates(self.service, _NEW_SHA, now=almost), [])
        after = newest + FAILED_REVERIFY_COOLDOWN + timedelta(seconds=1)
        self.assertEqual(parked_candidates(self.service, _NEW_SHA, now=after), ["exp"])

    # ---- which verdicts count --------------------------------------------

    def test_two_recent_timeouts_skip_a_new_main_sha(self) -> None:
        self.service.add("missing")
        now = datetime.now(timezone.utc)
        self._insert("reverify_timeout", now - timedelta(hours=1))
        self._insert("reverify_timeout", now - timedelta(hours=3))

        self.assertEqual(parked_candidates(self.service, _NEW_SHA), [])

    def test_mixed_still_blocked_and_timeout_count_together(self) -> None:
        self.service.add("missing")
        now = datetime.now(timezone.utc)
        self._insert("still_blocked:verification error", now - timedelta(hours=1))
        self._insert("reverify_timeout", now - timedelta(minutes=45))

        self.assertEqual(parked_candidates(self.service, _NEW_SHA), [])

    def test_other_verdicts_do_not_count_toward_the_failed_cooldown(self) -> None:
        self.service.add("missing")
        now = datetime.now(timezone.utc)
        for verdict in ("skipped:no_issue", "rebase_conflict", "branch_missing",
                        "hung_test", "passes_now"):
            with self.subTest(verdict=verdict):
                self.service._conn.execute("DELETE FROM reverifications")
                self.service._conn.commit()
                self._insert(verdict, now - timedelta(minutes=30))
                self._insert(verdict, now - timedelta(minutes=40))
                self.assertEqual(parked_candidates(self.service, _NEW_SHA), ["exp"])

    def test_failed_rows_accumulate_across_main_shas(self) -> None:
        self.service.add("missing")
        now = datetime.now(timezone.utc)
        self._insert("still_blocked:first", now - timedelta(hours=2), main_sha="b" * 40)
        self._insert("still_blocked:second", now - timedelta(hours=1), main_sha="c" * 40)

        self.assertEqual(parked_candidates(self.service, _NEW_SHA), [])

    # ---- interaction with the existing rules -----------------------------

    def test_cooldown_is_per_experiment(self) -> None:
        self.service.add("missing")
        self.service._conn.execute(
            """INSERT INTO experiments (id, goal, status, created_at, branch_name, error)
               VALUES ('other', 'GitHub Issue #965', 'needs_review',
                       '2026-11-13T00:00:00+00:00', 'missing',
                       'timing check failed closed: host failure')""",
        )
        self.service._conn.commit()
        now = datetime.now(timezone.utc)
        self._insert("still_blocked:first", now - timedelta(hours=2))
        self._insert("still_blocked:second", now - timedelta(hours=1))

        self.assertEqual(parked_candidates(self.service, _NEW_SHA), ["other"])

    def test_skipped_issue_closed_keeps_its_own_cooldown(self) -> None:
        self.service.add("missing")
        now = datetime.now(timezone.utc)
        # Two recent skip rows: excluded by the #807 closed-issue cooldown,
        # not by the failed cooldown (skip verdicts never count as failures).
        self._insert("skipped:issue_closed", now - timedelta(hours=1))
        self._insert("skipped:issue_closed", now - timedelta(hours=2))
        self.assertEqual(parked_candidates(self.service, _NEW_SHA), [])

        # After 24 h both cooldowns expire and the experiment is eligible again.
        later = now + FAILED_REVERIFY_COOLDOWN + timedelta(minutes=1)
        self.assertEqual(parked_candidates(self.service, _NEW_SHA, now=later), ["exp"])

    def test_the_sha_already_checked_stays_excluded_after_the_cooldown(self) -> None:
        self.service.add("missing")
        newest = datetime.now(timezone.utc) - timedelta(hours=1)
        self._insert("still_blocked:first", newest - timedelta(hours=2), main_sha=_OLD_SHA)
        self._insert("still_blocked:second", newest, main_sha="b" * 40)

        after = newest + FAILED_REVERIFY_COOLDOWN + timedelta(seconds=1)
        self.assertEqual(parked_candidates(self.service, _NEW_SHA, now=after), ["exp"])
        # ... but never for a SHA it was already checked at.
        self.assertEqual(parked_candidates(self.service, _OLD_SHA, now=after), [])

    # ---- configuration ----------------------------------------------------

    def test_env_override_changes_the_cooldown(self) -> None:
        self.service.add("missing")
        now = datetime.now(timezone.utc)
        self._insert("still_blocked:first", now - timedelta(hours=2))
        self._insert("still_blocked:second", now - timedelta(hours=1))

        # A 30-minute cooldown: both rows are older, so the experiment returns.
        with patch.dict("os.environ", {"NEXUS_REVERIFY_FAILED_COOLDOWN_S": str(30 * 60)}):
            self.assertEqual(parked_candidates(self.service, _NEW_SHA), ["exp"])
        # A 7-day cooldown: the recent rows are well within it.
        with patch.dict("os.environ", {"NEXUS_REVERIFY_FAILED_COOLDOWN_S": str(7 * 24 * 3600)}):
            self.assertEqual(parked_candidates(self.service, _NEW_SHA), [])
        # An invalid value falls back to the 24 h default.
        with patch.dict("os.environ", {"NEXUS_REVERIFY_FAILED_COOLDOWN_S": "bogus"}):
            self.assertEqual(parked_candidates(self.service, _NEW_SHA), [])


if __name__ == "__main__":
    unittest.main()
