"""#807: a confirmed closed issue keeps parked work out of re-verification for a day.

The weekly review counted 60 re-verification skips for only six experiments
with closed issues: the skip row was keyed to one ``main`` SHA, so every new
commit on ``main`` reselected the same closed work whenever its retirement was
deferred (active adoption, mailbox work). ``parked_candidates()`` now excludes
an experiment with a ``skipped:issue_closed`` verdict for 24 hours across all
main SHAs; every other verdict keeps the per-SHA rule.
"""

from __future__ import annotations

import subprocess
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from modules.experiment_service import reverify
from modules.experiment_service.reverify import (
    CLOSED_ISSUE_COOLDOWN, list_reverifications, parked_candidates, reverify_parked,
)
from tests import test_issue_718_reverify_parked as base_718
from tests.test_issue_718_reverify_parked import git


class ClosedIssueCooldownTests(unittest.TestCase):
    # Reuse the #718 repository/service setup, not its test methods.
    setUp = base_718.ReverifyParkedTests.setUp
    tearDown = base_718.ReverifyParkedTests.tearDown

    def _new_main(self, label: str) -> str:
        (self.repo / "value.txt").write_text(f"{label}\n", encoding="utf-8")
        git(self.repo, "commit", "-am", label)
        git(self.repo, "push", "origin", "main")
        return git(self.repo, "rev-parse", "HEAD")

    def _skip_closed(self) -> datetime:
        result = reverify_parked("exp", service=self.service, issue_is_open=lambda _n: False)
        self.assertEqual(result["verdict"], "skipped:issue_closed")
        return datetime.fromisoformat(list_reverifications(self.service)[0]["created_at"])

    def _insert(self, verdict: str, main_sha: str, created_at: datetime) -> None:
        self.service._conn.execute(
            """INSERT INTO reverifications
               (experiment_id, issue_number, main_commit_sha, verdict, created_at, finished_at)
               VALUES ('exp', 718, ?, ?, ?, ?)""",
            (main_sha, verdict, created_at.isoformat(), created_at.isoformat()),
        )
        self.service._conn.commit()

    # ---- the review's blocking case -------------------------------------

    def test_new_main_sha_does_not_reselect_a_closed_issue_within_a_day(self) -> None:
        self.service.add("missing")
        skipped_at = self._skip_closed()
        new_main = self._new_main("next main")

        self.assertEqual(parked_candidates(self.service, new_main), [])
        # The cheap "any parked work?" probe the worker runs before fetching
        # also sees nothing, so no fetch happens on every tick.
        self.assertEqual(parked_candidates(self.service, ""), [])
        # Still excluded just before the cooldown ends ...
        almost = skipped_at + CLOSED_ISSUE_COOLDOWN - timedelta(seconds=1)
        self.assertEqual(parked_candidates(self.service, new_main, now=almost), [])

    def test_after_the_cooldown_the_experiment_is_eligible_again(self) -> None:
        self.service.add("missing")
        skipped_at = self._skip_closed()
        new_main = self._new_main("next main")

        later = skipped_at + CLOSED_ISSUE_COOLDOWN + timedelta(seconds=1)
        self.assertEqual(parked_candidates(self.service, new_main, now=later), ["exp"])
        # ... but never for the very SHA it was already checked at.
        old_main = git(self.repo, "rev-parse", "HEAD~1")
        self.assertEqual(parked_candidates(self.service, old_main, now=later), [])

    def test_a_reopened_issue_is_checked_again_after_the_cooldown(self) -> None:
        self.service.add("missing")
        skipped_at = self._skip_closed()
        new_main = self._new_main("next main")
        later = skipped_at + CLOSED_ISSUE_COOLDOWN + timedelta(minutes=1)

        self.assertEqual(parked_candidates(self.service, new_main, now=later), ["exp"])
        with patch.object(reverify, "_now", return_value=later.isoformat()):
            result = reverify_parked(
                "exp", service=self.service, main_sha=new_main, issue_is_open=lambda _n: True,
            )
        self.assertEqual(result["verdict"], "branch_missing")

    # ---- other verdicts keep the per-SHA rule ---------------------------

    def test_other_verdicts_are_still_reselected_on_a_new_main(self) -> None:
        self.service.add("missing")
        old_main = git(self.repo, "rev-parse", "HEAD")
        now = datetime.now(timezone.utc)
        for verdict in ("skipped:no_issue", "branch_missing", "still_blocked:x", "hung_test"):
            with self.subTest(verdict=verdict):
                self.service._conn.execute("DELETE FROM reverifications")
                self._insert(verdict, old_main, now)
                self.assertEqual(parked_candidates(self.service, old_main), [])
                self.assertEqual(parked_candidates(self.service, "f" * 40), ["exp"])

    def test_cooldown_is_per_experiment(self) -> None:
        self.service.add("missing")
        self.service._conn.execute(
            """INSERT INTO experiments (id, goal, status, created_at, branch_name, error)
               VALUES ('other', 'GitHub Issue #719', 'needs_review',
                       '2026-11-13T00:00:00+00:00', 'missing',
                       'timing check failed closed: host failure')""",
        )
        self.service._conn.commit()
        self._skip_closed()

        self.assertEqual(parked_candidates(self.service, "f" * 40), ["other"])

    # ---- interrupted / repeated runs ------------------------------------

    def test_running_twice_records_one_skip_and_stays_excluded(self) -> None:
        self.service.add("missing")
        self._skip_closed()
        main = git(self.repo, "rev-parse", "origin/main")

        self.assertIsNone(reverify_parked("exp", service=self.service, issue_is_open=lambda _n: False))
        self.assertEqual(len(list_reverifications(self.service)), 1)
        self.assertEqual(parked_candidates(self.service, main), [])
        self.assertEqual(parked_candidates(self.service, main), [])

    def test_a_killed_isolated_attempt_publishes_nothing_and_starts_no_cooldown(self) -> None:
        """A worker killed before it published its outcome leaves no row behind."""
        self.service.add("missing")
        main = git(self.repo, "rev-parse", "origin/main")
        outcome = self.repo.parent / "outcome.json"

        result = reverify_parked(
            "exp", service=self.service, main_sha=main,
            issue_is_open=lambda _n: False, outcome_path=outcome,
        )
        self.assertEqual(result["verdict"], "skipped:issue_closed")
        # Only the outcome file exists; the supervisor never published it.
        self.assertTrue(outcome.exists())
        self.assertEqual(list_reverifications(self.service), [])
        self.assertEqual(parked_candidates(self.service, main), ["exp"])

    def test_a_failing_issue_lookup_starts_no_cooldown(self) -> None:
        self.service.add("missing")

        def broken(_n: int) -> bool:
            raise subprocess.CalledProcessError(1, ["gh"])

        with self.assertRaises(subprocess.CalledProcessError):
            reverify_parked("exp", service=self.service, issue_is_open=broken)
        self.assertEqual(list_reverifications(self.service), [])
        self.assertEqual(parked_candidates(self.service, "f" * 40), ["exp"])


if __name__ == "__main__":
    unittest.main()
