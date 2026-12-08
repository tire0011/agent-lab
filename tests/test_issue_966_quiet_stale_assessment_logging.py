"""Tests for Issue #966: ``stale_adoption_assessment`` is logged only on change.

The weekly review behind #943 found about 18,000 identical warning lines in 13
experiment logs in one week - one pair per ``budget_exhausted`` tick, because
``assess_failure()`` re-logged the same verdict on every candidate poll. The
last logged ``(category, detail, retryable)`` tuple is now kept per experiment
in the ``experiment_adoptions.last_stale_assessment`` column, with a fallback
that reads the last ``stale_adoption_assessment`` event from the experiment log
when the column is empty (fresh process, or a row written before #966). The
event is written only when that tuple changed; the terminal ``manual_review``
suppression from #807 is unchanged.
"""

from __future__ import annotations

import json
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch

from modules.experiment_adoption_parts.core import REVIEW_BLOCKER_GITHUB_LIFECYCLE
from modules.experiment_adoption_service import (
    ExperimentAdoptionService,
    STATUS_FAILED,
    STATUS_NEEDS_REVIEW,
)
from modules.github_work_tracking import GitHubCIVerification
from tests.test_experiment_adoption_service import AdoptionRepoFixture


class QuietStaleAssessmentFixture(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = AdoptionRepoFixture()
        self.addCleanup(self.fx.close)
        self.experiment_id = "e966000000000000000000000000000000c966"
        self.checkpoint_sha = "28399a0ad8dfca091d948b01b788fd6280b8e12b"
        self.fx.create_experiment(
            experiment_id=self.experiment_id, changed_files=["app.py"]
        )
        ref = self.fx.github_work_tracking.for_experiment(self.experiment_id)
        ref.checkpoint_sha = self.checkpoint_sha
        self.fx.github_work_tracking._persist_experiment(ref)

    # ---- helpers -------------------------------------------------------

    def _entries(self) -> list[dict]:
        path = Path(self.fx.logs) / f"{self.experiment_id}.jsonl"
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def _events(self, name: str) -> list[dict]:
        return [entry for entry in self._entries() if entry.get("event") == name]

    def _insert_adoption(self, status: str, reason: str) -> None:
        conn = sqlite3.connect(self.fx.db_path)
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO experiment_adoptions (
                        id, experiment_id, status, test_exit_code, test_output,
                        reason, target_branch, created_at, updated_at
                    ) VALUES (?, ?, ?, NULL, NULL, ?, 'main', 't', 't')
                    """,
                    (
                        "966c966c966c966c966c966c966c966c966c",
                        self.experiment_id,
                        status,
                        reason,
                    ),
                )
        finally:
            conn.close()

    def _clear_last_stale_assessment(self) -> None:
        conn = sqlite3.connect(self.fx.db_path)
        try:
            with conn:
                conn.execute(
                    "UPDATE experiment_adoptions SET last_stale_assessment = NULL "
                    "WHERE experiment_id = ?",
                    (self.experiment_id,),
                )
        finally:
            conn.close()

    def _stored_last_stale_assessment(self) -> str | None:
        conn = sqlite3.connect(self.fx.db_path)
        try:
            row = conn.execute(
                "SELECT last_stale_assessment FROM experiment_adoptions WHERE experiment_id = ?",
                (self.experiment_id,),
            ).fetchone()
        finally:
            conn.close()
        return row[0] if row else None

    def _unavailable_ci(self, reason: str) -> GitHubCIVerification:
        return GitHubCIVerification(
            status="unavailable", commit_sha="", reason=reason
        )

    def _assess(self, service, reason: str):
        with patch.object(
            self.fx.github_work_tracking, "wait_for_ci",
            return_value=self._unavailable_ci(reason),
        ):
            return service.assess_failure(self.experiment_id)

    def _fresh_service(self) -> ExperimentAdoptionService:
        """A new service object over the same DB and logs - a fresh process."""
        svc = ExperimentAdoptionService(
            experiment_service=self.fx.experiment_service,
            db_path=self.fx.db_path,
            repo_root=str(self.fx.repo),
            worktrees_root=str(self.fx.worktrees),
            lock_path=str(self.fx.lock_path) + ".fresh",
            github_work_tracking=self.fx.github_work_tracking,
        )
        self.addCleanup(svc.close)
        return svc


class QuietStaleAssessmentTests(QuietStaleAssessmentFixture):

    def test_three_identical_assessments_write_one_log_line(self):
        self._insert_adoption(STATUS_FAILED, "integration tests failed")

        assessments = [self._assess(self.fx.adoption_service, "no run for this commit") for _ in range(3)]

        for assessment in assessments:
            self.assertFalse(assessment.retryable)
            self.assertEqual(assessment.category, "no_ci_evidence")
        events = self._events("stale_adoption_assessment")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["level"], "WARNING")
        self.assertEqual(events[0]["category"], "no_ci_evidence")
        # The last logged tuple is persisted in the adoption row.
        stored = self._stored_last_stale_assessment()
        self.assertIsNotNone(stored)
        self.assertEqual(
            json.loads(stored),
            {"category": "no_ci_evidence", "detail": assessments[0].detail, "retryable": False},
        )

    def test_a_changed_detail_writes_a_second_line(self):
        self._insert_adoption(STATUS_FAILED, "integration tests failed")

        first = self._assess(self.fx.adoption_service, "no run for this commit")
        second = self._assess(self.fx.adoption_service, "still no run for this commit")
        third = self._assess(self.fx.adoption_service, "still no run for this commit")

        self.assertNotEqual(first.detail, second.detail)
        self.assertEqual(second.detail, third.detail)
        events = self._events("stale_adoption_assessment")
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["detail"], first.detail)
        self.assertEqual(events[1]["detail"], second.detail)

    def test_a_changed_retryable_flag_writes_a_second_line(self):
        self._insert_adoption(STATUS_NEEDS_REVIEW, "blocked externally")
        with patch.object(
            self.fx.adoption_service, "_review_blocker_of",
            return_value=REVIEW_BLOCKER_GITHUB_LIFECYCLE,
        ), patch.object(
            self.fx.github_work_tracking,
            "require_lifecycle_ready",
            side_effect=RuntimeError("lifecycle not configured"),
        ):
            # Blocker persists -> not retryable.
            blocked = self.fx.adoption_service.assess_failure(self.experiment_id)
            self.assertFalse(blocked.retryable)
            self.assertEqual(blocked.category, "review_blocker_persists")

        with patch.object(
            self.fx.adoption_service, "_review_blocker_of",
            return_value=REVIEW_BLOCKER_GITHUB_LIFECYCLE,
        ), patch.object(
            self.fx.github_work_tracking, "require_lifecycle_ready", return_value=None
        ):
            cleared = self.fx.adoption_service.assess_failure(self.experiment_id)
            self.assertTrue(cleared.retryable)
            self.assertEqual(cleared.category, "review_blocker_cleared")
            again = self.fx.adoption_service.assess_failure(self.experiment_id)

        self.assertEqual(again.category, "review_blocker_cleared")
        events = self._events("stale_adoption_assessment")
        # Different category and retryable: two lines, the repeat adds none.
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["level"], "WARNING")
        self.assertEqual(events[1]["level"], "INFO")

    def test_manual_review_suppression_still_holds(self):
        self._insert_adoption(STATUS_NEEDS_REVIEW, "needs a human decision")

        first = self.fx.adoption_service.assess_failure(self.experiment_id)
        second = self.fx.adoption_service.assess_failure(self.experiment_id)

        for assessment in (first, second):
            self.assertFalse(assessment.retryable)
            self.assertEqual(assessment.category, "manual_review")
        self.assertEqual(self._events("stale_adoption_assessment"), [])
        self.assertIsNone(self._stored_last_stale_assessment())

    def test_a_fresh_service_object_does_not_log_the_same_assessment_again(self):
        self._insert_adoption(STATUS_FAILED, "integration tests failed")
        self._assess(self.fx.adoption_service, "no run for this commit")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)

        fresh = self._fresh_service()
        self._assess(fresh, "no run for this commit")
        self._assess(fresh, "no run for this commit")

        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)

    def test_a_fresh_process_falls_back_to_the_experiment_log(self):
        """A row without the new column (written before #966) still suppresses.

        The fresh process finds no ``last_stale_assessment`` in the DB and reads
        the last ``stale_adoption_assessment`` event from the experiment log
        instead, so the identical verdict is not logged again.
        """
        self._insert_adoption(STATUS_FAILED, "integration tests failed")
        assessment = self._assess(self.fx.adoption_service, "no run for this commit")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)
        self._clear_last_stale_assessment()

        fresh = self._fresh_service()
        again = self._assess(fresh, "no run for this commit")

        self.assertEqual(again.category, assessment.category)
        self.assertEqual(again.detail, assessment.detail)
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)


if __name__ == "__main__":
    unittest.main()
