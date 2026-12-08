"""Tests for Issue #807: terminal ``manual_review`` assessments are not re-logged.

The weekly review found 33,045 ``stale_adoption_assessment`` log entries, all
``manual_review`` with ``retryable=false`` - one experiment alone produced 936
of them in a single week. The ``manual_review`` verdicts come from stored state
and consult no live evidence, so logging them again on every candidate poll
added log volume without adding information. The guard in
``assess_failure()`` returns them before the log-level selection; the terminal
result itself is preserved, so the candidate filter still skips the experiment
on every poll.
"""

from __future__ import annotations

import json
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch

from modules.experiment_adoption_service import (
    STATUS_FAILED,
    STATUS_NEEDS_REVIEW,
)
from modules.experiment_adoption_parts.core import REVIEW_BLOCKER_GITHUB_LIFECYCLE
from modules.github_work_tracking import GitHubCIVerification
from modules.nexus_initiative import KIND_INTEGRATION, NexusInitiativeService
from tests.test_experiment_adoption_service import AdoptionRepoFixture


class _ManualReviewFixture(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = AdoptionRepoFixture()
        self.addCleanup(self.fx.close)
        self.experiment_id = "d5e7de1f0000000000000000000000000807"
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
                        "c617b97314ed4da98c539be99130c6c807",
                        self.experiment_id,
                        status,
                        reason,
                    ),
                )
        finally:
            conn.close()



class ManualReviewLoggingTests(_ManualReviewFixture):

    def test_two_candidate_polls_log_no_manual_review_assessment(self):
        """Two polls of the same terminal needs_review row stay silent.

        The assessment is still returned (terminal, not retryable), so the
        candidate filter in nexus_initiative keeps skipping the experiment -
        only the repeated log line is gone.
        """
        self._insert_adoption(STATUS_NEEDS_REVIEW, "needs a human decision")

        first = self.fx.adoption_service.assess_failure(self.experiment_id)
        second = self.fx.adoption_service.assess_failure(self.experiment_id)

        for assessment in (first, second):
            self.assertFalse(assessment.retryable)
            self.assertEqual(assessment.category, "manual_review")
        self.assertEqual(self._events("stale_adoption_assessment"), [])

    def test_a_re_evaluable_blocker_still_logs_but_only_once_per_verdict(self):
        """Only the terminal ``manual_review`` verdict is exempt from logging.

        The repeated identical verdict is logged once, not on every poll (#966).
        """
        self._insert_adoption(STATUS_FAILED, "Die Integrationstests konnten nicht erfolgreich abgeschlossen werden.")
        unavailable = GitHubCIVerification(
            status="unavailable", commit_sha="", reason="no run for this commit"
        )

        with patch.object(
            self.fx.github_work_tracking, "wait_for_ci", return_value=unavailable
        ):
            first = self.fx.adoption_service.assess_failure(self.experiment_id)
            second = self.fx.adoption_service.assess_failure(self.experiment_id)

        self.assertEqual(first.category, "no_ci_evidence")
        self.assertEqual(second.category, "no_ci_evidence")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)


class InitiativeCandidatePollTests(_ManualReviewFixture):
    """The real path: initiative candidate discovery with the real adoption service.

    The earlier attempt only called ``assess_failure()`` directly; the review
    asked for two actual candidate polls (#807).
    """

    def _initiative(self) -> NexusInitiativeService:
        svc = NexusInitiativeService(
            db_path=self.fx.db_path,
            experiment_service=self.fx.experiment_service,
            adoption_service=self.fx.adoption_service,
            controller=None,
            idea_lister=lambda: [],
        )
        self.addCleanup(svc.close)
        return svc

    def _integration_refs(self, svc: NexusInitiativeService) -> list[str]:
        return [c.ref for c in svc.candidates() if c.kind == KIND_INTEGRATION]

    def test_terminal_record_is_excluded_from_two_polls_without_log_events(self):
        self._insert_adoption(STATUS_NEEDS_REVIEW, "needs a human decision")
        svc = self._initiative()

        first = self._integration_refs(svc)
        second = self._integration_refs(svc)

        self.assertNotIn(self.experiment_id, first)
        self.assertNotIn(self.experiment_id, second)
        self.assertEqual(self._events("stale_adoption_assessment"), [])

    def test_a_fresh_service_instance_also_stays_silent(self):
        """A restarted tick (new service, same DB) must not log it either."""
        self._insert_adoption(STATUS_NEEDS_REVIEW, "needs a human decision")

        self.assertNotIn(self.experiment_id, self._integration_refs(self._initiative()))
        self.assertNotIn(self.experiment_id, self._integration_refs(self._initiative()))
        self.assertEqual(self._events("stale_adoption_assessment"), [])

    def test_a_crashing_assessment_still_skips_the_candidate(self):
        """An exception halfway through the assessment is not a reason to retry."""
        self._insert_adoption(STATUS_NEEDS_REVIEW, "needs a human decision")
        svc = self._initiative()

        with patch.object(
            self.fx.adoption_service, "_assess_failure", side_effect=RuntimeError("db gone")
        ):
            self.assertNotIn(self.experiment_id, self._integration_refs(svc))
        # The next poll works normally again and stays silent.
        self.assertNotIn(self.experiment_id, self._integration_refs(svc))
        self.assertEqual(self._events("stale_adoption_assessment"), [])

    def test_a_cleared_review_blocker_is_still_picked_and_logged_once(self):
        """Only the terminal verdict is silent; a resumable one keeps its log line.

        Two polls with the same resumable verdict produce one log line, not two
        (#966).
        """
        self._insert_adoption(
            STATUS_NEEDS_REVIEW,
            "GitHub lifecycle is not configured; needs review",
        )
        svc = self._initiative()
        with patch.object(
            self.fx.adoption_service, "_review_blocker_of", return_value=REVIEW_BLOCKER_GITHUB_LIFECYCLE
        ), patch.object(
            self.fx.github_work_tracking, "require_lifecycle_ready", return_value=None
        ):
            first = self._integration_refs(svc)
            second = self._integration_refs(svc)

        self.assertIn(self.experiment_id, first)
        self.assertIn(self.experiment_id, second)
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)


if __name__ == "__main__":
    unittest.main()
