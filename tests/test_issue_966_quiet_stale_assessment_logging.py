"""Tests for Issue #966: ``stale_adoption_assessment`` is logged only on change.

The weekly review behind #943 found about 18,000 identical warning lines in 13
experiment logs in one week - one pair per ``budget_exhausted`` tick, because
``assess_failure()`` re-logged the same verdict on every candidate poll. The
last logged ``(category, detail, retryable)`` tuple is now kept per experiment
in the ``stale_assessment_log_state`` table (its own table, so it is kept even
without an ``experiment_adoptions`` row), with a fallback that reads the last
``stale_adoption_assessment`` event from the experiment log when the DB state
is missing or differs (fresh DB, crash between write and store, failed store).
The event is written only when that tuple changed, and the state is stored
only after the event is verifiably in the log - a failed or half-written line
is logged again on the next poll rather than lost. The terminal
``manual_review`` suppression from #807 is unchanged.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from modules.central_logging import ExperimentLogger
from modules.experiment_adoption_parts.core import REVIEW_BLOCKER_GITHUB_LIFECYCLE
from modules.experiment_adoption_service import (
    ExperimentAdoptionService,
    STATUS_FAILED,
    STATUS_NEEDS_REVIEW,
)
from modules.github_work_tracking import GitHubCIVerification
from modules.run_store import init_db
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
        entries = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue  # a half-written line is not a log entry
            if isinstance(entry, dict):
                entries.append(entry)
        return entries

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
                    "DELETE FROM stale_assessment_log_state WHERE experiment_id = ?",
                    (self.experiment_id,),
                )
        finally:
            conn.close()

    def _stored_last_stale_assessment(self) -> str | None:
        conn = sqlite3.connect(self.fx.db_path)
        try:
            row = conn.execute(
                "SELECT fingerprint FROM stale_assessment_log_state WHERE experiment_id = ?",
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
        # The last logged tuple is persisted, and it is the one in the event.
        stored = self._stored_last_stale_assessment()
        self.assertIsNotNone(stored)
        self.assertEqual(stored, events[0]["assessment_fingerprint"])
        self.assertEqual(
            stored,
            ExperimentAdoptionService._assessment_fingerprint(
                "no_ci_evidence", assessments[0].detail, False
            ),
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
        """A missing DB state (fresh DB, state lost) still suppresses.

        The fresh process finds no stored state and reads the last
        ``stale_adoption_assessment`` event from the experiment log instead, so
        the identical verdict is not logged again - and the state is repaired.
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
        self.assertIsNotNone(self._stored_last_stale_assessment())

    def test_a_pre_966_event_without_fingerprint_still_suppresses(self):
        """Events logged before #966 carry no fingerprint; it is rebuilt."""
        self._insert_adoption(STATUS_FAILED, "integration tests failed")
        assessment = self._assess(self.fx.adoption_service, "no run for this commit")
        self._clear_last_stale_assessment()
        path = Path(self.fx.logs) / f"{self.experiment_id}.jsonl"
        entries = self._entries()
        for entry in entries:
            entry.pop("assessment_fingerprint", None)
        path.write_text(
            "".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8"
        )

        self._assess(self._fresh_service(), "no run for this commit")

        self.assertEqual(assessment.category, "no_ci_evidence")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)


class MissingAdoptionRowTests(QuietStaleAssessmentFixture):
    """Blocker 2 of the review of 2d79b5c9: no ``experiment_adoptions`` row."""

    def test_state_is_kept_without_an_adoption_row(self):
        for _ in range(3):
            assessment = self.fx.adoption_service.assess_failure(self.experiment_id)
            self.assertEqual(assessment.category, "not_failed")

        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)
        self.assertIsNotNone(self._stored_last_stale_assessment())
        # The state did not invent an adoption row.
        conn = sqlite3.connect(self.fx.db_path)
        try:
            count = conn.execute(
                "SELECT COUNT(*) FROM experiment_adoptions WHERE experiment_id = ?",
                (self.experiment_id,),
            ).fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(count, 0)

    def test_a_fresh_process_without_an_adoption_row_does_not_relog(self):
        self.fx.adoption_service.assess_failure(self.experiment_id)
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)

        fresh = self._fresh_service()
        fresh.assess_failure(self.experiment_id)
        fresh.assess_failure(self.experiment_id)

        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)

    def test_a_later_adoption_row_does_not_disturb_the_state(self):
        self.fx.adoption_service.assess_failure(self.experiment_id)
        self._insert_adoption(STATUS_FAILED, "integration tests failed")

        first = self._assess(self.fx.adoption_service, "no run for this commit")
        self._assess(self.fx.adoption_service, "no run for this commit")

        self.assertEqual(first.category, "no_ci_evidence")
        events = self._events("stale_adoption_assessment")
        self.assertEqual([e["category"] for e in events], ["not_failed", "no_ci_evidence"])


class _RaisingLogger:
    """An experiment logger whose ``stale_adoption_assessment`` write raises."""

    def __getattr__(self, name):
        def _write(_phase, event, *_args, **_kwargs):
            if event == "stale_adoption_assessment":
                raise OSError("disk full")

        return _write


class WriteFailureTests(QuietStaleAssessmentFixture):
    """Blocker 1 of the review of 2d79b5c9: state only after a successful write."""

    def setUp(self) -> None:
        super().setUp()
        self._insert_adoption(STATUS_FAILED, "integration tests failed")

    def test_a_raising_log_write_stores_no_state_and_the_retry_logs(self):
        svc = self.fx.adoption_service
        with patch.object(svc, "_elog", return_value=_RaisingLogger()):
            assessment = self._assess(svc, "no run for this commit")

        # The assessment itself is still returned; nothing was logged or stored.
        self.assertEqual(assessment.category, "no_ci_evidence")
        self.assertEqual(self._events("stale_adoption_assessment"), [])
        self.assertIsNone(self._stored_last_stale_assessment())

        self._assess(svc, "no run for this commit")
        self._assess(svc, "no run for this commit")

        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)
        self.assertIsNotNone(self._stored_last_stale_assessment())

    def test_a_swallowed_write_failure_stores_no_state(self):
        """ExperimentLogger hides its own write errors; the read-back sees them."""
        svc = self.fx.adoption_service
        with patch.object(ExperimentLogger, "_write_line", side_effect=OSError("disk full")):
            self._assess(svc, "no run for this commit")
            self._assess(svc, "no run for this commit")

        self.assertEqual(self._events("stale_adoption_assessment"), [])
        self.assertIsNone(self._stored_last_stale_assessment())

        self._assess(svc, "no run for this commit")
        self._assess(svc, "no run for this commit")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)

    def test_a_half_written_line_is_logged_again(self):
        """A crash mid-write leaves an unparseable fragment, which is not a log."""
        svc = self.fx.adoption_service
        real_write = ExperimentLogger._write_line

        def half_write(logger_self, line):
            real_write(logger_self, line[: len(line) // 2])
            raise OSError("crashed mid-write")

        with patch.object(ExperimentLogger, "_write_line", half_write):
            self._assess(svc, "no run for this commit")
        self.assertIsNone(self._stored_last_stale_assessment())

        self.assertEqual(self._events("stale_adoption_assessment"), [])

        fresh = self._fresh_service()
        self._assess(fresh, "no run for this commit")
        self._assess(fresh, "no run for this commit")

        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)
        self.assertIsNotNone(self._stored_last_stale_assessment())

    def test_a_crash_between_write_and_store_does_not_relog(self):
        """The event is in the log but the process died before storing the state."""
        svc = self.fx.adoption_service
        with patch.object(
            svc, "_remember_logged_assessment", side_effect=SystemExit("killed")
        ):
            with self.assertRaises(SystemExit):
                self._assess(svc, "no run for this commit")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)
        self.assertIsNone(self._stored_last_stale_assessment())

        fresh = self._fresh_service()
        self._assess(fresh, "no run for this commit")

        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)
        # The log fallback repaired the DB state.
        self.assertIsNotNone(self._stored_last_stale_assessment())

    def test_a_failed_store_with_an_older_state_does_not_relog(self):
        """DB holds verdict A, the log already has B: B is not logged again."""
        svc = self.fx.adoption_service
        self._assess(svc, "no run for this commit")
        older = self._stored_last_stale_assessment()

        with patch.object(svc, "_remember_logged_assessment", return_value=None):
            self._assess(svc, "still no run for this commit")
        self.assertEqual(self._stored_last_stale_assessment(), older)
        self.assertEqual(len(self._events("stale_adoption_assessment")), 2)

        self._assess(svc, "still no run for this commit")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 2)
        self.assertNotEqual(self._stored_last_stale_assessment(), older)

    def test_an_unreadable_db_state_falls_back_to_the_log(self):
        svc = self.fx.adoption_service
        self._assess(svc, "no run for this commit")
        with patch.object(svc, "_stored_assessment_fingerprint", return_value=None):
            self._assess(svc, "no run for this commit")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)

    def test_a_returning_earlier_verdict_is_logged_again(self):
        """A -> B -> A is two changes: three lines, not two."""
        svc = self.fx.adoption_service
        self._assess(svc, "no run for this commit")
        self._assess(svc, "still no run for this commit")
        self._assess(svc, "no run for this commit")
        self._assess(svc, "no run for this commit")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 3)


class ConcurrencyAndMigrationTests(QuietStaleAssessmentFixture):

    def test_concurrent_pollers_log_once(self):
        self._insert_adoption(STATUS_FAILED, "integration tests failed")
        svc = self.fx.adoption_service
        barrier = threading.Barrier(6)
        errors: list[BaseException] = []

        def poll():
            try:
                barrier.wait(timeout=10)
                svc.assess_failure(self.experiment_id)
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

        with patch.object(
            self.fx.github_work_tracking, "wait_for_ci",
            return_value=self._unavailable_ci("no run for this commit"),
        ):
            threads = [threading.Thread(target=poll) for _ in range(6)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)

        self.assertEqual(errors, [])
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)

    def test_concurrent_pollers_log_once_when_the_store_and_later_scans_fail(self):
        """The 2026-12-09 CI failure: 6 pollers, 6 log lines.

        The write is verifiably in the log (the post-write read-back sees it),
        but the DB store fails and every later check-time log scan comes back
        empty (e.g. a transient read error under load). Without a process-local
        record every poller then re-logs the same verdict; the in-memory
        fingerprint remembered after the verified read-back must suppress them.
        """
        self._insert_adoption(STATUS_FAILED, "integration tests failed")
        svc = self.fx.adoption_service
        barrier = threading.Barrier(6)
        errors: list[BaseException] = []

        def poll():
            try:
                barrier.wait(timeout=10)
                svc.assess_failure(self.experiment_id)
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

        original_scan = svc._last_logged_fingerprint_from_log
        scan_calls = {"count": 0}

        def flaky_scan(experiment_id):
            # First call is the winning poller's check (nothing logged yet),
            # second call its post-write read-back (the line is there); every
            # later check-time scan "fails" and reports nothing.
            scan_calls["count"] += 1
            if scan_calls["count"] == 2:
                return original_scan(experiment_id)
            return None

        with patch.object(
            self.fx.github_work_tracking, "wait_for_ci",
            return_value=self._unavailable_ci("no run for this commit"),
        ), patch.object(
            svc, "_stored_assessment_fingerprint", return_value=None
        ), patch.object(
            svc, "_remember_logged_assessment", return_value=None
        ), patch.object(
            svc, "_last_logged_fingerprint_from_log", side_effect=flaky_scan
        ):
            threads = [threading.Thread(target=poll) for _ in range(6)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)

        self.assertEqual(errors, [])
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)

    def test_the_migration_is_idempotent_and_adds_the_table_to_an_old_db(self):
        conn = sqlite3.connect(self.fx.db_path)
        try:
            with conn:
                conn.execute("DROP TABLE stale_assessment_log_state")
        finally:
            conn.close()

        for _ in range(2):
            conn = init_db(self.fx.db_path)
            try:
                columns = {
                    row[1]
                    for row in conn.execute("PRAGMA table_info(stale_assessment_log_state)")
                }
            finally:
                conn.close()
            self.assertEqual(columns, {"experiment_id", "fingerprint", "logged_at"})


if __name__ == "__main__":
    unittest.main()
