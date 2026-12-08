"""Tests for Issue #971: the #966 log fallback/read-back covers rotated logs.

Review follow-up for #966: ``_last_logged_fingerprint_from_log`` scanned only
the last 256 KiB of the *active* experiment log. If the log was rotated, or a
noisy experiment pushed the last ``stale_adoption_assessment`` out of that
tail, a crash between writing the event and storing the state could log one
duplicate line, and a successful write could fail the read-back so the event
was logged again on the next poll. The fallback now scans the whole retained
log, newest file first - the active file plus its rotated predecessors
(``<id>-1.jsonl`` ...) - which stays bounded because the writer caps every
file at ``DEFAULT_MAX_LOG_FILE_BYTES``.
"""

from __future__ import annotations

import json
import sqlite3
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from modules.experiment_adoption_service import (
    ExperimentAdoptionService,
    STATUS_FAILED,
)
from modules.github_work_tracking import GitHubCIVerification
from tests.test_experiment_adoption_service import AdoptionRepoFixture


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class RotatedLogFallbackFixture(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = AdoptionRepoFixture()
        self.addCleanup(self.fx.close)
        self.experiment_id = "e971000000000000000000000000000000c971"
        self.checkpoint_sha = "28399a0ad8dfca091d948b01b788fd6280b8e12b"
        self.fx.create_experiment(
            experiment_id=self.experiment_id, changed_files=["app.py"]
        )
        ref = self.fx.github_work_tracking.for_experiment(self.experiment_id)
        ref.checkpoint_sha = self.checkpoint_sha
        self.fx.github_work_tracking._persist_experiment(ref)
        self._insert_adoption(STATUS_FAILED, "integration tests failed")

    # ---- helpers -------------------------------------------------------

    def _log_path(self) -> Path:
        return Path(self.fx.logs) / f"{self.experiment_id}.jsonl"

    def _entries(self) -> list[dict]:
        """All parseable entries of the experiment's retained logs (active + rotated)."""
        entries = []
        active = self._log_path()
        for path in sorted(active.parent.glob(f"{active.stem}*.jsonl")):
            # Tolerant like the reader: tests plant partial UTF-8 on purpose.
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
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
                        "971c971c971c971c971c971c971c971c971c",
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
        return GitHubCIVerification(status="unavailable", commit_sha="", reason=reason)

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

    def _rotate_active_log(self) -> Path:
        """Move the active log to its first rotated name, as the writer does."""
        active = self._log_path()
        rotated = active.parent / f"{active.stem}-1{active.suffix}"
        active.rename(rotated)
        return rotated

    def _append_noise(self, total_bytes: int) -> None:
        """Append well-formed non-assessment lines past the old 256 KiB tail."""
        line = json.dumps(
            {
                "timestamp": _utcnow(),
                "level": "INFO",
                "logger": "nexus.experiment",
                "message": "x" * 1000,
                "experiment_id": self.experiment_id,
                "phase": "execution",
                "event": "noise",
            }
        ) + "\n"
        count = total_bytes // len(line.encode("utf-8")) + 1
        with open(self._log_path(), "a", encoding="utf-8") as fh:
            for _ in range(count):
                fh.write(line)


class RotatedLogFallbackTests(RotatedLogFallbackFixture):

    def test_a_rotated_log_is_scanned_by_the_fallback(self):
        """A crash after write+rotate: the event sits in ``<id>-1.jsonl`` only."""
        self._assess(self.fx.adoption_service, "no run for this commit")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)
        self._clear_last_stale_assessment()
        self._rotate_active_log()

        fresh = self._fresh_service()
        again = self._assess(fresh, "no run for this commit")

        self.assertEqual(again.category, "no_ci_evidence")
        # No duplicate line: the rotated file was scanned, and it repaired the state.
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)
        self.assertIsNotNone(self._stored_last_stale_assessment())

    def test_a_noisy_tail_beyond_the_old_256kib_window_still_suppresses(self):
        """Noise after the event pushes it out of the old 256 KiB tail."""
        self._assess(self.fx.adoption_service, "no run for this commit")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)
        self._clear_last_stale_assessment()
        self._append_noise(512 * 1024)

        fresh = self._fresh_service()
        self._assess(fresh, "no run for this commit")
        self._assess(fresh, "no run for this commit")

        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)
        self.assertIsNotNone(self._stored_last_stale_assessment())

    def test_the_newest_event_across_active_and_rotated_files_wins(self):
        """A -> rotate -> B: the fallback must return B (active), not A (rotated)."""
        self._assess(self.fx.adoption_service, "no run for this commit")
        self._rotate_active_log()
        self._assess(self.fx.adoption_service, "still no run for this commit")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 2)
        self._clear_last_stale_assessment()

        fresh = self._fresh_service()
        self._assess(fresh, "still no run for this commit")

        # Had the fallback returned the rotated A, B would have been logged again.
        self.assertEqual(len(self._events("stale_adoption_assessment")), 2)

    def test_a_pre_966_event_in_a_rotated_file_still_suppresses(self):
        """Events without a fingerprint get it rebuilt - also in rotated files."""
        self._assess(self.fx.adoption_service, "no run for this commit")
        self._clear_last_stale_assessment()
        rotated = self._rotate_active_log()
        entries = [
            {k: v for k, v in json.loads(line).items() if k != "assessment_fingerprint"}
            for line in rotated.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rotated.write_text(
            "".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8"
        )

        self._assess(self._fresh_service(), "no run for this commit")

        # Still exactly one line overall: the rebuilt fingerprint suppressed a duplicate.
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)
        self.assertIsNotNone(self._stored_last_stale_assessment())

    def test_a_missing_log_still_returns_none_and_logs(self):
        """No log file at all (and none rotated): the verdict is logged once."""
        self._log_path().unlink(missing_ok=True)
        self._assess(self.fx.adoption_service, "no run for this commit")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)

        self._assess(self._fresh_service(), "no run for this commit")
        self.assertEqual(len(self._events("stale_adoption_assessment")), 1)


if __name__ == "__main__":
    unittest.main()
