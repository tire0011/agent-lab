"""#935: review follow-up for #932.

- ``_force_status`` must not raise "cannot start a transaction within a
  transaction" when ``expected_status`` is given while the shared connection
  already holds an uncommitted implicit transaction; the guarded write still
  has to be atomic.
- A guarded write that is skipped must say why: which guard (wrong status,
  cancelled or stalled) and what the current status is. ``_fail_resume``
  surfaces that reason in its warning.
- End to end: a resumed worktree whose implementation is staged but NOT
  committed is committed and merged by the adoption pipeline.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

from modules.experiment_service import (
    STATUS_CANCELLED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_QUEUED,
    STATUS_SUCCEEDED,
    STATUS_VERIFYING,
    ExperimentService,
)
from modules.experiment_service.resume import _fail_resume, resume_interrupted
from tests.test_experiment_adoption_service import AdoptionRepoFixture, git

NOW = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
_CID = ("-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q")


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


class _RaisingWorker:
    """Fake coding worker that fails the test on any call."""

    def __getattr__(self, name: str):
        def _raise(*args, **kwargs):
            raise AssertionError(f"coding-provider call during resume: {name}")
        return _raise


def _raising_factory(_path: str):
    return _RaisingWorker()


class _ServiceFixture(unittest.TestCase):
    """Minimal ExperimentService on a throwaway database."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = str(root / "agent.db")
        self.service = ExperimentService(
            selection_worker=_RaisingWorker(),
            worker_factory=_raising_factory,
            local_worker_factory=_raising_factory,
            plan_worker_factory=_raising_factory,
            timing_repair_worker_factory=_raising_factory,
            db_path=self.db_path,
            repo_root=str(root),
            worktrees_root=str(root / "worktrees"),
            experiment_log_dir=str(root / "logs"),
        )
        self.addCleanup(self.service.close)

    def _row(self, experiment_id: str) -> dict:
        row = self.service._conn.execute(
            "SELECT status, error FROM experiments WHERE id=?", (experiment_id,)
        ).fetchone()
        return dict(row)

    def _set_status(self, experiment_id: str, status: str, error: str | None = None) -> None:
        with self.service._lock, self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status=?, error=? WHERE id=?",
                (status, error, experiment_id),
            )


class ForceStatusTransactionGuardTests(_ServiceFixture):
    """#935: the explicit BEGIN IMMEDIATE must not fire inside an open transaction."""

    def test_expected_status_update_inside_open_implicit_transaction(self) -> None:
        exp = self.service.create_experiment("guard me")
        self.assertEqual(self._row(exp.id)["status"], STATUS_QUEUED)
        # Open an uncommitted implicit transaction on the shared connection,
        # like a caller that wrote earlier and has not committed yet.
        self.service._conn.execute(
            "UPDATE experiments SET goal=? WHERE id=?", ("still open", exp.id)
        )
        self.assertTrue(self.service._conn.in_transaction)

        skip_reasons: list[str] = []
        updated = self.service._force_status(
            exp.id, STATUS_VERIFYING, expected_status=STATUS_QUEUED,
            skip_reasons=skip_reasons,
        )

        self.assertTrue(updated)
        self.assertEqual(skip_reasons, [])
        self.assertEqual(self._row(exp.id)["status"], STATUS_VERIFYING)

    def test_expected_status_skip_inside_open_implicit_transaction_reports_reason(self) -> None:
        exp = self.service.create_experiment("guard me")
        self.service._conn.execute(
            "UPDATE experiments SET goal=? WHERE id=?", ("still open", exp.id)
        )
        self.assertTrue(self.service._conn.in_transaction)

        skip_reasons: list[str] = []
        with self.assertLogs("modules.experiment_service", level="WARNING"):
            updated = self.service._force_status(
                exp.id, STATUS_FAILED, expected_status=STATUS_SUCCEEDED,
                skip_reasons=skip_reasons,
            )

        self.assertFalse(updated)
        self.assertEqual(len(skip_reasons), 1)
        self.assertIn("status guard", skip_reasons[0])
        self.assertIn(STATUS_SUCCEEDED, skip_reasons[0])
        self.assertIn(STATUS_QUEUED, skip_reasons[0])
        # The guarded write was skipped: the row is untouched.
        self.assertEqual(self._row(exp.id)["status"], STATUS_QUEUED)

    def test_update_without_expected_status_unchanged_inside_open_transaction(self) -> None:
        exp = self.service.create_experiment("guard me")
        self.service._conn.execute(
            "UPDATE experiments SET goal=? WHERE id=?", ("still open", exp.id)
        )
        self.assertTrue(self.service._conn.in_transaction)
        self.assertTrue(self.service._force_status(exp.id, STATUS_VERIFYING))
        self.assertEqual(self._row(exp.id)["status"], STATUS_VERIFYING)


class ForceStatusSkipReasonTests(_ServiceFixture):
    """#935: a skipped guarded write names the guard and the current status."""

    def test_wrong_status_guard_reports_expected_and_current(self) -> None:
        exp = self.service.create_experiment("guard me")
        skip_reasons: list[str] = []
        with self.assertLogs("modules.experiment_service", level="WARNING") as logs:
            updated = self.service._force_status(
                exp.id, STATUS_FAILED, expected_status=STATUS_VERIFYING,
                skip_reasons=skip_reasons,
            )
        self.assertFalse(updated)
        self.assertEqual(len(skip_reasons), 1)
        self.assertIn("status guard", skip_reasons[0])
        self.assertIn(f"expected {STATUS_VERIFYING!r}", skip_reasons[0])
        self.assertIn(f"current status {STATUS_QUEUED!r}", skip_reasons[0])
        self.assertTrue(any("status guard" in line for line in logs.output))
        self.assertEqual(self._row(exp.id)["status"], STATUS_QUEUED)

    def test_missing_row_reports_none_as_current_status(self) -> None:
        skip_reasons: list[str] = []
        with self.assertLogs("modules.experiment_service", level="WARNING"):
            updated = self.service._force_status(
                "f" * 32, STATUS_FAILED, expected_status=STATUS_VERIFYING,
                skip_reasons=skip_reasons,
            )
        self.assertFalse(updated)
        self.assertEqual(len(skip_reasons), 1)
        self.assertIn("current status None", skip_reasons[0])

    def test_cancelled_guard_reports_cancelled(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_CANCELLED, "cancelled by operator")
        skip_reasons: list[str] = []
        with self.assertLogs("modules.experiment_service", level="WARNING") as logs:
            updated = self.service._force_status(
                exp.id, STATUS_FAILED, error="boom", skip_reasons=skip_reasons,
            )
        self.assertFalse(updated)
        self.assertEqual(len(skip_reasons), 1)
        self.assertIn("cancelled guard", skip_reasons[0])
        self.assertIn(STATUS_CANCELLED, skip_reasons[0])
        self.assertTrue(any("cancelled guard" in line for line in logs.output))
        row = self._row(exp.id)
        self.assertEqual(row["status"], STATUS_CANCELLED)
        self.assertEqual(row["error"], "cancelled by operator")

    def test_stalled_guard_reports_failed_status_and_error(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_FAILED, "stalled: no progress for 600s in phase verifying")
        skip_reasons: list[str] = []
        with self.assertLogs("modules.experiment_service", level="WARNING") as logs:
            updated = self.service._force_status(
                exp.id, STATUS_FAILED, error="other", skip_reasons=skip_reasons,
            )
        self.assertFalse(updated)
        self.assertEqual(len(skip_reasons), 1)
        self.assertIn("stalled guard", skip_reasons[0])
        self.assertIn(f"{STATUS_FAILED!r}", skip_reasons[0])
        self.assertIn("stalled:", skip_reasons[0])
        self.assertTrue(any("stalled guard" in line for line in logs.output))
        row = self._row(exp.id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertEqual(row["error"], "stalled: no progress for 600s in phase verifying")

    def test_successful_write_reports_no_reason(self) -> None:
        exp = self.service.create_experiment("guard me")
        skip_reasons: list[str] = []
        updated = self.service._force_status(
            exp.id, STATUS_VERIFYING, expected_status=STATUS_QUEUED,
            skip_reasons=skip_reasons,
        )
        self.assertTrue(updated)
        self.assertEqual(skip_reasons, [])


class FailResumeWarningTests(_ServiceFixture):
    """#935: the _fail_resume skip warning names the guard and current status."""

    def test_warning_includes_current_status_when_cancelled(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_CANCELLED, "cancelled by operator")
        with self.assertLogs("modules.experiment_service", level="WARNING") as logs:
            _fail_resume(self.service, exp.id, NOW.isoformat(), "resume blew up")
        row = self._row(exp.id)
        self.assertEqual(row["status"], STATUS_CANCELLED)
        # expected_status is checked first, so the reported guard is the status
        # guard - but it must name the current status, which is 'cancelled'.
        self.assertTrue(
            any(
                "not recorded" in line and "status guard" in line
                and f"current status {STATUS_CANCELLED!r}" in line and exp.id in line
                for line in logs.output
            ),
            msg=f"expected the guard reason in the skip warning, got: {logs.output}",
        )

    def test_warning_includes_wrong_status_reason_with_current_status(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_FAILED, "stalled: worker did not progress")
        with self.assertLogs("modules.experiment_service", level="WARNING") as logs:
            _fail_resume(self.service, exp.id, NOW.isoformat(), "resume blew up")
        row = self._row(exp.id)
        # The stall verdict stands; the failure write was skipped.
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertEqual(row["error"], "stalled: worker did not progress")
        self.assertTrue(
            any(
                "not recorded" in line and "status guard" in line
                and f"current status {STATUS_FAILED!r}" in line and "stalled:" in line
                for line in logs.output
            ),
            msg=f"expected the guard reason in the skip warning, got: {logs.output}",
        )

    def test_recorded_failure_still_works_without_reason(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_VERIFYING)
        _fail_resume(self.service, exp.id, NOW.isoformat(), "resume blew up")
        row = self._row(exp.id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertEqual(row["error"], "resume blew up")


class ResumedWorktreeAdoptionTests(unittest.TestCase):
    """#935 end to end: a resumed, staged-but-uncommitted worktree is committed
    and merged through the real adoption pipeline."""

    def setUp(self) -> None:
        self.fx = AdoptionRepoFixture()
        self.addCleanup(self.fx.close)

    def test_resumed_staged_worktree_is_committed_and_merged_by_adoption(self) -> None:
        experiment_id = "e" * 32
        self.fx.create_experiment(
            experiment_id=experiment_id,
            changed_files=["app.py", "feature.py"],
            extra_untracked={"feature.py": "FEATURE = True\n"},
        )
        service = self.fx.experiment_service
        base_sha = git(self.fx.repo, "rev-parse", "HEAD").stdout.strip()
        # Park the run the way a service restart does: interrupted, pending
        # resume, worktree pointing at the (dirty) parked implementation.
        with service._lock, service._conn:
            service._conn.execute(
                "UPDATE experiments SET status=?, resume_pending=1, resume_count=0, "
                "base_commit_sha=?, error=? WHERE id=?",
                (STATUS_INTERRUPTED, base_sha, "interrupted by service restart", experiment_id),
            )
        worktree = Path(service.get_experiment(experiment_id).worktree_path)

        def verify(experiment_id, worktree_path, elog, **kwargs):
            stat, _diff, diff_issue = service._verification_diff(worktree_path, elog)
            self.assertFalse(diff_issue)
            service._force_status(
                experiment_id, STATUS_SUCCEEDED, ended_at=NOW.isoformat(), error=None,
                git_status=git(Path(worktree_path), "status", "--short",
                               "--untracked-files=all").stdout,
                diff_stat=stat,
                quality_evaluation_json=json.dumps({
                    "outcome": "pass",
                    "reason": "ok",
                    "changed_files": ["app.py", "feature.py"],
                }),
            )
            return service.get_experiment(experiment_id)

        service._verify = MagicMock(side_effect=verify)

        self.assertEqual(resume_interrupted(service, NOW), experiment_id)
        self.assertEqual(service.get_experiment(experiment_id).status, STATUS_SUCCEEDED)
        # The resume left the implementation staged, NOT committed on the branch.
        self.assertEqual(_git(worktree, "rev-parse", "HEAD"), base_sha)
        staged = _git(worktree, "diff", "--cached", "--name-only")
        self.assertEqual(sorted(staged.splitlines()), ["app.py", "feature.py"])
        self.assertNotEqual(_git(worktree, "status", "--porcelain", "--untracked-files=all"), "")

        started = self.fx.adoption_service.start_adoption(experiment_id)
        self.assertIn(started.status, {"queued", "adopting"})
        adoption = self.fx.wait_terminal(experiment_id, timeout=30.0)

        self.assertEqual(adoption.status, "adopted", adoption.reason)
        self.assertIsNotNone(adoption.experiment_commit_sha)
        self.assertNotEqual(adoption.experiment_commit_sha, base_sha)
        remote_feature = git(self.fx.repo, "show", "origin/main:feature.py").stdout
        self.assertIn("FEATURE = True", remote_feature)
        remote_app = git(self.fx.repo, "show", "origin/main:app.py").stdout
        self.assertIn(experiment_id[:8], remote_app)


if __name__ == "__main__":
    unittest.main()
