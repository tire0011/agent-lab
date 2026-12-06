"""#935: review follow-up for #932.

- ``_force_status`` must not raise "cannot start a transaction within a
  transaction" when ``expected_status`` is given while the shared connection
  already holds an uncommitted implicit transaction; the guarded write still
  has to be atomic.
- A guarded write that is skipped must say why: which guard (cancelled,
  stalled, budget-stopped or wrong status - classified before the
  expected-status comparison) and what the current status is, never the raw
  stored error. ``_fail_resume`` surfaces that reason in its warning.
- A crash halfway through rolls back and a second run is safe.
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
from unittest.mock import MagicMock, patch

from modules.experiment_service import (
    STATUS_CANCELLED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_NEEDS_REVIEW,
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


_SECRET = "ghp_" + "S3cr3tT0k3nValue1234567890abcdef"
_BUDGET_ERROR = (
    "experiment token budget exceeded: stop_reason=total, budget=10, consumed=20 "
    f"Authorization: Bearer {_SECRET}"
)
_STALL_ERROR = f"stalled: no progress for 600s in phase verifying; stderr token={_SECRET}"


class ForceStatusSkipReasonTests(_ServiceFixture):
    """#935: a skipped guarded write names the guard category and the current
    status, classified BEFORE the expected-status comparison, and never the
    raw stored error."""

    def _skip(self, experiment_id: str, status: str = STATUS_FAILED, **kwargs) -> tuple[bool, list[str], list[str]]:
        skip_reasons: list[str] = []
        with self.assertLogs("modules.experiment_service", level="WARNING") as logs:
            updated = self.service._force_status(
                experiment_id, status, skip_reasons=skip_reasons, **kwargs,
            )
        return updated, skip_reasons, logs.output

    def _assert_no_secret(self, *texts) -> None:
        for text in texts:
            self.assertNotIn(_SECRET, str(text))
            self.assertNotIn("Bearer", str(text))
            self.assertNotIn("token=", str(text))

    def test_wrong_status_guard_reports_expected_and_current(self) -> None:
        exp = self.service.create_experiment("guard me")
        updated, reasons, logs = self._skip(exp.id, expected_status=STATUS_VERIFYING)
        self.assertFalse(updated)
        self.assertEqual(
            reasons,
            [f"status guard: current status {STATUS_QUEUED!r}, expected {STATUS_VERIFYING!r}"],
        )
        self.assertTrue(any(reasons[0] in line for line in logs))
        self.assertEqual(self._row(exp.id)["status"], STATUS_QUEUED)

    def test_wrong_status_guard_never_includes_stored_error(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_FAILED, f"git push failed: https://x:{_SECRET}@github.com")
        updated, reasons, logs = self._skip(exp.id, expected_status=STATUS_VERIFYING)
        self.assertFalse(updated)
        self.assertEqual(
            reasons,
            [f"status guard: current status {STATUS_FAILED!r}, expected {STATUS_VERIFYING!r}"],
        )
        self._assert_no_secret(*reasons, *logs)

    def test_missing_row_reports_none_as_current_status(self) -> None:
        updated, reasons, _logs = self._skip("f" * 32, expected_status=STATUS_VERIFYING)
        self.assertFalse(updated)
        self.assertEqual(
            reasons, [f"missing row guard: current status None, expected {STATUS_VERIFYING!r}"],
        )

    def test_cancelled_guard_without_expected_status(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_CANCELLED, "cancelled by operator")
        updated, reasons, logs = self._skip(exp.id, error="boom")
        self.assertFalse(updated)
        self.assertEqual(reasons, [f"cancelled guard: current status {STATUS_CANCELLED!r}"])
        self.assertTrue(any("cancelled guard" in line for line in logs))
        row = self._row(exp.id)
        self.assertEqual(row["status"], STATUS_CANCELLED)
        self.assertEqual(row["error"], "cancelled by operator")

    def test_cancelled_guard_wins_over_expected_status_mismatch(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_CANCELLED, f"cancelled; {_SECRET}")
        updated, reasons, logs = self._skip(exp.id, expected_status=STATUS_VERIFYING)
        self.assertFalse(updated)
        self.assertEqual(
            reasons,
            [f"cancelled guard: current status {STATUS_CANCELLED!r}, expected {STATUS_VERIFYING!r}"],
        )
        self._assert_no_secret(*reasons, *logs)

    def test_stalled_guard_without_expected_status_hides_error(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_FAILED, _STALL_ERROR)
        updated, reasons, logs = self._skip(exp.id, error="other")
        self.assertFalse(updated)
        self.assertEqual(reasons, [f"stalled guard: current status {STATUS_FAILED!r}"])
        self._assert_no_secret(*reasons, *logs)
        row = self._row(exp.id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertEqual(row["error"], _STALL_ERROR)

    def test_stalled_guard_wins_over_expected_status_mismatch(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_FAILED, _STALL_ERROR)
        updated, reasons, logs = self._skip(exp.id, expected_status=STATUS_VERIFYING)
        self.assertFalse(updated)
        self.assertEqual(
            reasons,
            [f"stalled guard: current status {STATUS_FAILED!r}, expected {STATUS_VERIFYING!r}"],
        )
        self._assert_no_secret(*reasons, *logs)

    def test_budget_stop_guard_wins_over_expected_status_mismatch(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_NEEDS_REVIEW, _BUDGET_ERROR)
        updated, reasons, logs = self._skip(exp.id, expected_status=STATUS_VERIFYING)
        self.assertFalse(updated)
        self.assertEqual(
            reasons,
            [f"budget-stop guard: current status {STATUS_NEEDS_REVIEW!r}, "
             f"expected {STATUS_VERIFYING!r}"],
        )
        self._assert_no_secret(*reasons, *logs)
        self.assertEqual(self._row(exp.id)["error"], _BUDGET_ERROR)

    def test_budget_stop_without_expected_status_stays_writable(self) -> None:
        # Write eligibility is preserved: a budget stop only blocks via the
        # status guard, never on its own (unchanged behaviour).
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_NEEDS_REVIEW, _BUDGET_ERROR)
        skip_reasons: list[str] = []
        self.assertTrue(self.service._force_status(
            exp.id, STATUS_FAILED, error="later", skip_reasons=skip_reasons,
        ))
        self.assertEqual(skip_reasons, [])
        self.assertEqual(self._row(exp.id)["status"], STATUS_FAILED)

    def test_cancel_to_cancelled_stays_writable(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_CANCELLED, "cancelled by operator")
        self.assertTrue(self.service._force_status(
            exp.id, STATUS_CANCELLED, expected_status=STATUS_CANCELLED, error="again",
        ))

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
    """#935: the _fail_resume skip warning names the classified guard and the
    current status, never the stored error."""

    def _fail_and_capture(self, experiment_id: str) -> list[str]:
        with self.assertLogs("modules.experiment_service", level="WARNING") as logs:
            _fail_resume(self.service, experiment_id, NOW.isoformat(), "resume blew up")
        lines = [line for line in logs.output if "not recorded" in line]
        self.assertEqual(len(lines), 1, logs.output)
        self._assert_clean(logs.output)
        return lines

    def _assert_clean(self, output: list[str]) -> None:
        for line in output:
            self.assertNotIn(_SECRET, line)
            self.assertNotIn("resume blew up", line)

    def test_warning_names_cancelled_guard(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_CANCELLED, f"cancelled {_SECRET}")
        (line,) = self._fail_and_capture(exp.id)
        self.assertIn(exp.id, line)
        self.assertIn(
            f"cancelled guard: current status {STATUS_CANCELLED!r}, expected {STATUS_VERIFYING!r}",
            line,
        )
        self.assertEqual(self._row(exp.id)["status"], STATUS_CANCELLED)

    def test_warning_names_stalled_guard(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_FAILED, _STALL_ERROR)
        (line,) = self._fail_and_capture(exp.id)
        self.assertIn(
            f"stalled guard: current status {STATUS_FAILED!r}, expected {STATUS_VERIFYING!r}",
            line,
        )
        row = self._row(exp.id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertEqual(row["error"], _STALL_ERROR)

    def test_warning_names_budget_stop_guard(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_NEEDS_REVIEW, _BUDGET_ERROR)
        (line,) = self._fail_and_capture(exp.id)
        self.assertIn(
            f"budget-stop guard: current status {STATUS_NEEDS_REVIEW!r}, "
            f"expected {STATUS_VERIFYING!r}",
            line,
        )
        self.assertEqual(self._row(exp.id)["status"], STATUS_NEEDS_REVIEW)

    def test_warning_names_wrong_status_guard(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_SUCCEEDED, None)
        (line,) = self._fail_and_capture(exp.id)
        self.assertIn(
            f"status guard: current status {STATUS_SUCCEEDED!r}, expected {STATUS_VERIFYING!r}",
            line,
        )
        self.assertEqual(self._row(exp.id)["status"], STATUS_SUCCEEDED)

    def test_recorded_failure_still_works_without_reason(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_VERIFYING)
        _fail_resume(self.service, exp.id, NOW.isoformat(), "resume blew up")
        row = self._row(exp.id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertEqual(row["error"], "resume blew up")

    def test_verifier_exception_after_budget_stop_logs_only_safe_details(self) -> None:
        exp = self.service.create_experiment("guard me")
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status=?, resume_pending=1 WHERE id=?",
                (STATUS_INTERRUPTED, exp.id),
            )
        exception_detail = "private verifier output"

        def stop_then_fail(*args):
            self._set_status(exp.id, STATUS_NEEDS_REVIEW, _BUDGET_ERROR)
            raise RuntimeError(exception_detail)

        with (
            patch("modules.experiment_service.resume._resume_claimed",
                  side_effect=stop_then_fail) as verify,
            self.assertLogs("modules.experiment_service", level="WARNING") as logs,
        ):
            self.assertEqual(resume_interrupted(self.service, NOW), exp.id)
            self.assertIsNone(resume_interrupted(self.service, NOW))

        verify.assert_called_once()
        self._assert_clean(logs.output)
        self.assertNotIn(exception_detail, "\n".join(logs.output))
        self.assertTrue(any(
            f"not recorded: budget-stop guard: current status {STATUS_NEEDS_REVIEW!r}" in line
            for line in logs.output
        ))
        self.assertEqual(self._row(exp.id), {"status": STATUS_NEEDS_REVIEW, "error": _BUDGET_ERROR})

    def test_running_twice_records_once_then_reports_status_guard(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_VERIFYING)
        _fail_resume(self.service, exp.id, NOW.isoformat(), "resume blew up")
        with self.assertLogs("modules.experiment_service", level="WARNING") as logs:
            _fail_resume(self.service, exp.id, NOW.isoformat(), "second attempt")
        self.assertTrue(any(
            f"status guard: current status {STATUS_FAILED!r}, expected {STATUS_VERIFYING!r}"
            in line for line in logs.output
        ), logs.output)
        row = self._row(exp.id)
        self.assertEqual(row["error"], "resume blew up")
        forced = self.service._conn.execute(
            "SELECT COUNT(*) FROM activity_log WHERE entity_id=? AND event='status_forced'",
            (exp.id,),
        ).fetchone()[0]
        self.assertEqual(forced, 1)


class ForceStatusCrashTests(_ServiceFixture):
    """#935: a guarded write that crashes halfway rolls back completely and
    leaves the shared connection usable for the next (BEGIN IMMEDIATE) call."""

    def test_crash_after_update_rolls_back_and_connection_recovers(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_VERIFYING)
        with patch(
            "modules.experiment_service.service_parts.records.insert_activity",
            side_effect=sqlite3.OperationalError("disk I/O error"),
        ):
            with self.assertRaises(sqlite3.OperationalError):
                self.service._force_status(
                    exp.id, STATUS_FAILED, expected_status=STATUS_VERIFYING, error="x",
                )
        self.assertFalse(self.service._conn.in_transaction)
        self.assertEqual(self._row(exp.id)["status"], STATUS_VERIFYING)
        # Retry (the "runs twice" case) succeeds exactly once.
        self.assertTrue(self.service._force_status(
            exp.id, STATUS_FAILED, expected_status=STATUS_VERIFYING, error="x",
        ))
        self.assertEqual(self._row(exp.id)["status"], STATUS_FAILED)

    def test_crash_inside_open_transaction_rolls_back_caller_write_too(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_VERIFYING)
        self.service._conn.execute(
            "UPDATE experiments SET goal=? WHERE id=?", ("uncommitted", exp.id)
        )
        self.assertTrue(self.service._conn.in_transaction)
        with patch(
            "modules.experiment_service.service_parts.records.insert_activity",
            side_effect=RuntimeError("interrupted"),
        ):
            with self.assertRaises(RuntimeError):
                self.service._force_status(
                    exp.id, STATUS_FAILED, expected_status=STATUS_VERIFYING, error="x",
                )
        self.assertFalse(self.service._conn.in_transaction)
        goal = self.service._conn.execute(
            "SELECT goal FROM experiments WHERE id=?", (exp.id,)
        ).fetchone()[0]
        self.assertEqual(goal, "guard me")
        self.assertEqual(self._row(exp.id)["status"], STATUS_VERIFYING)

    def test_fail_resume_propagates_crash_and_leaves_row_verifying(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_VERIFYING)
        with patch(
            "modules.experiment_service.service_parts.records.insert_activity",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            with self.assertRaises(sqlite3.OperationalError):
                _fail_resume(self.service, exp.id, NOW.isoformat(), "resume blew up")
        self.assertEqual(self._row(exp.id)["status"], STATUS_VERIFYING)
        _fail_resume(self.service, exp.id, NOW.isoformat(), "resume blew up")
        self.assertEqual(self._row(exp.id)["status"], STATUS_FAILED)

    def test_concurrent_writer_lock_is_reported_not_swallowed(self) -> None:
        exp = self.service.create_experiment("guard me")
        self._set_status(exp.id, STATUS_VERIFYING)
        other = sqlite3.connect(self.db_path, timeout=0.1)
        self.addCleanup(other.close)
        other.execute("BEGIN IMMEDIATE")
        self.service._conn.execute("PRAGMA busy_timeout = 100")
        with self.assertRaises(sqlite3.OperationalError):
            self.service._force_status(
                exp.id, STATUS_FAILED, expected_status=STATUS_VERIFYING, error="x",
            )
        other.rollback()
        self.assertFalse(self.service._conn.in_transaction)
        self.assertTrue(self.service._force_status(
            exp.id, STATUS_FAILED, expected_status=STATUS_VERIFYING, error="x",
        ))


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

        staged_tree = _git(worktree, "write-tree")
        self.assertIsNone(resume_interrupted(service, NOW))
        service._verify.assert_called_once()
        started = self.fx.adoption_service.start_adoption(experiment_id)
        adoption = self.fx.wait_terminal(experiment_id, timeout=30.0)

        self.assertEqual(adoption.id, started.id)
        self.assertEqual(adoption.status, "adopted", adoption.reason)
        self.assertIsNotNone(adoption.experiment_commit_sha)
        self.assertNotEqual(adoption.experiment_commit_sha, base_sha)
        self.assertEqual(
            _git(self.fx.repo, "rev-parse", f"{adoption.experiment_commit_sha}^{{tree}}"),
            staged_tree,
        )
        self.assertEqual(_git(self.fx.repo, "rev-parse", "origin/main^{tree}"), staged_tree)
        repeated = self.fx.adoption_service.start_adoption(experiment_id)
        self.assertEqual((repeated.id, repeated.status), (adoption.id, "adopted"))
        merge_calls = [
            call for call in self.fx.github_api.calls
            if call[0] == "PUT" and call[1].endswith("/merge")
        ]
        self.assertEqual(len(merge_calls), 1)
        remote_feature = git(self.fx.repo, "show", "origin/main:feature.py").stdout
        self.assertIn("FEATURE = True", remote_feature)
        remote_app = git(self.fx.repo, "show", "origin/main:app.py").stdout
        self.assertIn(experiment_id[:8], remote_app)


if __name__ == "__main__":
    unittest.main()
