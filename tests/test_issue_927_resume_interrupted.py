"""#927: resume_interrupted() verifies a resume_pending run once, with zero
coding-provider calls.

The claim is one conditional UPDATE on ``resume_pending=1 AND resume_count=0``,
so two ticks cannot both claim a row and a crash mid-resume never loops. The
parked worktree is staged whole (``git add -A``, untracked files included) and
verified against the ORIGINAL base commit, so a pass lands in ``succeeded`` -
the state the existing adoption path consumes - and a failure is the normal
needs_review/failed result, now counted as an attempt.
"""

from __future__ import annotations

import sqlite3
import subprocess
import tempfile
import threading
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules.experiment_service import (
    STATUS_CANCELLED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_NEEDS_REVIEW,
    STATUS_SUCCEEDED,
    STATUS_VERIFYING,
    ExperimentService,
)
from modules.experiment_service import resume as resume_module
from modules.experiment_service.git_utils import _run_git as _real_run_git
from modules.experiment_service.resume import resume_interrupted

NOW = datetime(2026, 12, 5, 20, 0, 0, tzinfo=timezone.utc)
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


class _ResumeFixture(unittest.TestCase):
    """Service with raising workers, a base repo and a cloned worktree."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = str(root / "agent.db")
        # Every worker slot raises if used: a resume must never call a
        # coding provider.
        self.service = ExperimentService(
            selection_worker=_RaisingWorker(),
            worker_factory=_raising_factory,
            local_worker_factory=_raising_factory,
            plan_worker_factory=_raising_factory,
            timing_repair_worker_factory=_raising_factory,
            db_path=self.db_path,
            repo_root=self.tmp.name,
            worktrees_root=str(root / "worktrees"),
            experiment_log_dir=str(root / "logs"),
        )
        self.addCleanup(self.service.close)
        # Base repo and a worktree cloned from it, like the implementation
        # phase creates.
        self.base = root / "base"
        self.base.mkdir()
        _git(self.base, "init", "-q", "-b", "main")
        (self.base / "base.txt").write_text("base\n", encoding="utf-8")
        _git(self.base, "add", "-A")
        _git(self.base, *_CID, "-m", "base")
        self.base_sha = _git(self.base, "rev-parse", "HEAD")
        self.worktree = root / "wt"
        _git(root, "clone", "-q", str(self.base), str(self.worktree))

    def _park(self, *, worktree: str | None = "default", base: object = "default",
              resume_pending: int = 1, issue_number: int = 927) -> str:
        """Create one experiment row parked as interrupted/resume_pending."""
        if worktree == "default":
            worktree = str(self.worktree)
        if base == "default":
            base = self.base_sha
        exp = self.service.create_experiment(f"GitHub Issue #{issue_number}: resume test")
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status=?, error=?, worktree_path=?, "
                "base_commit_sha=?, resume_pending=?, resume_count=0 WHERE id=?",
                (STATUS_INTERRUPTED, "interrupted by service restart", worktree,
                 base, resume_pending, exp.id),
            )
        return exp.id

    def _row(self, experiment_id: str) -> dict:
        row = self.service._conn.execute(
            "SELECT status, error, ended_at, resume_pending, resume_count, base_commit_sha, "
            "worktree_path, resume_finished_at, resume_finished_status "
            "FROM experiments WHERE id=?", (experiment_id,),
        ).fetchone()
        return dict(row)

    def _fake_verify(self, status: str, error: str | None = None,
                     capture_diff: dict | None = None):
        def verify(experiment_id, worktree_path, elog, **kwargs):
            if capture_diff is not None:
                _stat, diff, _check = self.service._verification_diff(worktree_path, elog)
                capture_diff["diff"] = diff
            self.service._force_status(
                experiment_id, status, ended_at=NOW.isoformat(), error=error,
            )
            return self.service.get_experiment(experiment_id)
        self.service._verify = MagicMock(side_effect=verify)
        return self.service._verify


class ResumeInterruptedTests(_ResumeFixture):
    def test_pass_reaches_adoption_with_zero_worker_calls(self) -> None:
        experiment_id = self._park()
        (self.worktree / "feature.py").write_text("x = 1\n", encoding="utf-8")
        verify = self._fake_verify(STATUS_SUCCEEDED)

        result = resume_interrupted(self.service, NOW)

        self.assertEqual(result, experiment_id)
        verify.assert_called_once()
        row = self._row(experiment_id)
        # The existing adoption path consumes a succeeded experiment with its
        # verified worktree still present.
        self.assertEqual(row["status"], STATUS_SUCCEEDED)
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertTrue(Path(row["worktree_path"]).is_dir())
        # No worker was touched: every factory raises on any call.

    def test_untracked_new_file_is_staged_and_in_the_verified_diff(self) -> None:
        experiment_id = self._park()
        (self.worktree / "brand_new_untracked.py").write_text("y = 2\n", encoding="utf-8")
        captured: dict = {}
        self._fake_verify(STATUS_SUCCEEDED, capture_diff=captured)

        result = resume_interrupted(self.service, NOW)

        self.assertEqual(result, experiment_id)
        self.assertIn("brand_new_untracked.py", captured["diff"])
        # Staged in the real index too, not only in the verifier's throwaway one.
        staged = _git(self.worktree, "diff", "--cached", "--name-only")
        self.assertIn("brand_new_untracked.py", staged)

    def test_verification_runs_against_original_base_commit_not_head(self) -> None:
        experiment_id = self._park()
        # The interrupted worker left a commit on top of the base ...
        (self.worktree / "committed.py").write_text("z = 3\n", encoding="utf-8")
        _git(self.worktree, "add", "-A")
        _git(self.worktree, *_CID, "-m", "worker commit")
        worker_head = _git(self.worktree, "rev-parse", "HEAD")
        self.assertNotEqual(worker_head, self.base_sha)
        captured: dict = {}
        self._fake_verify(STATUS_SUCCEEDED, capture_diff=captured)

        resume_interrupted(self.service, NOW)

        row = self._row(experiment_id)
        # The row keeps the ORIGINAL base commit ...
        self.assertEqual(row["base_commit_sha"], self.base_sha)
        # ... and the worktree HEAD was moved back to it, so the verified diff
        # covers the committed implementation too.
        self.assertEqual(_git(self.worktree, "rev-parse", "HEAD"), self.base_sha)
        self.assertIn("committed.py", captured["diff"])

    def test_second_call_returns_none(self) -> None:
        experiment_id = self._park()
        self._fake_verify(STATUS_SUCCEEDED)

        self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)
        self.assertIsNone(resume_interrupted(self.service, NOW))

    def test_failing_verification_counts_as_attempt_and_is_never_resumed(self) -> None:
        experiment_id = self._park()
        (self.worktree / "broken.py").write_text("boom\n", encoding="utf-8")
        verify = self._fake_verify(STATUS_NEEDS_REVIEW, error="tests failed: test_broken")

        result = resume_interrupted(self.service, NOW)

        self.assertEqual(result, experiment_id)
        verify.assert_called_once()
        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_NEEDS_REVIEW)
        # resume_pending=0: the attempt counts and the row is never resumed again.
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))

    def test_crash_during_verify_is_terminal_and_never_loops(self) -> None:
        experiment_id = self._park()
        (self.worktree / "wip.py").write_text("wip\n", encoding="utf-8")

        def boom(experiment_id, worktree_path, elog, **kwargs):
            raise RuntimeError("verifier crashed")
        self.service._verify = MagicMock(side_effect=boom)

        self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)

        # Not left in 'verifying' or 'interrupted': the normal failed result.
        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertIn("verifier crashed", row["error"])
        self.assertEqual(row["ended_at"], NOW.isoformat())
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))
        self.assertEqual(self.service._verify.call_count, 1)

    def test_status_write_failure_propagates_but_claim_prevents_loop(self) -> None:
        experiment_id = self._park()
        self._fake_verify(STATUS_SUCCEEDED)
        original = self.service._force_status

        def broken(*args, **kwargs):
            raise sqlite3.OperationalError("database is locked")
        self.service._force_status = broken
        with self.assertRaises(sqlite3.OperationalError):
            resume_interrupted(self.service, NOW)
        self.service._force_status = original

        row = self._row(experiment_id)
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))
        self.assertEqual(row["status"], STATUS_VERIFYING)
        self.service._verify.assert_called_once()

    def test_two_ticks_cannot_both_claim_one_row(self) -> None:
        experiment_id = self._park()
        self._fake_verify(STATUS_SUCCEEDED)
        barrier = threading.Barrier(2)
        results: list = []

        def tick() -> None:
            barrier.wait(timeout=10)
            results.append(resume_interrupted(self.service, NOW))

        threads = [threading.Thread(target=tick) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        self.assertEqual(sorted(r is not None for r in results), [False, True])
        self.assertEqual([r for r in results if r is not None], [experiment_id])
        self.assertEqual(self.service._verify.call_count, 1)

    def test_claim_picks_at_most_one_of_several_pending_rows(self) -> None:
        first = self._park()
        second = self._park(issue_number=928)
        self._fake_verify(STATUS_SUCCEEDED)

        claimed = resume_interrupted(self.service, NOW)

        self.assertIn(claimed, (first, second))
        self.assertEqual(self._row(claimed)["resume_count"], 1)
        other = second if claimed == first else first
        # The other row is still pending and would be claimed by the next tick.
        self.assertEqual(self._row(other)["resume_pending"], 1)
        self.assertEqual(self._row(other)["resume_count"], 0)

    def test_row_with_existing_resume_count_is_not_claimed(self) -> None:
        experiment_id = self._park()
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET resume_count=1, resume_pending=0 WHERE id=?",
                (experiment_id,),
            )
        self._fake_verify(STATUS_SUCCEEDED)

        self.assertIsNone(resume_interrupted(self.service, NOW))
        self.service._verify.assert_not_called()

    def test_missing_worktree_fails_the_run_and_counts_the_attempt(self) -> None:
        experiment_id = self._park(worktree=str(Path(self.tmp.name) / "gone"))
        verify = self._fake_verify(STATUS_SUCCEEDED)

        result = resume_interrupted(self.service, NOW)

        self.assertEqual(result, experiment_id)
        verify.assert_not_called()  # nothing to verify, no coding call either
        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertIn("worktree is missing", row["error"])
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))

    def test_nothing_pending_returns_none_without_touching_verify(self) -> None:
        self._park(resume_pending=0)
        verify = self._fake_verify(STATUS_SUCCEEDED)

        self.assertIsNone(resume_interrupted(self.service, NOW))
        verify.assert_not_called()

    def test_resume_moves_row_to_verifying_before_verify(self) -> None:
        experiment_id = self._park()
        seen: list[str] = []

        def verify(experiment_id, worktree_path, elog, **kwargs):
            seen.append(self._row(experiment_id)["status"])
            self.service._force_status(
                experiment_id, STATUS_SUCCEEDED, ended_at=NOW.isoformat(), error=None,
            )
            return self.service.get_experiment(experiment_id)
        self.service._verify = MagicMock(side_effect=verify)

        resume_interrupted(self.service, NOW)

        self.assertEqual(seen, [STATUS_VERIFYING])


class ResumePreparationFailureTests(_ResumeFixture):
    """#927 review: every preparation failure after the claim is terminal."""

    def _assert_terminal_failure(self, experiment_id: str, needle: str) -> None:
        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertIn("resume_interrupted: preparation failed", row["error"])
        self.assertIn(needle, row["error"])
        self.assertEqual(row["ended_at"], NOW.isoformat())
        # Claim retained: never retried, never loops.
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))
        self.service._verify.assert_not_called()

    def _fail_git(self, subcommand: str, *, exc: BaseException | None = None,
                  before=None):
        """Patch resume's git runner so ``git <subcommand>`` fails."""
        def fake(args, cwd, timeout=60, env=None, elog=None, phase="verification"):
            if args[0] != subcommand:
                return _real_run_git(args, cwd, timeout=timeout, env=env, elog=elog, phase=phase)
            if before is not None:
                before(cwd)
            if exc is not None:
                raise exc
            return subprocess.CompletedProcess(["git", *args], 128, "", f"fatal: {subcommand} broke")
        return patch.object(resume_module, "_run_git", side_effect=fake)

    def _run_failing(self, subcommand: str, needle: str, **kwargs) -> str:
        experiment_id = self._park()
        (self.worktree / "new.py").write_text("n = 1\n", encoding="utf-8")
        self._fake_verify(STATUS_SUCCEEDED)
        with self._fail_git(subcommand, **kwargs):
            self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)
        self._assert_terminal_failure(experiment_id, needle)
        return experiment_id

    def test_rev_parse_failure_is_terminal(self) -> None:
        self._run_failing("rev-parse", "rev-parse broke")

    def test_reset_failure_is_terminal(self) -> None:
        (self.worktree / "c.py").write_text("c\n", encoding="utf-8")
        _git(self.worktree, "add", "-A")
        _git(self.worktree, *_CID, "-m", "worker commit")
        self._run_failing("reset", "reset broke")

    def test_status_failure_is_terminal(self) -> None:
        self._run_failing("status", "status broke")

    def test_add_failure_is_terminal(self) -> None:
        self._run_failing("add", "add broke")

    def test_partial_add_failure_is_terminal(self) -> None:
        def stage_one_file(cwd: str) -> None:
            # git add got halfway: one path is in the index, then it died.
            (Path(cwd) / "second.py").write_text("s\n", encoding="utf-8")
            _git(Path(cwd), "add", "new.py")
        self._run_failing("add", "add broke", before=stage_one_file)

    def test_git_timeout_is_terminal(self) -> None:
        self._run_failing("status", "timed out",
                          exc=subprocess.TimeoutExpired(["git", "status"], 30))

    def test_git_oserror_is_terminal(self) -> None:
        self._run_failing("rev-parse", "could not run",
                          exc=FileNotFoundError("git not found"))

    def test_missing_base_commit_is_terminal(self) -> None:
        experiment_id = self._park(base=None)
        self._fake_verify(STATUS_SUCCEEDED)
        self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)
        self._assert_terminal_failure(experiment_id, "no base commit")

    def test_worktree_that_is_not_a_repo_is_terminal(self) -> None:
        plain = Path(self.tmp.name) / "plain"
        plain.mkdir()
        experiment_id = self._park(worktree=str(plain))
        self._fake_verify(STATUS_SUCCEEDED)
        self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)
        self._assert_terminal_failure(experiment_id, "could not read worktree root")


class ResumeConcurrentStatusTests(_ResumeFixture):
    """#932: a run cancelled/stalled at the same moment keeps that status, and
    the skipped failure record is logged explicitly, not silently dropped."""

    def _race_failure_write(self, status: str, error: str):
        self.service._verify = MagicMock(side_effect=RuntimeError("verifier crashed"))
        force_status = self.service._force_status

        def change_status_then_write(experiment_id, *args, **kwargs):
            self.assertEqual(self._row(experiment_id)["status"], STATUS_VERIFYING)
            with closing(sqlite3.connect(self.db_path)) as writer, writer:
                writer.execute(
                    "UPDATE experiments SET status=?, error=? WHERE id=?",
                    (status, error, experiment_id),
                )
            return force_status(experiment_id, *args, **kwargs)

        # A separate writer wins immediately before the status helper is called.
        return patch.object(self.service, "_force_status", change_status_then_write)

    def test_concurrent_cancel_keeps_cancelled_and_logs_the_skip(self) -> None:
        experiment_id = self._park()
        (self.worktree / "wip.py").write_text("wip\n", encoding="utf-8")
        with (
            self._race_failure_write(STATUS_CANCELLED, "cancelled by operator"),
            self.assertLogs("modules.experiment_service", level="WARNING") as logs,
        ):
            result = resume_interrupted(self.service, NOW)

        self.assertEqual(result, experiment_id)
        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_CANCELLED)
        self.assertEqual(row["error"], "cancelled by operator")
        # The claim still counts: the run is never resumed again.
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))
        self.assertTrue(
            any("not recorded" in line and experiment_id in line for line in logs.output),
            msg=f"expected an explicit skip log, got: {logs.output}",
        )

    def test_concurrent_stall_verdict_keeps_failed_and_logs_the_skip(self) -> None:
        experiment_id = self._park()
        (self.worktree / "wip.py").write_text("wip\n", encoding="utf-8")
        with (
            self._race_failure_write(STATUS_FAILED, "stalled: worker did not progress"),
            self.assertLogs("modules.experiment_service", level="WARNING") as logs,
        ):
            result = resume_interrupted(self.service, NOW)

        self.assertEqual(result, experiment_id)
        row = self._row(experiment_id)
        # The stall verdict stands (#400): status and error are untouched.
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertEqual(row["error"], "stalled: worker did not progress")
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))
        self.assertTrue(
            any("not recorded" in line and experiment_id in line for line in logs.output),
            msg=f"expected an explicit skip log, got: {logs.output}",
        )

    def test_fail_resume_records_failure_only_while_verifying(self) -> None:
        from modules.experiment_service.resume import _fail_resume

        experiment_id = self._park()
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status=? WHERE id=?", (STATUS_VERIFYING, experiment_id)
            )

        _fail_resume(self.service, experiment_id, NOW.isoformat(), "resume blew up")
        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertEqual(row["error"], "resume blew up")
        self.assertEqual(row["ended_at"], NOW.isoformat())

        # Already terminal: no overwrite, and the skip is logged explicitly.
        with self.assertLogs("modules.experiment_service", level="WARNING") as logs:
            _fail_resume(self.service, experiment_id, NOW.isoformat(), "second failure")
        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertEqual(row["error"], "resume blew up")
        self.assertTrue(any("not recorded" in line for line in logs.output))

    def test_fail_resume_db_error_is_logged_and_still_propagates(self) -> None:
        experiment_id = self._park()
        (self.worktree / "wip.py").write_text("wip\n", encoding="utf-8")

        self.service._verify = MagicMock(side_effect=RuntimeError("verifier crashed"))

        def fail_activity(conn, **kwargs):
            # The status UPDATE and its verdict trigger run before activity insertion.
            row = self._row(experiment_id)
            self.assertEqual(row["status"], STATUS_FAILED)
            self.assertEqual(row["resume_finished_status"], STATUS_FAILED)
            raise sqlite3.OperationalError("activity insert failed")

        with (
            patch("modules.experiment_service.service_parts.records.insert_activity",
                  side_effect=fail_activity),
            self.assertLogs("modules.experiment_service", level="WARNING") as logs,
            self.assertRaisesRegex(sqlite3.OperationalError, "activity insert failed"),
        ):
            resume_interrupted(self.service, NOW)

        self.assertTrue(
            any("Could not record the resume failure" in line for line in logs.output),
            msg=f"expected a failure-recording log, got: {logs.output}",
        )
        # The error propagated, so the row stays in its prior status; the
        # claim still prevents a loop.
        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_VERIFYING)
        self.assertIsNone(row["error"])
        self.assertIsNone(row["resume_finished_at"])
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))

    def test_worker_commits_become_staged_not_committed_for_adoption(self) -> None:
        # #932: _stage_worktree resets the parked worktree to the base commit,
        # so the adoption path receives a worktree whose implementation is
        # staged but NOT committed on the branch.
        experiment_id = self._park()
        (self.worktree / "committed.py").write_text("z = 3\n", encoding="utf-8")
        _git(self.worktree, "add", "-A")
        _git(self.worktree, *_CID, "-m", "worker commit")
        self.assertNotEqual(_git(self.worktree, "rev-parse", "HEAD"), self.base_sha)
        seen: dict = {}

        def verify(experiment_id, worktree_path, elog, **kwargs):
            wt = Path(worktree_path)
            seen["head"] = _git(wt, "rev-parse", "HEAD")
            seen["staged"] = _git(wt, "diff", "--cached", "--name-only")
            seen["porcelain"] = _git(wt, "status", "--porcelain", "--untracked-files=all")
            self.service._force_status(
                experiment_id, STATUS_SUCCEEDED, ended_at=NOW.isoformat(), error=None,
            )
            return self.service.get_experiment(experiment_id)
        self.service._verify = MagicMock(side_effect=verify)

        self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)

        # HEAD is back on the base commit: nothing is committed on the branch.
        self.assertEqual(seen["head"], self.base_sha)
        # The whole implementation is in the index, staged but not committed.
        self.assertIn("committed.py", seen["staged"])
        for line in seen["porcelain"].splitlines():
            self.assertIn(line[0], "MA", msg=f"entry not staged: {line!r}")
            self.assertEqual(line[1], " ", msg=f"entry has unstaged changes: {line!r}")
        self.assertEqual(self._row(experiment_id)["status"], STATUS_SUCCEEDED)


if __name__ == "__main__":
    unittest.main()
