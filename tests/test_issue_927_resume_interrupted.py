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

import subprocess
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

from modules.experiment_service import (
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_NEEDS_REVIEW,
    STATUS_SUCCEEDED,
    STATUS_VERIFYING,
    ExperimentService,
)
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


class ResumeInterruptedTests(unittest.TestCase):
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
              resume_pending: int = 1) -> str:
        """Create one experiment row parked as interrupted/resume_pending."""
        if worktree == "default":
            worktree = str(self.worktree)
        if base == "default":
            base = self.base_sha
        exp = self.service.create_experiment("GitHub Issue #927: resume test")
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
            "SELECT status, resume_pending, resume_count, base_commit_sha, worktree_path "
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

    def test_crash_during_resume_never_loops(self) -> None:
        experiment_id = self._park()
        (self.worktree / "wip.py").write_text("wip\n", encoding="utf-8")

        def boom(experiment_id, worktree_path, elog, **kwargs):
            raise RuntimeError("verifier crashed")
        self.service._verify = MagicMock(side_effect=boom)

        with self.assertRaises(RuntimeError):
            resume_interrupted(self.service, NOW)

        # The claim was persisted before any other work: never resumed again.
        row = self._row(experiment_id)
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))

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
        second = self._park()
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


if __name__ == "__main__":
    unittest.main()
