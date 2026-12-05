"""#926 (resume, part 1): restart-interrupted runs whose implementation finished
are parked as ``resume_pending=1`` and do not count as attempts.

``mark_interrupted_experiments_failed`` sorts these rows: implementing/verifying
with ``implementation_ended_at`` set, an existing worktree, and a commit ahead of
the base (or a non-empty ``git status --porcelain``) becomes ``interrupted`` with
``resume_pending=1``. Every other row gets ``resume_pending=0`` as before, and
``NexusInitiativeService._issue_attempts`` does not count a resume_pending row.
"""

from __future__ import annotations

import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from modules.experiment_service import (
    STATUS_IMPLEMENTING,
    STATUS_INTERRUPTED,
    ExperimentService,
)
from modules.nexus_initiative import NexusInitiativeService


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    )
    return proc.stdout.strip()


def _make_experiment_service(tmp: str) -> ExperimentService:
    return ExperimentService(
        selection_worker=MagicMock(),
        worker_factory=lambda _path: MagicMock(),
        plan_worker_factory=lambda _path: MagicMock(),
        db_path=str(Path(tmp) / "agent.db"),
        repo_root=tmp,
        worktrees_root=str(Path(tmp) / "worktrees"),
        experiment_log_dir=str(Path(tmp) / "logs"),
    )


class ResumePendingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = str(root / "agent.db")
        self.service = _make_experiment_service(self.tmp.name)
        self.addCleanup(self.service.close)
        # A base repository whose single commit is the base of every worktree.
        self.base_repo = root / "base"
        self.base_repo.mkdir()
        _git(self.base_repo, "init", "-q")
        _git(
            self.base_repo, "-c", "user.name=T", "-c", "user.email=t@t",
            "commit", "-q", "--allow-empty", "-m", "base",
        )
        self.base_sha = _git(self.base_repo, "rev-parse", "HEAD")

    def _worktree(self, name: str, *, commit: bool = False, dirty: bool = False) -> str:
        path = Path(self.tmp.name) / name
        _git(Path(self.tmp.name), "clone", "-q", str(self.base_repo), str(path))
        if commit:
            (path / "work.txt").write_text("work\n")
            _git(path, "add", "work.txt")
            _git(
                path, "-c", "user.name=T", "-c", "user.email=t@t",
                "commit", "-q", "-m", "work",
            )
        if dirty:
            (path / "scratch.txt").write_text("uncommitted\n")
        return str(path)

    def _experiment(self, worktree_path: str | None, *, implementation_ended: bool) -> str:
        experiment = self.service.create_experiment("goal")
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status = ?, implementation_ended_at = ?, "
                "worktree_path = ?, base_commit_sha = ? WHERE id = ?",
                (
                    STATUS_IMPLEMENTING,
                    "2026-01-01T00:00:00+00:00" if implementation_ended else None,
                    worktree_path,
                    self.base_sha,
                    experiment.id,
                ),
            )
        return experiment.id

    def _resume_pending(self, experiment_id: str) -> int | None:
        row = self.service._conn.execute(
            "SELECT status, resume_pending FROM experiments WHERE id = ?", (experiment_id,)
        ).fetchone()
        self.assertEqual(row["status"], STATUS_INTERRUPTED)
        return row["resume_pending"]

    def _link(self, experiment_id: str, issue_number: int) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS github_experiment_links ("
                "experiment_id TEXT PRIMARY KEY, issue_number INTEGER NOT NULL)"
            )
            conn.execute(
                "INSERT INTO github_experiment_links (experiment_id, issue_number) VALUES (?, ?)",
                (experiment_id, issue_number),
            )

    def _attempts(self) -> tuple[set[int], dict[int, dict]]:
        service = NexusInitiativeService(
            db_path=self.db_path,
            experiment_service=SimpleNamespace(),
            adoption_service=MagicMock(),
            controller=MagicMock(),
            idea_lister=lambda: [],
            repository="tire0011/agent-lab",
        )
        self.addCleanup(service.close)
        return service._issue_attempts()

    def test_finished_implementation_with_commit_is_resume_pending(self):
        worktree = self._worktree("wt-commit", commit=True)
        experiment_id = self._experiment(worktree, implementation_ended=True)

        self.assertEqual(self.service.mark_interrupted_experiments_failed(), [experiment_id])
        self.assertEqual(self._resume_pending(experiment_id), 1)

    def test_finished_implementation_with_uncommitted_changes_is_resume_pending(self):
        worktree = self._worktree("wt-dirty", dirty=True)
        experiment_id = self._experiment(worktree, implementation_ended=True)

        self.service.mark_interrupted_experiments_failed()
        self.assertEqual(self._resume_pending(experiment_id), 1)

    def test_interrupted_during_implementation_is_not_resume_pending(self):
        worktree = self._worktree("wt-early", commit=True)
        experiment_id = self._experiment(worktree, implementation_ended=False)

        self.service.mark_interrupted_experiments_failed()
        self.assertEqual(self._resume_pending(experiment_id), 0)

    def test_missing_worktree_is_not_resume_pending(self):
        experiment_id = self._experiment(
            str(Path(self.tmp.name) / "does-not-exist"), implementation_ended=True
        )

        self.service.mark_interrupted_experiments_failed()
        self.assertEqual(self._resume_pending(experiment_id), 0)

    def test_empty_worktree_at_base_commit_is_not_resume_pending(self):
        worktree = self._worktree("wt-empty")
        experiment_id = self._experiment(worktree, implementation_ended=True)

        self.service.mark_interrupted_experiments_failed()
        self.assertEqual(self._resume_pending(experiment_id), 0)

    def test_resume_pending_row_is_not_counted_as_an_attempt(self):
        # Issue 926: one parked-for-resume run plus one plain interruption.
        parked = self._experiment(self._worktree("wt-parked", commit=True), implementation_ended=True)
        plain = self._experiment(self._worktree("wt-plain", commit=True), implementation_ended=False)
        # Issue 927: two plain interruptions reach the attempt cap on their own.
        first = self._experiment(self._worktree("wt-a", commit=True), implementation_ended=False)
        second = self._experiment(self._worktree("wt-b", commit=True), implementation_ended=False)
        self.service.mark_interrupted_experiments_failed()
        self.assertEqual(self._resume_pending(parked), 1)
        self.assertEqual(self._resume_pending(plain), 0)

        self._link(parked, 926)
        self._link(plain, 926)
        self._link(first, 927)
        self._link(second, 927)

        blocked, exhausted = self._attempts()
        # The resume_pending row does not count: issue 926 has one counted
        # attempt, below the cap of two, so it stays startable.
        self.assertNotIn(926, blocked)
        self.assertNotIn(926, exhausted)
        # Both plain interruptions count: issue 927 is out of attempts.
        self.assertIn(927, blocked)
        self.assertIn(927, exhausted)


if __name__ == "__main__":
    unittest.main()
