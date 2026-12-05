"""#926: restart-interrupted runs with finished implementation work are parked as resume_pending=1 and not counted as attempts; all other rows get 0."""

from __future__ import annotations

import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from modules.experiment_service import STATUS_IMPLEMENTING, STATUS_INTERRUPTED, ExperimentService
from modules.experiment_service.service_parts import records as records_module
from modules.nexus_initiative import NexusInitiativeService

_CID = ("-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q")


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                          check=True).stdout.strip()


class ResumePendingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = str(root / "agent.db")
        self.service = ExperimentService(
            selection_worker=MagicMock(), worker_factory=lambda _p: MagicMock(),
            plan_worker_factory=lambda _p: MagicMock(), db_path=self.db_path,
            repo_root=self.tmp.name, experiment_log_dir=str(root / "logs"))
        self.addCleanup(self.service.close)
        base = root / "base"
        base.mkdir()
        _git(base, "init", "-q")
        _git(base, *_CID, "--allow-empty", "-m", "base")
        self.base_sha = _git(base, "rev-parse", "HEAD")

    def _wt(self, name: str, *, commit: bool = False, dirty: bool = False) -> str:
        path = Path(self.tmp.name) / name
        _git(Path(self.tmp.name), "clone", "-q", str(Path(self.tmp.name) / "base"), str(path))
        if commit:
            _git(path, *_CID, "--allow-empty", "-m", "w")
        if dirty:
            (path / "s").write_text("x\n")
        return str(path)

    def _exp(self, wt: str | None, *, ended: bool = True, base: object = "default") -> str:
        if base == "default":
            base = self.base_sha
        exp = self.service.create_experiment("goal")
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status=?, implementation_ended_at=?, worktree_path=?, "
                "base_commit_sha=? WHERE id=?",
                (STATUS_IMPLEMENTING, "2026-01-01T00:00:00+00:00" if ended else None,
                 wt, base, exp.id))
        return exp.id

    def _flags(self) -> dict[str, tuple[str, int | None]]:
        return {row["id"]: (row["status"], row["resume_pending"]) for row in
                self.service._conn.execute("SELECT id, status, resume_pending FROM experiments")}

    def _link(self, eid: str, issue: int) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS github_experiment_links ("
                         "experiment_id TEXT PRIMARY KEY, issue_number INTEGER NOT NULL)")
            conn.execute("INSERT INTO github_experiment_links VALUES (?, ?)", (eid, issue))

    def _attempts(self) -> tuple[set[int], dict[int, dict]]:
        svc = NexusInitiativeService(
            db_path=self.db_path, experiment_service=SimpleNamespace(),
            adoption_service=MagicMock(), controller=MagicMock(),
            idea_lister=lambda: [], repository="tire0011/agent-lab")
        self.addCleanup(svc.close)
        return svc._issue_attempts()

    def test_sorting(self) -> None:
        commit = self._exp(self._wt("c", commit=True))
        early = self._exp(self._wt("e", commit=True), ended=False)
        missing = self._exp(str(Path(self.tmp.name) / "gone"))
        empty = self._exp(self._wt("n"))
        dirty = self._exp(self._wt("d", dirty=True))
        dirty_nb = self._exp(self._wt("dn", dirty=True), base=None)
        clean_nb = self._exp(self._wt("cn"), base=None)
        corrupt = self._wt("x", commit=True)
        (Path(corrupt) / ".git" / "index").write_text("garbage")  # status probe fails
        corrupt_id = self._exp(corrupt)
        leftover = Path(self._wt("l", commit=True)) / "sub"  # plain dir inside a worktree
        leftover.mkdir()
        not_root = self._exp(str(leftover))

        self.service.mark_interrupted_experiments_failed()
        flags = self._flags()
        self.assertTrue(all(status == STATUS_INTERRUPTED for status, _ in flags.values()))
        self.assertEqual({eid: flag for eid, (_, flag) in flags.items()},
                         {commit: 1, dirty: 1, dirty_nb: 1, corrupt_id: 1,
                          early: 0, missing: 0, empty: 0, clean_nb: 0, not_root: 0})
        # Idempotent rerun (second startup): no active rows, values unchanged.
        self.assertEqual(self.service.mark_interrupted_experiments_failed(), [])
        self.assertEqual(self._flags(), flags)

    def test_probe_failure_continues_with_later_rows(self) -> None:
        wt_t, wt_o, wt_g = (self._wt(n, commit=True) for n in ("t", "o", "g"))
        id_t, id_o, id_g = self._exp(wt_t), self._exp(wt_o), self._exp(wt_g)
        real = records_module._run_git

        def flaky(args: list[str], cwd: str, **kw) -> subprocess.CompletedProcess:
            if cwd == wt_t:
                raise subprocess.TimeoutExpired("git", 30)
            if cwd == wt_o:
                raise OSError("worktree vanished")
            return real(args, cwd=cwd, **kw)

        with patch.object(records_module, "_run_git", flaky):
            marked = self.service.mark_interrupted_experiments_failed()
        self.assertEqual(set(marked), {id_t, id_o, id_g})
        flags = self._flags()
        self.assertEqual((flags[id_t][1], flags[id_o][1], flags[id_g][1]), (0, 0, 1))

    def test_parked_row_not_counted_as_attempt(self) -> None:
        parked = self._exp(self._wt("p", commit=True))
        plain1 = self._exp(self._wt("1", commit=True), ended=False)
        plain2 = self._exp(self._wt("2", commit=True), ended=False)
        self.service.mark_interrupted_experiments_failed()
        flags = self._flags()
        self.assertEqual((flags[parked][1], flags[plain1][1], flags[plain2][1]), (1, 0, 0))
        self._link(parked, 926)
        self._link(plain1, 927)
        self._link(plain2, 927)
        blocked, exhausted = self._attempts()
        self.assertNotIn(926, blocked)
        self.assertNotIn(926, exhausted)
        self.assertIn(927, blocked)
        self.assertIn(927, exhausted)
