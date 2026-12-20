"""Tests for modules/git_worktree_health.py (#1115).

A stale ``.git/worktrees/<name>`` admin entry whose HEAD points at a missing
object makes every ``git fetch`` in the repo fail with
``fatal: bad object worktrees/<name>/HEAD``. These tests build that situation
in a temp repo (no network) and verify that :func:`heal` repairs it and that
:func:`fetch_with_heal` retries a broken fetch once.
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from modules.git_worktree_health import (
    HOST_BLOCKER_ERROR_PREFIX,
    HostBlockerError,
    fetch_with_heal,
    heal,
    is_bad_object_worktree_error,
)

MISSING_SHA = "0000000000000000000000000000000000000000"


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=cwd, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )


class GitWorktreeHealthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.repo = root / "repo"
        self.origin = root / "origin.git"
        self.repo.mkdir()
        subprocess.run(["git", "init", "-b", "main"], cwd=self.repo, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Nexus Test"], cwd=self.repo, check=True)
        subprocess.run(["git", "config", "user.email", "nexus@example.test"], cwd=self.repo, check=True)
        (self.repo / "file.txt").write_text("hello\n", encoding="utf-8")
        subprocess.run(["git", "add", "file.txt"], cwd=self.repo, check=True)
        subprocess.run(["git", "commit", "-m", "initial"], cwd=self.repo, check=True, capture_output=True)
        subprocess.run(["git", "init", "--bare", str(self.origin)], check=True, capture_output=True)
        subprocess.run(["git", "remote", "add", "origin", str(self.origin)], cwd=self.repo, check=True)
        subprocess.run(["git", "push", "origin", "main"], cwd=self.repo, check=True, capture_output=True)

    def _worktrees_dir(self) -> Path:
        proc = _git(self.repo, "rev-parse", "--path-format=absolute", "--git-common-dir")
        return Path(proc.stdout.strip()) / "worktrees"

    def _add_worktree(self, name: str) -> Path:
        path = Path(self.tmp.name) / name
        proc = _git(self.repo, "worktree", "add", "--detach", str(path), "HEAD")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return path

    def _break_head(self, name: str) -> None:
        (self._worktrees_dir() / name / "HEAD").write_text(MISSING_SHA + "\n", encoding="utf-8")

    # --- heal() -----------------------------------------------------------

    def test_heal_removes_entry_with_missing_gitdir_target(self):
        wt = self._add_worktree("stale")
        admin = self._worktrees_dir() / "stale"
        self.assertTrue(admin.is_dir())
        # Delete the worktree directory but keep the admin entry (simulate an
        # interrupted `git worktree remove`).
        subprocess.run(["rm", "-rf", str(wt)], check=True)
        # Break the HEAD too so prune alone cannot fix it.
        self._break_head("stale")

        heal(str(self.repo))

        # prune or the manual sweep removed the entry; either way it is gone.
        self.assertFalse(admin.exists())

    def test_heal_removes_entry_with_unresolvable_head(self):
        self._add_worktree("broken-head")
        self._break_head("broken-head")
        admin = self._worktrees_dir() / "broken-head"

        removed = heal(str(self.repo))

        self.assertIn("broken-head", removed)
        self.assertFalse(admin.exists())

    def test_heal_keeps_healthy_worktree(self):
        self._add_worktree("healthy")
        admin = self._worktrees_dir() / "healthy"

        removed = heal(str(self.repo))

        self.assertNotIn("healthy", removed)
        self.assertTrue(admin.is_dir())

    def test_heal_keeps_locked_worktree_whose_path_exists(self):
        wt = self._add_worktree("locked-ok")
        _git(self.repo, "worktree", "lock", str(wt))
        self._break_head("locked-ok")
        admin = self._worktrees_dir() / "locked-ok"
        self.assertTrue((admin / "locked").exists())

        removed = heal(str(self.repo))

        self.assertNotIn("locked-ok", removed)
        self.assertTrue(admin.is_dir())

    def test_heal_removes_locked_worktree_whose_path_is_missing(self):
        wt = self._add_worktree("locked-gone")
        _git(self.repo, "worktree", "lock", str(wt))
        admin = self._worktrees_dir() / "locked-gone"
        subprocess.run(["rm", "-rf", str(wt)], check=True)
        self._break_head("locked-gone")

        removed = heal(str(self.repo))

        self.assertIn("locked-gone", removed)
        self.assertFalse(admin.exists())

    def test_heal_on_repo_without_worktrees_returns_empty(self):
        self.assertEqual(heal(str(self.repo)), [])

    def test_heal_never_touches_main_worktree(self):
        # The main worktree has no admin entry under .git/worktrees/; heal
        # must not create or remove anything for it.
        self._add_worktree("other")
        heal(str(self.repo))
        proc = _git(self.repo, "rev-parse", "HEAD")
        self.assertEqual(proc.returncode, 0)
        self.assertTrue((self.repo / "file.txt").exists())

    # --- fetch repair ------------------------------------------------------

    def test_fetch_fails_then_succeeds_after_heal(self):
        wt = self._add_worktree("fetch-break")
        subprocess.run(["rm", "-rf", str(wt)], check=True)
        self._break_head("fetch-break")

        def run_fetch():
            return _git(self.repo, "fetch", "--no-tags", "origin", "main")

        # Sanity: the fetch fails with the production error before healing.
        proc = run_fetch()
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(is_bad_object_worktree_error(proc.stderr))

        result = fetch_with_heal(run_fetch, str(self.repo))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_fetch_with_heal_passes_through_non_worktree_errors(self):
        def run_fetch():
            return subprocess.CompletedProcess(
                ["git", "fetch"], 1, "", "fatal: some other error"
            )

        result = fetch_with_heal(run_fetch, str(self.repo))
        self.assertEqual(result.returncode, 1)

    def test_fetch_with_heal_raises_host_blocker_when_retry_fails(self):
        calls = []

        def run_fetch():
            calls.append(1)
            return subprocess.CompletedProcess(
                ["git", "fetch"], 1, "",
                "fatal: bad object worktrees/stale/HEAD\n"
                "error: origin did not send all necessary objects",
            )

        with self.assertRaises(HostBlockerError) as ctx:
            fetch_with_heal(run_fetch, str(self.repo))
        self.assertTrue(str(ctx.exception).startswith(HOST_BLOCKER_ERROR_PREFIX))
        # Exactly two fetch attempts: the original and the retry.
        self.assertEqual(len(calls), 2)

    def test_is_bad_object_worktree_error(self):
        self.assertTrue(is_bad_object_worktree_error(
            "fatal: bad object worktrees/main1/HEAD"
        ))
        self.assertTrue(is_bad_object_worktree_error(
            "fatal: bad object worktrees/nexus-revert-abc12345/HEAD\n"
            "error: origin did not send all necessary objects"
        ))
        self.assertFalse(is_bad_object_worktree_error("fatal: some other error"))
        self.assertFalse(is_bad_object_worktree_error(""))


if __name__ == "__main__":
    unittest.main()
