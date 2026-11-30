"""Verification test runs get their own TMPDIR, and old ones are pruned:
2026-11-22 the VM's /tmp held 30,000 leftover test directories (7.3 GB)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from modules import verification_env
from modules.verification_env import build_verification_test_env, prune_test_tmp, verification_tmp_parent


class TestTmpTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(verification_env.tempfile, "gettempdir", return_value=tmp.name)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_test_run_writes_its_temp_files_below_its_own_run_dir(self):
        env = build_verification_test_env({"PATH": os.environ.get("PATH", ""), "AGENT_DB_PATH": "/prod.db"})
        run_dir = Path(env["TMPDIR"])
        self.assertEqual(run_dir.parent, verification_tmp_parent())
        self.assertTrue(env["AGENT_DB_PATH"].startswith(str(run_dir)))
        out = subprocess.run([sys.executable, "-c", "import tempfile; print(tempfile.mkdtemp())"],
                             env=env, capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(Path(out).parent, run_dir)

    def test_prune_removes_only_old_run_dirs(self):
        old = Path(build_verification_test_env({})["TMPDIR"])
        (old / "leftover").mkdir()
        fresh = Path(build_verification_test_env({})["TMPDIR"])
        past = time.time() - 7 * 3600
        os.utime(old, (past, past))
        self.assertEqual(prune_test_tmp(), 1)
        self.assertFalse(old.exists())
        self.assertTrue(fresh.exists())

    def test_prune_removes_run_dirs_whose_creator_has_exited(self):
        """2026-11-30: the 6 h window alone still held ~4 GB of finished runs."""
        child = subprocess.run(
            [sys.executable, "-c", "from modules.verification_env import new_test_tmp_dir; print(new_test_tmp_dir())"],
            capture_output=True, text=True, check=True, cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "TMPDIR": str(Path(tempfile.gettempdir()))},
        ).stdout.strip()
        finished = verification_tmp_parent() / Path(child).name
        finished.mkdir(parents=True, exist_ok=True)
        mine = Path(build_verification_test_env({})["TMPDIR"])
        legacy = verification_tmp_parent() / "run-abc"
        legacy.mkdir()
        past = time.time() - 120
        for path in (finished, mine, legacy):
            os.utime(path, (past, past))
        self.assertEqual(prune_test_tmp(), 1)
        self.assertFalse(finished.exists())
        self.assertTrue(mine.exists())  # this process still runs
        self.assertTrue(legacy.exists())  # no pid: only the 6 h age applies

    def test_a_just_finished_run_dir_stays_for_the_grace_period(self):
        name = "run-999999999-x"
        young = verification_tmp_parent() / name
        young.mkdir(parents=True)
        with mock.patch.object(verification_env, "_owner_gone", return_value=True):
            self.assertEqual(prune_test_tmp(), 0)
            past = time.time() - 120
            os.utime(young, (past, past))
            self.assertEqual(prune_test_tmp(), 1)

    def test_prune_without_parent_is_a_no_op(self):
        self.assertEqual(prune_test_tmp(), 0)


if __name__ == "__main__":
    unittest.main()


class CodingAgentTmpTests(unittest.TestCase):
    def test_a_coding_agent_run_gets_its_own_pruned_tmpdir(self):
        """2026-11-25: tests the agents ran themselves left ~3000 /tmp entries a day."""
        from modules.coding_worker import filtered_env

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(verification_env.tempfile, "gettempdir", return_value=tmp):
            first, second = filtered_env(), filtered_env()
            self.assertEqual(Path(first["TMPDIR"]).parent, verification_tmp_parent())
            self.assertNotEqual(first["TMPDIR"], second["TMPDIR"])
            self.assertEqual(first["TMPDIR"], first["TEMP"])
