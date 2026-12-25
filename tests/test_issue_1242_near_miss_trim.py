"""#1242: near-miss trim wired into the pre-review size stop (verification.py)."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from modules.experiment_service.service_parts.verification import VerificationMixin
from modules.review_size_stats import DiffSize, is_near_miss

TRIM_OK = 'big.py\n<<<<<<< SEARCH\n"""docstring"""\n=======\n>>>>>>> REPLACE\n'
TRIM_TEST = 'tests/test_x.py\n<<<<<<< SEARCH\nimport unittest\n=======\n>>>>>>> REPLACE\n'


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True)


class NearMissTrimTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        _git(self.root, "init", "-q")
        _git(self.root, "config", "user.email", "t@e.com")
        _git(self.root, "config", "user.name", "T")
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_x.py").write_text("import unittest\n")
        (self.root / "big.py").write_text("x = 1\n")
        _git(self.root, "add", "-A")
        _git(self.root, "commit", "-q", "-m", "base")
        body = '"""docstring"""\n' + "".join(f"x{i} = {i}\n" for i in range(304))
        (self.root / "big.py").write_text(body)
        self.before = {
            str(p.relative_to(self.root)): p.read_bytes()
            for p in self.root.rglob("*") if p.is_file() and ".git" not in p.parts
        }
        self.service = MagicMock()
        self.service.get_experiment.return_value = MagicMock(base_commit_sha="HEAD")
        self.elog = MagicMock()
        self.size = DiffSize(1, 305, 0)
        self.files = [("big.py", 305, 0)]

    def _call(self, response=None, error=None, exit_code=0, numstat=None):
        client = MagicMock()
        client.complete = AsyncMock(side_effect=error) if error else AsyncMock(return_value=response)
        test_run = MagicMock(exit_code=exit_code, timed_out=False, exception=None)
        self.service._verification_numstat.return_value = numstat or (
            DiffSize(1, 295, 0), [("big.py", 295, 0)],
        )
        with patch("modules.llama_cpp_client.LlamaCppClient", return_value=client), patch(
            "modules.experiment_service.service_parts.verification.run_verification_test_monitored",
            return_value=test_run,
        ):
            return VerificationMixin._try_near_miss_trim(
                self.service, "exp", str(self.root), self.size, 300,
                self.files, ["python", "-m", "pytest"], self.elog,
            )

    def _assert_restored(self):
        after = {
            str(p.relative_to(self.root)): p.read_bytes()
            for p in self.root.rglob("*") if p.is_file() and ".git" not in p.parts
        }
        self.assertEqual(after, self.before)

    def test_a_trim_success_goes_to_review(self):
        r = self._call(response=TRIM_OK, exit_code=0)
        self.assertEqual(r["outcome"], "applied")
        self.assertTrue(r["tests_ok"])
        self.assertLess(r["after_lines"], 300)

    def test_b_tests_red_restores_tree(self):
        r = self._call(response=TRIM_OK, exit_code=1)
        self.assertEqual(r["outcome"], "failed")
        self.assertFalse(r["tests_ok"])
        self._assert_restored()

    def test_c_trim_touching_test_file_rejected(self):
        r = self._call(response=TRIM_TEST, exit_code=0)
        self.assertEqual(r["outcome"], "rejected")
        self._assert_restored()

    def test_d_client_exception_restores(self):
        r = self._call(error=RuntimeError("boom"))
        self.assertEqual(r["outcome"], "error")
        self._assert_restored()

    def test_e_factor_zero_disables_near_miss(self):
        with patch.dict(os.environ, {"NEXUS_NEAR_MISS_FACTOR": "0"}):
            self.assertFalse(is_near_miss(305, 300))
        self.assertTrue(is_near_miss(305, 300))


if __name__ == "__main__":
    unittest.main()
