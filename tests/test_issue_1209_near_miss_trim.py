"""#1209: near-miss salvage - free local trim on a diff at most 1.5x the limit.
Owner rule (2026-12-23): a trim must never touch a test file."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules import review_size_stats as rss
from modules.diff_trim import apply_trim
from modules.experiment_service import ExperimentService
from modules.experiment_service.models import STATUS_NEEDS_REVIEW, STATUS_SUCCEEDED
from tests.test_experiment_service import _init_git_repo, _make_result


def _feature(doc_lines: int, code_lines: int) -> str:
    doc = '"""\n' + "\n".join(f"Doc line {i}." for i in range(doc_lines)) + '\n"""\n'
    return doc + "".join(f"CONSTANT_{i} = {i}\n" for i in range(code_lines))


def _trim_output(path: str, search: str) -> str:
    return f"{path}\n<<<<<<< SEARCH\n{search}\n=======\n\n>>>>>>> REPLACE\n"


class _Base(unittest.TestCase):
    def setUp(self):
        for n in (rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, rss.SPLIT_DIFF_LINES_ENV,
                  rss.NEAR_MISS_FACTOR_ENV):
            p = patch.dict(os.environ)
            p.start()
            self.addCleanup(p.stop)
            os.environ.pop(n, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)


class IsNearMissTests(_Base):
    def test_boundaries(self):
        """(a) true at 305/300, false at 451/300, false at factor 0."""
        self.assertTrue(rss.is_near_miss(305, 300))
        self.assertFalse(rss.is_near_miss(451, 300))
        self.assertFalse(rss.is_near_miss(300, 300))
        self.assertFalse(rss.is_near_miss(305, 300, factor=0))
        with patch.dict(os.environ, {rss.NEAR_MISS_FACTOR_ENV: "0"}):
            self.assertFalse(rss.is_near_miss(305, 300))


class ApplyTrimTests(_Base):
    def test_garbage_leaves_worktree_identical(self):
        """(d) unit: garbage output changes nothing."""
        (self.root / "f.py").write_text(_feature(10, 5))
        before = (self.root / "f.py").read_bytes()
        ok, _ = apply_trim(str(self.root), "not SEARCH/REPLACE")
        self.assertFalse(ok)
        self.assertEqual((self.root / "f.py").read_bytes(), before)


class NearMissVerificationTests(_Base):
    """(b)(c) e2e through the verification size-stop wiring."""

    def setUp(self):
        super().setUp()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        _init_git_repo(self.repo)

    def _run(self, trim_output: str):
        content = _feature(10, 295)  # 305 diff lines with the docstring

        def _impl(*a, **kw):
            wd = kw.get("working_dir")
            if wd:
                (Path(wd) / "feature.py").write_text(content)
            return _make_result(final_message="implemented", sandbox="workspace-write")

        sel = MagicMock()
        sel.run.return_value = _make_result(final_message="Research summary: x")
        plan = MagicMock()
        plan.run.return_value = _make_result()
        impl = MagicMock()
        impl.run.side_effect = _impl
        svc = ExperimentService(
            selection_worker=sel, plan_worker_factory=lambda s: plan,
            worker_factory=lambda p: impl, db_path=str(self.root / "agent.db"),
            repo_root=str(self.repo), worktrees_root=str(self.root / "worktrees"),
        )
        svc.test_python_executable = sys.executable
        self.addCleanup(svc.close)
        exp = svc.create_experiment(goal="g")
        with patch.object(ExperimentService, "_call_trim_model", return_value=trim_output):
            result = svc.run_experiment(exp.id)
        return svc, exp, result

    def test_trim_saves_near_miss_and_continues(self):
        """(b) 305 lines with a 10-line docstring; trim removes it -> under 300."""
        doc = '"""\n' + "\n".join(f"Doc line {i}." for i in range(10)) + '\n"""'
        _svc, _exp, result = self._run(_trim_output("feature.py", doc))
        self.assertEqual(result.status, STATUS_SUCCEEDED, result.error)

    def test_rejected_trim_stops_with_suffix(self):
        """(c) trim touching a test file is rejected; reason gets the suffix."""
        svc, exp, result = self._run(
            _trim_output("tests/test_placeholder.py", "import unittest"))
        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
        self.assertTrue(result.error.startswith("diff_too_large:"), result.error)
        self.assertIn("(trim tried:", result.error)
        wt = Path(svc.get_experiment(exp.id).worktree_path)
        self.assertIn("Doc line 0.", (wt / "feature.py").read_text())


if __name__ == "__main__":
    unittest.main()
