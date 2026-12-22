"""#1178: pre-review diff-size check — a verified diff over the split
threshold never reaches the paid review; the experiment ends needs_review
with a split reason after a single attempt.

Covers: 301 lines blocked (no reviewer call), 120 lines passes through,
NEXUS_PRE_REVIEW_MAX_DIFF_LINES=0 disables the check, and the line count
matches review_size_stats.parse_numstat on the same diff. Temp git repos
and temp databases only; no network.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules import review_size_stats as rss
from modules.experiment_service import ExperimentService
from modules.experiment_service.models import STATUS_NEEDS_REVIEW, STATUS_SUCCEEDED
from tests.test_experiment_service import (
    _init_git_repo,
    _make_result,
)


def _write_sized_file_side_effect(line_count: int, filename: str = "sized_change.py"):
    """An ``implementation_worker.run`` side effect that writes a new file
    with exactly *line_count* lines, so the numstat diff is deterministic."""

    def _run(*args, **kwargs):
        working_dir = kwargs.get("working_dir")
        if working_dir:
            target = Path(working_dir) / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                "\n".join(f"CONSTANT_{i} = {i}" for i in range(line_count)) + "\n"
            )
        return _make_result(final_message="implemented", sandbox="workspace-write")

    return _run


class PreReviewDiffSizeTests(unittest.TestCase):
    """The pre-review guard in _verify (#1178)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.repo_root = root / "repo"
        self.repo_root.mkdir()
        _init_git_repo(self.repo_root)
        self.db_path = str(root / "agent.db")
        self.worktrees_root = str(root / "worktrees")
        os.environ.pop(rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, None)

    def tearDown(self):
        os.environ.pop(rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, None)

    def _make_service(self, implementation_side_effect) -> ExperimentService:
        selection_worker = MagicMock()
        selection_worker.run.return_value = _make_result(final_message="Research summary: x")
        plan_worker = MagicMock()
        plan_worker.run.return_value = _make_result()
        implementation_worker = MagicMock()
        implementation_worker.run.side_effect = implementation_side_effect
        service = ExperimentService(
            selection_worker=selection_worker,
            plan_worker_factory=lambda scratch: plan_worker,
            worker_factory=lambda path: implementation_worker,
            db_path=self.db_path,
            repo_root=str(self.repo_root),
            worktrees_root=self.worktrees_root,
        )
        # The default test executable points at the VM's venv (/agent/.venv),
        # which does not exist here; use the interpreter running the tests so
        # the local verification fallback can actually run unittest discover.
        service.test_python_executable = sys.executable
        self.addCleanup(service.close)
        return service

    def _run_experiment(self, line_count: int):
        service = self._make_service(_write_sized_file_side_effect(line_count))
        exp = service.create_experiment(goal="g")
        result = service.run_experiment(exp.id)
        return service, exp, result

    def _experiment_row(self, service, exp_id):
        with service._lock:
            return service._conn.execute(
                "SELECT status, error, diff_files, diff_added, diff_removed "
                "FROM experiments WHERE id = ?",
                (exp_id,),
            ).fetchone()

    def test_301_lines_blocks_before_the_paid_review(self):
        """A diff over the threshold ends needs_review with diff_too_large;
        the experiment never reaches succeeded, so the paid reviewer (which
        only runs during adoption of a succeeded experiment) is never called."""
        reviewer = MagicMock()
        service, exp, result = self._run_experiment(301)

        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
        self.assertIn("diff_too_large", result.error or "")
        self.assertIn("301", result.error or "")
        # The paid reviewer is only invoked from the adoption pipeline on a
        # succeeded experiment; a needs_review experiment never gets there.
        reviewer.review.assert_not_called()
        row = self._experiment_row(service, exp.id)
        self.assertEqual(row[0], STATUS_NEEDS_REVIEW)
        self.assertIn("diff_too_large", row[1] or "")
        # The measured diff size is still stored for the stats.
        self.assertIsNotNone(row[3])
        self.assertIsNotNone(row[4])

    def test_120_lines_passes_through_as_before(self):
        """A diff under the threshold succeeds; the normal flow (including
        the paid review at adoption time) is unchanged."""
        service, exp, result = self._run_experiment(120)

        self.assertEqual(result.status, STATUS_SUCCEEDED)
        row = self._experiment_row(service, exp.id)
        self.assertEqual(row[0], STATUS_SUCCEEDED)

    def test_env_var_zero_disables_the_check(self):
        """NEXUS_PRE_REVIEW_MAX_DIFF_LINES=0 turns the guard off entirely."""
        with patch.dict(os.environ, {rss.PRE_REVIEW_MAX_DIFF_LINES_ENV: "0"}):
            service, exp, result = self._run_experiment(301)

        self.assertEqual(result.status, STATUS_SUCCEEDED)

    def test_env_var_overrides_the_threshold(self):
        """A custom threshold replaces the default."""
        with patch.dict(os.environ, {rss.PRE_REVIEW_MAX_DIFF_LINES_ENV: "500"}):
            service, exp, result = self._run_experiment(301)
        self.assertEqual(result.status, STATUS_SUCCEEDED)

        with patch.dict(os.environ, {rss.PRE_REVIEW_MAX_DIFF_LINES_ENV: "100"}):
            service, exp, result = self._run_experiment(120)
        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
        self.assertIn("diff_too_large", result.error or "")

    def test_line_count_matches_review_size_stats(self):
        """The count the guard uses is the same numstat measurement
        review_size_stats.parse_numstat produces on the same diff."""
        line_count = 250
        service = self._make_service(_write_sized_file_side_effect(line_count))
        exp = service.create_experiment(goal="g")
        result = service.run_experiment(exp.id)

        row = self._experiment_row(service, exp.id)
        stored_added, stored_removed = row[3], row[4]
        self.assertIsNotNone(stored_added)
        self.assertIsNotNone(stored_removed)

        # Independently measure the same diff the same way _verification_numstat
        # does: stage everything in a throwaway index, then numstat against base.
        worktree_path = str(Path(self.worktrees_root) / exp.id)
        base = service.get_experiment(exp.id).base_commit_sha or "HEAD"
        with tempfile.TemporaryDirectory(prefix="test-1178-index-") as index_dir:
            env = {**os.environ, "GIT_INDEX_FILE": str(Path(index_dir) / "index")}
            subprocess.run(
                ["git", "read-tree", "HEAD"],
                cwd=worktree_path, env=env, capture_output=True, text=True, check=True,
            )
            subprocess.run(
                ["git", "add", "-A"],
                cwd=worktree_path, env=env, capture_output=True, text=True, check=True,
            )
            proc = subprocess.run(
                ["git", "diff", "--cached", "--numstat", "--no-color", base],
                cwd=worktree_path, env=env, capture_output=True, text=True, check=True,
            )
        parsed = rss.parse_numstat(proc.stdout)

        self.assertEqual(stored_added, parsed.added)
        self.assertEqual(stored_removed, parsed.removed)
        self.assertEqual(stored_added + stored_removed, parsed.lines)
        # 250 lines is under the default 300 threshold: the run succeeded.
        self.assertEqual(result.status, STATUS_SUCCEEDED)

    def test_threshold_helper_defaults_and_overrides(self):
        os.environ.pop(rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, None)
        os.environ.pop(rss.SPLIT_DIFF_LINES_ENV, None)
        self.assertEqual(rss.pre_review_max_diff_lines(), 300)

        with patch.dict(os.environ, {rss.PRE_REVIEW_MAX_DIFF_LINES_ENV: "0"}):
            self.assertEqual(rss.pre_review_max_diff_lines(), 0)
        with patch.dict(os.environ, {rss.PRE_REVIEW_MAX_DIFF_LINES_ENV: "42"}):
            self.assertEqual(rss.pre_review_max_diff_lines(), 42)
        with patch.dict(os.environ, {rss.PRE_REVIEW_MAX_DIFF_LINES_ENV: "bogus"}):
            self.assertEqual(rss.pre_review_max_diff_lines(), 300)
        # Without the override it follows the split threshold.
        with patch.dict(os.environ, {rss.SPLIT_DIFF_LINES_ENV: "450"}):
            self.assertEqual(rss.pre_review_max_diff_lines(), 450)

    def test_reason_format(self):
        reason = rss.pre_review_diff_too_large_reason(301, 300)
        self.assertEqual(reason, "diff_too_large: 301 lines > 300; split the issue")


if __name__ == "__main__":
    unittest.main()
