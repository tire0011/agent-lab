"""#1254: near-miss trim at the pre-review size stop (salvage monkeypatched)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules import diff_trim
from modules import review_size_stats as rss
from modules.experiment_service import ExperimentService
from modules.experiment_service.models import STATUS_NEEDS_REVIEW, STATUS_SUCCEEDED
from tests.test_experiment_service import _init_git_repo, _make_result
from tests.test_issue_1202_worker_diff_budget import _write_sized_file_side_effect


class NearMissTrimTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo_root = self.root / "repo"
        _init_git_repo(self.repo_root)
        env = {"NEXUS_NEAR_MISS_FACTOR": "1.5", rss.PRE_REVIEW_MAX_DIFF_LINES_ENV: "300"}
        patcher = patch.dict(os.environ, env)
        self.addCleanup(patcher.stop)
        patcher.start()

    def _run(self, outcome=None):
        salvage = MagicMock(return_value={"before": 301, "after": 301, "attempts": 1,
                                          "tests_ok": outcome == "saved", "outcome": outcome,
                                          "latency_s": 0.1}) if outcome else MagicMock()
        workers = [MagicMock() for _ in range(3)]
        workers[0].run.return_value = _make_result(final_message="Research summary: x")
        workers[1].run.return_value = _make_result()
        workers[2].run.side_effect = _write_sized_file_side_effect(301, "implemented")
        service = ExperimentService(
            selection_worker=workers[0], plan_worker_factory=lambda s: workers[1],
            worker_factory=lambda p: workers[2], db_path=str(self.root / "agent.db"),
            repo_root=str(self.repo_root), worktrees_root=str(self.root / "worktrees"),
            experiment_log_dir=str(self.root / "logs"), test_python_executable=sys.executable)
        self.addCleanup(service.close)
        with patch.object(diff_trim, "near_miss_salvage", salvage):
            exp = service.create_experiment(goal="g")
            return service.run_experiment(exp.id), salvage

    def test_saved_keeps_succeeded(self):
        result, salvage = self._run("saved")
        salvage.assert_called_once()
        self.assertEqual(result.status, STATUS_SUCCEEDED, result.error)

    def test_not_saved_keeps_size_stop_with_suffix(self):
        for outcome, suffix in (("restored", " (trim tried: 301 lines after)"),
                                ("skipped", " (trim skipped: local_too_slow)")):
            with self.subTest(outcome=outcome):
                result, _salvage = self._run(outcome)
                self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
                self.assertIn("diff_too_large: 301 lines > 300", result.error)
                self.assertTrue(result.error.endswith(suffix), result.error)

    def test_factor_zero_never_calls_salvage(self):
        os.environ["NEXUS_NEAR_MISS_FACTOR"] = "0"
        result, salvage = self._run()
        salvage.assert_not_called()
        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
        self.assertTrue(result.error.startswith("diff_too_large: 301 lines > 300")
                        and "trim" not in result.error, result.error)
