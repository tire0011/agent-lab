"""#1254: near-miss trim at the pre-review size stop (salvage monkeypatched)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import json

from modules import diff_trim
from modules.local_coding_worker import LocalCodingWorker, LocalTooSlowError
from modules import review_size_stats as rss
from modules.experiment_service import ExperimentService
from modules.experiment_service.models import STATUS_NEEDS_REVIEW, STATUS_SUCCEEDED
from tests.test_experiment_service import _init_git_repo, _make_result
from tests.test_issue_1202_worker_diff_budget import _sized_content, _write_sized_file_side_effect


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

    def _run(self, outcome=None, side_effect=None):
        salvage = MagicMock(side_effect=side_effect, return_value={
            "before": 301, "after": 301, "attempts": 1, "tests_ok": outcome == "saved",
            "outcome": outcome, "latency_s": 0.1})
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
        exp = service.create_experiment(goal="g")
        try:
            with patch.object(diff_trim, "near_miss_salvage", salvage):
                return service.run_experiment(exp.id), salvage
        finally:
            with open(service.experiment_log_path(exp.id), encoding="utf-8") as fh:
                self.events = [e for e in map(json.loads, filter(str.strip, fh))
                               if e.get("event") == "pre_review_trim"]

    def test_saved_reverifies_trimmed_tree_and_succeeds(self):
        def shrink(worktree, files, threshold, generate, run_tests, measure):
            Path(worktree, "sized_change.py").write_text(_sized_content(250))
            return {"before": 301, "after": measure(), "outcome": "saved"}
        result, salvage = self._run(side_effect=shrink)
        salvage.assert_called_once()  # the re-verification never trims twice
        self.assertEqual(result.status, STATUS_SUCCEEDED, result.error)
        self.assertEqual((result.diff_added, len(self.events)), (250, 1))
        self.assertIn("CONSTANT_249", result.diff_text)
        self.assertNotIn("CONSTANT_250 ", result.diff_text)

    def test_salvage_failure_is_reported_not_swallowed(self):
        result, _ = self._run(side_effect=RuntimeError("rollback incomplete: x.py"))
        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
        self.assertIn("(trim failed, check the worktree: RuntimeError: rollback incomplete", result.error)
        self.assertEqual([e["outcome"] for e in self.events], ["failed"])

    def test_interrupt_during_salvage_propagates_with_one_failed_event(self):
        with self.assertRaises(KeyboardInterrupt):
            self._run(side_effect=KeyboardInterrupt())
        self.assertEqual([e["outcome"] for e in self.events], ["failed"])

    def test_not_saved_keeps_size_stop_with_suffix(self):
        for outcome, suffix in (("restored", " (trim tried: 301 lines after)"),
                                ("skipped", " (trim skipped: local_too_slow)")):
            with self.subTest(outcome=outcome):
                result, _salvage = self._run(outcome)
                self.assertEqual(len(self.events), 1)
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


class BudgetedCallTests(unittest.TestCase):
    def _worker(self, prompt_rate):
        client = MagicMock(spec=["complete", "timeout", "model"], timeout=300, model="m")
        worker = LocalCodingWorker(client=client, max_tokens=1024)
        worker.rates = MagicMock(medians=MagicMock(return_value=(prompt_rate, 50.0)))
        return worker, client

    def test_unaffordable_prompt_is_local_too_slow_without_a_call(self):
        worker, client = self._worker(prompt_rate=1.0)
        with self.assertRaisesRegex(LocalTooSlowError, "local_too_slow"):
            worker.budgeted_call("x" * 20000)
        client.complete.assert_not_called()
        worker.rates.record_refusal.assert_called_once()

    def test_affordable_call_uses_the_normal_model_call(self):
        worker, client = self._worker(prompt_rate=1000.0)
        with patch.object(worker, "_model_call", return_value="ok") as call:
            self.assertEqual(worker.budgeted_call("short"), "ok")
        self.assertLessEqual(call.call_args.args[2], 1024)
