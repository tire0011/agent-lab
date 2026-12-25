"""#1259 (review follow-up for #1254): budgeted_call refuses prompts over the
model's context window even without measured rates, and one local worker is
shared by all near-miss salvage attempts instead of one per attempt."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import json

from modules import diff_trim
from modules import review_size_stats as rss
from modules.experiment_service import ExperimentService
from modules.experiment_service.models import STATUS_NEEDS_REVIEW
from modules.local_coding_worker import (
    CONTEXT_TOO_SMALL,
    ContextTooSmallError,
    LocalCodingWorker,
    is_context_too_small,
)
from tests.test_experiment_service import _init_git_repo, _make_result
from tests.test_issue_1202_worker_diff_budget import _write_sized_file_side_effect


def _worker(n_ctx, counted_tokens, rates=(None, None), max_tokens=1024):
    """A worker whose client reports *n_ctx* and counts every prompt as *counted_tokens*."""
    client = MagicMock(timeout=300, model="m")
    client.context_size = AsyncMock(return_value=n_ctx)
    client.count_tokens = AsyncMock(return_value=counted_tokens)
    worker = LocalCodingWorker(client=client, max_tokens=max_tokens)
    worker.rates = MagicMock(medians=MagicMock(return_value=rates))
    return worker, client


class BudgetedCallContextTests(unittest.TestCase):
    def test_over_context_without_measured_rates_is_refused(self):
        # #1259: allowance is None (no rates), so only the n_ctx guard can stop this.
        worker, client = _worker(n_ctx=2048, counted_tokens=5000)
        with self.assertRaises(ContextTooSmallError) as raised:
            worker.budgeted_call("x" * 20000)
        self.assertTrue(is_context_too_small(str(raised.exception)))
        self.assertTrue(str(raised.exception).startswith(CONTEXT_TOO_SMALL))
        client.complete.assert_not_called()
        worker.rates.record_refusal.assert_not_called()

    def test_over_context_is_refused_even_when_the_time_budget_affords_it(self):
        # Measured rates afford 5000 prompt tokens, but n_ctx 2048 cannot hold them.
        worker, client = _worker(n_ctx=2048, counted_tokens=5000, rates=(1000.0, 50.0))
        with self.assertRaises(ContextTooSmallError):
            worker.budgeted_call("x" * 20000)
        client.complete.assert_not_called()

    def test_prompt_within_the_context_window_is_called(self):
        worker, _client = _worker(n_ctx=2048, counted_tokens=100)
        with patch.object(worker, "_model_call", return_value="ok") as call:
            self.assertEqual(worker.budgeted_call("short"), "ok")
        call.assert_called_once()
        self.assertLessEqual(call.call_args.args[2], 1024)


class SalvageWorkerReuseTests(unittest.TestCase):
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

    def test_salvage_attempts_share_one_local_worker(self):
        created = []

        def factory(_path):
            worker = MagicMock()
            worker.budgeted_call.return_value = "trim"
            created.append(worker)
            return worker

        used = []

        def salvage(worktree, files, threshold, generate, run_tests, measure):
            before = len(created)
            generate("first attempt")
            generate("second attempt")
            used.extend(created[before:])
            return {"before": 301, "after": 301, "attempts": 2, "tests_ok": False,
                    "outcome": "restored", "latency_s": 0.1}

        workers = [MagicMock() for _ in range(3)]
        workers[0].run.return_value = _make_result(final_message="Research summary: x")
        workers[1].run.return_value = _make_result()
        workers[2].run.side_effect = _write_sized_file_side_effect(301, "implemented")
        service = ExperimentService(
            selection_worker=workers[0], plan_worker_factory=lambda s: workers[1],
            worker_factory=lambda p: workers[2], local_worker_factory=factory,
            db_path=str(self.root / "agent.db"), repo_root=str(self.repo_root),
            worktrees_root=str(self.root / "worktrees"),
            experiment_log_dir=str(self.root / "logs"), test_python_executable=sys.executable)
        self.addCleanup(service.close)
        exp = service.create_experiment(goal="g")
        with patch.object(diff_trim, "near_miss_salvage", MagicMock(side_effect=salvage)):
            result = service.run_experiment(exp.id)
        # Both attempts went through one shared worker, not one worker per attempt.
        self.assertEqual(len(used), 1)
        self.assertEqual(used[0].budgeted_call.call_count, 2)
        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
        with open(service.experiment_log_path(exp.id), encoding="utf-8") as fh:
            events = [e for e in map(json.loads, filter(str.strip, fh))
                      if e.get("event") == "pre_review_trim"]
        self.assertEqual([e["outcome"] for e in events], ["restored"])


if __name__ == "__main__":
    unittest.main()
