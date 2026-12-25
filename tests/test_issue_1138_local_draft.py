"""VM-only draft admission and durable outcomes (#1138)."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from modules import local_draft as draft
from modules import local_coding_worker as coding


class DraftTests(unittest.TestCase):
    def use(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.db = str(self.root / "draft.db")
        self.conn = draft._connect_write(self.db)
        self.addCleanup(self.conn.close)
        draft._ensure_table(self.conn)
        self.candidate = SimpleNamespace(ref="1138", title="Fix addition")
        self.client = SimpleNamespace(model="fake", timeout=300,
                                      context_size=AsyncMock(return_value=4096),
                                      count_tokens=AsyncMock(return_value=200),
                                      complete=AsyncMock(return_value="invalid edit"))
        self.use(patch.dict(os.environ, {draft.ENV_ENABLED: "1",
                                         draft.ENV_DRAFT_SECONDS: "1800"}))
        self.use(patch("modules.llama_cpp_client.LlamaCppClient", return_value=self.client))
        self.use(patch.object(coding, "generate_failing_tests", return_value=([], "")))
        self.rates = self.use(patch.object(coding, "LocalModelRates")).return_value
        self.rates.medians.return_value = (25, 3)
        # #1262: the draft side reads rates through modules.local_model_rates;
        # pin the same medians there so both sides share one snapshot.
        self.draft_rates = self.use(
            patch("modules.local_model_rates.LocalModelRates")).return_value
        self.draft_rates.medians.return_value = (25, 3)
        self.use(patch.object(coding.LocalCodingWorker, "_localize",
                               side_effect=lambda task, *_: (task, 0)))
        self.use(patch.object(coding.LocalCodingWorker, "_fact_check",
                               side_effect=lambda task, *_: (task, 0)))
        self.create = self.use(patch.object(draft, "_create_worktree", return_value=str(self.root)))
        self.remove = self.use(patch.object(draft, "_remove_worktree"))
        self.changed = self.use(patch.object(draft, "_changed_paths", return_value=[]))
        self.diff = self.use(patch.object(draft, "_worktree_diff", return_value="diff"))
        self.verify = self.use(patch.object(draft, "_run_draft_tests", return_value=(None, False)))
        self.addCleanup(draft.wait_idle, 10)

    def start(self, worker=None):
        factory = None if worker is None else lambda client: worker
        return draft.draft_next(self.candidate, "abc", self.db, repo_root=str(self.root),
                                worker_factory=factory)

    def finish(self, worker=None):
        self.assertTrue(self.start(worker))
        draft.wait_idle(10)
        row, = draft.list_drafts(db_path=self.db)
        self.assertFalse(self.start(worker))
        return row

    def test_patch_reaches_model_at_three_tokens_per_second(self):
        row = self.finish()
        self.client.complete.assert_awaited_once()
        self.assertGreaterEqual(self.client.complete.await_args.kwargs["max_tokens"], 768)
        self.assertIn("budget source=", row["reason"])
        self.assertIn(row["outcome"], ("no_diff", "edit_format"))

    def test_model_timeout(self):
        self.client.complete.side_effect = TimeoutError()
        row = self.finish()
        self.assertEqual(row["outcome"], "too_slow")
        self.assertTrue(row["reason"].startswith("deadline"))

    def test_worker_deadline_takes_precedence_over_refusal(self):
        result = SimpleNamespace(success=False, timed_out=True, error="local_too_slow: late")
        row = self.finish(SimpleNamespace(run=lambda **kwargs: result))
        self.assertEqual(row["outcome"], "too_slow")
        self.assertTrue(row["reason"].startswith("deadline"))
        self.verify.assert_not_called()

    def test_context_refusal(self):
        self.client.context_size.return_value = 512
        row = self.finish()
        self.client.complete.assert_not_called()
        self.assertEqual(row["outcome"], "not_called")
        # #1166: the reason is the full refusal text, still kind-prefixed.
        self.assertEqual(coding.local_not_called_reason(row["reason"]), "context_too_small")
        self.assertTrue(row["reason"].startswith("context_too_small:"))

    def test_short_override_raises_the_budget_and_calls_the_model(self):
        # #1237: a too-small env budget is raised instead of refused up front.
        # #1262: the raise and the worker's first admission share one rate
        # snapshot - the worker's own store reading slower medians cannot
        # refuse the call the raise budgeted for.
        with patch.dict(os.environ, {draft.ENV_DRAFT_SECONDS: "300"}):
            self.rates.medians.return_value = (25, 0.5)  # the worker store disagrees
            row = self.finish()
        self.client.complete.assert_awaited_once()
        self.assertNotEqual(row["outcome"], "not_called")
        self.assertGreater(self.client.timeout, 300 * 0.45)

    def applied(self):
        self.changed.return_value = ["calc.py", "tests/test_calc.py"]
        worker = SimpleNamespace(generated_tests=("tests.test_calc",),
                                 generated_test_file="tests/test_calc.py")
        def run(working_dir, **kwargs):
            path = Path(working_dir, worker.generated_test_file)
            path.parent.mkdir()
            path.write_text("# generated")
            return SimpleNamespace(success=True)
        worker.run = run
        return self.finish(worker)

    def test_verifies_in_original_background_worktree(self):
        def verify(path, tests, remaining):
            if not Path(path, "tests/test_calc.py").exists() or self.remove.called:
                raise RuntimeError("generated test missing")
            return None, False
        self.verify.side_effect = verify
        row = self.applied()
        self.assertEqual(row["outcome"], "applied_tests_pass")
        self.assertEqual(self.verify.call_args.args[1], ("tests.test_calc",))
        self.assertIn("budget source=", row["reason"])
        self.remove.assert_called_once()

    def test_test_timeout_never_produces_handover(self):
        self.verify.return_value = ("timeout", True)
        row = self.applied()
        self.assertEqual(row["outcome"], "too_slow")
        self.assertTrue(row["reason"].startswith("deadline"))
        self.diff.assert_not_called()
        self.assertIsNone(row["diff_path"])

    def test_verification_crash_is_terminal(self):
        self.verify.side_effect = OSError("failed")
        self.assertEqual(self.applied()["outcome"], "error")
        self.remove.assert_called_once()
        self.diff.assert_not_called()

    def test_setup_failure_is_terminal(self):
        self.create.side_effect = OSError("failed")
        self.assertEqual(self.finish()["outcome"], "error")
        self.client.complete.assert_not_called()

    def test_interrupted_claim_cannot_be_finalized_late(self):
        token, _ = draft._claim_draft(self.conn, issue=1138, main_sha="abc", lease_seconds=60)
        draft._mark_interrupted(self.conn, token)
        draft._finalize(self.conn, issue=1138, main_sha="abc", token=token,
                        outcome="too_slow", reason="deadline", seconds=1,
                        changed=[], tests=(), diff_path=None)
        self.assertFalse(self.start())
        row, = draft.list_drafts(db_path=self.db)
        self.assertEqual((row["outcome"], row["reason"]), ("interrupted", None))

    def test_upgrade_twice_preserves_history(self):
        self.conn.execute("ALTER TABLE local_drafts DROP COLUMN reason")
        self.conn.execute("INSERT INTO local_drafts(issue, main_sha, created_at, outcome) "
                          "VALUES (1138, 'abc', 'old', 'too_slow')")
        for _ in range(2):
            draft._ensure_table(self.conn)
        row, = draft.list_drafts(db_path=self.db)
        self.assertIsNone(row["reason"])
        self.assertFalse(any(key.startswith("home_gpu") for key in row))
        self.assertFalse(self.start())
