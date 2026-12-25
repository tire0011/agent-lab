"""#1237: draft admission at measured model rates."""

from __future__ import annotations

import math
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from modules import local_draft as draft
from modules import local_coding_worker as coding


def _write_rates(path: Path, **models: tuple[float, float]) -> None:
    """Write a rates file: ``model=(prompt_tps, gen_tps)`` pairs."""
    path.write_text(json.dumps({"models": {
        name: {"prompt_tokens_per_second": [pair[0]], "generation_tokens_per_second": [pair[1]]}
        for name, pair in models.items()
    }}), encoding="utf-8")


class DraftBudgetTests(unittest.TestCase):
    def use(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.db = str(self.root / "draft.db")
        conn = draft._connect_write(self.db)
        self.addCleanup(conn.close)
        draft._ensure_table(conn)
        self.rates = self.root / "rates.json"
        self.client = SimpleNamespace(model="fake", timeout=0.0)
        self.candidate = SimpleNamespace(ref="1237", title="t", payload={"body": "b"})
        self.use(patch.dict(os.environ, {
            draft.ENV_ENABLED: "1", draft.ENV_DRAFT_SECONDS: "",
            coding.ENV_MIN_USEFUL_PATCH_TOKENS: "",
            "LOCAL_MODEL_RATES_PATH": str(self.rates),
        }))
        self.use(patch("modules.llama_cpp_client.LlamaCppClient", return_value=self.client))
        self.use(patch.object(draft, "_create_worktree", return_value=str(self.root)))
        self.use(patch.object(draft, "_remove_worktree"))
        self.use(patch.object(draft, "_changed_paths", return_value=[]))
        self.addCleanup(draft.wait_idle, 10)

    def start(self, client=None) -> bool:
        worker = SimpleNamespace(run=lambda **_kw: SimpleNamespace(
            success=False, timed_out=False, error="stub failure"))
        return draft.draft_next(self.candidate, "abc123", self.db, repo_root=str(self.root),
                                client=client, worker_factory=lambda _client: worker)

    def test_env_budget_too_small_is_raised_to_afford_a_useful_patch(self):
        _write_rates(self.rates, fake=(7.0, 2.95))
        with patch.dict(os.environ, {draft.ENV_DRAFT_SECONDS: "300"}):
            self.assertEqual(draft.draft_seconds_budget(model="fake"), (300.0, "env"))
            with self.assertLogs("modules.local_draft", level="INFO") as logs:
                self.assertTrue(self.start())
        draft.wait_idle(10)
        self.assert_minimum_timeout(self.client.timeout)
        text = "\n".join(logs.output)
        for marker in ("local_draft_budget", "source=env", "budget_raised_from_env"):
            self.assertIn(marker, text)

    def assert_minimum_timeout(self, timeout):
        def tokens(seconds):
            return coding.time_budget(seconds, draft.DRAFT_MAX_TOKENS, (7.0, 2.95)).output_tokens
        self.assertGreaterEqual(tokens(timeout), 768)
        self.assertLess(tokens(math.nextafter(timeout, 0.0)), 768)

    def test_supplied_client_retries_after_failed_thread_start(self):
        _write_rates(self.rates, fake=(7.0, 2.95))
        self.client.timeout = 300
        started = []

        def fake_thread(**kwargs):
            started.append(kwargs)
            thread = MagicMock()
            thread.start.side_effect = RuntimeError("failed")
            return thread

        with patch.dict(os.environ, {draft.ENV_DRAFT_SECONDS: "300"}), \
                patch.object(draft.threading, "Thread", side_effect=fake_thread):
            self.assertFalse(draft.draft_next(self.candidate, "abc123", self.db,
                                              repo_root=str(self.root), client=self.client))
        draft.wait_idle(1)
        # #1262: the caller's client keeps its timeout; the draft runs on a
        # shallow copy that carries the raised one.
        self.assertEqual(self.client.timeout, 300)
        draft_client = started[0]["kwargs"]["client"]
        self.assertIsNot(draft_client, self.client)
        self.assert_minimum_timeout(draft_client.timeout)
        seen = []

        def factory(c):
            seen.append(c)
            return SimpleNamespace(run=lambda **_kw: SimpleNamespace(
                success=False, timed_out=False, error="stub failure"))

        with patch.dict(os.environ, {draft.ENV_DRAFT_SECONDS: "300"}):
            self.client.timeout = 135
            self.assertTrue(draft.draft_next(self.candidate, "abc123", self.db,
                                             repo_root=str(self.root), client=self.client,
                                             worker_factory=factory))
            draft.wait_idle(10)
            self.assertEqual(self.client.timeout, 135)
            self.assertIsNot(seen[0], self.client)
            self.assert_minimum_timeout(seen[0].timeout)
            self.assertFalse(draft.draft_next(self.candidate, "abc123", self.db,
                                              repo_root=str(self.root), client=self.client,
                                              worker_factory=factory))
        row, = draft.list_drafts(db_path=self.db)
        self.assertIn("budget source=env", row["reason"])

    def test_rates_budget_reads_the_client_model_key(self):
        _write_rates(self.rates, fake=(7.0, 2.95), default=(2000.0, 500.0))
        self.assertEqual(draft.draft_seconds_budget(model="fake"),
                         (draft.DEFAULT_DRAFT_SECONDS, "rates"))
        self.assertTrue(self.start())
        draft.wait_idle(10)
        self.assertAlmostEqual(self.client.timeout,
                               draft.DEFAULT_DRAFT_SECONDS * draft.DRAFT_TIMEOUT_SHARE)

    def test_rate_too_slow_for_even_the_cap_still_refuses(self):
        _write_rates(self.rates, fake=(7.0, 1.0))
        client = SimpleNamespace(model="fake", timeout=0.0,
                                 context_size=AsyncMock(return_value=4096),
                                 count_tokens=AsyncMock(return_value=200),
                                 complete=AsyncMock(return_value="invalid edit"))
        with patch.dict(os.environ, {draft.ENV_DRAFT_SECONDS: "300"}), \
                patch("modules.llama_cpp_client.LlamaCppClient", return_value=client), \
                patch.object(coding, "generate_failing_tests", return_value=([], "")), \
                patch.object(coding.LocalCodingWorker, "_localize",
                             side_effect=lambda task, *_: (task, 0)), \
                patch.object(coding.LocalCodingWorker, "_fact_check",
                             side_effect=lambda task, *_: (task, 0)), \
                patch.object(coding, "_maybe_reprobe", return_value={}):
            self.assertTrue(draft.draft_next(self.candidate, "abc123", self.db,
                                              repo_root=str(self.root)))
            draft.wait_idle(10)
        row, = draft.list_drafts(db_path=self.db)
        self.assertAlmostEqual(client.timeout,
                               draft.DEFAULT_DRAFT_SECONDS * draft.DRAFT_TIMEOUT_SHARE)
        allowance = coding.time_budget(client.timeout, draft.DRAFT_MAX_TOKENS, (7.0, 1.0))
        self.assertLess(allowance.output_tokens, 768)
        client.complete.assert_not_called()
        self.assertEqual(row["outcome"], "not_called")
        self.assertEqual(coding.local_not_called_reason(row["reason"]), "local_too_slow")
        self.assertTrue(row["reason"].startswith("local_too_slow:"))
        self.assertIn("budget source=env", row["reason"])


if __name__ == "__main__":
    unittest.main()
