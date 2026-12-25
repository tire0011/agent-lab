"""#1237: local drafts never called the model - the budget read the wrong rates
key and a too-small budget was refused instead of raised. Production bug:
``draft_seconds_budget()`` read the ``default`` rates key (500 tok/s from an old
probe) while the worker admits with the client model's own key (~3 tok/s), so
every draft got a 135 s call timeout and a ``local_too_slow`` refusal. These
tests pin the fix without a llama: a provenance-carrying budget on the client
model's key, a too-small env budget raised to afford 768 tokens (capped at
``DEFAULT_DRAFT_SECONDS * 0.45``), and a rate too slow for even the cap still
refusing with ``local_too_slow``.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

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
        # Hermetic env: empty overrides count as unset, rates file in tmp.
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

    def start(self) -> bool:
        worker = SimpleNamespace(run=lambda **_kw: SimpleNamespace(
            success=False, timed_out=False, error="stub failure"))
        return draft.draft_next(self.candidate, "abc123", self.db, repo_root=str(self.root),
                                worker_factory=lambda _client: worker)

    def test_env_budget_too_small_is_raised_to_afford_a_useful_patch(self):
        _write_rates(self.rates, fake=(7.0, 2.95))
        with patch.dict(os.environ, {draft.ENV_DRAFT_SECONDS: "300"}):
            self.assertEqual(draft.draft_seconds_budget(model="fake"), (300.0, "env"))
            with self.assertLogs("modules.local_draft", level="INFO") as logs:
                self.assertTrue(self.start())
        draft.wait_idle(10)
        # The per-call timeout now affords the 768 tokens a useful patch needs
        # at 2.95 tok/s, capped at 1800 s * 0.45.
        allowance = coding.time_budget(self.client.timeout, draft.DRAFT_MAX_TOKENS, (7.0, 2.95))
        self.assertGreaterEqual(allowance.output_tokens, 768)
        self.assertGreater(self.client.timeout, 300 * draft.DRAFT_TIMEOUT_SHARE)
        self.assertLessEqual(self.client.timeout,
                             draft.DEFAULT_DRAFT_SECONDS * draft.DRAFT_TIMEOUT_SHARE)
        text = "\n".join(logs.output)
        for marker in ("local_draft_budget", "source=env", "budget_raised_from_env"):
            self.assertIn(marker, text)

    def test_rates_budget_reads_the_client_model_key(self):
        # The bogus ``default`` key (500 tok/s) must not feed the client model's
        # budget (#1237 root cause).
        _write_rates(self.rates, fake=(7.0, 2.95), default=(2000.0, 500.0))
        # 6*4096 tokens at 2.95 tok/s = 8331 s, clamped to the 1800 s default.
        self.assertEqual(draft.draft_seconds_budget(model="fake"),
                         (draft.DEFAULT_DRAFT_SECONDS, "rates"))
        self.assertTrue(self.start())
        draft.wait_idle(10)
        # 1800 s * 0.45 already affords 768 tokens at 2.95 tok/s: no raise.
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
            # Wait inside the patch block: the draft runs on a background thread.
            self.assertTrue(draft.draft_next(self.candidate, "abc123", self.db,
                                              repo_root=str(self.root)))
            draft.wait_idle(10)
        row, = draft.list_drafts(db_path=self.db)
        # Raised to the cap, but 1.0 tok/s cannot afford 768 tokens even there,
        # so the worker's own admission still refuses.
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
