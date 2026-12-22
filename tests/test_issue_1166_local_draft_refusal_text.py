"""#1166: ``local_drafts.reason`` stores the full refusal text, not just the kind.

Since #1138 ``_classify_outcome`` stored only ``local_not_called_reason(error)``,
the bare kind string, so the admission numbers in the refusal text that
``modules.local_coding_worker`` raises were thrown away and #1157 showed null
for every number. These tests pin the write path: the stored reason keeps the
kind prefix, carries the numbers, is collapsed to one line and capped at 500
characters, and the GET /local-drafts reasons summary still buckets it.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

os.environ.setdefault("AGENT_API_KEY", "test-key")

import api  # noqa: F401  (imported first: api_routers.experiments imports api)
from api_routers.experiments import list_local_drafts
from modules import local_draft as draft
from modules.measurement_health import parse_refusal_numbers
from modules.run_store import init_db

# The real refusal text modules/local_coding_worker raises when the measured
# rates make a useful patch unaffordable (#1138/#667): affordable 360 output
# tokens against a useful-patch need of 768 at a measured 3.00 tok/s.
TOO_SLOW_ERROR = (
    "local_too_slow: the time budget allows only 360 output tokens "
    "(generation 3.00 tok/s, prompt 512.00 tok/s, 135s of the 300s timeout, at most "
    "45% of it for generation); a useful patch needs 768; "
    "the local model was not called"
)
CONTEXT_ERROR = (
    "context_too_small: system and prompt need 9000 tokens, but n_ctx 8192 "
    "(llama.env) leaves 4096 for the prompt after 3072 output and 1024 margin "
    "tokens; the local model was not called"
)


def _classify(error: str) -> tuple[str, tuple[str, ...], str | None]:
    """Run a failed worker result with *error* through ``_classify_outcome``."""
    result = SimpleNamespace(success=False, timed_out=False, error=error)
    worker = SimpleNamespace(generated_tests=(), generated_test_file=None,
                             last_sample_stats=())
    return draft._classify_outcome(result, worker, [])


class RefusalTextTests(unittest.TestCase):
    def test_local_too_slow_refusal_text_is_stored_with_its_numbers(self):
        outcome, _tests, reason = _classify(TOO_SLOW_ERROR)
        self.assertEqual(outcome, "not_called")
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("local_too_slow:"))
        # The admission numbers survive in the stored reason.
        self.assertIn("allows only 360 output tokens", reason)
        self.assertIn("a useful patch needs 768", reason)
        self.assertIn("generation 3.00 tok/s", reason)

    def test_parse_refusal_numbers_reads_the_stored_reason(self):
        _outcome, _tests, reason = _classify(TOO_SLOW_ERROR)
        numbers = parse_refusal_numbers(reason)
        self.assertEqual(numbers["affordable_output_tokens"], 360)
        self.assertEqual(numbers["needed_output_tokens"], 768)
        self.assertEqual(numbers["generation_tok_s"], 3.0)

    def test_reasons_summary_still_buckets_the_full_text(self):
        _outcome, _tests, reason = _classify(TOO_SLOW_ERROR)
        with tempfile.TemporaryDirectory(prefix="nexus-draft-1166-") as tmp:
            db_path = str(Path(tmp) / "agent.db")
            init_db(db_path)
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    "INSERT INTO local_drafts (issue, main_sha, outcome, seconds, reason, "
                    "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (1166, "abc123", "not_called", 0.3, reason,
                     "2026-12-21T16:00:00+00:00"),
                )
            service = MagicMock()
            service.db_path = db_path
            response = list_local_drafts(x_api_key="test-key", limit=10, service=service)
        self.assertEqual(response.reasons, {"local_too_slow": 1})
        stored = response.drafts[0]
        self.assertEqual(stored.affordable_output_tokens, 360)
        self.assertEqual(stored.needed_output_tokens, 768)
        self.assertEqual(stored.generation_tok_s, 3.0)

    def test_context_too_small_is_stored_the_same_way(self):
        outcome, _tests, reason = _classify(CONTEXT_ERROR)
        self.assertEqual(outcome, "not_called")
        self.assertEqual(reason, CONTEXT_ERROR)
        self.assertTrue(reason.startswith("context_too_small:"))

    def test_newlines_are_collapsed_and_long_errors_are_capped(self):
        multiline = TOO_SLOW_ERROR.replace("; a useful patch", ";\na useful patch")
        _outcome, _tests, reason = _classify(multiline)
        self.assertNotIn("\n", reason)
        self.assertIn("a useful patch needs 768", reason)

        long_error = "local_too_slow: " + "x" * 2000
        outcome, _tests, reason = _classify(long_error)
        self.assertEqual(outcome, "not_called")
        self.assertEqual(len(reason), 500)
        self.assertTrue(reason.startswith("local_too_slow:"))

    def test_kind_only_error_still_stores_the_kind(self):
        # A refusal without any text after the kind keeps the old shape.
        outcome, _tests, reason = _classify("local_too_slow")
        self.assertEqual((outcome, reason), ("not_called", "local_too_slow"))


if __name__ == "__main__":
    unittest.main()
