"""#1157: GET /local-drafts shows why a local draft was refused.

Since #1138 the ``local_drafts.reason`` column stores the admission refusal
(``local_too_slow`` / ``context_too_small``), but the API threw it away, so
the refusal numbers were invisible through MCP. These tests pin the read
path: the redacted reason, the admission numbers parsed out of the refusal
text, the per-reason summary, and the MCP tool exposure.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("AGENT_API_KEY", "test-key")

from fastapi import FastAPI
from fastapi.testclient import TestClient

import api
import nexus_mcp
from api_routers.experiments import list_local_drafts
from modules.run_store import init_db

HEADERS = {"x-api-key": "test-key"}

# The real refusal text modules/local_coding_worker raises when the measured
# rates make a useful patch unaffordable (#1138): affordable 360 output
# tokens against a useful-patch need of 768 at a measured 3.00 tok/s.
TOO_SLOW_REASON = (
    "local_too_slow: the time budget allows only 360 output tokens "
    "(generation 3.00 tok/s, prompt 512.00 tok/s, 135s of the 300s timeout, at most "
    "45% of it for generation); a useful patch needs 768; "
    "the local model was not called"
)
CONTEXT_REASON = (
    "context_too_small: system and prompt need 9000 tokens, but n_ctx 8192 "
    "(llama.env) leaves 4096 for the prompt after 3072 output and 1024 margin "
    "tokens; the local model was not called"
)


class LocalDraftReasonApiTests(unittest.TestCase):
    """A temporary DB with three drafts: two refusals and one plain draft."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="nexus-draft-reason-")
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        init_db(self.db_path)
        rows = [
            (1157, "not_called", TOO_SLOW_REASON, "2026-12-21T15:31:42+00:00"),
            (1158, "not_called", CONTEXT_REASON, "2026-12-21T14:44:24+00:00"),
            (1159, "applied_tests_pass", None, "2026-12-21T13:00:00+00:00"),
        ]
        with sqlite3.connect(self.db_path) as conn:
            for issue, outcome, reason, created_at in rows:
                conn.execute(
                    "INSERT INTO local_drafts (issue, main_sha, outcome, changed_files_json, "
                    "seconds, test_ids_json, diff_path, reason, created_at, finished_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (issue, "abc123", outcome, '["pkg/calc.py"]', 0.3, "[]", None,
                     reason, created_at, created_at),
                )
        self.service = MagicMock()
        self.service.db_path = self.db_path

    def _list(self, limit: int = 10):
        return list_local_drafts(x_api_key="test-key", limit=limit, service=self.service)

    def test_budget_metadata_alone_is_no_refusal(self):
        from api_routers.experiments import _reason_kind
        self.assertEqual(_reason_kind("[budget source=env]"), "none")

    def test_list_returns_reasons_parsed_numbers_and_counts(self):
        response = self._list()
        self.assertEqual(response.count, 3)
        self.assertEqual(
            response.reasons,
            {"local_too_slow": 1, "context_too_small": 1, "none": 1},
        )
        by_issue = {draft.issue: draft for draft in response.drafts}

        slow = by_issue[1157]
        self.assertEqual(slow.reason, TOO_SLOW_REASON)
        self.assertEqual(slow.affordable_output_tokens, 360)
        self.assertEqual(slow.needed_output_tokens, 768)
        self.assertEqual(slow.generation_tok_s, 3.0)

        context = by_issue[1158]
        self.assertEqual(context.reason, CONTEXT_REASON)
        self.assertIsNone(context.affordable_output_tokens)
        self.assertIsNone(context.needed_output_tokens)
        self.assertIsNone(context.generation_tok_s)

        plain = by_issue[1159]
        self.assertIsNone(plain.reason)
        self.assertIsNone(plain.affordable_output_tokens)
        self.assertIsNone(plain.needed_output_tokens)
        self.assertIsNone(plain.generation_tok_s)

    def test_kind_only_reason_counts_but_parses_no_numbers(self):
        # Rows written since #1138 store only the kind, not the full text.
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO local_drafts (issue, main_sha, outcome, seconds, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (1160, "def456", "not_called", 0.3, "local_too_slow",
                 "2026-12-21T16:00:00+00:00"),
            )
        response = self._list()
        self.assertEqual(response.reasons["local_too_slow"], 2)
        draft = next(d for d in response.drafts if d.issue == 1160)
        self.assertEqual(draft.reason, "local_too_slow")
        self.assertIsNone(draft.affordable_output_tokens)
        self.assertIsNone(draft.needed_output_tokens)
        self.assertIsNone(draft.generation_tok_s)

    def test_reason_with_a_token_like_secret_comes_back_redacted(self):
        secret_reason = TOO_SLOW_REASON + " token=supersecretvalue123"
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO local_drafts (issue, main_sha, outcome, seconds, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (1161, "fed654", "not_called", 0.3, secret_reason,
                 "2026-12-21T17:00:00+00:00"),
            )
        response = self._list()
        draft = next(d for d in response.drafts if d.issue == 1161)
        self.assertNotIn("supersecretvalue123", draft.reason)
        self.assertIn("[REDACTED]", draft.reason)
        # The admission numbers are measurements, not secrets: they survive.
        self.assertEqual(draft.affordable_output_tokens, 360)
        self.assertEqual(draft.needed_output_tokens, 768)
        self.assertEqual(draft.generation_tok_s, 3.0)
        self.assertEqual(response.reasons["local_too_slow"], 2)

    def test_http_route_serializes_the_new_fields(self):
        api.app.dependency_overrides[api.get_experiment_service] = lambda: self.service
        self.addCleanup(api.app.dependency_overrides.clear)
        client = TestClient(api.app)
        self.assertEqual(client.get("/local-drafts").status_code, 401)
        response = client.get("/local-drafts", headers=HEADERS)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["count"], 3)
        self.assertEqual(
            body["reasons"],
            {"local_too_slow": 1, "context_too_small": 1, "none": 1},
        )
        draft = next(d for d in body["drafts"] if d["issue"] == 1157)
        self.assertEqual(draft["reason"], TOO_SLOW_REASON)
        self.assertEqual(draft["affordable_output_tokens"], 360)
        self.assertEqual(draft["needed_output_tokens"], 768)
        self.assertEqual(draft["generation_tok_s"], 3.0)

    def test_mcp_tool_exposes_the_new_fields(self):
        class FakeMcp:
            def __init__(self):
                self.tools = {}
                self.session_manager = object()

            def tool(self, **_kwargs):
                def decorate(function):
                    self.tools[function.__name__] = function
                    return function
                return decorate

            def streamable_http_app(self, **_kwargs):
                return FastAPI()

        fake = FakeMcp()
        with (
            patch.object(nexus_mcp, "MCPServer", return_value=fake),
            patch.object(api, "_resolve_experiment_service", return_value=self.service),
        ):
            nexus_mcp._build_mount_app()
            listed = fake.tools["local_drafts_list"](limit=5)
        self.assertEqual(listed["count"], 3)
        self.assertEqual(
            listed["reasons"],
            {"local_too_slow": 1, "context_too_small": 1, "none": 1},
        )
        by_issue = {draft["issue"]: draft for draft in listed["drafts"]}
        self.assertEqual(by_issue[1157]["reason"], TOO_SLOW_REASON)
        self.assertEqual(by_issue[1157]["affordable_output_tokens"], 360)
        self.assertEqual(by_issue[1157]["needed_output_tokens"], 768)
        self.assertEqual(by_issue[1157]["generation_tok_s"], 3.0)
        self.assertEqual(by_issue[1158]["reason"], CONTEXT_REASON)
        self.assertIsNone(by_issue[1159]["reason"])
        self.assertIsNone(by_issue[1159]["affordable_output_tokens"])


if __name__ == "__main__":
    unittest.main()
