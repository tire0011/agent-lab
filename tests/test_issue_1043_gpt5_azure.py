"""#1043: Azure calls must work with gpt-5.x before the gpt-4o retirement.

gpt-4o (2024-05-13, GlobalStandard) is retired on 2027-01-14 and auto-upgraded
to gpt-5.1 (2025-11-13). gpt-5.x rejects ``max_tokens``/``temperature`` with
HTTP 400 ("unsupported parameter ... use max_completion_tokens") and defaults
``reasoning_effort`` to ``none``. These tests pin the request payloads, the
one-shot 400 fallback, the actual-model recording, and the gpt-5.1 price row
with mocked Azure responses.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from modules.nexus_delegation import (
    NexusDelegationService,
    azure_chat_payload,
    is_gpt5_deployment,
    is_unsupported_max_tokens_error,
)
from modules.operations_executor import OperationsExecutor
from modules.run_store import DEFAULT_MODEL_PRICES, get_effective_price, init_db, resolve_run_cost

NOW = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)

MAX_TOKENS_400_BODY = {
    "error": {
        "message": "Unsupported parameter: 'max_tokens' is not supported with this model. "
                   "Use 'max_completion_tokens' instead.",
        "type": "invalid_request_error",
        "param": "max_tokens",
        "code": "unsupported_parameter",
    }
}


def _ok_body(model: str) -> dict:
    return {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": "findings"}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    }


class _FakeAsyncClient:
    """Pops queued responses and records every posted payload."""

    responses: list[httpx.Response] = []
    posts: list[dict] = []

    def __init__(self, *args, **kwargs):
        del args, kwargs

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        del exc_type, exc, tb

    async def post(self, url, headers=None, json=None):
        type(self).posts.append({"url": url, "headers": headers, "json": json})
        return type(self).responses.pop(0)


_AZURE_ENV = {
    "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com",
    "AZURE_OPENAI_API_KEY": "test-key",
    "AZURE_OPENAI_DEPLOYMENT": "gpt-4o",
}


class _AzureCase(unittest.TestCase):
    def setUp(self) -> None:
        _FakeAsyncClient.responses = []
        _FakeAsyncClient.posts = []

    def _service(self) -> NexusDelegationService:
        service = NexusDelegationService(llm_job_service=SimpleNamespace(llama=None))
        self.addCleanup(service.close)
        return service

    def _env(self, deployment: str) -> dict:
        return {**_AZURE_ENV, "AZURE_OPENAI_DEPLOYMENT": deployment}

    def _delegate(self, deployment: str, task: str = "review this"):
        with patch.dict(os.environ, self._env(deployment), clear=False), patch(
            "httpx.AsyncClient", _FakeAsyncClient
        ):
            return asyncio.run(self._service().delegate("azure_openai", task))


class Gpt5PayloadTests(_AzureCase):
    def test_is_gpt5_deployment(self) -> None:
        self.assertTrue(is_gpt5_deployment("gpt-5.1"))
        self.assertTrue(is_gpt5_deployment("gpt-5.1-2025-11-13"))
        self.assertTrue(is_gpt5_deployment("GPT-5"))
        self.assertFalse(is_gpt5_deployment("gpt-4o"))
        self.assertFalse(is_gpt5_deployment(""))

    def test_is_unsupported_max_tokens_error(self) -> None:
        detail = str(MAX_TOKENS_400_BODY)
        self.assertTrue(is_unsupported_max_tokens_error(400, detail))
        self.assertFalse(is_unsupported_max_tokens_error(401, detail))
        self.assertFalse(is_unsupported_max_tokens_error(400, "some other bad request"))

    def test_payload_shapes(self) -> None:
        messages = [{"role": "user", "content": "hi"}]
        legacy = azure_chat_payload(messages, 900, gpt5=False)
        self.assertEqual(legacy["max_tokens"], 900)
        self.assertEqual(legacy["temperature"], 0.1)
        self.assertNotIn("max_completion_tokens", legacy)
        self.assertNotIn("reasoning_effort", legacy)
        gpt5 = azure_chat_payload(messages, 900, gpt5=True)
        self.assertEqual(gpt5["max_completion_tokens"], 900)
        self.assertEqual(gpt5["reasoning_effort"], "none")
        self.assertNotIn("max_tokens", gpt5)
        self.assertNotIn("temperature", gpt5)


class AzureChatGpt5Tests(_AzureCase):
    def test_gpt5_deployment_sends_gpt5_payload_and_records_actual_model(self) -> None:
        _FakeAsyncClient.responses = [
            httpx.Response(200, json=_ok_body("gpt-5.1-2025-11-13")),
        ]
        result = self._delegate("gpt-5.1-2025-11-13")

        self.assertTrue(result.success)
        self.assertEqual(result.content, "findings")
        self.assertEqual(len(_FakeAsyncClient.posts), 1)
        payload = _FakeAsyncClient.posts[0]["json"]
        self.assertEqual(payload["max_completion_tokens"], 900)
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertNotIn("max_tokens", payload)
        self.assertNotIn("temperature", payload)
        self.assertEqual(result.metadata["deployment"], "gpt-5.1-2025-11-13")
        self.assertEqual(result.metadata["model"], "gpt-5.1-2025-11-13")
        self.assertEqual(result.metadata["usage"]["total_tokens"], 150)
        self.assertTrue(result.metadata["gpt5_request"])
        self.assertNotIn("retried_gpt5_request", result.metadata)

    def test_gpt4o_deployment_keeps_legacy_payload(self) -> None:
        _FakeAsyncClient.responses = [httpx.Response(200, json=_ok_body("gpt-4o"))]
        result = self._delegate("gpt-4o")

        self.assertTrue(result.success)
        self.assertEqual(len(_FakeAsyncClient.posts), 1)
        payload = _FakeAsyncClient.posts[0]["json"]
        self.assertEqual(payload["max_tokens"], 900)
        self.assertEqual(payload["temperature"], 0.1)
        self.assertNotIn("max_completion_tokens", payload)
        self.assertEqual(result.metadata["model"], "gpt-4o")
        self.assertFalse(result.metadata["gpt5_request"])

    def test_400_unsupported_max_tokens_retries_once_with_gpt5_shape(self) -> None:
        _FakeAsyncClient.responses = [
            httpx.Response(400, json=MAX_TOKENS_400_BODY),
            httpx.Response(200, json=_ok_body("gpt-5.1-2025-11-13")),
        ]
        # Deployment still named gpt-4o but auto-upgraded server-side (#1043).
        result = self._delegate("gpt-4o")

        self.assertTrue(result.success)
        self.assertEqual(result.content, "findings")
        self.assertEqual(len(_FakeAsyncClient.posts), 2)
        first, second = (_FakeAsyncClient.posts[i]["json"] for i in (0, 1))
        self.assertIn("max_tokens", first)
        self.assertNotIn("max_completion_tokens", first)
        self.assertEqual(second["max_completion_tokens"], 900)
        self.assertEqual(second["reasoning_effort"], "none")
        self.assertNotIn("max_tokens", second)
        self.assertNotIn("temperature", second)
        self.assertTrue(result.metadata["retried_gpt5_request"])
        self.assertTrue(result.metadata["gpt5_request"])
        self.assertEqual(result.metadata["model"], "gpt-5.1-2025-11-13")

    def test_400_not_about_max_tokens_does_not_retry(self) -> None:
        _FakeAsyncClient.responses = [
            httpx.Response(400, json={"error": {"message": "content filter blocked the prompt"}}),
        ]
        result = self._delegate("gpt-4o")

        self.assertFalse(result.success)
        self.assertEqual(result.metadata["error"], "HTTP 400")
        self.assertEqual(len(_FakeAsyncClient.posts), 1)
        self.assertNotIn("retried_gpt5_request", result.metadata)

    def test_400_persisting_after_retry_reports_failure(self) -> None:
        _FakeAsyncClient.responses = [
            httpx.Response(400, json=MAX_TOKENS_400_BODY),
            httpx.Response(400, json=MAX_TOKENS_400_BODY),
        ]
        result = self._delegate("gpt-4o")

        self.assertFalse(result.success)
        self.assertEqual(result.metadata["http_status"], 400)
        self.assertEqual(len(_FakeAsyncClient.posts), 2)
        self.assertTrue(result.metadata["retried_gpt5_request"])
        self.assertNotIn("test-key", str(result.metadata))


class OperationsExecutorAzureProbeTests(_AzureCase):
    def _probe(self, deployment: str) -> dict:
        with patch.dict(os.environ, self._env(deployment), clear=False), patch(
            "httpx.AsyncClient", _FakeAsyncClient
        ):
            executor = OperationsExecutor()
            return asyncio.run(executor._test_azure_gpt4o("ping"))

    def test_gpt5_deployment_probe_uses_max_completion_tokens(self) -> None:
        _FakeAsyncClient.responses = [
            httpx.Response(200, json=_ok_body("gpt-5.1-2025-11-13")),
        ]
        result = self._probe("gpt-5.1")

        self.assertTrue(result["success"])
        self.assertEqual(result["model"], "gpt-5.1-2025-11-13")
        self.assertEqual(len(_FakeAsyncClient.posts), 1)
        payload = _FakeAsyncClient.posts[0]["json"]
        self.assertEqual(payload["max_completion_tokens"], 50)
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertNotIn("max_tokens", payload)
        self.assertNotIn("temperature", payload)

    def test_legacy_probe_retries_once_on_max_tokens_400(self) -> None:
        _FakeAsyncClient.responses = [
            httpx.Response(400, json=MAX_TOKENS_400_BODY),
            httpx.Response(200, json=_ok_body("gpt-5.1-2025-11-13")),
        ]
        result = self._probe("gpt-4o")

        self.assertTrue(result["success"])
        self.assertEqual(result["model"], "gpt-5.1-2025-11-13")
        self.assertEqual(len(_FakeAsyncClient.posts), 2)
        self.assertIn("max_tokens", _FakeAsyncClient.posts[0]["json"])
        self.assertEqual(
            _FakeAsyncClient.posts[1]["json"]["max_completion_tokens"], 50
        )

    def test_legacy_probe_keeps_legacy_payload(self) -> None:
        _FakeAsyncClient.responses = [httpx.Response(200, json=_ok_body("gpt-4o"))]
        result = self._probe("gpt-4o")

        self.assertTrue(result["success"])
        self.assertEqual(result["model"], "gpt-4o")
        payload = _FakeAsyncClient.posts[0]["json"]
        self.assertEqual(payload["max_tokens"], 50)
        self.assertNotIn("max_completion_tokens", payload)


class Gpt51PriceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.conn: sqlite3.Connection = init_db(str(Path(self.tmp.name) / "agent.db"))
        self.addCleanup(self.conn.close)

    def _ts(self, days_ago: float) -> str:
        return (NOW - timedelta(days=days_ago)).isoformat()

    def test_azure_gpt51_row_is_builtin(self) -> None:
        row = next(
            (r for r in DEFAULT_MODEL_PRICES
             if r[0] == "azure_openai" and r[1] == "gpt-5.1"),
            None,
        )
        self.assertIsNotNone(row)
        _, _, input_price, output_price, currency, valid_from, source = row
        self.assertEqual((input_price, output_price, currency), (1.25, 10.00, "USD"))
        self.assertEqual(valid_from, "2025-11-13T00:00:00Z")
        self.assertIn("builtin", source)

    def test_azure_gpt51_price_seeded_and_resolved(self) -> None:
        row = self.conn.execute(
            "SELECT input_price_per_million_tokens, output_price_per_million_tokens, currency "
            "FROM model_prices WHERE provider='azure_openai' AND model='gpt-5.1'"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual((row[0], row[1], row[2]), (1.25, 10.00, "USD"))
        price = get_effective_price(self.conn, "azure_openai", "gpt-5.1", self._ts(0))
        self.assertIsNotNone(price)
        self.assertEqual(price["input_price_per_million_tokens"], 1.25)
        self.assertEqual(price["output_price_per_million_tokens"], 10.00)

    def test_dated_azure_model_version_resolves_via_alias(self) -> None:
        price = get_effective_price(
            self.conn, "azure_openai", "gpt-5.1-2025-11-13", self._ts(0)
        )
        self.assertIsNotNone(price)
        self.assertEqual(price["model"], "gpt-5.1")
        legacy = get_effective_price(
            self.conn, "azure_openai", "gpt-4o-2024-05-13", self._ts(0)
        )
        self.assertIsNotNone(legacy)
        self.assertEqual(legacy["model"], "gpt-4o")

    def test_run_cost_resolves_for_gpt51_usage(self) -> None:
        usage = {"input_tokens": 1_000_000, "output_tokens": 100_000}
        resolved = resolve_run_cost(
            self.conn,
            provider="azure_openai",
            model="gpt-5.1-2025-11-13",
            timestamp=self._ts(0),
            usage=usage,
        )
        self.assertEqual(resolved["cost_status"], "estimated")
        # 1M input * $1.25 + 0.1M output * $10.00
        self.assertAlmostEqual(resolved["estimated_cost"], 1.25 + 1.00)
        self.assertEqual(resolved["cost_currency"], "USD")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
