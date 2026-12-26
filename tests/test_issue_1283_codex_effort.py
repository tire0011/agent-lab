"""Tests for issue #1283: per-role Codex reasoning effort via ``--effort``.

Covers the read-only delegation path (``modules.nexus_delegation``): the
``codex_readonly`` analysis/triage delegate runs with ``effort="low"`` while
other providers keep their previous call shape. Worker-level command
construction is covered in ``tests/test_codex_worker.py`` and the
``CodexTaskService.run_task`` forwarding in ``tests/test_codex_task_service.py``.
"""

import asyncio
import unittest
from types import SimpleNamespace

from modules.coding_provider import PROVIDER_CODEX
from modules.nexus_delegation import NexusDelegationService


class _FakeTaskService:
    """Stands in for CodexTaskService; records the run_task kwargs."""

    def __init__(self) -> None:
        self.run_kwargs: list[dict] = []

    def create_task(self, prompt, working_dir, sandbox, timeout_seconds, provider):
        return SimpleNamespace(id="task-1")

    def run_task(self, task_id, **kwargs):
        self.run_kwargs.append(kwargs)
        return SimpleNamespace(
            id=task_id, status="succeeded", final_message="findings",
            error=None, runtime_ms=1, usage=None, provider=PROVIDER_CODEX,
        )


class DelegationEffortTests(unittest.TestCase):
    def _delegate(self, provider: str):
        fake = _FakeTaskService()
        service = NexusDelegationService(
            llm_job_service=SimpleNamespace(llama=None),
            codex_service=fake,
        )
        self.addCleanup(service.close)
        result = asyncio.run(service.delegate(provider, "inspect the timeout"))
        return fake, result

    def test_codex_readonly_delegation_runs_with_low_effort(self):
        fake, result = self._delegate("codex_readonly")
        self.assertTrue(result.success)
        self.assertEqual(fake.run_kwargs, [{"effort": "low"}])

    def test_claude_readonly_delegation_keeps_old_call_shape(self):
        fake, result = self._delegate("claude_readonly")
        self.assertTrue(result.success)
        self.assertEqual(fake.run_kwargs, [{}])


if __name__ == "__main__":
    unittest.main()
