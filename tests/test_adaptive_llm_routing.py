"""Focused tests for Nexus adaptive LLM routing and fallback."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from modules.task_orchestrator import NexusTaskOrchestrator


class _Result:
    def __init__(self, provider: str, success: bool, error: str = "") -> None:
        self.provider = provider
        self.success = success
        self.error = error

    def to_dict(self) -> dict:
        return {
            "provider": self.provider,
            "success": self.success,
            "content": "ok" if self.success else "",
            "metadata": {} if self.success else {"error": self.error},
        }


class _Delegation:
    def __init__(self, outcomes: dict[str, bool]) -> None:
        self.outcomes = outcomes
        self.calls: list[str] = []

    def catalog(self) -> list[dict]:
        return [{"provider": provider} for provider in self.outcomes]

    async def delegate(self, provider: str, task: str, *, context: str = "") -> _Result:
        self.calls.append(provider)
        success = self.outcomes[provider]
        return _Result(provider, success, "quota_or_provider_error")


def _orchestrator(outcomes: dict[str, bool]) -> NexusTaskOrchestrator:
    orchestrator = object.__new__(NexusTaskOrchestrator)
    orchestrator.delegation = _Delegation(outcomes)
    return orchestrator


@pytest.mark.asyncio
async def test_azure_failure_falls_back_to_local_before_codex():
    orchestrator = _orchestrator(
        {"azure_openai": False, "local_worker": True, "codex_readonly": True}
    )

    result = await orchestrator._delegate_with_fallback(
        "azure_openai", "implement a medium change", reason="programming task"
    )

    assert orchestrator.delegation.calls == ["azure_openai", "local_worker"]
    assert result["requested_provider"] == "azure_openai"
    assert result["provider_used"] == "local_worker"
    assert result["fallback_count"] == 1


@pytest.mark.asyncio
async def test_local_failure_escalates_to_azure_then_codex(monkeypatch):
    # The local-first chain; by default local_worker now goes to Azure first (#337).
    monkeypatch.setenv("NEXUS_CONTROLLER_PROVIDER", "local")
    orchestrator = _orchestrator(
        {"local_worker": False, "azure_openai": False, "codex_readonly": True}
    )

    result = await orchestrator._delegate_with_fallback("local_worker", "harder task")

    assert orchestrator.delegation.calls == [
        "local_worker",
        "azure_openai",
        "codex_readonly",
    ]
    assert result["provider_used"] == "codex_readonly"
    assert result["fallback_count"] == 2


@pytest.mark.asyncio
async def test_all_provider_failures_are_returned_as_observation():
    orchestrator = _orchestrator(
        {"azure_openai": False, "local_worker": False, "codex_readonly": False}
    )

    result = await orchestrator._delegate_with_fallback("azure_openai", "task")

    assert result["provider_used"] is None
    assert result["result"]["success"] is False
    assert [item["provider"] for item in result["attempts"]] == [
        "azure_openai",
        "local_worker",
        "codex_readonly",
    ]


def test_prompt_keeps_local_model_as_real_development_path():
    orchestrator = object.__new__(NexusTaskOrchestrator)
    orchestrator.operations_registry = SimpleNamespace(catalog=lambda: [])
    orchestrator.delegation = SimpleNamespace(catalog=lambda: [])
    session = SimpleNamespace(source_type="task", source_id="1", title="test")

    prompt = orchestrator._prompt(session, "fix a small file", [], [])

    assert "Own the task" in prompt
    assert "Repository code changes of any size go through new_experiment" in prompt
    assert "Use command or python_run for machine work and for reading" in prompt
    assert "find_tool discovers a concrete OperationsRegistry operation (read-only, plus service_restart, machine_reboot, install_tool, request_from_owner, llama_model_download/llama_model_switch and github_mcp_call)" in prompt
    # 2026-11-30: #850 looped through code experiments for a comment-only task.
    assert "Work that is only GitHub actions" in prompt and "call_tool github_mcp_call" in prompt
    assert "Development path for every repository code change, small ones included" in prompt
    # Both execution capabilities carry the same boundary; the controller picks
    # actions from these descriptions, not only from the rules (#263).
    capabilities = {c["name"]: c["description"] for c in orchestrator._capabilities()}
    for name in ("command", "python_run"):
        assert "Never use it to change repository code." in capabilities[name]
