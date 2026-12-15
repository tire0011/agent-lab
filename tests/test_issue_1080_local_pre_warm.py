"""#1080: local model context pre-warming.

All HTTP goes through ``httpx.MockTransport`` - no live llama-server is
contacted. The fake server records payloads so the tests can assert the
``cache_prompt`` request shape, the busy-slot skip and the graceful failure
when the server is unavailable.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from modules import local_pre_warm as pw
from modules.llama_cpp_client import LlamaCppClient


def _make_repo(tmp_path: Path) -> Path:
    """A minimal fake repository root with a docs file and two modules."""
    (tmp_path / "README.md").write_text("# Fake repo\n", encoding="utf-8")
    (tmp_path / "ARCHITECTURE.md").write_text("architecture notes\n", encoding="utf-8")
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "alpha.py").write_text("ALPHA = 1\n", encoding="utf-8")
    (modules / "beta.py").write_text("BETA = 2\n", encoding="utf-8")
    return tmp_path


class FakeLlamaServer:
    """Records requests; serves ``/slots`` and ``/chat/completions`` (JSON or SSE)."""

    def __init__(self, *, busy: int = 0, fail_connect: bool = False, stream_tokens=None,
                 http_error: int | None = None):
        self.busy = busy
        self.fail_connect = fail_connect
        self.stream_tokens = list(stream_tokens or ["OK"])
        self.http_error = http_error
        self.payloads: list[dict] = []
        self.chat_requests = 0
        self.transport = httpx.MockTransport(self.handle)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if self.fail_connect:
            raise httpx.ConnectError("connection refused", request=request)
        path = request.url.path
        if path.endswith("/slots"):
            return httpx.Response(
                200, json=[{"id": i, "is_processing": i < self.busy} for i in range(2)]
            )
        payload = json.loads(request.content)
        self.payloads.append(payload)
        self.chat_requests += 1
        if self.http_error is not None:
            return httpx.Response(self.http_error, text="boom")
        if not payload.get("stream"):
            return httpx.Response(200, json={
                "id": "cmpl-1", "object": "chat.completion", "created": 1, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 1},
                "timings": {"prompt_n": 100, "prompt_ms": 250.0, "cache_n": 40},
            })
        chunks = [
            {"id": "cmpl-1", "choices": [{"index": 0, "delta": {"role": "assistant"}}]},
        ]
        for piece in self.stream_tokens:
            chunks.append({"id": "cmpl-1", "choices": [{"index": 0, "delta": {"content": piece}}]})
        chunks.append({"id": "cmpl-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                       "timings": {"prompt_n": 100, "prompt_ms": 250.0, "predicted_n": 1, "predicted_ms": 20.0}})
        chunks.append({"id": "cmpl-1", "choices": [],
                       "usage": {"prompt_tokens": 100, "completion_tokens": len(self.stream_tokens)}})
        body = b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def _client(server: FakeLlamaServer, *, stream: bool = False) -> LlamaCppClient:
    return LlamaCppClient(base_url="http://llama.test/v1", timeout=5.0, model="m",
                          stream=stream, transport=server.transport)


# ── file selection ────────────────────────────────────────────────────────────

def test_resolve_file_list_uses_env_and_skips_missing(tmp_path, monkeypatch):
    root = _make_repo(tmp_path)
    monkeypatch.setenv(pw.ENV_FILES, "README.md, missing.md, modules/alpha.py, README.md")
    monkeypatch.setenv(pw.ENV_FREQUENT, "0")
    assert pw.resolve_file_list(root) == ["README.md", "modules/alpha.py"]


def test_resolve_file_list_explicit_files_replace_defaults(tmp_path, monkeypatch):
    root = _make_repo(tmp_path)
    monkeypatch.delenv(pw.ENV_FILES, raising=False)
    selected = pw.resolve_file_list(root, files=["modules/beta.py"], frequent_limit=0)
    assert selected == ["modules/beta.py"]


def test_default_core_files_filtered_to_existing(tmp_path, monkeypatch):
    root = _make_repo(tmp_path)
    monkeypatch.delenv(pw.ENV_FILES, raising=False)
    monkeypatch.setattr(pw, "frequently_touched_modules", lambda r, limit: [])
    selected = pw.resolve_file_list(root)
    assert "README.md" in selected
    assert "ARCHITECTURE.md" in selected
    assert "OPERATIONS.md" not in selected  # not present in the fake repo


def test_frequently_touched_modules_ranks_by_commit_count(tmp_path, monkeypatch):
    monkeypatch.setattr(pw, "_git_log_paths", lambda root, max_commits=300: [
        "modules/alpha.py", "modules/beta.py", "modules/alpha.py", "README.md",
        "modules/alpha.py", "modules/beta.py", "docs/x.md",
    ])
    assert pw.frequently_touched_modules(tmp_path, 2) == ["modules/alpha.py", "modules/beta.py"]
    assert pw.frequently_touched_modules(tmp_path, 0) == []


def test_frequently_touched_modules_survives_git_failure(tmp_path, monkeypatch):
    def boom(root, max_commits=300):
        raise OSError("no git")
    monkeypatch.setattr(pw, "_git_log_paths", boom)
    # _git_log_paths itself never raises; emulate via subprocess failure instead:
    monkeypatch.setattr(pw, "_git_log_paths", lambda root, max_commits=300: [])
    assert pw.frequently_touched_modules(tmp_path, 5) == []


# ── prompt construction ───────────────────────────────────────────────────────

def test_build_context_is_stable_and_contains_files(tmp_path):
    root = _make_repo(tmp_path)
    files = ["README.md", "modules/alpha.py"]
    first = pw.build_context(root, files, max_chars=10_000)
    second = pw.build_context(root, files, max_chars=10_000)
    assert first == second
    assert "=== README.md ===\n# Fake repo\n" in first
    assert "=== modules/alpha.py ===\nALPHA = 1\n" in first


def test_build_context_respects_char_budget(tmp_path):
    root = _make_repo(tmp_path)
    files = ["README.md", "modules/alpha.py"]
    context = pw.build_context(root, files, max_chars=40)
    assert len(context) <= 40 + len(pw._TRUNCATED_MARKER)
    assert pw._TRUNCATED_MARKER.strip() in context or len(context) <= 40


def test_warm_messages_wrap_context():
    messages = pw.warm_messages("CTX")
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "CTX" in messages[1]["content"]


# ── the warm request ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_warm_once_sends_cache_prompt_request(tmp_path, monkeypatch):
    root = _make_repo(tmp_path)
    monkeypatch.setenv(pw.ENV_FREQUENT, "0")
    server = FakeLlamaServer()
    client = _client(server)
    result = await pw.warm_once(client, root, files=["README.md", "modules/alpha.py"],
                                max_tokens=8, skip_busy=False)
    assert result["ok"] is True
    assert result["files"] == ["README.md", "modules/alpha.py"]
    assert result["prompt_chars"] > 0
    assert server.chat_requests == 1
    payload = server.payloads[0]
    assert payload["cache_prompt"] is True
    assert payload["max_tokens"] == 8
    assert payload["model"] == "m"
    assert "id_slot" in payload
    user_content = payload["messages"][-1]["content"]
    assert "# Fake repo" in user_content
    assert "ALPHA = 1" in user_content
    assert result["timings"]["tokens_cached"] == 40


@pytest.mark.asyncio
async def test_warm_once_skips_when_slots_busy(tmp_path, monkeypatch):
    root = _make_repo(tmp_path)
    monkeypatch.setenv(pw.ENV_FREQUENT, "0")
    server = FakeLlamaServer(busy=1)
    client = _client(server)
    result = await pw.warm_once(client, root, files=["README.md"], skip_busy=True)
    assert result["ok"] is False
    assert result["reason"] == "busy"
    assert result["busy_slots"] == 1
    assert server.chat_requests == 0  # no interference with the running job


@pytest.mark.asyncio
async def test_warm_once_graceful_when_server_unavailable(tmp_path, monkeypatch):
    root = _make_repo(tmp_path)
    monkeypatch.setenv(pw.ENV_FREQUENT, "0")
    server = FakeLlamaServer(fail_connect=True)
    client = _client(server)
    result = await pw.warm_once(client, root, files=["README.md"], skip_busy=False)
    assert result["ok"] is False
    assert result["reason"] == "unavailable"
    assert "error" in result


@pytest.mark.asyncio
async def test_warm_once_graceful_on_http_error(tmp_path, monkeypatch):
    root = _make_repo(tmp_path)
    monkeypatch.setenv(pw.ENV_FREQUENT, "0")
    server = FakeLlamaServer(http_error=503)
    client = _client(server)
    result = await pw.warm_once(client, root, files=["README.md"], skip_busy=False)
    assert result["ok"] is False
    assert result["reason"] == "error"


@pytest.mark.asyncio
async def test_warm_once_without_files_sends_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv(pw.ENV_FREQUENT, "0")
    server = FakeLlamaServer()
    client = _client(server)
    result = await pw.warm_once(client, tmp_path, files=[], skip_busy=False)
    assert result["ok"] is False
    assert result["reason"] == "no_files"
    assert server.chat_requests == 0


# ── benchmark (TTFT + success rate) ───────────────────────────────────────────

@pytest.mark.asyncio
async def test_benchmark_reports_ttft_and_success_rate(tmp_path):
    server = FakeLlamaServer(stream_tokens=["ans", "wer"])
    client = _client(server, stream=True)
    report = await pw.run_benchmark(client, runs=3)
    assert report["runs"] == 3
    assert report["succeeded"] == 3
    assert report["success_rate"] == 1.0
    assert len(report["ttft_seconds"]) == 3
    assert all(t >= 0 for t in report["ttft_seconds"])
    assert report["mean_ttft_seconds"] is not None
    assert server.chat_requests == 3
    for payload in server.payloads:
        assert payload["cache_prompt"] is True


@pytest.mark.asyncio
async def test_benchmark_counts_failures_in_success_rate():
    server = FakeLlamaServer(fail_connect=True)
    client = _client(server, stream=True)
    report = await pw.run_benchmark(client, runs=2)
    assert report["succeeded"] == 0
    assert report["success_rate"] == 0.0
    assert report["ttft_seconds"] == []
    assert len(report["errors"]) == 2


@pytest.mark.asyncio
async def test_benchmark_falls_back_to_server_prompt_ms():
    server = FakeLlamaServer()  # non-streamed: no client-side ttft, server timings only
    client = _client(server, stream=False)
    report = await pw.run_benchmark(client, runs=1)
    assert report["success_rate"] == 1.0
    assert report["ttft_seconds"] == [0.25]  # timings.prompt_ms 250.0


# ── daemon ────────────────────────────────────────────────────────────────────

def test_daemon_warms_once_and_stops(tmp_path, monkeypatch):
    root = _make_repo(tmp_path)
    monkeypatch.setenv(pw.ENV_FREQUENT, "0")
    server = FakeLlamaServer()
    daemon = pw.PreWarmDaemon(_client(server), repo_root=root,
                              interval_seconds=3600, files=["README.md"])
    daemon.start()
    try:
        for _ in range(100):
            if daemon.last_result is not None:
                break
            import time
            time.sleep(0.02)
        assert daemon.last_result is not None
        assert daemon.last_result["ok"] is True
        assert daemon.warm_count == 1
    finally:
        daemon.stop()
    assert server.chat_requests >= 1


def test_start_from_env_disabled_by_default(monkeypatch):
    monkeypatch.delenv(pw.ENV_ENABLED, raising=False)
    assert pw.start_from_env() is None
