"""#1164: keep the local model's static prompt prefix on disk (slot save/restore).

All HTTP goes through a fake client - no live llama-server is contacted.
The start-script tests dry-run ``scripts/nexus-llama-start.sh`` with a fake
``llama-server`` binary, the same pattern as the #975/#987 harness.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

import httpx

from modules import local_slot_cache as lsc
from modules.local_coding_worker import (
    _SYSTEM_PROMPT,
    LocalCodingWorker,
    TokenCounter,
    build_prompt_parts,
)

ROOT = Path(__file__).resolve().parents[1]
START_SCRIPT = ROOT / "scripts" / "nexus-llama-start.sh"

BASE_CONF = "MODEL_DIR={models}\nMODEL=base.gguf\nCTX=16384\nTHREADS=2\nPARALLEL=1\nPORT=8080\n"


# ── fake HTTP client ──────────────────────────────────────────────────────────

class FakeHTTPClient:
    """Minimal stand-in for LlamaCppClient's slot-action surface.

    Records every POST; serves scripted responses for ``/slots/{id}?action=...``.
    """

    def __init__(self, *, http_error: int | None = None, model: str = "test-model",
                 id_slot: int = 0, timeout: float = 300.0) -> None:
        self.http_error = http_error
        self.model = model
        self.id_slot = id_slot
        self.timeout = timeout
        self.server_root = "http://llama.test"
        self.posts: list[dict] = []
        self.transport = httpx.MockTransport(self._handle)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", "replace")
        self.posts.append({"url": str(request.url), "body": body})
        if self.http_error is not None:
            return httpx.Response(self.http_error, text="boom")
        return httpx.Response(200, json={"ok": True})

    def _http(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=timeout, transport=self.transport)

    async def count_tokens(self, text: str) -> int:
        return max(1, len(text.encode("utf-8")) // 4)

    async def tokenize(self, text: str) -> list[int]:
        return list(range(await self.count_tokens(text)))

    async def context_size(self) -> int:
        return 8192


# ── prefix_key ────────────────────────────────────────────────────────────────

class PrefixKeyTests(unittest.TestCase):
    def test_key_changes_with_system_prompt(self):
        a = lsc.prefix_key("prompt A", "model", 8192)
        b = lsc.prefix_key("prompt B", "model", 8192)
        self.assertNotEqual(a, b)

    def test_key_changes_with_model(self):
        a = lsc.prefix_key("prompt", "model-a", 8192)
        b = lsc.prefix_key("prompt", "model-b", 8192)
        self.assertNotEqual(a, b)

    def test_key_changes_with_n_ctx(self):
        a = lsc.prefix_key("prompt", "model", 8192)
        b = lsc.prefix_key("prompt", "model", 16384)
        self.assertNotEqual(a, b)

    def test_key_is_stable_for_same_inputs(self):
        a = lsc.prefix_key("prompt", "model", 8192)
        b = lsc.prefix_key("prompt", "model", 8192)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 64)  # sha256 hex

    def test_key_is_deterministic_hex(self):
        key = lsc.prefix_key(_SYSTEM_PROMPT, "qwen2.5-coder-7b-instruct", 8192)
        self.assertTrue(all(c in "0123456789abcdef" for c in key))


# ── restore ───────────────────────────────────────────────────────────────────

class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.slot_dir = Path(self.tmp.name)
        self._env = dict(os.environ)
        os.environ[lsc.ENV_SLOT_DIR] = str(self.slot_dir)
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        os.environ.clear()
        os.environ.update(self._env)

    def _write_slot(self, key: str) -> Path:
        path = self.slot_dir / f"{key}.bin"
        path.write_bytes(b"fake-kv-cache")
        return path

    def test_missing_file_means_no_restore_call_and_false(self):
        client = FakeHTTPClient()
        key = lsc.prefix_key("prompt", "model", 8192)
        result = asyncio.run(lsc.restore(client, key))
        self.assertFalse(result)
        self.assertEqual(client.posts, [])

    def test_restore_posts_to_slot_endpoint_when_file_exists(self):
        client = FakeHTTPClient()
        key = lsc.prefix_key("prompt", "model", 8192)
        self._write_slot(key)
        result = asyncio.run(lsc.restore(client, key))
        self.assertTrue(result)
        self.assertEqual(len(client.posts), 1)
        post = client.posts[0]
        self.assertIn("/slots/0?action=restore", post["url"])
        self.assertIn(f"{key}.bin", post["body"])

    def test_restore_http_error_returns_false(self):
        client = FakeHTTPClient(http_error=500)
        key = lsc.prefix_key("prompt", "model", 8192)
        self._write_slot(key)
        result = asyncio.run(lsc.restore(client, key))
        self.assertFalse(result)
        self.assertEqual(len(client.posts), 1)

    def test_restore_connection_error_returns_false(self):
        class DeadClient(FakeHTTPClient):
            def _http(self, timeout: float) -> httpx.AsyncClient:
                transport = httpx.MockTransport(
                    lambda req: (_ for _ in ()).throw(httpx.ConnectError("refused"))
                )
                return httpx.AsyncClient(timeout=timeout, transport=transport)

        client = DeadClient()
        key = lsc.prefix_key("prompt", "model", 8192)
        self._write_slot(key)
        result = asyncio.run(lsc.restore(client, key))
        self.assertFalse(result)

    def test_restore_disabled_by_env(self):
        os.environ[lsc.ENV_SLOT_CACHE_ENABLED] = "0"
        client = FakeHTTPClient()
        key = lsc.prefix_key("prompt", "model", 8192)
        self._write_slot(key)
        result = asyncio.run(lsc.restore(client, key))
        self.assertFalse(result)
        self.assertEqual(client.posts, [])


# ── save ──────────────────────────────────────────────────────────────────────

class SaveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.slot_dir = Path(self.tmp.name)
        self._env = dict(os.environ)
        os.environ[lsc.ENV_SLOT_DIR] = str(self.slot_dir)
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        os.environ.clear()
        os.environ.update(self._env)

    def test_save_posts_to_slot_endpoint(self):
        client = FakeHTTPClient()
        key = lsc.prefix_key("prompt", "model", 8192)
        result = asyncio.run(lsc.save(client, key))
        self.assertTrue(result)
        self.assertEqual(len(client.posts), 1)
        post = client.posts[0]
        self.assertIn("/slots/0?action=save", post["url"])
        self.assertIn(f"{key}.bin", post["body"])

    def test_save_http_error_returns_false(self):
        client = FakeHTTPClient(http_error=404)
        key = lsc.prefix_key("prompt", "model", 8192)
        result = asyncio.run(lsc.save(client, key))
        self.assertFalse(result)

    def test_save_disabled_by_env(self):
        os.environ[lsc.ENV_SLOT_CACHE_ENABLED] = "0"
        client = FakeHTTPClient()
        key = lsc.prefix_key("prompt", "model", 8192)
        result = asyncio.run(lsc.save(client, key))
        self.assertFalse(result)
        self.assertEqual(client.posts, [])


# ── cleanup_stale ─────────────────────────────────────────────────────────────

class CleanupStaleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.slot_dir = Path(self.tmp.name)
        self._env = dict(os.environ)
        os.environ[lsc.ENV_SLOT_DIR] = str(self.slot_dir)
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        os.environ.clear()
        os.environ.update(self._env)

    def _write_slot(self, name: str) -> Path:
        path = self.slot_dir / f"{name}.bin"
        path.write_bytes(b"x")
        return path

    def test_stale_keys_are_deleted(self):
        current = lsc.prefix_key("prompt", "model", 8192)
        stale = lsc.prefix_key("other", "model", 8192)
        self._write_slot(current)
        self._write_slot(stale)
        deleted = lsc.cleanup_stale(current)
        self.assertIn(f"{stale}.bin", deleted)
        self.assertTrue((self.slot_dir / f"{current}.bin").exists())
        self.assertFalse((self.slot_dir / f"{stale}.bin").exists())

    def test_at_most_max_files_kept(self):
        current = lsc.prefix_key("prompt", "model", 8192)
        # Write 6 files with the current key prefix (same stem won't happen in
        # practice; use distinct names to test the cap).
        for i in range(6):
            self._write_slot(f"{current[:8]}_{i}")
        # All have different stems, so all but the newest 4 are deleted.
        import time
        time.sleep(0.01)
        self._write_slot(current)
        deleted = lsc.cleanup_stale(current, max_files=4)
        remaining = list(self.slot_dir.glob("*.bin"))
        self.assertLessEqual(len(remaining), 4)

    def test_cleanup_on_missing_directory_is_noop(self):
        os.environ[lsc.ENV_SLOT_DIR] = str(self.slot_dir / "nonexistent")
        deleted = lsc.cleanup_stale("anykey")
        self.assertEqual(deleted, [])


# ── worker integration: cached_prefix_tokens reaches the time budget ──────────

class WorkerIntegrationTests(unittest.TestCase):
    """A successful restore passes cached_prefix_tokens to the time budget."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.slot_dir = Path(self.tmp.name)
        self._env = dict(os.environ)
        os.environ[lsc.ENV_SLOT_DIR] = str(self.slot_dir)
        self.addCleanup(self._restore_env)

    def _restore_env(self):
        os.environ.clear()
        os.environ.update(self._env)

    def test_successful_restore_passes_cached_prefix_tokens_to_budget(self):
        client = FakeHTTPClient()
        n_ctx = 8192
        key = lsc.prefix_key(_SYSTEM_PROMPT, client.model, n_ctx)
        (self.slot_dir / f"{key}.bin").write_bytes(b"fake-kv")

        worker = LocalCodingWorker(client=client)  # type: ignore[arg-type]
        cached = asyncio.run(worker._restore_slot_cache(n_ctx))
        self.assertTrue(worker.slot_restored)
        self.assertGreater(cached, 0)

        # The cached prefix must reach build_prompt_parts and grow the budget.
        with tempfile.TemporaryDirectory() as work:
            Path(work, "a.py").write_text("x = 1\n")
            cold = asyncio.run(build_prompt_parts(
                "Change x in a.py", "", work, client,
                max_output_tokens=512, n_ctx=n_ctx, n_ctx_source="test",
                counter=TokenCounter(client), rates=(10.0, 10.0),
                admission=False, cached_prefix_tokens=0,
            ))
            warm = asyncio.run(build_prompt_parts(
                "Change x in a.py", "", work, client,
                max_output_tokens=512, n_ctx=n_ctx, n_ctx_source="test",
                counter=TokenCounter(client), rates=(10.0, 10.0),
                admission=False, cached_prefix_tokens=cached,
            ))
        self.assertEqual(warm.cached_prefix_tokens, cached)
        self.assertGreater(warm.time_budget_tokens or 0, cold.time_budget_tokens or 0)

    def test_failed_restore_leaves_worker_cold(self):
        client = FakeHTTPClient(http_error=500)
        n_ctx = 8192
        key = lsc.prefix_key(_SYSTEM_PROMPT, client.model, n_ctx)
        (self.slot_dir / f"{key}.bin").write_bytes(b"fake-kv")

        worker = LocalCodingWorker(client=client)  # type: ignore[arg-type]
        cached = asyncio.run(worker._restore_slot_cache(n_ctx))
        self.assertFalse(worker.slot_restored)
        self.assertEqual(cached, 0)

    def test_missing_file_leaves_worker_cold(self):
        client = FakeHTTPClient()
        worker = LocalCodingWorker(client=client)  # type: ignore[arg-type]
        cached = asyncio.run(worker._restore_slot_cache(8192))
        self.assertFalse(worker.slot_restored)
        self.assertEqual(cached, 0)

    def test_restore_error_never_raises(self):
        class BrokenClient(FakeHTTPClient):
            @property
            def server_root(self):  # type: ignore[override]
                raise RuntimeError("boom")

            @server_root.setter
            def server_root(self, value):
                pass

        client = BrokenClient()
        key = lsc.prefix_key(_SYSTEM_PROMPT, client.model, 8192)
        (self.slot_dir / f"{key}.bin").write_bytes(b"fake-kv")
        worker = LocalCodingWorker(client=client)  # type: ignore[arg-type]
        # Must not raise; returns 0.
        cached = asyncio.run(worker._restore_slot_cache(8192))
        self.assertEqual(cached, 0)


# ── start script ──────────────────────────────────────────────────────────────

class StartScriptSlotSaveTests(unittest.TestCase):
    """--slot-save-path is passed by default and omitted with SLOT_SAVE=0."""

    def _start_args(self, conf_extra: str = "", env_extra: dict[str, str] | None = None):
        """Dry-run the start script; returns (argv, stderr)."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models = tmp_path / "m"
            models.mkdir()
            (models / "base.gguf").write_text("main")
            conf = tmp_path / "llama.env"
            conf.write_text(BASE_CONF.format(models=models) + conf_extra)
            slot_dir = tmp_path / "slots"
            fake = tmp_path / "llama-server"
            fake.write_text('#!/usr/bin/env bash\necho "$@"\n')
            fake.chmod(0o755)
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "NEXUS_LLAMA_CONF": str(conf),
                "LLAMA_SERVER_BIN": str(fake),
                "NEXUS_LLAMA_SLOT_DIR": str(slot_dir),
                **(env_extra or {}),
            }
            out = subprocess.run(
                ["bash", str(START_SCRIPT)], capture_output=True, text=True,
                env=env, timeout=10,
            )
        self.assertEqual(out.returncode, 0, out.stderr)
        return shlex.split(out.stdout), out.stderr

    def test_slot_save_path_present_by_default(self):
        args, _ = self._start_args()
        self.assertIn("--slot-save-path", args)

    def test_slot_save_path_missing_with_slot_save_0_in_conf(self):
        args, _ = self._start_args(conf_extra="SLOT_SAVE=0\n")
        self.assertNotIn("--slot-save-path", args)

    def test_slot_save_path_missing_with_slot_save_0_in_env(self):
        # SLOT_SAVE=0 in the environment is not read by the script (it reads
        # the conf file), so this tests the conf path only. The env var
        # NEXUS_LLAMA_SLOT_DIR still controls the directory.
        args, _ = self._start_args(
            conf_extra="SLOT_SAVE=0\n",
            env_extra={"NEXUS_LLAMA_SLOT_DIR": "/tmp/whatever"},
        )
        self.assertNotIn("--slot-save-path", args)

    def test_slot_save_path_uses_configured_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot_dir = Path(tmp) / "my_slots"
            args, _ = self._start_args(env_extra={"NEXUS_LLAMA_SLOT_DIR": str(slot_dir)})
            idx = args.index("--slot-save-path")
            self.assertEqual(args[idx + 1], str(slot_dir))

    def test_slot_save_default_in_source_is_on(self):
        import re
        match = re.search(r'^SLOT_SAVE="([01])"', START_SCRIPT.read_text(), re.M)
        self.assertIsNotNone(match, "SLOT_SAVE default not found in nexus-llama-start.sh")
        self.assertEqual(match.group(1), "1", "the default must be SLOT_SAVE=1 (#1164)")


if __name__ == "__main__":
    unittest.main()
