"""Free coding worker (owner 2026-12-31): the ``vibe`` CLI on the free
coding-role models of ``config/models.json`` (OpenRouter, Requesty, Public AI).

Free tiers refuse often. When a model is busy, the next one continues in the
same worktree, so the edits made so far are kept. When a whole round of models
gets nothing done, the run ends with a limit error: the provider cools down
(``coding_provider.note_provider_limit``) and Nexus tries again later.

The model's key is a file in a private ``VIBE_HOME`` that is deleted after the
run; it never enters the environment, where a command the model runs could print
it. The copy of the production database that other coders may read is not
handed over: free tiers may keep what they are sent.
"""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from modules.coding_provider import PROVIDER_FREE as PROVIDER, free_coding_models, is_provider_overload
from modules.coding_worker import PROD_DB_SNAPSHOT_ENV, WorkerResult
from modules.model_registry import ModelSpec
from modules.vibe_worker import _DEFAULT_TIMEOUT_SECONDS, VibeWorker

#: Vibe retries a refused call itself; keep that short, another model may be free.
_RETRY_SECONDS = 60
#: Less time than this is not worth another start.
_MIN_RUN_SECONDS = 120
RETRY_LATER = "try again in 30 minutes"

_CONTINUE = (
    "Another model started this task and was interrupted. Its edits are still in "
    "the working directory: read `git status` and `git diff` first, then finish "
    "the task.\n\n"
)


def _vibe_config(spec: ModelSpec, key_file: str) -> str:
    """Vibe's ``config.toml`` for one registry model (JSON strings are valid TOML)."""
    q = json.dumps
    return (
        f"active_model = {q(spec.id)}\nenable_telemetry = false\nenable_update_checks = false\n"
        f"api_retry_max_elapsed_time = {_RETRY_SECONDS}\n\n"
        f"[[providers]]\nname = \"free\"\napi_base = {q(spec.base_url)}\n"
        f"credential_command = {q(['cat', key_file])}\napi_style = \"openai\"\nbackend = \"generic\"\n\n"
        f"[[models]]\nname = {q(spec.model)}\nprovider = \"free\"\nalias = {q(spec.id)}\n"
    )


class FreeWorker(VibeWorker):
    """Drop-in for :class:`VibeWorker` that takes turns between free models."""

    provider = PROVIDER
    audit_provider = PROVIDER

    def __init__(self, *args: Any, models: list[ModelSpec] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._models = models if models is not None else free_coding_models()
        self._home: str | None = None

    def _safe_env(self) -> dict[str, str]:  # type: ignore[override]
        env = super()._safe_env()
        snapshot = env.pop(PROD_DB_SNAPSHOT_ENV, None)
        if snapshot:
            Path(snapshot).unlink(missing_ok=True)
        if self._home:
            env["VIBE_HOME"] = self._home
        return env

    def _run_model(self, spec: ModelSpec, task: str, *args: Any, **kwargs: Any) -> WorkerResult:
        with tempfile.TemporaryDirectory(prefix="nexus-free-") as home:
            key_file = Path(home, "key")
            Path(home, "config.toml").write_text(_vibe_config(spec, str(key_file)), encoding="utf-8")
            key_file.touch(mode=0o600)
            key_file.write_text(os.environ.get(spec.api_key_env, "").strip() + "\n", encoding="utf-8")
            self._home, self.model = home, spec.id
            try:
                return super().run(task, *args, **kwargs)
            finally:
                self._home = None

    def run(
        self, task: str, working_dir: str, sandbox: str = "read-only",
        timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS, **kwargs: Any,
    ) -> WorkerResult:
        """Same contract as :meth:`VibeWorker.run`; usage and time are summed."""
        started = time.monotonic()
        usage: dict[str, int] = {}
        busy: list[str] = []
        result: WorkerResult | None = None
        progress = True
        while progress and self._models:
            progress = False
            for spec in self._models:
                left = int(timeout_seconds - (time.monotonic() - started))
                if result is not None and left < _MIN_RUN_SECONDS:
                    progress = False
                    break
                prompt = _CONTINUE + task if usage.get("output_tokens") else task
                result = self._run_model(spec, prompt, working_dir, sandbox, left, **kwargs)
                for key, value in (result.usage or {}).items():
                    usage[key] = usage.get(key, 0) + value
                if not result.error or result.timed_out or not is_provider_overload(result.error):
                    return self._total(result, task, usage, started)
                busy.append(f"{spec.id}: {result.error[:120]}")
                progress = progress or bool((result.usage or {}).get("output_tokens"))
        if result is None:
            return self._result(task, working_dir, sandbox, error="no free coding model has its API key set")
        error = f"free models: usage limit reached, {RETRY_LATER} ({'; '.join(busy[-len(self._models):])})"
        return dataclasses.replace(self._total(result, task, usage, started), error=error)

    @staticmethod
    def _total(result: WorkerResult, task: str, usage: dict[str, int], started: float) -> WorkerResult:
        return dataclasses.replace(
            result, task=task, usage=usage or None, runtime_ms=int((time.monotonic() - started) * 1000)
        )
