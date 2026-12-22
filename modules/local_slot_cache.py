"""Slot cache persistence for the local llama-server (#1164).

llama-server can save a slot's KV cache to a file (``--slot-save-path``) and
restore it later (``POST /slots/{id}?action=save|restore``). This module keeps
the static prompt prefix (system prompt, instructions, repo docs) on disk so
a cold call after a server restart, a different caller, or an eviction does
not re-read it.

The prefix is identified by a SHA-256 key over ``(system_prompt, model_id,
n_ctx)``: change any of them and the old slot file is stale. After each save,
``cleanup_stale`` deletes every slot file whose key is not the current one
(keeping at most one ``.bin`` file, well under ``MAX_SLOT_FILES``), plus any
abandoned temporary write older than an hour. Each slot file is about
n_ctx x KV size, so keeping only the current key bounds disk usage. Note
this also removes another checkout's cache files for a different system
prompt sharing the same slot directory.

Every function logs errors and returns False/empty; nothing here ever fails
a run. The slot directory comes from ``NEXUS_LLAMA_SLOT_DIR`` (default
``state/llama_slots/``), the same path the start script passes as
``--slot-save-path``. The whole feature is off when ``NEXUS_SLOT_CACHE`` is
``0``/``false``/``off``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENV_SLOT_DIR = "NEXUS_LLAMA_SLOT_DIR"
DEFAULT_SLOT_DIR = "state/llama_slots/"
ENV_SLOT_CACHE_ENABLED = "NEXUS_SLOT_CACHE"
MAX_SLOT_FILES = 4
_FALSE_VALUES = {"0", "false", "no", "off"}


def enabled() -> bool:
    """Whether slot save/restore is on (``NEXUS_SLOT_CACHE``, default on)."""
    return (os.getenv("SLOT_SAVE") != "0" and
            os.environ.get(ENV_SLOT_CACHE_ENABLED, "1").strip().lower() not in _FALSE_VALUES)


def slot_dir() -> Path:
    """The directory ``--slot-save-path`` points at (``NEXUS_LLAMA_SLOT_DIR``)."""
    return Path(os.getenv(ENV_SLOT_DIR) or Path(__file__).resolve().parents[1] / DEFAULT_SLOT_DIR)


def prefix_key(system_prompt: str, model_id: str, n_ctx: int) -> str:
    """SHA-256 hex key identifying the static prefix for (system, model, n_ctx).

    Any change to the system prompt, the model or the context size produces a
    different key, so a slot file saved for one configuration is never
    restored into another.
    """
    digest = hashlib.sha256()
    digest.update(system_prompt.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(str(model_id).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(str(int(n_ctx)).encode("utf-8"))
    return digest.hexdigest()


_KEY = re.compile(r"[0-9a-f]{64}")
_PENDING = re.compile(r"[0-9a-f]{64}\.[0-9a-f]{32}\.tmp")


async def loaded_model(client: Any) -> str | None:
    """Use the server's GGUF path, never the OpenAI request alias."""
    if not enabled():
        return None
    try:
        if not getattr(client, "cache_prompt", True) or getattr(client, "id_slot", 0) < 0:
            return None
        async with client._http(5.0) as http:
            response = await http.get(f"{client.server_root}/props")
        response.raise_for_status()
        path = response.json()["model_path"]
        if isinstance(path, str) and path.strip():
            return path
        raise ValueError("missing model path")
    except Exception as exc:
        logger.info("slot identity unavailable: %s", exc)
        return None


def _slot_path(key: str) -> Path:
    if not _KEY.fullmatch(key):
        raise ValueError("invalid slot key")
    return slot_dir() / f"{key}.bin"


async def _slot_action(client: Any, action: str, path: Path, timeout: float) -> None:
    """Validate the server acknowledgement before granting credit or publishing."""
    slot = int(getattr(client, "id_slot", 0))
    async with client._http(timeout) as http:
        response = await http.post(f"{client.server_root}/slots/{slot}?action={action}",
                                   json={"filename": path.name})
    if response.status_code != 200:
        raise ValueError(f"HTTP {response.status_code}: {response.text[:200]}")
    data = response.json()
    tokens, size = ("n_saved", "n_written") if action == "save" else ("n_restored", "n_read")
    if (data.get("error") or data.get("filename", path.name) != path.name
            or data.get("id_slot", slot) != slot or data[tokens] <= 0
            or path.is_symlink() or not path.is_file()
            or data[size] <= 0 or data[size] != path.stat().st_size):
        raise ValueError("incomplete or mismatched slot state")


async def restore(client: Any, key: str) -> bool:
    """A missing or unusable slot is a cold start."""
    try:
        if not enabled():
            return False
        path = _slot_path(key)
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            return False
        await _slot_action(client, "restore", path, 10.0)
        return True
    except Exception as exc:
        logger.warning("slot restore failed: %s", exc)
        return False


async def save(client: Any, key: str) -> bool:
    """Only publish a complete snapshot. A late server write cannot replace it."""
    pending = None
    try:
        if not enabled():
            return False
        path = _slot_path(key)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        pending = path.with_name(f"{key}.{uuid.uuid4().hex}.tmp")
        await _slot_action(client, "save", pending, 30.0)
        pending.replace(path)
        cleanup_stale(key)
        return True
    except Exception as exc:
        logger.warning("slot save failed: %s", exc)
        return False
    finally:
        if pending is not None:
            try:
                pending.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("slot temporary cleanup failed: %s", exc)


def cleanup_stale(current_key: str, max_files: int = MAX_SLOT_FILES) -> list[str]:
    """Delete every non-current key file; only the current key is retained.

    Despite the ``max_files`` parameter name, the effective cap is one file:
    any ``.bin`` whose key differs from ``current_key`` is stale by definition
    (a different system prompt, model, or n_ctx can never be restored into the
    current configuration). Abandoned ``.tmp`` writes older than an hour are
    also reaped.
    """
    deleted = []
    try:
        current = _slot_path(current_key)
        if not current.parent.is_dir():
            return deleted
        for path in current.parent.iterdir():
            try:
                # Leave concurrent saves alone. Reap abandoned writes after a crash.
                stale = (path.suffix == ".bin" and _KEY.fullmatch(path.stem)
                         and (path != current or max_files < 1))
                if (not path.is_symlink() and path.is_file()
                        and (stale or (_PENDING.fullmatch(path.name)
                                       and path.stat().st_mtime < time.time() - 3600))):
                    path.unlink()
                    deleted.append(path.name)
            except OSError as exc:
                logger.warning("slot cleanup failed: %s", exc)
    except Exception as exc:
        logger.warning("slot cleanup failed: %s", exc)
    return deleted
