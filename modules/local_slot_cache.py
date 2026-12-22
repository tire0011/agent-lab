"""Slot cache persistence for the local llama-server (#1164).

llama-server can save a slot's KV cache to a file (``--slot-save-path``) and
restore it later (``POST /slots/{id}?action=save|restore``). This module keeps
the static prompt prefix (system prompt, instructions, repo docs) on disk so
a cold call after a server restart, a different caller, or an eviction does
not re-read it.

The prefix is identified by a SHA-256 key over ``(system_prompt, model_id,
n_ctx)``: change any of them and the old slot file is stale. Stale files are
deleted and at most ``MAX_SLOT_FILES`` are kept (each is about n_ctx x KV
size, so the cap bounds disk usage).

Every function logs errors and returns False/empty; nothing here ever fails
a run. The slot directory comes from ``NEXUS_LLAMA_SLOT_DIR`` (default
``/var/lib/nexus/llama_slots``), the same path the start script passes as
``--slot-save-path``. The whole feature is off when ``NEXUS_SLOT_CACHE`` is
``0``/``false``/``off``.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENV_SLOT_DIR = "NEXUS_LLAMA_SLOT_DIR"
DEFAULT_SLOT_DIR = "/var/lib/nexus/llama_slots"
ENV_SLOT_CACHE_ENABLED = "NEXUS_SLOT_CACHE"
MAX_SLOT_FILES = 4
_FALSE_VALUES = {"0", "false", "no", "off"}


def enabled() -> bool:
    """Whether slot save/restore is on (``NEXUS_SLOT_CACHE``, default on)."""
    return os.environ.get(ENV_SLOT_CACHE_ENABLED, "1").strip().lower() not in _FALSE_VALUES


def slot_dir() -> Path:
    """The directory ``--slot-save-path`` points at (``NEXUS_LLAMA_SLOT_DIR``)."""
    return Path(os.environ.get(ENV_SLOT_DIR, DEFAULT_SLOT_DIR))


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


def _slot_path(key: str) -> Path:
    return slot_dir() / f"{key}.bin"


async def _slot_action(client: Any, action: str, filename: str, timeout: float = 10.0) -> bool:
    """POST ``/slots/{id}?action={action}`` with *filename*; True on HTTP 200.

    Uses the client's own HTTP factory (``_http``) so test transports are
    honoured. Every error is logged and returns False; never raises.
    """
    try:
        slot = int(getattr(client, "id_slot", 0) or 0)
    except (TypeError, ValueError):
        slot = 0
    root = getattr(client, "server_root", None)
    http_factory = getattr(client, "_http", None)
    if not isinstance(root, str) or not root or not callable(http_factory):
        logger.info("slot %s: client exposes no server_root/_http", action)
        return False
    try:
        async with http_factory(timeout) as http:
            resp = await http.post(
                f"{root}/slots/{slot}?action={action}",
                json={"filename": filename},
            )
        if resp.status_code != 200:
            logger.info("slot %s: HTTP %s: %s", action, resp.status_code, resp.text[:200])
            return False
        return True
    except Exception as exc:
        logger.info("slot %s failed: %s", action, exc)
        return False


async def restore(client: Any, key: str) -> bool:
    """Restore the slot from ``<key>.bin`` when that file exists.

    POSTs ``/slots/{id}?action=restore`` with ``{"filename": "<key>.bin"}``.
    Returns False (without any HTTP call) when the file is missing, the
    feature is disabled, or the server rejects the request. Never raises.
    """
    if not enabled():
        return False
    path = _slot_path(key)
    if not path.is_file():
        return False
    ok = await _slot_action(client, "restore", path.name)
    if ok:
        logger.info("slot restored from %s", path)
    return ok


async def save(client: Any, key: str) -> bool:
    """Save the slot to ``<key>.bin`` after the first successful call.

    POSTs ``/slots/{id}?action=save`` with ``{"filename": "<key>.bin"}`` so
    the slot state (holding the prefix KV cache) survives restarts. On
    success, stale slot files are cleaned up. Never raises.
    """
    if not enabled():
        return False
    path = _slot_path(key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.info("slot save: cannot create %s: %s", path.parent, exc)
        return False
    ok = await _slot_action(client, "save", path.name, timeout=30.0)
    if ok:
        cleanup_stale(key)
        logger.info("slot saved to %s", path)
    return ok


def cleanup_stale(current_key: str, max_files: int = MAX_SLOT_FILES) -> list[str]:
    """Delete stale ``.bin`` files and enforce the *max_files* cap.

    A file is stale when its key (the filename without ``.bin``) does not
    match *current_key* - the system prompt, model or n_ctx changed since it
    was saved. Among the remaining files the newest *max_files* are kept.
    Returns the names of deleted files. Never raises.
    """
    deleted: list[str] = []
    try:
        directory = slot_dir()
        if not directory.is_dir():
            return deleted
        bins = [p for p in directory.glob("*.bin") if p.is_file()]
        # Stale keys first: they can never be restored for the current config.
        for path in bins:
            if path.stem != current_key:
                try:
                    path.unlink()
                    deleted.append(path.name)
                except OSError as exc:
                    logger.info("slot cleanup: cannot delete %s: %s", path, exc)
        # Then enforce the cap on what is left, newest first.
        remaining = [p for p in directory.glob("*.bin") if p.is_file()]
        remaining.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for path in remaining[max_files:]:
            try:
                path.unlink()
                deleted.append(path.name)
            except OSError as exc:
                logger.info("slot cleanup: cannot delete %s: %s", path, exc)
    except Exception as exc:
        logger.info("slot cleanup failed: %s", exc)
    return deleted
