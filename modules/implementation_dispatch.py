"""Issue #848 dispatch evidence. Store counters only, never prompt contents."""

import logging
import os
import sqlite3
from contextlib import closing
from contextvars import ContextVar
from datetime import datetime, timezone

TABLE = "implementation_dispatches"
logger = logging.getLogger(__name__)
_active_dispatch = ContextVar("active_implementation_dispatch", default=None)


def audit_dispatch_id(db_path):
    active = _active_dispatch.get()
    if active and active[0] == os.path.abspath(db_path):
        return active[1]
    return None


def run_dispatch(db_path, experiment_id, worker, *, stage, section_chars, **kwargs):
    # Commit the attempt before calling the worker. If the commit fails, no
    # untracked dispatch takes place. A killed worker leaves usage unknown.
    from modules.coding_provider import provider_of

    provider = provider_of(worker)
    audit_provider = getattr(worker, "audit_provider", None)
    if isinstance(audit_provider, str):
        provider = audit_provider
    with closing(sqlite3.connect(db_path, timeout=10)) as conn, conn:
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id TEXT NOT NULL,
                started_at TEXT NOT NULL,
                stage TEXT NOT NULL,
                worker TEXT,
                section_chars INTEGER NOT NULL,
                model TEXT,
                input_tokens INTEGER,
                usage_complete INTEGER
            )
        """)
        dispatch_id = conn.execute(
            f"""INSERT INTO {TABLE}
                (experiment_id, started_at, stage, worker, section_chars)
                VALUES (?, ?, ?, ?, ?)""",
            (experiment_id, datetime.now(timezone.utc).isoformat(), stage,
             provider, section_chars),
        ).lastrowid

    context = _active_dispatch.set((os.path.abspath(db_path), dispatch_id))
    try:
        result = worker.run(**kwargs)
    finally:
        _active_dispatch.reset(context)
    usage = getattr(result, "usage", None)
    if not isinstance(usage, dict):
        usage = {}
    tokens = usage.get("input_tokens")
    if provider == "claude":
        counters = (tokens, usage.get("cache_read_input_tokens", 0),
                    usage.get("cache_creation_input_tokens", 0))
        tokens = sum(counters) if all(type(count) is int and count >= 0 for count in counters) else None
    tokens = tokens if type(tokens) is int and 0 < tokens <= 2**63 - 1 else None
    model = getattr(result, "billing_model", None)
    model_usage = getattr(result, "model_usage", None) or {}
    if not isinstance(model, str) or not model.strip() or (model_usage and set(model_usage) != {model}):
        model = None
    complete = (
        tokens is not None and model is not None
        and getattr(result, "success", None) is True
        and getattr(result, "timed_out", None) is False
        and getattr(result, "input_usage_complete", None) is not False
    )
    try:
        with closing(sqlite3.connect(db_path, timeout=10)) as conn, conn:
            conn.execute(
                f"UPDATE {TABLE} SET model=?, input_tokens=?, usage_complete=? WHERE id=?",
                (model, tokens, int(bool(complete)), dispatch_id),
            )
    except sqlite3.Error:
        logger.warning("Unable to finalize implementation dispatch %s", dispatch_id)
    return result
