"""Free-tier format handoff, part 1 of #763 (#937): pure eligibility check + counter.

A coder on a free tier (``FREE_TIER_CODERS``, default ``mistral``) can fail an
experiment purely because its patch format is rejected (``patch rejected (...``)
while a paid attempt would have been spent on the same run. This module is the
pure decision half of the handoff: given the failed run's context, decide which
free-or-local provider should retry it, and record the format failure so the
paid-start accounting gap stays visible.

The check never returns a paid provider: only ``FREE_LOCAL_PROVIDERS``
(``mistral``, ``gemini``, ``local``) are eligible targets, and never the
provider that just failed.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone

FREE_TIER_CODERS_ENV = "NEXUS_FREE_TIER_CODERS"
DEFAULT_FREE_TIER_CODERS = frozenset({"mistral"})
FREE_LOCAL_PROVIDERS = frozenset({"mistral", "gemini", "local"})
PATCH_REJECTED_PREFIX = "patch rejected ("


def _load_free_tier_coders() -> frozenset[str]:
    """Default free-tier coders, extended by the comma-separated env var."""
    raw = os.environ.get(FREE_TIER_CODERS_ENV, "")
    extra = {part.strip().lower() for part in raw.split(",") if part.strip()}
    return DEFAULT_FREE_TIER_CODERS | extra


FREE_TIER_CODERS = _load_free_tier_coders()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _key(value: object) -> str:
    return str(value).strip().lower() if value is not None else ""


def free_tier_handoff_target(
    provider: str,
    error: str | None,
    worktree_clean: bool,
    cancelled: bool,
    candidates: list[str] | tuple[str, ...] | None,
) -> str | None:
    """Return the first free-or-local candidate worth handing the work to.

    A handoff is eligible only when ALL of these hold:

    - ``provider`` is a free-tier coder (in ``FREE_TIER_CODERS``),
    - ``error`` starts with ``patch rejected (`` (a format failure, not a
      rate limit or crash),
    - ``worktree_clean`` is True (no half-applied patch to untangle),
    - ``cancelled`` is False (the run was not deliberately stopped).

    The first candidate that is free or local and not the same provider wins;
    paid providers are never returned. Returns None when no candidate qualifies.
    """
    provider_key = _key(provider)
    if provider_key not in FREE_TIER_CODERS:
        return None
    if not isinstance(error, str) or not error.startswith(PATCH_REJECTED_PREFIX):
        return None
    if worktree_clean is not True:
        return None
    if cancelled is not False:
        return None
    for candidate in candidates or ():
        candidate_key = _key(candidate)
        if candidate_key and candidate_key in FREE_LOCAL_PROVIDERS and candidate_key != provider_key:
            return candidate_key
    return None


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Idempotent migration for the format-failure counter table."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS free_tier_format_failures (
            experiment_id TEXT NOT NULL,
            provider TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )


def record_free_tier_format_failure(db_path: str, experiment_id: str, provider: str) -> None:
    """Record one free-tier format failure in ``free_tier_format_failures``."""
    conn = sqlite3.connect(str(db_path))
    try:
        with conn:
            _ensure_schema(conn)
            conn.execute(
                "INSERT INTO free_tier_format_failures (experiment_id, provider, created_at)"
                " VALUES (?, ?, ?)",
                (str(experiment_id), str(provider), _now()),
            )
    finally:
        conn.close()


def free_tier_format_failure_recorded(db_path: str, experiment_id: str) -> bool:
    """Whether this experiment already recorded a free-tier format failure.

    #938 part 2 uses this to allow at most one format handoff per experiment.
    A missing database or table (nothing recorded yet) counts as False.
    """
    if not os.path.exists(str(db_path)):
        return False
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT 1 FROM free_tier_format_failures WHERE experiment_id = ? LIMIT 1",
            (str(experiment_id),),
        ).fetchone()
    except sqlite3.Error:
        return False
    finally:
        conn.close()
    return row is not None
