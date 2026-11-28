"""#851 (part 2a of #730): detect a repeated timing-check host blocker and persist the switch-off state.

The timing local repair (#711) spends a local coding round whenever an
experiment ends ``failed`` with a drift-only timing-check verdict. When the
*same* timing-check failure ends the last ``REPEAT_WINDOW`` finished
experiments, no single change caused it - the host did (a wall-clock budget
this machine cannot meet under the drift fixture, say) - so repairing it
experiment by experiment cannot help. This module detects that repetition and
persists a durable switch-off state; part 2b reads it to switch the self-repair
off.

Only finished (terminal) experiments count: a run still in
``queued``/``implementing``/``verifying`` has no outcome yet. A "timing check
failure" is an experiment error starting with
``modules.timing_check.TIMING_SENSITIVE_PREFIX`` (the drift-only verdict that
ends a run ``failed``); a fail-closed check (``timing check failed closed:
...``, status ``needs_review``) is a review, not a failure, and never counts.
Two failures are "the same" when they flag the same set of test ids, regardless
of order or the ``; hint:`` suffix.

The switch-off state lives in the ``service_settings`` table of the run-store
database, so it survives restarts and is shared by every process opening the
same database. When the last finished window no longer repeats one failure,
the state is cleared again (reset). An unreadable stored value counts as not
switched off: a corrupt gate must not silently disable self-repair.

The terminal status strings mirror ``modules.experiment_service.models`` and
are kept local on purpose, so this leaf module never imports the experiment
service package.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from modules.run_store import DEFAULT_DB_PATH, get_setting, init_db, set_setting
from modules.timing_check import TIMING_SENSITIVE_PREFIX

# How many of the most recently finished experiments must share one timing
# failure before the self-repair switch-off state is persisted.
REPEAT_WINDOW = 3

# ``service_settings`` key holding the JSON switch-off state.
SETTING_KEY = "gate_self_repair.switch_off"

_TERMINAL_STATUSES = (
    "rejected", "succeeded", "failed", "timed_out", "needs_review",
    "cancelled", "interrupted",
)


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class BlockerDetection:
    """Outcome of scanning the last finished experiments for a repeated blocker."""

    triggered: bool
    signature: str | None = None
    # Newest first; the scanned window even when not triggered.
    experiment_ids: tuple[str, ...] = ()
    statuses: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GateSelfRepairResult:
    """Result of :func:`check_and_persist_conn` / :func:`check_and_persist`."""

    triggered: bool
    signature: str | None
    experiment_ids: tuple[str, ...]
    # Persisted switch-off state after the call.
    switched_off: bool
    # Whether the call changed the persisted state (set it or cleared it).
    changed: bool


def timing_failure_signature(error: str | None) -> str | None:
    """The normalized signature of a timing-check failure error, else None.

    ``timing_sensitive: a, b; hint: ...`` becomes ``"a,b"``: the flagged test
    ids sorted and deduplicated, the ``; hint:`` suffix dropped, so the same
    failure written in a different order still matches. Anything that does
    not start with the timing-sensitive prefix - including fail-closed
    ``needs_review`` errors - is not a timing-check failure and gives None.
    """
    if not error or not error.startswith(TIMING_SENSITIVE_PREFIX):
        return None
    body = error[len(TIMING_SENSITIVE_PREFIX):].split(";", 1)[0]
    ids = sorted({part.strip() for part in body.split(",") if part.strip()})
    return ",".join(ids) if ids else None


def finished_experiments(
    conn: sqlite3.Connection, limit: int = REPEAT_WINDOW
) -> list[tuple[str, str, str | None]]:
    """The last *limit* finished experiments as ``(id, status, error)``, newest first.

    "Finished" means a terminal status; runs still active are not outcomes
    and never appear. Ordering is by end time (falling back to creation time
    for legacy rows), newest first, with the id as tiebreak - the same
    ordering convention as ``ExperimentService.list_experiments``.
    """
    if limit <= 0:
        return []
    placeholders = ", ".join("?" for _ in _TERMINAL_STATUSES)
    rows = conn.execute(
        f"""
        SELECT id, status, error FROM experiments
        WHERE status IN ({placeholders})
        ORDER BY COALESCE(ended_at, created_at) DESC, id DESC
        LIMIT ?
        """,
        (*_TERMINAL_STATUSES, limit),
    ).fetchall()
    return [(row[0], row[1], row[2]) for row in rows]


def detect_repeated_blocker(
    conn: sqlite3.Connection, window: int = REPEAT_WINDOW
) -> BlockerDetection:
    """Whether the last *window* finished experiments all ended with the same
    timing-check failure.

    Triggers only when exactly the last *window* finished rows exist (fewer
    says nothing), every one carries a timing-check failure, and all
    signatures are identical. Non-finished experiments are ignored by the
    query, so they neither count toward the window nor break it.
    """
    rows = finished_experiments(conn, window)
    ids = tuple(row[0] for row in rows)
    statuses = tuple(row[1] for row in rows)
    if len(rows) < window:
        return BlockerDetection(False, None, ids, statuses)
    signatures = [timing_failure_signature(row[2]) for row in rows]
    if any(signature is None for signature in signatures):
        return BlockerDetection(False, None, ids, statuses)
    first = signatures[0]
    if all(signature == first for signature in signatures):
        return BlockerDetection(True, first, ids, statuses)
    return BlockerDetection(False, None, ids, statuses)


def read_switch_off_state(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """The persisted switch-off record, or None when self-repair is not switched off.

    A stored value that is not the expected JSON record counts as not switched
    off: a corrupt gate must not silently disable self-repair.
    """
    raw = get_setting(conn, SETTING_KEY)
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if isinstance(data, dict) and data.get("switched_off") is True:
        return data
    return None


def is_switched_off(conn: sqlite3.Connection) -> bool:
    """Whether the persisted switch-off state is active on this connection."""
    return read_switch_off_state(conn) is not None


def persist_switch_off(
    conn: sqlite3.Connection, detection: BlockerDetection, *, now: str | None = None
) -> dict[str, Any]:
    """Write the switch-off state for a triggered *detection*; returns the record."""
    timestamp = now or _utcnow_iso()
    state: dict[str, Any] = {
        "switched_off": True,
        "signature": detection.signature,
        "experiment_ids": list(detection.experiment_ids),
        "detected_at": timestamp,
    }
    set_setting(conn, SETTING_KEY, json.dumps(state), updated_at=timestamp)
    return state


def clear_switch_off(conn: sqlite3.Connection) -> bool:
    """Remove any persisted switch-off state; True when a state was present."""
    if get_setting(conn, SETTING_KEY) is None:
        return False
    conn.execute("DELETE FROM service_settings WHERE key = ?", (SETTING_KEY,))
    conn.commit()
    return True


def check_and_persist_conn(
    conn: sqlite3.Connection, *, window: int = REPEAT_WINDOW, now: str | None = None
) -> GateSelfRepairResult:
    """Detect a repeated timing-check blocker on *conn* and persist the state.

    *conn* must come from :func:`modules.run_store.init_db` (the experiments
    and service_settings tables exist there). When the last *window* finished
    experiments share one timing-check failure, the switch-off state is
    (re)written; when they do not and a state was persisted before, it is
    cleared - the blocker no longer repeats, so the gate resets. The returned
    result reports the detection and the persisted state after the call.
    """
    detection = detect_repeated_blocker(conn, window=window)
    was_off = is_switched_off(conn)
    if detection.triggered:
        persist_switch_off(conn, detection, now=now)
    elif was_off:
        clear_switch_off(conn)
    return GateSelfRepairResult(
        triggered=detection.triggered,
        signature=detection.signature,
        experiment_ids=detection.experiment_ids,
        switched_off=detection.triggered,
        changed=was_off != detection.triggered,
    )


def check_and_persist(
    db_path: str = DEFAULT_DB_PATH, *, window: int = REPEAT_WINDOW, now: str | None = None
) -> GateSelfRepairResult:
    """Open *db_path*, then :func:`check_and_persist_conn` on it."""
    conn = init_db(db_path)
    try:
        return check_and_persist_conn(conn, window=window, now=now)
    finally:
        conn.close()


def is_switched_off_at(db_path: str = DEFAULT_DB_PATH) -> bool:
    """Whether the switch-off state is persisted in the database at *db_path*.

    This is the read side for part 2b: any process can ask whether the
    self-repair switch is off without constructing an ExperimentService.
    """
    conn = init_db(db_path)
    try:
        return is_switched_off(conn)
    finally:
        conn.close()
