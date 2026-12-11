"""Failing-test parsing, revert decision, and per-merge rerun state (#1025, #1026).

The parsing/decision half is pure: no GitHub API calls live here, callers
fetch the Actions log text and the rerun conclusion themselves and pass them
in. The state half persists one ``main_ci_reruns`` row per merge SHA in the
run_store SQLite database (created by :func:`ensure_schema`, wired into
``run_store.init_db``), so a main-CI rerun is claimed and decided exactly once
even across processes (part 2 of #1022); :mod:`modules.main_guard` drives it
(part 3, #1027).
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any, Literal

# Raw Actions log lines start with e.g. "2026-08-13T10:00:01.1234567Z ".
_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T[\d:.]+Z ")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
# "FAILED tests/...::... - <reason>"; the id itself contains no whitespace,
# so the " - reason" suffix falls off naturally.
_FAILED_RE = re.compile(r"^\s*FAILED\s+(tests/\S+::\S+)")

Decision = Literal["wait", "revert", "keep_flaky"]


def failing_tests(log_text: str) -> set[str]:
    """Extract ``tests/...::...`` ids from ``FAILED `` lines of an Actions log."""
    failed: set[str] = set()
    for raw_line in log_text.splitlines():
        line = _ANSI_RE.sub("", _TIMESTAMP_RE.sub("", raw_line))
        match = _FAILED_RE.match(line)
        if match:
            failed.add(match.group(1))
    return failed


def decide(
    first_failed: set[str],
    rerun_conclusion: str | None,
    rerun_failed: set[str] | None,
) -> Decision:
    """Decide what to do with a main-branch CI failure after a rerun.

    - rerun not completed -> ``wait``
    - rerun succeeded -> ``keep_flaky`` (first run was flaky)
    - rerun failed with overlapping failures, or with either set unknown
      (empty) -> ``revert`` (fail safe)
    - rerun failed with disjoint failures -> ``keep_flaky``
    """
    if rerun_conclusion not in ("success", "failure"):
        return "wait"
    if rerun_conclusion == "success":
        return "keep_flaky"
    if not first_failed or not rerun_failed:
        return "revert"
    if first_failed & rerun_failed:
        return "revert"
    return "keep_flaky"


# --- Per-merge rerun state in SQLite (#1026, part 2 of #1022) -------------
#
# One row per merge SHA. ``claim_rerun`` inserts with INSERT OR IGNORE, so the
# primary key makes the claim atomic: exactly one caller ever gets True.
# ``pending`` lists undecided rows for the guard; ``record_decision`` moves a
# pending row to its terminal state exactly once.

STATE_PENDING = "pending"
DECISION_STATES = ("reverted", "kept_flaky")
ALL_STATES = (STATE_PENDING, *DECISION_STATES)

# Concurrent claimers (separate connections, e.g. one per thread) wait for the
# writer lock instead of failing with "database is locked".
_BUSY_TIMEOUT_MS = 5000


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create ``main_ci_reruns`` if missing; called from run_store.init_db."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS main_ci_reruns (
            merge_sha TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            rerun_requested_at TEXT NOT NULL,
            -- JSON array of the failing "tests/...::..." ids of the first run.
            first_failed TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'pending'
                CHECK (state IN ('pending', 'reverted', 'kept_flaky')),
            decided_at TEXT NULL,
            -- 1 once the rerun could not be requested (POST failed): the row
            -- must be reverted on every tick until a revert succeeds (#1027).
            revert_due INTEGER NOT NULL DEFAULT 0
        );
        """
    )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(main_ci_reruns)")}
    if "revert_due" not in columns:
        # Databases created by part 2 (#1026) lack the column.
        conn.execute(
            "ALTER TABLE main_ci_reruns ADD COLUMN revert_due INTEGER NOT NULL DEFAULT 0"
        )
        conn.commit()


def claim_rerun(
    conn: sqlite3.Connection,
    merge_sha: str,
    run_id: int | str,
    failed: set[str] | list[str],
) -> bool:
    """Claim the rerun for *merge_sha*; False if a row already exists.

    INSERT OR IGNORE plus the primary key make the claim atomic across
    connections and threads: only the first caller gets True.
    """
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    with conn:
        cursor = conn.execute(
            "INSERT OR IGNORE INTO main_ci_reruns "
            "(merge_sha, run_id, rerun_requested_at, first_failed, state) "
            "VALUES (?, ?, ?, ?, 'pending')",
            (merge_sha, str(run_id), _utcnow(), json.dumps(sorted(failed))),
        )
    return cursor.rowcount == 1


def pending(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Rows still undecided (``state = 'pending'``), oldest claim first.

    ``first_failed`` is parsed back into a set of test ids, ready for
    :func:`decide`; ``revert_due`` is True after :func:`mark_revert_due`.
    """
    cursor = conn.execute(
        "SELECT merge_sha, run_id, rerun_requested_at, first_failed, revert_due "
        "FROM main_ci_reruns WHERE state = 'pending' "
        "ORDER BY rerun_requested_at, merge_sha"
    )
    return [
        {
            "merge_sha": merge_sha,
            "run_id": run_id,
            "rerun_requested_at": requested_at,
            "first_failed": set(json.loads(first_failed_json)),
            "revert_due": bool(revert_due),
        }
        for merge_sha, run_id, requested_at, first_failed_json, revert_due in cursor.fetchall()
    ]


def mark_revert_due(conn: sqlite3.Connection, merge_sha: str) -> bool:
    """Flag a pending row whose rerun could not be requested; False if not pending.

    The row stays ``pending`` so the revert is retried on every tick until it
    succeeds; only then :func:`record_decision` stores ``reverted``.
    """
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    with conn:
        cursor = conn.execute(
            "UPDATE main_ci_reruns SET revert_due = 1 "
            "WHERE merge_sha = ? AND state = 'pending'",
            (merge_sha,),
        )
    return cursor.rowcount == 1


def record_decision(conn: sqlite3.Connection, merge_sha: str, state: str) -> bool:
    """Store the outcome for *merge_sha*; False if it was not pending.

    Only a ``pending`` row is updated, so a decision is recorded exactly once
    and a later (possibly conflicting) call cannot overwrite it.
    """
    if state not in DECISION_STATES:
        raise ValueError(f"unknown rerun decision: {state!r}")
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    with conn:
        cursor = conn.execute(
            "UPDATE main_ci_reruns SET state = ?, decided_at = ? "
            "WHERE merge_sha = ? AND state = 'pending'",
            (state, _utcnow(), merge_sha),
        )
    return cursor.rowcount == 1
