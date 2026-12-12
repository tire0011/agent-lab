"""Failing-test parsing, revert decision, and per-merge rerun state (#1025, #1026).

The parsing/decision half is pure: :func:`failing_tests` and :func:`decide`
take the Actions log text and the rerun conclusion as plain values. The
runner half (#1032, part 3 of #1022) fetches that data from GitHub through the
same ``runner`` callable as ``main_guard.guard_main`` (:func:`fetch_attempt`,
:func:`request_rerun`). The state half persists one ``main_ci_reruns`` row per
merge SHA in the run_store SQLite database (created by :func:`ensure_schema`,
wired into ``run_store.init_db``), so a main-CI rerun is claimed and decided
exactly once even across processes. ``main_guard.process_pending`` (#1033)
drives all three every tick for each pending row; ``main_guard`` claims the
rerun of an unclaimed red Nexus tip and POSTs it (#1034), which is what
creates pending rows.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
from datetime import datetime, timezone
from time import monotonic
from typing import Any, Literal

from modules.main_guard import Runner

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


# --- Pure-runner GitHub helpers (#1032, part 3 of #1022) --------------------
#
# Same runner callable as main_guard: runner(argv, cwd=...) -> CompletedProcess.
# main_guard's tip check calls these for an unclaimed red Nexus tip (#1034).
# #1037: the jobs listing asks for per_page=100, and one overall deadline
# bounds the whole fetch_attempt instead of a flat 120 s per gh call.


# Per-call cap for every single ``gh`` invocation (#1037).
_CALL_TIMEOUT = 120
# Overall bound for one :func:`fetch_attempt`, across the attempt lookup, the
# jobs listing, and every failed-job log fetch (#1037): a run with N failed
# jobs can no longer cost N x _CALL_TIMEOUT seconds.
FETCH_DEADLINE_SECONDS = 300


def _run(
    runner: Runner,
    argv: list[str],
    cwd: str,
    deadline: float | None = None,
) -> subprocess.CompletedProcess | None:
    timeout = _CALL_TIMEOUT
    if deadline is not None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            # The deadline is already spent: do not even start the child,
            # subprocess.run would launch it before applying timeout=0.
            return None
        timeout = min(timeout, remaining)
    try:
        proc = runner(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)
    except Exception:
        return None
    return proc if proc.returncode == 0 else None


def request_rerun(runner: Runner, repo_root: str, run_id: int | str) -> bool:
    """POST ``rerun-failed-jobs`` once and report whether it succeeded."""
    proc = _run(
        runner,
        ["gh", "api", "-X", "POST",
         f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/rerun-failed-jobs"],
        repo_root,
        deadline=monotonic() + FETCH_DEADLINE_SECONDS,
    )
    return proc is not None


def _failed_job_ids(stdout: str) -> list[int]:
    """Decode the separate JSON objects emitted by ``gh api --paginate``."""
    remaining = stdout.strip()
    if not remaining:
        raise ValueError("missing jobs pages")
    decoder = json.JSONDecoder()
    failed_ids = []
    while remaining:
        page, end = decoder.raw_decode(remaining)
        remaining = remaining[end:].lstrip()
        if not isinstance(page, dict) or not isinstance(page.get("jobs"), list):
            raise ValueError("invalid jobs page")
        for job in page["jobs"]:
            if not isinstance(job, dict) or not isinstance(job.get("conclusion"), str):
                raise ValueError("invalid job")
            if job["conclusion"] == "failure":
                if type(job.get("id")) is not int:
                    raise ValueError("invalid failed job id")
                failed_ids.append(job["id"])
    return failed_ids


def fetch_attempt(
    runner: Runner,
    repo_root: str,
    run_id: int | str,
    attempt: int,
    deadline_seconds: float = FETCH_DEADLINE_SECONDS,
) -> tuple[str | None, set[str] | None]:
    """(conclusion, failing tests) of rerun attempt *attempt* of run *run_id*.

    ``(None, None)`` while the attempt does not exist yet or is not
    completed. Once completed, the failing tests are the union of
    :func:`failing_tests` over the logs of the attempt's failed jobs; if the
    job list or any failed-job log cannot be read, the set is None and
    :func:`decide` reverts (fail safe). The whole operation - attempt
    lookup, jobs listing, and every failed-job log fetch - is bounded by
    *deadline_seconds* (#1037); when it runs out, the failing set is None.
    """
    deadline = monotonic() + deadline_seconds
    base = f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}"
    proc = _run(runner, ["gh", "api", f"{base}/attempts/{attempt}"], repo_root, deadline=deadline)
    if proc is None:
        return None, None
    try:
        payload = json.loads(proc.stdout or "null")
    except ValueError:
        return None, None
    if not isinstance(payload, dict) or payload.get("status") != "completed":
        return None, None
    conclusion = payload.get("conclusion")
    if not isinstance(conclusion, str) or not conclusion:
        return None, None
    jobs_proc = _run(
        runner,
        ["gh", "api", f"{base}/attempts/{attempt}/jobs?per_page=100", "--paginate"],
        repo_root,
        deadline=deadline,
    )
    if jobs_proc is None:
        return conclusion, None
    try:
        failed_ids = _failed_job_ids(jobs_proc.stdout or "")
    except ValueError:
        return conclusion, None
    failed: set[str] = set()
    for job_id in failed_ids:
        if monotonic() >= deadline:
            return conclusion, None
        log_proc = _run(
            runner,
            ["gh", "api", f"repos/{{owner}}/{{repo}}/actions/jobs/{job_id}/logs"],
            repo_root,
            deadline=deadline,
        )
        if log_proc is None:
            return conclusion, None
        failed |= failing_tests(log_proc.stdout or "")
    # The deadline may have expired while the final failed-job log was being
    # fetched or parsed, or while parsing a jobs listing with no failed jobs
    # (the loop above never runs then); fail safe instead of returning a
    # set that was completed after the budget ran out.
    if monotonic() >= deadline:
        return conclusion, None
    return conclusion, failed


# --- Per-merge rerun state in SQLite (#1026, part 2 of #1022) -------------
#
# One row per merge SHA. ``claim_rerun`` inserts with INSERT OR IGNORE, so the
# primary key makes the claim atomic: exactly one caller ever gets True.
# ``pending`` lists undecided rows for the guard; ``record_decision`` moves a
# pending row to its terminal state exactly once. ``mark_post_failed`` (#1040)
# flags a pending row whose rerun POST is known to have failed, so the guard
# reverts on the next tick instead of waiting out the rerun timeout.

STATE_PENDING = "pending"
DECISION_STATES = ("reverted", "kept_flaky")
ALL_STATES = (STATE_PENDING, *DECISION_STATES)

# Concurrent claimers (separate connections, e.g. one per thread) wait for the
# writer lock instead of failing with "database is locked".
_BUSY_TIMEOUT_MS = 5000


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create ``main_ci_reruns`` if missing; called from run_store.init_db.

    ``CREATE TABLE IF NOT EXISTS`` never adds columns, so the ``post_failed``
    column (#1040) is added to an older table with ``ALTER TABLE``, like the
    other run-store migrations.
    """
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS main_ci_reruns (
            merge_sha TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            rerun_requested_at TEXT NOT NULL,
            -- JSON array of the failing "tests/...::..." ids of the first run.
            first_failed TEXT NOT NULL,
            -- 1 when the rerun POST is known to have failed, so the next tick
            -- reverts at once instead of waiting for an attempt 2 that will
            -- never exist (#1040).
            post_failed INTEGER NOT NULL DEFAULT 0,
            state TEXT NOT NULL DEFAULT 'pending'
                CHECK (state IN ('pending', 'reverted', 'kept_flaky')),
            decided_at TEXT NULL
        );
        """
    )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(main_ci_reruns)")}
    if "post_failed" not in columns:
        conn.execute(
            "ALTER TABLE main_ci_reruns ADD COLUMN post_failed INTEGER NOT NULL DEFAULT 0"
        )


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


def mark_post_failed(conn: sqlite3.Connection, merge_sha: str) -> bool:
    """Record that the rerun POST for *merge_sha* is known to have failed.

    Only a ``pending`` row is marked, so the flag is set at most once and
    never on an already-decided row; :func:`main_guard.process_pending` then
    reverts the merge on the next tick instead of waiting out the rerun
    timeout (#1040). False when no pending row exists for *merge_sha*.
    """
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    with conn:
        cursor = conn.execute(
            "UPDATE main_ci_reruns SET post_failed = 1 "
            "WHERE merge_sha = ? AND state = 'pending'",
            (merge_sha,),
        )
    return cursor.rowcount == 1


def pending(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Rows still undecided (``state = 'pending'``), oldest claim first.

    ``first_failed`` is parsed back into a set of test ids, ready for
    :func:`decide`; ``post_failed`` says the rerun POST never went out.
    """
    cursor = conn.execute(
        "SELECT merge_sha, run_id, rerun_requested_at, first_failed, post_failed "
        "FROM main_ci_reruns WHERE state = 'pending' "
        "ORDER BY rerun_requested_at, merge_sha"
    )
    return [
        {
            "merge_sha": merge_sha,
            "run_id": run_id,
            "rerun_requested_at": requested_at,
            "first_failed": set(json.loads(first_failed_json)),
            "post_failed": bool(post_failed),
        }
        for merge_sha, run_id, requested_at, first_failed_json, post_failed
        in cursor.fetchall()
    ]


def set_decision(conn: sqlite3.Connection, merge_sha: str, state: str) -> bool:
    """Update the row without managing a transaction; False if not pending.

    Only a ``pending`` row is updated, so a decision is recorded exactly once
    and a later (possibly conflicting) call cannot overwrite it. Callers that
    need the decision and another write (e.g. the flaky activity event) to
    commit together wrap this in their own ``with conn:`` block.
    """
    if state not in DECISION_STATES:
        raise ValueError(f"unknown rerun decision: {state!r}")
    cursor = conn.execute(
        "UPDATE main_ci_reruns SET state = ?, decided_at = ? "
        "WHERE merge_sha = ? AND state = 'pending'",
        (state, _utcnow(), merge_sha),
    )
    return cursor.rowcount == 1


def record_decision(conn: sqlite3.Connection, merge_sha: str, state: str) -> bool:
    """Store the outcome for *merge_sha* in its own transaction."""
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    with conn:
        return set_decision(conn, merge_sha, state)


def claimed_shas(conn: sqlite3.Connection) -> set[str]:
    """Every merge SHA with a rerun row, in any state.

    The guard's rerun path is authoritative for these merges: the legacy
    tip check must not revert one whose rerun is waiting or was kept flaky.
    """
    cursor = conn.execute("SELECT merge_sha FROM main_ci_reruns")
    return {str(row[0]) for row in cursor.fetchall()}
