"""Take back a Nexus merge that turned main red (#410, #1027).

When the tip of main is a Nexus merge (``Nexus-Experiment:`` trailer) whose CI
failed, the guard no longer reverts immediately: it claims a once-only rerun
row in the run_store SQLite database (:mod:`modules.main_ci_rerun`) and POSTs
``rerun-failed-jobs`` for the failed run, returning without reverting. On every
tick each pending row is revisited - whether or not its merge is still the tip:
attempt 2 of the run and its failed job logs are fetched, :func:`decide` picks
``wait``/``keep_flaky``/``revert``, and a ``revert`` goes through the existing
``_revert`` (still only when that merge is the tip; if main moved on, the owner
is told instead). Missing logs, a failed rerun POST, or a pending row older
than two hours decide ``revert`` (fail safe). A ``keep_flaky`` decision writes a
``flaky_main_ci`` activity event naming the tests.

``reverted`` is stored only after the revert has landed (or when main has
moved on and the owner is told instead), so a failed revert keeps the row
pending and is retried on the next tick; a failed rerun POST flags the row
``revert_due`` for the same reason. When the tip of main cannot be looked up,
revert decisions are deferred to the next tick. Database errors never escape
:func:`guard_main`: it falls back to the immediate revert below.

The revert itself goes through a pull request (branch ``nexus/revert-<sha>``,
PR, squash merge), never a direct push, so main can be protected by a ruleset
that requires pull requests. Without a database connection the guard keeps its
original behavior: a red Nexus merge at the tip is reverted right away.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from modules.main_ci_rerun import (
    Decision,
    claim_rerun,
    decide,
    ensure_schema,
    failing_tests,
    mark_revert_due,
    pending,
    record_decision,
)
from modules.run_store import insert_activity

logger = logging.getLogger(__name__)

NEXUS_TRAILER = "Nexus-Experiment:"
_WORKFLOW = "tests.yml"
# A pending rerun row older than this is decided as revert (fail safe).
_PENDING_TIMEOUT = timedelta(hours=2)

Runner = Callable[..., subprocess.CompletedProcess]

_LOOKUP_ERRORS = (RuntimeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError)


def _run(runner: Runner, argv: list[str], cwd: str) -> subprocess.CompletedProcess:
    return runner(argv, cwd=cwd, capture_output=True, text=True, timeout=120, check=False)


def _gh_json(runner: Runner, repo_root: str, path: str) -> Any:
    proc = _run(runner, ["gh", "api", path], repo_root)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:300] or "gh api failed")
    return json.loads(proc.stdout or "null")


def _gh_text(runner: Runner, repo_root: str, path: str) -> str:
    proc = _run(runner, ["gh", "api", path], repo_root)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:300] or "gh api failed")
    return proc.stdout or ""


def _failed_tests_of_run(
    runner: Runner, repo_root: str, run_id: int | str, attempt: int | None = None
) -> set[str]:
    """Union of the ``FAILED tests/...`` ids in the failed jobs' logs of a run."""
    base = f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}"
    if attempt is None:
        jobs_path = f"{base}/jobs?filter=failed&per_page=100"
    else:
        jobs_path = f"{base}/attempts/{attempt}/jobs?filter=failed&per_page=100"
    jobs = _gh_json(runner, repo_root, jobs_path).get("jobs") or []
    failed: set[str] = set()
    for job in jobs:
        log = _gh_text(runner, repo_root, f"repos/{{owner}}/{{repo}}/actions/jobs/{job['id']}/logs")
        failed |= failing_tests(log)
    return failed


def _rerun_outcome(
    runner: Runner, repo_root: str, run_id: int | str
) -> tuple[str | None, set[str] | None]:
    """(conclusion, failed tests) of attempt 2; conclusion None while running.

    A missing attempt 2 means the rerun has not started yet -> wait. A failed
    attempt whose logs cannot be fetched yields ``rerun_failed=None``, which
    :func:`decide` turns into a fail-safe ``revert``.
    """
    try:
        attempt = _gh_json(runner, repo_root, f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/attempts/2")
    except _LOOKUP_ERRORS as exc:
        logger.info("main guard: run %s has no attempt 2 yet: %s", run_id, exc)
        return None, None
    if not isinstance(attempt, dict) or attempt.get("status") != "completed":
        return None, None
    conclusion = attempt.get("conclusion")
    if conclusion != "failure":
        return conclusion, None
    try:
        rerun_failed = _failed_tests_of_run(runner, repo_root, run_id, attempt=2)
    except _LOOKUP_ERRORS as exc:
        logger.warning("main guard: run %s attempt 2 logs missing: %s", run_id, exc)
        return conclusion, None
    return conclusion, rerun_failed


def _post_rerun_failed_jobs(runner: Runner, repo_root: str, run_id: int | str) -> bool:
    try:
        proc = _run(
            runner,
            ["gh", "api", "-X", "POST",
             f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/rerun-failed-jobs"],
            repo_root,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("main guard: rerun-failed-jobs POST failed: %s", exc)
        return False
    if proc.returncode != 0:
        logger.warning("main guard: rerun-failed-jobs POST failed: %s", proc.stderr.strip()[:300])
        return False
    return True


def _pending_timed_out(requested_at: str) -> bool:
    try:
        claimed = datetime.fromisoformat(requested_at)
    except ValueError:
        return True
    if claimed.tzinfo is None:
        claimed = claimed.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - claimed > _PENDING_TIMEOUT


def _tip(runner: Runner, repo_root: str) -> tuple[str, str] | None:
    """(sha, message) of the tip of main, or None when it cannot be determined."""
    try:
        head = _gh_json(runner, repo_root, "repos/{owner}/{repo}/commits/main")
        return str(head["sha"]), str(head["commit"]["message"])
    except _LOOKUP_ERRORS as exc:
        logger.warning("main guard: lookup failed: %s", exc)
        return None


def _record_reverted(conn: sqlite3.Connection, sha: str) -> None:
    """Store ``reverted`` after the fact; a DB error only delays it to the next tick.

    The row then stays pending; the next tick sees the revert commit at the tip
    (or main moved on) and records the decision without reverting again.
    """
    try:
        record_decision(conn, sha, "reverted")
    except sqlite3.Error as exc:
        logger.warning("main guard: could not record revert of %s: %s", sha[:8], exc)


def guard_main(
    repo_root: str, runner: Runner = subprocess.run, conn: sqlite3.Connection | None = None
) -> str | None:
    """Revisit pending main-CI reruns; rerun or revert a red Nexus merge at the tip.

    Returns a message for the owner, or None; never raises for lookup or
    database errors. With *conn* (run_store database) a red Nexus merge at the
    tip is claimed once and rerun instead of reverted; without *conn*, or when
    the database fails, the original immediate revert runs (fail safe).
    """
    messages: list[str] = []
    tip = _tip(runner, repo_root)
    # Merges a revert was attempted for this tick: never twice in one tick.
    attempted: set[str] = set()

    if conn is not None:
        try:
            ensure_schema(conn)
            messages.extend(_revisit_pending(repo_root, runner, conn, tip, attempted))
        except sqlite3.Error as exc:
            logger.warning("main guard: rerun database unavailable, reverting directly: %s", exc)
            conn = None

    if tip is None:
        return "\n".join(messages) if messages else None
    sha, message = tip
    if NEXUS_TRAILER not in message or sha in attempted:
        return "\n".join(messages) if messages else None
    try:
        runs = _gh_json(
            runner, repo_root,
            f"repos/{{owner}}/{{repo}}/actions/workflows/{_WORKFLOW}/runs?head_sha={sha}&per_page=5",
        ).get("workflow_runs") or []
    except (*_LOOKUP_ERRORS, AttributeError) as exc:
        logger.warning("main guard: lookup failed: %s", exc)
        runs = []
    completed = [r for r in runs if r.get("head_sha") == sha and r.get("status") == "completed"]
    failed = [r for r in completed if r.get("conclusion") == "failure"]
    if failed:
        messages.extend(_handle_red_tip(repo_root, runner, conn, sha, message, failed[0]))
    return "\n".join(messages) if messages else None


def _handle_red_tip(
    repo_root: str,
    runner: Runner,
    conn: sqlite3.Connection | None,
    sha: str,
    message: str,
    run: dict[str, Any],
) -> list[str]:
    run_id = run.get("id", "")
    if conn is None:
        return [_revert_tip(runner, repo_root, sha, message)[1]]
    first_failed = _first_failed(runner, repo_root, run_id)
    try:
        claimed = claim_rerun(conn, sha, run_id, first_failed)
    except sqlite3.Error as exc:
        logger.warning("main guard: rerun claim failed, reverting directly: %s", exc)
        return [_revert_tip(runner, repo_root, sha, message)[1]]
    if not claimed:
        # A rerun row already exists for this merge; _revisit_pending has
        # just decided it (or left it pending).
        return []
    if _post_rerun_failed_jobs(runner, repo_root, run_id):
        title = message.splitlines()[0][:120]
        return [
            f"Requested a rerun of the failed CI jobs for Nexus merge {sha[:8]} "
            f"({title}); reverting only if the rerun fails the same tests again"
        ]
    # Fail safe: the rerun could not be requested -> revert. The row stays
    # pending (flagged revert_due) until the revert succeeds, so a failed
    # revert is retried on the next tick.
    try:
        mark_revert_due(conn, sha)
    except sqlite3.Error as exc:
        logger.warning("main guard: could not flag %s revert_due: %s", sha[:8], exc)
    ok, text = _revert_tip(runner, repo_root, sha, message)
    if ok:
        _record_reverted(conn, sha)
    return [text]


def _first_failed(runner: Runner, repo_root: str, run_id: int | str) -> set[str]:
    """Failing tests of the first (failed) run; empty when the logs are missing."""
    try:
        return _failed_tests_of_run(runner, repo_root, run_id)
    except (*_LOOKUP_ERRORS, AttributeError) as exc:
        logger.warning("main guard: run %s first-run logs missing: %s", run_id, exc)
        return set()


def _revisit_pending(
    repo_root: str,
    runner: Runner,
    conn: sqlite3.Connection,
    tip: tuple[str, str] | None,
    attempted: set[str],
) -> list[str]:
    """Decide every pending rerun row, whether or not its merge is still the tip.

    ``sqlite3.Error`` from :func:`pending` propagates to :func:`guard_main`;
    errors while deciding one row only skip that row (it stays pending).
    """
    messages: list[str] = []
    for row in pending(conn):
        try:
            messages.extend(_decide_pending_row(repo_root, runner, conn, row, tip, attempted))
        except (*_LOOKUP_ERRORS, AttributeError, sqlite3.Error) as exc:
            logger.warning("main guard: pending row %s: %s", row["merge_sha"][:8], exc)
    return messages


def _decide_pending_row(
    repo_root: str,
    runner: Runner,
    conn: sqlite3.Connection,
    row: dict[str, Any],
    tip: tuple[str, str] | None,
    attempted: set[str],
) -> list[str]:
    sha = row["merge_sha"]
    run_id = row["run_id"]
    first_failed = row["first_failed"]
    if row.get("revert_due") or _pending_timed_out(row["rerun_requested_at"]):
        decision: Decision = "revert"
    else:
        conclusion, rerun_failed = _rerun_outcome(runner, repo_root, run_id)
        decision = decide(first_failed, conclusion, rerun_failed)
    if decision == "wait":
        return []
    names = ", ".join(sorted(first_failed)) or "unknown tests"
    if decision == "keep_flaky":
        # One transaction: the activity row and the decision commit together
        # (record_decision's ``with conn`` commits both). Any error rolls the
        # activity row back explicitly, so a later commit on this connection
        # cannot persist it without the decision (the row stays pending).
        try:
            insert_activity(
                conn,
                timestamp=datetime.now(timezone.utc).isoformat(),
                entity_type="merge",
                entity_id=sha,
                event="flaky_main_ci",
                from_status="pending",
                to_status="kept_flaky",
                message=f"kept flaky main CI for merge {sha[:8]}; failing tests: {names}",
            )
            recorded = record_decision(conn, sha, "kept_flaky")
        except BaseException:
            conn.rollback()
            raise
        if not recorded:
            return []
        return [f"Kept Nexus merge {sha[:8]}: the CI rerun did not reproduce the failure ({names})"]

    # decision == "revert"
    if tip is None:
        # Nobody knows where main is: the merge may still be the red tip.
        # Leave the row pending and decide on the next tick.
        logger.warning("main guard: tip of main unknown; revert of %s deferred", sha[:8])
        return []
    tip_sha, tip_message = tip
    if tip_sha == sha:
        attempted.add(sha)
        ok, text = _revert_tip(runner, repo_root, sha, tip_message)
        if ok:
            _record_reverted(conn, sha)
        # else: stays pending, the revert is retried on the next tick.
        return [text]
    if f"Revert Nexus merge {sha[:8]}" in tip_message:
        # An earlier tick reverted it but could not store the decision.
        _record_reverted(conn, sha)
        return [f"Nexus merge {sha[:8]} was already reverted; recorded the decision"]
    record_decision(conn, sha, "reverted")
    return [
        f"Nexus merge {sha[:8]} still fails CI ({names}) but main has moved on; "
        "reported to the owner instead of reverting"
    ]


def _revert_tip(runner: Runner, repo_root: str, sha: str, message: str) -> tuple[bool, str]:
    """Revert the Nexus merge *sha* at the tip of main and reopen its issue.

    Returns (success, message for the owner).
    """
    title = message.splitlines()[0][:120]
    if not _revert(runner, repo_root, sha, title):
        return False, f"main is red after Nexus merge {sha[:8]} ({title}); the automatic revert failed"
    issue = re.search(r"\bCloses #(\d+)", message)
    if issue:
        number = issue.group(1)
        try:
            _run(runner, ["gh", "issue", "reopen", number], repo_root)
            _run(runner, ["gh", "issue", "comment", number, "--body",
                          f"Reopened: merging this ({sha[:8]}) turned CI on main red, so it was reverted automatically."],
                 repo_root)
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("main guard: reopening issue #%s failed: %s", number, exc)
    return True, f"Reverted Nexus merge {sha[:8]} ({title}): CI on main failed after it"


def _revert(runner: Runner, repo_root: str, sha: str, title: str = "") -> bool:
    """Revert *sha* on top of origin/main and land it through a pull request."""
    branch = f"nexus/revert-{sha[:8]}"
    pr_title = f"Revert Nexus merge {sha[:8]}: {title}"[:200]
    pr_body = (
        f"Automatic revert by the main guard: CI on main failed after Nexus merge {sha}. "
        "Opened as a pull request because main only accepts pull requests."
    )
    with tempfile.TemporaryDirectory(prefix="nexus-revert-") as scratch:
        worktree = f"{scratch}/main"
        steps = [
            (["git", "fetch", "origin", "main"], repo_root),
            (["git", "worktree", "add", "--detach", worktree, "origin/main"], repo_root),
            (["git", "revert", "--no-edit", sha], worktree),
            # Our own branch: a leftover from an earlier failed attempt is replaced.
            (["git", "push", "--force", "origin", f"HEAD:refs/heads/{branch}"], worktree),
            (["gh", "pr", "create", "--base", "main", "--head", branch,
              "--title", pr_title, "--body", pr_body], repo_root),
            (["gh", "pr", "merge", branch, "--squash", "--delete-branch"], repo_root),
        ]
        ok = True
        for argv, cwd in steps:
            try:
                proc = _run(runner, argv, cwd)
            except (OSError, subprocess.SubprocessError) as exc:
                logger.warning("main guard: %s failed: %s", " ".join(argv[:3]), exc)
                ok = False
                break
            if proc.returncode != 0:
                logger.warning("main guard: %s failed: %s", " ".join(argv[:3]), proc.stderr.strip()[:300])
                ok = False
                break
        try:
            _run(runner, ["git", "worktree", "remove", "--force", worktree], repo_root)
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("main guard: worktree cleanup failed: %s", exc)
        return ok


__all__ = ["guard_main", "NEXUS_TRAILER"]
