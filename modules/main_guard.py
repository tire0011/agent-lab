"""Take back a Nexus merge that turned main red: when the tip of main is a Nexus
merge (``Nexus-Experiment:`` trailer) whose CI failed, revert it, reopen its issue,
and let the tick report it - a merge that broke main must not stay while later
experiments build on it (#410). Only Nexus's own merge at the tip is reverted; a
human commit, or a Nexus merge something else already built on, is reported, not
undone.

The revert goes through a pull request (branch ``nexus/revert-<sha>``, PR,
squash merge), never a direct push, so main can be protected by a ruleset that
requires pull requests.

Every tick also revisits pending main-CI rerun rows (``main_ci_reruns``,
claimed in #1026): the second attempt of the failed run is fetched (#1032),
:func:`modules.main_ci_rerun.decide` picks wait/keep_flaky/revert, and the
outcome is recorded once. When the tick passes its run-store connection,
a red Nexus tip that is not claimed yet is claimed and its failed run is
POSTed for a rerun instead of reverting at once (#1034); the pending row is
what :func:`process_pending` decides on later ticks. When that POST fails
and the immediate ``reverted`` write fails too, the row is marked
``post_failed`` so the next tick retries the revert at once instead of
waiting out the rerun timeout (#1040).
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

logger = logging.getLogger(__name__)

NEXUS_TRAILER = "Nexus-Experiment:"
_WORKFLOW = "tests.yml"
# A rerun that still has not finished after this long is treated as a real
# failure and the merge is reverted instead of waiting forever.
_RERUN_TIMEOUT = timedelta(hours=2)

Runner = Callable[..., subprocess.CompletedProcess]


def _run(runner: Runner, argv: list[str], cwd: str) -> subprocess.CompletedProcess:
    return runner(argv, cwd=cwd, capture_output=True, text=True, timeout=120, check=False)


def _gh_json(runner: Runner, repo_root: str, path: str) -> Any:
    proc = _run(runner, ["gh", "api", path], repo_root)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:300] or "gh api failed")
    return json.loads(proc.stdout or "null")


def guard_main(
    repo_root: str,
    runner: Runner = subprocess.run,
    conn: sqlite3.Connection | None = None,
) -> str | None:
    """Revisit pending rerun rows (when *conn* is given), then handle a red
    Nexus merge at the tip of main; a message for the owner, or None.

    With *conn*, an unclaimed red tip is claimed and its failed run is rerun
    instead of reverted at once (#1034); the rerun path is authoritative for
    every claimed merge, so the legacy tip check never reverts a SHA that has
    a ``main_ci_reruns`` row. Without *conn*, a red tip is reverted at once.
    """
    from modules import main_ci_rerun

    messages: list[str] = []
    skip: set[str] = set()
    if conn is not None:
        messages.extend(process_pending(conn, runner, repo_root))
        try:
            skip = main_ci_rerun.claimed_shas(conn)
        except sqlite3.Error as exc:
            logger.warning("main guard: claimed rerun rows unreadable: %s", exc)
    message = _guard_tip(runner, repo_root, skip, conn)
    if message:
        messages.append(message)
    return "\n".join(messages) if messages else None


def _guard_tip(
    runner: Runner,
    repo_root: str,
    skip: set[str] | None = None,
    conn: sqlite3.Connection | None = None,
) -> str | None:
    try:
        head = _gh_json(runner, repo_root, "repos/{owner}/{repo}/commits/main")
        sha = str(head["sha"])
        message = str(head["commit"]["message"])
        if NEXUS_TRAILER not in message:
            return None
        if skip and sha in skip:
            return None
        runs = _gh_json(
            runner, repo_root,
            f"repos/{{owner}}/{{repo}}/actions/workflows/{_WORKFLOW}/runs?branch=main&head_sha={sha}&per_page=5",
        ).get("workflow_runs") or []
    except (RuntimeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        logger.warning("main guard: lookup failed: %s", exc)
        return None
    # 2026-12-18: a red run on an experiment branch at main's sha
    # (nexus/1109-...) reverted the good #1104; only runs on main count.
    completed = [
        r for r in runs
        if r.get("head_sha") == sha and r.get("status") == "completed"
        and str(r.get("head_branch") or "main") == "main"
    ]
    failed = [r for r in completed if r.get("conclusion") == "failure"]
    if not failed:
        return None

    if conn is not None:
        try:
            return _claim_and_rerun(conn, runner, repo_root, sha, message, failed[0])
        except sqlite3.Error as exc:
            logger.warning("main guard: rerun state write for %s failed: %s", sha[:8], exc)
            return (f"main is red after Nexus merge {sha[:8]}; "
                    "the automatic revert was deferred because the rerun state write failed")

    title = message.splitlines()[0][:120]
    if not _revert(runner, repo_root, sha, title):
        return f"main is red after Nexus merge {sha[:8]} ({title}); the automatic revert failed"
    _reopen_issue(runner, repo_root, message, sha)
    return f"Reverted Nexus merge {sha[:8]} ({title}): CI on main failed after it"


def _claim_and_rerun(
    conn: sqlite3.Connection,
    runner: Runner,
    repo_root: str,
    sha: str,
    message: str,
    failed_run: dict[str, Any],
) -> str | None:
    """Claim the rerun of a red Nexus tip and POST it instead of reverting at
    once (#1034); a message for the owner, or None while the rerun decides.

    The claim is atomic: a row that already exists means another caller owns
    the merge, so this returns None and :func:`process_pending` handles the
    row. A successful POST leaves the pending row to later ticks; a failed
    POST records the decision and reverts at once (fail safe). When that
    decision write fails too, the row is marked ``post_failed`` so the next
    tick retries the revert at once instead of waiting out the rerun
    timeout (#1040).
    """
    from modules import main_ci_rerun

    run_id = failed_run.get("id")
    conclusion, failed = main_ci_rerun.fetch_attempt(runner, repo_root, run_id, attempt=1)
    if failed is None:
        # Fail safe is preserved - decide() reverts on any attempt-2 failure
        # when first_failed is empty - but flaky detection is lost, so make
        # the missing data visible in the log (#1040).
        logger.warning(
            "main guard: failing tests of run %s attempt 1 unreadable (%s); "
            "claiming %s with an empty first_failed set, so any attempt-2 "
            "failure will revert",
            run_id,
            "attempt missing or unreadable" if conclusion is None else f"conclusion={conclusion}",
            sha[:8],
        )
    if not main_ci_rerun.claim_rerun(conn, sha, run_id, failed or set()):
        return None
    if main_ci_rerun.request_rerun(runner, repo_root, run_id):
        return None
    # Only the caller that commits the pending-to-reverted transition may
    # start the immediate revert. A failed transaction leaves recovery to
    # process_pending - but marks the POST as failed, so the next tick reverts
    # at once rather than waiting for an attempt 2 that will never exist.
    try:
        recorded = main_ci_rerun.record_decision(conn, sha, "reverted")
    except sqlite3.Error:
        _mark_post_failed(conn, sha)
        raise
    if not recorded:
        _mark_post_failed(conn, sha)
        return None
    title = message.splitlines()[0][:120]
    if not _revert(runner, repo_root, sha, title):
        return f"main is red after Nexus merge {sha[:8]} ({title}); the automatic revert failed"
    _reopen_issue(runner, repo_root, message, sha, conn)
    return (f"Reverted Nexus merge {sha[:8]} ({title}): CI on main failed after it "
            "and its rerun could not be requested")


def _mark_post_failed(conn: sqlite3.Connection, sha: str) -> None:
    """Best-effort note that the rerun POST for *sha* is known to have failed.

    The mark lets the next tick's :func:`process_pending` revert at once
    instead of waiting out the rerun timeout (#1040). A failed mark is
    logged, never raised: the row then simply stays pending and the timeout
    path remains as the fallback.
    """
    from modules import main_ci_rerun

    try:
        main_ci_rerun.mark_post_failed(conn, sha)
    except sqlite3.Error as exc:
        logger.warning(
            "main guard: marking the failed rerun POST for %s failed: %s", sha[:8], exc
        )


def _reopen_issue(runner: Runner, repo_root: str, message: str, sha: str,
                  conn: sqlite3.Connection | None = None) -> None:
    """Reopen the issue the merge closed and leave a comment, as the tick does.

    Best effort: a failed reopen or comment is logged, never raised - the
    caller has already recorded the revert and must not lose its message.
    With *conn*, the issue's adopted experiment is marked failed as well
    (:func:`_mark_adoption_reverted`), so the reopened issue can be picked again.
    """
    try:
        issue = re.search(r"\bCloses #(\d+)", message)
        if issue:
            number = issue.group(1)
            _run(runner, ["gh", "issue", "reopen", number], repo_root)
            _run(runner, ["gh", "issue", "comment", number, "--body",
                          f"Reopened: merging this ({sha[:8]}) turned CI on main red, so it was reverted automatically."],
                 repo_root)
            if conn is not None:
                _mark_adoption_reverted(conn, int(number), sha)
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        logger.warning("main guard: reopening the issue for %s failed: %s", sha[:8], exc)


def _mark_adoption_reverted(conn: sqlite3.Connection, issue_number: int, sha: str) -> None:
    """Mark the issue's newest adopted experiment as failed after its revert.

    2026-12-14: reopened issues (#698, #794, #926, #974, #1004, #1008) were
    never picked again - their experiment still counted as a success, which
    blocks an issue for good. A failed adoption is a normal attempt instead.
    Best effort: a database error is logged, never raised.
    """
    try:
        with conn:
            conn.execute(
                """
                UPDATE experiment_adoptions SET status = 'failed', reason = ?
                WHERE rowid = (
                    SELECT a.rowid FROM experiment_adoptions a
                    JOIN github_experiment_links l ON l.experiment_id = a.experiment_id
                    WHERE l.issue_number = ? AND a.status = 'adopted'
                    ORDER BY a.rowid DESC LIMIT 1
                )
                """,
                (f"Reverted after merge: CI on main was red at {sha[:8]}", issue_number),
            )
    except sqlite3.Error as exc:
        logger.warning("main guard: marking the reverted adoption of #%s failed: %s", issue_number, exc)


def process_pending(
    conn: sqlite3.Connection,
    runner: Runner,
    repo_root: str,
    now: datetime | None = None,
) -> list[str]:
    """Revisit every pending main-CI rerun row; messages for the owner.

    For each row the second attempt is fetched and decided on (#1032); a
    row still undecided after two hours is treated as a real failure. A tip
    lookup or SQLite error is logged and leaves the row pending - the tick
    must never crash on one row.
    """
    from modules import main_ci_rerun

    now = now or datetime.now(timezone.utc)
    messages: list[str] = []
    try:
        rows = main_ci_rerun.pending(conn)
    except sqlite3.Error as exc:
        logger.warning("main guard: pending rerun rows unreadable: %s", exc)
        return messages
    for row in rows:
        try:
            _process_row(main_ci_rerun, conn, runner, repo_root, row, now, messages)
        except (RuntimeError, KeyError, TypeError, ValueError, OSError,
                subprocess.SubprocessError, sqlite3.Error) as exc:
            logger.warning("main guard: rerun row %s left pending: %s", row.get("merge_sha"), exc)
    return messages


def _process_row(
    rerun: Any,
    conn: sqlite3.Connection,
    runner: Runner,
    repo_root: str,
    row: dict[str, Any],
    now: datetime,
    messages: list[str],
) -> None:
    sha = str(row["merge_sha"])
    if row.get("post_failed"):
        # The rerun POST is known to have failed (#1040): no attempt 2 will
        # ever exist, so revert now instead of waiting out the timeout. The
        # tip check below still applies - a non-tip commit is never reverted.
        failed = None
        decision = "revert"
    else:
        conclusion, failed = rerun.fetch_attempt(runner, repo_root, row["run_id"], attempt=2)
        decision = rerun.decide(row["first_failed"], conclusion, failed)
        if decision == "wait" and _timed_out(str(row["rerun_requested_at"]), now):
            decision = "revert"
    if decision == "wait":
        return
    if decision == "keep_flaky":
        _record_flaky(conn, sha, row["first_failed"], failed, now)
        return
    head = _gh_json(runner, repo_root, "repos/{owner}/{repo}/commits/main")
    tip_sha = str(head["sha"])
    head_message = str(head["commit"]["message"])
    if tip_sha != sha:
        # Never revert a non-tip commit. The owner message goes into the
        # returned list first, so the row is finalized only once the report is
        # on its way; a failed record leaves the row pending.
        messages.append(
            f"main advanced past Nexus merge {sha[:8]} while its CI rerun was pending; "
            "not reverting a commit that is no longer the tip"
        )
        rerun.record_decision(conn, sha, "reverted")
        return
    title = head_message.splitlines()[0][:120]
    if not _revert(runner, repo_root, sha, title):
        messages.append(
            f"main is red after Nexus merge {sha[:8]} ({title}); the automatic revert failed"
        )
        return
    # The report goes into the returned list first, then the issue is
    # reopened, then the row is finalized: a SQLite failure in record_decision
    # neither costs the issue its reopen nor swallows the report, and the
    # row staying pending lets the next tick's advanced-tip branch converge.
    messages.append(f"Reverted Nexus merge {sha[:8]} ({title}): CI on main failed after it")
    _reopen_issue(runner, repo_root, head_message, sha, conn)
    rerun.record_decision(conn, sha, "reverted")


def _timed_out(requested_at: str, now: datetime) -> bool:
    try:
        requested = datetime.fromisoformat(requested_at)
    except ValueError:
        return False
    if requested.tzinfo is None:
        requested = requested.replace(tzinfo=timezone.utc)
    return now - requested > _RERUN_TIMEOUT


def _record_flaky(
    conn: sqlite3.Connection,
    sha: str,
    first_failed: set[str],
    rerun_failed: set[str] | None,
    now: datetime,
) -> None:
    """Log the flaky event and record ``kept_flaky`` in one transaction.

    Committing both together means a failed state update leaves neither
    write behind, so the next tick cannot insert the same event twice.
    """
    from modules import main_ci_rerun
    from modules.run_store import insert_activity

    first = ", ".join(sorted(first_failed)) or "none"
    rerun = ", ".join(sorted(rerun_failed or set())) or "none"
    conn.execute("PRAGMA busy_timeout = 5000")
    with conn:
        insert_activity(
            conn,
            timestamp=now.isoformat(),
            entity_type="main_ci_rerun",
            entity_id=sha,
            event="flaky_main_ci",
            message=f"first run failed: {first}; rerun failed: {rerun}; kept as flaky",
        )
        main_ci_rerun.set_decision(conn, sha, "kept_flaky")


def _fetched_tip(runner: Runner, repo_root: str) -> str | None:
    """SHA of origin/main after a fresh fetch, or None if it cannot be read."""
    proc = _run(runner, ["git", "fetch", "origin", "main"], repo_root)
    if proc.returncode != 0:
        return None
    proc = _run(runner, ["git", "rev-parse", "origin/main"], repo_root)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _revert(runner: Runner, repo_root: str, sha: str, title: str = "") -> bool:
    """Revert *sha* on top of origin/main and land it through a pull request.

    The revert only proceeds while the fetched origin/main is still *sha*:
    the tip is verified after the fetch and again right before the PR merge,
    so a push that lands in between can never be reverted by mistake.
    """
    branch = f"nexus/revert-{sha[:8]}"
    pr_title = f"Revert Nexus merge {sha[:8]}: {title}"[:200]
    pr_body = (
        f"Automatic revert by the main guard: CI on main failed after Nexus merge {sha}. "
        "Opened as a pull request because main only accepts pull requests."
    )
    try:
        # A previous tick may have created the PR but failed to merge it; reusing it
        # avoids GitHub rejecting a second open PR for the same branch.
        listed = _run(runner, ["gh", "pr", "list", "--head", branch, "--state", "open", "--json", "number"],
                      repo_root)
        if listed.returncode != 0:
            logger.warning("main guard: gh pr list failed: %s", listed.stderr.strip()[:300])
            return False
        try:
            open_prs = json.loads(listed.stdout or "[]")
        except ValueError:
            logger.warning("main guard: gh pr list returned unreadable output")
            return False
        with tempfile.TemporaryDirectory(prefix="nexus-revert-") as scratch:
            # A unique worktree name (#1115): a fixed name like "main" made git
            # number the admin directories (main, main1, ...), and an
            # interrupted remove left a stale entry whose HEAD broke every
            # later git fetch in the repo.
            worktree = f"{scratch}/nexus-revert-{sha[:8]}"
            try:
                if _fetched_tip(runner, repo_root) != sha:
                    logger.warning(
                        "main guard: origin/main is no longer %s; not reverting a non-tip commit",
                        sha[:8],
                    )
                    return False
                steps = [
                    (["git", "worktree", "add", "--detach", worktree, "origin/main"], repo_root),
                    (["git", "revert", "--no-edit", sha], worktree),
                    # Our own branch: a leftover from an earlier failed attempt is replaced.
                    (["git", "push", "--force", "origin", f"HEAD:refs/heads/{branch}"], worktree),
                ]
                if not open_prs:
                    steps.append((["gh", "pr", "create", "--base", "main", "--head", branch,
                                   "--title", pr_title, "--body", pr_body], repo_root))
                ok = True
                for argv, cwd in steps:
                    proc = _run(runner, argv, cwd)
                    if proc.returncode != 0:
                        logger.warning("main guard: %s failed: %s", " ".join(argv[:3]), proc.stderr.strip()[:300])
                        ok = False
                        break
                if ok and _fetched_tip(runner, repo_root) != sha:
                    # main advanced between the fetch above and the merge:
                    # landing now could revert onto a different tip.
                    logger.warning("main guard: main advanced before the revert merge of %s", sha[:8])
                    ok = False
                if ok:
                    proc = _run(runner, ["gh", "pr", "merge", branch, "--squash", "--delete-branch"], repo_root)
                    if proc.returncode != 0:
                        logger.warning("main guard: gh pr merge failed: %s", proc.stderr.strip()[:300])
                        ok = False
                return ok
            finally:
                _run(runner, ["git", "worktree", "remove", "--force", worktree], repo_root)
                # Prune so an interrupted remove never leaves a stale admin
                # entry whose HEAD breaks later fetches (#1115).
                _run(runner, ["git", "worktree", "prune"], repo_root)
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        # A raised runner error is an unsuccessful revert, same as a non-zero
        # exit status; the worktree cleanup above still runs.
        logger.warning("main guard: revert of %s raised: %s", sha[:8], exc)
        return False


__all__ = ["guard_main", "process_pending", "NEXUS_TRAILER"]
