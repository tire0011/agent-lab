"""Take back a Nexus merge that turned main red: when the tip of main is a Nexus
merge (``Nexus-Experiment:`` trailer) whose CI failed, revert it, reopen its issue,
and let the tick report it - a merge that broke main must not stay while later
experiments build on it (#410). Only Nexus's own merge at the tip is reverted; a
human commit, or a Nexus merge something else already built on, is reported, not
undone.

#1022: a red main run is not reverted blindly. The failed jobs are re-run once
per merge (``rerun-failed-jobs``) and the re-run is waited for; the merge is
reverted only when the completed re-run fails again with at least one of the
same failing tests (the ``FAILED tests/...`` lines of both attempts' job logs).
When the re-run passes, the merge stays and a durable ``flaky_main_ci`` event
naming the flaky test(s) is recorded in ``activity_log``, so the weekly review
can see which tests are flaky.

Safety rules (review of experiment ab0ed324): a merge is never reverted unless
the completed re-run is confirmed to share at least one failing test with the
original attempt. A missing run id, a failed re-run request, unavailable job
logs, missing original test names, or any lookup error leaves the decision
unresolved and keeps the merge; the decision is persisted per merge SHA in
``main_guard_decisions`` so a later tick (or a retry after a crash) finishes it,
and at most one re-run is ever requested per merge SHA. The tip of main is
re-checked immediately before reverting, so a newer commit that built on the
merge during the wait is never reverted.

The revert goes through a pull request (branch ``nexus/revert-<sha>``, PR,
squash merge), never a direct push, so main can be protected by a ruleset that
requires pull requests.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Callable

from modules.github_work_tracking import failing_test_names
from modules.run_store import DEFAULT_DB_PATH
from modules.run_store.records import insert_activity
from modules.run_store.schema import init_db

logger = logging.getLogger(__name__)

NEXUS_TRAILER = "Nexus-Experiment:"
_WORKFLOW = "tests.yml"
_FAILED_RUN_CONCLUSION = "failure"
_FAILED_JOB_CONCLUSIONS = ("failure", "timed_out")
# #1022: how long the single re-run of the failed jobs is waited for before the
# decision is persisted as pending and left to the next tick.
_RERUN_WAIT_SECONDS = 1500.0
_RERUN_POLL_SECONDS = 30.0
FLAKY_MAIN_CI_EVENT = "flaky_main_ci"
_JOBS_PER_PAGE = 100

Runner = Callable[..., subprocess.CompletedProcess]

# Per-merge-SHA decision store. ``rerun_requested`` is the once-only re-run
# marker for the merge (not for a single workflow run), ``original_tests`` keeps
# the attempt-1 failing test names so a later tick can still log a named
# ``flaky_main_ci`` event when the re-run eventually passes.
_DECISION_TABLE = """
CREATE TABLE IF NOT EXISTS main_guard_decisions (
    sha TEXT PRIMARY KEY,
    run_id INTEGER,
    original_tests TEXT NOT NULL DEFAULT '[]',
    rerun_requested INTEGER NOT NULL DEFAULT 0,
    decided INTEGER NOT NULL DEFAULT 0,
    decision TEXT,
    updated_at TEXT NOT NULL
)
"""


class UnresolvedDecision(Exception):
    """The re-run could not confirm the failure; the merge must be kept."""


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
    *,
    db_path: str | None = None,
    rerun_wait_seconds: float = _RERUN_WAIT_SECONDS,
    rerun_poll_seconds: float = _RERUN_POLL_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> str | None:
    """Revert a red Nexus merge at the tip of main; a message for the owner, or None.

    #1022: the failed CI jobs are re-run once per merge and waited for first; the
    merge is reverted only when the completed re-run fails again with at least
    one of the same failing tests. A re-run that passes keeps the merge and
    records a durable ``flaky_main_ci`` event instead. Any unresolved path keeps
    the merge and is reported, never reverted. *clock* and *sleep* are the
    wait's time source; tests inject a deterministic one so the poll count
    comes from the configured wait, not from wall time.
    """
    db_path = db_path or DEFAULT_DB_PATH
    try:
        head = _gh_json(runner, repo_root, "repos/{owner}/{repo}/commits/main")
        sha = str(head["sha"])
        message = str(head["commit"]["message"])
        if NEXUS_TRAILER not in message:
            return None
        runs = _gh_json(
            runner, repo_root,
            f"repos/{{owner}}/{{repo}}/actions/workflows/{_WORKFLOW}/runs?head_sha={sha}&per_page=10",
        ).get("workflow_runs") or []
    except (RuntimeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        logger.warning("main guard: lookup failed: %s", exc)
        return None
    title = message.splitlines()[0][:120]
    try:
        conn = init_db(db_path)
    except (sqlite3.Error, OSError) as exc:
        logger.warning("main guard: decision store %s unavailable (%s); keeping merge %s", db_path, exc, sha[:8])
        return None
    try:
        conn.execute(_DECISION_TABLE)
        conn.commit()
        action, note = _decide_for_sha(
            conn, runner, repo_root, sha, runs,
            rerun_wait_seconds, rerun_poll_seconds, clock, sleep,
        )
    except UnresolvedDecision as exc:
        logger.warning("main guard: revert decision for merge %s unresolved (%s); keeping the merge", sha[:8], exc)
        return (f"main is red after Nexus merge {sha[:8]} ({title}), but the single CI re-run could "
                f"not confirm the failure ({exc}); the merge is kept")
    except (RuntimeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        logger.warning("main guard: deciding on merge %s failed (%s); keeping the merge", sha[:8], exc)
        return (f"main is red after Nexus merge {sha[:8]} ({title}), but the revert decision failed "
                f"({exc}); the merge is kept")
    finally:
        conn.close()
    if action == "revert":
        return _revert_confirmed_merge(runner, repo_root, sha, message, title, note)
    if action == "unresolved" and note:
        return (f"main is red after Nexus merge {sha[:8]} ({title}), but the re-run did not confirm "
                f"the same failure ({note}); the merge is kept")
    # "keep" and "pending": the merge stays; a pending re-run is persisted and
    # decided by a later tick.
    return None


def _revert_confirmed_merge(
    runner: Runner, repo_root: str, sha: str, message: str, title: str, note: str | None,
) -> str | None:
    """Revert the confirmed merge - but only if it is still the tip of main."""
    try:
        tip = _gh_json(runner, repo_root, "repos/{owner}/{repo}/commits/main")
        tip_sha = str(tip["sha"])
    except (RuntimeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        logger.warning("main guard: could not re-check the tip of main (%s); keeping merge %s", exc, sha[:8])
        return (f"main is red after Nexus merge {sha[:8]} ({title}) and its re-run failed with the same "
                f"test(s), but the tip of main could not be re-checked ({exc}); the merge is kept")
    if tip_sha != sha:
        logger.warning("main guard: tip of main moved from %s to %s; not reverting", sha[:8], tip_sha[:8])
        return (f"main moved on from Nexus merge {sha[:8]} to {tip_sha[:8]} while its CI re-run was "
                "checked; not reverting")
    if not _revert(runner, repo_root, sha, title):
        return f"main is red after Nexus merge {sha[:8]} ({title}); the automatic revert failed"
    issue = re.search(r"\bCloses #(\d+)", message)
    if issue:
        number = issue.group(1)
        _run(runner, ["gh", "issue", "reopen", number], repo_root)
        _run(runner, ["gh", "issue", "comment", number, "--body",
                      f"Reopened: merging this ({sha[:8]}) turned CI on main red, and the single "
                      f"re-run failed with the same test(s), so it was reverted automatically."],
             repo_root)
    detail = f" ({note})" if note else ""
    return f"Reverted Nexus merge {sha[:8]} ({title}): CI on main failed after it and again on the re-run{detail}"


def _decide_for_sha(
    conn: sqlite3.Connection,
    runner: Runner,
    repo_root: str,
    sha: str,
    runs: list[dict[str, Any]],
    wait_seconds: float,
    poll_seconds: float,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> tuple[str, str | None]:
    """Decide what to do about merge *sha*: ("revert"|"keep"|"pending"|"unresolved", note)."""
    stored = _load_decision(conn, sha)
    if stored and stored["decided"]:
        if stored["decision"] == "revert_confirmed":
            return "revert", "confirmed by an earlier tick"
        return "keep", None
    run = None
    run_id = None
    if stored and stored["rerun_requested"] and stored["run_id"] is not None:
        # A re-run was already requested for this merge (possibly on another
        # workflow run of the same SHA): always evaluate the tracked run, never
        # request a second re-run (#1022, review of ab0ed324).
        run_id = int(stored["run_id"])
        run = _gh_json(runner, repo_root, f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}")
    if run is None:
        failed = [r for r in runs if r.get("head_sha") == sha
                  and r.get("status") == "completed"
                  and r.get("conclusion") == _FAILED_RUN_CONCLUSION]
        if not failed:
            if stored and stored["rerun_requested"]:
                return "pending", "the re-run has not finished yet"
            return "keep", None
        run = failed[0]
        rid = run.get("id")
        if rid is None:
            return "unresolved", "the failed CI run has no id"
        run_id = int(rid)
    return _evaluate_run(conn, runner, repo_root, sha, run_id, run, stored,
                         wait_seconds, poll_seconds, clock, sleep)


def _evaluate_run(
    conn: sqlite3.Connection,
    runner: Runner,
    repo_root: str,
    sha: str,
    run_id: int,
    run: dict[str, Any],
    stored: dict[str, Any] | None,
    wait_seconds: float,
    poll_seconds: float,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> tuple[str, str | None]:
    """Evaluate one CI *run* of merge *sha* against the persisted decision."""
    attempt = int(run.get("run_attempt") or 1)
    if attempt < 2:
        if stored and stored["rerun_requested"]:
            # The one re-run for this merge was already requested; wait for
            # this run's second attempt specifically - never accept the
            # original completed attempt as the re-run.
            run = _wait_for_attempt(runner, repo_root, run_id, 2,
                                    wait_seconds, poll_seconds, clock, sleep) or run
        else:
            original = _failing_tests_by_attempt(runner, repo_root, run_id).get(1, [])
            if not original:
                _save_decision(conn, sha, run_id=run_id, original_tests="[]", decided=1, decision="unresolved")
                return "unresolved", "no failing test names in the original run's logs"
            if not _rerun_failed_jobs(runner, repo_root, run_id):
                # The re-run never started; retry on a later tick, never revert.
                _save_decision(conn, sha, run_id=run_id, original_tests=json.dumps(original),
                               rerun_requested=0, decided=0)
                return "unresolved", "the re-run request failed; retried on a later tick"
            _save_decision(conn, sha, run_id=run_id, original_tests=json.dumps(original),
                           rerun_requested=1, decided=0)
            run = _wait_for_attempt(runner, repo_root, run_id, 2,
                                    wait_seconds, poll_seconds, clock, sleep)
        attempt = int((run or {}).get("run_attempt") or 1)
        if run is None or attempt < 2 or str(run.get("status") or "") != "completed":
            # Still running (or never transitioned to attempt 2): persist the
            # pending decision, including the original test names, and let a
            # later tick process the eventual outcome.
            _save_decision(conn, sha, run_id=run_id, rerun_requested=1, decided=0)
            return "pending", "the re-run has not finished yet"
    if str(run.get("status") or "") != "completed":
        return "pending", "the re-run is still in progress"
    tests_by_attempt = _failing_tests_by_attempt(runner, repo_root, run_id)
    # Associate the conclusion with its own attempt's logs, never with another
    # attempt's test names.
    attempt = int(run.get("run_attempt") or 1)
    rerun_tests = tests_by_attempt.get(attempt, [])
    original = _stored_original_tests(stored)
    if not original:
        original = tests_by_attempt.get(1, [])
    if not original:
        _save_decision(conn, sha, run_id=run_id, decided=1, decision="unresolved")
        return "unresolved", "the original attempt's failing tests are unavailable"
    conclusion = str(run.get("conclusion") or "")
    if conclusion == "success":
        _record_flaky_main_ci(conn, sha, original)
        _save_decision(conn, sha, run_id=run_id, original_tests=json.dumps(original),
                       rerun_requested=1, decided=1, decision="flaky")
        return "keep", FLAKY_MAIN_CI_EVENT
    if conclusion == _FAILED_RUN_CONCLUSION:
        shared = sorted(set(original) & set(rerun_tests))
        if shared:
            _save_decision(conn, sha, run_id=run_id, original_tests=json.dumps(original),
                           rerun_requested=1, decided=1, decision="revert_confirmed")
            return "revert", "the re-run failed with the same test(s): " + ", ".join(shared)
        _save_decision(conn, sha, run_id=run_id, original_tests=json.dumps(original),
                       rerun_requested=1, decided=1, decision="kept_different_tests")
        logger.warning(
            "main guard: the re-run of CI run %s (attempt %s) failed on different test(s) "
            "(original: %s; re-run: %s); keeping Nexus merge %s",
            run_id, attempt, ", ".join(original), ", ".join(rerun_tests) or "none parsed", sha[:8],
        )
        return "keep", "the re-run failed on different tests"
    _save_decision(conn, sha, run_id=run_id, original_tests=json.dumps(original),
                   rerun_requested=1, decided=1, decision="unresolved")
    return "unresolved", f"unexpected re-run conclusion {conclusion!r}"


def _stored_original_tests(stored: dict[str, Any] | None) -> list[str]:
    if not stored or not stored.get("original_tests"):
        return []
    try:
        value = json.loads(stored["original_tests"])
    except (TypeError, ValueError):
        return []
    return [str(name) for name in value] if isinstance(value, list) else []


def _load_decision(conn: sqlite3.Connection, sha: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT sha, run_id, original_tests, rerun_requested, decided, decision "
        "FROM main_guard_decisions WHERE sha = ?",
        (sha,),
    ).fetchone()
    if row is None:
        return None
    return {
        "sha": row[0],
        "run_id": row[1],
        "original_tests": row[2] or "[]",
        "rerun_requested": int(row[3] or 0),
        "decided": int(row[4] or 0),
        "decision": row[5],
    }


def _save_decision(
    conn: sqlite3.Connection,
    sha: str,
    *,
    run_id: int | None = None,
    original_tests: str | None = None,
    rerun_requested: int | None = None,
    decided: int | None = None,
    decision: str | None = None,
) -> None:
    stored = _load_decision(conn, sha) or {}
    with conn:
        conn.execute(
            """
            INSERT INTO main_guard_decisions
                (sha, run_id, original_tests, rerun_requested, decided, decision, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(sha) DO UPDATE SET
                run_id = excluded.run_id,
                original_tests = excluded.original_tests,
                rerun_requested = excluded.rerun_requested,
                decided = excluded.decided,
                decision = excluded.decision,
                updated_at = excluded.updated_at
            """,
            (
                sha,
                run_id if run_id is not None else stored.get("run_id"),
                original_tests if original_tests is not None else stored.get("original_tests", "[]"),
                rerun_requested if rerun_requested is not None else stored.get("rerun_requested", 0),
                decided if decided is not None else stored.get("decided", 0),
                decision if decision is not None else stored.get("decision"),
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def _record_flaky_main_ci(conn: sqlite3.Connection, sha: str, tests: list[str]) -> None:
    """Record the durable ``flaky_main_ci`` event naming the flaky test(s).

    The event goes into ``activity_log`` (the run store's event log), which the
    weekly review's starter pack reads, next to a service-log warning.
    """
    message = (
        f"CI on main failed after Nexus merge {sha[:8]}, but the single re-run passed; "
        f"keeping the merge. Flaky test(s): {', '.join(tests)}"
    )
    with conn:
        insert_activity(
            conn,
            timestamp=datetime.now(timezone.utc).isoformat(),
            entity_type="main_guard",
            entity_id=sha,
            event=FLAKY_MAIN_CI_EVENT,
            message=message,
        )
    logger.warning("%s: %s", FLAKY_MAIN_CI_EVENT, message)


def _rerun_failed_jobs(runner: Runner, repo_root: str, run_id: int) -> bool:
    proc = _run(
        runner,
        ["gh", "api", "-X", "POST",
         f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/rerun-failed-jobs"],
        repo_root,
    )
    if proc.returncode != 0:
        logger.warning("main guard: re-run of failed jobs of CI run %s failed: %s",
                       run_id, proc.stderr.strip()[:300])
        return False
    return True


def _wait_for_attempt(
    runner: Runner,
    repo_root: str,
    run_id: int,
    attempt: int,
    wait_seconds: float,
    poll_seconds: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any] | None:
    """Poll *run_id* until *attempt* (or later) is completed; None on timeout.

    Only a run whose ``run_attempt`` reached *attempt* and whose status is
    completed counts - the original completed attempt is never mistaken for the
    re-run while GitHub has not transitioned the run yet. The deadline comes
    from *clock* and the pause is *sleep*, so callers can inject a deterministic
    time source and the poll count derives from *wait_seconds*/*poll_seconds*,
    not from wall time.
    """
    deadline = clock() + max(0.0, wait_seconds)
    while True:
        try:
            run = _gh_json(runner, repo_root, f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}")
        except (RuntimeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            logger.warning("main guard: could not poll CI run %s: %s", run_id, exc)
            return None
        if int(run.get("run_attempt") or 1) >= attempt and str(run.get("status") or "").lower() == "completed":
            return run
        if clock() >= deadline:
            return None
        sleep(max(0.01, poll_seconds))


def _list_run_jobs(runner: Runner, repo_root: str, run_id: int) -> list[dict[str, Any]]:
    """All jobs of *run_id*, paginating past the first page."""
    jobs: list[dict[str, Any]] = []
    page = 1
    while True:
        payload = _gh_json(
            runner, repo_root,
            f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/jobs"
            f"?filter=all&per_page={_JOBS_PER_PAGE}&page={page}",
        )
        batch = payload.get("jobs") or []
        jobs.extend(batch)
        if len(batch) < _JOBS_PER_PAGE:
            return jobs
        page += 1


def _failing_tests_by_attempt(runner: Runner, repo_root: str, run_id: int) -> dict[int, list[str]]:
    """The failing test names of *run_id*'s failed jobs, grouped by run attempt.

    Raises :class:`UnresolvedDecision` when a failed job's log is unavailable:
    the comparison must never run on a partial picture.
    """
    tests: dict[int, list[str]] = {}
    for job in _list_run_jobs(runner, repo_root, run_id):
        if str(job.get("conclusion") or "") not in _FAILED_JOB_CONCLUSIONS:
            continue
        job_id = job.get("id")
        if job_id is None:
            continue
        attempt = int(job.get("run_attempt") or 1)
        proc = _run(
            runner,
            ["gh", "api", f"repos/{{owner}}/{{repo}}/actions/jobs/{job_id}/logs"],
            repo_root,
        )
        if proc.returncode != 0:
            raise UnresolvedDecision(f"log of job {job_id} (attempt {attempt}) unavailable")
        bucket = tests.setdefault(attempt, [])
        for name in failing_test_names(proc.stdout):
            if name not in bucket:
                bucket.append(name)
    return tests


def _revert(runner: Runner, repo_root: str, sha: str, title: str = "") -> bool:
    """Revert *sha* on top of origin/main and land it through a pull request."""
    branch = f"nexus/revert-{sha[:8]}"
    pr_title = f"Revert Nexus merge {sha[:8]}: {title}"[:200]
    pr_body = (
        f"Automatic revert by the main guard: CI on main failed after Nexus merge {sha}, "
        "and the single re-run of the failed jobs failed with the same test(s). "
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
            proc = _run(runner, argv, cwd)
            if proc.returncode != 0:
                logger.warning("main guard: %s failed: %s", " ".join(argv[:3]), proc.stderr.strip()[:300])
                ok = False
                break
        _run(runner, ["git", "worktree", "remove", "--force", worktree], repo_root)
        return ok


__all__ = ["guard_main", "NEXUS_TRAILER", "FLAKY_MAIN_CI_EVENT"]
