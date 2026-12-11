"""Take back a Nexus merge that turned main red: when the tip of main is a Nexus
merge (``Nexus-Experiment:`` trailer) whose CI failed, revert it, reopen its issue,
and let the tick report it - a merge that broke main must not stay while later
experiments build on it (#410). Only Nexus's own merge at the tip is reverted; a
human commit, or a Nexus merge something else already built on, is reported, not
undone.

#1022: a red main run is not reverted blindly. The failed jobs are re-run once
per merge (``rerun-failed-jobs``); the merge is reverted only when attempt 2 of
that run completed and failed with at least one of the failing tests of
attempt 1 (the ``FAILED tests/...`` lines of each attempt's own job logs). When
attempt 2 passes, the merge stays and a durable ``flaky_main_ci`` event naming
the flaky test(s) is recorded in ``activity_log``, which the weekly review reads.

The guard never blocks the tick waiting for the re-run. Every step's state is
persisted per merge SHA in ``main_guard_decisions``, and each tick advances it:

* attempt-1 test names are parsed (timestamps stripped) and stored; when none can
  be found the decision stays open and is retried on the next tick;
* the re-run marker (``rerun_posts``) is claimed atomically *before* the POST,
  so a crash or a second tick cannot request a second re-run. A POST is only
  ever (re)sent while the tracked run is still on attempt 1 - i.e. while no
  re-run exists - and at most ``_MAX_RERUN_POSTS`` times;
* attempt 2 is read through ``/attempts/2`` so its conclusion always goes with
  its own logs, regardless of any later attempt;
* the revert is claimed with a lease and the tip of main is re-checked right
  before it; a moved tip is never reverted.

Unresolved states keep the merge and are reported to the owner once per
distinct reason (the tick runs every minute; repeating the same message would
spam the mailbox).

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

from modules.github_work_tracking import failing_test_names_in_job_log
from modules.run_store import DEFAULT_DB_PATH
from modules.run_store.records import insert_activity
from modules.run_store.schema import init_db

logger = logging.getLogger(__name__)

NEXUS_TRAILER = "Nexus-Experiment:"
FLAKY_MAIN_CI_EVENT = "flaky_main_ci"
_WORKFLOW = "tests.yml"
_FAILED_CONCLUSIONS = ("failure", "timed_out")
_JOBS_PER_PAGE = 100
_MAX_JOB_PAGES = 50
# A POST that did not visibly start attempt 2 may be re-sent - but only after
# this grace (GitHub shows attempt 2 right after a successful POST) and only
# while the run is still on attempt 1, so it can never create a second re-run.
_RERUN_RETRY_AFTER_SECONDS = 120.0
_MAX_RERUN_POSTS = 3
# A revert claimed by a tick that crashed may be retried after this lease.
_REVERT_LEASE_SECONDS = 1800.0

# Final decisions: the guard does nothing more for that merge.
_FINAL = ("flaky", "reverted", "kept_different_tests", "tip_moved")
_LOOKUP_ERRORS = (RuntimeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError)

Runner = Callable[..., subprocess.CompletedProcess]

_DECISION_TABLE = """
CREATE TABLE IF NOT EXISTS main_guard_decisions (
    sha TEXT PRIMARY KEY,
    run_id INTEGER,
    original_tests TEXT NOT NULL DEFAULT '[]',
    rerun_posts INTEGER NOT NULL DEFAULT 0,
    last_post_at REAL,
    decision TEXT,
    revert_started_at REAL,
    last_note TEXT,
    updated_at TEXT NOT NULL
)
"""


class UnresolvedDecision(Exception):
    """The re-run could not (yet) confirm the failure; the merge must be kept."""


def _run(runner: Runner, argv: list[str], cwd: str) -> subprocess.CompletedProcess:
    return runner(argv, cwd=cwd, capture_output=True, text=True, timeout=120, check=False)


def _gh_json(runner: Runner, repo_root: str, path: str) -> Any:
    proc = _run(runner, ["gh", "api", path], repo_root)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:300] or "gh api failed")
    return json.loads(proc.stdout or "null")


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def guard_main(
    repo_root: str,
    runner: Runner = subprocess.run,
    *,
    db_path: str | None = None,
    now: Callable[[], float] = time.time,
) -> str | None:
    """Advance the red-main decision for the Nexus merge at the tip; a message for the owner, or None.

    Never waits for the re-run: a pending decision is persisted and a later tick
    picks it up. *now* is the wall-clock source for the retry grace and the
    revert lease; tests inject a fake one.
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
    except _LOOKUP_ERRORS as exc:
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
        prefix = f"main is red after Nexus merge {sha[:8]} ({title})"
        try:
            action, note = _decide(conn, runner, repo_root, sha, runs, now)
        except UnresolvedDecision as exc:
            action, note = "report", f"the single CI re-run could not confirm the failure yet ({exc})"
        except _LOOKUP_ERRORS as exc:
            action, note = "report", f"the revert decision failed ({exc})"
        if action == "report":
            logger.warning("main guard: %s: %s; keeping the merge", prefix, note)
            return _report_once(conn, sha, f"{prefix}, but {note}; the merge is kept")
        if action == "message":
            return note
        if action == "revert":
            return _revert_confirmed_merge(conn, runner, repo_root, sha, message, title, now)
        return None
    except sqlite3.Error as exc:
        logger.warning("main guard: decision store error (%s); keeping merge %s", exc, sha[:8])
        return None
    finally:
        conn.close()


# --------------------------------------------------------------------------- decision


def _decide(
    conn: sqlite3.Connection,
    runner: Runner,
    repo_root: str,
    sha: str,
    runs: list[dict[str, Any]],
    now: Callable[[], float],
) -> tuple[str, str | None]:
    """("none"|"report"|"message"|"revert", note) for merge *sha*; persists progress."""
    stored = _load(conn, sha)
    if stored and stored["decision"] in _FINAL:
        return "none", None
    if stored and stored["decision"] in ("revert_confirmed", "reverting"):
        return "revert", None
    run_id = stored["run_id"] if stored else None
    if run_id is None:
        # The re-run is tracked per merge SHA: only the first failed run is ever
        # chosen, and once stored, other runs of the same SHA are ignored.
        failed = [r for r in runs if r.get("head_sha") == sha
                  and r.get("status") == "completed"
                  and r.get("conclusion") in _FAILED_CONCLUSIONS]
        if not failed:
            return "none", None
        if failed[0].get("id") is None:
            return "report", "the failed CI run has no id"
        run_id = int(failed[0]["id"])
        _ensure_row(conn, sha, run_id)
        stored = _load(conn, sha)
    assert stored is not None

    original = _json_list(stored["original_tests"])
    if not original:
        original = _failing_tests_of_attempt(runner, repo_root, run_id, 1)
        if not original:
            # Left open: a temporarily empty or truncated log is retried next tick.
            return "report", "no FAILED test names could be read from the original run's logs (retried)"
        _update(conn, sha, original_tests=json.dumps(original))

    run = _gh_json(runner, repo_root, f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}")
    if int(run.get("run_attempt") or 1) < 2:
        return _request_rerun(conn, runner, repo_root, sha, run_id, run, stored, now)
    return _evaluate_attempt_2(conn, runner, repo_root, sha, run_id, original)


def _request_rerun(
    conn: sqlite3.Connection,
    runner: Runner,
    repo_root: str,
    sha: str,
    run_id: int,
    run: dict[str, Any],
    stored: dict[str, Any],
    now: Callable[[], float],
) -> tuple[str, str | None]:
    """The tracked run is still on attempt 1: request the single re-run if allowed."""
    if str(run.get("status") or "") != "completed":
        return "none", None
    posts = int(stored["rerun_posts"] or 0)
    if posts:
        # An earlier POST (or a crash around it) left no visible attempt 2.
        if now() - float(stored["last_post_at"] or 0.0) < _RERUN_RETRY_AFTER_SECONDS:
            return "none", None
        if posts >= _MAX_RERUN_POSTS:
            return "report", (f"the CI re-run was requested {posts} times but attempt 2 of run "
                              f"{run_id} never appeared")
    # Claim the marker before the POST: a crash after the POST, or a second tick
    # running at the same time, can never send another one for this attempt.
    with conn:
        claimed = conn.execute(
            "UPDATE main_guard_decisions SET rerun_posts = rerun_posts + 1, last_post_at = ?, "
            "updated_at = ? WHERE sha = ? AND rerun_posts = ?",
            (now(), _iso_now(), sha, posts),
        ).rowcount
    if claimed != 1:
        return "none", None
    proc = _run(
        runner,
        ["gh", "api", "-X", "POST", f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/rerun-failed-jobs"],
        repo_root,
    )
    if proc.returncode != 0:
        logger.warning("main guard: re-run request for CI run %s failed: %s", run_id, proc.stderr.strip()[:300])
        # It may still have started (e.g. a gh timeout): the next tick sees attempt 2
        # if so, and only re-sends while the run is provably still on attempt 1.
        return "report", "the CI re-run request failed (checked again on a later tick)"
    logger.info("main guard: requested the single re-run of CI run %s for merge %s", run_id, sha[:8])
    return "none", None


def _evaluate_attempt_2(
    conn: sqlite3.Connection,
    runner: Runner,
    repo_root: str,
    sha: str,
    run_id: int,
    original: list[str],
) -> tuple[str, str | None]:
    """Decide on attempt 2 (the re-run), using attempt 2's own conclusion and logs."""
    attempt = _gh_json(runner, repo_root, f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/attempts/2")
    if str(attempt.get("status") or "") != "completed":
        return "none", None
    conclusion = str(attempt.get("conclusion") or "")
    if conclusion == "success":
        if not _finalize_flaky(conn, sha, original):
            return "none", None
        return "message", (f"CI on main failed after Nexus merge {sha[:8]}, but the single re-run passed; "
                           f"kept the merge and logged {FLAKY_MAIN_CI_EVENT}: {', '.join(original)}")
    if conclusion not in _FAILED_CONCLUSIONS:
        return "report", f"the re-run ended with conclusion {conclusion or 'none'!r}"
    rerun_tests = _failing_tests_of_attempt(runner, repo_root, run_id, 2)
    if not rerun_tests:
        return "report", "the re-run failed, but no FAILED test names could be read from its logs (retried)"
    shared = [name for name in original if name in rerun_tests]
    if shared:
        _update(conn, sha, decision="revert_confirmed",
                last_note=None, only_if_decision_null=True)
        logger.warning("main guard: re-run of CI run %s failed again with %s", run_id, ", ".join(shared))
        return "revert", None
    if not _update(conn, sha, decision="kept_different_tests", only_if_decision_null=True):
        return "none", None
    return "message", (f"main is red after Nexus merge {sha[:8]}: the re-run failed on different tests "
                       f"({', '.join(rerun_tests)}) than the original run ({', '.join(original)}); "
                       "the merge is kept, please look")


def _finalize_flaky(conn: sqlite3.Connection, sha: str, tests: list[str]) -> bool:
    """Mark the merge flaky and record the event in one transaction; False if already done."""
    message = (f"CI on main failed after Nexus merge {sha[:8]}, but the single re-run passed; "
               f"kept the merge. Flaky test(s): {', '.join(tests)}")
    with conn:
        changed = conn.execute(
            "UPDATE main_guard_decisions SET decision = 'flaky', updated_at = ? "
            "WHERE sha = ? AND decision IS NULL",
            (_iso_now(), sha),
        ).rowcount
        if changed != 1:
            return False
        insert_activity(conn, timestamp=_iso_now(), entity_type="main_guard", entity_id=sha,
                        event=FLAKY_MAIN_CI_EVENT, message=message)
    logger.warning("%s: %s", FLAKY_MAIN_CI_EVENT, message)
    return True


# --------------------------------------------------------------------------- revert


def _revert_confirmed_merge(
    conn: sqlite3.Connection,
    runner: Runner,
    repo_root: str,
    sha: str,
    message: str,
    title: str,
    now: Callable[[], float],
) -> str | None:
    """Revert the confirmed merge - claimed with a lease, and only if it is still the tip."""
    with conn:
        claimed = conn.execute(
            "UPDATE main_guard_decisions SET decision = 'reverting', revert_started_at = ?, updated_at = ? "
            "WHERE sha = ? AND (decision = 'revert_confirmed' "
            "OR (decision = 'reverting' AND (revert_started_at IS NULL OR revert_started_at <= ?)))",
            (now(), _iso_now(), sha, now() - _REVERT_LEASE_SECONDS),
        ).rowcount
    if claimed != 1:
        return None  # another tick is reverting it right now
    try:
        tip_sha = str(_gh_json(runner, repo_root, "repos/{owner}/{repo}/commits/main")["sha"])
    except _LOOKUP_ERRORS as exc:
        _update(conn, sha, decision="revert_confirmed")
        logger.warning("main guard: could not re-check the tip of main (%s); keeping merge %s", exc, sha[:8])
        return _report_once(conn, sha, (
            f"main is red after Nexus merge {sha[:8]} ({title}) and its re-run failed with the same "
            f"test(s), but the tip of main could not be re-checked; the revert is retried later"))
    if tip_sha != sha:
        _update(conn, sha, decision="tip_moved")
        logger.warning("main guard: tip of main moved from %s to %s; not reverting", sha[:8], tip_sha[:8])
        return (f"main is red after Nexus merge {sha[:8]} ({title}) and its re-run failed with the same "
                f"test(s), but main moved on to {tip_sha[:8]}; not reverting, please look")
    if not _revert(runner, repo_root, sha, title):
        _update(conn, sha, decision="revert_confirmed")
        return _report_once(conn, sha, (
            f"main is red after Nexus merge {sha[:8]} ({title}); the automatic revert failed "
            "(retried on a later tick)"))
    _update(conn, sha, decision="reverted")
    issue = re.search(r"\bCloses #(\d+)", message)
    if issue:
        number = issue.group(1)
        _run(runner, ["gh", "issue", "reopen", number], repo_root)
        _run(runner, ["gh", "issue", "comment", number, "--body",
                      f"Reopened: merging this ({sha[:8]}) turned CI on main red, and the single "
                      f"re-run failed with the same test(s), so it was reverted automatically."],
             repo_root)
    return f"Reverted Nexus merge {sha[:8]} ({title}): CI on main failed after it and again on the re-run"


# --------------------------------------------------------------------------- store


def _load(conn: sqlite3.Connection, sha: str) -> dict[str, Any] | None:
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM main_guard_decisions WHERE sha = ?", (sha,)).fetchone()
    finally:
        conn.row_factory = None
    return dict(row) if row is not None else None


def _ensure_row(conn: sqlite3.Connection, sha: str, run_id: int) -> None:
    with conn:
        conn.execute(
            "INSERT INTO main_guard_decisions (sha, run_id, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(sha) DO UPDATE SET run_id = COALESCE(main_guard_decisions.run_id, excluded.run_id)",
            (sha, run_id, _iso_now()),
        )


_UNSET = object()


def _update(
    conn: sqlite3.Connection,
    sha: str,
    *,
    original_tests: Any = _UNSET,
    decision: Any = _UNSET,
    last_note: Any = _UNSET,
    only_if_decision_null: bool = False,
) -> bool:
    fields: list[str] = []
    values: list[Any] = []
    for column, value in (("original_tests", original_tests), ("decision", decision), ("last_note", last_note)):
        if value is not _UNSET:
            fields.append(f"{column} = ?")
            values.append(value)
    fields.append("updated_at = ?")
    values.append(_iso_now())
    where = "sha = ?" + (" AND decision IS NULL" if only_if_decision_null else "")
    with conn:
        changed = conn.execute(
            f"UPDATE main_guard_decisions SET {', '.join(fields)} WHERE {where}", (*values, sha)
        ).rowcount
    return changed == 1


def _report_once(conn: sqlite3.Connection, sha: str, note: str) -> str | None:
    """*note* for the owner unless it was the last thing reported for *sha*."""
    with conn:
        conn.execute(
            "INSERT INTO main_guard_decisions (sha, updated_at) VALUES (?, ?) ON CONFLICT(sha) DO NOTHING",
            (sha, _iso_now()),
        )
        changed = conn.execute(
            "UPDATE main_guard_decisions SET last_note = ?, updated_at = ? "
            "WHERE sha = ? AND (last_note IS NULL OR last_note != ?)",
            (note, _iso_now(), sha, note),
        ).rowcount
    return note if changed == 1 else None


def _json_list(value: Any) -> list[str]:
    try:
        parsed = json.loads(value or "[]")
    except (TypeError, ValueError):
        return []
    return [str(name) for name in parsed] if isinstance(parsed, list) else []


# --------------------------------------------------------------------------- GitHub


def _list_attempt_jobs(runner: Runner, repo_root: str, run_id: int, attempt: int) -> list[dict[str, Any]]:
    """All jobs of one attempt of *run_id*, paginating past the first page."""
    jobs: list[dict[str, Any]] = []
    for page in range(1, _MAX_JOB_PAGES + 1):
        payload = _gh_json(
            runner, repo_root,
            f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/attempts/{attempt}/jobs"
            f"?per_page={_JOBS_PER_PAGE}&page={page}",
        )
        batch = payload.get("jobs") or []
        jobs.extend(batch)
        total = payload.get("total_count")
        if len(batch) < _JOBS_PER_PAGE or (isinstance(total, int) and len(jobs) >= total):
            return jobs
    raise UnresolvedDecision(f"more than {_MAX_JOB_PAGES} pages of jobs for run {run_id}")


def _failing_tests_of_attempt(runner: Runner, repo_root: str, run_id: int, attempt: int) -> list[str]:
    """The failing test names in the failed jobs of one attempt of *run_id*.

    Raises :class:`UnresolvedDecision` when a failed job's log is unavailable:
    the comparison must never run on a partial picture.
    """
    names: list[str] = []
    for job in _list_attempt_jobs(runner, repo_root, run_id, attempt):
        if str(job.get("conclusion") or "") not in _FAILED_CONCLUSIONS:
            continue
        job_id = job.get("id")
        if job_id is None:
            raise UnresolvedDecision(f"a failed job of attempt {attempt} has no id")
        proc = _run(runner, ["gh", "api", f"repos/{{owner}}/{{repo}}/actions/jobs/{job_id}/logs"], repo_root)
        if proc.returncode != 0:
            raise UnresolvedDecision(f"log of job {job_id} (attempt {attempt}) unavailable")
        for name in failing_test_names_in_job_log(proc.stdout):
            if name not in names:
                names.append(name)
    return names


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
