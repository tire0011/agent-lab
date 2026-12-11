"""Take back a Nexus merge that turned main red: when the tip of main is a Nexus
merge (``Nexus-Experiment:`` trailer) whose CI failed, revert it, reopen its issue,
and let the tick report it - a merge that broke main must not stay while later
experiments build on it (#410). Only Nexus's own merge at the tip is reverted; a
human commit, or a Nexus merge something else already built on, is reported, not
undone.

#1022: a red main run is not reverted blindly. The failed jobs are re-run once
(``rerun-failed-jobs``) and the re-run is waited for; the merge is reverted only
when the re-run fails again with at least one of the same failing tests (the
``FAILED tests/...`` lines of both job logs). When the re-run passes, the merge
stays and a ``flaky_main_ci`` event is logged naming the flaky test(s), so the
weekly review can see which tests are flaky. A merge is never re-run more than
once: a run whose ``run_attempt`` is already past 1 is only compared, never
re-run again.

The revert goes through a pull request (branch ``nexus/revert-<sha>``, PR,
squash merge), never a direct push, so main can be protected by a ruleset that
requires pull requests.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
import time
from typing import Any, Callable

from modules.github_work_tracking import failing_test_names

logger = logging.getLogger(__name__)

NEXUS_TRAILER = "Nexus-Experiment:"
_WORKFLOW = "tests.yml"
_FAILED_JOB_CONCLUSIONS = ("failure", "timed_out")
# #1022: how long the single re-run of the failed jobs is waited for before the
# decision is left to the next tick (the run's ``run_attempt`` already records
# that the one re-run happened, so the next tick never re-runs again).
_RERUN_WAIT_SECONDS = 1500.0
_RERUN_POLL_SECONDS = 30.0
FLAKY_MAIN_CI_EVENT = "flaky_main_ci"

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
    *,
    rerun_wait_seconds: float = _RERUN_WAIT_SECONDS,
    rerun_poll_seconds: float = _RERUN_POLL_SECONDS,
) -> str | None:
    """Revert a red Nexus merge at the tip of main; a message for the owner, or None.

    #1022: the failed CI jobs are re-run once and waited for first; the merge is
    reverted only when the re-run fails again with at least one of the same
    failing tests. A re-run that passes keeps the merge and logs a
    ``flaky_main_ci`` event instead.
    """
    try:
        head = _gh_json(runner, repo_root, "repos/{owner}/{repo}/commits/main")
        sha = str(head["sha"])
        message = str(head["commit"]["message"])
        if NEXUS_TRAILER not in message:
            return None
        runs = _gh_json(
            runner, repo_root,
            f"repos/{{owner}}/{{repo}}/actions/workflows/{_WORKFLOW}/runs?head_sha={sha}&per_page=5",
        ).get("workflow_runs") or []
    except (RuntimeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        logger.warning("main guard: lookup failed: %s", exc)
        return None
    completed = [r for r in runs if r.get("head_sha") == sha and r.get("status") == "completed"]
    failed = [r for r in completed if r.get("conclusion") == "failure"]
    if not failed:
        return None
    if not _revert_is_confirmed(failed[0], runner, repo_root, sha, rerun_wait_seconds, rerun_poll_seconds):
        return None

    title = message.splitlines()[0][:120]
    if not _revert(runner, repo_root, sha, title):
        return f"main is red after Nexus merge {sha[:8]} ({title}); the automatic revert failed"
    issue = re.search(r"\bCloses #(\d+)", message)
    if issue:
        number = issue.group(1)
        _run(runner, ["gh", "issue", "reopen", number], repo_root)
        _run(runner, ["gh", "issue", "comment", number, "--body",
                      f"Reopened: merging this ({sha[:8]}) turned CI on main red, so it was reverted automatically."],
             repo_root)
    return f"Reverted Nexus merge {sha[:8]} ({title}): CI on main failed after it"


def _revert_is_confirmed(
    run: dict[str, Any],
    runner: Runner,
    repo_root: str,
    sha: str,
    rerun_wait_seconds: float,
    rerun_poll_seconds: float,
) -> bool:
    """Whether the red CI *run* still warrants reverting the merge (#1022).

    Re-runs the failed jobs once - only when the run has no re-run yet - and
    waits for the re-run. A re-run that passes, or that fails on different tests
    only, keeps the merge. A run whose ``run_attempt`` is already past 1 is only
    compared, never re-run again, so a merge is re-run at most once.
    """
    run_id = run.get("id")
    if run_id is None:
        return True  # no run id: nothing to re-run, keep the legacy verdict
    try:
        run_id = int(run_id)
        if int(run.get("run_attempt") or 1) <= 1:
            _rerun_failed_jobs(runner, repo_root, run_id)
            _wait_for_run(runner, repo_root, run_id, rerun_wait_seconds, rerun_poll_seconds)
            run = _gh_json(runner, repo_root, f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}")
        if int(run.get("run_attempt") or 1) < 2:
            return True  # the re-run never happened; keep the legacy verdict
        if str(run.get("status") or "") != "completed":
            return False  # the re-run is still in progress; the next tick decides
        attempts = _failing_tests_by_attempt(runner, repo_root, run_id)
        original = attempts.get(1, [])
        conclusion = str(run.get("conclusion") or "")
        if conclusion == "success":
            _log_flaky_main_ci(sha, original)
            return False
        shared = sorted(set(original) & set(attempts.get(2, [])))
        if conclusion == "failure" and (shared or not original):
            return True
        logger.warning(
            "main guard: the re-run of CI run %s did not fail with the same test(s) "
            "(first: %s; re-run: %s); keeping Nexus merge %s",
            run_id, ", ".join(original) or "none parsed",
            ", ".join(attempts.get(2, [])) or "none parsed", sha[:8],
        )
        return False
    except (RuntimeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        logger.warning("main guard: could not re-run CI run %s (%s); reverting as before", run_id, exc)
        return True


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


def _wait_for_run(
    runner: Runner,
    repo_root: str,
    run_id: int,
    wait_seconds: float,
    poll_seconds: float,
) -> dict[str, Any] | None:
    """Poll *run_id* until it completes; None when it does not within the bounded wait."""
    deadline = time.monotonic() + max(0.0, wait_seconds)
    while True:
        try:
            run = _gh_json(runner, repo_root, f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}")
        except (RuntimeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            logger.warning("main guard: could not poll CI run %s: %s", run_id, exc)
            return None
        if str(run.get("status") or "").lower() == "completed":
            return run
        if time.monotonic() >= deadline:
            return None
        time.sleep(max(0.01, poll_seconds))


def _failing_tests_by_attempt(runner: Runner, repo_root: str, run_id: int) -> dict[int, list[str]]:
    """The failing test names of *run_id*'s failed jobs, grouped by run attempt."""
    jobs = _gh_json(
        runner, repo_root,
        f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/jobs?filter=all&per_page=100",
    ).get("jobs") or []
    tests: dict[int, list[str]] = {}
    for job in jobs:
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
            logger.warning("main guard: log of job %s unavailable: %s", job_id, proc.stderr.strip()[:200])
            continue
        bucket = tests.setdefault(attempt, [])
        for name in failing_test_names(proc.stdout):
            if name not in bucket:
                bucket.append(name)
    return tests


def _log_flaky_main_ci(sha: str, tests: list[str]) -> None:
    """Log the ``flaky_main_ci`` event naming the flaky test(s), for the weekly review."""
    logger.warning(
        "%s: CI on main failed after Nexus merge %s, but the single re-run passed; "
        "keeping the merge (flaky: %s)",
        FLAKY_MAIN_CI_EVENT, sha[:8], ", ".join(tests) or "no failing test parsed",
    )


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
            proc = _run(runner, argv, cwd)
            if proc.returncode != 0:
                logger.warning("main guard: %s failed: %s", " ".join(argv[:3]), proc.stderr.strip()[:300])
                ok = False
                break
        _run(runner, ["git", "worktree", "remove", "--force", worktree], repo_root)
        return ok


__all__ = ["guard_main", "NEXUS_TRAILER"]
