"""Claim and verify one restart-interrupted experiment without a paid start."""

from __future__ import annotations

import json
import logging
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from modules import issue_approvals

from .git_utils import _run_git
from .models import STATUS_FAILED, STATUS_VERIFYING, _row_to_experiment
from .service_parts.retire import linked_issue_numbers
from .text_utils import _utcnow_iso

logger = logging.getLogger("modules.experiment_service")

def _claim_pending(service: Any, now_iso: str, repository: str | None) -> dict[str, Any] | None:
    """Check approval and record the one-time claim in the same transaction."""
    with service._lock, service._conn:
        service._conn.execute("BEGIN IMMEDIATE")
        candidates = service._conn.execute(
            "SELECT * FROM experiments WHERE resume_pending=1 AND COALESCE(resume_count, 0)=0 "
            "AND status='interrupted' ORDER BY created_at, id"
        ).fetchall()
        for candidate in candidates:
            issues = linked_issue_numbers(service._conn, _row_to_experiment(candidate))
            if repository and any(
                (approval := issue_approvals.get_approval(service._conn, repository, number))
                and approval.status in (issue_approvals.STATUS_REVOKED, issue_approvals.STATUS_REJECTED)
                for number in issues
            ):
                continue
            service._conn.execute(
                "UPDATE experiments SET resume_count=1, resume_pending=0, status=?, "
                "error=NULL, ended_at=NULL, worker_pgid=NULL, resume_started_at=?, resume_issues_json=? "
                "WHERE id=?",
                (STATUS_VERIFYING, now_iso, json.dumps(issues), candidate["id"]),
            )
            return dict(candidate)
    return None


def protected_experiments(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Pending or claimed verification work that must not get a fresh start."""
    try:
        return conn.execute(
            "SELECT * FROM experiments "
            "WHERE (status='interrupted' AND resume_pending=1 AND COALESCE(resume_count, 0)=0) "
            "OR (resume_started_at IS NOT NULL AND resume_finished_at IS NULL)"
        ).fetchall()
    except sqlite3.OperationalError as exc:
        # Initiative can also inspect databases that predate experiment resumes.
        if "no such table: experiments" not in str(exc) and "no such column" not in str(exc):
            raise
        return []


def protected_issue_numbers(conn: sqlite3.Connection) -> set[int]:
    """Resolve the issue links for pending or currently claimed verification."""
    return {
        number for row in protected_experiments(conn)
        for number in linked_issue_numbers(conn, _row_to_experiment(row))
    }


def recover_abandoned_resumes(service: Any, now: datetime) -> set[int]:
    """Finish claims left by a dead tick without retrying verification.

    The caller holds the tick lock, so no tick can still own these claims.
    """
    with service._lock:
        rows = service._conn.execute(
            "SELECT id, resume_issues_json, worker_pgid FROM experiments "
            "WHERE resume_started_at IS NOT NULL AND resume_finished_at IS NULL"
        ).fetchall()
    issues: set[int] = set()
    for row in rows:
        if row["worker_pgid"]:
            service._stop_stalled_worker(row["id"], row["worker_pgid"])
        service._transition(
            row["id"], STATUS_VERIFYING, STATUS_FAILED, ended_at=now.isoformat(), worker_pgid=None,
            error="resume_interrupted: initiative tick stopped during verification",
        )
        issues.update(json.loads(row["resume_issues_json"]))
    return issues


class ResumePreparationError(RuntimeError):
    """The parked worktree could not be prepared for verification (#927)."""


def _git_step(args: list[str], worktree_path: str, timeout: int, elog: Any, what: str):
    """Run one git step; any failure (exit code, timeout, OSError) raises."""
    try:
        proc = _run_git(args, cwd=worktree_path, timeout=timeout, elog=elog, phase="verifying")
    except subprocess.TimeoutExpired as exc:
        raise ResumePreparationError(f"{what}: git {args[0]} timed out after {timeout}s") from exc
    except OSError as exc:
        raise ResumePreparationError(f"{what}: git {args[0]} could not run: {exc}") from exc
    if proc.returncode != 0:
        raise ResumePreparationError(
            f"{what}: git {args[0]} exited {proc.returncode}: {(proc.stderr or '').strip()[:500]}"
        )
    return proc


def _check_worktree_root(worktree_path: str, elog: Any) -> None:
    root = _git_step(
        ["rev-parse", "--show-toplevel"], worktree_path, 30, elog,
        "could not read worktree root",
    ).stdout.strip()
    if not root or Path(root).resolve() != Path(worktree_path).resolve():
        raise ResumePreparationError("could not read worktree root: path is not a worktree root")


def has_resumable_work(worktree_path: str | None, base_commit_sha: str | None) -> bool:
    """Check for a completed implementation's changes against its original base."""
    if not worktree_path or not base_commit_sha or not Path(worktree_path).is_dir():
        return False
    try:
        def probe(*args: str) -> str:
            return _git_step(list(args), worktree_path, 30, None, "restart worktree probe").stdout

        _check_worktree_root(worktree_path, None)
        return bool(
            probe("diff", "--name-only", base_commit_sha, "--").strip()
            or probe("ls-files", "--others", "--exclude-standard").strip()
        )
    except (ResumePreparationError, OSError):
        logger.warning("Could not check restart worktree %s", worktree_path, exc_info=True)
        return False


def _stage_worktree(worktree_path: str, base_commit_sha: str | None, elog: Any) -> None:
    """Stage the whole implementation so the verifier sees all of it.

    A worker may have committed work on top of the base commit; the worktree
    HEAD is reset to the ORIGINAL base commit first, so the verifier's diff,
    whitespace check and quality-gate paths (measured against the base, not
    HEAD) cover the whole implementation. Afterwards every uncommitted change
    - including untracked files - is staged with one ``git add -A`` (#927
    review finding: a snapshot that drops them would verify an empty diff).

    Every failing step - including ``git rev-parse``, ``git reset``, ``git
    status`` and a partial/failed ``git add -A`` - raises
    ResumePreparationError; the caller turns it into a terminal failure.
    """
    if not base_commit_sha:
        raise ResumePreparationError(
            "no base commit recorded; cannot verify against the original base"
        )
    _check_worktree_root(worktree_path, elog)
    head = _git_step(["rev-parse", "HEAD"], worktree_path, 30, elog,
                     "could not read worktree HEAD").stdout.strip()
    if not head:
        raise ResumePreparationError("could not read worktree HEAD: empty output")
    if head != base_commit_sha:
        _git_step(["reset", "--mixed", base_commit_sha], worktree_path, 60, elog,
                  f"could not reset worktree to base {base_commit_sha}")
    status = _git_step(["status", "--porcelain", "--untracked-files=all"], worktree_path,
                       30, elog, "could not read worktree status")
    if status.stdout.strip():
        _git_step(["add", "-A"], worktree_path, 60, elog, "could not stage worktree changes")


def _fail_resume(service: Any, experiment_id: str, now_iso: str, error: str) -> None:
    """Persist the terminal failure of a claimed resume (claim stays in place).

    #932: when the row is no longer in ``verifying`` - cancelled or stalled at
    the same moment - ``_force_status`` intentionally does not overwrite that
    status, so the resume error is not recorded. The skip is logged explicitly
    here instead of happening silently.
    """
    status = service.get_experiment(experiment_id).status
    if status != STATUS_VERIFYING:
        logger.warning(
            "Resume failure of experiment %s not recorded: status is %r, not %r "
            "(_force_status intentionally keeps a cancelled/stalled row)",
            experiment_id, status, STATUS_VERIFYING,
        )
        return
    service._force_status(experiment_id, STATUS_FAILED, ended_at=now_iso, error=error)


def resume_interrupted(
    service: Any, now: datetime, *, repository: str | None = None,
) -> str | None:
    """Claim at most one interrupted run, and verify its original worktree once."""
    now_iso = now.isoformat() if now is not None else _utcnow_iso()
    claimed = _claim_pending(service, now_iso, repository)
    if claimed is None:
        return None
    experiment_id = str(claimed["id"])
    try:
        _resume_claimed(service, experiment_id, claimed)
    except Exception as exc:  # noqa: BLE001 - every failure must become terminal
        phase = "preparation" if isinstance(exc, ResumePreparationError) else "verification"
        error = f"resume_interrupted: {phase} failed: {type(exc).__name__}: {exc}"[:1000]
        logger.warning("Resume of experiment %s failed: %s", experiment_id, error)
        try:
            _fail_resume(service, experiment_id, now_iso, error)
        except Exception as fail_exc:  # noqa: BLE001 - #932: log, then let the tick see it
            # The claim still prevents a loop; the row stays in its prior
            # status and the tick caller logs/alerts on the propagated error.
            logger.warning(
                "Could not record the resume failure of experiment %s: %s",
                experiment_id, fail_exc,
            )
            raise
    return experiment_id


def _resume_claimed(service: Any, experiment_id: str, claimed: dict[str, Any]) -> None:
    elog = service.get_experiment_logger(experiment_id)
    elog.info(
        "verifying", "resume_interrupted_started",
        f"Resuming interrupted experiment {experiment_id} without a coding-provider call",
        base_commit_sha=claimed["base_commit_sha"], worktree_path=claimed["worktree_path"],
    )
    worktree_path = claimed["worktree_path"]
    if not worktree_path or not Path(str(worktree_path)).is_dir():
        raise ResumePreparationError("parked worktree is missing, nothing to verify")
    _stage_worktree(str(worktree_path), claimed["base_commit_sha"], elog)
    # Keep the ORIGINAL base commit on the row: verification must measure the
    # whole implementation against it, not against whatever HEAD happens to be.
    if service.get_experiment(experiment_id).status != STATUS_VERIFYING:
        return
    result = service._verify(experiment_id, str(worktree_path), elog, allow_timing_model_calls=False)
    elog.info(
        "verifying", "resume_interrupted_finished",
        f"Resume of experiment {experiment_id} ended {result.status}",
        outcome=result.status, error=result.error,
    )
