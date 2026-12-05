"""Resume a restart-interrupted run once, with zero coding-provider calls (#927).

Part 1 (#926) parks a restart-interrupted run whose worktree holds finished
implementation work as ``resume_pending=1``. This module verifies such a run
exactly once by re-running the normal verifier on the parked worktree - no
selection, planning or implementation worker is ever called. Not wired into
the tick yet.
"""

from __future__ import annotations

import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from .git_utils import _run_git
from .models import STATUS_FAILED, STATUS_VERIFYING
from .text_utils import _utcnow_iso

logger = logging.getLogger("modules.experiment_service")

_CLAIM_COLUMNS = (
    "id", "goal", "status", "worktree_path", "base_commit_sha",
    "resume_pending", "resume_count",
)


def _claim_pending(service: Any) -> dict[str, Any] | None:
    """Claim at most one parked row through one conditional UPDATE.

    The UPDATE re-checks ``resume_pending=1 AND resume_count=0`` for the picked
    id, so two ticks can never both claim the same row: the loser's UPDATE
    matches zero rows. ``resume_count=1``/``resume_pending=0`` are committed
    before any other work, so a crash during the resume can never loop.
    Returns the claimed row, or None when nothing is pending. NULL counts as 0
    for rows written before the columns existed.
    """
    with service._lock, service._conn:
        candidate = service._conn.execute(
            f"SELECT {', '.join(_CLAIM_COLUMNS)} FROM experiments "
            "WHERE COALESCE(resume_pending, 0)=1 AND COALESCE(resume_count, 0)=0 "
            "ORDER BY created_at ASC, id ASC LIMIT 1",
        ).fetchone()
        if candidate is None:
            return None
        cursor = service._conn.execute(
            "UPDATE experiments SET resume_count=1, resume_pending=0 "
            "WHERE id=? AND COALESCE(resume_pending, 0)=1 AND COALESCE(resume_count, 0)=0",
            (candidate["id"],),
        )
        if cursor.rowcount != 1:
            return None  # another tick claimed the same row first
        return dict(candidate)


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
    """Persist the terminal failure of a claimed resume (claim stays in place)."""
    service._force_status(experiment_id, STATUS_FAILED, ended_at=now_iso, error=error)


def resume_interrupted(service: Any, now: datetime) -> str | None:
    """Verify one ``resume_pending`` run once; no coding-provider call (#927).

    Claims at most one row with ``resume_pending=1`` and ``resume_count=0``
    through a single conditional UPDATE and marks it claimed (``resume_count=1``,
    ``resume_pending=0``) before any other work, so a crash during the resume
    never loops and two ticks cannot both claim it. The parked worktree is
    staged whole (``git add -A``, untracked files included) and verified
    against the ORIGINAL base commit - the row's ``base_commit_sha`` is left
    untouched - so the diff, whitespace check and quality-gate paths cover the
    whole implementation. A pass leaves the experiment ``succeeded`` with its
    verified worktree, exactly what the existing adoption path consumes; a
    failure is the normal needs_review/failed result and, the row no longer
    being pending, now counts as an attempt.

    Any exception after the claim (worktree preparation or the verifier
    itself) is persisted as a terminal ``failed`` status with its error, so the
    row never stays in its prior interrupted state. Only a failure to write
    that status propagates; the persisted claim still prevents a loop.

    Returns the claimed experiment id, or None when no run is pending. Not
    wired into the tick yet.
    """
    claimed = _claim_pending(service)
    if claimed is None:
        return None
    experiment_id = str(claimed["id"])
    now_iso = now.isoformat() if now is not None else _utcnow_iso()
    try:
        _resume_claimed(service, experiment_id, claimed)
    except Exception as exc:  # noqa: BLE001 - every failure must become terminal
        phase = "preparation" if isinstance(exc, ResumePreparationError) else "verification"
        error = f"resume_interrupted: {phase} failed: {type(exc).__name__}: {exc}"[:1000]
        logger.warning("Resume of experiment %s failed: %s", experiment_id, error)
        _fail_resume(service, experiment_id, now_iso, error)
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
    service._force_status(experiment_id, STATUS_VERIFYING, error=None, ended_at=None)
    result = service._verify(experiment_id, str(worktree_path), elog)
    elog.info(
        "verifying", "resume_interrupted_finished",
        f"Resume of experiment {experiment_id} ended {result.status}",
        outcome=result.status, error=result.error,
    )
