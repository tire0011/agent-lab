"""Resume a restart-interrupted run once, with zero coding-provider calls (#927).

Part 1 (#926) parks a restart-interrupted run whose worktree holds finished
implementation work as ``resume_pending=1``. This module verifies such a run
exactly once by re-running the normal verifier on the parked worktree - no
selection, planning or implementation worker is ever called. Not wired into
the tick yet.
"""

from __future__ import annotations

import logging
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


def _stage_worktree(worktree_path: str, base_commit_sha: str | None, elog: Any) -> None:
    """Stage the whole implementation so the verifier sees all of it.

    A worker may have committed work on top of the base commit; the worktree
    HEAD is reset to the ORIGINAL base commit first, so the verifier's diff,
    whitespace check and quality-gate paths (measured against the base, not
    HEAD) cover the whole implementation. Afterwards every uncommitted change
    - including untracked files - is staged with one ``git add -A`` (#927
    review finding: a snapshot that drops them would verify an empty diff).
    """
    head = _run_git(
        ["rev-parse", "HEAD"], cwd=worktree_path, timeout=30, elog=elog, phase="verifying",
    )
    if (base_commit_sha and head.returncode == 0
            and head.stdout.strip() and head.stdout.strip() != base_commit_sha):
        reset = _run_git(
            ["reset", "--mixed", base_commit_sha], cwd=worktree_path, timeout=60,
            elog=elog, phase="verifying",
        )
        if reset.returncode != 0:
            raise RuntimeError(
                f"could not reset worktree to base {base_commit_sha}: "
                f"{reset.stderr.strip()[:500]}"
            )
    status = _run_git(
        ["status", "--porcelain", "--untracked-files=all"], cwd=worktree_path,
        timeout=30, elog=elog, phase="verifying",
    )
    if status.returncode != 0:
        raise RuntimeError(f"could not read worktree status: {status.stderr.strip()[:500]}")
    if status.stdout.strip():
        add = _run_git(
            ["add", "-A"], cwd=worktree_path, timeout=60, elog=elog, phase="verifying",
        )
        if add.returncode != 0:
            raise RuntimeError(f"could not stage worktree changes: {add.stderr.strip()[:500]}")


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

    Returns the claimed experiment id, or None when no run is pending. A hard
    crash propagates, but the persisted claim means the run is never resumed
    again. Not wired into the tick yet.
    """
    claimed = _claim_pending(service)
    if claimed is None:
        return None
    experiment_id = str(claimed["id"])
    now_iso = now.isoformat() if now is not None else _utcnow_iso()
    elog = service.get_experiment_logger(experiment_id)
    elog.info(
        "verifying", "resume_interrupted_started",
        f"Resuming interrupted experiment {experiment_id} without a coding-provider call",
        base_commit_sha=claimed["base_commit_sha"], worktree_path=claimed["worktree_path"],
    )
    worktree_path = claimed["worktree_path"]
    if not worktree_path or not Path(str(worktree_path)).is_dir():
        service._force_status(
            experiment_id, STATUS_FAILED, ended_at=now_iso,
            error="resume_interrupted: parked worktree is missing, nothing to verify",
        )
        return experiment_id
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
    return experiment_id
