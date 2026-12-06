"""Tick-time retirement of parked ``needs_review`` experiments (#897).

A ``needs_review`` experiment whose linked GitHub issues are all closed (or
that has no linked issue and is older than the age limit) will never be
adopted, yet it keeps its worktree on disk and stays eligible for parked
re-verification. :meth:`RetirementMixin.retire_orphaned_needs_review` runs from
the initiative tick and retires such experiments: a final ``retired`` status,
the worktree removed, and a log event. Running experiments are never touched -
only rows still in ``needs_review`` are candidates, and the status change is a
conditional transition, so a run that moved on in between is left alone.

Issue states cost one GitHub read per issue per cache-TTL window: the reader
is only called on a cache miss, and results are persisted in
``github_issue_state_cache`` so repeated ticks stay cheap. An unreadable issue
is treated as unknown and never retires anything.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from modules.redaction import sanitized_reason
from modules.run_store import insert_activity

from ..git_utils import _run_git
from ..models import (
    STATUS_NEEDS_REVIEW,
    STATUS_RETIRED,
    Experiment,
    _row_to_experiment,
)
from ..text_utils import _utcnow_iso
from .core import _ADOPTION_TERMINAL_STATUSES, _parse_utc


logger = logging.getLogger("modules.experiment_service")

# A parked experiment with no linked issue is retired once it is older than this.
NO_ISSUE_MAX_AGE_DAYS = 14.0

ISSUE_STATE_CACHE_TTL_ENV_VAR = "NEXUS_ISSUE_STATE_CACHE_SECONDS"
DEFAULT_ISSUE_STATE_CACHE_TTL_SECONDS = 6 * 60 * 60

# Every "GitHub Issue #N" mention in the goal links the experiment to that
# issue, not only the leading one (reverify uses the same pattern).
_GOAL_ISSUE_RE = re.compile(r"\bGitHub\s+Issue\s+#(\d+)\b", re.IGNORECASE)

_VALID_STATES = {"open", "closed"}

# Mailbox task states in which the task worker still owns the experiment's
# outcome: it will finalize the task (or Nexus is deciding what follows), so
# the experiment is left alone until the task has ended (#897 review).
_OPEN_MAILBOX_TASK_STATES = ("queued", "submitted", "running", "nexus_deciding")


def issue_state_cache_ttl_seconds(raw: str | None = None) -> float:
    """Configured issue-state cache TTL in seconds; ``0`` disables caching."""
    value = raw if raw is not None else os.environ.get(ISSUE_STATE_CACHE_TTL_ENV_VAR)
    if value is None or not str(value).strip():
        return float(DEFAULT_ISSUE_STATE_CACHE_TTL_SECONDS)
    try:
        seconds = float(str(value).strip())
    except ValueError:
        logger.warning("ignoring invalid %s value; using the default", ISSUE_STATE_CACHE_TTL_ENV_VAR)
        return float(DEFAULT_ISSUE_STATE_CACHE_TTL_SECONDS)
    if seconds < 0 or seconds != seconds or seconds == float("inf"):
        return float(DEFAULT_ISSUE_STATE_CACHE_TTL_SECONDS)
    return seconds


@dataclass
class RetirementResult:
    """What one retirement pass did, for logging and tests."""

    retired: list[str] = field(default_factory=list)
    # experiment id -> why it stayed in ``needs_review``
    kept: dict[str, str] = field(default_factory=dict)
    # experiment id -> why its worktree could not be removed
    errors: dict[str, str] = field(default_factory=dict)
    # How many GitHub issue-state reads the pass actually performed (cache misses).
    issue_reads: int = 0
    # Already-retired experiments whose leftover worktree this pass removed.
    worktrees_removed_on_retry: list[str] = field(default_factory=list)


def linked_issue_numbers(conn: sqlite3.Connection, experiment: Experiment) -> list[int]:
    """Resolve stored issue links and explicit GitHub Issue references."""
    numbers: set[int] = set()
    for table in ("github_experiment_links", "github_issue_progress", "github_work_links"):
        try:
            rows = conn.execute(
                f"SELECT issue_number FROM {table} WHERE experiment_id = ?",
                (experiment.id,),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                raise
            continue
        numbers.update(int(row[0]) for row in rows if row[0] is not None)
    if experiment.source_type == "issue" and str(experiment.source_id).isdigit():
        numbers.add(int(experiment.source_id))
    numbers.update(int(match.group(1)) for match in _GOAL_ISSUE_RE.finditer(experiment.goal or ""))
    return sorted(numbers)


class RetirementMixin:
    """Retirement pass of :class:`ExperimentService` (#897)."""

    def retire_orphaned_needs_review(
        self,
        issue_state_reader: Callable[[int], str | None] | None = None,
        *,
        now: datetime | None = None,
        no_issue_max_age_days: float = NO_ISSUE_MAX_AGE_DAYS,
        cache_ttl_seconds: float | None = None,
    ) -> RetirementResult:
        """Retire parked experiments nothing will ever adopt.

        An experiment in ``needs_review`` is retired when every issue linked to
        it (work-tracking link, progress link, ``source_id``, or a goal mention)
        is closed, or when it has no linked issue and is older than
        ``no_issue_max_age_days``. ``issue_state_reader`` maps an issue number to
        ``"open"``/``"closed"`` (or ``None`` when unknown); its results are
        cached in ``github_issue_state_cache`` for ``cache_ttl_seconds``. With
        ``issue_state_reader=None`` only the no-issue age rule can retire.
        Running experiments are never candidates. Returns what happened.
        """
        now = now or datetime.now(timezone.utc)
        ttl = (
            issue_state_cache_ttl_seconds()
            if cache_ttl_seconds is None
            else max(0.0, float(cache_ttl_seconds))
        )
        age_limit = timedelta(days=max(0.0, float(no_issue_max_age_days)))
        result = RetirementResult()
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM experiments WHERE status = ? ORDER BY created_at, id",
                (STATUS_NEEDS_REVIEW,),
            ).fetchall()
        seen: dict[int, str | None] = {}
        for row in rows:
            experiment = _row_to_experiment(row)
            issues = self._linked_issue_numbers(experiment)
            if not issues:
                created = _parse_utc(experiment.created_at) or now
                if now - created > age_limit:
                    self._retire(
                        experiment,
                        f"no linked issue and older than {float(no_issue_max_age_days):g} days",
                        result, now,
                    )
                else:
                    result.kept[experiment.id] = "no linked issue and within the age limit"
                continue
            states = [
                self._issue_state_cached(number, issue_state_reader, now, ttl, seen, result)
                for number in issues
            ]
            unknown = [n for n, s in zip(issues, states) if s is None]
            open_issues = [n for n, s in zip(issues, states) if s == "open"]
            if unknown:
                result.kept[experiment.id] = "issue state unknown: " + ", ".join(f"#{n}" for n in unknown)
            elif open_issues:
                result.kept[experiment.id] = "open issue: " + ", ".join(f"#{n}" for n in open_issues)
            else:
                self._retire(
                    experiment,
                    "all linked issues closed: " + ", ".join(f"#{n}" for n in issues),
                    result, now,
                )
        self._retry_retired_worktree_removal(result)
        return result

    def _retry_retired_worktree_removal(self, result: RetirementResult) -> None:
        """Finish retirements whose worktree removal did not happen.

        A crash between the ``retired`` transition and the removal, or a
        removal that failed, leaves a retired experiment with its worktree on
        disk; it is no longer a ``needs_review`` candidate, so this step picks
        it up on the next pass. Already-missing directories cost nothing, and a
        path outside ``worktrees_root`` (refused and recorded once) is skipped
        so a pass does not record the same refusal every tick.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, worktree_path FROM experiments WHERE status = ? "
                "AND worktree_path IS NOT NULL AND worktree_path != '' ORDER BY id",
                (STATUS_RETIRED,),
            ).fetchall()
        root = Path(self.worktrees_root).resolve()
        for row in rows:
            experiment_id = row["id"]
            if experiment_id in result.retired:
                continue  # handled (or recorded) by this pass already
            path = Path(row["worktree_path"])
            if not path.exists() and not path.is_symlink():
                continue
            if path.is_symlink() or root not in path.resolve().parents:
                continue
            if self._has_active_adoption(experiment_id):
                continue
            try:
                self._remove_retired_worktree(experiment_id, path)
            except Exception as exc:  # noqa: BLE001 - one bad worktree must not stop the pass
                error = sanitized_reason(f"{type(exc).__name__}: {exc}")
                result.errors[experiment_id] = error
                self._record_worktree_cleanup_error(experiment_id, str(path), error)
            else:
                result.worktrees_removed_on_retry.append(experiment_id)

    def _open_mailbox_task(self, experiment_id: str) -> str | None:
        """Status of a mailbox task that still owns this experiment, else ``None``."""
        states = ", ".join("?" * len(_OPEN_MAILBOX_TASK_STATES))
        try:
            with self._lock:
                row = self._conn.execute(
                    f"SELECT status FROM mailbox_task_approvals "
                    f"WHERE experiment_id = ? AND status IN ({states}) LIMIT 1",
                    (experiment_id, *_OPEN_MAILBOX_TASK_STATES),
                ).fetchone()
        except sqlite3.OperationalError:
            return None  # no mailbox table in this database
        return str(row[0]) if row is not None else None

    def _linked_issue_numbers(self, experiment: Experiment) -> list[int]:
        """Every GitHub issue linked to the experiment, deduplicated and sorted."""
        with self._lock:
            return linked_issue_numbers(self._conn, experiment)

    def _issue_state_cached(
        self,
        number: int,
        reader: Callable[[int], str | None] | None,
        now: datetime,
        ttl: float,
        seen: dict[int, str | None],
        result: RetirementResult,
    ) -> str | None:
        """State of one issue: cache first, one reader call on a miss."""
        if number in seen:
            return seen[number]
        state: str | None = None
        if ttl > 0:
            with self._lock:
                row = self._conn.execute(
                    "SELECT state, fetched_at FROM github_issue_state_cache WHERE issue_number = ?",
                    (number,),
                ).fetchone()
            if row is not None:
                fetched = _parse_utc(row["fetched_at"])
                cached = str(row["state"]).strip().lower()
                if (
                    cached in _VALID_STATES
                    and fetched is not None
                    and now - fetched <= timedelta(seconds=ttl)
                ):
                    state = cached
        if state is None and reader is not None:
            result.issue_reads += 1
            try:
                raw = reader(number)
            except Exception as exc:  # noqa: BLE001 - an unreadable issue retires nothing
                logger.warning("issue state lookup for #%d failed: %s", number, exc)
                raw = None
            state = str(raw).strip().lower() if raw is not None else None
            if state not in _VALID_STATES:
                state = None
            if state is not None and ttl > 0:
                with self._lock, self._conn:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO github_issue_state_cache "
                        "(issue_number, state, fetched_at) VALUES (?, ?, ?)",
                        (number, state, now.isoformat()),
                    )
        seen[number] = state
        return state

    def _has_active_adoption(self, experiment_id: str) -> bool:
        """Whether an adoption still needs this experiment's worktree."""
        finished = ", ".join("?" * len(_ADOPTION_TERMINAL_STATUSES))
        with self._lock:
            row = self._conn.execute(
                f"SELECT 1 FROM experiment_adoptions "
                f"WHERE experiment_id = ? AND status NOT IN ({finished}) LIMIT 1",
                (experiment_id, *_ADOPTION_TERMINAL_STATUSES),
            ).fetchone()
        return row is not None

    def _retire(
        self, experiment: Experiment, reason: str, result: RetirementResult, now: datetime,
    ) -> None:
        """Move one parked experiment to ``retired`` and remove its worktree."""
        experiment_id = experiment.id
        if self._has_active_adoption(experiment_id):
            result.kept[experiment_id] = "adoption in progress"
            return
        task_status = self._open_mailbox_task(experiment_id)
        if task_status is not None:
            # The mailbox worker has not finalized the task yet; it does so on
            # its next cycle, and the next pass retires the experiment.
            result.kept[experiment_id] = f"mailbox task still {task_status}"
            return
        now_iso = now.isoformat()
        # Conditional transition: only a row still in needs_review moves, so a
        # run that changed state in between is never retired.
        if not self._transition(
            experiment_id, STATUS_NEEDS_REVIEW, STATUS_RETIRED,
            ended_at=experiment.ended_at or now_iso,
        ):
            result.kept[experiment_id] = "no longer needs_review"
            return
        with self._lock, self._conn:
            insert_activity(
                self._conn,
                timestamp=now_iso,
                entity_type="experiment",
                entity_id=experiment_id,
                event="experiment_retired",
                from_status=STATUS_NEEDS_REVIEW,
                to_status=STATUS_RETIRED,
                message=reason[:1000],
            )
        logger.info("experiment %s: retired parked needs_review (%s)", experiment_id[:8], reason)
        self.get_experiment_logger(experiment_id).warning(
            "retirement", "experiment_retired", f"Retired parked experiment: {reason}", reason=reason,
        )
        result.retired.append(experiment_id)

        path_text = experiment.worktree_path
        if not path_text:
            return
        path = Path(path_text)
        if not path.exists() and not path.is_symlink():
            return
        try:
            self._remove_retired_worktree(experiment_id, path)
        except Exception as exc:  # noqa: BLE001 - one bad worktree must not stop the pass
            error = sanitized_reason(f"{type(exc).__name__}: {exc}")
            result.errors[experiment_id] = error
            self._record_worktree_cleanup_error(experiment_id, str(path), error)

    def _remove_retired_worktree(self, experiment_id: str, path: Path) -> None:
        """Remove one retired experiment's worktree directory; row and branch stay."""
        root = Path(self.worktrees_root).resolve()
        if path.is_symlink() or root not in path.resolve().parents:
            raise ValueError(f"refusing to remove {path}: not a directory inside {root}")
        # Re-checked right before deleting: the retirement transition above was
        # atomic, but an adoption may have started since the candidates were listed.
        retired = ", ".join("?" for _ in (STATUS_RETIRED,))
        finished = ", ".join("?" * len(_ADOPTION_TERMINAL_STATUSES))
        with self._lock:
            still_retired = self._conn.execute(
                f"SELECT 1 FROM experiments e WHERE e.id = ? AND e.status IN ({retired}) "
                "AND NOT EXISTS (SELECT 1 FROM experiment_adoptions a "
                f"WHERE a.experiment_id = e.id AND a.status NOT IN ({finished}))",
                (experiment_id, STATUS_RETIRED, *_ADOPTION_TERMINAL_STATUSES),
            ).fetchone()
        if still_retired is None:
            raise ValueError("refusing to remove worktree: experiment left retired or an adoption is active")

        elog = self.get_experiment_logger(experiment_id)
        try:
            # Unregister the worktree from the main repository; the rmtree below is
            # what actually guarantees the directory is gone.
            _run_git(
                ["worktree", "remove", "--force", str(path)],
                cwd=self.repo_root, elog=elog, phase="retirement",
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("git worktree remove failed for %s: %s", path, exc)
        if path.exists() or path.is_symlink():
            shutil.rmtree(path)

        message = f"Removed worktree {path} of retired experiment"
        with self._lock, self._conn:
            insert_activity(
                self._conn,
                timestamp=_utcnow_iso(),
                entity_type="experiment",
                entity_id=experiment_id,
                event="worktree_removed",
                message=message,
            )
        logger.info("experiment %s: %s", experiment_id, message)
        elog.info("retirement", "worktree_removed", message, worktree_path=str(path))
