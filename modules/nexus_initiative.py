"""Self-initiated work selection for Nexus.

Picks exactly one piece of work per tick, records why, and hands it to the
existing pipeline. Finished but unintegrated work comes first: completing
started work is worth more than starting new work.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from modules import github_authorization
from modules import draft_eligibility, issue_approvals, issue_done_probe
from modules.run_store import insert_activity
from modules.run_store.schema import ACTIVITY_SCHEMA
from modules import review_size_stats
from modules import review_trend
from modules.experiment_evaluation import summarize_error
from modules.experiment_service import policy as goal_policy
from modules.experiment_service.models import PIPELINE_CRASH_ERROR_PREFIX
from modules.no_changes_cause import (
    ANSWERED_WITHOUT_EDIT,
    NO_PUBLISHABLE,
    OTHER,
    has_worker_failure_tokens,
    recorded_cause,
)
from modules.external_issue_runner import parse_target, proposal_body, without_backlinks
from modules.nexus_planner import PROPOSAL_LABEL
from modules.nexus_sources import issue_source
from modules.redaction import sanitized_reason
from modules.run_store import DEFAULT_DB_PATH

logger = logging.getLogger(__name__)

# Work is selected one item at a time. These are the states that mean some
# other part of the pipeline still owns the machine.
_BUSY_EXPERIMENT_STATUSES = ("queued", "selecting", "implementing", "verifying")
_BUSY_ADOPTION_STATUSES = ("queued", "adopting")
_BUSY_APPROVAL_STATUSES = (
    "queued", "approved", "submitted", "running", "nexus_deciding",
    "result_comment_pending",
)

# An adoption in one of these states is not going to move on its own, but the
# experiment behind it succeeded - that is the integration backlog.
_UNFINISHED_ADOPTION_STATUSES = ("not_started", "needs_review", "interrupted")

# A running row only means work in flight if it is recent: stale rows (an
# experiment queued for months, tasks stuck at `running`) would otherwise keep
# the tick busy forever. Six hours sits well clear of a healthy run; too tight
# would start a second experiment beside a slow live one.
_DEFAULT_STALE_AFTER_SECONDS = 6 * 60 * 60

KIND_CAPABILITY_RESUME = "capability_resume"
KIND_INTEGRATION = "integration_backlog"
# The reason of an integration candidate that was never adopted (#538).
_FRESH_ADOPTION = "adoption is not_started"
# Marks a dispatch that used only the local model; it is not in the budget (#541).
_LOCAL_ONLY = "local_only"
# An issue whose last attempt the reviewer blocked: retried at once and free of
# the daily budget, so review findings go straight back to the coder.
REVIEW_RETRY_REASON = "the review blocked the last attempt; retry with its findings"
KIND_ISSUE = "open_issue"
KIND_IDEA = "new_idea"

_DEFAULT_DAILY_BUDGET = 5
_DEFAULT_REFLECTION_TIMEOUT_SECONDS = 5.0
# A restart hand-off can fail without replacing the API process.  Retrying on
# every minute tick adds noise and can contend with recovery work, so failed
# hand-offs get a fixed backoff before another attempt.
_SERVICE_RESTART_COOLDOWN = timedelta(minutes=30)
# Open proposals beyond this many are not added to (#354): they wait for review.
_MAX_OPEN_PROPOSALS = 3

# A failed issue experiment may be retried once (#374). needs_review counts as
# a failure too: nobody reviews it in autonomous runs (#185).
_RETRYABLE_EXPERIMENT_STATUSES = ("failed", "timed_out", "rejected", "interrupted", "needs_review")
_MAX_ISSUE_ATTEMPTS = 2
# Attempts that all passed the tests and stopped only at the review get one
# more: each was close, and the retry goes back to the same reviewer.
_MAX_REVIEW_BLOCKED_ATTEMPTS = 3
# An open issue that used up its attempts is reported, not dropped silently
# (#457). It stays unselectable until a human acts, unless only pipeline crashes
# stopped it (#467): those end with a newer commit on origin/main.
DECISION_SKIPPED_ATTEMPTS_EXHAUSTED = "skipped_attempts_exhausted"

# #1115: after a host blocker (a fetch that still fails after the worktree
# heal) the tick starts no new experiments for this long, so a broken host
# git cannot burn attempt after attempt within one tick storm.
_HOST_BLOCKER_COOLDOWN = timedelta(minutes=5)
DECISION_HOST_BLOCKER = "host_blocker"

# #1130: after this many identical host-blocker errors the dispatch stays
# paused until a local git health check succeeds - the 5-minute cooldown
# alone let 25 experiments fail on the same broken git on 2026-12-18.
_HOST_BLOCKER_REPEAT_THRESHOLD = 2
# How many recent host-blocker rows are inspected for identical failures.
_HOST_BLOCKER_LOOKBACK = 20
# #1143: only identical failures this recent count as "persistent". Without an
# age bound, ancient identical rows keep the guard engaged forever and force a
# git health check on every tick - and a health check failing for an unrelated
# reason would then pause dispatch indefinitely. If the host git is still
# broken after the window, new attempts fail again and re-engage the guard.
_HOST_BLOCKER_REPEAT_WINDOW = timedelta(hours=1)
# #1131: after repeated identical host-blocker errors, dispatch stays locked
# for this long even when the git health check passes - the health check can
# succeed while the underlying cause (e.g. a remote rejecting fetches) is
# still broken, and the 2026-12-18 incident showed 25 experiments dying on
# the same error within three hours.
_HOST_BLOCKER_REPEAT_LOCK = timedelta(minutes=30)

# #1130: after an idle decision, suppress paid/subscription planner calls for
# this long when the task situation (the set of open issues) is unchanged.
PLANNER_IDLE_SUPPRESSION = timedelta(minutes=30)
_PLANNER_SUPPRESSION_SETTING = "nexus.planner_idle_suppression"

# An issue the goal policy rejects is not sent (#408): the experiment would be
# rejected before any work, at the cost of a tick and a budget slot.
DECISION_SKIPPED_GOAL_POLICY = "skipped_goal_policy"
# An issue without a valid approval in the registry (modules.issue_approvals)
# is never dispatched: pending, revoked, content-changed and corrupted records
# all land here. Approvals come only from the trusted private mailbox.
DECISION_SKIPPED_UNAPPROVED_ISSUE = "skipped_unapproved_issue"
# Own proposals release themselves after this wait unless they touch a
# safeguard or the owner said stop (#683); mailbox setting proposal_wait_hours.
PROPOSAL_WAIT_HOURS = 12
PLANNER_PROPOSAL_MARK = "Suggested by the Nexus planning step"
SAFEGUARD_HOLD_MARKER = "<!-- nexus-safeguard-hold -->"
SAFEGUARD_WORDS = (
    "daily budget", "daily_budget", "extra_budget", "_spent_today", "budget limit",
    "approval", "issue_approvals", "trusted", "sudo", "sudoers", "setup-nexus",
    "setup-llama", "permission", "denylist", "goal policy", "main guard", "main_guard",
    "nexus_reviewer", "review rule", "paused", "mailbox command", "process_command",
    "proposal label", "proposal_wait",
)
# Every external coding provider is cooling down after a usage limit (#753):
# nothing paid starts; detail holds the earliest reset time.
DECISION_PROVIDERS_COOLING_DOWN = "providers_cooling_down"
# Loop guard (#753): more than this many experiments on one issue ending within
# _LOOP_GUARD_WINDOW without publishable changes stop that issue for
# _LOOP_GUARD_PAUSE, whatever the provider.
DECISION_SKIPPED_LOOP_GUARD = "skipped_loop_guard"
_LOOP_GUARD_MAX_NO_CHANGE = 3
_LOOP_GUARD_WINDOW = timedelta(hours=1)
_LOOP_GUARD_PAUSE = timedelta(hours=6)
_NO_CHANGE_STATUSES = ("failed", "timed_out", "rejected", "interrupted", "needs_review", "cancelled")
# Empty-diff guard (#917): once this many experiments on one issue ended with an
# empty publishable diff (the "no publishable changes" checkpoint stop), the
# issue is not auto-retried anymore and a marker comment is posted on it, so
# one unsatisfiable issue cannot burn attempts indefinitely (the #745 pattern).
DECISION_SKIPPED_EMPTY_DIFF_GUARD = "skipped_empty_diff_guard"
_EMPTY_DIFF_GUARD_MAX_ENDS = 2
EMPTY_DIFF_GUARD_MARKER = "<!-- nexus-empty-diff-guard -->"
# The planner split an issue into parts (#626); detail holds the part numbers.
DECISION_SPLIT = "split"
_MAX_SPLIT_DEPTH = 2
_SPLIT_MARKER = "<!-- nexus-split-depth: {depth} -->"
_SPLIT_DEPTH_RE = re.compile(r"<!-- nexus-split-depth: (\d+) -->")
# #827: the local 'simpler design' note shown to the planner next to a
# trend-guarded issue, capped so one note cannot flood the planning prompt.
_SPLIT_NOTE_CHARS = 600


def _split_depth(body: str) -> int:
    match = _SPLIT_DEPTH_RE.search(body or "")
    return int(match.group(1)) if match else 0
# The owner paused Nexus: no new work, no adoption, no retries. Experiments
# already running finish.
DECISION_PAUSED = "paused"

# Owner 2026-12-04: a question about an issue goes onto the issue, and Nexus
# leaves the issue alone until someone answers there. The same wait follows
# when picking an issue twice in a row started no work (#707 was picked 15
# times, #891 10 times, without a result).
WAITING_MARKER = "<!-- nexus-waiting-for-answer -->"
DECISION_NO_WORK = "dispatch_no_work"
DECISION_WAITING_ON_ISSUE = "waiting_on_issue"
DECISION_CLOSED_AS_DONE = "closed_as_done"
# Owner 2026-12-14: with nothing workable Nexus sat idle for hours (39 idle
# ticks on one morning). Then the planner opens the next step itself, at most
# once per IDLE_REFILL_EVERY; a step touching a safeguard stays a proposal.
DECISION_IDLE_REFILL = "idle_refill"
EU_PROPOSAL_MARK = "EU direction (owner 2026-12-16)"
EU_MAX_OPEN = 3  # owner 2026-12-18: at most 3 open EU steps
# Issues of other European projects. Owner 2026-12-26: searched daily and
# worked at once, ahead of Nexus' own work, one open at a time.
EXTERNAL_ISSUE_MARK = "External issue (owner 2026-12-23)"
# Set by the owner: Nexus submits the finished patch (external_pull_request).
SUBMIT_LABEL = "submit"
DECISION_EXTERNAL_SEARCH = "external_search"
# A search often ends at once because the issue turns out to be taken.
EXTERNAL_SEARCHES_PER_DAY = 3
EXTERNAL_ISSUE_NOTE = (
    EXTERNAL_ISSUE_MARK + ": Nexus prepares a patch in its own checkout "
    "without waiting for a release (owner 2026-12-26). The patch is reviewed "
    "before it is submitted. This step posts nothing to the project."
)
EU_PROPOSAL_NOTE = (
    EU_PROPOSAL_MARK + ": this step runs in tire0011/ai-research-graph and "
    "Nexus merges it there when its tests pass (owner 2026-12-18: no approval "
    "needed for work on ai-research-graph); nothing is posted anywhere else."
)


def is_eu_step(title: Any, body: Any) -> bool:
    """A step in tire0011/ai-research-graph: marked, or named so by its title.

    The planner also proposes such steps outside the EU direction, without the
    mark; #1260 then ran twice in agent-lab, where there was nothing to change.
    """
    return EU_PROPOSAL_MARK in str(body or "") or str(title or "").lower().startswith("ai-research-graph:")


IDLE_REFILL_EVERY = timedelta(hours=6)
IDLE_REFILL_MARK = "Opened by the Nexus planning step because no open issue was workable."
_MAX_NO_WORK_PICKS = 2
_MIN_DONE_CHARS = 80
# The controller starts its answer like this when the work could not begin.
_NOT_STARTED_RE = re.compile(r"\W*not started\b", re.I)
# Reasons only _check_goal_policy produces. A rejection with one of them is
# known in advance from the goal text, so retrying the same text is pointless.
_GOAL_POLICY_REASON_PREFIXES = tuple(
    prefix for prefix, _ in goal_policy._POLICY_RULE_PREFIXES if prefix.startswith("goal ")
)


def _is_provider_overload(status: Any, error: Any) -> bool:
    """A run that failed because the coding agent's API was overloaded.

    A crash that merely quotes "429" stays a crash: overloads are free of every
    limit, a crash loop must not be.
    """
    from modules.coding_provider import is_provider_overload

    return (
        status == "failed"
        and is_provider_overload(error)
        and not _is_pipeline_crash(status, error)
        and not str(error or "").startswith("tests failed")
    )


def _is_integration_conflict(adoption_status: Any, adoption_reason: Any) -> bool:
    """An adoption stopped only because the branch no longer merges into main (#485).

    The newer text lists the files ("Integrationskonflikt: a.py"); older
    adoptions recorded "Integrationskonflikt beim Cherry-Pick.".
    """
    if adoption_status not in ("needs_review", "failed"):
        return False
    reason = str(adoption_reason or "").strip()
    # The prefix covers both texts.
    return reason.startswith("Integrationskonflikt")


def _is_pipeline_crash(status: Any, error: Any) -> bool:
    """A run Nexus's own pipeline crashed in: no coding work was judged (#467)."""
    return status == "failed" and str(error or "").startswith(PIPELINE_CRASH_ERROR_PREFIX)


def _is_host_blocker(status: Any, error: Any) -> bool:
    """A run blocked by a host-level fault, not the issue's code (#1115, #1305).

    A fetch that still fails after the worktree-admin heal is a host blocker:
    the issue's attempt is not counted and the tick stops starting new work.
    A timing check that failed closed on a host fault is not counted either,
    but holds only its own issue until main moves.
    """
    from modules.git_worktree_health import HOST_BLOCKER_ERROR_PREFIX
    from modules.timing_check import host_fault

    text = str(error or "")
    if status == "needs_review":
        prefix = "timing check failed closed: "
        return text.startswith(prefix) and host_fault(text[len(prefix):])
    return status == "failed" and text.startswith(HOST_BLOCKER_ERROR_PREFIX)


def _is_goal_policy_rejection(status: Any, error: Any) -> bool:
    return status == "rejected" and str(error or "").startswith(_GOAL_POLICY_REASON_PREFIXES)


#: Causes that mark a genuine empty-diff end (#917): the checkpoint found no
#: publishable changes after a worker run that was not a failure, limit or
#: format error. Every other recorded cause (limit_or_timeout, edit_format,
#: outside_worktree, already_on_main) has its own handling and must not
#: consume the empty-diff allowance.
_EMPTY_DIFF_QUALIFYING_CAUSES = (ANSWERED_WITHOUT_EDIT, OTHER)


def _is_qualifying_empty_diff_end(status: Any, error: Any) -> bool:
    """#917: does this ended experiment count as an empty-diff end?

    Only a ``needs_review`` end whose error carries the no-publishable
    checkpoint stop counts. A failed or timed-out worker run whose
    interrupted checkpoint appended the same text is a worker failure, not
    an empty diff, and must not consume the two-end allowance - neither via
    its recorded ``no_changes_cause`` token nor, for pre-#909 runs without a
    token, via the failure/limit/format tokens in its error.
    """
    text = str(error or "")
    if status != "needs_review" or NO_PUBLISHABLE not in text:
        return False
    if _is_goal_policy_rejection(status, text) or _is_provider_overload(status, text):
        return False
    cause = recorded_cause(text)
    if cause is not None:
        return cause in _EMPTY_DIFF_QUALIFYING_CAUSES
    # No recorded cause (pre-#909 run): genuine empty-diff ends are plain
    # checkpoint stops, so any worker failure/limit/format token excludes it.
    return not has_worker_failure_tokens(text)


_NEXUS_BRANCH_RE = re.compile(r"^nexus/(\d+)-")
_PR_TRACKS_RE = re.compile(r"^Tracks #(\d+)", re.MULTILINE)
_MAX_STALE_PR_CLOSES = 10


def _gate_preflight_enabled() -> bool:
    return os.environ.get("NEXUS_GATE_PREFLIGHT", "1").strip().lower() not in {"0", "false", "no", "off"}


def _preflight_issue_text(candidate: "Candidate") -> str:
    return f"{candidate.title}\n\n{candidate.payload.get('body') or ''}"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _policy_hash() -> str:
    """Hash of the policy module: a changed policy may judge an issue anew."""
    try:
        return _sha256(Path(goal_policy.__file__).read_bytes())
    except OSError:
        return ""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _host_blocker_signature(error: str) -> str:
    """Normalize a host-blocker error for identical-failure counting (#1130).

    Strips the prefix and collapses whitespace so the same underlying git
    failure produces the same signature across attempts.
    """
    from modules.git_worktree_health import HOST_BLOCKER_ERROR_PREFIX

    text = error[len(HOST_BLOCKER_ERROR_PREFIX):] if error.startswith(HOST_BLOCKER_ERROR_PREFIX) else error
    return " ".join(text.split())[:300]


def _parse_timestamp(value: Any) -> datetime | None:
    """Parse the ISO timestamps the store writes, in either offset spelling."""
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _last_reason(attempts: dict[str, tuple[str, str]]) -> str:
    """The newest of ``experiment -> (when, why)``, safe to show on GitHub."""
    return sanitized_reason(" ".join(max(attempts.values())[1].split())) or "no reason recorded"


#: ``detail`` of a dispatch paid from ``extra_budget_<provider>``.
PROVIDER_EXTRA_PREFIX = "provider_extra:"


@dataclass(slots=True)
class Candidate:
    kind: str
    ref: str
    title: str
    reason: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class InitiativeDecision:
    """What the tick decided, and why. Persisted before anything is dispatched."""

    # "dispatched" | "idle" | "busy" | "budget_exhausted" | "error"
    # | "skipped_goal_policy" | "skipped_attempts_exhausted"
    decision: str
    candidate: Candidate | None = None
    considered: list[Candidate] = field(default_factory=list)
    detail: str = ""
    tick_id: str = ""

    @property
    def acted(self) -> bool:
        return self.decision == "dispatched"


class NexusInitiativeService:
    """Choose and start one piece of Nexus's own work per tick."""

    def __init__(
        self,
        *,
        db_path: str = DEFAULT_DB_PATH,
        experiment_service: Any,
        adoption_service: Any | None = None,
        controller: Any | None = None,
        issue_lister: Callable[[], list[dict[str, Any]]] | None = None,
        idea_lister: Callable[[], list[Any]] | None = None,
        daily_budget: int | None = None,
        stale_after_seconds: int | None = None,
        planner: Any | None = None,
        issue_commenter: Callable[[int, str], None] | None = None,
        proposal_creator: Callable[[str, str], None] | None = None,
        eu_candidate_reader: Callable[[], str] | None = None,
        eu_repo_runner: Any | None = None,
        external_issue_runner: Any | None = None,
        proposal_counter: Callable[[], int] | None = None,
        decision_lister: Callable[[], list[dict[str, str]]] | None = None,
        diagnostics_client: Callable[[], dict[str, Any]] | None = None,
        checkout_revision: Callable[[], str] | None = None,
        restart_hook: Callable[[], None] | None = None,
        main_commit_date: Callable[[], str] | None = None,
        repository: str | None = None,
        drift_reader: Callable[[str, str | None], dict[str, Any]] | None = None,
        issue_creator: Callable[[str, str], int | None] | None = None,
        issue_closer: Callable[[int, str], None] | None = None,
        proposal_releaser: Callable[[int, str], None] | None = None,
        pr_lister: Callable[[], list[dict[str, Any]]] | None = None,
        stale_pr_closer: Callable[[int, int, str, bool], bool] | None = None,
        reflection_sweep: Callable[..., Any] | None = None,
        reflection_timeout_seconds: float | None = None,
        lessons_sweep: Callable[..., Any] | None = None,
        reverification_launcher: Callable[[], None] | None = None,
        # #827: (issue number, issue body, latest review findings) -> a short
        # 'simpler design' note from the free local model, or None. Best
        # effort: the split runs without the note when the call fails.
        split_note_writer: Callable[[int, str, str], str | None] | None = None,
        # #1216: (branch) -> True when the branch still exists on origin; a
        # split part gets the prior-code note only then. Default: git
        # ls-remote; a failed probe means no note.
        origin_branch_probe: Callable[[str], bool] | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.experiment_service = experiment_service
        self.adoption_service = adoption_service
        self.controller = controller
        self._issue_lister = issue_lister
        self._reverification_launcher = reverification_launcher
        self._idea_lister = idea_lister
        # Planning step (#354): which open issue is the most useful next one.
        self._planner = planner
        self._issue_commenter = issue_commenter
        self._proposal_creator = proposal_creator
        self._eu_candidate_reader = eu_candidate_reader
        self._eu_repo_runner = eu_repo_runner
        self._external_issue_runner = external_issue_runner
        # Splitting a stuck or large issue into parts (#626).
        self._issue_creator = issue_creator
        self._issue_closer = issue_closer
        # #827: the free local 'simpler design' note before a split, and the
        # notes already written (keyed by issue and reason, so an unchanged
        # issue is not asked again on every tick).
        self._split_note_writer = split_note_writer
        self._split_notes: dict[tuple[int, str, str, str], str] = {}
        # #1216: how a split checks that a size-stopped attempt's branch
        # still exists on origin before its parts point at that code.
        self._origin_branch_probe = origin_branch_probe
        # Open Nexus PRs whose issue is closed (split parts done, owner closed
        # it) are closed too, so finished work does not leave PRs behind.
        self._pr_lister = pr_lister
        self._stale_pr_closer = stale_pr_closer
        # Own proposals release themselves after a wait (#683).
        self._proposal_releaser = proposal_releaser
        self._proposal_counter = proposal_counter
        self._decision_lister = decision_lister
        self._diagnostics_client = diagnostics_client
        self._checkout_revision = checkout_revision
        self._restart_hook = restart_hook
        self._main_commit_date = main_commit_date
        self._drift_reader = drift_reader
        if reflection_sweep is None:
            from modules.experiment_reflection import reflect_pending

            reflection_sweep = reflect_pending
        self._reflection_sweep = reflection_sweep
        # #715: phrase stored lesson rules with the local model, best effort.
        if lessons_sweep is None:
            from modules.experiment_lessons import phrase_pending_lessons

            lessons_sweep = phrase_pending_lessons
        self._lessons_sweep = lessons_sweep
        if reflection_timeout_seconds is None:
            try:
                reflection_timeout_seconds = float(
                    os.environ.get(
                        "NEXUS_REFLECTION_TICK_TIMEOUT_SECONDS",
                        str(_DEFAULT_REFLECTION_TIMEOUT_SECONDS),
                    )
                )
            except ValueError:
                reflection_timeout_seconds = _DEFAULT_REFLECTION_TIMEOUT_SECONDS
        self._reflection_timeout_seconds = max(0.0, reflection_timeout_seconds)
        # The repository whose issues this service may execute; checked against
        # the approval registry at candidate scan and again at dispatch.
        self._repository = issue_approvals.normalize_repository(
            repository if repository is not None else os.environ.get("GITHUB_REPOSITORY")
        )
        self._open_proposals = 0
        self._open_proposal_titles: list[str] = []
        self._exhausted_issues: list[dict[str, Any]] = []
        self._exhausted_bodies: dict[int, str] = {}
        self._exhausted_trust: dict[int, bool] = {}
        self._planner_called = False
        self._current_tick_id: str | None = None
        # #1143: whether the planner actually ran during the current tick. Only
        # an idle outcome the planner really delivered may start or renew the
        # suppression window; an idle recorded on a planner-suppressed tick (or
        # before planning) is not a fresh verdict and must not renew it.
        self._planner_ran_this_tick = False
        # #1143: per-tick cache of the open issue numbers, so the suppression
        # check and the suppression record do not each spend a GitHub
        # issue-list call. Keyed by tick id; cleared at every tick start.
        self._open_issue_numbers_cache: tuple[str, frozenset[int]] | None = None
        # #928: issues whose restart-interrupted experiment the tick resumed
        # before planning; no new experiment (paid start) for them this tick.
        self.resumed_issue_numbers: set[int] = set()
        self.before_planning: Callable[[], InitiativeDecision | None] | None = None
        if daily_budget is None:
            raw = os.environ.get("NEXUS_INITIATIVE_DAILY_BUDGET", str(_DEFAULT_DAILY_BUDGET))
            try:
                daily_budget = int(raw)
            except ValueError:
                daily_budget = _DEFAULT_DAILY_BUDGET
        self.daily_budget = max(0, daily_budget)
        if stale_after_seconds is None:
            raw = os.environ.get(
                "NEXUS_INITIATIVE_STALE_AFTER_SECONDS", str(_DEFAULT_STALE_AFTER_SECONDS)
            )
            try:
                stale_after_seconds = int(raw)
            except ValueError:
                stale_after_seconds = _DEFAULT_STALE_AFTER_SECONDS
        self.stale_after_seconds = max(60, stale_after_seconds)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._ensure_schema()
        issue_approvals.ensure_issue_approvals_table(self._conn)
        # The owner sets the budget by mailbox; the command line is the default.
        self.daily_budget = max(0, self._budget_setting(self.daily_budget))
        # 0 means no limit; a bonus must not turn that into one.
        if self.daily_budget:
            self.daily_budget += self._extra_budget()

    def close(self) -> None:
        self._conn.close()

    def _ensure_schema(self) -> None:
        self._conn.executescript(ACTIVITY_SCHEMA)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS nexus_done_comments "
            "(repository TEXT, issue INTEGER, PRIMARY KEY(repository, issue))"
        )
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nexus_initiative_log (
                    tick_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    source_kind TEXT,
                    source_ref TEXT,
                    reason TEXT,
                    considered_json TEXT,
                    detail TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_initiative_created
                ON nexus_initiative_log(created_at)
                """
            )

    # ---- state inspection ------------------------------------------------

    def _activity_counts(
        self, table: str, statuses: tuple[str, ...], time_columns: tuple[str, ...]
    ) -> tuple[int, int]:
        """Return ``(active, abandoned)`` row counts for the given states."""
        placeholders = ",".join("?" for _ in statuses)
        try:
            rows = self._conn.execute(
                f"SELECT * FROM {table} WHERE status IN ({placeholders})", statuses
            ).fetchall()
        except sqlite3.OperationalError:
            # Table not present in this database yet - nothing can be busy in it.
            return (0, 0)
        cutoff = _utcnow() - timedelta(seconds=self.stale_after_seconds)
        active = abandoned = 0
        for row in rows:
            keys = row.keys()
            # The latest timestamp on the row: a running experiment has no
            # ended_at, and judging it by its creation time would call a long
            # healthy run abandoned.
            stamps = [
                stamp
                for column in time_columns
                if column in keys
                for stamp in (_parse_timestamp(row[column]),)
                if stamp is not None
            ]
            # No readable timestamp counts as active: skipping a tick is cheap,
            # starting work beside a real run is not.
            claimed_resume = (
                table == "experiments" and "resume_started_at" in keys
                and row["resume_started_at"] and not row["resume_finished_at"]
            )
            if claimed_resume or not stamps or max(stamps) >= cutoff:
                active += 1
            else:
                abandoned += 1
        return (active, abandoned)

    def busy_reason(self) -> str | None:
        """Return why Nexus is occupied, or ``None`` when it is free to start work."""
        for table, statuses, columns, label in (
            ("experiments", _BUSY_EXPERIMENT_STATUSES, ("ended_at", "created_at"),
             "an experiment is still running"),
            ("experiment_adoptions", _BUSY_ADOPTION_STATUSES, ("updated_at", "created_at"),
             "an adoption is still running"),
            ("mailbox_task_approvals", _BUSY_APPROVAL_STATUSES, ("updated_at", "created_at"),
             "a mailbox task is still running"),
        ):
            active, _ = self._activity_counts(table, statuses, columns)
            if active:
                return label
        return None

    def abandoned_work(self) -> list[dict[str, Any]]:
        """Rows left in a running state long enough that nothing is driving them.

        Reported rather than acted on: cleaning them up changes lifecycle state
        and belongs to the services that own it.
        """
        found: list[dict[str, Any]] = []
        for table, statuses, columns in (
            ("experiments", _BUSY_EXPERIMENT_STATUSES, ("ended_at", "created_at")),
            ("experiment_adoptions", _BUSY_ADOPTION_STATUSES, ("updated_at", "created_at")),
            ("mailbox_task_approvals", _BUSY_APPROVAL_STATUSES, ("updated_at", "created_at")),
        ):
            _, abandoned = self._activity_counts(table, statuses, columns)
            if abandoned:
                found.append({"table": table, "count": abandoned})
        return found

    def _budget_setting(self, default: int) -> int:
        """The daily budget set through a mailbox `setting` message, else *default*."""
        try:
            row = self._conn.execute(
                "SELECT value FROM service_settings WHERE key = 'nexus.daily_budget'"
            ).fetchone()
            return int(row[0]) if row else default
        except (sqlite3.Error, ValueError, TypeError):
            return default

    def _paused(self) -> bool:
        """The owner paused all new work by mailbox (``paused`` = 1)."""
        return (self._text_setting("nexus.paused") or "0").strip() == "1"

    def _text_setting(self, key: str) -> str | None:
        """A text setting the owner stored by mailbox, else ``None``."""
        try:
            row = self._conn.execute("SELECT value FROM service_settings WHERE key = ?", (key,)).fetchone()
        except sqlite3.Error:
            return None
        return str(row[0]) if row and str(row[0]).strip() else None

    def _extra_budget(self) -> int:
        """Extra starts set by mailbox (``extra_budget``), valid 24 hours (#523)."""
        try:
            row = self._conn.execute(
                "SELECT value, updated_at FROM service_settings WHERE key = 'nexus.extra_budget'"
            ).fetchone()
            if not row:
                return 0
            set_at = datetime.fromisoformat(str(row[1]).replace("Z", "+00:00"))
            if set_at.tzinfo is None:
                set_at = set_at.replace(tzinfo=timezone.utc)
            if _utcnow() - set_at > timedelta(days=1):
                return 0
            return max(0, int(row[0]))
        except (sqlite3.Error, ValueError, TypeError):
            return 0

    def _provider_extra_left(self) -> str | None:
        """A coding provider with unused extra starts, installed and not cooling
        down; ``None`` if there is none. Its allowance per rolling 24 hours is the
        standing ``daily_extra_<provider>`` plus an ``extra_budget_<provider>``
        set within the last 24 hours (both by mailbox)."""
        from modules.coding_provider import (
            PROVIDER_FREE, available_providers, free_available, provider_cooldowns,
        )

        try:
            cooled = provider_cooldowns(db_path=self.db_path)
            providers = [*available_providers(), *([PROVIDER_FREE] if free_available() else [])]
        except Exception:  # noqa: BLE001 - no extra start rather than a broken tick
            return None
        now = _utcnow()
        day_ago = now - timedelta(days=1)
        for provider in providers:
            if provider in cooled:
                continue
            try:
                allowance = 0
                daily = self._conn.execute(
                    "SELECT value FROM service_settings WHERE key = ?",
                    (f"nexus.daily_extra.{provider}",),
                ).fetchone()
                if daily:
                    allowance += int(daily[0])
                row = self._conn.execute(
                    "SELECT value, updated_at FROM service_settings WHERE key = ?",
                    (f"nexus.extra_budget.{provider}",),
                ).fetchone()
                if row:
                    set_at = datetime.fromisoformat(str(row[1]).replace("Z", "+00:00"))
                    if set_at.tzinfo is None:
                        set_at = set_at.replace(tzinfo=timezone.utc)
                    if now - set_at <= timedelta(days=1):
                        allowance += int(row[0])
                if allowance <= 0:
                    continue
                used = self._conn.execute(
                    "SELECT COUNT(*) FROM nexus_initiative_log "
                    "WHERE decision = 'dispatched' AND detail = ? AND created_at >= ?",
                    (PROVIDER_EXTRA_PREFIX + provider, day_ago.isoformat()),
                ).fetchone()[0]
                if allowance > int(used):
                    return provider
            except (sqlite3.Error, ValueError, TypeError):
                continue
        return None

    def _spent_today(self) -> int:
        since = (_utcnow() - timedelta(days=1)).isoformat()
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS n FROM nexus_initiative_log
            WHERE decision = 'dispatched' AND created_at >= ?
              AND COALESCE(reason, '') != ?
            """,
            (since, REVIEW_RETRY_REASON),
        ).fetchone()
        spent = int(row["n"]) if row else 0
        # The first adoption of fresh verified work is not new work (#538).
        # Any repeat counts: the budget is what stops a re-adoption loop.
        spent -= len(self._fresh_adoptions_since(since))
        # Work done only by the local model is free (#541).
        local = self._conn.execute(
            "SELECT COUNT(*) FROM nexus_initiative_log WHERE decision = ? AND created_at >= ?",
            (_LOCAL_ONLY, since),
        ).fetchone()
        spent -= int(local[0]) if local else 0
        # Crashes stay in the budget, unlike overloads (#467): an overload was
        # refused before any work, a crash can come after a paid coding run, and
        # this budget is the only limit across issues on a broken pipeline.
        return max(0, spent - self._overloaded_since(since))

    def _fresh_adoptions_since(self, since: str) -> set[str]:
        """Experiments whose first adoption dispatch since *since* was fresh."""
        rows = self._conn.execute(
            """
            SELECT source_ref, COUNT(*) AS n, MIN(created_at) AS first FROM nexus_initiative_log
            WHERE decision = 'dispatched' AND source_kind = ? AND COALESCE(reason, '') LIKE ?
            GROUP BY source_ref
            """,
            (KIND_INTEGRATION, f"%{_FRESH_ADOPTION}%"),
        ).fetchall()
        return {str(r["source_ref"]) for r in rows if r["n"] == 1 and str(r["first"]) >= since}

    def _preflight_repo(self) -> Any:
        return getattr(self.experiment_service, "repo_root", Path.cwd())

    def _without_preflight_blocked(self, found: list[Candidate]) -> list[Candidate]:
        """Drop issues the preflight already blocked on the current main.

        Without this the same first candidate would be picked, preflighted and
        logged again every tick and later candidates would never be reached
        (#745). A block holds only while main and the issue text are unchanged.
        """
        from modules.gate_preflight import main_sha

        sha = main_sha(self._preflight_repo())
        if sha is None:
            return found
        kept: list[Candidate] = []
        for candidate in found:
            if candidate.kind == KIND_ISSUE:
                row = self._conn.execute(
                    "SELECT detail FROM nexus_initiative_log WHERE decision = 'preflight_blocked' "
                    "AND source_kind = ? AND source_ref = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                    (KIND_ISSUE, candidate.ref),
                ).fetchone()
                if row is not None:
                    try:
                        detail = json.loads(row["detail"] or "{}")
                    except ValueError:
                        detail = {}
                    issue_hash = _sha256(_preflight_issue_text(candidate).encode())
                    if detail.get("main_sha") == sha and detail.get("issue_hash") == issue_hash:
                        continue
            kept.append(candidate)
        return kept

    def _adoption_dispatched_before(self, ref: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM nexus_initiative_log WHERE decision = 'dispatched' AND source_kind = ? AND source_ref = ?",
            (KIND_INTEGRATION, ref),
        ).fetchone()
        return row is not None

    def _overloaded_since(self, since: str) -> int:
        """Experiments since *since* that failed only because the provider was overloaded."""
        try:
            rows = self._conn.execute(
                "SELECT status, error FROM experiments WHERE created_at >= ? AND status = 'failed'",
                (since,),
            ).fetchall()
        except sqlite3.OperationalError:
            return 0
        return sum(1 for r in rows if _is_provider_overload(r["status"], r["error"]))

    # ---- candidate discovery --------------------------------------------

    def _integration_candidates(self) -> list[Candidate]:
        """Experiments that succeeded but were never integrated; highest priority on purpose."""
        placeholders = ",".join("?" for _ in _UNFINISHED_ADOPTION_STATUSES)
        try:
            rows = self._conn.execute(
                f"""
                SELECT e.id AS experiment_id, e.goal AS goal,
                       COALESCE(a.status, 'not_started') AS adoption_status
                FROM experiments e
                LEFT JOIN experiment_adoptions a ON a.experiment_id = e.id
                WHERE e.status = 'succeeded'
                  AND COALESCE(a.status, 'not_started') IN ({placeholders})
                ORDER BY e.ended_at ASC
                """,
                _UNFINISHED_ADOPTION_STATUSES,
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        candidates: list[Candidate] = []
        for row in rows:
            if row["adoption_status"] == "needs_review" and not self._review_may_resume(str(row["experiment_id"])):
                continue
            goal = str(row["goal"] or "").strip().splitlines()
            candidates.append(
                Candidate(
                    kind=KIND_INTEGRATION,
                    ref=str(row["experiment_id"]),
                    title=(goal[0] if goal else "(no goal recorded)")[:200],
                    reason=(
                        "experiment succeeded but adoption is "
                        f"{row['adoption_status']}; verified work is not integrated"
                    ),
                    payload={"adoption_status": str(row["adoption_status"])},
                )
            )
        return candidates

    def _review_may_resume(self, experiment_id: str) -> bool:
        """Whether a ``needs_review`` adoption could get further now.

        Most stop for a lasting reason (a denied path); restarting them every
        tick only used up the budget.
        """
        assess = getattr(self.adoption_service, "assess_failure", None)
        if assess is None:
            return True
        try:
            return bool(assess(experiment_id).retryable)
        except Exception as exc:  # noqa: BLE001 - an unknown answer is not a reason to retry
            logger.warning("initiative: cannot assess adoption %s: %s", experiment_id, exc)
            return False

    def _issue_candidates(self, *, record_skips: bool = True,
                          issues: list[dict] | None = None) -> list[Candidate]:
        # #1368 review: ``issues`` is a tick-scoped open-issue list fetched by
        # the caller (the local-draft path shares one lookup between its skip
        # filter and this scan, so the lister runs at most once per tick).
        # None fetches via the lister exactly as before, for every other caller.
        if issues is None:
            if self._issue_lister is None:
                return []
            try:
                issues = self._issue_lister() or []
            except Exception as exc:  # noqa: BLE001 - a source outage must not stop the tick
                logger.warning("initiative: issue lookup failed: %s", exc)
                return []
        if record_skips:
            open_numbers = {int(i["number"]) for i in issues if i.get("number") is not None}
            self._close_finished_splits(open_numbers)
            self._close_stale_pull_requests(open_numbers)
        from modules.experiment_service.resume import protected_issue_numbers

        linked, exhausted = self._issue_attempts()
        resuming = self.resumed_issue_numbers | protected_issue_numbers(self._conn)
        looping = self._loop_guarded_issues()
        empty_diff = self._empty_diff_guarded_issues()
        reported = self._exhausted_reports()
        review_blocked = self._review_blocked_issues()
        skipped = self._goal_policy_skips()
        policy_hash = _policy_hash()
        candidates: list[Candidate] = []
        self._open_proposals = 0
        self._open_proposal_titles: list[str] = []
        self._open_eu_titles: list[str] = []
        self._external_issue_open = False
        self._exhausted_issues = []
        self._exhausted_bodies = {}
        self._exhausted_trust = {}
        unapproved_skips = self._unapproved_issue_skips()
        for issue in issues:
            number = issue.get("number")
            labels = {
                str(label.get("name") if isinstance(label, dict) else label).lower()
                for label in issue.get("labels") or []
            }
            if EXTERNAL_ISSUE_MARK in str(issue.get("body") or ""):
                self._external_issue_open = True
            if is_eu_step(issue.get("title"), issue.get("body")):
                self._open_eu_titles.append(str(issue.get("title") or ""))
            if PROPOSAL_LABEL in labels:
                # Waits for a human to review it and remove the label (#354),
                # unless it is Nexus' own and the wait is over (#683).
                if record_skips and self._release_own_proposal(issue):
                    continue
                self._open_proposals += 1
                self._open_proposal_titles.append(str(issue.get("title") or ""))
                continue
            if number is None:
                continue
            # Ahead of the out-of-attempts path, so a held issue is not
            # offered for a split either (owner hold 2026-12-16).
            waiting, answer = _waiting_and_answer(issue)
            if waiting:
                logger.info("initiative: issue #%s waits for an answer on the issue", number)
                continue
            if draft_eligibility.starts_later(issue.get("title"), issue.get("body"), _utcnow().date()):
                # 2027-01-01: #1328 cost two coding runs before its date.
                logger.info("initiative: issue #%s skipped: its not-before date is still ahead", number)
                continue
            if int(number) in resuming:
                # #928: the tick resumed this issue's interrupted run before
                # planning; no new paid start for the same issue while that
                # resume is in progress.
                logger.info(
                    "initiative: issue #%s skipped: its interrupted run is pending or was resumed this tick",
                    number,
                )
                continue
            if int(number) in empty_diff:
                # #917: two empty-diff ends stop auto-retries of the issue and
                # post a marker comment on it, ahead of the plain attempts
                # bookkeeping (the #745 pattern).
                self._note_empty_diff_guard(issue, empty_diff[int(number)], record=record_skips)
                continue
            if int(number) in linked:
                if int(number) in exhausted:
                    attempts = exhausted[int(number)]
                    if attempts.get("split_guard") and not self._issue_execution_allowed(issue):
                        # #821 review: an approval revoked or invalidated by an
                        # edit is not offered for a split; the issue is shown
                        # as plainly out of attempts instead.
                        # #827 review: the trend flag goes with it, so no
                        # simpler-design note is written for an unapproved body.
                        attempts = {**attempts, "split_guard": False, "trend_guard": False}
                    self._note_exhausted(issue, attempts, reported, record=record_skips)
                continue
            if int(number) in looping:
                self._note_loop_guard(issue, looping[int(number)], record=record_skips)
                continue
            raw_title = str(issue.get("title") or f"Issue #{number}")
            raw_body = str(issue.get("body") or "")
            # A trusted author may edit an approved issue (typo fixes), so the
            # content-hash check applies only to others. No author: fail closed.
            author_login = github_authorization.api_actor_login(issue.get("author"))
            author_trusted = github_authorization.is_trusted_actor(author_login)
            verdict = issue_approvals.check_execution(
                self._conn,
                repository=self._repository,
                issue_number=int(number),
                title=raw_title,
                body=raw_body,
                skip_content_hash=author_trusted,
                trusted_author=author_trusted,
            )
            if not verdict.allowed:
                if record_skips and str(number) not in unapproved_skips:
                    self._record(
                        InitiativeDecision(
                            DECISION_SKIPPED_UNAPPROVED_ISSUE,
                            candidate=Candidate(KIND_ISSUE, str(number), raw_title[:200], verdict.reason),
                            detail=verdict.reason,
                            tick_id=uuid.uuid4().hex,
                        )
                    )
                    # Once per issue: say why it waits and what unlocks it (SKILL.md).
                    self._comment_waiting_for_approval(int(number), verdict.reason)
                logger.info("initiative: issue #%s not eligible: %s", number, verdict.reason)
                continue
            candidate = Candidate(
                kind=KIND_ISSUE,
                ref=str(number),
                title=raw_title[:200],
                reason=(
                    REVIEW_RETRY_REASON if int(number) in review_blocked
                    else "approved open issue with no experiment working on it"
                ),
                # The validated snapshot: the dispatch boundary re-checks it and
                # the worker receives exactly this, so a later edit cannot change what runs.
                payload={
                    "body": raw_body[:16000] + answer,
                    "raw_title": raw_title,
                    "raw_body": raw_body,
                    "author_trusted": author_trusted,
                },
            )
            if self._fails_goal_policy(candidate, skipped, policy_hash, record=record_skips):
                continue
            result = issue_done_probe.probe(raw_body, str(self._preflight_repo()))
            if record_skips:
                self._record_done_probe(issue, result)
            if result.verdict == "likely_done":
                continue
            if raw_body.strip():
                candidate.payload["done_probe"] = (
                    f"Done probe: {result.verdict} ({result.ratio:.0%} found)"
                )
            candidates.append(candidate)
        if record_skips:
            # Heal a split whose creation was interrupted (#821 review); the
            # exhausted entries above hold the parents' text for the
            # approval re-check inside _split_issue.
            self._resume_incomplete_splits()
        return candidates

    def _record_done_probe(self, issue: dict, result: issue_done_probe.DoneProbe) -> None:
        number = int(issue["number"])
        with self._conn:
            insert_activity(
                self._conn, timestamp=_utcnow().isoformat(), entity_type="issue",
                entity_id=str(number), event="issue_done_probe", to_status=result.verdict,
                message=json.dumps({"issue": number, "verdict": result.verdict, "ratio": result.ratio}),
            )
        if result.verdict != "likely_done" or self._issue_commenter is None:
            return
        marker = "<!-- nexus-done-probe -->"
        if any(marker in str(c.get("body") if isinstance(c, dict) else c)
               for c in issue.get("comments") or []):
            return
        # Reserve before posting, even when concurrent ticks have stale comment lists.
        key = (self._repository or "", number)
        with self._conn:
            if not self._conn.execute(
                "INSERT OR IGNORE INTO nexus_done_comments VALUES (?, ?)", key
            ).rowcount:
                return
        try:
            anchors = ", ".join(f"`{a}`" for a in result.found)
            self._issue_commenter(
                number, f"{marker}\nNexus found these anchors in the checkout: {anchors}. "
                "Skipping a paid start. Please verify the requested behavior and close "
                "this issue if the work is complete.",
            )
        except Exception as exc:
            with self._conn:
                self._conn.execute(
                    "DELETE FROM nexus_done_comments WHERE repository = ? AND issue = ?", key
                )
            logger.warning("initiative: done probe comment failed for #%s: %s", number, exc)

    def _comment_waiting_for_approval(self, number: int, reason: str) -> None:
        if self._issue_commenter is None:
            return
        try:
            self._issue_commenter(
                number,
                "Nexus has not started this issue: it waits for the owner's approval.\n\n"
                f"- rule: `owner-approval-required`\n- reason: {reason}\n"
                "- unlock: the owner approves this issue through the private mailbox. "
                "Editing the issue after approval needs a new approval.\n\n"
                "See SKILL.md for how outside agents take part.",
            )
        except Exception as exc:  # noqa: BLE001 - a comment never blocks the tick
            logger.warning("initiative: approval comment failed for #%s: %s", number, exc)

    def _unapproved_issue_skips(self) -> set[str]:
        """Issue refs already recorded as skipped for missing/invalid approval."""
        try:
            rows = self._conn.execute(
                "SELECT source_ref FROM nexus_initiative_log WHERE decision = ?",
                (DECISION_SKIPPED_UNAPPROVED_ISSUE,),
            ).fetchall()
        except sqlite3.OperationalError:
            return set()
        return {str(row["source_ref"]) for row in rows}

    def _issue_author_trusted(self, issue: dict[str, Any]) -> bool:
        author_login = github_authorization.api_actor_login(issue.get("author"))
        return github_authorization.is_trusted_actor(author_login)

    def _issue_execution_allowed(self, issue: dict[str, Any]) -> bool:
        """The current approval verdict for one listed issue; fails closed.

        Used before a split-guarded issue is offered to the planner and again
        before its children are created (#821 review).
        """
        try:
            number = int(issue.get("number"))
        except (TypeError, ValueError):
            return False
        trusted = self._issue_author_trusted(issue)
        verdict = issue_approvals.check_execution(
            self._conn,
            repository=self._repository,
            issue_number=number,
            title=str(issue.get("title") or f"Issue #{number}"),
            body=str(issue.get("body") or ""),
            skip_content_hash=trusted,
            trusted_author=trusted,
        )
        if not verdict.allowed:
            logger.info("initiative: issue #%s approval check failed: %s", number, verdict.reason)
        return verdict.allowed

    def _execution_allowed(self, candidate: Candidate) -> issue_approvals.ExecutionVerdict:
        """Re-check one issue's approval against the snapshot taken this tick.

        A revocation or content change between candidate scan and dispatch
        cannot slip through.
        """
        return issue_approvals.check_execution(
            self._conn,
            repository=self._repository,
            issue_number=int(candidate.ref),
            title=str(candidate.payload.get("raw_title") or candidate.title),
            body=str(candidate.payload.get("raw_body") or candidate.payload.get("body") or ""),
            skip_content_hash=bool(candidate.payload.get("author_trusted")),
            trusted_author=bool(candidate.payload.get("author_trusted")),
        )

    def enforce_issue_approvals(self) -> list[str]:
        """Cancel running experiments whose issue approval was revoked/rejected.

        Only an explicit ``revoked``/``rejected`` record stops running work; a
        missing record never does, and a content change only blocks new starts.
        Returns the cancelled experiment ids.
        """
        if not self._repository:
            return []
        try:
            rows = self._conn.execute(
                """
                SELECT l.experiment_id AS experiment_id, l.issue_number AS issue_number
                FROM github_experiment_links l
                JOIN experiments e ON e.id = l.experiment_id
                WHERE e.status NOT IN ('rejected', 'succeeded', 'failed', 'timed_out',
                                       'needs_review', 'cancelled', 'interrupted')
                """
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        cancel = getattr(self.experiment_service, "cancel_experiment", None)
        cancelled: list[str] = []
        for row in rows:
            try:
                number = int(row["issue_number"])
            except (TypeError, ValueError):
                continue
            approval = issue_approvals.get_approval(self._conn, self._repository, number)
            if approval is None or approval.status not in (
                issue_approvals.STATUS_REVOKED, issue_approvals.STATUS_REJECTED
            ):
                continue
            experiment_id = str(row["experiment_id"])
            logger.warning(
                "initiative: issue #%s approval is %s; cancelling experiment %s",
                number, approval.status, experiment_id,
            )
            if callable(cancel):
                try:
                    cancel(experiment_id, f"issue_approval_{approval.status}")
                    cancelled.append(experiment_id)
                except Exception as exc:  # noqa: BLE001 - one failure must not stop the sweep
                    logger.warning(
                        "initiative: could not cancel experiment %s for revoked issue #%s: %s",
                        experiment_id, number, exc,
                    )
        return cancelled

    def _review_blocked_issues(self) -> set[int]:
        """Issues whose latest attempt was stopped by the reviewer (#396)."""
        try:
            rows = self._conn.execute(
                """
                SELECT l.issue_number AS issue_number, a.status AS status, a.reason AS reason
                FROM github_experiment_links l
                JOIN experiments e ON e.id = l.experiment_id
                LEFT JOIN experiment_adoptions a ON a.experiment_id = e.id
                ORDER BY e.created_at
                """
            ).fetchall()
        except sqlite3.OperationalError:
            return set()
        latest: dict[int, bool] = {}
        for row in rows:
            try:
                number = int(row["issue_number"])
            except (TypeError, ValueError):
                continue
            latest[number] = review_size_stats.is_review_block(row["status"], row["reason"])
        return {number for number, blocked in latest.items() if blocked}

    def _goal_policy_skips(self) -> set[tuple[str, str, str]]:
        """``(issue, issue hash, policy hash)`` of earlier goal-policy skips."""
        rows = self._conn.execute(
            "SELECT source_ref, detail FROM nexus_initiative_log WHERE decision = ?",
            (DECISION_SKIPPED_GOAL_POLICY,),
        ).fetchall()
        found: set[tuple[str, str, str]] = set()
        for row in rows:
            try:
                detail = json.loads(row["detail"] or "{}")
            except ValueError:
                continue
            found.add((
                str(row["source_ref"]),
                str(detail.get("issue_hash") or ""),
                str(detail.get("policy_hash") or ""),
            ))
        return found

    def _fails_goal_policy(
        self,
        candidate: Candidate,
        skipped: set[tuple[str, str, str]],
        policy_hash: str,
        *,
        record: bool,
    ) -> bool:
        """Run the goal policy on this issue before it is sent (#408).

        A skip is recorded once per issue text and policy version.
        """
        goal = issue_source(
            int(candidate.ref), title=candidate.title, body=str(candidate.payload.get("body") or "")
        ).content
        issue_hash = _sha256(goal.encode("utf-8"))
        if (candidate.ref, issue_hash, policy_hash) in skipped:
            return True
        reason = goal_policy._check_goal_policy(goal)
        if reason is None:
            return False
        logger.info("initiative: issue #%s skipped by goal policy: %s", candidate.ref, reason)
        if record:
            self._record(
                InitiativeDecision(
                    DECISION_SKIPPED_GOAL_POLICY,
                    candidate=Candidate(KIND_ISSUE, candidate.ref, candidate.title, reason),
                    detail=json.dumps({"issue_hash": issue_hash, "policy_hash": policy_hash}),
                    tick_id=uuid.uuid4().hex,
                )
            )
            skipped.add((candidate.ref, issue_hash, policy_hash))
        return True

    def _exhausted_reports(self) -> dict[tuple[str, tuple[str, ...]], tuple[str, dict[str, Any]]]:
        """``(issue, experiment IDs) -> (tick id, detail)`` of earlier reports."""
        rows = self._conn.execute(
            "SELECT tick_id, source_ref, detail FROM nexus_initiative_log WHERE decision = ?",
            (DECISION_SKIPPED_ATTEMPTS_EXHAUSTED,),
        ).fetchall()
        found: dict[tuple[str, tuple[str, ...]], tuple[str, dict[str, Any]]] = {}
        for row in rows:
            try:
                detail = json.loads(row["detail"] or "{}")
            except ValueError:
                continue
            key = (str(row["source_ref"]), tuple(detail.get("experiment_ids") or ()))
            found[key] = (str(row["tick_id"]), detail)
        return found

    def _note_exhausted(
        self,
        issue: dict[str, Any],
        attempts: dict[str, Any],
        reported: dict[tuple[str, tuple[str, ...]], tuple[str, dict[str, Any]]],
        *,
        record: bool,
    ) -> None:
        """Show this issue to the planner, and report the stop once (#457).

        The comment is tracked in the log entry, so a comment that failed while
        GitHub was down is posted later.
        """
        ref = str(issue["number"])
        title = str(issue.get("title") or f"Issue #{ref}")[:200]
        entry = {"number": int(ref), "title": title, "last_reason": attempts["last_reason"]}
        if attempts.get("split_guard"):
            entry["split_guard"] = True
        # #827: the trend flag only counts together with the split flag (an
        # issue whose approval was revoked loses both).
        if attempts.get("split_guard") and attempts.get("trend_guard"):
            entry["trend_guard"] = True
        self._exhausted_issues.append(entry)
        self._exhausted_bodies[int(ref)] = str(issue.get("body") or "")
        # Kept for the approval re-check before any split child is created.
        self._exhausted_trust[int(ref)] = self._issue_author_trusted(issue)
        if not record:
            return
        key = (ref, tuple(attempts["experiment_ids"]))
        if key in reported:
            tick_id, detail = reported[key]
        else:
            logger.info("initiative: issue #%s is out of attempts: %s", ref, attempts["last_reason"])
            tick_id, detail = uuid.uuid4().hex, {**attempts, "commented": False}
            self._record(
                InitiativeDecision(
                    DECISION_SKIPPED_ATTEMPTS_EXHAUSTED,
                    candidate=Candidate(KIND_ISSUE, ref, title, attempts["last_reason"]),
                    detail=json.dumps(detail),
                    tick_id=tick_id,
                )
            )
            reported[key] = (tick_id, detail)
        # The split guard (#821) makes no GitHub writes of its own: the planner
        # splits the issue through the existing mechanism, which comments then.
        if detail.get("commented") or self._issue_commenter is None or attempts.get("split_guard"):
            return
        if attempts.get("pipeline_crash"):
            stop = f"Nexus paused this issue: its own pipeline crashed {_MAX_ISSUE_ATTEMPTS} times or more."
            how_on = (
                "The crash says nothing about this issue. It returns on its own once "
                "origin/main has a commit newer than the last crash; no human decision is needed."
            )
        elif attempts.get("timing_host_fault"):
            stop = "Nexus paused this issue: its timing check hit a host fault, not the issue's code."
            how_on = "It returns on its own once main changes; no human decision is needed."
        else:
            stop = f"Nexus stopped working on this issue: it used up its {len(detail['experiment_ids'])} attempts."
            how_on = "Nexus does not start it again on its own; a human has to decide how it goes on."
        try:
            self._issue_commenter(
                int(ref),
                f"{stop}\n\n"
                f"Experiments: {', '.join(detail['experiment_ids'])}\n"
                f"Last failure: {detail['last_reason']}\n\n"
                f"{how_on}",
            )
        except Exception as exc:  # noqa: BLE001 - tried again on the next tick
            logger.warning("initiative: out-of-attempts comment failed for #%s: %s", ref, exc)
            return
        detail["commented"] = True
        self._record(
            InitiativeDecision(
                DECISION_SKIPPED_ATTEMPTS_EXHAUSTED, detail=json.dumps(detail), tick_id=tick_id
            ),
            update=True,
        )

    def _issue_attempts(self) -> tuple[set[int], dict[int, dict[str, Any]]]:
        """Issues not to start again (#374), and those among them out of attempts.

        An issue is free again after a failed experiment, up to
        ``_MAX_ISSUE_ATTEMPTS``; a running or succeeded experiment keeps it
        blocked. Pipeline crashes are not attempts (#467): after
        ``_MAX_ISSUE_ATTEMPTS`` crashes the issue waits for a newer commit on
        main. The newest integration-conflict stop is not an attempt (#485),
        older ones are. A timing-check host fault holds until main moves (#1305).
        """
        # issue -> experiment -> (when, why it failed)
        failed: dict[int, dict[str, tuple[str, str]]] = {}
        # issue -> experiment ids whose adoption the paid review blocked
        # (adoption status "failed" with a "Review by " reason, never a
        # flattened error string that merely quotes the prefix)
        review_blocked: dict[int, set[str]] = {}
        # issue -> experiment ids the pre-review diff-size guard stopped
        # (#1178): a single one already marks the issue for a split.
        diff_too_large: dict[int, set[str]] = {}
        # issues with an adoption stopped by a merge conflict; exactly one
        # such stop, the newest, is left out of the count
        conflicted: set[int] = set()
        # issue -> experiment -> (when it ended, the crash)
        crashes: dict[int, dict[str, tuple[str, str]]] = {}
        # issue -> experiment -> (when it ended, the host fault) (#1305)
        host_faults: dict[int, dict[str, tuple[str, str]]] = {}
        blocked: set[int] = set()
        for table in ("github_experiment_links", "github_work_links"):
            try:
                rows = self._conn.execute(
                    f"""
                    SELECT l.issue_number AS issue_number,
                           l.experiment_id AS experiment_id, e.status AS status,
                           e.error AS error, e.created_at AS created_at, e.ended_at AS ended_at,
                           a.status AS adoption_status, a.reason AS adoption_reason
                    FROM {table} l LEFT JOIN experiments e ON e.id = l.experiment_id
                    LEFT JOIN experiment_adoptions a ON a.experiment_id = l.experiment_id
                    """
                ).fetchall()
            except sqlite3.OperationalError:
                continue
            for row in rows:
                try:
                    number = int(row["issue_number"])
                except (TypeError, ValueError):
                    continue
                # ensure_for_source records the source before any experiment
                # exists (#464): a link without an experiment is no work.
                if row["experiment_id"] is None:
                    continue
                # A goal-policy rejection is neither an attempt nor a block
                # (#408): the preflight in _issue_candidates judges the text.
                if _is_goal_policy_rejection(row["status"], row["error"]):
                    continue
                # An overloaded provider says nothing about the issue: not an attempt.
                if _is_provider_overload(row["status"], row["error"]):
                    continue
                if _is_pipeline_crash(row["status"], row["error"]):
                    crashes.setdefault(number, {})[str(row["experiment_id"])] = (
                        str(row["ended_at"] or ""),
                        str(row["error"]),
                    )
                    continue
                if row["status"] == "needs_review" and _is_host_blocker(row["status"], row["error"]):
                    host_faults.setdefault(number, {})[str(row["experiment_id"])] = (
                        str(row["ended_at"] or row["created_at"] or ""),
                        str(row["error"]),
                    )
                    continue
                # A host blocker (#1115) is not an attempt either: the host's
                # git was broken, the issue's code was never judged. Unlike a
                # pipeline crash it is not counted towards the crash limit
                # either - the tick-wide host-blocker check stops new starts.
                if _is_host_blocker(row["status"], row["error"]):
                    continue
                # A review that blocked the merge (#396) fails the adoption of
                # a succeeded experiment: that is a failed attempt too.
                merge_stopped = self._merge_stopped(row)
                if row["status"] in _RETRYABLE_EXPERIMENT_STATUSES or merge_stopped:
                    first, second = row["adoption_reason"], row["error"]
                    if not merge_stopped:
                        first, second = second, first
                    failed.setdefault(number, {})[str(row["experiment_id"])] = (
                        str(row["created_at"] or row["ended_at"] or ""),
                        str(first or second or ""),
                    )
                    if review_size_stats.is_review_block(row["adoption_status"], row["adoption_reason"]):
                        review_blocked.setdefault(number, set()).add(str(row["experiment_id"]))
                    # #1178: the pre-review guard stopped this attempt before
                    # any paid review; one such stop already means "split".
                    # The verification-stage stop sets the experiment error;
                    # the authoritative stop right before the review (on the
                    # integrated tree) sets the adoption reason.
                    if review_size_stats.is_pre_review_size_stop(
                        row["error"], row["adoption_reason"] if merge_stopped else None,
                    ):
                        diff_too_large.setdefault(number, set()).add(str(row["experiment_id"]))
                    if merge_stopped and _is_integration_conflict(
                        row["adoption_status"], row["adoption_reason"]
                    ):
                        conflicted.add(number)
                else:
                    blocked.add(number)
        # The exempted stop still names the experiments and the last reason.
        counted = {
            number: len(attempts) - (number in conflicted)
            for number, attempts in failed.items()
        }
        limit = {
            number: (
                _MAX_REVIEW_BLOCKED_ATTEMPTS
                if all(exp_id in review_blocked.get(number, ()) for exp_id in attempts)
                else _MAX_ISSUE_ATTEMPTS
            )
            for number, attempts in failed.items()
        }
        exhausted = {
            number: {
                "experiment_ids": sorted(attempts),
                "last_reason": _last_reason(attempts),
            }
            for number, attempts in failed.items()
            if counted[number] >= limit[number] and number not in blocked
        }
        # #821: two review-blocked attempts that were both large are not
        # retried a third time; the issue goes to the planner to be split.
        # #827: the same stop when the review findings did not shrink from
        # one attempt to the next - each fix gave the reviewer new edge
        # cases, so a plain third paid attempt would very likely fail again.
        # This runs before the ordinary cap blocks the issue, so an older
        # third block that already filled the cap still gets the split reason;
        # active or successfully completed work keeps its plain block.
        for number, attempts in failed.items():
            if number in blocked:
                continue
            blocked_ids = review_blocked.get(number, set())
            # #1178: a single pre-review diff_too_large stop already marks the
            # issue for a split; no paid review was spent on it.
            too_large_ids = diff_too_large.get(number, set())
            if too_large_ids:
                newest = max(
                    (attempts[exp_id] for exp_id in too_large_ids if exp_id in attempts),
                    default=None,
                )
                exhausted[number] = {
                    "experiment_ids": sorted(attempts),
                    "last_reason": (newest[1] if newest else "diff_too_large; split the issue"),
                    "split_guard": True,
                }
                continue
            # #827 review: both guards are evaluated. A matching trend wins
            # (its reason and the simpler-design note), even when the size
            # guard matches too; the size reason stays for every other case.
            trend_reason = self._trend_guard_reason(number, blocked_ids)
            trend_guard = trend_reason is not None
            reason = trend_reason or self._split_guard_reason(attempts, blocked_ids)
            if reason is None:
                continue
            exhausted[number] = {
                "experiment_ids": sorted(attempts),
                "last_reason": reason,
                "split_guard": True,
            }
            if trend_guard:
                exhausted[number]["trend_guard"] = True
        blocked.update(n for n, count in counted.items() if count >= limit[n])
        blocked.update(exhausted)
        crash_limited = {n: a for n, a in crashes.items() if len(a) >= _MAX_ISSUE_ATTEMPTS}
        main_commit = self._main_commit_time() if crash_limited or host_faults else None
        for number, attempts in crash_limited.items():
            ended = [_parse_timestamp(when) for when, _ in attempts.values()]
            if main_commit is not None and all(ended) and main_commit > max(ended):
                continue
            if number not in blocked:
                exhausted[number] = {
                    "experiment_ids": sorted(attempts),
                    "last_reason": _last_reason(attempts),
                    "pipeline_crash": True,
                }
            blocked.add(number)
        if host_faults:
            from modules.gate_preflight import main_sha

            current = main_sha(self._preflight_repo())
        for number, attempts in host_faults.items():
            active = {}
            for exp_id, (when, reason) in attempts.items():
                marker = re.search(r"\nmain_sha=(?!unknown)(\w+)\Z", reason)
                ended = _parse_timestamp(when)
                # The commit date only decides when the run's main was unreadable.
                if not (current and marker[1] != current if marker
                        else main_commit and ended and main_commit > ended):
                    active[exp_id] = (when, reason)
            if active and number not in blocked:
                exhausted[number] = {
                    "experiment_ids": sorted(active),
                    "last_reason": _last_reason(active),
                    "timing_host_fault": True,
                    "main_sha": current,
                }
                blocked.add(number)
        return blocked, exhausted

    def _split_guard_reason(
        self, attempts: dict[str, tuple[str, str]], blocked_ids: set[str]
    ) -> str | None:
        """The split reason when the newest review blocks were all large (#821).

        *blocked_ids* are the experiments whose adoption the paid review
        blocked (adoption status and reason), so a generic experiment error
        that quotes the review prefix never counts.
        """
        reviewed = sorted(
            (when, experiment_id) for experiment_id, (when, why) in attempts.items()
            if experiment_id in blocked_ids
        )
        if len(reviewed) < review_size_stats.SPLIT_GUARD_ATTEMPTS:
            return None
        ids = [experiment_id for _, experiment_id in reviewed]
        try:
            rows = self._conn.execute(
                f"SELECT id, diff_added, diff_removed FROM experiments "
                f"WHERE id IN ({', '.join('?' for _ in ids)})",
                ids,
            ).fetchall()
        except sqlite3.OperationalError:
            return None  # no size columns yet: nothing to judge by
        stored = {
            str(row[0]): (int(row[1]) + int(row[2]))
            if row[1] is not None and row[2] is not None else None
            for row in rows
        }
        sizes = [stored.get(experiment_id) for experiment_id in ids]
        threshold = review_size_stats.split_diff_lines()
        if not review_size_stats.split_guard_applies(sizes, threshold):
            return None
        return review_size_stats.split_guard_reason(sizes, threshold)

    def _trend_guard_reason(self, number: int, blocked_ids: set[str]) -> str | None:
        """The split reason when the review findings did not shrink (#827).

        *blocked_ids* are the experiments whose adoption the paid review
        blocked, so a generic experiment error that quotes the review prefix
        never counts. With fewer than two review-blocked attempts, or with
        findings that shrank, the issue keeps its plain retry.
        """
        if len(blocked_ids) < review_trend.TREND_GUARD_ATTEMPTS:
            return None
        try:
            counts = review_trend.finding_counts(self._conn, number)
        except sqlite3.Error:
            return None  # no link or adoption tables yet: nothing to judge by
        return review_trend.split_reason(counts)

    def _loop_guarded_issues(self) -> dict[int, dict[str, Any]]:
        """Issues stopped by the loop guard (#753): ``issue -> detail``.

        More than ``_LOOP_GUARD_MAX_NO_CHANGE`` experiments on one issue that
        ended within ``_LOOP_GUARD_WINDOW`` without publishable changes stop
        the issue for ``_LOOP_GUARD_PAUSE`` after the last of them. Overloads
        and limits count here: the guard is independent of the provider.
        """
        placeholders = ",".join("?" for _ in _NO_CHANGE_STATUSES)
        try:
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(experiments)")}
        except sqlite3.Error:
            return {}
        diff = "e.diff_text" if "diff_text" in columns else "NULL"
        ends: dict[int, dict[str, datetime]] = {}
        for table in ("github_experiment_links", "github_work_links"):
            try:
                rows = self._conn.execute(
                    f"""
                    SELECT l.issue_number AS issue_number, e.id AS experiment_id,
                           e.status AS status, e.error AS error,
                           e.ended_at AS ended_at, e.created_at AS created_at
                    FROM {table} l JOIN experiments e ON e.id = l.experiment_id
                    WHERE e.status IN ({placeholders})
                      AND (COALESCE({diff}, '') = ''
                           OR COALESCE(e.error, '') LIKE '%no publishable%')
                    """,
                    _NO_CHANGE_STATUSES,
                ).fetchall()
            except sqlite3.OperationalError:
                continue
            for row in rows:
                if _is_goal_policy_rejection(row["status"], row["error"]):
                    continue  # rejected before any work (#408)
                ended = _parse_timestamp(row["ended_at"] or row["created_at"])
                try:
                    number = int(row["issue_number"])
                except (TypeError, ValueError):
                    continue
                if ended is not None:
                    ends.setdefault(number, {})[str(row["experiment_id"])] = ended
        now = _utcnow()
        guarded: dict[int, dict[str, Any]] = {}
        quick = _LOOP_GUARD_MAX_NO_CHANGE + 1
        for number, by_experiment in ends.items():
            times = sorted(by_experiment.values())
            trigger = None
            for i in range(quick - 1, len(times)):
                if times[i] - times[i - quick + 1] <= _LOOP_GUARD_WINDOW:
                    trigger = times[i]
            if trigger is None or now >= trigger + _LOOP_GUARD_PAUSE:
                continue
            guarded[number] = {
                "issue": number,
                "no_change_experiments": sum(
                    1 for t in times if trigger - _LOOP_GUARD_WINDOW <= t <= trigger
                ),
                "window_minutes": int(_LOOP_GUARD_WINDOW.total_seconds() // 60),
                "triggered_at": trigger.isoformat(),
                "paused_until": (trigger + _LOOP_GUARD_PAUSE).isoformat(),
            }
        return guarded

    def _note_loop_guard(self, issue: dict[str, Any], detail: dict[str, Any], *, record: bool) -> None:
        """Log a loop-guard stop once per trigger (#753)."""
        number = str(issue.get("number"))
        logger.warning(
            "initiative: loop guard stops issue #%s until %s (%s experiments without changes within %s min)",
            number, detail["paused_until"], detail["no_change_experiments"], detail["window_minutes"],
        )
        if not record:
            return
        rows = self._conn.execute(
            "SELECT detail FROM nexus_initiative_log WHERE decision = ? AND source_ref = ?",
            (DECISION_SKIPPED_LOOP_GUARD, number),
        ).fetchall()
        for row in rows:
            try:
                if json.loads(row["detail"] or "{}").get("paused_until") == detail["paused_until"]:
                    return
            except ValueError:
                continue
        title = str(issue.get("title") or f"Issue #{number}")[:200]
        self._record(
            InitiativeDecision(
                DECISION_SKIPPED_LOOP_GUARD,
                candidate=Candidate(
                    KIND_ISSUE, number, title,
                    f"{detail['no_change_experiments']} experiments without publishable changes "
                    f"within {detail['window_minutes']} min; paused until {detail['paused_until']}",
                ),
                detail=json.dumps(detail, sort_keys=True),
                tick_id=uuid.uuid4().hex,
            )
        )

    def _empty_diff_guarded_issues(self) -> dict[int, dict[str, Any]]:
        """Issues stopped by the empty-diff guard (#917): ``issue -> detail``.

        ``_EMPTY_DIFF_GUARD_MAX_ENDS`` or more experiments on one issue that
        ended with a qualifying empty publishable diff (the "no publishable
        changes" checkpoint stop after a non-failure worker run - see
        :func:`_is_qualifying_empty_diff_end`) end all further automatic
        retries of that issue.
        """
        try:
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(experiments)")}
        except sqlite3.Error:
            return {}
        if "error" not in columns:
            return {}
        ends: dict[int, dict[str, datetime]] = {}
        for table in ("github_experiment_links", "github_work_links"):
            try:
                rows = self._conn.execute(
                    f"""
                    SELECT l.issue_number AS issue_number, e.id AS experiment_id,
                           e.status AS status, e.error AS error,
                           e.ended_at AS ended_at, e.created_at AS created_at
                    FROM {table} l JOIN experiments e ON e.id = l.experiment_id
                    WHERE COALESCE(e.error, '') LIKE '%' || ? || '%'
                    """,
                    (NO_PUBLISHABLE,),
                ).fetchall()
            except sqlite3.OperationalError:
                continue
            for row in rows:
                # Only qualifying empty-diff ends count (#917 review): a failed
                # or edit-format run whose interrupted checkpoint appended the
                # no-publishable text must not consume the two-end allowance.
                if not _is_qualifying_empty_diff_end(row["status"], row["error"]):
                    continue
                try:
                    number = int(row["issue_number"])
                except (TypeError, ValueError):
                    continue
                ended = _parse_timestamp(row["ended_at"] or row["created_at"]) or _utcnow()
                ends.setdefault(number, {})[str(row["experiment_id"])] = ended
        guarded: dict[int, dict[str, Any]] = {}
        for number, by_experiment in ends.items():
            if len(by_experiment) < _EMPTY_DIFF_GUARD_MAX_ENDS:
                continue
            guarded[number] = {
                "issue": number,
                "empty_diff_ends": len(by_experiment),
                "experiment_ids": sorted(by_experiment),
                "last_ended_at": sorted(by_experiment.values())[-1].isoformat(),
            }
        return guarded

    def _note_empty_diff_guard(self, issue: dict[str, Any], detail: dict[str, Any], *, record: bool) -> None:
        """Stop auto-retrying an issue after repeated empty-diff ends (#917).

        The marker comment is tracked in the log entry, so a comment that
        failed while GitHub was down is posted on a later tick.
        """
        number = str(issue.get("number"))
        logger.warning(
            "initiative: empty-diff guard stops issue #%s (%s experiments ended with an empty diff)",
            number, detail["empty_diff_ends"],
        )
        if not record:
            return
        rows = self._conn.execute(
            "SELECT tick_id, detail FROM nexus_initiative_log WHERE decision = ? AND source_ref = ?",
            (DECISION_SKIPPED_EMPTY_DIFF_GUARD, number),
        ).fetchall()
        if rows:
            tick_id = str(rows[0]["tick_id"])
            try:
                stored_detail = json.loads(rows[0]["detail"] or "{}")
            except ValueError:
                stored_detail = {}
            if stored_detail.get("commented"):
                return
        else:
            title = str(issue.get("title") or f"Issue #{number}")[:200]
            tick_id = uuid.uuid4().hex
            stored_detail = {**detail, "commented": False}
            self._record(
                InitiativeDecision(
                    DECISION_SKIPPED_EMPTY_DIFF_GUARD,
                    candidate=Candidate(
                        KIND_ISSUE, number, title,
                        f"{detail['empty_diff_ends']} experiments ended with an empty "
                        "publishable diff",
                    ),
                    detail=json.dumps(stored_detail, sort_keys=True),
                    tick_id=tick_id,
                )
            )
        if stored_detail.get("commented") or self._issue_commenter is None:
            return
        try:
            self._issue_commenter(
                int(number),
                f"{EMPTY_DIFF_GUARD_MARKER}\n"
                f"Nexus stopped retrying this issue: its last {detail['empty_diff_ends']} "
                "experiments all ended without a single publishable file change (empty "
                "diff), so another automatic attempt would only burn budget.\n\n"
                f"Experiments: {', '.join(detail['experiment_ids'])}\n\n"
                "A human has to decide how it goes on: edit the issue or close it.",
            )
        except Exception as exc:  # noqa: BLE001 - tried again on the next tick
            logger.warning("initiative: empty-diff guard comment failed for #%s: %s", number, exc)
            return
        stored_detail["commented"] = True
        self._record(
            InitiativeDecision(
                DECISION_SKIPPED_EMPTY_DIFF_GUARD,
                detail=json.dumps(stored_detail, sort_keys=True),
                tick_id=tick_id,
            ),
            update=True,
        )

    def _providers_cooling_down(self) -> dict[str, str] | None:
        """``provider -> reset`` when every usable external provider is cooling
        down after a usage limit (#753), else ``None``."""
        from modules import coding_provider

        try:
            cooled = coding_provider.provider_cooldowns(db_path=self.db_path)
            if not cooled:
                return None
            usable = coding_provider.usable_providers()
        except Exception as exc:  # noqa: BLE001 - unknown cooldowns must not stop the tick
            logger.warning("initiative: cannot read provider cooldowns: %s", exc)
            return None
        if not usable or any(provider not in cooled for provider in usable):
            return None
        return {provider: cooled[provider].isoformat() for provider in usable}

    def _git_health_check(self) -> bool:
        """True when local git commands succeed on the preflight repo (#1130).

        Runs read-only git commands that exercise the object database and the
        worktree admin entries - the layers a broken host git breaks. Never
        raises; a failed check means "not healthy".
        """
        import subprocess

        repo = str(self._preflight_repo())
        for argv in (["rev-parse", "--verify", "HEAD"], ["worktree", "list"]):
            try:
                proc = subprocess.run(
                    ["git", *argv],
                    cwd=repo, capture_output=True, text=True, timeout=15, check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                logger.warning("initiative: git health check could not run: %s", exc)
                return False
            if proc.returncode != 0:
                logger.warning(
                    "initiative: git health check failed: git %s: %s",
                    " ".join(argv), (proc.stderr or "").strip()[:200],
                )
                return False
        return True

    def _host_blocked(self) -> str | None:
        """Reason when a recent host blocker stops new experiment starts (#1115, #1130).

        A fetch that still fails after the worktree-admin heal marked the
        experiment failed with the host-blocker prefix. Starting new
        experiments while the host's git is broken would burn attempt after
        attempt (nine failures in 70 seconds on 2026-12-18), so the tick
        waits out a short cooldown instead.

        #1130: two or more identical host-blocker errors mean the host git is
        persistently broken, not briefly. Dispatch then stays paused until a
        local git health check succeeds - the short cooldown alone let 25
        experiments fail on the same broken git within three hours.

        #1143: only failures within ``_HOST_BLOCKER_REPEAT_WINDOW`` count for
        the health-check gate, so ancient identical rows cannot keep the
        guard (and its health check) engaged forever.

        #1131: after repeated identical failures a mandatory
        ``_HOST_BLOCKER_REPEAT_LOCK`` (30 minutes) applies even when the git
        health check passes - the health check only exercises local git, not
        the remote fetch path that actually broke. The lock is computed from
        qualifying pairs relative to their occurrence times (not from a
        window relative to now, which let the first failure of a pair drop
        out while the lock from the second was still running), and every
        qualifying signature counts through the latest applicable expiry -
        the most frequent signature must not mask a recent repeat of
        another one.
        """
        from modules.git_worktree_health import HOST_BLOCKER_ERROR_PREFIX

        try:
            rows = self._conn.execute(
                "SELECT error, ended_at FROM experiments "
                "WHERE status = 'failed' AND error LIKE ? "
                "ORDER BY ended_at DESC LIMIT ?",
                (f"{HOST_BLOCKER_ERROR_PREFIX}%", _HOST_BLOCKER_LOOKBACK),
            ).fetchall()
        except sqlite3.Error as exc:
            logger.warning("initiative: cannot read host blockers: %s", exc)
            return None
        if not rows:
            return None

        now = datetime.now(timezone.utc)

        # The most recent blocker within the short cooldown always blocks (#1115).
        latest_ended = _parse_timestamp(str(rows[0]["ended_at"] or ""))
        if latest_ended is not None:
            age = now - latest_ended
            if age <= _HOST_BLOCKER_COOLDOWN:
                return f"host blocker {age}: {str(rows[0]['error'] or '')[:200]}"

        # Group the lookback rows by signature with their failure times.
        by_signature: dict[str, list[datetime]] = {}
        for row in rows:
            ended = _parse_timestamp(str(row["ended_at"] or ""))
            if ended is None:
                continue
            signature = _host_blocker_signature(str(row["error"] or ""))
            by_signature.setdefault(signature, []).append(ended)

        # #1131: even when the git health check passes, a mandatory lock after
        # repeated identical failures gives the host time to recover - the
        # health check exercises local git only, not the remote fetch path
        # that actually broke on 2026-12-18.
        #
        # Review follow-up: qualifying repeats are evaluated relative to the
        # failures' occurrence times - a run of identical failures whose
        # consecutive gaps stay within ``_HOST_BLOCKER_REPEAT_WINDOW`` - not
        # relative to now. A now-relative window let the first failure of a
        # pair drop out while the lock from the second was still running
        # (failures 50 minutes apart unlocked after ~10 minutes instead of
        # the full 30). Every qualifying signature counts, and the lock holds
        # through the latest applicable expiry: the most frequent signature
        # must not mask a recent repeat of another one.
        lock_expiry: datetime | None = None
        lock_signature = ""
        lock_count = 0
        for signature, times in by_signature.items():
            times.sort()
            run_length = 1
            for previous, current in zip(times, times[1:]):
                if current - previous <= _HOST_BLOCKER_REPEAT_WINDOW:
                    run_length += 1
                else:
                    run_length = 1
                if run_length >= _HOST_BLOCKER_REPEAT_THRESHOLD:
                    expiry = current + _HOST_BLOCKER_REPEAT_LOCK
                    if lock_expiry is None or expiry > lock_expiry:
                        lock_expiry, lock_signature, lock_count = (
                            expiry, signature, run_length,
                        )
        if lock_expiry is not None and now < lock_expiry:
            return (
                f"host git repeat lock ({lock_count} identical failures, "
                f"locked for another {lock_expiry - now} of {_HOST_BLOCKER_REPEAT_LOCK}): "
                f"{lock_signature[:200]}"
            )

        # #1130/#1143: signatures with enough identical failures recent
        # enough to still describe the host pause dispatch until a local git
        # health check succeeds.
        repeated = {
            signature: sum(1 for ended in times if now - ended <= _HOST_BLOCKER_REPEAT_WINDOW)
            for signature, times in by_signature.items()
        }
        repeated = {
            sig: count for sig, count in repeated.items()
            if count >= _HOST_BLOCKER_REPEAT_THRESHOLD
        }
        if not repeated:
            return None

        # Repeated identical failures: resume only after a successful local
        # git health check, so a persistently broken host cannot burn attempts.
        # A crashed health check means "not healthy": keep dispatch paused.
        try:
            healthy = self._git_health_check()
        except Exception as exc:  # noqa: BLE001 - a crashed check means not healthy
            logger.warning("initiative: git health check crashed: %s", exc)
            healthy = False
        if healthy:
            logger.info(
                "initiative: git health check passed after %d identical host blocker(s); resuming dispatch",
                max(repeated.values()),
            )
            return None
        worst = max(repeated.items(), key=lambda kv: kv[1])
        return (
            f"host git persistently broken ({worst[1]} identical failures); "
            f"dispatch paused until git health check passes: {worst[0][:200]}"
        )

    def _current_open_issue_numbers(self) -> set[int]:
        """The currently open issue numbers, for task-situation comparison (#1130).

        Best effort: a failed lookup returns an empty set, which never matches
        a stored signature and therefore never suppresses the planner.

        #1143: within one tick the result is cached, so the suppression check
        and the suppression record do not each spend a GitHub issue-list call.
        A malformed entry is skipped, never raised (#1143).
        """
        if self._issue_lister is None:
            return set()
        tick_id = self._current_tick_id
        cached = self._open_issue_numbers_cache
        if tick_id is not None and cached is not None and cached[0] == tick_id:
            return set(cached[1])
        try:
            issues = self._issue_lister() or []
        except Exception:  # noqa: BLE001 - a source outage must not stop the tick
            return set()
        numbers: set[int] = set()
        for entry in issues:
            if not isinstance(entry, dict):
                continue
            try:
                numbers.add(int(entry["number"]))
            except (KeyError, TypeError, ValueError):
                # #1143: a malformed entry must not raise through the tick.
                continue
        if tick_id is not None:
            self._open_issue_numbers_cache = (tick_id, frozenset(numbers))
        return numbers

    def _task_signature(self) -> str:
        """A stable signature of the current task situation (#1130).

        Built from the sorted open issue numbers plus the state of the
        exhausted issues (their number, last reason, and guard flags). When
        any of these change - a new or closed issue, a new review finding, a
        revoked approval - the planner input has materially changed and the
        paid/subscription planner must be asked again. Never raises (#1143):
        a malformed entry is skipped.
        """
        numbers = sorted(self._current_open_issue_numbers())
        exhausted = []
        for entry in getattr(self, "_exhausted_issues", []):
            try:
                exhausted.append((
                    int(entry.get("number") or 0),
                    str(entry.get("last_reason") or ""),
                    bool(entry.get("split_guard")),
                    bool(entry.get("trend_guard")),
                ))
            except (AttributeError, TypeError, ValueError):
                continue
        exhausted.sort()
        raw = (
            ",".join(str(n) for n in numbers)
            + "|"
            + json.dumps(exhausted, sort_keys=True)
        )
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def _planner_suppressed(self) -> bool:
        """True when the planner must not be called: idle recently, tasks unchanged (#1130).

        After an idle decision the paid/subscription planner is not asked
        again for ``PLANNER_IDLE_SUPPRESSION`` as long as the set of open
        issues is the same. A new or closed issue changes the signature and
        releases the planner immediately.
        """
        try:
            row = self._conn.execute(
                "SELECT value FROM service_settings WHERE key = ?",
                (_PLANNER_SUPPRESSION_SETTING,),
            ).fetchone()
        except sqlite3.Error:
            return False
        if not row:
            return False
        try:
            data = json.loads(str(row[0]))
            idle_at = _parse_timestamp(data.get("idle_at"))
            signature = str(data.get("signature") or "")
        except (json.JSONDecodeError, TypeError, AttributeError):
            return False
        if idle_at is None or not signature:
            return False
        if _utcnow() - idle_at >= PLANNER_IDLE_SUPPRESSION:
            return False
        try:
            return self._task_signature() == signature
        except Exception:  # noqa: BLE001 - fail open: ask the planner (#1143)
            logger.warning("initiative: cannot compute the task signature", exc_info=True)
            return False

    def _record_idle_suppression(self) -> None:
        """Store the task signature when an idle decision is recorded (#1130).

        Never raises: a failure to record must not fail the tick.
        """
        try:
            signature = self._task_signature()
            now = _utcnow().isoformat()
            with self._conn:
                self._conn.execute(
                    "INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                    "updated_at = excluded.updated_at",
                    (_PLANNER_SUPPRESSION_SETTING,
                     json.dumps({"signature": signature, "idle_at": now}), now),
                )
        except Exception as exc:  # noqa: BLE001 - never fails the tick (#1143)
            logger.warning("initiative: could not record planner suppression: %s", exc)

    def _maybe_start_local_draft(self) -> bool:
        """#815: on a budget_exhausted / providers_cooling_down tick let the free
        local model draft the top issue that has no draft for the current main.

        #1346: a candidate draft_skip_reason() names (another repository, a
        wait on an open issue, ...) is skipped, so the tick reaches the speed
        probe or the next function-fill case instead of undraftable work.

        Returns True when a draft was started on this tick. Best effort: a
        failure here never fails the tick, and nothing is sent to GitHub or
        counted against the budget.
        """
        try:
            from modules import local_draft
            from modules.gate_preflight import main_sha

            if not local_draft.enabled():
                return False
            sha = main_sha(self._preflight_repo())
            if not sha:
                return False
            filter_on = draft_eligibility.enabled()
            issues = None  # None: the scan below fetches itself (filter off or no lister)
            open_issues = None
            if filter_on and self._issue_lister is not None:
                # #1368 review: one tick-scoped lookup, shared with the scan
                # below, so the lister runs at most once per tick - also when
                # it fails (the scan must not retry a failed lookup).
                try:
                    issues = self._issue_lister() or []
                except Exception as exc:  # noqa: BLE001 - never fails the tick
                    logger.warning("initiative: open issue lookup for drafts failed: %s", exc)
                    issues = []
                open_issues = {
                    int(i["number"]): str(i.get("title") or "")
                    for i in issues
                    if isinstance(i, dict) and i.get("number") is not None
                } or None
            for candidate in self._issue_candidates(record_skips=False, issues=issues):
                if candidate.kind != KIND_ISSUE:
                    continue
                if filter_on:
                    body = str(candidate.payload.get("body") or "")
                    try:
                        reason = draft_eligibility.draft_skip_reason(
                            candidate.title, body, _utcnow().date(), open_issues,
                            issue_number=int(candidate.ref),
                            eu_step=is_eu_step(candidate.title, body),
                            external=EXTERNAL_ISSUE_MARK in body,
                        )
                    except Exception:  # noqa: BLE001 - an unclear text drafts anyway (#1346)
                        reason = None
                    if reason:
                        logger.info("initiative: local draft for issue #%s skipped: %s",
                                    candidate.ref, reason)
                        continue
                if local_draft.has_draft(int(candidate.ref), sha, self.db_path):
                    continue
                started = local_draft.draft_next(
                    candidate, sha, self.db_path, repo_root=str(self._preflight_repo())
                )
                if started:
                    logger.info(
                        "initiative: started a free local draft for issue #%s on %s",
                        candidate.ref, sha[:12],
                    )
                return started
            return False
        except Exception as exc:  # noqa: BLE001 - never fails the tick
            logger.warning("initiative: local draft start failed: %s", exc)
            return False

    def _maybe_start_prereview_probe(self) -> None:
        """#1405: start the free pre-review replay on every working tick.

        It calls free providers over the network, not the local model, so it
        does not have to wait for a draft (#1317, #1314, #1284 wait for it).
        Best effort like the draft: never raises, never fails the tick.
        """
        try:  # #1313: run the free pre-review replay from the service environment
            from modules.prereview_probe_scheduler import maybe_start_probe as maybe_start_prereview

            if maybe_start_prereview(self.db_path, repo_root=str(self._preflight_repo())):
                logger.info("initiative: started the prereview probe")
        except Exception as exc:  # noqa: BLE001 - never fails the tick
            logger.warning("initiative: prereview probe start failed: %s", exc)

    def _maybe_start_prereview_two_pass(self) -> None:
        """#1412: start the two-pass free pre-review after the single-prompt replay is done.

        Uses the same cases, codestral only, at most 3 cases per start.
        Best effort like the draft: never raises, never fails the tick.
        """
        try:
            from modules.prereview_two_pass_scheduler import maybe_start_two_pass

            if maybe_start_two_pass(self.db_path, repo_root=str(self._preflight_repo())):
                logger.info("initiative: started the prereview two-pass probe")
        except Exception as exc:  # noqa: BLE001 - never fails the tick
            logger.warning("initiative: prereview two-pass probe start failed: %s", exc)

    def _maybe_start_speed_probe(self) -> None:
        """#1168: on an idle budget-exhausted tick measure the downloaded models.

        Runs the #1160 speed-admission probe in a daemon thread (at most once
        per 24 h and per model-set change, never while a draft or replay holds
        the CPU) so ``local_model_bakeoffs`` finally has numbers for the weekly
        review when no local draft started. Best effort like the draft: the
        scheduler never raises and never fails the tick. The function-fill
        cases are not tried here anymore (#1406): they run first in
        ``_maybe_start_free_local_work``.
        """
        try:
            from modules.speed_probe_scheduler import maybe_start_probe

            if maybe_start_probe(self.db_path):
                logger.info("initiative: started the speed-admission probe")
        except Exception as exc:  # noqa: BLE001 - never fails the tick
            logger.warning("initiative: speed probe start failed: %s", exc)

    def _maybe_start_free_local_work(self) -> None:
        """#1406: the free local work of a tick, in a fixed order: one
        function-fill case (#1344), then the local draft (#815), then the
        speed probe (#1168). The first one that starts ends the search.

        The cases come first so all 10 get a result; once every case has a
        row ``maybe_start_case`` returns False and drafts come first again,
        as before. Best effort like the draft: never raises, never fails the
        tick; a failed start is logged and the next kind is still tried.
        """
        try:
            from modules.function_fill_probe_scheduler import maybe_start_case

            if maybe_start_case(self.db_path, str(self._preflight_repo())):
                logger.info("initiative: started a function-fill case")
                return
        except Exception as exc:  # noqa: BLE001 - never fails the tick
            logger.warning("initiative: function-fill probe start failed: %s", exc)
        if self._maybe_start_local_draft():
            return
        self._maybe_start_speed_probe()

    def _main_commit_time(self) -> datetime | None:
        """When origin/main last moved, from the local ref; ``None`` if unreadable."""
        if self._main_commit_date is None:
            return None
        try:
            return _parse_timestamp(self._main_commit_date())
        except Exception as exc:  # noqa: BLE001 - an unreadable date keeps the block
            logger.warning("initiative: cannot read the origin/main commit date: %s", exc)
            return None

    def _merge_stopped(self, row: sqlite3.Row) -> bool:
        """The experiment succeeded but its merge stopped for good.

        A ``needs_review`` that cannot resume is such a stop too: the issue
        gets another attempt with the reason, instead of waiting for a human.
        """
        status = row["adoption_status"]
        if status == "failed":
            return True
        return status == "needs_review" and not self._review_may_resume(str(row["experiment_id"]))

    def _idea_candidates(self) -> list[Candidate]:
        lister = self._idea_lister
        if lister is None:
            from data_sources import list_ideas as lister  # local import keeps the module light
        try:
            ideas = lister() or []
        except Exception as exc:  # noqa: BLE001
            logger.warning("initiative: idea lookup failed: %s", exc)
            return []
        candidates: list[Candidate] = []
        for idea in ideas:
            if str(getattr(idea, "state", "")).lower() != "new":
                continue
            candidates.append(
                Candidate(
                    kind=KIND_IDEA,
                    ref=str(getattr(idea, "id", "")),
                    title=str(getattr(idea, "text", ""))[:200],
                    reason="idea in state 'new' that nobody has explored",
                )
            )
        return candidates

    def resume_blocked_capability(self) -> InitiativeDecision:
        """Resume at most one capability-blocked session behind normal initiative gates."""
        tick_id = uuid.uuid4().hex
        if self._paused():
            return self._record(InitiativeDecision(DECISION_PAUSED, detail="paused by the owner", tick_id=tick_id))
        if self.controller is None:
            return self._record(
                InitiativeDecision("idle", detail="no controller configured", tick_id=tick_id)
            )

        busy = self.busy_reason()
        if busy is not None:
            return self._record(InitiativeDecision("busy", detail=busy, tick_id=tick_id))

        if self.daily_budget and self._spent_today() >= self.daily_budget:
            return self._record(
                InitiativeDecision(
                    "budget_exhausted",
                    detail=f"{self.daily_budget} self-started items in the last 24h",
                    tick_id=tick_id,
                )
            )

        blockers = self.controller.orchestrator.task_store.blocked_missing_capabilities()
        if not blockers:
            return self._record(
                InitiativeDecision("idle", detail="no structured capability blocker", tick_id=tick_id)
            )

        current_catalog = {
            str(getattr(spec, "name", "")).strip()
            for spec in self.controller.orchestrator.operations_registry.catalog()
            if str(getattr(spec, "name", "")).strip()
        }
        candidate = next(
            (
                blocker
                for blocker in blockers
                if str(blocker["capability"]).strip() in current_catalog
                and str(blocker["capability"]).strip()
                not in {
                    str(name).strip()
                    for name in blocker.get("catalog_at_block") or []
                    if str(name).strip()
                }
            ),
            None,
        )
        if candidate is None:
            return self._record(
                InitiativeDecision("idle", detail="no newly available blocked capability", tick_id=tick_id)
            )

        chosen = Candidate(
            kind=KIND_CAPABILITY_RESUME,
            ref=str(candidate["session"].id),
            title=f"Resume {candidate['capability']}"[:200],
            reason=f"capability {candidate['capability']} became available",
            payload={"capability": str(candidate["capability"])},
        )
        decision = InitiativeDecision(
            "dispatched", candidate=chosen, considered=[chosen], tick_id=tick_id
        )
        self._record(decision)
        try:
            resumed = self.controller.resume_available_capabilities(limit=1)
            if not resumed:
                decision.decision = "idle"
                decision.detail = "capability blocker was claimed elsewhere"
                self._record(decision, update=True)
        except Exception as exc:  # noqa: BLE001 - failed unattended work is recorded
            logger.exception("initiative: capability resume failed for %s", chosen.ref)
            decision.decision = "error"
            decision.detail = f"{type(exc).__name__}: {exc}"[:1000]
            self._record(decision, update=True)
        return decision

    def candidates(self, *, record_skips: bool = True) -> list[Candidate]:
        """All dispatchable work, best first.

        Work without a configured dispatcher is left out. ``record_skips=False``
        judges issues without writing skips to history.
        """
        found = list(self._integration_candidates()) if self.adoption_service is not None else []
        if self.controller is not None:
            issues = self._issue_candidates(record_skips=record_skips)
            if _gate_preflight_enabled():
                # 2026-12-24: the one review retry was blocked by a preflight
                # and hid seven workable issues all night. Judge the blocked
                # ones only when nothing else is left.
                issues = self._without_preflight_blocked(issues) or issues
            retries = [c for c in issues if c.reason == REVIEW_RETRY_REASON]
            if retries:
                # Review findings go straight back to the coder, before new work.
                issues = retries
            # Integration work is dispatched first; asking the planner then
            # would be a paid call whose answer is thrown away.
            elif self._planner is not None and not found:
                issues = self._planned_issue(issues, act=record_skips)
            found.extend(issues)
            found.extend(self._idea_candidates())
        return found

    def _recent_experiments(self, limit: int = 10) -> list[dict[str, Any]]:
        """What Nexus tried lately and how it ended, including the newest adoption outcome (#439)."""
        with_adoption = True
        try:
            rows = self._conn.execute(
                "SELECT e.id, e.goal, e.status, e.error, "
                "a.status AS adoption_status, a.reason AS adoption_reason, "
                "r.verdict AS reverification_verdict, r.reason AS reverification_reason "
                "FROM experiments e "
                "LEFT JOIN experiment_adoptions a ON a.rowid = ("
                "  SELECT a2.rowid FROM experiment_adoptions a2 "
                "  WHERE a2.experiment_id = e.id ORDER BY a2.rowid DESC LIMIT 1) "
                "LEFT JOIN reverifications r ON r.id = ("
                "  SELECT r2.id FROM reverifications r2 "
                "  WHERE r2.experiment_id=e.id ORDER BY r2.id DESC LIMIT 1) "
                "WHERE e.ended_at IS NOT NULL ORDER BY CASE "
                " WHEN r.verdict IN ('hung_test', 'reverify_timeout') "
                " THEN MAX(e.ended_at, r.finished_at) ELSE e.ended_at END DESC LIMIT ?",
                (limit,),
            ).fetchall()
        except sqlite3.OperationalError:
            try:
                rows = self._conn.execute(
                    "SELECT e.id, e.goal, e.status, e.error, "
                    "a.status AS adoption_status, a.reason AS adoption_reason, "
                    "'' AS reverification_verdict, '' AS reverification_reason "
                    "FROM experiments e "
                    "LEFT JOIN experiment_adoptions a ON a.rowid = ("
                    "  SELECT a2.rowid FROM experiment_adoptions a2 "
                    "  WHERE a2.experiment_id = e.id ORDER BY a2.rowid DESC LIMIT 1) "
                    "WHERE e.ended_at IS NOT NULL ORDER BY e.ended_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            except sqlite3.OperationalError:
                with_adoption = False
                try:
                    rows = self._conn.execute(
                        "SELECT id, goal, status, error FROM experiments "
                        "WHERE ended_at IS NOT NULL ORDER BY ended_at DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                except sqlite3.OperationalError:
                    return []
        recent = []
        for row in rows:
            lines = str(row["goal"] or "").strip().splitlines()
            entry = {
                "title": lines[0][:120] if lines else "",
                "status": str(row["status"] or ""),
                "error": summarize_error(row["error"]),
            }
            if with_adoption:
                entry["adoption_status"] = str(row["adoption_status"] or "")
                entry["adoption_reason"] = " ".join(str(row["adoption_reason"] or "").split())[:200]
                entry["reverification_verdict"] = str(row["reverification_verdict"] or "")
                entry["reverification_reason"] = str(row["reverification_reason"] or "")
            try:
                worktree_path = None
                get_experiment = getattr(self.experiment_service, "get", None)
                if callable(get_experiment):
                    experiment = get_experiment(str(row["id"]))
                    worktree_path = getattr(experiment, "worktree_path", None)
                if self._drift_reader is not None:
                    drift = self._drift_reader(str(row["id"]), worktree_path)
                else:
                    from modules.github_work_tracking import GitHubWorkTrackingService
                    tracker = GitHubWorkTrackingService(
                        db_path=self.db_path,
                        repo_root=str(getattr(self.experiment_service, "repo_root", "/agent")),
                    )
                    try:
                        drift = tracker.branch_drift(str(row["id"]), worktree_path)
                    finally:
                        tracker.close()
            except Exception:
                drift = {"commits_behind": "unknown", "overlap_files": "unknown"}
            entry["commits_behind"] = drift.get("commits_behind", "unknown")
            entry["overlap_files"] = drift.get("overlap_files", "unknown")
            recent.append(entry)
        return recent

    def _reverify_parked(self) -> None:
        """Best-effort free maintenance, once per experiment and main commit."""
        if (os.environ.get("NEXUS_REVERIFY_PARKED", "1").strip().lower()
                in {"0", "false", "off", "no"}):
            return
        if self._reverification_launcher is not None:
            try:
                self._reverification_launcher()
            except Exception as exc:
                logger.warning("initiative: could not schedule parked re-verification: %s", exc)

    def _planned_issue(self, issues: list[Candidate], *, act: bool = True) -> list[Candidate]:
        """The one issue the planner picks as next, or none (#354).

        No plan means no issue work this tick: taking issues in list order
        is what the planning step replaces. The planner may also split a stuck
        or large issue into parts (#626), even when nothing else is open.
        """
        if not issues and not (act and self._exhausted_issues and self._issue_creator is not None):
            return []
        # #1130: after an idle decision with an unchanged task situation, do
        # not spend another paid/subscription planner call for 30 minutes.
        if self._planner_suppressed():
            logger.info("initiative: planner suppressed (idle within 30min, tasks unchanged)")
            return []
        self._planner_called = True
        self._planner_ran_this_tick = True
        self._attach_split_notes()
        choice = self._planner.choose(
            [{"number": int(c.ref), "title": c.title, "body": c.payload.get("body", ""),
              "done_probe": c.payload.get("done_probe")} for c in issues],
            recent=self._recent_experiments(),
            exhausted=self._exhausted_issues,
            proposals=self._open_proposal_titles,
            decisions=self._owner_decisions(),
            mission=self._text_setting("nexus.planner_mission"),
            budget_left=(self.daily_budget - self._spent_today()) if self.daily_budget else None,
            reflections=self._reflection_ideas(),
            tick_id=self._current_tick_id,
        )
        if choice is None:
            return []
        if act and choice.split_parts:
            self._split_issue(choice.split_issue, choice.split_parts, choice.reason, issues)
        if not choice.issue:
            return []
        chosen = next(c for c in issues if int(c.ref) == choice.issue)
        chosen.reason = choice.reason
        chosen.payload["planned"] = True
        if choice.proposal_title and self._proposal_slot_free():
            chosen.payload["proposal"] = {"title": choice.proposal_title, "body": choice.proposal_body}
        return [chosen]

    def _attach_split_notes(self) -> None:
        """#827: a free local 'simpler design' note for trend-guarded splits.

        Runs right before the planner is asked, so the note reaches the split
        prompt as context. Best effort: a failed call leaves the entry without
        a note and the split runs without it. Written notes are cached per
        (issue, reason, body, findings), so an unchanged issue is not asked
        again on the next tick (or twice in one tick), while an edited body or
        a new review gets a fresh note; a failed call is retried next time.
        """
        writer = self._split_note_writer
        if writer is None:
            return
        for entry in self._exhausted_issues:
            # Both flags: an unapproved issue (split flag cleared) never has
            # its body sent to the model or a note put in the prompt.
            if not (entry.get("split_guard") and entry.get("trend_guard")):
                entry.pop("split_note", None)
                continue
            number = int(entry["number"])
            entry.pop("split_note", None)
            body = self._exhausted_bodies.get(number, "")
            try:
                findings = review_trend.latest_review_summary(self._conn, number)
            except sqlite3.Error:
                findings = ""
            key = (number, str(entry.get("last_reason") or ""), body, findings)
            if key in self._split_notes:
                entry["split_note"] = self._split_notes[key]
                continue
            try:
                note = writer(number, body, findings)
            except Exception:  # noqa: BLE001 - the split runs without the note
                logger.warning("initiative: split note call failed for #%s", number, exc_info=True)
                continue
            note = " ".join(str(note or "").split())[:_SPLIT_NOTE_CHARS]
            if not note:
                continue
            self._split_notes[key] = note
            entry["split_note"] = note

    # ---- self-release of own proposals (#683) -------------------------------

    def _release_own_proposal(self, issue: dict[str, Any]) -> bool:
        """Release one of Nexus' own planner proposals after the wait.

        Stays with the owner: anything not written by the planning step (the
        status issue, "Nexus needs" requests), anything touching Nexus' own
        safeguards, and anything the owner answered with "stop".
        """
        if self._proposal_releaser is None:
            return False
        body = str(issue.get("body") or "")
        title = str(issue.get("title") or "")
        if PLANNER_PROPOSAL_MARK not in body or title.lower().startswith("nexus needs"):
            return False
        if EU_PROPOSAL_MARK in body or EXTERNAL_ISSUE_MARK in body:
            return False  # owner 2026-12-16: only the owner approves an EU step
        text = f"{title}\n{body}".lower()
        hits = [word for word in SAFEGUARD_WORDS if word in text]
        if hits:
            self._note_safeguard_hold(issue, hits)
            return False
        for comment in issue.get("comments") or []:
            if re.search(r"\bstop\b", str(comment.get("body") if isinstance(comment, dict) else comment), re.I):
                return False
        created = _parse_timestamp(str(issue.get("createdAt") or ""))
        if created is None or _utcnow() - created < timedelta(hours=self._proposal_wait_hours()):
            return False
        try:
            self._proposal_releaser(
                int(issue["number"]),
                f"Nexus released its own proposal after {self._proposal_wait_hours()} h without an "
                "objection from the owner. Comment `stop` or close it to keep it from running.",
            )
        except Exception as exc:  # noqa: BLE001 - tried again next tick
            logger.warning("initiative: could not release proposal #%s: %s", issue.get("number"), exc)
            return False
        return True

    def _note_safeguard_hold(self, issue: dict[str, Any], hits: list[str]) -> None:
        """Say once on the issue that it waits for the owner, and why.

        2026-12-07: weekly review #884 named ``nexus_reviewer`` in passing and
        silently stayed with the owner for a week."""
        if self._issue_commenter is None:
            return
        if any(SAFEGUARD_HOLD_MARKER in str(c.get("body") if isinstance(c, dict) else c)
               for c in issue.get("comments") or []):
            return
        words = ", ".join(f"`{word}`" for word in hits[:5])
        try:
            self._issue_commenter(
                int(issue["number"]),
                f"{SAFEGUARD_HOLD_MARKER}\nNexus does not release this proposal itself: it mentions "
                f"its own safeguards ({words}). It waits for the owner: remove the `proposal` "
                "label to let Nexus work on it, or close it.",
            )
        except Exception as exc:  # noqa: BLE001 - tried again next tick
            logger.warning("initiative: safeguard-hold comment failed for #%s: %s", issue.get("number"), exc)

    def _proposal_wait_hours(self) -> int:
        raw = self._text_setting("nexus.proposal_wait_hours")
        try:
            return max(0, int(raw)) if raw is not None else PROPOSAL_WAIT_HOURS
        except ValueError:
            return PROPOSAL_WAIT_HOURS

    # ---- splitting (#626) --------------------------------------------------

    def _splits(self) -> dict[int, tuple[str, dict[str, Any]]]:
        """Parent issue -> (tick id, detail) of every recorded split."""
        try:
            rows = self._conn.execute(
                "SELECT tick_id, source_ref, detail FROM nexus_initiative_log WHERE decision = ?",
                (DECISION_SPLIT,),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        found: dict[int, tuple[str, dict[str, Any]]] = {}
        for row in rows:
            try:
                found[int(row["source_ref"])] = (row["tick_id"], json.loads(row["detail"] or "{}"))
            except (TypeError, ValueError):
                continue
        return found

    @staticmethod
    def _split_plan(detail: dict[str, Any]) -> list[tuple[str, str]] | None:
        """The stored parts of a recorded split, or ``None`` when it has none."""
        plan = detail.get("plan")
        if not isinstance(plan, list):
            return None
        cleaned = [
            (str(part["title"]), str(part["body"]))
            for part in plan
            if isinstance(part, dict) and part.get("title") and part.get("body")
        ]
        return cleaned or None

    def _split_parent_approved(self, parent: int, issues: list[Candidate]) -> bool:
        """Re-check the parent's current approval before children are created.

        #821 review: an approval revoked or invalidated by an edit since the
        split was offered must not produce runnable child issues. Fails closed.
        """
        for candidate in issues:
            if int(candidate.ref) == parent:
                verdict = issue_approvals.check_execution(
                    self._conn,
                    repository=self._repository,
                    issue_number=parent,
                    title=str(candidate.payload.get("raw_title") or candidate.title),
                    body=str(candidate.payload.get("raw_body") or candidate.payload.get("body") or ""),
                    skip_content_hash=bool(candidate.payload.get("author_trusted")),
                    trusted_author=bool(candidate.payload.get("author_trusted")),
                )
                if not verdict.allowed:
                    logger.info("initiative: not splitting #%s: %s", parent, verdict.reason)
                return verdict.allowed
        entry = next(
            (e for e in getattr(self, "_exhausted_issues", [])
             if int(e.get("number")) == parent),
            None,
        )
        body = getattr(self, "_exhausted_bodies", {}).get(parent, "")
        if entry is None and not body:
            logger.info(
                "initiative: not splitting #%s: no issue text to re-check the approval against",
                parent,
            )
            return False
        title = str(entry.get("title") or f"Issue #{parent}") if entry else f"Issue #{parent}"
        trusted = bool(getattr(self, "_exhausted_trust", {}).get(parent, False))
        verdict = issue_approvals.check_execution(
            self._conn,
            repository=self._repository,
            issue_number=parent,
            title=title,
            body=body,
            skip_content_hash=trusted,
            trusted_author=trusted,
        )
        if not verdict.allowed:
            logger.info("initiative: not splitting #%s: %s", parent, verdict.reason)
        return verdict.allowed

    def _last_size_stop(self, parent: int) -> tuple[str, int | None, list[str]] | None:
        """#1216: (branch, PR, files) when the parent's last end was a size stop.

        The newest ended experiment linked to *parent* must show a pre-review
        ``diff_too_large`` stop (experiment error or adoption reason, #1178)
        and name a branch; the files are the paths its reason lists (#1207).
        """
        newest: tuple[str, sqlite3.Row] | None = None
        for table in ("github_experiment_links", "github_work_links"):
            try:
                rows = self._conn.execute(
                    f"""
                    SELECT l.experiment_id AS experiment_id, e.error AS error,
                           e.ended_at AS ended_at, e.created_at AS created_at,
                           a.status AS adoption_status, a.reason AS adoption_reason
                    FROM {table} l JOIN experiments e ON e.id = l.experiment_id
                    LEFT JOIN experiment_adoptions a ON a.experiment_id = l.experiment_id
                    WHERE l.issue_number = ? AND e.ended_at IS NOT NULL
                    """,
                    (parent,),
                ).fetchall()
            except sqlite3.OperationalError:
                continue
            for row in rows:
                key = str(row["ended_at"] or row["created_at"] or "")
                if newest is None or key > newest[0]:
                    newest = (key, row)
        if newest is None:
            return None
        row = newest[1]
        # The verification-stage stop sets the experiment error; the stop right
        # before the paid review sets the adoption reason (#1178).
        adoption = str(row["adoption_reason"] or "")
        if str(row["adoption_status"] or "") in ("adopted", "succeeded"):
            adoption = ""
        stops = [r for r in (str(row["error"] or ""), adoption)
                 if review_size_stats.is_pre_review_size_stop(r)]
        if not stops:
            return None
        files = list(dict.fromkeys(
            path for stop in stops for path in review_size_stats.stop_reason_files(stop)))
        branch, pr_number = self._experiment_branch(str(row["experiment_id"]))
        if not branch:
            return None
        return branch, pr_number, files

    def _experiment_branch(self, experiment_id: str) -> tuple[str, int | None]:
        """#1216: the branch and PR number recorded for an experiment, if any."""
        branch = ""
        pr_number: int | None = None
        for table in ("github_experiment_links", "github_work_links"):
            try:
                row = self._conn.execute(
                    f"SELECT branch_name, pr_number FROM {table} WHERE experiment_id = ?",
                    (experiment_id,),
                ).fetchone()
            except sqlite3.OperationalError:
                continue
            if row is not None:
                branch = str(row["branch_name"] or "") or branch
                if row["pr_number"] is not None:
                    pr_number = int(row["pr_number"])
        if not branch:
            try:
                row = self._conn.execute("SELECT branch_name FROM experiments WHERE id = ?",
                                         (experiment_id,)).fetchone()
            except sqlite3.OperationalError:
                row = None
            branch = str(row["branch_name"] or "") if row is not None else ""
        return branch, pr_number

    def _branch_on_origin(self, branch: str) -> bool:
        """#1216: True when `git ls-remote` still lists *branch* on origin."""
        if self._origin_branch_probe is not None:
            try:
                return bool(self._origin_branch_probe(branch))
            except Exception:  # noqa: BLE001 - a failed probe means no note
                return False
        import subprocess

        try:
            proc = subprocess.run(
                ["git", "ls-remote", "--exit-code", "origin", f"refs/heads/{branch}"],
                cwd=str(self._preflight_repo()), capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return False
        return proc.returncode == 0 and bool(proc.stdout.strip())

    def _prior_code_notes(self, parent: int, plan: list[tuple[str, str]]) -> list[str]:
        """#1216: one salvage note per part, or empty strings when there is none.

        Each part keeps the stopped diff's files its title or body mentions
        (all of them when none match); no size stop, branch or origin ref
        means no note.
        """
        stop = self._last_size_stop(parent)
        if stop is None:
            return [""] * len(plan)
        branch, pr_number, files = stop
        if not self._branch_on_origin(branch):
            return [""] * len(plan)
        return [
            review_size_stats.prior_code_note(
                branch, pr_number,
                review_size_stats.files_mentioned_in(files, title, text),
            )
            for title, text in plan
        ]

    def _split_issue(self, parent: int, parts: list[tuple[str, str]], reason: str,
                     issues: list[Candidate]) -> None:
        """Open the parts as issues of their own and note the split on the parent.

        The parts are Nexus' own issues, so they need no new approval; the
        parent's current approval is re-checked before any child is created.
        One level of splitting a part is allowed. The record is updated after
        every created part, so an interrupted split resumes on a later tick
        without duplicating the parts that were already created (#821 review).
        """
        if self._issue_creator is None:
            return
        existing = self._splits().get(parent)
        if existing is not None:
            tick_id, detail = existing
            plan = self._split_plan(detail)
            if plan is None:
                return  # a record without a stored plan cannot resume safely
        else:
            tick_id, detail = uuid.uuid4().hex, {}
            plan = [(str(title), str(text)) for title, text in parts]
        if not plan:
            return
        # Re-check the parent's approval before creating (more) children.
        if not self._split_parent_approved(parent, issues):
            return
        body = next((str(c.payload.get("body") or "") for c in issues if int(c.ref) == parent), None)
        if body is None:
            body = getattr(self, "_exhausted_bodies", {}).get(parent, "")
        depth = _split_depth(body)
        if depth >= _MAX_SPLIT_DEPTH:
            logger.info("initiative: #%s is already a part of a part; not split again", parent)
            return
        # #1216: point each part at the code a size-stopped attempt left on
        # its branch, above the footer.
        notes = self._prior_code_notes(parent, plan)
        children = [int(n) for n in detail.get("children") or []]
        for index in range(len(children), len(plan)):
            title, text = plan[index]
            note = notes[index] if index < len(notes) else ""
            head = f"{text}\n\n{note}\n\n" if note else f"{text}\n\n"
            try:
                number = self._issue_creator(
                    title,
                    f"{head}---\nPart {index + 1} of {len(plan)} of #{parent}, split by the "
                    f"Nexus planning step: {reason}\n{_SPLIT_MARKER.format(depth=depth + 1)}",
                )
            except Exception as exc:  # noqa: BLE001 - the parts made so far stay
                logger.warning("initiative: could not open part %s of #%s: %s", index + 1, parent, exc)
                break
            if not number:
                continue
            children.append(int(number))
            detail.update({
                "children": children,
                "parts": len(plan),
                "plan": [{"title": t, "body": b} for t, b in plan],
                "reason": reason,
                "closed": False,
            })
            # Persist after every single child: a crash mid-loop keeps the
            # progress and the next tick creates only the missing parts.
            self._record(InitiativeDecision(
                DECISION_SPLIT,
                candidate=Candidate(KIND_ISSUE, str(parent), "", reason),
                detail=json.dumps(detail),
                tick_id=tick_id,
            ), update=existing is not None)
        if not children:
            return
        if len(children) < len(plan) or detail.get("commented"):
            return  # partial or already announced; the resume finishes it
        detail["commented"] = True
        self._record(InitiativeDecision(
            DECISION_SPLIT,
            candidate=Candidate(KIND_ISSUE, str(parent), "", reason),
            detail=json.dumps(detail),
            tick_id=tick_id,
        ), update=True)
        if self._issue_commenter is not None:
            try:
                self._issue_commenter(
                    parent,
                    f"Nexus split this issue into {', '.join(f'#{n}' for n in children)}: {reason}\n\n"
                    "It closes this issue once all parts are closed.",
                )
            except Exception as exc:  # noqa: BLE001 - tried again on resume
                logger.warning("initiative: split comment failed for #%s: %s", parent, exc)

    def _resume_incomplete_splits(self) -> None:
        """Create the parts an interrupted split did not finish (#821 review).

        Runs once per tick next to the closing pass, so a crash between two
        child creations is healed even when the planner does not pick the
        split again; already created parts are never created twice.
        """
        if self._issue_creator is None:
            return
        for parent, (_tick_id, detail) in self._splits().items():
            plan = self._split_plan(detail)
            if plan is None or detail.get("closed"):
                continue
            children = [int(n) for n in detail.get("children") or []]
            if len(children) >= len(plan):
                continue
            logger.info(
                "initiative: resuming interrupted split of #%s (%d of %d parts created)",
                parent, len(children), len(plan),
            )
            self._split_issue(parent, plan, str(detail.get("reason") or "split"), [])

    def _close_finished_splits(self, open_numbers: set[int]) -> None:
        """Close a split issue once the whole split exists and no part is open."""
        if self._issue_closer is None or not open_numbers:
            return
        for parent, (tick_id, detail) in self._splits().items():
            children = [int(n) for n in detail.get("children") or []]
            plan = self._split_plan(detail)
            parts = len(plan) if plan is not None else len(children)
            if detail.get("closed") or parent not in open_numbers or not children:
                continue
            if len(children) < parts:
                continue  # the split is not fully created yet (#821 review)
            if any(n in open_numbers for n in children):
                continue
            try:
                self._issue_closer(
                    parent, f"All parts ({', '.join(f'#{n}' for n in children)}) are closed.",
                )
            except Exception as exc:  # noqa: BLE001 - tried again next tick
                logger.warning("initiative: could not close split issue #%s: %s", parent, exc)
                continue
            detail["closed"] = True
            self._record(InitiativeDecision(DECISION_SPLIT, detail=json.dumps(detail), tick_id=tick_id),
                         update=True)

    def _close_stale_pull_requests(self, open_numbers: set[int]) -> None:
        """Close open Nexus PRs (branch ``nexus/<issue>-...``) whose issue is closed or split.

        A split issue stays open until its parts are done, but they replace
        its PR as soon as all of them exist. A part may continue the branch of
        the split issue, so the issue the PR tracks counts, not the branch name.
        The open-issue list is capped, so a PR whose issue is missing from it
        is only a suspect: the closer confirms the issue is really closed
        before it touches the PR. The branch is kept.
        """
        if self._pr_lister is None or self._stale_pr_closer is None or not open_numbers:
            return
        try:
            pulls = self._pr_lister() or []
        except Exception as exc:  # noqa: BLE001 - housekeeping must not stop the tick
            logger.warning("initiative: pull request lookup failed: %s", exc)
            return
        split_into: dict[int, list[int]] = {}
        for parent, (_tick_id, detail) in self._splits().items():
            children = [int(n) for n in detail.get("children") or []]
            if children and len(children) >= len(self._split_plan(detail) or children):
                split_into[parent] = children
        closed = 0
        for pull in pulls:
            match = _NEXUS_BRANCH_RE.match(str(pull.get("headRefName") or ""))
            if match is None or pull.get("number") is None:
                continue
            tracked = _PR_TRACKS_RE.search(str(pull.get("body") or ""))
            issue = int((tracked or match).group(1))
            children = split_into.get(issue)
            if issue in open_numbers and not children:
                continue
            if children:
                text = (
                    f"Issue #{issue} was split into {', '.join(f'#{n}' for n in children)}, which "
                    "replace this pull request. Closed by Nexus; the branch is kept."
                )
            else:
                text = (
                    f"Issue #{issue} is closed, so this pull request is no longer needed: its "
                    "work was finished elsewhere (split parts, a later attempt) or the issue "
                    "was dropped. Closed by Nexus; the branch is kept."
                )
            try:
                done = self._stale_pr_closer(int(pull["number"]), issue, text, bool(children))
            except Exception as exc:  # noqa: BLE001 - tried again next tick
                logger.warning("initiative: could not close PR #%s: %s", pull.get("number"), exc)
                continue
            if done:
                closed += 1
                if closed >= _MAX_STALE_PR_CLOSES:
                    return

    def _owner_decisions(self) -> list[dict[str, str]]:
        """Proposals the owner closed, with why; none when they cannot be read."""
        if self._decision_lister is None:
            return []
        try:
            return list(self._decision_lister() or [])
        except Exception as exc:  # noqa: BLE001 - planning goes on without them
            logger.warning("initiative: owner decisions unavailable: %s", exc)
            return []

    def _reflection_ideas(self) -> list[dict[str, str]]:
        """Recent non-duplicate suggestions from stored reflections (#630).

        Empty when the table is missing or holds nothing usable, so the
        planner prompt is then exactly what it was without reflections.
        """
        from modules.experiment_reflection import recent_suggestions
        from modules.nexus_planner import MAX_REFLECTION_IDEAS

        try:
            return recent_suggestions(self._conn, limit=MAX_REFLECTION_IDEAS)
        except Exception as exc:  # noqa: BLE001 - planning goes on without them
            logger.warning("initiative: reflection ideas unavailable: %s", exc)
            return []

    def _proposal_slot_free(self) -> bool:
        """Fewer than three proposals are open; unknown counts as full.

        The issue list is capped, so it can miss older proposals: the count
        comes from its own exhaustive query when one is configured.
        """
        if self._proposal_counter is None:
            return self._open_proposals < _MAX_OPEN_PROPOSALS
        try:
            return self._proposal_counter() < _MAX_OPEN_PROPOSALS
        except Exception as exc:  # noqa: BLE001 - no proposal is the safe side
            logger.warning("initiative: proposal count failed: %s", exc)
            return False

    # ---- the tick --------------------------------------------------------

    def _reflect_pending(self) -> None:
        """Best-effort bounded reflection, independent of the tick decision."""
        if (self._text_setting("nexus.reflection_enabled") or "1").strip() == "0":
            return

        def run() -> None:
            try:
                self._reflection_sweep(limit=2, db_path=self.db_path)
            except Exception as exc:  # noqa: BLE001 - reflection never owns lifecycle
                logger.warning("initiative: pending-reflection sweep failed: %s", exc)

        worker = threading.Thread(target=run, name="experiment-reflection-sweep", daemon=True)
        worker.start()
        worker.join(timeout=self._reflection_timeout_seconds)
        if worker.is_alive():
            logger.warning(
                "initiative: pending-reflection sweep exceeded %.3fs; tick continues",
                self._reflection_timeout_seconds,
            )

    def _phrase_pending_lessons(self) -> None:
        """Best-effort bounded lesson phrasing with the local model (#715)."""
        if (self._text_setting("nexus.lessons_enabled") or "1").strip() == "0":
            return

        def run() -> None:
            try:
                self._lessons_sweep(limit=2, db_path=self.db_path)
            except Exception as exc:  # noqa: BLE001 - phrasing never owns lifecycle
                logger.warning("initiative: pending-lesson sweep failed: %s", exc)

        worker = threading.Thread(target=run, name="experiment-lessons-sweep", daemon=True)
        worker.start()
        worker.join(timeout=self._reflection_timeout_seconds)
        if worker.is_alive():
            logger.warning(
                "initiative: pending-lesson sweep exceeded %.3fs; tick continues",
                self._reflection_timeout_seconds,
            )

    def _sweep_stalled_experiments(self) -> None:
        """Best-effort stall recovery before the initiative gates.

        Must run before ``busy_reason`` and the budget: a stale experiment is
        exactly what could keep both closed. Service doubles may lack the sweep.
        """
        sweep = getattr(self.experiment_service, "sweep_stalled_experiments", None)
        if not callable(sweep):
            return
        try:
            stalled = sweep()
        except Exception as exc:  # noqa: BLE001 - initiative must remain available
            logger.warning("initiative: stalled-experiment sweep failed: %s", exc)
            return
        if stalled:
            logger.warning(
                "initiative: marked %d stalled experiment(s) failed before tick",
                len(stalled),
            )

    def tick(self) -> InitiativeDecision:
        tick_id = uuid.uuid4().hex
        self._current_tick_id = tick_id
        self._planner_called = False
        self._planner_ran_this_tick = False
        self._open_issue_numbers_cache = None
        self._reflect_pending()
        self._phrase_pending_lessons()
        if self._paused():
            return self._record(InitiativeDecision(DECISION_PAUSED, detail="paused by the owner", tick_id=tick_id))
        self._sweep_stalled_experiments()
        self.enforce_issue_approvals()
        busy = self.busy_reason()
        if busy is not None:
            return self._record(InitiativeDecision("busy", detail=busy, tick_id=tick_id))
        stale = self._stale_service_revisions()
        if stale is not None:
            startup, checkout = stale
            decision = self._record(InitiativeDecision(
                "service_stale",
                detail=f"git_revision={startup} checkout_revision={checkout}",
                tick_id=tick_id,
            ))
            if self._restart_hook is not None and not self._restart_cooldown_active():
                try:
                    self._restart_hook()
                except Exception as exc:  # noqa: BLE001 - the activity must survive a failed hand-off
                    logger.exception("initiative: stale service restart hand-off failed")
                    decision.detail += f"; restart failed: {type(exc).__name__}: {exc}"[:500]
                    self._record(decision, update=True)
            return decision

        if self.before_planning is not None:
            early = self.before_planning()
            if early is not None:
                if not early.tick_id:
                    early.tick_id = tick_id
                    self._record(early)
                return early

        # Hand off maintenance after the busy and stale-service guards.
        # A completed pass can enter the normal adoption path on a later tick.
        self._reverify_parked()
        self._maybe_start_prereview_probe()  # #1405: free pre-review probe on every working tick
        self._maybe_start_prereview_two_pass()  # #1412: two-pass free pre-review after single-prompt is done

        cooling = self._providers_cooling_down()
        if cooling is not None:
            # Every paid coder would refuse at once (#753): start nothing paid.
            # The local worker is not limited and keeps running its own work.
            earliest = min(cooling.values())
            logger.warning("initiative: all coding providers cooling down; earliest reset %s", earliest)
            self._maybe_start_free_local_work()  # #1406: case, then draft, then speed probe
            return self._record(InitiativeDecision(
                DECISION_PROVIDERS_COOLING_DOWN,
                detail=json.dumps({"earliest_reset": earliest, "providers": cooling}, sort_keys=True),
                tick_id=tick_id,
            ))

        host_blocked = self._host_blocked()
        if host_blocked is not None:
            # The host's git is broken (#1115): starting new experiments would
            # fail the same way and burn attempts. Wait out the cooldown.
            logger.warning("initiative: host blocker active; starting nothing: %s", host_blocked)
            return self._record(InitiativeDecision(
                DECISION_HOST_BLOCKER,
                detail=host_blocked,
                tick_id=tick_id,
            ))

        extra_provider: str | None = None
        external = self._external_step(tick_id)
        if external is not None:
            found = [external]
        elif self.daily_budget and self._spent_today() >= self.daily_budget:
            # Verified work is still adopted, and review findings still go back
            # to the coder, when the budget for new work is used up (#538).
            found = [
                c for c in (self._integration_candidates() if self.adoption_service is not None else [])
                if _FRESH_ADOPTION in c.reason and not self._adoption_dispatched_before(c.ref)
            ]
            if self.controller:
                retries = [c for c in self._issue_candidates() if c.reason == REVIEW_RETRY_REASON]
                # A blocked retry must not use up the tick of an extra start.
                found += self._without_preflight_blocked(retries) if _gate_preflight_enabled() else retries
            if not found and self.controller:
                # Provider-specific extra budget (mailbox ``extra_budget_<provider>``):
                # new work that is pinned to that provider.
                extra_provider = self._provider_extra_left()
                if extra_provider is not None:
                    found = [c for c in self.candidates() if c.kind in (KIND_ISSUE, KIND_IDEA)]
                    if not found:
                        # Paid extra starts are left but nothing is workable.
                        self._idle_refill(tick_id)
                        extra_provider = None
            if not found:
                self._maybe_start_free_local_work()  # #1406: case, then draft, then speed probe
                return self._record(
                    InitiativeDecision(
                        "budget_exhausted",
                        detail=f"{self.daily_budget} self-started items in the last 24h",
                        tick_id=tick_id,
                    )
                )
        else:
            found = self.candidates()
        if found and _gate_preflight_enabled():
            found = self._without_preflight_blocked(found)
            if not found:
                return self._record(InitiativeDecision(
                    "idle", detail="every candidate is preflight-blocked on this main", tick_id=tick_id,
                ))
        if not found:
            self._idle_refill(tick_id)
            return self._record(
                InitiativeDecision("idle", detail="no actionable work found", tick_id=tick_id)
            )

        chosen = found[0]
        # Centralized execution boundary: even though candidates were checked
        # when listed, re-verify at dispatch time so nothing unapproved is
        # ever handed to the controller.
        if chosen.kind == KIND_ISSUE:
            from modules.experiment_service.resume import protected_issue_numbers

            if int(chosen.ref) in protected_issue_numbers(self._conn):
                return self._record(InitiativeDecision(
                    "busy", candidate=chosen, detail="issue has an interrupted run to verify",
                    tick_id=tick_id,
                ))
            verdict = self._execution_allowed(chosen)
            if not verdict.allowed:
                logger.info(
                    "initiative: dispatch of issue #%s blocked at the boundary: %s",
                    chosen.ref, verdict.reason,
                )
                return self._record(
                    InitiativeDecision(
                        DECISION_SKIPPED_UNAPPROVED_ISSUE,
                        candidate=chosen,
                        considered=found[:10],
                        detail=verdict.reason,
                        tick_id=tick_id,
                    )
                )
            if _gate_preflight_enabled():
                from modules.gate_preflight import preflight

                issue_text = _preflight_issue_text(chosen)
                result = preflight(issue_text, self._preflight_repo())
                if result.status == "blocked":
                    failing_ids = sorted(result.failing_ids)
                    # Distinct host faults must not share one signature (#1305).
                    signature = _sha256("\n".join(failing_ids or [result.error]).encode())
                    short_tails = {
                        test_id: "\n".join(str(tail).splitlines()[-40:])[-4000:]
                        for test_id, tail in (result.tails or {}).items()
                        if test_id in failing_ids
                    }
                    return self._record(
                        InitiativeDecision(
                            "preflight_blocked",
                            candidate=chosen,
                            considered=found[:10],
                            detail=json.dumps(
                                {
                                    "ids": failing_ids,
                                    "tails": short_tails,
                                    "signature": signature,
                                    "error": result.error,
                                    "main_sha": result.main_sha,
                                    "issue_hash": _sha256(issue_text.encode()),
                                },
                                sort_keys=True,
                            ),
                            tick_id=tick_id,
                        )
                    )
        decision = InitiativeDecision(
            "dispatched", candidate=chosen, considered=found[:10], tick_id=tick_id
        )
        if extra_provider is not None and chosen.kind in (KIND_ISSUE, KIND_IDEA):
            # Counted against extra_budget_<provider>; the coding run uses it.
            from modules.coding_provider import pin_next_provider

            decision.detail = PROVIDER_EXTRA_PREFIX + extra_provider
            pin_next_provider(extra_provider, db_path=self.db_path)
        # Persist the intent *before* acting, so a crash mid-dispatch leaves a
        # record of what Nexus was trying to do rather than a silent gap.
        self._record(decision)
        dispatched_at = _utcnow().isoformat()
        try:
            review_retry_handled = self._dispatch(chosen)
        except Exception as exc:  # noqa: BLE001 - a failed dispatch is data, not a crash
            logger.exception("initiative: dispatch failed for %s %s", chosen.kind, chosen.ref)
            decision.decision = "error"
            decision.detail = f"{type(exc).__name__}: {exc}"[:1000]
            self._record(decision, update=True)
            return decision
        # An adoption runs the paid reviewer; it has its own budget rule.
        if (chosen.kind != KIND_INTEGRATION and not review_retry_handled
                and not self._dispatch_was_paid(dispatched_at)):
            self._record(InitiativeDecision(
                _LOCAL_ONLY, detail=f"dispatch {tick_id} used only the local model", tick_id=f"local-{tick_id}",
            ))
        return decision

    def _dispatch_was_paid(self, since: str) -> bool:
        """Whether this tick used a paid model (#541); unknown counts as paid.

        Paid: the planner (Claude/Azure), an Azure-driven controller, a
        delegation to anything but the local worker, or a coding experiment.
        """
        if self._planner_called:
            return True
        orchestrator = getattr(self.controller, "orchestrator", None)
        azure = getattr(orchestrator, "_azure_drives_controller", None)
        if not callable(azure):
            return True
        try:
            if azure():
                return True
            if self._conn.execute("SELECT 1 FROM experiments WHERE created_at >= ?", (since,)).fetchone():
                return True
        except Exception:  # noqa: BLE001 - unknown is paid
            return True
        try:
            delegations = self._conn.execute(
                "SELECT content FROM nexus_task_events WHERE kind = 'delegate' AND created_at >= ?", (since,)
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                return True
            delegations = []
        for (content,) in delegations:
            try:
                event = json.loads(content or "{}")
            except (TypeError, ValueError):
                return True
            result = event.get("result") if isinstance(event.get("result"), dict) else {}
            cost = str((result.get("metadata") or {}).get("cost") or "")
            if cost in {"local", "free"}:
                continue  # a free registry model (#552)
            used = {str(event.get(k) or "") for k in ("provider", "provider_used")} - {""}
            if not used or used - {"local_worker"}:
                return True
        return False

    def _stale_service_revisions(self) -> tuple[str, str] | None:
        """Return the two revisions when live diagnostics prove the API is stale."""
        if self._diagnostics_client is None or self._checkout_revision is None:
            return None
        try:
            payload = self._diagnostics_client()
            service = payload.get("service", payload)
            startup = service.get("git_revision")
        except Exception as exc:  # noqa: BLE001 - diagnostics must not disable initiative
            logger.warning("initiative: service diagnostics failed: %s", exc)
            return None
        if not startup:
            logger.warning("initiative: service diagnostics did not report git_revision")
            return None
        try:
            checkout = self._checkout_revision()
        except Exception as exc:  # noqa: BLE001 - revision lookup must not disable initiative
            logger.warning("initiative: checkout revision lookup failed: %s", exc)
            return None
        if not checkout:
            logger.warning("initiative: checkout revision lookup returned no revision")
            return None
        startup_text = str(startup).strip()
        checkout_text = str(checkout).strip()
        if not (startup_text.startswith(checkout_text) or checkout_text.startswith(startup_text)):
            return startup_text, checkout_text
        return None

    def _restart_cooldown_active(self) -> bool:
        """Whether a recent failed restart hand-off is still cooling down."""
        row = self._conn.execute(
            """
            SELECT created_at FROM nexus_initiative_log
            WHERE decision = 'service_stale' AND detail LIKE '%; restart failed:%'
            ORDER BY created_at DESC LIMIT 1
            """
        ).fetchone()
        failed_at = _parse_timestamp(row["created_at"]) if row is not None else None
        return failed_at is not None and failed_at > _utcnow() - _SERVICE_RESTART_COOLDOWN

    def _earlier_attempts(self, issue_number: int) -> str:
        """How earlier experiments for this issue ended, for the retry (#374).

        A review that blocked the merge (#396) explains exactly what was
        wrong; without it the next attempt would make the same mistake.
        """
        from modules.experiment_handover import EARLIER_ATTEMPTS_HEADING, REVIEW_FIX_REQUIRED

        try:
            rows = self._conn.execute(
                """
                SELECT e.id AS id, e.id AS experiment_id, e.status AS status, e.error AS error,
                       a.status AS adoption_status, a.reason AS adoption_reason
                FROM github_experiment_links l
                JOIN experiments e ON e.id = l.experiment_id
                LEFT JOIN experiment_adoptions a ON a.experiment_id = e.id
                WHERE l.issue_number = ?
                ORDER BY e.created_at
                """,
                (issue_number,),
            ).fetchall()
        except sqlite3.OperationalError:
            return ""
        lines = []
        review_blocked_last = False
        for row in rows:
            # Its reason quotes the rejected text, which would reject the retry.
            if _is_goal_policy_rejection(row["status"], row["error"]):
                continue
            if self._merge_stopped(row):
                outcome = f"merge stopped: {row['adoption_reason'] or ''}"
            elif row["status"] in _RETRYABLE_EXPERIMENT_STATUSES:
                outcome = f"{row['status']}: {row['error'] or ''}"
            else:
                continue
            review_blocked_last = outcome.startswith("merge stopped: Review by ")
            lines.append(f"- experiment {str(row['id'])[:8]}, {' '.join(outcome.split())[:4000]}")
        if not lines:
            return ""
        required = f"\n\n{REVIEW_FIX_REQUIRED}" if review_blocked_last else ""
        return f"\n\n{EARLIER_ATTEMPTS_HEADING}\n" + "\n".join(lines) + required

    def _try_local_review_retry(self, candidate: Candidate) -> tuple[bool, str]:
        if candidate.reason != REVIEW_RETRY_REASON or getattr(self.adoption_service, "reviewer", None) is None:
            return False, ""
        from modules.local_review_fix import enabled, try_local_review_fix

        if not enabled():
            return False, ""
        row = self._conn.execute(
            """
            SELECT e.id
            FROM github_experiment_links l
            JOIN experiments e ON e.id = l.experiment_id
            WHERE l.issue_number = ?
            ORDER BY e.created_at DESC, e.rowid DESC LIMIT 1
            """,
            (int(candidate.ref),),
        ).fetchone()
        if row is None:
            return False, ""
        return try_local_review_fix(self.adoption_service, str(row["id"]))

    def _dispatch(self, candidate: Candidate) -> bool:
        """Return true when a same-branch review retry handled the dispatch."""
        if candidate.kind == KIND_INTEGRATION:
            if self.adoption_service is None:
                raise RuntimeError("no adoption service configured")
            self.adoption_service.start_adoption(candidate.ref)
            return False
        if self.controller is None:
            raise RuntimeError("no controller configured")
        if candidate.kind == KIND_ISSUE:
            self._announce_plan(candidate)
            body = str(candidate.payload.get("body") or "")
            if EXTERNAL_ISSUE_MARK in body:
                if candidate.payload.get("submit"):
                    self._submit_external_issue(int(candidate.ref))
                else:
                    self._run_external_issue(candidate, body)
                return False
            if self._eu_repo_runner is not None and is_eu_step(candidate.title, body):
                self._run_eu_step(candidate, body)
                return False
            handled, diagnostics = self._try_local_review_retry(candidate)
            if handled:
                return True
            outcome = self.controller.handle_issue(
                int(candidate.ref),
                title=candidate.title,
                body=str(candidate.payload.get("body") or "") + self._earlier_attempts(int(candidate.ref)),
                **({"retry_handover": diagnostics} if diagnostics else {}),
            )
            self._after_issue_dispatch(candidate, outcome)
            return False
        if candidate.kind == KIND_IDEA:
            self.controller.handle_idea(candidate.ref)
            return False
        raise RuntimeError(f"unknown candidate kind {candidate.kind!r}")

    def _external_step(self, tick_id: str) -> Candidate | None:
        """The open issue of another project, ahead of all other new work.

        Owner 2026-12-26: small free issues are often taken within a day. With
        none open, the planner looks for one, ``EXTERNAL_SEARCHES_PER_DAY`` times.
        """
        if self._external_issue_runner is None or self._issue_lister is None:
            return None
        submission = self._labelled_submission()
        if submission is not None:
            return submission
        for candidate in self._issue_candidates(record_skips=False):
            if EXTERNAL_ISSUE_MARK in str(candidate.payload.get("body") or ""):
                return candidate
        if not getattr(self, "_external_issue_open", True):
            self._idle_refill(tick_id, external_search=True)
        return None

    def _labelled_submission(self) -> Candidate | None:
        """A finished external issue with the ``submit`` label. Only people with
        write access can set labels, a comment anyone could write is not enough."""
        try:
            issues = self._issue_lister() or []
        except Exception:  # noqa: BLE001 - tried again next tick
            return None
        for issue in issues:
            labels = {str(label.get("name") if isinstance(label, dict) else label).lower()
                      for label in issue.get("labels") or []}
            if SUBMIT_LABEL in labels and EXTERNAL_ISSUE_MARK in str(issue.get("body") or ""):
                trusted = github_authorization.is_trusted_actor(
                    github_authorization.api_actor_login(issue.get("author")))
                return Candidate(KIND_ISSUE, str(issue["number"]), str(issue.get("title") or ""),
                                 "the owner released the submission",
                                 {**issue, "submit": True, "author_trusted": trusted})
        return None

    def _idle_refill(self, tick_id: str, *, external_search: bool = False) -> None:
        """Let the planner open the next step when nothing is workable.

        ``external_search`` is the daily look for an issue of another project;
        it runs although own work is open, and only with EU candidates.

        At most once per ``IDLE_REFILL_EVERY``. The planner may also split an
        issue that is out of attempts. A step whose text names a safeguard
        becomes a ``proposal`` for the owner instead of open work. Best
        effort: a failure here never fails the tick.
        """
        if self._planner is None or self._issue_creator is None:
            return
        # #1130: after an idle decision with an unchanged task situation, do
        # not spend another paid/subscription planner call for 30 minutes.
        if not external_search and getattr(self, "_external_search_tick", None) == tick_id:
            return  # this tick already asked the planner
        if not external_search and self._planner_suppressed():
            logger.info("initiative: idle-refill planner suppressed (idle within 30min, tasks unchanged)")
            return
        kind = DECISION_EXTERNAL_SEARCH if external_search else DECISION_IDLE_REFILL
        try:
            row = self._conn.execute(
                "SELECT created_at FROM nexus_initiative_log WHERE decision = ? "
                "ORDER BY created_at DESC LIMIT 1 OFFSET ?",
                (kind, EXTERNAL_SEARCHES_PER_DAY - 1 if external_search else 0),
            ).fetchone()
            when = _parse_timestamp(str(row[0])) if row else None
            # Searches count per calendar day (UTC), so each day starts with
            # fresh ones in the morning and not when yesterday's run out.
            if when is not None and (when.date() == _utcnow().date() if external_search
                                     else _utcnow() - when < IDLE_REFILL_EVERY):
                return
            # Recorded first: a failing planner is not asked again every tick.
            if external_search:
                self._external_search_tick = tick_id
            self._record(InitiativeDecision(
                kind, detail="asking the planner for the next step", tick_id=uuid.uuid4().hex,
            ))
            eu_candidates = self._eu_planner_input()
            if external_search and not eu_candidates:
                return
            self._attach_split_notes()
            self._planner_ran_this_tick = True
            choice = self._planner.choose(
                [],
                recent=self._recent_experiments(),
                exhausted=getattr(self, "_exhausted_issues", []),
                proposals=getattr(self, "_open_proposal_titles", []),
                decisions=self._owner_decisions(),
                mission=self._text_setting("nexus.planner_mission"),
                budget_left=(self.daily_budget - self._spent_today()) if self.daily_budget else None,
                reflections=self._reflection_ideas(),
                tick_id=tick_id,
                idle=True,
                eu_candidates=eu_candidates,
            )
            if choice is None:
                return
            if choice.split_parts:
                self._split_issue(choice.split_issue, choice.split_parts, choice.reason, [])
            if not choice.proposal_title:
                return
            title, body = choice.proposal_title, choice.proposal_body
            if eu_candidates and parse_target(body) is not None:
                if "#".join(map(str, parse_target(body))) in self._tried_external_issues():
                    return
                # Owner 2026-12-26: no release needed, one open at a time.
                if not getattr(self, "_external_issue_open", False):
                    self._issue_creator(without_backlinks(title), f"{proposal_body(body)}\n\n---\n{EXTERNAL_ISSUE_NOTE}")
                return
            if eu_candidates:
                title, body = without_backlinks(title), without_backlinks(body)
                # Owner 2026-12-18: work on ai-research-graph needs no approval;
                # a step that names a safeguard still waits as a proposal.
                eu_body = f"{body}\n\n---\n{EU_PROPOSAL_NOTE}"
                if any(word in f"{title}\n{body}".lower() for word in SAFEGUARD_WORDS):
                    if self._proposal_creator is not None:
                        self._proposal_creator(title, eu_body)
                    return
                number = self._issue_creator(title, eu_body)
                self._record(InitiativeDecision(
                    DECISION_IDLE_REFILL, detail=f"EU step #{number}: {title}"[:500], tick_id=uuid.uuid4().hex,
                ))
                return
            text = f"{title}\n{body}".lower()
            if any(word in text for word in SAFEGUARD_WORDS):
                if self._proposal_creator is not None:
                    self._proposal_creator(title, body)
                return
            number = self._issue_creator(title, f"{body}\n\n---\n{IDLE_REFILL_MARK} {choice.reason}")
            self._record(InitiativeDecision(
                DECISION_IDLE_REFILL, detail=f"opened #{number}: {title}"[:500], tick_id=uuid.uuid4().hex,
            ))
        except Exception as exc:  # noqa: BLE001 - never fails the tick
            logger.warning("initiative: idle refill failed: %s", exc)

    def _run_eu_step(self, candidate: Candidate, body: str) -> None:
        """An EU step runs in ai-research-graph and is merged there when its
        tests pass (owner 2026-12-18); the issue is then closed. A failed run
        waits for the owner and is not retried on its own."""
        number = int(candidate.ref)
        result = self._eu_repo_runner.run(number, candidate.title, body)
        if result.merged and self._issue_closer is not None:
            self._issue_closer(number, result.text)
        elif self._issue_commenter is not None:
            self._issue_commenter(number, f"{WAITING_MARKER}\n{result.text}")

    def _run_external_issue(self, candidate: Candidate, body: str) -> None:
        """An issue of another project ends as a patch for review. Without a
        usable one the issue is closed, which frees the place for the next."""
        if self._external_issue_runner is None:
            return
        result = self._external_issue_runner.run(int(candidate.ref), candidate.title, body)
        if result.ready:
            if self._issue_commenter is not None:
                self._issue_commenter(int(candidate.ref), (
                    f"{WAITING_MARKER}\n{result.text}\n\nThe label `{SUBMIT_LABEL}` releases the submission."))
        elif self._issue_closer is not None:
            self._issue_closer(int(candidate.ref), result.text)

    def _submit_external_issue(self, number: int) -> None:
        """Sent or not, the issue is closed: a failed one is never sent twice by itself."""
        _sent, text = self._external_issue_runner.submit(number)
        if self._issue_closer is not None:
            self._issue_closer(number, text)

    def _eu_planner_input(self) -> str:
        """Candidates plus the EU steps already open (owner 2026-12-18: #1096
        repeated #1088). "" at ``EU_MAX_OPEN`` open steps, so the plain idle
        refill runs instead of piling up proposals."""
        open_titles = getattr(self, "_open_eu_titles", [])
        if len(open_titles) >= EU_MAX_OPEN:
            return ""
        candidates = self._read_eu_candidates()
        if candidates and self._tried_external_issues():
            candidates = "ALREADY TRIED, never choose again: " + ", ".join(
                self._tried_external_issues()) + "\n\n" + candidates
        if candidates and getattr(self, "_external_issue_open", False):
            candidates = "An external issue is already open: choose kind 2 this time.\n\n" + candidates
        if not candidates or not open_titles:
            return candidates
        return (
            "ALREADY OPEN OR IN REVIEW (do not propose the same again):\n"
            + "\n".join(f"- {title}" for title in open_titles)
            + "\n\n" + candidates
        )

    def _tried_external_issues(self) -> list[str]:
        tried = getattr(self._external_issue_runner, "tried", None)
        return tried() if callable(tried) else []

    def _read_eu_candidates(self) -> str:
        """The ai-research-graph candidates, or "" (best effort)."""
        if self._eu_candidate_reader is None:
            return ""
        try:
            return str(self._eu_candidate_reader() or "").strip()
        except Exception as exc:  # noqa: BLE001 - falls back to the plain refill
            logger.warning("initiative: EU candidates unavailable: %s", exc)
            return ""

    def _after_issue_dispatch(self, candidate: Candidate, outcome: Any) -> None:
        """A question goes onto the issue; picks without work are counted and,
        after ``_MAX_NO_WORK_PICKS``, the issue waits for an answer too.
        Best effort: a failure here never fails the tick."""
        action = getattr(outcome, "action", None)
        if action is None or action in ("new_experiment", "resume_experiment"):
            return  # work started (or an already active experiment)
        number = int(candidate.ref)
        try:
            message = str(getattr(outcome, "message", "") or "").strip()
            inputs = [str(i).strip() for i in getattr(outcome, "required_inputs", None) or [] if str(i).strip()]
            # 2026-12-07: #699 got an empty question ("Nexus needs more
            # information."). Only a real question (a "?" or named inputs) goes
            # onto the issue; anything else counts as a pick without work.
            if action == "clarification" and (inputs or "?" in message):
                question = "\n".join([message] * bool(message) + [f"- {item}" for item in inputs])
                self._wait_on_issue(
                    number, candidate,
                    "Nexus has a question and does not work on this issue until it is "
                    f"answered here:\n\n{question}",
                )
                return
            # 2026-12-07: #856, #891, #914 were answered as done twice but stayed
            # open. A final answer on an issue closes it, with the answer - but
            # only with a real justification: #953 was closed with just "done"
            # 17 seconds after it was picked, its measurement never run.
            done = message or str(getattr(outcome, "reason", "") or "").strip()
            # 2027-01-01: #1413 and #1407 were closed as done although their start
            # condition was not met, and their parents were closed with them.
            if action == "answer" and _NOT_STARTED_RE.match(done):
                self._wait_on_issue(
                    number, candidate,
                    f"{done[:3000]}\n\nThe issue stays open. A comment here releases it.",
                )
                return
            if action == "answer" and self._issue_closer is not None and len(done) >= _MIN_DONE_CHARS:
                self._issue_closer(number, f"Nexus considers this issue done:\n\n{done[:3000]}")
                self._record(InitiativeDecision(
                    DECISION_CLOSED_AS_DONE, candidate=candidate, detail=done[:500],
                    tick_id=uuid.uuid4().hex,
                ))
                return
            reason = str(getattr(outcome, "reason", "") or action)[:300]
            self._record(InitiativeDecision(
                DECISION_NO_WORK, candidate=candidate, detail=f"{action}: {reason}",
                tick_id=uuid.uuid4().hex,
            ))
            since = self._conn.execute(
                "SELECT MAX(created_at) FROM nexus_initiative_log WHERE decision = ? AND source_ref = ?",
                (DECISION_WAITING_ON_ISSUE, candidate.ref),
            ).fetchone()[0] or ""
            picks = self._conn.execute(
                "SELECT COUNT(*) FROM nexus_initiative_log WHERE decision = ? AND source_ref = ? "
                "AND created_at > ?",
                (DECISION_NO_WORK, candidate.ref, since),
            ).fetchone()[0]
            if picks >= _MAX_NO_WORK_PICKS:
                self._wait_on_issue(
                    number, candidate,
                    f"Nexus picked this issue {picks} times without starting work "
                    f"(last result: {action}: {reason}). It does not pick it again "
                    "until someone comments here; close the issue if it is done.",
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("initiative: after-dispatch handling failed for #%s: %s", number, exc)

    def _wait_on_issue(self, number: int, candidate: Candidate, text: str) -> None:
        if self._issue_commenter is None:
            return
        self._issue_commenter(number, f"{WAITING_MARKER}\n{text}")
        self._record(InitiativeDecision(
            DECISION_WAITING_ON_ISSUE, candidate=candidate, detail=text[:500],
            tick_id=uuid.uuid4().hex,
        ))

    def _announce_plan(self, candidate: Candidate) -> None:
        """Say on GitHub why this issue is next, and open a suggested one (#354).

        Best effort: a failed comment must not stop the work itself.
        """
        if not candidate.payload.get("planned"):
            return
        if self._issue_commenter is not None:
            try:
                self._issue_commenter(
                    int(candidate.ref),
                    f"Nexus picked this issue as the next one to work on: {candidate.reason}",
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("initiative: plan comment failed for #%s: %s", candidate.ref, exc)
        proposal = candidate.payload.get("proposal")
        if proposal and self._proposal_creator is not None:
            try:
                self._proposal_creator(proposal["title"], proposal["body"])
            except Exception as exc:  # noqa: BLE001
                logger.warning("initiative: proposal issue failed: %s", exc)

    def _record(self, decision: InitiativeDecision, *, update: bool = False) -> InitiativeDecision:
        considered = json.dumps(
            [{"kind": c.kind, "ref": c.ref, "reason": c.reason} for c in decision.considered]
        )
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO nexus_initiative_log (
                    tick_id, created_at, decision, source_kind, source_ref,
                    reason, considered_json, detail
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tick_id) DO UPDATE SET
                    decision = excluded.decision,
                    detail = excluded.detail
                """,
                (
                    decision.tick_id,
                    _utcnow().isoformat(),
                    decision.decision,
                    decision.candidate.kind if decision.candidate else None,
                    decision.candidate.ref if decision.candidate else None,
                    decision.candidate.reason if decision.candidate else None,
                    considered,
                    decision.detail,
                ),
            )
        # #1130: an idle decision starts the 30-minute planner suppression
        # window; record the current task signature so an unchanged situation
        # does not spend another paid/subscription planner call.
        # #1143: renew only when the planner actually ran this tick. An idle
        # recorded on a planner-suppressed tick - or before planning, like the
        # capability-resume probe - is not a fresh planner verdict; renewing
        # there would keep the window alive on every tick and starve the
        # planner (including the idle refill) indefinitely.
        if decision.decision == "idle" and self._planner_ran_this_tick:
            self._record_idle_suppression()
        return decision

    def history(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT * FROM nexus_initiative_log
            ORDER BY created_at DESC LIMIT ?
            """,
            (max(1, min(limit, 200)),),
        ).fetchall()
        return [dict(row) for row in rows]


def _waiting_and_answer(issue: dict[str, Any]) -> tuple[bool, str]:
    """``(waiting, answer)`` for an issue's comments (owner rule 2026-12-04).

    Waiting: Nexus' newest waiting comment is the newest comment, so nobody has
    answered yet. Answer: once someone commented after it, the question and
    the replies, to append to the issue body for the next run."""
    raw = issue.get("comments")
    comments = [c for c in raw if isinstance(c, dict)] if isinstance(raw, list) else []
    last_marker = None
    for index, comment in enumerate(comments):
        if WAITING_MARKER in str(comment.get("body") or ""):
            last_marker = index
    if last_marker is None:
        return False, ""
    replies = comments[last_marker + 1:]
    if not replies:
        return True, ""
    question = str(comments[last_marker].get("body") or "").replace(WAITING_MARKER, "").strip()
    answers = "\n\n".join(str(c.get("body") or "").strip() for c in replies)
    return False, (
        "\n\nNexus asked on the issue:\n" + question[:2000]
        + "\n\nAnswer on the issue:\n" + answers[:4000]
    )
