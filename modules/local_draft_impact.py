"""Local-draft impact measurement on stored Nexus data (#1105, part 2 of #1102).

Part 1 (#1104) records in ``local_draft_handovers`` which paid experiment got a
local draft handed over. This module measures, read-only, whether the drafted
paid experiments do better than the ones without a draft, applying the success
rule of #815: **keep** local drafts when the draft arm's first-try merge share
is at least 15 percentage points higher or its median paid implementation
seconds at least 25 % lower; **disable** ``NEXUS_LOCAL_DRAFTS`` otherwise;
**insufficient** when either arm has fewer than :data:`MIN_ARM_SIZE`
experiments.

:func:`measure` is pure: it takes an open connection (the CLI
``scripts/local_draft_report.py`` opens the ``NEXUS_PROD_DB_SNAPSHOT`` copy
read-only, ``mode=ro``; the live database is never opened) and a half-open
window ``[since, until)``, and returns a :class:`Report`. Nothing is written.
Tables that do not exist yet (a snapshot from before #815/#1104) read as
empty, so the tooling runs against any snapshot.

Cohort definitions (also documented in docs/measurements/1102_followup.md):

- *Issue experiment*: an ``experiments`` row whose GitHub issue number
  resolves - ``source_type == 'issue'`` with a numeric ``source_id``, or a
  ``GitHub Issue #N`` mark in the goal - exactly the rule
  :func:`modules.local_draft.issue_number` uses for handover recording.
- *Paid start*: ``implementation_provider`` is one of :data:`PAID_PROVIDERS`
  (mirrors ``modules/coding_provider.KNOWN_PROVIDERS``; ``local`` is free and
  ``NULL`` is not a paid start).
- *Window*: the paid-start timestamp - ``implementation_started_at``, else the
  experiment's first ``activity_log`` transition into ``implementing``, else
  ``created_at`` - falls in ``[since, until)``.
- *Arms*: a cohort experiment is in the ``draft`` arm when
  ``local_draft_handovers`` has a row for its id, else in ``no_draft``.
- *Implementation seconds*: from the ``activity_log`` pair transition into
  ``implementing`` / transition ``implementing`` -> ``verifying`` (the #1105
  definition). When that pair is incomplete, the ``implementation_started_at``
  / ``implementation_ended_at`` columns are the fallback - they cover runs
  that ended inside ``implementing`` (failed, timed out), which the activity
  pair cannot see. Without either, the experiment counts in ``n`` but not in
  the seconds sample.
- *First try*: the earliest-created experiment row of the issue anywhere in
  the database (any provider, including never-started rows such as policy
  rejections - #1105 says "the first experiment of the issue"), ordered by
  ``created_at`` with an id tie-break; an unparseable ``created_at`` sorts
  last. Only cohort experiments that are their issue's first try count toward
  an arm's first-try merge share: the share of those whose
  ``experiment_adoptions`` row ended ``adopted``/``merged``
  (:data:`MERGED_STATUSES`, mirroring ``modules/tick_replay.py``). A first try
  still open (non-terminal status) counts as not merged and is reported in
  ``open``. All comparisons use full-precision values; rounding is display-only
  so a threshold decision can never flip on rounded numbers.
- *Drafts' applied_tests_pass rate*: over all finished ``local_drafts`` rows
  (every outcome but ``running``); the in-window variant restricts to rows
  created inside the window.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from statistics import median
from typing import Any

from modules.local_draft import issue_number

ARM_DRAFT = "draft"
ARM_NO_DRAFT = "no_draft"
ARMS = (ARM_DRAFT, ARM_NO_DRAFT)

# Mirrors modules/coding_provider.KNOWN_PROVIDERS - the paid coding providers;
# "local" runs the free local model and NULL predates the column. A test pins
# the mirror against the source so the two cannot drift apart.
PAID_PROVIDERS = frozenset({"codex", "claude", "mistral"})
# Mirrors modules/tick_replay.MERGED_STATUSES: an adoption row in one of these
# statuses means the experiment's work ended up merged.
MERGED_STATUSES = frozenset({"merged", "adopted"})
# Mirrors modules/experiment_service.models._TERMINAL_STATUSES.
TERMINAL_STATUSES = frozenset(
    {"rejected", "succeeded", "failed", "timed_out", "needs_review",
     "cancelled", "interrupted", "retired"}
)
# The local_drafts outcome that is not finished yet; every other outcome is
# terminal and counts toward the applied_tests_pass rate.
DRAFT_RUNNING = "running"
DRAFT_APPLIED_TESTS_PASS = "applied_tests_pass"

VERDICT_KEEP = "keep"
VERDICT_DISABLE = "disable"
VERDICT_INSUFFICIENT = "insufficient"

# The #815 success rule: keep at +15 points first-try merge share or -25 %
# median paid seconds; fewer than MIN_ARM_SIZE experiments in either arm is
# insufficient evidence either way.
MIN_ARM_SIZE = 5
MERGE_SHARE_KEEP_POINTS = 15.0
SECONDS_KEEP_REDUCTION = 0.25
# Float slack so an exactly-at-threshold result is not lost to rounding.
_EPS = 1e-9

# Activity-log statuses that delimit the implementing phase.
_STATUS_IMPLEMENTING = "implementing"
_STATUS_VERIFYING = "verifying"

_MIN_DT = datetime.min.replace(tzinfo=timezone.utc)


def _parse_time(value: Any) -> datetime | None:
    """Parse an ISO 8601 timestamp; naive values are read as UTC."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def _fetch(conn: sqlite3.Connection, query: str, params: tuple = ()) -> list[sqlite3.Row]:
    """Run *query* and return rows by name, whatever the connection's factory."""
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    cursor.execute(query, params)
    return cursor.fetchall()


@dataclass
class ArmReport:
    """One arm of the cohort comparison."""

    n: int = 0
    open: int = 0
    seconds_sample: int = 0
    median_implementation_seconds: float | None = None
    first_try_n: int = 0
    first_try_merged: int = 0
    first_try_merge_share: float | None = None


@dataclass
class DraftsReport:
    """The local drafts' own applied_tests_pass rate (a free capability measure)."""

    total: int = 0
    running: int = 0
    finished: int = 0
    applied_tests_pass: int = 0
    applied_tests_pass_rate: float | None = None
    outcomes: dict[str, int] = field(default_factory=dict)
    in_window_finished: int = 0
    in_window_applied_tests_pass: int = 0
    in_window_applied_tests_pass_rate: float | None = None


@dataclass
class CohortReport:
    """How the cohort was assembled, so the counts can be audited.

    ``experiments_total``/``with_issue``/``paid_issue_experiments`` count the
    whole database (the first-try rule needs the full history);
    ``in_window`` is the measured cohort.
    """

    experiments_total: int = 0
    with_issue: int = 0
    paid_issue_experiments: int = 0
    in_window: int = 0
    missing_paid_start: int = 0
    in_window_missing_seconds: int = 0


@dataclass
class IntegrityReport:
    """Cohort integrity: handover rows that point nowhere or at another issue."""

    handovers_total: int = 0
    handovers_unknown_experiment: int = 0
    handovers_issue_mismatch: int = 0
    drafts_total: int = 0


@dataclass
class Report:
    """The full measurement result of :func:`measure`."""

    since: str
    until: str
    generated_at: str
    cohort: CohortReport
    arms: dict[str, ArmReport]
    drafts: DraftsReport
    integrity: IntegrityReport
    verdict: str
    verdict_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verdict_for(draft: ArmReport, no_draft: ArmReport) -> tuple[str, list[str]]:
    """Apply the #815 keep/disable/insufficient rule to two arms.

    Returns ``(verdict, reasons)``; the reasons are human-readable lines that
    end up in the report so a posted verdict always carries its evidence.
    """
    reasons: list[str] = []
    if draft.n < MIN_ARM_SIZE or no_draft.n < MIN_ARM_SIZE:
        reasons.append(
            f"insufficient: draft arm n={draft.n}, no_draft arm n={no_draft.n}; "
            f"both arms need at least {MIN_ARM_SIZE} experiments"
        )
        return VERDICT_INSUFFICIENT, reasons
    if (
        draft.first_try_merge_share is not None
        and no_draft.first_try_merge_share is not None
    ):
        delta = draft.first_try_merge_share - no_draft.first_try_merge_share
        reasons.append(
            f"first-try merge share: draft {draft.first_try_merge_share:.4f} vs "
            f"no_draft {no_draft.first_try_merge_share:.4f} "
            f"(delta {delta * 100:+.3f} points; keep at >= +{MERGE_SHARE_KEEP_POINTS:g})"
        )
        if delta >= MERGE_SHARE_KEEP_POINTS / 100.0 - _EPS:
            reasons.append("keep: first-try merge share is at least 15 points higher")
            return VERDICT_KEEP, reasons
    else:
        reasons.append("first-try merge share undefined in at least one arm (no first tries)")
    if (
        draft.median_implementation_seconds is not None
        and no_draft.median_implementation_seconds is not None
        and no_draft.median_implementation_seconds > 0
    ):
        reduction = 1.0 - draft.median_implementation_seconds / no_draft.median_implementation_seconds
        reasons.append(
            f"median implementation seconds: draft {draft.median_implementation_seconds:g}s vs "
            f"no_draft {no_draft.median_implementation_seconds:g}s "
            f"({reduction * 100:+.2f}%; keep at <= -{SECONDS_KEEP_REDUCTION * 100:g}%)"
        )
        if reduction >= SECONDS_KEEP_REDUCTION - _EPS:
            reasons.append("keep: median paid seconds are at least 25% lower")
            return VERDICT_KEEP, reasons
    else:
        reasons.append("median implementation seconds undefined in at least one arm")
    reasons.append("disable: neither keep criterion met")
    return VERDICT_DISABLE, reasons


def _implementation_seconds(
    experiment_id: str,
    started_column: Any,
    ended_column: Any,
    implementing_at: dict[str, list[datetime]],
    verifying_at: dict[str, list[datetime]],
) -> float | None:
    """Implementation seconds for one experiment (see the module docstring).

    The ``activity_log`` implementing -> verifying pair first; the
    ``implementation_started_at`` / ``implementation_ended_at`` columns as the
    fallback; ``None`` when neither exists.
    """
    starts = sorted(implementing_at.get(experiment_id, ()))
    ends = sorted(verifying_at.get(experiment_id, ()))
    if starts:
        later = [t for t in ends if t >= starts[0]]
        if later:
            return (later[0] - starts[0]).total_seconds()
    start = _parse_time(started_column)
    end = _parse_time(ended_column)
    if start is not None and end is not None and end >= start:
        return (end - start).total_seconds()
    return None


def _start_time(row: sqlite3.Row, implementing_at: dict[str, list[datetime]]) -> datetime | None:
    """When an experiment started: ``implementation_started_at``, else the first
    ``activity_log`` transition into ``implementing``, else ``created_at``."""
    start = _parse_time(row["implementation_started_at"])
    if start is None:
        starts = implementing_at.get(row["id"])
        if starts:
            start = min(starts)
    if start is None:
        start = _parse_time(row["created_at"])
    return start


def _arm_report(experiments: list[dict[str, Any]], first_try_ids: set[str]) -> ArmReport:
    """Aggregate one arm. Full precision throughout: the verdict compares these
    values, so nothing is rounded here - rounding is display-only
    (:func:`render_markdown`), and rounding before the comparison can flip a
    keep/disable decision at the threshold."""
    seconds = [e["seconds"] for e in experiments if e["seconds"] is not None]
    first_tries = [e for e in experiments if e["id"] in first_try_ids]
    merged = [e for e in first_tries if e["merged"]]
    return ArmReport(
        n=len(experiments),
        open=sum(1 for e in experiments if e["status"] not in TERMINAL_STATUSES),
        seconds_sample=len(seconds),
        median_implementation_seconds=float(median(seconds)) if seconds else None,
        first_try_n=len(first_tries),
        first_try_merged=len(merged),
        first_try_merge_share=len(merged) / len(first_tries) if first_tries else None,
    )


def measure(conn: sqlite3.Connection, since: Any, until: Any) -> Report:
    """Measure the draft vs no-draft paid-experiment cohorts in ``[since, until)``.

    Pure and read-only: only SELECTs run, and tables that do not exist read as
    empty. ``since``/``until`` are ISO 8601 strings or datetimes; naive values
    are read as UTC. Raises ``ValueError`` for an unparseable or empty window.
    """
    since_dt = _parse_time(since)
    until_dt = _parse_time(until)
    if since_dt is None or until_dt is None:
        raise ValueError("since and until must be ISO 8601 timestamps")
    if until_dt <= since_dt:
        raise ValueError("until must be after since")

    if not _has_table(conn, "experiments"):
        raise ValueError("snapshot has no experiments table")

    # ---- load the raw tables (missing tables read as empty) ------------------
    exp_rows = _fetch(
        conn,
        "SELECT id, goal, status, created_at, source_type, source_id, "
        "implementation_provider, implementation_started_at, implementation_ended_at "
        "FROM experiments",
    )
    implementing_at: dict[str, list[datetime]] = {}
    verifying_at: dict[str, list[datetime]] = {}
    if _has_table(conn, "activity_log"):
        for row in _fetch(
            conn,
            "SELECT entity_id, timestamp, from_status, to_status FROM activity_log "
            "WHERE entity_type = 'experiment' AND (to_status = ? OR (from_status = ? "
            "AND to_status = ?))",
            (_STATUS_IMPLEMENTING, _STATUS_IMPLEMENTING, _STATUS_VERIFYING),
        ):
            ts = _parse_time(row["timestamp"])
            if ts is None:
                continue
            if row["to_status"] == _STATUS_IMPLEMENTING:
                implementing_at.setdefault(row["entity_id"], []).append(ts)
            else:
                verifying_at.setdefault(row["entity_id"], []).append(ts)
    adoption_status: dict[str, str] = {}
    if _has_table(conn, "experiment_adoptions"):
        for row in _fetch(conn, "SELECT experiment_id, status FROM experiment_adoptions"):
            adoption_status[str(row["experiment_id"])] = str(row["status"] or "")
    handover_rows: list[sqlite3.Row] = []
    if _has_table(conn, "local_draft_handovers"):
        handover_rows = _fetch(conn, "SELECT experiment_id, issue FROM local_draft_handovers")
    draft_rows: list[sqlite3.Row] = []
    if _has_table(conn, "local_drafts"):
        draft_rows = _fetch(conn, "SELECT outcome, created_at FROM local_drafts")

    # ---- assemble the issue experiments ---------------------------------------
    # Every experiment with a resolvable issue takes part in the first-try
    # ordering (the #1105 wording is "the first experiment of the issue", any
    # provider); only the paid ones can enter the measured cohort.
    issue_experiments: list[dict[str, Any]] = []
    paid_experiments: list[dict[str, Any]] = []
    for row in exp_rows:
        issue = issue_number(row["source_type"], row["source_id"], row["goal"])
        if issue is None:
            continue
        entry: dict[str, Any] = {
            "id": str(row["id"]),
            "issue": issue,
            "status": str(row["status"] or ""),
            "created_dt": _parse_time(row["created_at"]),
            "start": _start_time(row, implementing_at),
        }
        issue_experiments.append(entry)
        provider = str(row["implementation_provider"] or "").strip().lower()
        if provider not in PAID_PROVIDERS:
            continue
        paid = dict(entry)
        paid["seconds"] = _implementation_seconds(
            str(row["id"]), row["implementation_started_at"],
            row["implementation_ended_at"], implementing_at, verifying_at,
        )
        paid["merged"] = adoption_status.get(str(row["id"]), "") in MERGED_STATUSES
        paid_experiments.append(paid)
    with_issue = len(issue_experiments)

    # First try = the earliest-created experiment row of the issue in the whole
    # database (any provider, including never-started rows such as policy
    # rejections - #1105 says "the first experiment of the issue"), so a
    # pre-window or non-paid attempt makes an in-window paid run a retry. Rows
    # with an unparseable created_at sort last: unknown must not claim the
    # first try.
    by_issue: dict[int, list[dict[str, Any]]] = {}
    for experiment in issue_experiments:
        by_issue.setdefault(experiment["issue"], []).append(experiment)
    first_try_ids: set[str] = set()
    for issue_runs in by_issue.values():
        issue_runs.sort(
            key=lambda e: (
                e["created_dt"] is None,
                e["created_dt"] or _MIN_DT,
                e["id"],
            )
        )
        first_try_ids.add(issue_runs[0]["id"])

    # ---- window filter and arms ----------------------------------------------
    cohort: list[dict[str, Any]] = []
    missing_paid_start = 0
    for experiment in paid_experiments:
        start = experiment["start"]
        if start is None:
            missing_paid_start += 1
            continue
        if since_dt <= start < until_dt:
            cohort.append(experiment)
    handover_ids = {str(row["experiment_id"]) for row in handover_rows}

    def _in_arm(experiment: dict[str, Any], arm: str) -> bool:
        has_handover = experiment["id"] in handover_ids
        return has_handover if arm == ARM_DRAFT else not has_handover

    arms = {
        arm: _arm_report([e for e in cohort if _in_arm(e, arm)], first_try_ids)
        for arm in ARMS
    }

    # ---- the drafts' own applied_tests_pass rate ------------------------------
    outcomes: dict[str, int] = {}
    in_window_finished = 0
    in_window_passed = 0
    for row in draft_rows:
        outcome = str(row["outcome"] or "")
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        if outcome == DRAFT_RUNNING:
            continue
        created = _parse_time(row["created_at"])
        if created is not None and since_dt <= created < until_dt:
            in_window_finished += 1
            if outcome == DRAFT_APPLIED_TESTS_PASS:
                in_window_passed += 1
    finished = sum(count for outcome, count in outcomes.items() if outcome != DRAFT_RUNNING)
    passed = outcomes.get(DRAFT_APPLIED_TESTS_PASS, 0)
    drafts = DraftsReport(
        total=len(draft_rows),
        running=outcomes.get(DRAFT_RUNNING, 0),
        finished=finished,
        applied_tests_pass=passed,
        applied_tests_pass_rate=passed / finished if finished else None,
        outcomes=dict(sorted(outcomes.items())),
        in_window_finished=in_window_finished,
        in_window_applied_tests_pass=in_window_passed,
        in_window_applied_tests_pass_rate=(
            in_window_passed / in_window_finished if in_window_finished else None
        ),
    )

    # ---- cohort integrity ------------------------------------------------------
    known_ids = {str(row["id"]) for row in exp_rows}
    # issue_experiments covers every experiment with a resolvable issue (paid
    # or not), so a handover mismatch is caught even when the experiment itself
    # fell out of the paid cohort.
    issue_by_id = {e["id"]: e["issue"] for e in issue_experiments}

    def _issue_mismatch(row: sqlite3.Row) -> bool:
        experiment_id = str(row["experiment_id"])
        if experiment_id not in issue_by_id:
            return False
        try:
            handover_issue = int(row["issue"])
        except (TypeError, ValueError):
            return True  # an unparseable handover issue is a mismatch
        return handover_issue != issue_by_id[experiment_id]

    integrity = IntegrityReport(
        handovers_total=len(handover_rows),
        handovers_unknown_experiment=sum(
            1 for row in handover_rows if str(row["experiment_id"]) not in known_ids
        ),
        handovers_issue_mismatch=sum(1 for row in handover_rows if _issue_mismatch(row)),
        drafts_total=len(draft_rows),
    )

    cohort_report = CohortReport(
        experiments_total=len(exp_rows),
        with_issue=with_issue,
        paid_issue_experiments=len(paid_experiments),
        in_window=len(cohort),
        missing_paid_start=missing_paid_start,
        in_window_missing_seconds=sum(1 for e in cohort if e["seconds"] is None),
    )
    verdict, reasons = verdict_for(arms[ARM_DRAFT], arms[ARM_NO_DRAFT])
    return Report(
        since=since_dt.isoformat(),
        until=until_dt.isoformat(),
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        cohort=cohort_report,
        arms=arms,
        drafts=drafts,
        integrity=integrity,
        verdict=verdict,
        verdict_reasons=reasons,
    )


def _fmt(value: Any, *, pct: bool = False) -> str:
    if value is None:
        return "n/a"
    if pct:
        return f"{float(value) * 100:.1f}%"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _fmt_seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:g}s"


def render_markdown(report: Report) -> str:
    """The Markdown report :func:`scripts/local_draft_report.py` prints."""
    lines = [
        "# Local-draft impact report (#1102, part 2 / #1105)",
        "",
        f"Window: `{report.since}` .. `{report.until}` (half-open, on paid-start timestamps)  ",
        f"Generated: `{report.generated_at}`",
        "",
        "## Cohort",
        "",
        f"- experiments total: {report.cohort.experiments_total}",
        f"- with a resolvable GitHub issue: {report.cohort.with_issue}",
        f"- paid issue experiments (whole database): {report.cohort.paid_issue_experiments}",
        f"- in window: {report.cohort.in_window} "
        f"(missing paid-start timestamp: {report.cohort.missing_paid_start}, "
        f"missing implementation seconds: {report.cohort.in_window_missing_seconds})",
        "",
        "## Arms (draft = the paid experiment got a local draft handed over)",
        "",
        "| arm | n | open | median implementation seconds | seconds sample | "
        "first tries | first-try merged | first-try merge share |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS:
        a = report.arms[arm]
        lines.append(
            f"| {arm} | {a.n} | {a.open} | "
            f"{_fmt_seconds(a.median_implementation_seconds)} | {a.seconds_sample} | "
            f"{a.first_try_n} | {a.first_try_merged} | "
            f"{_fmt(a.first_try_merge_share, pct=True)} |"
        )
    d = report.drafts
    lines += [
        "",
        "## Local drafts (source of truth: the local_drafts table)",
        "",
        f"- rows total: {d.total} (running: {d.running}, finished: {d.finished})",
        f"- applied_tests_pass: {d.applied_tests_pass} "
        f"(rate {_fmt(d.applied_tests_pass_rate, pct=True)} of finished)",
        f"- created in window: finished {d.in_window_finished}, applied_tests_pass "
        f"{d.in_window_applied_tests_pass} "
        f"(rate {_fmt(d.in_window_applied_tests_pass_rate, pct=True)})",
        f"- outcomes: {', '.join(f'{k}={v}' for k, v in d.outcomes.items()) or 'none'}",
        "",
        "## Cohort integrity",
        "",
        f"- local_draft_handovers rows: {report.integrity.handovers_total} "
        f"(unknown experiment: {report.integrity.handovers_unknown_experiment}, "
        f"issue mismatch: {report.integrity.handovers_issue_mismatch})",
        f"- local_drafts rows: {report.integrity.drafts_total}",
        "",
        f"## Verdict: {report.verdict}",
        "",
    ]
    lines += [f"- {reason}" for reason in report.verdict_reasons]
    lines.append("")
    return "\n".join(lines)
