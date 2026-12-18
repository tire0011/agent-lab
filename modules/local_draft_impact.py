"""Pure local-draft impact report with a keep/disable/insufficient verdict (#1105).

Part 2 of #1102, building on the ``local_draft_handovers`` rows written by
:func:`modules.local_draft.record_handover` (#1104, part 1). The question: does
handing a free local draft to a paid experiment start actually help?

:func:`measure` takes the issue experiments in ``[since, until)`` that had a
paid start (``implementation_started_at`` set, ``implementation_provider`` not
``local``) and puts each one in the ``draft`` arm when a
``local_draft_handovers`` row exists for it, otherwise in ``no_draft``. Per arm
it computes:

- ``n``: how many experiments landed in the arm;
- ``median_implementation_seconds``: median seconds from the experiment's
  ``implementing`` -> ``verifying`` timestamps in ``activity_log``;
- ``first_try_merge_share``: among the arm's experiments that are the first
  experiment of their issue, the share whose ``experiment_adoptions`` row
  reached ``adopted`` (merged).

Across all finished ``local_drafts`` rows in the window it also computes the
``applied_tests_pass`` share - how often a draft produced a patch whose
generated tests passed.

The verdict applies the rule from #815:

- ``keep`` when the draft arm's first-try merge share is at least
  ``KEEP_MERGE_SHARE_POINTS`` percentage points higher than the no-draft arm's,
  or its median paid seconds are at least ``KEEP_SECONDS_PCT_LOWER`` % lower;
- ``insufficient`` when either arm has fewer than ``MIN_ARM_SIZE`` experiments;
- ``disable`` otherwise.

Everything is read-only and pure: no network, no writes, safe on a temp
SQLite fixture.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

# Verdict thresholds (the rule from #815).
KEEP_MERGE_SHARE_POINTS = 15.0  # percentage points higher first-try merge share
KEEP_SECONDS_PCT_LOWER = 25.0  # percent lower median paid seconds
MIN_ARM_SIZE = 5  # fewer experiments in either arm -> "insufficient"

# Providers that cost money; only their starts count as paid (#755/#947).
PAID_PROVIDERS = ("codex", "claude")
# An experiment counts as merged when its adoption row reached this status
# (modules/local_shadow_replay.MERGED_ADOPTION_STATUS).
MERGED_ADOPTION_STATUS = "adopted"

# source_type values whose source_id is a GitHub issue number.
ISSUE_SOURCE_TYPES = ("issue", "github_issue")

_GOAL_ISSUE_RE = re.compile(r"GitHub Issue #(\d+)")

VERDICT_KEEP = "keep"
VERDICT_DISABLE = "disable"
VERDICT_INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class ArmStats:
    """Statistics for one arm (``draft`` or ``no_draft``)."""

    n: int = 0
    median_implementation_seconds: float | None = None
    first_try_merge_share: float | None = None
    first_try_count: int = 0
    first_try_merged: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "median_implementation_seconds": self.median_implementation_seconds,
            "first_try_merge_share": self.first_try_merge_share,
            "first_try_count": self.first_try_count,
            "first_try_merged": self.first_try_merged,
        }


@dataclass(frozen=True)
class Report:
    """The full local-draft impact report for one time window."""

    since: str
    until: str
    draft: ArmStats
    no_draft: ArmStats
    applied_tests_pass_share: float | None
    finished_drafts: int
    applied_tests_pass: int
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "since": self.since,
            "until": self.until,
            "draft": self.draft.to_dict(),
            "no_draft": self.no_draft.to_dict(),
            "applied_tests_pass_share": self.applied_tests_pass_share,
            "finished_drafts": self.finished_drafts,
            "applied_tests_pass": self.applied_tests_pass,
            "verdict": self.verdict,
        }


def _iso(value: Any) -> str:
    """Normalize *value* (datetime or str) to an ISO timestamp string."""
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _issue_number(conn: sqlite3.Connection, row: sqlite3.Row) -> int | None:
    """The GitHub issue number of an experiment row, or ``None``.

    Same resolution order as :func:`modules.local_shadow_replay._issue_number`:
    linked tables first, then ``source_type``/``source_id``, then a
    ``GitHub Issue #N`` mark in the goal text.
    """
    for table in ("github_experiment_links", "github_work_links"):
        if not _table_exists(conn, table):
            continue
        try:
            found = conn.execute(
                f"SELECT issue_number FROM {table} WHERE experiment_id=?", (row["id"],)
            ).fetchone()
        except sqlite3.Error:
            continue
        if found and found[0]:
            return int(found[0])
    if str(row["source_type"] or "") in ISSUE_SOURCE_TYPES and str(row["source_id"] or "").isdigit():
        return int(str(row["source_id"]))
    match = _GOAL_ISSUE_RE.search(str(row["goal"] or ""))
    return int(match.group(1)) if match else None


def _load_paid_issue_experiments(
    conn: sqlite3.Connection, since: str, until: str
) -> list[sqlite3.Row]:
    """Issue experiments in ``[since, until)`` that had a paid start."""
    marks = ", ".join("?" for _ in PAID_PROVIDERS)
    rows = conn.execute(
        f"""
        SELECT id, goal, source_type, source_id, created_at,
               implementation_started_at, implementation_provider, status
        FROM experiments
        WHERE implementation_started_at IS NOT NULL
          AND implementation_started_at != ''
          AND implementation_started_at >= ?
          AND implementation_started_at < ?
          AND implementation_provider IN ({marks})
        ORDER BY implementation_started_at, id
        """,
        (since, until, *PAID_PROVIDERS),
    ).fetchall()
    return [row for row in rows if _issue_number(conn, row) is not None]


def _handover_experiment_ids(conn: sqlite3.Connection) -> set[str]:
    """Ids of experiments that have at least one ``local_draft_handovers`` row."""
    if not _table_exists(conn, "local_draft_handovers"):
        return set()
    try:
        return {
            str(row[0])
            for row in conn.execute(
                "SELECT DISTINCT experiment_id FROM local_draft_handovers"
            ).fetchall()
        }
    except sqlite3.Error:
        return set()


def _merged_experiment_ids(conn: sqlite3.Connection) -> set[str]:
    """Ids of experiments whose adoption row is ``adopted`` (merged)."""
    if not _table_exists(conn, "experiment_adoptions"):
        return set()
    try:
        return {
            str(row[0])
            for row in conn.execute(
                "SELECT experiment_id FROM experiment_adoptions WHERE status = ?",
                (MERGED_ADOPTION_STATUS,),
            ).fetchall()
        }
    except sqlite3.Error:
        return set()


def _implementation_seconds(
    conn: sqlite3.Connection, experiment_id: str
) -> float | None:
    """Seconds from the experiment's ``implementing`` -> ``verifying`` transition.

    Reads ``activity_log``: the first entry that moved the experiment to
    ``implementing`` and the first entry that moved it to ``verifying`` after
    that. Returns ``None`` when either timestamp is missing or unparseable.
    """
    if not _table_exists(conn, "activity_log"):
        return None
    try:
        rows = conn.execute(
            """
            SELECT timestamp, to_status FROM activity_log
            WHERE entity_type = 'experiment' AND entity_id = ?
              AND to_status IN ('implementing', 'verifying')
            ORDER BY timestamp, id
            """,
            (experiment_id,),
        ).fetchall()
    except sqlite3.Error:
        return None
    implementing_at: datetime | None = None
    for timestamp, to_status in rows:
        try:
            moment = datetime.fromisoformat(str(timestamp))
        except ValueError:
            continue
        if to_status == "implementing" and implementing_at is None:
            implementing_at = moment
        elif to_status == "verifying" and implementing_at is not None:
            delta = (moment - implementing_at).total_seconds()
            return delta if delta >= 0 else None
    return None


def _median(values: Iterable[float]) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _arm_stats(
    experiments: list[dict[str, Any]],
    merged_ids: set[str],
) -> ArmStats:
    """Compute :class:`ArmStats` for one arm from its experiment dicts.

    Each dict carries ``id``, ``issue``, ``created_at`` and
    ``implementation_seconds`` (``None`` when unknown).
    """
    n = len(experiments)
    seconds = [
        e["implementation_seconds"]
        for e in experiments
        if e["implementation_seconds"] is not None
    ]
    median_seconds = _median(seconds)

    # First-try merge share: group by issue, the earliest experiment (by
    # created_at, then id) is the issue's first try.
    by_issue: dict[int, list[dict[str, Any]]] = {}
    for experiment in experiments:
        by_issue.setdefault(experiment["issue"], []).append(experiment)
    first_try_count = 0
    first_try_merged = 0
    for issue_experiments in by_issue.values():
        ordered = sorted(
            issue_experiments, key=lambda e: (str(e["created_at"] or ""), str(e["id"]))
        )
        first = ordered[0]
        first_try_count += 1
        if str(first["id"]) in merged_ids:
            first_try_merged += 1
    share = (first_try_merged / first_try_count) if first_try_count else None
    return ArmStats(
        n=n,
        median_implementation_seconds=median_seconds,
        first_try_merge_share=share,
        first_try_count=first_try_count,
        first_try_merged=first_try_merged,
    )


def _draft_outcome_share(
    conn: sqlite3.Connection, since: str, until: str
) -> tuple[float | None, int, int]:
    """``(applied_tests_pass share, finished count, pass count)`` of drafts.

    Finished means any outcome other than ``running``. Returns
    ``(None, 0, 0)`` when the table is missing or no draft finished in the
    window.
    """
    if not _table_exists(conn, "local_drafts"):
        return None, 0, 0
    try:
        rows = conn.execute(
            """
            SELECT outcome, COUNT(*) AS n FROM local_drafts
            WHERE created_at >= ? AND created_at < ? AND outcome != 'running'
            GROUP BY outcome
            """,
            (since, until),
        ).fetchall()
    except sqlite3.Error:
        return None, 0, 0
    finished = sum(int(row[1]) for row in rows)
    passed = sum(int(row[1]) for row in rows if str(row[0]) == "applied_tests_pass")
    share = (passed / finished) if finished else None
    return share, finished, passed


def _verdict(draft: ArmStats, no_draft: ArmStats) -> str:
    """The keep/disable/insufficient verdict from the #815 rule."""
    if draft.n < MIN_ARM_SIZE or no_draft.n < MIN_ARM_SIZE:
        return VERDICT_INSUFFICIENT
    # Merge-share rule: draft arm at least KEEP_MERGE_SHARE_POINTS higher.
    if (
        draft.first_try_merge_share is not None
        and no_draft.first_try_merge_share is not None
        and (draft.first_try_merge_share - no_draft.first_try_merge_share) * 100.0
        >= KEEP_MERGE_SHARE_POINTS
    ):
        return VERDICT_KEEP
    # Seconds rule: draft arm median at least KEEP_SECONDS_PCT_LOWER % lower.
    if (
        draft.median_implementation_seconds is not None
        and no_draft.median_implementation_seconds is not None
        and no_draft.median_implementation_seconds > 0
        and draft.median_implementation_seconds
        <= no_draft.median_implementation_seconds * (1.0 - KEEP_SECONDS_PCT_LOWER / 100.0)
    ):
        return VERDICT_KEEP
    return VERDICT_DISABLE


def measure(conn: sqlite3.Connection, since: Any, until: Any) -> Report:
    """Measure the local-draft impact over ``[since, until)``.

    *conn* is an open SQLite connection to the run store (read-only is fine).
    *since* and *until* are ISO timestamp strings or :class:`datetime` objects;
    the window is half-open (``since <= t < until``) on
    ``implementation_started_at`` for experiments and on ``created_at`` for
    drafts.

    Returns a :class:`Report` with per-arm statistics, the draft outcome share
    and the keep/disable/insufficient verdict. Pure and read-only.
    """
    since_iso = _iso(since)
    until_iso = _iso(until)
    conn.row_factory = sqlite3.Row

    rows = _load_paid_issue_experiments(conn, since_iso, until_iso)
    handover_ids = _handover_experiment_ids(conn)
    merged_ids = _merged_experiment_ids(conn)

    draft_experiments: list[dict[str, Any]] = []
    no_draft_experiments: list[dict[str, Any]] = []
    for row in rows:
        experiment = {
            "id": str(row["id"]),
            "issue": _issue_number(conn, row),
            "created_at": str(row["created_at"] or ""),
            "implementation_seconds": _implementation_seconds(conn, str(row["id"])),
        }
        if str(row["id"]) in handover_ids:
            draft_experiments.append(experiment)
        else:
            no_draft_experiments.append(experiment)

    draft = _arm_stats(draft_experiments, merged_ids)
    no_draft = _arm_stats(no_draft_experiments, merged_ids)
    pass_share, finished, passed = _draft_outcome_share(conn, since_iso, until_iso)

    return Report(
        since=since_iso,
        until=until_iso,
        draft=draft,
        no_draft=no_draft,
        applied_tests_pass_share=pass_share,
        finished_drafts=finished,
        applied_tests_pass=passed,
        verdict=_verdict(draft, no_draft),
    )


def render_markdown(report: Report) -> str:
    """Render a :class:`Report` as a Markdown document."""
    def _fmt_share(value: float | None) -> str:
        return f"{value * 100:.1f}%" if value is not None else "n/a"

    def _fmt_seconds(value: float | None) -> str:
        return f"{value:.0f}s" if value is not None else "n/a"

    lines = [
        "# Local draft impact report",
        "",
        f"- Window: `{report.since}` .. `{report.until}`",
        f"- Verdict: **{report.verdict}**",
        "",
        "## Arms",
        "",
        "| arm | n | median implementation seconds | first-try merge share | first tries (merged) |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| draft | {report.draft.n} | {_fmt_seconds(report.draft.median_implementation_seconds)} "
        f"| {_fmt_share(report.draft.first_try_merge_share)} "
        f"| {report.draft.first_try_count} ({report.draft.first_try_merged}) |",
        f"| no_draft | {report.no_draft.n} | {_fmt_seconds(report.no_draft.median_implementation_seconds)} "
        f"| {_fmt_share(report.no_draft.first_try_merge_share)} "
        f"| {report.no_draft.first_try_count} ({report.no_draft.first_try_merged}) |",
        "",
        "## Draft outcomes",
        "",
        f"- Finished drafts in window: {report.finished_drafts}",
        f"- Applied tests pass: {report.applied_tests_pass} "
        f"({_fmt_share(report.applied_tests_pass_share)})",
        "",
        "## Rule (#815)",
        "",
        f"- `keep` when the first-try merge share is >= {KEEP_MERGE_SHARE_POINTS:.0f} points higher "
        f"or the median paid seconds >= {KEEP_SECONDS_PCT_LOWER:.0f}% lower.",
        f"- `insufficient` when either arm has fewer than {MIN_ARM_SIZE} experiments.",
        "- `disable` otherwise.",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "KEEP_MERGE_SHARE_POINTS",
    "KEEP_SECONDS_PCT_LOWER",
    "MIN_ARM_SIZE",
    "MERGED_ADOPTION_STATUS",
    "PAID_PROVIDERS",
    "VERDICT_DISABLE",
    "VERDICT_INSUFFICIENT",
    "VERDICT_KEEP",
    "ArmStats",
    "Report",
    "measure",
    "render_markdown",
]
