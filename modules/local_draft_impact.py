"""Pure local-draft impact measurement with a keep/disable/insufficient verdict.

Part A of #1105 (#1109), building on the ``local_draft_handovers`` rows written
by :func:`modules.local_draft.record_handover` (#1104). The question: does
handing a free local draft to a paid experiment start actually help?

:func:`measure` takes every paid (codex/claude) issue experiment *started* in
the half-open window ``[since, until)`` (``implementation_started_at``) and
puts it in the ``draft`` arm when a ``local_draft_handovers`` row exists for
it, otherwise in ``no_draft``. Per arm it reports:

- ``n``: how many experiments landed in the arm;
- ``retries``: how many of them are NOT their issue's first experiment ever,
  so a retry skew between the arms stays visible;
- ``median_implementing_to_verifying_seconds``: median seconds from the
  experiment's ``implementing`` -> ``verifying`` transitions in
  ``activity_log``;
- ``first_try_merge_share``: among the arm's experiments that are their
  issue's earliest experiment across the WHOLE ``experiments`` table
  (ignoring the window, the arm and the provider), the share whose
  ``experiment_adoptions`` row reached ``adopted`` (merged). A retry never
  counts as a first try: when the issue's real first experiment sits in the
  other arm, started before ``since``, or was never a paid start at all, the
  retry contributes to ``n``, ``retries`` and the attempt share only. This is
  the normal draft case - a draft is made on a budget-exhausted tick, often
  after a paid try already failed, and is handed to the next paid start,
  which is a retry (the #1108 review blocker);
- ``attempt_merge_share``: the merged share over ALL of the arm's
  experiments, retries included.

Across all finished ``local_drafts`` rows (any terminal outcome, i.e. anything
but ``running``; the window does not apply to drafts) it also reports the
``applied_tests_pass`` share - how often a draft produced a patch whose
generated tests passed.

The verdict applies the rule from #815 to the ATTEMPT merge share (retries
included - that is what the paid budget actually bought):

- ``keep`` when the draft arm's attempt merge share is at least
  ``KEEP_MERGE_SHARE_POINTS`` percentage points higher than the no-draft
  arm's, or its median implementing->verifying seconds are at least
  ``KEEP_SECONDS_PCT_LOWER`` % lower;
- ``insufficient`` when either arm has fewer than ``MIN_ARM_SIZE``
  experiments (checked first: small arms make every share meaningless);
- ``disable`` otherwise.

Everything is read-only and pure: only SELECTs, no writes, no commits, and
the caller's connection is never modified (row access by name happens on
throwaway cursors), so calling it twice returns the same report. Missing
optional tables (links, handovers, adoptions, activity_log, local_drafts)
count as empty. A table that EXISTS but cannot be queried (drifted schema,
corruption) raises, as does a missing/broken ``experiments`` table:
silently substituting empty results would produce a valid-looking but
wrong verdict (a failed handover query would put every experiment in
no_draft, a failed adoption query would turn every merge into a failure).

Both verdict rules are evaluated in exact arithmetic so a data set sitting
exactly on a keep threshold is never misjudged by float rounding: the
merge-share difference is compared by integer cross-multiplication of the
raw counts, and the seconds ratio by exact rational arithmetic.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from typing import Any, Iterable

# Verdict thresholds (the rule from #815).
KEEP_MERGE_SHARE_POINTS = 15.0  # percentage points higher attempt merge share
KEEP_SECONDS_PCT_LOWER = 25.0  # percent lower median implementing->verifying seconds
MIN_ARM_SIZE = 5  # fewer experiments in either arm -> "insufficient"

# Providers that cost money; only their starts count as paid (#755/#947).
PAID_PROVIDERS = ("codex", "claude")
# An experiment counts as merged when its adoption row reached this status
# (modules/local_shadow_replay.MERGED_ADOPTION_STATUS,
# modules/experiment_adoption_parts/core.STATUS_ADOPTED).
MERGED_ADOPTION_STATUS = "adopted"

# source_type values whose source_id is a GitHub issue number.
ISSUE_SOURCE_TYPES = ("issue", "github_issue")

_GOAL_ISSUE_RE = re.compile(r"GitHub Issue #(\d+)")

# Chunk size for IN-lists of bound parameters (#1124): SQLite allows 999
# variables per statement before 3.32 and 32766 after, so 500 stays under
# both limits on any build.
_SQL_IN_CHUNK = 500

VERDICT_KEEP = "keep"
VERDICT_DISABLE = "disable"
VERDICT_INSUFFICIENT = "insufficient"

# draft/no_draft arm names.
ARM_DRAFT = "draft"
ARM_NO_DRAFT = "no_draft"


@dataclass(frozen=True)
class ArmStats:
    """Statistics for one arm (``draft`` or ``no_draft``)."""

    n: int = 0
    retries: int = 0
    median_implementing_to_verifying_seconds: float | None = None
    first_try_count: int = 0
    first_try_merged: int = 0
    first_try_merge_share: float | None = None
    attempt_merged: int = 0
    attempt_merge_share: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "retries": self.retries,
            "median_implementing_to_verifying_seconds": (
                self.median_implementing_to_verifying_seconds
            ),
            "first_try_count": self.first_try_count,
            "first_try_merged": self.first_try_merged,
            "first_try_merge_share": self.first_try_merge_share,
            "attempt_merged": self.attempt_merged,
            "attempt_merge_share": self.attempt_merge_share,
        }


@dataclass(frozen=True)
class Report:
    """The full local-draft impact report for one time window."""

    since: str
    until: str
    draft: ArmStats
    no_draft: ArmStats
    finished_drafts: int
    applied_tests_pass: int
    applied_tests_pass_share: float | None
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "since": self.since,
            "until": self.until,
            "draft": self.draft.to_dict(),
            "no_draft": self.no_draft.to_dict(),
            "finished_drafts": self.finished_drafts,
            "applied_tests_pass": self.applied_tests_pass,
            "applied_tests_pass_share": self.applied_tests_pass_share,
            "verdict": self.verdict,
        }


# Outcomes that mean a draft produced a patch with a test verdict (#1138:
# the share of drafts reaching applied_tests_* is the post-merge funnel
# metric for whether local drafts ever produce something a paid start can
# build on). Same tuple as modules/local_draft.HANDOVER_OUTCOMES, repeated
# here so this module stays free of imports from the writer side.
APPLIED_TESTS_OUTCOMES = ("applied_tests_pass", "applied_tests_fail")


@dataclass(frozen=True)
class DraftFunnelReport:
    """Draft funnel for one time window (#1154): how many drafts reached
    ``applied_tests_*`` and how many handovers were recorded."""

    since: str
    until: str
    drafts_total: int
    drafts_applied_tests: int
    applied_tests_share: float | None
    outcome_counts: dict[str, int]
    handovers_total: int
    handovers_in_window: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "since": self.since,
            "until": self.until,
            "drafts_total": self.drafts_total,
            "drafts_applied_tests": self.drafts_applied_tests,
            "applied_tests_share": self.applied_tests_share,
            "outcome_counts": dict(self.outcome_counts),
            "handovers_total": self.handovers_total,
            "handovers_in_window": self.handovers_in_window,
        }


def _parse_moment(value: Any) -> datetime | None:
    """Parse *value* as an ISO timestamp; ``None`` when unparseable.

    Naive timestamps are treated as UTC so aware and naive values never mix
    in a subtraction or comparison (a half-written row must not crash the
    report). A trailing ``Z`` is accepted too.
    """
    if isinstance(value, datetime):
        moment = value
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment


def _window_bound(value: Any, name: str) -> datetime:
    """Parse a ``measure`` window bound or raise a clear ``ValueError``."""
    moment = _parse_moment(value)
    if moment is None:
        raise ValueError(f"{name} is not an ISO timestamp: {value!r}")
    return moment


def _rows(conn: sqlite3.Connection, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
    """Run a read-only query and return rows accessible by column name.

    The row factory is set on a throwaway cursor, never on the caller's
    connection, so :func:`measure` leaves the connection exactly as it found
    it (pure function).
    """
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    try:
        return cursor.execute(sql, tuple(params)).fetchall()
    finally:
        cursor.close()


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _load_issue_links(conn: sqlite3.Connection) -> dict[str, int]:
    """Batch-load ``experiment_id -> issue_number`` from the GitHub link tables.

    A MISSING table contributes no rows; resolution then falls back to
    ``source_type``/``source_id`` and the goal text (see
    :func:`_issue_number`). An existing table that fails to query raises:
    silently substituting an empty map would misresolve every issue and
    corrupt the first-try scan.
    """
    links: dict[str, int] = {}
    for table in ("github_experiment_links", "github_work_links"):
        if not _table_exists(conn, table):
            continue
        rows = _rows(conn, f"SELECT experiment_id, issue_number FROM {table}")
        for row in rows:
            experiment_id, issue_number = row["experiment_id"], row["issue_number"]
            if not experiment_id or not issue_number:
                continue
            try:
                links.setdefault(str(experiment_id), int(issue_number))
            except (TypeError, ValueError):
                # A half-written link row (SQLite happily stores TEXT in an
                # INTEGER-affinity column) must not crash the report.
                continue
    return links


def _issue_number(row: sqlite3.Row, links: dict[str, int]) -> int | None:
    """The GitHub issue number of an experiment row, or ``None``.

    Same resolution order as :func:`modules.local_shadow_replay._issue_number`:
    linked tables first, then ``source_type``/``source_id``, then a
    ``GitHub Issue #N`` mark in the goal text.
    """
    linked = links.get(str(row["id"]))
    if linked:
        return linked
    if str(row["source_type"] or "") in ISSUE_SOURCE_TYPES and str(
        row["source_id"] or ""
    ).isdigit():
        return int(str(row["source_id"]))
    match = _GOAL_ISSUE_RE.search(str(row["goal"] or ""))
    return int(match.group(1)) if match else None


def _load_experiments(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Every row of the ``experiments`` table (the first-try scan needs all)."""
    return _rows(
        conn,
        """
        SELECT id, goal, source_type, source_id, created_at,
               implementation_started_at, implementation_provider
        FROM experiments
        """,
    )


def _first_try_ids(
    experiments: list[sqlite3.Row], links: dict[str, int]
) -> dict[int, str]:
    """Map each issue to its earliest experiment across the whole table.

    True first-try semantics (#1109): the earliest experiment is chosen over
    ALL rows of the ``experiments`` table for that issue - ignoring the
    window, the arm and the provider - so a retry whose issue's real first
    experiment sits in the other arm, predates ``since`` or was never a paid
    start is never counted as a first try. Ordering is by ``created_at``
    (unparseable timestamps sort last), then ``id``, so the choice is
    deterministic.
    """
    far_future = datetime.max.replace(tzinfo=timezone.utc)
    best: dict[int, tuple[tuple[datetime, str], str]] = {}
    for row in experiments:
        issue = _issue_number(row, links)
        if issue is None:
            continue
        moment = _parse_moment(row["created_at"]) or far_future
        key = (moment, str(row["id"]))
        current = best.get(issue)
        if current is None or key < current[0]:
            best[issue] = (key, str(row["id"]))
    return {issue: experiment_id for issue, (_, experiment_id) in best.items()}


def _handover_experiment_ids(conn: sqlite3.Connection) -> set[str]:
    """Ids of experiments that have at least one ``local_draft_handovers`` row.

    A missing table means no handovers were ever recorded. An existing
    table that fails to query raises: silently substituting an empty set
    would put every experiment in the no_draft arm and invert the
    measurement.
    """
    if not _table_exists(conn, "local_draft_handovers"):
        return set()
    return {
        str(row["experiment_id"])
        for row in _rows(
            conn, "SELECT DISTINCT experiment_id FROM local_draft_handovers"
        )
        if row["experiment_id"]
    }


def _merged_experiment_ids(conn: sqlite3.Connection) -> set[str]:
    """Ids of experiments whose adoption row is ``adopted`` (merged).

    A missing table means no adoptions were ever recorded. An existing
    table that fails to query raises: silently substituting an empty set
    would turn every merge into a failure and skew both merge shares.
    """
    if not _table_exists(conn, "experiment_adoptions"):
        return set()
    return {
        str(row["experiment_id"])
        for row in _rows(
            conn,
            "SELECT experiment_id FROM experiment_adoptions WHERE status = ?",
            (MERGED_ADOPTION_STATUS,),
        )
        if row["experiment_id"]
    }


def _implementing_to_verifying_seconds(
    conn: sqlite3.Connection, experiment_ids: set[str]
) -> dict[str, float]:
    """Map experiment id -> seconds from ``implementing`` to ``verifying``.

    The ``activity_log`` scan is filtered SQL-side to the relevant
    ``experiment_ids`` (#1124): one ``WHERE entity_id IN (...)`` query per
    chunk of at most ``_SQL_IN_CHUNK`` ids keeps the bound-parameter count
    under SQLite's limit, so measuring against the production run store
    never loads unrelated history into memory (the ``idx_activity_log_entity``
    index on ``(entity_type, entity_id)`` serves the filter). For each
    experiment the first entry that moved it to ``implementing`` and the
    first entry that moved it to ``verifying`` after that decide;
    experiments without both transitions (or with unparseable timestamps)
    are absent from the result. Rows are ordered by their PARSED timestamp
    (unparseable ones last), not by the raw text, so mixed timestamp formats
    cannot invert the order; chunking cannot change the per-experiment order
    because the sort key is per row.

    A missing ``activity_log`` table means no transitions were recorded. An
    existing table that fails to query raises: silently substituting an
    empty map would remove a qualifying timing improvement from the verdict.
    """
    if not experiment_ids or not _table_exists(conn, "activity_log"):
        return {}
    ids = sorted(str(experiment_id) for experiment_id in experiment_ids)
    rows: list[sqlite3.Row] = []
    for start in range(0, len(ids), _SQL_IN_CHUNK):
        chunk = ids[start : start + _SQL_IN_CHUNK]
        placeholders = ",".join("?" for _ in chunk)
        rows.extend(
            _rows(
                conn,
                f"""
                SELECT id, entity_id, timestamp, to_status FROM activity_log
                WHERE entity_type = 'experiment'
                  AND to_status IN ('implementing', 'verifying')
                  AND entity_id IN ({placeholders})
                """,
                chunk,
            )
        )
    far_future = datetime.max.replace(tzinfo=timezone.utc)

    def _order(row: sqlite3.Row) -> tuple[datetime, int]:
        return (_parse_moment(row["timestamp"]) or far_future, int(row["id"]))

    implementing_at: dict[str, datetime] = {}
    seconds: dict[str, float] = {}
    for row in sorted(rows, key=_order):
        experiment_id = str(row["entity_id"])
        if experiment_id in seconds:
            continue
        moment = _parse_moment(row["timestamp"])
        if moment is None:
            continue
        if row["to_status"] == "implementing":
            implementing_at.setdefault(experiment_id, moment)
        elif experiment_id in implementing_at:
            delta = (moment - implementing_at[experiment_id]).total_seconds()
            if delta >= 0:
                seconds[experiment_id] = delta
    return seconds


def _median(values: Iterable[float]) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _arm_stats(
    arm: list[tuple[str, int]],
    first_try: dict[int, str],
    merged_ids: set[str],
    seconds: dict[str, float],
) -> ArmStats:
    """Compute :class:`ArmStats` for one arm.

    *arm* holds ``(experiment_id, issue)`` pairs. An experiment is a first
    try only when it is its issue's earliest experiment across the whole
    table (:func:`_first_try_ids`); every other experiment is a retry. Only
    first tries contribute to the first-try merge share, while all
    experiments - retries included - contribute to ``n``, the median seconds
    and the attempt merge share.
    """
    n = len(arm)
    first_tries = [(eid, issue) for eid, issue in arm if first_try.get(issue) == eid]
    retries = n - len(first_tries)
    first_try_merged = sum(1 for eid, _ in first_tries if eid in merged_ids)
    attempt_merged = sum(1 for eid, _ in arm if eid in merged_ids)
    known_seconds = [seconds[eid] for eid, _ in arm if eid in seconds]
    return ArmStats(
        n=n,
        retries=retries,
        median_implementing_to_verifying_seconds=_median(known_seconds),
        first_try_count=len(first_tries),
        first_try_merged=first_try_merged,
        first_try_merge_share=(
            first_try_merged / len(first_tries) if first_tries else None
        ),
        attempt_merged=attempt_merged,
        attempt_merge_share=(attempt_merged / n if n else None),
    )


def _draft_outcome_share(conn: sqlite3.Connection) -> tuple[float | None, int, int]:
    """``(applied_tests_pass share, finished count, pass count)`` of drafts.

    Finished means any terminal outcome - anything but ``running``. The share
    spans ALL finished ``local_drafts`` rows; the measurement window does not
    apply to drafts (#1105: "across all drafts"). Returns ``(None, 0, 0)``
    when the table is missing or no draft has finished. An existing table
    that fails to query raises rather than silently reporting zero drafts.
    """
    if not _table_exists(conn, "local_drafts"):
        return None, 0, 0
    rows = _rows(
        conn,
        """
        SELECT outcome, COUNT(*) AS n FROM local_drafts
        WHERE outcome != 'running'
        GROUP BY outcome
        """,
    )
    finished = sum(int(row["n"]) for row in rows)
    passed = sum(int(row["n"]) for row in rows if str(row["outcome"]) == "applied_tests_pass")
    share = (passed / finished) if finished else None
    return share, finished, passed


def _verdict(draft: ArmStats, no_draft: ArmStats) -> str:
    """The keep/disable/insufficient verdict from the #815 rule.

    The merge-share rule compares the ATTEMPT merge shares (retries
    included): that is what the paid budget actually bought. Small arms are
    checked first - with fewer than ``MIN_ARM_SIZE`` experiments in either
    arm no share is meaningful.

    Both keep rules use EXACT arithmetic so a data set sitting exactly on a
    threshold is never misjudged by float rounding (the #1109 review
    blocker: 12/20 vs 9/20 merges is exactly +15 points, but the float
    share difference computes as 14.999999999999996 and used to disable):

    - the merge-share difference is compared by integer cross-multiplication
      of the raw counts, ``100 * (d_merged * n_n - n_merged * d_n)`` against
      ``KEEP_MERGE_SHARE_POINTS * d_n * n_n``;
    - the seconds ratio is compared as exact rational arithmetic on the
      stored medians via :class:`fractions.Fraction`, which represents each
      float exactly, so the inclusive boundary holds precisely.
    """
    if draft.n < MIN_ARM_SIZE or no_draft.n < MIN_ARM_SIZE:
        return VERDICT_INSUFFICIENT
    # Merge-share rule, exact integer arithmetic (both arms have n > 0 here):
    #   100 * (d_merged / d_n - n_merged / n_n) >= KEEP_MERGE_SHARE_POINTS
    # <=> 100 * (d_merged * n_n - n_merged * d_n) >= POINTS * d_n * n_n.
    # Fraction(KEEP_MERGE_SHARE_POINTS) is exact (15.0 -> 15).
    diff_numerator = 100 * (
        draft.attempt_merged * no_draft.n - no_draft.attempt_merged * draft.n
    )
    if diff_numerator >= Fraction(KEEP_MERGE_SHARE_POINTS) * draft.n * no_draft.n:
        return VERDICT_KEEP
    # Seconds rule, exact rational arithmetic on the stored medians:
    #   draft_median <= no_draft_median * (1 - KEEP_SECONDS_PCT_LOWER / 100)
    if (
        draft.median_implementing_to_verifying_seconds is not None
        and no_draft.median_implementing_to_verifying_seconds is not None
        and no_draft.median_implementing_to_verifying_seconds > 0
    ):
        factor = 1 - Fraction(KEEP_SECONDS_PCT_LOWER) / 100
        if Fraction(draft.median_implementing_to_verifying_seconds) <= (
            Fraction(no_draft.median_implementing_to_verifying_seconds) * factor
        ):
            return VERDICT_KEEP
    return VERDICT_DISABLE


def measure(conn: sqlite3.Connection, since: Any, until: Any) -> Report:
    """Measure the local-draft impact over the half-open window ``[since, until)``.

    *conn* is an open SQLite connection to the run store (a read-only
    connection is fine). *since* and *until* are ISO timestamp strings or
    :class:`datetime` objects (naive values count as UTC); the window applies
    to ``implementation_started_at`` of paid (codex/claude) issue experiments.

    Returns a :class:`Report` with per-arm statistics (n, retries, median
    implementing->verifying seconds, first-try and attempt merge shares), the
    ``applied_tests_pass`` share of all finished ``local_drafts`` rows and the
    keep/disable/insufficient verdict. Pure and read-only: only SELECTs, no
    writes or commits, and the connection is left exactly as it was found.
    """
    since_moment = _window_bound(since, "since")
    until_moment = _window_bound(until, "until")

    links = _load_issue_links(conn)
    experiments = _load_experiments(conn)
    first_try = _first_try_ids(experiments, links)
    handover_ids = _handover_experiment_ids(conn)
    merged_ids = _merged_experiment_ids(conn)

    arms: dict[str, list[tuple[str, int]]] = {ARM_DRAFT: [], ARM_NO_DRAFT: []}
    for row in experiments:
        provider = str(row["implementation_provider"] or "")
        if provider not in PAID_PROVIDERS:
            continue
        started = _parse_moment(row["implementation_started_at"])
        if started is None or not (since_moment <= started < until_moment):
            continue
        issue = _issue_number(row, links)
        if issue is None:
            continue
        experiment_id = str(row["id"])
        arm = ARM_DRAFT if experiment_id in handover_ids else ARM_NO_DRAFT
        arms[arm].append((experiment_id, issue))

    arm_ids = {eid for arm in arms.values() for eid, _ in arm}
    seconds = _implementing_to_verifying_seconds(conn, arm_ids)

    draft = _arm_stats(arms[ARM_DRAFT], first_try, merged_ids, seconds)
    no_draft = _arm_stats(arms[ARM_NO_DRAFT], first_try, merged_ids, seconds)
    pass_share, finished, passed = _draft_outcome_share(conn)

    return Report(
        since=since_moment.isoformat(),
        until=until_moment.isoformat(),
        draft=draft,
        no_draft=no_draft,
        finished_drafts=finished,
        applied_tests_pass=passed,
        applied_tests_pass_share=pass_share,
        verdict=_verdict(draft, no_draft),
    )


def measure_draft_funnel(conn: sqlite3.Connection, since: Any, until: Any) -> DraftFunnelReport:
    """Measure the draft funnel over the half-open window ``[since, until)`` (#1154).

    *conn* is an open SQLite connection to the run store (a read-only
    connection is fine). *since* and *until* are ISO timestamp strings or
    :class:`datetime` objects (naive values count as UTC); the window applies
    to ``created_at`` of ``local_drafts`` rows and ``local_draft_handovers``
    rows.

    Returns a :class:`DraftFunnelReport` with:

    - ``drafts_total``: drafts created in the window (any outcome);
    - ``drafts_applied_tests``: how many of them reached ``applied_tests_*``
      (pass or fail - a patch with a test verdict);
    - ``applied_tests_share``: ``drafts_applied_tests / drafts_total``,
      ``None`` when no draft was created in the window;
    - ``outcome_counts``: per-outcome draft counts in the window;
    - ``handovers_total``: all ``local_draft_handovers`` rows (any time);
    - ``handovers_in_window``: handover rows created in the window.

    Pure and read-only: only SELECTs, no writes or commits, and the
    connection is left exactly as it was found. Missing optional tables
    (``local_drafts``, ``local_draft_handovers``) count as empty. A table
    that EXISTS but cannot be queried (drifted schema, corruption) raises:
    silently substituting empty results would produce a valid-looking but
    wrong measurement.
    """
    since_moment = _window_bound(since, "since")
    until_moment = _window_bound(until, "until")
    since_iso = since_moment.isoformat()
    until_iso = until_moment.isoformat()

    outcome_counts: dict[str, int] = {}
    drafts_total = 0
    drafts_applied_tests = 0
    if _table_exists(conn, "local_drafts"):
        rows = _rows(
            conn,
            """
            SELECT outcome, COUNT(*) AS n FROM local_drafts
            WHERE created_at >= ? AND created_at < ?
            GROUP BY outcome
            """,
            (since_iso, until_iso),
        )
        for row in rows:
            outcome = str(row["outcome"])
            count = int(row["n"])
            outcome_counts[outcome] = count
            drafts_total += count
            if outcome in APPLIED_TESTS_OUTCOMES:
                drafts_applied_tests += count

    handovers_total = 0
    handovers_in_window = 0
    if _table_exists(conn, "local_draft_handovers"):
        row = _rows(conn, "SELECT COUNT(*) AS n FROM local_draft_handovers")[0]
        handovers_total = int(row["n"])
        row = _rows(
            conn,
            """
            SELECT COUNT(*) AS n FROM local_draft_handovers
            WHERE created_at >= ? AND created_at < ?
            """,
            (since_iso, until_iso),
        )[0]
        handovers_in_window = int(row["n"])

    share = (drafts_applied_tests / drafts_total) if drafts_total else None
    return DraftFunnelReport(
        since=since_iso,
        until=until_iso,
        drafts_total=drafts_total,
        drafts_applied_tests=drafts_applied_tests,
        applied_tests_share=share,
        outcome_counts=outcome_counts,
        handovers_total=handovers_total,
        handovers_in_window=handovers_in_window,
    )


__all__ = [
    "APPLIED_TESTS_OUTCOMES",
    "ARM_DRAFT",
    "ARM_NO_DRAFT",
    "KEEP_MERGE_SHARE_POINTS",
    "KEEP_SECONDS_PCT_LOWER",
    "MERGED_ADOPTION_STATUS",
    "MIN_ARM_SIZE",
    "PAID_PROVIDERS",
    "VERDICT_DISABLE",
    "VERDICT_INSUFFICIENT",
    "VERDICT_KEEP",
    "ArmStats",
    "DraftFunnelReport",
    "Report",
    "measure",
    "measure_draft_funnel",
]
