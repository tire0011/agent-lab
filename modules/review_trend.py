"""Review findings trend across an issue's review-blocked attempts (#827).

Each fix adds code, and the new code gives the reviewer new edge cases: on
#812 the blocking findings grew from 5 to 6 between attempts, and the third
paid attempt gave up. The retry logic only counted attempts, never whether
the review was getting closer to a pass. This module reads the stored
summaries back:

- :func:`finding_counts` counts the numbered findings of each review-blocked
  attempt of an issue, oldest first (``None`` when a summary has no list);
- :func:`findings_trend` judges the direction: ``shrinking``, ``flat``,
  ``growing`` or ``unknown``;
- :func:`split_reason` is the planner-side guard: two review-blocked attempts
  whose findings did not shrink are not retried a third time but split;
- :func:`latest_review_summary` returns the newest block's summary text, and
  :func:`simpler_design_note` asks the free local model for a short
  "simpler design" note before the split.

Nothing here writes to GitHub; the local model call is best effort.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
from typing import Any, Iterable

from modules.review_findings import count_findings
from modules.review_size_stats import is_review_block

logger = logging.getLogger(__name__)

SHRINKING = "shrinking"
FLAT = "flat"
GROWING = "growing"
UNKNOWN = "unknown"

# Review-blocked attempts after which a plain retry stops when the findings
# did not shrink (#827); same count as the #821 size guard.
TREND_GUARD_ATTEMPTS = 2
# Same wording the planner already knows how to act on (its SPLIT instruction).
TREND_SPLIT_REASON = "review findings did not shrink ({first} -> {last})"

_NOTE_ENV = "NEXUS_SPLIT_NOTE"
_NOTE_TIMEOUT_SECONDS = 90.0
_NOTE_MAX_TOKENS = 150
_NOTE_CHARS = 600
_NOTE_INPUT_CHARS = 4000
_BLOCK_PREFIX = "blocked the merge: "


def _connect(db: Any) -> tuple[sqlite3.Connection, bool]:
    if isinstance(db, sqlite3.Connection):
        return db, False
    conn = sqlite3.connect(str(db))
    return conn, True


def _review_blocked_rows(conn: sqlite3.Connection, issue_number: int) -> list[tuple]:
    """``(when, experiment_id, adoption_reason, error)`` of the issue's paid
    review blocks, oldest first.

    Judged by adoption status and reason only (:func:`is_review_block`), never
    by a flattened error string that merely quotes the prefix. Both link
    tables are read, like the initiative's attempt bookkeeping; an experiment
    linked in both is counted once.
    """
    seen: dict[str, tuple[str, str, str]] = {}
    for table in ("github_experiment_links", "github_work_links"):
        try:
            rows = conn.execute(
                f"""
                SELECT l.experiment_id, e.created_at, e.ended_at, e.error,
                       a.status, a.reason
                FROM {table} l
                JOIN experiments e ON e.id = l.experiment_id
                LEFT JOIN experiment_adoptions a ON a.experiment_id = l.experiment_id
                WHERE l.issue_number = ?
                """,
                (int(issue_number),),
            ).fetchall()
        except sqlite3.OperationalError:
            continue  # no such table yet: nothing stored to judge by
        for experiment_id, created_at, ended_at, error, status, reason in rows:
            if not is_review_block(status, reason):
                continue
            seen[str(experiment_id)] = (
                str(created_at or ended_at or ""),
                str(reason or ""),
                str(error or ""),
            )
    ordered = sorted(seen.items(), key=lambda item: (item[1][0], item[0]))
    return [(when, exp_id, reason, error) for exp_id, (when, reason, error) in ordered]


def finding_counts(db: Any, issue_number: int) -> list[int | None]:
    """Numbered findings per review-blocked attempt of the issue, oldest first.

    Each attempt is counted on its :func:`effective_summary` (the adoption
    reason, or the experiment error when only that lists findings). An
    attempt whose summaries have no list at all counts as ``None``.
    """
    conn, owned = _connect(db)
    try:
        rows = _review_blocked_rows(conn, issue_number)
    finally:
        if owned:
            conn.close()
    return [count_findings(effective_summary(reason, error)) for _w, _e, reason, error in rows]


def effective_summary(reason: str, error: str) -> str:
    """The one stored summary of a review block that is counted and quoted.

    The adoption reason when it lists findings; else the experiment error when
    that lists them; else whichever is nonempty (reason first). A reason whose
    ``Blocking problems: `` header lists zero items does not outrank an error
    that does list findings (#1114): an empty header says nothing, and the
    error findings are the ones a reader would want counted and quoted.
    Counting (:func:`finding_counts`) and the note input
    (:func:`latest_review_summary`) both use this, so the local model always
    sees the findings that were counted (#827 review).
    """
    reason, error = str(reason or ""), str(error or "")
    reason_count = count_findings(reason)
    error_count = count_findings(error)
    if reason_count:
        return reason
    if error_count:
        return error
    if reason_count is not None:
        return reason
    if error_count is not None:
        return error
    return reason or error


def trend_of(counts: Iterable[int | None]) -> str:
    """The direction of the known counts: first known vs newest known.

    Fewer than two known counts is ``unknown`` — one attempt says nothing
    about a trend, and an unparseable summary must not read as zero findings.
    """
    known = [count for count in counts if count is not None]
    if len(known) < TREND_GUARD_ATTEMPTS:
        return UNKNOWN
    first, last = known[0], known[-1]
    if last > first:
        return GROWING
    if last < first:
        return SHRINKING
    return FLAT


def findings_trend(db: Any, issue_number: int) -> str:
    """``shrinking``, ``flat``, ``growing`` or ``unknown`` for the issue."""
    return trend_of(finding_counts(db, issue_number))


def split_reason(counts: Iterable[int | None]) -> str | None:
    """The #827 split reason when the findings did not shrink, else ``None``.

    Needs at least ``TREND_GUARD_ATTEMPTS`` known counts and a ``growing`` or
    ``flat`` trend; a ``shrinking`` review keeps its plain retry.
    """
    known = [count for count in counts if count is not None]
    if len(known) < TREND_GUARD_ATTEMPTS:
        return None
    if trend_of(known) not in (GROWING, FLAT):
        return None
    return TREND_SPLIT_REASON.format(first=known[0], last=known[-1])


def latest_review_summary(db: Any, issue_number: int) -> str:
    """The stored summary of the newest review-blocked attempt (``""`` if none).

    The ``Review by <name> blocked the merge: `` prefix is stripped. The text
    is the same :func:`effective_summary` the counts use, so findings stored
    only in the experiment error reach the note too.
    """
    conn, owned = _connect(db)
    try:
        rows = _review_blocked_rows(conn, issue_number)
    finally:
        if owned:
            conn.close()
    if not rows:
        return ""
    _when, _exp_id, reason, error = rows[-1]
    text = effective_summary(reason, error)
    _, prefix, rest = text.partition(_BLOCK_PREFIX)
    return rest if prefix else text


def note_enabled() -> bool:
    return os.getenv(_NOTE_ENV, "1").strip().lower() not in {"0", "false", "off", "no"}


def _note_prompt(issue_body: str, findings: str) -> str:
    return (
        "A GitHub issue was blocked by code review twice and the number of "
        "blocking findings did not shrink from the first attempt to the next. "
        "Nexus will split the issue into smaller parts instead of paying for a "
        "third attempt. Suggest a simpler design: name the ONE invariant to "
        "drop or move (for example 'the git commit is the source of truth and "
        "the SQLite row is a rebuildable cache') so that each part fits one "
        "small change.\n\n"
        f"ISSUE BODY:\n{issue_body[:_NOTE_INPUT_CHARS]}\n\n"
        f"LATEST REVIEW FINDINGS:\n{findings[:_NOTE_INPUT_CHARS]}\n\n"
        "Answer with at most three sentences: the invariant to drop or move, "
        "and why that makes the parts smaller."
    )


def simpler_design_note(
    issue_number: int,
    issue_body: str,
    findings: str,
    *,
    client: Any = None,
    timeout: float | None = None,
) -> str | None:
    """Best-effort free local call: a short 'simpler design' note (#827).

    Returns ``None`` on any failure (no server, timeout, empty answer): the
    split then runs without the note. Never raises.
    """
    if not note_enabled():
        return None
    prompt = _note_prompt(str(issue_body or ""), str(findings or ""))
    try:
        if client is None:
            from modules.llama_cpp_client import LlamaCppClient

            client = LlamaCppClient()
        seconds = _NOTE_TIMEOUT_SECONDS if timeout is None else float(timeout)
        raw = asyncio.run(
            asyncio.wait_for(
                client.complete(prompt=prompt, temperature=0.0, max_tokens=_NOTE_MAX_TOKENS),
                timeout=max(0.001, seconds),
            )
        )
    except Exception as exc:  # noqa: BLE001 - the split runs without the note
        logger.info("review trend: simpler-design note for #%s failed: %s", issue_number, exc)
        return None
    note = " ".join(str(raw or "").split())
    return note[:_NOTE_CHARS] or None
