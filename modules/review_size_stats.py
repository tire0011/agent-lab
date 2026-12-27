"""Diff size of verified experiments next to their review verdict (#821).

Verification stores ``diff_files``, ``diff_added`` and ``diff_removed`` on the
experiment row (``git diff --numstat <base>``, free). This module reads them
back:

- :func:`parse_numstat` turns numstat output into the three numbers;
- :func:`parse_numstat_files` keeps the per-file rows, and
  :func:`top_files_summary` renders the biggest ones into the pre-review
  ``diff_too_large`` reason (#1207);
- :func:`prior_code_note` renders the split-part note that points at a
  size-stopped attempt's branch, with :func:`stop_reason_files` and
  :func:`files_mentioned_in` picking each part's paths (#1216);
- :func:`size_vs_verdict` groups finished experiments by changed lines and
  reports, per bucket, how many merged, were blocked by the review or ended
  ``needs_review``;
- :func:`paid_reviews_by_size` counts the pre-review size guard's
  ``pre_review_size_ok``/``pre_review_size_stop`` JSONL log events in a time
  window, with UTC-normalised bounds (#1308, #1311);
- :func:`split_guard_applies` is the planner-side rule: two review-blocked
  attempts that were both large are not retried a third time but split;
- :func:`forecast_diff_lines` forecasts an issue's changed lines from the
  body's backticked file paths and function names, change items and explicit
  cap plus caller-passed history - pure, no model, no DB, not wired in yet
  (#1213);
- :func:`backtest` backtests :func:`forecast_diff_lines` purely over
  ``(experiment_id, ended_at, body, real_lines)`` rows (#1225);
- :func:`cap_group_of` and :func:`line_cap_stats` group sized experiments by
  the issue's stated line cap (whole-diff / tests-only / none) for the
  read-only ``--by-cap`` probe (#1319);
- :func:`backfill_diff_sizes` fills the numbers for older rows from branches
  that still exist.

Nothing here writes to GitHub.
"""

from __future__ import annotations

import math
import os
import re
import sqlite3
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterable

# Upper bounds (inclusive) of the changed-line buckets; the last is open.
BUCKETS: tuple[tuple[str, int | None], ...] = (
    ("<=80", 80),
    ("81-200", 200),
    ("201-500", 500),
    (">500", None),
)

SPLIT_DIFF_LINES_ENV = "NEXUS_SPLIT_DIFF_LINES"
DEFAULT_SPLIT_DIFF_LINES = 300
# Pre-review diff-size guard (#1178): a verified diff over this many changed
# lines never reaches the paid review; the experiment ends needs_review with
# a split reason instead. 0 disables the check.
PRE_REVIEW_MAX_DIFF_LINES_ENV = "NEXUS_PRE_REVIEW_MAX_DIFF_LINES"
# Review-blocked attempts with a large diff after which a plain retry stops.
SPLIT_GUARD_ATTEMPTS = 2
# Same wording as the planner's SPLIT instruction (#626): "too large to do in
# one experiment", so the planner sees the reason it already knows how to act on.
SPLIT_GUARD_REASON = (
    "too large to do in one experiment: the review blocked {attempts} attempts whose "
    "diffs changed {sizes} lines (each over {threshold}); split it into smaller parts "
    "instead of a plain retry"
)

# The adoption reason prefix that marks a paid review block (#396): the merge
# was stopped by the reviewer, not by a test or a conflict.
REVIEW_BLOCK_PREFIX = "Review by "
_MERGED_ADOPTION_STATUSES = ("adopted", "succeeded")


def is_review_block(adoption_status: Any, adoption_reason: Any) -> bool:
    """True when the adoption was stopped by the paid review.

    Judged from the adoption status and reason only, never from a flattened
    error string: a generic experiment error may quote the same prefix.
    """
    return (
        str(adoption_status or "") == "failed"
        and str(adoption_reason or "").startswith(REVIEW_BLOCK_PREFIX)
    )


@dataclass(frozen=True, slots=True)
class DiffSize:
    files: int
    added: int
    removed: int

    @property
    def lines(self) -> int:
        return self.added + self.removed


def parse_numstat(output: str) -> DiffSize:
    """Sum ``git diff --numstat`` output.

    A binary file is listed as ``-\\t-\\tpath``: it counts as a changed file
    with zero added and removed lines.
    """
    files = added = removed = 0
    for line in (output or "").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 2)
        if len(parts) < 3:
            continue
        files += 1
        added += _count(parts[0])
        removed += _count(parts[1])
    return DiffSize(files, added, removed)


def _count(value: str) -> int:
    value = value.strip()
    return int(value) if value.isdigit() else 0


def parse_numstat_files(output: str) -> list[tuple[str, int, int]]:
    """Per-file rows of ``git diff --numstat`` output: ``(path, added, removed)`` (#1207).

    One tuple per numstat line, with the same :func:`_count` values
    :func:`parse_numstat` sums - a binary file (``-\\t-\\tpath``) keeps its
    entry as ``(path, 0, 0)`` - so the rows decompose :func:`parse_numstat`
    exactly.
    """
    files: list[tuple[str, int, int]] = []
    for line in (output or "").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 2)
        if len(parts) < 3:
            continue
        files.append((parts[2], _count(parts[0]), _count(parts[1])))
    return files


def bucket_of(lines: int) -> str:
    for label, upper in BUCKETS:
        if upper is None or lines <= upper:
            return label
    return BUCKETS[-1][0]


def verdict_of(status: Any, adoption_status: Any, adoption_reason: Any) -> str:
    """``merged``, ``review_blocked``, ``needs_review`` or ``other``.

    An experiment that passed verification and was then parked by the adoption
    (adoption status ``needs_review``) counts as ``needs_review`` too: it stays
    in the bucket denominator and must not vanish from every share.
    """
    adoption_status = str(adoption_status or "")
    if adoption_status in _MERGED_ADOPTION_STATUSES:
        return "merged"
    if is_review_block(adoption_status, adoption_reason):
        return "review_blocked"
    if str(status or "") == "needs_review" or adoption_status == "needs_review":
        return "needs_review"
    return "other"


def _connect(db: Any) -> tuple[sqlite3.Connection, bool]:
    if isinstance(db, sqlite3.Connection):
        return db, False
    conn = sqlite3.connect(str(db))
    return conn, True


def size_vs_verdict(db: Any, days: int = 30, *, now: datetime | None = None) -> dict[str, Any]:
    """Finished experiments of the last *days* days, grouped by changed lines.

    *db* is a path or an open connection. Rows without a stored diff size are
    counted in ``unsized`` only. Each bucket holds ``count`` and the shares
    (0..1, ``None`` for an empty bucket) of ``merged``, ``review_blocked`` and
    ``needs_review``.
    """
    days = max(1, int(days))
    since = ((now or datetime.now(timezone.utc)) - timedelta(days=days)).isoformat()
    conn, owned = _connect(db)
    try:
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT e.status AS status, e.ended_at AS ended_at,
                       e.diff_added AS diff_added, e.diff_removed AS diff_removed,
                       a.status AS adoption_status, a.reason AS adoption_reason
                FROM experiments e
                LEFT JOIN experiment_adoptions a ON a.experiment_id = e.id
                WHERE e.ended_at IS NOT NULL AND e.ended_at >= ?
                """,
                (since,),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
    finally:
        if owned:
            conn.close()
    counts = {label: {"count": 0, "merged": 0, "review_blocked": 0, "needs_review": 0}
              for label, _ in BUCKETS}
    unsized = 0
    for row in rows:
        if row["diff_added"] is None or row["diff_removed"] is None:
            unsized += 1
            continue
        label = bucket_of(int(row["diff_added"]) + int(row["diff_removed"]))
        entry = counts[label]
        entry["count"] += 1
        verdict = verdict_of(row["status"], row["adoption_status"], row["adoption_reason"])
        if verdict in entry:
            entry[verdict] += 1
    buckets = []
    for label, _ in BUCKETS:
        entry = counts[label]
        total = entry["count"]
        buckets.append({
            "bucket": label,
            "count": total,
            **{
                f"{key}_share": (entry[key] / total if total else None)
                for key in ("merged", "review_blocked", "needs_review")
            },
        })
    return {"days": days, "since": since, "sized": sum(b["count"] for b in buckets),
            "unsized": unsized, "buckets": buckets}


def _utc_bound(value: Any, name: str) -> datetime | None:
    """Normalise a *since*/*until* bound to an aware UTC datetime (#1311).

    Naive datetimes and naive ISO strings are read as UTC; aware values are
    converted. ``None`` (or an empty string) stays unbounded. Anything
    unparseable raises ``ValueError`` - a bad bound is a caller bug, not an
    empty window.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        moment = value
    else:
        text = str(value).strip()
        if not text:
            return None
        moment = _parse_iso(text, name)
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _parse_iso(text: str, what: str) -> datetime:
    """Parse an ISO timestamp, accepting a ``Z`` suffix on any Python (#1311)."""
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"unparseable {what}: {text!r}") from None


def _entry_moment(entry: dict[str, Any]) -> datetime | None:
    """The log entry's timestamp as an aware UTC datetime, or ``None`` (#1311)."""
    raw = entry.get("timestamp")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        moment = _parse_iso(raw.strip(), "log timestamp")
    except ValueError:
        return None
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def paid_reviews_by_size(
    log_dir: Any, since: Any, until: Any, threshold: int = 300,
) -> dict[str, int]:
    """Count ``pre_review_size_ok``/``pre_review_size_stop`` events in [since, until) (#1308).

    The events are not rows of a database table: ``elog`` writes them as JSON
    lines to ``<log_dir>/<experiment_id>.jsonl`` (:mod:`modules.central_logging`,
    #1311), so this scans those files with its defensive reader. *log_dir* is
    the log directory (``None`` means :data:`central_logging.DEFAULT_LOG_DIR`);
    a missing directory reads as zeros. *since*/*until* are ISO strings or
    datetimes, ``None`` unbounded; both bounds and the entry timestamps are
    normalised to UTC and compared as datetimes, never as strings, so a naive
    bound, a ``Z`` suffix or a non-UTC offset cannot filter wrongly (#1311).
    Ok events count as ``over``/``under`` by ``diff_lines`` vs *threshold*;
    unparseable line counts go to ``unparsed``, never guessed. ``experiments``
    counts distinct experiment ids.
    """
    from modules import central_logging

    lo = _utc_bound(since, "since")
    hi = _utc_bound(until, "until")
    result = {"paid_reviews_over": 0, "paid_reviews_under": 0,
              "size_stops": 0, "experiments": 0, "unparsed": 0}
    directory = Path(str(log_dir)) if log_dir is not None else Path(central_logging.DEFAULT_LOG_DIR)
    if not directory.is_dir():
        return result
    experiments: set[str] = set()
    for path in sorted(directory.glob("*.jsonl")):
        if not path.is_file():
            continue
        for entry in central_logging.read_log_entries(path):
            event = entry.get("event")
            if event not in ("pre_review_size_ok", "pre_review_size_stop"):
                continue
            if lo is not None or hi is not None:
                moment = _entry_moment(entry)
                if moment is None:
                    continue  # unplaceable in the window, never guessed
                if lo is not None and moment < lo:
                    continue
                if hi is not None and moment >= hi:
                    continue
            experiment_id = entry.get("experiment_id")
            if experiment_id is not None:
                experiments.add(str(experiment_id))
            if event == "pre_review_size_stop":
                result["size_stops"] += 1
            try:
                lines = int(str(entry.get("diff_lines")))
                if lines < 0:
                    raise ValueError
            except ValueError:
                result["unparsed"] += 1
                continue
            if event == "pre_review_size_ok":
                result["paid_reviews_over" if lines > threshold else "paid_reviews_under"] += 1
    result["experiments"] = len(experiments)
    return result


def split_diff_lines() -> int:
    raw = os.environ.get(SPLIT_DIFF_LINES_ENV, "").strip()
    try:
        value = int(raw) if raw else DEFAULT_SPLIT_DIFF_LINES
    except ValueError:
        return DEFAULT_SPLIT_DIFF_LINES
    return value if value > 0 else DEFAULT_SPLIT_DIFF_LINES


def pre_review_max_diff_lines() -> int:
    """The pre-review diff-size threshold (#1178); 0 disables the check.

    Defaults to :func:`split_diff_lines` so both guards share one threshold.
    ``NEXUS_PRE_REVIEW_MAX_DIFF_LINES`` overrides it; 0 turns the check off.
    """
    raw = os.environ.get(PRE_REVIEW_MAX_DIFF_LINES_ENV, "").strip()
    if not raw:
        return split_diff_lines()
    try:
        return max(0, int(raw))
    except ValueError:
        return split_diff_lines()


def top_files_summary(files: Iterable[tuple[str, int, int]], limit: int = 5) -> str:
    """The biggest files of a diff as ``path:+added/-removed`` (#1207).

    Sorted by changed lines (added + removed), largest first; files beyond
    *limit* collapse into a ``(+N more)`` tail.
    """
    rows = sorted(files, key=lambda row: (-(row[1] + row[2]), row[0]))
    parts = [f"{path}:+{added}/-{removed}" for path, added, removed in rows[:limit]]
    if len(rows) > limit:
        parts.append(f"(+{len(rows) - limit} more)")
    return ", ".join(parts)


def pre_review_diff_too_large_reason(
    lines: int, threshold: int, files: Iterable[tuple[str, int, int]] | None = None,
) -> str:
    """The needs_review reason when a verified diff is over the threshold (#1178).

    With *files* (the per-file numstat rows, #1207) the reason names the
    biggest files so the planner splits along the real diff; the text still
    starts with :data:`PRE_REVIEW_TOO_LARGE_PREFIX`, so
    :func:`is_pre_review_size_stop` keeps recognizing it.
    """
    reason = f"{PRE_REVIEW_TOO_LARGE_PREFIX} {lines} lines > {threshold}; split the issue"
    if files:
        reason += f" [biggest: {top_files_summary(files)}]"
    return reason


# Reason prefixes of the pre-review guard (#1178). A too-large stop marks the
# issue for a split after one attempt; an unmeasured stop is an ordinary
# failed attempt (the size is unknown, so nothing says "split").
PRE_REVIEW_TOO_LARGE_PREFIX = "diff_too_large:"
PRE_REVIEW_UNMEASURED_PREFIX = "diff_size_unmeasured:"
# One retry covers a transient git failure (index lock, a racing fetch).
PRE_REVIEW_MEASURE_ATTEMPTS = 2


def is_pre_review_size_stop(*reasons: Any) -> bool:
    """True when any of *reasons* is a pre-review ``diff_too_large`` stop."""
    return any(str(reason or "").startswith(PRE_REVIEW_TOO_LARGE_PREFIX) for reason in reasons)


def prior_code_note(branch: Any, pr_number: Any, files: Iterable[Any]) -> str:
    """The split-part note pointing at a size-stopped attempt's code (#1216, #1230).

    Pure formatting; empty without a branch. Unknown PR or paths are omitted.
    The branch is a read-only reference (#1230): the note must not read as a
    branch directive, so it names no "on ... branch" phrase and tells the part
    to work on a fresh branch from main and copy only the needed hunks.
    """
    branch = str(branch or "").strip()
    if not branch:
        return ""
    try:
        pr = f", PR #{int(pr_number)}" if pr_number is not None and str(pr_number).strip() else ""
    except (TypeError, ValueError):
        pr = ""
    paths = [str(path).strip() for path in files if str(path or "").strip()]
    scoped = f" -- {' '.join(paths)}" if paths else ""
    return (
        f"**Earlier attempt's code (size stop only), read-only ref `{branch}`{pr}. "
        f"Work on a fresh branch from main; copy only the needed hunks. "
        f"See the earlier diff: `git diff origin/main...origin/{branch}{scoped}`."
    )


def stop_reason_files(reason: Any) -> list[str]:
    """The paths a size-stop reason names: ``[biggest: a.py:+3/-1]`` -> ``["a.py"]`` (#1216)."""
    match = re.search(r"\[biggest:\s*([^\]]*)\]", str(reason or ""))
    if not match:
        return []
    paths: list[str] = []
    for item in match.group(1).split(","):
        path = item.strip().rsplit(":+", 1)[0].strip()
        if path and not path.startswith("(") and path not in paths:
            paths.append(path)
    return paths


def files_mentioned_in(files: Iterable[Any], *texts: Any) -> list[str]:
    """The paths of *files* that *texts* mention, or all of them when none do (#1216).

    Full paths win over basename mentions; a part naming nothing keeps all.
    """
    paths = [str(path).strip() for path in files if str(path or "").strip()]
    haystack = " ".join(str(text or "") for text in texts)
    mentioned = [path for path in paths if path in haystack]
    if not mentioned:
        mentioned = [path for path in paths if os.path.basename(path) in haystack]
    return mentioned or paths


@dataclass(frozen=True, slots=True)
class Forecast:
    """The forecast changed lines and which feature drove the number (#1213)."""

    lines: int
    basis: str


# Fallback changed-lines estimate per change item when no earlier experiment
# touched the named files (#1213).
FORECAST_LINES_PER_ITEM = 60

_BACKTICK_RE = re.compile(r"`([^`\n]+)`")
# A bare identifier, optionally with a call's argument list: `foo`, `foo()`
# and `foo(x)` are one function name (#1213 review fix).
_FUNC_SPAN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(.*\))?$")
# A bare file name whose extension starts with a letter (`x.py`, not `3.14`).
_FILE_SPAN_RE = re.compile(r"^[A-Za-z0-9_.\-]+\.[A-Za-z][A-Za-z0-9]*$")
# A separator span that starts like a real path (`/x`, `./x`, `../x`, `~/x`,
# `C:\x`); bare words joined by a separator, like `and/or`, are prose (#1219).
_PATH_ANCHOR_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|[/~.])")
# Numbered or bulleted change items; horizontal whitespace only, so an empty
# marker never borrows the next line's content (#1213 review fix).
_CHANGE_ITEM_RE = re.compile(r"^[ \t]*(?:\d+[.)]|[-*+])[ \t]+\S", re.MULTILINE)
_CAP_RE = re.compile(
    r"(?:at most|no more than|up to|kept to|limited to|capped at|cap of|"
    r"max(?:imum)?(?: of)?|under|within|below|budget of|limit of|less than|fewer than)"
    r"\s+(\d+)\s*[-\s]?lines?"
    r"|(\d+)\s*[-\s]?lines?\s+(?:cap|limit|budget|max|maximum)",
    re.IGNORECASE,
)


def _classify_span(span: str) -> tuple[str, str] | None:
    """One backticked span as ``("file", path)`` or ``("function", name)``, else None.

    Only actual file paths and function names count: commands, quoted
    literals, numbers and flags are excluded, and `foo`, `foo()` and `foo(x)`
    normalize to the one function name `foo` (#1213 review fix). A span with
    a path separator is a path only when a component looks like a file name
    (`modules/x.py`) or the span is anchored (`/x`, `./x`, `C:\\x`), so
    prose like `and/or` or `input/output` is not a path (#1219).
    """
    span = span.strip()
    if not span:
        return None
    if "/" in span or "\\" in span:
        if any(ch.isspace() for ch in span):
            return None
        parts = [part for part in re.split(r"[/\\]", span) if part]
        if _PATH_ANCHOR_RE.match(span) or any(_FILE_SPAN_RE.match(part) for part in parts):
            return ("file", span)
        return None
    match = _FUNC_SPAN_RE.match(span)
    if match:
        return ("function", match.group(1))
    if not any(ch.isspace() for ch in span) and _FILE_SPAN_RE.match(span):
        return ("file", span)
    return None


def _classified_spans(issue_body: Any) -> Iterable[tuple[str, str]]:
    """The classified backticked spans of a body, in order of appearance."""
    for match in _BACKTICK_RE.finditer(str(issue_body or "")):
        classified = _classify_span(match.group(1))
        if classified:
            yield classified


def backticked_names(issue_body: Any) -> list[str]:
    """The distinct backticked file paths and function names of a body (#1213)."""
    names: list[str] = []
    for _, name in _classified_spans(issue_body):
        if name not in names:
            names.append(name)
    return names


def backticked_files(issue_body: Any) -> list[str]:
    """Only the backticked file paths - the names history matching uses (#1213).

    A function name never marks an earlier experiment as touching the same
    files, so `foo` does not match a history row for `modules/foo.py`.
    """
    files: list[str] = []
    for kind, name in _classified_spans(issue_body):
        if kind == "file" and name not in files:
            files.append(name)
    return files


def count_change_items(issue_body: Any) -> int:
    """The number of numbered or bulleted lines in a body (#1213).

    Horizontal whitespace only: an empty marker never borrows the next
    line's content, so each counted item has content on its own line.
    """
    return len(_CHANGE_ITEM_RE.findall(str(issue_body or "")))


def explicit_line_cap(issue_body: Any) -> int | None:
    """The explicit line cap of a body ('at most N lines', 'kept to N lines'), if any (#1213)."""
    match = _CAP_RE.search(str(issue_body or ""))
    if not match:
        return None
    return int(match.group(1) or match.group(2))


_CAP_TEST_WORD_RE = re.compile(r"\btests?\b", re.IGNORECASE)
CAP_GROUPS: tuple[str, ...] = ("whole_diff_cap", "tests_only_cap", "no_cap")


def cap_group_of(issue_body: Any) -> tuple[str, int | None]:
    """Classify a body's stated line limit for the --by-cap probe (#1319).

    Returns ``(group, cap)``: ``whole_diff_cap`` when a limit applies to the
    whole diff ('Keep the whole diff under 180 lines'), ``tests_only_cap``
    when only the tests are limited ('tests kept to N lines'), else ``no_cap``.
    The wording is the same ``_CAP_RE`` :func:`explicit_line_cap` uses - it
    already recognises 'under N lines', so ``forecast_diff_lines`` is
    unchanged. A limit whose clause names the tests (a test word in the 30
    characters before it, back to the previous sentence or line break) is
    tests-only; a body with both kinds counts as ``whole_diff_cap``.
    """
    body = str(issue_body or "")
    tests_cap: int | None = None
    for match in _CAP_RE.finditer(body):
        cap = int(match.group(1) or match.group(2))
        start = max(body.rfind(sep, 0, match.start()) for sep in ".!?\n") + 1
        if _CAP_TEST_WORD_RE.search(body[start:match.start()][-30:]):
            if tests_cap is None:
                tests_cap = cap
        else:
            return "whole_diff_cap", cap
    return ("tests_only_cap", tests_cap) if tests_cap is not None else ("no_cap", None)


def line_cap_stats(
    rows: Iterable[tuple[Any, Any, Any, Any]], threshold: int = 300,
) -> dict[str, Any]:
    """Count sized experiments by their issue's stated line cap, purely (#1319).

    *rows* are ``(issue, ended_at, body, real_lines)`` tuples, where *issue*
    is any stable issue key (the issue number). The ``per_issue`` view counts
    each issue once, via its first (earliest-ended) sized experiment; the
    ``per_experiment`` view counts every row. Per group (:data:`CAP_GROUPS`)
    each view reports the experiment and issue counts, the median changed
    lines, the share over *threshold* (None when the group is empty) and, for
    ``whole_diff_cap``, how often the real diff stayed within the stated cap
    as a ``(within, of)`` pair. No DB, no CLI, no model.
    """
    ordered = sorted(rows, key=lambda row: row[1])
    first: dict[Any, tuple[Any, Any, Any, Any]] = {}
    for row in ordered:
        first.setdefault(row[0], row)
    report: dict[str, Any] = {"threshold": threshold}
    for view, view_rows in (("per_issue", list(first.values())), ("per_experiment", ordered)):
        groups: dict[str, list[tuple[Any, int, int | None]]] = {g: [] for g in CAP_GROUPS}
        for issue, _, body, real in view_rows:
            group, cap = cap_group_of(body)
            groups[group].append((issue, int(real), cap))
        stats = {}
        for group, entries in groups.items():
            lines = [real for _, real, _ in entries]
            within = None
            if group == "whole_diff_cap" and entries:
                hits = sum(1 for _, real, cap in entries if cap is not None and real <= cap)
                within = (hits, len(entries))
            stats[group] = {
                "experiments": len(entries),
                "issues": len({issue for issue, _, _ in entries}),
                "median": median(lines) if lines else None,
                "over_share": (
                    sum(1 for real in lines if real > threshold) / len(lines) if lines else None
                ),
                "within_cap": within,
            }
        report[view] = stats
    return report


def _touches_named_file(files: Any, named_files: list[str]) -> bool:
    """True when a history entry's files overlap the body's backticked file paths.

    Full paths win, then basenames - the same matching :func:`files_mentioned_in`
    uses, so `review_size_stats.py` matches ``modules/review_size_stats.py``.
    Function names are never passed here (#1213 review fix).
    """
    if isinstance(files, str):
        files = [files]
    name_set = set(named_files)
    for path in files or []:
        path = str(path).strip()
        if path and (path in name_set or os.path.basename(path) in name_set):
            return True
    return False


def forecast_diff_lines(issue_body: Any, history: Iterable[tuple[Any, Any]]) -> Forecast:
    """Forecast an issue's changed lines, deterministically (#1213, part A of #1184).

    Pure: no model call and no DB - *history* is the caller's plain list of
    ``(files, lines)`` tuples. The number is driven by, in order:

    - the median changed lines of the history entries that touched a file
      path named in backticks in the body (function names never match),
      rounded half up so a .5 median is not truncated down (#1219);
    - failing that, a per-item estimate: the change-item count (numbered or
      bulleted lines) times :data:`FORECAST_LINES_PER_ITEM`, floored at one
      item;
    - an explicit cap ("at most N lines", "tests kept to N lines") lowers
      either number to N.

    ``basis`` says which feature drove the number. Not wired in anywhere yet.
    """
    body = str(issue_body or "")
    named_files = backticked_files(body)
    matching: list[int] = []
    for entry in history or []:
        try:
            files, lines = entry
            value = int(lines)
        except (TypeError, ValueError):
            continue  # a half-written or unreadable row is skipped, never fatal
        if _touches_named_file(files, named_files):
            matching.append(value)
    if matching:
        # Round half up, not int() truncation: an even-count median ending in
        # .5 goes to the nearest integer instead of deterministically down
        # (#1219).
        lines = math.floor(median(matching) + 0.5)
        basis = (
            f"history median of {len(matching)} earlier experiment(s) "
            f"that touched the same named files"
        )
    else:
        items = count_change_items(body)
        lines = max(items, 1) * FORECAST_LINES_PER_ITEM
        basis = (
            f"per-item estimate: {items} change item(s) x {FORECAST_LINES_PER_ITEM} lines"
            f" (minimum one item; no earlier experiment touched the named files)"
        )
    cap = explicit_line_cap(body)
    if cap is not None and cap < lines:
        return Forecast(cap, f"explicit cap of {cap} lines lowered the forecast of {lines} ({basis})")
    return Forecast(lines, basis)


def backtest(rows: Iterable[tuple[Any, Any, Any, Any]], threshold: int = 300) -> dict[str, Any]:
    """Backtest :func:`forecast_diff_lines` over finished experiments, purely (#1225).

    *rows* are ``(experiment_id, ended_at, body, real_lines)`` tuples; they are
    sorted by *ended_at* here, so the caller's order does not matter. Each row
    is forecast from only the earlier rows - a row never sees its own or a
    later row's history. An earlier row enters the history as
    ``(backticked_files(body), real_lines)``. ``above`` means strictly over
    *threshold*. Returns tp/fp/fn/tn, precision and recall (None when the
    denominator is 0) and the median absolute error. No DB, no CLI, no model.
    """
    ordered = sorted(rows, key=lambda row: row[1])
    tp = fp = fn = tn = 0
    errors: list[int] = []
    for index, (_, _, body, real_lines) in enumerate(ordered):
        history = [(backticked_files(other[2]), other[3]) for other in ordered[:index]]
        forecast = forecast_diff_lines(body, history).lines
        real = int(real_lines)
        errors.append(abs(forecast - real))
        if forecast > threshold:
            if real > threshold:
                tp += 1
            else:
                fp += 1
        elif real > threshold:
            fn += 1
        else:
            tn += 1
    forecast_above, real_above = tp + fp, tp + fn
    return {
        "threshold": threshold,
        "rows": len(ordered),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / forecast_above if forecast_above else None,
        "recall": tp / real_above if real_above else None,
        "median_abs_error": median(errors) if errors else None,
    }


def review_diff_numstat_args(base_sha: str) -> list[str]:
    """The git arguments that count the diff :mod:`modules.nexus_reviewer` shows.

    Mirrors ``nexus_reviewer._diff``: ``<base>...HEAD`` when a base is known,
    otherwise the HEAD commit alone - so the guard counts exactly the change
    the paid reviewer would be sent.
    """
    if base_sha:
        return ["diff", "--numstat", "--no-color", "--no-ext-diff", "--no-textconv",
                f"{base_sha}...HEAD"]
    return ["show", "--numstat", "--no-color", "--format=", "HEAD"]


def measure_review_diff(
    worktree_path: str, base_sha: str, *, timeout: int = 60,
) -> tuple[DiffSize, list[tuple[str, int, int]]]:
    """Measure the review diff of *worktree_path* in one git run (#1207).

    Returns the :func:`parse_numstat` size and the :func:`parse_numstat_files`
    rows parsed from the same numstat output, so the pre-review reason can
    name the biggest files without measuring twice.

    Raises (``subprocess`` or ``OSError``) when git cannot measure it; the
    caller decides - the pre-review guard never treats that as "small".
    """
    proc = subprocess.run(
        ["git", "-C", str(worktree_path), *review_diff_numstat_args(base_sha)],
        capture_output=True, text=True, timeout=timeout, check=True,
    )
    output = proc.stdout or ""
    return parse_numstat(output), parse_numstat_files(output)


@dataclass(frozen=True)
class PreReviewCheck:
    """Outcome of the pre-review guard (#1178).

    ``reason`` is ``None`` when the paid review may start; otherwise the
    needs_review reason (too large, or not measurable while enabled).
    """

    threshold: int
    size: DiffSize | None
    reason: str | None
    error: str | None = None

    @property
    def allowed(self) -> bool:
        return self.reason is None


def pre_review_check(
    worktree_path: str, base_sha: str, *, threshold: int | None = None, measure=None,
) -> PreReviewCheck:
    """Decide whether the paid review may start on this diff (#1178).

    Disabled (threshold 0): always allowed, nothing is measured. Enabled: the
    diff is measured (one retry); a diff over *threshold* or a measurement
    that keeps failing is refused - the guard fails closed, so an unknown
    size never reaches the paid review. The *measure* hook returns a
    :class:`DiffSize` or a ``(DiffSize, files)`` tuple like
    :func:`measure_review_diff`; a tuple's files ride along into the
    too-large reason (#1207).
    """
    threshold = pre_review_max_diff_lines() if threshold is None else threshold
    if threshold <= 0:
        return PreReviewCheck(threshold, None, None)
    measure = measure or measure_review_diff
    last_error = ""
    for _ in range(PRE_REVIEW_MEASURE_ATTEMPTS):
        try:
            measured = measure(worktree_path, base_sha)
            # The hook returns a DiffSize, or a (DiffSize, files) tuple like
            # measure_review_diff (#1207); a plain size keeps the old reason.
            size, files = measured if isinstance(measured, tuple) else (measured, None)
        except Exception as exc:  # noqa: BLE001 - every failure is reported, never "small"
            last_error = f"{type(exc).__name__}: {exc}".strip()
            continue
        if size.lines > threshold:
            return PreReviewCheck(
                threshold, size, pre_review_diff_too_large_reason(size.lines, threshold, files),
            )
        return PreReviewCheck(threshold, size, None)
    reason = (
        f"{PRE_REVIEW_UNMEASURED_PREFIX} git could not count the diff against "
        f"{(base_sha or 'HEAD^')[:12]} ({last_error[:200] or 'unknown error'}); "
        f"no paid review was started. Check the integration worktree, or set "
        f"{PRE_REVIEW_MAX_DIFF_LINES_ENV}=0 to turn the check off"
    )
    return PreReviewCheck(threshold, None, reason, error=last_error)


def split_guard_applies(blocked_sizes: Iterable[int | None], threshold: int | None = None) -> bool:
    """True when the newest review-blocked attempts were all too large.

    *blocked_sizes* are the stored changed lines of an issue's review-blocked
    attempts, oldest first (``None`` when unknown). The newest
    ``SPLIT_GUARD_ATTEMPTS`` must all be known and over *threshold*.
    """
    threshold = split_diff_lines() if threshold is None else threshold
    sizes = list(blocked_sizes)
    if len(sizes) < SPLIT_GUARD_ATTEMPTS:
        return False
    newest = sizes[-SPLIT_GUARD_ATTEMPTS:]
    return all(size is not None and size > threshold for size in newest)


def split_guard_reason(blocked_sizes: Iterable[int | None], threshold: int | None = None) -> str:
    threshold = split_diff_lines() if threshold is None else threshold
    newest = list(blocked_sizes)[-SPLIT_GUARD_ATTEMPTS:]
    return SPLIT_GUARD_REASON.format(
        attempts=len(newest), sizes=" and ".join(str(s) for s in newest), threshold=threshold,
    )


def resolve_branch_ref(repo_root: str, branch: str) -> str | None:
    """The ref a stored branch still exists as, or ``None``.

    Local branches first, then the ``origin`` remote-tracking ref - the
    re-verification path recognizes both (#718), so the backfill must too.
    Local only: no fetch, no network.
    """
    branch = str(branch or "").strip()
    if not branch:
        return None
    for ref in (f"refs/heads/{branch}", f"refs/remotes/origin/{branch}"):
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                cwd=repo_root, capture_output=True, text=True, timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode == 0 and proc.stdout.strip():
            return ref
    return None


def backfill_diff_sizes(db: Any, repo_root: str) -> dict[str, int]:
    """Fill the diff size of older *finished* rows from branches that still exist.

    Reads ``git diff --numstat <base> <ref>`` in *repo_root* (free, local
    only). Only rows that ended (``ended_at`` set) are eligible, so a
    checkpoint size is never stored before verification completes. Rows
    whose branch or base is gone stay ``NULL``. The write re-checks
    eligibility and the stored base and branch, so a concurrent verification
    of the same row is not overwritten.
    """
    conn, owned = _connect(db)
    filled = missing = skipped = 0
    try:
        try:
            rows = conn.execute(
                "SELECT id, branch_name, base_commit_sha FROM experiments "
                "WHERE diff_files IS NULL AND branch_name IS NOT NULL "
                "AND base_commit_sha IS NOT NULL AND ended_at IS NOT NULL"
            ).fetchall()
        except sqlite3.OperationalError:
            return {"filled": 0, "missing": 0, "skipped": 0}
        for experiment_id, branch, base in rows:
            branch = str(branch)
            base = str(base)
            ref = resolve_branch_ref(repo_root, branch)
            if ref is None:
                missing += 1
                continue
            try:
                proc = subprocess.run(
                    ["git", "diff", "--numstat", "--no-color", base, ref, "--"],
                    cwd=repo_root, capture_output=True, text=True, timeout=60, check=True,
                )
            except (OSError, subprocess.SubprocessError):
                missing += 1
                continue
            size = parse_numstat(proc.stdout)
            with conn:
                cursor = conn.execute(
                    "UPDATE experiments SET diff_files = ?, diff_added = ?, diff_removed = ? "
                    "WHERE id = ? AND diff_files IS NULL AND branch_name = ? "
                    "AND base_commit_sha = ? AND ended_at IS NOT NULL",
                    (size.files, size.added, size.removed, experiment_id, branch, base),
                )
            if cursor.rowcount == 1:
                filled += 1
            else:
                skipped += 1
    finally:
        if owned:
            conn.close()
    return {"filled": filled, "missing": missing, "skipped": skipped}


def is_near_miss(lines: int, threshold: int, factor: float | None = None) -> bool:
    """True when *lines* lands just over *threshold* - a near miss (#1241).

    Factor from ``NEXUS_NEAR_MISS_FACTOR`` (default 1.5); 0 or invalid off.
    """
    if factor is None:
        try:
            factor = float(os.getenv("NEXUS_NEAR_MISS_FACTOR", "1.5"))
        except ValueError:
            factor = 0.0
    return factor > 0 and threshold > 0 and threshold < lines <= threshold * factor
