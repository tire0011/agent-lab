"""Diff size of verified experiments next to their review verdict (#821).

Verification stores ``diff_files``, ``diff_added`` and ``diff_removed`` on the
experiment row (``git diff --numstat <base>``, free). This module reads them
back:

- :func:`parse_numstat` turns numstat output into the three numbers;
- :func:`size_vs_verdict` groups finished experiments by changed lines and
  reports, per bucket, how many merged, were blocked by the review or ended
  ``needs_review``;
- :func:`split_guard_applies` is the planner-side rule: two review-blocked
  attempts that were both large are not retried a third time but split;
- :func:`forecast_diff_lines` (#1184) estimates an issue's diff lines from
  its body and earlier experiments *before* a paid start, so a start that
  could not pass the size limit never happens;
- :func:`backfill_diff_sizes` fills the numbers for older rows from branches
  that still exist.

Nothing here writes to GitHub.
"""

from __future__ import annotations

import os
import re
import sqlite3
import statistics
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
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


def pre_review_diff_too_large_reason(lines: int, threshold: int) -> str:
    """The needs_review reason when a verified diff is over the threshold (#1178)."""
    return f"{PRE_REVIEW_TOO_LARGE_PREFIX} {lines} lines > {threshold}; split the issue"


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


def measure_review_diff(worktree_path: str, base_sha: str, *, timeout: int = 60) -> DiffSize:
    """Count the review diff of *worktree_path* with :func:`parse_numstat`.

    Raises (``subprocess`` or ``OSError``) when git cannot measure it; the
    caller decides - the pre-review guard never treats that as "small".
    """
    proc = subprocess.run(
        ["git", "-C", str(worktree_path), *review_diff_numstat_args(base_sha)],
        capture_output=True, text=True, timeout=timeout, check=True,
    )
    return parse_numstat(proc.stdout or "")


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
    size never reaches the paid review.
    """
    threshold = pre_review_max_diff_lines() if threshold is None else threshold
    if threshold <= 0:
        return PreReviewCheck(threshold, None, None)
    measure = measure or measure_review_diff
    last_error = ""
    for _ in range(PRE_REVIEW_MEASURE_ATTEMPTS):
        try:
            size = measure(worktree_path, base_sha)
        except Exception as exc:  # noqa: BLE001 - every failure is reported, never "small"
            last_error = f"{type(exc).__name__}: {exc}".strip()
            continue
        if size.lines > threshold:
            return PreReviewCheck(threshold, size, pre_review_diff_too_large_reason(size.lines, threshold))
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


# ---------------------------------------------------------------------------
# #1184: size forecast before a paid start.
#
# The #1178 guard only acts after the paid worker has written the code. The
# forecast below estimates the diff lines of an issue from its body and from
# earlier experiments *before* the start, deterministically and without a
# model, so a start that could not pass the size limit never happens. The
# gate is on only after a backtest (scripts/diff_forecast_backtest.py)
# measured a precision of at least FORECAST_GATE_MIN_PRECISION, so few small
# issues get split for no reason.
# ---------------------------------------------------------------------------

FORECAST_GATE_PRECISION_ENV = "NEXUS_FORECAST_GATE_PRECISION"
FORECAST_GATE_MIN_PRECISION = 0.7

# Heuristic line allowances of the forecast when no earlier experiment touched
# the same named files. Calibrated by the backtest, not by a model.
_FORECAST_BASE_LINES = 40
_FORECAST_LINES_PER_ITEM = 60
_FORECAST_LINES_PER_FILE = 40
_FORECAST_LINES_PER_FUNCTION = 25

# A named file: a path with at least one slash and an extension, or a bare
# filename with a known code/markup extension. "e.g.", "1.2" and "v2.0" do not
# match (the extension must start with a letter); a sentence-ending period
# after the name does not hide it, but a longer dotted name is not cut short.
_FILE_TOKEN_RE = re.compile(
    r"(?<![\w/.-])(?:[\w.-]+/)+[\w.-]+\.[A-Za-z][A-Za-z0-9]{0,9}(?![\w/-]|\.\w)"
    r"|(?<![\w/.-])[\w-]+\.(?:py|pyi|ts|tsx|js|jsx|json|md|yml|yaml|toml|sql|sh|bash|css|html|go|rs|java|rb|php|c|h|cpp|hpp|txt|cfg|ini|xml)(?![\w/-]|\.\w)"
)
# A named function: a declaration ("def foo", "function foo"), a snake_case
# call ("forecast_diff_lines(") or an empty-parens call ("foo()"). English
# prose like "fix (the bug)" matches none of these.
_FUNCTION_TOKEN_RE = re.compile(
    r"\b(?:def|function|fn|func|sub)\s+([A-Za-z_]\w*)"
    r"|\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\s*\("
    r"|\b([A-Za-z_]\w*)\(\s*\)"
)
# A separate change item: a bullet line or an "and also" clause.
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+\S", re.M)
_AND_ALSO_RE = re.compile(r"\band also\b", re.I)
# Explicit size caps in the body. The first pattern is the test-line cap
# ("tests kept to 120 lines"); the others bound the whole change.
_TEST_CAP_RE = re.compile(r"\btests?\b[^.\n]{0,60}?\b(\d+)\s*lines?\b", re.I)
_SIZE_CAP_RES = (
    _TEST_CAP_RE,
    re.compile(r"\b(?:diff|patch|changes?|pull request|PR)\b[^.\n]{0,60}?\b(\d+)\s*lines?\b", re.I),
    re.compile(
        r"\b(?:under|below|at most|max(?:imum)?|no more than|less than|up to|within|"
        r"cap(?:ped)?(?:\s+at)?|limit(?:ed)?\s+to|keep(?:ing)?(?:\s+it)?\s+to)\s*"
        r"(?:to\s+)?(\d+)\s*lines?\b",
        re.I,
    ),
)
# The stored patch names each touched file in a "diff --git a/x b/y" header.
_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/", re.M)


@dataclass(frozen=True, slots=True)
class SizeFeatures:
    """The forecast features extracted from an issue body (#1184)."""

    files: tuple[str, ...]
    functions: tuple[str, ...]
    items: int
    test_cap: int | None


@dataclass(frozen=True, slots=True)
class Forecast:
    """The estimated changed lines of an issue and why (#1184)."""

    lines: int
    basis: str


def _distinct(matches: Iterable[str]) -> tuple[str, ...]:
    seen: list[str] = []
    for match in matches:
        if match not in seen:
            seen.append(match)
    return tuple(seen)


def extract_size_features(issue_body: Any) -> SizeFeatures:
    """The forecast features of an issue body: named files and functions, the
    number of separate change items (bullets and 'and also' clauses), and an
    explicit test-line cap ("tests kept to 120 lines"). Pure and deterministic.
    """
    body = str(issue_body or "")
    files = _distinct(match.group(0) for match in _FILE_TOKEN_RE.finditer(body))
    functions = _distinct(
        next(group for group in match.groups() if group)
        for match in _FUNCTION_TOKEN_RE.finditer(body)
    )
    items = len(_BULLET_RE.findall(body)) + len(_AND_ALSO_RE.findall(body))
    cap = _TEST_CAP_RE.search(body)
    return SizeFeatures(
        files=files,
        functions=functions,
        items=items,
        test_cap=int(cap.group(1)) if cap else None,
    )


def explicit_size_cap(issue_body: Any) -> int | None:
    """The smallest explicit line cap the body states, or ``None``.

    Covers test-line caps ("tests kept to 120 lines"), diff caps ("keep the
    diff under 200 lines") and plain bounds ("at most 300 lines"). An issue
    with an explicit cap is never blocked by the forecast gate (#1184): its
    author already bounded the work.
    """
    body = str(issue_body or "")
    caps = [int(match.group(1)) for pattern in _SIZE_CAP_RES for match in pattern.finditer(body)]
    return min(caps) if caps else None


def _history_entry(entry: Any) -> tuple[Iterable[str], int | None]:
    """Normalize one history entry: a ``{"files", "lines"}`` mapping or a
    ``(files, lines)`` pair."""
    if isinstance(entry, dict):
        files, lines = entry.get("files"), entry.get("lines")
    else:
        try:
            files, lines = entry
        except (TypeError, ValueError):
            return (), None
    try:
        lines = int(lines) if lines is not None else None
    except (TypeError, ValueError):
        lines = None
    return files or (), lines


def forecast_diff_lines(issue_body: Any, history: Iterable[Any] | None) -> Forecast:
    """Estimate the changed lines an issue's diff will have, before any start.

    Pure and deterministic; calls no model. *history* holds earlier
    experiments as ``{"files": [...], "lines": n}`` mappings (or
    ``(files, lines)`` pairs), newest last or first - the order does not
    matter. When earlier experiments touched one of the files the body names,
    the forecast is the median of their stored changed lines; otherwise it is
    a heuristic from the body's features (change items, named files, named
    functions). An explicit size cap in the body bounds the estimate.
    """
    features = extract_size_features(issue_body)
    named = set(features.files)
    matching: list[int] = []
    shared: set[str] = set()
    for entry in history or ():
        files, lines = _history_entry(entry)
        if lines is None or not named:
            continue
        touched = {str(f) for f in files}
        overlap = named & touched
        if overlap:
            matching.append(lines)
            shared |= overlap
    if matching:
        lines = int(statistics.median(matching))
        basis = (
            f"median changed lines of {len(matching)} earlier experiment(s) touching the same "
            f"named file(s): {', '.join(sorted(shared))}"
        )
    else:
        lines = (
            _FORECAST_BASE_LINES
            + _FORECAST_LINES_PER_ITEM * features.items
            + _FORECAST_LINES_PER_FILE * len(features.files)
            + _FORECAST_LINES_PER_FUNCTION * len(features.functions)
        )
        basis = (
            f"heuristic from the body: {features.items} change item(s), "
            f"{len(features.files)} named file(s), {len(features.functions)} named function(s)"
        )
    cap = explicit_size_cap(issue_body)
    if cap is not None:
        # The per-item allowance is what usually balloons (each item drags
        # code and tests along); an explicit cap bounds that growth, so the
        # estimate drops the item term and keeps the structural terms.
        bounded = (
            cap
            + _FORECAST_BASE_LINES
            + _FORECAST_LINES_PER_FILE * len(features.files)
            + _FORECAST_LINES_PER_FUNCTION * len(features.functions)
        )
        if bounded < lines:
            lines = bounded
            basis += f"; bounded by the explicit cap of {cap} lines in the body"
    return Forecast(lines=max(0, lines), basis=basis)


def forecast_split_reason(lines: int, threshold: int | None = None) -> str:
    """The split-required reason when the forecast exceeds the threshold (#1184)."""
    threshold = split_diff_lines() if threshold is None else threshold
    return f"forecast {lines} lines > {threshold} before start"


def forecast_gate_enabled() -> bool:
    """Whether the pre-start forecast gate is on (#1184).

    On only when the backtest measured a precision of at least
    ``FORECAST_GATE_MIN_PRECISION``; the measured precision is set through
    ``NEXUS_FORECAST_GATE_PRECISION``. Unset or below the minimum: off.
    """
    raw = os.environ.get(FORECAST_GATE_PRECISION_ENV, "").strip()
    if not raw:
        return False
    try:
        return float(raw) >= FORECAST_GATE_MIN_PRECISION
    except ValueError:
        return False


def diff_text_files(diff_text: Any) -> tuple[str, ...]:
    """The paths a stored diff patch touched, from its ``diff --git`` headers."""
    return _distinct(match.group(1) for match in _DIFF_GIT_RE.finditer(str(diff_text or "")))


def file_size_history(db: Any, *, limit: int = 500) -> list[dict[str, Any]]:
    """Finished, sized experiments with the files their stored diff touched.

    Read-only. Each entry is ``{"id", "files", "lines", "ended_at"}``: the
    files come from the stored patch (``diff_text``), the changed lines from
    the stored numstat size (#821). Newest first, at most *limit* rows; rows
    without a stored patch or size are left out.
    """
    conn, owned = _connect(db)
    try:
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT id, diff_text, diff_added, diff_removed, ended_at FROM experiments "
                "WHERE ended_at IS NOT NULL AND diff_added IS NOT NULL AND diff_removed IS NOT NULL "
                "AND COALESCE(diff_text, '') != '' "
                "ORDER BY ended_at DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    finally:
        if owned:
            conn.close()
    history: list[dict[str, Any]] = []
    for row in rows:
        files = diff_text_files(row["diff_text"])
        if not files:
            continue
        history.append({
            "id": str(row["id"]),
            "files": files,
            "lines": int(row["diff_added"]) + int(row["diff_removed"]),
            "ended_at": str(row["ended_at"] or ""),
        })
    return history
