"""#908 (part 1): read-only CLI counting causes of the last N 'no publishable
changes' failures: one row per experiment plus counts per cause. No writes,
no schema change.

#909 (part 2): when the stored error carries a ``no_changes_cause=<cause>``
token (recorded by the experiment service when the run ended), that token is
preferred and the error is not re-classified.

#923: ``--share START:END`` reports the share of 'no publishable changes'
among the experiments *finished* (``ended_at``) inside [START, END); both
counts come from one conditional-aggregation SELECT."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.no_changes_cause import (  # noqa: E402
    CAUSES,
    NO_CHANGES_CAUSE_TOKEN,
    NO_PUBLISHABLE,
    classify,
)

_TOKEN_RE = re.compile(re.escape(NO_CHANGES_CAUSE_TOKEN) + r"([a-z_]+)")

# START:END where each side is an ISO date/datetime (which itself contains
# colons), so the pair is matched structurally rather than split on every ':'.
_WINDOW_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?)"
    r":(\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?)$"
)


def no_changes_share(db_path: Path, start: str, end: str) -> tuple[int, int] | None:
    """``(no_changes, finished)`` for experiments with ``ended_at`` in
    [start, end). Both counts come from a single conditional-aggregation
    SELECT, so they share one read snapshot. Returns None when no experiment
    finished inside the window (0 / 0)."""
    uri = db_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        row = conn.execute(
            "SELECT SUM(CASE WHEN COALESCE(error, '') LIKE ? THEN 1 ELSE 0 END), COUNT(*) "
            "FROM experiments "
            "WHERE ended_at IS NOT NULL AND ended_at >= ? AND ended_at < ?",
            (f"%{NO_PUBLISHABLE}%", start, end),
        ).fetchone()
    no_changes, finished = row
    if not finished:
        return None
    return no_changes, finished


def cause_from_error_token(error: str) -> str | None:
    """The recorded ``no_changes_cause=<cause>`` token of an error, if valid."""
    match = _TOKEN_RE.search(error)
    if match and match.group(1) in CAUSES:
        return match.group(1)
    return None


def read_events(log_dir: Path, experiment_id: str) -> list[dict]:
    """Parse one experiment's JSONL log; unreadable or malformed lines are skipped."""
    path = log_dir / f"{experiment_id}.jsonl"
    try:
        lines = path.read_bytes().split(b"\n") if path.is_file() else []
    except OSError:
        return []
    events: list[dict] = []
    for line in lines:
        try:
            event = json.loads(line.decode("utf-8"))
        except (ValueError, RecursionError):
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def collect(db_path: Path, log_dir: Path, last: int) -> list[tuple[str, str]]:
    """Return ``(experiment_id, cause)`` for the last *last* matching experiments."""
    uri = db_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, error FROM experiments "
            "WHERE COALESCE(error, '') LIKE ? ORDER BY created_at DESC, id DESC LIMIT ?",
            (f"%{NO_PUBLISHABLE}%", last),
        ).fetchall()
    results: list[tuple[str, str]] = []
    for row in rows:
        error = row["error"] or ""
        # #909 (part 2): prefer the cause recorded in the error text when the
        # run ended; re-classify only the historical runs without a token.
        cause = cause_from_error_token(error)
        if cause is None:
            cause = classify(error, read_events(log_dir, row["id"]))
        results.append((row["id"], cause))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--last", type=int, default=20, help="how many recent failures to read")
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "state" / "agent.db")
    parser.add_argument("--log-dir", type=Path, default=REPO_ROOT / "state" / "experiment-logs")
    parser.add_argument(
        "--share", action="append", default=[], metavar="START:END",
        help="repeatable: share of 'no publishable changes' among experiments "
        "finished (ended_at) in [START, END); prints n/a when none finished",
    )
    args = parser.parse_args(argv)
    if not args.db.is_file():
        parser.error(f"Database does not exist: {args.db}")
    counts = {cause: 0 for cause in CAUSES}
    for experiment_id, cause in collect(args.db, args.log_dir, args.last):
        print(f"{experiment_id}\t{cause}")
        counts[cause] += 1
    print("counts:")
    for cause in CAUSES:
        print(f"  {cause}: {counts[cause]}")
    for window in args.share:
        match = _WINDOW_RE.match(window)
        if match is None:
            parser.error(f"--share expects START:END ISO timestamps, got: {window}")
        start, end = match.group(1), match.group(2)
        share = no_changes_share(args.db, start, end)
        if share is None:
            print(f"share {start}..{end}: n/a")
        else:
            no_changes, finished = share
            print(f"share {start}..{end}: {no_changes}/{finished} ({no_changes / finished:.1%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
