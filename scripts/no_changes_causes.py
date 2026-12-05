"""#908 (part 1): read-only CLI counting causes of the last N 'no publishable
changes' failures: one row per experiment plus counts per cause. No writes,
no schema change.

#909 (part 2): when the stored error carries a ``no_changes_cause=<cause>``
token (recorded by the experiment service when the run ended), that token is
preferred and the error is not re-classified.

#910 (part 3): ``--share START END`` additionally prints the share of 'no
changes' runs among all finished (terminal-status) experiments created in the
ISO window ``[START, END)``."""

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

# #910 (part 3): the terminal statuses of the experiment state machine
# (modules/experiment_service/models.py::_TERMINAL_STATUSES), duplicated here
# so this read-only CLI does not import the service package. "Finished" runs
# are exactly the ones with a terminal status.
FINISHED_STATUSES = (
    "rejected",
    "succeeded",
    "failed",
    "timed_out",
    "needs_review",
    "cancelled",
    "interrupted",
    "retired",
)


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


def no_changes_share(db_path: Path, start: str, end: str) -> tuple[int, int, float]:
    """Return ``(no_changes, finished, share)`` for the window ``[start, end)``.

    Windows are ISO timestamp strings compared lexicographically, matching the
    stored ``created_at`` format. ``finished`` counts experiments in a terminal
    status created in the window; ``no_changes`` counts those whose stored error
    marks a 'no publishable changes' run. The share is 0.0 for an empty window.
    """
    uri = db_path.resolve().as_uri() + "?mode=ro"
    placeholders = ",".join("?" for _ in FINISHED_STATUSES)
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        finished = conn.execute(
            f"SELECT COUNT(*) FROM experiments "
            f"WHERE status IN ({placeholders}) AND created_at >= ? AND created_at < ?",
            (*FINISHED_STATUSES, start, end),
        ).fetchone()[0]
        no_changes = conn.execute(
            f"SELECT COUNT(*) FROM experiments "
            f"WHERE status IN ({placeholders}) AND created_at >= ? AND created_at < ? "
            "AND COALESCE(error, '') LIKE ?",
            (*FINISHED_STATUSES, start, end, f"%{NO_PUBLISHABLE}%"),
        ).fetchone()[0]
    return no_changes, finished, (no_changes / finished if finished else 0.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--last", type=int, default=20, help="how many recent failures to read")
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "state" / "agent.db")
    parser.add_argument("--log-dir", type=Path, default=REPO_ROOT / "state" / "experiment-logs")
    parser.add_argument(
        "--share",
        nargs=2,
        action="append",
        default=[],
        metavar=("START", "END"),
        help="ISO window [START, END): also print the 'no changes' share of finished experiments",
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
    for start, end in args.share:
        no_changes, finished, share = no_changes_share(args.db, start, end)
        print(f"share [{start}, {end}): {no_changes}/{finished} = {share:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
