"""#908 (part 1): read-only CLI counting causes of the last N 'no publishable
changes' failures: one row per experiment plus counts per cause. No writes,
no schema change."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules.no_changes_cause import CAUSES, classify  # noqa: E402
NO_PUBLISHABLE = "no publishable source/test/documentation changes"


def read_events(log_dir: Path, experiment_id: str) -> list[dict]:
    """Parse one experiment's JSONL log; unreadable or malformed lines are skipped."""
    path = log_dir / f"{experiment_id}.jsonl"
    if not path.is_file():
        return []
    events: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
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
    return [(row["id"], classify(row["error"] or "", read_events(log_dir, row["id"]))) for row in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--last", type=int, default=20, help="how many recent failures to read")
    parser.add_argument("--db", type=Path, default=REPO_ROOT / "state" / "agent.db")
    parser.add_argument("--log-dir", type=Path, default=REPO_ROOT / "state" / "experiment-logs")
    args = parser.parse_args(argv)
    if not args.db.is_file():
        parser.error(f"Database does not exist: {args.db}")
    counts = {cause: 0 for cause in CAUSES}
    for experiment_id, cause in collect(args.db, args.log_dir, args.last):
        print(f"{experiment_id}\t{cause}")
        counts[cause] += 1
    print("counts:")
    for cause in CAUSES:
        if counts[cause]:
            print(f"  {cause}: {counts[cause]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
