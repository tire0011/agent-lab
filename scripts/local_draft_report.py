#!/usr/bin/env python3
"""Print the local-draft impact report (#1105, part 2 of #1102) for a window.

Reads the offline SQLite copy named by ``--db`` (default:
``$NEXUS_PROD_DB_SNAPSHOT``) **read-only** (``mode=ro``) - the live database is
never opened, and a missing file is an error, never created. The measurement
itself is :func:`modules.local_draft_impact.measure`; this CLI only opens the
snapshot, calls it, and prints the report.

The window is half-open ``[--since, --until)`` on the experiments' paid-start
timestamps; ``--until`` defaults to now (UTC). The cohort definitions and the
keep/disable/insufficient rule are documented in
``docs/measurements/1102_followup.md``.

Output: ``--format markdown`` prints the Markdown report (what #1106 posts on
the issue), ``--format json`` prints the report as one JSON object,
``--format both`` (default) prints the Markdown followed by the JSON in a
fenced block, so the whole output is still one valid Markdown document.

Exit code 0 = report produced, 1 = failed (bad window, missing snapshot file,
missing experiments table), 2 = incomplete (no snapshot provided at all).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.local_draft_impact import measure, render_markdown  # noqa: E402

PROD_DB_SNAPSHOT_ENV = "NEXUS_PROD_DB_SNAPSHOT"


def open_snapshot(path: str | os.PathLike[str]) -> sqlite3.Connection:
    """Open the snapshot with ``mode=ro``: never created, never written."""
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=10)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", required=True,
                        help="window start, ISO 8601 (inclusive)")
    parser.add_argument("--until", default=None,
                        help="window end, ISO 8601 (exclusive; default: now UTC)")
    parser.add_argument("--db", default=os.environ.get(PROD_DB_SNAPSHOT_ENV),
                        help=f"offline snapshot (default: ${PROD_DB_SNAPSHOT_ENV})")
    parser.add_argument("--format", choices=("both", "markdown", "json"), default="both",
                        help="what to print (default: both)")
    args = parser.parse_args(argv)
    try:
        if not args.db:
            # Documented incomplete status: no snapshot was provided at all.
            print(json.dumps({
                "outcome": "incomplete",
                "reason": f"no snapshot provided: pass --db or set ${PROD_DB_SNAPSHOT_ENV}",
            }, indent=2, sort_keys=True))
            return 2
        snapshot = Path(args.db)
        if not snapshot.is_file():
            raise ValueError(f"snapshot file is missing: {snapshot}")
        until = args.until or datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(open_snapshot(snapshot)) as conn:
            report = measure(conn, args.since, until)
        if args.format in ("both", "markdown"):
            print(render_markdown(report))
        if args.format == "json":
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        elif args.format == "both":
            print("```json")
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
            print("```")
        return 0
    except Exception as exc:  # noqa: BLE001 - a failed measurement is exit 1
        print(json.dumps({"outcome": "failed", "error": f"{type(exc).__name__}: {exc}"}),
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
