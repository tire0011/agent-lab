#!/usr/bin/env python3
"""Print the local-draft impact report (#1105, part 2 of #1102).

Usage::

    python scripts/local_draft_report.py --since 2026-08-01 --until 2026-08-15 [--db PATH] [--json]

Opens the run_store SQLite database read-only (``mode=ro``, never created,
never written) and calls :func:`modules.local_draft_impact.measure` over the
half-open window ``[--since, --until)``. The default output is a Markdown
report; ``--json`` prints the same report as JSON instead.

``--since``/``--until`` accept a ``YYYY-MM-DD`` date (midnight UTC) or a full
ISO timestamp. ``--db`` defaults to ``AGENT_DB_PATH`` or
``/var/lib/nexus/agent.db``.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.local_draft_impact import measure, render_markdown  # noqa: E402
from modules.run_store.schema import DEFAULT_DB_PATH  # noqa: E402

EXIT_OK = 0
EXIT_ERROR = 1


def parse_window(value: str) -> str:
    """``--since``/``--until`` value: a YYYY-MM-DD date or an ISO timestamp."""
    text = value.strip()
    try:
        # A bare date means midnight UTC.
        return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc).isoformat()
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text).isoformat()
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected YYYY-MM-DD or an ISO timestamp, got {value!r}"
        ) from None


def connect_read_only(db_path: str) -> sqlite3.Connection:
    """Open the run_store with ``mode=ro``: never created, never written."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    uri = f"{path.resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local_draft_report.py",
        description="Local-draft impact report with a keep/disable/insufficient "
        "verdict (read-only; #1105, part 2 of #1102).",
    )
    parser.add_argument(
        "--since",
        required=True,
        type=parse_window,
        help="Window start (YYYY-MM-DD or ISO timestamp, inclusive)",
    )
    parser.add_argument(
        "--until",
        required=True,
        type=parse_window,
        help="Window end (YYYY-MM-DD or ISO timestamp, exclusive)",
    )
    parser.add_argument(
        "--db",
        default=DEFAULT_DB_PATH,
        help=f"Path to the run_store database (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the report as JSON instead of Markdown",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        conn = connect_read_only(args.db)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ERROR
    try:
        report = measure(conn, args.since, args.until)
    except sqlite3.Error as exc:
        print(f"database error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        conn.close()
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(render_markdown(report))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
