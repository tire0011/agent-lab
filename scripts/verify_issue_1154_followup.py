#!/usr/bin/env python3
"""Post-merge measurement for issue #1154 (review follow-up for #1138).

Run on the production VM as the Nexus user. Measures, over a trailing
seven-day window ending now:

1. The share of ``local_drafts`` rows created in the window whose outcome
   reached ``applied_tests_*`` (``applied_tests_pass`` or
   ``applied_tests_fail`` - a patch with a test verdict), with the per-outcome
   breakdown.
2. The ``local_draft_handovers`` count (all time and within the window).

The report is printed as JSON (``--json``) or Markdown (default) and can be
posted as a comment on #1102. Real Nexus data is read only through the
NEXUS_PROD_DB_SNAPSHOT copy, opened read-only; the live database is never
opened. Nothing here tunes, restarts or reconfigures the live llama-server
(#987).

Exit code 0 = measurement computed, 2 = usage error (missing database,
bad timestamp), 1 = unexpected database error.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.local_draft_impact import DraftFunnelReport, measure_draft_funnel  # noqa: E402

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

PROD_DB_SNAPSHOT_ENV = "NEXUS_PROD_DB_SNAPSHOT"
DEFAULT_WINDOW_DAYS = 7


def connect_read_only(db_path: str) -> sqlite3.Connection:
    """Open the run_store with ``mode=ro``: never created, never written."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    uri = path.resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def iso_timestamp(value: str) -> str:
    """``--since``/``--until`` value: an ISO timestamp (a trailing Z is ok)."""
    text = value.strip()
    candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        datetime.fromisoformat(candidate)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected an ISO timestamp, got {value!r}"
        ) from None
    return value


def _fmt_share(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def format_markdown(report: DraftFunnelReport) -> str:
    """The funnel report as a Markdown summary for a GitHub comment."""
    lines = [
        f"window: {report.since} .. {report.until}",
        "",
        f"drafts created in window: {report.drafts_total}",
        f"drafts reaching applied_tests_*: {report.drafts_applied_tests} "
        f"(share {_fmt_share(report.applied_tests_share)})",
        f"local_draft_handovers total: {report.handovers_total}",
        f"local_draft_handovers in window: {report.handovers_in_window}",
        "",
        "outcome breakdown (window):",
    ]
    for outcome, count in sorted(report.outcome_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {outcome}: {count}")
    if not report.outcome_counts:
        lines.append("- (no drafts in window)")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify_issue_1154_followup.py",
        description="Measure the 7-day draft funnel (applied_tests_* share, "
        "local_draft_handovers count) on the production run_store "
        "(read-only; #1154).",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="run_store SQLite path (default: NEXUS_PROD_DB_SNAPSHOT or "
        "AGENT_DB_PATH)",
    )
    parser.add_argument(
        "--since",
        default=None,
        type=iso_timestamp,
        metavar="ISO_TIMESTAMP",
        help="start of the measurement window (inclusive); default: "
        "now minus --days",
    )
    parser.add_argument(
        "--until",
        default=None,
        type=iso_timestamp,
        metavar="ISO_TIMESTAMP",
        help="end of the measurement window (exclusive); default: now",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_WINDOW_DAYS,
        help="trailing window length in days when --since is omitted "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the report as JSON instead of Markdown",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    db_path = args.db or os.environ.get(PROD_DB_SNAPSHOT_ENV) or os.environ.get(
        "AGENT_DB_PATH"
    )
    if not db_path:
        print(
            f"error: no database path: pass --db or set {PROD_DB_SNAPSHOT_ENV} "
            "or AGENT_DB_PATH",
            file=sys.stderr,
        )
        return EXIT_USAGE

    now = datetime.now(timezone.utc)
    until = args.until or now.isoformat()
    since = args.since or (now - timedelta(days=args.days)).isoformat()

    try:
        conn = connect_read_only(db_path)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except sqlite3.Error as exc:
        print(f"error: cannot open database {db_path}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    try:
        report = measure_draft_funnel(conn, since, until)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except sqlite3.Error as exc:
        print(f"error: cannot read database {db_path}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        conn.close()

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_markdown(report))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
