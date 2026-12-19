"""Local-draft impact report CLI, part B of #1105 (#1110).

Usage::

    python scripts/local_draft_report.py --since 2026-08-01T00:00:00+00:00 \
        --until 2026-08-15T00:00:00+00:00 [--db PATH] [--json]

The script opens the run_store SQLite database read-only (a ``file:...?mode=ro``
URI with ``uri=True``: never created, never written) and calls
:func:`modules.local_draft_impact.measure` (part A, #1109) over the half-open
window ``[--since, --until)``. It prints the report either as a Markdown table
(one row per arm: n, retries, median implementing->verifying seconds,
first-try and attempt merge shares) followed by the ``applied_tests_pass``
rate of all finished drafts and the keep/disable/insufficient verdict, or as
JSON (``Report.to_dict()``) with ``--json``.

The exit code is 0 for every successfully computed report, including an
``insufficient`` verdict - the verdict is data, not a failure. A missing
database file exits with code 2 and a clear error; an unparseable
``--since``/``--until`` is rejected by argparse with code 2 as well.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.local_draft_impact import Report, measure  # noqa: E402
from modules.run_store.schema import DEFAULT_DB_PATH  # noqa: E402

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2


def connect_read_only(db_path: str) -> sqlite3.Connection:
    """Open the run_store with ``mode=ro``: never created, never written.

    The URI is built with :meth:`Path.as_uri` so a path containing ``?`` or
    ``#`` cannot truncate the ``mode=ro`` query. A missing file raises
    :class:`FileNotFoundError` instead of being created empty.
    """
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


def _fmt_seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _fmt_share(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def format_markdown(report: Report) -> str:
    """The report as a Markdown table: one row per arm, then the totals."""
    lines = [
        f"window: {report.since} .. {report.until}",
        "",
        "| arm | n | retries | median s | first_try_merge_share "
        "| attempt_merge_share |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, arm in (("draft", report.draft), ("no_draft", report.no_draft)):
        lines.append(
            f"| {name} | {arm.n} | {arm.retries} "
            f"| {_fmt_seconds(arm.median_implementing_to_verifying_seconds)} "
            f"| {_fmt_share(arm.first_try_merge_share)} "
            f"| {_fmt_share(arm.attempt_merge_share)} |"
        )
    lines.append("")
    share = report.applied_tests_pass_share
    passed = f"{report.applied_tests_pass}/{report.finished_drafts}"
    lines.append(
        f"applied_tests_pass: {passed} "
        + (f"(share {_fmt_share(share)})" if share is not None else "(no finished drafts)")
    )
    lines.append(f"verdict: {report.verdict}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local_draft_report.py",
        description="Print the local-draft impact report of the run_store "
        "as Markdown or JSON (read-only; #1110, part B of #1105).",
    )
    parser.add_argument(
        "--db",
        default=DEFAULT_DB_PATH,
        help=f"run_store SQLite path (default: AGENT_DB_PATH or {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--since",
        required=True,
        type=iso_timestamp,
        metavar="ISO_TIMESTAMP",
        help="start of the measurement window (inclusive)",
    )
    parser.add_argument(
        "--until",
        required=True,
        type=iso_timestamp,
        metavar="ISO_TIMESTAMP",
        help="end of the measurement window (exclusive)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the report as JSON instead of a Markdown table",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        conn = connect_read_only(args.db)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except sqlite3.Error as exc:
        print(f"error: cannot open database {args.db}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    try:
        report = measure(conn, args.since, args.until)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except sqlite3.Error as exc:
        print(f"error: cannot read database {args.db}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        conn.close()
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_markdown(report))
    # Every computed report exits 0, including an "insufficient" verdict:
    # the verdict is the measurement's result, not a failure of the script.
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
