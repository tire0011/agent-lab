#!/usr/bin/env python3
"""#1226 (part 2 of #1214): read-only CLI backtest of forecast_diff_lines.

Opens the experiments DB with ``file:...?mode=ro``, loads finished experiments
with a stored numstat size and an issue body, calls
:func:`modules.review_size_stats.backtest` (part 1, #1225) and prints a
Markdown table plus the decision line for part C (#1215): precision >= 0.7
and recall >= 0.4. A missing table or column exits non-zero with a message on
stderr (#1220 review finding: do not catch every sqlite3.OperationalError).
"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.review_size_stats import backtest  # noqa: E402

DEFAULT_DAYS = 30
DECISION_PRECISION = 0.7
DECISION_RECALL = 0.4

_GOAL_HEADING_RE = re.compile(r"^GitHub Issue #\d+:[^\n]*(\n|$)")


def connect_read_only(db_path: str) -> sqlite3.Connection:
    """Open the DB with ``mode=ro``: never created, never written."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def issue_body_of(goal: Any) -> str:
    """The issue body inside a goal: all after the ``GitHub Issue #N:`` heading."""
    text = str(goal or "")
    match = _GOAL_HEADING_RE.match(text)
    return text[match.end():] if match else text


def _parse_ts(value: Any) -> datetime | None:
    try:
        ts = datetime.fromisoformat(str(value))
        return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
    except ValueError:
        return None


def load_rows(
    conn: sqlite3.Connection, days: int, *, now: datetime | None = None,
) -> list[tuple[str, datetime, str, int]]:
    """Finished experiments of the last *days* days with a stored numstat size.

    Returns ``(id, ended_at, body, real_lines)`` tuples for
    :func:`modules.review_size_stats.backtest`. A missing table or column
    raises sqlite3.OperationalError - it is not caught here (#1220).
    """
    since = (now or datetime.now(timezone.utc)) - timedelta(days=max(1, int(days)))
    cursor = conn.execute(
        "SELECT id, ended_at, goal, diff_added, diff_removed FROM experiments "
        "WHERE ended_at IS NOT NULL AND diff_added IS NOT NULL AND diff_removed IS NOT NULL"
    )
    rows = []
    for row in cursor.fetchall():
        ended = _parse_ts(row[1])
        if ended is None or ended < since:
            continue
        rows.append((str(row[0]), ended, issue_body_of(row[2]), int(row[3]) + int(row[4])))
    return rows


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_markdown(report: dict[str, Any]) -> str:
    """The confusion-matrix table plus the part-C decision line (#1215)."""
    threshold = report["threshold"]
    met = (
        report["precision"] is not None and report["recall"] is not None
        and report["precision"] >= DECISION_PRECISION and report["recall"] >= DECISION_RECALL
    )
    verdict = ("MET - part C (#1215) may start." if met
               else "NOT MET - part C (#1215) must not start.")
    return "\n".join([
        f"| forecast \\ real | above {threshold} | below {threshold} |",
        "| --- | --- | --- |",
        f"| above {threshold} | {report['tp']} (TP) | {report['fp']} (FP) |",
        f"| below {threshold} | {report['fn']} (FN) | {report['tn']} (TN) |",
        "",
        f"rows: {report['rows']}, threshold: {threshold} changed lines",
        f"precision: {_fmt(report['precision'])} (TP / (TP + FP))",
        f"recall: {_fmt(report['recall'])} (TP / (TP + FN))",
        f"median absolute error: {_fmt(report['median_abs_error'])} lines",
        "",
        f"decision (precision >= {DECISION_PRECISION} and recall >= {DECISION_RECALL}): {verdict}",
    ])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="diff_forecast_backtest.py",
        description="Read-only backtest of forecast_diff_lines on the experiments DB (#1214).",
    )
    parser.add_argument("--db", default=None,
                        help="SQLite path, opened read-only (default: NEXUS_PROD_DB_SNAPSHOT "
                             "or AGENT_DB_PATH)")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS,
                        help="trailing window in days (default: %(default)s)")
    args = parser.parse_args(argv)
    db_path = (args.db or os.environ.get("NEXUS_PROD_DB_SNAPSHOT")
               or os.environ.get("AGENT_DB_PATH"))
    if not db_path:
        print("error: pass --db or set NEXUS_PROD_DB_SNAPSHOT or AGENT_DB_PATH",
              file=sys.stderr)
        return 2
    try:
        conn = connect_read_only(db_path)
        try:
            rows = load_rows(conn, args.days)
        finally:
            conn.close()
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except sqlite3.Error as exc:
        print(f"error: cannot read database {db_path}: {exc}", file=sys.stderr)
        return 1
    print(format_markdown(backtest(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
