#!/usr/bin/env python3
"""Read-only issue forecast backtest for #1226."""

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

from modules.review_size_stats import CAP_GROUPS, backtest, line_cap_stats  # noqa: E402

DECISION_PRECISION = 0.7
DECISION_RECALL = 0.4

_GOAL_HEADING_RE = re.compile(r"^GitHub Issue #(\d+):[^\n]*(\n|$)")


def connect_read_only(db_path: str) -> sqlite3.Connection:
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def issue_body_of(goal: Any) -> str:
    text = str(goal or "")
    match = _GOAL_HEADING_RE.match(text)
    return text[match.end():].strip() if match else ""


def _parse_ts(value: Any) -> datetime | None:
    try:
        ts = datetime.fromisoformat(str(value))
        return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
    except ValueError:
        return None


def load_rows(
    conn: sqlite3.Connection, days: int, *, now: datetime | None = None,
) -> tuple[list[tuple[str, datetime, str, int]], dict[str, int]]:
    """Return the usable rows plus how many rows were excluded, by reason (#1233).

    Each row is ``(issue_number, ended_at, body, changed_lines)`` (#1319).
    ``excluded`` splits into ``ended_at`` (unparseable or outside the trailing
    window) and ``no_heading`` (goal without a conforming "GitHub Issue #N:"
    heading, so no issue body), so "rows: 0" can be told apart from "all rows
    filtered". A row failing both checks counts under ``ended_at`` only.
    """
    since = (now or datetime.now(timezone.utc)) - timedelta(days=max(1, int(days)))
    cursor = conn.execute(
        "SELECT id, ended_at, goal, diff_added, diff_removed FROM experiments "
        "WHERE ended_at IS NOT NULL AND diff_added IS NOT NULL AND diff_removed IS NOT NULL"
    )
    rows = []
    excluded = {"ended_at": 0, "no_heading": 0}
    for row in cursor:
        ended = _parse_ts(row[1])
        if ended is None or ended < since:
            excluded["ended_at"] += 1
            continue
        body = issue_body_of(row[2])
        if not body:
            excluded["no_heading"] += 1
            continue
        heading = _GOAL_HEADING_RE.match(str(row[2] or ""))
        rows.append((heading.group(1) if heading else str(row[0]), ended, body,
                     int(row[3]) + int(row[4])))
    return rows, excluded


def format_markdown(report: dict[str, Any]) -> str:
    def _fmt(value):
        return "n/a" if value is None else f"{value:.3f}"
    threshold = report["threshold"]
    excluded = report.get("excluded") or {}
    no_heading = excluded.get("no_heading", 0)
    ended_at = excluded.get("ended_at", 0)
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
        f"excluded: {no_heading + ended_at} "
        f"(no issue heading: {no_heading}, unparseable/out-of-window ended_at: {ended_at})",
        f"precision: {_fmt(report['precision'])} (TP / (TP + FP))",
        f"recall: {_fmt(report['recall'])} (TP / (TP + FN))",
        f"median absolute error: {_fmt(report['median_abs_error'])} lines",
        "",
        f"decision (precision >= {DECISION_PRECISION} and recall >= {DECISION_RECALL}): {verdict}",
    ])


def format_cap_markdown(report: dict[str, Any]) -> str:
    """The --by-cap report as two Markdown tables, per issue and per experiment (#1319)."""
    threshold = report["threshold"]
    header = (f"| group | experiments | issues | median lines | share over {threshold} "
              "| within stated cap |")

    def _fmt(value: Any, spec: str) -> str:
        return "n/a" if value is None else format(value, spec)

    tables = []
    for view, title in (("per_issue", "Per issue (first sized experiment only)"),
                        ("per_experiment", "Per experiment (all rows)")):
        lines = [f"**{title}**", "", header, "| --- | --- | --- | --- | --- | --- |"]
        for group in CAP_GROUPS:
            stats = report[view][group]
            within = stats["within_cap"]
            within_text = f"{within[0]}/{within[1]}" if within else "n/a"
            lines.append(
                f"| {group} | {stats['experiments']} | {stats['issues']} | "
                f"{_fmt(stats['median'], 'g')} | {_fmt(stats['over_share'], '.3f')} | "
                f"{within_text} |"
            )
        tables.append("\n".join(lines))
    return "\n\n".join(tables)


def cap_verdict(report: dict[str, Any]) -> str:
    """The #1319 decision rule, fixed before measuring, over the per-issue view."""
    stats = report["per_issue"]
    if stats["whole_diff_cap"]["issues"] < 15 or stats["no_cap"]["issues"] < 15:
        return "not decided (fewer than 15 different issues in a group)"
    gap = stats["no_cap"]["over_share"] - stats["whole_diff_cap"]["over_share"]
    verdict = "PASS" if gap >= 0.20 else "FAIL"
    return f"{verdict} (share over 300 lower by {gap:.3f}; rule: >= 0.200)"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="diff_forecast_backtest.py",
        description="Read-only backtest of forecast_diff_lines on the experiments DB (#1214).",
    )
    parser.add_argument("--db", default=None,
                        help="SQLite path, opened read-only (default: NEXUS_PROD_DB_SNAPSHOT "
                             "or AGENT_DB_PATH)")
    parser.add_argument("--days", type=int, default=30,
                        help="trailing window in days (default: %(default)s)")
    parser.add_argument("--by-cap", action="store_true",
                        help="group sized experiments by the issue's stated line cap (#1319)")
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
            rows, excluded = load_rows(conn, args.days)
        finally:
            conn.close()
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except sqlite3.Error as exc:
        print(f"error: cannot read database {db_path}: {exc}", file=sys.stderr)
        return 1
    if args.by_cap:
        report = line_cap_stats(rows)
        print(format_cap_markdown(report))
        print(f"rows: {len(rows)}, threshold: {report['threshold']} changed lines")
        print(f"excluded: {sum(excluded.values())} {excluded}")
        print(f"decision rule (fixed before measuring): {cap_verdict(report)}")
        return 0
    report = backtest(rows)
    report["excluded"] = excluded
    print(format_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
