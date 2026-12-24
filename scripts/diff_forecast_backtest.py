#!/usr/bin/env python3
"""#1214 (part B of #1184): read-only backtest of forecast_diff_lines (#1213).

For every finished experiment of the last ``--days`` days with a stored
numstat size, rebuild the forecast the planner could have made when the
experiment was created: the issue body from the experiment payload
(``goal`` = ``GitHub Issue #N: title`` heading + body; no issue-body cache
table exists), the history from every sized finished experiment that ended
before this one was created (files parsed from ``diff_text``, lines =
``diff_added + diff_removed``). Prints forecasts above/below the threshold
(300 changed lines) vs the real sizes, plus precision, recall and the
median absolute error. Decision rule for part C: precision >= 0.7 at
recall >= 0.4. The DB is opened read-only (``mode=ro``), defaulting to the
NEXUS_PROD_DB_SNAPSHOT copy; nothing writes to the DB or GitHub.
Exit 0 = computed, 2 = usage error, 1 = DB error.
"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.review_size_stats import forecast_diff_lines  # noqa: E402

PROD_DB_SNAPSHOT_ENV = "NEXUS_PROD_DB_SNAPSHOT"
DEFAULT_DAYS = 30
DEFAULT_THRESHOLD = 300
DECISION_PRECISION = 0.7
DECISION_RECALL = 0.4

_GOAL_HEADING_RE = re.compile(r"^GitHub Issue #\d+:[^\n]*(\n|$)")
_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+) b/.+$")


def connect_read_only(db_path: str) -> sqlite3.Connection:
    """Open the run_store with ``mode=ro``: never created, never written."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def issue_body_of(goal: Any) -> str:
    """The issue body inside a goal: all after the ``GitHub Issue #N: title``
    heading line; other goals are used as-is."""
    text = str(goal or "")
    match = _GOAL_HEADING_RE.match(text)
    return text[match.end():] if match else text


def diff_files_of(diff_text: Any) -> list[str]:
    """The changed file paths of a stored diff (``diff --git a/x b/y`` lines)."""
    return [
        match.group(1)
        for line in str(diff_text or "").splitlines()
        if (match := _DIFF_GIT_RE.match(line))
    ]


def _parse_ts(value: Any) -> datetime | None:
    try:
        ts = datetime.fromisoformat(str(value))
        if ts.tzinfo is None:
            return ts.replace(tzinfo=timezone.utc)
        return ts.astimezone(timezone.utc)
    except ValueError:
        return None


def load_sized_finished(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Every finished experiment with a stored numstat size, oldest first."""
    try:
        rows = conn.execute(
            "SELECT id, goal, created_at, ended_at, diff_added, diff_removed, diff_text "
            "FROM experiments WHERE ended_at IS NOT NULL "
            "AND diff_added IS NOT NULL AND diff_removed IS NOT NULL"
        ).fetchall()
    except sqlite3.OperationalError as exc:
        if str(exc).startswith(("no such column:", "no such table: experiments")):
            return []  # legacy schema
        raise
    experiments = []
    for row in rows:
        created, ended = _parse_ts(row[2]), _parse_ts(row[3])
        if created is None or ended is None:
            continue  # unparseable timestamps cannot be placed in a history
        experiments.append({
            "id": str(row[0]), "body": issue_body_of(row[1]),
            "created_at": created, "ended_at": ended,
            "files": diff_files_of(row[6]), "lines": int(row[4]) + int(row[5]),
        })
    experiments.sort(key=lambda exp: exp["ended_at"])
    return experiments


def backtest(db: Any, days: int = DEFAULT_DAYS, threshold: int = DEFAULT_THRESHOLD,
             *, now: datetime | None = None) -> dict[str, Any]:
    """Forecast vs real changed lines over the last *days* days. *db* is a path
    (opened read-only) or an open connection; each target's history is only
    what ended before the target was created. ``above`` = strictly over
    *threshold*, like the pre-review guard.
    """
    days = max(1, int(days))
    now = now or datetime.now(timezone.utc)
    since = now - timedelta(days=days)
    if isinstance(db, sqlite3.Connection):
        conn, owned = db, False
    else:
        conn, owned = connect_read_only(str(db)), True
    try:
        experiments = load_sized_finished(conn)
    finally:
        if owned:
            conn.close()
    tp = fp = fn = tn = 0
    errors: list[int] = []
    targets = 0
    for exp in experiments:
        if exp["ended_at"] < since:
            continue
        targets += 1
        history = [
            (other["files"], other["lines"])
            for other in experiments
            if other["ended_at"] < exp["created_at"]
        ]
        forecast = forecast_diff_lines(exp["body"], history).lines
        real = exp["lines"]
        errors.append(abs(forecast - real))
        if forecast > threshold:
            if real > threshold:
                tp += 1
            else:
                fp += 1
        elif real > threshold:
            fn += 1
        else:
            tn += 1
    forecast_above, real_above = tp + fp, tp + fn
    precision = tp / forecast_above if forecast_above else None
    recall = tp / real_above if real_above else None
    return {
        "days": days, "since": since.isoformat(), "until": now.isoformat(),
        "threshold": threshold, "experiments": targets,
        "forecast_above": forecast_above, "forecast_below": fn + tn,
        "real_above": real_above, "real_below": fp + tn,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall,
        "median_abs_error": median(errors) if errors else None,
        "decision_met": bool(
            precision is not None and recall is not None
            and precision >= DECISION_PRECISION and recall >= DECISION_RECALL
        ),
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_markdown(report: dict[str, Any]) -> str:
    threshold = report["threshold"]
    verdict = ("MET - part C of #1184 may start." if report["decision_met"]
               else "NOT MET - the forecast is not good enough; part C must not start.")
    return "\n".join([
        f"diff forecast backtest (#1214, part B of #1184): {report['experiments']} "
        f"finished experiments with a stored diff size, window {report['since'][:10]} "
        f".. {report['until'][:10]}, threshold {threshold} changed lines.",
        "",
        f"| forecast \\ real | above {threshold} | below {threshold} |",
        "| --- | --- | --- |",
        f"| above {threshold} | {report['tp']} (TP) | {report['fp']} (FP) |",
        f"| below {threshold} | {report['fn']} (FN) | {report['tn']} (TN) |",
        "",
        f"forecasts above {threshold}: {report['forecast_above']}, below: {report['forecast_below']}; "
        f"real above: {report['real_above']}, below: {report['real_below']}.",
        f"precision: {_fmt(report['precision'])} (TP / (TP + FP))",
        f"recall: {_fmt(report['recall'])} (TP / (TP + FN))",
        f"median absolute error: {_fmt(report['median_abs_error'])} lines",
        "",
        f"decision rule (precision >= {DECISION_PRECISION} at recall >= "
        f"{DECISION_RECALL}): {verdict}",
    ])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="diff_forecast_backtest.py",
        description="Read-only backtest of forecast_diff_lines (#1213) on the "
        "run_store: forecast vs real changed lines over a trailing window (#1214).",
    )
    parser.add_argument("--db", default=None,
                        help="run_store SQLite path, opened read-only (default: "
                        "NEXUS_PROD_DB_SNAPSHOT or AGENT_DB_PATH)")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS,
                        help="trailing window in days (default: %(default)s)")
    args = parser.parse_args(argv)
    db_path = args.db or os.environ.get(PROD_DB_SNAPSHOT_ENV) or os.environ.get(
        "AGENT_DB_PATH")
    if not db_path:
        print(f"error: no database path: pass --db or set {PROD_DB_SNAPSHOT_ENV} or AGENT_DB_PATH",
              file=sys.stderr)
        return 2
    try:
        report = backtest(db_path, days=args.days)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except sqlite3.Error as exc:
        print(f"error: cannot read database {db_path}: {exc}", file=sys.stderr)
        return 1
    print(format_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
