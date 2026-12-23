"""#1184: backtest of the pre-start diff-size forecast against real diffs.

Read-only: the experiments DB is opened with ``mode=ro`` and never written.
For every finished, sized experiment that was dispatched from a GitHub issue,
the forecast (:func:`modules.review_size_stats.forecast_diff_lines`) is
computed from the issue text stored in ``goal`` and the experiments that
ended *before* it started, then compared with the real stored diff lines.

Prints the precision and recall of "forecast > threshold" against the real
diff lines. The gate (:func:`modules.review_size_stats.forecast_gate_enabled`)
is turned on only when the precision is at least 0.7, so few small issues get
split for no reason.

Usage::

    python scripts/diff_forecast_backtest.py --days 30
    python scripts/diff_forecast_backtest.py --days 30 --db /path/to/agent.db

Without ``--db`` the snapshot named by ``NEXUS_PROD_DB_SNAPSHOT`` is read
when set, otherwise the default run-store path.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modules import review_size_stats as rss  # noqa: E402
from modules.run_store import DEFAULT_DB_PATH  # noqa: E402


def _default_db() -> str:
    return os.environ.get("NEXUS_PROD_DB_SNAPSHOT") or str(DEFAULT_DB_PATH)


def backtest(db_path: str, days: int, threshold: int) -> dict:
    """Confusion matrix of the forecast against the real diff lines.

    Returns a dict with the counts (``tp``, ``fp``, ``fn``, ``tn``), the
    precision and recall of "forecast > threshold", the same for the gate
    decision (which also skips issues with an explicit size cap), and the
    number of targets.
    """
    since = (datetime.now(timezone.utc) - timedelta(days=max(1, days))).isoformat()
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT id, goal, created_at, ended_at, diff_text, diff_added, diff_removed "
                "FROM experiments "
                "WHERE ended_at IS NOT NULL AND diff_added IS NOT NULL AND diff_removed IS NOT NULL "
                "AND COALESCE(diff_text, '') != '' AND COALESCE(goal, '') != '' "
                "ORDER BY ended_at"
            ).fetchall()
        except sqlite3.OperationalError:
            # A pre-#821 database without the stored diff sizes: no targets.
            rows = []
        try:
            linked = {
                str(row["experiment_id"])
                for row in conn.execute(
                    "SELECT experiment_id FROM github_experiment_links"
                ).fetchall()
            }
        except sqlite3.OperationalError:
            linked = set()
    # The history pool: every sized experiment with a stored patch, as
    # {"files", "lines", "ended_at", "created_at"} entries.
    pool = []
    for row in rows:
        files = rss.diff_text_files(row["diff_text"])
        if not files:
            continue
        pool.append({
            "id": str(row["id"]),
            "files": files,
            "lines": int(row["diff_added"]) + int(row["diff_removed"]),
            "ended_at": str(row["ended_at"] or ""),
            "created_at": str(row["created_at"] or ""),
        })
    targets = 0
    tp = fp = fn = tn = 0
    gate_tp = gate_fp = gate_fn = gate_tn = 0
    for row in rows:
        experiment_id = str(row["id"])
        if experiment_id not in linked:
            continue  # not dispatched from an issue: no issue body to forecast from
        if str(row["ended_at"] or "") < since:
            continue
        targets += 1
        started = str(row["created_at"] or "")
        # Only experiments that ended before this one started may inform its
        # forecast; the target itself never is (it ends after it started).
        history = [entry for entry in pool if entry["ended_at"] < started]
        forecast = rss.forecast_diff_lines(str(row["goal"] or ""), history)
        actual = int(row["diff_added"]) + int(row["diff_removed"])
        predicted = forecast.lines > threshold
        real = actual > threshold
        if predicted and real:
            tp += 1
        elif predicted and not real:
            fp += 1
        elif not predicted and real:
            fn += 1
        else:
            tn += 1
        # The gate decision also skips issues with an explicit size cap.
        blocked = predicted and rss.explicit_size_cap(str(row["goal"] or "")) is None
        if blocked and real:
            gate_tp += 1
        elif blocked and not real:
            gate_fp += 1
        elif not blocked and real:
            gate_fn += 1
        else:
            gate_tn += 1

    def _ratio(num: int, den: int) -> float | None:
        return num / den if den else None

    return {
        "days": days,
        "threshold": threshold,
        "targets": targets,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "gate_tp": gate_tp, "gate_fp": gate_fp, "gate_fn": gate_fn, "gate_tn": gate_tn,
        "gate_precision": _ratio(gate_tp, gate_tp + gate_fp),
        "gate_recall": _ratio(gate_tp, gate_tp + gate_fn),
    }


def _metric(label: str, num: int, den: int, empty: str) -> str:
    if not den:
        return f"  {label}: n/a ({empty})"
    return f"  {label}: {num / den:.2f} ({num}/{den})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=30,
                        help="window of finished experiments to backtest (default: 30)")
    parser.add_argument("--db", default=None,
                        help="experiments DB path (default: NEXUS_PROD_DB_SNAPSHOT or the run store)")
    parser.add_argument("--threshold", type=int, default=None,
                        help="split threshold in changed lines (default: split_diff_lines())")
    args = parser.parse_args(argv)
    db_path = args.db or _default_db()
    threshold = args.threshold if args.threshold is not None else rss.split_diff_lines()
    result = backtest(db_path, args.days, threshold)
    print(f"db: {db_path} (read-only)")
    print(f"window: last {result['days']} days; threshold: {result['threshold']} changed lines")
    print(f"targets: {result['targets']} issue-dispatched experiments with a stored diff size")
    print()
    print(f"forecast vs real diff lines (threshold {threshold}):")
    print(f"  forecast > threshold and real > threshold:  tp={result['tp']}")
    print(f"  forecast > threshold and real <= threshold: fp={result['fp']}")
    print(f"  forecast <= threshold and real > threshold: fn={result['fn']}")
    print(f"  forecast <= threshold and real <= threshold: tn={result['tn']}")
    print(_metric("precision", result["tp"], result["tp"] + result["fp"], "no positive forecast"))
    print(_metric("recall", result["tp"], result["tp"] + result["fn"], "no real large diff"))
    print()
    print("gate decision (explicit size caps in the body skip the block):")
    print(_metric("precision", result["gate_tp"], result["gate_tp"] + result["gate_fp"],
                  "nothing blocked"))
    print(_metric("recall", result["gate_tp"], result["gate_tp"] + result["gate_fn"],
                  "no real large diff"))
    print()
    precision = result["gate_precision"]
    if precision is None:
        print("qualification: no blocked start in the window; the gate stays off")
    elif precision >= rss.FORECAST_GATE_MIN_PRECISION:
        print(f"qualification: precision {precision:.2f} >= {rss.FORECAST_GATE_MIN_PRECISION} - "
              f"the gate may be turned on: set {rss.FORECAST_GATE_PRECISION_ENV}={precision:.2f}")
    else:
        print(f"qualification: precision {precision:.2f} < {rss.FORECAST_GATE_MIN_PRECISION} - "
              "the gate stays off")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
