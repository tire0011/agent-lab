"""#1214 (part B of #1184): backtest counts on an in-memory SQLite fixture.

e4 was created before e2/e3 finished but ended after them, so only what ended
before each target's created_at may enter its history.
"""

from __future__ import annotations

import sqlite3
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import diff_forecast_backtest as script  # noqa: E402

NOW = datetime(2026, 1, 5, tzinfo=timezone.utc)


def _goal(number: int, body: str) -> str:
    return f"GitHub Issue #{number}: title {number}\n\n{body}"


def _diff(path: str) -> str:
    return f"diff --git a/{path} b/{path}\nindex 1..2 100644\n--- a/{path}\n+++ b/{path}\n"

# (id, created_at, ended_at, issue body, diff_added, diff_removed, changed path)
ROWS = [
    ("e1", "2026-01-01T00:00:00+00:00", "2026-01-01T01:00:00+00:00",
     "Touch `modules/a.py`.\n1. only item\n", 60, 40, "modules/a.py"),
    ("e2", "2026-01-02T00:00:00+00:00", "2026-01-02T01:00:00+00:00",
     "Touch `modules/a.py` again.\n1. item\n", 500, 300, "modules/a.py"),
    ("e3", "2026-01-03T00:00:00+00:00", "2026-01-03T01:00:00+00:00",
     "Add `modules/b.py` support.\n1. one\n2. two\n3. three\n4. four\n5. five\n6. six\n",
     250, 100, "modules/b.py"),
    ("e4", "2026-01-01T12:00:00+00:00", "2026-01-04T01:00:00+00:00",
     "Touch `modules/a.py` once more.\n1. item\n", 600, 400, "modules/a.py"),
]


class BacktestCountsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE TABLE experiments (id TEXT PRIMARY KEY, goal TEXT, created_at TEXT, "
            "ended_at TEXT, diff_added INTEGER, diff_removed INTEGER, diff_text TEXT)"
        )
        for exp_id, created, ended, body, added, removed, path in ROWS:
            self.conn.execute(
                "INSERT INTO experiments VALUES (?, ?, ?, ?, ?, ?, ?)",
                (exp_id, _goal(int(exp_id[1:]), body), created, ended, added, removed,
                 _diff(path)))

    def tearDown(self) -> None:
        self.conn.close()

    def test_counts_precision_recall_median_error(self) -> None:
        report = script.backtest(self.conn, days=30, now=NOW)
        self.assertEqual(report["experiments"], 4)
        # e1: no history -> 60 vs 100 (TN); e2: history [e1] -> 100 vs 800 (FN);
        # e3: no file overlap -> 6 items x 60 = 360 vs 350 (TP); e4: created
        # 01-01T12:00, only e1 ended before it -> 100 vs 1000 (FN) - a
        # later-finished history must not leak into e4's forecast.
        self.assertEqual((report["tp"], report["fp"], report["fn"], report["tn"]),
                         (1, 0, 2, 1))
        self.assertEqual((report["forecast_above"], report["forecast_below"]), (1, 3))
        self.assertEqual((report["real_above"], report["real_below"]), (3, 1))
        self.assertEqual(report["precision"], 1.0)
        self.assertAlmostEqual(report["recall"], 1 / 3)
        self.assertEqual(report["median_abs_error"], 370.0)  # of 40, 700, 10, 900
        self.assertFalse(report["decision_met"])  # recall 1/3 < 0.4


if __name__ == "__main__":
    unittest.main()
