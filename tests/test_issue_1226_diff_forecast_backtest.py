"""#1226 (part 2 of #1214): CLI backtest on a temporary SQLite fixture.

Four experiments with known forecast outcomes pin the table; a DB without the
experiments table must exit non-zero with a stderr message (#1220 review).
"""

from __future__ import annotations

import io
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import diff_forecast_backtest as script  # noqa: E402

NOW = datetime.now(timezone.utc)


def _goal(number: int, body: str) -> str:
    return f"GitHub Issue #{number}: title {number}\n\n{body}"


def _ts(days_ago: int) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat()


# (id, ended_at, issue body, diff_added, diff_removed)
ROWS = [
    ("e1", _ts(4), "Touch `modules/a.py`.\n1. item\n", 60, 40),
    ("e2", _ts(3), "Touch `modules/a.py` again.\n1. item\n", 500, 300),
    ("e3", _ts(2), "Add `modules/b.py`.\n1. one\n2. two\n3. three\n4. four\n5. five\n6. six\n",
     250, 100),
    ("e4", _ts(1), "Touch `modules/a.py` once more.\n1. item\n", 600, 400),
]


def _make_db(path: str, with_table: bool = True) -> None:
    conn = sqlite3.connect(path)
    if with_table:
        conn.execute(
            "CREATE TABLE experiments (id TEXT PRIMARY KEY, goal TEXT, created_at TEXT, "
            "ended_at TEXT, diff_added INTEGER, diff_removed INTEGER, diff_text TEXT)"
        )
        for exp_id, ended, body, added, removed in ROWS:
            conn.execute(
                "INSERT INTO experiments (id, goal, created_at, ended_at, diff_added, "
                "diff_removed) VALUES (?, ?, ?, ?, ?, ?)",
                (exp_id, _goal(int(exp_id[1:]), body), ended, ended, added, removed),
            )
        conn.commit()
    conn.close()


class DiffForecastBacktestTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmp.name) / "test.db")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_main(self, *argv: str) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = script.main(list(argv))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_four_experiments_give_expected_table(self) -> None:
        _make_db(self.db_path)
        code, stdout, stderr = self._run_main("--db", self.db_path, "--days", "30")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(stderr, "")
        self.assertIn("| above 300 | 2 (TP) | 0 (FP) |", stdout)
        self.assertIn("| below 300 | 1 (FN) | 1 (TN) |", stdout)
        self.assertIn("rows: 4, threshold: 300 changed lines", stdout)
        self.assertIn("precision: 1.000", stdout)
        self.assertIn("recall: 0.667", stdout)
        self.assertIn("median absolute error: 295.000 lines", stdout)
        self.assertIn("MET - part C (#1215) may start.", stdout)

    def test_missing_table_exits_nonzero_with_stderr(self) -> None:
        _make_db(self.db_path, with_table=False)
        code, stdout, stderr = self._run_main("--db", self.db_path)
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout, "")
        self.assertIn("error", stderr.lower())
        self.assertIn("experiments", stderr)

    def test_missing_column_exits_nonzero(self) -> None:
        conn = sqlite3.connect(self.db_path)
        conn.execute("CREATE TABLE experiments (id TEXT PRIMARY KEY, goal TEXT)")
        conn.commit()
        conn.close()
        code, stdout, stderr = self._run_main("--db", self.db_path)
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout, "")
        self.assertIn("error", stderr.lower())


if __name__ == "__main__":
    unittest.main()
