from __future__ import annotations

import io
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import closing, redirect_stderr, redirect_stdout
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

    def test_only_issue_bodies_enter_history(self) -> None:
        _make_db(self.db_path)
        goals = [None, "", "GitHub Issue #5: title", _goal(6, "  \n\t"), "Other task\n\nbody"]
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executemany(
                "INSERT INTO experiments (id, goal, ended_at, diff_added, diff_removed) "
                "VALUES (?, ?, ?, 500, 0)",
                [(str(i), goal, _ts(6)) for i, goal in enumerate(goals)],
            )
            rows, excluded = script.load_rows(conn, 30)
        self.assertCountEqual([row[2] for row in rows], [r[2].strip() for r in ROWS])
        self.assertEqual(excluded, {"ended_at": 0, "no_heading": 5})

    def test_excluded_rows_are_counted_and_reported(self) -> None:
        _make_db(self.db_path)
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executemany(
                "INSERT INTO experiments (id, goal, ended_at, diff_added, diff_removed) "
                "VALUES (?, ?, ?, 500, 0)",
                [
                    ("bad1", _goal(7, "body\n"), "not-a-date"),
                    ("bad2", _goal(8, "body\n"), _ts(60)),
                    ("bad3", "no heading here\n", _ts(5)),
                ],
            )
            conn.commit()
        code, stdout, stderr = self._run_main("--db", self.db_path, "--days", "30")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(stderr, "")
        self.assertIn("rows: 4, threshold: 300 changed lines", stdout)
        self.assertIn(
            "excluded: 3 (no issue heading: 1, unparseable/out-of-window ended_at: 2)",
            stdout,
        )
        self.assertIn("| above 300 | 2 (TP) | 0 (FP) |", stdout)
        self.assertIn("MET - part C (#1215) may start.", stdout)

    def test_all_rows_filtered_is_distinguishable_from_no_data(self) -> None:
        _make_db(self.db_path, with_table=False)
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                "CREATE TABLE experiments (id TEXT PRIMARY KEY, goal TEXT, created_at TEXT, "
                "ended_at TEXT, diff_added INTEGER, diff_removed INTEGER, diff_text TEXT)"
            )
            conn.execute(
                "INSERT INTO experiments (id, goal, ended_at, diff_added, diff_removed) "
                "VALUES ('x1', 'no heading', ?, 10, 10)",
                (_ts(1),),
            )
            conn.commit()
        code, stdout, stderr = self._run_main("--db", self.db_path, "--days", "30")
        self.assertEqual(code, 0, stderr)
        self.assertIn("rows: 0, threshold: 300 changed lines", stdout)
        self.assertIn(
            "excluded: 1 (no issue heading: 1, unparseable/out-of-window ended_at: 0)",
            stdout,
        )
        self.assertIn("NOT MET - part C (#1215) must not start.", stdout)

    def test_mid_read_failure_closes_db_and_retry_is_repeatable(self) -> None:
        _make_db(self.db_path)
        args = ("--db", self.db_path)
        before = Path(self.db_path).read_bytes()
        expected = self._run_main(*args)
        for failure in (KeyboardInterrupt, RuntimeError):
            conn = script.connect_read_only(self.db_path)
            with patch.object(script, "connect_read_only", return_value=conn), patch.object(
                script, "issue_body_of", side_effect=["first body", failure]
            ), redirect_stdout(io.StringIO()) as output, self.assertRaises(failure):
                script.main(args)
            self.assertEqual(output.getvalue(), "")
            with self.assertRaises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")
            self.assertEqual(self._run_main(*args), expected)
            self.assertEqual(Path(self.db_path).read_bytes(), before)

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
