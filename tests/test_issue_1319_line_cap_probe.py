"""Tests for the --by-cap line-cap probe of #1319 (part 1 of #1215)."""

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
sys.path.insert(0, str(ROOT))

import diff_forecast_backtest as script  # noqa: E402
from modules.review_size_stats import cap_group_of  # noqa: E402

NOW = datetime.now(timezone.utc)


def _ts(days_ago: int) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat()


def _goal(number: int, body: str) -> str:
    return f"GitHub Issue #{number}: title {number}\n\n{body}"


# (experiment id, issue number, days ago, issue body, diff_added, diff_removed)
ROWS = [
    ("e1", 101, 5, "Keep the whole diff under 180 lines.\n", 100, 50),
    ("e2", 101, 4, "Keep the whole diff under 180 lines.\n", 250, 100),
    ("e3", 102, 3, "Keep the tests under 60 lines.\n", 20, 10),
    ("e4", 103, 2, "Touch `modules/a.py`.\n1. item\n", 400, 100),
    ("e5", 104, 1, "Touch `modules/b.py`.\n1. item\n", 10, 5),
]


def _make_db(path: str, rows: list[tuple] = ROWS) -> None:
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE experiments (id TEXT PRIMARY KEY, goal TEXT, created_at TEXT, "
        "ended_at TEXT, diff_added INTEGER, diff_removed INTEGER)")
    conn.executemany(
        "INSERT INTO experiments (id, goal, created_at, ended_at, diff_added, diff_removed)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        [(exp_id, _goal(issue, body), _ts(days), _ts(days), added, removed)
         for exp_id, issue, days, body, added, removed in rows])
    conn.commit()
    conn.close()


class CapGroupOfTest(unittest.TestCase):
    def test_one_fixture_per_group(self) -> None:
        self.assertEqual(cap_group_of("Keep the diff under 180 lines."), ("whole_diff_cap", 180))
        self.assertEqual(cap_group_of("Keep the tests under 60 lines."), ("tests_only_cap", 60))
        self.assertEqual(cap_group_of("Touch `modules/a.py`."), ("no_cap", None))


class ByCapProbeTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = str(Path(self._tmp.name) / "test.db")

    def _run(self, *argv: str) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = script.main(list(argv))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_groups_and_issue_counted_once(self) -> None:
        _make_db(self.db_path)
        code, stdout, stderr = self._run("--db", self.db_path, "--by-cap")
        self.assertEqual(code, 0, stderr)
        per_issue, per_experiment = stdout.split("**Per experiment (all rows)**")
        # Issue 101 has two experiments (e1, e2) but counts once, via its first.
        self.assertIn("| whole_diff_cap | 1 | 1 | 150 | 0.000 | 1/1 |", per_issue)
        self.assertIn("| whole_diff_cap | 2 | 1 | 250 | 0.500 | 1/2 |", per_experiment)
        self.assertIn("| tests_only_cap | 1 | 1 | 30 | 0.000 | n/a |", per_issue)
        self.assertIn("| no_cap | 2 | 2 | 257.5 | 0.500 | n/a |", per_issue)
        self.assertIn("not decided", stdout)

    def test_empty_group_prints_n_a(self) -> None:
        _make_db(self.db_path, [row for row in ROWS if row[1] != 102])
        code, stdout, stderr = self._run("--db", self.db_path, "--by-cap")
        self.assertEqual(code, 0, stderr)
        self.assertIn("| tests_only_cap | 0 | 0 | n/a | n/a | n/a |", stdout)


if __name__ == "__main__":
    unittest.main()
