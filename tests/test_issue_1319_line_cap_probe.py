import io
import sqlite3
from unittest.mock import patch
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scripts import diff_forecast_backtest as script

class ByCapProbeTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = str(Path(self._tmp.name) / "test.db")

        conn = sqlite3.connect(self.db_path)
        with conn:
            conn.execute("CREATE TABLE experiments (id, goal, ended_at, diff_added, diff_removed)")
            for i, (issue, body, added) in enumerate([
                (101, "Keep the whole diff including tests under 180 lines", 340),
                (101, "Tests under 30 lines. Keep the whole diff under 180 lines", 140),
                (102, "A 50-line limit for tests", 20),
                (103, "Fix bug", 490), (104, "Add docs", 5),
            ]):
                goal = f"GitHub Issue #{issue}: title\n{body}"
                ended = datetime.now(timezone.utc) - timedelta(days=i+1)
                conn.execute("INSERT INTO experiments VALUES (?,?,?,?,10)", (i, goal, ended.isoformat(), added))
        conn.close()

    def _run(self, *argv: str) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = script.main(list(argv))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_groups_and_issue_counted_once(self) -> None:
        code, stdout, stderr = self._run("--db", self.db_path, "--by-cap")
        self.assertEqual(code, 0, stderr)
        per_issue, per_experiment = stdout.split("**Per experiment (all rows)**")
        self.assertIn("| whole_diff_cap | 1 | 1 | 150 | 0.000 | 1/1 |", per_issue)
        self.assertIn("| whole_diff_cap | 2 | 1 | 250 | 0.500 | 1/2 |", per_experiment)
        self.assertIn("| tests_only_cap | 1 | 1 | 30 | 0.000 | n/a |", per_issue)
        self.assertIn("| no_cap | 2 | 2 | 257.5 | 0.500 | n/a |", per_issue)
        self.assertIn("not decided", stdout)

    def test_empty_and_interrupted_reads_are_repeatable(self):
        args = ("--db", self.db_path, "--by-cap")
        before = Path(self.db_path).read_bytes()
        expected = self._run(*args)
        for failure in (KeyboardInterrupt, RuntimeError, sqlite3.OperationalError):
            with patch.object(script, "_parse_ts", side_effect=[datetime.now(timezone.utc), failure]):
                if failure is sqlite3.OperationalError:
                    self.assertEqual(self._run(*args)[:2], (1, ""))
                else:
                    with self.assertRaises(failure):
                        self._run(*args)
            self.assertEqual(self._run(*args), expected)
        self.assertEqual(Path(self.db_path).read_bytes(), before)
        code, stdout, stderr = self._run(*args, "--days", "1")
        self.assertEqual(code, 0, stderr)
        self.assertIn("| tests_only_cap | 0 | 0 | n/a | n/a | n/a |", stdout)
