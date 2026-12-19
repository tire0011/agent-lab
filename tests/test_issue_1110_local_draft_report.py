"""#1110 (#1105 part B): the scripts/local_draft_report.py CLI.

The script opens the run_store SQLite DB read-only (a ``file:...?mode=ro`` URI
with ``uri=True``), calls :func:`modules.local_draft_impact.measure` (part A,
#1109) and prints the report as a Markdown table (one row per arm plus the
``applied_tests_pass`` rate and the verdict) or as JSON with ``--json``.

The tests build a temporary SQLite DB with synthetic experiments, handovers,
adoptions, activity rows and drafts, then run the script as a subprocess with
the real environment: the JSON output parses and has both arms and the verdict,
the Markdown has one row per arm, a write attempt through the opened connection
fails (read-only), a missing ``--db`` gives a clear error with exit code 2,
and an ``insufficient`` verdict still exits 0.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("AGENT_API_KEY", "test-key")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.local_draft_impact import VERDICT_INSUFFICIENT, VERDICT_KEEP, measure  # noqa: E402
from modules.run_store import init_db  # noqa: E402

SCRIPT = ROOT / "scripts/local_draft_report.py"
SPEC = importlib.util.spec_from_file_location("local_draft_report_script_1110", SCRIPT)
assert SPEC and SPEC.loader
local_draft_report_cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(local_draft_report_cli)

SINCE = "2026-08-01T00:00:00+00:00"
UNTIL = "2026-08-15T00:00:00+00:00"


def _ts(day: int, hour: int = 0) -> str:
    """An ISO timestamp: 2026-08-<day> <hour>:00 UTC."""
    return datetime(2026, 8, day, hour, tzinfo=timezone.utc).isoformat()


def build_fixture_db(db_path: str) -> None:
    """A run_store with 5 draft-arm and 5 no-draft experiments plus drafts.

    Draft arm: 5 first tries, 4 merged (80% attempt share). No-draft arm:
    5 first tries, 3 merged (60%). Difference: +20 points -> verdict "keep".
    Drafts: 3 applied_tests_pass, 2 applied_tests_fail -> share 0.6.
    """
    conn = init_db(db_path)
    try:
        for i in range(5):
            for prefix, issue, handover, merged in (
                ("draft", 100 + i, True, i < 4),
                ("nodraft", 200 + i, False, i < 3),
            ):
                experiment_id = f"{prefix}-{i}"
                started = _ts(2 + i, i)
                conn.execute(
                    """
                    INSERT INTO experiments
                        (id, goal, status, created_at, source_type, source_id,
                         implementation_provider, implementation_started_at)
                    VALUES (?, ?, 'succeeded', ?, 'issue', ?, 'codex', ?)
                    """,
                    (
                        experiment_id,
                        f"Implement GitHub Issue #{issue}: task",
                        _ts(2),
                        str(issue),
                        started,
                    ),
                )
                base = datetime.fromisoformat(started)
                conn.execute(
                    """
                    INSERT INTO activity_log
                        (timestamp, entity_type, entity_id, event, from_status, to_status)
                    VALUES (?, 'experiment', ?, 'status_changed', 'queued', 'implementing')
                    """,
                    (base.isoformat(), experiment_id),
                )
                conn.execute(
                    """
                    INSERT INTO activity_log
                        (timestamp, entity_type, entity_id, event, from_status, to_status)
                    VALUES (?, 'experiment', ?, 'status_changed', 'implementing', 'verifying')
                    """,
                    ((base + timedelta(seconds=600)).isoformat(), experiment_id),
                )
                if merged:
                    conn.execute(
                        """
                        INSERT INTO experiment_adoptions
                            (id, experiment_id, status, created_at, updated_at)
                        VALUES (?, ?, 'adopted', ?, ?)
                        """,
                        (f"adoption-{experiment_id}", experiment_id, _ts(2), _ts(2)),
                    )
                if handover:
                    conn.execute(
                        """
                        INSERT INTO local_draft_handovers
                            (experiment_id, issue, draft_id, draft_outcome,
                             main_sha, created_at)
                        VALUES (?, ?, 1, 'applied_tests_pass', 'abc123', ?)
                        """,
                        (experiment_id, issue, _ts(2)),
                    )
        for i, outcome in enumerate(
            ["applied_tests_pass"] * 3 + ["applied_tests_fail"] * 2
        ):
            created = _ts(1 + i)
            conn.execute(
                """
                INSERT INTO local_drafts (issue, main_sha, outcome, created_at, finished_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (900 + i, f"sha-{i}", outcome, created,
                 (datetime.fromisoformat(created) + timedelta(hours=1)).isoformat()),
            )
        conn.commit()
    finally:
        # Close before the read-only open: a clean close checkpoints and
        # removes the WAL side files, so mode=ro can read the DB.
        conn.close()


def run_cli(*args: str) -> subprocess.CompletedProcess:
    """Run the script as a subprocess with the real environment."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
        env=os.environ.copy(),
    )


class LocalDraftReportCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory(prefix="nexus-report-")
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = str(Path(self.temp_dir.name) / "agent.db")
        build_fixture_db(self.db_path)

    def test_json_output_parses_and_has_both_arms_and_the_verdict(self):
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                         "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        for key in ("since", "until", "draft", "no_draft", "finished_drafts",
                    "applied_tests_pass", "applied_tests_pass_share", "verdict"):
            self.assertIn(key, report)
        # Both arms with the part-A statistics.
        self.assertEqual(report["draft"]["n"], 5)
        self.assertEqual(report["draft"]["retries"], 0)
        self.assertAlmostEqual(report["draft"]["attempt_merge_share"], 0.8)
        self.assertAlmostEqual(report["draft"]["first_try_merge_share"], 0.8)
        self.assertEqual(report["no_draft"]["n"], 5)
        self.assertAlmostEqual(report["no_draft"]["attempt_merge_share"], 0.6)
        self.assertEqual(report["verdict"], VERDICT_KEEP)
        self.assertEqual(report["finished_drafts"], 5)
        self.assertEqual(report["applied_tests_pass"], 3)
        self.assertAlmostEqual(report["applied_tests_pass_share"], 0.6)
        # The JSON matches measure() computed in-process on the same DB,
        # opened the same read-only way the script opens it.
        conn = local_draft_report_cli.connect_read_only(self.db_path)
        try:
            expected = measure(conn, SINCE, UNTIL).to_dict()
        finally:
            conn.close()
        self.assertEqual(report, expected)

    def test_markdown_has_one_row_per_arm(self):
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        draft_rows = [line for line in lines if line.startswith("| draft |")]
        no_draft_rows = [line for line in lines if line.startswith("| no_draft |")]
        self.assertEqual(len(draft_rows), 1, result.stdout)
        self.assertEqual(len(no_draft_rows), 1, result.stdout)
        header = next(line for line in lines if line.startswith("| arm |"))
        for column in ("n", "retries", "median s", "first_try_merge_share",
                       "attempt_merge_share"):
            self.assertIn(column, header)
        self.assertIn("| 5 | 0 |", draft_rows[0])
        self.assertIn("0.800", draft_rows[0])
        self.assertIn("0.600", no_draft_rows[0])
        self.assertTrue(any(line.startswith("applied_tests_pass: 3/5")
                            for line in lines), result.stdout)
        self.assertIn(f"verdict: {VERDICT_KEEP}", lines)

    def test_write_attempt_through_the_opened_connection_fails(self):
        # The script's own read-only open refuses writes: mode=ro, not just
        # a convention the script happens to follow.
        conn = local_draft_report_cli.connect_read_only(self.db_path)
        try:
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("CREATE TABLE write_probe (id INTEGER)")
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute(
                    "INSERT INTO experiments (id, goal, status, created_at) "
                    "VALUES ('probe', 'g', 'succeeded', '2026-08-02T00:00:00+00:00')"
                )
            conn.rollback()
            # Reads still work through the same connection.
            report = measure(conn, SINCE, UNTIL)
            self.assertEqual(report.verdict, VERDICT_KEEP)
        finally:
            conn.close()
        # And the probe table was never created.
        check = sqlite3.connect(self.db_path)
        try:
            names = {row[0] for row in check.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertNotIn("write_probe", names)
        finally:
            check.close()

    def test_missing_db_gives_a_clear_error_and_exit_code_2(self):
        missing = Path(self.temp_dir.name) / "missing.db"
        result = run_cli("--db", str(missing), "--since", SINCE, "--until", UNTIL)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("error", result.stderr.lower())
        self.assertIn("database not found", result.stderr)
        self.assertIn(str(missing), result.stderr)
        # A read-only open never creates the missing file.
        self.assertFalse(missing.exists())

    def test_insufficient_verdict_still_exits_0(self):
        empty_path = str(Path(self.temp_dir.name) / "empty.db")
        init_db(empty_path).close()
        result = run_cli("--db", empty_path, "--since", SINCE, "--until", UNTIL,
                         "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["verdict"], VERDICT_INSUFFICIENT)
        self.assertEqual(report["draft"]["n"], 0)
        self.assertEqual(report["no_draft"]["n"], 0)

    def test_invalid_since_exits_2(self):
        result = run_cli("--db", self.db_path, "--since", "not-a-timestamp",
                         "--until", UNTIL)
        self.assertEqual(result.returncode, 2)
        self.assertIn("not-a-timestamp", result.stderr)

    def test_script_never_writes_to_the_db(self):
        before = os.stat(self.db_path).st_mtime_ns
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                         "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(os.stat(self.db_path).st_mtime_ns, before)


if __name__ == "__main__":
    unittest.main()
