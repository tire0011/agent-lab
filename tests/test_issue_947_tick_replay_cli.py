"""#947 (part 3 of #755): the scripts/tick_replay.py CLI over the run_store.

The script opens the run_store SQLite DB read-only (``mode=ro``), maps the
finished experiments to the part-1 row dicts of ``modules/tick_replay`` and
prints the replay report as text or ``--json``. The tests build a temporary
SQLite DB with 30 days of synthetic rows (about 300) and run the script as a
subprocess: a 30-day replay finishes in under 10 s, the ``--json`` output
matches :func:`modules.tick_replay.replay` on the same rows, an unknown policy
name exits with code 2 and lists the valid names, and the DB file's mtime does
not change (the script never writes to it).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules.run_store import init_db
from modules.tick_replay import POLICIES, replay

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/tick_replay.py"
SPEC = importlib.util.spec_from_file_location("tick_replay_script_947", SCRIPT)
assert SPEC and SPEC.loader
tick_replay_cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tick_replay_cli)

T0 = datetime(2026, 11, 6, 0, 0, tzinfo=timezone.utc)
DAYS = 30
PER_DAY = 10  # 300 synthetic rows over 30 days
SINCE = "2026-11-06"
UNTIL = "2026-12-06"
ALL_POLICIES = ",".join(sorted(POLICIES))
WEEKLY_LIMIT = "You've hit your weekly limit · resets 12pm (UTC)"
EMPTY_USAGE = json.dumps({"input_tokens": 0, "output_tokens": 0})
USED = json.dumps({"input_tokens": 52000, "output_tokens": 4100})


def _iso(moment: datetime) -> str:
    return moment.isoformat()


def _insert_experiment(conn, exp_id, started, *, status, provider, issue,
                       error=None, seconds=600.0, usage=USED, diff="diff --git a/x.py b/x.py",
                       adopted=False):
    ended = started + timedelta(seconds=seconds)
    conn.execute(
        """INSERT INTO experiments (
               id, goal, status, created_at, source_type, source_id,
               implementation_provider, implementation_started_at,
               implementation_ended_at, ended_at, implementation_runtime_ms,
               implementation_usage_json, error, diff_text
           ) VALUES (?, ?, ?, ?, 'issue', ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (exp_id, f"goal of {exp_id}", status, _iso(started), str(issue),
         provider, _iso(started), _iso(ended), _iso(ended), int(seconds * 1000),
         usage, error, diff),
    )
    if adopted:
        conn.execute(
            """INSERT INTO experiment_adoptions
                   (id, experiment_id, status, target_branch, created_at, updated_at)
               VALUES (?, ?, 'adopted', 'main', ?, ?)""",
            (f"adopt-{exp_id}", exp_id, _iso(ended), _iso(ended)),
        )


def build_synthetic_db(db_path: str) -> list[dict]:
    """30 days x 10 rows of finished experiments; returns the mapped row dicts."""
    conn = init_db(db_path)
    try:
        for day in range(DAYS):
            for n in range(PER_DAY):
                started = T0 + timedelta(days=day, minutes=36 * n)
                exp_id = f"exp-{day:02d}-{n:02d}"
                issue = 800 + (day % 7)
                provider = ("codex", "claude")[n % 2]
                kind = (day + n) % 5
                if kind == 0:
                    # A merged run: adopted, so a skipping policy loses a merge.
                    _insert_experiment(conn, exp_id, started, status="succeeded",
                                       provider=provider, issue=issue, seconds=900.0,
                                       adopted=True)
                elif kind == 1:
                    # Weekly limit: cools the provider for an hour (#753).
                    _insert_experiment(conn, exp_id, started, status="failed",
                                       provider=provider, issue=issue, error=WEEKLY_LIMIT,
                                       seconds=6.0, usage=None)
                elif kind == 2:
                    # Quick run with empty usage: also cools the provider.
                    _insert_experiment(conn, exp_id, started, status="failed",
                                       provider=provider, issue=issue, error="codex exited 1",
                                       seconds=4.0, usage=EMPTY_USAGE)
                elif kind == 3:
                    # No-change end: feeds the issue loop guard (#946).
                    _insert_experiment(conn, exp_id, started, status="failed",
                                       provider=provider, issue=issue,
                                       error="implementation produced no publishable "
                                             "source/test/documentation changes",
                                       seconds=60.0, diff="")
                else:
                    _insert_experiment(conn, exp_id, started, status="failed",
                                       provider=provider, issue=issue, error="kaboom",
                                       seconds=600.0)
        conn.commit()
    finally:
        # Close before the read-only open: a clean close checkpoints and removes
        # the WAL side files, so mode=ro can read the DB.
        conn.close()
    return tick_replay_cli.load_rows(db_path)


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
    )


class TickReplayCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = str(Path(self.temp_dir.name) / "agent.db")
        self.rows = build_synthetic_db(self.db_path)

    def test_thirty_days_of_rows_replay_in_under_ten_seconds(self):
        self.assertGreaterEqual(len(self.rows), 290)  # about 300 rows
        started = time.monotonic()
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                         "--policy", ALL_POLICIES)
        elapsed = time.monotonic() - started
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(elapsed, 10.0, f"30-day replay took {elapsed:.1f}s")
        self.assertIn("actual starts: 300", result.stdout)

    def test_json_output_matches_replay_on_the_same_rows(self):
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                         "--policy", ALL_POLICIES, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = dataclasses.asdict(
            replay(self.rows, [POLICIES[name] for name in sorted(POLICIES)],
                   datetime(2026, 11, 6, tzinfo=timezone.utc),
                   datetime(2026, 12, 6, tzinfo=timezone.utc))
        )
        self.assertEqual(json.loads(result.stdout), expected)

    def test_text_output_reports_counts_and_first_five_skips(self):
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                         "--policy", ALL_POLICIES)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("simulated starts:", result.stdout)
        self.assertIn("saved starts:", result.stdout)
        self.assertIn("lost merges:", result.stdout)
        self.assertIn("skips (first", result.stdout)
        # The report never lists more than the first 5 skips.
        self.assertNotIn("  6. ", result.stdout)

    def test_unknown_policy_exits_2_and_lists_valid_names(self):
        result = run_cli("--db", self.db_path, "--since", SINCE,
                         "--policy", "provider_cooldown,no_such_policy")
        self.assertEqual(result.returncode, 2)
        self.assertIn("no_such_policy", result.stderr)
        for name in POLICIES:
            self.assertIn(name, result.stderr)

    def test_script_never_writes_to_the_db(self):
        before = os.stat(self.db_path).st_mtime_ns
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                         "--policy", ALL_POLICIES, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(os.stat(self.db_path).st_mtime_ns, before)

    def test_since_without_until_is_open_ended(self):
        result = run_cli("--db", self.db_path, "--since", SINCE,
                         "--policy", "provider_cooldown", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["actual_starts"], 300)


if __name__ == "__main__":
    unittest.main()
