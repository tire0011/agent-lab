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
import hashlib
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
                   datetime(2026, 12, 6, tzinfo=timezone.utc),
                   # #950: the CLI passes the configured provider list in.
                   providers=tick_replay_cli.configured_providers())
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


    # --- review fix: an empty policy list is rejected like an unknown name ---

    def _assert_rejected_as_empty(self, policy_value: str) -> None:
        before = os.stat(self.db_path).st_mtime_ns
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                         "--policy", policy_value, "--json")
        self.assertEqual(result.returncode, 2, (policy_value, result.stdout))
        self.assertEqual(result.stdout, "")  # no report on a rejected policy list
        self.assertIn("no policy given", result.stderr)
        for name in POLICIES:
            self.assertIn(name, result.stderr)
        # Exiting non-zero never touches the DB either.
        self.assertEqual(os.stat(self.db_path).st_mtime_ns, before)

    def test_empty_policy_string_exits_2_and_lists_valid_names(self):
        self._assert_rejected_as_empty("")

    def test_only_commas_policy_exits_2_and_lists_valid_names(self):
        self._assert_rejected_as_empty(",,")

    def test_whitespace_and_commas_policy_exits_2(self):
        self._assert_rejected_as_empty(" , ")

    def test_valid_policy_list_with_blank_entries_still_runs(self):
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                         "--policy", " provider_cooldown , ,issue_loop_guard,", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = dataclasses.asdict(
            replay(self.rows, [POLICIES["provider_cooldown"], POLICIES["issue_loop_guard"]],
                   datetime(2026, 11, 6, tzinfo=timezone.utc),
                   datetime(2026, 12, 6, tzinfo=timezone.utc),
                   providers=tick_replay_cli.configured_providers())
        )
        self.assertEqual(json.loads(result.stdout), expected)

    def test_unknown_policy_leaves_db_untouched(self):
        before = os.stat(self.db_path).st_mtime_ns
        result = run_cli("--db", self.db_path, "--since", SINCE,
                         "--policy", "no_such_policy")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertEqual(os.stat(self.db_path).st_mtime_ns, before)

    def test_running_twice_gives_identical_output_and_never_writes(self):
        db = Path(self.db_path)
        before = (db.stat().st_mtime_ns, hashlib.sha256(db.read_bytes()).hexdigest())
        args = ("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                "--policy", ALL_POLICIES, "--json")
        first = run_cli(*args)
        second = run_cli(*args)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(first.stdout, second.stdout)
        after = (db.stat().st_mtime_ns, hashlib.sha256(db.read_bytes()).hexdigest())
        self.assertEqual(after, before)
        # The test DB is WAL mode (conftest: NEXUS_DB_DURABILITY=relaxed); a
        # mode=ro reader may create the -wal/-shm side files, but it must never
        # append a frame to the WAL, i.e. never write a page.
        wal = Path(self.db_path + "-wal")
        if wal.exists():
            self.assertEqual(wal.stat().st_size, 0)

    def test_missing_db_exits_1_and_is_not_created(self):
        missing = Path(self.temp_dir.name) / "missing.db"
        result = run_cli("--db", str(missing), "--since", SINCE,
                         "--policy", "provider_cooldown")
        self.assertEqual(result.returncode, 1)
        self.assertIn("database not found", result.stderr)
        self.assertFalse(missing.exists())

    def test_corrupt_db_exits_1_without_changing_the_file(self):
        broken = Path(self.temp_dir.name) / "broken.db"
        broken.write_bytes(b"not a sqlite database" * 100)
        before = (broken.stat().st_mtime_ns, broken.read_bytes())
        result = run_cli("--db", str(broken), "--since", SINCE,
                         "--policy", "provider_cooldown")
        self.assertEqual(result.returncode, 1)
        self.assertIn("error:", result.stderr)
        self.assertEqual((broken.stat().st_mtime_ns, broken.read_bytes()), before)

    def test_db_locked_by_a_writer_mid_transaction_is_read_without_writing(self):
        # A writer that was interrupted halfway (open, uncommitted transaction)
        # must not make the replay write, hang or see the uncommitted row.
        writer = sqlite3.connect(self.db_path)
        self.addCleanup(writer.close)
        writer.execute("BEGIN")
        writer.execute("UPDATE experiments SET status = 'running' WHERE id = 'exp-00-00'")
        result = run_cli("--db", self.db_path, "--since", SINCE, "--until", UNTIL,
                         "--policy", "provider_cooldown", "--json")
        writer.rollback()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["actual_starts"], 300)

    def test_select_policies_rejects_empty_and_keeps_order(self):
        with self.assertRaisesRegex(ValueError, "no policy given"):
            tick_replay_cli.select_policies(tick_replay_cli.parse_policy_names(",,"))
        with self.assertRaisesRegex(ValueError, "no policy given"):
            tick_replay_cli.select_policies([])
        self.assertEqual(
            tick_replay_cli.select_policies(
                tick_replay_cli.parse_policy_names("issue_loop_guard, provider_cooldown")),
            ["issue_loop_guard", "provider_cooldown"],
        )


if __name__ == "__main__":
    unittest.main()
