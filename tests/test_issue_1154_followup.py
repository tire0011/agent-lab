"""#1154 (review follow-up for #1138): measure_draft_funnel and the verify script.

Temp SQLite fixtures only, no network. Each test builds a small run_store with
local_drafts and local_draft_handovers rows, then calls
:func:`modules.local_draft_impact.measure_draft_funnel` and checks the funnel
numbers (drafts in window, applied_tests_* share, handover counts).
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("AGENT_API_KEY", "test-key")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.local_draft_impact import (  # noqa: E402
    APPLIED_TESTS_OUTCOMES,
    measure_draft_funnel,
)
from modules.run_store import init_db  # noqa: E402

SINCE = "2026-12-14T00:00:00+00:00"
UNTIL = "2026-12-21T00:00:00+00:00"


def _ts(day: int, hour: int = 0) -> str:
    """An ISO timestamp: 2026-12-<day> <hour>:00 UTC."""
    return datetime(2026, 12, day, hour, tzinfo=timezone.utc).isoformat()


class FunnelFixture:
    """A temp run_store database with helpers to insert drafts and handovers."""

    def __init__(self, case: unittest.TestCase):
        tmp = tempfile.TemporaryDirectory(prefix="nexus-funnel-")
        case.addCleanup(tmp.cleanup)
        self.db_path = str(Path(tmp.name) / "agent.db")
        self.conn = init_db(self.db_path)
        case.addCleanup(self.conn.close)

    def add_draft(self, outcome: str, *, created_at: str, issue: int = 1154) -> None:
        """Insert one local_drafts row with the given outcome and created_at."""
        finished_at = (
            (datetime.fromisoformat(created_at) + timedelta(minutes=5)).isoformat()
            if outcome != "running"
            else None
        )
        self.conn.execute(
            """
            INSERT INTO local_drafts (issue, main_sha, outcome, created_at, finished_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (issue, f"sha-{issue}-{created_at}", outcome, created_at, finished_at),
        )
        self.conn.commit()

    def add_handover(self, *, created_at: str, experiment_id: str = "exp-1",
                     draft_id: int = 1, issue: int = 1154) -> None:
        """Insert one local_draft_handovers row."""
        self.conn.execute(
            """
            INSERT OR IGNORE INTO local_draft_handovers
                (experiment_id, issue, draft_id, draft_outcome, main_sha, created_at)
            VALUES (?, ?, ?, 'applied_tests_pass', 'abc123', ?)
            """,
            (experiment_id, issue, draft_id, created_at),
        )
        self.conn.commit()

    def break_table(self, name: str) -> None:
        """Replace a table with a same-named table lacking the queried columns."""
        self.conn.execute(f"DROP TABLE IF EXISTS {name}")
        self.conn.execute(f"CREATE TABLE {name} (unexpected_column TEXT)")
        self.conn.commit()

    def drop_table(self, name: str) -> None:
        """Drop a table entirely (the missing-table path)."""
        self.conn.execute(f"DROP TABLE IF EXISTS {name}")
        self.conn.commit()


class MeasureDraftFunnelTests(unittest.TestCase):
    def setUp(self):
        self.fx = FunnelFixture(self)

    def test_empty_database(self):
        report = measure_draft_funnel(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.drafts_total, 0)
        self.assertEqual(report.drafts_applied_tests, 0)
        self.assertIsNone(report.applied_tests_share)
        self.assertEqual(report.outcome_counts, {})
        self.assertEqual(report.handovers_total, 0)
        self.assertEqual(report.handovers_in_window, 0)

    def test_all_drafts_in_window_reach_applied_tests(self):
        self.fx.add_draft("applied_tests_pass", created_at=_ts(15))
        self.fx.add_draft("applied_tests_fail", created_at=_ts(16))
        self.fx.add_draft("applied_tests_pass", created_at=_ts(17))
        report = measure_draft_funnel(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.drafts_total, 3)
        self.assertEqual(report.drafts_applied_tests, 3)
        self.assertAlmostEqual(report.applied_tests_share, 1.0)
        self.assertEqual(
            report.outcome_counts, {"applied_tests_pass": 2, "applied_tests_fail": 1}
        )

    def test_no_draft_reaches_applied_tests(self):
        self.fx.add_draft("too_slow", created_at=_ts(15))
        self.fx.add_draft("not_called", created_at=_ts(16))
        self.fx.add_draft("too_slow", created_at=_ts(17))
        report = measure_draft_funnel(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.drafts_total, 3)
        self.assertEqual(report.drafts_applied_tests, 0)
        self.assertAlmostEqual(report.applied_tests_share, 0.0)
        self.assertEqual(report.outcome_counts, {"too_slow": 2, "not_called": 1})

    def test_mixed_outcomes_share(self):
        self.fx.add_draft("applied_tests_pass", created_at=_ts(15))
        self.fx.add_draft("applied_tests_fail", created_at=_ts(15, 1))
        self.fx.add_draft("too_slow", created_at=_ts(16))
        self.fx.add_draft("not_called", created_at=_ts(17))
        self.fx.add_draft("edit_format", created_at=_ts(18))
        report = measure_draft_funnel(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.drafts_total, 5)
        self.assertEqual(report.drafts_applied_tests, 2)
        self.assertAlmostEqual(report.applied_tests_share, 0.4)

    def test_window_excludes_drafts_outside(self):
        self.fx.add_draft("applied_tests_pass", created_at=_ts(13))  # before since
        self.fx.add_draft("applied_tests_pass", created_at=_ts(15))  # in window
        self.fx.add_draft("too_slow", created_at=_ts(22))  # after until
        report = measure_draft_funnel(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.drafts_total, 1)
        self.assertEqual(report.drafts_applied_tests, 1)
        self.assertAlmostEqual(report.applied_tests_share, 1.0)

    def test_window_boundary_inclusive_since_exclusive_until(self):
        self.fx.add_draft("applied_tests_pass", created_at=SINCE)  # inclusive
        self.fx.add_draft("too_slow", created_at=UNTIL)  # exclusive
        report = measure_draft_funnel(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.drafts_total, 1)
        self.assertEqual(report.outcome_counts, {"applied_tests_pass": 1})

    def test_running_drafts_count_in_total(self):
        self.fx.add_draft("running", created_at=_ts(15))
        self.fx.add_draft("applied_tests_pass", created_at=_ts(16))
        report = measure_draft_funnel(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.drafts_total, 2)
        self.assertEqual(report.drafts_applied_tests, 1)
        self.assertAlmostEqual(report.applied_tests_share, 0.5)
        self.assertEqual(report.outcome_counts, {"running": 1, "applied_tests_pass": 1})

    def test_handovers_total_and_in_window(self):
        self.fx.add_handover(created_at=_ts(10))  # before window
        self.fx.add_handover(created_at=_ts(15), experiment_id="exp-2", draft_id=2)
        self.fx.add_handover(created_at=_ts(18), experiment_id="exp-3", draft_id=3)
        report = measure_draft_funnel(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.handovers_total, 3)
        self.assertEqual(report.handovers_in_window, 2)

    def test_handovers_zero_when_no_rows(self):
        self.fx.add_draft("applied_tests_pass", created_at=_ts(15))
        report = measure_draft_funnel(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.handovers_total, 0)
        self.assertEqual(report.handovers_in_window, 0)

    def test_missing_local_drafts_table_counts_as_empty(self):
        self.fx.drop_table("local_drafts")
        self.fx.add_handover(created_at=_ts(15))
        report = measure_draft_funnel(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.drafts_total, 0)
        self.assertIsNone(report.applied_tests_share)
        self.assertEqual(report.handovers_total, 1)
        self.assertEqual(report.handovers_in_window, 1)

    def test_missing_handovers_table_counts_as_empty(self):
        self.fx.drop_table("local_draft_handovers")
        self.fx.add_draft("applied_tests_pass", created_at=_ts(15))
        report = measure_draft_funnel(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.drafts_total, 1)
        self.assertEqual(report.handovers_total, 0)
        self.assertEqual(report.handovers_in_window, 0)

    def test_broken_local_drafts_table_raises(self):
        self.fx.break_table("local_drafts")
        with self.assertRaises(sqlite3.OperationalError):
            measure_draft_funnel(self.fx.conn, SINCE, UNTIL)

    def test_broken_handovers_table_raises(self):
        self.fx.break_table("local_draft_handovers")
        with self.assertRaises(sqlite3.OperationalError):
            measure_draft_funnel(self.fx.conn, SINCE, UNTIL)

    def test_invalid_since_raises(self):
        with self.assertRaises(ValueError):
            measure_draft_funnel(self.fx.conn, "not-a-timestamp", UNTIL)

    def test_invalid_until_raises(self):
        with self.assertRaises(ValueError):
            measure_draft_funnel(self.fx.conn, SINCE, "not-a-timestamp")

    def test_datetime_objects_accepted(self):
        self.fx.add_draft("applied_tests_pass", created_at=_ts(15))
        since = datetime(2026, 12, 14, tzinfo=timezone.utc)
        until = datetime(2026, 12, 21, tzinfo=timezone.utc)
        report = measure_draft_funnel(self.fx.conn, since, until)
        self.assertEqual(report.drafts_total, 1)

    def test_naive_datetimes_treated_as_utc(self):
        self.fx.add_draft("applied_tests_pass", created_at=_ts(15))
        report = measure_draft_funnel(
            self.fx.conn, datetime(2026, 12, 14), datetime(2026, 12, 21)
        )
        self.assertEqual(report.drafts_total, 1)

    def test_read_only_connection(self):
        """The measurement works on a mode=ro connection and does not write."""
        self.fx.add_draft("applied_tests_pass", created_at=_ts(15))
        self.fx.add_handover(created_at=_ts(15))
        self.fx.conn.close()
        uri = Path(self.fx.db_path).resolve().as_uri() + "?mode=ro"
        ro = sqlite3.connect(uri, uri=True)
        self.addCleanup(ro.close)
        report = measure_draft_funnel(ro, SINCE, UNTIL)
        self.assertEqual(report.drafts_total, 1)
        self.assertEqual(report.handovers_total, 1)

    def test_to_dict_round_trip(self):
        self.fx.add_draft("applied_tests_pass", created_at=_ts(15))
        self.fx.add_draft("too_slow", created_at=_ts(16))
        self.fx.add_handover(created_at=_ts(15))
        report = measure_draft_funnel(self.fx.conn, SINCE, UNTIL)
        d = report.to_dict()
        self.assertEqual(d["drafts_total"], 2)
        self.assertEqual(d["drafts_applied_tests"], 1)
        self.assertAlmostEqual(d["applied_tests_share"], 0.5)
        self.assertEqual(d["outcome_counts"], {"applied_tests_pass": 1, "too_slow": 1})
        self.assertEqual(d["handovers_total"], 1)
        self.assertEqual(d["handovers_in_window"], 1)
        # JSON-serializable
        json.dumps(d)

    def test_applied_tests_outcomes_constant(self):
        self.assertEqual(
            APPLIED_TESTS_OUTCOMES, ("applied_tests_pass", "applied_tests_fail")
        )


class VerifyScriptTests(unittest.TestCase):
    """Tests for scripts/verify_issue_1154_followup.py."""

    def setUp(self):
        self.fx = FunnelFixture(self)

    def _run_script(self, *argv: str) -> tuple[int, str, str]:
        import io
        from contextlib import redirect_stderr, redirect_stdout

        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import verify_issue_1154_followup as script
        finally:
            sys.path.remove(str(ROOT / "scripts"))
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = script.main(list(argv))
            except SystemExit as exc:
                code = int(exc.code or 0)
        return code, out.getvalue(), err.getvalue()

    def test_markdown_output(self):
        self.fx.add_draft("applied_tests_pass", created_at=_ts(15))
        self.fx.add_draft("too_slow", created_at=_ts(16))
        self.fx.add_handover(created_at=_ts(15))
        code, out, _ = self._run_script(
            "--db", self.fx.db_path, "--since", SINCE, "--until", UNTIL
        )
        self.assertEqual(code, 0)
        self.assertIn("drafts created in window: 2", out)
        self.assertIn("drafts reaching applied_tests_*: 1", out)
        self.assertIn("share 0.500", out)
        self.assertIn("local_draft_handovers total: 1", out)
        self.assertIn("local_draft_handovers in window: 1", out)
        self.assertIn("applied_tests_pass: 1", out)
        self.assertIn("too_slow: 1", out)

    def test_json_output(self):
        self.fx.add_draft("applied_tests_pass", created_at=_ts(15))
        self.fx.add_handover(created_at=_ts(15))
        code, out, _ = self._run_script(
            "--db", self.fx.db_path, "--since", SINCE, "--until", UNTIL, "--json"
        )
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertEqual(d["drafts_total"], 1)
        self.assertEqual(d["drafts_applied_tests"], 1)
        self.assertAlmostEqual(d["applied_tests_share"], 1.0)
        self.assertEqual(d["handovers_total"], 1)

    def test_missing_database_exits_usage(self):
        code, _, err = self._run_script(
            "--db", "/nonexistent/db.db", "--since", SINCE, "--until", UNTIL
        )
        self.assertEqual(code, 2)
        self.assertIn("database not found", err)

    def test_no_db_path_exits_usage(self):
        env_backup = {
            k: os.environ.get(k)
            for k in ("NEXUS_PROD_DB_SNAPSHOT", "AGENT_DB_PATH")
        }
        try:
            os.environ.pop("NEXUS_PROD_DB_SNAPSHOT", None)
            os.environ.pop("AGENT_DB_PATH", None)
            code, _, err = self._run_script("--since", SINCE, "--until", UNTIL)
            self.assertEqual(code, 2)
            self.assertIn("no database path", err)
        finally:
            for k, v in env_backup.items():
                if v is not None:
                    os.environ[k] = v

    def test_bad_since_exits_usage(self):
        code, _, err = self._run_script(
            "--db", self.fx.db_path, "--since", "bad", "--until", UNTIL
        )
        self.assertEqual(code, 2)

    def test_default_window_is_seven_days(self):
        """Without --since/--until the script uses a trailing 7-day window."""
        now = datetime.now(timezone.utc)
        created = (now - timedelta(days=3)).isoformat()
        self.fx.add_draft("applied_tests_pass", created_at=created)
        code, out, _ = self._run_script("--db", self.fx.db_path, "--json")
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertEqual(d["drafts_total"], 1)
        since = datetime.fromisoformat(d["since"])
        until = datetime.fromisoformat(d["until"])
        self.assertLessEqual((until - since).days, 7)
        self.assertGreater((until - since).total_seconds(), 6 * 86400)

    def test_reads_nexus_prod_db_snapshot_env(self):
        env_backup = os.environ.get("NEXUS_PROD_DB_SNAPSHOT")
        try:
            os.environ["NEXUS_PROD_DB_SNAPSHOT"] = self.fx.db_path
            self.fx.add_draft("applied_tests_pass", created_at=_ts(15))
            code, out, _ = self._run_script("--since", SINCE, "--until", UNTIL, "--json")
            self.assertEqual(code, 0)
            d = json.loads(out)
            self.assertEqual(d["drafts_total"], 1)
        finally:
            if env_backup is not None:
                os.environ["NEXUS_PROD_DB_SNAPSHOT"] = env_backup
            else:
                os.environ.pop("NEXUS_PROD_DB_SNAPSHOT", None)


if __name__ == "__main__":
    unittest.main()
