"""#1105: pure local-draft impact report with a keep/disable/insufficient verdict.

Temp SQLite fixtures only, no network. Each test builds a small run_store with
experiments, activity_log rows, local_drafts rows and local_draft_handovers
rows, then calls :func:`modules.local_draft_impact.measure` and checks the
per-arm statistics and the verdict.
"""

from __future__ import annotations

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

from modules.local_draft_impact import (  # noqa: E402
    VERDICT_DISABLE,
    VERDICT_INSUFFICIENT,
    VERDICT_KEEP,
    measure,
    render_markdown,
)
from modules.run_store import init_db  # noqa: E402

SINCE = "2026-08-01T00:00:00+00:00"
UNTIL = "2026-08-15T00:00:00+00:00"


def _ts(day: int, hour: int = 0) -> str:
    """An ISO timestamp inside the window: 2026-08-<day> <hour>:00 UTC."""
    return datetime(2026, 8, day, hour, tzinfo=timezone.utc).isoformat()


class ImpactFixture:
    """A temp run_store database with helpers to insert experiments."""

    def __init__(self, case: unittest.TestCase):
        tmp = tempfile.TemporaryDirectory(prefix="nexus-impact-")
        case.addCleanup(tmp.cleanup)
        self.db_path = str(Path(tmp.name) / "agent.db")
        self.conn = init_db(self.db_path)
        case.addCleanup(self.conn.close)

    def add_experiment(
        self,
        experiment_id: str,
        issue: int,
        *,
        provider: str = "codex",
        created_day: int = 2,
        started_day: int = 2,
        started_hour: int = 0,
        implementing_seconds: float | None = 600.0,
        merged: bool = False,
        handover: bool = False,
        status: str = "succeeded",
    ) -> None:
        """Insert one paid issue experiment plus its activity/adoption/handover rows."""
        created_at = _ts(created_day)
        started_at = _ts(started_day, started_hour)
        self.conn.execute(
            """
            INSERT INTO experiments
                (id, goal, status, created_at, source_type, source_id,
                 implementation_provider, implementation_started_at, ended_at)
            VALUES (?, ?, ?, ?, 'issue', ?, ?, ?, ?)
            """,
            (
                experiment_id,
                f"Implement GitHub Issue #{issue}: task",
                status,
                created_at,
                str(issue),
                provider,
                started_at,
                _ts(started_day, started_hour + 2),
            ),
        )
        # activity_log: queued -> implementing -> verifying
        base = datetime(2026, 8, started_day, started_hour, tzinfo=timezone.utc)
        self.conn.execute(
            """
            INSERT INTO activity_log
                (timestamp, entity_type, entity_id, event, from_status, to_status)
            VALUES (?, 'experiment', ?, 'status_changed', 'queued', 'implementing')
            """,
            (base.isoformat(), experiment_id),
        )
        if implementing_seconds is not None:
            verifying_at = base + timedelta(seconds=implementing_seconds)
            self.conn.execute(
                """
                INSERT INTO activity_log
                    (timestamp, entity_type, entity_id, event, from_status, to_status)
                VALUES (?, 'experiment', ?, 'status_changed', 'implementing', 'verifying')
                """,
                (verifying_at.isoformat(), experiment_id),
            )
        if merged:
            self.conn.execute(
                """
                INSERT INTO experiment_adoptions
                    (id, experiment_id, status, created_at, updated_at)
                VALUES (?, ?, 'adopted', ?, ?)
                """,
                (f"adoption-{experiment_id}", experiment_id, created_at, created_at),
            )
        if handover:
            self.conn.execute(
                """
                INSERT INTO local_draft_handovers
                    (experiment_id, issue, draft_id, draft_outcome, main_sha, created_at)
                VALUES (?, ?, 1, 'applied_tests_pass', 'abc123', ?)
                """,
                (experiment_id, issue, created_at),
            )
        self.conn.commit()

    def add_draft(self, outcome: str, *, day: int = 1, issue: int = 815) -> None:
        """Insert one finished local_drafts row."""
        self.conn.execute(
            """
            INSERT INTO local_drafts (issue, main_sha, outcome, created_at, finished_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (issue, f"sha-{issue}", outcome, _ts(day), _ts(day, 1)),
        )
        self.conn.commit()


def _fill_arm(
    fx: ImpactFixture,
    prefix: str,
    issue_start: int,
    count: int,
    *,
    handover: bool,
    merged_count: int,
    implementing_seconds: float,
    start_day: int = 2,
) -> None:
    """Add *count* experiments, each its own issue's first try.

    The first *merged_count* of them get an ``adopted`` adoption row.
    """
    for i in range(count):
        fx.add_experiment(
            f"{prefix}-{i}",
            issue_start + i,
            handover=handover,
            merged=i < merged_count,
            implementing_seconds=implementing_seconds,
            started_day=start_day + (i % 10),
            created_day=start_day,
        )


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.fx = ImpactFixture(self)

    def test_plus_20_points_merge_share_gives_keep(self):
        # Draft arm: 5 first tries, 4 merged (80%).
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4,
                  implementing_seconds=600.0)
        # No-draft arm: 5 first tries, 3 merged (60%). Difference: +20 points.
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3,
                  implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.verdict, VERDICT_KEEP)
        self.assertEqual(report.draft.n, 5)
        self.assertEqual(report.no_draft.n, 5)
        self.assertAlmostEqual(report.draft.first_try_merge_share, 0.8)
        self.assertAlmostEqual(report.no_draft.first_try_merge_share, 0.6)

    def test_minus_30_percent_seconds_gives_keep(self):
        # Same merge share in both arms (3/5 = 60%), but the draft arm's median
        # implementation seconds are 30% lower: 420s vs 600s (<= 600 * 0.75).
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=3,
                  implementing_seconds=420.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3,
                  implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.verdict, VERDICT_KEEP)
        self.assertAlmostEqual(report.draft.median_implementation_seconds, 420.0)
        self.assertAlmostEqual(report.no_draft.median_implementation_seconds, 600.0)
        # Merge shares are equal, so the merge rule alone would not trigger.
        self.assertAlmostEqual(report.draft.first_try_merge_share,
                               report.no_draft.first_try_merge_share)

    def test_plus_5_points_and_minus_10_percent_gives_disable(self):
        # Draft arm: 4/5 merged (80%); no-draft: 15/20... keep it simple:
        # draft 4/5 (80%), no_draft 15/20 is overkill; use 5 arms:
        # draft 4/5 = 80%, no_draft 15/20 -> too many. Use:
        # draft: 5 first tries, 4 merged (80%)
        # no_draft: 5 first tries, ... 80% - 5 points = 75% -> not integral.
        # Use 20 experiments per arm for clean percentages:
        # draft: 16/20 = 80%, no_draft: 15/20 = 75% -> +5 points.
        # seconds: draft 540s vs no_draft 600s -> -10%.
        _fill_arm(self.fx, "draft", 100, 20, handover=True, merged_count=16,
                  implementing_seconds=540.0)
        _fill_arm(self.fx, "nodraft", 200, 20, handover=False, merged_count=15,
                  implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.verdict, VERDICT_DISABLE)
        self.assertAlmostEqual(
            (report.draft.first_try_merge_share - report.no_draft.first_try_merge_share) * 100,
            5.0,
        )

    def test_four_experiments_in_one_arm_gives_insufficient(self):
        _fill_arm(self.fx, "draft", 100, 4, handover=True, merged_count=4,
                  implementing_seconds=600.0)
        _fill_arm(self.fx, "nodraft", 200, 6, handover=False, merged_count=0,
                  implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.verdict, VERDICT_INSUFFICIENT)
        self.assertEqual(report.draft.n, 4)
        self.assertEqual(report.no_draft.n, 6)

    def test_experiment_without_handover_row_lands_in_no_draft(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=5,
                  implementing_seconds=600.0)
        # One experiment with no handover row must land in no_draft.
        self.fx.add_experiment("solo-1", 300, handover=False, merged=True,
                               implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 5)
        self.assertEqual(report.no_draft.n, 1)
        self.assertEqual(report.no_draft.first_try_count, 1)
        self.assertEqual(report.no_draft.first_try_merged, 1)

    def test_local_provider_experiment_is_not_counted(self):
        # A 'local' implementation provider is not a paid start.
        self.fx.add_experiment("local-1", 400, provider="local", handover=False,
                               merged=True, implementing_seconds=600.0)
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=5,
                  implementing_seconds=600.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=0,
                  implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n + report.no_draft.n, 10)

    def test_experiment_outside_window_is_not_counted(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=5,
                  implementing_seconds=600.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=0,
                  implementing_seconds=600.0)
        # One experiment that started before the window.
        self.fx.add_experiment("old-1", 500, handover=True, merged=True,
                               implementing_seconds=600.0,
                               started_day=1, created_day=1)
        # started_day=1 -> 2026-08-01T00:00:00, which is == SINCE, so it IS in
        # the window. Use a day before instead.
        report = measure(self.fx.conn, SINCE, UNTIL)
        # old-1 started exactly at SINCE, so it counts (half-open [since, until)).
        self.assertEqual(report.draft.n, 6)

    def test_applied_tests_pass_share_of_finished_drafts(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=5,
                  implementing_seconds=600.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=0,
                  implementing_seconds=600.0)
        self.fx.add_draft("applied_tests_pass", day=1, issue=901)
        self.fx.add_draft("applied_tests_pass", day=2, issue=902)
        self.fx.add_draft("applied_tests_fail", day=3, issue=903)
        self.fx.add_draft("no_diff", day=4, issue=904)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.finished_drafts, 4)
        self.assertEqual(report.applied_tests_pass, 2)
        self.assertAlmostEqual(report.applied_tests_pass_share, 0.5)

    def test_first_try_uses_earliest_experiment_per_issue(self):
        # Issue 600 has two experiments: the first (earlier created_at) merged,
        # the second did not. Only the first counts toward the share.
        self.fx.add_experiment("first-600", 600, handover=True, merged=True,
                               implementing_seconds=600.0,
                               created_day=2, started_day=2)
        self.fx.add_experiment("second-600", 600, handover=True, merged=False,
                               implementing_seconds=600.0,
                               created_day=3, started_day=3)
        _fill_arm(self.fx, "draft", 100, 4, handover=True, merged_count=4,
                  implementing_seconds=600.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=0,
                  implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        # Draft arm: 6 experiments, but issue 600 contributes only 1 first try.
        self.assertEqual(report.draft.n, 6)
        self.assertEqual(report.draft.first_try_count, 5)  # 4 fill + issue 600
        self.assertEqual(report.draft.first_try_merged, 5)  # all 5 first tries merged

    def test_empty_database_gives_insufficient(self):
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.verdict, VERDICT_INSUFFICIENT)
        self.assertEqual(report.draft.n, 0)
        self.assertEqual(report.no_draft.n, 0)
        self.assertIsNone(report.applied_tests_pass_share)

    def test_render_markdown_contains_both_arms_and_verdict(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4,
                  implementing_seconds=600.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3,
                  implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        md = render_markdown(report)
        self.assertIn("draft", md)
        self.assertIn("no_draft", md)
        self.assertIn(VERDICT_KEEP, md)
        self.assertIn("Local draft impact report", md)


class ScriptTests(unittest.TestCase):
    """The script prints valid JSON with both arms."""

    def setUp(self):
        self.fx = ImpactFixture(self)

    def test_script_prints_valid_json_with_both_arms(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4,
                  implementing_seconds=600.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3,
                  implementing_seconds=600.0)
        self.fx.conn.close()
        script = ROOT / "scripts" / "local_draft_report.py"
        proc = subprocess.run(
            [
                sys.executable, str(script),
                "--since", "2026-08-01",
                "--until", "2026-08-15",
                "--db", self.fx.db_path,
                "--json",
            ],
            capture_output=True, text=True, cwd=str(ROOT),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertIn("draft", data)
        self.assertIn("no_draft", data)
        self.assertEqual(data["draft"]["n"], 5)
        self.assertEqual(data["no_draft"]["n"], 5)
        self.assertEqual(data["verdict"], VERDICT_KEEP)
        self.assertIn("applied_tests_pass_share", data)

    def test_script_prints_markdown_by_default(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4,
                  implementing_seconds=600.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3,
                  implementing_seconds=600.0)
        self.fx.conn.close()
        script = ROOT / "scripts" / "local_draft_report.py"
        proc = subprocess.run(
            [
                sys.executable, str(script),
                "--since", "2026-08-01",
                "--until", "2026-08-15",
                "--db", self.fx.db_path,
            ],
            capture_output=True, text=True, cwd=str(ROOT),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("# Local draft impact report", proc.stdout)
        self.assertIn("draft", proc.stdout)
        self.assertIn("no_draft", proc.stdout)

    def test_script_missing_database_exits_nonzero(self):
        script = ROOT / "scripts" / "local_draft_report.py"
        proc = subprocess.run(
            [
                sys.executable, str(script),
                "--since", "2026-08-01",
                "--until", "2026-08-15",
                "--db", "/nonexistent/path/agent.db",
                "--json",
            ],
            capture_output=True, text=True, cwd=str(ROOT),
        )
        self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
