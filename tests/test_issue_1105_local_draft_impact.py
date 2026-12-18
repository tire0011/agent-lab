"""#1105: pure local-draft impact report with a keep/disable/insufficient verdict.

Temp SQLite fixtures only, no network. Each test builds a small run_store with
experiments, activity_log rows, local_drafts rows and local_draft_handovers
rows, then calls :func:`modules.local_draft_impact.measure` and checks the
per-arm statistics and the verdict.
"""

from __future__ import annotations

import hashlib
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
        created_at: str | None = None,
        started_at: str | None = None,
        adoption_status: str | None = None,
        activity: bool = True,
    ) -> None:
        """Insert one paid issue experiment plus its activity/adoption/handover rows.

        ``created_at``/``started_at`` override the day-based timestamps (for
        experiments outside the window); ``adoption_status`` inserts an
        adoption row with that status instead of the ``merged`` shorthand;
        ``activity=False`` skips the automatic activity_log rows (for
        half-written experiments).
        """
        created_at = created_at or _ts(created_day)
        started_at = started_at or _ts(started_day, started_hour)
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
        base = datetime.fromisoformat(started_at)
        if activity:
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
        if merged or adoption_status is not None:
            self.conn.execute(
                """
                INSERT INTO experiment_adoptions
                    (id, experiment_id, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    f"adoption-{experiment_id}",
                    experiment_id,
                    adoption_status or "adopted",
                    created_at,
                    created_at,
                ),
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

    def add_activity(
        self,
        experiment_id: str,
        timestamp: str,
        to_status: str,
        *,
        from_status: str | None = None,
    ) -> None:
        """Insert one raw activity_log row (possibly half-written/broken)."""
        self.conn.execute(
            """
            INSERT INTO activity_log
                (timestamp, entity_type, entity_id, event, from_status, to_status)
            VALUES (?, 'experiment', ?, 'status_changed', ?, ?)
            """,
            (timestamp, experiment_id, from_status, to_status),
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
        # 20 experiments per arm for clean percentages:
        # draft 16/20 = 80%, no_draft 15/20 = 75% -> only +5 points (< 15).
        # seconds: draft 540s vs no_draft 600s -> only -10% (< 25%).
        # Neither keep rule fires, so the verdict is disable.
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
        # One experiment that started before the window: excluded from both
        # arms even though it has a handover row.
        self.fx.add_experiment("old-1", 500, handover=True, merged=True,
                               implementing_seconds=600.0,
                               created_at="2026-07-29T00:00:00+00:00",
                               started_at="2026-07-30T00:00:00+00:00")
        # One experiment that starts exactly at `until`: the window is
        # half-open, so it is excluded too.
        self.fx.add_experiment("new-1", 501, handover=True, merged=True,
                               implementing_seconds=600.0,
                               created_at="2026-08-15T00:00:00+00:00",
                               started_at="2026-08-15T00:00:00+00:00")
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 5)
        self.assertEqual(report.no_draft.n, 5)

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


class GlobalFirstTryTests(unittest.TestCase):
    """#1105 review finding 1: a retry must never count as a first try.

    The first-try merge share is based on the issue's chronologically first
    paid experiment *globally* (all time, both arms), not on the earliest
    experiment that happens to sit in one arm inside the window.
    """

    def setUp(self):
        self.fx = ImpactFixture(self)

    def _fill_both_arms(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4,
                  implementing_seconds=600.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3,
                  implementing_seconds=600.0)

    def test_retry_with_first_try_in_other_arm_is_not_a_first_try(self):
        # Issue 700: the real first paid try ran WITHOUT a draft (no_draft
        # arm) and did not merge; the later retry received a draft handover
        # (draft arm) and merged. The retry sits alone in the draft arm for
        # this issue and must not be counted as a first try there.
        self._fill_both_arms()
        self.fx.add_experiment("first-700", 700, handover=False, merged=False,
                               implementing_seconds=600.0,
                               created_day=2, started_day=2)
        self.fx.add_experiment("retry-700", 700, handover=True, merged=True,
                               implementing_seconds=600.0,
                               created_day=3, started_day=4)
        report = measure(self.fx.conn, SINCE, UNTIL)
        # Both experiments still count toward n and the median seconds.
        self.assertEqual(report.draft.n, 6)
        self.assertEqual(report.no_draft.n, 6)
        # But only the real first try contributes a first-try data point,
        # and only to the arm it landed in.
        self.assertEqual(report.draft.first_try_count, 5)
        self.assertEqual(report.draft.first_try_merged, 4)
        self.assertEqual(report.no_draft.first_try_count, 6)
        self.assertEqual(report.no_draft.first_try_merged, 3)
        self.assertAlmostEqual(report.draft.first_try_merge_share, 4 / 5)
        self.assertAlmostEqual(report.no_draft.first_try_merge_share, 3 / 6)

    def test_retry_whose_first_try_predates_window_is_not_a_first_try(self):
        # Issue 800: the first paid try started before `since` (no draft, not
        # merged); the in-window retry got a draft and merged. The retry must
        # not become a first try just because the real first try is outside
        # the window, and the out-of-window first try must not leak into the
        # no_draft arm either.
        self._fill_both_arms()
        self.fx.add_experiment(
            "first-800", 800, handover=False, merged=False,
            implementing_seconds=600.0,
            created_at="2026-07-29T00:00:00+00:00",
            started_at="2026-07-30T00:00:00+00:00",
        )
        self.fx.add_experiment("retry-800", 800, handover=True, merged=True,
                               implementing_seconds=600.0,
                               created_day=4, started_day=5)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 6)
        self.assertEqual(report.no_draft.n, 5)  # first-800 is out of window
        self.assertEqual(report.draft.first_try_count, 5)
        self.assertEqual(report.draft.first_try_merged, 4)
        self.assertEqual(report.no_draft.first_try_count, 5)
        self.assertEqual(report.no_draft.first_try_merged, 3)

    def test_first_try_in_draft_arm_with_later_no_draft_retry(self):
        # Symmetric case: issue 900's first paid try received a draft and
        # merged; a later retry without a draft did not. The first try counts
        # only in the draft arm; the no_draft retry is not a first try.
        self._fill_both_arms()
        self.fx.add_experiment("first-900", 900, handover=True, merged=True,
                               implementing_seconds=600.0,
                               created_day=2, started_day=2)
        self.fx.add_experiment("retry-900", 900, handover=False, merged=False,
                               implementing_seconds=600.0,
                               created_day=5, started_day=6)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 6)
        self.assertEqual(report.no_draft.n, 6)
        self.assertEqual(report.draft.first_try_count, 6)
        self.assertEqual(report.draft.first_try_merged, 5)
        self.assertEqual(report.no_draft.first_try_count, 5)
        self.assertEqual(report.no_draft.first_try_merged, 3)

    def test_local_provider_experiment_does_not_block_first_try(self):
        # Issue 950: a free local attempt ran first, then the first PAID try
        # (with a draft) merged. Only paid starts compete for "first paid
        # experiment", so the paid try is the issue's first try.
        self._fill_both_arms()
        self.fx.add_experiment("local-950", 950, provider="local", handover=False,
                               merged=False, implementing_seconds=600.0,
                               created_day=2, started_day=2)
        self.fx.add_experiment("paid-950", 950, handover=True, merged=True,
                               implementing_seconds=600.0,
                               created_day=3, started_day=3)
        report = measure(self.fx.conn, SINCE, UNTIL)
        # The local attempt is not a paid start: not counted in n at all.
        self.assertEqual(report.draft.n, 6)
        self.assertEqual(report.no_draft.n, 5)
        self.assertEqual(report.draft.first_try_count, 6)
        self.assertEqual(report.draft.first_try_merged, 5)

    def test_first_try_tie_break_is_deterministic(self):
        # Two paid experiments of one issue with the same start timestamp:
        # the tie is broken by created_at, then id, so repeated measurement
        # picks the same first try.
        self._fill_both_arms()
        self.fx.add_experiment("tie-b", 960, handover=True, merged=False,
                               implementing_seconds=600.0,
                               created_day=3, started_day=4)
        self.fx.add_experiment("tie-a", 960, handover=True, merged=True,
                               implementing_seconds=600.0,
                               created_day=2, started_day=4)
        first = measure(self.fx.conn, SINCE, UNTIL)
        second = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(first.to_dict(), second.to_dict())
        # tie-a was created earlier, so it is the first try (and it merged).
        self.assertEqual(first.draft.first_try_count, 6)
        self.assertEqual(first.draft.first_try_merged, 5)


class RobustnessTests(unittest.TestCase):
    """Interrupted, crashed, half-written and repeated runs must be safe.

    ``measure`` and the script are pure and read-only: no writes, no
    mutations, identical results when run twice, and broken or incomplete
    rows are skipped instead of crashing the report.
    """

    def setUp(self):
        self.fx = ImpactFixture(self)

    def _fill_both_arms(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4,
                  implementing_seconds=600.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3,
                  implementing_seconds=600.0)

    def test_measure_is_read_only_and_idempotent(self):
        self._fill_both_arms()
        self.fx.add_draft("applied_tests_pass", day=1, issue=901)
        before = "\n".join(self.fx.conn.iterdump())
        first = measure(self.fx.conn, SINCE, UNTIL)
        second = measure(self.fx.conn, SINCE, UNTIL)
        after = "\n".join(self.fx.conn.iterdump())
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(before, after)

    def test_measure_preserves_callers_row_factory(self):
        # measure needs named-column access internally, but it must not
        # reconfigure the caller's connection: whatever row_factory was in
        # place before the call is still in place after it.
        self._fill_both_arms()
        conn = self.fx.conn
        self.assertIsNone(conn.row_factory)
        first = measure(conn, SINCE, UNTIL)
        self.assertIsNone(conn.row_factory)
        # The caller's own queries still return plain tuples.
        row = conn.execute("SELECT id FROM experiments LIMIT 1").fetchone()
        self.assertIsInstance(row, tuple)
        # A caller that already uses the Row factory keeps it, and the
        # report is identical either way.
        conn.row_factory = sqlite3.Row
        try:
            second = measure(conn, SINCE, UNTIL)
            self.assertIs(conn.row_factory, sqlite3.Row)
        finally:
            conn.row_factory = None
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_half_written_link_row_is_skipped(self):
        # A crashed write can leave a link row whose issue_number is not an
        # integer (SQLite stores TEXT in an INTEGER-affinity column). The
        # report must skip that row and fall back to source_type/goal
        # resolution instead of crashing.
        self._fill_both_arms()
        self.fx.conn.execute(
            """
            CREATE TABLE github_experiment_links (
                experiment_id TEXT PRIMARY KEY,
                issue_number INTEGER NOT NULL
            )
            """
        )
        self.fx.conn.execute(
            "INSERT INTO github_experiment_links (experiment_id, issue_number) "
            "VALUES ('linked-1', 'not-a-number')"
        )
        self.fx.add_experiment("linked-1", 777, handover=False, merged=True,
                               implementing_seconds=600.0)
        self.fx.conn.commit()
        report = measure(self.fx.conn, SINCE, UNTIL)
        # linked-1 resolves via source_type/source_id (issue 777) and lands
        # in no_draft as that issue's first paid try.
        self.assertEqual(report.no_draft.n, 6)
        self.assertEqual(report.no_draft.first_try_count, 6)
        self.assertEqual(report.no_draft.first_try_merged, 4)

    def test_measure_works_on_a_read_only_connection(self):
        self._fill_both_arms()
        self.fx.conn.close()
        ro = sqlite3.connect(f"file:{self.fx.db_path}?mode=ro", uri=True)
        self.addCleanup(ro.close)
        report = measure(ro, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 5)
        self.assertEqual(report.no_draft.n, 5)
        self.assertEqual(report.verdict, VERDICT_KEEP)

    def test_half_written_experiment_rows_are_skipped_not_fatal(self):
        self._fill_both_arms()
        # Crashed mid-implementation: implementing row, no verifying row.
        self.fx.add_experiment("crash-1", 310, handover=True, merged=False,
                               implementing_seconds=None)
        # No activity rows at all (crashed before the first transition).
        self.fx.add_experiment("crash-2", 311, handover=False, merged=False,
                               activity=False)
        # Broken timestamp in the activity log.
        self.fx.add_experiment("crash-3", 312, handover=True, merged=False,
                               activity=False)
        self.fx.add_activity("crash-3", "not-a-timestamp", "implementing",
                             from_status="queued")
        self.fx.add_activity("crash-3", _ts(3), "verifying",
                             from_status="implementing")
        # Verifying recorded before implementing (out-of-order half write).
        self.fx.add_experiment("crash-4", 313, handover=False, merged=False,
                               implementing_seconds=None)
        self.fx.add_activity("crash-4", "2026-08-01T12:00:00+00:00", "verifying",
                             from_status="implementing")
        report = measure(self.fx.conn, SINCE, UNTIL)
        # All four still count toward n; none contributes seconds.
        self.assertEqual(report.draft.n, 7)
        self.assertEqual(report.no_draft.n, 7)
        self.assertAlmostEqual(report.draft.median_implementation_seconds, 600.0)
        self.assertAlmostEqual(report.no_draft.median_implementation_seconds, 600.0)

    def test_running_and_interrupted_drafts(self):
        self._fill_both_arms()
        self.fx.add_draft("applied_tests_pass", day=1, issue=901)
        self.fx.add_draft("interrupted", day=2, issue=902)
        # A draft claimed but never finished (process killed mid-run).
        self.fx.conn.execute(
            """
            INSERT INTO local_drafts (issue, main_sha, outcome, created_at, finished_at)
            VALUES (903, 'sha-903', 'running', ?, NULL)
            """,
            (_ts(3),),
        )
        self.fx.conn.commit()
        report = measure(self.fx.conn, SINCE, UNTIL)
        # 'running' is not finished; 'interrupted' is finished but not a pass.
        self.assertEqual(report.finished_drafts, 2)
        self.assertEqual(report.applied_tests_pass, 1)
        self.assertAlmostEqual(report.applied_tests_pass_share, 0.5)

    def test_adoption_with_non_merged_status_is_not_merged(self):
        self._fill_both_arms()
        self.fx.add_experiment("pending-1", 320, handover=True,
                               adoption_status="pending",
                               implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 6)
        self.assertEqual(report.draft.first_try_count, 6)
        self.assertEqual(report.draft.first_try_merged, 4)

    def test_minimal_database_without_optional_tables(self):
        # A database that only has the experiments table (older schema, or a
        # crash before the migrations ran) must not crash the report.
        tmp = tempfile.TemporaryDirectory(prefix="nexus-impact-min-")
        self.addCleanup(tmp.cleanup)
        db_path = str(Path(tmp.name) / "minimal.db")
        conn = sqlite3.connect(db_path)
        self.addCleanup(conn.close)
        conn.execute(
            """
            CREATE TABLE experiments (
                id TEXT PRIMARY KEY,
                goal TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                source_type TEXT NULL,
                source_id TEXT NULL,
                implementation_provider TEXT NULL,
                implementation_started_at TEXT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO experiments
                (id, goal, status, created_at, source_type, source_id,
                 implementation_provider, implementation_started_at)
            VALUES ('only-1', 'Implement GitHub Issue #330: task', 'implementing',
                    ?, 'issue', '330', 'codex', ?)
            """,
            (_ts(2), _ts(2)),
        )
        conn.commit()
        report = measure(conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 0)
        self.assertEqual(report.no_draft.n, 1)
        self.assertEqual(report.verdict, VERDICT_INSUFFICIENT)
        self.assertIsNone(report.no_draft.median_implementation_seconds)
        self.assertIsNone(report.applied_tests_pass_share)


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

    def test_script_run_twice_is_identical_and_leaves_db_untouched(self):
        # Re-running the report (e.g. after an interrupted first run) must
        # give byte-identical output and never modify the database.
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4,
                  implementing_seconds=600.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3,
                  implementing_seconds=600.0)
        self.fx.conn.close()
        script = ROOT / "scripts" / "local_draft_report.py"

        def _digest() -> str:
            return hashlib.sha256(Path(self.fx.db_path).read_bytes()).hexdigest()

        before = _digest()
        outputs = []
        for _ in range(2):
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
            outputs.append(proc.stdout)
        self.assertEqual(outputs[0], outputs[1])
        data = json.loads(outputs[0])
        self.assertIn("draft", data)
        self.assertIn("no_draft", data)
        self.assertEqual(_digest(), before)


if __name__ == "__main__":
    unittest.main()
