"""#1109 (#1105 part A): pure local_draft_impact.measure() with true first-try semantics.

Temp SQLite fixtures only, no network. Each test builds a small run_store with
experiments, activity_log rows, local_drafts rows and local_draft_handovers
rows, then calls :func:`modules.local_draft_impact.measure` and checks the
per-arm statistics and the verdict.

The first-try semantics under test (the #1108 review blocker): an experiment
counts as a first try only when it is its issue's earliest experiment across
the WHOLE experiments table - ignoring the window, the arm and the provider.
A retry whose issue's real first experiment sits in the other arm, predates
``since`` or was never a paid start is never a first try.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("AGENT_API_KEY", "test-key")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.local_draft_impact import (  # noqa: E402
    VERDICT_DISABLE,
    VERDICT_INSUFFICIENT,
    VERDICT_KEEP,
    ArmStats,
    _verdict,
    measure,
)
from modules.run_store import init_db  # noqa: E402

SINCE = "2026-08-01T00:00:00+00:00"
UNTIL = "2026-08-15T00:00:00+00:00"


def _ts(day: int, hour: int = 0) -> str:
    """An ISO timestamp: 2026-08-<day> <hour>:00 UTC (day < 1 lands in July)."""
    if day < 1:
        return (datetime(2026, 7, 31, hour, tzinfo=timezone.utc) + timedelta(days=day)).isoformat()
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
        issue: int | None,
        *,
        provider: str | None = "codex",
        created_at: str | None = None,
        started_at: str | None = None,
        implementing_seconds: float | None = 600.0,
        merged: bool = False,
        handover: bool = False,
        status: str = "succeeded",
        activity: bool = True,
    ) -> None:
        """Insert one experiment plus its activity/adoption/handover rows.

        ``issue`` None writes no source_type/source_id and a goal without an
        issue mark (an experiment that resolves to no issue). ``started_at``
        None leaves ``implementation_started_at`` NULL (never started).
        ``activity=False`` skips the automatic activity_log rows.
        """
        created_at = created_at or _ts(2)
        self.conn.execute(
            """
            INSERT INTO experiments
                (id, goal, status, created_at, source_type, source_id,
                 implementation_provider, implementation_started_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                experiment_id,
                (f"Implement GitHub Issue #{issue}: task" if issue is not None
                 else "Implement some untracked task"),
                status,
                created_at,
                "issue" if issue is not None else None,
                str(issue) if issue is not None else None,
                provider,
                started_at,
            ),
        )
        if activity and started_at is not None:
            base = datetime.fromisoformat(started_at)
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
                (experiment_id, issue if issue is not None else 0, created_at),
            )
        self.conn.commit()

    def add_draft(self, outcome: str, *, created_at: str, issue: int = 815) -> None:
        """Insert one local_drafts row with the given outcome."""
        finished_at = (
            (datetime.fromisoformat(created_at) + timedelta(hours=1)).isoformat()
            if outcome != "running"
            else None
        )
        self.conn.execute(
            """
            INSERT INTO local_drafts (issue, main_sha, outcome, created_at, finished_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (issue, f"sha-{issue}", outcome, created_at, finished_at),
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
        """Insert one raw activity_log row (for half-written histories)."""
        self.conn.execute(
            """
            INSERT INTO activity_log
                (timestamp, entity_type, entity_id, event, from_status, to_status)
            VALUES (?, 'experiment', ?, 'status_changed', ?, ?)
            """,
            (timestamp, experiment_id, from_status, to_status),
        )
        self.conn.commit()

    def break_table(self, name: str) -> None:
        """Replace a table with a same-named table lacking the queried columns.

        Simulates a drifted/corrupt schema: the table EXISTS (so the
        missing-table handling must not apply) but every query against it
        fails with ``sqlite3.OperationalError``.
        """
        self.conn.execute(f"DROP TABLE IF EXISTS {name}")
        self.conn.execute(f"CREATE TABLE {name} (unexpected_column TEXT)")
        self.conn.commit()

    def drop_table(self, name: str) -> None:
        """Drop a table entirely (the missing-table path)."""
        self.conn.execute(f"DROP TABLE IF EXISTS {name}")
        self.conn.commit()


def _fill_arm(
    fx: ImpactFixture,
    prefix: str,
    issue_start: int,
    count: int,
    *,
    handover: bool,
    merged_count: int,
    implementing_seconds: float = 600.0,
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
            created_at=_ts(start_day),
            started_at=_ts(start_day + (i % 10), i % 24),
        )


class VerdictTests(unittest.TestCase):
    """The #815 rule, applied to the attempt merge share and median seconds."""

    def setUp(self):
        self.fx = ImpactFixture(self)

    def test_plus_20_points_attempt_merge_share_gives_keep(self):
        # Draft arm: 5 first tries, 4 merged (80% attempt share).
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4)
        # No-draft arm: 5 first tries, 3 merged (60%). Difference: +20 points.
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.verdict, VERDICT_KEEP)
        self.assertEqual(report.draft.n, 5)
        self.assertEqual(report.no_draft.n, 5)
        self.assertAlmostEqual(report.draft.attempt_merge_share, 0.8)
        self.assertAlmostEqual(report.no_draft.attempt_merge_share, 0.6)

    def test_minus_30_percent_seconds_gives_keep(self):
        # Same attempt merge share in both arms (3/5 = 60%), but the draft
        # arm's median seconds are 30% lower: 420s vs 600s (<= 600 * 0.75).
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=3,
                  implementing_seconds=420.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3,
                  implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.verdict, VERDICT_KEEP)
        self.assertAlmostEqual(
            report.draft.median_implementing_to_verifying_seconds, 420.0
        )
        self.assertAlmostEqual(
            report.no_draft.median_implementing_to_verifying_seconds, 600.0
        )
        self.assertAlmostEqual(
            report.draft.attempt_merge_share, report.no_draft.attempt_merge_share
        )

    def test_plus_5_points_and_minus_10_percent_gives_disable(self):
        # 20 experiments per arm for clean percentages:
        # draft 16/20 = 80%, no_draft 15/20 = 75% -> only +5 points (< 15).
        # seconds: draft 540s vs no_draft 600s -> only -10% (< 25%).
        _fill_arm(self.fx, "draft", 100, 20, handover=True, merged_count=16,
                  implementing_seconds=540.0)
        _fill_arm(self.fx, "nodraft", 200, 20, handover=False, merged_count=15,
                  implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.verdict, VERDICT_DISABLE)
        self.assertAlmostEqual(
            (report.draft.attempt_merge_share - report.no_draft.attempt_merge_share) * 100,
            5.0,
        )

    def test_exactly_plus_15_points_attempt_merge_share_gives_keep(self):
        # The #1109 review blocker: 12/20 vs 9/20 is EXACTLY +15 points, but
        # the float share difference computes as 14.999999999999996 and the
        # old float comparison disabled the drafts. The verdict must compare
        # the raw counts exactly, so the inclusive boundary keeps.
        self.assertLess((12 / 20 - 9 / 20) * 100.0, 15.0)  # documents the trap
        _fill_arm(self.fx, "draft", 100, 20, handover=True, merged_count=12,
                  implementing_seconds=600.0)
        _fill_arm(self.fx, "nodraft", 200, 20, handover=False, merged_count=9,
                  implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertAlmostEqual(report.draft.attempt_merge_share, 0.6)
        self.assertAlmostEqual(report.no_draft.attempt_merge_share, 0.45)
        self.assertEqual(report.verdict, VERDICT_KEEP)

    def test_exactly_minus_25_percent_seconds_gives_keep(self):
        # Equal attempt merge shares (3/5 both), so only the seconds rule can
        # fire: 450s vs 600s is EXACTLY 25% lower -> the inclusive boundary
        # keeps.
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=3,
                  implementing_seconds=450.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3,
                  implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertAlmostEqual(
            report.draft.median_implementing_to_verifying_seconds, 450.0
        )
        self.assertAlmostEqual(
            report.no_draft.median_implementing_to_verifying_seconds, 600.0
        )
        self.assertEqual(report.verdict, VERDICT_KEEP)

    def test_shallower_than_25_percent_seconds_gives_disable(self):
        # Equal attempt merge shares; 460s vs 600s is only ~23.3% lower, just
        # above the inclusive -25% boundary -> disable.
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=3,
                  implementing_seconds=460.0)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3,
                  implementing_seconds=600.0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.verdict, VERDICT_DISABLE)

    def test_four_in_one_arm_gives_insufficient(self):
        # 4 vs 6 with a +100 point merge-share skew: insufficient is checked
        # before any keep rule, because a 4-experiment arm means nothing.
        _fill_arm(self.fx, "draft", 100, 4, handover=True, merged_count=4)
        _fill_arm(self.fx, "nodraft", 200, 6, handover=False, merged_count=0)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.verdict, VERDICT_INSUFFICIENT)
        self.assertEqual(report.draft.n, 4)
        self.assertEqual(report.no_draft.n, 6)

    def test_experiment_without_handover_row_lands_in_no_draft(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=5)
        # One experiment with no handover row must land in no_draft.
        self.fx.add_experiment("solo-1", 300, handover=False, merged=True,
                               created_at=_ts(2), started_at=_ts(2))
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 5)
        self.assertEqual(report.no_draft.n, 1)
        self.assertEqual(report.no_draft.retries, 0)
        self.assertEqual(report.no_draft.first_try_count, 1)
        self.assertEqual(report.no_draft.first_try_merged, 1)
        self.assertAlmostEqual(report.no_draft.attempt_merge_share, 1.0)

    def test_verdict_uses_attempt_share_not_first_try_share(self):
        # Draft arm: 5 first tries, 3 merged (60% first-try share) PLUS 5
        # retries of the same issues, all merged -> attempt share 8/10 = 80%.
        # No-draft arm: 5 first tries, 3 merged -> 60% on both shares.
        # The first-try shares are EQUAL, so only the attempt-share rule can
        # fire: +20 points -> keep. This pins the #1109 verdict rule.
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=3)
        for i in range(5):
            self.fx.add_experiment(
                f"draft-retry-{i}", 100 + i, handover=True, merged=True,
                created_at=_ts(5), started_at=_ts(5, i),
            )
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 10)
        self.assertEqual(report.draft.retries, 5)
        self.assertAlmostEqual(report.draft.first_try_merge_share, 0.6)
        self.assertAlmostEqual(report.no_draft.first_try_merge_share, 0.6)
        self.assertAlmostEqual(report.draft.attempt_merge_share, 0.8)
        self.assertAlmostEqual(report.no_draft.attempt_merge_share, 0.6)
        self.assertEqual(report.verdict, VERDICT_KEEP)


class FirstTrySemanticsTests(unittest.TestCase):
    """True first-try semantics: the issue's earliest experiment ever.

    The #1108 blocker: grouping by issue within one arm and the window made
    retries count as first tries. The first try is the earliest experiment
    of the issue across the whole table, ignoring window, arm and provider.
    """

    def setUp(self):
        self.fx = ImpactFixture(self)

    def _fill_both_arms(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3)

    def test_retry_in_draft_arm_whose_first_try_is_in_no_draft(self):
        # Issue 700: the real first try ran WITHOUT a draft (no_draft arm)
        # and did not merge; the later retry received a draft handover
        # (draft arm) and merged. The retry sits alone in the draft arm for
        # this issue and must not be counted as a first try there.
        self._fill_both_arms()
        self.fx.add_experiment("first-700", 700, handover=False, merged=False,
                               created_at=_ts(2), started_at=_ts(2))
        self.fx.add_experiment("retry-700", 700, handover=True, merged=True,
                               created_at=_ts(3), started_at=_ts(4))
        report = measure(self.fx.conn, SINCE, UNTIL)
        # Both experiments still count toward n, retries and attempt share.
        self.assertEqual(report.draft.n, 6)
        self.assertEqual(report.no_draft.n, 6)
        self.assertEqual(report.draft.retries, 1)
        self.assertEqual(report.no_draft.retries, 0)
        # Only the real first try contributes a first-try data point, and
        # only to the arm it landed in.
        self.assertEqual(report.draft.first_try_count, 5)
        self.assertEqual(report.draft.first_try_merged, 4)
        self.assertEqual(report.no_draft.first_try_count, 6)
        self.assertEqual(report.no_draft.first_try_merged, 3)
        self.assertAlmostEqual(report.draft.first_try_merge_share, 4 / 5)
        self.assertAlmostEqual(report.no_draft.first_try_merge_share, 3 / 6)
        # The merged retry counts toward the attempt share, not the first try.
        self.assertAlmostEqual(report.draft.attempt_merge_share, 5 / 6)
        self.assertAlmostEqual(report.no_draft.attempt_merge_share, 3 / 6)

    def test_retry_in_draft_arm_whose_first_try_predates_since(self):
        # Issue 800: the first try started before `since` (no draft, not
        # merged); the in-window retry got a draft and merged. The retry must
        # not become a first try just because the real first try is outside
        # the window, and the out-of-window first try must not leak into the
        # no_draft arm either.
        self._fill_both_arms()
        self.fx.add_experiment("first-800", 800, handover=False, merged=False,
                               created_at=_ts(-2), started_at=_ts(-1))
        self.fx.add_experiment("retry-800", 800, handover=True, merged=True,
                               created_at=_ts(4), started_at=_ts(5))
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 6)
        self.assertEqual(report.draft.retries, 1)
        self.assertEqual(report.draft.first_try_count, 5)
        self.assertEqual(report.draft.first_try_merged, 4)
        # The pre-window first try is in NEITHER arm.
        self.assertEqual(report.no_draft.n, 5)
        self.assertEqual(report.no_draft.retries, 0)
        self.assertAlmostEqual(report.draft.attempt_merge_share, 5 / 6)

    def test_first_try_is_earliest_experiment_even_when_it_was_not_paid(self):
        # Issue 900: the issue's first experiment ever was a LOCAL (free)
        # run; the later paid start received a draft. Across the whole table
        # the local run is the first try, so the paid start is a retry and
        # contributes no first-try data point - and the local run itself is
        # in neither arm (it is not a paid start).
        self._fill_both_arms()
        self.fx.add_experiment("local-900", 900, provider="local", merged=False,
                               created_at=_ts(-2), started_at=_ts(-1))
        self.fx.add_experiment("paid-900", 900, provider="codex", handover=True,
                               merged=True, created_at=_ts(3), started_at=_ts(3))
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 6)
        self.assertEqual(report.draft.retries, 1)
        self.assertEqual(report.draft.first_try_count, 5)
        self.assertEqual(report.no_draft.n, 5)
        self.assertEqual(report.draft.n + report.no_draft.n, 11)

    def test_arm_with_only_retries_has_no_first_try_share(self):
        # Issue 950: first try before the window; two in-window retries with
        # drafts. The draft arm has retries but zero first tries, so its
        # first_try_merge_share is None while the attempt share is defined.
        self.fx.add_experiment("first-950", 950, handover=False, merged=False,
                               created_at=_ts(-2), started_at=_ts(-1))
        self.fx.add_experiment("retry-950a", 950, handover=True, merged=True,
                               created_at=_ts(3), started_at=_ts(3))
        self.fx.add_experiment("retry-950b", 950, handover=True, merged=False,
                               created_at=_ts(4), started_at=_ts(4))
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 2)
        self.assertEqual(report.draft.retries, 2)
        self.assertEqual(report.draft.first_try_count, 0)
        self.assertIsNone(report.draft.first_try_merge_share)
        self.assertAlmostEqual(report.draft.attempt_merge_share, 0.5)
        self.assertEqual(report.verdict, VERDICT_INSUFFICIENT)


class WindowAndArmTests(unittest.TestCase):
    def setUp(self):
        self.fx = ImpactFixture(self)

    def test_window_is_half_open_on_implementation_started_at(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=5)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=0)
        # Started exactly at `since`: inside the half-open window.
        self.fx.add_experiment("at-since", 500, handover=True, merged=True,
                               created_at=_ts(1), started_at=SINCE)
        # Started exactly at `until`: outside.
        self.fx.add_experiment("at-until", 501, handover=True, merged=True,
                               created_at=_ts(14), started_at=UNTIL)
        # Started before `since`: outside, even with a handover row.
        self.fx.add_experiment("before-since", 502, handover=True, merged=True,
                               created_at=_ts(-2), started_at=_ts(-1))
        # Paid provider but never started: outside.
        self.fx.add_experiment("never-started", 503, handover=True, merged=True,
                               created_at=_ts(3), started_at=None)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 6)
        self.assertEqual(report.no_draft.n, 5)

    def test_local_provider_and_issue_less_experiments_are_not_counted(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=5)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=0)
        # A local (free) start is not a paid start, even with a handover row.
        self.fx.add_experiment("local-1", 400, provider="local", handover=True,
                               merged=True, created_at=_ts(3), started_at=_ts(3))
        # An experiment that resolves to no issue is in neither arm.
        self.fx.add_experiment("no-issue-1", None, handover=False, merged=True,
                               created_at=_ts(3), started_at=_ts(3))
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 5)
        self.assertEqual(report.no_draft.n, 5)

    def test_median_seconds_come_from_activity_log(self):
        # Two experiments with known implementing->verifying spans (600s and
        # 300s -> median 450s) and one with no verifying transition (counts
        # toward n but not toward the median).
        self.fx.add_experiment("sec-a", 600, handover=True, merged=True,
                               implementing_seconds=600.0,
                               created_at=_ts(2), started_at=_ts(2))
        self.fx.add_experiment("sec-b", 601, handover=True, merged=True,
                               implementing_seconds=300.0,
                               created_at=_ts(3), started_at=_ts(3))
        self.fx.add_experiment("sec-c", 602, handover=True, merged=False,
                               implementing_seconds=None,
                               created_at=_ts(4), started_at=_ts(4))
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 3)
        self.assertAlmostEqual(
            report.draft.median_implementing_to_verifying_seconds, 450.0
        )

    def test_verifying_before_implementing_is_ignored(self):
        # A half-written history: the verifying entry predates the
        # implementing one, so no span can be computed.
        self.fx.add_experiment("broken-1", 700, handover=True, merged=True,
                               activity=False, created_at=_ts(2), started_at=_ts(2))
        base = datetime.fromisoformat(_ts(2))
        self.fx.add_activity("broken-1", (base - timedelta(seconds=60)).isoformat(),
                             "verifying", from_status="implementing")
        self.fx.add_activity("broken-1", base.isoformat(),
                             "implementing", from_status="queued")
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.draft.n, 1)
        self.assertIsNone(report.draft.median_implementing_to_verifying_seconds)


class DraftOutcomeTests(unittest.TestCase):
    def setUp(self):
        self.fx = ImpactFixture(self)

    def test_applied_tests_pass_share_of_finished_drafts(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=5)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=0)
        self.fx.add_draft("applied_tests_pass", created_at=_ts(1), issue=901)
        self.fx.add_draft("applied_tests_pass", created_at=_ts(2), issue=902)
        self.fx.add_draft("applied_tests_fail", created_at=_ts(3), issue=903)
        self.fx.add_draft("no_diff", created_at=_ts(4), issue=904)
        # A running draft is not finished and does not count.
        self.fx.add_draft("running", created_at=_ts(5), issue=905)
        # The share spans ALL finished drafts; the window does not apply.
        self.fx.add_draft("applied_tests_pass", created_at=_ts(-10), issue=906)
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.finished_drafts, 5)
        self.assertEqual(report.applied_tests_pass, 3)
        self.assertAlmostEqual(report.applied_tests_pass_share, 0.6)

    def test_no_finished_drafts_gives_none_share(self):
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.finished_drafts, 0)
        self.assertEqual(report.applied_tests_pass, 0)
        self.assertIsNone(report.applied_tests_pass_share)


class PurityTests(unittest.TestCase):
    def setUp(self):
        self.fx = ImpactFixture(self)

    def test_empty_database_gives_insufficient(self):
        report = measure(self.fx.conn, SINCE, UNTIL)
        self.assertEqual(report.verdict, VERDICT_INSUFFICIENT)
        self.assertEqual(report.draft.n, 0)
        self.assertEqual(report.no_draft.n, 0)
        self.assertIsNone(report.draft.attempt_merge_share)
        self.assertIsNone(report.draft.first_try_merge_share)
        self.assertIsNone(report.applied_tests_pass_share)

    def test_measure_is_read_only_and_repeatable(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3)
        self.fx.add_draft("applied_tests_pass", created_at=_ts(1), issue=901)
        # A caller-set row factory must survive the call untouched.
        import sqlite3

        self.fx.conn.row_factory = sqlite3.Row
        changes_before = self.fx.conn.total_changes
        first = measure(self.fx.conn, SINCE, UNTIL)
        second = measure(self.fx.conn, SINCE, UNTIL)
        self.assertIs(self.fx.conn.row_factory, sqlite3.Row)
        self.assertEqual(self.fx.conn.total_changes, changes_before)
        self.assertEqual(first, second)
        # The report is JSON-serializable for the part-B script (#1110).
        json.dumps(first.to_dict())
        self.assertEqual(first.to_dict()["draft"]["n"], 5)
        self.assertEqual(first.to_dict()["verdict"], VERDICT_KEEP)

    def test_invalid_window_bound_raises(self):
        with self.assertRaises(ValueError):
            measure(self.fx.conn, "not-a-timestamp", UNTIL)
        with self.assertRaises(ValueError):
            measure(self.fx.conn, SINCE, "not-a-timestamp")

    def test_failed_measure_leaves_connection_untouched_and_repeats(self):
        # A measure that fails halfway (here: a broken existing table) must
        # not write anything, must not perturb the caller's connection, and
        # must fail identically when run again - a pure read-only function
        # has no partial state to clean up or roll back.
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3)
        self.fx.break_table("local_draft_handovers")
        changes_before = self.fx.conn.total_changes
        for _ in range(2):  # runs twice, fails twice, the same way
            with self.assertRaises(sqlite3.Error):
                measure(self.fx.conn, SINCE, UNTIL)
            self.assertEqual(self.fx.conn.total_changes, changes_before)
        # The connection is still usable for other work afterwards.
        self.assertEqual(self.fx.conn.execute("SELECT 1").fetchone()[0], 1)

    def test_datetime_window_bounds_are_accepted(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3)
        report = measure(
            self.fx.conn,
            datetime(2026, 8, 1, tzinfo=timezone.utc),
            datetime(2026, 8, 15, tzinfo=timezone.utc),
        )
        self.assertEqual(report.draft.n, 5)
        self.assertEqual(report.no_draft.n, 5)
        self.assertEqual(report.since, SINCE)
        self.assertEqual(report.until, UNTIL)


class ExactVerdictArithmeticTests(unittest.TestCase):
    """Direct _verdict checks with float-hostile values (the #1109 blocker).

    These pin that both keep rules are evaluated in EXACT arithmetic: the
    merge-share difference by integer cross-multiplication of the raw
    counts, the seconds ratio by exact rational arithmetic on the stored
    medians - so an exact threshold is never misjudged by float rounding.
    """

    def _arm(self, n: int, merged: int, median: float | None) -> ArmStats:
        return ArmStats(
            n=n,
            retries=0,
            median_implementing_to_verifying_seconds=median,
            first_try_count=n,
            first_try_merged=merged,
            first_try_merge_share=(merged / n if n else None),
            attempt_merged=merged,
            attempt_merge_share=(merged / n if n else None),
        )

    def test_merge_share_boundary_uses_raw_counts_not_float_shares(self):
        # 12/20 vs 9/20 is exactly +15 points; the float share difference
        # computes as 14.999999999999996, so a float comparison disables.
        self.assertLess((12 / 20 - 9 / 20) * 100.0, 15.0)
        verdict = _verdict(self._arm(20, 12, 600.0), self._arm(20, 9, 600.0))
        self.assertEqual(verdict, VERDICT_KEEP)
        # One merge fewer in the draft arm is only +10 points -> disable.
        verdict = _verdict(self._arm(20, 11, 600.0), self._arm(20, 9, 600.0))
        self.assertEqual(verdict, VERDICT_DISABLE)

    def test_seconds_comparison_is_exact_rational_not_float(self):
        # Float-hostile medians: in exact rational arithmetic the draft
        # median is NOT 25% lower (Fraction(D) > Fraction(N) * 3/4), but the
        # float product N * 0.75 rounds so that D <= N * 0.75 holds - the old
        # float comparison kept the drafts here. Exact arithmetic disables.
        draft_median = 167408.054194209
        no_draft_median = 223210.73892561198
        self.assertGreater(
            Fraction(draft_median), Fraction(no_draft_median) * Fraction(3, 4)
        )
        self.assertLessEqual(draft_median, no_draft_median * 0.75)  # the float trap
        verdict = _verdict(
            self._arm(5, 3, draft_median), self._arm(5, 3, no_draft_median)
        )
        self.assertEqual(verdict, VERDICT_DISABLE)

    def test_seconds_boundary_is_inclusive_in_exact_arithmetic(self):
        # Exactly 25% lower keeps; just above the boundary disables (the
        # attempt merge shares are equal, so only the seconds rule decides).
        self.assertEqual(
            _verdict(self._arm(5, 3, 450.0), self._arm(5, 3, 600.0)),
            VERDICT_KEEP,
        )
        self.assertEqual(
            _verdict(self._arm(5, 3, 460.0), self._arm(5, 3, 600.0)),
            VERDICT_DISABLE,
        )


class DatabaseErrorTests(unittest.TestCase):
    """Failure paths (the #1109 review blocker).

    An EXISTING table that fails to query must raise, not silently
    substitute empty results (a failed handover query would put every
    experiment in no_draft, a failed adoption query would turn every merge
    into a failure, a failed activity query would remove a qualifying timing
    improvement). Only a MISSING optional table counts as empty.
    """

    def setUp(self):
        self.fx = ImpactFixture(self)

    def _fill_both_arms(self):
        _fill_arm(self.fx, "draft", 100, 5, handover=True, merged_count=4)
        _fill_arm(self.fx, "nodraft", 200, 5, handover=False, merged_count=3)

    def test_broken_handovers_table_raises(self):
        self._fill_both_arms()
        self.fx.break_table("local_draft_handovers")
        with self.assertRaises(sqlite3.Error):
            measure(self.fx.conn, SINCE, UNTIL)

    def test_broken_adoptions_table_raises(self):
        self._fill_both_arms()
        self.fx.break_table("experiment_adoptions")
        with self.assertRaises(sqlite3.Error):
            measure(self.fx.conn, SINCE, UNTIL)

    def test_broken_activity_log_table_raises(self):
        self._fill_both_arms()
        self.fx.break_table("activity_log")
        with self.assertRaises(sqlite3.Error):
            measure(self.fx.conn, SINCE, UNTIL)

    def test_broken_local_drafts_table_raises(self):
        self._fill_both_arms()
        self.fx.break_table("local_drafts")
        with self.assertRaises(sqlite3.Error):
            measure(self.fx.conn, SINCE, UNTIL)

    def test_broken_link_table_raises(self):
        # The link tables are optional, but one that EXISTS with a drifted
        # schema must raise rather than misresolve every experiment's issue.
        self._fill_both_arms()
        self.fx.break_table("github_experiment_links")
        with self.assertRaises(sqlite3.Error):
            measure(self.fx.conn, SINCE, UNTIL)

    def test_missing_optional_tables_count_as_empty(self):
        # The explicit missing-table handling is preserved: dropping the
        # optional tables entirely must NOT raise.
        self._fill_both_arms()
        for table in (
            "local_draft_handovers",
            "experiment_adoptions",
            "activity_log",
            "local_drafts",
            "github_experiment_links",
            "github_work_links",
        ):
            self.fx.drop_table(table)
        report = measure(self.fx.conn, SINCE, UNTIL)
        # No handover rows -> every experiment lands in no_draft.
        self.assertEqual(report.draft.n, 0)
        self.assertEqual(report.no_draft.n, 10)
        # No adoptions -> nothing merged; no activity_log -> no medians.
        self.assertEqual(report.no_draft.attempt_merged, 0)
        self.assertIsNone(report.no_draft.median_implementing_to_verifying_seconds)
        # No local_drafts -> no finished drafts.
        self.assertEqual(report.finished_drafts, 0)
        self.assertIsNone(report.applied_tests_pass_share)
        self.assertEqual(report.verdict, VERDICT_INSUFFICIENT)

    def test_missing_experiments_table_raises(self):
        self._fill_both_arms()
        self.fx.drop_table("experiments")
        with self.assertRaises(sqlite3.Error):
            measure(self.fx.conn, SINCE, UNTIL)


if __name__ == "__main__":
    unittest.main()
