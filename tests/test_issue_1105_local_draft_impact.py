"""Tests for modules/local_draft_impact.py and scripts/local_draft_report.py
(#1105, part 2 of #1102; the measurement rule comes from #815).

Part 1 (#1104) records in ``local_draft_handovers`` which paid experiment got
a local draft handed over; these tests pin the cohort definitions, the metric
calculations (median implementation seconds, first-try merge share, the
drafts' applied_tests_pass rate), the keep/disable/insufficient verdict rule,
cohort integrity counting, and the read-only CLI. All fixtures are temporary
SQLite databases; no network and no production data is touched.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from modules import local_draft, local_draft_impact as impact

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "local_draft_report.py"
_spec = importlib.util.spec_from_file_location("local_draft_report", SCRIPT)
report_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report_script)

SINCE = "2026-12-19T00:00:00+00:00"
UNTIL = "2026-12-21T00:00:00+00:00"

SCHEMA = """
CREATE TABLE experiments (
    id TEXT PRIMARY KEY, goal TEXT, status TEXT, created_at TEXT,
    source_type TEXT, source_id TEXT, implementation_provider TEXT,
    implementation_started_at TEXT, implementation_ended_at TEXT
);
CREATE TABLE activity_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, entity_type TEXT,
    entity_id TEXT, event TEXT, from_status TEXT, to_status TEXT, message TEXT
);
CREATE TABLE experiment_adoptions (experiment_id TEXT, status TEXT);
CREATE TABLE local_draft_handovers (
    experiment_id TEXT, issue INTEGER, draft_id INTEGER,
    draft_outcome TEXT, main_sha TEXT, created_at TEXT
);
CREATE TABLE local_drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, issue INTEGER, main_sha TEXT,
    outcome TEXT, seconds REAL, created_at TEXT, finished_at TEXT
);
"""


class Fixture:
    """A temporary database with the five tables the measurement reads."""

    def __init__(self, *, tables: bool = True) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "fixture.db"
        self.conn = sqlite3.connect(self.path)
        if tables:
            self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()
        self.tmp.cleanup()

    def add_experiment(
        self,
        exp_id: str,
        issue: int | None,
        *,
        provider: str | None = "codex",
        status: str = "succeeded",
        created: str = "2026-12-20T10:00:00+00:00",
        start: str | None = "2026-12-20T10:05:00+00:00",
        end: str | None = "2026-12-20T11:05:00+00:00",
        goal: str | None = None,
        source_type: str | None = "issue",
        source_id: str | None = None,
        activity: bool = True,
    ) -> None:
        if goal is None:
            goal = f"GitHub Issue #{issue}: do a thing" if issue is not None else "no issue here"
        if source_id is None and issue is not None:
            source_id = str(issue)
        self.conn.execute(
            "INSERT INTO experiments (id, goal, status, created_at, source_type, "
            "source_id, implementation_provider, implementation_started_at, "
            "implementation_ended_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (exp_id, goal, status, created, source_type, source_id, provider, start, end),
        )
        if activity and start:
            self.conn.execute(
                "INSERT INTO activity_log (timestamp, entity_type, entity_id, event, "
                "from_status, to_status) VALUES (?,?,?,?,?,?)",
                (start, "experiment", exp_id, "status_changed", "queued", "implementing"),
            )
        if activity and end:
            self.conn.execute(
                "INSERT INTO activity_log (timestamp, entity_type, entity_id, event, "
                "from_status, to_status) VALUES (?,?,?,?,?,?)",
                (end, "experiment", exp_id, "status_changed", "implementing", "verifying"),
            )

    def add_handover(self, exp_id: str, issue: int, draft_id: int = 1) -> None:
        self.conn.execute(
            "INSERT INTO local_draft_handovers (experiment_id, issue, draft_id, "
            "draft_outcome, main_sha, created_at) VALUES (?,?,?,?,?,?)",
            (exp_id, issue, draft_id, "applied_tests_pass", "sha",
             "2026-12-20T10:04:00+00:00"),
        )

    def add_adoption(self, exp_id: str, status: str) -> None:
        self.conn.execute(
            "INSERT INTO experiment_adoptions (experiment_id, status) VALUES (?,?)",
            (exp_id, status),
        )

    def add_draft(self, outcome: str, created: str = "2026-12-20T09:00:00+00:00") -> None:
        self.conn.execute(
            "INSERT INTO local_drafts (issue, main_sha, outcome, seconds, created_at) "
            "VALUES (?,?,?,?,?)",
            (1, "sha", outcome, 100.0, created),
        )

    def commit(self) -> None:
        self.conn.commit()

    def measure(self, since: str = SINCE, until: str = UNTIL) -> impact.Report:
        self.conn.commit()
        return impact.measure(self.conn, since, until)


def _arm(n: int, *, share: float | None = None, median_s: float | None = None,
         first_try_n: int = 0, first_try_merged: int = 0) -> impact.ArmReport:
    return impact.ArmReport(
        n=n,
        seconds_sample=n if median_s is not None else 0,
        median_implementation_seconds=median_s,
        first_try_n=first_try_n or n,
        first_try_merged=first_try_merged,
        first_try_merge_share=share,
    )


class VerdictRuleTests(unittest.TestCase):
    """The #815 rule: keep at +15 points first-try merge or -25 % paid seconds."""

    def test_plus_20_points_merge_share_keeps(self) -> None:
        verdict, _ = impact.verdict_for(
            _arm(5, share=0.40, median_s=100.0, first_try_merged=2),
            _arm(5, share=0.20, median_s=100.0, first_try_merged=1),
        )
        self.assertEqual(verdict, impact.VERDICT_KEEP)

    def test_minus_30_percent_seconds_keeps(self) -> None:
        verdict, _ = impact.verdict_for(
            _arm(5, share=0.20, median_s=70.0, first_try_merged=1),
            _arm(5, share=0.20, median_s=100.0, first_try_merged=1),
        )
        self.assertEqual(verdict, impact.VERDICT_KEEP)

    def test_plus_5_points_and_minus_10_percent_disables(self) -> None:
        verdict, reasons = impact.verdict_for(
            _arm(5, share=0.25, median_s=90.0, first_try_merged=1),
            _arm(5, share=0.20, median_s=100.0, first_try_merged=1),
        )
        self.assertEqual(verdict, impact.VERDICT_DISABLE)
        self.assertTrue(any("disable" in reason for reason in reasons))

    def test_four_experiments_in_one_arm_is_insufficient(self) -> None:
        verdict, reasons = impact.verdict_for(
            _arm(4, share=1.0, median_s=1.0, first_try_merged=4),
            _arm(5, share=0.0, median_s=100.0, first_try_merged=0),
        )
        self.assertEqual(verdict, impact.VERDICT_INSUFFICIENT)
        self.assertIn("at least 5", reasons[0])

    def test_exactly_plus_15_points_keeps(self) -> None:
        verdict, _ = impact.verdict_for(
            _arm(20, share=0.35, median_s=100.0, first_try_merged=7),
            _arm(20, share=0.20, median_s=100.0, first_try_merged=4),
        )
        self.assertEqual(verdict, impact.VERDICT_KEEP)

    def test_exactly_minus_25_percent_seconds_keeps(self) -> None:
        verdict, _ = impact.verdict_for(
            _arm(5, share=0.20, median_s=75.0, first_try_merged=1),
            _arm(5, share=0.20, median_s=100.0, first_try_merged=1),
        )
        self.assertEqual(verdict, impact.VERDICT_KEEP)

    def test_undefined_merge_share_falls_through_to_seconds(self) -> None:
        # No first tries in the draft arm: the merge criterion cannot fire,
        # the seconds criterion still can.
        draft = _arm(5, share=None, median_s=50.0, first_try_n=0, first_try_merged=0)
        verdict, reasons = impact.verdict_for(draft, _arm(5, share=0.20, median_s=100.0))
        self.assertEqual(verdict, impact.VERDICT_KEEP)
        self.assertTrue(any("undefined" in reason for reason in reasons))

    def test_both_criteria_undefined_disables(self) -> None:
        draft = _arm(5, share=None, median_s=None, first_try_n=0, first_try_merged=0)
        no_draft = _arm(5, share=None, median_s=None, first_try_n=0, first_try_merged=0)
        verdict, _ = impact.verdict_for(draft, no_draft)
        self.assertEqual(verdict, impact.VERDICT_DISABLE)


class CohortTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = Fixture()

    def tearDown(self) -> None:
        self.fx.close()

    def test_handover_row_puts_experiment_in_draft_arm(self) -> None:
        self.fx.add_experiment("with-draft", 1)
        self.fx.add_handover("with-draft", 1)
        self.fx.add_experiment("without-draft", 2)
        report = self.fx.measure()
        self.assertEqual(report.arms[impact.ARM_DRAFT].n, 1)
        self.assertEqual(report.arms[impact.ARM_NO_DRAFT].n, 1)

    def test_local_and_unknown_providers_are_not_paid_starts(self) -> None:
        self.fx.add_experiment("local-run", 1, provider="local")
        self.fx.add_experiment("no-provider", 2, provider=None)
        self.fx.add_experiment("paid-run", 3, provider="mistral")
        report = self.fx.measure()
        self.assertEqual(report.cohort.paid_issue_experiments, 1)
        self.assertEqual(report.cohort.in_window, 1)
        self.assertEqual(report.arms[impact.ARM_NO_DRAFT].n, 1)

    def test_experiments_without_issue_are_excluded(self) -> None:
        self.fx.add_experiment("no-issue", None, source_type=None, source_id=None)
        self.fx.add_experiment("goal-mark", None, source_type=None, source_id=None,
                               goal="Fix GitHub Issue #77 please")
        report = self.fx.measure()
        self.assertEqual(report.cohort.experiments_total, 2)
        self.assertEqual(report.cohort.with_issue, 1)
        self.assertEqual(report.cohort.in_window, 1)

    def test_window_is_half_open_on_paid_start(self) -> None:
        self.fx.add_experiment("at-since", 1, start=SINCE, created=SINCE)
        self.fx.add_experiment("at-until", 2, start=UNTIL, created=UNTIL)
        self.fx.add_experiment("before", 3, start="2026-12-18T23:59:59+00:00",
                               created="2026-12-18T23:59:59+00:00")
        report = self.fx.measure()
        self.assertEqual(report.cohort.in_window, 1)
        self.assertEqual(report.arms[impact.ARM_NO_DRAFT].n, 1)

    def test_window_falls_back_to_created_at_without_start(self) -> None:
        self.fx.add_experiment("no-start", 1, start=None, end=None, activity=False,
                               created="2026-12-20T12:00:00+00:00")
        report = self.fx.measure()
        self.assertEqual(report.cohort.in_window, 1)

    def test_second_experiment_of_issue_is_not_a_first_try(self) -> None:
        # Issue 1: first paid experiment failed, the retry merged. Only the
        # first try counts toward the first-try merge share, and it did not
        # merge - the retry's merge must not leak into the share.
        self.fx.add_experiment("first", 1, created="2026-12-20T10:00:00+00:00",
                               start="2026-12-20T10:00:00+00:00",
                               end="2026-12-20T11:00:00+00:00", status="failed")
        self.fx.add_experiment("retry", 1, created="2026-12-20T12:00:00+00:00",
                               start="2026-12-20T12:00:00+00:00",
                               end="2026-12-20T13:00:00+00:00")
        self.fx.add_adoption("retry", "adopted")
        report = self.fx.measure()
        arm = report.arms[impact.ARM_NO_DRAFT]
        self.assertEqual(arm.n, 2)
        self.assertEqual(arm.first_try_n, 1)
        self.assertEqual(arm.first_try_merged, 0)
        self.assertEqual(arm.first_try_merge_share, 0.0)

    def test_never_started_earlier_row_claims_first_try(self) -> None:
        # Literal #1105 reading, pinned consciously: "the first experiment of
        # the issue" is the earliest-created experiment ROW, so a policy
        # rejection that never started (no provider, no implementation
        # timestamps, no activity rows) still claims the first try and keeps
        # the later paid run out of the share denominator.
        self.fx.add_experiment("rejected", 1, provider=None, status="rejected",
                               created="2026-12-19T08:00:00+00:00",
                               start=None, end=None, activity=False)
        self.fx.add_experiment("paid", 1)
        self.fx.add_adoption("paid", "adopted")
        report = self.fx.measure()
        arm = report.arms[impact.ARM_NO_DRAFT]
        self.assertEqual(arm.n, 1)
        self.assertEqual(arm.first_try_n, 0)
        self.assertIsNone(arm.first_try_merge_share)

    def test_first_try_ordering_uses_created_at_not_start(self) -> None:
        # The ordering key is created_at, not the start timestamp: the row
        # created earlier but started later is the first try. Under a
        # start-ordered key the other row would win and the share would be 0.
        self.fx.add_experiment("early-created-late-start", 1,
                               created="2026-12-19T08:00:00+00:00",
                               start="2026-12-20T14:00:00+00:00",
                               end="2026-12-20T15:00:00+00:00")
        self.fx.add_adoption("early-created-late-start", "adopted")
        self.fx.add_experiment("late-created-early-start", 1,
                               created="2026-12-20T09:00:00+00:00",
                               start="2026-12-20T10:00:00+00:00",
                               end="2026-12-20T11:00:00+00:00")
        report = self.fx.measure()
        arm = report.arms[impact.ARM_NO_DRAFT]
        self.assertEqual(arm.n, 2)
        self.assertEqual(arm.first_try_n, 1)
        self.assertEqual(arm.first_try_merged, 1)
        self.assertEqual(arm.first_try_merge_share, 1.0)

    def test_pre_window_experiment_makes_in_window_run_a_retry(self) -> None:
        self.fx.add_experiment("old", 1, start="2026-12-01T10:00:00+00:00",
                               end="2026-12-01T11:00:00+00:00",
                               created="2026-12-01T10:00:00+00:00")
        self.fx.add_experiment("new", 1)
        self.fx.add_adoption("new", "adopted")
        report = self.fx.measure()
        arm = report.arms[impact.ARM_NO_DRAFT]
        self.assertEqual(arm.n, 1)
        self.assertEqual(arm.first_try_n, 0)
        self.assertIsNone(arm.first_try_merge_share)

    def test_earlier_free_experiment_makes_paid_run_a_retry(self) -> None:
        # #1105: "the first experiment of the issue" - any provider, not just
        # paid ones. A local (free) first attempt means the later paid run is
        # not a first try and contributes nothing to the share.
        self.fx.add_experiment("local-first", 1, provider="local",
                               start="2026-12-19T10:00:00+00:00",
                               end="2026-12-19T11:00:00+00:00",
                               created="2026-12-19T10:00:00+00:00")
        self.fx.add_experiment("paid-retry", 1)
        self.fx.add_adoption("paid-retry", "adopted")
        report = self.fx.measure()
        arm = report.arms[impact.ARM_NO_DRAFT]
        self.assertEqual(arm.n, 1)
        self.assertEqual(arm.first_try_n, 0)
        self.assertIsNone(arm.first_try_merge_share)

    def test_merged_status_counts_adopted_and_merged(self) -> None:
        self.fx.add_experiment("a", 1)
        self.fx.add_experiment("b", 2)
        self.fx.add_adoption("a", "adopted")
        self.fx.add_adoption("b", "merged")
        report = self.fx.measure()
        self.assertEqual(report.arms[impact.ARM_NO_DRAFT].first_try_merged, 2)

    def test_open_first_try_counts_as_not_merged_and_is_reported(self) -> None:
        self.fx.add_experiment("running", 1, status="implementing", end=None)
        report = self.fx.measure()
        arm = report.arms[impact.ARM_NO_DRAFT]
        self.assertEqual(arm.n, 1)
        self.assertEqual(arm.open, 1)
        self.assertEqual(arm.first_try_n, 1)
        self.assertEqual(arm.first_try_merged, 0)


class MetricTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = Fixture()

    def tearDown(self) -> None:
        self.fx.close()

    def test_implementation_seconds_come_from_activity_pair(self) -> None:
        # 10:05 -> 11:05 is 3600 s even though the columns say something else.
        self.fx.add_experiment("e1", 1, start="2026-12-20T10:05:00+00:00",
                               end="2026-12-20T11:05:00+00:00")
        self.fx.conn.execute(
            "UPDATE experiments SET implementation_started_at = ?, "
            "implementation_ended_at = ? WHERE id = 'e1'",
            ("2026-12-20T10:00:00+00:00", "2026-12-20T12:00:00+00:00"),
        )
        report = self.fx.measure()
        self.assertEqual(
            report.arms[impact.ARM_NO_DRAFT].median_implementation_seconds, 3600.0
        )

    def test_median_over_several_experiments(self) -> None:
        self.fx.add_experiment("e1", 1, start="2026-12-20T10:00:00+00:00",
                               end="2026-12-20T11:00:00+00:00")  # 3600
        self.fx.add_experiment("e2", 2, start="2026-12-20T10:00:00+00:00",
                               end="2026-12-20T12:00:00+00:00")  # 7200
        self.fx.add_experiment("e3", 3, start="2026-12-20T10:00:00+00:00",
                               end="2026-12-20T13:00:00+00:00")  # 10800
        report = self.fx.measure()
        self.assertEqual(
            report.arms[impact.ARM_NO_DRAFT].median_implementation_seconds, 7200.0
        )
        self.assertEqual(report.arms[impact.ARM_NO_DRAFT].seconds_sample, 3)

    def test_seconds_fall_back_to_columns_without_activity(self) -> None:
        self.fx.add_experiment("e1", 1, activity=False,
                               start="2026-12-20T10:00:00+00:00",
                               end="2026-12-20T10:30:00+00:00")
        report = self.fx.measure()
        arm = report.arms[impact.ARM_NO_DRAFT]
        self.assertEqual(arm.median_implementation_seconds, 1800.0)
        self.assertEqual(arm.seconds_sample, 1)

    def test_experiment_without_any_timestamps_counts_in_n_not_in_sample(self) -> None:
        self.fx.add_experiment("e1", 1, activity=False, start=None, end=None)
        report = self.fx.measure()
        arm = report.arms[impact.ARM_NO_DRAFT]
        self.assertEqual(arm.n, 1)
        self.assertEqual(arm.seconds_sample, 0)
        self.assertIsNone(arm.median_implementation_seconds)
        self.assertEqual(report.cohort.in_window_missing_seconds, 1)

    def test_failed_inside_implementing_uses_column_fallback(self) -> None:
        # No verifying transition (the run failed while implementing), so the
        # activity pair is incomplete and the columns carry the phase length.
        self.fx.add_experiment("e1", 1, status="failed", end=None,
                               start="2026-12-20T10:00:00+00:00")
        self.fx.conn.execute(
            "UPDATE experiments SET implementation_ended_at = ? WHERE id = 'e1'",
            ("2026-12-20T10:20:00+00:00",),
        )
        report = self.fx.measure()
        self.assertEqual(
            report.arms[impact.ARM_NO_DRAFT].median_implementation_seconds, 1200.0
        )

    def test_applied_tests_pass_rate_excludes_running(self) -> None:
        self.fx.add_draft("applied_tests_pass")
        self.fx.add_draft("applied_tests_pass")
        self.fx.add_draft("applied_tests_fail")
        self.fx.add_draft("edit_format")
        self.fx.add_draft("running")
        report = self.fx.measure()
        drafts = report.drafts
        self.assertEqual(drafts.total, 5)
        self.assertEqual(drafts.running, 1)
        self.assertEqual(drafts.finished, 4)
        self.assertEqual(drafts.applied_tests_pass, 2)
        self.assertEqual(drafts.applied_tests_pass_rate, 0.5)

    def test_applied_tests_pass_rate_in_window_variant(self) -> None:
        self.fx.add_draft("applied_tests_pass", created="2026-12-20T09:00:00+00:00")
        self.fx.add_draft("applied_tests_fail", created="2026-12-20T09:00:00+00:00")
        self.fx.add_draft("applied_tests_pass", created="2026-12-01T09:00:00+00:00")
        report = self.fx.measure()
        self.assertEqual(report.drafts.finished, 3)
        self.assertAlmostEqual(report.drafts.applied_tests_pass_rate, 2 / 3)
        self.assertEqual(report.drafts.in_window_finished, 2)
        self.assertEqual(report.drafts.in_window_applied_tests_pass_rate, 0.5)

    def test_no_finished_drafts_gives_none_rate(self) -> None:
        self.fx.add_draft("running")
        report = self.fx.measure()
        self.assertIsNone(report.drafts.applied_tests_pass_rate)
        self.assertEqual(report.drafts.finished, 0)


class EndToEndVerdictTests(unittest.TestCase):
    """measure() driven all the way to a verdict (not just verdict_for units).

    Every experiment gets its own issue, so each is a first try; all share the
    same 3600 s implementation phase, so the seconds criterion never fires and
    the merge-share criterion decides alone.
    """

    def setUp(self) -> None:
        self.fx = Fixture()

    def tearDown(self) -> None:
        self.fx.close()

    def _fill_arm(self, prefix: str, issue_base: int, n: int, merged: int,
                  draft: bool) -> None:
        for i in range(n):
            exp_id = f"{prefix}{i}"
            self.fx.add_experiment(exp_id, issue_base + i)
            if draft:
                self.fx.add_handover(exp_id, issue_base + i)
            if i < merged:
                self.fx.add_adoption(exp_id, "adopted")

    def test_keep_via_merge_share_end_to_end(self) -> None:
        self._fill_arm("d", 1000, 5, 4, draft=True)    # 0.8
        self._fill_arm("n", 2000, 5, 1, draft=False)   # 0.2 -> +60 points
        report = self.fx.measure()
        self.assertEqual(report.verdict, impact.VERDICT_KEEP)
        self.assertEqual(report.arms[impact.ARM_DRAFT].first_try_merge_share, 0.8)
        self.assertEqual(report.arms[impact.ARM_NO_DRAFT].first_try_merge_share, 0.2)

    def test_disable_end_to_end(self) -> None:
        self._fill_arm("d", 1000, 5, 1, draft=True)    # 0.2
        self._fill_arm("n", 2000, 5, 3, draft=False)   # 0.6 -> -40 points
        report = self.fx.measure()
        self.assertEqual(report.verdict, impact.VERDICT_DISABLE)

    def test_delta_just_below_15_points_is_not_keep_end_to_end(self) -> None:
        # Regression: the verdict must compare full-precision shares. 11/13 vs
        # 55/79 is a true delta of +14.995 points (< +15, so not keep); shares
        # rounded to 4 decimals (0.8462 / 0.6962) would subtract to exactly
        # 0.15 and wrongly flip the verdict to keep.
        self._fill_arm("d", 1000, 13, 11, draft=True)
        self._fill_arm("n", 2000, 79, 55, draft=False)
        report = self.fx.measure()
        draft_share = report.arms[impact.ARM_DRAFT].first_try_merge_share
        no_draft_share = report.arms[impact.ARM_NO_DRAFT].first_try_merge_share
        self.assertAlmostEqual(draft_share, 11 / 13)
        self.assertAlmostEqual(no_draft_share, 55 / 79)
        self.assertLess(draft_share - no_draft_share, 0.15)
        self.assertEqual(report.verdict, impact.VERDICT_DISABLE)

    def test_insufficient_end_to_end(self) -> None:
        self._fill_arm("d", 1000, 4, 4, draft=True)
        self._fill_arm("n", 2000, 5, 0, draft=False)
        report = self.fx.measure()
        self.assertEqual(report.verdict, impact.VERDICT_INSUFFICIENT)


class IntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fx = Fixture()

    def tearDown(self) -> None:
        self.fx.close()

    def test_missing_tables_read_as_empty(self) -> None:
        fx = Fixture(tables=False)
        try:
            fx.conn.execute(
                "CREATE TABLE experiments (id TEXT PRIMARY KEY, goal TEXT, status TEXT, "
                "created_at TEXT, source_type TEXT, source_id TEXT, "
                "implementation_provider TEXT, implementation_started_at TEXT, "
                "implementation_ended_at TEXT)"
            )
            fx.add_experiment("e1", 1, activity=False)
            report = fx.measure()
            self.assertEqual(report.arms[impact.ARM_DRAFT].n, 0)
            self.assertEqual(report.arms[impact.ARM_NO_DRAFT].n, 1)
            self.assertIsNone(report.drafts.applied_tests_pass_rate)
            self.assertEqual(report.integrity.handovers_total, 0)
            self.assertEqual(report.verdict, impact.VERDICT_INSUFFICIENT)
        finally:
            fx.close()

    def test_handover_with_unknown_experiment_is_counted(self) -> None:
        self.fx.add_experiment("e1", 1)
        self.fx.add_handover("ghost", 1)
        report = self.fx.measure()
        self.assertEqual(report.integrity.handovers_total, 1)
        self.assertEqual(report.integrity.handovers_unknown_experiment, 1)
        self.assertEqual(report.integrity.handovers_issue_mismatch, 0)
        # The ghost handover must not put a real experiment in the draft arm.
        self.assertEqual(report.arms[impact.ARM_DRAFT].n, 0)

    def test_handover_with_mismatched_issue_is_counted(self) -> None:
        self.fx.add_experiment("e1", 1)
        self.fx.add_handover("e1", 999)
        report = self.fx.measure()
        self.assertEqual(report.integrity.handovers_issue_mismatch, 1)
        self.assertEqual(report.integrity.handovers_unknown_experiment, 0)

    def test_matching_handover_is_clean(self) -> None:
        self.fx.add_experiment("e1", 1)
        self.fx.add_handover("e1", 1)
        report = self.fx.measure()
        self.assertEqual(report.integrity.handovers_unknown_experiment, 0)
        self.assertEqual(report.integrity.handovers_issue_mismatch, 0)

    def test_missing_experiments_table_raises(self) -> None:
        fx = Fixture(tables=False)
        try:
            with self.assertRaises(ValueError):
                impact.measure(fx.conn, SINCE, UNTIL)
        finally:
            fx.close()

    def test_invalid_window_raises(self) -> None:
        with self.assertRaises(ValueError):
            impact.measure(self.fx.conn, "not-a-date", UNTIL)
        with self.assertRaises(ValueError):
            impact.measure(self.fx.conn, UNTIL, SINCE)

    def test_measure_runs_on_a_read_only_connection(self) -> None:
        self.fx.add_experiment("e1", 1)
        self.fx.commit()
        uri = f"{self.fx.path.resolve().as_uri()}?mode=ro"
        ro = sqlite3.connect(uri, uri=True)
        try:
            report = impact.measure(ro, SINCE, UNTIL)
            self.assertEqual(report.cohort.in_window, 1)
        finally:
            ro.close()


class MirrorDriftTests(unittest.TestCase):
    """The mirrored constants must not drift from their sources."""

    def test_paid_providers_mirror_coding_provider(self) -> None:
        from modules import coding_provider

        self.assertEqual(impact.PAID_PROVIDERS, frozenset(coding_provider.KNOWN_PROVIDERS))
        self.assertNotIn(coding_provider.PROVIDER_LOCAL, impact.PAID_PROVIDERS)

    def test_merged_statuses_mirror_tick_replay(self) -> None:
        from modules import tick_replay

        self.assertEqual(impact.MERGED_STATUSES, tick_replay.MERGED_STATUSES)

    def test_terminal_statuses_mirror_experiment_models(self) -> None:
        from modules.experiment_service import models

        self.assertEqual(impact.TERMINAL_STATUSES, frozenset(models._TERMINAL_STATUSES))


class IssueNumberTests(unittest.TestCase):
    """The shared issue resolution used by handover recording and the cohort."""

    def test_source_type_and_id_win(self) -> None:
        self.assertEqual(local_draft.issue_number("issue", "42", "no mark"), 42)

    def test_goal_mark_fallback(self) -> None:
        self.assertEqual(local_draft.issue_number(None, None, "Fix GitHub Issue #7"), 7)

    def test_no_issue(self) -> None:
        self.assertIsNone(local_draft.issue_number(None, None, "no issue"))
        self.assertIsNone(local_draft.issue_number("issue", "abc", "no mark"))

    def test_experiment_issue_delegates(self) -> None:
        experiment = SimpleNamespace(source_type="issue", source_id="5", goal="x")
        self.assertEqual(local_draft._experiment_issue(experiment), 5)
        experiment = SimpleNamespace(source_type=None, source_id=None,
                                     goal="GitHub Issue #9: y")
        self.assertEqual(local_draft._experiment_issue(experiment), 9)


class ScriptTests(unittest.TestCase):
    # Fixture dates sit in the recent past so the --until-defaults-to-now test
    # is stable: the window must close before the test runs.
    S_SINCE = "2026-12-14T00:00:00+00:00"
    S_UNTIL = "2026-12-16T00:00:00+00:00"
    S_DAY = "2026-12-15"

    def setUp(self) -> None:
        self.fx = Fixture()
        for i in range(1, 4):
            self.fx.add_experiment(f"d{i}", i, created=f"{self.S_DAY}T10:00:00+00:00",
                                   start=f"{self.S_DAY}T10:05:00+00:00",
                                   end=f"{self.S_DAY}T11:05:00+00:00")
            self.fx.add_handover(f"d{i}", i)
        for i in range(4, 7):
            self.fx.add_experiment(f"n{i}", i, created=f"{self.S_DAY}T10:00:00+00:00",
                                   start=f"{self.S_DAY}T10:05:00+00:00",
                                   end=f"{self.S_DAY}T11:05:00+00:00")
        self.fx.commit()

    def tearDown(self) -> None:
        self.fx.close()

    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), mock.patch("sys.stderr", err):
            code = report_script.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_json_format_prints_valid_json_with_both_arms(self) -> None:
        code, out, _ = self._run([
            "--since", self.S_SINCE, "--until", self.S_UNTIL, "--db", str(self.fx.path),
            "--format", "json",
        ])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(set(data["arms"]), {impact.ARM_DRAFT, impact.ARM_NO_DRAFT})
        self.assertEqual(data["arms"][impact.ARM_DRAFT]["n"], 3)
        self.assertEqual(data["arms"][impact.ARM_NO_DRAFT]["n"], 3)
        self.assertIn(data["verdict"], {
            impact.VERDICT_KEEP, impact.VERDICT_DISABLE, impact.VERDICT_INSUFFICIENT,
        })

    def test_default_format_prints_markdown_and_fenced_json(self) -> None:
        code, out, _ = self._run([
            "--since", self.S_SINCE, "--until", self.S_UNTIL, "--db", str(self.fx.path),
        ])
        self.assertEqual(code, 0)
        self.assertIn("# Local-draft impact report", out)
        self.assertIn("## Verdict:", out)
        self.assertIn("```json", out)
        # The fenced block holds the same JSON the --format json path prints.
        fenced = out.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
        data = json.loads(fenced)
        self.assertEqual(data["cohort"]["in_window"], 6)

    def test_markdown_format_prints_no_json(self) -> None:
        code, out, _ = self._run([
            "--since", self.S_SINCE, "--until", self.S_UNTIL, "--db", str(self.fx.path),
            "--format", "markdown",
        ])
        self.assertEqual(code, 0)
        self.assertIn("| draft |", out)
        self.assertNotIn("```json", out)

    def test_no_snapshot_is_incomplete_exit_2(self) -> None:
        with mock.patch.dict(os.environ, {"NEXUS_PROD_DB_SNAPSHOT": ""}):
            code, out, _ = self._run(["--since", self.S_SINCE, "--until", self.S_UNTIL])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["outcome"], "incomplete")

    def test_missing_snapshot_file_is_exit_1_and_never_created(self) -> None:
        missing = Path(self.fx.tmp.name) / "does-not-exist.db"
        code, _, err = self._run([
            "--since", self.S_SINCE, "--until", self.S_UNTIL, "--db", str(missing),
        ])
        self.assertEqual(code, 1)
        self.assertIn("failed", err)
        self.assertFalse(missing.exists())

    def test_until_defaults_to_now(self) -> None:
        code, out, _ = self._run([
            "--since", "2026-12-01T00:00:00+00:00", "--db", str(self.fx.path),
            "--format", "json",
        ])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["cohort"]["in_window"], 6)

    def test_bad_window_is_exit_1(self) -> None:
        code, _, err = self._run([
            "--since", self.S_UNTIL, "--until", self.S_SINCE, "--db", str(self.fx.path),
        ])
        self.assertEqual(code, 1)
        self.assertIn("ValueError", err)

    def test_empty_arm_renders_na_not_na_with_unit(self) -> None:
        # Regression: an empty arm must render "n/a", not "n/as".
        fx = Fixture()
        try:
            fx.add_experiment("only-no-draft", 1, created=f"{self.S_DAY}T10:00:00+00:00",
                              start=f"{self.S_DAY}T10:05:00+00:00",
                              end=f"{self.S_DAY}T11:05:00+00:00")
            fx.commit()
            code, out, _ = self._run([
                "--since", self.S_SINCE, "--until", self.S_UNTIL,
                "--db", str(fx.path), "--format", "markdown",
            ])
            self.assertEqual(code, 0)
            self.assertIn("| draft | 0 | 0 | n/a | 0 |", out)
            self.assertNotIn("n/as", out)
        finally:
            fx.close()


if __name__ == "__main__":
    unittest.main()
