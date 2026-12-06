"""#946 (part 2 of #755): the issue_loop_guard, same_gate_reason_x3 and
already_on_main_repeat tick-replay policies.

`modules/tick_replay.py` gained three pure policies registered in
``POLICIES``. The tests use fixture rows only: no DB, no subprocess, no
network. The 2026-11-18 fixture and the normal-merges fixture are reused from
tests/test_issue_945_tick_replay.py.
"""

from __future__ import annotations

import unittest
from datetime import timedelta

from modules.tick_replay import (
    POLICIES,
    already_on_main_repeat,
    issue_loop_guard,
    replay,
    same_gate_reason_x3,
)
from tests.test_issue_945_tick_replay import (
    T0,
    _row,
    normal_merges,
    sequence_2026_11_18,
)

NO_CHANGE = "implementation produced no publishable source/test/documentation changes"
ALREADY_ON_MAIN_ERROR = NO_CHANGE + " no_changes_cause=already_on_main"
OTHER_CAUSE_ERROR = NO_CHANGE + " no_changes_cause=other"
GATE_A = "timing_sensitive: tests/test_clock.py::test_slow, tests/test_clock.py::test_fast"
# Same flagged tests in a different order: the same gate failure reason.
GATE_A_REORDERED = "timing_sensitive: tests/test_clock.py::test_fast, tests/test_clock.py::test_slow"
GATE_B = "timing_sensitive: tests/test_other.py::test_x"

WINDOW_2H = (T0, T0 + timedelta(hours=2))
WINDOW_8H = (T0, T0 + timedelta(hours=8))


def issue_loop_guard_sequence():
    """Issue 950 ends no-change 4 times within 1 h; issue 952 only 3 times."""
    rows = [
        _row(f"nc-{n}", 10 * n, issue=950, provider="codex", status="failed",
             error=NO_CHANGE, seconds=60.0)
        for n in range(4)
    ]
    rows += [
        # 4th no-change end at minute 30: the guard skips issue 950 for 6 h.
        _row("loop-hit", 40, issue=950, provider="codex", seconds=600.0),
        # A different issue is not skipped.
        _row("other-issue", 45, issue=951, provider="codex", seconds=600.0),
        # Only 3 no-change ends within 1 h: not more than 3, no skip.
        _row("nc952-0", 50, issue=952, provider="codex", status="failed",
             error=NO_CHANGE, seconds=60.0),
        _row("nc952-1", 60, issue=952, provider="codex", status="failed",
             error=NO_CHANGE, seconds=60.0),
        _row("nc952-2", 70, issue=952, provider="codex", status="failed",
             error=NO_CHANGE, seconds=60.0),
        _row("three-ok", 80, issue=952, provider="codex", seconds=600.0),
        # 6 h after the last no-change end the issue runs again.
        _row("loop-expired", 400, issue=950, provider="codex", seconds=600.0),
    ]
    return rows


def same_gate_reason_sequence():
    """The same gate failure reason ends 3 runs in a row, then a merge ends."""
    rows = [
        _row("g1", 0, issue=970, provider="codex", status="failed",
             error=GATE_A, seconds=600.0),
        _row("g2", 10, issue=970, provider="codex", status="failed",
             error=GATE_A_REORDERED, seconds=600.0),
        _row("g3", 20, issue=971, provider="codex", status="failed",
             error=GATE_A, seconds=600.0),
        # Both starts would hit the streaking gate: skipped.
        _row("s1", 30, issue=972, provider="codex", status="failed",
             error="kaboom", seconds=600.0),
        _row("s2", 35, issue=973, provider="codex", status="failed",
             error="kaboom", seconds=600.0),
        # A merged end breaks the streak.
        _row("ok", 50, issue=974, provider="claude", status="merged", seconds=900.0),
        _row("s3", 70, issue=975, provider="codex", seconds=600.0),
    ]
    return rows


def already_on_main_sequence():
    """Issue 980's last end is already_on_main; 981's and 982's last ends are not."""
    rows = [
        _row("a1", 0, issue=980, provider="codex", status="failed",
             error=ALREADY_ON_MAIN_ERROR, seconds=600.0),
        # Skipped: issue 980's last end recorded already_on_main.
        _row("r1", 20, issue=980, provider="codex", seconds=600.0),
        _row("a2", 30, issue=981, provider="codex", status="failed",
             error=OTHER_CAUSE_ERROR, seconds=600.0),
        # Allowed: issue 981's last end is another cause.
        _row("r2", 50, issue=981, provider="codex", seconds=600.0),
        _row("a3", 60, issue=982, provider="codex", status="failed",
             error=ALREADY_ON_MAIN_ERROR, seconds=600.0),
        # A newer end without the cause replaces it as the last end. It starts
        # before a3 ends, so its own history does not yet contain a3.
        _row("a4", 65, issue=982, provider="codex", status="failed",
             error="kaboom", seconds=600.0),
        _row("r3", 100, issue=982, provider="codex", seconds=600.0),
        # No ended history at all: allowed.
        _row("r4", 110, issue=983, provider="codex", seconds=600.0),
    ]
    return rows


class PolicyRegistrationTests(unittest.TestCase):
    def test_policies_dict_registers_all_four_by_name(self):
        self.assertEqual(
            set(POLICIES),
            {"provider_cooldown", "issue_loop_guard",
             "same_gate_reason_x3", "already_on_main_repeat"},
        )
        self.assertIs(POLICIES["issue_loop_guard"], issue_loop_guard)
        self.assertIs(POLICIES["same_gate_reason_x3"], same_gate_reason_x3)
        self.assertIs(POLICIES["already_on_main_repeat"], already_on_main_repeat)


class IssueLoopGuardTests(unittest.TestCase):
    def test_fixture_skips_exactly_the_looping_issue_start(self):
        rows = issue_loop_guard_sequence()
        report = replay(rows, [issue_loop_guard], *WINDOW_8H)
        self.assertEqual(report.actual_starts, len(rows))
        self.assertEqual(report.saved, 1)
        self.assertEqual(report.simulated_starts, len(rows) - 1)
        self.assertEqual(report.lost_merges, 0)
        self.assertEqual(len(report.skips), 1)
        self.assertEqual(report.skips[0]["row"]["id"], "loop-hit")
        self.assertTrue(report.skips[0]["reason"].startswith("issue_loop_guard:"))
        self.assertIn("issue 950", report.skips[0]["reason"])

    def test_three_no_change_ends_do_not_trigger_and_other_issues_run(self):
        rows = issue_loop_guard_sequence()
        report = replay(rows, [issue_loop_guard], *WINDOW_8H)
        skipped_ids = {s["row"]["id"] for s in report.skips}
        self.assertNotIn("three-ok", skipped_ids)
        self.assertNotIn("other-issue", skipped_ids)
        self.assertNotIn("loop-expired", skipped_ids)


class SameGateReasonTests(unittest.TestCase):
    def test_fixture_skips_the_next_starts_while_the_streak_holds(self):
        rows = same_gate_reason_sequence()
        report = replay(rows, [same_gate_reason_x3], *WINDOW_8H)
        self.assertEqual(report.actual_starts, len(rows))
        self.assertEqual(report.saved, 2)
        self.assertEqual(report.simulated_starts, len(rows) - 2)
        self.assertEqual(report.lost_merges, 0)
        self.assertEqual([s["row"]["id"] for s in report.skips], ["s1", "s2"])
        self.assertTrue(all(s["reason"].startswith("same_gate_reason_x3:")
                            for s in report.skips))

    def test_different_reasons_in_a_row_do_not_trigger(self):
        rows = [
            _row("g1", 0, issue=970, provider="codex", status="failed", error=GATE_A),
            _row("g2", 10, issue=970, provider="codex", status="failed", error=GATE_B),
            _row("g3", 20, issue=970, provider="codex", status="failed", error=GATE_A),
            _row("s", 30, issue=971, provider="codex", seconds=600.0),
        ]
        report = replay(rows, [same_gate_reason_x3], *WINDOW_2H)
        self.assertEqual(report.saved, 0)
        self.assertEqual(report.simulated_starts, 4)

    def test_a_needs_review_end_breaks_the_streak(self):
        rows = [
            _row("g1", 0, issue=970, provider="codex", status="failed", error=GATE_A),
            _row("g2", 10, issue=970, provider="codex", status="failed", error=GATE_A),
            _row("g3", 20, issue=970, provider="codex", status="needs_review",
                 error=GATE_A + "; GitHub verification update failed"),
            _row("s", 30, issue=971, provider="codex", seconds=600.0),
        ]
        report = replay(rows, [same_gate_reason_x3], *WINDOW_2H)
        self.assertEqual(report.saved, 0)


class AlreadyOnMainRepeatTests(unittest.TestCase):
    def test_fixture_skips_only_the_issue_whose_last_end_is_already_on_main(self):
        rows = already_on_main_sequence()
        report = replay(rows, [already_on_main_repeat], *WINDOW_8H)
        self.assertEqual(report.actual_starts, len(rows))
        self.assertEqual(report.saved, 1)
        self.assertEqual(report.simulated_starts, len(rows) - 1)
        self.assertEqual(report.lost_merges, 0)
        self.assertEqual(len(report.skips), 1)
        self.assertEqual(report.skips[0]["row"]["id"], "r1")
        self.assertTrue(report.skips[0]["reason"].startswith("already_on_main_repeat:"))


class CombinedPoliciesTests(unittest.TestCase):
    def test_2026_11_18_with_all_policies_leaves_at_most_2_starts(self):
        rows = sequence_2026_11_18()
        report = replay(rows, POLICIES, *WINDOW_2H)
        self.assertEqual(report.actual_starts, 14)
        self.assertLessEqual(report.simulated_starts, 2)
        self.assertGreaterEqual(report.saved, 12)
        self.assertEqual(report.saved, report.actual_starts - report.simulated_starts)
        self.assertEqual(report.lost_merges, 0)
        self.assertTrue(report.skips)

    def test_normal_merges_give_zero_skips_for_every_policy(self):
        rows = normal_merges()
        window = (T0 + timedelta(days=1), T0 + timedelta(days=1, hours=6))
        report = replay(rows, POLICIES, *window)
        self.assertEqual(report.actual_starts, 8)
        self.assertEqual(report.simulated_starts, 8)
        self.assertEqual(report.saved, 0)
        self.assertEqual(report.lost_merges, 0)
        self.assertEqual(report.skips, [])
        for name, policy in POLICIES.items():
            single = replay(rows, [policy], *window)
            self.assertEqual(single.saved, 0, name)
            self.assertEqual(single.skips, [], name)


if __name__ == "__main__":
    unittest.main()
