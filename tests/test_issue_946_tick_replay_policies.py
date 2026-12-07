"""#946 (part 2 of #755): the issue_loop_guard, same_gate_reason_x3 and
already_on_main_repeat tick-replay policies.

`modules/tick_replay.py` gained three pure policies registered in
``POLICIES``. The tests use fixture rows only: no DB, no subprocess, no
network. The 2026-11-18 fixture and the normal-merges fixture are reused from
tests/test_issue_945_tick_replay.py.

Review fixes covered here: the loop guard measures its six-hour pause from
the fourth end of the latest group of more than three no-change ends spanning
at most one hour (a retry after the ends aged out of the one-hour window but
before the pause expires is still skipped); a no-change end is any eligible
terminal end with an empty diff or the no-publishable marker, excluding
goal-policy rejections; the gate policy reuses the #730 signature rules from
modules/gate_signature (shared with modules/gate_self_repair) and skips only
starts whose own recorded end would hit the streaking gate.
"""

from __future__ import annotations

import json
import unittest
from datetime import timedelta

from modules import gate_self_repair
from modules.tick_replay import (
    POLICIES,
    already_on_main_repeat,
    issue_loop_guard,
    replay,
    row_gate_failure_reason,
    row_is_no_change_end,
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
GOAL_POLICY_ERROR = "goal mentions disallowed keyword: 'daily budget'"
GATE_A = "timing_sensitive: tests/test_clock.py::test_slow, tests/test_clock.py::test_fast"
# Same flagged tests in a different order with a different hint: same reason.
GATE_A_REORDERED_HINT = (
    "timing_sensitive: tests/test_clock.py::test_fast, tests/test_clock.py::test_slow"
    "; hint: another hint"
)
GATE_A_HINT = GATE_A + "; hint: rerun with the local repair"
GATE_B = "timing_sensitive: tests/test_other.py::test_x; hint: rerun with the local repair"
# Parametrized ids containing the separators stay whole and distinct.
GATE_SEMI_1 = "tests/test_clock.py::test_clock[slow;1]"
GATE_SEMI_2 = "tests/test_clock.py::test_clock[slow;2]"
GATE_COMMA = "tests/test_clock.py::test_clock[slow,1]"
GATE_SEMI = f"timing_sensitive: {GATE_SEMI_1}, {GATE_SEMI_2}"
GATE_SEMI_REORDERED = f"timing_sensitive: {GATE_SEMI_2}, {GATE_SEMI_1}"
GATE_COMMA_ERROR = f"timing_sensitive: {GATE_COMMA}"
# Ambiguous legacy errors: no recoverable id boundaries, so no signature.
GATE_DOUBLE_HINT = "timing_sensitive: tests/test_a.py::test_b; hint: one; hint: two"
GATE_UNBALANCED = "timing_sensitive: tests/test_a.py::test_b[1, tests/test_a.py::test_c]"

WINDOW_2H = (T0, T0 + timedelta(hours=2))
WINDOW_8H = (T0, T0 + timedelta(hours=8))


def issue_loop_guard_sequence():
    """Issue 950 ends no-change 4 times within 30 min (ends at minutes 1, 11,
    21, 31); issue 952 only 3 times within 1 h."""
    rows = [
        _row(f"nc-{n}", 10 * n, issue=950, provider="codex", status="failed",
             error=NO_CHANGE, seconds=60.0)
        for n in range(4)
    ]
    rows += [
        # The four ends span 30 min, so the pause runs to minute 391. At minute
        # 90 the ends have aged out of the one-hour window, but the pause holds.
        _row("loop-hit", 90, issue=950, provider="codex", seconds=600.0),
        # A different issue is not skipped.
        _row("other-issue", 95, issue=951, provider="codex", seconds=600.0),
        # Exactly 6 h after the fourth end (minute 31) the issue runs again.
        _row("loop-expired", 391, issue=950, provider="codex", seconds=600.0),
        # Only 3 no-change ends within 1 h: not more than 3, no skip.
        _row("nc952-0", 100, issue=952, provider="codex", status="failed",
             error=NO_CHANGE, seconds=60.0),
        _row("nc952-1", 110, issue=952, provider="codex", status="failed",
             error=NO_CHANGE, seconds=60.0),
        _row("nc952-2", 120, issue=952, provider="codex", status="failed",
             error=NO_CHANGE, seconds=60.0),
        _row("three-ok", 130, issue=952, provider="codex", seconds=600.0),
    ]
    return rows


def empty_diff_eligibility_sequence():
    """Issue 960 has 4 empty-diff failures without the no-publishable message;
    issue 961 has 4 goal-policy rejections with empty diffs (not counted)."""
    rows = [
        _row(f"ed-{n}", 10 * n, issue=960, provider="codex", status="failed",
             error="worker crashed", seconds=60.0, diff_text="")
        for n in range(4)
    ]
    rows += [
        # 4 empty-diff failures within 1 h: the loop guard skips the next start.
        _row("ed-hit", 50, issue=960, provider="codex", seconds=600.0),
    ]
    rows += [
        _row(f"gp-{n}", 100 + 10 * n, issue=961, provider="codex", status="rejected",
             error=GOAL_POLICY_ERROR, seconds=60.0, diff_text="")
        for n in range(4)
    ]
    rows += [
        # Goal-policy rejections never counted, so issue 961 still runs.
        _row("gp-ok", 160, issue=961, provider="codex", seconds=600.0),
    ]
    return rows


def same_gate_reason_sequence():
    """The same gate failure reason (reordered ids / different hint) ends 3
    runs in a row; the next starts that would hit that gate are skipped, the
    others stay eligible."""
    rows = [
        _row("g1", 0, issue=970, provider="codex", status="failed",
             error=GATE_A, seconds=30.0),
        _row("g2", 10, issue=970, provider="codex", status="failed",
             error=GATE_A_REORDERED_HINT, seconds=30.0),
        _row("g3", 20, issue=971, provider="codex", status="failed",
             error=GATE_A_HINT, seconds=30.0),
        # Both starts would hit the streaking gate: skipped. s1's recorded end
        # extends the streak instead of resetting it, so s2 is skipped too.
        _row("s1", 30, issue=972, provider="codex", status="failed",
             error=GATE_A, seconds=30.0),
        _row("s2", 35, issue=973, provider="codex", status="failed",
             error=GATE_A, seconds=30.0),
        # Fails before the gate although the streak holds: eligible.
        _row("u1", 40, issue=974, provider="codex", status="failed",
             error="kaboom", seconds=30.0),
        # Hits a different gate: eligible (u1's kaboom end broke the streak).
        _row("u2", 45, issue=975, provider="codex", status="failed",
             error=GATE_B, seconds=30.0),
        # A merged end breaks the streak.
        _row("ok", 50, issue=976, provider="claude", status="merged", seconds=900.0),
        # The streak is gone: this start would hit gate A but is eligible.
        _row("s3", 60, issue=977, provider="codex", status="failed",
             error=GATE_A, seconds=30.0),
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


class NoChangeEndEligibilityTests(unittest.TestCase):
    """The live loop guard's eligibility, reproduced in replay (#753, #917)."""

    def test_empty_diff_failure_without_the_message_counts(self):
        row = _row("x", 0, issue=1, provider="codex", status="failed",
                   error="worker crashed", diff_text="")
        self.assertTrue(row_is_no_change_end(row))

    def test_no_publishable_marker_counts_with_a_diff(self):
        row = _row("x", 0, issue=1, provider="codex", status="needs_review",
                   error=NO_CHANGE)
        self.assertTrue(row_is_no_change_end(row))

    def test_plain_failure_with_a_diff_does_not_count(self):
        row = _row("x", 0, issue=1, provider="codex", status="failed",
                   error="kaboom")
        self.assertFalse(row_is_no_change_end(row))

    def test_goal_policy_rejection_never_counts(self):
        row = _row("x", 0, issue=1, provider="codex", status="rejected",
                   error=GOAL_POLICY_ERROR, diff_text="")
        self.assertFalse(row_is_no_change_end(row))

    def test_merged_with_empty_diff_does_not_count(self):
        row = _row("x", 0, issue=1, provider="codex", status="merged",
                   diff_text="")
        self.assertFalse(row_is_no_change_end(row))


class IssueLoopGuardTests(unittest.TestCase):
    def test_fixture_skips_the_retry_inside_the_six_hour_pause(self):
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

    def test_pause_is_measured_from_the_fourth_end_not_the_candidates_hour(self):
        # Ends at minutes 1, 11, 21, 31 span 30 min: trigger minute 31, pause to
        # minute 391. The retry at minute 90 sees no group inside its own
        # preceding hour, but is still skipped; minute 391 is allowed.
        rows = issue_loop_guard_sequence()
        report = replay(rows, [issue_loop_guard], *WINDOW_8H)
        skipped_ids = {s["row"]["id"] for s in report.skips}
        self.assertIn("loop-hit", skipped_ids)
        self.assertNotIn("loop-expired", skipped_ids)
        self.assertNotIn("other-issue", skipped_ids)
        self.assertNotIn("three-ok", skipped_ids)

    def test_empty_diff_failures_without_the_message_trigger_the_guard(self):
        rows = empty_diff_eligibility_sequence()
        report = replay(rows, [issue_loop_guard], *WINDOW_8H)
        skipped_ids = {s["row"]["id"] for s in report.skips}
        self.assertEqual(skipped_ids, {"ed-hit"})
        self.assertEqual(report.saved, 1)

    def test_goal_policy_rejections_do_not_trigger_the_guard(self):
        rows = empty_diff_eligibility_sequence()
        report = replay(rows, [issue_loop_guard], *WINDOW_8H)
        self.assertNotIn("gp-ok", {s["row"]["id"] for s in report.skips})

    def test_boundary_exactly_at_pause_end_allows(self):
        rows = [
            _row(f"nc-{n}", 10 * n, issue=950, provider="codex", status="failed",
                 error=NO_CHANGE, seconds=60.0)
            for n in range(4)  # ends 1, 11, 21, 31 -> pause until minute 391
        ]
        rows.append(_row("at-expiry", 391, issue=950, provider="codex"))
        rows.append(_row("before-expiry", 390, issue=950, provider="codex"))
        report = replay(rows, [issue_loop_guard], *WINDOW_8H)
        self.assertEqual([s["row"]["id"] for s in report.skips], ["before-expiry"])


class GateSignatureTests(unittest.TestCase):
    """row_gate_failure_reason reuses the #730 rules of gate_self_repair."""

    def test_matches_gate_self_repair_signature_for_failed_rows(self):
        errors = [
            GATE_A, GATE_A_HINT, GATE_A_REORDERED_HINT, GATE_B, GATE_SEMI,
            GATE_SEMI_REORDERED, GATE_COMMA_ERROR, GATE_DOUBLE_HINT,
            GATE_UNBALANCED, "kaboom", None,
        ]
        for error in errors:
            row = _row("x", 0, issue=1, provider="codex", status="failed", error=error)
            self.assertEqual(
                row_gate_failure_reason(row),
                gate_self_repair.timing_failure_signature(error),
                error,
            )

    def test_reordered_ids_and_hints_are_the_same_reason(self):
        a = _row("a", 0, issue=1, provider="codex", status="failed", error=GATE_A)
        b = _row("b", 0, issue=1, provider="codex", status="failed",
                 error=GATE_A_REORDERED_HINT)
        self.assertEqual(row_gate_failure_reason(a), row_gate_failure_reason(b))

    def test_parametrized_ids_stay_whole_and_distinct(self):
        semi = _row("s", 0, issue=1, provider="codex", status="failed", error=GATE_SEMI)
        semi_reordered = _row("sr", 0, issue=1, provider="codex", status="failed",
                              error=GATE_SEMI_REORDERED)
        comma = _row("c", 0, issue=1, provider="codex", status="failed",
                     error=GATE_COMMA_ERROR)
        one = _row("o", 0, issue=1, provider="codex", status="failed",
                   error=f"timing_sensitive: {GATE_SEMI_1}")
        self.assertEqual(row_gate_failure_reason(semi),
                         row_gate_failure_reason(semi_reordered))
        self.assertNotEqual(row_gate_failure_reason(semi),
                            row_gate_failure_reason(comma))
        self.assertNotEqual(row_gate_failure_reason(semi),
                            row_gate_failure_reason(one))
        expected = json.dumps(sorted({GATE_SEMI_1, GATE_SEMI_2}), separators=(",", ":"))
        self.assertEqual(row_gate_failure_reason(semi), expected)

    def test_ambiguous_errors_give_no_reason(self):
        for error in (GATE_DOUBLE_HINT, GATE_UNBALANCED,
                      "timing_sensitive: , tests/test_a.py::test_b",
                      "timing_sensitive: "):
            row = _row("x", 0, issue=1, provider="codex", status="failed", error=error)
            self.assertIsNone(row_gate_failure_reason(row), error)

    def test_only_failed_rows_have_a_reason(self):
        for status in ("needs_review", "merged", "timed_out", "succeeded"):
            row = _row("x", 0, issue=1, provider="codex", status=status, error=GATE_A)
            self.assertIsNone(row_gate_failure_reason(row), status)


class SameGateReasonTests(unittest.TestCase):
    def test_fixture_skips_the_next_starts_that_would_hit_the_gate(self):
        rows = same_gate_reason_sequence()
        report = replay(rows, [same_gate_reason_x3], *WINDOW_2H)
        self.assertEqual(report.actual_starts, len(rows))
        self.assertEqual(report.saved, 2)
        self.assertEqual(report.simulated_starts, len(rows) - 2)
        self.assertEqual(report.lost_merges, 0)
        self.assertEqual([s["row"]["id"] for s in report.skips], ["s1", "s2"])
        self.assertTrue(all(s["reason"].startswith("same_gate_reason_x3:")
                            for s in report.skips))

    def test_unrelated_candidates_stay_eligible_while_the_streak_holds(self):
        history = [
            _row(f"g{n}", 10 * n, issue=970 + n, provider="codex", status="failed",
                 error=GATE_A, seconds=30.0)
            for n in range(3)
        ]
        # A streak of 3 identical gate failures is in the history; the
        # candidate's own recorded end decides whether it would hit that gate.
        kaboom = _row("k", 40, issue=980, provider="codex", status="failed",
                      error="kaboom", seconds=30.0)
        other_gate = _row("b", 40, issue=981, provider="codex", status="failed",
                          error=GATE_B, seconds=30.0)
        merged = _row("m", 40, issue=982, provider="codex", status="merged",
                      seconds=30.0)
        same_gate = _row("a", 40, issue=983, provider="codex", status="failed",
                         error=GATE_A, seconds=30.0)
        self.assertEqual(same_gate_reason_x3(history, kaboom), "allow")
        self.assertEqual(same_gate_reason_x3(history, other_gate), "allow")
        self.assertEqual(same_gate_reason_x3(history, merged), "allow")
        decision = same_gate_reason_x3(history, same_gate)
        self.assertIsInstance(decision, tuple)
        self.assertEqual(decision[0], "skip")

    def test_different_reasons_in_a_row_do_not_trigger(self):
        rows = [
            _row("g1", 0, issue=970, provider="codex", status="failed", error=GATE_A),
            _row("g2", 10, issue=970, provider="codex", status="failed", error=GATE_B),
            _row("g3", 20, issue=970, provider="codex", status="failed", error=GATE_A),
            _row("s", 30, issue=971, provider="codex", status="failed",
                 error=GATE_A, seconds=600.0),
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
            _row("s", 30, issue=971, provider="codex", status="failed",
                 error=GATE_A, seconds=600.0),
        ]
        report = replay(rows, [same_gate_reason_x3], *WINDOW_2H)
        self.assertEqual(report.saved, 0)

    def test_ambiguous_gate_error_breaks_the_streak(self):
        rows = [
            _row("g1", 0, issue=970, provider="codex", status="failed", error=GATE_A),
            _row("g2", 10, issue=970, provider="codex", status="failed", error=GATE_A),
            _row("g3", 20, issue=970, provider="codex", status="failed",
                 error=GATE_DOUBLE_HINT),
            _row("s", 30, issue=971, provider="codex", status="failed",
                 error=GATE_A, seconds=600.0),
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


class FailureAndRerunTests(unittest.TestCase):
    """Interrupted, crashed, half-finished and repeated replay runs."""

    def test_policy_crash_halfway_propagates_and_rerun_is_identical(self):
        rows = issue_loop_guard_sequence()
        window = WINDOW_8H
        clean = replay(rows, POLICIES, *window)
        seen = []

        def crashes_on_third(history, row):
            seen.append(row["id"])
            if len(seen) == 3:
                raise RuntimeError("policy blew up")
            return "allow"

        before = json.dumps(rows, sort_keys=True)
        with self.assertRaises(RuntimeError):
            replay(rows, [*POLICIES.values(), crashes_on_third], *window)
        self.assertEqual(json.dumps(rows, sort_keys=True), before)
        self.assertEqual(replay(rows, POLICIES, *window), clean)

    def test_interrupted_and_garbled_rows_are_neither_starts_nor_ends(self):
        rows = issue_loop_guard_sequence()
        rows.append({
            "id": "interrupted", "started_at": (T0 + timedelta(minutes=25)).isoformat(),
            "ended_at": None, "issue": 950, "provider": "codex",
            "status": "interrupted", "error": NO_CHANGE, "diff_text": "",
        })
        rows.append({
            "id": "garbled", "started_at": "not a time", "ended_at": "nope",
            "issue": 950, "provider": "codex", "status": "failed",
            "error": NO_CHANGE, "diff_text": "",
        })
        report = replay(rows, [issue_loop_guard], *WINDOW_8H)
        # Neither row is a start, and neither counts as a no-change end: the
        # skip count is unchanged from the clean fixture.
        self.assertEqual(report.actual_starts, len(issue_loop_guard_sequence()))
        self.assertEqual(report.saved, 1)
        self.assertEqual(report.skips[0]["row"]["id"], "loop-hit")

    def test_running_twice_and_from_generators_is_deterministic(self):
        rows = same_gate_reason_sequence()
        first = replay(rows, POLICIES, *WINDOW_2H)
        second = replay(rows, POLICIES, *WINDOW_2H)
        from_gen = replay((r for r in rows), (p for p in POLICIES.values()), *WINDOW_2H)
        self.assertEqual(first, second)
        self.assertEqual(first, from_gen)
        # Mutating one report does not affect a fresh replay.
        first.skips[0]["row"]["status"] = "tampered"
        self.assertNotEqual(
            first.skips[0]["row"]["status"],
            replay(rows, POLICIES, *WINDOW_2H).skips[0]["row"]["status"],
        )

    def test_skipped_gate_rows_do_not_reset_the_streak(self):
        # s1 is skipped, but its recorded end still enters the history of s2
        # with the same gate reason, so s2 is skipped as well.
        rows = same_gate_reason_sequence()
        report = replay(rows, [same_gate_reason_x3], *WINDOW_2H)
        self.assertEqual([s["row"]["id"] for s in report.skips], ["s1", "s2"])


if __name__ == "__main__":
    unittest.main()
