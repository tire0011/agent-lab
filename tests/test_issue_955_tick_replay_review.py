"""Review follow-up for #950 (#955): the replay's isolation copies.

The mistral review of PR #954 noted that ``replay()`` deep-copied the full
history for every policy on every candidate - O(policies x candidates x
history) - fine at the tested 300-row scale, but worth watching on much larger
production databases. #955 keeps the #950 isolation contract (a policy that
mutates its input cannot change the caller's rows or what another policy
sees) while cutting the copying cost: each policy gets one deep copy of the
full history per replay (its *master*) and a fresh prefix slice per
candidate, so deep copies are O(policies x rows) and the per-candidate work
is a cheap list slice plus one row copy.

These tests pin both halves: the isolation contract still holds under the
master+slice structure, and the number of history deep copies no longer
grows with the number of candidates.
"""

from __future__ import annotations

import copy
import json
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from modules import tick_replay
from modules.tick_replay import POLICIES, provider_cooldown, replay
from tests.test_issue_945_tick_replay import (
    T0,
    WEEKLY_LIMIT,
    _row,
    normal_merges,
    sequence_2026_11_18,
)

WINDOW_2H = (T0, T0 + timedelta(hours=2))


def many_rows(count: int) -> list[dict]:
    """*count* finished rows, one start every 10 minutes, none skipped."""
    return [
        _row(f"r{n:04d}", 10 * n, issue=800 + n % 20,
             provider=("codex", "claude")[n % 2], status="succeeded", seconds=600.0)
        for n in range(count)
    ]


class IsolationContractTests(unittest.TestCase):
    """#950's contract still holds with one master copy per policy (#955)."""

    def test_mutating_policy_cannot_change_caller_rows_or_other_policies(self):
        rows = sequence_2026_11_18()
        for row in rows:
            row["extra"] = {"nested": [1]}
        clean = replay(rows, [provider_cooldown], *WINDOW_2H)
        before = json.dumps(rows, sort_keys=True, default=str)

        def vandal(history, row):
            # Mutate at every candidate, not just the first.
            row["extra"]["nested"].append(99)
            row["provider"] = "vandal"
            for h in history:
                h["error"] = "vandalized"
                h["extra"]["nested"].append(99)
            return "allow"

        mixed = replay(rows, [vandal, provider_cooldown], *WINDOW_2H)
        self.assertEqual(json.dumps(rows, sort_keys=True, default=str), before)
        self.assertEqual(mixed, clean)

    def test_policy_never_receives_the_callers_row_objects(self):
        rows = many_rows(6)
        seen = []

        def identity(history, row):
            seen.append((id(row), {id(h) for h in history}))
            return "allow"

        replay(rows, [identity], *WINDOW_2H)
        caller_ids = {id(r) for r in rows}
        for row_id, history_ids in seen:
            self.assertNotIn(row_id, caller_ids)
            self.assertFalse(history_ids & caller_ids)

    def test_mutating_the_history_list_itself_stays_local_to_the_call(self):
        rows = many_rows(5)

        def clearer(history, row):
            history.clear()
            history.append({"fake": True})
            return "allow"

        seen_lengths = []

        def recorder(history, row):
            seen_lengths.append(len(history))
            self.assertNotIn({"fake": True}, [dict(h) for h in history])
            return "allow"

        # clearer runs before recorder at every candidate, and its own next
        # call must see the full prefix again (the master is untouched).
        replay(rows, [clearer, recorder, clearer], T0, T0 + timedelta(hours=2))
        expected = [n for n in range(5)]  # candidate n sees the n rows ended by it
        self.assertEqual(seen_lengths, expected)

    def test_history_prefix_matches_a_brute_force_filter_including_ties(self):
        # Rows with identical end times exercise the bisect prefix boundary.
        rows = [
            _row("a", 0, issue=1, provider="codex", seconds=60.0),
            _row("b", 0, issue=2, provider="claude", seconds=60.0),  # same end as "a"
            _row("c", 30, issue=3, provider="codex", seconds=60.0),
            _row("d", 60, issue=4, provider="claude", seconds=60.0),  # ends at minute 61
            _row("e", 61, issue=5, provider="codex", seconds=60.0),  # starts when d ends
        ]
        seen = []

        def recorder(history, row):
            seen.append([h["id"] for h in history])
            return "allow"

        replay(rows, [recorder], T0, T0 + timedelta(hours=3))
        brute_force = []
        for row in sorted(rows, key=lambda r: (r["started_at"], r["ended_at"])):
            started = datetime.fromisoformat(row["started_at"])
            brute_force.append(
                [r["id"] for r in sorted(rows, key=lambda r: (r["ended_at"], r["started_at"]))
                 if datetime.fromisoformat(r["ended_at"]) <= started]
            )
        self.assertEqual(seen, brute_force)
        self.assertEqual(seen[-1], ["a", "b", "c", "d"])  # "d" ended exactly at "e"'s start


class CopyScalingTests(unittest.TestCase):
    """#955: history deep copies scale with policies x rows, not candidates."""

    def _counted_replay(self, rows, policies, *window):
        real_deepcopy = copy.deepcopy
        counts = {"history_lists": 0, "row_dicts": 0, "other": 0}

        def spy(obj, *args, **kwargs):
            if isinstance(obj, list):
                counts["history_lists"] += 1
            elif isinstance(obj, dict):
                counts["row_dicts"] += 1
            else:
                counts["other"] += 1
            return real_deepcopy(obj, *args, **kwargs)

        with patch.object(tick_replay.copy, "deepcopy", spy):
            report = replay(rows, policies, *window)
        return report, counts

    def test_history_deep_copies_equal_the_policy_count_not_candidates(self):
        rows = many_rows(60)  # 60 candidates; the old code deep-copied 3 x 60 lists
        policies = [provider_cooldown, POLICIES["issue_loop_guard"],
                    POLICIES["same_gate_reason_x3"]]
        window = (T0, T0 + timedelta(hours=12))  # covers all 60 starts
        report, counts = self._counted_replay(rows, policies, *window)
        self.assertEqual(report.actual_starts, 60)
        self.assertEqual(counts["history_lists"], len(policies))
        # One row copy per policy per candidate, as before.
        self.assertEqual(counts["row_dicts"], len(policies) * 60)

    def test_copy_count_does_not_grow_when_the_window_adds_candidates(self):
        rows = many_rows(40)
        policies = [provider_cooldown]
        _, small = self._counted_replay(rows, policies, T0, T0 + timedelta(hours=1))
        _, large = self._counted_replay(rows, policies, T0, T0 + timedelta(hours=8))
        self.assertEqual(small["history_lists"], 1)
        self.assertEqual(large["history_lists"], 1)
        self.assertGreater(large["row_dicts"], small["row_dicts"])

    def test_report_is_identical_with_and_without_the_spy(self):
        rows = sequence_2026_11_18()
        plain = replay(rows, [provider_cooldown], *WINDOW_2H)
        spied, _ = self._counted_replay(rows, [provider_cooldown], *WINDOW_2H)
        self.assertEqual(plain, spied)


class LargerScaleTests(unittest.TestCase):
    """A few thousand rows with all policies stay fast (the #955 fix)."""

    def test_two_thousand_rows_replay_quickly_with_all_policies(self):
        rows = many_rows(2000)
        policies = [POLICIES[name] for name in sorted(POLICIES)]
        started = time.monotonic()
        report = replay(rows, policies, providers=["codex", "claude", "mistral"])
        elapsed = time.monotonic() - started
        # The pre-#955 code needed minutes at this size (quadratic deep
        # copies); the master+slice structure finishes in seconds.
        self.assertLess(elapsed, 30.0, f"2000-row replay took {elapsed:.1f}s")
        self.assertEqual(report.actual_starts, 2000)
        self.assertEqual(report.saved, report.actual_starts - report.simulated_starts)

    def test_realistic_mix_at_scale_matches_piecewise_runs(self):
        # Tiling the 2026-11-18 sequence must not change per-tile outcomes:
        # policies only look at rows ended by the candidate's start, and the
        # tiles are far apart, so the report equals the single-tile report
        # scaled by the tile count.
        tile = sequence_2026_11_18()
        shift = timedelta(days=30)
        tiled_rows = []
        for k in range(20):
            for row in tile:
                shifted = dict(row)
                started = datetime.fromisoformat(row["started_at"]) + k * shift
                ended = datetime.fromisoformat(row["ended_at"]) + k * shift
                shifted["started_at"] = started.isoformat()
                shifted["ended_at"] = ended.isoformat()
                tiled_rows.append(shifted)
        single = replay(tile, [provider_cooldown], *WINDOW_2H)
        tiled = replay(tiled_rows, [provider_cooldown],
                       T0, T0 + 20 * shift + timedelta(hours=2))
        self.assertEqual(tiled.actual_starts, 20 * single.actual_starts)
        self.assertEqual(tiled.saved, 20 * single.saved)
        self.assertEqual(tiled.lost_merges, 20 * single.lost_merges)


if __name__ == "__main__":
    unittest.main()
