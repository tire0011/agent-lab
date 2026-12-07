"""#945 (part 1 of #755): the pure tick replay module.

`modules/tick_replay.py` replays finished experiment rows with policies and
reports how many starts a policy would have saved. The tests use fixture rows
only: no DB, no subprocess, no network.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from modules import tick_replay
from modules.tick_replay import Report, provider_cooldown, replay

T0 = datetime(2026, 11, 18, 8, 0, tzinfo=timezone.utc)
WEEKLY_LIMIT = "You've hit your weekly limit · resets 12pm (UTC)"
EMPTY_USAGE = json.dumps({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
USED = json.dumps({"input_tokens": 52000, "output_tokens": 4100})


def _row(exp_id, minute, *, issue, provider, status="failed", error=None, seconds=600.0,
         usage=USED, start=T0, diff_text="diff --git a/x.py b/x.py"):
    started = start + timedelta(minutes=minute)
    return {
        "id": exp_id,
        "started_at": started.isoformat(),
        "ended_at": (started + timedelta(seconds=seconds)).isoformat(),
        "issue": issue,
        "provider": provider,
        "status": status,
        "error": error,
        "diff_text": diff_text,
        "implementation_usage_json": usage,
        "duration": seconds,
    }


def sequence_2026_11_18():
    """The 2026-11-18 08:00-10:00 UTC starts (#753): 5 Claude runs that ended on
    the weekly limit and 9 Codex runs of about 4 s with empty usage, one start
    roughly every 8 minutes."""
    rows = []
    claude_minutes = (0, 17, 42, 68, 93)
    codex_minutes = (8, 25, 34, 51, 59, 76, 85, 101, 110)
    for n, minute in enumerate(claude_minutes):
        rows.append(_row(f"claude-{n}", minute, issue=745 + n % 2, provider="claude",
                         error=WEEKLY_LIMIT, seconds=6.0, usage=None))
    for n, minute in enumerate(codex_minutes):
        rows.append(_row(f"codex-{n}", minute, issue=745 + n % 2, provider="codex",
                         error="codex exited 1", seconds=4.0, usage=EMPTY_USAGE))
    return rows


def normal_merges(count=8, start=T0 + timedelta(days=1)):
    return [
        _row(f"ok-{n}", 45 * n, issue=800 + n, provider=("codex", "claude")[n % 2],
             status="merged", seconds=900.0, start=start)
        for n in range(count)
    ]


class SequenceTests(unittest.TestCase):
    def test_2026_11_18_sequence_saves_at_least_8_of_14(self):
        rows = sequence_2026_11_18()
        self.assertEqual(len(rows), 14)
        report = replay(rows, [provider_cooldown], T0, T0 + timedelta(hours=2))
        self.assertIsInstance(report, Report)
        self.assertEqual(report.actual_starts, 14)
        self.assertEqual(report.saved, report.actual_starts - report.simulated_starts)
        self.assertGreaterEqual(report.saved, 8)
        self.assertEqual(report.lost_merges, 0)
        self.assertTrue(report.skips)
        self.assertTrue(all("providers_cooling_down" in s["reason"] for s in report.skips))

    def test_normal_merges_give_zero_skips(self):
        rows = normal_merges()
        report = replay(rows, [provider_cooldown], T0 + timedelta(days=1),
                        T0 + timedelta(days=1, hours=6))
        self.assertEqual(report.actual_starts, 8)
        self.assertEqual(report.simulated_starts, 8)
        self.assertEqual(report.saved, 0)
        self.assertEqual(report.lost_merges, 0)
        self.assertEqual(report.skips, [])

    def test_policy_skipping_a_merged_row_reports_a_lost_merge(self):
        rows = [
            _row("m0", 0, issue=800, provider="codex", status="merged", seconds=900.0),
            _row("f1", 30, issue=801, provider="claude", status="failed",
                 error="kaboom", seconds=600.0),
        ]

        def always_skip(history, row):
            return ("skip", "test policy skips everything")

        report = replay(rows, [always_skip], T0, T0 + timedelta(hours=2))
        self.assertEqual(report.actual_starts, 2)
        self.assertEqual(report.saved, 2)
        self.assertEqual(report.simulated_starts, 0)
        self.assertEqual(report.lost_merges, 1)
        self.assertEqual(len(report.skips), 2)
        self.assertEqual(report.skips[0]["reason"], "test policy skips everything")
        self.assertTrue(report.skips[0]["merged"])
        self.assertFalse(report.skips[1]["merged"])
        self.assertEqual(report.skips[0]["row"], rows[0])
        self.assertEqual(report.skips[1]["row"], rows[1])

    def test_report_keeps_only_the_first_five_skips(self):
        rows = [
            _row(f"s{n}", 10 * n, issue=900, provider="codex", seconds=60.0)
            for n in range(7)
        ]
        report = replay(rows, [lambda history, row: ("skip", "cap me")], T0, T0 + timedelta(hours=2))
        self.assertEqual(report.saved, 7)
        self.assertEqual(len(report.skips), 5)
        self.assertTrue(all(s["reason"] == "cap me" for s in report.skips))


class ReplaySemanticsTests(unittest.TestCase):
    def test_same_input_gives_the_same_report(self):
        rows = sequence_2026_11_18()
        first = replay(rows, [provider_cooldown], T0, T0 + timedelta(hours=2))
        second = replay(list(reversed(rows)), [provider_cooldown], T0, T0 + timedelta(hours=2))
        self.assertEqual(first, second)

    def test_rows_outside_the_range_are_not_starts_but_still_history(self):
        rows = [
            # Before the window: its weekly limit still cools Claude inside it.
            _row("pre", -30, issue=745, provider="claude", error=WEEKLY_LIMIT,
                 seconds=6.0, usage=None),
            _row("c0", 8, issue=745, provider="codex", error="codex exited 1",
                 seconds=4.0, usage=EMPTY_USAGE),
            _row("c1", 17, issue=746, provider="claude", error=WEEKLY_LIMIT,
                 seconds=6.0, usage=None),
            # After the window: not a start.
            _row("post", 200, issue=747, provider="codex", seconds=4.0, usage=EMPTY_USAGE),
        ]
        report = replay(rows, [provider_cooldown], T0, T0 + timedelta(hours=2))
        self.assertEqual(report.actual_starts, 2)
        self.assertEqual(report.simulated_starts, 1)  # only the first Codex probe ran
        self.assertEqual(report.saved, 1)

    def test_unfinished_rows_are_ignored(self):
        rows = sequence_2026_11_18()
        rows.append({"id": "open", "started_at": (T0 + timedelta(minutes=5)).isoformat(),
                     "issue": 745, "provider": "codex", "status": "running"})
        report = replay(rows, [provider_cooldown], T0, T0 + timedelta(hours=2))
        self.assertEqual(report.actual_starts, 14)

    def test_allow_decisions_and_non_skip_tuples_run_the_start(self):
        rows = normal_merges(count=2)
        report = replay(rows, [lambda history, row: "allow",
                               lambda history, row: ("not-a-skip", "ignored")],
                        T0 + timedelta(days=1), T0 + timedelta(days=2))
        self.assertEqual(report.saved, 0)
        self.assertEqual(report.simulated_starts, 2)


class EveryPolicyTests(unittest.TestCase):
    """Review of 52e54b63: every policy is asked, a row is counted once."""

    def test_every_policy_is_asked_for_every_start_even_after_a_skip(self):
        rows = normal_merges(count=3)
        calls = {"first": [], "second": [], "third": []}

        def make(name, decision):
            def policy(history, row):
                calls[name].append(row["id"])
                return decision
            return policy

        report = replay(
            rows,
            [make("first", ("skip", "first says no")),
             make("second", ("skip", "second says no")),
             make("third", "allow")],
            T0 + timedelta(days=1), T0 + timedelta(days=2),
        )
        expected = [r["id"] for r in rows]
        self.assertEqual(calls["first"], expected)
        self.assertEqual(calls["second"], expected)
        self.assertEqual(calls["third"], expected)
        # Two skipping policies, but each row counts once.
        self.assertEqual(report.actual_starts, 3)
        self.assertEqual(report.saved, 3)
        self.assertEqual(report.lost_merges, 3)
        self.assertEqual(report.simulated_starts, 0)
        for skip in report.skips:
            self.assertEqual(skip["reason"], "first says no")
            self.assertEqual(skip["reasons"], ["first says no", "second says no"])

    def test_reason_follows_policy_order_deterministically(self):
        rows = normal_merges(count=1)
        a = lambda history, row: ("skip", "a")  # noqa: E731
        b = lambda history, row: ("skip", "b")  # noqa: E731
        window = (T0 + timedelta(days=1), T0 + timedelta(days=2))
        self.assertEqual(replay(rows, [a, b], *window).skips[0]["reason"], "a")
        self.assertEqual(replay(rows, [b, a], *window).skips[0]["reason"], "b")
        self.assertEqual(replay(rows, {"a": a, "b": b}, *window).skips[0]["reasons"], ["a", "b"])

    def test_allow_after_skip_does_not_unskip(self):
        rows = normal_merges(count=2)
        report = replay(rows, [lambda h, r: ("skip", "no"), lambda h, r: "allow"],
                        T0 + timedelta(days=1), T0 + timedelta(days=2))
        self.assertEqual(report.saved, 2)
        self.assertEqual(report.simulated_starts, 0)

    def test_skip_record_holds_the_complete_original_row(self):
        rows = sequence_2026_11_18()
        report = replay(rows, [provider_cooldown], T0, T0 + timedelta(hours=2))
        by_id = {r["id"]: r for r in rows}
        self.assertEqual(len(report.skips), 5)
        for skip in report.skips:
            row = skip["row"]
            for key in ("id", "started_at", "ended_at", "issue", "provider", "status",
                        "error", "duration", "implementation_usage_json"):
                self.assertIn(key, row)
            self.assertEqual(row, by_id[row["id"]])
            self.assertIn("providers_cooling_down", skip["reason"])
        starts = [s["row"]["started_at"] for s in report.skips]
        self.assertEqual(starts, sorted(starts))

    def test_skip_record_is_a_copy_of_the_row(self):
        rows = normal_merges(count=1)
        rows[0]["extra"] = {"nested": [1]}
        report = replay(rows, [lambda h, r: ("skip", "x")],
                        T0 + timedelta(days=1), T0 + timedelta(days=2))
        rows[0]["status"] = "changed later"
        rows[0]["extra"]["nested"].append(2)
        self.assertEqual(report.skips[0]["row"]["status"], "merged")
        self.assertEqual(report.skips[0]["row"]["extra"], {"nested": [1]})


class FailureAndRerunTests(unittest.TestCase):
    """Crash halfway, interrupted rows, mutating policies, repeated runs."""

    def test_policy_crash_halfway_propagates_and_leaves_no_state(self):
        rows = sequence_2026_11_18()
        window = (T0, T0 + timedelta(hours=2))
        clean = replay(rows, [provider_cooldown], *window)
        seen = []

        def crashes_on_third(history, row):
            seen.append(row["id"])
            if len(seen) == 3:
                raise RuntimeError("policy blew up")
            return "allow"

        before = json.dumps(rows, sort_keys=True)
        with self.assertRaises(RuntimeError):
            replay(rows, [provider_cooldown, crashes_on_third], *window)
        self.assertEqual(json.dumps(rows, sort_keys=True), before)
        # A rerun after the crash is identical to a fresh run.
        self.assertEqual(replay(rows, [provider_cooldown], *window), clean)

    def test_mutating_policy_cannot_change_input_or_other_policies(self):
        rows = sequence_2026_11_18()
        window = (T0, T0 + timedelta(hours=2))
        clean = replay(rows, [provider_cooldown], *window)
        before = json.dumps(rows, sort_keys=True)

        def vandal(history, row):
            row["provider"] = "nobody"
            row["error"] = None
            for h in history:
                h["error"] = None
                h["duration"] = 9999
            history.clear()
            return "allow"

        mixed = replay(rows, [vandal, provider_cooldown], *window)
        self.assertEqual(json.dumps(rows, sort_keys=True), before)
        self.assertEqual(mixed, clean)

    def test_interrupted_and_malformed_rows(self):
        rows = sequence_2026_11_18()
        rows += [
            # Interrupted: never ended, not a start.
            {"id": "interrupted", "started_at": (T0 + timedelta(minutes=3)).isoformat(),
             "ended_at": None, "issue": 745, "provider": "codex", "status": "interrupted"},
            # Unparseable timestamps are ignored, not a crash.
            {"id": "garbled", "started_at": "not a time", "ended_at": "nope",
             "issue": 745, "provider": "codex", "status": "failed"},
            # Unreadable usage is not proof of "empty": no cooldown from it.
            _row("odd-usage", 115, issue=746, provider="mistral", seconds=3.0,
                 usage="{broken json"),
        ]
        report = replay(rows, [provider_cooldown], T0, T0 + timedelta(hours=2))
        self.assertEqual(report.actual_starts, 15)
        self.assertEqual(report.saved + report.simulated_starts, 15)
        self.assertGreaterEqual(report.saved, 8)

    def test_running_twice_and_from_a_generator(self):
        rows = sequence_2026_11_18()
        window = (T0, T0 + timedelta(hours=2))
        first = replay(rows, [provider_cooldown], *window)
        second = replay(rows, [provider_cooldown], *window)
        from_gen = replay((r for r in rows), (p for p in [provider_cooldown]), *window)
        self.assertEqual(first, second)
        self.assertEqual(first, from_gen)
        # The report itself is a value: mutating one does not affect another.
        first.skips[0]["row"]["status"] = "tampered"
        self.assertNotEqual(first.skips[0]["row"]["status"],
                            replay(rows, [provider_cooldown], *window).skips[0]["row"]["status"])

    def test_empty_inputs(self):
        self.assertEqual(replay([], [provider_cooldown], T0, T0 + timedelta(hours=1)),
                         Report(0, 0, 0, 0, []))
        rows = normal_merges(count=2)
        report = replay(rows, [], T0 + timedelta(days=1), T0 + timedelta(days=2))
        self.assertEqual((report.actual_starts, report.simulated_starts, report.saved), (2, 2, 0))


class PurityTests(unittest.TestCase):
    def test_no_db_or_subprocess_calls(self):
        rows = sequence_2026_11_18()
        with patch("sqlite3.connect") as connect, patch("subprocess.run") as run:
            report = replay(rows, [provider_cooldown], T0, T0 + timedelta(hours=2))
            replay(rows, [provider_cooldown], T0, T0 + timedelta(hours=2))
        connect.assert_not_called()
        run.assert_not_called()
        self.assertGreaterEqual(report.saved, 8)
        # The module itself never imports the side-effecting modules.
        self.assertNotIn("sqlite3", vars(tick_replay))
        self.assertNotIn("subprocess", vars(tick_replay))


if __name__ == "__main__":
    unittest.main()
