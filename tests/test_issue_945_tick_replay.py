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
         usage=USED, start=T0):
    started = start + timedelta(minutes=minute)
    return {
        "id": exp_id,
        "started_at": started.isoformat(),
        "ended_at": (started + timedelta(seconds=seconds)).isoformat(),
        "issue": issue,
        "provider": provider,
        "status": status,
        "error": error,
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
