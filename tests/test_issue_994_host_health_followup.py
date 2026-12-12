"""#994 (review follow-up for #991): monitoring the health tick cadence.

_recent_counter_growth only sees NRestarts growth between two health ticks
inside LLAMA_RESTART_WINDOW (20 min); a wider tick gap can hide an active
crash loop when the journal is unreadable. Health ticks are now recorded
(host_health_ticks) and a gap beyond the window is a non-blocking
health_tick_gap problem, reported to the owner at most once a day.
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from modules import host_health

Usage = namedtuple("Usage", "total used free")
GB = host_health.GB


class TickCadenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tmp = self.root / "tmp"
        self.tmp.mkdir()
        self.db = str(self.root / "agent.db")
        with sqlite3.connect(self.db) as conn:
            conn.execute("CREATE TABLE nexus_initiative_log (tick_id TEXT PRIMARY KEY, created_at TEXT, "
                         "decision TEXT, source_kind TEXT, source_ref TEXT, reason TEXT, "
                         "considered_json TEXT, detail TEXT)")
        mem = self.root / "meminfo"
        mem.write_text("MemTotal: 8000000 kB\nMemAvailable: 4000000 kB\n")
        patcher = mock.patch.object(host_health, "MEMINFO", str(mem))
        patcher.start()
        self.addCleanup(patcher.stop)
        llama = mock.patch.object(host_health, "_systemctl_show", return_value={
            "LoadState": "loaded", "ActiveState": "active", "NRestarts": "0",
            "StateChangeTimestamp": "Mon 2026-12-09 14:00:00 UTC",
        })
        llama.start()
        self.addCleanup(llama.stop)
        journal = mock.patch.object(host_health, "_recent_llama_restarts", return_value=0)
        journal.start()
        self.addCleanup(journal.stop)
        # The gap warning applies to an unreadable journal only (2026-12-12);
        # pinned so the test does not depend on the runner's journal access.
        readable = mock.patch.object(host_health, "_journal_readable", return_value=False)
        readable.start()
        self.addCleanup(readable.stop)
        self.now = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
        self.boot_id = self.root / "boot-id"
        self.boot_id.write_text("test-boot")
        boot = mock.patch.object(host_health, "BOOT_ID", self.boot_id)
        boot.start()
        self.addCleanup(boot.stop)

    def check(self, now):
        with mock.patch("modules.host_health.shutil.disk_usage",
                        return_value=Usage(29 * GB, 14 * GB, 15 * GB)):
            return host_health.check("/", str(self.tmp), now, db_path=self.db)

    def run_health(self, now):
        with mock.patch("modules.host_health.shutil.disk_usage",
                        return_value=Usage(29 * GB, 14 * GB, 15 * GB)):
            return host_health.run(self.db, tmp=str(self.tmp), cleanups=[], now=now)

    def test_first_tick_records_without_warning(self):
        self.assertEqual(self.check(self.now), [])
        with sqlite3.connect(self.db) as conn:
            rows = conn.execute("SELECT observed FROM host_health_ticks").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(host_health.tick_cadence(self.db), [])

    def test_a_gap_within_the_restart_window_is_no_warning(self):
        self.check(self.now)
        problems = self.check(self.now + timedelta(minutes=15))
        self.assertEqual(problems, [])

    def test_a_gap_beyond_the_window_is_a_non_blocking_warning_once_a_day(self):
        self.check(self.now)
        result = self.run_health(self.now + timedelta(minutes=30))
        gap = [p for p in result.problems if p.name == "health_tick_gap"]
        self.assertEqual(len(gap), 1)
        self.assertFalse(gap[0].blocking)
        self.assertIn("30 min apart", gap[0].detail)
        self.assertIn("#994", gap[0].detail)
        self.assertEqual(len(result.messages), 1)
        self.assertIn("health checks 30 min apart", result.messages[0])
        # a 1 min gap is inside the window again: no new problem, and within
        # 24 h the owner does not hear about the earlier warning again
        again = self.run_health(self.now + timedelta(minutes=31))
        self.assertEqual([p for p in again.problems if p.name == "health_tick_gap"], [])
        self.assertEqual(again.messages, [])
        # after 24 h the warning is reported again
        later = self.run_health(self.now + timedelta(hours=25))
        self.assertEqual(len([m for m in later.messages if "health checks" in m]), 1)

    def test_tick_cadence_reports_the_gaps(self):
        self.check(self.now)
        self.check(self.now + timedelta(minutes=15))
        self.check(self.now + timedelta(minutes=45))
        gaps = host_health.tick_cadence(self.db)
        self.assertEqual([round(g) for g in gaps], [900, 1800])

    def test_tick_cadence_on_a_missing_db_is_empty(self):
        self.assertEqual(host_health.tick_cadence(str(self.root / "missing.db")), [])


class CrashLoopBlindSpotTests(unittest.TestCase):
    """The scenario #994 flagged: journal unreadable, ticks wider than the
    window - the NRestarts fallback misses the crash loop, but the tick-gap
    warning makes the blind spot visible."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tmp = self.root / "tmp"
        self.tmp.mkdir()
        self.db = str(self.root / "agent.db")
        with sqlite3.connect(self.db) as conn:
            conn.execute("CREATE TABLE nexus_initiative_log (tick_id TEXT PRIMARY KEY, created_at TEXT, "
                         "decision TEXT, source_kind TEXT, source_ref TEXT, reason TEXT, "
                         "considered_json TEXT, detail TEXT)")
        mem = self.root / "meminfo"
        mem.write_text("MemTotal: 8000000 kB\nMemAvailable: 4000000 kB\n")
        patcher = mock.patch.object(host_health, "MEMINFO", str(mem))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.now = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)
        self.boot_id = self.root / "boot-id"
        self.boot_id.write_text("test-boot")
        boot = mock.patch.object(host_health, "BOOT_ID", self.boot_id)
        boot.start()
        self.addCleanup(boot.stop)

    def check(self, now, nrestarts, *, journal_readable, journal_lines=None):
        props = {"LoadState": "loaded", "ActiveState": "active", "NRestarts": str(nrestarts),
                 "StateChangeTimestamp": "Mon 2026-12-09 14:00:00 UTC"}
        patches = [
            mock.patch("modules.host_health.shutil.disk_usage",
                       return_value=Usage(29 * GB, 14 * GB, 15 * GB)),
            mock.patch.object(host_health, "_systemctl_show", return_value=props),
            mock.patch.object(host_health, "_journal_readable", return_value=journal_readable),
        ]
        if journal_lines is not None:
            proc = mock.Mock(stdout=journal_lines, stderr="")
            patches.append(mock.patch.object(host_health.subprocess, "run", return_value=proc))
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        return host_health.check("/", str(self.tmp), now, db_path=self.db)

    def test_wide_gap_with_unreadable_journal_misses_the_loop_but_warns(self):
        self.assertEqual(self.check(self.now, 0, journal_readable=False), [])
        problems = self.check(self.now + timedelta(minutes=30), 5, journal_readable=False)
        names = [p.name for p in problems]
        # the counter fallback cannot see growth across a 30 min gap ...
        self.assertNotIn("llama_server_crashloop", names)
        # ... but the tick-gap warning exposes the blind spot (#994)
        self.assertEqual(names, ["health_tick_gap"])

    def test_wide_gap_with_readable_journal_still_catches_the_loop(self):
        lines = "1765206000.123456 host systemd[1]: Scheduled restart job\n" * 5
        self.check(self.now, 0, journal_readable=True, journal_lines=lines)
        problems = self.check(self.now + timedelta(minutes=30), 5,
                              journal_readable=True, journal_lines=lines)
        blocking = [p for p in problems if p.blocking]
        self.assertEqual([p.name for p in blocking], ["llama_server_crashloop"])

    def test_narrow_gap_with_unreadable_journal_still_catches_the_loop(self):
        self.check(self.now, 0, journal_readable=False)
        problems = self.check(self.now + timedelta(minutes=15), 5, journal_readable=False)
        self.assertEqual([p.name for p in problems if p.blocking], ["llama_server_crashloop"])


if __name__ == "__main__":
    unittest.main()
