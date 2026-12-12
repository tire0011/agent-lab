"""#1001 (review follow-up for #994): cross-boot visibility and boot-change
awareness.

1. scripts/verify_issue_994_followup.py latest_llama_restart() searches all
   system boots within LLAMA_RESTART_WINDOW (--since/--until, no --boot), so
   a llama-server restart is still detectable when the current boot has no
   restarts yet (e.g. right after a reboot).
2. modules/host_health._record_health_tick() records the boot id with every
   tick and returns None when the previous tick was in a different boot, so
   the non-blocking health_tick_gap warning ignores gaps that cross a boot-id
   change (VM reboot, planned downtime, first tick after a deploy) while
   same-boot gaps beyond LLAMA_RESTART_WINDOW still warn.
"""

from __future__ import annotations

import importlib.util
import sqlite3
import tempfile
import unittest
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from modules import host_health

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_issue_994_followup.py"
_spec = importlib.util.spec_from_file_location("verify_issue_994_followup", SCRIPT)
verify = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify)

NOW = datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)
Usage = namedtuple("Usage", "total used free")
GB = host_health.GB


class LatestLlamaRestartCrossBootTests(unittest.TestCase):
    """The journal fallback lookup must not be limited to the current boot."""

    def run_lookup(self, stdout="", stderr="", exc=None):
        if exc is not None:
            side = {"side_effect": exc}
        else:
            side = {"return_value": mock.Mock(stdout=stdout, stderr=stderr)}
        with mock.patch.object(verify.subprocess, "run", **side) as run:
            return verify.latest_llama_restart("llama-server", NOW), run

    def test_searches_all_boots_within_the_window_not_just_current_boot(self):
        (status, _), run = self.run_lookup("1765290000.123456 vm systemd[1]: Scheduled restart job\n")
        self.assertEqual(status, "found")
        argv = run.call_args.args[0]
        self.assertNotIn("--boot", argv)
        since = (NOW - host_health.LLAMA_RESTART_WINDOW).timestamp()
        self.assertIn(f"--since=@{since:.0f}", argv)
        self.assertIn(f"--until=@{NOW.timestamp():.0f}", argv)
        self.assertIn("--system", argv)
        self.assertIn("--unit=llama-server.service", argv)
        self.assertIn(f"MESSAGE_ID={host_health.SYSTEMD_RESTART_SCHEDULED}", argv)

    def test_no_entries_anywhere_in_the_window_is_none(self):
        self.assertEqual(self.run_lookup("-- No entries --\n")[0], ("none", None))


class JournalReportCrossBootTests(unittest.TestCase):
    """After a reboot with no restarts since, the cross-boot lookup can still
    confirm a restart that happened within the window before the reboot."""

    def setUp(self):
        for name, value in (("_systemctl_show", {"NRestarts": "0"}),
                            ("_journal_readable", True)):
            p = mock.patch.object(host_health, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def test_restart_from_before_a_reboot_confirms(self):
        # 10 min before NOW: inside the 20 min window, but in an earlier boot.
        stamp = (NOW - timedelta(minutes=10)).timestamp()
        calls = []

        def detector(service, at):
            calls.append(at)
            return 0 if len(calls) == 1 else 1

        with mock.patch.object(host_health, "_recent_llama_restarts", side_effect=detector), \
                mock.patch.object(verify, "latest_llama_restart", return_value=("found", stamp)):
            report = verify.journal_report(NOW, user="agent", expected_user="agent")
        self.assertEqual((report["outcome"], report["status"]), (verify.PASSED, "confirmed"))
        self.assertEqual(calls[1], datetime.fromtimestamp(stamp + 1, tz=timezone.utc))

    def test_nothing_in_the_window_anywhere_is_incomplete_with_cross_boot_detail(self):
        with mock.patch.object(host_health, "_recent_llama_restarts", return_value=0), \
                mock.patch.object(verify, "latest_llama_restart", return_value=("none", None)):
            report = verify.journal_report(NOW, user="agent", expected_user="agent")
        self.assertEqual((report["outcome"], report["status"]),
                         (verify.INCOMPLETE, "no_matching_entries"))
        self.assertIn("across all boots", report["detail"])


class BootAwareTickGapTests(unittest.TestCase):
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
            "StateChangeTimestamp": "Mon 2026-12-10 14:00:00 UTC",
        })
        llama.start()
        self.addCleanup(llama.stop)
        journal = mock.patch.object(host_health, "_recent_llama_restarts", return_value=0)
        journal.start()
        self.addCleanup(journal.stop)
        # The gap warning is about an unreadable journal (#994); see the
        # readable-journal test below for the other case.
        readable = mock.patch.object(host_health, "_journal_readable", return_value=False)
        self.journal_readable = readable.start()
        self.addCleanup(readable.stop)
        self.boot_id = self.root / "boot-id"
        self.boot_id.write_text("boot-one")
        boot = mock.patch.object(host_health, "BOOT_ID", self.boot_id)
        boot.start()
        self.addCleanup(boot.stop)
        self.now = NOW

    def check(self, now):
        with mock.patch("modules.host_health.shutil.disk_usage",
                        return_value=Usage(29 * GB, 14 * GB, 15 * GB)):
            return host_health.check("/", str(self.tmp), now, db_path=self.db)

    def gap_problems(self, now):
        return [p for p in self.check(now) if p.name == "health_tick_gap"]

    def test_same_boot_gap_beyond_window_still_warns(self):
        self.assertEqual(self.check(self.now), [])
        problems = self.gap_problems(self.now + timedelta(minutes=30))
        self.assertEqual(len(problems), 1)
        self.assertFalse(problems[0].blocking)
        self.assertIn("30 min apart", problems[0].detail)

    def test_no_gap_warning_while_the_journal_is_readable(self):
        """2026-12-12: the warning kept coming after agent joined systemd-journal."""
        self.journal_readable.return_value = True
        self.check(self.now)
        self.assertEqual(self.gap_problems(self.now + timedelta(minutes=30)), [])

    def test_gap_crossing_a_boot_change_does_not_warn(self):
        self.check(self.now)
        # the VM rebooted (planned downtime): 6 h later, new boot id
        self.boot_id.write_text("boot-two")
        self.assertEqual(self.gap_problems(self.now + timedelta(hours=6)), [])
        # the tick was still recorded under the new boot id
        with sqlite3.connect(self.db) as conn:
            rows = conn.execute(
                "SELECT boot_id FROM host_health_ticks ORDER BY observed").fetchall()
        self.assertEqual([r[0] for r in rows], ["boot-one", "boot-two"])
        # a same-boot gap after the reboot warns again
        problems = self.gap_problems(self.now + timedelta(hours=6, minutes=30))
        self.assertEqual(len(problems), 1)

    def test_record_health_tick_returns_none_across_boots_and_the_gap_within(self):
        self.assertIsNone(host_health._record_health_tick(self.db, self.now))
        gap = host_health._record_health_tick(self.db, self.now + timedelta(minutes=30))
        self.assertEqual(round(gap), 1800)
        self.boot_id.write_text("boot-two")
        self.assertIsNone(host_health._record_health_tick(self.db, self.now + timedelta(hours=6)))
        gap = host_health._record_health_tick(self.db, self.now + timedelta(hours=6, minutes=5))
        self.assertEqual(round(gap), 300)

    def test_legacy_table_without_boot_id_column_is_migrated(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("CREATE TABLE host_health_ticks (observed REAL PRIMARY KEY)")
            conn.execute("INSERT INTO host_health_ticks VALUES (?)",
                         ((self.now - timedelta(hours=6)).timestamp(),))
        # the pre-#1001 row has no boot id: treated as a different boot, so
        # the 6 h gap does not warn (never a false alarm after the upgrade)
        self.assertIsNone(host_health._record_health_tick(self.db, self.now))
        with sqlite3.connect(self.db) as conn:
            columns = [row[1] for row in conn.execute("PRAGMA table_info(host_health_ticks)")]
        self.assertIn("boot_id", columns)
        # and the next same-boot gap is measured normally
        gap = host_health._record_health_tick(self.db, self.now + timedelta(minutes=30))
        self.assertEqual(round(gap), 1800)

    def test_tick_cadence_still_reads_the_new_schema(self):
        self.check(self.now)
        self.check(self.now + timedelta(minutes=15))
        self.assertEqual([round(g) for g in host_health.tick_cadence(self.db)], [900])


if __name__ == "__main__":
    unittest.main()
