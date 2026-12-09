"""Host health checks at the tick start (2026-11-22: disk 93 % full, unnoticed)."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import tempfile
import time
import unittest
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import nexus_tick
from modules import host_health

Usage = namedtuple("Usage", "total used free")
GB = host_health.GB


class HostHealthTests(unittest.TestCase):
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
        # Isolate the checks from the test host's real systemd: an active
        # llama-server by default, like a healthy VM.
        llama = mock.patch.object(host_health, "_systemctl_show", return_value={
            "LoadState": "loaded", "ActiveState": "active", "NRestarts": "0",
            "StateChangeTimestamp": "Mon 2026-12-08 14:00:00 UTC",
        })
        llama.start()
        self.addCleanup(llama.stop)
        journal = mock.patch.object(host_health, "_recent_llama_restarts", return_value=0)
        journal.start()
        self.addCleanup(journal.stop)

    def disk(self, free_gb, total_gb=29):
        return mock.patch("modules.host_health.shutil.disk_usage",
                          return_value=Usage(total_gb * GB, (total_gb - free_gb) * GB, free_gb * GB))

    def run_check(self, **kwargs):
        return host_health.run(self.db, tmp=str(self.tmp), **kwargs)

    def test_healthy_host_has_no_problems_or_messages(self):
        with self.disk(15):
            result = self.run_check()
        self.assertEqual(result.problems, [])
        self.assertEqual(result.messages, [])

    def test_low_disk_cleans_up_first_and_blocks_only_if_still_low(self):
        calls = []
        with self.disk(2):
            result = self.run_check(cleanups=[lambda: calls.append(1) or 7])
        self.assertEqual(calls, [1])
        self.assertEqual([p.name for p in result.blocking], ["disk_low"])
        self.assertIn("cleaned 7", result.messages[0])
        frees = iter([2, 12])
        with mock.patch("modules.host_health.shutil.disk_usage",
                        side_effect=lambda _p: Usage(29 * GB, 0, next(frees) * GB)):
            self.assertEqual(self.run_check(cleanups=[lambda: 0]).problems, [])

    def test_the_owner_hears_about_a_problem_once_a_day(self):
        now = datetime(2026, 11, 22, 12, tzinfo=timezone.utc)

        def disk_messages(result):
            # #994: a >20 min gap between these checks adds its own once-a-day
            # health_tick_gap message; this test is about the disk alarm.
            return [m for m in result.messages if "disk" in m]

        with self.disk(4):
            self.assertEqual(len(disk_messages(self.run_check(cleanups=[], now=now))), 1)
            self.assertEqual(disk_messages(self.run_check(cleanups=[], now=now + timedelta(hours=1))), [])
            self.assertEqual(len(disk_messages(self.run_check(cleanups=[], now=now + timedelta(hours=25)))), 1)

    def test_many_tmp_entries_and_low_memory_are_warnings(self):
        for i in range(host_health.TMP_WARN_ENTRIES + 1):
            (self.tmp / f"f{i}").touch()
        (self.root / "meminfo").write_text("MemTotal: 8000000 kB\nMemAvailable: 400000 kB\n")
        with self.disk(15):
            result = self.run_check(cleanups=[])
        self.assertEqual(sorted(p.name for p in result.problems), ["memory_low", "tmp_leftovers"])
        self.assertEqual(result.blocking, [])

    def test_clean_own_tmp_removes_only_old_entries(self):
        old, fresh = self.tmp / "old-dir", self.tmp / "fresh-file"
        old.mkdir()
        (old / "x").touch()
        fresh.touch()
        past = time.time() - 3 * 86400
        os.utime(old, (past, past))
        self.assertEqual(host_health.clean_own_tmp(str(self.tmp)), 1)
        self.assertFalse(old.exists())
        self.assertTrue(fresh.exists())


class LlamaServerHealthTests(unittest.TestCase):
    """A crash-looping or long-inactive llama-server is a health problem (#987)."""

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
        # Isolate the checks from the test host's real systemd: an active
        # llama-server by default, like a healthy VM.
        llama = mock.patch.object(host_health, "_systemctl_show", return_value={
            "LoadState": "loaded", "ActiveState": "active", "NRestarts": "0",
            "StateChangeTimestamp": "Mon 2026-12-08 14:00:00 UTC",
        })
        llama.start()
        self.addCleanup(llama.stop)
        self.now = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)
        self.boot_id = self.root / "boot-id"
        self.boot_id.write_text("test-boot")
        boot = mock.patch.object(host_health, "BOOT_ID", self.boot_id)
        boot.start()
        self.addCleanup(boot.stop)

    def run_check(self, props, *, recent=0, **kwargs):
        kwargs.setdefault("now", self.now)
        with mock.patch("modules.host_health.shutil.disk_usage",
                        return_value=Usage(29 * GB, 14 * GB, 15 * GB)), \
                mock.patch.object(host_health, "_systemctl_show", return_value=props), \
                mock.patch.object(host_health, "_recent_llama_restarts", return_value=recent):
            return host_health.run(self.db, tmp=str(self.tmp), cleanups=[], **kwargs)

    def test_an_active_llama_server_is_no_problem(self):
        result = self.run_check({"LoadState": "loaded", "ActiveState": "active",
                                 "NRestarts": "0", "StateChangeTimestamp": "Mon 2026-12-08 14:00:00 UTC"})
        self.assertEqual(result.problems, [])
        self.assertEqual(result.messages, [])

    def test_an_active_llama_server_with_many_cumulative_restarts_is_no_crashloop(self):
        # NRestarts is cumulative since the unit was loaded and does NOT reset
        # when the service recovers. The recent restart count is what matters.
        result = self.run_check({"LoadState": "loaded", "ActiveState": "active",
                                 "NRestarts": "1239",
                                 "StateChangeTimestamp": "Mon 2026-12-08 14:00:00 UTC"})
        self.assertEqual(result.problems, [])

    def test_active_service_with_recent_restarts_blocks_work_and_messages_owner(self):
        result = self.run_check({"LoadState": "loaded", "ActiveState": "active",
                                 "NRestarts": "38"}, recent=5)
        self.assertEqual([p.name for p in result.blocking], ["llama_server_crashloop"])
        self.assertEqual(len(result.messages), 1)
        self.assertIn("active with at least 5 automatic restarts", result.messages[0])

    def test_recent_restart_query_uses_boot_unit_message_id_and_bounded_window(self):
        with mock.patch.object(host_health, "_journal_readable", return_value=True), \
                mock.patch.object(host_health.subprocess, "run") as process:
            process.return_value.stdout = "1765206000.123456 host systemd[1]: Scheduled restart job\n" * 5
            process.return_value.stdout += "                     message continuation\n"
            process.return_value.stderr = ""
            self.assertEqual(host_health._recent_llama_restarts("llama-server", self.now), 5)
        command = process.call_args.args[0]
        self.assertIn("--boot", command)
        self.assertIn("--unit=llama-server.service", command)
        self.assertIn(f"MESSAGE_ID={host_health.SYSTEMD_RESTART_SCHEDULED}", command)
        self.assertIn(f"--since=@{(self.now - timedelta(minutes=20)).timestamp():.0f}", command)
        self.assertIn(f"--until=@{self.now.timestamp():.0f}", command)

    def test_an_unreadable_journal_is_unknown_and_skips_the_query(self):
        # #991: a user outside systemd-journal/adm gets exit 0 with no lines
        # from journalctl; that must not read as "0 restarts".
        with mock.patch.object(host_health, "_journal_readable", return_value=False), \
                mock.patch.object(host_health.subprocess, "run") as process:
            self.assertIsNone(host_health._recent_llama_restarts("llama-server", self.now))
        process.assert_not_called()

    def test_an_empty_journal_result_is_unknown_not_zero(self):
        # With --quiet, an unreadable journal is indistinguishable from zero
        # entries; empty must be None so the NRestarts fallback can run.
        with mock.patch.object(host_health, "_journal_readable", return_value=True), \
                mock.patch.object(host_health.subprocess, "run") as process:
            for stdout, stderr in (
                ("", ""),
                ("-- No entries --\n", "No journal files were opened due to insufficient permissions."),
            ):
                with self.subTest(stdout=stdout, stderr=stderr):
                    process.return_value.stdout = stdout
                    process.return_value.stderr = stderr
                    self.assertIsNone(host_health._recent_llama_restarts("llama-server", self.now))

    def test_no_entries_is_confirmed_by_current_boot_system_journal_access(self):
        no_entries = subprocess.CompletedProcess([], 0, "-- No entries --\n", "")
        manager_entry = subprocess.CompletedProcess([], 0, '{"_PID":"1"}\n', "")
        with mock.patch.object(host_health, "_journal_readable", return_value=True), \
                mock.patch.object(host_health.subprocess, "run") as process:
            process.side_effect = [no_entries, manager_entry]
            self.assertEqual(host_health._recent_llama_restarts("llama-server", self.now), 0)
            self.assertIn("_PID=1", process.call_args.args[0])
            self.assertIn("--boot", process.call_args.args[0])
            process.side_effect = [no_entries, no_entries]
            self.assertIsNone(host_health._recent_llama_restarts("llama-server", self.now))
            process.side_effect = [no_entries, subprocess.TimeoutExpired("journalctl", 15)]
            self.assertIsNone(host_health._recent_llama_restarts("llama-server", self.now))

    def test_a_failed_journal_query_is_unknown(self):
        with mock.patch.object(host_health, "_journal_readable", return_value=True), \
                mock.patch.object(host_health.subprocess, "run",
                                  side_effect=subprocess.CalledProcessError(1, "journalctl")):
            self.assertIsNone(host_health._recent_llama_restarts("llama-server", self.now))
        with mock.patch.object(host_health, "_journal_readable", return_value=True), \
                mock.patch.object(host_health.subprocess, "run", side_effect=OSError("no journalctl")):
            self.assertIsNone(host_health._recent_llama_restarts("llama-server", self.now))

    def counter_check(self, count, minutes=0, *, state="active", recent=None):
        return self.run_check({
            "LoadState": "loaded", "ActiveState": state, "NRestarts": str(count),
            "StateChangeTimestamp": "Tue 2026-12-08 14:59:00 UTC",
        }, recent=recent, now=self.now + timedelta(minutes=minutes))

    def test_active_crash_loop_uses_recent_counter_growth_and_repeats_safely(self):
        self.assertEqual(self.counter_check(137, recent=0).problems, [])
        self.assertEqual(self.counter_check(139, 5).problems, [])
        self.assertEqual(self.counter_check(142, 15, recent=0).problems, [])
        self.assertEqual(self.counter_check(142, 16).blocking[0].name, "llama_server_crashloop")
        repeated = self.counter_check(142, 16)
        self.assertEqual(repeated.blocking[0].name, "llama_server_crashloop")
        self.assertEqual(repeated.messages, [])
        self.assertEqual(self.counter_check(143, 16).blocking[0].name, "llama_server_crashloop")
        self.assertEqual(self.counter_check(143, 36).problems, [])

    def test_old_restarts_preserve_inactivity_grace_with_or_without_journal(self):
        self.assertEqual(self.counter_check(137, state="inactive", recent=0).problems, [])
        self.assertEqual(self.counter_check(137, 1, state="inactive").problems, [])
        self.assertEqual(self.counter_check(137, 12, state="inactive").blocking[0].name,
                         "llama_server_down")

    def test_counter_reset_and_reboot_discard_observations(self):
        self.counter_check(2)
        self.counter_check(0, 5)
        self.assertEqual(self.counter_check(4, 10).problems, [])
        self.boot_id.write_text("another-boot")
        self.assertEqual(self.counter_check(137, 15).problems, [])

    def test_failed_sample_insert_rolls_back_pruning_and_retry_recovers(self):
        self.counter_check(2)
        self.counter_check(4, 5)
        with sqlite3.connect(self.db) as conn:
            conn.execute("""
                CREATE TRIGGER reject_sample BEFORE INSERT ON host_restart_samples
                BEGIN SELECT RAISE(ABORT, 'interrupted sample'); END
            """)
        self.assertEqual(self.counter_check(9, 21).problems, [])
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM host_restart_samples").fetchone(), (2,))
            conn.execute("DROP TRIGGER reject_sample")
        self.assertEqual(self.counter_check(9, 21).blocking[0].name, "llama_server_crashloop")

    def test_an_active_server_with_unknown_recent_count_and_old_restarts_is_no_problem(self):
        # NRestarts is cumulative and does not reset on recovery; with the
        # journal unknown an ACTIVE server must not be flagged from it.
        result = self.run_check({"LoadState": "loaded", "ActiveState": "active",
                                 "NRestarts": "1239",
                                 "StateChangeTimestamp": "Mon 2026-12-08 14:00:00 UTC"},
                                recent=None)
        self.assertEqual(result.problems, [])

    def test_a_crash_looping_llama_server_is_a_blocking_problem_with_a_message(self):
        result = self.run_check({"LoadState": "loaded", "ActiveState": "failed",
                                 "NRestarts": "137", "StateChangeTimestamp": "Mon 2026-12-08 14:59:00 UTC"},
                                recent=5)
        self.assertEqual([p.name for p in result.problems], ["llama_server_crashloop"])
        self.assertEqual([p.name for p in result.blocking], ["llama_server_crashloop"])
        self.assertEqual(len(result.messages), 1)
        self.assertIn("5 automatic restarts", result.messages[0])
        self.assertIn("crash-looping", result.messages[0])
        self.assertIn("no new work until fixed", result.messages[0])
        # the owner hears about it at most once a day (#994: the 1 h gap also
        # raises its own once-a-day health_tick_gap message, not asserted here)
        again = self.run_check({"LoadState": "loaded", "ActiveState": "failed",
                                "NRestarts": "140", "StateChangeTimestamp": "Mon 2026-12-08 14:59:30 UTC"},
                               recent=5, now=self.now + timedelta(hours=1))
        self.assertEqual([m for m in again.messages if "crash-looping" in m], [])

    def test_a_llama_server_inactive_for_more_than_ten_minutes_is_a_blocking_problem(self):
        result = self.run_check({"LoadState": "loaded", "ActiveState": "inactive",
                                 "NRestarts": "1",
                                 "StateChangeTimestamp": "Mon 2026-12-08 09:30:00 UTC"})
        self.assertEqual([p.name for p in result.blocking], ["llama_server_down"])
        self.assertIn("min", result.messages[0])
        self.assertIn("no new work until fixed", result.messages[0])

    def test_a_recently_inactive_llama_server_is_not_yet_a_problem(self):
        result = self.run_check({"LoadState": "loaded", "ActiveState": "activating",
                                 "NRestarts": "1",
                                 "StateChangeTimestamp": "Mon 2026-12-08 14:55:00 UTC"})
        self.assertEqual(result.problems, [])

    def test_a_host_without_a_llama_server_unit_is_not_a_problem(self):
        result = self.run_check({"LoadState": "not-found", "ActiveState": "inactive", "NRestarts": "0"})
        self.assertEqual(result.problems, [])

    def test_systemctl_being_unavailable_is_not_a_problem(self):
        with mock.patch("modules.host_health.shutil.disk_usage",
                        return_value=Usage(29 * GB, 14 * GB, 15 * GB)), \
                mock.patch.object(host_health, "_systemctl_show", side_effect=OSError("no systemd")):
            result = host_health.run(self.db, tmp=str(self.tmp), cleanups=[], now=self.now)
        self.assertEqual(result.problems, [])


class JournalReadableTests(unittest.TestCase):
    """_journal_readable decides whether an empty journalctl result is trusted (#991)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _journal_file(self, base, name="system.journal"):
        directory = self.root / base / "machine-id"
        directory.mkdir(parents=True, exist_ok=True)
        file = directory / name
        file.write_text("journal")
        return file

    def test_a_readable_journal_file_is_detected(self):
        self._journal_file("var-log-journal")
        self._journal_file("var-log-journal", name="system@abc.journal~")
        with mock.patch.object(host_health, "JOURNAL_DIRS", (str(self.root / "var-log-journal"),)):
            self.assertTrue(host_health._journal_readable())

    def test_the_volatile_journal_dir_alone_counts(self):
        self._journal_file("run-log-journal")
        with mock.patch.object(host_health, "JOURNAL_DIRS",
                               (str(self.root / "missing"), str(self.root / "run-log-journal"))):
            self.assertTrue(host_health._journal_readable())

    def test_missing_journal_directories_are_not_readable(self):
        with mock.patch.object(host_health, "JOURNAL_DIRS", (str(self.root / "a"), str(self.root / "b"))):
            self.assertFalse(host_health._journal_readable())

    def test_an_unreadable_journal_file_is_not_readable(self):
        self._journal_file("var-log-journal")
        with mock.patch.object(host_health, "JOURNAL_DIRS", (str(self.root / "var-log-journal"),)), \
                mock.patch("modules.host_health.os.access", return_value=False):
            self.assertFalse(host_health._journal_readable())

    def test_non_journal_files_are_ignored(self):
        self._journal_file("var-log-journal", name="README.txt")
        with mock.patch.object(host_health, "JOURNAL_DIRS", (str(self.root / "var-log-journal"),)):
            self.assertFalse(host_health._journal_readable())


class TickTests(unittest.TestCase):
    def test_a_blocking_problem_stops_the_tick_before_any_work(self):
        result = host_health.HealthResult([host_health.Problem("disk_low", "disk /: 1 GB", True)], ["Health: x"])
        with mock.patch.dict(os.environ, {"NEXUS_HEALTH_CHECK": "1"}), \
                mock.patch("modules.host_health.run", return_value=result), \
                mock.patch("modules.main_guard.guard_main", return_value=None), \
                mock.patch.object(nexus_tick, "_record_tick_start"), \
                mock.patch.object(nexus_tick, "_reconcile_stale_claims"), \
                mock.patch.object(nexus_tick, "_notify") as notify, \
                mock.patch.object(nexus_tick, "_build_service") as build:
            self.assertEqual(nexus_tick.main(["--db-path", ":memory:"]), 0)
        build.assert_not_called()
        self.assertIn("Health: x", notify.call_args[0][1])

    def test_the_check_is_off_in_test_runs(self):
        with mock.patch("modules.host_health.run") as run:
            self.assertIsNone(nexus_tick._health_check(":memory:"))
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
