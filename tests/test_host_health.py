"""Host health checks at the tick start (2026-11-22: disk 93 % full, unnoticed)."""

from __future__ import annotations

import os
import sqlite3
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
        with self.disk(4):
            self.assertEqual(len(self.run_check(cleanups=[], now=now).messages), 1)
            self.assertEqual(self.run_check(cleanups=[], now=now + timedelta(hours=1)).messages, [])
            self.assertEqual(len(self.run_check(cleanups=[], now=now + timedelta(hours=25)).messages), 1)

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
        with mock.patch.object(host_health.subprocess, "run") as process:
            process.return_value.stdout = "Scheduled restart job\n" * 5
            self.assertEqual(host_health._recent_llama_restarts("llama-server", self.now), 5)
        command = process.call_args.args[0]
        self.assertIn("--boot", command)
        self.assertIn("--unit=llama-server.service", command)
        self.assertIn(f"MESSAGE_ID={host_health.SYSTEMD_RESTART_SCHEDULED}", command)
        self.assertIn(f"--since=@{(self.now - timedelta(minutes=20)).timestamp():.0f}", command)
        self.assertIn(f"--until=@{self.now.timestamp():.0f}", command)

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
        # the owner hears about it at most once a day
        again = self.run_check({"LoadState": "loaded", "ActiveState": "failed",
                                "NRestarts": "140", "StateChangeTimestamp": "Mon 2026-12-08 14:59:30 UTC"},
                               recent=5, now=self.now + timedelta(hours=1))
        self.assertEqual(again.messages, [])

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
