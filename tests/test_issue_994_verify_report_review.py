"""#994 review of scripts/verify_issue_994_followup.py: the post-merge report
must never claim a live verification it did not establish.

1. Skipped (--skip-workers), substituted (--bin), partial or crashed worker
   smoke checks are never 'passed'.
2. The journal check passes only on a positive restart-entry match as the
   Nexus user; readable-but-empty is 'incomplete', a missed entry 'failed'.
3. The tune-state check passes only for a non-empty snapshot really inside
   the expected directory; empty, alternate, symlinked or in-flight state
   does not pass.
Plus: interrupted, crashed and repeated runs.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from modules import host_health, worker_smoke

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_issue_994_followup.py"
_spec = importlib.util.spec_from_file_location("verify_issue_994_followup", SCRIPT)
verify = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify)

NOW = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)


def smoke(provider, ok=True):
    return SimpleNamespace(provider=provider, binary=f"/usr/bin/{provider}", ok=ok,
                           started=True, no_new_privs="1" if ok else "0",
                           argv_prefix=["/usr/bin/setpriv", "--no-new-privs", "--"],
                           exit_code=0 if ok else 1, success=ok, error=None)


def all_ok_runner(*_a, **_k):
    return [smoke(p) for p in worker_smoke.SMOKE_PROVIDERS]


class Tmp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class WorkerSmokeSectionTests(Tmp):
    def report(self, runner, bins=None):
        return verify.worker_smoke_report(str(self.root), bins or {}, 5,
                                          workdir=str(self.root / "wd"), runner=runner)

    def test_all_three_real_clis_pass(self):
        r = self.report(all_ok_runner)
        self.assertEqual(r["outcome"], verify.PASSED)

    def test_skip_is_incomplete_not_passed(self):
        r = verify.skipped_worker_smoke()
        self.assertEqual(r["outcome"], verify.INCOMPLETE)
        self.assertEqual(r["status"], "skipped")

    def test_one_failing_cli_fails(self):
        r = self.report(lambda *a, **k: [smoke("claude"), smoke("codex", ok=False), smoke("vibe")])
        self.assertEqual(r["outcome"], verify.FAILED)
        self.assertEqual(r["failing"], ["codex"])

    def test_partial_run_missing_a_provider_is_incomplete(self):
        r = self.report(lambda *a, **k: [smoke("claude"), smoke("codex")])
        self.assertEqual(r["outcome"], verify.INCOMPLETE)
        self.assertEqual(r["missing"], ["vibe"])

    def test_empty_run_is_incomplete(self):
        r = self.report(lambda *a, **k: [])
        self.assertEqual(r["outcome"], verify.INCOMPLETE)

    def test_stub_override_is_incomplete(self):
        r = self.report(all_ok_runner, bins={"codex": "/tmp/stub"})
        self.assertEqual(r["outcome"], verify.INCOMPLETE)
        self.assertEqual(r["status"], "stub_override")

    def test_crashing_runner_is_a_failed_section(self):
        workspaces = []

        def boom(workdir, *_a, **_k):
            scratch = Path(workdir)
            workspaces.append(scratch)
            (scratch / "partial").touch()
            raise RuntimeError("setpriv vanished")
        r = self.report(boom)
        self.assertEqual(r["outcome"], verify.FAILED)
        self.assertIn("setpriv vanished", r["error"])
        self.assertEqual(len(workspaces), 1)
        self.assertFalse(workspaces[0].exists())

    def test_default_workdir_is_fresh_per_run(self):
        seen = []

        def runner(workdir, *_a, **_k):
            seen.append(workdir)
            return all_ok_runner()
        for _ in range(2):
            verify.worker_smoke_report(str(self.root), {}, 5, runner=runner)
        self.assertEqual(len(set(seen)), 2)
        self.assertTrue(all(not Path(d).exists() for d in seen))

    def test_interrupted_worker_cleans_scratch_and_retry_starts_fresh(self):
        workspaces = []

        def runner(workdir, *_a, **_k):
            scratch = Path(workdir)
            workspaces.append(scratch)
            self.assertEqual(list(scratch.iterdir()), [])
            (scratch / "partial").touch()
            if len(workspaces) == 1:
                raise KeyboardInterrupt
            return all_ok_runner()

        with self.assertRaises(KeyboardInterrupt):
            self.report(runner)
        self.assertEqual(self.report(runner)["outcome"], verify.PASSED)
        self.assertNotEqual(*workspaces)
        self.assertTrue(all(not path.exists() for path in workspaces))


class JournalSectionTests(unittest.TestCase):
    def setUp(self):
        for name, value in (("_systemctl_show", {"NRestarts": "3"}),
                            ("_journal_readable", True)):
            p = mock.patch.object(host_health, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def run_report(self, live, latest=("none", None), replay=None, user="agent"):
        calls = []

        def detector(service, at):
            calls.append(at)
            return live if len(calls) == 1 else replay
        with mock.patch.object(host_health, "_recent_llama_restarts", side_effect=detector), \
                mock.patch.object(verify, "latest_llama_restart", return_value=latest):
            return verify.journal_report(NOW, user=user, expected_user="agent"), calls

    def test_restarts_in_the_window_confirm(self):
        r, _ = self.run_report(2)
        self.assertEqual((r["outcome"], r["status"]), (verify.PASSED, "confirmed"))

    def test_zero_with_no_entry_in_boot_is_incomplete_not_confirmed(self):
        r, _ = self.run_report(0)
        self.assertEqual((r["outcome"], r["status"]), (verify.INCOMPLETE, "no_matching_entries"))

    def test_zero_now_but_replay_at_latest_entry_confirms(self):
        stamp = (NOW - timedelta(hours=3)).timestamp()
        r, calls = self.run_report(0, latest=("found", stamp), replay=1)
        self.assertEqual(r["outcome"], verify.PASSED)
        self.assertEqual(calls[1], datetime.fromtimestamp(stamp + 1, tz=timezone.utc))

    def test_entry_the_detector_misses_fails(self):
        stamp = (NOW - timedelta(hours=3)).timestamp()
        for replay in (0, None):
            with self.subTest(replay=replay):
                r, _ = self.run_report(0, latest=("found", stamp), replay=replay)
                self.assertEqual((r["outcome"], r["status"]),
                                 (verify.FAILED, "detector_missed_entry"))

    def test_replay_does_not_mask_a_missed_recent_entry_or_failed_query(self):
        for live, age in ((0, 60), (None, 3600)):
            with self.subTest(live=live, age=age):
                stamp = (NOW - timedelta(seconds=age)).timestamp()
                r, calls = self.run_report(live, latest=("found", stamp), replay=1)
                self.assertEqual((r["outcome"], r["status"]),
                                 (verify.FAILED, "detector_missed_entry"))
                self.assertEqual(calls, [NOW])

    def test_query_failure_fails(self):
        r, _ = self.run_report(0, latest=("error", None))
        self.assertEqual(r["outcome"], verify.FAILED)

    def test_unreadable_journal_fails(self):
        with mock.patch.object(host_health, "_journal_readable", return_value=False):
            r, _ = self.run_report(None)
        self.assertEqual((r["outcome"], r["status"]), (verify.FAILED, "journal_unreadable"))

    def test_wrong_user_is_incomplete_even_with_matches(self):
        r, calls = self.run_report(5, user="root")
        self.assertEqual((r["outcome"], r["status"]), (verify.INCOMPLETE, "wrong_user"))
        self.assertEqual(calls, [])


class LatestRestartLookupTests(unittest.TestCase):
    def run_lookup(self, stdout="", stderr="", exc=None):
        if exc is not None:
            side = {"side_effect": exc}
        else:
            side = {"return_value": mock.Mock(stdout=stdout, stderr=stderr)}
        with mock.patch.object(verify.subprocess, "run", **side) as run:
            return verify.latest_llama_restart("llama-server", NOW), run

    def test_found(self):
        (status, ts), run = self.run_lookup("1765290000.123456 vm systemd[1]: Scheduled restart job\n")
        self.assertEqual((status, ts), ("found", 1765290000.123456))
        argv = run.call_args.args[0]
        self.assertIn(f"MESSAGE_ID={host_health.SYSTEMD_RESTART_SCHEDULED}", argv)
        self.assertIn("--boot", argv)

    def test_no_entries(self):
        self.assertEqual(self.run_lookup("-- No entries --\n")[0], ("none", None))

    def test_errors(self):
        for kwargs in ({"stdout": "x", "stderr": "permission denied"},
                       {"stdout": "garbage\n"},
                       {"exc": subprocess.TimeoutExpired("journalctl", 15)},
                       {"exc": OSError("no journalctl")}):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                self.assertEqual(self.run_lookup(**kwargs)[0], ("error", None))


class TuneStateSectionTests(Tmp):
    def setUp(self):
        super().setUp()
        self.state = self.root / "var" / "lib" / "nexus" / "llama"
        self.repo = self.root / "agent"
        self.repo.mkdir()

    def report(self, env=None, expected=None):
        return verify.tune_state_report(expected_dir=str(expected or self.state),
                                        env=env or {}, repo_root=self.repo)

    def make_state(self, *names, content="MODEL=x\n"):
        self.state.mkdir(parents=True, exist_ok=True)
        for name in names:
            (self.state / name).write_text(content)

    def test_snapshot_present_passes(self):
        self.make_state("llama-tune.snapshot", "llama-tune.snapshot.nice.absent")
        r = self.report()
        self.assertEqual((r["outcome"], r["status"]), (verify.PASSED, "present"))
        self.assertEqual(r["dropin_companion"], "llama-tune.snapshot.nice.absent")

    def test_empty_directory_is_not_passed(self):
        self.make_state()
        r = self.report()
        self.assertEqual((r["outcome"], r["status"]), (verify.INCOMPLETE, "no_tune_state"))

    def test_only_capabilities_cache_is_not_passed(self):
        self.make_state("llama-server.capabilities")
        self.assertEqual(self.report()["outcome"], verify.INCOMPLETE)

    def test_missing_directory_is_not_passed(self):
        self.assertEqual(self.report()["status"], "missing")
        self.assertNotEqual(self.report()["outcome"], verify.PASSED)

    def test_empty_snapshot_fails(self):
        self.make_state("llama-tune.snapshot", content="")
        self.assertEqual(self.report()["status"], "snapshot_empty")
        self.assertEqual(self.report()["outcome"], verify.FAILED)

    def test_alternate_state_dir_fails_even_if_populated(self):
        other = self.root / "elsewhere"
        other.mkdir()
        (other / "llama-tune.snapshot").write_text("MODEL=x\n")
        self.make_state("llama-tune.snapshot")
        r = self.report(env={"NEXUS_LLAMA_STATE_DIR": str(other)})
        self.assertEqual((r["outcome"], r["status"]), (verify.FAILED, "alternate_dir"))

    def test_env_naming_the_expected_dir_is_fine(self):
        self.make_state("llama-tune.snapshot")
        r = self.report(env={"NEXUS_LLAMA_STATE_DIR": str(self.state) + "/"})
        self.assertEqual(r["outcome"], verify.PASSED)

    def test_env_dotdot_after_symlink_is_rejected(self):
        self.make_state("llama-tune.snapshot")
        elsewhere = self.root / "elsewhere" / "child"
        elsewhere.mkdir(parents=True)
        (self.state.parent / "jump").symlink_to(elsewhere)
        configured = self.state.parent / "jump" / ".." / "llama"
        self.assertEqual(self.report(env={verify.LLAMA_STATE_ENV: str(configured)})["status"],
                         "alternate_dir")

    def test_tune_starting_during_inspection_requires_retry(self):
        self.make_state("llama-tune.snapshot")
        listdir = os.listdir

        def list_then_start(path):
            entries = listdir(path)
            (self.state / "llama-tune.pending").touch()
            return entries

        with mock.patch.object(verify.os, "listdir", side_effect=list_then_start):
            self.assertEqual(self.report()["status"], "state_changed")
        self.assertEqual(self.report()["status"], "tune_in_flight")
        (self.state / "llama-tune.pending").unlink()
        self.assertEqual(self.report()["outcome"], verify.PASSED)

    def test_symlinked_directory_fails(self):
        real = self.root / "real-llama"
        real.mkdir()
        (real / "llama-tune.snapshot").write_text("MODEL=x\n")
        self.state.parent.mkdir(parents=True)
        self.state.symlink_to(real)
        self.assertEqual(self.report()["status"], "relocated")

    def test_symlinked_snapshot_fails(self):
        self.make_state()
        target = self.root / "snap"
        target.write_text("MODEL=x\n")
        (self.state / "llama-tune.snapshot").symlink_to(target)
        self.assertEqual(self.report()["status"], "snapshot_not_regular_file")

    def test_snapshot_left_in_checkout_fails(self):
        self.make_state("llama-tune.snapshot")
        (self.repo / "state").mkdir()
        (self.repo / "state" / "llama-tune.snapshot").write_text("MODEL=x\n")
        self.assertEqual(self.report()["status"], "state_in_checkout")

    def test_interrupted_or_running_tune_is_incomplete(self):
        for marker in ("llama-tune.pending", "llama-tune.finalizing",
                       "llama-tune.reload", "llama-tune.pending.nice.absent"):
            with self.subTest(marker=marker):
                self.make_state("llama-tune.snapshot", marker)
                r = self.report()
                self.assertEqual((r["outcome"], r["status"]), (verify.INCOMPLETE, "tune_in_flight"))
                (self.state / marker).unlink()


class CadenceSectionTests(Tmp):
    def db(self, stamps):
        path = self.root / "snap.db"
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE host_health_ticks (observed REAL PRIMARY KEY)")
            conn.executemany("INSERT INTO host_health_ticks VALUES (?)", [(s,) for s in stamps])
        return str(path)

    def test_outcomes(self):
        base = NOW.timestamp()
        self.assertEqual(verify.cadence_report(None)["outcome"], verify.INCOMPLETE)
        self.assertEqual(verify.cadence_report(self.db([base]))["status"], "not_enough_ticks")
        os.unlink(self.root / "snap.db")
        self.assertEqual(verify.cadence_report(self.db([base, base + 900]))["outcome"], verify.PASSED)
        os.unlink(self.root / "snap.db")
        r = verify.cadence_report(self.db([base, base + 900, base + 3600]))
        self.assertEqual((r["outcome"], r["gaps_over_window"]), (verify.FAILED, 1))

    def test_snapshot_path_with_uri_characters_is_opened_literally(self):
        original = Path(self.db([0, 900, 2700]))
        snapshot = self.root / "snap.db?copy#1"
        original.rename(snapshot)
        self.db([0, 900])
        self.assertEqual(verify.cadence_report(str(snapshot))["gaps_over_window"], 1)
        self.assertEqual(host_health.tick_cadence(str(snapshot), limit=1), [1800])


class MainTests(Tmp):
    """Whole-run behaviour: skip, crash, interruption, repeated runs."""

    def setUp(self):
        super().setUp()
        passed = {"outcome": verify.PASSED, "status": "ok"}
        self.patches = {
            "worker_smoke_report": mock.patch.object(verify, "worker_smoke_report", return_value=dict(passed)),
            "journal_report": mock.patch.object(verify, "journal_report", return_value=dict(passed)),
            "tune_state_report": mock.patch.object(verify, "tune_state_report", return_value=dict(passed)),
            "cadence_report": mock.patch.object(verify, "cadence_report", return_value=dict(passed)),
        }
        self.mocks = {k: p.start() for k, p in self.patches.items()}
        for p in self.patches.values():
            self.addCleanup(p.stop)
        self.out = self.root / "report.json"

    def main(self, *extra):
        with mock.patch("builtins.print"):
            code = verify.main(["--out", str(self.out), *extra])
        return code, json.loads(self.out.read_text())

    def test_everything_passed(self):
        code, report = self.main()
        self.assertEqual((code, report["outcome"], report["ok"]), (0, "passed", True))

    def test_skip_workers_never_reports_success(self):
        code, report = self.main("--skip-workers")
        self.assertEqual(code, 2)
        self.assertFalse(report["ok"])
        self.assertEqual(report["outcome"], "incomplete")
        self.assertEqual(report["incomplete"], ["worker_smoke"])
        self.mocks["worker_smoke_report"].assert_not_called()

    def test_failed_beats_incomplete(self):
        self.mocks["journal_report"].return_value = {"outcome": "failed"}
        code, report = self.main("--skip-workers")
        self.assertEqual((code, report["outcome"]), (1, "failed"))

    def test_a_crashing_section_fails_but_the_rest_still_runs(self):
        self.mocks["journal_report"].side_effect = RuntimeError("journalctl segfault")
        code, report = self.main()
        self.assertEqual(code, 1)
        self.assertEqual(report["llama_journal"]["status"], "error")
        self.mocks["tune_state_report"].assert_called_once()
        self.mocks["cadence_report"].assert_called_once()

    def test_interrupt_records_a_partial_report_and_never_passes(self):
        self.mocks["tune_state_report"].side_effect = KeyboardInterrupt
        code, report = self.main()
        self.assertEqual(code, 130)
        self.assertEqual(report["outcome"], "incomplete")
        self.assertEqual(report["llama_tune_state"]["status"], "interrupted")
        self.assertEqual(report["tick_cadence"]["status"], "not_run")
        self.mocks["cadence_report"].assert_not_called()

    def test_running_twice_replaces_the_report_whole(self):
        self.main()
        self.mocks["cadence_report"].return_value = {"outcome": "failed", "status": "gap_over_window"}
        code, report = self.main()
        self.assertEqual((code, report["outcome"]), (1, "failed"))
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["report.json"])

    def test_missing_section_counts_as_incomplete(self):
        self.assertEqual(verify.overall_outcome({"worker_smoke": {"outcome": "passed"}}),
                         verify.INCOMPLETE)


class WriteReportTests(Tmp):
    def test_crash_mid_write_keeps_the_previous_report_and_no_temp_file(self):
        out = self.root / "report.json"
        verify.write_report(str(out), '{"run": 1}')
        with mock.patch.object(verify.os, "replace", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                verify.write_report(str(out), '{"run": 2}')
        self.assertEqual(json.loads(out.read_text()), {"run": 1})
        self.assertEqual([p.name for p in self.root.iterdir()], ["report.json"])


if __name__ == "__main__":
    unittest.main()
