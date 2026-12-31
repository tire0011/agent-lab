"""#1168: the speed-probe scheduler runs the #1160 probe on idle ticks.

The scheduler tests use a tmp model dir with dummy .gguf files and a fake
``run_probe`` - no server is ever started. The initiative tests drive real
ticks with ``modules.speed_probe_scheduler.maybe_start_probe`` patched, so
they prove the wiring (called when no draft started, not called when one did)
without touching the real probe. The suite-wide kill-switch
(``NEXUS_SPEED_PROBE_AUTO=0`` in tests/conftest.py) is opted out of per test.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from modules import local_draft, speed_probe_scheduler
from modules.nexus_initiative import NexusInitiativeService
from modules.run_store import init_db
from tests.test_nexus_initiative import TEST_REPOSITORY, InitiativeFixture, approve_issue


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _git(repo: str, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


class SchedulerTests(unittest.TestCase):
    """Gating, locking and failure recording of maybe_start_probe."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="nexus-speed-probe-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model_dir = self.root / "models"
        self.model_dir.mkdir()
        self.db_path = str(self.root / "agent.db")
        init_db(self.db_path)
        # The suite-wide kill-switch (conftest) must not disable these tests.
        env = patch.dict(os.environ, {"NEXUS_SPEED_PROBE_AUTO": "1"})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(speed_probe_scheduler.wait_idle, 30)
        self.calls: list[list[str]] = []

    def _gguf(self, name: str, content: bytes = b"fake") -> Path:
        path = self.model_dir / name
        path.write_bytes(content)
        return path

    def _fake_probe(self, models, *, db_path, **kwargs):
        self.calls.append([p.name for p in models])
        return [{"model": p.name, "status": "speed_only"} for p in models]

    def _last(self) -> dict | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT value FROM service_settings WHERE key = 'speed_probe_last'"
            ).fetchone()
        return json.loads(row[0]) if row else None

    def _start(self, **kwargs) -> bool:
        kwargs.setdefault("model_dir", self.model_dir)
        kwargs.setdefault("run_probe", self._fake_probe)
        return speed_probe_scheduler.maybe_start_probe(self.db_path, **kwargs)

    def test_first_call_starts_probe_once_and_stores_fingerprint(self):
        self._gguf("b.gguf")
        self._gguf("a.gguf")

        self.assertTrue(self._start())
        speed_probe_scheduler.wait_idle(30)

        self.assertEqual(self.calls, [["a.gguf", "b.gguf"]])
        last = self._last()
        self.assertIsNotNone(last)
        self.assertEqual(last["fingerprint"],
                         speed_probe_scheduler.fingerprint_models(self.model_dir))
        self.assertEqual([r["model"] for r in last["rows"]], ["a.gguf", "b.gguf"])
        self.assertEqual({r["status"] for r in last["rows"]}, {"speed_only"})
        self.assertIsNotNone(last["finished_at"])

    def test_second_call_within_24h_with_same_files_does_not_start(self):
        self._gguf("a.gguf")
        self.assertTrue(self._start())
        speed_probe_scheduler.wait_idle(30)

        later = _utcnow() + timedelta(hours=1)
        self.assertFalse(self._start(now=later))
        self.assertEqual(len(self.calls), 1)

    def test_new_gguf_file_changes_fingerprint_and_starts_probe_again(self):
        self._gguf("a.gguf")
        self.assertTrue(self._start())
        speed_probe_scheduler.wait_idle(30)

        self._gguf("c.gguf")
        self.assertTrue(self._start(now=_utcnow() + timedelta(hours=1)))
        speed_probe_scheduler.wait_idle(30)

        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[1], ["a.gguf", "c.gguf"])
        last = self._last()
        self.assertEqual([r["model"] for r in last["rows"]], ["a.gguf", "c.gguf"])

    def test_same_files_after_24h_start_probe_again(self):
        self._gguf("a.gguf")
        self.assertTrue(self._start())
        speed_probe_scheduler.wait_idle(30)

        self.assertTrue(self._start(now=_utcnow() + timedelta(hours=25)))
        speed_probe_scheduler.wait_idle(30)
        self.assertEqual(len(self.calls), 2)

    def test_held_lock_means_no_start(self):
        self._gguf("a.gguf")
        lock = threading.Lock()
        lock.acquire()
        try:
            self.assertFalse(self._start(lock=lock))
        finally:
            lock.release()
        self.assertEqual(self.calls, [])
        self.assertIsNone(self._last())

    def test_held_default_draft_lock_means_no_start(self):
        self._gguf("a.gguf")
        self.assertTrue(local_draft._draft_lock.acquire(blocking=False))
        try:
            self.assertFalse(self._start())
        finally:
            local_draft._draft_lock.release()
        self.assertEqual(self.calls, [])

    def test_probe_holds_the_draft_lock_for_its_whole_run(self):
        """A draft can start neither during nor... the probe holds the lock."""
        self._gguf("a.gguf")
        entered = threading.Event()
        release = threading.Event()

        def blocking_probe(models, *, db_path, **kwargs):
            entered.set()
            release.wait(30)
            return []

        self.assertTrue(self._start(run_probe=blocking_probe))
        self.assertTrue(entered.wait(30), "probe thread never ran")
        # While the probe measures, a local draft cannot acquire the lock.
        self.assertFalse(local_draft._draft_lock.acquire(blocking=False))
        release.set()
        speed_probe_scheduler.wait_idle(30)
        # Afterwards the lock is free again.
        self.assertTrue(local_draft._draft_lock.acquire(blocking=False))
        local_draft._draft_lock.release()

    def test_the_tick_waits_for_a_running_probe(self):
        """#1399: the tick is a oneshot process; exiting early would kill the probe thread."""
        import nexus_tick
        self._gguf("a.gguf")
        release = threading.Event()

        def blocking_probe(models, *, db_path, **kwargs):
            release.wait(30)
            return []

        self.assertTrue(self._start(run_probe=blocking_probe))
        waiter = threading.Thread(target=nexus_tick._wait_for_experiments, daemon=True)
        waiter.start()
        try:
            waiter.join(1)
            self.assertTrue(waiter.is_alive())
        finally:
            release.set()
        waiter.join(30)
        self.assertFalse(waiter.is_alive())

    def test_run_probe_raising_is_recorded_and_nothing_propagates(self):
        self._gguf("a.gguf")
        calls = []

        def boom(models, *, db_path, **kwargs):
            calls.append(1)
            raise RuntimeError("probe exploded")

        self.assertTrue(self._start(run_probe=boom))
        speed_probe_scheduler.wait_idle(30)

        last = self._last()
        self.assertIsNotNone(last)
        self.assertIn("RuntimeError", str(last.get("error")))
        self.assertIn("probe exploded", str(last.get("error")))
        self.assertEqual(last.get("rows"), [])
        # The failure is stored with finished_at, so the 24 h gate holds and
        # the next tick does not immediately retry.
        self.assertFalse(self._start(now=_utcnow() + timedelta(hours=1), run_probe=boom))
        self.assertEqual(len(calls), 1)

    def test_env_switch_off_means_no_start(self):
        self._gguf("a.gguf")
        with patch.dict(os.environ, {"NEXUS_SPEED_PROBE_AUTO": "0"}):
            self.assertFalse(self._start())
        self.assertEqual(self.calls, [])
        self.assertIsNone(self._last())

    def test_no_models_means_no_start(self):
        self.assertFalse(self._start())
        self.assertEqual(self.calls, [])
        self.assertIsNone(self._last())

    def test_unexpired_replay_lease_means_no_start(self):
        self._gguf("a.gguf")
        now = _utcnow()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO local_replay_lease (singleton, token, owner_host, "
                "owner_pid, owner_started, acquired_at, lease_expires_at, worktree_path) "
                "VALUES (1, 'tok', 'host', 1, 'started', ?, ?, NULL)",
                (now.isoformat(), (now + timedelta(hours=1)).isoformat()),
            )
        self.assertFalse(self._start(now=now))
        self.assertEqual(self.calls, [])

        # An expired lease does not block the probe.
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE local_replay_lease SET lease_expires_at = ? WHERE singleton = 1",
                ((now - timedelta(hours=1)).isoformat(),),
            )
        self.assertTrue(self._start(now=now))
        speed_probe_scheduler.wait_idle(30)
        self.assertEqual(len(self.calls), 1)


class InitiativeWiringTests(unittest.TestCase):
    """The budget_exhausted tick calls the scheduler only when no draft started."""

    def setUp(self) -> None:
        self.fx = InitiativeFixture()
        tmp = tempfile.TemporaryDirectory(prefix="nexus-speed-probe-repo-")
        self.addCleanup(tmp.cleanup)
        self.repo = str(Path(tmp.name) / "repo")
        Path(self.repo).mkdir(parents=True)
        _git(self.repo, "init", "-b", "main")
        Path(self.repo, "f.txt").write_text("x\n", encoding="utf-8")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", "base")

    def _service(self, **kwargs) -> NexusInitiativeService:
        kwargs.setdefault("experiment_service", SimpleNamespace(repo_root=self.repo))
        kwargs.setdefault("adoption_service", self.fx.adoption)
        kwargs.setdefault("controller", self.fx.controller)
        kwargs.setdefault("idea_lister", lambda: [])
        kwargs.setdefault("daily_budget", 1)
        kwargs.setdefault("repository", TEST_REPOSITORY)
        svc = NexusInitiativeService(db_path=self.fx.db_path, **kwargs)
        self.addCleanup(svc.close)
        # One already-spent dispatch: the first tick is budget_exhausted at once.
        with svc._conn:
            svc._conn.execute(
                "INSERT INTO nexus_initiative_log (tick_id, created_at, decision) "
                "VALUES (?, ?, ?)",
                ("spent", _utcnow().isoformat(), "dispatched"),
            )
        return svc

    def test_budget_exhausted_tick_without_candidates_calls_scheduler(self):
        svc = self._service(issue_lister=None)
        with patch("modules.speed_probe_scheduler.maybe_start_probe",
                   return_value=False) as probe:
            decision = svc.tick()
        self.assertEqual(decision.decision, "budget_exhausted")
        probe.assert_called_once_with(svc.db_path)

    def test_budget_exhausted_tick_with_started_draft_does_not_call_scheduler(self):
        issue = {"number": 441, "author": {"login": "tire0011"}, "title": "work", "body": ""}
        approve_issue(self.fx.db_path, issue)
        svc = self._service(issue_lister=lambda: [dict(issue)])
        with patch("modules.local_draft.draft_next", return_value=True) as draft_next, \
                patch("modules.local_draft.has_draft", return_value=False), \
                patch("modules.speed_probe_scheduler.maybe_start_probe",
                      return_value=False) as probe:
            decision = svc.tick()
        self.assertEqual(decision.decision, "budget_exhausted")
        draft_next.assert_called_once()
        probe.assert_not_called()

    def test_scheduler_failure_never_fails_the_tick(self):
        svc = self._service(issue_lister=None)
        with patch("modules.speed_probe_scheduler.maybe_start_probe",
                   side_effect=RuntimeError("boom")):
            decision = svc.tick()
        self.assertEqual(decision.decision, "budget_exhausted")


if __name__ == "__main__":
    unittest.main()
