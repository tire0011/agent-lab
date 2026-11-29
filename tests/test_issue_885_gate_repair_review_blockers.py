"""#885: the merge-blocking review findings of the previous attempt, fixed.

The last review blocked the merge of the #885 follow-up with five findings;
this file pins the fix for each, with the requested exercises:

1. A hung check is recoverable in the normal deployment
   (modules/experiment_adoption_parts/gate_repair.py): the timing-check
   attempt is bounded by ``GATE_REPAIR_CHECK_TIMEOUT_SECONDS`` so it releases
   the in-process busy guard and the caller's adoption lock, and a stale
   verdict-less claim is re-driven by ``recover_hung_gate_repair``, which takes
   NEITHER the adoption lock NOR the busy guard - exercised below with a check
   still in flight while the real ``MailboxLock`` on the service's lock path
   and the real busy guard are held.
2. An attempt whose verdict is rejected returns immediately
   (``_process_gate_repair_locked``): no discarded-result logging and no race
   to a duplicate GitHub comment - exercised by letting the hung attempt finish
   after a replacement verdict landed and asserting exactly one comment.
3. ``process_claim_owner`` is fork-safe (modules/gate_self_repair.py): the
   cached token is keyed by the pid, so a forked child mints its own token and
   cannot force-reclaim the live parent's fresh default-owned claim - exercised
   with a real ``os.fork`` and with the claim rules.
4. ``_force_reclaim_allowed`` decides staleness BEFORE probing liveness, and a
   malformed pid (outside the OS integer range, ``os.kill`` -> OverflowError)
   is indeterminate, never dead, and never raises out of the claim transaction
   (modules/gate_self_repair.py) - exercised with a huge-pid owner token on a
   fresh and on a stale claim.
5. The API lifespan starts ``GateRepairReconciler`` with its 60 s default
   interval (api.py; ticking behavior itself is covered in test_api.py and by
   the reconciler tests below - the deployed-process check on the VM remains a
   post-merge step, documented in api.py).

Also covered: interruption/crash/half-finished/double-run behavior of the new
paths - a recovery that crashes after claiming is retried and finishes exactly
once, a bounded-then-abandoned attempt records no verdict and a retry
completes exactly once, repeated ticks are idempotent, and a hung reconciler
tick does not stop the loop.

Temp databases and repositories only; no network, no git on the real repo, no
paid calls.
"""

from __future__ import annotations

import inspect
import os
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules import gate_self_repair as gate
from modules.experiment_adoption_parts import gate_repair as gate_repair_mod
from modules.experiment_adoption_parts.gate_repair import GateRepairReconciler
from modules.experiment_adoption_service import ExperimentAdoptionService
from modules.experiment_service import ExperimentService
from modules.github_work_tracking import GitHubWorkRef
from modules.mailbox import MailboxLock
from modules.run_store import init_db
from modules.verification_runner import DEFAULT_SAFETY_CAP_SECONDS
from tests.test_issue_731_gate_self_repair_3 import (
    NOW,
    REPAIR_ISSUE,
    FakeTracking,
    git,
    make_repo_with_origin,
    persist_state,
)
from tests.test_issue_882_gate_repair_periodic_reconcile import (
    dead_owner_token,
    other_host_owner_token,
)

ROOT = Path(__file__).resolve().parents[1]

# Outside the C pid_t range: os.kill(pid, 0) raises OverflowError for this.
HUGE_PID = 2 ** 63


def huge_pid_owner_token() -> str:
    """An owner token naming this host with a numeric pid the OS cannot probe."""
    parts = gate.new_claim_owner().split("|")
    return "|".join([parts[0], str(HUGE_PID), parts[2], parts[3], "h" * 32])


def stale_now() -> str:
    """A timestamp beyond CLAIM_STALE_AFTER_SECONDS after NOW."""
    return (
        datetime.fromisoformat(NOW)
        + timedelta(seconds=gate.CLAIM_STALE_AFTER_SECONDS + 60)
    ).isoformat()


def hours_ago(hours: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()


# --------------------------------------------------------------------------- DB level: fork-safe owner cache


class ProcessOwnerForkTests(unittest.TestCase):
    """process_claim_owner is keyed by the pid (#885 review finding 3)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        self.conn = init_db(self.db_path)
        self.addCleanup(self.conn.close)
        persist_state(self.conn)
        gate.record_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)

    def _claim(self, **kwargs):
        kwargs.setdefault("repair_issue", REPAIR_ISSUE)
        kwargs.setdefault("now", NOW)
        return gate.claim_pending_repair(self.conn, **kwargs)

    def _simulated_child_token(self) -> str:
        """The token a forked child would mint: invalidate the cached pid."""
        parent = gate.process_claim_owner()
        gate._PROCESS_CLAIM_OWNER_PID = -1  # the pid "changed" (fork)
        try:
            child = gate.process_claim_owner()
        finally:
            gate._PROCESS_CLAIM_OWNER = parent
            gate._PROCESS_CLAIM_OWNER_PID = os.getpid()
        return child

    def test_cached_owner_is_stable_within_the_process(self) -> None:
        self.assertEqual(gate.process_claim_owner(), gate.process_claim_owner())
        self.assertEqual(gate._PROCESS_CLAIM_OWNER_PID, os.getpid())

    def test_pid_change_invalidates_the_cached_owner(self) -> None:
        parent = gate.process_claim_owner()
        child = self._simulated_child_token()
        self.assertNotEqual(child, parent)
        self.assertEqual(gate.process_claim_owner(), parent)  # parent cache restored

    def test_forked_child_mints_a_fresh_owner_token(self) -> None:
        parent = gate.process_claim_owner()
        self.assertEqual(gate._PROCESS_CLAIM_OWNER_PID, os.getpid())
        read_fd, write_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            # Child: only pure token minting and a raw pipe write, then _exit.
            os.close(read_fd)
            try:
                os.write(write_fd, gate.process_claim_owner().encode())
            except BaseException:
                pass
            finally:
                os._exit(0)
        os.close(write_fd)
        chunks = []
        while True:
            chunk = os.read(read_fd, 4096)
            if not chunk:
                break
            chunks.append(chunk)
        os.close(read_fd)
        os.waitpid(pid, 0)
        child = b"".join(chunks).decode()
        self.assertTrue(child)
        self.assertNotEqual(child, parent)  # not the inherited parent token
        self.assertNotEqual(child.split("|")[1], str(os.getpid()))  # not the parent pid
        self.assertEqual(gate.process_claim_owner(), parent)  # parent cache untouched

    def test_forked_child_cannot_force_reclaim_the_parents_fresh_default_claim(self) -> None:
        claimed = self._claim()  # default owner = this (parent) process's token
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["claim_owner"], gate.process_claim_owner())
        child = self._simulated_child_token()
        # Fresh claim of the live parent: the child's force re-claim is refused.
        refused = self._claim(force=True, owner=child)
        self.assertIsNone(refused)
        pending = gate.read_pending_repair(self.conn)
        self.assertEqual(pending["claim_token"], claimed["claim_token"])
        self.assertEqual(pending["claim_owner"], claimed["claim_owner"])
        # Once stale the child may reclaim, and the parent's late verdict is refused.
        reclaimed = self._claim(force=True, owner=child, now=stale_now())
        self.assertIsNotNone(reclaimed)
        self.assertNotEqual(reclaimed["claim_token"], claimed["claim_token"])
        self.assertFalse(
            gate.record_repair_verdict(
                self.conn, claim_token=claimed["claim_token"], repair_issue=REPAIR_ISSUE,
                verdict="ok", now=stale_now(),
            )
        )


# --------------------------------------------------------------------------- DB level: malformed pids and stale-before-liveness


class MalformedPidAndStaleFirstTests(unittest.TestCase):
    """#885 review finding 4: stale before liveness; malformed pid = indeterminate."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        self.conn = init_db(self.db_path)
        self.addCleanup(self.conn.close)
        persist_state(self.conn)
        gate.record_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)

    def _claim(self, **kwargs):
        kwargs.setdefault("repair_issue", REPAIR_ISSUE)
        kwargs.setdefault("now", NOW)
        return gate.claim_pending_repair(self.conn, **kwargs)

    def test_pid_exists_reports_out_of_range_pid_as_indeterminate(self) -> None:
        self.assertIsNone(gate._pid_exists(HUGE_PID))
        self.assertIs(gate._pid_exists(0), False)
        self.assertIs(gate._pid_exists(os.getpid()), True)

    def test_huge_pid_owner_token_is_indeterminate_and_never_raises(self) -> None:
        self.assertIsNone(gate.claim_owner_alive(huge_pid_owner_token()))

    def test_fresh_claim_of_malformed_pid_owner_is_refused_without_rolling_back(self) -> None:
        claimed = self._claim(owner=huge_pid_owner_token())
        self.assertIsNotNone(claimed)
        # Used to raise OverflowError out of the claim transaction, rolling back
        # every retry; now it is refused and the record stays intact.
        refused = self._claim(force=True, owner=gate.new_claim_owner())
        self.assertIsNone(refused)
        pending = gate.read_pending_repair(self.conn)
        self.assertEqual(pending["claim_token"], claimed["claim_token"])
        self.assertEqual(pending["claim_owner"], huge_pid_owner_token())
        # The connection is still fully usable: the same owner re-drives its claim.
        again = self._claim(force=True, owner=claimed["claim_owner"])
        self.assertIsNotNone(again)

    def test_stale_claim_of_malformed_pid_owner_is_reclaimed(self) -> None:
        claimed = self._claim(owner=huge_pid_owner_token(), now=NOW)
        reclaimed = self._claim(force=True, owner=gate.new_claim_owner(), now=stale_now())
        self.assertIsNotNone(reclaimed)
        self.assertNotEqual(reclaimed["claim_token"], claimed["claim_token"])
        self.assertFalse(
            gate.record_repair_verdict(
                self.conn, claim_token=claimed["claim_token"], repair_issue=REPAIR_ISSUE,
                verdict="ok", now=stale_now(),
            )
        )
        self.assertTrue(
            gate.record_repair_verdict(
                self.conn, claim_token=reclaimed["claim_token"], repair_issue=REPAIR_ISSUE,
                verdict="ok", now=stale_now(),
            )
        )

    def test_stale_claim_is_allowed_without_probing_liveness_at_all(self) -> None:
        # Even a live owner's stale claim is reclaimed with the liveness probe
        # bypassed entirely (staleness is decided first).
        claimed = self._claim(owner=gate.new_claim_owner(), now=NOW)  # alive
        self.assertIsNotNone(claimed)
        with patch.object(
            gate, "claim_owner_alive", side_effect=AssertionError("liveness probed")
        ):
            reclaimed = self._claim(force=True, owner=gate.new_claim_owner(), now=stale_now())
        self.assertIsNotNone(reclaimed)
        self.assertNotEqual(reclaimed["claim_token"], claimed["claim_token"])

    def test_fresh_live_owner_still_probes_liveness_and_is_refused(self) -> None:
        claimed = self._claim(owner=gate.new_claim_owner(), now=NOW)
        self.assertIsNotNone(claimed)
        with patch.object(gate, "claim_owner_alive", return_value=True) as alive:
            refused = self._claim(force=True, owner=gate.new_claim_owner())
        self.assertIsNone(refused)
        alive.assert_called_once()
        self.assertEqual(
            gate.read_pending_repair(self.conn)["claim_token"], claimed["claim_token"]
        )


# --------------------------------------------------------------------------- mixin level: hung-check recovery with the real locks held


class HungCheckRecoveryTests(unittest.TestCase):
    """#885 review findings 1 and 2 at the service level."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.repo, self.origin = make_repo_with_origin(root)
        self.head_sha = git(self.repo, "rev-parse", "HEAD").strip()
        self.db_path = str(root / "agent.db")
        self.lock_path = str(root / "adoption.lock")
        self.experiment_service = ExperimentService(
            db_path=self.db_path, repo_root=str(self.repo),
            worktrees_root=str(root / "worktrees"), test_python_executable=sys.executable,
            experiment_log_dir=str(root / "logs"), max_repair_iterations=1,
            worker_factory=lambda _: MagicMock(), plan_worker_factory=lambda _: None,
        )
        self.addCleanup(self.experiment_service.close)
        self.github = FakeTracking()
        self.service = ExperimentAdoptionService(
            experiment_service=self.experiment_service,
            db_path=self.db_path,
            repo_root=str(self.repo),
            worktrees_root=str(root / "worktrees"),
            lock_path=self.lock_path,
            github_work_tracking=self.github,
        )
        self.addCleanup(self.service.close)
        self.experiment = self.experiment_service.create_experiment("Repair the timing blocker")
        self.elog = self.experiment_service.get_experiment_logger(self.experiment.id)
        self.work_ref = GitHubWorkRef(
            issue_number=REPAIR_ISSUE, issue_title="repair", branch_name="nexus/731-repair",
        )

    def _persist_state(self) -> dict:
        conn = init_db(self.db_path)
        try:
            return persist_state(conn, repair_issue=REPAIR_ISSUE)
        finally:
            conn.close()

    def _pending(self) -> dict | None:
        conn = init_db(self.db_path)
        try:
            return gate.read_pending_repair(conn)
        finally:
            conn.close()

    def _state(self) -> dict | None:
        conn = init_db(self.db_path)
        try:
            return gate.read_switch_off_state(conn)
        finally:
            conn.close()

    def _patched_check(self, result):
        def fake(repo, tests, drift_ms=50, *, tails=None, **kwargs):
            return result
        return patch("modules.timing_check.run_timing_check", side_effect=fake)

    def _patched_check_first_call_blocks(self, entered: threading.Event, release: threading.Event):
        """The first check call hangs (the hung attempt); later calls return "ok"."""
        calls = {"n": 0}
        lock = threading.Lock()

        def fake(repo, tests, drift_ms=50, *, tails=None, **kwargs):
            with lock:
                calls["n"] += 1
                n = calls["n"]
            if n == 1:
                entered.set()
                release.wait(timeout=60)
            return "ok"

        return patch("modules.timing_check.run_timing_check", side_effect=fake)

    def _record_merge_only(self) -> None:
        self.service._gate_self_repair_record_merge(
            self.work_ref, self.experiment.id, self.head_sha
        )

    def _claim_as(self, owner: str, claimed_at: str, *, force: bool = False) -> dict:
        conn = init_db(self.db_path)
        try:
            claimed = gate.claim_pending_repair(
                conn, repair_issue=REPAIR_ISSUE, owner=owner, now=claimed_at, force=force,
            )
            self.assertIsNotNone(claimed)
            return claimed
        finally:
            conn.close()

    def test_recovery_redrives_a_hung_check_while_the_real_locks_are_held(self) -> None:
        # The hung attempt: a reconcile that claimed (stamped stale via a patched
        # clock) and is now blocked inside the check, holding the REAL adoption
        # lock on lock_path and the REAL in-process busy guard.
        self._persist_state()
        self._record_merge_only()
        entered = threading.Event()
        release = threading.Event()
        stale_at = hours_ago(7)
        with self._patched_check_first_call_blocks(entered, release) as check:
            with patch.object(gate, "_utcnow_iso", return_value=stale_at):
                driver = threading.Thread(target=self.service._reconcile_gate_repair)
                driver.start()
                self.assertTrue(entered.wait(timeout=30))  # mid-check, claimed stale
            # The real guards are held by the in-flight attempt:
            probe = MailboxLock(Path(self.lock_path))
            got = probe.acquire()
            self.assertFalse(got, "adoption lock must be held by the in-flight attempt")
            if got:
                probe.release()
            busy = self.service._gate_repair_busy_lock()
            got_busy = busy.acquire(blocking=False)
            self.assertFalse(got_busy, "busy guard must be held by the in-flight attempt")
            if got_busy:
                busy.release()
            pending = self._pending()
            self.assertEqual(pending["status"], gate.PENDING_CLAIMED)
            self.assertTrue(gate.claim_is_stale(pending["claimed_at"]))
            # The recovery path takes neither lock and still re-drives the claim:
            self.assertTrue(self.service.recover_hung_gate_repair())
            self.assertEqual(check.call_count, 2)  # hung attempt + recovery run
            # The recovery's verdict landed exactly once and the reporting finished:
            self.assertIsNone(self._state())    # gate switched on
            self.assertIsNone(self._pending())  # reporting completed, record removed
            self.assertEqual(len(self.github.comments), 1)
            self.assertEqual(self.github.closed, [REPAIR_ISSUE])
            # Now the hung attempt finishes: its verdict is refused (the claim was
            # re-claimed) and it returns immediately - no duplicate comment.
            release.set()
            driver.join(timeout=30)
            self.assertFalse(driver.is_alive())
            self.assertEqual(len(self.github.comments), 1)
            self.assertIsNone(self._pending())
            self.assertIsNone(self._state())
        self.assertEqual(check.call_count, 2)

    def test_periodic_tick_spawns_the_recovery_for_a_stale_claim_idempotently(self) -> None:
        self._persist_state()
        self._record_merge_only()
        self._claim_as(gate.new_claim_owner(), hours_ago(7))  # live owner, stale claim
        with self._patched_check("ok") as check:
            self.assertTrue(self.service.reconcile_pending_gate_repair())  # spawns recovery
            self.assertTrue(self.service.reconcile_pending_gate_repair())  # second tick
            deadline = time.time() + 30
            while time.time() < deadline and self._pending() is not None:
                time.sleep(0.05)
        self.assertEqual(check.call_count, 1)  # exactly one check despite two ticks
        self.assertIsNone(self._pending())
        self.assertIsNone(self._state())
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        self.assertFalse(self.service.reconcile_pending_gate_repair())  # record gone

    def test_recover_hung_gate_repair_returns_false_without_a_stale_claim(self) -> None:
        self.assertFalse(self.service.recover_hung_gate_repair())  # nothing pending
        self._persist_state()
        self._record_merge_only()
        self._claim_as(gate.new_claim_owner(), datetime.now(timezone.utc).isoformat())
        with self._patched_check("ok") as check:
            # A fresh claim of a live owner is not a hung attempt: refused.
            self.assertFalse(self.service.recover_hung_gate_repair())
            check.assert_not_called()
        pending = self._pending()
        self.assertEqual(pending["status"], gate.PENDING_CLAIMED)
        self.assertNotIn("verdict", pending)

    def test_recovery_crash_after_claim_is_retried_and_finishes_exactly_once(self) -> None:
        self._persist_state()
        self._record_merge_only()
        self._claim_as(gate.new_claim_owner(), hours_ago(7))
        with self._patched_check("ok") as check:
            with patch.object(
                gate, "record_repair_verdict", side_effect=RuntimeError("crash mid-recovery")
            ):
                # Claims (stale -> allowed), runs the check, then crashes at the verdict.
                self.assertTrue(self.service.recover_hung_gate_repair())
            pending = self._pending()
            self.assertEqual(pending["status"], gate.PENDING_CLAIMED)
            self.assertNotIn("verdict", pending)
            # The claim now belongs to this service's recovery token: a retry
            # re-drives it in-process (same owner) and finishes exactly once.
            self.assertEqual(
                pending["claim_owner"], self.service._gate_repair_recovery_owner_token()
            )
            self.assertTrue(self.service.recover_hung_gate_repair())
            self.assertFalse(self.service.recover_hung_gate_repair())  # nothing left
        self.assertEqual(check.call_count, 2)  # one per attempt, never a rerun after a verdict
        self.assertIsNone(self._state())
        self.assertIsNone(self._pending())
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])

    def test_bounded_check_releases_the_guards_and_a_retry_completes_once(self) -> None:
        self._persist_state()
        self._record_merge_only()
        entered = threading.Event()
        release = threading.Event()
        with self._patched_check_first_call_blocks(entered, release) as check:
            with patch.object(gate_repair_mod, "GATE_REPAIR_CHECK_TIMEOUT_SECONDS", 0.2):
                driver = threading.Thread(
                    target=lambda: self.service._process_gate_repair(
                        self.experiment.id, self.elog
                    )
                )
                driver.start()
                self.assertTrue(entered.wait(timeout=30))
                driver.join(timeout=30)  # the bound released the attempt
                self.assertFalse(driver.is_alive())
                # Guards released, no verdict from the abandoned attempt:
                busy = self.service._gate_repair_busy_lock()
                got = busy.acquire(blocking=False)
                self.assertTrue(got)
                if got:
                    busy.release()
                pending = self._pending()
                self.assertEqual(pending["status"], gate.PENDING_CLAIMED)
                self.assertNotIn("verdict", pending)
                release.set()  # the abandoned worker finishes; its outcome is dropped
                # A force retry (same service owner) re-drives and completes once:
                self.service._reconcile_gate_repair()
        self.assertEqual(check.call_count, 2)
        self.assertIsNone(self._state())
        self.assertIsNone(self._pending())
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])

    def test_late_verdict_of_a_reclaimed_attempt_is_discarded_without_reporting(self) -> None:
        # A replacement claimant records the verdict; the expired attempt's
        # late verdict must be refused, and the mixin must return immediately
        # without logging/reporting - no duplicate GitHub comment, no rerun.
        self._persist_state()
        self._record_merge_only()
        hung = self._claim_as(gate.new_claim_owner(), hours_ago(7))  # live, stale: "hung"
        replacement = self._claim_as(
            gate.new_claim_owner(), datetime.now(timezone.utc).isoformat(), force=True
        )
        self.assertNotEqual(replacement["claim_token"], hung["claim_token"])
        conn = init_db(self.db_path)
        try:
            self.assertTrue(
                gate.record_repair_verdict(
                    conn, claim_token=replacement["claim_token"],
                    repair_issue=REPAIR_ISSUE, verdict="ok",
                )
            )
            # the expired attempt's late verdict is refused:
            self.assertFalse(
                gate.record_repair_verdict(
                    conn, claim_token=hung["claim_token"],
                    repair_issue=REPAIR_ISSUE, verdict="ok",
                )
            )
        finally:
            conn.close()
        with self._patched_check("ok") as check:
            self.service._reconcile_gate_repair()  # finishes only the reporting
        check.assert_not_called()  # the check is never rerun once a verdict exists
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        self.assertIsNone(self._pending())


# --------------------------------------------------------------------------- reconciler loop


class ReconcilerLoopTests(unittest.TestCase):
    """#885 review finding 1 (reconciler thread) and finding 5 (60 s ticks)."""

    def test_default_tick_interval_is_60_seconds(self) -> None:
        self.assertEqual(gate_repair_mod.GATE_REPAIR_RECONCILE_INTERVAL_SECONDS, 60.0)
        sig = inspect.signature(GateRepairReconciler.__init__)
        self.assertEqual(sig.parameters["interval"].default, 60.0)

    def test_check_timeout_sits_between_the_watchdog_cap_and_the_staleness_limit(self) -> None:
        self.assertGreater(
            gate_repair_mod.GATE_REPAIR_CHECK_TIMEOUT_SECONDS, DEFAULT_SAFETY_CAP_SECONDS
        )
        self.assertLess(
            gate_repair_mod.GATE_REPAIR_CHECK_TIMEOUT_SECONDS, gate.CLAIM_STALE_AFTER_SECONDS
        )

    def test_reconciler_ticks_repeatedly_until_stopped(self) -> None:
        service = MagicMock()
        calls: list[int] = []

        def tick() -> bool:
            calls.append(1)
            return False

        service.reconcile_pending_gate_repair.side_effect = tick
        worker = GateRepairReconciler(service, interval=0.05)
        worker.start()
        try:
            deadline = time.time() + 10
            while time.time() < deadline and len(calls) < 3:
                time.sleep(0.02)
        finally:
            worker.stop()
            worker.join(timeout=10)
        self.assertFalse(worker.is_alive())
        self.assertGreaterEqual(len(calls), 3)  # repeated ticks, not just one

    def test_a_hung_tick_does_not_stop_the_reconciler_loop(self) -> None:
        service = MagicMock()
        entered = threading.Event()
        release = threading.Event()
        calls: list[int] = []
        lock = threading.Lock()

        def tick() -> bool:
            with lock:
                calls.append(1)
                n = len(calls)
            if n == 1:
                entered.set()
                release.wait(timeout=60)  # the first tick hangs "forever"
            return False

        service.reconcile_pending_gate_repair.side_effect = tick
        worker = GateRepairReconciler(service, interval=0.05)
        worker.start()
        try:
            self.assertTrue(entered.wait(timeout=10))
            deadline = time.time() + 10
            while time.time() < deadline and len(calls) < 2:
                time.sleep(0.02)
            # The second tick ran while the first was still hung.
            self.assertGreaterEqual(len(calls), 2)
        finally:
            release.set()
            worker.stop()
            worker.join(timeout=10)
        self.assertFalse(worker.is_alive())


if __name__ == "__main__":
    unittest.main()
