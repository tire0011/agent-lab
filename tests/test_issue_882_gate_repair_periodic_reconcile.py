"""#882: review follow-up for #731 - periodic reconcile and concurrent-claimer safety.

Two gaps found by the review of PR #881 (#731) are closed here:

1. A pending gate self-repair record whose in-process processing was skipped
   (e.g. a fetch/sync exception in the pipeline after the merge evidence was
   persisted but before the after-merge hook ran) or whose processing failed
   on infrastructure (left claimed, verdict-less) was only re-driven on the
   next restart via ``recover_after_restart``. A long-running process now
   re-drives it periodically: ``reconcile_pending_gate_repair`` is one tick
   and ``GateRepairReconciler`` runs it in a loop (wired into the API
   lifespan), serialized by the adoption lock.
2. The restart reconcile force-reclaimed a verdict-less claimed record with
   "presumed dead" only in a comment. The previous attempt tried to close this
   with a ``serialized=True`` caller assertion (a lock-holding claim the
   database cannot verify), which the review rejected: two live processes
   sharing the database with different ``lock_path`` values could still
   force-reclaim concurrently. The force-reclaim decision is now enforced by
   the shared database itself - inside the claim's ``BEGIN IMMEDIATE`` write
   transaction, from the persisted ``claim_owner`` token and its liveness
   (:func:`modules.gate_self_repair.claim_owner_alive`) alone: refused while
   the owner is provably alive (any lock path, any caller), allowed for a
   dead owner (restart recovery), the same owner (in-process re-drive), a
   legacy owner-less claim (presumed dead), or an indeterminate owner whose
   claim is stale. The adoption lock is still held during a reconcile purely
   as a work-avoidance fast path; it is not what makes the reclaim safe.

Also covered here: what happens when a step is interrupted, crashes, fails
halfway, or runs twice - a record persisted but never claimed is driven by
the next tick, a crashed mid-check claim (dead owner) is reclaimed and run
exactly once, an infrastructure failure (fetch fails) leaves a verdict-less
claim the same process re-drives, half-done reporting (comment posted but
not yet marked) is finished via the stable marker without a second comment
or a rerun, and repeated ticks are idempotent.

Temp databases and repositories only; no network, no git on the real repo, no
paid calls.
"""

from __future__ import annotations

import json
import os
import subprocess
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
from modules.experiment_adoption_parts.gate_repair import (
    GATE_REPAIR_RECONCILE_INTERVAL_SECONDS,
    GateRepairReconciler,
    _gate_repair_marker,
)
from modules.experiment_adoption_service import ExperimentAdoptionService
from modules.experiment_service import ExperimentService
from modules.github_work_tracking import GitHubWorkRef
from modules.run_store import init_db
from tests.test_issue_731_gate_self_repair_3 import (
    NOW,
    REPAIR_ISSUE,
    TEST_A,
    FakeTracking,
    git,
    make_repo_with_origin,
    persist_state,
)

ROOT = Path(__file__).resolve().parents[1]

DEAD_PID = 99999999  # above any Linux pid_max: no such process


def dead_owner_token() -> str:
    """An owner token of a process that is provably dead on this host."""
    parts = gate.new_claim_owner().split("|")
    return "|".join([parts[0], str(DEAD_PID), parts[2], parts[3], "d" * 32])


def other_host_owner_token() -> str:
    """An owner token whose liveness cannot be determined (other host)."""
    parts = gate.new_claim_owner().split("|")
    return "|".join(["other-host.invalid", parts[1], parts[2], parts[3], "o" * 32])


# --------------------------------------------------------------------------- owner tokens


class ClaimOwnerTokenTests(unittest.TestCase):
    """new_claim_owner / claim_owner_alive (#882)."""

    def test_own_token_is_alive(self) -> None:
        self.assertIs(gate.claim_owner_alive(gate.new_claim_owner()), True)

    def test_dead_pid_is_not_alive(self) -> None:
        self.assertIs(gate.claim_owner_alive(dead_owner_token()), False)

    def test_other_host_is_indeterminate(self) -> None:
        self.assertIsNone(gate.claim_owner_alive(other_host_owner_token()))

    def test_garbage_token_is_indeterminate(self) -> None:
        for bad in ("", "garbage", "a|b", "host|notapid|x|y|z", None, 42):
            with self.subTest(bad=bad):
                self.assertIsNone(gate.claim_owner_alive(bad))

    def test_boot_id_mismatch_marks_dead(self) -> None:
        if not gate._read_boot_id():
            self.skipTest("no /proc boot id on this host")
        parts = gate.new_claim_owner().split("|")
        token = "|".join([parts[0], parts[1], "00000000-0000-0000-0000-000000000000", parts[3], "b" * 32])
        self.assertIs(gate.claim_owner_alive(token), False)

    def test_process_start_mismatch_marks_dead(self) -> None:
        if not Path("/proc").is_dir():
            self.skipTest("no /proc on this host")
        parts = gate.new_claim_owner().split("|")
        token = "|".join([parts[0], parts[1], parts[2], "1", "s" * 32])
        self.assertIs(gate.claim_owner_alive(token), False)


# --------------------------------------------------------------------------- DB-level force rules


class ForceClaimSafetyTests(unittest.TestCase):
    """claim_pending_repair force rules with owner tokens (#882)."""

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

    def test_claim_stamps_the_owner_token(self) -> None:
        owner = gate.new_claim_owner()
        claimed = self._claim(owner=owner)
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["claim_owner"], owner)
        self.assertEqual(gate.read_pending_repair(self.conn)["claim_owner"], owner)

    def test_force_refused_while_another_live_owner_holds_the_claim(self) -> None:
        owner_a = gate.new_claim_owner()  # this process: alive
        claimed = self._claim(owner=owner_a)
        self.assertIsNotNone(claimed)
        # A second "process" (different owner, holding whatever lock it
        # likes) must not force-reclaim a verdict-less claim of a live owner.
        refused = self._claim(force=True, owner=gate.new_claim_owner())
        self.assertIsNone(refused)
        pending = gate.read_pending_repair(self.conn)
        self.assertEqual(pending["claim_token"], claimed["claim_token"])
        self.assertEqual(pending["claim_owner"], owner_a)

    def test_no_serialized_caller_assertion_exists(self) -> None:
        # The review blocker: a "serialized"/lock-holding caller assertion is
        # unverifiable inside the database, so the parameter must not exist -
        # the force-reclaim decision is made from the persisted record alone.
        import inspect

        self.assertNotIn(
            "serialized", inspect.signature(gate.claim_pending_repair).parameters
        )
        self.assertNotIn(
            "serialized", inspect.signature(gate._force_reclaim_allowed).parameters
        )
        with self.assertRaises(TypeError):
            gate.claim_pending_repair(
                self.conn, repair_issue=REPAIR_ISSUE, force=True, serialized=True, now=NOW
            )

    def test_force_refused_for_a_live_owner_even_from_a_different_lock_path_caller(self) -> None:
        # Two live "processes" that each hold their *own* filesystem lock (the
        # different-lock_path case the review called out): the database must
        # still refuse the second force-reclaim while the first owner lives.
        import tempfile as _tf
        from modules.mailbox import MailboxLock

        owner_a = gate.new_claim_owner()  # alive: this process
        claimed = self._claim(owner=owner_a)
        self.assertIsNotNone(claimed)
        with _tf.TemporaryDirectory() as other_lock_dir:
            other_lock = MailboxLock(Path(other_lock_dir) / "other.lock")
            self.assertTrue(other_lock.acquire())  # caller holds *a* lock
            try:
                refused = self._claim(force=True, owner=gate.new_claim_owner())
            finally:
                other_lock.release()
        self.assertIsNone(refused)
        self.assertEqual(
            gate.read_pending_repair(self.conn)["claim_token"], claimed["claim_token"]
        )

    def test_force_allowed_for_the_same_owner(self) -> None:
        owner = gate.new_claim_owner()
        claimed = self._claim(owner=owner)
        again = self._claim(force=True, owner=owner)  # in-process re-drive
        self.assertIsNotNone(again)
        self.assertNotEqual(again["claim_token"], claimed["claim_token"])

    def test_force_allowed_for_a_dead_owner(self) -> None:
        claimed = self._claim(owner=dead_owner_token())
        self.assertIsNotNone(claimed)
        # The restart case: the previous claimer's process is gone.
        reclaimed = self._claim(force=True, owner=gate.new_claim_owner())
        self.assertIsNotNone(reclaimed)

    def _legacy_ownerless_claim(self, claimed_at: str) -> dict:
        """A pre-#882 claimed record: the ``claim_owner`` stripped from the stored JSON."""
        claimed = self._claim(owner=dead_owner_token(), now=claimed_at)
        self.assertIsNotNone(claimed)
        row = self.conn.execute(
            "SELECT value FROM service_settings WHERE key = ?", (gate.PENDING_SETTING_KEY,)
        ).fetchone()
        record = json.loads(row[0])
        record.pop("claim_owner", None)
        self.conn.execute(
            "UPDATE service_settings SET value = ? WHERE key = ?",
            (json.dumps(record), gate.PENDING_SETTING_KEY),
        )
        self.conn.commit()
        pending = gate.read_pending_repair(self.conn)
        self.assertIsNotNone(pending)  # still a valid record: owner stays optional on read
        self.assertNotIn("claim_owner", pending)
        return record

    def test_force_refused_for_a_fresh_legacy_claim_without_owner(self) -> None:
        # #885: an owner-less claim is no longer presumed dead on sight - while
        # it is fresh it may still belong to a live process that did not stamp
        # an owner, so a second live process must not force-reclaim it.
        record = self._legacy_ownerless_claim(NOW)
        refused = self._claim(force=True, owner=gate.new_claim_owner())
        self.assertIsNone(refused)
        pending = gate.read_pending_repair(self.conn)
        self.assertEqual(pending["claim_token"], record["claim_token"])
        self.assertNotIn("claim_owner", pending)

    def test_force_allowed_for_a_stale_legacy_claim_without_owner(self) -> None:
        record = self._legacy_ownerless_claim(NOW)
        later = (datetime.fromisoformat(NOW) + timedelta(seconds=gate.CLAIM_STALE_AFTER_SECONDS + 60)).isoformat()
        reclaimed = self._claim(force=True, owner=gate.new_claim_owner(), now=later)
        self.assertIsNotNone(reclaimed)
        self.assertNotEqual(reclaimed["claim_token"], record["claim_token"])
        self.assertIn("claim_owner", reclaimed)  # the re-claim itself is owned

    def test_force_refused_for_an_indeterminate_owner_unless_stale(self) -> None:
        self._claim(owner=other_host_owner_token())
        # Fresh claim of a host we cannot inspect: refused without the lock.
        self.assertIsNone(self._claim(force=True, owner=gate.new_claim_owner()))
        # Stale beyond CLAIM_STALE_AFTER_SECONDS: presumed dead.
        later = (datetime.fromisoformat(NOW) + timedelta(seconds=gate.CLAIM_STALE_AFTER_SECONDS + 60)).isoformat()
        reclaimed = self._claim(force=True, owner=gate.new_claim_owner(), now=later)
        self.assertIsNotNone(reclaimed)

    def test_verdict_record_is_never_reclaimed(self) -> None:
        claimed = self._claim(owner=dead_owner_token())
        self.assertTrue(
            gate.record_repair_verdict(
                self.conn, claim_token=claimed["claim_token"], repair_issue=REPAIR_ISSUE,
                verdict="ok", now=NOW,
            )
        )
        self.assertIsNone(self._claim(force=True, owner=gate.new_claim_owner()))
        self.assertIsNotNone(gate.read_pending_repair(self.conn))  # record exists until reported
        self.assertEqual(gate.read_pending_repair(self.conn)["status"], gate.PENDING_VERDICT)


# --------------------------------------------------------------------------- mixin-level periodic reconcile


class PeriodicReconcileTests(unittest.TestCase):
    """The periodic reconcile trigger and the cross-process serialization (#882)."""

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

    def _patched_check(self, result, entered: threading.Event | None = None,
                       release: threading.Event | None = None):
        def fake(repo, tests, drift_ms=50, *, tails=None, **kwargs):
            if entered is not None:
                entered.set()
            if release is not None:
                release.wait(timeout=60)
            return result
        return patch("modules.timing_check.run_timing_check", side_effect=fake)

    def _record_merge_only(self) -> None:
        """The pipeline persisted the merge evidence, then died before the hook."""
        self.service._gate_self_repair_record_merge(
            self.work_ref, self.experiment.id, self.head_sha
        )

    def _merge(self) -> None:
        self.service._gate_self_repair_after_merge(
            self.work_ref, self.experiment.id, self.head_sha, self.elog
        )

    # ------------------------------------------------------------- periodic trigger

    def test_tick_returns_false_without_a_pending_record(self) -> None:
        self.assertFalse(self.service.reconcile_pending_gate_repair())
        self._persist_state()
        self.assertFalse(self.service.reconcile_pending_gate_repair())

    def test_periodic_tick_redrives_a_record_never_processed_in_process(self) -> None:
        self._persist_state()
        self._record_merge_only()  # fetch/sync raised after this in the pipeline
        self.assertEqual(self._pending()["status"], gate.PENDING_PENDING)
        with self._patched_check("ok") as check:
            self.assertTrue(self.service.reconcile_pending_gate_repair())
            # A second tick is a no-op: the record is gone after completion.
            self.assertFalse(self.service.reconcile_pending_gate_repair())
        check.assert_called_once()
        self.assertIsNone(self._state())      # gate switched on
        self.assertIsNone(self._pending())    # reporting completed, record removed
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        conn = init_db(self.db_path)
        try:
            events = [e["event"] for e in gate.read_events(conn)]
        finally:
            conn.close()
        self.assertEqual(events, [gate.EVENT_SWITCHED_OFF, gate.EVENT_SWITCHED_ON])

    def test_reconciler_worker_thread_redrives_without_a_restart(self) -> None:
        self._persist_state()
        self._record_merge_only()
        called = threading.Event()
        worker = GateRepairReconciler(self.service, interval=0.05)
        with self._patched_check("ok", entered=called) as check:
            worker.start()
            try:
                self.assertTrue(called.wait(timeout=30))
                deadline = time.time() + 30
                while time.time() < deadline and self._pending() is not None:
                    time.sleep(0.05)
            finally:
                worker.stop()
                worker.join(timeout=10)
        self.assertFalse(worker.is_alive())
        self.assertEqual(check.call_count, 1)
        self.assertIsNone(self._state())
        self.assertIsNone(self._pending())
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])

    def test_periodic_tick_redrives_an_infra_failed_claim_without_a_restart(self) -> None:
        self._persist_state()
        git(self.repo, "remote", "remove", "origin")  # the fetch will fail
        with self._patched_check("ok") as check:
            self._merge()  # claims, then infra failure: claimed, no verdict
            check.assert_not_called()
            pending = self._pending()
            self.assertEqual(pending["status"], gate.PENDING_CLAIMED)
            self.assertNotIn("verdict", pending)
            self.assertIsNotNone(self._state())
            self.assertNotIn("needs_owner", self._state())
            # Long-running process, no restart: the periodic tick re-drives it.
            git(self.repo, "remote", "add", "origin", str(self.origin))
            self.assertTrue(self.service.reconcile_pending_gate_repair())
        check.assert_called_once()
        self.assertIsNone(self._state())
        self.assertIsNone(self._pending())
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])

    def test_periodic_tick_never_reruns_a_check_that_has_a_verdict(self) -> None:
        self._persist_state()
        self.github.fail_comment = True  # the verdict lands, the reporting does not
        with self._patched_check("ok") as check:
            self._merge()
            pending = self._pending()
            self.assertIsNotNone(pending)
            self.assertEqual(pending["status"], gate.PENDING_VERDICT)
            self.assertIsNone(self._state())  # gate already on
            # The periodic tick retries the reporting only.
            self.github.fail_comment = False
            self.assertTrue(self.service.reconcile_pending_gate_repair())
        check.assert_called_once()
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        self.assertIsNone(self._pending())

    # ------------------------------------------------------------- concurrent claimers

    def test_reconcile_force_reclaims_a_dead_owners_claim(self) -> None:
        self._persist_state()
        self._record_merge_only()
        conn = init_db(self.db_path)
        try:
            # A previous process claimed and died mid-check (dead pid).
            claimed = gate.claim_pending_repair(
                conn, repair_issue=REPAIR_ISSUE, owner=dead_owner_token(), now=NOW,
            )
            self.assertIsNotNone(claimed)
        finally:
            conn.close()
        with self._patched_check("ok") as check:
            self.service._reconcile_gate_repair()  # restart path: reclaim the dead owner
            # Running the reconcile twice (crash/retry) changes nothing.
            self.service._reconcile_gate_repair()
            self.assertFalse(self.service.reconcile_pending_gate_repair())
        check.assert_called_once()
        self.assertIsNone(self._state())
        self.assertIsNone(self._pending())
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])

    def test_reconcile_reclaims_a_stale_foreign_host_claim(self) -> None:
        # The previous claimer lives on a host whose liveness we cannot
        # determine; once the claim is stale it is presumed dead and re-driven.
        self._persist_state()
        self._record_merge_only()
        stale_at = (datetime.now(timezone.utc) - timedelta(hours=7)).isoformat()
        conn = init_db(self.db_path)
        try:
            claimed = gate.claim_pending_repair(
                conn, repair_issue=REPAIR_ISSUE, owner=other_host_owner_token(), now=stale_at,
            )
            self.assertIsNotNone(claimed)
        finally:
            conn.close()
        with self._patched_check("ok") as check:
            self.service._reconcile_gate_repair()
        check.assert_called_once()
        self.assertIsNone(self._state())
        self.assertIsNone(self._pending())
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])

    def test_reconcile_refuses_a_fresh_foreign_host_claim(self) -> None:
        # Same host situation but indeterminate liveness and not stale: even a
        # reconcile under our own lock must not force-reclaim it. The claim must
        # be fresh relative to the reconcile's real wall clock (staleness is
        # measured against it), so stamp it with the current time rather than
        # the fixed NOW, which ages past CLAIM_STALE_AFTER_SECONDS.
        self._persist_state()
        self._record_merge_only()
        fresh_now = datetime.now(timezone.utc).isoformat()
        conn = init_db(self.db_path)
        try:
            claimed = gate.claim_pending_repair(
                conn, repair_issue=REPAIR_ISSUE, owner=other_host_owner_token(), now=fresh_now,
            )
            self.assertIsNotNone(claimed)
        finally:
            conn.close()
        with self._patched_check("ok") as check:
            self.service._reconcile_gate_repair()
            check.assert_not_called()
            pending = self._pending()
            self.assertEqual(pending["status"], gate.PENDING_CLAIMED)
            self.assertEqual(pending["claim_token"], claimed["claim_token"])
            self.assertIsNotNone(self._state())
            self.assertNotIn("needs_owner", self._state())

    def test_two_live_processes_are_serialized_by_the_adoption_lock(self) -> None:
        self._persist_state()
        self._record_merge_only()
        # A second live service on the same database AND the same lock path.
        service2 = ExperimentAdoptionService(
            experiment_service=self.experiment_service,
            db_path=self.db_path,
            repo_root=str(self.repo),
            worktrees_root=str(Path(self.tmp.name) / "worktrees"),
            lock_path=self.lock_path,
            github_work_tracking=self.github,
        )
        self.addCleanup(service2.close)

        entered = threading.Event()
        release = threading.Event()
        self.github.fail_comment = True  # service1's reporting stays open
        with self._patched_check("ok", entered=entered, release=release) as check:
            driver = threading.Thread(target=self.service._reconcile_gate_repair)
            driver.start()
            self.assertTrue(entered.wait(timeout=30))  # service1 holds the lock, mid-check
            # service2's periodic tick sees the pending record but cannot
            # rerun the check: the adoption lock is held by service1 (fast path).
            self.assertTrue(service2.reconcile_pending_gate_repair())
            self.assertEqual(check.call_count, 1)
            release.set()
            driver.join(timeout=30)
            self.assertFalse(driver.is_alive())
            # service1 recorded the verdict (reporting left open); service2's
            # next tick only finishes the reporting - the check still ran once.
            self.assertEqual(self._pending()["status"], gate.PENDING_VERDICT)
            self.github.fail_comment = False
            self.assertTrue(service2.reconcile_pending_gate_repair())
            self.assertEqual(check.call_count, 1)
        self.assertIsNone(self._state())
        self.assertIsNone(self._pending())
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])

    def test_two_live_processes_with_different_lock_paths_cannot_rerun_the_check(self) -> None:
        # The exact review blocker: service2 shares the database but uses a
        # DIFFERENT lock path, so it acquires its own adoption lock and reaches
        # the claim. The shared database must refuse the force re-claim while
        # service1 (live, mid-check) owns the verdict-less claim - independently
        # of any lock either process holds.
        self._persist_state()
        self._record_merge_only()
        service2 = ExperimentAdoptionService(
            experiment_service=self.experiment_service,
            db_path=self.db_path,
            repo_root=str(self.repo),
            worktrees_root=str(Path(self.tmp.name) / "worktrees2"),
            lock_path=str(Path(self.tmp.name) / "other-adoption.lock"),  # different lock path
            github_work_tracking=self.github,
        )
        self.addCleanup(service2.close)

        entered = threading.Event()
        release = threading.Event()
        self.github.fail_comment = True  # service1's reporting stays open
        with self._patched_check("ok", entered=entered, release=release) as check:
            driver = threading.Thread(target=self.service._reconcile_gate_repair)
            driver.start()
            self.assertTrue(entered.wait(timeout=30))  # service1 claimed, mid-check
            pending_before = self._pending()
            self.assertEqual(pending_before["status"], gate.PENDING_CLAIMED)
            # service2 holds its own lock, enters processing, and the database
            # refuses the force re-claim: the check must not run twice.
            self.assertTrue(service2.reconcile_pending_gate_repair())
            self.assertEqual(check.call_count, 1)
            pending_after = self._pending()
            self.assertEqual(pending_after["claim_token"], pending_before["claim_token"])
            self.assertEqual(pending_after["claim_owner"], pending_before["claim_owner"])
            self.assertEqual(pending_after["status"], gate.PENDING_CLAIMED)
            release.set()
            driver.join(timeout=30)
            self.assertFalse(driver.is_alive())
            # service1 recorded the verdict (reporting left open); service2's
            # next tick only finishes the reporting - the check still ran once.
            self.assertEqual(self._pending()["status"], gate.PENDING_VERDICT)
            self.github.fail_comment = False
            self.assertTrue(service2.reconcile_pending_gate_repair())
            self.assertEqual(check.call_count, 1)
        self.assertIsNone(self._state())
        self.assertIsNone(self._pending())
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])

    # ------------------------------------------------------------- interruption / crash / double-run

    def test_repeated_reconcile_ticks_are_idempotent(self) -> None:
        self._persist_state()
        self._record_merge_only()
        with self._patched_check("ok") as check:
            self.assertTrue(self.service.reconcile_pending_gate_repair())
            # Running the reconcile again (and again) is a no-op: no second
            # check, no second comment, no second close, no error.
            self.service._reconcile_gate_repair()
            self.assertFalse(self.service.reconcile_pending_gate_repair())
            self.service._reconcile_gate_repair()
        check.assert_called_once()
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        self.assertIsNone(self._pending())
        self.assertIsNone(self._state())

    def test_after_merge_hook_run_twice_runs_the_check_once(self) -> None:
        self._persist_state()
        with self._patched_check("ok") as check:
            self._merge()
            self._merge()  # a retried pipeline must not run the check again
            self.service.reconcile_pending_gate_repair()
        check.assert_called_once()
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        self.assertIsNone(self._pending())

    def test_half_done_reporting_is_finished_without_a_rerun(self) -> None:
        self._persist_state()
        self.github.fail_close = True  # the comment lands, the close fails
        with self._patched_check("ok") as check:
            self._merge()
            pending = self._pending()
            self.assertIsNotNone(pending)  # reporting half-done, verdict recorded
            self.assertEqual(pending["status"], gate.PENDING_VERDICT)
            self.assertTrue(pending["report"]["comment_posted"])
            self.assertFalse(pending["report"]["issue_closed"])
            self.assertEqual(len(self.github.comments), 1)
            # The next tick finishes only the close: no rerun, no second comment.
            self.github.fail_close = False
            self.assertTrue(self.service.reconcile_pending_gate_repair())
            self.assertFalse(self.service.reconcile_pending_gate_repair())
        check.assert_called_once()
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        self.assertIsNone(self._pending())

    def test_ambiguous_comment_response_is_reconciled_by_marker_without_a_second_comment(self) -> None:
        self._persist_state()
        self.github.fail_comment = True  # first attempt: verdict lands, comment fails
        with self._patched_check("ok") as check:
            self._merge()
            pending = self._pending()
            self.assertEqual(pending["status"], gate.PENDING_VERDICT)
            self.assertFalse(pending["report"]["comment_posted"])
            # A previous attempt actually posted the comment but crashed before
            # marking it: simulate the landed comment carrying the marker.
            marker = _gate_repair_marker(REPAIR_ISSUE, pending.get("commit") or "", passed=True)
            self.github.comments.append((REPAIR_ISSUE, marker + "\n\nposted earlier"))
            self.github.fail_comment = False
            self.assertTrue(self.service.reconcile_pending_gate_repair())
        check.assert_called_once()
        self.assertEqual(len(self.github.comments), 1)  # reconciled, not reposted
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        self.assertIsNone(self._pending())

    def test_db_level_force_is_refused_for_a_live_owner_at_the_mixin_boundary(self) -> None:
        # The mixin always claims under the adoption lock (serialized), so the
        # remaining un-serialized path is a direct DB caller: it must be
        # refused while the mixin's live owner holds a verdict-less claim.
        self._persist_state()
        self._record_merge_only()
        conn = init_db(self.db_path)
        try:
            live_owner = self.service._gate_repair_owner_token()
            claimed = gate.claim_pending_repair(
                conn, repair_issue=REPAIR_ISSUE, owner=live_owner, now=NOW,
            )
            self.assertIsNotNone(claimed)
            # Another process without the lock tries to force-reclaim.
            refused = gate.claim_pending_repair(
                conn, repair_issue=REPAIR_ISSUE, force=True,
                owner=gate.new_claim_owner(), now=NOW,
            )
            self.assertIsNone(refused)
            self.assertEqual(
                gate.read_pending_repair(conn)["claim_token"], claimed["claim_token"]
            )
        finally:
            conn.close()

    def test_default_reconcile_interval_is_bounded(self) -> None:
        self.assertGreater(GATE_REPAIR_RECONCILE_INTERVAL_SECONDS, 0)
        self.assertLessEqual(GATE_REPAIR_RECONCILE_INTERVAL_SECONDS, 3600)


if __name__ == "__main__":
    unittest.main()
