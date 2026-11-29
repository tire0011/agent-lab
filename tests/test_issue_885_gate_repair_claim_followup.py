"""#885: review follow-up for #882 - owner-less claims and hung live owners.

The claude review of PR #883 (#882) deferred three claim-logic findings; this
file pins the behavior that closes them in ``modules/gate_self_repair.py``:

1. A force re-claim of a claim that has no ``claim_owner`` (a legacy record
   from before owner tracking) is no longer allowed on sight: while the claim
   is fresh it may still belong to a live process that did not stamp an
   owner, so it is refused; only once it is stale beyond
   ``CLAIM_STALE_AFTER_SECONDS`` is it re-claimed. To close the hole at the
   source, every *new* claim now stamps an owner - an omitted ``owner``
   defaults to :func:`gate_self_repair.process_claim_owner` - so owner-less
   records can only be legacy ones (and still read as valid records).
2. A live owner's claim used to be never re-driven; a check that hung forever
   in a still-live owner blocked the repair indefinitely. The staleness limit
   now applies to live owners too: a claim older than
   ``CLAIM_STALE_AFTER_SECONDS`` is re-claimed whatever the liveness answer
   (far beyond any legitimate check run). "Run once" for the verdict still
   holds: the re-claim mints a fresh ``claim_token``, so the hung owner's late
   verdict is refused.
3. The same-host liveness answer of :func:`gate_self_repair.claim_owner_alive`
   reads /proc and the hostname, so it assumes one host (same hostname,
   shared PID namespace) per shared database - two containers sharing a
   database and a hostname with separate PID namespaces would make a live
   owner look dead. That deployment assumption is documented in the module
   docstring; these tests cover the claim rules, not the /proc reading.

Dead owners are still reclaimed immediately (restart recovery unchanged),
indeterminate owners (another host) only once stale, and the same owner can
always re-drive its own interrupted attempt.

Temp databases and repositories only; no network, no git on the real repo, no
paid calls.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules import gate_self_repair as gate
from modules.experiment_adoption_service import ExperimentAdoptionService
from modules.experiment_service import ExperimentService
from modules.github_work_tracking import GitHubWorkRef
from modules.run_store import init_db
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


def stale_now() -> str:
    """A timestamp beyond CLAIM_STALE_AFTER_SECONDS after NOW."""
    return (
        datetime.fromisoformat(NOW)
        + timedelta(seconds=gate.CLAIM_STALE_AFTER_SECONDS + 60)
    ).isoformat()


# --------------------------------------------------------------------------- DB-level force rules


class ForceReclaimRulesTests(unittest.TestCase):
    """The #885 force-re-claim rules of claim_pending_repair / _force_reclaim_allowed."""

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

    def _legacy_ownerless_claim(self, claimed_at: str) -> dict:
        """A pre-#882 claimed record: ``claim_owner`` stripped from the stored JSON."""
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
        return record

    # ------------------------------------------------------------- owner stamping

    def test_new_claim_without_owner_stamps_the_process_owner(self) -> None:
        claimed = self._claim()  # no explicit owner
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["claim_owner"], gate.process_claim_owner())
        self.assertEqual(
            gate.read_pending_repair(self.conn)["claim_owner"], gate.process_claim_owner()
        )

    def test_empty_owner_also_defaults_to_the_process_owner(self) -> None:
        claimed = self._claim(owner="")
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["claim_owner"], gate.process_claim_owner())

    def test_process_owner_is_stable_within_the_process(self) -> None:
        self.assertEqual(gate.process_claim_owner(), gate.process_claim_owner())
        self.assertIs(gate.claim_owner_alive(gate.process_claim_owner()), True)

    def test_same_owner_redrive_allowed_while_fresh(self) -> None:
        owner = gate.new_claim_owner()
        claimed = self._claim(owner=owner)
        again = self._claim(force=True, owner=owner)
        self.assertIsNotNone(again)
        self.assertNotEqual(again["claim_token"], claimed["claim_token"])

    def test_default_owner_redrive_allowed_while_fresh(self) -> None:
        # No owner passed on either claim: both default to the process token,
        # so the re-drive is the same owner and allowed while fresh.
        claimed = self._claim()
        self.assertEqual(claimed["claim_owner"], gate.process_claim_owner())
        again = self._claim(force=True)
        self.assertIsNotNone(again)
        self.assertEqual(again["claim_owner"], gate.process_claim_owner())
        self.assertNotEqual(again["claim_token"], claimed["claim_token"])

    # ------------------------------------------------------------- live owner

    def test_live_owner_fresh_claim_is_refused(self) -> None:
        owner_a = gate.new_claim_owner()  # this process: alive
        claimed = self._claim(owner=owner_a)
        self.assertIsNotNone(claimed)
        refused = self._claim(force=True, owner=gate.new_claim_owner())
        self.assertIsNone(refused)
        pending = gate.read_pending_repair(self.conn)
        self.assertEqual(pending["claim_token"], claimed["claim_token"])
        self.assertEqual(pending["claim_owner"], owner_a)

    def test_live_owner_stale_claim_is_redriven_and_the_old_token_verdict_refused(self) -> None:
        # #885: a check that hung forever in a still-live owner is re-driven
        # once the claim is stale; the hung owner's late verdict must not land.
        owner_a = gate.new_claim_owner()  # alive: this process
        claimed = self._claim(owner=owner_a, now=NOW)
        self.assertIsNotNone(claimed)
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
        self.assertIsNone(gate.read_switch_off_state(self.conn))  # gate switched on once

    # ------------------------------------------------------------- dead / indeterminate / owner-less

    def test_dead_owner_fresh_claim_is_reclaimed(self) -> None:
        claimed = self._claim(owner=dead_owner_token())
        self.assertIsNotNone(claimed)
        reclaimed = self._claim(force=True, owner=gate.new_claim_owner())
        self.assertIsNotNone(reclaimed)
        self.assertNotEqual(reclaimed["claim_token"], claimed["claim_token"])

    def test_indeterminate_owner_fresh_refused_stale_allowed(self) -> None:
        self._claim(owner=other_host_owner_token())
        self.assertIsNone(self._claim(force=True, owner=gate.new_claim_owner()))
        reclaimed = self._claim(force=True, owner=gate.new_claim_owner(), now=stale_now())
        self.assertIsNotNone(reclaimed)

    def test_ownerless_legacy_claim_fresh_refused(self) -> None:
        record = self._legacy_ownerless_claim(NOW)
        # Still a valid record on read (the owner stays optional for legacy data)...
        pending = gate.read_pending_repair(self.conn)
        self.assertIsNotNone(pending)
        self.assertNotIn("claim_owner", pending)
        # ...but a fresh owner-less claim is not force-reclaimed (#885).
        refused = self._claim(force=True, owner=gate.new_claim_owner())
        self.assertIsNone(refused)
        pending = gate.read_pending_repair(self.conn)
        self.assertEqual(pending["claim_token"], record["claim_token"])
        self.assertNotIn("claim_owner", pending)

    def test_ownerless_legacy_claim_stale_allowed(self) -> None:
        record = self._legacy_ownerless_claim(NOW)
        reclaimed = self._claim(force=True, owner=gate.new_claim_owner(), now=stale_now())
        self.assertIsNotNone(reclaimed)
        self.assertNotEqual(reclaimed["claim_token"], record["claim_token"])
        self.assertIn("claim_owner", reclaimed)

    def test_verdict_record_is_never_reclaimed_even_stale(self) -> None:
        claimed = self._claim(owner=dead_owner_token())
        self.assertTrue(
            gate.record_repair_verdict(
                self.conn, claim_token=claimed["claim_token"], repair_issue=REPAIR_ISSUE,
                verdict="ok", now=NOW,
            )
        )
        self.assertIsNone(self._claim(force=True, owner=gate.new_claim_owner(), now=stale_now()))
        pending = gate.read_pending_repair(self.conn)
        self.assertIsNotNone(pending)
        self.assertEqual(pending["status"], gate.PENDING_VERDICT)


# --------------------------------------------------------------------------- mixin-level hung live owner


class HungLiveOwnerReconcileTests(unittest.TestCase):
    """The periodic/restart reconcile re-drives a stale claim of a live owner (#885)."""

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

    def _record_merge_only(self) -> None:
        self.service._gate_self_repair_record_merge(
            self.work_ref, self.experiment.id, self.head_sha
        )

    def _claim_as(self, owner: str, claimed_at: str) -> dict:
        conn = init_db(self.db_path)
        try:
            claimed = gate.claim_pending_repair(
                conn, repair_issue=REPAIR_ISSUE, owner=owner, now=claimed_at,
            )
            self.assertIsNotNone(claimed)
            return claimed
        finally:
            conn.close()

    def test_reconcile_redrives_a_stale_claim_of_a_live_owner(self) -> None:
        # A different token minted by this (live) process: alive, but not the
        # reconciler's own token - and its claim is stale, as after a check
        # that hung forever. The reconcile must re-drive it exactly once.
        self._persist_state()
        self._record_merge_only()
        stale_at = (datetime.now(timezone.utc) - timedelta(hours=7)).isoformat()
        self._claim_as(gate.new_claim_owner(), stale_at)  # live owner, hung check
        with self._patched_check("ok") as check:
            self.service._reconcile_gate_repair()
            self.service._reconcile_gate_repair()  # a retry changes nothing
        check.assert_called_once()
        self.assertIsNone(self._state())    # gate switched on
        self.assertIsNone(self._pending())  # reporting completed, record removed
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])

    def test_reconcile_refuses_a_fresh_claim_of_a_live_owner(self) -> None:
        # Same setup, but the live owner's claim is fresh: the reconcile must
        # not rerun the check (the two-live-processes case).
        self._persist_state()
        self._record_merge_only()
        claimed = self._claim_as(gate.new_claim_owner(), datetime.now(timezone.utc).isoformat())
        with self._patched_check("ok") as check:
            self.service._reconcile_gate_repair()
            check.assert_not_called()
            pending = self._pending()
            self.assertEqual(pending["status"], gate.PENDING_CLAIMED)
            self.assertEqual(pending["claim_token"], claimed["claim_token"])
            self.assertIsNotNone(self._state())
            self.assertNotIn("needs_owner", self._state())


if __name__ == "__main__":
    unittest.main()
