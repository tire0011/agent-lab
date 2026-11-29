"""#731 (part 3 of the gate self-repair): switch the gate back on when its repair
issue is merged - verified once on the new main, never in a loop.

While the persisted switch-off state (#851/#852) is active, the timing check
is bypassed in experiment verification. The state may name a ``repair_issue``
- the GitHub issue whose merge is expected to repair the host blocker. When
confirmed merge evidence shows that issue merged (the adoption pipeline's merge
or the recovery path's GitHub merge lookup), this mixin first persists a
*pending repair verification* (:func:`modules.gate_self_repair.record_pending_repair`)
- before any local sync, issue close, or terminal adoption write can fail -
and then processes it exactly once:

1. :func:`modules.gate_self_repair.claim_pending_repair` atomically claims the
   one check run (one write transaction, fresh ``claim_token``), re-validating
   that the switch-off state is still active for that repair issue;
2. the authoritative new ``main`` is fetched and verified
   (:meth:`_resolve_main_merge_commit`) - never the pre-squash PR head, never
   an unfetched commit - and the timing check runs once in a detached worktree
   at that commit, with the stored test ids, the verification drift
   environment, and the drift canary required
   (``require_active_drift=True``);
3. :func:`modules.gate_self_repair.record_repair_verdict` writes the verdict
   only while the claim still holds, and applies the gate transition in the
   same transaction: pass -> ``gate_switched_on`` logged and the switch-off
   state cleared; failure -> the state is marked ``needs_owner`` (the gate
   stays off, no further automatic switch-on for that issue);
4. the GitHub reporting (result comment with a stable marker, issue close on
   a pass) is persisted as pending report flags and retried on reconcile
   without rerunning the check; ambiguous comment responses are reconciled
   with the marker via ``issue_comment_contains``.

A restart reconciles the persisted pending record
(:meth:`_reconcile_gate_repair`, driven from ``recover_after_restart``)
independently of the adoption rows: a verdict-less claim is re-claimed and the
check rerun (it has no result yet), a verdict with open reporting only
finishes the reporting. Merges of any other issue - and every run without a
persisted switch-off state - do nothing here. Issue closure of the active
repair issue is deferred on every path (``Fixes``/``Closes``/
``_close_completed_issue``) until the verification passed, so the issue cannot
close before the result is known.

#882 (review follow-up for #731) closes the two gaps the review found:

- *Periodic reconcile*: a long-running process also re-drives a pending record
  without a restart - e.g. a fetch/sync exception in the pipeline after the
  merge evidence was persisted but before :meth:`_gate_self_repair_after_merge`
  ran, or an infrastructure failure that left the record claimed without a
  verdict. :meth:`reconcile_pending_gate_repair` is one such tick;
  :class:`GateRepairReconciler` runs it periodically in the API process (the
  restart path above still handles startup).
- *Concurrent-claimer safety*: the force-reclaim decision is enforced by the
  shared database itself, not by locks: :func:`modules.gate_self_repair.claim_pending_repair`
  runs it inside its ``BEGIN IMMEDIATE`` write transaction and refuses a
  force re-claim of a fresh verdict-less claimed record while the stamped
  ``claim_owner`` is provably alive or indeterminate
  (:func:`modules.gate_self_repair.claim_owner_alive`),
  whatever the caller's lock path - so two live processes sharing the
  database (even with different ``lock_path`` values, or a caller that holds
  no lock at all) cannot rerun the check concurrently. A process that died
  leaves a dead owner token (its pid is gone; a recycled pid is caught by the
  boot id and process start ticks), so the next reconcile force-reclaims
  exactly as before (restart recovery is unchanged). #885 tightens the rest:
  every new claim stamps an owner (an omitted one defaults to the claiming
  process's token), so a legacy owner-less claim is reclaimed only once it is
  stale, and a claim stale beyond ``CLAIM_STALE_AFTER_SECONDS`` is re-driven
  whatever the liveness answer - which is what eventually re-drives a check
  that hung forever in a still-live owner (the re-claim mints a fresh claim
  token, so the hung owner's late verdict is still refused). The same-host
  liveness answer assumes one host (same hostname, shared PID namespace) per
  shared database; see :func:`modules.gate_self_repair.claim_owner_alive`.
  The reconcile
  additionally holds the cross-process adoption lock
  (:class:`modules.mailbox.MailboxLock` on the service's ``lock_path``) for
  the whole claim+check+verdict purely as a work-avoidance fast path for
  processes that share the lock path - it is not what makes the reclaim
  safe.

Where each blocking review finding of the previous attempt is fixed:

1. repair-issue producer wired into the production workflow:
   ``modules/gate_repair_issue.py`` (new) + ``_ensure_gate_repair_issue`` in
   this file, called from ``modules/experiment_adoption_parts/lifecycle.py``;
2. pending verification persisted from confirmed merge evidence and reconciled
   on restart independently of adoption rows: ``record_pending_repair`` /
   ``read_pending_repair`` in ``modules/gate_self_repair.py``,
   ``_gate_self_repair_record_merge`` in this file,
   ``modules/experiment_adoption_parts/pipeline.py``,
   ``modules/experiment_adoption_parts/lifecycle.py``;
3. atomic claim, restart handling, claim-conditional verdict, rollback:
   ``claim_pending_repair`` / ``record_repair_verdict`` in
   ``modules/gate_self_repair.py``, ``_process_gate_repair`` in this file;
4. durable verdict + pending reporting, marker reconciliation, retry without
   rerun: ``record_repair_verdict`` / ``mark_repair_reported`` in
   ``modules/gate_self_repair.py``, ``_gate_repair_report_pending`` /
   ``_gate_repair_comment_exists`` in this file,
   ``issue_comment_contains`` in ``modules/github_work_tracking.py``;
5. closure deferral on all paths: ``_deferred_repair_issue`` /
   ``merge_and_complete`` / ``_close_completed_issue`` in
   ``modules/github_work_tracking.py``, the PR body in
   ``modules/experiment_adoption_parts/pipeline.py``,
   ``_gate_repair_defers_issue_close`` in this file;
6. authoritative fetched+verified main merge commit, infra failure handling:
   ``_resolve_main_merge_commit`` in this file;
7. drift canary required: ``require_active_drift=True`` in
   ``_run_gate_repair_main_check`` in this file;
8. cleanup failures never override the verdict: the ``finally`` block of
   ``_run_gate_repair_main_check`` in this file.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from modules import gate_self_repair, timing_check
from modules.experiment_adoption_parts.core import _DEFAULT_TARGET_BRANCH
from modules.mailbox import MailboxLock
from modules.redaction import redact_outbound

logger = logging.getLogger("modules.experiment_adoption_service")

# How often the periodic reconciler (#882) re-checks for a persisted pending
# gate repair record in a long-running process. The restart path
# (``recover_after_restart``) handles the startup case; this closes the gap for
# records whose in-process processing was skipped or infrastructure-failed
# without a restart.
GATE_REPAIR_RECONCILE_INTERVAL_SECONDS = 60.0


def _gate_repair_marker(repair_issue: int, commit: str, *, passed: bool) -> str:
    """The stable, invisible marker of a gate self-repair result comment (#731).

    Reconciliation (an ambiguous POST response) looks this marker up with
    ``issue_comment_contains``, so a retried report can never post a second
    comment when the first one actually landed.
    """
    return (
        f"<!-- nexus-gate-repair-result issue={repair_issue} "
        f"commit={commit or 'unknown'} verdict={'ok' if passed else 'failed'} -->"
    )


class GateRepairMixin:
    """The gate self-repair re-check after a merge (#731)."""

    # ------------------------------------------------------------------ entry points

    def _gate_self_repair_record_merge(
        self, work_ref: Any, experiment_id: str, merged_sha: str | None
    ) -> None:
        """Persist the pending repair verification from confirmed merge evidence.

        Runs right after the merge succeeded - before local sync, issue
        closing, or the terminal adoption write - so a crash anywhere later
        still leaves durable evidence a restart reconciles. No-op unless the
        merged issue is the stored repair issue of an active switch-off state.
        Never raises.
        """
        try:
            repair_issue = self._gate_repair_issue_for(work_ref)
            if repair_issue is None:
                return
            # The service lock serializes access to the shared connection, so
            # concurrent adoption/reconcile threads cannot interleave the
            # write transactions below.
            with self._lock:
                gate_self_repair.record_pending_repair(
                    self._conn,
                    repair_issue=repair_issue,
                    experiment_id=experiment_id,
                    merge_sha=(merged_sha or "").strip(),
                )
        except Exception:  # noqa: BLE001 - gate self-repair must never break adoption
            logger.exception(
                "could not record the pending gate repair for %s", experiment_id
            )

    def _gate_self_repair_after_merge(
        self, work_ref: Any, experiment_id: str, merged_sha: str | None, elog: Any
    ) -> None:
        """Re-check the gate once when *work_ref*'s issue is the stored repair issue.

        Never raises: a gate self-repair problem must not break the adoption it
        runs in. With no persisted switch-off state, with ``needs_owner`` set,
        or when the merged issue is not the stored repair issue, this is a
        no-op.
        """
        try:
            repair_issue = self._gate_repair_issue_for(work_ref)
            if repair_issue is None:
                return
            with self._lock:
                gate_self_repair.record_pending_repair(
                    self._conn,
                    repair_issue=repair_issue,
                    experiment_id=experiment_id,
                    merge_sha=(merged_sha or "").strip(),
                )
            self._process_gate_repair(experiment_id, elog)
        except Exception:  # noqa: BLE001 - gate self-repair must never break adoption
            logger.exception(
                "gate self-repair check after the merge of %s failed", experiment_id
            )

    def _gate_repair_owner_token(self) -> str:
        """This process's claim-owner token (#882), minted once per service."""
        owner = getattr(self, "_gate_repair_owner", None)
        if not owner:
            owner = gate_self_repair.new_claim_owner()
            self._gate_repair_owner = owner
        return owner

    def _gate_repair_busy_lock(self) -> threading.Lock:
        """The in-process guard: one gate-repair processing run at a time (#882)."""
        lock = getattr(self, "_gate_repair_busy", None)
        if lock is None:
            lock = threading.Lock()
            self._gate_repair_busy = lock
        return lock

    def _reconcile_gate_repair(self) -> None:
        """Reconcile a persisted pending repair verification (#731, #882).

        Independent of any adoption row: the merge evidence is already durable
        in the pending record. A verdict-less record is claimed (again) and
        checked; a record with a verdict only finishes its reporting - the
        timing check is never rerun once it has a verdict.

        #882/#885: the whole reconcile - including the force re-claim of a
        verdict-less record and the check run - happens while holding the
        cross-process adoption lock on ``lock_path``. That lock is only a
        work-avoidance fast path for processes sharing the lock path; the
        safety itself is enforced by the shared database:
        :func:`modules.gate_self_repair.claim_pending_repair` refuses the
        force re-claim of a fresh record while the recorded claim owner is
        provably alive or indeterminate, so two live processes sharing the
        database but using different lock paths (or no lock) still cannot
        rerun the check concurrently. A process that died leaves a dead owner
        token, so the next reconcile force-reclaims exactly as the restart
        path always did (restart recovery is unchanged); a claim stale beyond
        ``CLAIM_STALE_AFTER_SECONDS`` is re-driven whatever the liveness
        answer (#885), which also covers a check that hung forever in a
        still-live owner and a legacy owner-less claim. When the lock is held
        elsewhere this reconcile is skipped and retried by the next trigger
        (restart recovery or the periodic reconciler). Never raises.
        """
        try:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock = MailboxLock(self.lock_path)
            if not lock.acquire():
                logger.info(
                    "gate self-repair reconcile skipped: the adoption lock at %s is "
                    "held by another live process",
                    self.lock_path,
                )
                return
            try:
                with self._lock:
                    pending = gate_self_repair.read_pending_repair(self._conn)
                if pending is None:
                    return
                experiment_id = (
                    pending.get("experiment_id")
                    or f"gate-repair-#{pending['repair_issue']}"
                )
                # force_claim: this is the restart/periodic path, running under
                # the adoption lock, so a verdict-less claim left behind by an
                # interrupted (dead) process is re-claimed and the check rerun -
                # it has no result yet.
                self._process_gate_repair(
                    experiment_id, self._elog(experiment_id), force_claim=True
                )
            finally:
                lock.release()
        except Exception:  # noqa: BLE001 - reconciliation must not break recovery
            logger.exception("gate self-repair reconcile failed")

    def reconcile_pending_gate_repair(self) -> bool:
        """One periodic reconcile tick in a long-running process (#882).

        Re-drives a persisted pending repair record without a restart: a
        record whose in-process processing was skipped (e.g. a fetch/sync
        exception in the pipeline after the merge evidence was persisted but
        before the after-merge hook ran) is claimed and checked here, a
        verdict-less claim left by an infrastructure failure is re-driven, a
        claim stale beyond ``CLAIM_STALE_AFTER_SECONDS`` is re-driven even when
        its owner is still alive (#885: a hung check must not block the repair
        forever), and a record with a verdict only finishes its reporting -
        the check is never rerun once it has a verdict. Returns True when a
        pending record existed. Never raises.
        """
        try:
            with self._lock:
                pending = gate_self_repair.read_pending_repair(self._conn)
        except Exception:  # noqa: BLE001 - a tick must never fail its caller
            logger.warning(
                "gate self-repair periodic reconcile: pending record unreadable",
                exc_info=True,
            )
            return False
        if pending is None:
            return False
        self._reconcile_gate_repair()
        return True

    def _ensure_gate_repair_issue(self) -> None:
        """Land the part-2 repair-issue producer: persist the repair issue number (#731).

        No-op when there is no switch-off state, when a repair issue is already
        recorded, or when GitHub work tracking is not configured. Never raises.
        """
        try:
            from modules.gate_repair_issue import produce_repair_issue

            record = produce_repair_issue(self.db_path, self.github_work_tracking)
            if record is not None:
                logger.info(
                    "gate self-repair: repair issue #%s is recorded for the switch-off state",
                    record.get("repair_issue"),
                )
        except Exception:  # noqa: BLE001 - the producer is best-effort at startup
            logger.exception("could not produce the gate self-repair issue")

    # ------------------------------------------------------------------ guards

    def _gate_repair_issue_for(self, work_ref: Any) -> int | None:
        """The stored repair issue when *work_ref*'s merge may trigger the re-check.

        None when there is no valid switch-off state, when it is already
        ``needs_owner``, when it names no repair issue, or when the merged
        issue is not that repair issue (merges of other issues do nothing).
        """
        try:
            record = gate_self_repair.read_switch_off_state(self._conn)
        except Exception:  # noqa: BLE001 - an unreadable gate is no state
            logger.warning(
                "gate self-repair state unreadable; skipping the repair check",
                exc_info=True,
            )
            return None
        if record is None:
            return None  # no gate off: nothing happens
        if record.get("needs_owner"):
            return None  # already failed once for this issue: no automatic switch-on
        repair_issue = record.get("repair_issue")
        if not gate_self_repair.is_valid_repair_issue(repair_issue):
            return None
        if getattr(work_ref, "issue_number", None) != repair_issue:
            return None  # merges of other issues do nothing
        return int(repair_issue)

    def _gate_repair_defers_issue_close(self, issue_number: Any) -> bool:
        """Whether closing *issue_number* is deferred until the gate check passed (#731).

        True while the switch-off state is active for exactly this issue and
        not ``needs_owner``: the normal ``Fixes``/``Closes``/``_close_completed_issue``
        paths must not close the repair issue before its verification result is
        known.
        """
        try:
            record = gate_self_repair.read_switch_off_state(self._conn)
        except Exception:  # noqa: BLE001 - an unreadable gate defers nothing
            return False
        return bool(
            record is not None
            and not record.get("needs_owner")
            and gate_self_repair.is_valid_repair_issue(issue_number)
            and record.get("repair_issue") == issue_number
        )

    # ------------------------------------------------------------------ processing

    def _process_gate_repair(self, experiment_id: str, elog: Any, *, force_claim: bool = False) -> None:
        """Drive the persisted pending repair record to completion, once (#731, #882).

        Claim -> resolve the authoritative new main -> run the timing check
        once -> record the verdict (conditional on the claim) -> report.
        A record that already has a verdict is only reported, never re-checked.
        *force_claim* is the restart/periodic path's re-claim of an interrupted
        attempt. At most one processing run is active per process at a time
        (#882): when another run holds the in-process guard, this call returns
        and the running one drives the record to its verdict.
        """
        busy = self._gate_repair_busy_lock()
        if not busy.acquire(blocking=False):
            return
        try:
            self._process_gate_repair_locked(experiment_id, elog, force_claim=force_claim)
        finally:
            busy.release()

    def _process_gate_repair_locked(self, experiment_id: str, elog: Any, *, force_claim: bool = False) -> None:
        """The processing body of :meth:`_process_gate_repair`; caller holds the busy guard."""
        with self._lock:
            pending = gate_self_repair.read_pending_repair(self._conn)
        if pending is None:
            return
        repair_issue = int(pending["repair_issue"])
        if pending["status"] == gate_self_repair.PENDING_VERDICT:
            self._gate_repair_report_pending(pending, elog)
            return
        with self._lock:
            claimed = gate_self_repair.claim_pending_repair(
                self._conn,
                repair_issue=repair_issue,
                force=force_claim,
                # #882/#885: stamp this process as the claim owner. The force
                # re-claim of a verdict-less record is decided inside the
                # claim's write transaction from the persisted owner and its
                # liveness alone - not from any lock the caller holds - so a
                # fresh claim is refused while another owner is alive or
                # indeterminate (whatever its lock path) and allowed for the
                # same owner, a provably dead owner, or any claim stale beyond
                # CLAIM_STALE_AFTER_SECONDS (a hung live owner's check, an
                # indeterminate owner, a legacy owner-less record), which is
                # what keeps restart recovery safe.
                owner=self._gate_repair_owner_token(),
            )
        if claimed is None:
            # Not claimable: the state changed or a verdict landed meanwhile.
            with self._lock:
                pending = gate_self_repair.read_pending_repair(self._conn)
            if pending is not None and pending["status"] == gate_self_repair.PENDING_VERDICT:
                self._gate_repair_report_pending(pending, elog)
            return
        with self._lock:
            record = gate_self_repair.read_switch_off_state(self._conn)
        if record is None:
            # The state vanished between claim and read (e.g. a reset): leave
            # the claim verdict-less; the next reconcile re-evaluates.
            logger.warning(
                "gate repair for #%s: the switch-off state vanished after the claim; "
                "no verdict recorded",
                repair_issue,
            )
            return
        test_ids = gate_self_repair.stored_test_ids(record)
        commit = self._resolve_main_merge_commit(pending.get("merge_sha") or "", elog)
        if commit is None:
            # Infrastructure failure: no verdict, no needs_owner, no comment -
            # the pending record stays claimed and the next reconcile retries.
            elog.warning(
                "adoption", "gate_repair_check_infra",
                f"Could not fetch and verify the new {_DEFAULT_TARGET_BRANCH} for the "
                f"repair check of #{repair_issue}; left pending for the next reconcile",
                issue_number=repair_issue, merge_sha=pending.get("merge_sha"),
            )
            return
        elog.info(
            "adoption", "gate_repair_check_started",
            f"Repair issue #{repair_issue} merged; running the timing check once on the new "
            f"{_DEFAULT_TARGET_BRANCH}",
            issue_number=repair_issue, test_ids=test_ids, commit=commit,
        )
        outcome = self._run_gate_repair_main_check(experiment_id, test_ids, commit, elog)
        if outcome is None:
            elog.warning(
                "adoption", "gate_repair_check_infra",
                f"Could not check out the new {_DEFAULT_TARGET_BRANCH} at {commit[:12]} "
                f"for the repair check of #{repair_issue}; left pending for the next reconcile",
                issue_number=repair_issue, commit=commit,
            )
            return
        result, tails = outcome
        with self._lock:
            recorded = gate_self_repair.record_repair_verdict(
                self._conn,
                claim_token=str(claimed["claim_token"]),
                repair_issue=repair_issue,
                verdict=result,
                tails=tails,
                commit=commit,
            )
        if not recorded:
            logger.warning(
                "gate repair verdict for #%s was not recorded (the claim no longer holds)",
                repair_issue,
            )
        with self._lock:
            pending = gate_self_repair.read_pending_repair(self._conn)
        if pending is None or pending["status"] != gate_self_repair.PENDING_VERDICT:
            return
        if result == "ok":
            elog.info(
                "adoption", "gate_switched_on",
                f"Timing check passed on the new {_DEFAULT_TARGET_BRANCH} after "
                f"#{repair_issue} merged; the gate self-repair is switched on",
                issue_number=repair_issue, test_ids=test_ids, commit=commit,
            )
        else:
            elog.warning(
                "adoption", "gate_repair_check_failed",
                f"Timing check on the new {_DEFAULT_TARGET_BRANCH} after #{repair_issue} "
                f"merged did not pass; the gate stays off and the owner is informed once",
                issue_number=repair_issue, result=result, tails=tails,
            )
        self._gate_repair_report_pending(pending, elog)

    # ------------------------------------------------------------------ the check

    def _resolve_main_merge_commit(self, merged_sha: str, elog: Any) -> str | None:
        """Fetch ``origin/main`` and return the authoritative new-main commit (#731).

        The merge evidence (*merged_sha*, e.g. the PR merge commit reported by
        GitHub, or the squash commit of the merge response) is verified against
        the freshly fetched main: it must be an ancestor of the new main tip.
        When it is not (the merge response omitted its SHA and the pre-squash
        PR head was passed instead, or the commit is simply not on main), the
        new main tip is used and a warning is logged - the check always runs on
        the real new main, never on an unverified commit. None means the fetch
        or the tip resolution failed: an infrastructure failure, not a verdict.
        """
        try:
            fetch = subprocess.run(
                ["git", "fetch", "origin", _DEFAULT_TARGET_BRANCH],
                cwd=str(self.repo_root), capture_output=True, text=True, timeout=120,
            )
            if fetch.returncode != 0:
                logger.warning(
                    "gate repair: git fetch origin %s failed: %s",
                    _DEFAULT_TARGET_BRANCH, (fetch.stderr or "")[:200],
                )
                return None
            tip = subprocess.run(
                ["git", "rev-parse", "FETCH_HEAD"],
                cwd=str(self.repo_root), capture_output=True, text=True, timeout=60,
            )
            if tip.returncode != 0 or not tip.stdout.strip():
                logger.warning("gate repair: could not resolve the fetched main tip")
                return None
            new_main = tip.stdout.strip()
            merged = (merged_sha or "").strip()
            if merged:
                exists = subprocess.run(
                    ["git", "rev-parse", "--verify", f"{merged}^{{commit}}"],
                    cwd=str(self.repo_root), capture_output=True, text=True, timeout=60,
                )
                if exists.returncode != 0:
                    logger.warning(
                        "gate repair: reported merge commit %s is not present after the "
                        "fetch; using the new main tip %s",
                        merged[:12], new_main[:12],
                    )
                else:
                    ancestor = subprocess.run(
                        ["git", "merge-base", "--is-ancestor", merged, new_main],
                        cwd=str(self.repo_root), capture_output=True, text=True, timeout=60,
                    )
                    if ancestor.returncode != 0:
                        logger.warning(
                            "gate repair: reported merge commit %s is not on the new main "
                            "%s; using the new main tip",
                            merged[:12], new_main[:12],
                        )
            return new_main
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("gate repair: could not resolve the new main: %s", exc)
            return None

    def _run_gate_repair_main_check(
        self, experiment_id: str, test_ids: list[str], commit: str, elog: Any
    ) -> tuple[str, dict[str, str]] | None:
        """Run the timing check once on the new main; ``(result, tails)`` or None.

        The check runs in a temporary detached worktree at *commit* (the
        verified new main), with the stored test ids and the verification drift
        environment (``timing_check.drift_env()``, built on the isolated
        verification env). ``require_active_drift=True`` makes the drift canary
        mandatory: *result* is ``"ok"`` only when every stored test id actually
        ran and passed under the injected drift - a skipped test or an inactive
        fixture is a failure, never a pass. ``None`` means the checkout itself
        was unavailable (an infrastructure failure, no verdict); any other
        outcome - a timing flag, a check error, a crash - is a failure verdict.
        *tails* receives the per-test failure text of the run (#737).
        """
        tails: dict[str, str] = {}
        if not test_ids:
            return "error: the stored switch-off state carries no test ids", tails
        parent = Path(tempfile.mkdtemp(prefix="nexus-gate-repair-main-"))
        worktree = parent / "main"
        added = False
        try:
            add = subprocess.run(
                ["git", "worktree", "add", "--detach", str(worktree), commit],
                cwd=str(self.repo_root), capture_output=True, text=True, timeout=120,
            )
            if add.returncode != 0:
                logger.warning(
                    "gate repair: could not check out %s: %s",
                    commit[:12], (add.stderr or "")[:200],
                )
                return None
            added = True
            watchdog = self.experiment_service._get_test_watchdog_config()
            result = timing_check.run_timing_check(
                worktree, test_ids, env=timing_check.drift_env(), tails=tails,
                python=self.experiment_service.test_python_executable,
                watchdog=watchdog, run_id=f"{experiment_id}-gate-repair-main",
                require_active_drift=True,
            )
            return result, tails
        except Exception as exc:  # noqa: BLE001 - a crashed check is a failure verdict, never a pass
            return f"error: {type(exc).__name__}: {str(exc)[:300]}", tails
        finally:
            # Every cleanup step is independent: a failing worktree remove or
            # prune must never override the check verdict or skip the remaining
            # cleanup (#731 review finding).
            if added:
                try:
                    subprocess.run(
                        ["git", "worktree", "remove", "--force", str(worktree)],
                        cwd=str(self.repo_root), capture_output=True, text=True, timeout=120,
                    )
                except Exception:  # noqa: BLE001 - cleanup failure is logged, never raised
                    logger.warning(
                        "gate repair: worktree remove failed; continuing cleanup", exc_info=True
                    )
            try:
                subprocess.run(
                    ["git", "worktree", "prune"],
                    cwd=str(self.repo_root), capture_output=True, text=True, timeout=60,
                )
            except Exception:  # noqa: BLE001
                logger.warning(
                    "gate repair: worktree prune failed; continuing cleanup", exc_info=True
                )
            try:
                shutil.rmtree(parent, ignore_errors=True)
            except Exception:  # noqa: BLE001
                logger.warning("gate repair: temp dir cleanup failed", exc_info=True)

    # ------------------------------------------------------------------ reporting

    def _gate_repair_comment_exists(self, issue_number: int, marker: str) -> bool:
        """Best-effort marker lookup; an unavailable API reads as "not posted"."""
        try:
            return bool(self.github_work_tracking.issue_comment_contains(issue_number, marker))
        except Exception:  # noqa: BLE001 - reconciliation degrades to a fresh attempt
            return False

    def _gate_repair_issue_closed(self, issue_number: int) -> bool:
        """Best-effort closed-state lookup; an unavailable API reads as "open"."""
        try:
            issue = self.github_work_tracking.get_issue(issue_number)
            return str((issue or {}).get("state")) == "closed"
        except Exception:  # noqa: BLE001
            return False

    def _gate_repair_report_pending(self, pending: dict[str, Any], elog: Any) -> None:
        """Finish the persisted reporting work of a verdict record (#731).

        Exactly one result comment (reconciled by its stable marker, so an
        ambiguous POST response never produces a second comment), and - on a
        pass - the issue close. Both steps persist their progress
        (:func:`modules.gate_self_repair.mark_repair_reported`), so a crash
        retries reporting on the next reconcile without rerunning the check.
        """
        repair_issue = int(pending["repair_issue"])
        verdict = str(pending.get("verdict") or "")
        commit = str(pending.get("commit") or pending.get("merge_sha") or "")
        passed = verdict == "ok"
        tails = pending.get("tails") or {}
        marker = _gate_repair_marker(repair_issue, commit, passed=passed)
        body = self._gate_repair_result_body(
            repair_issue, commit, verdict, tails, passed=passed, marker=marker,
        )
        report = pending.get("report") or {}
        if not report.get("comment_posted"):
            posted = self._gate_repair_comment_exists(repair_issue, marker)
            if not posted:
                try:
                    self.github_work_tracking.comment(repair_issue, body)
                except Exception as exc:  # noqa: BLE001 - reporting is retried on reconcile
                    logger.warning(
                        "could not comment the gate self-repair result on #%s: %s",
                        repair_issue, exc,
                    )
                # Reconcile an ambiguous POST response with the stable marker.
                posted = self._gate_repair_comment_exists(repair_issue, marker)
            if posted:
                with self._lock:
                    gate_self_repair.mark_repair_reported(
                        self._conn, repair_issue=repair_issue, comment_posted=True,
                    )
                elog.info(
                    "adoption", "gate_repair_result_commented",
                    f"Posted the gate self-repair result on #{repair_issue}",
                    issue_number=repair_issue, passed=passed,
                )
        if passed:
            with self._lock:
                pending = gate_self_repair.read_pending_repair(self._conn)
            if pending is None:
                return
            report = pending.get("report") or {}
            # The issue is closed with the result: only after the result comment
            # is durably posted (or reconciled by its marker).
            if report.get("comment_posted") and not report.get("issue_closed"):
                try:
                    self.github_work_tracking.close_issue(repair_issue)
                except Exception as exc:  # noqa: BLE001 - retried on reconcile; already closed is fine
                    logger.warning("could not close the repair issue #%s: %s", repair_issue, exc)
                if self._gate_repair_issue_closed(repair_issue):
                    with self._lock:
                        gate_self_repair.mark_repair_reported(
                            self._conn, repair_issue=repair_issue, issue_closed=True,
                        )
                    elog.info(
                        "adoption", "gate_repair_issue_closed",
                        f"Closed the repair issue #{repair_issue} with the passing result",
                        issue_number=repair_issue,
                    )

    def _gate_repair_result_body(
        self, repair_issue: int, commit: str, verdict: str,
        tails: dict[str, str], *, passed: bool, marker: str,
    ) -> str:
        """The Markdown body posted on the repair issue with the check result."""
        if passed:
            return "\n".join([
                marker,
                "",
                f"Gate self-repair (#731): the timing check passed once on the new "
                f"`{_DEFAULT_TARGET_BRANCH}` after #{repair_issue} merged.",
                "",
                f"- commit: `{commit}`",
                f"- result: `{verdict}`",
                "",
                "The gate is switched back on (`gate_switched_on`) and this issue is "
                "closed with the result; the switch-off state is cleared.",
            ])
        lines = [
            marker,
            "",
            f"Gate self-repair (#731): the timing check on the new `{_DEFAULT_TARGET_BRANCH}` "
            f"after #{repair_issue} merged did **not** pass, so the gate stays off.",
            "",
            f"- commit: `{commit}`",
            f"- result: `{verdict}`",
            "",
            "Failure tails per test id:",
        ]
        if tails:
            for node_id, text in tails.items():
                # A tail can itself contain a fence; four backticks keep the comment valid.
                lines.extend(["", f"`{node_id}`", "", "````text", redact_outbound(text), "````"])
        else:
            lines.extend(["", "_None._"])
        lines.extend([
            "",
            "The state is marked `needs_owner`: no further automatic switch-on is "
            "tried for this issue.",
        ])
        return "\n".join(lines)


class GateRepairReconciler(threading.Thread):
    """Periodic trigger for the pending gate self-repair reconcile (#882).

    A long-running process re-drives a persisted pending repair record whose
    in-process processing was skipped or infrastructure-failed, without
    waiting for a restart; the restart path (``recover_after_restart``) still
    handles the startup case. Each tick is one
    :meth:`GateRepairMixin.reconcile_pending_gate_repair` call. The adoption
    lock serializes the ticks of processes that share the lock path, and the
    database itself refuses a force re-claim of a fresh claim while its owner
    is alive or indeterminate, so processes with different lock paths still
    never rerun the check concurrently; a claim stale beyond
    ``CLAIM_STALE_AFTER_SECONDS`` is re-driven whatever the liveness answer
    (#885, e.g. a hung check of a live owner), and a check that already has a
    verdict is never rerun. Modeled on ``MailboxTaskWorker``.
    """

    def __init__(
        self, service: Any, interval: float = GATE_REPAIR_RECONCILE_INTERVAL_SECONDS
    ) -> None:
        super().__init__(daemon=True, name="gate-repair-reconciler")
        self._service = service
        self._interval = max(0.05, float(interval))
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        logger.info("GateRepairReconciler started (interval=%.0fs)", self._interval)
        while not self._stop_event.wait(self._interval):
            try:
                self._service.reconcile_pending_gate_repair()
            except Exception:  # noqa: BLE001 - a tick must never kill the worker
                logger.exception("GateRepairReconciler: reconcile tick failed")
        logger.info("GateRepairReconciler stopped")
