"""#731 (part 3 of the gate self-repair): switch the gate back on when its repair
issue is merged - verified once on the new main, no loop.

When confirmed merge evidence shows the stored ``repair_issue`` of the
persisted switch-off state (#851/#852) merged, the adoption path persists a
pending repair verification first (before local sync, issue closing, or the
terminal adoption write can fail) and a restart reconciles it independently of
the adoption rows. The verification is claimed atomically, runs the timing
check exactly once on the fetched and verified new ``main`` (stored test ids,
verification drift env, drift canary required), and the verdict is recorded
only while the claim holds. A pass switches the gate on (logged
``gate_switched_on``, visible in ``status``), closes the repair issue with the
result and clears the state; a failure keeps the gate off, posts exactly one
owner comment with the failure tails and marks the state ``needs_owner`` so no
further automatic switch-on is tried for that issue. Reporting is persisted
and retried with a stable marker, never rerunning the check. Merges of other
issues and runs without a gate-off state do nothing, issue closure of the
active repair issue is deferred until verification passes, and the state
survives a restart.

Temp databases and repositories only; no network, no git on the real repo, no
paid calls.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules import gate_self_repair as gate
from modules import gate_repair_issue
from modules.experiment_adoption_parts import gate_repair as gate_repair_mod
from modules.experiment_adoption_service import ExperimentAdoptionService
from modules.experiment_service import ExperimentService
from modules.github_work_tracking import GitHubWorkRef, GitHubWorkTrackingService
from modules.run_store import init_db
from modules.timing_check import TIMING_SENSITIVE_PREFIX
from modules.verification_env import CLOCK_DRIFT_ENV

ROOT = Path(__file__).resolve().parents[1]

TEST_A = "tests/test_a.py::test_budget"
TEST_B = "tests/test_b.py::test_clock"
NOW = "2026-11-30T12:00:00+00:00"
REPAIR_ISSUE = 731


def sig(*test_ids: str) -> str:
    return json.dumps(sorted(set(test_ids)), separators=(",", ":"))


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(cwd), check=True, text=True, capture_output=True,
    ).stdout


def detection(*ids: str) -> gate.BlockerDetection:
    return gate.BlockerDetection(True, sig(*ids), ("e3", "e2", "e1"), ("failed",) * 3)


def persist_state(conn, *, repair_issue: int | None = REPAIR_ISSUE, ids=(TEST_A,)) -> dict:
    record = gate.persist_switch_off(conn, detection(*ids), now=NOW)
    if repair_issue is not None:
        record = gate.set_repair_issue(conn, repair_issue, now=NOW)
    return record


def dead_owner_token() -> str:
    """An owner token of a process that is provably dead on this host (#882).

    Used to simulate a process that died mid-check: after a real restart the
    old process's pid is gone, so :func:`gate.claim_owner_alive` answers False
    and the restart reconcile may force-reclaim its verdict-less claim.
    """
    parts = gate.new_claim_owner().split("|")
    return "|".join([parts[0], "99999999", parts[2], parts[3], "d" * 32])


class FakeTracking:
    """Minimal stand-in for GitHubWorkTrackingService used by the hook tests."""

    def __init__(self) -> None:
        self.configured = True
        self.comments: list[tuple[int, str]] = []
        self.closed: list[int] = []
        self.issue_state: dict[int, str] = {}
        self.opened: list[tuple[int, str]] = []
        self.fail_comment = False
        self.comment_accepted_but_raise = False
        self.fail_close = False

    def comment(self, number: int, body: str) -> None:
        if self.fail_comment:
            raise RuntimeError("GitHub HTTP 502")
        self.comments.append((number, body))
        if self.comment_accepted_but_raise:
            self.comment_accepted_but_raise = False
            raise RuntimeError("connection lost after the server accepted the comment")

    def issue_comment_contains(self, number: int, marker: str) -> bool:
        return any(n == number and marker in body for n, body in self.comments)

    def close_issue(self, number: int, *, state_reason: str = "completed") -> None:
        if self.fail_close:
            raise RuntimeError("GitHub HTTP 502")
        self.closed.append(number)
        self.issue_state[number] = "closed"

    def get_issue(self, number: int) -> dict:
        return {"number": number, "state": self.issue_state.get(number, "open")}

    def open_issue(self, title: str, body: str) -> dict:
        number = 500 + len(self.opened) + 1
        self.opened.append((number, title))
        self.issue_state[number] = "open"
        return {"number": number, "title": title}

    def for_experiment(self, experiment_id: str):
        return None


# --------------------------------------------------------------------------- state


class GateStateTests(unittest.TestCase):
    """The #731 state extensions of modules/gate_self_repair.py."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        self.conn = init_db(self.db_path)
        self.addCleanup(self.conn.close)

    def _persist(self, **kwargs) -> dict:
        return persist_state(self.conn, **kwargs)

    def test_set_repair_issue_and_stored_test_ids(self) -> None:
        self._persist()
        record = gate.set_repair_issue(self.conn, REPAIR_ISSUE, now=NOW)
        self.assertEqual(record["repair_issue"], REPAIR_ISSUE)
        self.assertEqual(gate.stored_test_ids(record), [TEST_A])
        self.conn.execute(
            "UPDATE service_settings SET value = ? WHERE key = ?",
            (json.dumps({**record, "signature": sig(TEST_B, TEST_A)}), gate.SETTING_KEY),
        )
        self.conn.commit()
        self.assertEqual(
            gate.stored_test_ids(gate.read_switch_off_state(self.conn)), [TEST_A, TEST_B]
        )

    def test_set_repair_issue_rejects_non_positive_integers(self) -> None:
        self._persist()
        for bad in (0, -1, "731", 7.5, True, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    gate.set_repair_issue(self.conn, bad)

    def test_set_repair_issue_without_state_is_a_noop(self) -> None:
        self.assertIsNone(gate.set_repair_issue(self.conn, REPAIR_ISSUE, now=NOW))
        self.assertIsNone(gate.read_switch_off_state(self.conn))

    def test_switch_on_logs_the_event_and_clears_the_state(self) -> None:
        self._persist()
        removed = gate.switch_on(self.conn, now="2026-11-30T13:00:00+00:00", repair_issue=REPAIR_ISSUE)
        self.assertTrue(removed)
        self.assertIsNone(gate.read_switch_off_state(self.conn))
        events = gate.read_events(self.conn)
        self.assertEqual([e["event"] for e in events], [gate.EVENT_SWITCHED_OFF, gate.EVENT_SWITCHED_ON])
        self.assertEqual(events[-1]["repair_issue"], REPAIR_ISSUE)
        self.assertFalse(gate.switch_on(self.conn, now="2026-11-30T14:00:00+00:00"))
        self.assertEqual(len(gate.read_events(self.conn)), 3)

    def test_mark_needs_owner_keeps_the_gate_off(self) -> None:
        self._persist()
        record = gate.mark_needs_owner(self.conn, now=NOW)
        self.assertTrue(record["needs_owner"])
        state = gate.read_switch_off_state(self.conn)
        self.assertIsNotNone(state)
        self.assertTrue(state["needs_owner"])
        self.assertTrue(gate.is_switched_off(self.conn))
        gate.clear_switch_off(self.conn)
        self.assertIsNone(gate.mark_needs_owner(self.conn, now=NOW))

    def test_status_exposes_switch_events_and_pending_repair(self) -> None:
        self._persist()
        info = gate.status(self.db_path)
        self.assertTrue(info["switched_off"])
        self.assertEqual(info["repair_issue"], REPAIR_ISSUE)
        self.assertEqual([e["event"] for e in info["events"]], [gate.EVENT_SWITCHED_OFF])
        self.assertNotIn("pending_repair", info)
        gate.record_pending_repair(
            self.conn, repair_issue=REPAIR_ISSUE, experiment_id="e1", merge_sha="abc", now=NOW,
        )
        info = gate.status(self.db_path)
        self.assertEqual(info["pending_repair"]["status"], gate.PENDING_PENDING)
        self.assertEqual(info["pending_repair"]["repair_issue"], REPAIR_ISSUE)
        gate.mark_needs_owner(self.conn, now=NOW)
        info = gate.status(self.db_path)
        self.assertTrue(info["needs_owner"])
        gate.switch_on(self.conn, now="2026-11-30T15:00:00+00:00", repair_issue=REPAIR_ISSUE)
        info = gate.status(self.db_path)
        self.assertFalse(info["switched_off"])
        self.assertEqual(
            [e["event"] for e in info["events"]],
            [gate.EVENT_SWITCHED_OFF, gate.EVENT_SWITCHED_ON],
        )
        self.assertNotIn(self.db_path, json.dumps(info))

    def test_corrupt_event_log_reads_as_empty(self) -> None:
        self._persist()
        self.conn.execute(
            "INSERT OR REPLACE INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)",
            (gate.EVENTS_SETTING_KEY, "{not json", NOW),
        )
        self.conn.commit()
        self.assertEqual(gate.read_events(self.conn), [])
        self.assertEqual(gate.status(self.db_path)["events"], [])
        self.assertTrue(gate.is_switched_off(self.conn))


class PendingRepairStateTests(unittest.TestCase):
    """The pending-repair state machine: record, atomic claim, conditional verdict, reporting."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        self.conn = init_db(self.db_path)
        self.addCleanup(self.conn.close)
        persist_state(self.conn)

    def test_record_pending_repair_requires_a_matching_active_state(self) -> None:
        # No pending yet, state names the repair issue: recorded.
        self.assertTrue(
            gate.record_pending_repair(
                self.conn, repair_issue=REPAIR_ISSUE, experiment_id="e1", merge_sha="abc", now=NOW,
            )
        )
        pending = gate.read_pending_repair(self.conn)
        self.assertEqual(pending["status"], gate.PENDING_PENDING)
        self.assertEqual(pending["repair_issue"], REPAIR_ISSUE)
        self.assertEqual(pending["merge_sha"], "abc")
        # Already recorded: a second merge event is a no-op.
        self.assertFalse(
            gate.record_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        )

    def test_record_pending_repair_noops_without_matching_state(self) -> None:
        conn2 = init_db(self.db_path)
        self.addCleanup(conn2.close)
        gate.clear_switch_off(conn2)
        # No state at all.
        self.assertFalse(gate.record_pending_repair(conn2, repair_issue=REPAIR_ISSUE, now=NOW))
        # State without a repair issue.
        persist_state(conn2, repair_issue=None)
        self.assertFalse(gate.record_pending_repair(conn2, repair_issue=REPAIR_ISSUE, now=NOW))
        # State naming a different repair issue.
        gate.set_repair_issue(conn2, 999, now=NOW)
        self.assertFalse(gate.record_pending_repair(conn2, repair_issue=REPAIR_ISSUE, now=NOW))
        # needs_owner: no further automatic verification.
        gate.set_repair_issue(conn2, REPAIR_ISSUE, now=NOW)
        gate.mark_needs_owner(conn2, now=NOW)
        self.assertFalse(gate.record_pending_repair(conn2, repair_issue=REPAIR_ISSUE, now=NOW))
        self.assertIsNone(gate.read_pending_repair(conn2))

    def test_claim_is_atomic_and_only_the_restart_path_reclaims(self) -> None:
        gate.record_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        claimed = gate.claim_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        self.assertIsNotNone(claimed)
        token1 = claimed["claim_token"]
        self.assertEqual(gate.read_pending_repair(self.conn)["status"], gate.PENDING_CLAIMED)
        # A second live claim is refused: only one process runs the check.
        self.assertIsNone(gate.claim_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW))
        # The restart path (force) re-claims the verdict-less record of an
        # interrupted check with a fresh token.
        reclaimed = gate.claim_pending_repair(
            self.conn, repair_issue=REPAIR_ISSUE, force=True, now=NOW
        )
        self.assertIsNotNone(reclaimed)
        self.assertNotEqual(reclaimed["claim_token"], token1)
        # Wrong issue / no pending / needs_owner state: no claim.
        self.assertIsNone(gate.claim_pending_repair(self.conn, repair_issue=999, now=NOW))
        gate.clear_pending_repair(self.conn)
        self.assertIsNone(gate.claim_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW))
        gate.record_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        gate.mark_needs_owner(self.conn, now=NOW)
        self.assertIsNone(gate.claim_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW))

    def test_verdict_is_conditional_on_the_claim(self) -> None:
        gate.record_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        claimed = gate.claim_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        # A stale token (another writer re-claimed meanwhile) changes nothing.
        self.assertFalse(
            gate.record_repair_verdict(
                self.conn, claim_token="stale", repair_issue=REPAIR_ISSUE,
                verdict="ok", commit="abc", now=NOW,
            )
        )
        self.assertIsNotNone(gate.read_switch_off_state(self.conn))
        self.assertEqual([e["event"] for e in gate.read_events(self.conn)], [gate.EVENT_SWITCHED_OFF])
        # The current claim records the verdict.
        self.assertTrue(
            gate.record_repair_verdict(
                self.conn, claim_token=claimed["claim_token"], repair_issue=REPAIR_ISSUE,
                verdict="ok", commit="abc", now=NOW,
            )
        )
        # After a verdict no further claim and no second verdict.
        self.assertIsNone(gate.claim_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW))
        self.assertFalse(
            gate.record_repair_verdict(
                self.conn, claim_token=claimed["claim_token"], repair_issue=REPAIR_ISSUE,
                verdict="ok", now=NOW,
            )
        )
        self.assertEqual(
            [e["event"] for e in gate.read_events(self.conn)],
            [gate.EVENT_SWITCHED_OFF, gate.EVENT_SWITCHED_ON],
        )

    def test_verdict_pass_switches_the_gate_on_in_the_same_transaction(self) -> None:
        gate.record_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        claimed = gate.claim_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        self.assertTrue(
            gate.record_repair_verdict(
                self.conn, claim_token=claimed["claim_token"], repair_issue=REPAIR_ISSUE,
                verdict="ok", commit="abc123", now=NOW,
            )
        )
        self.assertIsNone(gate.read_switch_off_state(self.conn))
        events = gate.read_events(self.conn)
        self.assertEqual(events[-1]["event"], gate.EVENT_SWITCHED_ON)
        self.assertEqual(events[-1]["commit"], "abc123")
        pending = gate.read_pending_repair(self.conn)
        self.assertEqual(pending["status"], gate.PENDING_VERDICT)
        self.assertEqual(pending["verdict"], "ok")
        self.assertEqual(pending["report"], {"comment_posted": False, "issue_closed": False})

    def test_verdict_failure_marks_needs_owner_and_keeps_the_gate_off(self) -> None:
        gate.record_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        claimed = gate.claim_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        tails = {TEST_A: "AssertionError: assert 0.5 < 0.02"}
        self.assertTrue(
            gate.record_repair_verdict(
                self.conn, claim_token=claimed["claim_token"], repair_issue=REPAIR_ISSUE,
                verdict=f"{TIMING_SENSITIVE_PREFIX}{TEST_A}", tails=tails, commit="abc", now=NOW,
            )
        )
        state = gate.read_switch_off_state(self.conn)
        self.assertIsNotNone(state)
        self.assertTrue(state["needs_owner"])
        self.assertTrue(gate.is_switched_off(self.conn))
        self.assertEqual([e["event"] for e in gate.read_events(self.conn)], [gate.EVENT_SWITCHED_OFF])
        pending = gate.read_pending_repair(self.conn)
        self.assertEqual(pending["tails"], tails)

    def test_verdict_never_touches_a_state_that_names_another_repair(self) -> None:
        gate.record_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        claimed = gate.claim_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        # Another writer replaced the record's repair issue meanwhile.
        gate.set_repair_issue(self.conn, 999, now=NOW)
        self.assertTrue(
            gate.record_repair_verdict(
                self.conn, claim_token=claimed["claim_token"], repair_issue=REPAIR_ISSUE,
                verdict="ok", now=NOW,
            )
        )
        state = gate.read_switch_off_state(self.conn)
        self.assertIsNotNone(state)
        self.assertEqual(state["repair_issue"], 999)
        self.assertNotIn("needs_owner", state)
        self.assertEqual([e["event"] for e in gate.read_events(self.conn)], [gate.EVENT_SWITCHED_OFF])

    def test_mark_repair_reported_completes_and_removes_the_record(self) -> None:
        gate.record_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        claimed = gate.claim_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        gate.record_repair_verdict(
            self.conn, claim_token=claimed["claim_token"], repair_issue=REPAIR_ISSUE,
            verdict="failed-result", now=NOW,
        )
        # Failure: the comment alone completes the reporting.
        updated = gate.mark_repair_reported(self.conn, repair_issue=REPAIR_ISSUE, comment_posted=True, now=NOW)
        self.assertIsNone(updated)
        self.assertIsNone(gate.read_pending_repair(self.conn))
        # Pass: the close is required too (fresh state; the failure above marked
        # the old one needs_owner).
        gate.clear_switch_off(self.conn)
        persist_state(self.conn)
        gate.record_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        claimed = gate.claim_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        gate.record_repair_verdict(
            self.conn, claim_token=claimed["claim_token"], repair_issue=REPAIR_ISSUE,
            verdict="ok", now=NOW,
        )
        updated = gate.mark_repair_reported(self.conn, repair_issue=REPAIR_ISSUE, comment_posted=True, now=NOW)
        self.assertIsNotNone(updated)
        self.assertIsNotNone(gate.read_pending_repair(self.conn))
        updated = gate.mark_repair_reported(self.conn, repair_issue=REPAIR_ISSUE, issue_closed=True, now=NOW)
        self.assertIsNone(updated)
        self.assertIsNone(gate.read_pending_repair(self.conn))
        # No matching record: None.
        self.assertIsNone(gate.mark_repair_reported(self.conn, repair_issue=REPAIR_ISSUE, now=NOW))

    def test_corrupt_pending_record_reads_as_none(self) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)",
            (gate.PENDING_SETTING_KEY, "{not json", NOW),
        )
        self.conn.commit()
        self.assertIsNone(gate.read_pending_repair(self.conn))
        self.assertNotIn("pending_repair", gate.status(self.db_path))

    def test_concurrent_writers_only_one_pending_record_and_one_verdict(self) -> None:
        conn2 = init_db(self.db_path)
        self.addCleanup(conn2.close)
        results = []
        errors = []
        lock = threading.Lock()

        def record(conn):
            try:
                ok = gate.record_pending_repair(conn, repair_issue=REPAIR_ISSUE, now=NOW)
                with lock:
                    results.append(ok)
            except Exception as exc:  # noqa: BLE001
                with lock:
                    errors.append(exc)

        # One writer per connection: cross-connection races are serialized by
        # BEGIN IMMEDIATE inside the state machine.
        threads = [threading.Thread(target=record, args=(c,)) for c in (self.conn, conn2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(sum(1 for r in results if r), 1)
        self.assertEqual(len(gate.read_events(self.conn)), 1)
        # A second live claim is refused; the restart path force-reclaims. Only
        # the newest token's verdict lands, exactly once.
        c1 = gate.claim_pending_repair(self.conn, repair_issue=REPAIR_ISSUE, now=NOW)
        self.assertIsNone(gate.claim_pending_repair(conn2, repair_issue=REPAIR_ISSUE, now=NOW))
        c2 = gate.claim_pending_repair(conn2, repair_issue=REPAIR_ISSUE, force=True, now=NOW)
        self.assertIsNotNone(c1)
        self.assertIsNotNone(c2)
        self.assertFalse(
            gate.record_repair_verdict(
                self.conn, claim_token=c1["claim_token"], repair_issue=REPAIR_ISSUE,
                verdict="ok", now=NOW,
            )
        )
        self.assertTrue(
            gate.record_repair_verdict(
                conn2, claim_token=c2["claim_token"], repair_issue=REPAIR_ISSUE,
                verdict="ok", now=NOW,
            )
        )
        self.assertEqual(
            [e["event"] for e in gate.read_events(self.conn)],
            [gate.EVENT_SWITCHED_OFF, gate.EVENT_SWITCHED_ON],
        )
        self.assertIsNone(gate.read_switch_off_state(self.conn))


# --------------------------------------------------------------------------- producer


class RepairIssueProducerTests(unittest.TestCase):
    """The part-2 repair-issue producer lands the number the hook consumes (#731)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        conn = init_db(self.db_path)
        self.addCleanup(conn.close)
        self.conn = conn

    def test_no_state_no_issue(self) -> None:
        tracking = FakeTracking()
        self.assertIsNone(gate_repair_issue.produce_repair_issue(self.db_path, tracking, now=NOW))
        self.assertEqual(tracking.opened, [])

    def test_unconfigured_tracking_is_a_noop(self) -> None:
        persist_state(self.conn, repair_issue=None)
        tracking = FakeTracking()
        tracking.configured = False
        self.assertIsNone(gate_repair_issue.produce_repair_issue(self.db_path, tracking, now=NOW))
        self.assertEqual(tracking.opened, [])
        self.assertIsNone(gate.read_switch_off_state(self.conn).get("repair_issue"))

    def test_opens_and_persists_the_repair_issue_once(self) -> None:
        persist_state(self.conn, repair_issue=None, ids=(TEST_A, TEST_B))
        tracking = FakeTracking()
        record = gate_repair_issue.produce_repair_issue(self.db_path, tracking, now=NOW)
        self.assertIsNotNone(record)
        number = record["repair_issue"]
        self.assertEqual(number, tracking.opened[0][0])
        self.assertIn(gate_repair_issue.TITLE_PREFIX, tracking.opened[0][1])
        self.assertIn(TEST_A, gate_repair_issue.repair_issue_body(record))
        # Persisted in the state, so the adoption hook can match its merge.
        self.assertEqual(gate.read_switch_off_state(self.conn)["repair_issue"], number)
        # Idempotent: a second run reuses the recorded number, opens nothing new.
        again = gate_repair_issue.produce_repair_issue(self.db_path, tracking, now=NOW)
        self.assertEqual(again["repair_issue"], number)
        self.assertEqual(len(tracking.opened), 1)


# --------------------------------------------------------------------------- hook


def make_repo_with_origin(root: Path) -> tuple[Path, Path]:
    origin = root / "origin.git"
    repo = root / "repo"
    git(root, "init", "--bare", "-q", str(origin))
    git(root, "init", "-q", "-b", "main", str(repo))
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_app.py").write_text(
        "import unittest\n\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(True)\n",
        encoding="utf-8",
    )
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "base")
    git(repo, "remote", "add", "origin", str(origin))
    git(repo, "push", "-q", "-u", "origin", "main")
    return repo, origin


class MergeHookTests(unittest.TestCase):
    """The adoption-side hook: record pending, claim, check once, report (#731)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.repo, self.origin = make_repo_with_origin(root)
        self.head_sha = git(self.repo, "rev-parse", "HEAD").strip()
        self.db_path = str(root / "agent.db")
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
            lock_path=str(root / "adoption.lock"),
            github_work_tracking=self.github,
        )
        self.addCleanup(self.service.close)
        self.experiment = self.experiment_service.create_experiment("Repair the timing blocker")
        self.elog = self.experiment_service.get_experiment_logger(self.experiment.id)
        self.work_ref = GitHubWorkRef(
            issue_number=REPAIR_ISSUE, issue_title="repair", branch_name="nexus/731-repair",
        )

    def _persist_state(self, *, repair_issue: int | None = REPAIR_ISSUE) -> dict:
        conn = init_db(self.db_path)
        try:
            return persist_state(conn, repair_issue=repair_issue)
        finally:
            conn.close()

    def _state(self) -> dict | None:
        conn = init_db(self.db_path)
        try:
            return gate.read_switch_off_state(conn)
        finally:
            conn.close()

    def _pending(self) -> dict | None:
        conn = init_db(self.db_path)
        try:
            return gate.read_pending_repair(conn)
        finally:
            conn.close()

    def _events(self, event: str) -> list[dict]:
        path = Path(self.elog.path)
        entries = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line
        ]
        return [entry for entry in entries if entry.get("event") == event]

    def _merge(self, issue_number: int = REPAIR_ISSUE, merged_sha: str | None = None) -> None:
        ref = GitHubWorkRef(
            issue_number=issue_number, issue_title="repair", branch_name=f"nexus/{issue_number}-x",
        )
        self.service._gate_self_repair_after_merge(
            ref, self.experiment.id, merged_sha or self.head_sha, self.elog
        )

    def _patched_check(self, result, tail_text: str | None = None, seen: dict | None = None, side_effect: BaseException | None = None):
        def fake(repo, tests, drift_ms=50, *, tails=None, **kwargs):
            if side_effect is not None:
                raise side_effect
            if seen is not None:
                seen["repo"] = str(repo)
                seen["head"] = subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True,
                ).stdout.strip()
                seen["kwargs"] = kwargs
            if tails is not None and tail_text is not None:
                for test in tests:
                    tails[test] = tail_text
            return result
        return patch("modules.timing_check.run_timing_check", side_effect=fake)

    # ------------------------------------------------------------- required tests

    def test_passing_main_check_switches_gate_on_closes_issue_and_clears_state(self) -> None:
        self._persist_state()
        with self._patched_check("ok") as check:
            self._merge()
            # A second merge of the same issue must not rerun or re-report.
            self._merge()
        check.assert_called_once()
        args, kwargs = check.call_args
        # The stored test ids, the verification drift env, and the drift canary.
        self.assertEqual(list(args[1]), [TEST_A])
        self.assertIs(kwargs["require_active_drift"], True)
        self.assertIn(CLOCK_DRIFT_ENV, kwargs["env"])
        self.assertIn("AGENT_API_KEY", kwargs["env"])
        self.assertNotIn("GITHUB_TOKEN", kwargs["env"])
        # The gate is on again: state cleared, switch-on logged, pending gone.
        self.assertIsNone(self._state())
        self.assertIsNone(self._pending())
        conn = init_db(self.db_path)
        try:
            events = [e["event"] for e in gate.read_events(conn)]
        finally:
            conn.close()
        self.assertEqual(events, [gate.EVENT_SWITCHED_OFF, gate.EVENT_SWITCHED_ON])
        self.assertEqual(len(self._events("gate_switched_on")), 1)
        # Exactly one result comment on the repair issue, and it is closed.
        self.assertEqual(len(self.github.comments), 1)
        number, body = self.github.comments[0]
        self.assertEqual(number, REPAIR_ISSUE)
        self.assertIn("passed", body)
        self.assertIn(str(REPAIR_ISSUE), body)
        self.assertIn("nexus-gate-repair-result", body)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        # status reflects the switch-on.
        info = gate.status(self.db_path)
        self.assertFalse(info["switched_off"])
        self.assertEqual(info["events"][-1]["event"], gate.EVENT_SWITCHED_ON)
        self.assertNotIn("pending_repair", info)

    def test_failing_main_check_keeps_gate_off_posts_one_comment_and_never_repeats(self) -> None:
        self._persist_state()
        tail = "AssertionError: assert 0.5 < 0.02\nE assert 0.5 < 0.02"
        result = f"{TIMING_SENSITIVE_PREFIX}{TEST_A}"
        with self._patched_check(result, tail) as check:
            self._merge()
            # Another merge of the repair issue: no second check, no second comment.
            self._merge()
        self.assertEqual(check.call_count, 1)
        state = self._state()
        self.assertIsNotNone(state)
        self.assertTrue(state["needs_owner"])
        self.assertTrue(gate.is_switched_off_at(self.db_path))
        self.assertIsNone(self._pending())  # reporting completed, record removed
        self.assertEqual(len(self.github.comments), 1)
        number, body = self.github.comments[0]
        self.assertEqual(number, REPAIR_ISSUE)
        self.assertIn(tail, body)
        self.assertIn("needs_owner", body)
        self.assertIn("nexus-gate-repair-result", body)
        self.assertEqual(self.github.closed, [])
        self.assertEqual(len(self._events("gate_repair_check_failed")), 1)
        self.assertEqual(self._events("gate_switched_on"), [])
        conn = init_db(self.db_path)
        try:
            self.assertEqual([e["event"] for e in gate.read_events(conn)], [gate.EVENT_SWITCHED_OFF])
        finally:
            conn.close()
        info = gate.status(self.db_path)
        self.assertTrue(info["switched_off"])
        self.assertTrue(info["needs_owner"])

    def test_check_error_without_verdict_is_a_failure_too(self) -> None:
        self._persist_state()
        with self._patched_check("error: pytest crashed") as check:
            self._merge()
            self._merge()
        self.assertEqual(check.call_count, 1)
        self.assertTrue(self._state()["needs_owner"])
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [])

    def test_merge_of_an_unrelated_issue_changes_nothing(self) -> None:
        self._persist_state()
        with self._patched_check("ok") as check:
            self._merge(issue_number=999)
        check.assert_not_called()
        state = self._state()
        self.assertIsNotNone(state)
        self.assertNotIn("needs_owner", state)
        self.assertEqual(state["repair_issue"], REPAIR_ISSUE)
        self.assertIsNone(self._pending())
        self.assertEqual(self.github.comments, [])
        self.assertEqual(self.github.closed, [])
        conn = init_db(self.db_path)
        try:
            self.assertEqual([e["event"] for e in gate.read_events(conn)], [gate.EVENT_SWITCHED_OFF])
        finally:
            conn.close()

    def test_merge_without_repair_issue_in_state_does_nothing(self) -> None:
        self._persist_state(repair_issue=None)
        with self._patched_check("ok") as check:
            self._merge()
        check.assert_not_called()
        self.assertIsNotNone(self._state())
        self.assertEqual(self.github.comments, [])

    def test_no_gate_off_nothing_happens(self) -> None:
        with self._patched_check("ok") as check:
            self._merge()
        check.assert_not_called()
        self.assertIsNone(self._state())
        self.assertIsNone(self._pending())
        self.assertEqual(self.github.comments, [])
        self.assertEqual(self.github.closed, [])
        self.assertEqual(self._events("gate_switched_on"), [])

    def test_unreadable_state_does_nothing_and_never_raises(self) -> None:
        with patch.object(gate, "read_switch_off_state", side_effect=sqlite3.OperationalError("locked")):
            self._merge()  # must not raise
        self.assertEqual(self.github.comments, [])

    def test_state_survives_a_restart_and_reconcile_finishes_an_interrupted_check(self) -> None:
        self._persist_state()
        # The merge evidence is persisted before any processing.
        self.service._gate_self_repair_record_merge(self.work_ref, self.experiment.id, self.head_sha)
        pending = self._pending()
        self.assertIsNotNone(pending)
        self.assertEqual(pending["status"], gate.PENDING_PENDING)
        # The check is interrupted (the process dies mid-check): no verdict.
        # Stamp the claim with a dead owner token - after a real process restart
        # the old pid is gone, so the restart reconcile may force-reclaim the
        # verdict-less claim (#882: the database decides from owner liveness,
        # not from a lock-holding caller assertion).
        self.service._gate_repair_owner = dead_owner_token()
        with self._patched_check("ok", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self._merge()
        pending = self._pending()
        self.assertEqual(pending["status"], gate.PENDING_CLAIMED)
        self.assertNotIn("verdict", pending)
        self.assertIsNotNone(self._state())
        self.assertNotIn("needs_owner", self._state())
        # Restart: a new service on the same database reconciles via recover_after_restart.
        self.service.close()
        self.experiment_service.close()
        self.experiment_service = ExperimentService(
            db_path=self.db_path, repo_root=str(self.repo),
            worktrees_root=str(Path(self.tmp.name) / "worktrees2"),
            test_python_executable=sys.executable,
            experiment_log_dir=str(Path(self.tmp.name) / "logs2"), max_repair_iterations=1,
            worker_factory=lambda _: MagicMock(), plan_worker_factory=lambda _: None,
        )
        self.addCleanup(self.experiment_service.close)
        self.service = ExperimentAdoptionService(
            experiment_service=self.experiment_service,
            db_path=self.db_path,
            repo_root=str(self.repo),
            worktrees_root=str(Path(self.tmp.name) / "worktrees2"),
            lock_path=str(Path(self.tmp.name) / "adoption2.lock"),
            github_work_tracking=self.github,
        )
        self.addCleanup(self.service.close)
        # State and pending record survived the restart.
        self.assertIsNotNone(self._state())
        self.assertEqual(self._state()["repair_issue"], REPAIR_ISSUE)
        self.assertIsNotNone(self._pending())
        with self._patched_check("ok") as check:
            self.service.recover_after_restart()
            thread = self.service._threads.get("gate-repair")
            self.assertIsNotNone(thread)
            thread.join(timeout=30)
        check.assert_called_once()  # rerun once after the interruption, then done
        self.assertIsNone(self._state())
        self.assertIsNone(self._pending())
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        conn = init_db(self.db_path)
        try:
            self.assertEqual(
                [e["event"] for e in gate.read_events(conn)],
                [gate.EVENT_SWITCHED_OFF, gate.EVENT_SWITCHED_ON],
            )
        finally:
            conn.close()

    # ------------------------------------------------------------- review findings

    def test_check_runs_on_the_fetched_new_main_tip_never_the_presquash_head(self) -> None:
        self._persist_state()
        # main moves on origin after the merge...
        clone = Path(self.tmp.name) / "other"
        git(Path(self.tmp.name), "clone", "-q", str(self.origin), str(clone))
        git(clone, "config", "user.email", "test@example.com")
        git(clone, "config", "user.name", "Test")
        git(clone, "checkout", "-q", "-B", "main", "origin/main")
        (clone / "tests").mkdir(exist_ok=True)
        (clone / "tests" / "test_app.py").write_text(
            "import unittest\n\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(True)\n    def test_two(self):\n        self.assertTrue(True)\n",
            encoding="utf-8",
        )
        git(clone, "add", ".")
        git(clone, "commit", "-q", "-m", "later change")
        git(clone, "push", "-q", "origin", "main")
        new_tip = git(clone, "rev-parse", "HEAD").strip()
        # ...and the merge response omitted its SHA, so the pre-squash PR head
        # (a local branch commit that never reached main) is passed instead.
        git(self.repo, "checkout", "-q", "-b", "pr-head")
        (self.repo / "pr.txt").write_text("x\n", encoding="utf-8")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-q", "-m", "pr head")
        pr_head = git(self.repo, "rev-parse", "HEAD").strip()
        git(self.repo, "checkout", "-q", "main")
        seen: dict = {}
        with self._patched_check("ok", seen=seen):
            self._merge(merged_sha=pr_head)
        self.assertEqual(seen["head"], new_tip)
        self.assertNotEqual(seen["head"], pr_head)

    def test_unavailable_main_is_an_infra_failure_not_a_needs_owner_verdict(self) -> None:
        self._persist_state()
        git(self.repo, "remote", "remove", "origin")  # fetch will fail
        with self._patched_check("ok") as check:
            self._merge()
        check.assert_not_called()
        state = self._state()
        self.assertIsNotNone(state)
        self.assertNotIn("needs_owner", state)
        self.assertEqual(self._pending()["status"], gate.PENDING_CLAIMED)
        self.assertEqual(self.github.comments, [])
        self.assertEqual(self.github.closed, [])
        self.assertEqual(len(self._events("gate_repair_check_infra")), 1)
        self.assertEqual(len(self._events("gate_repair_check_failed")), 0)
        # Once the remote is back, the reconcile finishes the verification.
        git(self.repo, "remote", "add", "origin", str(self.origin))
        with self._patched_check("ok") as check:
            self.service._reconcile_gate_repair()
        check.assert_called_once()
        self.assertIsNone(self._state())
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])

    def test_unavailable_checkout_is_an_infra_failure_not_a_verdict(self) -> None:
        self._persist_state()
        with patch.object(
            self.service, "_resolve_main_merge_commit", return_value="0" * 40
        ), self._patched_check("ok") as check:
            self._merge()
        check.assert_not_called()
        self.assertEqual(self._pending()["status"], gate.PENDING_CLAIMED)
        self.assertNotIn("needs_owner", self._state())
        self.assertEqual(self.github.comments, [])

    def test_cleanup_failure_does_not_override_the_verdict(self) -> None:
        self._persist_state()
        real_run = subprocess.run

        def flaky_run(args, **kwargs):
            if list(args[:2]) == ["git", "worktree"] and "remove" in args:
                raise subprocess.TimeoutExpired(cmd=args, timeout=1)
            return real_run(args, **kwargs)

        with patch("subprocess.run", side_effect=flaky_run), self._patched_check("ok") as check:
            self._merge()
        check.assert_called_once()
        # The verdict survived the cleanup failure: gate on, reported, closed.
        self.assertIsNone(self._state())
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        conn = init_db(self.db_path)
        try:
            self.assertEqual(
                [e["event"] for e in gate.read_events(conn)],
                [gate.EVENT_SWITCHED_OFF, gate.EVENT_SWITCHED_ON],
            )
        finally:
            conn.close()

    def test_failed_comment_is_retried_on_reconcile_without_rerunning_the_check(self) -> None:
        self._persist_state()
        self.github.fail_comment = True
        with self._patched_check("ok") as check:
            self._merge()
            # The verdict is durable, the reporting is not: pending stays.
            pending = self._pending()
            self.assertIsNotNone(pending)
            self.assertEqual(pending["status"], gate.PENDING_VERDICT)
            self.assertEqual(pending["report"], {"comment_posted": False, "issue_closed": False})
            self.assertIsNone(self._state())  # gate already on
            self.assertEqual(self.github.comments, [])
            # A reconcile (restart) retries the reporting only.
            self.github.fail_comment = False
            self.service._reconcile_gate_repair()
        check.assert_called_once()
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        self.assertIsNone(self._pending())

    def test_ambiguous_comment_response_is_reconciled_by_the_marker(self) -> None:
        self._persist_state()
        self.github.comment_accepted_but_raise = True
        with self._patched_check(f"{TIMING_SENSITIVE_PREFIX}{TEST_A}", "tail-text") as check:
            self._merge()
            # The POST was accepted but the response was lost: the marker lookup
            # reconciles it, so the record is complete and no second comment.
            self.assertIsNone(self._pending())
            self.service._reconcile_gate_repair()
        check.assert_called_once()
        self.assertEqual(len(self.github.comments), 1)
        self.assertIn("tail-text", self.github.comments[0][1])

    def test_failed_close_on_pass_is_retried_without_rerunning_the_check(self) -> None:
        self._persist_state()
        self.github.fail_close = True
        with self._patched_check("ok") as check:
            self._merge()
            pending = self._pending()
            self.assertIsNotNone(pending)
            self.assertTrue(pending["report"]["comment_posted"])
            self.assertFalse(pending["report"]["issue_closed"])
            self.assertIsNone(self._state())
            self.github.fail_close = False
            self.service._reconcile_gate_repair()
        check.assert_called_once()
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        self.assertIsNone(self._pending())

    def test_concurrent_hook_calls_run_the_check_once(self) -> None:
        self._persist_state()
        with self._patched_check("ok") as check:
            threads = [threading.Thread(target=self._merge) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(check.call_count, 1)
        self.assertEqual(len(self.github.comments), 1)
        self.assertEqual(self.github.closed, [REPAIR_ISSUE])
        self.assertIsNone(self._state())
        self.assertIsNone(self._pending())

    def test_issue_close_is_deferred_for_the_active_repair_issue(self) -> None:
        self._persist_state()
        self.assertTrue(self.service._gate_repair_defers_issue_close(REPAIR_ISSUE))
        self.assertFalse(self.service._gate_repair_defers_issue_close(999))
        conn = init_db(self.db_path)
        try:
            gate.mark_needs_owner(conn, now=NOW)
        finally:
            conn.close()
        # After needs_owner the deferral is gone (the issue stays open for the
        # owner comment, closed by nobody automatically).
        self.assertFalse(self.service._gate_repair_defers_issue_close(REPAIR_ISSUE))


# --------------------------------------------------------------------------- deferral


class ClosureDeferralTests(unittest.TestCase):
    """Fixes/Closes/_close_completed_issue defer the active repair issue (#731)."""

    def setUp(self) -> None:
        from tests.test_github_work_tracking import FakeGitHub

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "nexus.db")
        self.fake = FakeGitHub()
        self.service = GitHubWorkTrackingService(
            db_path=self.db_path,
            repo_root=self.tmp.name,
            repository="tire0011/agent-lab",
            transport=self.fake,
        )
        self.addCleanup(self.service.close)

    def _persist(self, *, repair_issue: int | None = 42, needs_owner: bool = False) -> None:
        conn = init_db(self.db_path)
        try:
            persist_state(conn, repair_issue=repair_issue)
            if needs_owner:
                gate.mark_needs_owner(conn, now=NOW)
        finally:
            conn.close()

    def _ref(self, experiment_id: str = "exp-defer") -> GitHubWorkRef:
        source = SimpleNamespace(
            source_type="issue", source_id="42",
            title="GitHub lifecycle", content="GitHub Issue #42: GitHub lifecycle",
        )
        ref = self.service.bind_experiment(self.service.ensure_for_source(source), experiment_id)
        return self.service.ensure_pull_request(ref, title="Implement", body="Refs #42")

    def test_merge_of_the_repair_issue_neither_closes_nor_says_closes(self) -> None:
        self._persist(repair_issue=42)
        self.assertEqual(self.service._deferred_repair_issue(), 42)
        ref = self._ref()
        sha = self.service.merge_and_complete(ref, expected_head_sha="head-sha")
        self.assertEqual(sha, "merged-sha")
        # No "Closes #42" in the merge commit message...
        merge_calls = [c for c in self.fake.calls if c[0] == "PUT" and c[1].endswith("/merge")]
        self.assertEqual(len(merge_calls), 1)
        commit_message = (merge_calls[0][2] or {}).get("commit_message") or ""
        self.assertNotIn("Closes #42", commit_message)
        # ...and no issue close at all: the issue stays open for the verification.
        self.assertEqual(self.fake.issues[42]["state"], "open")
        close_calls = [
            c for c in self.fake.calls
            if c[0] == "PATCH" and "/issues/42" in c[1] and (c[2] or {}).get("state") == "closed"
        ]
        self.assertEqual(close_calls, [])

    def test_merge_of_another_issue_still_closes_normally(self) -> None:
        self._persist(repair_issue=42)
        source = SimpleNamespace(
            source_type="issue", source_id="43",
            title="Other work", content="GitHub Issue #43: other",
        )
        self.fake.issues[43] = {"number": 43, "title": "Other work", "state": "open"}
        ref = self.service.bind_experiment(self.service.ensure_for_source(source), "exp-other")
        ref = self.service.ensure_pull_request(ref, title="Other", body="Fixes #43")
        self.service.merge_and_complete(ref, expected_head_sha="head-sha")
        self.assertEqual(self.fake.issues[43]["state"], "closed")
        merge_calls = [c for c in self.fake.calls if c[0] == "PUT" and c[1].endswith("/merge")]
        self.assertIn("Closes #43", (merge_calls[0][2] or {}).get("commit_message") or "")

    def test_without_a_gate_off_or_after_needs_owner_closure_is_not_deferred(self) -> None:
        # No gate off at all.
        self.assertIsNone(self.service._deferred_repair_issue())
        ref = self._ref("exp-plain")
        self.service.merge_and_complete(ref, expected_head_sha="head-sha")
        self.assertEqual(self.fake.issues[42]["state"], "closed")
        # needs_owner: the deferral is gone, the owner handles the issue.
        self.fake.issues[42]["state"] = "open"
        self._persist(repair_issue=42, needs_owner=True)
        self.assertIsNone(self.service._deferred_repair_issue())


# --------------------------------------------------------------------------- e2e


class RecordingTransport:
    """Wraps the fixture's GitHub transport; records comments and closes."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.comments: list[tuple[int, str]] = []
        self.closed: list[int] = []

    def __call__(self, method, path, payload):
        if method == "POST" and path.endswith("/comments"):
            number = int(path.split("/issues/", 1)[1].split("/", 1)[0])
            self.comments.append((number, str((payload or {}).get("body", ""))))
            return {"id": len(self.comments)}
        if method == "GET" and "/comments?" in path:
            number = int(path.split("/issues/", 1)[1].split("/", 1)[0])
            return [
                {"id": i, "body": body}
                for i, (n, body) in enumerate(self.comments, 1)
                if n == number
            ][::-1]
        if method == "PATCH" and "/issues/" in path:
            self.closed.append(int(path.split("/issues/", 1)[1].split("/", 1)[0]))
        return self.inner(method, path, payload)


class EndToEndPipelineTests(unittest.TestCase):
    """The full adoption pipeline: a merge of the repair issue re-checks the gate."""

    def setUp(self) -> None:
        from tests.test_experiment_adoption_service import AdoptionRepoFixture, _wait_for_thread

        self._wait_for_thread = _wait_for_thread
        self.fx = AdoptionRepoFixture()
        self.addCleanup(self.fx.close)
        self.recorder = RecordingTransport(self.fx.github_api)
        self.fx.github_seed_tracking._transport = self.recorder
        self.repair_issue = 42  # the first issue the fixture's transport opens

    def _persist_state(self) -> None:
        conn = init_db(self.fx.db_path)
        try:
            persist_state(conn, repair_issue=self.repair_issue)
        finally:
            conn.close()

    def _run_adoption(self, experiment_id: str, check_result: str, tail: str | None = None, seen: dict | None = None):
        def fake(repo, tests, drift_ms=50, *, tails=None, **kwargs):
            if seen is not None:
                seen["head"] = subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True,
                ).stdout.strip()
            if tails is not None and tail is not None:
                for test in tests:
                    tails[test] = tail
            return check_result
        with patch("modules.timing_check.run_timing_check", side_effect=fake) as check:
            started = self.fx.adoption_service.start_adoption(experiment_id)
            self.assertIn(started.status, {"queued", "adopting"})
            adoption = self.fx.wait_terminal(experiment_id)
            # The hook runs inside the adoption thread before it returns.
            self._wait_for_thread(self.fx.adoption_service, experiment_id, timeout=30)
        return adoption, check

    def test_merge_of_the_repair_issue_runs_the_check_once_and_switches_the_gate_on(self) -> None:
        from tests.test_experiment_adoption_service import STATUS_ADOPTED

        self._persist_state()
        experiment_id = "d" * 32
        self.fx.create_experiment(experiment_id=experiment_id, changed_files=["app.py"])
        seen: dict = {}
        adoption, check = self._run_adoption(experiment_id, "ok", seen=seen)
        self.assertEqual(adoption.status, STATUS_ADOPTED, adoption.reason)
        # The timing check ran exactly once, with the stored test ids and the
        # drift canary, on the fetched new main (the merge commit on origin).
        check.assert_called_once()
        args, kwargs = check.call_args
        self.assertEqual(list(args[1]), [TEST_A])
        self.assertIs(kwargs["require_active_drift"], True)
        new_main = subprocess.run(
            ["git", "rev-parse", "FETCH_HEAD"], cwd=str(self.fx.repo),
            capture_output=True, text=True,
        ).stdout.strip()
        self.assertEqual(seen["head"], new_main)
        self.assertEqual(self.fx.github_api.refs["main"], new_main)
        # The gate is switched on and the state and pending record are cleared.
        conn = init_db(self.fx.db_path)
        try:
            self.assertIsNone(gate.read_switch_off_state(conn))
            self.assertIsNone(gate.read_pending_repair(conn))
            events = [e["event"] for e in gate.read_events(conn)]
        finally:
            conn.close()
        self.assertEqual(events, [gate.EVENT_SWITCHED_OFF, gate.EVENT_SWITCHED_ON])
        # Exactly one gate-result comment on the repair issue, and it is closed
        # by the hook - not by the merge's Fixes/Closes.
        gate_comments = [
            body for number, body in self.recorder.comments
            if number == self.repair_issue and "nexus-gate-repair-result" in body
        ]
        self.assertEqual(len(gate_comments), 1)
        self.assertIn("passed", gate_comments[0])
        self.assertIn(self.repair_issue, self.recorder.closed)
        self.assertEqual(self.fx.github_api.issues[self.repair_issue]["state"], "closed")
        # The deferral was active during the merge: the PR body says Refs, the
        # merge commit message says no Closes, and no close happened before the
        # hook's own close (exactly one PATCH close in total).
        pr_bodies = [
            (c[2] or {}).get("body", "") for c in self.fx.github_api.calls
            if c[0] in {"POST", "PATCH"} and "/pulls" in c[1]
        ]
        self.assertTrue(any("Refs #42" in b for b in pr_bodies))
        self.assertFalse(any("Fixes #42" in b for b in pr_bodies))
        merge_calls = [c for c in self.fx.github_api.calls if c[0] == "PUT" and c[1].endswith("/merge")]
        self.assertEqual(len(merge_calls), 1)
        self.assertNotIn("Closes #42", (merge_calls[0][2] or {}).get("commit_message") or "")
        close_patches = [
            c for c in self.fx.github_api.calls
            if c[0] == "PATCH" and f"/issues/{self.repair_issue}" in c[1]
            and (c[2] or {}).get("state") == "closed"
        ]
        self.assertEqual(len(close_patches), 1)
        # The switch-on is in the experiment log and in /status.
        elog = self.fx.experiment_service.get_experiment_logger(experiment_id)
        entries = [
            json.loads(line) for line in Path(elog.path).read_text(encoding="utf-8").splitlines() if line
        ]
        self.assertEqual(
            [e["event"] for e in entries if e.get("event") == "gate_switched_on"],
            ["gate_switched_on"],
        )
        info = gate.status(self.fx.db_path)
        self.assertFalse(info["switched_off"])
        self.assertEqual(info["events"][-1]["event"], gate.EVENT_SWITCHED_ON)

    def test_merge_of_the_repair_issue_with_a_failing_check_keeps_the_gate_off(self) -> None:
        from tests.test_experiment_adoption_service import STATUS_ADOPTED

        self._persist_state()
        experiment_id = "e" * 32
        self.fx.create_experiment(experiment_id=experiment_id, changed_files=["app.py"])
        tail = "AssertionError: assert 0.5 < 0.02"
        result = f"{TIMING_SENSITIVE_PREFIX}{TEST_A}"
        adoption, check = self._run_adoption(experiment_id, result, tail)
        # The adoption itself is not broken by the gate check.
        self.assertEqual(adoption.status, STATUS_ADOPTED, adoption.reason)
        check.assert_called_once()
        conn = init_db(self.fx.db_path)
        try:
            state = gate.read_switch_off_state(conn)
            self.assertIsNotNone(state)
            self.assertTrue(state["needs_owner"])
            self.assertIsNone(gate.read_pending_repair(conn))
            self.assertEqual([e["event"] for e in gate.read_events(conn)], [gate.EVENT_SWITCHED_OFF])
        finally:
            conn.close()
        gate_comments = [
            body for number, body in self.recorder.comments
            if number == self.repair_issue and "nexus-gate-repair-result" in body
        ]
        self.assertEqual(len(gate_comments), 1)
        self.assertIn(tail, gate_comments[0])
        self.assertIn("needs_owner", gate_comments[0])
        # The issue was never closed (deferral held, failure does not close).
        self.assertNotIn(self.repair_issue, self.recorder.closed)
        self.assertEqual(self.fx.github_api.issues[self.repair_issue]["state"], "open")
        # Another merge of the same issue posts no second gate comment.
        ref = self.fx.github_seed_tracking.for_experiment(experiment_id)
        with patch("modules.timing_check.run_timing_check") as check2:
            self.fx.adoption_service._gate_self_repair_after_merge(
                ref, experiment_id, "f" * 40,
                self.fx.experiment_service.get_experiment_logger(experiment_id),
            )
        check2.assert_not_called()
        gate_comments_after = [
            body for number, body in self.recorder.comments
            if number == self.repair_issue and "nexus-gate-repair-result" in body
        ]
        self.assertEqual(len(gate_comments_after), 1)


if __name__ == "__main__":
    unittest.main()
