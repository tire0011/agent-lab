"""#731 (part 3 of the gate self-repair): switch the gate back on when its repair
issue is merged - verified once on the new main, no loop.

When the adoption path merges the experiment whose issue number equals the
stored ``repair_issue`` of the persisted switch-off state (#851/#852), the
timing check runs exactly once on the new ``main`` with the stored test ids in
the verification drift environment. A pass switches the gate on (logged
``gate_switched_on``, visible in ``status``), closes the repair issue with the
result and clears the state. A failure keeps the gate off, posts exactly one
owner comment with the failure tails, and marks the state ``needs_owner`` so
no further automatic switch-on is tried for that issue. Merges of other issues
and runs without a gate-off state do nothing, and the state survives a
restart.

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
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules import gate_self_repair as gate
from modules.experiment_adoption_service import ExperimentAdoptionService
from modules.experiment_service import ExperimentService
from modules.github_work_tracking import GitHubWorkRef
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


class GateStateTests(unittest.TestCase):
    """The #731 state extensions of modules/gate_self_repair.py."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        self.conn = init_db(self.db_path)
        self.addCleanup(self.conn.close)

    def _persist(self) -> dict:
        return gate.persist_switch_off(
            self.conn,
            gate.BlockerDetection(True, sig(TEST_A), ("e3", "e2", "e1"), ("failed",) * 3),
            now=NOW,
        )

    def test_set_repair_issue_and_stored_test_ids(self) -> None:
        self._persist()
        record = gate.set_repair_issue(self.conn, REPAIR_ISSUE, now=NOW)
        self.assertEqual(record["repair_issue"], REPAIR_ISSUE)
        # The stored test ids are recovered from the signature.
        self.assertEqual(gate.stored_test_ids(record), [TEST_A])
        # ...and a multi-id signature keeps every id.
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
        gate.set_repair_issue(self.conn, REPAIR_ISSUE, now=NOW)
        removed = gate.switch_on(self.conn, now="2026-11-30T13:00:00+00:00", repair_issue=REPAIR_ISSUE)
        self.assertTrue(removed)
        self.assertIsNone(gate.read_switch_off_state(self.conn))
        self.assertFalse(gate.is_switched_off(self.conn))
        events = gate.read_events(self.conn)
        self.assertEqual([e["event"] for e in events], [gate.EVENT_SWITCHED_OFF, gate.EVENT_SWITCHED_ON])
        self.assertEqual(events[-1]["repair_issue"], REPAIR_ISSUE)
        # Switching on with no state off removes nothing and still logs.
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
        # Without a state there is nothing to mark.
        gate.clear_switch_off(self.conn)
        self.assertIsNone(gate.mark_needs_owner(self.conn, now=NOW))

    def test_status_exposes_switch_events_also_after_switch_on(self) -> None:
        self._persist()
        gate.set_repair_issue(self.conn, REPAIR_ISSUE, now=NOW)
        info = gate.status(self.db_path)
        self.assertTrue(info["switched_off"])
        self.assertEqual(info["repair_issue"], REPAIR_ISSUE)
        self.assertEqual([e["event"] for e in info["events"]], [gate.EVENT_SWITCHED_OFF])
        gate.mark_needs_owner(self.conn, now=NOW)
        info = gate.status(self.db_path)
        self.assertTrue(info["switched_off"])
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
        # The switch-off state itself is unaffected.
        self.assertTrue(gate.is_switched_off(self.conn))


class MergeHookTests(unittest.TestCase):
    """The adoption-side hook: _gate_self_repair_after_merge (#731)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.repo = root / "repo"
        self.repo.mkdir()
        git(self.repo, "init", "-q", "-b", "main")
        git(self.repo, "config", "user.email", "test@example.com")
        git(self.repo, "config", "user.name", "Test")
        (self.repo / "tests").mkdir()
        (self.repo / "tests" / "test_app.py").write_text(
            "import unittest\n\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertTrue(True)\n",
            encoding="utf-8",
        )
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-q", "-m", "base")
        self.head_sha = git(self.repo, "rev-parse", "HEAD").strip()
        self.db_path = str(root / "agent.db")
        self.experiment_service = ExperimentService(
            db_path=self.db_path, repo_root=str(self.repo),
            worktrees_root=str(root / "worktrees"), test_python_executable=sys.executable,
            experiment_log_dir=str(root / "logs"), max_repair_iterations=1,
            worker_factory=lambda _: MagicMock(), plan_worker_factory=lambda _: None,
        )
        self.addCleanup(self.experiment_service.close)
        self.github = MagicMock()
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
            record = gate.persist_switch_off(
                conn,
                gate.BlockerDetection(True, sig(TEST_A), ("e3", "e2", "e1"), ("failed",) * 3),
                now=NOW,
            )
            if repair_issue is not None:
                record = gate.set_repair_issue(conn, repair_issue, now=NOW)
            return record
        finally:
            conn.close()

    def _state(self) -> dict | None:
        conn = init_db(self.db_path)
        try:
            return gate.read_switch_off_state(conn)
        finally:
            conn.close()

    def _events(self, event: str) -> list[dict]:
        path = Path(self.experiment_service.get_experiment_logger(self.experiment.id).path)
        entries = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line
        ]
        return [entry for entry in entries if entry.get("event") == event]

    def _merge(self, issue_number: int = REPAIR_ISSUE) -> None:
        ref = GitHubWorkRef(
            issue_number=issue_number, issue_title="repair", branch_name=f"nexus/{issue_number}-x",
        )
        self.service._gate_self_repair_after_merge(ref, self.experiment.id, self.head_sha, self.elog)

    def _patched_check(self, result, tail_text: str | None = None):
        def fake(repo, tests, drift_ms=50, *, tails=None, **kwargs):
            if tails is not None and tail_text is not None:
                for test in tests:
                    tails[test] = tail_text
            return result
        return patch("modules.timing_check.run_timing_check", side_effect=fake)

    def test_passing_main_check_switches_gate_on_and_closes_the_repair_issue(self) -> None:
        self._persist_state()
        with self._patched_check("ok") as check:
            self._merge()
        check.assert_called_once()
        # The stored test ids and the verification drift env are used.
        _, kwargs = check.call_args
        self.assertEqual(list(check.call_args[0][1]), [TEST_A])
        # The verification env (isolated, test API key) plus the drift fixture.
        self.assertIn(CLOCK_DRIFT_ENV, kwargs["env"])
        self.assertIn("AGENT_API_KEY", kwargs["env"])
        self.assertNotIn("GITHUB_TOKEN", kwargs["env"])
        # The gate is on again: state cleared, switch-on logged.
        self.assertIsNone(self._state())
        conn = init_db(self.db_path)
        try:
            events = [e["event"] for e in gate.read_events(conn)]
        finally:
            conn.close()
        self.assertEqual(events, [gate.EVENT_SWITCHED_OFF, gate.EVENT_SWITCHED_ON])
        self.assertEqual(len(self._events("gate_switched_on")), 1)
        # The repair issue is closed with the result.
        self.github.comment.assert_called_once()
        number, body = self.github.comment.call_args[0]
        self.assertEqual(number, REPAIR_ISSUE)
        self.assertIn("passed", body)
        self.assertIn(str(REPAIR_ISSUE), body)
        self.github.close_issue.assert_called_once_with(REPAIR_ISSUE)
        # status reflects the switch-on.
        info = gate.status(self.db_path)
        self.assertFalse(info["switched_off"])
        self.assertEqual(info["events"][-1]["event"], gate.EVENT_SWITCHED_ON)

    def test_check_runs_on_the_new_main_commit(self) -> None:
        self._persist_state()
        seen: dict[str, str] = {}

        def fake(repo, tests, drift_ms=50, **kwargs):
            seen["repo"] = str(repo)
            seen["head"] = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True,
            ).stdout.strip()
            return "ok"

        with patch("modules.timing_check.run_timing_check", side_effect=fake):
            self._merge()
        self.assertEqual(seen["head"], self.head_sha)

    def test_failing_main_check_keeps_gate_off_posts_one_comment_and_needs_owner(self) -> None:
        self._persist_state()
        tail = "AssertionError: assert 0.5 < 0.02\nE assert 0.5 < 0.02"
        result = f"{TIMING_SENSITIVE_PREFIX}{TEST_A}"
        with self._patched_check(result, tail) as check:
            self._merge()
            # A second merge of the same repair issue must not run the check
            # again and must not post a second comment.
            self._merge()
        self.assertEqual(check.call_count, 1)
        state = self._state()
        self.assertIsNotNone(state)
        self.assertTrue(state["needs_owner"])
        self.assertTrue(gate.is_switched_off_at(self.db_path))
        self.github.comment.assert_called_once()
        number, body = self.github.comment.call_args[0]
        self.assertEqual(number, REPAIR_ISSUE)
        # The owner comment carries the failure tails.
        self.assertIn(tail, body)
        self.assertIn("needs_owner", body)
        self.github.close_issue.assert_not_called()
        self.assertEqual(len(self._events("gate_repair_check_failed")), 1)
        self.assertEqual(self._events("gate_switched_on"), [])
        # No switch-on event was logged.
        conn = init_db(self.db_path)
        try:
            self.assertEqual([e["event"] for e in gate.read_events(conn)], [gate.EVENT_SWITCHED_OFF])
        finally:
            conn.close()

    def test_check_error_without_verdict_is_a_failure_too(self) -> None:
        self._persist_state()
        with self._patched_check("error: pytest crashed") as check:
            self._merge()
            self._merge()
        self.assertEqual(check.call_count, 1)
        self.assertTrue(self._state()["needs_owner"])
        self.github.comment.assert_called_once()
        self.github.close_issue.assert_not_called()

    def test_merge_of_an_unrelated_issue_changes_nothing(self) -> None:
        self._persist_state()
        with self._patched_check("ok") as check:
            self._merge(issue_number=999)
        check.assert_not_called()
        state = self._state()
        self.assertIsNotNone(state)
        self.assertNotIn("needs_owner", state)
        self.assertEqual(state["repair_issue"], REPAIR_ISSUE)
        self.github.comment.assert_not_called()
        self.github.close_issue.assert_not_called()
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
        self.github.comment.assert_not_called()

    def test_no_gate_off_nothing_happens(self) -> None:
        with self._patched_check("ok") as check:
            self._merge()
        check.assert_not_called()
        self.assertIsNone(self._state())
        self.github.comment.assert_not_called()
        self.github.close_issue.assert_not_called()
        self.assertEqual(self._events("gate_switched_on"), [])

    def test_unreadable_state_does_nothing_and_never_raises(self) -> None:
        with patch.object(gate, "read_switch_off_state", side_effect=sqlite3.OperationalError("locked")):
            self._merge()  # must not raise
        self.github.comment.assert_not_called()

    def test_state_survives_a_restart(self) -> None:
        self._persist_state()
        conn = init_db(self.db_path)
        try:
            gate.mark_needs_owner(conn, now=NOW)
        finally:
            conn.close()
        # Simulate a restart: close both services, reopen on the same database.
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
        state = self._state()
        self.assertIsNotNone(state)
        self.assertEqual(state["repair_issue"], REPAIR_ISSUE)
        self.assertTrue(state["needs_owner"])
        # The restarted process honors needs_owner: no check, no second comment.
        with self._patched_check("ok") as check:
            self._merge()
        check.assert_not_called()
        self.github.comment.assert_not_called()
        # ...and a passing check after a fresh switch-off still works after a restart.
        conn = init_db(self.db_path)
        try:
            gate.clear_switch_off(conn)
            gate.persist_switch_off(
                conn,
                gate.BlockerDetection(True, sig(TEST_A), ("e3", "e2", "e1"), ("failed",) * 3),
                now=NOW,
            )
            gate.set_repair_issue(conn, REPAIR_ISSUE, now=NOW)
        finally:
            conn.close()
        with self._patched_check("ok") as check:
            self._merge()
        check.assert_called_once()
        self.assertIsNone(self._state())
        self.github.close_issue.assert_called_once_with(REPAIR_ISSUE)


class RecordingTransport:
    """Wraps the fixture's GitHub transport and records comments and closes."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.comments: list[tuple[int, str]] = []
        self.closed: list[int] = []

    def __call__(self, method, path, payload):
        if method == "POST" and path.endswith("/comments"):
            number = int(path.split("/issues/", 1)[1].split("/", 1)[0])
            self.comments.append((number, str((payload or {}).get("body", ""))))
            return {"id": len(self.comments)}
        if method == "PATCH" and "/issues/" in path:
            self.closed.append(int(path.split("/issues/", 1)[1].split("/", 1)[0]))
        return self.inner(method, path, payload)


class EndToEndPipelineTests(unittest.TestCase):
    """The full adoption pipeline: a merge of the repair issue re-checks the gate."""

    def setUp(self) -> None:
        from tests.test_experiment_adoption_service import AdoptionRepoFixture

        self.fx = AdoptionRepoFixture()
        self.addCleanup(self.fx.close)
        self.recorder = RecordingTransport(self.fx.github_api)
        self.fx.github_seed_tracking._transport = self.recorder
        self.repair_issue = 42  # the first issue the fixture's transport opens

    def _persist_state(self) -> None:
        conn = init_db(self.fx.db_path)
        try:
            gate.persist_switch_off(
                conn,
                gate.BlockerDetection(True, sig(TEST_A), ("e3", "e2", "e1"), ("failed",) * 3),
                now=NOW,
            )
            gate.set_repair_issue(conn, self.repair_issue, now=NOW)
        finally:
            conn.close()

    def test_merge_of_the_repair_issue_runs_the_check_once_and_switches_the_gate_on(self) -> None:
        from tests.test_experiment_adoption_service import STATUS_ADOPTED

        self._persist_state()
        experiment_id = "d" * 32
        self.fx.create_experiment(experiment_id=experiment_id, changed_files=["app.py"])
        with patch("modules.timing_check.run_timing_check", return_value="ok") as check:
            started = self.fx.adoption_service.start_adoption(experiment_id)
            self.assertIn(started.status, {"queued", "adopting"})
            adoption = self.fx.wait_terminal(experiment_id)
        self.assertEqual(adoption.status, STATUS_ADOPTED, adoption.reason)
        # The timing check ran exactly once, with the stored test ids.
        check.assert_called_once()
        self.assertEqual(list(check.call_args[0][1]), [TEST_A])
        # The gate is switched on and the state cleared.
        conn = init_db(self.fx.db_path)
        try:
            self.assertIsNone(gate.read_switch_off_state(conn))
            events = [e["event"] for e in gate.read_events(conn)]
        finally:
            conn.close()
        self.assertEqual(events, [gate.EVENT_SWITCHED_OFF, gate.EVENT_SWITCHED_ON])
        # Exactly one gate-result comment on the repair issue, and it is closed.
        gate_comments = [
            body for number, body in self.recorder.comments
            if number == self.repair_issue and "Gate self-repair" in body
        ]
        self.assertEqual(len(gate_comments), 1)
        self.assertIn("passed", gate_comments[0])
        self.assertIn(self.repair_issue, self.recorder.closed)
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


if __name__ == "__main__":
    unittest.main()
