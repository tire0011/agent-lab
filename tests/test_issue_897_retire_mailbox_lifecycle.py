"""#897 review blockers: ``retired`` and the mailbox task lifecycle, crash safety.

The first retirement attempt added a final ``retired`` experiment status that
``modules/mailbox/task_service.py`` did not know: a task whose experiment was
retired between reaching ``needs_review`` and the worker finalizing the task
was flipped to ``running`` and then never left it. These tests pin down:

* ``poll_running`` ends such a task as ``needs_review`` (the same parked end
  the task would have had), from ``submitted`` and ``running``, exactly once;
* the retirement pass leaves an experiment alone while its mailbox task is
  still open, and retires it once the task has ended;
* a retirement interrupted after the status change (crash, failed removal,
  failed event write) is finished by the next pass, and repeated passes are
  no-ops.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from modules.experiment_service import (
    STATUS_NEEDS_REVIEW,
    STATUS_RETIRED,
    ExperimentService,
)
from modules.experiment_service.service_parts import retire as retire_module
from modules.mailbox import task_service as task_module
from modules.mailbox.finalizing_task_service import FinalizingMailboxTaskService
from modules.mailbox.task_service import (
    MailboxTaskService,
    _STATUS_NEEDS_REVIEW,
    _STATUS_RUNNING,
    _STATUS_SUBMITTED,
)
from modules.run_store import init_db

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
NOW_ISO = NOW.isoformat()


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db_path = str(self.root / "agent.db")
        conn = init_db(self.db_path)
        conn.execute(
            "INSERT INTO mailbox_messages (file_path, source_commit_sha, msg_type, created_by, "
            "status, received_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("/inbox/t.md", "sha", "task", "tester", "done", "2026-01-01T00:00:00Z"),
        )
        conn.commit()
        conn.close()
        self.worktrees = self.root / "worktrees"
        self.service = ExperimentService(
            selection_worker=MagicMock(),
            worker_factory=lambda _path: MagicMock(),
            plan_worker_factory=lambda _path: MagicMock(),
            db_path=self.db_path,
            repo_root=str(self.root),
            worktrees_root=str(self.worktrees),
            experiment_log_dir=str(self.root / "logs"),
        )
        self.addCleanup(self.service.close)

    def _parked(self, goal: str = "GitHub Issue #5: parked") -> tuple[str, Path]:
        experiment = self.service.create_experiment(goal)
        path = self.worktrees / experiment.id
        path.mkdir(parents=True)
        (path / "file.txt").write_text("content")
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status = ?, ended_at = ?, worktree_path = ? WHERE id = ?",
                (STATUS_NEEDS_REVIEW, NOW_ISO, str(path), experiment.id),
            )
        return experiment.id, path

    def _retire(self, states=None):
        states = {5: "closed"} if states is None else states
        return self.service.retire_orphaned_needs_review(
            lambda number: states.get(number), now=NOW
        )

    def _events(self, experiment_id: str) -> list[str]:
        return [e["event"] for e in self.service.list_activity(experiment_id=experiment_id)]


class MailboxTaskLifecycleTests(_Base):
    def setUp(self) -> None:
        super().setUp()
        github = MagicMock()
        github.ensure_for_source.return_value = SimpleNamespace(issue_number=5, branch_name="b")
        github.recover_experiment.return_value = SimpleNamespace(issue_number=5, branch_name="b")
        registry = MagicMock()
        registry.catalog.return_value = []
        self.tasks = MailboxTaskService(
            db_path=self.db_path,
            experiment_service=self.service,
            outbox_dir=str(self.root / "outbox"),
            repo_path=str(self.root),
            operations_registry=registry,
            orchestrator_factory=MagicMock(),
            github_work_tracking=github,
            task_log_dir=str(self.root / "task-logs"),
        )
        if hasattr(self.tasks, "close"):
            self.addCleanup(self.tasks.close)

    def _task(self, experiment_id: str, status: str) -> str:
        # One mailbox message per task: a repeated delivery returns the old task.
        msg_id = self.tasks._conn.execute(
            "INSERT INTO mailbox_messages (file_path, source_commit_sha, msg_type, created_by, "
            "status, received_at) VALUES (?, ?, ?, ?, ?, ?)",
            (f"/inbox/{experiment_id}.md", "sha", "task", "alice", "done", "2026-01-01T00:00:00Z"),
        ).lastrowid
        self.tasks._conn.commit()
        approval = self.tasks.create_task(
            msg_id, "Task", "alice", f"/{experiment_id}.md", "2026-01-01T00:00:00Z"
        )
        self.tasks._conn.execute(
            "UPDATE mailbox_task_approvals SET status=?, experiment_id=? WHERE id=?",
            (status, experiment_id, approval.id),
        )
        self.tasks._conn.commit()
        return approval.id

    def test_status_sets_know_retired(self):
        self.assertIn("retired", task_module._EXP_TERMINAL)
        self.assertIn("retired", task_module._EXP_FAILED_TERMINAL)
        self.assertNotIn("retired", task_module._EXP_RUNNING)

    def test_retired_experiment_ends_submitted_and_running_tasks_as_needs_review(self):
        # Production runs the finalizing subclass; its base keeps its own copy.
        implementations = {
            "finalizing": FinalizingMailboxTaskService.poll_running,
            "base": FinalizingMailboxTaskService.__bases__[0].poll_running,
        }
        for (name, poll), status in [
            (impl, status)
            for impl in implementations.items()
            for status in (_STATUS_SUBMITTED, _STATUS_RUNNING)
        ]:
            with self.subTest(implementation=name, status=status):
                exp_id, _ = self._parked()
                with self.service._conn:
                    self.service._conn.execute(
                        "UPDATE experiments SET status = ? WHERE id = ?", (STATUS_RETIRED, exp_id)
                    )
                task_id = self._task(exp_id, status)

                poll(self.tasks)

                task = self.tasks.get(task_id)
                self.assertEqual(task.status, _STATUS_NEEDS_REVIEW)
                self.assertIn("status=retired", task.result_summary)

    def test_race_retired_between_needs_review_and_task_finalization(self):
        """The blocker: the task row must not stay ``running`` forever."""
        exp_id, path = self._parked()
        task_id = self._task(exp_id, _STATUS_SUBMITTED)
        # The tick wins the race (the guard is bypassed to force the old window).
        with patch.object(ExperimentService, "_open_mailbox_task", return_value=None):
            self.assertEqual(self._retire().retired, [exp_id])
        self.assertFalse(path.exists())

        self.tasks.poll_running()
        self.assertEqual(self.tasks.get(task_id).status, _STATUS_NEEDS_REVIEW)

        # Running the worker cycle again changes nothing and writes no second result.
        outbox_before = sorted(p.name for p in (self.root / "outbox").glob("*.md"))
        self.tasks.poll_running()
        self.assertEqual(self.tasks.get(task_id).status, _STATUS_NEEDS_REVIEW)
        self.assertEqual(
            sorted(p.name for p in (self.root / "outbox").glob("*.md")), outbox_before
        )

    def test_open_mailbox_task_blocks_retirement_until_the_task_ended(self):
        exp_id, path = self._parked()
        task_id = self._task(exp_id, _STATUS_RUNNING)

        first = self._retire()
        self.assertEqual(first.retired, [])
        self.assertIn("mailbox task still running", first.kept[exp_id])
        self.assertTrue(path.exists())
        self.assertEqual(self.service.get_experiment(exp_id).status, STATUS_NEEDS_REVIEW)

        # The worker finalizes the task on its next cycle ...
        self.tasks.poll_running()
        self.assertEqual(self.tasks.get(task_id).status, _STATUS_NEEDS_REVIEW)

        # ... and the next tick retires the experiment.
        second = self._retire()
        self.assertEqual(second.retired, [exp_id])
        self.assertFalse(path.exists())
        self.tasks.poll_running()  # nothing left to poll, nothing changes
        self.assertEqual(self.tasks.get(task_id).status, _STATUS_NEEDS_REVIEW)

    def test_each_open_task_state_blocks_and_ended_states_do_not(self):
        for status in ("queued", "submitted", "running", "nexus_deciding"):
            with self.subTest(status=status):
                exp_id, path = self._parked()
                self._task(exp_id, status)
                result = self._retire()
                self.assertNotIn(exp_id, result.retired)
                self.assertTrue(path.exists())
        for status in ("needs_review", "failed", "succeeded"):
            with self.subTest(status=status):
                exp_id, path = self._parked()
                self._task(exp_id, status)
                self.assertIn(exp_id, self._retire().retired)
                self.assertFalse(path.exists())

    def test_nexus_deciding_task_is_left_to_nexus(self):
        exp_id, _ = self._parked()
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status = ? WHERE id = ?", (STATUS_RETIRED, exp_id)
            )
        task_id = self._task(exp_id, "nexus_deciding")
        self.tasks.poll_running()
        self.assertEqual(self.tasks.get(task_id).status, "nexus_deciding")

    def test_waiting_session_on_a_retired_experiment_is_resumed(self):
        exp_id, _ = self._parked()
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status = ? WHERE id = ?", (STATUS_RETIRED, exp_id)
            )
        session = SimpleNamespace(waiting_experiment_id=exp_id)
        with patch.object(
            MailboxTaskService, "_with_task_store", return_value=[session]
        ), patch.object(MailboxTaskService, "_after_experiment") as after:
            self.tasks.resume_finished_experiments()
        after.assert_called_once_with(exp_id)


class InterruptedRetirementTests(_Base):
    def test_crash_between_transition_and_removal_is_finished_next_pass(self):
        exp_id, path = self._parked()
        with patch.object(
            ExperimentService, "_remove_retired_worktree", side_effect=KeyboardInterrupt
        ):
            with self.assertRaises(KeyboardInterrupt):
                self._retire()
        self.assertEqual(self.service.get_experiment(exp_id).status, STATUS_RETIRED)
        self.assertTrue(path.exists())

        second = self._retire()
        self.assertEqual(second.retired, [])
        self.assertEqual(second.worktrees_removed_on_retry, [exp_id])
        self.assertFalse(path.exists())

        third = self._retire()
        self.assertEqual(third.worktrees_removed_on_retry, [])
        self.assertEqual(self._events(exp_id).count("experiment_retired"), 1)
        self.assertEqual(self._events(exp_id).count("worktree_removed"), 1)

    def test_removal_failing_halfway_is_recorded_and_retried(self):
        exp_id, path = self._parked()
        real_rmtree = shutil.rmtree

        def half_rmtree(target, *args, **kwargs):
            (Path(target) / "file.txt").unlink()  # some of it went ...
            raise OSError("device busy")  # ... then it failed

        with patch.object(retire_module.shutil, "rmtree", side_effect=half_rmtree):
            first = self._retire()
        self.assertEqual(first.retired, [exp_id])
        self.assertIn(exp_id, first.errors)
        self.assertIn("worktree_cleanup_failed", self._events(exp_id))
        self.assertEqual(self.service.get_experiment(exp_id).status, STATUS_RETIRED)
        self.assertTrue(path.exists())

        with patch.object(retire_module.shutil, "rmtree", side_effect=real_rmtree):
            second = self._retire()
        self.assertEqual(second.errors, {})
        self.assertEqual(second.worktrees_removed_on_retry, [exp_id])
        self.assertFalse(path.exists())

    def test_failed_event_write_after_transition_still_cleans_up_later(self):
        exp_id, path = self._parked()
        with patch.object(
            retire_module, "insert_activity", side_effect=RuntimeError("db locked")
        ):
            with self.assertRaises(RuntimeError):
                self._retire()
        # The status change is atomic and stays; nothing is half-written.
        self.assertEqual(self.service.get_experiment(exp_id).status, STATUS_RETIRED)

        result = self._retire()
        self.assertEqual(result.worktrees_removed_on_retry, [exp_id])
        self.assertFalse(path.exists())

    def test_retry_skips_paths_outside_the_root_without_repeating_errors(self):
        outside = self.root / "elsewhere"
        outside.mkdir()
        (outside / "keep.txt").write_text("x")
        exp_id, _ = self._parked()
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET worktree_path = ? WHERE id = ?", (str(outside), exp_id)
            )
        first = self._retire()
        self.assertIn(exp_id, first.errors)
        second = self._retire()
        self.assertEqual(second.errors, {})
        self.assertEqual(self._events(exp_id).count("worktree_cleanup_failed"), 1)
        self.assertTrue((outside / "keep.txt").exists())

    def test_retry_never_touches_a_worktree_with_an_active_adoption(self):
        exp_id, path = self._parked()
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status = ? WHERE id = ?", (STATUS_RETIRED, exp_id)
            )
            self.service._conn.execute(
                "INSERT INTO experiment_adoptions (id, experiment_id, status, created_at, "
                "updated_at) VALUES ('a1', ?, 'adopting', ?, ?)",
                (exp_id, NOW_ISO, NOW_ISO),
            )
        result = self._retire()
        self.assertEqual(result.worktrees_removed_on_retry, [])
        self.assertTrue(path.exists())

    def test_retry_ignores_non_retired_terminal_experiments(self):
        exp_id, path = self._parked()
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status = 'failed' WHERE id = ?", (exp_id,)
            )
        result = self._retire()
        self.assertEqual(result.worktrees_removed_on_retry, [])
        self.assertTrue(path.exists())  # left to the retention pass

    def test_experiment_leaving_needs_review_mid_pass_is_not_retired(self):
        exp_id, path = self._parked()
        original = ExperimentService._has_active_adoption

        def move_on(service, experiment_id):
            # Another actor moves the row on between listing and transition.
            with service._conn:
                service._conn.execute(
                    "UPDATE experiments SET status = 'verifying' WHERE id = ?", (experiment_id,)
                )
            return original(service, experiment_id)

        with patch.object(ExperimentService, "_has_active_adoption", move_on):
            result = self._retire()
        self.assertEqual(result.retired, [])
        self.assertEqual(result.kept[exp_id], "no longer needs_review")
        self.assertEqual(self.service.get_experiment(exp_id).status, "verifying")
        self.assertTrue(path.exists())


if __name__ == "__main__":
    unittest.main()
