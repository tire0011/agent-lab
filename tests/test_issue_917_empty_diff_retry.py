"""#917: an empty publishable diff after a non-failed implementation is
re-dispatched once within the same experiment; after 2 empty-diff ends on one
issue the initiative loop guard stops auto-retrying it and posts a marker
comment on the issue.

All tests use fake workers and a small temporary git repository: no real
coding-agent process is invoked, no network is touched.
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from modules.central_logging import read_log_entries
from modules.codex_worker import CodexResult
from modules.experiment_service import (
    STATUS_CANCELLED,
    STATUS_FAILED,
    STATUS_NEEDS_REVIEW,
    STATUS_SUCCEEDED,
    STATUS_TIMED_OUT,
    ExperimentService,
)
from modules.no_changes_cause import NO_CHANGES_CAUSE_TOKEN, NO_PUBLISHABLE
from modules.nexus_initiative import (
    DECISION_SKIPPED_EMPTY_DIFF_GUARD,
    EMPTY_DIFF_GUARD_MARKER,
)
from tests.test_nexus_initiative import InitiativeFixture

EMPTY_DIFF_ERROR = (
    "implementation produced no publishable source/test/documentation changes"
)
ISSUE = [{"number": 917, "author": {"login": "tire0011"}, "title": "Empty diff loop", "body": ""}]


def _make_result(**overrides) -> CodexResult:
    defaults = dict(
        success=True,
        exit_code=0,
        stdout="",
        stderr="",
        runtime_ms=10,
        timed_out=False,
        stdout_truncated=False,
        stderr_truncated=False,
        thread_id="tid-1",
        final_message="done",
        usage={"input_tokens": 100, "output_tokens": 20},
        task="task",
        working_dir="/agent",
        sandbox="read-only",
        error=None,
    )
    defaults.update(overrides)
    return CodexResult(**defaults)


def _init_git_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "a@example.com"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Test"], check=True)
    (path / "IDEAS.md").write_text("# IDEAS\n\n- small thing\n")
    (path / "tests").mkdir()
    (path / "tests" / "test_placeholder.py").write_text(
        "import unittest\n\n"
        "class T(unittest.TestCase):\n"
        "    def test_ok(self):\n"
        "        self.assertTrue(True)\n"
    )
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", "init"], check=True)


class EmptyDiffRetryTests(unittest.TestCase):
    """The implementation/checkpoint path of modules/experiment_service."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo_root = Path(self.tmp.name) / "repo"
        self.repo_root.mkdir()
        _init_git_repo(self.repo_root)
        self.service = ExperimentService(
            selection_worker=MagicMock(),
            plan_worker_factory=lambda scratch_dir: MagicMock(),
            worker_factory=lambda worktree_path: self.implementation_worker,
            db_path=str(Path(self.tmp.name) / "agent.db"),
            repo_root=str(self.repo_root),
            worktrees_root=str(Path(self.tmp.name) / "worktrees"),
        )
        self.addCleanup(self.service.close)
        self.service.test_python_executable = sys.executable
        self.implementation_worker = MagicMock()

    def _github(self, checkpoint_side_effect) -> MagicMock:
        github = MagicMock()
        github.experiment_base_sha.return_value = subprocess.run(
            ["git", "-C", str(self.repo_root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        github.checkpoint_experiment.side_effect = checkpoint_side_effect
        github.wait_for_ci.return_value = SimpleNamespace(
            status="unavailable", commit_sha="checkpoint-sha", conclusion=None,
            run_id=None, url=None, reason="no matching workflow run",
        )
        return github

    def _events(self, experiment_id: str) -> list[dict]:
        return read_log_entries(self.service.experiment_log_path(experiment_id))

    def test_first_empty_diff_redispatches_once_in_the_same_experiment(self):
        """(a) A successful worker that changed nothing is re-dispatched once."""
        first_message = "I investigated and answered without editing any file."

        def empty_run(*args, **kwargs):
            return _make_result(final_message=first_message)

        def writing_run(*args, **kwargs):
            working_dir = kwargs.get("working_dir")
            (Path(working_dir) / "stub.py").write_text('"""Stub implementation."""\n')
            return _make_result(final_message="edited stub.py")

        runs = [empty_run, writing_run]

        def dispatch(*args, **kwargs):
            return runs.pop(0)(*args, **kwargs)

        self.implementation_worker.run.side_effect = dispatch
        github = self._github(
            [
                RuntimeError(EMPTY_DIFF_ERROR),
                SimpleNamespace(branch_name="nexus/issue-917", checkpoint_sha="sha2"),
            ]
        )
        experiment = self.service.create_experiment(goal="Change it.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        # Re-dispatched exactly once, with the one-line nudge appended.
        self.assertEqual(self.implementation_worker.run.call_count, 2)
        retry_task = self.implementation_worker.run.call_args_list[1].kwargs["task"]
        self.assertIn("must edit at least one file", retry_task)
        # The experiment did not end after the first empty diff; the retry's
        # edit verified green.
        self.assertEqual(result.status, STATUS_SUCCEEDED)
        self.assertIsNone(result.error)
        # The empty_diff_retry event carries the first 300 chars of the
        # previous final message.
        retry_events = [
            e for e in self._events(experiment.id) if e.get("event") == "empty_diff_retry"
        ]
        self.assertEqual(len(retry_events), 1)
        self.assertEqual(retry_events[0].get("previous_final_message"), first_message[:300])

    def test_second_empty_diff_ends_with_the_recorded_cause_token(self):
        """(b) Only a second empty diff ends the experiment, with the
        ``no_changes_cause=`` token from #909."""
        self.implementation_worker.run.side_effect = (
            lambda *args, **kwargs: _make_result(final_message="still no edits")
        )
        github = self._github(
            [RuntimeError(EMPTY_DIFF_ERROR), RuntimeError(EMPTY_DIFF_ERROR)]
        )
        experiment = self.service.create_experiment(goal="Change it.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(self.implementation_worker.run.call_count, 2)
        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
        self.assertIn(NO_PUBLISHABLE, result.error or "")
        self.assertIn(NO_CHANGES_CAUSE_TOKEN, result.error or "")
        events = self._events(experiment.id)
        self.assertEqual(
            len([e for e in events if e.get("event") == "empty_diff_retry"]), 1
        )
        # The two empty ends share one recorded cause event (#909 idempotence).
        cause_events = [e for e in events if e.get("event") == "no_changes_cause"]
        self.assertEqual(len(cause_events), 1)
        self.assertIn(cause_events[0].get("cause"), ("answered_without_edit", "other"))

    def test_weekly_limit_worker_failure_does_not_trigger_the_retry(self):
        """(c) A usage-limit worker failure ends before the checkpoint; no
        empty-diff re-dispatch happens."""
        self.implementation_worker.run.return_value = _make_result(
            success=False, exit_code=1, sandbox="workspace-write",
            error="You've hit your weekly limit · resets 12pm (UTC)",
            final_message="",
        )
        github = self._github([RuntimeError(EMPTY_DIFF_ERROR)])
        experiment = self.service.create_experiment(goal="Change it.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(result.status, STATUS_FAILED)
        self.assertIn("weekly limit", result.error or "")
        self.assertEqual(self.implementation_worker.run.call_count, 1)
        self.assertEqual(
            [e for e in self._events(experiment.id) if e.get("event") == "empty_diff_retry"],
            [],
        )

    def test_patch_rejected_error_does_not_trigger_the_retry(self):
        """(c) An edit-format worker failure is terminal, not re-dispatched."""
        self.implementation_worker.run.return_value = _make_result(
            success=False, exit_code=1, sandbox="workspace-write",
            error="EditFormatError: patch rejected by the worker",
            final_message="",
        )
        github = self._github([RuntimeError(EMPTY_DIFF_ERROR)])
        experiment = self.service.create_experiment(goal="Change it.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(result.status, STATUS_FAILED)
        self.assertIn("patch rejected", result.error or "")
        self.assertEqual(self.implementation_worker.run.call_count, 1)
        self.assertEqual(
            [e for e in self._events(experiment.id) if e.get("event") == "empty_diff_retry"],
            [],
        )

    def test_retry_worker_failure_ends_failed_without_another_retry(self):
        """The retry itself failing is terminal: the experiment ends failed
        after exactly two dispatches and one empty_diff_retry event."""
        runs = [
            lambda *a, **k: _make_result(final_message="no edits"),
            lambda *a, **k: _make_result(
                success=False, exit_code=1, error="worker exploded", final_message=""
            ),
        ]
        self.implementation_worker.run.side_effect = lambda *a, **k: runs.pop(0)(*a, **k)
        github = self._github(
            [RuntimeError(EMPTY_DIFF_ERROR), RuntimeError(EMPTY_DIFF_ERROR)]
        )
        experiment = self.service.create_experiment(goal="Change it.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(result.status, STATUS_FAILED)
        self.assertIn("worker exploded", result.error or "")
        self.assertEqual(self.implementation_worker.run.call_count, 2)
        self.assertEqual(
            len([e for e in self._events(experiment.id) if e.get("event") == "empty_diff_retry"]),
            1,
        )

    def test_retry_timeout_ends_timed_out_without_another_retry(self):
        """A timed-out retry ends the experiment timed_out; no third dispatch."""
        runs = [
            lambda *a, **k: _make_result(final_message="no edits"),
            lambda *a, **k: _make_result(timed_out=True, error="timed out", final_message=""),
        ]
        self.implementation_worker.run.side_effect = lambda *a, **k: runs.pop(0)(*a, **k)
        github = self._github([RuntimeError(EMPTY_DIFF_ERROR)])
        experiment = self.service.create_experiment(goal="Change it.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(result.status, STATUS_TIMED_OUT)
        self.assertEqual(self.implementation_worker.run.call_count, 2)
        self.assertEqual(
            len([e for e in self._events(experiment.id) if e.get("event") == "empty_diff_retry"]),
            1,
        )

    def test_cancelled_during_the_retry_stops_cleanly(self):
        """An operator cancellation landing mid-retry is kept: the pipeline
        returns the cancelled experiment instead of verifying or re-dispatching."""
        experiment = self.service.create_experiment(goal="Change it.")

        def cancel_mid_retry(*args, **kwargs):
            self.service._force_status(experiment.id, STATUS_CANCELLED)
            return _make_result(final_message="too late, cancelled")

        runs = [
            lambda *a, **k: _make_result(final_message="no edits"),
            cancel_mid_retry,
        ]
        self.implementation_worker.run.side_effect = lambda *a, **k: runs.pop(0)(*a, **k)
        github = self._github([RuntimeError(EMPTY_DIFF_ERROR)])
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(result.status, STATUS_CANCELLED)
        self.assertEqual(self.implementation_worker.run.call_count, 2)
        self.assertEqual(
            len([e for e in self._events(experiment.id) if e.get("event") == "empty_diff_retry"]),
            1,
        )


class EmptyDiffLoopGuardTests(unittest.TestCase):
    """(d) The per-issue loop guard in modules/nexus_initiative.py."""

    def setUp(self) -> None:
        self.fx = InitiativeFixture()
        self.comments: list[tuple[int, str]] = []

    def _empty_diff_end(
        self, exp_id: str, issue: int = 917, *, ended=None,
        status: str = "needs_review", cause: str | None = "other",
    ) -> None:
        """A qualifying empty-diff end; *cause* None writes no #909 token."""
        ended = ended or datetime.now(timezone.utc).isoformat()
        error = "GitHub checkpoint failed before verification: " + EMPTY_DIFF_ERROR
        if cause is not None:
            error += " " + NO_CHANGES_CAUSE_TOKEN + cause
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.execute(
                "INSERT INTO experiments (id, goal, status, ended_at, created_at, error) "
                "VALUES (?,?,?,?,?,?)",
                (exp_id, "g", status, ended, ended, error),
            )
            conn.execute(
                "INSERT INTO github_experiment_links VALUES (?, ?)", (exp_id, issue)
            )

    def _failed_checkpoint_end(
        self, exp_id: str, worker_error: str, *, issue: int = 917,
        cause: str | None = None,
    ) -> None:
        """A worker failure whose interrupted checkpoint appended the
        no-publishable text - must not count as an empty-diff end (#917)."""
        ended = datetime.now(timezone.utc).isoformat()
        error = (
            f"{worker_error}; GitHub checkpoint failed: {EMPTY_DIFF_ERROR}"
        )
        if cause is not None:
            error += " " + NO_CHANGES_CAUSE_TOKEN + cause
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.execute(
                "INSERT INTO experiments (id, goal, status, ended_at, created_at, error) "
                "VALUES (?,?,?,?,?,?)",
                (exp_id, "g", "failed", ended, ended, error),
            )
            conn.execute(
                "INSERT INTO github_experiment_links VALUES (?, ?)", (exp_id, issue)
            )

    def _service(self):
        svc = self.fx.service(
            issue_lister=lambda: ISSUE,
            issue_commenter=lambda number, body: self.comments.append((number, body)),
        )
        self.addCleanup(svc.close)
        return svc

    def test_one_empty_diff_end_still_allows_a_retry(self):
        self._empty_diff_end("e1")
        svc = self._service()
        self.assertNotIn(917, svc._empty_diff_guarded_issues())
        self.assertEqual(svc.tick().decision, "dispatched")
        self.assertEqual(self.fx.controller.issues, [917])
        self.assertEqual(self.comments, [])

    def test_two_empty_diff_ends_stop_auto_retries_and_post_the_marker_once(self):
        self._empty_diff_end("e1")
        self._empty_diff_end("e2")
        svc = self._service()

        self.assertIn(917, svc._empty_diff_guarded_issues())
        decision = svc.tick()
        self.assertNotEqual(decision.decision, "dispatched")
        self.assertEqual(self.fx.controller.issues, [])
        # Exactly one marker comment on the issue, carrying the marker.
        self.assertEqual(len(self.comments), 1)
        number, body = self.comments[0]
        self.assertEqual(number, 917)
        self.assertIn(EMPTY_DIFF_GUARD_MARKER, body)
        self.assertIn("e1", body)
        self.assertIn("e2", body)
        self.assertEqual(
            len([h for h in svc.history(10) if h["decision"] == DECISION_SKIPPED_EMPTY_DIFF_GUARD]),
            1,
        )
        # A later tick does not dispatch again and does not re-comment.
        svc.tick()
        self.assertEqual(self.fx.controller.issues, [])
        self.assertEqual(len(self.comments), 1)

    def test_failed_limit_ends_do_not_count_toward_the_guard(self):
        """(d) Two failed http_402 runs whose interrupted checkpoint appended
        the no-publishable text (recorded cause limit_or_timeout) must not
        stop the issue - only qualifying empty-diff ends count."""
        self._failed_checkpoint_end(
            "e1", "http_402 payment required", cause="limit_or_timeout"
        )
        self._failed_checkpoint_end(
            "e2", "http_429 too many requests", cause="limit_or_timeout"
        )
        svc = self._service()
        self.assertNotIn(917, svc._empty_diff_guarded_issues())
        self.assertEqual(svc.tick().decision, "dispatched")
        self.assertEqual(self.fx.controller.issues, [917])
        self.assertEqual(self.comments, [])

    def test_weekly_limit_failure_without_cause_token_does_not_count(self):
        """(d) A pre-#909-style failed weekly-limit run that merely quotes the
        checkpoint stop (no token, no classifier token either) is still a
        worker failure, not an empty-diff end."""
        self._failed_checkpoint_end("e1", "You've hit your weekly limit")
        self._failed_checkpoint_end("e2", "You've hit your weekly limit")
        svc = self._service()
        self.assertNotIn(917, svc._empty_diff_guarded_issues())
        self.assertEqual(svc.tick().decision, "dispatched")
        self.assertEqual(self.comments, [])

    def test_edit_format_end_does_not_count_toward_the_guard(self):
        """(d) A patch-rejected / edit-format end - whether recorded with the
        edit_format cause or as a plain failed run - is covered by #763, not
        by the empty-diff guard."""
        self._failed_checkpoint_end(
            "e1", "EditFormatError: patch rejected by the worker", cause="edit_format"
        )
        self._empty_diff_end("e2", cause="edit_format")  # needs_review, tagged
        svc = self._service()
        self.assertNotIn(917, svc._empty_diff_guarded_issues())
        svc.tick()
        # No empty-diff marker comment (an attempts-exhausted note may post).
        self.assertNotIn(
            EMPTY_DIFF_GUARD_MARKER, "".join(body for _, body in self.comments)
        )

    def test_non_empty_diff_causes_do_not_count_toward_the_guard(self):
        """(d) needs_review ends whose recorded cause is outside_worktree or
        already_on_main have their own handling (#803) and do not count."""
        self._empty_diff_end("e1", cause="outside_worktree")
        self._empty_diff_end("e2", cause="already_on_main")
        svc = self._service()
        self.assertNotIn(917, svc._empty_diff_guarded_issues())
        svc.tick()
        self.assertNotIn(
            EMPTY_DIFF_GUARD_MARKER, "".join(body for _, body in self.comments)
        )

    def test_mixed_qualifying_and_failed_ends_do_not_trigger_the_guard(self):
        """(d) One qualifying empty-diff end plus one failed limit end is
        below the two-end allowance for qualifying ends only."""
        self._empty_diff_end("e1")
        self._failed_checkpoint_end(
            "e2", "http_402 payment required", cause="limit_or_timeout"
        )
        svc = self._service()
        self.assertNotIn(917, svc._empty_diff_guarded_issues())
        self.assertEqual(svc.tick().decision, "dispatched")
        self.assertEqual(self.comments, [])

    def test_legacy_untagged_empty_diff_ends_still_count(self):
        """(d) Pre-#909 runs carry no no_changes_cause token; a plain
        needs_review checkpoint stop without failure tokens is a genuine
        empty-diff end (the #745 evidence runs look exactly like this)."""
        self._empty_diff_end("e1", cause=None)
        self._empty_diff_end("e2", cause=None)
        svc = self._service()
        self.assertIn(917, svc._empty_diff_guarded_issues())
        decision = svc.tick()
        self.assertNotEqual(decision.decision, "dispatched")
        self.assertEqual(len(self.comments), 1)
        self.assertIn(EMPTY_DIFF_GUARD_MARKER, self.comments[0][1])


if __name__ == "__main__":
    unittest.main()
