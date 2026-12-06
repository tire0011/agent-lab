""""#938: on a clean free-tier patch rejection (recorded no-changes cause
``edit_format``) the implementation is rerun once in the same experiment on a
free/local provider selected by ``free_tier_handoff_target`` (#937 part 1).

All tests use fake workers and a small temporary git repository: no real
coding-agent process is invoked, no network is touched.
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import tempfile
import unittest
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
    ExperimentService,
)
from modules.free_tier_handoff import record_free_tier_format_failure
from modules.no_changes_cause import NO_PUBLISHABLE
from modules.redaction import redact

PATCH_REJECTED = "patch rejected (ApplyPatchFailed): hunks do not apply"
EMPTY_DIFF_ERROR = (
    "implementation produced no publishable source/test/documentation changes"
)
HANDOFF_NOTE = "A free coder failed on output format; its answer is not used."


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


class FreeTierFormatHandoffTests(unittest.TestCase):
    """The edit_format handoff branch of modules/experiment_service."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo_root = Path(self.tmp.name) / "repo"
        self.repo_root.mkdir()
        _init_git_repo(self.repo_root)
        self.implementation_worker = MagicMock()
        self.implementation_worker.provider = "mistral"
        self.local_worker = MagicMock()
        self.local_worker.provider = "local"
        self.service = ExperimentService(
            selection_worker=MagicMock(),
            plan_worker_factory=lambda scratch_dir: MagicMock(),
            worker_factory=lambda worktree_path: self.implementation_worker,
            local_worker_factory=lambda worktree_path: self.local_worker,
            db_path=str(Path(self.tmp.name) / "agent.db"),
            repo_root=str(self.repo_root),
            worktrees_root=str(Path(self.tmp.name) / "worktrees"),
        )
        self.addCleanup(self.service.close)
        self.service.test_python_executable = sys.executable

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

    def _stages(self, experiment_id: str) -> list[str]:
        with sqlite3.connect(self.service.db_path) as conn:
            rows = conn.execute(
                "SELECT stage FROM implementation_dispatches WHERE experiment_id = ?"
                " ORDER BY id",
                (experiment_id,),
            ).fetchall()
        return [row[0] for row in rows]

    def _fallback_events(self, experiment_id: str) -> list[dict]:
        return [
            e for e in self._events(experiment_id)
            if e.get("event") == "implementation_provider_fallback"
            and e.get("reason") == "free_tier_format_failure"
        ]

    def test_a_clean_free_tier_patch_rejection_reruns_once_on_free_local(self):
        """(a) A mistral fake fails with a patch rejection on a clean worktree:
        the handoff target's fake runs and the experiment does not end on the
        first failure."""
        first_answer = "mistral answer text without any edit blocks"

        def mistral_run(*args, **kwargs):
            return _make_result(
                success=False, exit_code=1, sandbox="workspace-write",
                error=PATCH_REJECTED, final_message=first_answer,
            )

        def local_run(*args, **kwargs):
            working_dir = kwargs.get("working_dir")
            (Path(working_dir) / "stub.py").write_text('"""Stub implementation."""\n')
            return _make_result(final_message="edited stub.py")

        self.implementation_worker.run.side_effect = mistral_run
        self.local_worker.run.side_effect = local_run
        github = self._github(
            [SimpleNamespace(branch_name="nexus/issue-938", checkpoint_sha="sha2")]
        )
        experiment = self.service.create_experiment(goal="Change it.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        # The second fake ran exactly once, through the handoff dispatch stage.
        self.assertEqual(self.implementation_worker.run.call_count, 1)
        self.assertEqual(self.local_worker.run.call_count, 1)
        self.assertEqual(self._stages(experiment.id), ["initial", "free_tier_handoff"])
        # The experiment did not end on the first failure; the rerun verified green.
        self.assertEqual(result.status, STATUS_SUCCEEDED)
        self.assertIsNone(result.error)
        self.assertEqual(result.implementation_provider, "local")
        # The handoff task carries the one-line note and not the free coder's text.
        handoff_task = self.local_worker.run.call_args.kwargs["task"]
        self.assertIn(HANDOFF_NOTE, handoff_task)
        self.assertNotIn(first_answer, handoff_task)
        # The fallback is logged with the required fields and the redacted answer.
        fallback = self._fallback_events(experiment.id)
        self.assertEqual(len(fallback), 1)
        self.assertEqual(fallback[0].get("provider"), "local")
        self.assertIs(fallback[0].get("paid_fallback_used"), False)
        self.assertEqual(
            fallback[0].get("previous_final_message"), redact(first_answer)[:300]
        )
        # The format failure is counted once for this experiment (#937 counter).
        with sqlite3.connect(self.service.db_path) as conn:
            rows = conn.execute(
                "SELECT provider FROM free_tier_format_failures WHERE experiment_id = ?",
                (experiment.id,),
            ).fetchall()
        self.assertEqual(rows, [("mistral",)])

    def test_b_dirty_worktree_gets_no_handoff(self):
        """(b) A half-applied patch (dirty worktree) blocks the handoff."""
        def mistral_run(*args, **kwargs):
            working_dir = kwargs.get("working_dir")
            (Path(working_dir) / "half.py").write_text("x = 1\n")
            return _make_result(
                success=False, exit_code=1, sandbox="workspace-write",
                error=PATCH_REJECTED, final_message="half applied",
            )

        self.implementation_worker.run.side_effect = mistral_run
        github = self._github([RuntimeError(EMPTY_DIFF_ERROR)])
        experiment = self.service.create_experiment(goal="Change it.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(self.implementation_worker.run.call_count, 1)
        self.assertEqual(self.local_worker.run.call_count, 0)
        self.assertEqual(self._stages(experiment.id), ["initial"])
        self.assertEqual(result.status, STATUS_FAILED)
        self.assertIn("patch rejected", result.error or "")
        self.assertEqual(self._fallback_events(experiment.id), [])

    def test_c_paid_provider_patch_rejection_gets_no_handoff(self):
        """(c) A paid provider's patch rejection is terminal: no handoff."""
        self.implementation_worker.provider = "codex"
        self.implementation_worker.run.return_value = _make_result(
            success=False, exit_code=1, sandbox="workspace-write",
            error=PATCH_REJECTED, final_message="paid answer",
        )
        github = self._github([RuntimeError(EMPTY_DIFF_ERROR)])
        experiment = self.service.create_experiment(goal="Change it.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(self.implementation_worker.run.call_count, 1)
        self.assertEqual(self.local_worker.run.call_count, 0)
        self.assertEqual(result.status, STATUS_FAILED)
        self.assertIn("patch rejected", result.error or "")
        self.assertEqual(self._fallback_events(experiment.id), [])

    def test_d_no_free_or_local_target_leaves_the_result_unchanged(self):
        """(d) Without a free/local candidate the outcome is exactly today's:
        one run, failed, no fallback log."""
        self.implementation_worker.run.return_value = _make_result(
            success=False, exit_code=1, sandbox="workspace-write",
            error=PATCH_REJECTED, final_message="mistral answer",
        )
        # Only paid providers are selectable: no free/local target exists.
        self.service._free_tier_handoff_candidates = lambda: ["codex", "claude"]
        github = self._github([RuntimeError(EMPTY_DIFF_ERROR)])
        experiment = self.service.create_experiment(goal="Change it.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(self.implementation_worker.run.call_count, 1)
        self.assertEqual(self.local_worker.run.call_count, 0)
        self.assertEqual(self._stages(experiment.id), ["initial"])
        self.assertEqual(result.status, STATUS_FAILED)
        self.assertIn("patch rejected", result.error or "")
        self.assertEqual(self._fallback_events(experiment.id), [])

    def test_e_cancellation_before_the_handoff_keeps_cancelled_and_reruns_nothing(self):
        """(e) An operator cancellation landing before the handoff: no second
        run, and the status stays cancelled."""
        experiment = self.service.create_experiment(goal="Change it.")

        def cancel_mid_run(*args, **kwargs):
            self.service._force_status(experiment.id, STATUS_CANCELLED)
            return _make_result(
                success=False, exit_code=1, sandbox="workspace-write",
                error=PATCH_REJECTED, final_message="too late, cancelled",
            )

        self.implementation_worker.run.side_effect = cancel_mid_run
        github = self._github([RuntimeError(EMPTY_DIFF_ERROR)])
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(result.status, STATUS_CANCELLED)
        self.assertEqual(self.implementation_worker.run.call_count, 1)
        self.assertEqual(self.local_worker.run.call_count, 0)
        self.assertEqual(self._stages(experiment.id), ["initial"])
        self.assertEqual(self._fallback_events(experiment.id), [])

    def test_f_at_most_one_handoff_per_experiment(self):
        """A format failure already recorded for the experiment blocks a
        second handoff: one run, failed."""
        self.implementation_worker.run.return_value = _make_result(
            success=False, exit_code=1, sandbox="workspace-write",
            error=PATCH_REJECTED, final_message="mistral answer",
        )
        github = self._github([RuntimeError(EMPTY_DIFF_ERROR)])
        experiment = self.service.create_experiment(goal="Change it.")
        record_free_tier_format_failure(self.service.db_path, experiment.id, "mistral")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(self.implementation_worker.run.call_count, 1)
        self.assertEqual(self.local_worker.run.call_count, 0)
        self.assertEqual(result.status, STATUS_FAILED)
        self.assertIn("patch rejected", result.error or "")
        self.assertEqual(self._fallback_events(experiment.id), [])

    def test_g_handoff_never_stacks_with_the_917_retry(self):
        """A handoff run that still leaves an empty diff ends needs_review
        without an additional empty-diff retry (#917)."""
        self.implementation_worker.run.return_value = _make_result(
            success=False, exit_code=1, sandbox="workspace-write",
            error=PATCH_REJECTED, final_message="mistral answer",
        )
        self.local_worker.run.return_value = _make_result(final_message="still no edits")
        github = self._github([RuntimeError(EMPTY_DIFF_ERROR)])
        experiment = self.service.create_experiment(goal="Change it.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(self.implementation_worker.run.call_count, 1)
        self.assertEqual(self.local_worker.run.call_count, 1)
        self.assertEqual(self._stages(experiment.id), ["initial", "free_tier_handoff"])
        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
        self.assertIn(NO_PUBLISHABLE, result.error or "")
        # Exactly one fallback log, and no #917 empty-diff retry on top.
        self.assertEqual(len(self._fallback_events(experiment.id)), 1)
        self.assertEqual(
            [e for e in self._events(experiment.id) if e.get("event") == "empty_diff_retry"],
            [],
        )

    def test_h_handoff_run_failure_ends_failed_after_two_dispatches(self):
        """The handoff run itself failing is terminal: failed after exactly
        two dispatches, no third run."""
        self.implementation_worker.run.return_value = _make_result(
            success=False, exit_code=1, sandbox="workspace-write",
            error=PATCH_REJECTED, final_message="mistral answer",
        )
        self.local_worker.run.return_value = _make_result(
            success=False, exit_code=1, sandbox="workspace-write",
            error="local exploded", final_message="",
        )
        github = self._github([RuntimeError(EMPTY_DIFF_ERROR)])
        experiment = self.service.create_experiment(goal="Change it.")
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(self.implementation_worker.run.call_count, 1)
        self.assertEqual(self.local_worker.run.call_count, 1)
        self.assertEqual(self._stages(experiment.id), ["initial", "free_tier_handoff"])
        self.assertEqual(result.status, STATUS_FAILED)
        self.assertIn("local exploded", result.error or "")
        self.assertEqual(len(self._fallback_events(experiment.id)), 1)


if __name__ == "__main__":
    unittest.main()
