"""#927: resume_interrupted() verifies a resume_pending run once, with zero
coding-provider calls.

The claim is one conditional UPDATE on ``resume_pending=1 AND resume_count=0``,
so two ticks cannot both claim a row and a crash mid-resume never loops. The
parked worktree is staged whole (``git add -A``, untracked files included) and
verified against the ORIGINAL base commit, so a pass lands in ``succeeded`` -
the state the existing adoption path consumes - and a failure is the normal
needs_review/failed result, now counted as an attempt.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules.experiment_service import (
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_NEEDS_REVIEW,
    STATUS_SUCCEEDED,
    STATUS_VERIFYING,
    ExperimentService,
)
from modules.experiment_service import resume as resume_module
from modules.experiment_service.git_utils import _run_git as _real_run_git
from modules.experiment_service.resume import resume_interrupted
from modules.experiment_service.service_parts import verification
from modules.github_work_tracking import GitHubWorkTrackingService
from modules.nexus_initiative import NexusInitiativeService

NOW = datetime(2026, 12, 5, 20, 0, 0, tzinfo=timezone.utc)
_GIT_IDENTITY = ("-c", "user.name=T", "-c", "user.email=t@t")


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


def _snapshot(cwd: Path, message: str, parent: str | None = None) -> str:
    tree = _git(cwd, "write-tree")
    parent_args = ("-p", parent) if parent else ()
    sha = _git(cwd, *_GIT_IDENTITY, "commit-tree", tree, *parent_args, "-m", message)
    _git(cwd, "update-ref", "HEAD", sha)
    return sha


class _RaisingWorker:
    """Fake coding worker that fails the test on any call."""

    def __getattr__(self, name: str):
        def _raise(*args, **kwargs):
            raise AssertionError(f"coding-provider call during resume: {name}")
        return _raise


def _raising_factory(_path: str):
    return _RaisingWorker()


class _ResumeFixture(unittest.TestCase):
    """Service with raising workers, a base repo and a cloned worktree."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = str(root / "agent.db")
        test_log_env = patch.dict(os.environ, {"NEXUS_TEST_LOG_DIR": str(root / "test-logs")})
        test_log_env.start()
        self.addCleanup(test_log_env.stop)
        self.worker_factory = MagicMock(side_effect=_raising_factory)
        self.selection_worker = MagicMock(wraps=_RaisingWorker())
        self.addCleanup(self.worker_factory.assert_not_called)
        self.addCleanup(self.selection_worker.run.assert_not_called)
        # Every worker slot raises if used: a resume must never call a
        # coding provider.
        self.service = ExperimentService(
            selection_worker=self.selection_worker,
            worker_factory=self.worker_factory,
            local_worker_factory=self.worker_factory,
            plan_worker_factory=self.worker_factory,
            timing_repair_worker_factory=self.worker_factory,
            test_command=[sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
            db_path=self.db_path,
            repo_root=self.tmp.name,
            worktrees_root=str(root / "worktrees"),
            experiment_log_dir=str(root / "logs"),
        )
        self.addCleanup(self.service.close)
        # Base repo and a worktree cloned from it, like the implementation
        # phase creates.
        self.base = root / "base"
        self.base.mkdir()
        _git(self.base, "init", "-q", "-b", "main")
        (self.base / "base.txt").write_text("base\n", encoding="utf-8")
        _git(self.base, "add", "-A")
        self.base_sha = _snapshot(self.base, "base")
        self.worktree = root / "wt"
        _git(root, "clone", "-q", str(self.base), str(self.worktree))

    def _park(self, *, worktree: str | None = "default", base: object = "default",
              resume_pending: int = 1) -> str:
        """Create one experiment row parked as interrupted/resume_pending."""
        if worktree == "default":
            worktree = str(self.worktree)
        if base == "default":
            base = self.base_sha
        exp = self.service.create_experiment("GitHub Issue #927: resume test")
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status=?, error=?, worktree_path=?, "
                "base_commit_sha=?, resume_pending=?, resume_count=0 WHERE id=?",
                (STATUS_INTERRUPTED, "interrupted by service restart", worktree,
                 base, resume_pending, exp.id),
            )
        return exp.id

    def _row(self, experiment_id: str) -> dict:
        row = self.service._conn.execute(
            "SELECT status, error, ended_at, resume_pending, resume_count, base_commit_sha, "
            "worktree_path "
            "FROM experiments WHERE id=?", (experiment_id,),
        ).fetchone()
        return dict(row)

    def _fake_verify(self, status: str, error: str | None = None,
                     capture_diff: dict | None = None):
        def verify(experiment_id, worktree_path, elog, **kwargs):
            if capture_diff is not None:
                _stat, diff, _check = self.service._verification_diff(worktree_path, elog)
                capture_diff["diff"] = diff
            self.service._force_status(
                experiment_id, status, ended_at=NOW.isoformat(), error=error,
            )
            return self.service.get_experiment(experiment_id)
        self.service._verify = MagicMock(side_effect=verify)
        return self.service._verify


class ResumeInterruptedTests(_ResumeFixture):
    def _write_passing_implementation(self) -> None:
        (self.worktree / "feature.py").write_text("x = 1\n", encoding="utf-8")
        tests = self.worktree / "tests"
        tests.mkdir()
        (tests / "test_feature.py").write_text(
            "import unittest\nfrom feature import x\n"
            "class FeatureTest(unittest.TestCase):\n"
            "    def test_feature(self):\n"
            "        self.assertEqual(x, 1)\n",
            encoding="utf-8",
        )

    def test_pass_reaches_adoption_with_zero_worker_calls(self) -> None:
        experiment_id = self._park()
        self._write_passing_implementation()
        adoption = MagicMock()
        initiative = NexusInitiativeService(
            db_path=self.db_path, experiment_service=self.service, adoption_service=adoption,
        )
        self.addCleanup(initiative.close)

        with patch.object(verification, "timing_check_enabled", return_value=False):
            self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)

        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_SUCCEEDED, row["error"])
        self.assertEqual((row["resume_pending"], row["resume_count"]), (0, 1))
        experiment = self.service.get_experiment(experiment_id)
        self.assertIn("feature.py", experiment.diff_text)
        self.assertTrue(Path(row["worktree_path"]).is_dir())
        candidate, = initiative._integration_candidates()
        initiative._dispatch(candidate)
        adoption.start_adoption.assert_called_once_with(experiment_id)

    def test_timing_regression_fails_without_calling_the_repair_worker(self) -> None:
        experiment_id = self._park()
        self._write_passing_implementation()
        flagged = ["tests/test_feature.py::FeatureTest::test_feature"]
        with (
            patch.object(verification, "timing_check_enabled", return_value=True),
            patch.object(verification, "timing_local_repair_enabled", return_value=True),
            patch.object(self.service, "_gate_self_repair_switch_off", return_value=None),
            patch.object(self.service, "_timing_base_drift", return_value=(flagged, [])),
            patch.multiple(
                verification.timing_check_module,
                run_timing_check=MagicMock(return_value="flagged"),
                flagged_tests=MagicMock(return_value=flagged),
                control_check=MagicMock(return_value=(flagged, [])),
            ),
        ):
            self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)

        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_FAILED, row["error"])
        self.assertIn(verification.timing_check_module.TIMING_SENSITIVE_PREFIX, row["error"])
        self.assertEqual((row["resume_pending"], row["resume_count"]), (0, 1))
        self.assertIsNone(resume_interrupted(self.service, NOW))

    def test_untracked_new_file_is_staged_and_in_the_verified_diff(self) -> None:
        experiment_id = self._park()
        (self.worktree / "brand_new_untracked.py").write_text("y = 2\n", encoding="utf-8")
        captured: dict = {}
        self._fake_verify(STATUS_SUCCEEDED, capture_diff=captured)

        result = resume_interrupted(self.service, NOW)

        self.assertEqual(result, experiment_id)
        self.assertIn("brand_new_untracked.py", captured["diff"])
        # Staged in the real index too, not only in the verifier's throwaway one.
        staged = _git(self.worktree, "diff", "--cached", "--name-only")
        self.assertIn("brand_new_untracked.py", staged)

    def test_verification_runs_against_original_base_commit_not_head(self) -> None:
        experiment_id = self._park()
        # The interrupted worker left a commit on top of the base ...
        (self.worktree / "committed.py").write_text("z = 3\n", encoding="utf-8")
        _git(self.worktree, "add", "-A")
        worker_head = _snapshot(self.worktree, "worker commit", self.base_sha)
        self.assertNotEqual(worker_head, self.base_sha)
        captured: dict = {}
        self._fake_verify(STATUS_SUCCEEDED, capture_diff=captured)

        resume_interrupted(self.service, NOW)

        row = self._row(experiment_id)
        # The row keeps the ORIGINAL base commit ...
        self.assertEqual(row["base_commit_sha"], self.base_sha)
        # ... and the worktree HEAD was moved back to it, so the verified diff
        # covers the committed implementation too.
        self.assertEqual(_git(self.worktree, "rev-parse", "HEAD"), self.base_sha)
        self.assertIn("committed.py", captured["diff"])

    def test_second_call_returns_none(self) -> None:
        experiment_id = self._park()
        self._fake_verify(STATUS_SUCCEEDED)

        self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)
        self.assertIsNone(resume_interrupted(self.service, NOW))

    def test_failing_verification_counts_as_attempt_and_is_never_resumed(self) -> None:
        experiment_id = self._park()
        older_attempt = self.service.create_experiment("Older attempt on #927")
        self.service._force_status(older_attempt.id, STATUS_FAILED, error="older failure")
        tracker = GitHubWorkTrackingService(
            db_path=self.db_path, repo_root=self.tmp.name,
            repository="example/agent", token="test-token",
        )
        self.addCleanup(tracker.close)
        with self.service._conn:
            self.service._conn.executemany(
                "INSERT INTO github_experiment_links "
                "(experiment_id, issue_number, issue_title, branch_name, created_at, updated_at) "
                "VALUES (?, 927, 'Resume', 'issue-927', ?, ?)",
                [(exp_id, NOW.isoformat(), NOW.isoformat())
                 for exp_id in (older_attempt.id, experiment_id)],
            )
        initiative = NexusInitiativeService(db_path=self.db_path, experiment_service=self.service)
        self.addCleanup(initiative.close)
        (self.worktree / "broken.py").write_text("boom\n", encoding="utf-8")
        verify = self._fake_verify(STATUS_NEEDS_REVIEW, error="tests failed: test_broken")

        self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)

        verify.assert_called_once()
        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_NEEDS_REVIEW)
        self.assertEqual((row["resume_pending"], row["resume_count"]), (0, 1))
        self.assertIsNone(resume_interrupted(self.service, NOW))
        blocked, exhausted = initiative._issue_attempts()
        self.assertIn(927, blocked)
        self.assertCountEqual(
            exhausted[927]["experiment_ids"], [older_attempt.id, experiment_id],
        )

    def test_crash_during_verify_is_terminal_and_never_loops(self) -> None:
        experiment_id = self._park()
        (self.worktree / "wip.py").write_text("wip\n", encoding="utf-8")

        def boom(experiment_id, worktree_path, elog, **kwargs):
            raise RuntimeError("verifier crashed")
        self.service._verify = MagicMock(side_effect=boom)

        self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)

        # Not left in 'verifying' or 'interrupted': the normal failed result.
        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertIn("verifier crashed", row["error"])
        self.assertEqual(row["ended_at"], NOW.isoformat())
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))
        self.assertEqual(self.service._verify.call_count, 1)

    def test_process_exit_after_claim_is_not_resumed(self) -> None:
        experiment_id = self._park()
        code = """
import os
import sqlite3
import sys
import threading
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from modules.experiment_service import resume

conn = sqlite3.connect(sys.argv[1])
conn.row_factory = sqlite3.Row
service = SimpleNamespace(_conn=conn, _lock=threading.Lock(), get_experiment_logger=MagicMock())
with patch.object(resume, "_stage_worktree", side_effect=lambda *args: os._exit(73)):
    resume.resume_interrupted(service, datetime.now(timezone.utc))
"""
        process = subprocess.run([sys.executable, "-c", code, self.db_path], timeout=30)

        self.assertEqual(process.returncode, 73)
        row = self._row(experiment_id)
        self.assertEqual((row["resume_pending"], row["resume_count"]), (0, 1))
        verify = self._fake_verify(STATUS_SUCCEEDED)
        self.assertIsNone(resume_interrupted(self.service, NOW))
        verify.assert_not_called()

    def test_status_write_failure_propagates_but_claim_prevents_loop(self) -> None:
        experiment_id = self._park()
        self._fake_verify(STATUS_SUCCEEDED)
        original = self.service._force_status

        def broken(*args, **kwargs):
            raise sqlite3.OperationalError("database is locked")
        self.service._force_status = broken
        with self.assertRaises(sqlite3.OperationalError):
            resume_interrupted(self.service, NOW)
        self.service._force_status = original

        row = self._row(experiment_id)
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))
        self.service._verify.assert_not_called()

    def test_two_ticks_cannot_both_claim_one_row(self) -> None:
        experiment_id = self._park()
        self._fake_verify(STATUS_SUCCEEDED)
        barrier = threading.Barrier(2)
        results: list = []

        def tick() -> None:
            barrier.wait(timeout=10)
            results.append(resume_interrupted(self.service, NOW))

        threads = [threading.Thread(target=tick) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        self.assertEqual(sorted(r is not None for r in results), [False, True])
        self.assertEqual([r for r in results if r is not None], [experiment_id])
        self.assertEqual(self.service._verify.call_count, 1)

    def test_claim_picks_at_most_one_of_several_pending_rows(self) -> None:
        first = self._park()
        second = self._park()
        self._fake_verify(STATUS_SUCCEEDED)

        claimed = resume_interrupted(self.service, NOW)

        self.assertIn(claimed, (first, second))
        self.assertEqual(self._row(claimed)["resume_count"], 1)
        other = second if claimed == first else first
        # The other row is still pending and would be claimed by the next tick.
        self.assertEqual(self._row(other)["resume_pending"], 1)
        self.assertEqual(self._row(other)["resume_count"], 0)

    def test_row_with_existing_resume_count_is_not_claimed(self) -> None:
        experiment_id = self._park()
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET resume_count=1 WHERE id=?",
                (experiment_id,),
            )
        self._fake_verify(STATUS_SUCCEEDED)

        self.assertIsNone(resume_interrupted(self.service, NOW))
        self.service._verify.assert_not_called()

    def test_missing_worktree_fails_the_run_and_counts_the_attempt(self) -> None:
        experiment_id = self._park(worktree=str(Path(self.tmp.name) / "gone"))
        verify = self._fake_verify(STATUS_SUCCEEDED)

        result = resume_interrupted(self.service, NOW)

        self.assertEqual(result, experiment_id)
        verify.assert_not_called()  # nothing to verify, no coding call either
        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertIn("worktree is missing", row["error"])
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))

    def test_nothing_pending_returns_none_without_touching_verify(self) -> None:
        self._park(resume_pending=0)
        verify = self._fake_verify(STATUS_SUCCEEDED)

        self.assertIsNone(resume_interrupted(self.service, NOW))
        verify.assert_not_called()

    def test_resume_moves_row_to_verifying_before_verify(self) -> None:
        experiment_id = self._park()
        seen: list[str] = []

        def verify(experiment_id, worktree_path, elog, **kwargs):
            seen.append(self._row(experiment_id)["status"])
            self.service._force_status(
                experiment_id, STATUS_SUCCEEDED, ended_at=NOW.isoformat(), error=None,
            )
            return self.service.get_experiment(experiment_id)
        self.service._verify = MagicMock(side_effect=verify)

        resume_interrupted(self.service, NOW)

        self.assertEqual(seen, [STATUS_VERIFYING])


class ResumePreparationFailureTests(_ResumeFixture):
    """#927 review: every preparation failure after the claim is terminal."""

    def _assert_terminal_failure(self, experiment_id: str, needle: str) -> None:
        row = self._row(experiment_id)
        self.assertEqual(row["status"], STATUS_FAILED)
        self.assertIn("resume_interrupted: preparation failed", row["error"])
        self.assertIn(needle, row["error"])
        self.assertEqual(row["ended_at"], NOW.isoformat())
        # Claim retained: never retried, never loops.
        self.assertEqual(row["resume_pending"], 0)
        self.assertEqual(row["resume_count"], 1)
        self.assertIsNone(resume_interrupted(self.service, NOW))
        self.service._verify.assert_not_called()

    def _fail_git(self, subcommand: str, *, exc: BaseException | None = None,
                  before=None):
        """Patch resume's git runner so ``git <subcommand>`` fails."""
        def fake(args, cwd, timeout=60, env=None, elog=None, phase="verification"):
            if args[0] != subcommand or args == ["rev-parse", "--show-toplevel"]:
                return _real_run_git(args, cwd, timeout=timeout, env=env, elog=elog, phase=phase)
            if before is not None:
                before(cwd)
            if exc is not None:
                raise exc
            return subprocess.CompletedProcess(["git", *args], 128, "", f"fatal: {subcommand} broke")
        return patch.object(resume_module, "_run_git", side_effect=fake)

    def _run_failing(self, subcommand: str, needle: str, **kwargs) -> str:
        experiment_id = self._park()
        (self.worktree / "new.py").write_text("n = 1\n", encoding="utf-8")
        self._fake_verify(STATUS_SUCCEEDED)
        with self._fail_git(subcommand, **kwargs):
            self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)
        self._assert_terminal_failure(experiment_id, needle)
        return experiment_id

    def test_rev_parse_failure_is_terminal(self) -> None:
        self._run_failing("rev-parse", "rev-parse broke")

    def test_reset_failure_is_terminal(self) -> None:
        (self.worktree / "c.py").write_text("c\n", encoding="utf-8")
        _git(self.worktree, "add", "-A")
        _snapshot(self.worktree, "worker commit", self.base_sha)
        self._run_failing("reset", "reset broke")

    def test_status_failure_is_terminal(self) -> None:
        self._run_failing("status", "status broke")

    def test_add_failure_is_terminal(self) -> None:
        self._run_failing("add", "add broke")

    def test_partial_add_failure_is_terminal(self) -> None:
        def stage_one_file(cwd: str) -> None:
            # git add got halfway: one path is in the index, then it died.
            (Path(cwd) / "second.py").write_text("s\n", encoding="utf-8")
            _git(Path(cwd), "add", "new.py")
        self._run_failing("add", "add broke", before=stage_one_file)
        self.assertEqual(_git(self.worktree, "diff", "--cached", "--name-only"), "new.py")
        self.assertTrue((self.worktree / "second.py").is_file())

    def test_interrupt_after_partial_add_records_failure_and_retains_claim(self) -> None:
        experiment_id = self._park()
        (self.worktree / "new.py").write_text("n = 1\n", encoding="utf-8")
        self._fake_verify(STATUS_SUCCEEDED)

        def interrupt(cwd: str) -> None:
            _git(Path(cwd), "add", "new.py")
            with sqlite3.connect(self.db_path) as conn:
                claim = conn.execute(
                    "SELECT resume_pending, resume_count FROM experiments WHERE id=?",
                    (experiment_id,),
                ).fetchone()
            self.assertEqual(claim, (0, 1))
            raise KeyboardInterrupt

        with self._fail_git("add", before=interrupt), self.assertRaises(KeyboardInterrupt):
            resume_interrupted(self.service, NOW)

        self._assert_terminal_failure(experiment_id, "KeyboardInterrupt")

    def test_git_timeout_is_terminal(self) -> None:
        self._run_failing("status", "timed out",
                          exc=subprocess.TimeoutExpired(["git", "status"], 30))

    def test_git_oserror_is_terminal(self) -> None:
        self._run_failing("rev-parse", "could not run",
                          exc=FileNotFoundError("git not found"))

    def test_missing_base_commit_is_terminal(self) -> None:
        experiment_id = self._park(base=None)
        self._fake_verify(STATUS_SUCCEEDED)
        self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)
        self._assert_terminal_failure(experiment_id, "no base commit")

    def test_path_inside_another_worktree_is_terminal(self) -> None:
        plain = self.worktree / "plain"
        plain.mkdir()
        experiment_id = self._park(worktree=str(plain))
        self._fake_verify(STATUS_SUCCEEDED)
        self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)
        self._assert_terminal_failure(experiment_id, "not a Git worktree root")


if __name__ == "__main__":
    unittest.main()
