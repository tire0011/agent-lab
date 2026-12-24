"""#1178: pre-review diff-size check - a diff over the split threshold never
reaches the paid review; the experiment ends needs_review with a split reason
after a single attempt.

Two stages are covered:

- the early stop in verification (``ExperimentService._verify``), and
- the authoritative stop in the adoption pipeline, on the final integrated
  tree, right before the injected reviewer is dispatched. These tests run the
  real adoption pipeline (temp git repos, fake GitHub transport) with a
  counting reviewer and assert how often it was really called.

Plus measurement failures (fail closed, one retry), reruns, the planner's
``[split required]`` view, and the count matching ``review_size_stats``.
No network.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from modules import review_size_stats as rss
from modules.experiment_adoption_service import (
    STATUS_ADOPTED,
    STATUS_NEEDS_REVIEW as ADOPTION_NEEDS_REVIEW,
)
from modules.experiment_service import ExperimentService
from modules.experiment_service.models import STATUS_NEEDS_REVIEW, STATUS_SUCCEEDED
from modules.nexus_reviewer import ReviewResult
from tests.test_experiment_adoption_service import AdoptionRepoFixture, git
from tests.test_experiment_service import _init_git_repo, _make_result
from tests.test_nexus_initiative import InitiativeFixture


def _sized_content(line_count: int) -> str:
    return "".join(f"CONSTANT_{i} = {i}\n" for i in range(line_count))


def _write_sized_file_side_effect(line_count: int, filename: str = "sized_change.py"):
    """An ``implementation_worker.run`` side effect that writes a new file
    with exactly *line_count* lines, so the numstat diff is deterministic."""

    def _run(*args, **kwargs):
        working_dir = kwargs.get("working_dir")
        if working_dir:
            target = Path(working_dir) / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_sized_content(line_count))
        return _make_result(final_message="implemented", sandbox="workspace-write")

    return _run


class _CountingReviewer:
    """Stands in for NexusReviewer: records every paid review dispatch."""

    def __init__(self, verdict: str = "approve"):
        self.calls: list[dict] = []
        self.verdict = verdict

    def review(self, **kwargs):
        self.calls.append(kwargs)
        return ReviewResult("claude", self.verdict, "looks fine")


class _EnvIsolation(unittest.TestCase):
    def setUp(self):
        for name in (rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, rss.SPLIT_DIFF_LINES_ENV):
            patcher = patch.dict(os.environ)
            patcher.start()
            self.addCleanup(patcher.stop)
            os.environ.pop(name, None)


# ---------------------------------------------------------------------------
# Adoption pipeline: the real reviewer dispatch
# ---------------------------------------------------------------------------


class AdoptionReviewDispatchTests(_EnvIsolation):
    """The guard right before ``_review_blocks`` dispatches the reviewer."""

    def setUp(self):
        super().setUp()
        self.fx = AdoptionRepoFixture()
        self.addCleanup(self.fx.close)
        self.reviewer = _CountingReviewer()
        self.fx.adoption_service.reviewer = self.reviewer
        self.progress: list[tuple[str, str, str | None]] = []
        real_post = self.fx.github_work_tracking.post_progress

        def spy(experiment_id, state, *, detail=None):
            self.progress.append((experiment_id, state, detail))
            return real_post(experiment_id, state, detail=detail)

        patcher = patch.object(self.fx.github_work_tracking, "post_progress", side_effect=spy)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _adopt(self, experiment_id: str, lines: int):
        self.fx.create_experiment(
            experiment_id=experiment_id,
            changed_files=["sized_change.py"],
            mutate={"sized_change.py": _sized_content(lines)},
        )
        self.fx.adoption_service.start_adoption(experiment_id)
        return self.fx.wait_terminal(experiment_id, timeout=60)

    def _assert_stopped_before_review(self, adoption, experiment_id, prefix):
        self.assertEqual(adoption.status, ADOPTION_NEEDS_REVIEW)
        self.assertTrue(adoption.reason.startswith(prefix), adoption.reason)
        self.assertEqual(self.reviewer.calls, [])
        # Nothing was published: no PR, no merge, main unchanged.
        self.assertEqual(self.fx.github_api.pulls, [])
        self.assertFalse(any(m == "PUT" and p.endswith("/merge") for m, p, _ in self.fx.github_api.calls))
        # Branch and integration worktree are kept for the split.
        branch = f"exp-{experiment_id[:8]}"
        self.assertEqual(git(self.fx.repo, "rev-parse", "--verify", branch, check=False).returncode, 0)
        self.assertTrue(adoption.diagnostic_worktree_path)
        self.assertTrue(Path(adoption.diagnostic_worktree_path).exists())
        # The reason is written on the issue.
        states = [(state, detail) for exp, state, detail in self.progress if exp == experiment_id]
        self.assertIn("needs_review", [s for s, _ in states])
        detail = next(d for s, d in states if s == "needs_review")
        self.assertIn(prefix, detail or "")

    def test_301_lines_never_reach_the_reviewer(self):
        experiment_id = "1" * 32
        adoption = self._adopt(experiment_id, 301)

        self._assert_stopped_before_review(adoption, experiment_id, "diff_too_large:")
        # #1207: the reason names the biggest file so the planner splits along it.
        self.assertTrue(
            adoption.reason.startswith("diff_too_large: 301 lines > 300; split the issue"),
            adoption.reason,
        )
        self.assertIn("[biggest: sized_change.py:+301/-0]", adoption.reason)
        # The integrated commit is recorded, so the stop is attributable.
        self.assertTrue(adoption.integrated_commit_sha)

    def test_120_lines_are_reviewed_once_as_before(self):
        experiment_id = "2" * 32
        adoption = self._adopt(experiment_id, 120)

        self.assertEqual(adoption.status, STATUS_ADOPTED, adoption.reason)
        self.assertEqual(len(self.reviewer.calls), 1)

    def test_env_zero_turns_the_guard_off(self):
        os.environ[rss.PRE_REVIEW_MAX_DIFF_LINES_ENV] = "0"
        experiment_id = "3" * 32
        with patch.object(rss, "measure_review_diff", side_effect=AssertionError("measured")):
            adoption = self._adopt(experiment_id, 301)

        self.assertEqual(adoption.status, STATUS_ADOPTED, adoption.reason)
        self.assertEqual(len(self.reviewer.calls), 1)

    def test_env_overrides_the_threshold(self):
        os.environ[rss.PRE_REVIEW_MAX_DIFF_LINES_ENV] = "100"
        experiment_id = "4" * 32
        adoption = self._adopt(experiment_id, 120)

        self.assertTrue(
            adoption.reason.startswith("diff_too_large: 120 lines > 100; split the issue"),
            adoption.reason,
        )
        self.assertIn("[biggest: sized_change.py:+120/-0]", adoption.reason)
        self.assertEqual(self.reviewer.calls, [])

    def test_the_counted_diff_is_the_reviewed_diff(self):
        """The guard measures the same base and tree the reviewer gets, with
        the review_size_stats rule; the count equals parse_numstat on it."""
        measured: list[tuple[str, str, rss.DiffSize]] = []
        real_measure = rss.measure_review_diff

        def spy(worktree_path, base_sha, **kwargs):
            result = real_measure(worktree_path, base_sha, **kwargs)
            measured.append((worktree_path, base_sha, result[0]))
            return result

        experiment_id = "5" * 32
        with patch.object(rss, "measure_review_diff", side_effect=spy):
            adoption = self._adopt(experiment_id, 250)

        self.assertEqual(adoption.status, STATUS_ADOPTED, adoption.reason)
        self.assertEqual(len(measured), 1)
        worktree, base, size = measured[0]
        self.assertEqual(len(self.reviewer.calls), 1)
        call = self.reviewer.calls[0]
        self.assertEqual(call["worktree_path"], worktree)
        self.assertEqual(call["base_sha"], base)
        self.assertTrue(base)
        self.assertEqual(size, rss.DiffSize(1, 250, 0))

    def test_count_matches_parse_numstat_on_the_kept_tree(self):
        experiment_id = "6" * 32
        adoption = self._adopt(experiment_id, 333)
        self._assert_stopped_before_review(adoption, experiment_id, "diff_too_large:")
        tree = adoption.diagnostic_worktree_path
        base = git(self.fx.repo, "rev-parse", "origin/main").stdout.strip()
        numstat = git(Path(tree), "diff", "--numstat", f"{base}...HEAD").stdout
        self.assertEqual(rss.parse_numstat(numstat).lines, 333)
        self.assertEqual(rss.measure_review_diff(tree, base)[0].lines, 333)
        self.assertIn("333 lines", adoption.reason)

    def test_unmeasurable_diff_fails_closed(self):
        experiment_id = "7" * 32
        broken = MagicMock(side_effect=subprocess.CalledProcessError(128, ["git"], stderr="fatal: bad object"))
        with patch.object(rss, "measure_review_diff", broken):
            adoption = self._adopt(experiment_id, 10)

        self._assert_stopped_before_review(adoption, experiment_id, "diff_size_unmeasured:")
        self.assertIn(rss.PRE_REVIEW_MAX_DIFF_LINES_ENV, adoption.reason)
        self.assertEqual(broken.call_count, rss.PRE_REVIEW_MEASURE_ATTEMPTS)

    def test_a_transient_measurement_failure_is_retried(self):
        experiment_id = "8" * 32
        real_measure = rss.measure_review_diff
        calls = {"n": 0}

        def flaky(worktree_path, base_sha, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise subprocess.TimeoutExpired(["git"], 60)
            return real_measure(worktree_path, base_sha, **kwargs)

        with patch.object(rss, "measure_review_diff", side_effect=flaky):
            adoption = self._adopt(experiment_id, 20)

        self.assertEqual(adoption.status, STATUS_ADOPTED, adoption.reason)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(len(self.reviewer.calls), 1)

    def test_a_crash_inside_the_guard_fails_closed(self):
        experiment_id = "9" * 32
        with patch.object(rss, "pre_review_check", side_effect=RuntimeError("git exploded")):
            adoption = self._adopt(experiment_id, 10)

        self.assertEqual(adoption.status, ADOPTION_NEEDS_REVIEW)
        self.assertTrue(adoption.reason.startswith("diff_size_unmeasured:"), adoption.reason)
        self.assertIn("RuntimeError", adoption.reason)
        self.assertEqual(self.reviewer.calls, [])

    def test_a_rerun_does_not_spend_a_review_or_publish(self):
        """A second start on the stopped adoption stays stopped and terminal."""
        experiment_id = "a" * 32
        adoption = self._adopt(experiment_id, 400)
        self.assertEqual(adoption.status, ADOPTION_NEEDS_REVIEW)

        assessment = self.fx.adoption_service.assess_failure(experiment_id)
        self.assertFalse(assessment.retryable)
        try:
            self.fx.adoption_service.start_adoption(experiment_id)
        except Exception:  # noqa: BLE001 - a refusal is fine, a review is not
            pass
        again = self.fx.wait_terminal(experiment_id, timeout=60)

        self.assertEqual(again.status, ADOPTION_NEEDS_REVIEW)
        self.assertTrue(again.reason.startswith("diff_too_large:"))
        self.assertEqual(self.reviewer.calls, [])
        self.assertEqual(self.fx.github_api.pulls, [])

    def test_without_a_reviewer_nothing_is_measured(self):
        """No paid review, nothing to save: behaviour without a reviewer is unchanged."""
        self.fx.adoption_service.reviewer = None
        experiment_id = "b" * 32
        with patch.object(rss, "measure_review_diff", side_effect=AssertionError("measured")):
            adoption = self._adopt(experiment_id, 301)
        self.assertEqual(adoption.status, STATUS_ADOPTED, adoption.reason)


# ---------------------------------------------------------------------------
# Verification stage: the early stop
# ---------------------------------------------------------------------------


class VerificationStageTests(_EnvIsolation):
    """The early guard in _verify (#1178) on the experiment worktree."""

    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.repo_root = root / "repo"
        self.repo_root.mkdir()
        _init_git_repo(self.repo_root)
        self.db_path = str(root / "agent.db")
        self.worktrees_root = str(root / "worktrees")

    def _make_service(self, implementation_side_effect) -> ExperimentService:
        selection_worker = MagicMock()
        selection_worker.run.return_value = _make_result(final_message="Research summary: x")
        plan_worker = MagicMock()
        plan_worker.run.return_value = _make_result()
        implementation_worker = MagicMock()
        implementation_worker.run.side_effect = implementation_side_effect
        service = ExperimentService(
            selection_worker=selection_worker,
            plan_worker_factory=lambda scratch: plan_worker,
            worker_factory=lambda path: implementation_worker,
            db_path=self.db_path,
            repo_root=str(self.repo_root),
            worktrees_root=self.worktrees_root,
        )
        service.test_python_executable = sys.executable
        self.addCleanup(service.close)
        return service

    def _run_experiment(self, line_count: int):
        service = self._make_service(_write_sized_file_side_effect(line_count))
        exp = service.create_experiment(goal="g")
        result = service.run_experiment(exp.id)
        return service, exp, result

    def test_301_lines_end_needs_review_with_the_split_reason(self):
        service, exp, result = self._run_experiment(301)

        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
        # #1207: the reason names the biggest file so the planner splits along it.
        self.assertTrue(
            result.error.startswith("diff_too_large: 301 lines > 300; split the issue"),
            result.error,
        )
        self.assertIn("[biggest: sized_change.py:+301/-0", result.error)
        self.assertTrue(rss.is_pre_review_size_stop(result.error))
        # The worktree (and its branch) are kept.
        self.assertTrue(Path(service.get_experiment(exp.id).worktree_path).exists())

    def test_120_lines_pass_on_to_adoption(self):
        _service, _exp, result = self._run_experiment(120)
        self.assertEqual(result.status, STATUS_SUCCEEDED)

    def test_env_zero_disables_the_early_stop(self):
        os.environ[rss.PRE_REVIEW_MAX_DIFF_LINES_ENV] = "0"
        _service, _exp, result = self._run_experiment(301)
        self.assertEqual(result.status, STATUS_SUCCEEDED)

    def test_an_unmeasurable_diff_does_not_move_on(self):
        with patch.object(ExperimentService, "_verification_numstat", return_value=None):
            _service, _exp, result = self._run_experiment(10)

        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
        self.assertTrue(result.error.startswith("diff_size_unmeasured:"), result.error)

    def test_one_failed_measurement_is_retried(self):
        real = ExperimentService._verification_numstat
        state = {"guard_calls": 0, "calls": 0}

        def flaky(self_, experiment_id, worktree_path, elog):
            state["calls"] += 1
            # The first call stores the size (#821); the next is the guard's.
            if state["calls"] == 2:
                return None
            return real(self_, experiment_id, worktree_path, elog)

        with patch.object(ExperimentService, "_verification_numstat", flaky):
            _service, _exp, result = self._run_experiment(10)

        self.assertEqual(result.status, STATUS_SUCCEEDED, result.error)
        self.assertEqual(state["calls"], 3)

    def test_a_diff_grown_during_the_tests_is_counted(self):
        """The guard measures after the tests, not the pre-test snapshot."""
        real = ExperimentService._verification_numstat
        state = {"calls": 0}

        def grow(self_, experiment_id, worktree_path, elog):
            state["calls"] += 1
            if state["calls"] == 2:
                (Path(worktree_path) / "grown.py").write_text(_sized_content(250))
            return real(self_, experiment_id, worktree_path, elog)

        with patch.object(ExperimentService, "_verification_numstat", grow):
            _service, _exp, result = self._run_experiment(100)

        self.assertEqual(result.status, STATUS_NEEDS_REVIEW)
        self.assertTrue(
            result.error.startswith("diff_too_large: 350 lines > 300; split the issue"),
            result.error,
        )
        # #1207: the biggest file is the one grown during the tests.
        self.assertIn("[biggest: grown.py:+250/-0, sized_change.py:+100/-0", result.error)


# ---------------------------------------------------------------------------
# review_size_stats helpers
# ---------------------------------------------------------------------------


class HelperTests(_EnvIsolation):
    def test_threshold_defaults_and_overrides(self):
        self.assertEqual(rss.pre_review_max_diff_lines(), 300)
        for raw, expected in (("0", 0), ("42", 42), ("bogus", 300), ("-5", 0)):
            with self.subTest(raw=raw), patch.dict(os.environ, {rss.PRE_REVIEW_MAX_DIFF_LINES_ENV: raw}):
                self.assertEqual(rss.pre_review_max_diff_lines(), expected)
        with patch.dict(os.environ, {rss.SPLIT_DIFF_LINES_ENV: "450"}):
            self.assertEqual(rss.pre_review_max_diff_lines(), 450)

    def test_reason_format_and_detection(self):
        reason = rss.pre_review_diff_too_large_reason(301, 300)
        self.assertEqual(reason, "diff_too_large: 301 lines > 300; split the issue")
        self.assertTrue(rss.is_pre_review_size_stop(None, reason))
        self.assertFalse(rss.is_pre_review_size_stop("diff_size_unmeasured: x", None, ""))

    def test_boundary_is_strictly_over(self):
        exactly = rss.pre_review_check(".", "b", threshold=300, measure=lambda *_: rss.DiffSize(1, 300, 0))
        over = rss.pre_review_check(".", "b", threshold=300, measure=lambda *_: rss.DiffSize(2, 200, 101))
        self.assertTrue(exactly.allowed)
        self.assertFalse(over.allowed)
        self.assertEqual(over.reason, "diff_too_large: 301 lines > 300; split the issue")

    def test_disabled_check_never_measures(self):
        check = rss.pre_review_check(".", "b", threshold=0, measure=MagicMock(side_effect=AssertionError))
        self.assertTrue(check.allowed)

    def test_measurement_matches_parse_numstat_with_binary_and_removals(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            git(repo, "init", "-b", "main")
            git(repo, "config", "user.email", "t@example.com")
            git(repo, "config", "user.name", "T")
            (repo / "a.py").write_text(_sized_content(50))
            git(repo, "add", ".")
            git(repo, "commit", "-m", "base")
            base = git(repo, "rev-parse", "HEAD").stdout.strip()
            (repo / "a.py").write_text(_sized_content(20))
            (repo / "b.bin").write_bytes(b"\x00\x01\x02")
            (repo / "c.py").write_text(_sized_content(7))
            git(repo, "add", ".")
            git(repo, "commit", "-m", "change")

            numstat = git(repo, "diff", "--numstat", f"{base}...HEAD").stdout
            expected = rss.parse_numstat(numstat)
            size, files = rss.measure_review_diff(str(repo), base)
            self.assertEqual(size, expected)
            self.assertEqual(files, rss.parse_numstat_files(numstat))
            self.assertEqual(expected, rss.DiffSize(3, 7, 30))
            # Without a base the reviewer shows HEAD alone; so does the guard.
            self.assertEqual(rss.measure_review_diff(str(repo), "")[0], expected)


# ---------------------------------------------------------------------------
# Planner: [split required] after a single stop
# ---------------------------------------------------------------------------


class PlannerSplitTests(_EnvIsolation):
    ISSUES = [{"number": 1017, "author": {"login": "tire0011"}, "title": "Wide issue", "body": ""}]

    def setUp(self):
        super().setUp()
        self.fx = InitiativeFixture()

    def _service(self):
        self.fx.adoption.assess_failure = lambda _id: SimpleNamespace(retryable=False)
        svc = self.fx.service(issue_lister=lambda: [dict(i) for i in self.ISSUES],
                              issue_commenter=lambda *_: None)
        self.addCleanup(svc.close)
        return svc

    def _link(self, exp_id):
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.execute("INSERT INTO github_experiment_links (experiment_id, issue_number) VALUES (?, 1017)",
                         (exp_id,))

    def test_one_adoption_stop_marks_the_issue_for_a_split(self):
        self.fx.add_experiment("e1", "succeeded", adoption="needs_review")
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.execute("UPDATE experiment_adoptions SET reason = ? WHERE experiment_id = 'e1'",
                         ("diff_too_large: 563 lines > 300; split the issue",))
        self._link("e1")

        blocked, exhausted = self._service()._issue_attempts()

        self.assertIn(1017, blocked)
        self.assertTrue(exhausted[1017]["split_guard"])
        self.assertIn("diff_too_large: 563 lines", exhausted[1017]["last_reason"])

    def test_one_verification_stop_marks_the_issue_for_a_split(self):
        self.fx.add_experiment("e1", "needs_review")
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.execute("UPDATE experiments SET error = ? WHERE id = 'e1'",
                         ("diff_too_large: 406 lines > 300; split the issue",))
        self._link("e1")

        _blocked, exhausted = self._service()._issue_attempts()

        self.assertTrue(exhausted[1017]["split_guard"])

    def test_an_unmeasured_stop_is_an_ordinary_attempt(self):
        self.fx.add_experiment("e1", "succeeded", adoption="needs_review")
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.execute("UPDATE experiment_adoptions SET reason = ? WHERE experiment_id = 'e1'",
                         ("diff_size_unmeasured: git failed",))
        self._link("e1")

        blocked, exhausted = self._service()._issue_attempts()

        self.assertNotIn(1017, exhausted)
        self.assertNotIn(1017, blocked)


if __name__ == "__main__":
    unittest.main()
