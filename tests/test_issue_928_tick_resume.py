"""#928: the tick calls resume_interrupted once before planning.

While a resume is in progress the tick starts no new experiment (a paid
start) for the same issue, posts one marker-keyed issue comment ("resumed
after restart, no new paid start"), and logs the ``experiment_resumed``
activity event with the outcome (passed/failed). Each passed resume is one
paid start saved; the count is exposed on the status issue.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import ExitStack, closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import nexus_tick
from modules.experiment_adoption_service import ExperimentAdoptionService
from modules.experiment_service.resume import resume_interrupted
from modules import nexus_status_issue
from modules.experiment_service import (
    STATUS_FAILED,
    STATUS_IMPLEMENTING,
    STATUS_INTERRUPTED,
    STATUS_SUCCEEDED,
    STATUS_VERIFYING,
    ExperimentAlreadyActiveError,
    ExperimentService,
)
from modules.nexus_initiative import InitiativeDecision, NexusInitiativeService
from modules.nexus_planner import PlanChoice

NOW = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
ISSUE = 928
TEST_REPOSITORY = "tire0011/agent-lab"
_RUN = subprocess.run
_CID = ("-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q")


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


class _RaisingWorker:
    """Fake coding worker that fails the test on any call."""

    def __getattr__(self, name: str):
        def _raise(*args, **kwargs):
            raise AssertionError(f"coding-provider call during resume: {name}")
        return _raise


def _raising_factory(_path: str):
    return _RaisingWorker()


class GhFake:
    """gh CLI stand-in: answers issue comment reads, records comment writes."""

    def __init__(self, comments: dict[int, list[str]] | None = None):
        self.comments = comments or {}
        self.timeout_after_post = False
        self.fail_lookup = False
        self.malformed = False
        self.posted: list[tuple[int, str]] = []

    def __call__(self, argv, **kwargs):
        if argv[:3] == ["gh", "issue", "view"]:
            number = int(argv[3])
            if self.fail_lookup:
                raise subprocess.CalledProcessError(1, argv)
            bodies = self.comments.get(number, [])
            # gh issue view --json comments returns an object holding the list;
            # anything else must not be read as "marker missing".
            payload = [{"body": body} for body in bodies] if self.malformed else {
                "comments": [{"body": body} for body in bodies],
            }
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(payload),
                stderr="",
            )
        if argv[:3] == ["gh", "issue", "comment"]:
            number, body = int(argv[3]), argv[argv.index("--body") + 1]
            self.posted.append((number, body))
            self.comments.setdefault(number, []).append(body)
            if self.timeout_after_post:
                raise subprocess.TimeoutExpired(argv, 60)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return _RUN(argv, **kwargs)


class RecordingController:
    def __init__(self) -> None:
        self.issues: list[int] = []

    def handle_issue(self, number: int, *, title: str, body: str, **kwargs) -> None:
        self.issues.append(number)

    def handle_idea(self, idea_id: str) -> None:
        pass


class FakePlanner:
    """Picks the first offered issue; records what it was offered."""

    def __init__(self) -> None:
        self.offers: list[list[int]] = []

    def choose(self, issues, **kwargs):
        offered = [int(i["number"]) for i in issues]
        self.offers.append(offered)
        if not offered:
            return None
        return PlanChoice(issue=offered[0], reason="first")


def _approve_issue(db_path: str, issue: dict) -> None:
    from modules import issue_approvals

    conn = sqlite3.connect(db_path)
    try:
        issue_approvals.ensure_issue_approvals_table(conn)
        issue_approvals.record_decision(
            conn,
            repository=TEST_REPOSITORY,
            issue_number=int(issue["number"]),
            status="approved",
            content_hash=issue_approvals.issue_content_hash(
                str(issue.get("title") or ""), str(issue.get("body") or "")
            ),
        )
    finally:
        conn.close()


def _issue(number: int = ISSUE) -> dict:
    return {
        "number": number,
        "title": "Resume me",
        "body": "Do the thing",
        "labels": [],
        "author": {"login": "tire0011"},
        "createdAt": NOW.isoformat(),
        "comments": [],
    }


class _ResumeTickFixture(unittest.TestCase):
    """Real ExperimentService with raising workers plus a real initiative service."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.root = root
        self.db_path = str(root / "agent.db")
        self.repo_root = str(root)
        self.service = ExperimentService(
            selection_worker=_RaisingWorker(),
            worker_factory=_raising_factory,
            local_worker_factory=_raising_factory,
            plan_worker_factory=_raising_factory,
            timing_repair_worker_factory=_raising_factory,
            db_path=self.db_path,
            repo_root=self.repo_root,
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
        _git(self.base, *_CID, "-m", "base")
        self.base_sha = _git(self.base, "rev-parse", "HEAD")
        self.worktree = root / "wt"
        _git(root, "clone", "-q", str(self.base), str(self.worktree))
        self.controller = RecordingController()
        self.planner = FakePlanner()
        self.initiative = self._initiative_service()
        self.addCleanup(self.initiative.close)

    def _initiative_service(self, issue_lister=None) -> NexusInitiativeService:
        base_issue = _issue()

        def seeded_lister():
            issues = issue_lister() if issue_lister is not None else [base_issue]
            for issue in issues:
                from modules import issue_approvals

                number = issue.get("number")
                if number is not None and not issue_approvals.get_approval(
                    self.service._conn, TEST_REPOSITORY, number,
                ):
                    _approve_issue(self.db_path, issue)
            return issues

        return NexusInitiativeService(
            db_path=self.db_path,
            experiment_service=self.service,
            adoption_service=None,
            controller=self.controller,
            issue_lister=seeded_lister,
            idea_lister=lambda: [],
            planner=self.planner,
            reflection_sweep=lambda **kwargs: None,
            lessons_sweep=lambda **kwargs: None,
            repository=TEST_REPOSITORY,
            daily_budget=5,
        )

    def _park(self, goal=None, *, status=STATUS_VERIFYING, finished=True, worktree=None) -> str:
        exp = self.service.create_experiment(goal or f"GitHub Issue #{ISSUE}: resume me")
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status=?, worktree_path=?, base_commit_sha=?, "
                "implementation_ended_at=? WHERE id=?",
                (status, str(worktree or self.worktree), self.base_sha,
                 NOW.isoformat() if finished else None, exp.id),
            )
        self.assertIn(exp.id, self.service.mark_interrupted_experiments_failed())
        return exp.id

    def _feature(self):
        (self.worktree / "feature.py").write_text("x = 1\n", encoding="utf-8")

    def _row(self, experiment_id):
        return self.service._conn.execute(
            "SELECT * FROM experiments WHERE id=?", (experiment_id,)
        ).fetchone()

    def _events(self, experiment_id=None):
        return [
            event for event in self.service.list_activity(experiment_id=experiment_id)
            if event["event"] == "experiment_resumed"
        ]

    def _fake_verify(self, status: str) -> MagicMock:
        def verify(experiment_id, worktree_path, elog, **kwargs):
            self.service._force_status(
                experiment_id, status, ended_at=NOW.isoformat(),
                error=None if status == STATUS_SUCCEEDED else "tests failed",
            )
            return self.service.get_experiment(experiment_id)
        self.service._verify = MagicMock(side_effect=verify)
        return self.service._verify

    def _tick(self, gh, *args):
        with ExitStack() as stack:
            stack.enter_context(patch.object(nexus_tick, "_build_service", return_value=self.initiative))
            stack.enter_context(patch.object(self.initiative, "close"))
            stack.enter_context(patch.object(nexus_tick.subprocess, "run", new=gh))
            for name in (
                "_reconcile_stale_claims", "_wait_for_experiments", "_retire_parked_experiments",
                "_cleanup_expired_worktrees", "_prune_test_tmp", "_prune_old_logs", "_update_clis",
                "_weekly_review", "_outlook", "_shadow_replay", "_notify",
            ):
                stack.enter_context(patch.object(nexus_tick, name))
            for name in ("_health_check", "_stall_alarm"):
                stack.enter_context(patch.object(nexus_tick, name, return_value=None))
            stack.enter_context(patch("modules.main_guard.guard_main", return_value=None))
            stack.enter_context(patch("modules.nexus_status_issue.update_for"))
            return nexus_tick.main(["--db-path", self.db_path, "--repo-root", self.repo_root, *args])


class TickResumeTests(_ResumeTickFixture):
    def setUp(self):
        super().setUp()
        self.capability = MagicMock(return_value=InitiativeDecision("idle"))
        self.initiative.resume_blocked_capability = self.capability

    def test_restart_produces_a_resume_and_tick_prioritizes_it_over_paid_work(self):
        self._feature()
        experiment_id = self._park()
        self.assertEqual(self._row(experiment_id)["status"], STATUS_INTERRUPTED)
        self.assertEqual(self._row(experiment_id)["resume_pending"], 1)
        self.assertEqual(self.service.mark_interrupted_experiments_failed(), [])
        verify = self._fake_verify(STATUS_SUCCEEDED)
        self.capability.return_value = InitiativeDecision("dispatched")
        gh = GhFake()

        with patch("modules.experiment_service.resume.resume_interrupted",
                   wraps=resume_interrupted) as resume:
            self.assertEqual(self._tick(gh), 0)
            resume.assert_called_once()

        verify.assert_called_once()
        self.capability.assert_not_called()
        self.assertEqual(self.planner.offers, [])
        self.assertEqual(self.controller.issues, [])
        event, = self._events(experiment_id)
        self.assertEqual(event["message"], "outcome=passed")
        self.assertEqual(event["to_status"], STATUS_SUCCEEDED)
        (number, body), = gh.posted
        self.assertEqual(number, ISSUE)
        self.assertIn(nexus_tick._resume_marker(experiment_id), body)
        self.assertIn("resumed after restart, no new paid start", body)

    def test_no_pending_work_plans_and_dispatches_as_before(self):
        gh = GhFake()
        self.assertEqual(self._tick(gh), 0)
        self.capability.assert_called_once()
        self.assertEqual(self.controller.issues, [ISSUE])
        self.assertEqual(self.planner.offers, [[ISSUE]])
        self.assertEqual(gh.posted, [])
        self.assertEqual(self._events(), [])

    def test_comment_and_event_posted_once_when_tick_runs_twice(self):
        self._feature()
        experiment_id = self._park()
        verify = self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake()

        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(len(gh.posted), 1)
        self.assertEqual(len(self._events(experiment_id)), 1)
        self.assertEqual(self._row(experiment_id)["resume_comments_delivered"], 1)

        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(len(gh.posted), 1)
        self.assertEqual(len(self._events(experiment_id)), 1)
        verify.assert_called_once()

    def test_malformed_comment_response_defers_instead_of_posting(self):
        self._feature()
        experiment_id = self._park()
        self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake()
        gh.malformed = True

        # An unparsable comment list must not be read as "marker missing":
        # nothing is posted and delivery is retried on the next tick.
        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(gh.posted, [])
        self.assertIsNone(self._row(experiment_id)["resume_comments_delivered"])
        self.assertEqual(len(self._events(experiment_id)), 1)

        gh.malformed = False
        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(len(gh.posted), 1)
        self.assertIn(nexus_tick._resume_marker(experiment_id), gh.posted[0][1])
        self.assertEqual(self._row(experiment_id)["resume_comments_delivered"], 1)

    def test_two_resumes_on_the_same_issue_get_distinct_markers(self):
        self._feature()
        # Create both rows first: a pending resume blocks any new experiment,
        # so they are parked together by one restart reconciliation pass. The
        # second row is inserted directly because create_experiment refuses a
        # second run for an issue that already has one.
        first = self.service.create_experiment("GitHub Issue #928: resume me")
        second_id = "secondresume0000000000000000000000aa"
        with self.service._conn:
            self.service._conn.execute(
                "INSERT INTO experiments (id, goal, status, created_at, complexity, "
                "source_type, source_id) VALUES (?, ?, 'queued', ?, 'small', 'issue', ?)",
                (second_id, "GitHub Issue #928: resume me again", NOW.isoformat(), str(ISSUE)),
            )
        with self.service._conn:
            for exp_id in (first.id, second_id):
                self.service._conn.execute(
                    "UPDATE experiments SET status=?, worktree_path=?, base_commit_sha=?, "
                    "implementation_ended_at=? WHERE id=?",
                    (STATUS_VERIFYING, str(self.worktree), self.base_sha, NOW.isoformat(), exp_id),
                )
        self.assertEqual(
            sorted(self.service.mark_interrupted_experiments_failed()), sorted([first.id, second_id]),
        )
        verify = self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake()

        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(self._tick(gh), 0)

        self.assertEqual(verify.call_count, 2)
        self.assertEqual({event["entity_id"] for event in self._events()}, {first.id, second_id})
        self.assertEqual(len(gh.posted), 2)
        markers = [nexus_tick._resume_marker(experiment_id) for experiment_id in (first.id, second_id)]
        self.assertEqual({body for _number, body in gh.posted},
                         {f"{marker}\n{nexus_tick.RESUME_COMMENT_TEXT}\n\n"
                          f"Experiment `{experiment_id[:8]}` resume outcome: passed."
                          for marker, experiment_id in zip(markers, (first.id, second_id))})
        # The resumed issue never got a new paid start while either resume ran.
        self.assertEqual(self.controller.issues, [])
        self.assertEqual(self.planner.offers, [])

    def test_failed_resume_excludes_only_linked_issues(self):
        self._feature()
        experiment_id = self._park(f"GitHub Issue #{ISSUE}: requires #929")
        self._fake_verify("needs_review")
        for number in (ISSUE, 929, 930):
            _approve_issue(self.db_path, _issue(number))
        self.initiative._issue_lister = lambda: [_issue(ISSUE), _issue(929), _issue(930)]
        with self.service._conn:
            self.service._conn.execute(
                "CREATE TABLE github_issue_progress (experiment_id TEXT, issue_number INTEGER)"
            )
            self.service._conn.execute(
                "INSERT INTO github_issue_progress VALUES (?, 930)", (experiment_id,),
            )
        gh = GhFake()
        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(self.planner.offers, [[929]])
        self.assertEqual(self.controller.issues, [929])
        self.assertEqual([number for number, _ in gh.posted], [ISSUE, 930])
        self.assertEqual([e["message"] for e in self._events(experiment_id)], ["outcome=failed"])

    def test_second_tick_reconciles_accepted_comment_after_timeout(self):
        self._feature()
        experiment_id = self._park()
        verify = self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake()
        gh.timeout_after_post = True

        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(len(gh.posted), 1)
        self.assertIsNone(self._row(experiment_id)["resume_comments_delivered"])
        self.assertEqual(self._tick(gh), 0)

        self.assertEqual(self._row(experiment_id)["resume_comments_delivered"], 1)
        self.assertEqual(len(gh.posted), 1)
        self.assertEqual(len(self._events(experiment_id)), 1)
        verify.assert_called_once()

    def test_lookup_failure_defers_comment_and_other_run_marker_does_not_match(self):
        self._feature()
        experiment_id = self._park()
        self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake({ISSUE: [nexus_tick._resume_marker("another-experiment")]})
        gh.fail_lookup = True
        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(gh.posted, [])
        self.assertIsNone(self._row(experiment_id)["resume_comments_delivered"])

        gh.fail_lookup = False
        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(len(gh.posted), 1)
        self.assertIn(nexus_tick._resume_marker(experiment_id), gh.posted[0][1])

    def test_activity_insert_failure_retries_reporting_without_verification(self):
        from modules.run_store import insert_activity

        self._feature()
        experiment_id = self._park()
        verify = self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake()

        def fail_resume_event(conn, **kwargs):
            if kwargs["event"] == "experiment_resumed":
                raise sqlite3.OperationalError("activity insert failed")
            return insert_activity(conn, **kwargs)

        with patch("modules.run_store.insert_activity", side_effect=fail_resume_event):
            self.assertEqual(self._tick(gh), 0)
        self.assertEqual(self._events(experiment_id), [])
        self.assertEqual(gh.posted, [])
        self.assertEqual(self._row(experiment_id)["resume_finished_status"], STATUS_SUCCEEDED)

        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(len(self._events(experiment_id)), 1)
        self.assertEqual(len(gh.posted), 1)
        verify.assert_called_once()

    def test_crash_after_terminal_verdict_recovers_that_verdict(self):
        from modules.experiment_service.resume import resume_interrupted

        self._feature()
        experiment_id = self._park()
        verify = self._fake_verify(STATUS_SUCCEEDED)
        # Simulate the process disappearing before any reporting code executes.
        self.assertEqual(resume_interrupted(self.service, NOW), experiment_id)
        self.assertEqual(self._events(experiment_id), [])

        gh = GhFake()
        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(len(gh.posted), 1)
        self.assertEqual([e["message"] for e in self._events(experiment_id)], ["outcome=passed"])
        verify.assert_called_once()

    def test_failed_status_write_keeps_claim_busy_and_recovers_on_the_next_tick(self):
        self._feature()
        experiment_id = self._park()
        gh = GhFake()
        self.service._conn.execute("PRAGMA busy_timeout = 0")

        with closing(sqlite3.connect(self.db_path)) as writer:
            def crash_verifier(*args, **kwargs):
                writer.execute("BEGIN IMMEDIATE")
                raise RuntimeError("verifier crashed")

            force_status = self.service._force_status

            def release_lock_after_write_attempt(*args, **kwargs):
                try:
                    return force_status(*args, **kwargs)
                finally:
                    writer.rollback()

            verify = MagicMock(side_effect=crash_verifier)
            self.service._verify = verify
            with (
                patch.object(self.service, "_force_status", side_effect=release_lock_after_write_attempt),
                self.assertLogs("nexus_tick", level="ERROR") as logs,
            ):
                self.assertEqual(self._tick(gh), 1)
        self.assertIn("could not finish an interrupted experiment resume", logs.output[0])
        self.assertIn("sqlite3.OperationalError: database is locked", logs.output[0])
        self.assertEqual(self._row(experiment_id)["status"], STATUS_VERIFYING)
        self.assertEqual(self._row(experiment_id)["resume_count"], 1)
        self.assertEqual(self.service.mark_interrupted_experiments_failed(), [])
        self.assertEqual(self.controller.issues, [])
        self.capability.assert_not_called()

        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(self._row(experiment_id)["status"], STATUS_FAILED)
        self.assertEqual([e["message"] for e in self._events(experiment_id)], ["outcome=failed"])
        self.assertEqual(len(gh.posted), 1)
        self.assertEqual(self.controller.issues, [])
        verify.assert_called_once()

    def test_overlapping_tick_cannot_start_work_once_claim_is_committed(self):
        from modules.experiment_service import resume

        self._feature()
        experiment_id = self._park()
        self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake()
        original = resume._stage_worktree
        other_initiative = self._initiative_service()
        self.addCleanup(other_initiative.close)

        def overlap(*args):
            self.assertEqual(self._row(experiment_id)["resume_pending"], 0)
            self.assertEqual(self._row(experiment_id)["status"], STATUS_VERIFYING)
            self.assertIsNotNone(other_initiative.busy_reason())
            with self.assertRaises(ExperimentAlreadyActiveError):
                self.service.create_experiment("competing experiment", source_type="issue", source_id=str(ISSUE))
            with patch.object(nexus_tick, "_run_tick") as second_tick:
                self.assertEqual(nexus_tick.main([
                    "--db-path", self.db_path, "--repo-root", self.repo_root,
                ]), 0)
                second_tick.assert_not_called()
            return original(*args)

        with patch.object(resume, "_stage_worktree", side_effect=overlap) as stage:
            self.assertEqual(self._tick(gh), 0)
            stage.assert_called_once()
        self.assertEqual(self.controller.issues, [])
        self.assertEqual(len(gh.posted), 1)
        self.assertEqual(self._row(experiment_id)["status"], STATUS_SUCCEEDED)

    def test_pause_stale_service_and_integration_only_leave_claim_unused(self):
        self._feature()
        experiment_id = self._park()
        verify = self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake()

        with patch.object(self.initiative, "_paused", return_value=True):
            self.assertEqual(self._tick(gh), 0)
        with patch.object(self.initiative, "_stale_service_revisions", return_value=("old", "new")):
            self.assertEqual(self._tick(gh), 0)
        with patch.object(self.initiative, "controller", None):
            self.initiative.before_planning = None
            self.assertEqual(self._tick(gh, "--integration-only"), 0)
        verify.assert_not_called()
        self.capability.assert_not_called()
        self.assertEqual(self._row(experiment_id)["resume_pending"], 1)
        self.assertEqual(gh.posted, [])

    def test_explicit_revocation_or_rejection_leaves_claim_unused(self):
        from modules import issue_approvals

        self._feature()
        experiment_id = self._park()
        verify = self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake()

        for status in ("revoked", "rejected"):
            with self.subTest(status=status):
                issue_approvals.record_decision(
                    self.service._conn, repository=TEST_REPOSITORY, issue_number=ISSUE,
                    status=status, content_hash="",
                )
                self.assertEqual(self._tick(gh), 0)
                self.assertEqual(self._row(experiment_id)["resume_pending"], 1)
        verify.assert_not_called()
        self.assertEqual(self.controller.issues, [])
        self.assertEqual(gh.posted, [])

    def test_crash_during_preparation_does_not_retry_it(self):
        from modules.experiment_service import resume

        self._feature()
        _git(self.worktree, "add", "-A")
        _git(self.worktree, *_CID, "-m", "worker commit")
        experiment_id = self._park()
        verify = self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake()
        git_step = resume._git_step

        def interrupt_before_add(args, *rest):
            if args[0] == "add":
                raise KeyboardInterrupt
            return git_step(args, *rest)

        with patch.object(resume, "_git_step", side_effect=interrupt_before_add):
            with self.assertRaises(KeyboardInterrupt):
                self._tick(gh)
        self.assertEqual(_git(self.worktree, "rev-parse", "HEAD"), self.base_sha)
        self.assertEqual(_git(self.worktree, "status", "--short"), "?? feature.py")
        self.assertEqual(self._row(experiment_id)["status"], STATUS_VERIFYING)
        self.assertEqual(self._events(experiment_id), [])

        self.assertEqual(self._tick(gh), 0)
        self.assertEqual([e["message"] for e in self._events(experiment_id)], ["outcome=failed"])
        verify.assert_not_called()
        self.assertEqual(self.controller.issues, [])

    def test_tick_resume_leaves_staged_worker_changes_ready_for_adoption(self):
        self._feature()
        _git(self.worktree, "add", "-A")
        _git(self.worktree, *_CID, "-m", "worker commit")
        worker_tree = _git(self.worktree, "rev-parse", "HEAD^{tree}")
        experiment_id = self._park()

        def verify(experiment_id, worktree_path, elog, **kwargs):
            stat, _, diff_issue = self.service._verification_diff(worktree_path, elog)
            self.assertFalse(diff_issue)
            self.service._force_status(
                experiment_id, STATUS_SUCCEEDED, ended_at=NOW.isoformat(),
                git_status=_git(self.worktree, "status", "--short"),
                diff_stat=stat,
                quality_evaluation_json=json.dumps(
                    {"outcome": "pass", "changed_files": ["feature.py"]}
                ),
            )
            return self.service.get_experiment(experiment_id)

        self.service._verify = MagicMock(side_effect=verify)
        gh = GhFake()
        self.assertEqual(self._tick(gh), 0)
        self.assertEqual(self._tick(gh), 0)
        self.service._verify.assert_called_once()
        self.assertEqual(_git(self.worktree, "rev-parse", "HEAD"), self.base_sha)
        self.assertEqual(_git(self.worktree, "status", "--short"), "A  feature.py")

        adoption = ExperimentAdoptionService(
            experiment_service=self.service, db_path=self.db_path, repo_root=self.repo_root,
        )
        self.addCleanup(adoption.close)
        validation = adoption._validate_startable(experiment_id, persist_review=False)
        self.assertEqual(validation["actual_files"], ["feature.py"])
        self.assertIsNone(validation["committed_commit_sha"])
        self.assertEqual(validation["snapshot"]["tree_sha"], worker_tree)

    def test_restart_parks_committed_work_and_retention_keeps_it_pending(self):
        self._feature()
        _git(self.worktree, "add", "-A")
        _git(self.worktree, *_CID, "-m", "worker commit")
        experiment_id = self._park()

        self.assertEqual(self._row(experiment_id)["resume_pending"], 1)
        self.service.worktrees_root = str(self.root)
        cleanup = self.service.cleanup_expired_worktrees(
            1, now=datetime.now(timezone.utc) + timedelta(days=1),
        )
        self.assertEqual(cleanup.removed, [])
        self.assertEqual(cleanup.errors, {})
        self.assertTrue(self.worktree.is_dir())

    def test_restart_does_not_park_unfinished_or_empty_work(self):
        empty = self._park("empty verification")
        self._feature()
        unfinished = self._park("unfinished verification", finished=False)
        retry = self._park("implementing again", status=STATUS_IMPLEMENTING)
        nested_dir = self.worktree / "plain"
        nested_dir.mkdir()
        nested = self._park("not a worktree", worktree=nested_dir)
        for experiment_id in (empty, unfinished, retry, nested):
            self.assertEqual(self._row(experiment_id)["resume_pending"], 0)


class ResumedCountStatusTests(unittest.TestCase):
    def test_resumed_passed_count_reads_only_passed_events_within_14_days(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_path = str(Path(tmp.name) / "agent.db")
        conn = sqlite3.connect(db_path)
        self.addCleanup(conn.close)
        conn.executescript(
            """
            CREATE TABLE activity_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                event TEXT NOT NULL,
                from_status TEXT NULL,
                to_status TEXT NULL,
                message TEXT NULL
            );
            """
        )
        now = datetime(2026, 12, 6, tzinfo=timezone.utc)
        rows = [
            ((now - timedelta(days=1)).isoformat(), "e1", "experiment_resumed",
             "succeeded", "outcome=passed"),
            ((now - timedelta(days=2)).isoformat(), "e2", "experiment_resumed",
             "failed", "outcome=failed"),
            ((now - timedelta(days=20)).isoformat(), "e3", "experiment_resumed",
             "succeeded", "outcome=passed"),
            ((now - timedelta(days=1)).isoformat(), "e4", "created",
             "queued", "unrelated"),
        ]
        for ts, entity, event, to_status, message in rows:
            conn.execute(
                "INSERT INTO activity_log (timestamp, entity_type, entity_id, event, "
                "to_status, message) VALUES (?, 'experiment', ?, ?, ?, ?)",
                (ts, entity, event, to_status, message),
            )
        conn.commit()

        self.assertEqual(nexus_status_issue.resumed_passed_count(conn, now), 1)

    def test_render_shows_the_resumed_count(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        conn.execute(
            "CREATE TABLE experiments (id TEXT, status TEXT, created_at TEXT, goal TEXT)"
        )
        body = nexus_status_issue.render(
            conn, now=NOW, budget=5, spent=1, paused=False, busy=None, resumed=3,
        )
        self.assertIn("**Resumed after restart:** 3 passed in the last 14 days", body)


if __name__ == "__main__":
    unittest.main()
