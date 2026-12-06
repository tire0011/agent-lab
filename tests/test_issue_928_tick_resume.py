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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import nexus_tick
from modules import nexus_status_issue
from modules.experiment_service import (
    STATUS_INTERRUPTED,
    STATUS_SUCCEEDED,
    ExperimentService,
)
from modules.nexus_initiative import KIND_ISSUE, NexusInitiativeService
from modules.nexus_planner import PlanChoice

NOW = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
ISSUE = 928
TEST_REPOSITORY = "tire0011/agent-lab"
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
        self.posted: list[tuple[int, str]] = []

    def __call__(self, argv, **kwargs):
        if argv[:3] == ["gh", "issue", "view"]:
            number = int(argv[3])
            bodies = self.comments.get(number, [])
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps([{"body": body} for body in bodies]),
                stderr="",
            )
        if argv[:3] == ["gh", "issue", "comment"]:
            self.posted.append((int(argv[3]), argv[argv.index("--body") + 1]))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="[]", stderr="")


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
                if issue.get("number") is not None:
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
            repository=TEST_REPOSITORY,
            daily_budget=5,
        )

    def _park(self) -> str:
        """One experiment row parked as interrupted/resume_pending for issue #928."""
        exp = self.service.create_experiment(f"GitHub Issue #{ISSUE}: resume me")
        with self.service._conn:
            self.service._conn.execute(
                "UPDATE experiments SET status=?, error=?, worktree_path=?, "
                "base_commit_sha=?, resume_pending=1, resume_count=0 WHERE id=?",
                (STATUS_INTERRUPTED, "interrupted by service restart",
                 str(self.worktree), self.base_sha, exp.id),
            )
        return exp.id

    def _fake_verify(self, status: str) -> MagicMock:
        def verify(experiment_id, worktree_path, elog, **kwargs):
            self.service._force_status(
                experiment_id, status, ended_at=NOW.isoformat(),
                error=None if status == STATUS_SUCCEEDED else "tests failed",
            )
            return self.service.get_experiment(experiment_id)
        self.service._verify = MagicMock(side_effect=verify)
        return self.service._verify

    def _resume_and_tick(self, gh: GhFake):
        with patch("nexus_tick.subprocess.run", new=gh):
            resumed = nexus_tick._resume_interrupted(self.initiative, self.repo_root)
            self.initiative.resumed_issue_numbers = resumed
            decision = self.initiative.tick()
        return resumed, decision


class TickResumeTests(_ResumeTickFixture):
    def test_pending_row_is_resumed_and_no_new_paid_start_for_that_issue(self):
        experiment_id = self._park()
        (self.worktree / "feature.py").write_text("x = 1\n", encoding="utf-8")
        verify = self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake()

        resumed, decision = self._resume_and_tick(gh)

        # The parked run was resumed (verified, zero coding-provider calls).
        verify.assert_called_once()
        self.assertEqual(resumed, {ISSUE})
        self.assertEqual(self.service.get_experiment(experiment_id).status, STATUS_SUCCEEDED)
        # The tick planned no new paid start for the same issue: the planner
        # was never even offered it and nothing was dispatched.
        self.assertEqual(self.planner.offers, [])
        self.assertEqual(self.controller.issues, [])
        self.assertNotEqual(decision.decision, "dispatched")
        # The outcome was logged as an activity event.
        events = [e for e in self.service.list_activity(experiment_id=experiment_id)
                  if e["event"] == "experiment_resumed"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["message"], "outcome=passed")
        self.assertEqual(events[0]["to_status"], STATUS_SUCCEEDED)
        # One marker-keyed comment went to the issue.
        self.assertEqual(len(gh.posted), 1)
        number, body = gh.posted[0]
        self.assertEqual(number, ISSUE)
        self.assertIn(nexus_tick.RESUME_MARKER, body)
        self.assertIn("resumed after restart, no new paid start", body)

    def test_failed_resume_logs_outcome_failed_and_still_blocks_the_issue(self):
        experiment_id = self._park()
        (self.worktree / "broken.py").write_text("boom\n", encoding="utf-8")
        self._fake_verify("needs_review")
        gh = GhFake()

        resumed, decision = self._resume_and_tick(gh)

        self.assertEqual(resumed, {ISSUE})
        self.assertEqual(self.controller.issues, [])
        events = [e for e in self.service.list_activity(experiment_id=experiment_id)
                  if e["event"] == "experiment_resumed"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["message"], "outcome=failed")
        self.assertEqual(len(gh.posted), 1)

    def test_tick_without_pending_rows_behaves_as_today(self):
        gh = GhFake()

        resumed, decision = self._resume_and_tick(gh)

        # Nothing was resumed, nothing was commented, and the approved issue
        # is planned and dispatched exactly as before.
        self.assertEqual(resumed, set())
        self.assertEqual(gh.posted, [])
        self.assertEqual(decision.decision, "dispatched")
        self.assertEqual(decision.candidate.kind, KIND_ISSUE)
        self.assertEqual(self.controller.issues, [ISSUE])
        self.assertEqual(self.planner.offers, [[ISSUE]])
        events = [e for e in self.service.list_activity()
                  if e["event"] == "experiment_resumed"]
        self.assertEqual(events, [])

    def test_comment_is_posted_once_even_when_the_tick_runs_twice(self):
        experiment_id = self._park()
        (self.worktree / "feature.py").write_text("x = 1\n", encoding="utf-8")
        self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake()

        with patch("nexus_tick.subprocess.run", new=gh):
            first = nexus_tick._resume_interrupted(self.initiative, self.repo_root)
            second = nexus_tick._resume_interrupted(self.initiative, self.repo_root)

        self.assertEqual(first, {ISSUE})
        # The row was claimed once; the second tick resumes nothing.
        self.assertEqual(second, set())
        self.assertEqual(len(gh.posted), 1)
        self.assertIn(nexus_tick.RESUME_MARKER, gh.posted[0][1])
        events = [e for e in self.service.list_activity(experiment_id=experiment_id)
                  if e["event"] == "experiment_resumed"]
        self.assertEqual(len(events), 1)

    def test_existing_marker_comment_is_not_posted_again(self):
        self._park()
        (self.worktree / "feature.py").write_text("x = 1\n", encoding="utf-8")
        self._fake_verify(STATUS_SUCCEEDED)
        gh = GhFake(comments={ISSUE: [f"{nexus_tick.RESUME_MARKER}\nold comment"]})

        with patch("nexus_tick.subprocess.run", new=gh):
            resumed = nexus_tick._resume_interrupted(self.initiative, self.repo_root)

        self.assertEqual(resumed, {ISSUE})
        self.assertEqual(gh.posted, [])

    def test_main_calls_resume_once_before_planning(self):
        service = SimpleNamespace(
            controller=None,
            experiment_service=None,
            resumed_issue_numbers=None,
            abandoned_work=lambda: [],
            close=lambda: None,
        )
        seen: dict = {}

        def recording_tick():
            seen["resumed_at_tick"] = service.resumed_issue_numbers
            return SimpleNamespace(acted=False, candidate=None, decision="idle", detail="")

        service.tick = recording_tick
        with patch.object(nexus_tick, "_build_service", return_value=service), \
                patch.object(nexus_tick, "_resume_interrupted",
                             return_value={ISSUE}) as resume_mock, \
                patch.object(nexus_tick, "_reconcile_stale_claims"), \
                patch("modules.main_guard.guard_main", return_value=None), \
                patch("modules.nexus_status_issue.update_for"), \
                patch.object(nexus_tick, "_prune_test_tmp"), \
                patch.object(nexus_tick, "_prune_old_logs"), \
                patch.object(nexus_tick, "_update_clis"):
            rc = nexus_tick.main([
                "--db-path", str(self.root / "agent.db"),
                "--repo-root", self.repo_root,
                "--integration-only",
            ])

        self.assertEqual(rc, 0)
        resume_mock.assert_called_once_with(service, self.repo_root)
        # The resumed issues were handed to the service before tick() ran.
        self.assertEqual(seen["resumed_at_tick"], {ISSUE})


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
