"""#815: free local drafts of the next open issue on budget-exhausted ticks.

A temporary git repository holds a ``main`` branch; a temporary SQLite database
holds the ``local_drafts`` table. Fake workers stand in for the local model:
one blocks (to prove the single-flight lock), one writes a change plus a passing
generated test (to prove the handover), one produces nothing.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ.setdefault("AGENT_API_KEY", "test-key")

from fastapi import FastAPI
from fastapi.testclient import TestClient

import api
import nexus_mcp
from modules import issue_approvals, local_draft
from modules.coding_worker import WorkerResult
from modules.nexus_initiative import NexusInitiativeService
from modules.nexus_mcp_tools import READ_ONLY_TOOLS, WRITE_TOOLS
from modules.operations_registry import OperationsRegistry
from modules.run_store import init_db

HEADERS = {"x-api-key": "test-key"}
TEST_REPOSITORY = "tire0011/agent-lab"

ISSUE_BODY = (
    "## Problem\nThe calculator cannot add.\n\n"
    "## Change\n`pkg/calc.py`\n\n"
    "## Test\nAdd a test that add(2, 3) == 5.\n"
)

PASSING_TEST = (
    "import unittest\n\n\n"
    "class TestOk(unittest.TestCase):\n"
    "    def test_ok(self):\n"
    "        self.assertTrue(True)\n"
)


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _write(root, rel, text):
    path = Path(root) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _result(success, *, error=None, timed_out=False, working_dir="/tmp"):
    return WorkerResult(
        success=success, exit_code=0 if success else 1, stdout="", stderr="", runtime_ms=1,
        timed_out=timed_out, stdout_truncated=False, stderr_truncated=False, thread_id=None,
        final_message=None, usage={"total_tokens": 10}, task="t", working_dir=working_dir,
        sandbox="workspace-write", error=error, provider="local",
    )


class FakeClient:
    model = "fake-local-model"


class FakeWorker:
    """Stands in for LocalCodingWorker: writes *changes* and reports *tests*."""

    def __init__(self, *, changes=None, tests=(), block=None, error=None, timed_out=False,
                 sleep=0.0, exception=None, generated_test_file=None):
        self.changes = changes or {}
        self.tests = tuple(tests)
        self.block = block
        self.error = error
        self.timed_out = timed_out
        self.sleep = sleep
        self.exception = exception
        self.generated_test_file = generated_test_file
        self.run_calls = 0
        # Set when run() is entered, so a test can wait for the background
        # draft thread to reach the worker instead of racing its startup.
        self.entered = threading.Event()
        self.generated_tests: tuple[str, ...] = ()
        self.last_task = ""

    def run(self, *, task, working_dir, sandbox, experiment_logger=None, **_):
        self.run_calls += 1
        self.entered.set()
        self.last_task = task
        if self.block is not None:
            self.block.wait(30)
        if self.exception is not None:
            raise self.exception
        if self.sleep:
            time.sleep(self.sleep)
        if self.error:
            return _result(False, error=self.error, timed_out=self.timed_out, working_dir=working_dir)
        for rel, text in self.changes.items():
            _write(working_dir, rel, text)
        self.generated_tests = self.tests
        return _result(True, working_dir=working_dir)


def _candidate(number, body=ISSUE_BODY):
    return SimpleNamespace(
        kind="open_issue", ref=str(number), title=f"Issue {number}", reason="approved open issue",
        payload={"body": body},
    )


class DraftFixture:
    """A temp git repo on ``main`` plus a temp run_store database."""

    def __init__(self, case: unittest.TestCase):
        tmp = tempfile.TemporaryDirectory(prefix="nexus-drafts-")
        case.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = str(self.root / "repo")
        self.db_path = str(self.root / "agent.db")
        Path(self.repo).mkdir(parents=True)
        _git(self.repo, "init", "-b", "main")
        _write(self.repo, "pkg/calc.py", "VERSION = 1\n\n\ndef add(a, b):\n    return 0\n")
        _write(self.repo, "tests/__init__.py", "")
        _write(self.repo, "tests/test_ok.py", PASSING_TEST)
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", "base")
        self.main_sha = _git(self.repo, "rev-parse", "main")
        init_db(self.db_path)

    def commit(self, rel, text, message="move main"):
        _write(self.repo, rel, text)
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", message)
        return _git(self.repo, "rev-parse", "main")

    def draft_rows(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute("SELECT * FROM local_drafts").fetchall()]


class DraftNextTests(unittest.TestCase):
    def setUp(self):
        self.fx = DraftFixture(self)
        self.addCleanup(local_draft.wait_idle, 30)

    def _draft(self, worker, number=815, sha=None):
        factory = MagicMock(return_value=worker)
        with patch.object(local_draft, "_default_worker_factory", factory), \
                patch("modules.llama_cpp_client.LlamaCppClient", FakeClient):
            started = local_draft.draft_next(
                _candidate(number), sha or self.fx.main_sha, self.fx.db_path, repo_root=self.fx.repo,
                client=FakeClient(), worker_factory=factory,
            )
        return started

    def test_draft_runs_in_worktree_and_stores_row_with_diff(self):
        worker = FakeWorker(
            changes={"pkg/calc.py": "VERSION = 2\n\n\ndef add(a, b):\n    return a + b\n",
                     "tests/test_draft_ok.py": PASSING_TEST},
            tests=("tests.test_draft_ok.TestOk.test_ok",),
        )
        self.assertTrue(self._draft(worker))
        local_draft.wait_idle(30)

        rows = self.fx.draft_rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row["issue"], row["main_sha"]), (815, self.fx.main_sha))
        self.assertEqual(row["outcome"], "applied_tests_pass")
        self.assertEqual(row["test_ids_json"], '["tests.test_draft_ok.TestOk.test_ok"]')
        self.assertIn("pkg/calc.py", row["changed_files_json"])
        self.assertGreater(row["seconds"], 0)
        diff_path = row["diff_path"]
        self.assertTrue(diff_path and Path(diff_path).is_file())
        self.assertIn("return a + b", Path(diff_path).read_text())
        # The draft branch and worktree are gone; main is untouched.
        branches = _git(self.fx.repo, "branch", "--list").splitlines()
        self.assertEqual(branches, ["* main"])
        self.assertEqual(_git(self.fx.repo, "rev-parse", "main"), self.fx.main_sha)
        self.assertIn("GitHub Issue #815", worker.last_task)

    def test_single_flight_second_draft_while_one_runs_is_not_started(self):
        block = threading.Event()
        first = FakeWorker(block=block)
        started = self._draft(first)
        self.assertTrue(started)
        # A second draft (other issue) while the first runs: the lock says no.
        second = FakeWorker(changes={"pkg/calc.py": "x = 1\n"})
        factory = MagicMock(return_value=second)
        with patch.object(local_draft, "_default_worker_factory", factory), \
                patch("modules.llama_cpp_client.LlamaCppClient", FakeClient):
            again = local_draft.draft_next(
                _candidate(816), self.fx.main_sha, self.fx.db_path, repo_root=self.fx.repo,
                client=FakeClient(), worker_factory=factory,
            )
        self.assertFalse(again)
        block.set()
        local_draft.wait_idle(30)
        self.assertEqual(first.run_calls, 1)
        self.assertEqual(second.run_calls, 0)
        self.assertEqual(len(self.fx.draft_rows()), 1)

    def test_same_issue_and_sha_is_never_drafted_twice(self):
        worker = FakeWorker(changes={"pkg/calc.py": "x = 1\n"})
        self.assertTrue(self._draft(worker))
        local_draft.wait_idle(30)
        self.assertFalse(self._draft(FakeWorker(), number=815))
        local_draft.wait_idle(30)
        self.assertEqual(len(self.fx.draft_rows()), 1)
        self.assertEqual(worker.run_calls, 1)

    def test_outcome_no_diff_and_not_called(self):
        self.assertTrue(self._draft(FakeWorker(), number=820))
        local_draft.wait_idle(30)
        self.assertEqual(self.fx.draft_rows()[0]["outcome"], "no_diff")
        self.assertIsNone(self.fx.draft_rows()[0]["diff_path"])

        slow = FakeWorker(error="local_too_slow: measured rates cannot afford a useful patch")
        self.assertTrue(self._draft(slow, number=821))
        local_draft.wait_idle(30)
        self.assertEqual(self.fx.draft_rows()[-1]["outcome"], "not_called")

    def test_flag_off_starts_nothing(self):
        with patch.dict(os.environ, {"NEXUS_LOCAL_DRAFTS": "0"}):
            self.assertFalse(local_draft.enabled())
            self.assertFalse(self._draft(FakeWorker()))
            local_draft.wait_idle(30)
        self.assertEqual(self.fx.draft_rows(), [])


class HandoverTests(unittest.TestCase):
    def setUp(self):
        self.fx = DraftFixture(self)
        self.addCleanup(local_draft.wait_idle, 30)

    def _make_draft(self, number=815, sha=None, worker=None):
        worker = worker or FakeWorker(
            changes={"pkg/calc.py": "VERSION = 2\n\n\ndef add(a, b):\n    return a + b\n",
                     "tests/test_draft_ok.py": PASSING_TEST},
            tests=("tests.test_draft_ok.TestOk.test_ok",),
        )
        factory = MagicMock(return_value=worker)
        with patch.object(local_draft, "_default_worker_factory", factory), \
                patch("modules.llama_cpp_client.LlamaCppClient", FakeClient):
            self.assertTrue(local_draft.draft_next(
                _candidate(number), sha or self.fx.main_sha, self.fx.db_path, repo_root=self.fx.repo,
                client=FakeClient(), worker_factory=factory,
            ))
        local_draft.wait_idle(30)
        return worker

    def _experiment(self, number=815, base_sha=None):
        return SimpleNamespace(
            id="e815", source_type="issue", source_id=str(number),
            goal=f"Implement GitHub Issue #{number}: calculator", base_commit_sha=base_sha,
        )

    def _handover_rows(self):
        # A brand-new connection, like any later reader of the run store (#1116).
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute(
                "SELECT * FROM local_draft_handovers").fetchall()]

    def test_draft_lands_in_paid_start_handover(self):
        self._make_draft()
        section = local_draft.handover_for_experiment(
            self._experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo
        )
        self.assertIn("Local draft (model-written, unverified)", section)
        self.assertIn("applied_tests_pass", section)
        self.assertIn("tests.test_draft_ok.TestOk.test_ok", section)
        self.assertIn("return a + b", section)  # the diff is in the section
        task = local_draft.with_local_draft("do the task", section)
        self.assertTrue(task.startswith("do the task"))
        self.assertIn("Local draft (model-written, unverified)", task)

    def test_implementation_prompt_helper_appends_section(self):
        from modules.experiment_service.service_parts.implementation import _with_local_draft

        self._make_draft()
        prompt = _with_local_draft(
            "implement it", self._experiment(), self.fx.db_path, self.fx.repo
        )
        self.assertIn("Local draft (model-written, unverified)", prompt)

    def test_stale_non_rebasing_draft_is_dropped(self):
        self._make_draft()
        # main moves in the very file the draft changed: the diff no longer applies.
        new_sha = self.fx.commit("pkg/calc.py", "VERSION = 3\n\n\ndef add(a, b):\n    return 99\n")
        self.assertNotEqual(new_sha, self.fx.main_sha)
        section = local_draft.handover_for_experiment(
            self._experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo
        )
        self.assertEqual(section, "")

    def test_old_draft_that_rebases_cleanly_is_used(self):
        self._make_draft()
        # main moves in an unrelated file: the draft diff still applies cleanly.
        new_sha = self.fx.commit("README.md", "# moved on\n")
        self.assertNotEqual(new_sha, self.fx.main_sha)
        row = local_draft.draft_for_handover(815, new_sha, db_path=self.fx.db_path, repo_root=self.fx.repo)
        self.assertIsNotNone(row)
        self.assertTrue(row.get("rebased"))
        section = local_draft.handover_for_experiment(
            self._experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo
        )
        self.assertIn("rebased cleanly", section)

    def test_flag_off_means_no_handover(self):
        self._make_draft()
        with patch.dict(os.environ, {"NEXUS_LOCAL_DRAFTS": "0"}):
            section = local_draft.handover_for_experiment(
                self._experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo
            )
        self.assertEqual(section, "")

    def test_applied_tests_pass_handover_records_one_row(self):
        """#1118 (part b of #1104): the chosen draft is recorded, visible on a
        fresh connection."""
        self._make_draft()
        section = local_draft.handover_for_experiment(
            self._experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo
        )
        self.assertTrue(section)
        rows = self._handover_rows()
        self.assertEqual(len(rows), 1)
        draft = self.fx.draft_rows()[0]
        self.assertEqual(rows[0]["experiment_id"], "e815")
        self.assertEqual(rows[0]["issue"], 815)
        self.assertEqual(rows[0]["draft_id"], draft["id"])
        self.assertEqual(rows[0]["draft_outcome"], "applied_tests_pass")
        self.assertEqual(rows[0]["main_sha"], self.fx.main_sha)

    def test_no_diff_draft_gives_empty_section_and_no_row(self):
        self._make_draft(worker=FakeWorker())  # no changes -> outcome no_diff
        self.assertEqual(self.fx.draft_rows()[0]["outcome"], "no_diff")
        section = local_draft.handover_for_experiment(
            self._experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo
        )
        self.assertEqual(section, "")
        self.assertEqual(self._handover_rows(), [])

    def test_repeated_handover_for_same_experiment_keeps_one_row(self):
        self._make_draft()
        first = local_draft.handover_for_experiment(
            self._experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo
        )
        second = local_draft.handover_for_experiment(
            self._experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo
        )
        self.assertTrue(first)
        self.assertEqual(second, first)
        self.assertEqual(len(self._handover_rows()), 1)

    def test_record_handover_failure_still_returns_the_section(self):
        self._make_draft()
        with patch.object(local_draft, "record_handover",
                          side_effect=RuntimeError("boom")):
            section = local_draft.handover_for_experiment(
                self._experiment(), db_path=self.fx.db_path, repo_root=self.fx.repo
            )
        self.assertIn("Local draft (model-written, unverified)", section)
        self.assertIn("applied_tests_pass", section)
        self.assertEqual(self._handover_rows(), [])


class HandoverRecordingTests(unittest.TestCase):
    """#1117 (part a of #1104): record_handover commits through its own connection.

    These tests use only a temporary SQLite file - no git repo, no worker
    thread, no network. The commit-visibility test reads through a NEW
    ``sqlite3.connect`` because the #1116 blocker was a row that was never
    committed and therefore invisible to every later connection.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="nexus-handovers-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db_path = str(self.root / "agent.db")
        init_db(self.db_path).close()

    def _row(self, draft_id=7, outcome="applied_tests_pass", main_sha="abc123"):
        return {"id": draft_id, "outcome": outcome, "main_sha": main_sha}

    def _handover_rows(self, db_path=None):
        # A brand-new connection, like any later reader of the run store.
        with sqlite3.connect(db_path or self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute(
                "SELECT * FROM local_draft_handovers").fetchall()]

    def test_fresh_connection_sees_exactly_one_committed_row(self):
        self.assertTrue(local_draft.record_handover(
            self.db_path, "exp-1117", 1117, self._row()))
        rows = self._handover_rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["experiment_id"], "exp-1117")
        self.assertEqual(row["issue"], 1117)
        self.assertEqual(row["draft_id"], 7)
        self.assertEqual(row["draft_outcome"], "applied_tests_pass")
        self.assertEqual(row["main_sha"], "abc123")
        self.assertTrue(row["created_at"])

    def test_second_call_for_same_experiment_and_draft_leaves_one_row(self):
        self.assertTrue(local_draft.record_handover(
            self.db_path, "exp-1", 815, self._row()))
        # Same (experiment_id, draft_id): INSERT OR IGNORE writes nothing.
        self.assertFalse(local_draft.record_handover(
            self.db_path, "exp-1", 815, self._row()))
        self.assertEqual(len(self._handover_rows()), 1)
        # A different draft or a different experiment still records its own row.
        self.assertTrue(local_draft.record_handover(
            self.db_path, "exp-1", 815, self._row(draft_id=8)))
        self.assertTrue(local_draft.record_handover(
            self.db_path, "exp-2", 815, self._row()))
        self.assertEqual(len(self._handover_rows()), 3)

    def test_missing_directory_returns_false_and_does_not_raise(self):
        missing = str(self.root / "no-such-dir" / "agent.db")
        self.assertFalse(local_draft.record_handover(missing, "exp-1", 815, self._row()))

    def test_corrupt_database_returns_false_and_does_not_raise(self):
        corrupt = self.root / "corrupt.db"
        corrupt.write_bytes(b"this is not a sqlite database" * 20)
        self.assertFalse(local_draft.record_handover(str(corrupt), "exp-1", 815, self._row()))

    def test_locked_database_returns_false_and_does_not_raise(self):
        blocker = sqlite3.connect(self.db_path)
        self.addCleanup(blocker.close)
        blocker.execute("BEGIN IMMEDIATE")
        blocker.execute(
            "INSERT INTO local_draft_handovers (experiment_id) VALUES ('blocker')")
        # Shrink the busy timeout so the test does not wait out the default 30s.
        with patch.object(local_draft, "_BUSY_TIMEOUT_MS", 50):
            self.assertFalse(local_draft.record_handover(
                self.db_path, "exp-1", 815, self._row()))
        blocker.rollback()
        # Once the lock is released, recording works again.
        self.assertTrue(local_draft.record_handover(
            self.db_path, "exp-1", 815, self._row()))
        self.assertEqual(len(self._handover_rows()), 1)

    def test_migration_runs_twice_without_error(self):
        from modules.run_store.schema import _migrate_local_draft_handovers

        conn = sqlite3.connect(self.db_path)
        try:
            _migrate_local_draft_handovers(conn)
            _migrate_local_draft_handovers(conn)
        finally:
            conn.close()
        # init_db ran the migration in setUp already; the table is still usable.
        self.assertTrue(local_draft.record_handover(
            self.db_path, "exp-1", 815, self._row()))
        self.assertEqual(len(self._handover_rows()), 1)


class InitiativeTickTests(unittest.TestCase):
    """A budget_exhausted tick starts exactly one draft; a tick while it runs starts none."""

    def setUp(self):
        self.fx = DraftFixture(self)
        self.addCleanup(local_draft.wait_idle, 30)
        self.adoptions: list[str] = []
        self.controller = SimpleNamespace(
            handle_issue=lambda *a, **k: None, handle_idea=lambda *a, **k: None,
        )
        self.issues = [
            {"number": 815, "author": {"login": "tire0011"}, "title": "Calculator", "body": ISSUE_BODY},
            {"number": 816, "author": {"login": "tire0011"}, "title": "Second", "body": ISSUE_BODY},
        ]

    def _approve(self, issue):
        conn = sqlite3.connect(self.fx.db_path)
        try:
            issue_approvals.ensure_issue_approvals_table(conn)
            issue_approvals.record_decision(
                conn, repository=TEST_REPOSITORY, issue_number=int(issue["number"]),
                status="approved",
                content_hash=issue_approvals.issue_content_hash(
                    str(issue.get("title") or ""), str(issue.get("body") or "")
                ),
            )
        finally:
            conn.close()

    def _service(self):
        from datetime import datetime, timezone

        for issue in self.issues:
            self._approve(issue)
        adoption = SimpleNamespace(start_adoption=lambda ref: self.adoptions.append(ref))
        svc = NexusInitiativeService(
            db_path=self.fx.db_path,
            experiment_service=SimpleNamespace(repo_root=self.fx.repo),
            adoption_service=adoption,
            controller=self.controller,
            issue_lister=lambda: [dict(i) for i in self.issues],
            idea_lister=lambda: [],
            daily_budget=1,
            repository=TEST_REPOSITORY,
        )
        self.addCleanup(svc.close)
        # One already-spent dispatch: the first tick is budget_exhausted at once.
        with svc._conn:
            svc._conn.execute(
                "INSERT INTO nexus_initiative_log (tick_id, created_at, decision) VALUES (?, ?, ?)",
                ("spent", datetime.now(timezone.utc).isoformat(), "dispatched"),
            )
        return svc

    def test_budget_exhausted_tick_starts_one_draft_and_next_tick_none(self):
        block = threading.Event()
        worker = FakeWorker(block=block)
        factory = MagicMock(return_value=worker)
        svc = self._service()
        with patch.object(local_draft, "_default_worker_factory", factory), \
                patch("modules.llama_cpp_client.LlamaCppClient", FakeClient):
            first = svc.tick()
            self.assertEqual(first.decision, "budget_exhausted")
            # Wait until the draft thread is actually inside the worker
            # (blocked on *block*): tick() only starts the thread, so asserting
            # on worker state before it is entered races the thread startup.
            self.assertTrue(worker.entered.wait(30),
                            "draft thread never reached the worker")
            # The draft thread is running (blocked inside the worker): a second
            # tick while it runs must not start another draft.
            second = svc.tick()
            self.assertEqual(second.decision, "budget_exhausted")
            self.assertEqual(worker.run_calls, 1)
            self.assertEqual(len(self.fx.draft_rows()), 1)
            block.set()
            local_draft.wait_idle(30)
        self.assertEqual(worker.run_calls, 1)
        rows = self.fx.draft_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["issue"], 815)
        self.assertEqual(rows[0]["main_sha"], self.fx.main_sha)

    def test_flag_off_tick_starts_no_draft(self):
        worker = FakeWorker()
        factory = MagicMock(return_value=worker)
        svc = self._service()
        with patch.dict(os.environ, {"NEXUS_LOCAL_DRAFTS": "0"}), \
                patch.object(local_draft, "_default_worker_factory", factory), \
                patch("modules.llama_cpp_client.LlamaCppClient", FakeClient):
            self.assertEqual(svc.tick().decision, "budget_exhausted")
            local_draft.wait_idle(30)
        self.assertEqual(worker.run_calls, 0)
        self.assertEqual(self.fx.draft_rows(), [])


class ReadToolTests(unittest.TestCase):
    def setUp(self):
        self.fx = DraftFixture(self)
        with sqlite3.connect(self.fx.db_path) as conn:
            conn.execute(
                "INSERT INTO local_drafts (issue, main_sha, outcome, changed_files_json, seconds, "
                "test_ids_json, diff_path, created_at, finished_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (815, self.fx.main_sha, "applied_tests_pass", '["pkg/calc.py"]', 12.5,
                 '["tests.test_draft_ok.TestOk.test_ok"]', "/tmp/x.diff", "2026-08-13T10:00:00+00:00",
                 "2026-08-13T10:00:12+00:00"),
            )
        self.service = MagicMock()
        self.service.db_path = self.fx.db_path
        api.app.dependency_overrides[api.get_experiment_service] = lambda: self.service
        self.addCleanup(api.app.dependency_overrides.clear)
        self.client = TestClient(api.app)

    def test_route_requires_key_and_lists_drafts(self):
        self.assertEqual(self.client.get("/local-drafts").status_code, 401)
        response = self.client.get("/local-drafts", headers=HEADERS)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["count"], 1)
        draft = body["drafts"][0]
        self.assertEqual((draft["issue"], draft["outcome"]), (815, "applied_tests_pass"))
        self.assertEqual(draft["changed_files"], ["pkg/calc.py"])
        self.assertEqual(draft["test_ids"], ["tests.test_draft_ok.TestOk.test_ok"])
        self.assertEqual(self.client.get("/local-drafts?limit=0", headers=HEADERS).status_code, 422)

    def test_mcp_tool_is_read_only_and_calls_the_api(self):
        self.assertIn("local_drafts_list", READ_ONLY_TOOLS)
        self.assertNotIn("local_drafts_list", WRITE_TOOLS)

        class FakeMcp:
            def __init__(self):
                self.tools = {}
                self.session_manager = object()

            def tool(self, **_kwargs):
                def decorate(function):
                    self.tools[function.__name__] = function
                    return function
                return decorate

            def streamable_http_app(self, **_kwargs):
                return FastAPI()

        fake = FakeMcp()
        with (
            patch.object(nexus_mcp, "MCPServer", return_value=fake),
            patch.object(api, "_resolve_experiment_service", return_value=self.service),
        ):
            nexus_mcp._build_mount_app()
            listed = fake.tools["local_drafts_list"](limit=5)
            with self.assertRaisesRegex(ValueError, "invalid limit"):
                fake.tools["local_drafts_list"](limit=0)
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["drafts"][0]["issue"], 815)

    def test_operations_catalog_entry(self):
        registry = OperationsRegistry(experiment_service=MagicMock(), db_path=self.fx.db_path)
        self.addCleanup(registry.close)
        specs = {spec.name: spec for spec in registry.catalog()}
        self.assertFalse(specs["local_drafts_list"].mutates_state)
        result = registry.execute("local_drafts_list", {"limit": 5})
        self.assertTrue(result.success)
        self.assertIn("#815", result.output_lines[0])


FAILING_TEST = (
    "import unittest\n\n\n"
    "class TestBad(unittest.TestCase):\n"
    "    def test_bad(self):\n"
    "        self.fail('draft does not work yet')\n"
)

SECRET_CHECK_TEST = (
    "import os\nimport unittest\n\n\n"
    "class TestEnv(unittest.TestCase):\n"
    "    def test_no_service_credentials(self):\n"
    "        self.assertNotIn('NEXUS_TEST_SECRET_TOKEN', os.environ)\n"
    "        self.assertNotEqual(os.environ.get('AGENT_API_KEY'), 'super-secret-value')\n"
)


class DurableLifecycleTests(unittest.TestCase):
    """Fix (1): the oneshot tick waits for the draft thread, and a tick killed
    mid-draft is recovered at the next start."""

    def setUp(self):
        self.fx = DraftFixture(self)
        self.addCleanup(local_draft.wait_idle, 30)

    def _draft(self, worker, number=815):
        factory = MagicMock(return_value=worker)
        with patch("modules.llama_cpp_client.LlamaCppClient", FakeClient):
            started = local_draft.draft_next(
                _candidate(number), self.fx.main_sha, self.fx.db_path, repo_root=self.fx.repo,
                client=FakeClient(), worker_factory=factory,
            )
        self.assertTrue(started)

    def test_wait_for_experiments_waits_for_the_draft_thread(self):
        """The actual tick shutdown path: nexus_tick._wait_for_experiments blocks
        until the running draft thread has finished, not just experiments."""
        import nexus_tick

        block = threading.Event()
        worker = FakeWorker(block=block)
        self._draft(worker)
        finished: list[bool] = []
        waiter = threading.Thread(
            target=lambda: (nexus_tick._wait_for_experiments(None), finished.append(True)),
            daemon=True,
        )
        waiter.start()
        time.sleep(1.0)
        # The draft is blocked inside the worker; the tick must still be waiting.
        self.assertTrue(waiter.is_alive())
        self.assertEqual(finished, [])
        block.set()
        waiter.join(30)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(finished, [True])
        local_draft.wait_idle(30)
        rows = self.fx.draft_rows()
        self.assertEqual(len(rows), 1)
        self.assertNotEqual(rows[0]["outcome"], "running")

    def _insert_running_row(self, issue, *, lease_expires_at, owner_pid, owner_started, worktree_path=None):
        conn = sqlite3.connect(self.fx.db_path)
        try:
            conn.execute(
                "INSERT INTO local_drafts (issue, main_sha, outcome, created_at, claim_token, "
                "owner_host, owner_pid, owner_started, lease_expires_at, worktree_path) "
                "VALUES (?, ?, 'running', ?, ?, ?, ?, ?, ?, ?)",
                (issue, self.fx.main_sha, datetime.now(timezone.utc).isoformat(), f"tok-{issue}",
                 socket.gethostname(), owner_pid, owner_started, lease_expires_at, worktree_path),
            )
            conn.commit()
        finally:
            conn.close()

    def test_recover_interrupted_draft_of_dead_owner(self):
        from modules.local_shadow_replay import _process_started

        # A real worktree recorded on the row, as a killed tick would leave it.
        worktree = local_draft._create_worktree(self.fx.repo, "nexus-draft/900", self.fx.main_sha)
        self.assertTrue(Path(worktree).is_dir())
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        # Provably dead owner: right pid, wrong process start ticks.
        self._insert_running_row(900, lease_expires_at=past, owner_pid=os.getpid(),
                                 owner_started="0", worktree_path=worktree)
        # A live owner: current pid with its real start ticks and a future lease.
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        self._insert_running_row(901, lease_expires_at=future, owner_pid=os.getpid(),
                                 owner_started=_process_started(os.getpid()))

        reaped = local_draft.recover_interrupted_drafts(self.fx.db_path, repo_root=self.fx.repo)

        self.assertEqual([entry["issue"] for entry in reaped], [900])
        rows = {row["issue"]: row for row in self.fx.draft_rows()}
        self.assertEqual(rows[900]["outcome"], "interrupted")
        self.assertIsNotNone(rows[900]["finished_at"])
        self.assertEqual(rows[901]["outcome"], "running")  # live owner untouched
        self.assertFalse(Path(worktree).exists())  # orphaned worktree removed
        branches = _git(self.fx.repo, "branch", "--list").splitlines()
        self.assertEqual(branches, ["* main"])  # draft branch deleted too
        # Idempotent: a second recovery finds nothing left to reap.
        self.assertEqual(local_draft.recover_interrupted_drafts(self.fx.db_path, repo_root=self.fx.repo), [])

    def test_recover_ignores_unrecognized_worktree_path(self):
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        outside = str(self.fx.root / "precious-dir")
        Path(outside).mkdir()
        self._insert_running_row(902, lease_expires_at=past, owner_pid=os.getpid(),
                                 owner_started="0", worktree_path=outside)
        reaped = local_draft.recover_interrupted_drafts(self.fx.db_path, repo_root=self.fx.repo)
        self.assertEqual([entry["issue"] for entry in reaped], [902])
        self.assertTrue(Path(outside).is_dir())  # never removed: not a draft worktree


class ClaimTests(unittest.TestCase):
    """Fix (8): the database claim is atomic and cross-process; only the owner
    token may update the row."""

    def setUp(self):
        self.fx = DraftFixture(self)

    def test_claim_is_atomic_single_flight_and_dedup(self):
        conn1 = local_draft._connect_write(self.fx.db_path)
        conn2 = local_draft._connect_write(self.fx.db_path)
        try:
            local_draft._ensure_table(conn1)
            claim = local_draft._claim_draft(conn1, issue=815, main_sha=self.fx.main_sha,
                                             lease_seconds=600)
            self.assertIsNotNone(claim)
            token, orphans = claim
            self.assertTrue(token)
            self.assertEqual(orphans, [])
            # Another process, different issue: the live slot is busy.
            self.assertIsNone(local_draft._claim_draft(
                conn2, issue=816, main_sha=self.fx.main_sha, lease_seconds=600))
            # Another process, same issue+SHA: deduplicated.
            self.assertIsNone(local_draft._claim_draft(
                conn2, issue=815, main_sha=self.fx.main_sha, lease_seconds=600))
            # A finalize from a foreign token must not touch the row.
            local_draft._finalize(conn2, issue=815, main_sha=self.fx.main_sha, token="foreign",
                                  outcome="error", changed=[], seconds=1.0, tests=(), diff_path=None)
            row = conn1.execute(
                "SELECT outcome FROM local_drafts WHERE issue = 815 AND main_sha = ?",
                (self.fx.main_sha,),
            ).fetchone()
            self.assertEqual(row["outcome"], "running")
            # The owner token finalizes.
            local_draft._finalize(conn1, issue=815, main_sha=self.fx.main_sha, token=token,
                                  outcome="no_diff", changed=[], seconds=1.0, tests=(), diff_path=None)
            row = conn1.execute(
                "SELECT outcome, claim_token FROM local_drafts WHERE issue = 815 AND main_sha = ?",
                (self.fx.main_sha,),
            ).fetchone()
            self.assertEqual((row["outcome"], row["claim_token"]), ("no_diff", None))
            # A finished row still dedups: never drafted twice.
            self.assertIsNone(local_draft._claim_draft(
                conn2, issue=815, main_sha=self.fx.main_sha, lease_seconds=600))
        finally:
            conn1.close()
            conn2.close()


class StartupFailureTests(unittest.TestCase):
    """Fix (7): a startup failure releases the single-flight lock and aborts the
    claim, so a subsequent attempt can start."""

    def setUp(self):
        self.fx = DraftFixture(self)
        self.addCleanup(local_draft.wait_idle, 30)

    def test_client_constructor_failure_releases_lock_and_claim(self):
        with patch("modules.llama_cpp_client.LlamaCppClient", side_effect=RuntimeError("boom")):
            started = local_draft.draft_next(
                _candidate(830), self.fx.main_sha, self.fx.db_path, repo_root=self.fx.repo,
                worker_factory=MagicMock(return_value=FakeWorker()),
            )
        self.assertFalse(started)
        local_draft.wait_idle(30)
        # No claim row left behind: the aborted claim does not block a retry.
        self.assertEqual(self.fx.draft_rows(), [])
        # The lock was released: the next attempt starts and finishes.
        worker = FakeWorker(changes={"pkg/calc.py": "x = 1\n"})
        factory = MagicMock(return_value=worker)
        with patch("modules.llama_cpp_client.LlamaCppClient", FakeClient):
            started = local_draft.draft_next(
                _candidate(830), self.fx.main_sha, self.fx.db_path, repo_root=self.fx.repo,
                client=FakeClient(), worker_factory=factory,
            )
        self.assertTrue(started)
        local_draft.wait_idle(30)
        rows = self.fx.draft_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["issue"], 830)
        self.assertNotEqual(rows[0]["outcome"], "running")


class IsolationTests(unittest.TestCase):
    """Fix (2): the draft worker runs behind the checkout guard, and the test
    subprocess never inherits service credentials."""

    def setUp(self):
        self.fx = DraftFixture(self)
        self.addCleanup(local_draft.wait_idle, 30)

    def _draft(self, worker, number=815):
        factory = MagicMock(return_value=worker)
        with patch("modules.llama_cpp_client.LlamaCppClient", FakeClient):
            started = local_draft.draft_next(
                _candidate(number), self.fx.main_sha, self.fx.db_path, repo_root=self.fx.repo,
                client=FakeClient(), worker_factory=factory,
            )
        self.assertTrue(started)
        local_draft.wait_idle(30)

    def test_draft_worker_runs_behind_checkout_guard(self):
        worker = FakeWorker(changes={"pkg/calc.py": "x = 1\n"})
        self._draft(worker)
        # GuardedWorker appended the prompt hint naming the deployed checkout.
        self.assertIn("off-limits", worker.last_task)
        self.assertIn(self.fx.repo, worker.last_task)

    def test_draft_test_env_scrubs_service_credentials(self):
        with patch.dict(os.environ, {"AGENT_API_KEY": "super-secret-value",
                                     "GITHUB_TOKEN": "ghp_abc", "NEXUS_TEST_SECRET_TOKEN": "x"}):
            env = local_draft._draft_test_env(tempfile.mkdtemp())
        self.assertNotEqual(env.get("AGENT_API_KEY"), "super-secret-value")
        self.assertNotIn("GITHUB_TOKEN", env)
        self.assertNotIn("NEXUS_TEST_SECRET_TOKEN", env)

    def test_generated_tests_run_without_service_credentials(self):
        """End to end: a generated test that fails when a secret leaks passes in
        the draft's test subprocess even with the secret set in the service env."""
        worker = FakeWorker(
            changes={"pkg/calc.py": "x = 1\n", "tests/test_env.py": SECRET_CHECK_TEST},
            tests=("tests.test_env.TestEnv.test_no_service_credentials",),
        )
        with patch.dict(os.environ, {"AGENT_API_KEY": "super-secret-value",
                                     "NEXUS_TEST_SECRET_TOKEN": "leaked"}):
            self._draft(worker)
        rows = self.fx.draft_rows()
        self.assertEqual(rows[0]["outcome"], "applied_tests_pass")


class BudgetTests(unittest.TestCase):
    """Fix (3): the budget derives from local_model_rates, and one deadline
    covers the whole draft - a run that crosses it is recorded as too_slow."""

    def setUp(self):
        self.fx = DraftFixture(self)
        self.addCleanup(local_draft.wait_idle, 30)

    def test_budget_from_rates_env_and_default(self):
        tmp = tempfile.mkdtemp()
        rates = Path(tmp) / "rates.json"
        rates.write_text(json.dumps(
            {"models": {"default": {"generation_tokens_per_second": [40.0]}}}
        ))
        # 6*4096 tokens at 40 t/s = 614.4 s, inside [300, 1800].
        budget, source = local_draft.draft_seconds_budget(rates_path=str(rates))
        self.assertAlmostEqual(budget, 614.4)
        self.assertEqual(source, "rates")
        rates.write_text(json.dumps(
            {"models": {"default": {"generation_tokens_per_second": [1000.0]}}}
        ))
        self.assertEqual(local_draft.draft_seconds_budget(rates_path=str(rates)),
                         (local_draft.MIN_DRAFT_SECONDS, "rates"))
        # No measurable rate: the default.
        self.assertEqual(local_draft.draft_seconds_budget(rates_path=str(Path(tmp) / "none.json")),
                         (local_draft.DEFAULT_DRAFT_SECONDS, "default"))
        # The environment override wins.
        with patch.dict(os.environ, {"NEXUS_LOCAL_DRAFT_SECONDS": "42"}):
            self.assertEqual(local_draft.draft_seconds_budget(rates_path=str(rates)), (42.0, "env"))

    def test_deadline_across_the_whole_draft_records_too_slow(self):
        worker = FakeWorker(changes={"pkg/calc.py": "x = 1\n"}, sleep=3.0)
        factory = MagicMock(return_value=worker)
        with patch.dict(os.environ, {"NEXUS_LOCAL_DRAFT_SECONDS": "1"}), \
                patch("modules.llama_cpp_client.LlamaCppClient", FakeClient):
            started = local_draft.draft_next(
                _candidate(840), self.fx.main_sha, self.fx.db_path, repo_root=self.fx.repo,
                client=FakeClient(), worker_factory=factory,
            )
        self.assertTrue(started)
        local_draft.wait_idle(30)
        rows = self.fx.draft_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["outcome"], "too_slow")
        self.assertIsNone(rows[0]["diff_path"])


class OutcomeClassificationTests(unittest.TestCase):
    """Fix (4): a generated-test-only leftover is no_diff, not a failing patch;
    a real failing implementation patch is kept as applied_tests_fail."""

    def setUp(self):
        self.fx = DraftFixture(self)
        self.addCleanup(local_draft.wait_idle, 30)

    def _draft(self, worker, number):
        factory = MagicMock(return_value=worker)
        with patch("modules.llama_cpp_client.LlamaCppClient", FakeClient):
            self.assertTrue(local_draft.draft_next(
                _candidate(number), self.fx.main_sha, self.fx.db_path, repo_root=self.fx.repo,
                client=FakeClient(), worker_factory=factory,
            ))
        local_draft.wait_idle(30)

    def test_generated_test_only_is_no_diff(self):
        worker = FakeWorker(
            changes={"tests/test_gen.py": PASSING_TEST},
            tests=("tests.test_gen.TestOk.test_ok",),
            generated_test_file="tests/test_gen.py",
        )
        self._draft(worker, 850)
        row = self.fx.draft_rows()[0]
        self.assertEqual(row["outcome"], "no_diff")
        self.assertIsNone(row["diff_path"])
        self.assertEqual(row["test_ids_json"], '["tests.test_gen.TestOk.test_ok"]')

    def test_failing_implementation_patch_is_kept_as_applied_tests_fail(self):
        worker = FakeWorker(
            changes={"pkg/calc.py": "VERSION = 2\n\n\ndef add(a, b):\n    return 0\n",
                     "tests/test_bad.py": FAILING_TEST},
            tests=("tests.test_bad.TestBad.test_bad",),
        )
        self._draft(worker, 851)
        row = self.fx.draft_rows()[0]
        self.assertEqual(row["outcome"], "applied_tests_fail")
        self.assertIsNotNone(row["diff_path"])
        diff = Path(row["diff_path"]).read_text()
        self.assertIn("pkg/calc.py", diff)  # the failing patch is preserved, not dropped

    def test_worker_crash_marks_error_and_lock_is_released(self):
        """A crash halfway leaves outcome error, cleans the worktree and frees
        the single-flight lock for the next draft."""
        crashed = FakeWorker(exception=RuntimeError("worker exploded"))
        self._draft(crashed, 860)
        rows = self.fx.draft_rows()
        self.assertEqual(rows[0]["outcome"], "error")
        branches = _git(self.fx.repo, "branch", "--list").splitlines()
        self.assertEqual(branches, ["* main"])
        # The next draft can start immediately after the crash.
        self._draft(FakeWorker(changes={"pkg/calc.py": "x = 1\n"}), 861)
        rows = self.fx.draft_rows()
        self.assertEqual(len(rows), 2)
        self.assertNotEqual(rows[-1]["outcome"], "running")


class HandoverQueryTests(unittest.TestCase):
    """Fix (6): eligible drafts are queried by issue (not a global newest-100
    scan), missing diff artifacts are skipped, stored paths are resolved."""

    def setUp(self):
        self.fx = DraftFixture(self)
        self.addCleanup(local_draft.wait_idle, 30)
        diffs = local_draft.diffs_dir(self.fx.db_path)
        diffs.mkdir(parents=True, exist_ok=True)
        self.diff_path = str(diffs / "issue-815.diff")
        Path(self.diff_path).write_text(
            "diff --git a/pkg/calc.py b/pkg/calc.py\n--- a/pkg/calc.py\n+++ b/pkg/calc.py\n"
            "@@ -1,3 +1,3 @@\n VERSION = 1\n+VERSION = 2\n\n",
            encoding="utf-8",
        )

    def _insert(self, issue, outcome, *, diff_path=None, created_at=None, main_sha=None):
        conn = sqlite3.connect(self.fx.db_path)
        try:
            conn.execute(
                "INSERT INTO local_drafts (issue, main_sha, outcome, changed_files_json, seconds, "
                "test_ids_json, diff_path, created_at, finished_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (issue, main_sha or self.fx.main_sha, outcome, '["pkg/calc.py"]', 5.0, "[]", diff_path,
                 created_at or datetime.now(timezone.utc).isoformat(),
                 datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        finally:
            conn.close()

    def test_draft_found_beyond_100_unrelated_rows(self):
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        for i in range(150):
            self._insert(999, "no_diff", created_at=(base + timedelta(seconds=i)).isoformat(),
                         main_sha=f"filler-sha-{i:040d}")
        self._insert(815, "applied_tests_pass", diff_path=self.diff_path)
        row = local_draft.draft_for_handover(815, self.fx.main_sha,
                                             db_path=self.fx.db_path, repo_root=self.fx.repo)
        self.assertIsNotNone(row)
        self.assertEqual(row["issue"], 815)
        self.assertEqual(row["outcome"], "applied_tests_pass")

    def test_missing_diff_artifact_is_skipped(self):
        self._insert(815, "applied_tests_pass", diff_path="/nonexistent/nope.diff")
        row = local_draft.draft_for_handover(815, self.fx.main_sha,
                                             db_path=self.fx.db_path, repo_root=self.fx.repo)
        self.assertIsNone(row)
        experiment = SimpleNamespace(
            id="e815", source_type="issue", source_id="815",
            goal="Implement GitHub Issue #815: calculator", base_commit_sha=self.fx.main_sha,
        )
        section = local_draft.handover_for_experiment(
            experiment, db_path=self.fx.db_path, repo_root=self.fx.repo,
        )
        self.assertEqual(section, "")

    def test_resolve_diff_path_makes_relative_paths_absolute(self):
        with patch.object(Path, "cwd", return_value=Path(self.fx.root)):
            resolved = local_draft._resolve_diff_path("rel.diff")
        self.assertTrue(resolved.is_absolute())
        self.assertEqual(resolved, (self.fx.root / "rel.diff").resolve())


class PaidFallbackHandoverTests(unittest.TestCase):
    """Fix (5): the local-to-paid fallback dispatch also carries the draft
    section; the initially local start does not."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo_root = Path(self.tmp.name) / "repo"
        self.repo_root.mkdir()
        _git(str(self.repo_root), "init", "-q", "-b", "main")
        _write(str(self.repo_root), "IDEAS.md", "# IDEAS\n")
        _write(str(self.repo_root), "tests/__init__.py", "")
        _write(str(self.repo_root), "tests/test_placeholder.py", PASSING_TEST)
        _git(str(self.repo_root), "add", "-A")
        _git(str(self.repo_root), "commit", "-q", "-m", "init")
        self.main_sha = _git(str(self.repo_root), "rev-parse", "main")
        self.db_path = str(Path(self.tmp.name) / "agent.db")
        init_db(self.db_path)

        from modules.experiment_service import ExperimentService

        class FakeLocal:
            provider = "local"
            generated_tests: tuple[str, ...] = ()
            generated_test_file = None
            local_attempt_passed_generated_tests = None
            likely_files_hint = ""
            repo_facts_checked = False
            repo_facts_block = ""

            def __init__(self):
                self.tasks: list[str] = []

            def run(self, *, task, working_dir, **kwargs):
                from modules.codex_worker import CodexResult
                self.tasks.append(task)
                return CodexResult(
                    success=False, exit_code=1, stdout="", stderr="", runtime_ms=1,
                    timed_out=False, stdout_truncated=False, stderr_truncated=False,
                    thread_id=None, final_message=None, usage=None, task=task,
                    working_dir=working_dir, sandbox="workspace-write",
                    error="local_too_slow: measured rates cannot afford a useful patch",
                    provider="local",
                )

        class FakePaid:
            provider = "codex"

            def __init__(self):
                self.tasks: list[str] = []

            def run(self, *, task, working_dir, **kwargs):
                from modules.codex_worker import CodexResult
                self.tasks.append(task)
                _write(working_dir, "stub.py", '"""Stub implementation."""\n')
                return CodexResult(
                    success=True, exit_code=0, stdout="", stderr="", runtime_ms=1,
                    timed_out=False, stdout_truncated=False, stderr_truncated=False,
                    thread_id="t", final_message="done", usage={"input_tokens": 1},
                    task=task, working_dir=working_dir, sandbox="workspace-write",
                    error=None, provider="codex",
                )

        self.local_worker = FakeLocal()
        self.paid_worker = FakePaid()
        self.service = ExperimentService(
            selection_worker=MagicMock(),
            plan_worker_factory=lambda scratch_dir: MagicMock(),
            worker_factory=lambda worktree_path: self.paid_worker,
            local_worker_factory=lambda worktree_path: self.local_worker,
            db_path=self.db_path,
            repo_root=str(self.repo_root),
            worktrees_root=str(Path(self.tmp.name) / "worktrees"),
        )
        self.addCleanup(self.service.close)
        import sys
        self.service.test_python_executable = sys.executable
        # A usable draft for issue #815 on the current main.
        diffs = local_draft.diffs_dir(self.db_path)
        diffs.mkdir(parents=True, exist_ok=True)
        diff_path = str(diffs / f"issue-815-{self.main_sha[:12]}.diff")
        Path(diff_path).write_text(
            "diff --git a/pkg/calc.py b/pkg/calc.py\n+patched-by-local-model\n",
            encoding="utf-8",
        )
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                "INSERT INTO local_drafts (issue, main_sha, outcome, changed_files_json, seconds, "
                "test_ids_json, diff_path, created_at, finished_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (815, self.main_sha, "applied_tests_pass", '["pkg/calc.py"]', 10.0, "[]", diff_path,
                 datetime.now(timezone.utc).isoformat(), datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        finally:
            conn.close()

    def test_paid_fallback_task_carries_the_draft(self):
        github = MagicMock()
        github.experiment_base_sha.return_value = self.main_sha
        github.checkpoint_experiment.return_value = SimpleNamespace(
            branch_name="nexus/issue-815", checkpoint_sha="sha2",
        )
        github.wait_for_ci.return_value = SimpleNamespace(
            status="unavailable", commit_sha="checkpoint-sha", conclusion=None,
            run_id=None, url=None, reason="no matching workflow run",
        )
        experiment = self.service.create_experiment(
            goal="Implement GitHub Issue #815: calculator", complexity="small",
        )
        result = self.service.run_experiment(experiment.id, github_work_tracking=github)

        self.assertEqual(self.local_worker.tasks and len(self.local_worker.tasks), 1)
        self.assertEqual(len(self.paid_worker.tasks), 1)
        # The initially local start gets no draft section (it is not paid) ...
        self.assertNotIn("Local draft (model-written, unverified)", self.local_worker.tasks[0])
        # ... but the paid fallback dispatch does, with the diff inside.
        fallback_task = self.paid_worker.tasks[0]
        self.assertIn("Local draft (model-written, unverified)", fallback_task)
        self.assertIn("applied_tests_pass", fallback_task)
        self.assertIn("patched-by-local-model", fallback_task)
        self.assertEqual(result.implementation_provider, "codex")


if __name__ == "__main__":
    unittest.main()
