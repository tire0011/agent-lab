"""#815: free local drafts of the next open issue on budget-exhausted ticks.

A temporary git repository holds a ``main`` branch; a temporary SQLite database
holds the ``local_drafts`` table. Fake workers stand in for the local model:
one blocks (to prove the single-flight lock), one writes a change plus a passing
generated test (to prove the handover), one produces nothing.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import tempfile
import threading
import unittest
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

    def __init__(self, *, changes=None, tests=(), block=None, error=None, timed_out=False):
        self.changes = changes or {}
        self.tests = tuple(tests)
        self.block = block
        self.error = error
        self.timed_out = timed_out
        self.run_calls = 0
        self.generated_tests: tuple[str, ...] = ()
        self.last_task = ""

    def run(self, *, task, working_dir, sandbox, experiment_logger=None, **_):
        self.run_calls += 1
        self.last_task = task
        if self.block is not None:
            self.block.wait(30)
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

    def test_outcome_no_diff_and_too_slow(self):
        self.assertTrue(self._draft(FakeWorker(), number=820))
        local_draft.wait_idle(30)
        self.assertEqual(self.fx.draft_rows()[0]["outcome"], "no_diff")
        self.assertIsNone(self.fx.draft_rows()[0]["diff_path"])

        slow = FakeWorker(error="local_too_slow: measured rates cannot afford a useful patch")
        self.assertTrue(self._draft(slow, number=821))
        local_draft.wait_idle(30)
        self.assertEqual(self.fx.draft_rows()[-1]["outcome"], "too_slow")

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

    def _make_draft(self, number=815, sha=None):
        worker = FakeWorker(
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


if __name__ == "__main__":
    unittest.main()
