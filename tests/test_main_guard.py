"""A Nexus merge that turned main red is reverted (#410), and guard_main
revisits pending rerun rows first when given a run-store connection (#1033)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import modules.run_store as run_store
from modules.main_ci_rerun import claim_rerun
from modules.main_guard import guard_main


class FakeRunner:
    def __init__(self, message, conclusion="failure", fail_on=None, fetched_sha="abc123", runs=None):
        self.message, self.conclusion, self.fail_on = message, conclusion, fail_on
        self.fetched_sha = fetched_sha
        self.runs = runs
        self.calls = []

    def __call__(self, argv, **_kwargs):
        self.calls.append(argv)
        out, code = "", 0
        if argv[:3] == ["git", "rev-parse", "origin/main"]:
            out = self.fetched_sha + "\n"
        elif argv[:2] == ["gh", "api"] and argv[2].endswith("commits/main"):
            out = json.dumps({"sha": "abc123", "commit": {"message": self.message}})
        elif argv[:2] == ["gh", "api"]:
            out = json.dumps({"workflow_runs": self.runs or [
                {"id": 42, "head_sha": "abc123", "status": "completed", "conclusion": self.conclusion}
            ]})
        if self.fail_on and argv[:2] == self.fail_on:
            code = 1
        return subprocess.CompletedProcess(argv, code, out, "")

    def ran(self, *prefix):
        return any(c[: len(prefix)] == list(prefix) for c in self.calls)


NEXUS = "Do something (#410)\n\nCloses #410\n\nNexus-Experiment: 58cb72de"


class MainGuardTests(unittest.TestCase):
    def test_revert_worktree_uses_unique_name_and_prunes(self):
        # #1115: the revert worktree must not be named "main" (git would number
        # the admin directories main, main1, ... and a stale entry breaks every
        # later fetch). The finally must also prune.
        runner = FakeRunner(NEXUS)
        guard_main("/repo", runner=runner)
        adds = [c for c in runner.calls if c[:3] == ["git", "worktree", "add"]]
        self.assertEqual(len(adds), 1)
        worktree_path = adds[0][4]
        self.assertIn("nexus-revert-abc123", worktree_path)
        self.assertTrue(runner.ran("git", "worktree", "prune"))

    def test_raising_runner_leaves_no_worktree_admin_entry(self):
        # #1115: when the runner raises mid-revert, the finally still removes
        # the worktree and prunes, so no .git/worktrees/* entry is left behind.
        class RaisingRunner(FakeRunner):
            def __call__(self, argv, **kwargs):
                if argv[:2] == ["git", "revert"]:
                    raise RuntimeError("simulated crash")
                return super().__call__(argv, **kwargs)

        runner = RaisingRunner(NEXUS)
        message = guard_main("/repo", runner=runner)
        self.assertIn("automatic revert failed", message)
        self.assertTrue(runner.ran("git", "worktree", "remove", "--force"))
        self.assertTrue(runner.ran("git", "worktree", "prune"))

    def test_red_nexus_merge_is_reverted_and_its_issue_reopened(self):
        runner = FakeRunner(NEXUS)
        message = guard_main("/repo", runner=runner)
        self.assertIn("Reverted Nexus merge abc123", message)
        self.assertTrue(runner.ran("git", "revert", "--no-edit", "abc123"))
        self.assertTrue(runner.ran("gh", "issue", "reopen", "410"))

    def test_the_revert_lands_through_a_pull_request_never_a_direct_push(self):
        runner = FakeRunner(NEXUS)
        guard_main("/repo", runner=runner)
        pushes = [c for c in runner.calls if c[:2] == ["git", "push"]]
        self.assertEqual(pushes, [["git", "push", "--force", "origin", "HEAD:refs/heads/nexus/revert-abc123"]])
        self.assertTrue(runner.ran("gh", "pr", "create", "--base", "main", "--head", "nexus/revert-abc123"))
        self.assertTrue(runner.ran("gh", "pr", "merge", "nexus/revert-abc123", "--squash"))
        order = [c[:3] for c in runner.calls]
        self.assertLess(order.index(["gh", "pr", "create"]), order.index(["gh", "pr", "merge"]))

    def test_a_failed_pr_merge_is_reported_and_the_issue_stays_closed(self):
        runner = FakeRunner(NEXUS, fail_on=["gh", "pr"])
        self.assertIn("automatic revert failed", guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("gh", "issue", "reopen"))

    def test_green_main_is_left_alone(self):
        runner = FakeRunner(NEXUS, conclusion="success")
        self.assertIsNone(guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("git", "revert"))

    def test_a_red_run_on_another_branch_at_the_same_sha_is_not_main_red(self):
        # 2026-12-18: nexus/1109-... sat at main's sha 72b6303 and its run
        # failed; the guard reverted the good #1104.
        runner = FakeRunner(NEXUS, runs=[
            {"id": 7, "head_sha": "abc123", "head_branch": "nexus/1109-part-a",
             "status": "completed", "conclusion": "failure"},
            {"id": 8, "head_sha": "abc123", "head_branch": "main",
             "status": "completed", "conclusion": "success"},
        ])
        self.assertIsNone(guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("git", "revert"))
        [query] = [c[2] for c in runner.calls if c[:2] == ["gh", "api"] and "/runs?" in c[2]]
        self.assertIn("branch=main", query)

    def test_a_red_run_on_main_is_still_reverted(self):
        runner = FakeRunner(NEXUS, runs=[
            {"id": 8, "head_sha": "abc123", "head_branch": "main",
             "status": "completed", "conclusion": "failure"},
        ])
        self.assertIn("Reverted Nexus merge abc123", guard_main("/repo", runner=runner))

    def test_a_human_commit_is_never_reverted(self):
        runner = FakeRunner("Human fix (#466)")
        self.assertIsNone(guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("git", "revert"))

    def test_a_failed_revert_is_reported(self):
        runner = FakeRunner(NEXUS, fail_on=["git", "push"])
        self.assertIn("automatic revert failed", guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("gh", "issue", "reopen"))

    def test_a_non_tip_commit_is_never_reverted(self):
        # origin/main moved past the red Nexus merge between the API lookup
        # and the revert's own fetch: the revert must abort.
        runner = FakeRunner(NEXUS, fetched_sha="def456")
        self.assertIn("automatic revert failed", guard_main("/repo", runner=runner))
        self.assertFalse(runner.ran("git", "revert"))
        self.assertFalse(runner.ran("gh", "pr", "merge"))


class GuardMainWithStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.conn = run_store.init_db(str(Path(self.temp_dir.name) / "agent.db"))
        self.addCleanup(self.conn.close)

    def test_a_claimed_merge_is_left_to_the_rerun_path(self):
        # The tip's rerun row is claimed and still waiting, so the legacy tip
        # check must not revert the red merge even though CI failed.
        claim_rerun(self.conn, "abc123", 42, {"tests/test_a.py::test_1"})
        runner = FakeRunner(NEXUS)
        self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        self.assertFalse(runner.ran("git", "revert"))

    def test_an_unclaimed_red_tip_is_claimed_and_rerun_not_reverted(self):
        # With a connection the red tip is claimed and its failed run POSTed
        # for a rerun instead of reverting at once (#1034); the pending row
        # decides on later ticks.
        claim_rerun(self.conn, "ddd999", 43, {"tests/test_a.py::test_1"})
        runner = FakeRunner(NEXUS)
        self.assertIsNone(guard_main("/repo", runner=runner, conn=self.conn))
        self.assertFalse(runner.ran("git", "revert"))
        self.assertTrue(runner.ran("gh", "api", "-X", "POST"))
        row = self.conn.execute(
            "SELECT run_id, state FROM main_ci_reruns WHERE merge_sha = 'abc123'").fetchone()
        self.assertEqual(row, ("42", "pending"))

    def test_without_a_conn_only_the_legacy_tip_check_runs(self):
        claim_rerun(self.conn, "abc123", 42, {"tests/test_a.py::test_1"})
        runner = FakeRunner(NEXUS)
        self.assertIn("Reverted Nexus merge abc123", guard_main("/repo", runner=runner))
        row = self.conn.execute(
            "SELECT state FROM main_ci_reruns WHERE merge_sha = 'abc123'").fetchone()
        self.assertEqual(row[0], "pending")


if __name__ == "__main__":
    unittest.main()
