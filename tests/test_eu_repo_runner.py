"""Owner 2026-12-17/18: Nexus may change tire0011/ai-research-graph. An EU
step runs there and Nexus merges it when its tests pass."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from modules.eu_repo_runner import EuRepoRunner, EuStepResult
from modules.nexus_initiative import EU_PROPOSAL_MARK, WAITING_MARKER
from tests.test_nexus_initiative import InitiativeFixture

PR_URL = "https://github.com/tire0011/ai-research-graph/pull/90"


class FakeWorker:
    def __init__(self, success=True):
        self.success, self.calls = success, []

    def run(self, task, working_dir, **kwargs):
        self.calls.append((task, working_dir, kwargs))
        return SimpleNamespace(success=self.success, error=None if self.success else "codex crashed", stderr="")


class FakeGit:
    def __init__(self, *, changed=True, tests_ok=True, ahead=0, pr_exists=False, merge_ok=True):
        self.changed, self.tests_ok, self.calls = changed, tests_ok, []
        self.ahead, self.pr_exists, self.merge_ok = ahead, pr_exists, merge_ok

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        out, rc = "", 0
        if argv[:2] == ["git", "clone"]:
            Path(argv[-1], ".git").mkdir(parents=True)
        elif argv[:3] == ["git", "status", "--porcelain"]:
            out = " M research_graph.py\n" if self.changed else ""
        elif argv[:2] == ["git", "rev-list"]:
            out = f"{self.ahead}\n"
        elif "unittest" in argv:
            rc = 0 if self.tests_ok else 1
        elif argv[:3] == ["gh", "pr", "create"]:
            if self.pr_exists:
                return subprocess.CompletedProcess(argv, 1, "", f"a pull request already exists: {PR_URL}")
            out = PR_URL + "\n"
        elif argv[:3] == ["gh", "pr", "merge"] and not self.merge_ok:
            return subprocess.CompletedProcess(argv, 1, "", "base branch policy prohibits the merge")
        return subprocess.CompletedProcess(argv, rc, out, "FAILED test_x" if rc else "")

    def ran(self, prefix):
        return [c for c in self.calls if c[:len(prefix)] == prefix]


class EuRepoRunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def _run(self, git, worker=None):
        worker = worker or FakeWorker()
        result = EuRepoRunner(self.root, worker, runner=git).run(1088, "Group cards", "Do it.")
        self.assertIsInstance(result, EuStepResult)
        self.last = result
        return result.text, worker

    def test_a_green_change_is_merged_by_nexus(self):
        git = FakeGit()
        text, worker = self._run(git)
        self.assertTrue(self.last.merged)
        self.assertIn(PR_URL, text)
        self.assertEqual(len(git.ran(["git", "clone"])), 1)
        self.assertEqual(worker.calls[0][1], str(Path(self.root, "ai-research-graph")))
        self.assertIn("agent-lab #1088", worker.calls[0][0])
        [push] = git.ran(["git", "push"])
        self.assertIn("HEAD:refs/heads/nexus/agent-lab-1088", push)
        [pr] = git.ran(["gh", "pr", "create"])
        self.assertIn("tire0011/ai-research-graph", pr)
        [merge] = git.ran(["gh", "pr", "merge"])
        self.assertIn("--squash", merge)
        self.assertIn("tire0011/ai-research-graph", merge)

    def test_test_caches_are_never_committed(self):
        # 2026-12-18: ai-research-graph#84 carried ~100 __pycache__ files.
        self._run(FakeGit())
        exclude = Path(self.root, "ai-research-graph", ".git", "info", "exclude").read_text()
        self.assertIn("__pycache__/", exclude.splitlines())
        self.assertIn("*.pyc", exclude.splitlines())
        self._run(FakeGit())  # a second run does not repeat the lines
        exclude = Path(self.root, "ai-research-graph", ".git", "info", "exclude").read_text()
        self.assertEqual(exclude.splitlines().count("*.pyc"), 1)

    def test_a_failed_merge_is_reported_not_counted_as_done(self):
        text, _ = self._run(FakeGit(merge_ok=False))
        self.assertFalse(self.last.merged)
        self.assertIn("merge failed", text)

    def test_failing_tests_open_no_pr(self):
        git = FakeGit(tests_ok=False)
        text, _ = self._run(git)
        self.assertIn("fails its tests", text)
        self.assertIn("FAILED test_x", text)
        self.assertFalse(self.last.merged)
        self.assertEqual(git.ran(["git", "push"]), [])
        self.assertEqual(git.ran(["gh", "pr", "create"]), [])
        self.assertEqual(git.ran(["gh", "pr", "merge"]), [])

    def test_no_change_and_a_failed_run_are_reported(self):
        self.assertIn("made no change", self._run(FakeGit(changed=False))[0])
        git = FakeGit()
        text, _ = self._run(git, FakeWorker(success=False))
        self.assertIn("codex crashed", text)
        self.assertEqual(git.ran(["git", "push"]), [])

    def test_a_change_the_agent_committed_itself_still_counts(self):
        # 2026-12-17 (#1088): Codex committed, pushed and opened PR #83 itself;
        # Nexus reported "no change".
        git = FakeGit(changed=False, ahead=1, pr_exists=True)
        text, worker = self._run(git)
        self.assertNotIn("made no change", text)
        self.assertTrue(self.last.merged)  # the existing PR is merged
        self.assertEqual(git.ran(["git", "commit"]), [])  # nothing left to commit
        self.assertEqual(len(git.ran(["git", "push"])), 1)
        self.assertEqual(len(git.ran(["uv"])) + len([c for c in git.calls if "unittest" in c]), 1)
        self.assertIn("do not commit, push or open a pull request", worker.calls[0][0])


class EuStepDispatchTests(unittest.TestCase):
    def _tick(self, result):
        fx = InitiativeFixture()
        self.runs, self.comments, self.closed = [], [], []
        runner = SimpleNamespace(run=lambda n, t, b: self.runs.append(n) or result)
        fx.controller = SimpleNamespace(handle_issue=lambda *a, **k: self.fail("controller must not run"))
        issue = {"number": 1095, "title": "open_question signal", "author": {"login": "tire0011"},
                 "body": f"Do it.\n\n---\n{EU_PROPOSAL_MARK}: runs.", "comments": []}
        svc = fx.service(issue_lister=lambda: [dict(issue)], eu_repo_runner=runner,
                         issue_commenter=lambda n, text: self.comments.append((n, text)),
                         issue_closer=lambda n, text: self.closed.append((n, text)))
        self.addCleanup(svc.close)
        svc.tick()

    def test_a_merged_eu_step_closes_its_issue(self):
        self._tick(EuStepResult(True, f"Merged: {PR_URL}"))
        self.assertEqual(self.runs, [1095])
        self.assertEqual(self.closed, [(1095, f"Merged: {PR_URL}")])
        self.assertEqual(self.comments, [])

    def test_a_failed_eu_step_waits_for_the_owner(self):
        self._tick(EuStepResult(False, "fails its tests"))
        self.assertEqual(self.closed, [])
        [(number, text)] = self.comments
        self.assertEqual(number, 1095)
        self.assertTrue(text.startswith(WAITING_MARKER))


if __name__ == "__main__":
    unittest.main()
