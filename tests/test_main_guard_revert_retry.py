"""A revert whose merge failed can be retried: the open revert PR is reused
instead of ``gh pr create`` failing on a second open PR for the same branch."""

from __future__ import annotations

import json
import subprocess
import unittest

from modules.main_guard import _revert

SHA = "abc123def456"
BRANCH = "nexus/revert-abc123de"


class FakeRunner:
    """Records argv; ``gh pr list`` reports ``open_prs``, and a successful
    ``gh pr create`` makes the new PR appear in later list calls."""

    def __init__(self, open_prs=(), fail_on=()):
        self.open_prs = [{"number": n} for n in open_prs]
        self.fail_on = [list(p) for p in fail_on]
        self.calls = []

    def _fails(self, argv):
        return any(argv[: len(p)] == p for p in self.fail_on)

    def __call__(self, argv, **_kwargs):
        argv = list(argv)
        self.calls.append(argv)
        code, out = 0, ""
        if argv[:3] == ["git", "rev-parse", "origin/main"]:
            out = SHA + "\n"
        elif argv[:3] == ["gh", "pr", "list"]:
            out = json.dumps(self.open_prs)
        elif argv[:3] == ["gh", "pr", "create"] and not self._fails(argv):
            self.open_prs.append({"number": 4242})
        if self._fails(argv):
            code = 1
        return subprocess.CompletedProcess(argv, code, out, "")

    def ran(self, *prefix):
        return any(c[: len(prefix)] == list(prefix) for c in self.calls)


class RevertRetryTests(unittest.TestCase):
    def test_no_open_pr_creates_then_merges_as_before(self):
        runner = FakeRunner()
        self.assertTrue(_revert(runner, "/repo", SHA))
        self.assertTrue(runner.ran("gh", "pr", "list", "--head", BRANCH,
                                  "--state", "open", "--json", "number"))
        self.assertTrue(runner.ran("gh", "pr", "create", "--base", "main", "--head", BRANCH))
        self.assertTrue(runner.ran("gh", "pr", "merge", BRANCH, "--squash", "--delete-branch"))
        order = [c[:3] for c in runner.calls]
        self.assertLess(order.index(["gh", "pr", "list"]), order.index(["gh", "pr", "create"]))
        self.assertLess(order.index(["gh", "pr", "create"]), order.index(["gh", "pr", "merge"]))

    def test_open_pr_is_reused_not_recreated(self):
        runner = FakeRunner(open_prs=[4242])
        self.assertTrue(_revert(runner, "/repo", SHA))
        self.assertFalse(runner.ran("gh", "pr", "create"))
        self.assertTrue(runner.ran("gh", "pr", "merge", BRANCH, "--squash", "--delete-branch"))

    def test_retry_after_merge_failure_reuses_the_open_pr(self):
        runner = FakeRunner(fail_on=[["gh", "pr", "merge"]])
        self.assertFalse(_revert(runner, "/repo", SHA))
        self.assertTrue(runner.ran("gh", "pr", "create"))
        runner.fail_on = []
        self.assertTrue(_revert(runner, "/repo", SHA))
        creates = [c for c in runner.calls if c[:3] == ["gh", "pr", "create"]]
        merges = [c for c in runner.calls if c[:3] == ["gh", "pr", "merge"]]
        self.assertEqual(len(creates), 1)
        self.assertEqual(len(merges), 2)

    def test_pr_list_failure_aborts_without_create_or_merge(self):
        runner = FakeRunner(fail_on=[["gh", "pr", "list"]])
        self.assertFalse(_revert(runner, "/repo", SHA))
        self.assertFalse(runner.ran("gh", "pr", "create"))
        self.assertFalse(runner.ran("gh", "pr", "merge"))


if __name__ == "__main__":
    unittest.main()
