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
MERGE = ["gh", "api", "-X", "PUT"]


class FakeWorker:
    def __init__(self, success=True):
        self.success, self.calls = success, []

    def run(self, task, working_dir, **kwargs):
        self.calls.append((task, working_dir, kwargs))
        return SimpleNamespace(success=self.success, error=None if self.success else "codex crashed", stderr="")


class FakeGit:
    def __init__(self, *, changed=True, tests_ok=True, ahead=0, pr_exists=False, merge_ok=True,
                 move_head=False, test_artifacts=()):
        self.changed, self.tests_ok, self.calls = changed, tests_ok, []
        self.ahead, self.pr_exists, self.merge_ok = ahead, pr_exists, merge_ok
        self.head = "a" * 40
        self.tree = "t" * 40
        self.move_head = move_head
        # Untracked paths a test run hides from git status via exclude
        # patterns; git ls-files --others still lists them (#1147).
        self.test_artifacts = list(test_artifacts)
        self.artifacts = []

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        out, rc = "", 0
        if argv[:2] == ["git", "clone"]:
            Path(argv[-1], ".git").mkdir(parents=True)
        elif argv[:3] == ["git", "status", "--porcelain"]:
            out = " M file" if self.changed else ""
        elif argv[:2] == ["git", "commit"]:
            self.changed = False
        elif argv[:2] == ["git", "rev-parse"]:
            out = self.tree if any(a.endswith("^{tree}") for a in argv) else self.head
        elif argv[:2] == ["git", "write-tree"]:
            out = self.tree
        elif argv[:2] == ["git", "diff"]:
            pass  # --quiet: rc 0, index and worktree match the candidate
        elif argv[:2] == ["git", "ls-files"]:
            out = "".join(p + "\0" for p in self.artifacts)
        elif argv[:2] == ["git", "rev-list"]:
            out = f"{self.ahead}\n"
        elif "unittest" in argv:
            rc = 0 if self.tests_ok else 1
            if self.move_head:
                self.head = "b" * 40
            self.artifacts.extend(self.test_artifacts)
        elif argv[:3] == ["gh", "pr", "create"]:
            if self.pr_exists:
                return subprocess.CompletedProcess(argv, 1, "", f"a pull request already exists: {PR_URL}")
            out = PR_URL + "\n"
        elif argv[:3] == ["gh", "pr", "merge"]:  # the VM's gh (#1152)
            return subprocess.CompletedProcess(argv, 1, "", "unknown flag: --match-head-commit")
        elif argv[:4] == ["gh", "api", "-X", "PUT"] and not self.merge_ok:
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
        self.assertIn(f"{git.head}:refs/heads/nexus/agent-lab-1088", push)
        [pr] = git.ran(["gh", "pr", "create"])
        self.assertIn("tire0011/ai-research-graph", pr)
        [merge] = git.ran(MERGE)
        self.assertEqual(merge[4], "repos/tire0011/ai-research-graph/pulls/90/merge")
        self.assertIn(f"sha={git.head}", merge)
        self.assertIn("merge_method=squash", merge)
        self.assertIn(".github/workflows", worker.calls[0][0])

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
        self.assertEqual(git.ran(MERGE), [])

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

    def test_head_moved_during_tests(self):
        for changed in (True, False):
            git = FakeGit(changed=changed, ahead=1, move_head=True)
            self._run(git)
            self.assertFalse(self.last.merged)
            self.assertFalse(git.ran(["git", "push"]))

    def test_artifacts_hidden_by_exclude_patterns_fail_the_run(self):
        # 2026-12-20 (#1147): a test run can add patterns to .git/info/exclude
        # (or a .gitignore) and then generate artifacts git status ignores.
        git = FakeGit(test_artifacts=["generated/artifact.txt"])
        text, _ = self._run(git)
        self.assertFalse(self.last.merged)
        self.assertIn("changed during tests", text)
        self.assertFalse(git.ran(["git", "push"]))
        self.assertFalse(git.ran(["gh"]))

    def test_pycache_artifacts_during_tests_stay_tolerated(self):
        # The runner's own __pycache__/*.pyc excludes must keep test runs green.
        git = FakeGit(test_artifacts=["__pycache__/m.cpython-312.pyc", "pkg/__pycache__/m.pyc"])
        text, _ = self._run(git)
        self.assertTrue(self.last.merged, text)

    def test_existing_pr_head_mismatch_stops_merge(self):
        git = FakeGit(pr_exists=True, merge_ok=False)
        self._run(git)
        self.assertFalse(self.last.merged)
        [merge] = git.ran(MERGE)
        self.assertIn(f"sha={git.head}", merge)

    def test_interrupted_steps_stop_before_next_action(self):
        for step in ("commit", "unittest", "push", "create", "merge"):
            with self.subTest(step=step):
                git = FakeGit()

                def interrupt(argv, **kwargs):
                    if step in argv or (step == "merge" and argv[:4] == MERGE):
                        raise subprocess.TimeoutExpired(argv, 30)
                    return git(argv, **kwargs)

                self._run(interrupt)
                self.assertFalse(self.last.merged)
                self.assertIn("timed out", self.last.text)
                self.assertFalse(git.ran(MERGE))
                if step in ("commit", "unittest"):
                    self.assertFalse(git.ran(["git", "push"]))
                if step == "push":
                    self.assertFalse(git.ran(["gh"]))

    def test_real_git_candidate_and_retry_after_test_pollution(self):
        repo = Path(self.root, "ai-research-graph")
        repo.mkdir()

        def git(*args, data=None):
            return subprocess.run(["git", *args], cwd=repo, input=data, text=True,
                                  capture_output=True, check=True).stdout.strip()

        # Build local fixture objects directly, without invoking commit or hooks.
        def snapshot():
            tree = git("write-tree")
            identity = "Fixture <fixture@example.org> 1700000000 +0000"
            raw = f"tree {tree}\nauthor {identity}\ncommitter {identity}\n\nfixture\n"
            sha = git("hash-object", "-w", "-t", "commit", "--stdin", data=raw)
            git("update-ref", "HEAD", sha)
            return sha

        git("init")
        (repo / "old").write_text("old")
        git("add", "old")
        git("update-ref", "refs/remotes/origin/main", snapshot())
        package = repo / "new_package"
        source = package / 'a -> "b"[1]'
        generated = package / "generated"
        remote = FakeGit()
        tested = []

        def work(*args, **kwargs):
            git("rm", "old")
            package.mkdir()
            source.write_text("worker")
            return SimpleNamespace(success=True)

        def run(argv, **kwargs):
            if argv[:2] == ["git", "commit"]:
                snapshot()
                return subprocess.CompletedProcess(argv, 0)
            if argv[0] == "git" and argv[1] not in ("fetch", "push", "clone"):
                return subprocess.run(argv, **kwargs)
            if "unittest" in argv:
                tested.append(git("rev-parse", "HEAD"))
                if mutation == "generated":
                    generated.write_text("artifact")
                elif mutation == "excluded":
                    # #1147: hide the artifact from git status via .git/info/exclude
                    exclude = repo / ".git" / "info" / "exclude"
                    exclude.write_text(exclude.read_text() + "generated\n")
                    generated.write_text("artifact")
                elif mutation == "rewrite":
                    source.write_text("changed")
                elif mutation == "index":
                    source.write_text("staged")
                    git("add", "-A")
                    source.write_text("worker")
                elif mutation == "crash":
                    generated.write_text("partial")
                    raise OSError("test process crashed")
                elif mutation == "pycache":
                    cache = package / "__pycache__"
                    cache.mkdir()
                    (cache / "a.cpython-312.pyc").write_text("artifact")
            return remote(argv, **kwargs)

        worker = SimpleNamespace(run=work)
        for mutation in ("generated", "excluded", "rewrite", "index", "crash", "pycache", "clean"):
            with self.subTest(mutation=mutation):
                before = len(tested)
                calls = len(remote.calls)
                text, _ = self._run(run, worker)
                self.assertEqual(len(tested), before + 1, text)
                sha = tested[-1]
                self.assertEqual(git("ls-tree", "-rz", "--name-only", sha),
                                 str(source.relative_to(repo)) + "\0")
                self.assertEqual(git("show", f"{sha}:{source.relative_to(repo)}"), "worker")
                merged = mutation in ("pycache", "clean")
                self.assertEqual(self.last.merged, merged, text)
                pushed = [c for c in remote.calls[calls:] if c[:2] == ["git", "push"]]
                self.assertEqual(bool(pushed), merged, text)
                if not merged:
                    self.assertFalse([c for c in remote.calls[calls:] if c[:2] == ["gh"]], text)
        pushes = remote.ran(["git", "push"])
        self.assertEqual(len(pushes), 2)  # the pycache and clean iterations merged
        self.assertIn(f"{tested[-1]}:refs/heads/nexus/agent-lab-1088", pushes[-1])


class EuStepDispatchTests(unittest.TestCase):
    def _tick(self, result, **changes):
        fx = InitiativeFixture()
        self.runs, self.comments, self.closed = [], [], []
        runner = SimpleNamespace(run=lambda n, t, b: self.runs.append(n) or result)
        fx.controller = SimpleNamespace(handle_issue=lambda *a, **k: self.fail("controller must not run"))
        issue = {"number": 1095, "title": "open_question signal", "author": {"login": "tire0011"},
                 "body": f"Do it.\n\n---\n{EU_PROPOSAL_MARK}: runs.", "comments": [], **changes}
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

    def test_the_title_marks_an_eu_step_too(self):
        # #1260 had no mark in its body and ran in agent-lab, where nothing changed.
        self._tick(EuStepResult(True, "Merged"), title="ai-research-graph: hold-up check", body="Do it.")
        self.assertEqual(self.runs, [1095])

    def test_a_failed_eu_step_waits_for_the_owner(self):
        self._tick(EuStepResult(False, "fails its tests"))
        self.assertEqual(self.closed, [])
        [(number, text)] = self.comments
        self.assertEqual(number, 1095)
        self.assertTrue(text.startswith(WAITING_MARKER))


if __name__ == "__main__":
    unittest.main()
