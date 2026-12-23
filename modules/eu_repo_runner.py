"""Work an EU step in tire0011/ai-research-graph (owner 2026-12-16/18).

Nexus changes ai-research-graph in its own checkout, runs that repository's
tests and, when they pass, opens a pull request there and merges it itself
(owner 2026-12-18: no approval needed for work on ai-research-graph). Nothing
is posted anywhere else.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Callable

from modules.nexus_planner import EU_RESEARCH_REPO

# ai-research-graph needs Python 3.12; the VM has 3.10, so uv provides it.
_UV_FALLBACK = "/home/agent/.local/bin/uv"


def test_command() -> list[str]:
    uv = shutil.which("uv") or _UV_FALLBACK
    return [uv, "run", "--no-project", "--python", "3.12", "python", "-m", "unittest", "discover", "-s", "tests"]


TEST_TIMEOUT_SECONDS = 1800
WORKER_TIMEOUT_SECONDS = 3600
_TAIL_CHARS = 1500

Runner = Callable[..., subprocess.CompletedProcess]
_LOCAL_IGNORES = ("__pycache__/", "*.pyc")


@dataclass(frozen=True)
class EuStepResult:
    merged: bool
    text: str


def _tail(text: str) -> str:
    return (text or "").strip()[-_TAIL_CHARS:]


def _is_local_ignore(path: str) -> bool:
    """True when a worktree path matches the _LOCAL_IGNORES gitignore patterns."""
    parts = path.split("/")
    for pattern in _LOCAL_IGNORES:
        if pattern.endswith("/"):
            if pattern[:-1] in parts[:-1]:
                return True
        elif fnmatchcase(parts[-1], pattern):
            return True
    return False


def task_prompt(number: int, title: str, body: str) -> str:
    return (
        f"You work in a checkout of {EU_RESEARCH_REPO}. Make the change this "
        "approved step asks for, with tests, and keep it small. Follow the "
        "repository's README, CONTRIBUTING.md and RESEARCH_DECISION_GATES.md. "
        "Do not contact anyone, open issues or post comments. Do not change "
        ".github/workflows: the push would be rejected. If the step needs a "
        "workflow change, describe it in docs/ instead. Leave the change "
        "uncommitted: do not commit, push or open a pull request; Nexus runs the "
        "tests, opens the pull request and merges it when they pass.\n\n"
        f"Step (agent-lab #{number}): {title}\n\n{body}"
    )


class EuRepoRunner:
    """One step: change, test, open a PR and merge it."""

    def __init__(self, work_root: str, worker: Any, runner: Runner = subprocess.run,
                 remote: str | None = None) -> None:
        self._dir = Path(work_root) / EU_RESEARCH_REPO.split("/")[1]
        self._worker = worker
        self._runner = runner
        self._remote = remote or f"https://github.com/{EU_RESEARCH_REPO}.git"

    def _run(self, argv: list[str], *, timeout: int = 300, cwd: Path | None = None) -> subprocess.CompletedProcess:
        return self._runner(argv, cwd=str(cwd or self._dir), capture_output=True, text=True,
                            timeout=timeout, check=False)

    def _git(self, *args: str) -> subprocess.CompletedProcess:
        proc = self._run(["git", *args])
        if proc.returncode != 0:
            raise RuntimeError(f"git {args[0]} failed: {_tail(proc.stderr)}")
        return proc

    def _fresh_branch(self, branch: str) -> None:
        if not (self._dir / ".git").exists():
            self._dir.parent.mkdir(parents=True, exist_ok=True)
            proc = self._run(["git", "clone", self._remote, str(self._dir)], cwd=self._dir.parent, timeout=600)
            if proc.returncode != 0:
                raise RuntimeError(f"git clone failed: {_tail(proc.stderr)}")
        self._git("fetch", "origin", "main")
        self._git("checkout", "-f", "-B", branch, "origin/main")
        self._git("clean", "-fdx")
        # 2026-12-18: ai-research-graph#84 committed ~100 __pycache__ files the
        # test run had written; the repository has no .gitignore for them.
        exclude = self._dir / ".git" / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        lines = exclude.read_text().splitlines() if exclude.exists() else []
        missing = [p for p in _LOCAL_IGNORES if p not in lines]
        if missing:
            exclude.write_text("\n".join([*lines, *missing]) + "\n")

    def _dirty(self) -> bool:
        return bool(self._git("status", "--porcelain", "--untracked-files=all",
                              "--ignore-submodules=none").stdout)

    def _clean_against(self, candidate: str) -> bool:
        """True when index and worktree are identical to the candidate commit.

        2026-12-20 (#1147): git status honors .gitignore and .git/info/exclude,
        which a test run can edit to hide generated artifacts, so compare the
        trees directly; only the _LOCAL_IGNORES excludes this runner writes
        itself are tolerated.
        """
        tree = self._git("rev-parse", f"{candidate}^{{tree}}").stdout.strip()
        if self._git("write-tree").stdout.strip() != tree:
            return False
        diff = self._run(["git", "diff", "--quiet", candidate, "--"])
        if diff.returncode not in (0, 1):
            raise RuntimeError(f"git diff failed: {_tail(diff.stderr)}")
        if diff.returncode == 1:
            return False
        others = self._git("ls-files", "-z", "--others").stdout.split("\0")
        return all(not path or _is_local_ignore(path) for path in others)

    def _head(self) -> str:
        return self._git("rev-parse", "--verify", "HEAD^{commit}").stdout.strip()

    def run(self, number: int, title: str, body: str) -> EuStepResult:
        branch = f"nexus/agent-lab-{number}"
        try:
            self._fresh_branch(branch)
            result = self._worker.run(task_prompt(number, title, body), str(self._dir),
                                      sandbox="workspace-write", timeout_seconds=WORKER_TIMEOUT_SECONDS)
            if not getattr(result, "success", False):
                return EuStepResult(False, f"The coding run in {EU_RESEARCH_REPO} failed: "
                                    f"{_tail(getattr(result, 'error', None) or getattr(result, 'stderr', '') or 'no detail')}")
            # 2026-12-17: Codex committed, pushed and opened the PR itself, so a
            # clean tree alone is not "no change"; commits ahead of main count.
            if self._dirty():
                self._git("add", "-A")
                self._git("commit", "-m", f"{title}\n\nNexus, step tire0011/agent-lab#{number}.")
            elif not int(self._git("rev-list", "--count", "origin/main..HEAD").stdout):
                return EuStepResult(False, f"The coding run made no change in {EU_RESEARCH_REPO}.")

            candidate = self._head()
            if self._dirty():
                return EuStepResult(False, "Uncommitted changes before tests. Nothing pushed.")
            tests = self._run(test_command(), timeout=TEST_TIMEOUT_SECONDS)
            if tests.returncode != 0:
                return EuStepResult(False, f"The change in {EU_RESEARCH_REPO} fails its tests, so nothing was "
                                    f"pushed:\n\n```\n{_tail(tests.stderr or tests.stdout)}\n```")
            if self._head() != candidate or not self._clean_against(candidate):
                return EuStepResult(False, "HEAD, index or working tree changed during tests. Nothing pushed.")
            self._git("push", "--force", "origin", f"{candidate}:refs/heads/{branch}")
            pr = self._run([
                "gh", "pr", "create", "--repo", EU_RESEARCH_REPO, "--base", "main", "--head", branch,
                "--title", title[:120],
                "--body", f"Step tire0011/agent-lab#{number}. "
                          f"Coding agent: {getattr(self._worker, 'provider', None) or 'unknown'}.\n\n"
                          "Tests: `python -m unittest discover -s tests` (Python 3.12) passed.",
            ])
            if pr.returncode != 0 and "already exists" not in (pr.stderr or ""):
                return EuStepResult(False, f"Branch `{branch}` is pushed, but the pull request failed: {_tail(pr.stderr)}")
            found = re.search(r"https://github\.com/\S+/pull/(\d+)", f"{pr.stdout}\n{pr.stderr}")
            if found is None:
                return EuStepResult(False, f"Branch `{branch}` is pushed, but its pull request was not found.")
            url = found.group(0)
            # REST, not `gh pr merge`: the VM's gh has no --match-head-commit
            # (#1152). `sha` makes GitHub refuse any head but the tested one.
            merge = self._run(["gh", "api", "-X", "PUT", f"repos/{EU_RESEARCH_REPO}/pulls/{found.group(1)}/merge",
                               "-f", f"sha={candidate}", "-f", "merge_method=squash"])
            if merge.returncode != 0:
                return EuStepResult(False, f"Pull request {url} is open, but the merge failed: {_tail(merge.stderr)}")
            # Best effort: a branch left behind is harmless.
            self._run(["gh", "api", "-X", "DELETE", f"repos/{EU_RESEARCH_REPO}/git/refs/heads/{branch}"])
            return EuStepResult(True, f"Merged into {EU_RESEARCH_REPO} after its tests passed: {url}")
        except Exception as exc:  # noqa: BLE001 - reported on the issue
            return EuStepResult(False, f"The step could not run in {EU_RESEARCH_REPO}: {exc}")
