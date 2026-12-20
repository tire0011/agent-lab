"""Work an EU step in tire0011/ai-research-graph (owner 2026-12-16/18).

Nexus changes ai-research-graph in its own checkout, runs that repository's
tests and, when they pass, opens a pull request there and merges it itself
(owner 2026-12-18: no approval needed for work on ai-research-graph). Nothing
is posted anywhere else.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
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


def _porcelain_paths(status_output: str) -> list[str]:
    """Extract worktree paths from `git status --porcelain` output.

    Handles plain entries ("XY path") and rename/copy entries
    ("XY old -> new", where the worktree path is the one after the arrow).
    """
    paths: list[str] = []
    for line in status_output.splitlines():
        if len(line) < 4:
            continue
        path = line[3:]
        if " -> " in path:
            path = path.rsplit(" -> ", 1)[1]
        paths.append(path)
    return paths


@dataclass(frozen=True)
class EuStepResult:
    merged: bool
    text: str


def _tail(text: str) -> str:
    return (text or "").strip()[-_TAIL_CHARS:]


def task_prompt(number: int, title: str, body: str) -> str:
    return (
        f"You work in a checkout of {EU_RESEARCH_REPO}. Make the change this "
        "approved step asks for, with tests, and keep it small. Follow the "
        "repository's README, CONTRIBUTING.md and RESEARCH_DECISION_GATES.md. "
        "Do not contact anyone, open issues or post comments. Leave the change "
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
            status = self._git("status", "--porcelain").stdout
            dirty = bool(status.strip())
            # 2026-12-20 (#1132): snapshot the dirty paths BEFORE the test run so
            # that files the tests create (e.g. __pycache__, generated artifacts)
            # are not swept into the commit by a blanket `git add -A`.
            dirty_paths = _porcelain_paths(status) if dirty else []
            ahead = int(self._git("rev-list", "--count", "origin/main..HEAD").stdout.strip() or 0)
            if not dirty and not ahead:
                return EuStepResult(False, f"The coding run made no change in {EU_RESEARCH_REPO}.")
            tests = self._run(test_command(), timeout=TEST_TIMEOUT_SECONDS)
            if tests.returncode != 0:
                return EuStepResult(False, f"The change in {EU_RESEARCH_REPO} fails its tests, so nothing was "
                                    f"pushed:\n\n```\n{_tail(tests.stderr or tests.stdout)}\n```")
            if dirty:
                self._git("add", "--", *dirty_paths)
                self._git("commit", "-m", f"{title}\n\nNexus, step tire0011/agent-lab#{number}.")
            self._git("push", "--force", "origin", f"HEAD:refs/heads/{branch}")
            pr = self._run([
                "gh", "pr", "create", "--repo", EU_RESEARCH_REPO, "--base", "main", "--head", branch,
                "--title", title[:120],
                "--body", f"Step tire0011/agent-lab#{number}.\n\n"
                          "Tests: `python -m unittest discover -s tests` (Python 3.12) passed.",
            ])
            if pr.returncode != 0 and "already exists" not in (pr.stderr or ""):
                return EuStepResult(False, f"Branch `{branch}` is pushed, but the pull request failed: {_tail(pr.stderr)}")
            url = pr.stdout.strip() if pr.returncode == 0 else f"branch `{branch}`"
            merge = self._run(["gh", "pr", "merge", branch, "--repo", EU_RESEARCH_REPO, "--squash", "--delete-branch"])
            if merge.returncode != 0:
                return EuStepResult(False, f"Pull request {url} is open, but the merge failed: {_tail(merge.stderr)}")
            return EuStepResult(True, f"Merged into {EU_RESEARCH_REPO} after its tests passed: {url}")
        except Exception as exc:  # noqa: BLE001 - reported on the issue
            return EuStepResult(False, f"The step could not run in {EU_RESEARCH_REPO}: {exc}")
