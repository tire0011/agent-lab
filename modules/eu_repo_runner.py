"""Work an approved EU step in tire0011/ai-research-graph (owner 2026-12-16).

The owner approves the step on its agent-lab issue (removes the ``proposal``
label). Nexus then changes ai-research-graph in its own checkout, runs that
repository's tests and opens a draft pull request there. Nexus never merges it:
the owner reviews and merges, which is the final review. Nothing is posted
anywhere else.
"""

from __future__ import annotations

import shutil
import subprocess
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


def _tail(text: str) -> str:
    return (text or "").strip()[-_TAIL_CHARS:]


def task_prompt(number: int, title: str, body: str) -> str:
    return (
        f"You work in a checkout of {EU_RESEARCH_REPO}. Make the change this "
        "approved step asks for, with tests, and keep it small. Follow the "
        "repository's README, CONTRIBUTING.md and RESEARCH_DECISION_GATES.md. "
        "Do not contact anyone, open issues or post comments. Leave the change "
        "uncommitted: do not commit, push or open a pull request; Nexus runs the "
        "tests and opens the draft pull request for the owner's review.\n\n"
        f"Step (agent-lab #{number}): {title}\n\n{body}"
    )


class EuRepoRunner:
    """One approved step: change, test, open a draft PR. Returns the comment
    for the agent-lab issue."""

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

    def run(self, number: int, title: str, body: str) -> str:
        branch = f"nexus/agent-lab-{number}"
        try:
            self._fresh_branch(branch)
            result = self._worker.run(task_prompt(number, title, body), str(self._dir),
                                      sandbox="workspace-write", timeout_seconds=WORKER_TIMEOUT_SECONDS)
            if not getattr(result, "success", False):
                return (f"The coding run in {EU_RESEARCH_REPO} failed: "
                        f"{_tail(getattr(result, 'error', None) or getattr(result, 'stderr', '') or 'no detail')}")
            # 2026-12-17: Codex committed, pushed and opened the PR itself, so a
            # clean tree alone is not "no change"; commits ahead of main count.
            dirty = bool(self._git("status", "--porcelain").stdout.strip())
            ahead = int(self._git("rev-list", "--count", "origin/main..HEAD").stdout.strip() or 0)
            if not dirty and not ahead:
                return f"The coding run made no change in {EU_RESEARCH_REPO}."
            tests = self._run(test_command(), timeout=TEST_TIMEOUT_SECONDS)
            if tests.returncode != 0:
                return (f"The change in {EU_RESEARCH_REPO} fails its tests, so no pull request was "
                        f"opened:\n\n```\n{_tail(tests.stderr or tests.stdout)}\n```")
            if dirty:
                self._git("add", "-A")
                self._git("commit", "-m", f"{title}\n\nNexus, approved step tire0011/agent-lab#{number}.")
            self._git("push", "--force", "origin", f"HEAD:refs/heads/{branch}")
            pr = self._run([
                "gh", "pr", "create", "--repo", EU_RESEARCH_REPO, "--base", "main", "--head", branch,
                "--draft", "--title", title[:120],
                "--body", f"Approved step tire0011/agent-lab#{number}. Draft for the owner's review; "
                          "Nexus does not merge it.\n\nTests: `python -m unittest discover -s tests` (Python 3.12) passed.",
            ])
            if pr.returncode != 0:
                if "already exists" in (pr.stderr or ""):
                    return (f"Branch `{branch}` is pushed and its pull request already exists: "
                            f"{_tail(pr.stderr)}\n\nNexus does not merge it. Merge or close it, then answer here.")
                return f"Branch `{branch}` is pushed, but the pull request failed: {_tail(pr.stderr)}"
            return (f"Draft pull request for the owner's review: {pr.stdout.strip()}\n\n"
                    "Nexus does not merge it. Merge or close it, then answer here.")
        except Exception as exc:  # noqa: BLE001 - reported on the issue
            return f"The step could not run in {EU_RESEARCH_REPO}: {exc}"
