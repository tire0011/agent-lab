"""Submit a tested and reviewed patch to another project (owner 2026-12-26).

Runs only for an agent-lab issue with the ``submit`` label. The branch goes to
the owner's fork. Where the project's rules allow it, Nexus opens the pull
request; everywhere else the owner opens it from a prepared link with their own
words. The token (classic, only ``public_repo``) is read here and never reaches
a coding agent.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

TOKEN_ENV = "NEXUS_PUBLIC_REPO_TOKEN"
# Their rules (read 2026-12-26) name no limit for AI-written changes, no prior
# agreement and no certificate a person must give (Fed-BioMed has the DCO).
# Everywhere else the owner opens the pull request.
AUTO_PULL_REQUEST = frozenset({"flwrlabs/flower", "pyg-team/pytorch_geometric"})
_HELPER = ("credential.helper=!f() { echo username=x-access-token; "
           f"echo \"password=${TOKEN_ENV}\"; }}; f")


def pull_request_body(spec: dict[str, Any]) -> str:
    return (
        f"Fixes #{spec['issue']}\n\n{spec['summary']}\n\n"
        "**Tests:** the changed tests pass with this change and fail without it "
        "(run on Linux with Python 3.12).\n\n"
        "**AI use:** an AI coding agent wrote this change, and a second AI model "
        "reviewed it. The account owner is responsible for it and answers questions here.\n"
    )


class ExternalPullRequest:
    def __init__(self, root: Path, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
                 sleep: Callable[[float], None] = time.sleep, token: str | None = None) -> None:
        self._root, self._runner, self._sleep = Path(root), runner, sleep
        self._token = token if token is not None else os.environ.get(TOKEN_ENV, "").strip()

    def _run(self, argv: list[str], cwd: Path, payload: Any = None) -> str:
        env = {**os.environ, "GH_TOKEN": self._token, TOKEN_ENV: self._token, "GIT_TERMINAL_PROMPT": "0"}
        proc = self._runner(argv, cwd=str(cwd), capture_output=True, text=True, timeout=600, check=False, env=env,
                            input=None if payload is None else json.dumps(payload))
        if proc.returncode != 0:
            detail = (proc.stderr or "").replace(self._token, "***").strip()[-400:]
            raise RuntimeError(f"{' '.join(argv[:2])} failed: {detail}")
        return proc.stdout or ""

    def _api(self, path: str, payload: Any = None) -> Any:
        argv = ["gh", "api", path] + (["-X", "POST", "--input", "-"] if payload is not None else [])
        return json.loads(self._run(argv, self._root, payload) or "null")

    def submit(self, number: int, still_free: Callable[[str, int], str]) -> tuple[bool, str]:
        """(sent, text for the agent-lab issue)."""
        try:
            if not self._token:
                return False, f"`{TOKEN_ENV}` is not set, so nothing was sent."
            spec = json.loads((self._root / "patches" / f"agent-lab-{number}.json").read_text(encoding="utf-8"))
            patch = self._root / "patches" / f"agent-lab-{number}.patch"
            repo, issue = str(spec["repo"]), int(spec["issue"])
            if not spec.get("ready"):
                return False, "The patch did not pass its tests and its review, so nothing was sent."
            taken = still_free(repo, issue)
            if taken:
                return False, f"The issue is no longer free ({taken}), so nothing was sent."
            user = self._api("user")
            upstream = self._api(f"repos/{repo}")
            fork = self._api(f"repos/{repo}/forks", {})["full_name"]
            for _ in range(20):  # a new fork takes a moment
                try:
                    self._api(f"repos/{fork}/git/ref/heads/{upstream['default_branch']}")
                    break
                except RuntimeError:
                    self._sleep(6)
            branch = f"fix-issue-{issue}"
            path = self._root / repo.replace("/", "__")
            self._run(["git", "checkout", "-q", "-f", "-B", branch, spec["base"]], path)
            self._run(["git", "clean", "-fdq"], path)
            self._run(["git", "apply", "--index", str(patch.resolve())], path)
            email = f"{user['id']}+{user['login']}@users.noreply.github.com"
            title = re.sub(r"\s+", " ", str(spec["title"])).strip()
            self._run(["git", "-c", f"user.name={user.get('name') or user['login']}", "-c", f"user.email={email}",
                       "commit", "-q", "--no-verify", "-m", title], path)
            self._run(["git", "-c", "credential.helper=", "-c", _HELPER, "push", "-q", "--force",
                       f"https://github.com/{fork}.git", f"HEAD:refs/heads/{branch}"], path)
            head = f"{fork.split('/')[0]}:{branch}"
            if repo not in AUTO_PULL_REQUEST:
                link = f"https://github.com/{repo}/compare/{upstream['default_branch']}...{head}?expand=1"
                return True, (
                    f"The branch is ready. `{repo}` asks for a person here, so the owner opens the pull request "
                    f"with their own words and says that AI was used:\n\n`{link}`\n\n"
                    f"Suggested title: `{title}`. It fixes issue {issue}."
                )
            pull = self._api(f"repos/{repo}/pulls", {
                "title": title, "head": head, "base": upstream["default_branch"],
                "body": pull_request_body(spec), "maintainer_can_modify": True})
            return True, f"Pull request opened: `{pull['html_url']}`. The maintainers decide now."
        except Exception as exc:  # noqa: BLE001 - reported on the issue
            return False, f"The submission failed: {str(exc).replace(self._token or chr(0), '***')}"
