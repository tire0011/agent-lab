"""Have a patch for another project tested on a GitHub runner (owner 2026-12-26).

The patch goes to a short-lived ``external/`` branch of agent-lab, whose only
workflow runs scripts/external_check.py. So another project's code and its
dependencies never run on the VM, where the keys are.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from typing import Any, Callable

REPOSITORY = "tire0011/agent-lab"
_WAIT_SECONDS = 45 * 60
_POLL_SECONDS = 30


class ExternalCheck:
    def __init__(self, cwd: str, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._cwd, self._runner, self._sleep = cwd, runner, sleep

    def _api(self, path: str, payload: Any = None, method: str = "GET", raw: bool = False) -> Any:
        argv = ["gh", "api", "-X", method, f"repos/{REPOSITORY}/{path}"]
        if payload is not None:
            argv += ["--input", "-"]
        proc = self._runner(argv, cwd=self._cwd, capture_output=True, text=True, timeout=120, check=False,
                            input=None if payload is None else json.dumps(payload))
        if proc.returncode != 0:
            raise RuntimeError(f"gh api {path} failed: {(proc.stderr or '').strip()[-300:]}")
        return proc.stdout if raw else json.loads(proc.stdout or "null")

    def run(self, number: int, repo: str, base: str, patch: str) -> tuple[bool, str]:
        """(passed, one sentence). Never raises."""
        ref = f"heads/external/{number}"
        try:
            main = self._api("git/ref/heads/main")["object"]["sha"]
            tree = self._api("git/trees", {"base_tree": main, "tree": [{
                "path": "external-check.json", "mode": "100644", "type": "blob",
                "content": json.dumps({"repo": repo, "base": base, "patch": patch})}]}, "POST")["sha"]
            sha = self._api("git/commits", {
                "message": f"External check for issue {number}", "tree": tree, "parents": [main]}, "POST")["sha"]
            try:
                self._api(f"git/refs/{ref}", method="DELETE", raw=True)
            except RuntimeError:
                pass  # no earlier branch
            self._api("git/refs", {"ref": f"refs/{ref}", "sha": sha}, "POST")
            try:
                return self._result(sha)
            finally:
                self._api(f"git/refs/{ref}", method="DELETE", raw=True)
        except Exception as exc:  # noqa: BLE001 - an unknown result is not a pass
            return False, f"the test run could not be read: {exc}"

    def _result(self, sha: str) -> tuple[bool, str]:
        for _ in range(_WAIT_SECONDS // _POLL_SECONDS):
            self._sleep(_POLL_SECONDS)
            runs = [r for r in self._api(f"commits/{sha}/check-runs")["check_runs"] if r["name"] == "check"]
            if runs and runs[0]["status"] == "completed":
                log = self._api(f"actions/jobs/{runs[0]['id']}/logs", raw=True)
                found = re.findall(r"RESULT: (.+)", log)
                text = found[-1].strip() if found else f"the test run ended with {runs[0]['conclusion']}"
                return runs[0]["conclusion"] == "success", text
        return False, "the test run did not finish in time"
