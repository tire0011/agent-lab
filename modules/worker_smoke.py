"""Startup smoke checks for the external coding CLIs through the guarded worker
path (#994, deferred from the #991 review so the change could merge).

Every experiment worker already runs its CLI via
``modules.coding_worker.worker_command``, which prepends
``/usr/bin/setpriv --no-new-privs --`` while a ``GuardedWorker`` scope is active
(``modules.checkout_guard``). What had not been shown end to end is that each
provider's real CLI *process* starts with NoNewPrivs set. These smoke checks
run one trivial task per provider (claude, codex, vibe) through
``GuardedWorker`` and read ``NoNewPrivs`` from the launched process's
``/proc/<pid>/status`` via the workers' ``on_process`` hook, so the check
observes the actual CLI process, not just the composed argv.

Run on the production VM to record the result, e.g.::

    python3 -m modules.worker_smoke --json
    python3 scripts/verify_issue_994_followup.py   # full #994 report

``--bin provider=/path/to/cli`` overrides a CLI location (used by the tests
with a stub). No application secrets are handed to the CLIs: the workers build
their own filtered environment.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from modules.checkout_guard import GuardedWorker
from modules.claude_worker import ClaudeWorker
from modules.codex_worker import CodexWorker
from modules.coding_provider import default_vibe_bin, provider_binary
from modules.vibe_worker import VibeWorker

SMOKE_PROVIDERS = ("claude", "codex", "vibe")
SMOKE_TASK = "Reply with exactly one word: OK"
_NO_NEW_PRIVS_RE = re.compile(r"^NoNewPrivs:\s+(\d+)\s*$", re.MULTILINE)


def no_new_privs(pid: int) -> str | None:
    """The ``NoNewPrivs`` value of a running process ("0"/"1"), or None."""
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = _NO_NEW_PRIVS_RE.search(status)
    return match.group(1) if match else None


def default_bin(provider: str) -> str:
    """The CLI the provider would use here (env overrides honored)."""
    if provider == "vibe":
        return default_vibe_bin()
    return provider_binary(provider)


def _build_worker(provider: str, binary: str) -> Any:
    if provider == "claude":
        return ClaudeWorker(claude_bin=binary, db_path=None)
    if provider == "codex":
        return CodexWorker(codex_bin=binary, db_path=None)
    if provider == "vibe":
        return VibeWorker(vibe_bin=binary, db_path=None)
    raise ValueError(f"unknown smoke provider {provider!r}; known: {SMOKE_PROVIDERS}")


@dataclass
class SmokeResult:
    provider: str
    binary: str
    started: bool = False
    no_new_privs: str | None = None
    argv_prefix: list[str] | None = None
    exit_code: int | None = None
    success: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        """The CLI process started with NoNewPrivs set and exited cleanly
        (the #994 check; a missing CLI still starts the setpriv wrapper with
        NoNewPrivs=1 but exits 127, so it is not ok)."""
        return self.started and self.no_new_privs == "1" and self.exit_code == 0


def smoke_check_provider(
    provider: str,
    working_dir: str,
    repo_root: str,
    *,
    bins: dict[str, str] | None = None,
    task: str = SMOKE_TASK,
    timeout_seconds: int = 120,
) -> SmokeResult:
    """Run one trivial *provider* task through ``GuardedWorker`` and observe the
    launched CLI process. ``bins`` overrides the CLI path per provider."""
    binary = (bins or {}).get(provider) or default_bin(provider)
    worker = _build_worker(provider, binary)
    observed: dict[str, Any] = {}

    def on_process(proc: Any) -> None:
        if proc is None:
            return
        observed["proc"] = proc
        observed["no_new_privs"] = no_new_privs(proc.pid)
        try:
            observed["argv_prefix"] = [str(a) for a in proc.args[:3]]
        except Exception:  # noqa: BLE001 - observation must never break the run
            pass
        observed["started"] = True

    result = SmokeResult(provider=provider, binary=binary)
    try:
        guarded = GuardedWorker(worker, repo_root)
        run = guarded.run(
            task, working_dir,
            sandbox="read-only",
            timeout_seconds=timeout_seconds,
            # The progress-watched path is the one that reports the spawned
            # process through on_process (the plain subprocess.run fallback
            # never sees it).
            stall_seconds=float(timeout_seconds),
            on_process=on_process,
        )
        result.started = bool(observed.get("started"))
        result.no_new_privs = observed.get("no_new_privs")
        result.argv_prefix = observed.get("argv_prefix")
        proc = observed.get("proc")
        if proc is not None:
            try:
                result.exit_code = proc.returncode
            except Exception:  # noqa: BLE001 - observation must never break the run
                pass
        result.success = bool(getattr(run, "success", False))
        result.error = getattr(run, "error", None)
    except Exception as exc:  # noqa: BLE001 - a failed smoke check is a result, not a crash
        result.error = f"{type(exc).__name__}: {exc}"
    return result


def run_all(
    working_dir: str,
    repo_root: str,
    *,
    bins: dict[str, str] | None = None,
    timeout_seconds: int = 120,
) -> list[SmokeResult]:
    return [
        smoke_check_provider(provider, working_dir, repo_root,
                             bins=bins, timeout_seconds=timeout_seconds)
        for provider in SMOKE_PROVIDERS
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Startup smoke checks for the claude/codex/vibe CLIs through the "
                    "guarded worker path: each CLI must start with NoNewPrivs set (#994).",
    )
    parser.add_argument("--workdir", default=None,
                        help="scratch working directory for the smoke tasks (default: a fresh temp dir)")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]),
                        help="deployed checkout the guard watches (default: this repository)")
    parser.add_argument("--bin", action="append", default=[], metavar="PROVIDER=PATH",
                        help="override a CLI path, e.g. --bin codex=/tmp/stub-codex (repeatable)")
    parser.add_argument("--timeout", type=int, default=120, help="per-CLI timeout in seconds")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)

    workdir = args.workdir or tempfile.mkdtemp(prefix="nexus-smoke-")
    Path(workdir).mkdir(parents=True, exist_ok=True)
    bins = dict(item.split("=", 1) for item in args.bin if "=" in item)
    results = run_all(workdir, args.repo_root, bins=bins, timeout_seconds=args.timeout)
    report = {
        "check": "guarded_worker_startup_smoke",
        "issue": 994,
        "ok": all(r.ok for r in results),
        "providers": [asdict(r) for r in results],
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for r in results:
            state = "OK" if r.ok else "FAILED"
            print(f"{r.provider}: {state} (started={r.started}, "
                  f"NoNewPrivs={r.no_new_privs}, argv_prefix={r.argv_prefix}, "
                  f"error={r.error})")
        print("overall:", "OK" if report["ok"] else "FAILED")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
