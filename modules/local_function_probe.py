"""#1343 (#1332 part 3): resumable runner for the function-fill probe.

:func:`run_next_case` runs the first case without a row in ``local_function_fills`` in a
throwaway detached worktree at the case's commit and stores one row. A case is valid only
when its named tests pass with the original function and at least one fails with the blanked
one; otherwise the row says ``invalid_case`` and no model call is made. Temperature 0, fixed
seed, at most 400 answer tokens; a rejected answer or failing tests get one repair round.
The worktree is always removed, also after an error; no scheduler, no real model call
(part 4). A case maps ``module``, ``function``, ``commit`` and ``tests`` (repo-relative
paths); *complete* is the client or its ``complete`` method and may return an awaitable;
``run_tests(worktree, tests) -> (all_passed, output)`` defaults to pytest with
:func:`build_verification_test_env` and a time limit.
"""

from __future__ import annotations

import asyncio
import inspect
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from modules.local_function_fill import blank_function, fill_prompt, insert_function, repair_prompt
from modules.verification_env import build_verification_test_env

MAX_ANSWER_TOKENS = 400
SEED = 1332
TEST_TIMEOUT_SECONDS = 120.0
WORKTREE_PREFIX = "nexus-function-fill-"

SCHEMA = """CREATE TABLE IF NOT EXISTS local_function_fills (id INTEGER PRIMARY KEY AUTOINCREMENT,
    module TEXT NOT NULL, function TEXT NOT NULL, "commit" TEXT NOT NULL, outcome TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL, answer_tokens INTEGER NOT NULL, seconds REAL NOT NULL,
    repair_round INTEGER NOT NULL, created_at TEXT NOT NULL, UNIQUE (module, function, "commit"))"""


def _git(repo: str, args: list[str], check: bool = True) -> None:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=300)
    if check and done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} failed: {done.stderr.strip()[:400]}")


def _remove_worktree(repo: str, path: str) -> None:
    """Remove the throwaway worktree and its registration; never raises."""
    shutil.rmtree(path, ignore_errors=True)
    try:
        _git(repo, ["worktree", "prune"], check=False)
    except Exception:  # noqa: BLE001
        pass


async def _awaited(value: Any) -> Any:
    return await value


def _call(call: Callable, prompt: str) -> str:
    """One model call at temperature 0, fixed seed, bounded answer."""
    answer = call(prompt=prompt, temperature=0.0, max_tokens=MAX_ANSWER_TOKENS, seed=SEED)
    return str(asyncio.run(_awaited(answer))) if inspect.isawaitable(answer) else str(answer)


def default_run_tests(worktree: str, tests: Sequence[str],
                      timeout: float = TEST_TIMEOUT_SECONDS) -> tuple[bool, str]:
    """Run *tests* with pytest in *worktree*; return ``(all_passed, output)``."""
    env = build_verification_test_env()
    # No .pyc: the module is rewritten between runs and a same-size rewrite inside one
    # second would otherwise be served stale (the pyc stores the mtime in seconds).
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
            cwd=worktree, env=env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=timeout, check=False)
        return done.returncode == 0, (done.stdout + done.stderr)[-4000:]
    except subprocess.TimeoutExpired:
        return False, f"pytest timed out after {timeout:g}s"


def _run_case(repo: str, case: Mapping[str, Any], complete: Any,
              run_tests: Callable) -> tuple[str, int, int, float, int]:
    """Work one case in a temporary worktree; return outcome, tokens, seconds, repair flag."""
    module, name, commit = case["module"], case["function"], case["commit"]
    tests = [str(t) for t in case["tests"]]
    worktree = tempfile.mkdtemp(prefix=WORKTREE_PREFIX)
    try:
        _git(repo, ["worktree", "add", "--detach", worktree, commit])
        path = Path(worktree) / module
        source = path.read_text(encoding="utf-8")
        test_source = "\n\n".join((Path(worktree) / t).read_text(encoding="utf-8") for t in tests)
        if not run_tests(worktree, tests)[0]:
            return "invalid_case", 0, 0, 0.0, 0
        try:
            blanked = blank_function(source, name)
            prompt = fill_prompt(source, name, test_source)
        except ValueError:
            return "invalid_case", 0, 0, 0.0, 0
        path.write_text(blanked, encoding="utf-8")
        if run_tests(worktree, tests)[0]:
            return "invalid_case", 0, 0, 0.0, 0
        call = complete if callable(complete) else complete.complete
        # Token counts are the len/4 estimate modules.nexus_planner uses.
        prompt_tokens = len(prompt.encode()) // 4
        answer_tokens, seconds, repair = 0, 0.0, 0
        outcome, current, failure = "tests_fail", prompt, ""
        for round_no in (0, 1):
            started = time.monotonic()
            try:
                answer = _call(call, current)
            except (TimeoutError, asyncio.TimeoutError):
                outcome = "too_slow"
                break
            seconds += time.monotonic() - started
            answer_tokens += len(answer.encode()) // 4
            new_source, reason = insert_function(blanked, name, answer)
            if reason:
                outcome, failure = f"rejected: {reason}", reason
            else:
                path.write_text(new_source, encoding="utf-8")
                passed, output = run_tests(worktree, tests)
                if passed:
                    outcome = "pass"
                    break
                outcome, failure = "tests_fail", output
            if round_no == 0:
                try:
                    current = repair_prompt(prompt, answer, failure)
                except ValueError:
                    break
                repair = 1
        return outcome, prompt_tokens, answer_tokens, seconds, repair
    finally:
        _remove_worktree(repo, worktree)


def run_next_case(db_path: str, repo: str, cases: Sequence[Mapping[str, Any]], complete: Any,
                  run_tests: Callable = default_run_tests) -> str | None:
    """Run the first case without a row and store its outcome; None when all are done."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(SCHEMA)
        done = set(conn.execute('SELECT module, function, "commit" FROM local_function_fills'))
        case = next((c for c in cases if (c["module"], c["function"], c["commit"]) not in done), None)
        if case is None:
            return None
        outcome, prompt_tokens, answer_tokens, seconds, repair = _run_case(
            repo, case, complete, run_tests)
        conn.execute(
            'INSERT INTO local_function_fills (module, function, "commit", outcome, prompt_tokens,'
            ' answer_tokens, seconds, repair_round, created_at) VALUES (?,?,?,?,?,?,?,?,?)',
            (case["module"], case["function"], case["commit"], outcome, prompt_tokens,
             answer_tokens, seconds, repair, datetime.now(timezone.utc).isoformat()))
        conn.commit()
        return outcome
    finally:
        conn.close()
