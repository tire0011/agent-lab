"""#1343 (#1332 part 3): resumable runner for the function-fill probe; #1355 review follow-up.

Selection+claim and the outcome insert each run in one short ``BEGIN IMMEDIATE`` transaction, so
the SQLite write lock is never held during model calls or pytest runs; a claim row with expiry lets
a second runner take over a crashed runner's case. Client timeout signals, raised or returned,
become ``too_slow`` (timeout-specific class name, ``reason`` attribute or mapping signal value
only — exception messages never match); awaitable client results are awaited; pytest node ids are
stripped to file paths for reading and missing module/test files record ``invalid_case``; unrelated
errors re-raise after cleanup; the worktree is always removed. No scheduler, no real model call
(part 4).
"""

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
CLAIM_SECONDS = 900.0
WORKTREE_PREFIX = "nexus-function-fill-"

SCHEMA = """CREATE TABLE IF NOT EXISTS local_function_fills (id INTEGER PRIMARY KEY AUTOINCREMENT, module TEXT NOT NULL,
    function TEXT NOT NULL, "commit" TEXT NOT NULL, outcome TEXT NOT NULL, prompt_tokens INTEGER NOT NULL, answer_tokens INTEGER NOT NULL,
    seconds REAL NOT NULL, repair_round INTEGER NOT NULL, created_at TEXT NOT NULL, UNIQUE (module, function, "commit"))"""

CLAIM_SCHEMA = """CREATE TABLE IF NOT EXISTS local_function_claims (module TEXT NOT NULL, function TEXT NOT NULL,
    "commit" TEXT NOT NULL, expires REAL NOT NULL, PRIMARY KEY (module, function, "commit"))"""

INSERT = ('INSERT INTO local_function_fills (module, function, "commit", outcome, prompt_tokens,'
          ' answer_tokens, seconds, repair_round, created_at) VALUES (?,?,?,?,?,?,?,?,?)')
CLAIM = 'INSERT OR REPLACE INTO local_function_claims (module, function, "commit", expires) VALUES (?,?,?,?)'
UNCLAIM = 'DELETE FROM local_function_claims WHERE module=? AND function=? AND "commit"=? AND expires=?'


def _git(repo: str, args: list[str], check: bool = True) -> None:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=300)
    if check and done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} failed: {done.stderr.strip()[:400]}")


def _remove_worktree(repo: str, path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)
    try:
        _git(repo, ["worktree", "prune"], check=False)
    except Exception:  # noqa: BLE001
        pass


def _is_timeout(value: Any) -> bool:
    """Duck-typed timeout signal, raised or returned: a timeout-specific class name or ``reason``
    attribute (httpx.TimeoutException, LlamaCppClientError, LocalTooSlowError), or a result mapping
    whose reason/error/status value is exactly a signal name. Exception messages never match, so
    unrelated errors ('invalid timeout parameter', a 504 'Gateway Timeout' body) are re-raised."""
    if isinstance(value, Mapping):
        return any(str(value.get(k) or "").lower().replace("_", "").replace("-", "").replace(" ", "")
                   in ("timeout", "timedout", "tooslow") for k in ("reason", "error", "status"))
    flat = f"{type(value).__name__} {getattr(value, 'reason', '') or ''}".lower()
    flat = flat.replace("_", "").replace("-", "").replace(" ", "")
    return "timeout" in flat or "tooslow" in flat or "timedout" in flat


def default_run_tests(worktree: str, tests: Sequence[str], timeout: float = TEST_TIMEOUT_SECONDS) -> tuple[bool, str]:
    env = build_verification_test_env()
    env["PYTHONDONTWRITEBYTECODE"] = "1"  # no stale .pyc: the module is rewritten between runs
    try:
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
            cwd=worktree, env=env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=timeout, check=False)
        return done.returncode == 0, (done.stdout + done.stderr)[-4000:]
    except subprocess.TimeoutExpired:
        return False, f"pytest timed out after {timeout:g}s"


def _run_case(repo: str, case: Mapping[str, Any], complete: Any, run_tests: Callable) -> tuple[str, int, int, float, int]:
    module, name, commit = case["module"], case["function"], case["commit"]
    tests = [str(t) for t in case["tests"]]
    files = [t.split("::")[0] for t in tests]  # a pytest node id names a file plus an optional ::test
    worktree = tempfile.mkdtemp(prefix=WORKTREE_PREFIX)
    try:
        _git(repo, ["worktree", "add", "--detach", worktree, commit])
        path = Path(worktree) / module
        try:
            source = path.read_text(encoding="utf-8")
            test_source = "\n\n".join((Path(worktree) / f).read_text(encoding="utf-8") for f in files)
        except OSError:  # missing module or test file: record invalid_case, never block later cases
            return "invalid_case", 0, 0, 0.0, 0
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
        prompt_tokens = len(prompt.encode()) // 4  # the len/4 estimate nexus_planner uses
        answer_tokens, seconds, repair = 0, 0.0, 0
        outcome, current, failure = "tests_fail", prompt, ""
        for round_no in (0, 1):
            started = time.monotonic()
            try:
                answer = call(prompt=current, temperature=0.0, max_tokens=MAX_ANSWER_TOKENS, seed=SEED)
                if inspect.isawaitable(answer):  # async client, e.g. LlamaCppClient.complete
                    answer = asyncio.run(answer)
                if _is_timeout(answer):
                    raise TimeoutError("completion client signalled a timeout")
                answer = str(answer)
            except Exception as exc:
                seconds += time.monotonic() - started  # a timed-out call still cost its elapsed time
                if not _is_timeout(exc):
                    raise  # unrelated client error: clean up, store nothing, retry later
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
                prompt_tokens += len(current.encode()) // 4  # the repair round prompt costs tokens too
                repair = 1
        return outcome, prompt_tokens, answer_tokens, seconds, repair
    finally:
        _remove_worktree(repo, worktree)


def run_next_case(db_path: str, repo: str, cases: Sequence[Mapping[str, Any]], complete: Any,
                  run_tests: Callable = default_run_tests) -> str | None:
    """Claim the first case with no row and no live claim, run it holding no lock, store the outcome.

    The write lock covers only the short selection+claim and record transactions, never the model
    calls or pytest runs, so other writers are not blocked. A claim expires after CLAIM_SECONDS,
    letting another runner take over a crashed runner's case; None when all cases are done or
    claimed."""
    conn = sqlite3.connect(db_path, timeout=600.0, isolation_level=None)
    try:
        conn.execute(SCHEMA)
        conn.execute(CLAIM_SCHEMA)
        conn.execute("BEGIN IMMEDIATE")  # short lock: selection + claim only
        now = time.time()
        conn.execute("DELETE FROM local_function_claims WHERE expires <= ?", (now,))
        done = set(conn.execute('SELECT module, function, "commit" FROM local_function_fills'))
        busy = set(conn.execute('SELECT module, function, "commit" FROM local_function_claims'))
        case = next((c for c in cases if (c["module"], c["function"], c["commit"]) not in done | busy), None)
        if case is None:
            conn.rollback()
            return None
        key = (case["module"], case["function"], case["commit"])
        expires = now + CLAIM_SECONDS
        conn.execute(CLAIM, (*key, expires))
        conn.commit()  # the case runs below with no transaction open
        try:
            outcome, prompt_tokens, answer_tokens, seconds, repair = _run_case(repo, case, complete, run_tests)
        except BaseException:
            conn.execute(UNCLAIM, (*key, expires))  # failed run: release so the case is retryable now
            raise
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(INSERT, (*key, outcome, prompt_tokens, answer_tokens, seconds, repair,
                                  datetime.now(timezone.utc).isoformat()))
            conn.execute(UNCLAIM, (*key, expires))
            conn.commit()
        except sqlite3.IntegrityError:  # a concurrent runner recorded this case first
            conn.rollback()
            conn.execute(UNCLAIM, (*key, expires))
            row = conn.execute('SELECT outcome FROM local_function_fills WHERE module=?'
                               ' AND function=? AND "commit"=?', key).fetchone()
            return row[0] if row else outcome
        return outcome
    finally:
        conn.close()  # an open transaction rolls back, leaving the case retryable
