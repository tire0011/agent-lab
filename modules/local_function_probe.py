"""#1343 (#1332 part 3): resumable runner for the function-fill probe; #1355 review follow-up.

Selection+claim and the outcome insert each run in one short ``BEGIN IMMEDIATE`` transaction, so
the write lock is never held during model calls or pytest runs. An expired claim may be taken over;
a runner stores its outcome only while it still owns its claim. Explicit client timeout signals
become ``too_slow``, missing files ``invalid_case``; other errors re-raise and leave the case
retryable, but only up to MAX_CASE_ATTEMPTS failures: the attempt that reaches the bound stores an
``error`` row so a permanently failing case cannot block later cases forever (#1359); the worktree
is always removed. No scheduler, no real model call (part 4).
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
MAX_CASE_ATTEMPTS = 3  # a case whose run keeps raising is finished as "error" at this many failures
TIMEOUT_REASONS = {"timeout", "timed_out", "too_slow", "prompt_too_slow", "generation_too_slow", "local_too_slow"}
TIMEOUT_CLASSES = {"TimeoutError", "TimeoutException", "TimeoutExpired", "Timeout", "APITimeoutError", "LocalTooSlowError"}
WORKTREE_PREFIX = "nexus-function-fill-"

SCHEMA = """CREATE TABLE IF NOT EXISTS local_function_fills (id INTEGER PRIMARY KEY AUTOINCREMENT, module TEXT NOT NULL,
    function TEXT NOT NULL, "commit" TEXT NOT NULL, outcome TEXT NOT NULL, prompt_tokens INTEGER NOT NULL, answer_tokens INTEGER NOT NULL,
    seconds REAL NOT NULL, repair_round INTEGER NOT NULL, created_at TEXT NOT NULL, UNIQUE (module, function, "commit"))"""

CLAIM_SCHEMA = """CREATE TABLE IF NOT EXISTS local_function_claims (module TEXT NOT NULL, function TEXT NOT NULL,
    "commit" TEXT NOT NULL, expires REAL NOT NULL, PRIMARY KEY (module, function, "commit"))"""

ATTEMPT_SCHEMA = """CREATE TABLE IF NOT EXISTS local_function_attempts (module TEXT NOT NULL, function TEXT NOT NULL,
    "commit" TEXT NOT NULL, attempts INTEGER NOT NULL, PRIMARY KEY (module, function, "commit"))"""

INSERT = ('INSERT INTO local_function_fills (module, function, "commit", outcome, prompt_tokens,'
          ' answer_tokens, seconds, repair_round, created_at) VALUES (?,?,?,?,?,?,?,?,?)')
CLAIM = 'INSERT OR REPLACE INTO local_function_claims (module, function, "commit", expires) VALUES (?,?,?,?)'
UNCLAIM = 'DELETE FROM local_function_claims WHERE module=? AND function=? AND "commit"=? AND expires=?'
ATTEMPT_READ = 'SELECT attempts FROM local_function_attempts WHERE module=? AND function=? AND "commit"=?'
ATTEMPT_UPSERT = ('INSERT INTO local_function_attempts (module, function, "commit", attempts) VALUES (?,?,?,?)'
                  ' ON CONFLICT(module, function, "commit") DO UPDATE SET attempts=excluded.attempts')
ATTEMPT_DELETE = 'DELETE FROM local_function_attempts WHERE module=? AND function=? AND "commit"=?'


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
    """Explicit timeout signal, raised or returned: a known timeout class, an exact ``reason`` code, or
    an exception whose ``reason``/direct cause is such a class. Free text never matches."""
    if isinstance(value, Mapping):
        return any(isinstance(v, str) and v in TIMEOUT_REASONS for v in map(value.get, ("reason", "error", "status")))
    reason = getattr(value, "reason", None)
    return isinstance(reason, str) and reason in TIMEOUT_REASONS or any(
        cls.__name__ in TIMEOUT_CLASSES
        for item in (value, reason, getattr(value, "__cause__", None)) for cls in type(item).__mro__)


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
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError, ValueError):
            # missing/invalid path or undecodable file; other I/O errors propagate and stay retryable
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


def _release(conn: sqlite3.Connection, claim: tuple) -> None:
    """Best effort: undo an open transaction and drop our own claim; otherwise the claim expires."""
    try:
        conn.rollback()
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute(UNCLAIM, claim)
    except sqlite3.Error:
        pass


def _stored(conn: sqlite3.Connection, key: tuple) -> str | None:
    row = conn.execute('SELECT outcome FROM local_function_fills WHERE module=? AND function=? AND "commit"=?',
                       key).fetchone()
    return row[0] if row else None


def _record_failure(conn: sqlite3.Connection, key: tuple) -> bool:
    """Count one failed attempt of a case; at MAX_CASE_ATTEMPTS store an ``error`` row and return True,
    so a case that fails every time (git worktree add, server down) finishes instead of being retried
    on every tick and blocking later cases (#1359). Below the bound, or on any database error, return
    False and let the original exception re-raise. A stored outcome retires the attempt count."""
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(ATTEMPT_READ, key).fetchone()
        attempts = (row[0] if row else 0) + 1
        if attempts < MAX_CASE_ATTEMPTS:
            conn.execute(ATTEMPT_UPSERT, (*key, attempts))
            conn.commit()
            return False
        conn.execute(INSERT, (*key, "error", 0, 0, 0.0, 0, datetime.now(timezone.utc).isoformat()))
        conn.execute(ATTEMPT_DELETE, key)
        conn.commit()
        return True
    except sqlite3.Error:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        return False


def run_next_case(db_path: str, repo: str, cases: Sequence[Mapping[str, Any]], complete: Any,
                  run_tests: Callable = default_run_tests) -> str | None:
    """Claim the first case with no row and no live claim, run it holding no lock, store the outcome.

    Returns the stored outcome; None when all cases are done or claimed, or when another runner
    took over our expired claim and has not stored a result yet (ours is discarded). A run that
    raises stores nothing and stays retryable, but only up to MAX_CASE_ATTEMPTS failures: the
    attempt that reaches the bound stores an ``error`` row and returns it (#1359)."""
    conn = sqlite3.connect(db_path, timeout=600.0, isolation_level=None)
    try:
        conn.execute(SCHEMA)
        conn.execute(CLAIM_SCHEMA)
        conn.execute(ATTEMPT_SCHEMA)
        conn.execute("BEGIN IMMEDIATE")  # short lock: selection + claim only
        now = time.time()
        done = set(conn.execute('SELECT module, function, "commit" FROM local_function_fills'))
        busy = set(conn.execute('SELECT module, function, "commit" FROM local_function_claims WHERE expires > ?', (now,)))
        case = next((c for c in cases if (c["module"], c["function"], c["commit"]) not in done | busy), None)
        if case is None:
            conn.rollback()
            return None
        key = (case["module"], case["function"], case["commit"])
        claim = (*key, now + CLAIM_SECONDS)
        try:
            conn.execute(CLAIM, claim)
            conn.commit()  # the case runs below with no transaction open
            result = _run_case(repo, case, complete, run_tests)
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute(UNCLAIM, claim).rowcount:  # still our claim: a stale result is discarded
                conn.execute(INSERT, (*key, *result, datetime.now(timezone.utc).isoformat()))
                conn.execute(ATTEMPT_DELETE, key)  # a stored outcome retires the attempt count
            conn.commit()
        except BaseException as exc:
            _release(conn, claim)
            if not isinstance(exc, sqlite3.IntegrityError) or _stored(conn, key) is None:
                if isinstance(exc, Exception) and _record_failure(conn, key):
                    return _stored(conn, key)  # bound reached: finished as "error", not retried
                raise  # only a competing stored result excuses a failed insert; otherwise retry later
        return _stored(conn, key)
    finally:
        conn.close()  # an open transaction rolls back, leaving the case retryable
