"""#1343 (#1332 part 3): resumable runner for the function-fill probe; #1355/#1357/#1385/#1361 review follow-up.

Selection+claim and the outcome insert each run in one short ``BEGIN IMMEDIATE`` transaction, so
the write lock is never held during model calls or pytest runs. An expired claim may be taken over;
a runner stores its outcome only while it still owns its claim. Explicit client timeout signals
(including implicitly chained ones, #1357) become ``too_slow``, missing files ``invalid_case``;
other errors re-raise and leave the case retryable, but only up to MAX_CASE_ATTEMPTS failures —
BaseException subclasses such as KeyboardInterrupt count too (#1361): the attempt that reaches the
bound stores an ``error`` row so a permanently failing case cannot block later cases forever (#1359);
the worktree is always removed. Async clients are awaited even from a
thread whose event loop is already running (#1357); a Future on a foreign loop that stops resolving
it is bounded by AWAIT_TIMEOUT_SECONDS (#1385). No scheduler, no real model call (part 4).
#1431: ``run_next_case`` takes a result ``table`` (``local_function_fills`` or ``local_function_fills_r2``;
claims and attempts stay shared) and stores each round's answer, cut to 4000 characters, in
``local_function_answers`` through a callback whose errors are logged and never change the outcome.
"""

import asyncio
import inspect
import logging
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from modules.local_function_fill import blank_function, fill_prompt, insert_function, repair_prompt
from modules.verification_env import build_verification_test_env

logger = logging.getLogger(__name__)

MAX_ANSWER_TOKENS = 400
SEED = 1332
TEST_TIMEOUT_SECONDS = 120.0
CLAIM_SECONDS = 900.0
AWAIT_TIMEOUT_SECONDS = 600.0  # backstop for a Future whose owning loop stops resolving it (#1385);
# above LlamaCppClient's own 300 s timeout, below CLAIM_SECONDS so the outcome is still stored
MAX_CASE_ATTEMPTS = 3  # run failures (BaseException included, #1361) before a case is finished as "error"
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

RESULT_TABLES = ("local_function_fills", "local_function_fills_r2")  # #1431: a second run writes its own table

ANSWER_SCHEMA = """CREATE TABLE IF NOT EXISTS local_function_answers (run_table TEXT NOT NULL, module TEXT NOT NULL,
    function TEXT NOT NULL, "commit" TEXT NOT NULL, round INTEGER NOT NULL, reason TEXT NOT NULL,
    answer TEXT NOT NULL, created_at TEXT NOT NULL)"""

ANSWER_INSERT = ('INSERT INTO local_function_answers (run_table, module, function, "commit", round, reason,'
                 ' answer, created_at) VALUES (?,?,?,?,?,?,?,?)')


def _result_sql(table: str) -> tuple[str, str, str]:
    """Schema, outcome insert and done-read built from a validated result table name (#1431)."""
    return (SCHEMA.replace("local_function_fills", table), INSERT.replace("local_function_fills", table),
            f'SELECT module, function, "commit" FROM {table}')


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
    an exception whose ``reason``, direct cause, or implicitly chained context is such a class
    (#1357). Free text never matches; an explicitly set or suppressed context (``raise ... from``)
    is not followed beyond ``__cause__``."""
    if isinstance(value, Mapping):
        return any(isinstance(v, str) and v in TIMEOUT_REASONS for v in map(value.get, ("reason", "error", "status")))
    reason = getattr(value, "reason", None)
    chained = [getattr(value, "__cause__", None)]
    if not getattr(value, "__suppress_context__", False):
        chained.append(getattr(value, "__context__", None))  # implicit chaining: raise inside except
    return isinstance(reason, str) and reason in TIMEOUT_REASONS or any(
        cls.__name__ in TIMEOUT_CLASSES
        for item in (value, reason, *chained) for cls in type(item).__mro__)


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


def _await(answer: Any) -> Any:
    """Resolve a completion without nesting loops or moving Futures between loops."""
    try:
        current = asyncio.get_running_loop()
    except RuntimeError:
        current = None

    async def resolve() -> Any:
        return await answer

    if asyncio.isfuture(answer):
        if answer.done():
            return answer.result()
        owner = answer.get_loop()
        if owner is current:
            # Joining a helper would prevent the owner from making progress.
            raise RuntimeError("Pending Future belongs to the calling loop. "
                               "Use asyncio.to_thread for run_next_case.")
        if owner.is_closed():
            raise RuntimeError("Pending Future belongs to a closed event loop")
        if owner.is_running():
            return asyncio.run_coroutine_threadsafe(resolve(), owner).result(timeout=AWAIT_TIMEOUT_SECONDS)
    else:
        owner = None

    def run() -> Any:
        if owner is not None:
            return owner.run_until_complete(answer)
        return asyncio.run(resolve())

    if current is None:
        return run()
    box: dict[str, Any] = {}

    def drive() -> None:
        try:
            box["value"] = run()
        except BaseException as exc:  # re-raised below, unchanged
            box["error"] = exc

    helper = threading.Thread(target=drive)
    helper.start()
    helper.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


def _repair_sentence(name: str, reason: str) -> str:
    """One plain line telling the model what was wrong with a rejected answer (#1430); kept to a
    single line because repair_prompt's _first_failure keeps only one, while the stored outcome
    keeps the bare reason code."""
    if reason == "wrong_arguments":
        return f"Wrong arguments: write the function {name} with its original signature."
    if reason == "syntax_error":
        return "Syntax error: the answer must be valid Python."
    return f"Write only the function {name}. Do not repeat the test or the helpers."


def _run_case(repo: str, case: Mapping[str, Any], complete: Any, run_tests: Callable,
              store_answer: Callable[[int, str, str], None] | None = None) -> tuple[str, int, int, float, int]:
    """Run one case in a throwaway worktree. ``store_answer(round, reason, answer)`` is called after each
    round that produced an answer, with the answer cut to 4000 characters; it is optional, opens no
    database here, and its errors are logged and never change the outcome (#1431)."""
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

        def record(round_no: int, reason: str, answer: str) -> None:
            if store_answer is None:
                return
            try:
                store_answer(round_no, reason, answer[:4000])
            except Exception:
                logger.exception("storing the round %d answer of %s failed", round_no, name)

        answer_tokens, seconds, repair = 0, 0.0, 0
        outcome, current, failure = "tests_fail", prompt, ""
        for round_no in (0, 1):
            started = time.monotonic()
            try:
                answer = call(prompt=current, temperature=0.0, max_tokens=MAX_ANSWER_TOKENS, seed=SEED)
                if inspect.isawaitable(answer):  # async client, e.g. LlamaCppClient.complete
                    answer = _await(answer)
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
                outcome, failure = f"rejected: {reason}", _repair_sentence(name, reason)
                record(round_no, reason, answer)
            else:
                path.write_text(new_source, encoding="utf-8")
                passed, output = run_tests(worktree, tests)
                if passed:
                    outcome = "pass"
                    record(round_no, "pass", answer)
                    break
                outcome, failure = "tests_fail", output
                record(round_no, "tests_fail", answer)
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


def _stored(conn: sqlite3.Connection, key: tuple, table: str) -> str | None:
    row = conn.execute(f'SELECT outcome FROM {table} WHERE module=? AND function=? AND "commit"=?',
                       key).fetchone()
    return row[0] if row else None


def _finish(conn: sqlite3.Connection, claim: tuple, result: tuple | None, insert: str) -> bool:
    """Atomically release our claim and persist the result. False means retry a failed run."""
    conn.execute("BEGIN IMMEDIATE")
    if not conn.execute(UNCLAIM, claim).rowcount:
        conn.rollback()  # another runner took over, discard even a failed run
        return True
    key = claim[:3]
    if result is None:
        row = conn.execute(ATTEMPT_READ, key).fetchone()
        attempts = (row[0] if row else 0) + 1
        if attempts < MAX_CASE_ATTEMPTS:
            conn.execute(ATTEMPT_UPSERT, (*key, attempts))
            conn.commit()
            return False
        result = ("error", 0, 0, 0.0, 0)
    conn.execute(insert, (*key, *result, datetime.now(timezone.utc).isoformat()))
    conn.execute(ATTEMPT_DELETE, key)
    conn.commit()
    return True


def run_next_case(db_path: str, repo: str, cases: Sequence[Mapping[str, Any]], complete: Any,
                  run_tests: Callable = default_run_tests,
                  table: str = "local_function_fills") -> str | None:
    """Claim the first case with no row in ``table`` and no live claim, run it holding no lock, store the
    outcome. ``table`` must be one of RESULT_TABLES (#1431): a second run writes its own result table
    while the claim and attempt tables stay shared. Each round's answer is stored in
    local_function_answers under the run table name; a storage error is logged and changes nothing.

    Returns the stored outcome; None when all cases are done or claimed, or when another runner
    took over our expired claim and has not stored a result yet (ours is discarded). A run that
    raises stores nothing and stays retryable, but only up to MAX_CASE_ATTEMPTS failures (BaseException
    included, #1361): the attempt that reaches the bound stores an ``error`` row and returns it (#1359)."""
    if table not in RESULT_TABLES:
        raise ValueError(f"unknown result table {table!r}; choose one of {', '.join(RESULT_TABLES)}")
    schema, insert, select_done = _result_sql(table)
    conn = sqlite3.connect(db_path, timeout=600.0, isolation_level=None)
    try:
        conn.execute(schema)
        conn.execute(CLAIM_SCHEMA)
        conn.execute(ATTEMPT_SCHEMA)
        conn.execute(ANSWER_SCHEMA)
        conn.execute("BEGIN IMMEDIATE")  # short lock: selection + claim only
        now = time.time()
        done = set(conn.execute(select_done))
        busy = set(conn.execute('SELECT module, function, "commit" FROM local_function_claims WHERE expires > ?', (now,)))
        case = next((c for c in cases if (c["module"], c["function"], c["commit"]) not in done | busy), None)
        if case is None:
            conn.rollback()
            return None
        key = (case["module"], case["function"], case["commit"])
        claim = (*key, now + CLAIM_SECONDS)
        released = False

        def store_answer(round_no: int, reason: str, answer: str) -> None:
            # one autocommit insert per round: no write lock during model calls or test runs (#1431)
            conn.execute(ANSWER_INSERT, (table, *key, round_no, reason, answer,
                                          datetime.now(timezone.utc).isoformat()))

        try:
            conn.execute(CLAIM, claim)
            conn.commit()  # the case runs below with no transaction open
            try:
                result = _run_case(repo, case, complete, run_tests, store_answer=store_answer)
            except BaseException:  # #1361: KeyboardInterrupt/SystemExit count toward the bound too
                finished = _finish(conn, claim, None, insert)
                released = True
                if not finished:
                    raise
            else:
                _finish(conn, claim, result, insert)
        except BaseException as exc:
            if not released:
                _release(conn, claim)
            if not isinstance(exc, sqlite3.IntegrityError) or _stored(conn, key, table) is None:
                raise  # only a competing stored result excuses a failed insert; otherwise retry later
        return _stored(conn, key, table)
    finally:
        conn.close()  # an open transaction rolls back, leaving the case retryable
