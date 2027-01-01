"""Tests for modules/local_function_probe.py (#1343, #1355/#1357 follow-up): fake clients, temp repo and db."""
import asyncio
import logging
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.error import URLError

import pytest

from modules import local_function_probe as probe

CALC = ("def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n\n\n"
        "def unused(a):\n    return a\n")
TEST = ("from calc import add, sub\n\n\ndef test_add():\n    assert add(2, 3) == 5\n\n\n"
        "def test_sub():\n    assert sub(5, 3) == 2\n")
ADD = "def add(a, b):\n    return a + b\n"
SUB = "def sub(a, b):\n    return a - b\n"
WRONG_SUB = "def sub(a, b):\n    return a + b\n"


def _git(repo, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                          cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "calc.py").write_text(CALC, encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(TEST, encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path, _git(tmp_path, "rev-parse", "HEAD"), str(tmp_path / "probe.db")


def _case(commit, function):
    return {"module": "calc.py", "function": function, "commit": commit, "tests": ["test_calc.py"]}

class FakeClient:
    def __init__(self, *answers, delay=0.0):
        self.answers, self.calls, self.delay = list(answers), [], delay

    def complete(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        time.sleep(self.delay)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


class AsyncFakeClient:
    """``complete`` is a coroutine function, like LlamaCppClient.complete."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    async def complete(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


class TimeoutException(Exception):
    """Timeout-specific class name, like httpx.TimeoutException."""


class ReasonedError(Exception):
    """Carries a ``reason`` attribute, like LlamaCppClientError."""

    reason = "generation_too_slow"


def _rows(db):
    with sqlite3.connect(db) as conn:
        return conn.execute('SELECT function, outcome, prompt_tokens, answer_tokens, repair_round, seconds'
                            ' FROM local_function_fills').fetchall()


def _answers(db):
    with sqlite3.connect(db) as conn:
        return conn.execute('SELECT run_table, module, function, "commit", round, reason, answer, created_at'
                            ' FROM local_function_answers ORDER BY rowid').fetchall()


def _worktrees():
    return set(Path(tempfile.gettempdir()).glob(probe.WORKTREE_PREFIX + "*"))


def test_correct_answer_then_repair_round_then_next_case_then_none(repo):
    root, commit, db = repo
    cases = [_case(commit, "add"), _case(commit, "sub")]
    first = FakeClient(ADD)
    assert probe.run_next_case(db, str(root), cases, first) == "pass"
    call = first.calls[0]
    assert call["temperature"] == 0.0 and call["max_tokens"] == 400 and call["seed"] == probe.SEED
    (row,) = _rows(db)
    assert row[0] == "add" and row[1] == "pass" and row[2] > 0 and row[3] > 0 and row[4] == 0
    second = FakeClient(WRONG_SUB, SUB)
    assert probe.run_next_case(db, str(root), cases, second) == "pass"
    assert len(second.calls) == 2 and "Previous answer" in second.calls[1]["prompt"]
    assert "def sub(a, b):" in second.calls[0]["prompt"] and "def add(a, b):" not in second.calls[0]["prompt"]
    rows = _rows(db)
    assert rows[1][0] == "sub" and rows[1][1] == "pass" and rows[1][4] == 1
    # the repair round prompt tokens are counted on top of the first prompt
    assert rows[1][2] == sum(len(c["prompt"].encode()) // 4 for c in second.calls)
    assert probe.run_next_case(db, str(root), cases, FakeClient(ADD)) is None
    assert sorted(r[0] for r in rows) == ["add", "sub"]


@pytest.mark.parametrize("answer, reason, sentence", [
    (ADD + "\n\n" + ADD, "several_functions",
     "Write only the function add. Do not repeat the test or the helpers."),
    ("def add(a):\n    return a\n", "wrong_arguments",
     "Wrong arguments: write the function add with its original signature."),
    ("def add(a, b)\n    return a + b\n", "syntax_error",
     "Syntax error: the answer must be valid Python."),
])
def test_rejected_answer_repairs_with_a_plain_sentence(repo, answer, reason, sentence):
    # #1430: the repair prompt carries one plain line naming the function and the problem,
    # not the bare reason code; the stored outcome keeps the code.
    root, commit, db = repo
    client = FakeClient(answer, answer)
    assert probe.run_next_case(db, str(root), [_case(commit, "add")], client) == f"rejected: {reason}"
    assert len(client.calls) == 2
    prompt = client.calls[1]["prompt"]
    assert sentence in prompt and "add" in prompt and "\n" not in sentence
    (row,) = _rows(db)
    assert row[1] == f"rejected: {reason}" and row[4] == 1


def test_test_passing_with_the_blanked_function_is_invalid_without_model_calls(repo):
    root, commit, db = repo
    client = FakeClient(ADD)
    outcome = probe.run_next_case(db, str(root), [_case(commit, "unused")], client)
    assert outcome == "invalid_case" and client.calls == []
    (row,) = _rows(db)
    assert row[1] == "invalid_case" and row[2] == 0 and row[3] == 0 and row[4] == 0


@pytest.mark.parametrize("signal", [TimeoutError("slow"), TimeoutException("slow"),
                                    ReasonedError(), {"error": "timeout"}],
                         ids=["builtin", "timeout-class", "reason-attribute", "returned-mapping"])
def test_client_timeout_is_too_slow_and_the_worktree_is_gone(repo, signal):
    root, commit, db = repo
    client = FakeClient(signal)
    before = _worktrees()
    assert probe.run_next_case(db, str(root), [_case(commit, "add")], client) == "too_slow"
    (row,) = _rows(db)
    assert len(client.calls) == 1 and row[1] == "too_slow" and row[4] == 0
    assert _worktrees() == before and len(_git(root, "worktree", "list").splitlines()) == 1


def test_too_slow_row_counts_the_timed_out_call_seconds(repo):
    root, commit, db = repo
    client = FakeClient(TimeoutError("slow"), delay=0.5)
    assert probe.run_next_case(db, str(root), [_case(commit, "add")], client) == "too_slow"
    (row,) = _rows(db)
    assert row[5] > 0.2  # seconds: the timed-out call's elapsed time is stored, not 0.0


def test_timeout_matching_ignores_exception_messages(repo):
    root, commit, db = repo
    assert not probe._is_timeout(RuntimeError("invalid timeout parameter"))
    assert not probe._is_timeout(RuntimeError("504 Gateway Timeout"))
    assert not probe._is_timeout({"error": "Gateway Timeout"})
    for reason in ("Gateway Timeout", "invalid timeout parameter"):
        error = ReasonedError()
        error.reason = reason
        assert not probe._is_timeout(error)
    assert not probe._is_timeout(type("GatewayTimeout", (Exception,), {})())
    assert probe._is_timeout(URLError(TimeoutError("slow")))
    error.reason, error.__cause__ = None, TimeoutException()  # non-streaming LlamaCppClient
    assert probe._is_timeout(error)
    case = _case(commit, "add")
    with pytest.raises(RuntimeError, match="invalid timeout parameter"):
        probe.run_next_case(db, str(root), [case], FakeClient(RuntimeError("invalid timeout parameter")))
    assert _rows(db) == []  # re-raised, not stored as too_slow; the case stays retryable
    assert probe.run_next_case(db, str(root), [case], FakeClient(ADD)) == "pass"


def test_timeout_matching_follows_implicit_context_chaining():
    try:
        try:
            raise TimeoutException("slow")
        except TimeoutException:
            raise RuntimeError("wrapped without from")  # implicit chaining: __context__, no __cause__
    except RuntimeError as exc:
        wrapped = exc
    assert wrapped.__cause__ is None and not wrapped.__suppress_context__
    assert probe._is_timeout(wrapped)
    try:
        try:
            raise TimeoutException("slow")
        except TimeoutException:
            raise RuntimeError("suppressed") from None  # explicit suppression is not followed
    except RuntimeError as exc:
        assert not probe._is_timeout(exc)


@pytest.mark.parametrize("answers", [[RuntimeError("boom")], [WRONG_SUB, RuntimeError("boom")],
                                     [KeyboardInterrupt()]],
                         ids=["first-call", "repair-round", "crash"])
def test_failure_cleans_up_stores_nothing_and_leaves_the_case_retryable(repo, answers):
    root, commit, db = repo
    case = _case(commit, "sub")
    before = _worktrees()
    with pytest.raises(type(answers[-1])):
        probe.run_next_case(db, str(root), [case], FakeClient(*answers))
    assert _rows(db) == [] and _worktrees() == before
    assert probe.run_next_case(db, str(root), [case], FakeClient(SUB)) == "pass"


def test_concurrent_runners_record_each_case_exactly_once(repo):
    root, commit, db = repo
    cases = [_case(commit, "add")]
    barrier = threading.Barrier(2)
    outcomes, clients = [], [FakeClient(ADD, delay=1.0) for _ in range(2)]

    def worker(client):
        barrier.wait()
        outcomes.append(probe.run_next_case(db, str(root), cases, client))

    threads = [threading.Thread(target=worker, args=(c,)) for c in clients]
    for t in threads: t.start()
    for t in threads: t.join()
    assert sorted(map(str, outcomes)) == ["None", "pass"]
    assert sum(len(c.calls) for c in clients) == 1
    assert len(_rows(db)) == 1


def test_write_lock_is_not_held_during_the_case(repo):
    root, commit, db = repo
    outcomes = []
    thread = threading.Thread(target=lambda: outcomes.append(
        probe.run_next_case(db, str(root), [_case(commit, "add")], FakeClient(ADD, delay=1.5))))
    thread.start()
    time.sleep(0.5)  # the runner is inside the case (pytest/model call), holding no lock
    with sqlite3.connect(db, timeout=0.5) as conn:  # raises "database is locked" if a lock were held
        conn.execute("CREATE TABLE IF NOT EXISTS other_writer (x)")
    thread.join()
    assert outcomes == ["pass"]


def test_live_claim_is_skipped_and_an_expired_claim_is_taken_over(repo):
    root, commit, db = repo
    case = _case(commit, "add")
    key = ("calc.py", "add", commit)
    expiry = time.time() + 600
    with sqlite3.connect(db) as conn:
        conn.execute(probe.CLAIM_SCHEMA)
        conn.execute(probe.CLAIM, (*key, expiry))
    assert probe.run_next_case(db, str(root), [case], FakeClient(ADD)) is None  # live claim: skipped
    with sqlite3.connect(db) as conn:
        conn.execute(probe.UNCLAIM, (*key, expiry))
        conn.execute(probe.CLAIM, (*key, time.time() - 1))  # expired: another runner may take over
    assert probe.run_next_case(db, str(root), [case], FakeClient(ADD)) == "pass"
    assert [r[1] for r in _rows(db)] == ["pass"]


def test_async_client_is_awaited_not_stringified(repo):
    root, commit, db = repo
    client = AsyncFakeClient(ADD)
    assert probe.run_next_case(db, str(root), [_case(commit, "add")], client) == "pass"
    assert len(client.calls) == 1
    (row,) = _rows(db)
    assert row[1] == "pass" and row[3] > 0  # a stringified coroutine would record "rejected: ..."


def test_async_client_is_awaited_from_a_thread_with_a_running_loop(repo):
    root, commit, db = repo
    outcomes = []

    def worker():
        loop = asyncio.new_event_loop()

        async def invoke():
            # part 4 context: run_next_case called from a thread whose event loop is running
            outcomes.append(probe.run_next_case(db, str(root), [_case(commit, "add")], AsyncFakeClient(ADD)))
            outcomes.append(probe.run_next_case(db, str(root), [_case(commit, "sub")],
                                                AsyncFakeClient(TimeoutError("slow"))))

        loop.run_until_complete(invoke())
        loop.close()

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert outcomes == ["pass", "too_slow"]  # asyncio.run would raise RuntimeError here


@pytest.mark.parametrize("running", [False, True])
def test_custom_awaitable_and_future_owner(running):
    class Answer:
        def __await__(self):
            return asyncio.sleep(0, result=ADD).__await__()

    owner = asyncio.new_event_loop()
    future = owner.create_future()
    owner.call_soon(future.set_result, SUB)

    def check():
        assert probe._await(Answer()) == ADD
        assert probe._await(future) == SUB
        assert not owner.is_closed()
        assert probe._await(future) == SUB

    async def invoke():
        check()

    try:
        if running:
            asyncio.run(invoke())
        else:
            check()
    finally:
        owner.close()


def test_pending_caller_future_is_left_for_its_loop(repo):
    root, commit, db = repo
    args = db, str(root), [_case(commit, "add")]

    async def invoke():
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        loop.call_soon(future.set_result, ADD)
        with pytest.raises(RuntimeError, match="calling loop"):
            probe.run_next_case(*args, FakeClient(future))
        assert not future.done() and not _rows(db)
        await future
        assert probe.run_next_case(*args, FakeClient(future)) == "pass"

    asyncio.run(invoke())


def test_future_on_another_running_loop():
    loop = asyncio.new_event_loop()
    future = loop.create_future()
    started = threading.Event()
    finished = threading.Event()

    async def serve():
        started.set()
        await asyncio.sleep(0.05)
        future.set_result(ADD)
        while not finished.is_set():
            await asyncio.sleep(0.01)

    thread = threading.Thread(target=loop.run_until_complete, args=(serve(),))
    thread.start()
    try:
        assert started.wait(5)
        assert probe._await(future) == ADD
    finally:
        finished.set()
        thread.join()
        loop.close()


def _stuck_loop():
    """A running event loop that never resolves the returned Future (#1385)."""
    loop = asyncio.new_event_loop()
    future = loop.create_future()
    started = threading.Event()

    def serve():
        asyncio.set_event_loop(loop)
        started.set()
        loop.run_forever()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    assert started.wait(5)
    return loop, future, thread


def test_future_whose_loop_never_resolves_times_out(monkeypatch):
    monkeypatch.setattr(probe, "AWAIT_TIMEOUT_SECONDS", 0.5)
    loop, future, thread = _stuck_loop()
    try:
        assert loop.is_running() and not future.done()
        with pytest.raises(Exception) as exc_info:
            probe._await(future)
        # concurrent.futures.TimeoutError on Python 3.10; builtin TimeoutError on 3.11+
        assert type(exc_info.value).__name__ == "TimeoutError"
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


def test_stuck_future_loop_is_stored_as_too_slow(repo, monkeypatch):
    monkeypatch.setattr(probe, "AWAIT_TIMEOUT_SECONDS", 0.5)
    root, commit, db = repo
    loop, future, thread = _stuck_loop()
    try:
        class StuckClient:
            def complete(self, prompt, **kwargs):
                return future

        assert probe.run_next_case(db, str(root), [_case(commit, "add")], StuckClient()) == "too_slow"
        (row,) = _rows(db)
        assert row[1] == "too_slow" and row[5] > 0  # the wait time is counted
        assert probe.run_next_case(db, str(root), [_case(commit, "add")], FakeClient(ADD)) is None
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


@pytest.mark.parametrize("error", [asyncio.CancelledError(), KeyboardInterrupt(), RuntimeError("crash")])
def test_async_repair_failure_releases_claim_and_retry_runs_once(repo, error):
    root, commit, db = repo
    args = db, str(root), [_case(commit, "sub")]
    before = _worktrees()

    async def invoke():
        client = AsyncFakeClient(WRONG_SUB, error)
        with pytest.raises(type(error)):
            probe.run_next_case(*args, client)
        assert len(client.calls) == 2
        assert not _rows(db) and _worktrees() == before
        retry = AsyncFakeClient(SUB)
        assert probe.run_next_case(*args, retry) == "pass"
        assert probe.run_next_case(*args, retry) is None
        assert len(retry.calls) == len(_rows(db)) == 1

    asyncio.run(invoke())


def test_async_implicit_timeout_is_stored(repo):
    root, commit, db = repo

    async def complete(**kwargs):
        try:
            raise TimeoutException()
        except TimeoutException:
            raise RuntimeError("wrapped")

    assert probe.run_next_case(db, str(root), [_case(commit, "add")], complete) == "too_slow"
    assert _rows(db)[0][1] == "too_slow"


def test_pytest_node_id_is_stripped_to_its_file_for_reading(repo):
    root, commit, db = repo
    case = _case(commit, "add")
    case["tests"] = ["test_calc.py::test_add"]
    assert probe.run_next_case(db, str(root), [case], FakeClient(ADD)) == "pass"


def test_missing_module_or_test_file_records_invalid_case(repo):
    root, commit, db = repo
    bad_module = {"module": "missing.py", "function": "add", "commit": commit, "tests": ["test_calc.py"]}
    bad_tests = {"module": "calc.py", "function": "sub", "commit": commit, "tests": ["missing_test.py"]}
    for case in (bad_module, bad_tests):
        assert probe.run_next_case(db, str(root), [case], FakeClient(ADD)) == "invalid_case"
    assert probe.run_next_case(db, str(root), [_case(commit, "add")], FakeClient(ADD)) == "pass"
    assert [r[1] for r in _rows(db)] == ["invalid_case", "invalid_case", "pass"]


@pytest.mark.parametrize("stored", [None, "tests_fail"], ids=["still-running", "already-stored"])
def test_stale_runner_discards_its_result(repo, stored):
    root, commit, db = repo
    key = ("calc.py", "add", commit)
    new_claim = (*key, time.time() + 5000)

    def take_over(**_):
        with sqlite3.connect(db) as conn:
            conn.execute(probe.CLAIM, new_claim)
            if stored:
                conn.execute(probe.INSERT, (*key, stored, 0, 0, 0.0, 0, "now"))
        return ADD

    assert probe.run_next_case(db, str(root), [_case(commit, "add")], take_over) == stored
    assert [r[1] for r in _rows(db)] == ([stored] if stored else [])
    with sqlite3.connect(db) as conn:  # the new owner's claim is untouched
        assert conn.execute("SELECT * FROM local_function_claims").fetchall() == [new_claim]


@pytest.mark.parametrize("abort, error", [("ABORT", sqlite3.IntegrityError), ("begin", sqlite3.OperationalError),
                                          ("commit", sqlite3.OperationalError)])
def test_failed_outcome_transaction_releases_the_claim(repo, monkeypatch, abort, error):
    root, commit, db = repo
    case, real = _case(commit, "add"), sqlite3.connect
    state = {"ran": False, "failed": False}

    class Conn(sqlite3.Connection):
        def _fail(self, step):
            if step == abort and state["ran"] and not state["failed"]:
                state["failed"] = True
                raise sqlite3.OperationalError("database is locked")

        def execute(self, sql, *args):
            if sql.startswith("BEGIN"):
                self._fail("begin")
            return super().execute(sql, *args)

        def commit(self):
            self._fail("commit")
            super().commit()

    def answer(**_):
        state["ran"] = True
        if abort == "ABORT":
            with real(db) as conn:
                conn.execute("CREATE TRIGGER t BEFORE INSERT ON local_function_fills"
                             " BEGIN SELECT RAISE(ABORT, 'no'); END")
        return ADD

    monkeypatch.setattr(probe.sqlite3, "connect", lambda *a, **k: real(*a, factory=Conn, **k))
    with pytest.raises(error):
        probe.run_next_case(db, str(root), [case], answer)
    monkeypatch.undo()
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT * FROM local_function_claims").fetchall() == []
        conn.execute("DROP TRIGGER IF EXISTS t")
    assert _rows(db) == []
    assert probe.run_next_case(db, str(root), [case], FakeClient(ADD)) == "pass"  # retry works at once


def test_unrelated_io_error_propagates_and_stays_retryable(repo, monkeypatch):
    root, commit, db = repo
    case, real = _case(commit, "add"), Path.read_text

    def denied(self, *args, **kwargs):
        if self.name == "calc.py":
            raise PermissionError("denied")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", denied)
    with pytest.raises(PermissionError):
        probe.run_next_case(db, str(root), [case], FakeClient(ADD))
    monkeypatch.undo()
    assert _rows(db) == [] and probe.run_next_case(db, str(root), [case], FakeClient(ADD)) == "pass"


def test_repeated_non_timeout_failures_are_bounded_and_move_on(repo):
    # #1359: a case that fails every time (git worktree add, server down) stored nothing and was
    # retried on every tick, blocking later cases; now the attempt bound finishes it as "error".
    root, commit, db = repo
    cases = [_case(commit, "add"), _case(commit, "sub")]
    for _ in range(probe.MAX_CASE_ATTEMPTS - 1):
        with pytest.raises(RuntimeError):
            probe.run_next_case(db, str(root), cases, FakeClient(RuntimeError("boom")))
        assert _rows(db) == []  # below the bound nothing is stored: the case stays retryable
    # the attempt that reaches the bound stores an "error" row and returns it instead of raising
    assert probe.run_next_case(db, str(root), cases, FakeClient(RuntimeError("boom"))) == "error"
    (row,) = _rows(db)
    assert row[0] == "add" and row[1] == "error" and row[2] == 0 and row[3] == 0 and row[4] == 0
    with sqlite3.connect(db) as conn:  # the attempt count is retired with the case
        assert conn.execute("SELECT * FROM local_function_attempts").fetchall() == []
    assert probe.run_next_case(db, str(root), cases, FakeClient(SUB)) == "pass"  # next case, not add again
    assert probe.run_next_case(db, str(root), cases, FakeClient(ADD)) is None  # every case has a row


@pytest.mark.parametrize("crash", [KeyboardInterrupt(), SystemExit()],
                         ids=["keyboard-interrupt", "system-exit"])
def test_persistent_base_exception_failures_are_bounded_and_move_on(tmp_path, monkeypatch, crash):
    # #1361: a runner persistently raising BaseException never reached MAX_CASE_ATTEMPTS and was
    # retried every idle tick, blocking later cases; now those failures count toward the bound.
    db = tmp_path / "probe.db"
    cases = [_case("abc", "add"), _case("abc", "sub")]

    def run(repo, case, complete, run_tests, **_):
        if case["function"] == "add":
            raise crash
        return "pass", 10, 5, 1.0, 0

    monkeypatch.setattr(probe, "_run_case", run)
    for attempt in range(1, probe.MAX_CASE_ATTEMPTS):
        with pytest.raises(type(crash)):  # below the bound the crash still propagates
            probe.run_next_case(db, ".", cases, None)
        with sqlite3.connect(db) as conn:
            assert not conn.execute("SELECT * FROM local_function_fills").fetchall()
            assert conn.execute("SELECT attempts FROM local_function_attempts").fetchone() == (attempt,)
    # the attempt that reaches the bound stores an "error" row and returns it instead of raising
    assert probe.run_next_case(db, ".", cases, None) == "error"
    with sqlite3.connect(db) as conn:  # the attempt count is retired with the case
        assert conn.execute("SELECT * FROM local_function_attempts").fetchall() == []
    assert probe.run_next_case(db, ".", cases, None) == "pass"  # the next case runs, not add again
    assert probe.run_next_case(db, ".", cases, None) is None


def test_failures_below_the_bound_do_not_poison_a_later_success(repo):
    root, commit, db = repo
    case = _case(commit, "add")
    for _ in range(probe.MAX_CASE_ATTEMPTS - 1):
        with pytest.raises(RuntimeError):
            probe.run_next_case(db, str(root), [case], FakeClient(RuntimeError("boom")))
    assert probe.run_next_case(db, str(root), [case], FakeClient(ADD)) == "pass"  # transient errors heal
    (row,) = _rows(db)
    assert row[1] == "pass"
    with sqlite3.connect(db) as conn:  # the success retired the attempt count
        assert conn.execute("SELECT * FROM local_function_attempts").fetchall() == []


@pytest.mark.parametrize("prior", [0, probe.MAX_CASE_ATTEMPTS - 1])
def test_failure_after_takeover_is_discarded(tmp_path, monkeypatch, prior):
    db = tmp_path / "probe.db"
    key = ("calc.py", "add", "abc")
    successor = (*key, time.time() + 5000)

    def takeover(*args, **_):
        with sqlite3.connect(db) as conn:
            if prior:
                conn.execute(probe.ATTEMPT_UPSERT, (*key, prior))
            conn.execute(probe.CLAIM, successor)
        raise RuntimeError("stale worker")

    monkeypatch.setattr(probe, "_run_case", takeover)
    assert probe.run_next_case(db, ".", [_case("abc", "add")], None) is None
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT * FROM local_function_claims").fetchall() == [successor]
        assert conn.execute(probe.ATTEMPT_READ, key).fetchall() == ([(prior,)] if prior else [])
        assert not conn.execute("SELECT * FROM local_function_fills").fetchall()


@pytest.mark.parametrize("table", ["local_function_claims", "local_function_fills"])
def test_repeated_write_failures_do_not_consume_attempts(tmp_path, monkeypatch, table):
    db = tmp_path / "probe.db"
    cases = [_case("abc", "add")]
    calls = []

    def success(*args, **_):
        calls.append(1)
        return "pass", 10, 5, 1.0, 0

    monkeypatch.setattr(probe, "_run_case", success)
    with sqlite3.connect(db) as conn:
        conn.execute(probe.SCHEMA)
        conn.execute(probe.CLAIM_SCHEMA)
        condition = "WHEN NEW.outcome = 'pass'" if table == "local_function_fills" else ""
        conn.execute(f"CREATE TRIGGER blocked AFTER INSERT ON {table} {condition}"
                     " BEGIN SELECT RAISE(ABORT, 'write failed'); END")
        for _ in range(probe.MAX_CASE_ATTEMPTS + 1):
            with pytest.raises(sqlite3.IntegrityError, match="write failed"):
                probe.run_next_case(db, ".", cases, None)
            assert not conn.execute("SELECT * FROM local_function_claims").fetchall()
            assert not conn.execute("SELECT * FROM local_function_attempts").fetchall()
            assert not conn.execute("SELECT * FROM local_function_fills").fetchall()
        assert len(calls) == (probe.MAX_CASE_ATTEMPTS + 1 if condition else 0)
        conn.execute("DROP TRIGGER blocked")
    assert probe.run_next_case(db, ".", cases, None) == "pass"
    assert probe.run_next_case(db, ".", cases, None) is None


def test_interrupted_run_and_failed_terminal_cleanup_are_retryable(tmp_path, monkeypatch):
    db = tmp_path / "probe.db"
    cases = [_case("abc", "add")]
    failures = iter([KeyboardInterrupt, RuntimeError, RuntimeError])

    def fail(*args, **_):
        raise next(failures)

    monkeypatch.setattr(probe, "_run_case", fail)
    with pytest.raises(KeyboardInterrupt):
        probe.run_next_case(db, ".", cases, None)
    with sqlite3.connect(db) as conn:
        assert not conn.execute("SELECT * FROM local_function_claims").fetchall()
        # #1361: the interrupt still propagates and the case stays retryable, but it consumes an attempt
        assert conn.execute("SELECT attempts FROM local_function_attempts").fetchone() == (1,)
        conn.execute(probe.ATTEMPT_UPSERT, ("calc.py", "add", "abc", probe.MAX_CASE_ATTEMPTS - 1))
        conn.execute("CREATE TRIGGER blocked BEFORE DELETE ON local_function_attempts"
                     " BEGIN SELECT RAISE(ABORT, 'cleanup failed'); END")
    with pytest.raises(sqlite3.IntegrityError, match="cleanup failed"):
        probe.run_next_case(db, ".", cases, None)
    with sqlite3.connect(db) as conn:
        assert not conn.execute("SELECT * FROM local_function_claims").fetchall()
        assert not conn.execute("SELECT * FROM local_function_fills").fetchall()
        assert conn.execute("SELECT attempts FROM local_function_attempts").fetchone() == (probe.MAX_CASE_ATTEMPTS - 1,)
        conn.execute("DROP TRIGGER blocked")
    assert probe.run_next_case(db, ".", cases, None) == "error"
    assert probe.run_next_case(db, ".", cases, None) is None


def test_second_result_table_runs_a_finished_case_and_leaves_the_first_untouched(repo):
    # #1431: local_function_fills is unique on (module, function, commit) and stays the baseline,
    # so the second run writes local_function_fills_r2 and re-runs even finished cases.
    root, commit, db = repo
    case = _case(commit, "add")
    assert probe.run_next_case(db, str(root), [case], FakeClient(ADD)) == "pass"
    before = _rows(db)
    rejected = ADD + "\n\n" + ADD  # the same function twice: several_functions in both rounds
    outcome = probe.run_next_case(db, str(root), [case], FakeClient(rejected, rejected),
                                  table="local_function_fills_r2")
    assert outcome == "rejected: several_functions"
    assert _rows(db) == before  # the baseline table keeps its rows unchanged
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT function, outcome FROM local_function_fills_r2").fetchall() == [
            ("add", "rejected: several_functions")]
    assert [(r[0], r[4], r[5]) for r in _answers(db)] == [
        ("local_function_fills", 0, "pass"),
        ("local_function_fills_r2", 0, "several_functions"),
        ("local_function_fills_r2", 1, "several_functions")]
    assert probe.run_next_case(db, str(root), [case], FakeClient(ADD)) is None  # still done in table 1


@pytest.mark.parametrize("table", ["local_function_fills_r3", "local_function_claims", "local_function_answers"])
def test_unknown_result_table_raises_value_error(repo, table):
    root, commit, db = repo
    with pytest.raises(ValueError, match="unknown result table"):
        probe.run_next_case(db, str(root), [_case(commit, "add")], FakeClient(ADD), table=table)
    assert not Path(db).exists()  # rejected before any database is created


def test_both_rounds_are_stored_with_their_reason_and_a_long_answer_is_cut(repo):
    root, commit, db = repo
    long_answer = "def sub(a, b)\n    return a - b\n" + "x" * 5000  # syntax error, over 4000 characters
    client = FakeClient(WRONG_SUB, long_answer)
    assert probe.run_next_case(db, str(root), [_case(commit, "sub")], client) == "rejected: syntax_error"
    first, second = _answers(db)
    assert first[:7] == ("local_function_fills", "calc.py", "sub", commit, 0, "tests_fail", WRONG_SUB)
    assert second[:6] == ("local_function_fills", "calc.py", "sub", commit, 1, "syntax_error")
    assert second[6] == long_answer[:4000] and len(second[6]) == 4000
    assert first[7] and second[7]  # created_at is set on both rows


def test_raising_answer_callback_is_logged_and_leaves_the_outcome_unchanged(repo, caplog):
    root, commit, db = repo

    def bad_store(round_no, reason, answer):
        raise RuntimeError("store failed")

    with caplog.at_level(logging.ERROR, logger=probe.__name__):
        result = probe._run_case(str(root), _case(commit, "add"), FakeClient(ADD),
                                 probe.default_run_tests, store_answer=bad_store)
    assert result[0] == "pass"
    assert "store failed" in caplog.text
    # the same protection covers the runner's own storing callback when the insert fails (#1431)
    with sqlite3.connect(db) as conn:
        conn.execute(probe.ANSWER_SCHEMA)
        conn.execute("CREATE TRIGGER blocked BEFORE INSERT ON local_function_answers"
                     " BEGIN SELECT RAISE(ABORT, 'no answers'); END")
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger=probe.__name__):
        assert probe.run_next_case(db, str(root), [_case(commit, "sub")], FakeClient(SUB)) == "pass"
    assert "no answers" in caplog.text
    (row,) = _rows(db)
    assert row[0] == "sub" and row[1] == "pass"


def test_call_without_the_table_keyword_behaves_as_before(repo):
    root, commit, db = repo
    case = _case(commit, "add")
    assert probe.run_next_case(db, str(root), [case], FakeClient(ADD)) == "pass"
    (row,) = _rows(db)
    assert row[0] == "add" and row[1] == "pass" and row[4] == 0
    assert probe.run_next_case(db, str(root), [case], FakeClient(ADD)) is None
    assert [(r[0], r[4], r[5]) for r in _answers(db)] == [("local_function_fills", 0, "pass")]
