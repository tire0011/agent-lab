"""#1344: the function-fill probe scheduler, one case per idle tick. Fake runner and
temporary database only; the suite-wide kill-switch (conftest.py) is opted out per test."""

import sqlite3
import threading

import pytest

from modules import function_fill_probe_scheduler as sched
from modules import local_function_probe as probe

CASES = [
    {"module": "modules/a.py", "function": "fa", "commit": "c1", "tests": ["tests/test_a.py::test_fa"]},
    {"module": "modules/b.py", "function": "fb", "commit": "c1", "tests": ["tests/test_b.py::test_fb"]}]


def _wait():
    if sched._case_thread:
        sched._case_thread.join(30)


def _rows(db):
    try:
        with sqlite3.connect(db) as conn:
            return conn.execute("SELECT function FROM local_function_fills").fetchall()
    except sqlite3.Error:
        return []


def _fake_run_case(db_path, repo, cases, complete, run_tests):
    done = {r[0] for r in _rows(db_path)}
    for case in cases:
        if case["function"] not in done:
            with sqlite3.connect(db_path) as conn:
                conn.execute(probe.SCHEMA)
                conn.execute(probe.INSERT, (case["module"], case["function"], case["commit"], "pass", 100, 20, 1.5, 0, "2026-01-01T00:00:00+00:00"))
            return "pass"
    return None


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv(sched.ENV_ENABLED, "1")
    monkeypatch.setattr(sched, "run_next_case", _fake_run_case)
    yield str(tmp_path / "agent.db")
    _wait()


def _start(db, **kwargs):
    kwargs.setdefault("cases", CASES)
    kwargs.setdefault("lock", threading.Lock())
    return sched.maybe_start_case(db, "repo", **kwargs)


def test_one_case_per_tick_then_nothing_when_all_done(db, monkeypatch):
    lock, release = threading.Lock(), threading.Event()

    def blocking(db_path, repo, cases, complete, run_tests):
        release.wait(30)
        return _fake_run_case(db_path, repo, cases, complete, run_tests)

    monkeypatch.setattr(sched, "run_next_case", blocking)
    assert _start(db, lock=lock)
    assert not _start(db, lock=lock)  # the running case holds the lock
    release.set()  # stays set: blocking now runs through like the fake
    _wait()
    assert len(_rows(db)) == 1  # one case per tick, not all
    assert _start(db, lock=lock)  # the next tick starts the next case
    _wait()
    assert len(_rows(db)) == 2
    with sqlite3.connect(db) as conn:  # the last case stored the summary
        row = conn.execute("SELECT value FROM service_settings WHERE key = ?", (sched.SETTING_KEY,)).fetchone()
    assert row and '- cases: 2 (valid: 2)' in row[0]  # the stored JSON embeds the markdown
    assert not _start(db, lock=lock)  # every case has a row: nothing starts


def test_no_start_while_the_lock_or_the_lease_is_held(db, monkeypatch):
    lock = threading.Lock()
    lock.acquire()
    assert not _start(db, lock=lock)
    lock.release()
    with sqlite3.connect(db) as conn:
        conn.executescript("CREATE TABLE local_replay_lease (singleton INTEGER PRIMARY KEY, lease_expires_at TEXT); INSERT INTO local_replay_lease VALUES (1, '2999-01-01T00:00:00+00:00');")
    assert not _start(db)
    assert _rows(db) == []
    monkeypatch.setenv(sched.ENV_ENABLED, "0")  # the off switch
    assert not _start(db)
    assert _rows(db) == []


def test_runner_error_does_not_reach_the_tick(db, monkeypatch):
    lock = threading.Lock()
    def failing(*args):
        raise RuntimeError("boom")
    monkeypatch.setattr(sched, "run_next_case", failing)
    assert _start(db, lock=lock)  # the tick call itself never raises
    _wait()
    assert _rows(db) == []  # nothing stored; the case stays retryable
    assert lock.acquire(blocking=False)  # the lock was released
    lock.release()
    monkeypatch.setattr(sched, "run_next_case", _fake_run_case)
    assert _start(db, lock=lock)  # a later tick retries the case
    _wait()
    assert len(_rows(db)) == 1


def test_summary_markdown_for_a_fixed_set_of_rows():
    rows = [
        {"outcome": "pass", "seconds": 10.0, "prompt_tokens": 100, "answer_tokens": 20, "repair_round": 0},
        {"outcome": "pass", "seconds": 20.0, "prompt_tokens": 200, "answer_tokens": 40, "repair_round": 1},
        {"outcome": "tests_fail", "seconds": 30.0, "prompt_tokens": 300, "answer_tokens": 60, "repair_round": 1},
        {"outcome": "invalid_case", "seconds": 0.0, "prompt_tokens": 0, "answer_tokens": 0, "repair_round": 0}]
    assert sched.summary_markdown(rows) == (
        "## Function-fill probe summary\n"
        "\n"
        "- cases: 4 (valid: 3)\n"
        "- outcomes: invalid_case=1, pass=2, tests_fail=1\n"
        "- passes without repair round: 1\n"
        "- passes with repair round: 1\n"
        "- median seconds: 20\n"
        "- median prompt tokens: 200\n"
        "- median answer tokens: 40\n"
    )
