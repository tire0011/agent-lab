"""#1344: function-fill probe scheduler tests; fake runner, temporary database only."""

import sqlite3
import threading

import pytest

from modules import function_fill_probe_scheduler as sched
from modules import local_function_probe as probe

CASES = [{"module": "modules/a.py", "function": "fa", "commit": "c1", "tests": ["t::test_fa"]},
         {"module": "modules/b.py", "function": "fb", "commit": "c1", "tests": ["t::test_fb"]}]

def _rows(db):
    with sqlite3.connect(db) as conn:
        return [r[0] for r in conn.execute("SELECT function FROM local_function_fills")]

def _summary(db):
    try:
        with sqlite3.connect(db) as conn:
            row = conn.execute("SELECT value FROM service_settings WHERE key=?", (sched.SETTING_KEY,)).fetchone()
        return row[0] if row else None
    except sqlite3.Error:
        return None

def _insert(db, case):
    with sqlite3.connect(db) as conn:
        conn.execute(probe.INSERT, (case["module"], case["function"], case["commit"], "pass", 100, 20, 1.5, 0, "now"))

def _fake(db_path, repo, cases, complete, run_tests):
    done = set(_rows(db_path))
    case = next((c for c in cases if c["function"] not in done), None)
    _insert(db_path, case)

@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv(sched.ENV_ENABLED, "1")
    monkeypatch.setattr(sched, "run_next_case", _fake)
    path = str(tmp_path / "agent.db")
    with sqlite3.connect(path) as conn:
        conn.execute(probe.SCHEMA.replace(', UNIQUE (module, function, "commit")', ""))
    return path

def _start(db, wait=False, **kw):
    kw.setdefault("cases", CASES)
    kw.setdefault("lock", threading.Lock())
    started = sched.maybe_start_case(db, "repo", **kw)
    if wait:
        sched._case_thread.join(30)
    return started

def test_one_case_per_tick_then_nothing_when_all_done(db, monkeypatch):
    lock, release = threading.Lock(), threading.Event()
    monkeypatch.setattr(sched, "run_next_case", lambda *a: (release.wait(30), _fake(*a))[1])
    assert _start(db, lock=lock)
    assert not _start(db, lock=lock)  # the running case holds the lock: one start per tick
    release.set()
    sched._case_thread.join(30)
    assert _rows(db) == ["fa"]  # one case per tick, not all
    assert _start(db, lock=lock, wait=True)  # the next tick starts the next case
    assert sorted(_rows(db)) == ["fa", "fb"]
    summary = _summary(db)
    assert summary and "- cases: 2 (valid: 2)" in summary  # the last case stored the summary
    assert not _start(db, lock=lock) and _summary(db) == summary  # finished: nothing starts or changes

def test_no_start_while_the_lock_or_the_lease_is_held(db, monkeypatch):
    lock = threading.Lock()
    lock.acquire()
    assert not _start(db, lock=lock)  # the draft lock is held
    lock.release()
    with sqlite3.connect(db) as conn:
        conn.executescript("CREATE TABLE local_replay_lease (singleton INTEGER PRIMARY KEY, lease_expires_at TEXT);"
                           " INSERT INTO local_replay_lease VALUES (1, '2999-01-01T00:00:00+00:00');")
    assert not _start(db)  # the replay lease is held
    assert _rows(db) == []

def test_disabled(db, monkeypatch):
    monkeypatch.setenv(sched.ENV_ENABLED, "0")
    assert not _start(db)

def test_thread_start_failure_releases_lock(db, monkeypatch):
    lock = threading.Lock()
    monkeypatch.setattr(threading.Thread, "start", lambda self: 1 / 0)
    assert not _start(db, lock=lock)
    assert not lock.locked()

def test_runner_crashes_do_not_reach_the_tick_and_cases_stay_retryable(db, monkeypatch):
    lock = threading.Lock()
    monkeypatch.setattr(sched, "run_next_case", lambda *a: 1 / 0)
    assert _start(db, lock=lock)  # the tick call itself never raises
    sched._case_thread.join(30)
    assert _rows(db) == [] and lock.acquire(blocking=False)  # nothing stored, lock released
    lock.release()

    def half(*args):
        _fake(*args)
        raise RuntimeError("crash after the insert")

    monkeypatch.setattr(sched, "run_next_case", half)
    assert _start(db, lock=lock, wait=True)  # the failed case is retried
    assert _rows(db) == ["fa"] and _summary(db) is None  # the row survives the crash; not finished
    monkeypatch.setattr(sched, "run_next_case", _fake)
    assert _start(db, lock=lock, wait=True)  # the next tick runs the remaining case, not fa again
    assert sorted(_rows(db)) == ["fa", "fb"] and _summary(db)

def test_duplicate_rows_do_not_finish_the_run_and_a_lost_summary_is_healed(db):
    _insert(db, CASES[0])
    _insert(db, CASES[0])  # two rows for one case identity, none for fb
    assert not sched._finished(db, CASES)
    assert _summary(db) is None
    assert _start(db, wait=True)  # fb still has no row: the next case starts
    assert sorted(_rows(db)) == ["fa", "fa", "fb"] and _summary(db)  # now genuinely finished
    with sqlite3.connect(db) as conn:  # a crash lost the summary after the last row
        conn.execute("DELETE FROM service_settings WHERE key=?", (sched.SETTING_KEY,))
    assert not _start(db)  # nothing starts; the tick stores the lost summary
    assert "- cases: 2 (valid: 2)" in _summary(db)  # distinct identities, not 3 rows

def test_summary_markdown_for_a_fixed_set_of_rows():
    rows = [
        {"outcome": "pass", "seconds": 10.0, "prompt_tokens": 100, "answer_tokens": 20, "repair_round": 0},
        {"outcome": "pass", "seconds": 20.0, "prompt_tokens": 200, "answer_tokens": 40, "repair_round": 1},
        {"outcome": "tests_fail", "seconds": 30.0, "prompt_tokens": 300, "answer_tokens": 60, "repair_round": 1},
        {"outcome": "invalid_case", "seconds": 0.0, "prompt_tokens": 0, "answer_tokens": 0, "repair_round": 0}]
    assert sched.summary_markdown(rows) == (
        "## Function-fill probe summary\n\n- cases: 4 (valid: 3)\n"
        "- pass rate: 2/3 (66.7%)\n- outcomes: invalid_case=1, pass=2, tests_fail=1\n"
        "- passes without repair round: 1\n- passes with repair round: 1\n"
        "- median seconds: 20\n- median prompt tokens: 200\n- median answer tokens: 40\n\n"
        "No verdict. Replace invalid cases by the same rule.\n\n"
        "#1332 reference only: 0/122 full passes on whole changes, not directly comparable.\n")

@pytest.mark.parametrize("passed, expected", [(0, "short judgements"), (3, "Inspect rejected"), (4, "Open an issue")])
def test_decision_thresholds(passed, expected):
    rows = [{"outcome": "pass" if i < passed else "tests_fail"} for i in range(8)]
    assert expected in sched.summary_markdown(rows)
