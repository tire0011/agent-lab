"""#1344: function-fill probe scheduler tests; fake runner, temporary database only."""

import sqlite3
import subprocess
import threading
from pathlib import Path

import pytest

from modules import function_fill_probe_scheduler as sched
from modules import local_function_probe as probe

CASES = [{"module": "modules/a.py", "function": "fa", "commit": "c1", "tests": ["t::test_fa"]},
         {"module": "modules/b.py", "function": "fb", "commit": "c1", "tests": ["t::test_fb"]}]

def _wait():
    if sched._case_thread:
        sched._case_thread.join(30)

def _rows(db, table="local_function_fills"):
    try:
        with sqlite3.connect(db) as conn:
            return [r[0] for r in conn.execute(f"SELECT function FROM {table}")]
    except sqlite3.Error:
        return []

def _summary(db, key=sched.SETTING_KEY):
    try:
        with sqlite3.connect(db) as conn:
            row = conn.execute("SELECT value FROM service_settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else None
    except sqlite3.Error:
        return None

def _insert(db, case, table="local_function_fills"):
    schema, insert, _ = probe._result_sql(table)
    with sqlite3.connect(db) as conn:
        conn.execute(schema)
        conn.execute(insert, (case["module"], case["function"], case["commit"], "pass", 100, 20, 1.5, 0, "now"))

def _fake(db_path, repo, cases, complete, run_tests, table="local_function_fills"):
    done = set(_rows(db_path, table))
    case = next((c for c in cases if c["function"] not in done), None)
    if case:
        _insert(db_path, case, table)
        return "pass"
    return None

@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv(sched.ENV_ENABLED, "1")
    monkeypatch.setattr(sched, "run_next_case", _fake)
    return str(tmp_path / "agent.db")

def _start(db, wait=False, **kw):
    kw.setdefault("cases", CASES)
    kw.setdefault("lock", threading.Lock())
    started = sched.maybe_start_case(db, "repo", **kw)
    if wait:
        _wait()
    return started

def test_one_case_per_tick_then_nothing_when_all_done(db, monkeypatch):
    lock, release = threading.Lock(), threading.Event()
    monkeypatch.setattr(sched, "run_next_case", lambda *a: (release.wait(30), _fake(*a))[1])
    assert _start(db, lock=lock)
    assert not _start(db, lock=lock)  # the running case holds the lock: one start per tick
    release.set()
    _wait()
    assert _rows(db) == ["fa"]  # one case per tick, not all
    assert _start(db, lock=lock, wait=True)  # the next tick starts the next case
    assert sorted(_rows(db)) == ["fa", "fb"]
    summary = _summary(db)
    assert summary and "- cases: 2 (valid: 2)" in summary  # the last case stored the summary
    assert _start(db, lock=lock, wait=True)  # #1432: the first run done starts the second run
    assert _start(db, lock=lock, wait=True)
    assert not _start(db, lock=lock) and _summary(db) == summary  # both runs done: nothing starts

def test_no_start_while_the_lock_or_the_lease_is_held_or_switched_off(db, monkeypatch):
    lock = threading.Lock()
    lock.acquire()
    assert not _start(db, lock=lock)  # the draft lock is held
    lock.release()
    with sqlite3.connect(db) as conn:
        conn.executescript("CREATE TABLE local_replay_lease (singleton INTEGER PRIMARY KEY, lease_expires_at TEXT);"
                           " INSERT INTO local_replay_lease VALUES (1, '2999-01-01T00:00:00+00:00');")
    assert not _start(db)  # the replay lease is held
    monkeypatch.setenv(sched.ENV_ENABLED, "0")  # the off switch
    assert not _start(db)
    assert _rows(db) == []

def test_runner_crashes_do_not_reach_the_tick_and_cases_stay_retryable(db, monkeypatch):
    lock = threading.Lock()
    monkeypatch.setattr(sched, "run_next_case", lambda *a: 1 / 0)
    assert _start(db, lock=lock)  # the tick call itself never raises
    _wait()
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
    with sqlite3.connect(db) as conn:  # a legacy table without the UNIQUE constraint
        conn.execute(probe.SCHEMA.replace(', UNIQUE (module, function, "commit")', ""))
    _insert(db, CASES[0])
    _insert(db, CASES[0])  # two rows for one case identity, none for fb
    rows = sched._case_rows(db, CASES)
    assert len(rows) == 1 and not sched._all_done(rows, CASES)  # distinct identities only
    assert _summary(db) is None
    assert _start(db, wait=True)  # fb still has no row: the next case starts
    assert sorted(_rows(db)) == ["fa", "fa", "fb"] and _summary(db)  # now genuinely finished
    with sqlite3.connect(db) as conn:  # a crash lost the summary after the last row
        conn.execute("DELETE FROM service_settings WHERE key=?", (sched.SETTING_KEY,))
    for case in CASES:  # #1432: finish the second run too so nothing starts anymore
        _insert(db, case, sched.TABLE_R2)
    assert not _start(db)  # nothing starts; the tick stores the lost summary
    assert "- cases: 2 (valid: 2)" in _summary(db)  # distinct identities, not 3 rows

def test_summary_markdown_for_a_fixed_set_of_rows():
    rows = [
        {"outcome": "pass", "seconds": 10.0, "prompt_tokens": 100, "answer_tokens": 20, "repair_round": 0},
        {"outcome": "pass", "seconds": 20.0, "prompt_tokens": 200, "answer_tokens": 40, "repair_round": 1},
        {"outcome": "tests_fail", "seconds": 30.0, "prompt_tokens": 300, "answer_tokens": 60, "repair_round": 1},
        {"outcome": "invalid_case", "seconds": 0.0, "prompt_tokens": 0, "answer_tokens": 0, "repair_round": 0},
        {"outcome": "error", "seconds": 0.0, "prompt_tokens": 0, "answer_tokens": 0, "repair_round": 0}]
    assert sched.summary_markdown(rows) == (
        "## Function-fill probe summary\n\n- cases: 5 (valid: 3)\n"
        "- outcomes: error=1, invalid_case=1, pass=2, tests_fail=1\n"
        "- passes without repair round: 1\n- passes with repair round: 1\n"
        "- median seconds: 20\n- median prompt tokens: 200\n- median answer tokens: 40\n")


def test_errored_case_does_not_block_the_run_or_the_summary(db):
    # #1359: a case that exhausted its attempts has an "error" row; later cases still run and finish
    with sqlite3.connect(db) as conn:
        conn.execute(probe.SCHEMA)
        conn.execute(probe.INSERT, (CASES[0]["module"], "fa", "c1", "error", 0, 0, 0.0, 0, "now"))
    assert _start(db, wait=True)  # fb runs; fa is not retried
    assert sorted(_rows(db)) == ["fa", "fb"]
    summary = _summary(db)
    assert summary and "error=1" in summary and "- cases: 2 (valid: 1)" in summary
    for case in CASES:  # #1432: finish the second run too
        _insert(db, case, sched.TABLE_R2)
    assert not _start(db)  # both runs finished: nothing starts again


def test_second_run_starts_only_after_the_first_is_complete(db):
    """#1432: after the first run finishes, the same cases run again into local_function_fills_r2."""
    lock = threading.Lock()
    assert _start(db, lock=lock, wait=True)  # first run incomplete: a first-run case starts
    assert _rows(db) == ["fa"] and _rows(db, sched.TABLE_R2) == []  # none of the second run
    assert _start(db, lock=lock, wait=True)  # first run: fb
    assert sorted(_rows(db)) == ["fa", "fb"] and _rows(db, sched.TABLE_R2) == []
    first_summary = _summary(db)
    assert first_summary and _summary(db, sched.SETTING_KEY_R2) is None
    assert _start(db, lock=lock, wait=True)  # first run complete: a second-run case starts
    assert _rows(db, sched.TABLE_R2) == ["fa"]
    assert sorted(_rows(db)) == ["fa", "fb"] and _summary(db) == first_summary  # first run untouched
    assert _start(db, lock=lock, wait=True)  # second run: fb
    assert sorted(_rows(db, sched.TABLE_R2)) == ["fa", "fb"]
    assert not _start(db, lock=lock)  # both complete: nothing starts
    assert _summary(db) == first_summary  # first run's summary unchanged
    assert _summary(db, sched.SETTING_KEY_R2)  # second run stored under its own key


def test_pinned_commit_sha_resolves_in_this_repository():
    # #1359: the review could not read the shared git directory; confirm the full 40-char SHA here
    root = Path(__file__).resolve().parent.parent
    # always checkable: the full SHA must start with the short hash visible in the git log
    assert len(sched.COMMIT) == 40 and sched.COMMIT[:7] == "336321e"
    shallow = subprocess.run(["git", "rev-parse", "--is-shallow-repository"],
                             cwd=root, capture_output=True, text=True).stdout.strip()
    if shallow == "true":
        # CI checks out with fetch-depth 1, so the pinned ancestor commit is absent there;
        # same pattern as tests/test_benchmark.py. Full clones (VM, dev) run the object check.
        pytest.skip("shallow checkout has no history")
    done = subprocess.run(["git", "cat-file", "-t", sched.COMMIT], cwd=root, capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip() == "commit"
    short = subprocess.run(["git", "rev-parse", "--short", sched.COMMIT],
                           cwd=root, capture_output=True, text=True).stdout.strip()
    assert short == "336321e"


def test_real_runner_advances_after_bounded_failures(db, monkeypatch):
    from modules import llama_cpp_client

    def unavailable():
        raise RuntimeError("client setup failed")

    monkeypatch.setattr(llama_cpp_client, "LlamaCppClient", unavailable)
    calls = []

    def run(repo, case, complete, tests, **_):
        calls.append(case["function"])
        if case == CASES[0]:
            complete(prompt="test")
        return "too_slow", 100, 0, 12.0, 0

    monkeypatch.setattr(sched, "run_next_case", probe.run_next_case)
    monkeypatch.setattr(probe, "_run_case", run)
    lock = threading.Lock()
    for _ in range(probe.MAX_CASE_ATTEMPTS):
        assert _start(db, wait=True, lock=lock)
        assert _summary(db) is None
    assert _rows(db) == ["fa"]
    assert _start(db, wait=True, lock=lock)
    for case in CASES:  # #1432: finish the second run too so nothing starts anymore
        _insert(db, case, sched.TABLE_R2)
    assert not _start(db, lock=lock)
    assert calls == ["fa"] * probe.MAX_CASE_ATTEMPTS + ["fb"]
    summary = _summary(db)
    assert "error=1, too_slow=1" in summary and "median seconds: 12" in summary


def test_the_tick_waits_for_a_running_case(db, monkeypatch):
    """The tick is a oneshot process: exiting early would kill the case's daemon thread."""
    import nexus_tick

    release = threading.Event()
    monkeypatch.setattr(sched, "run_next_case", lambda *args: release.wait(30))
    assert _start(db)
    waiter = threading.Thread(target=nexus_tick._wait_for_experiments, daemon=True)
    waiter.start()
    try:
        waiter.join(1)
        assert waiter.is_alive()
    finally:
        release.set()
    waiter.join(30)
    assert not waiter.is_alive()


def test_every_probe_thread_the_initiative_starts_is_waited_for():
    """#1399/#1405/#1406 guard: each scheduler the probe methods can start must be in the wait list."""
    import importlib, inspect, re
    import nexus_tick
    from modules.nexus_initiative import NexusInitiativeService
    src = (inspect.getsource(NexusInitiativeService._maybe_start_speed_probe)
           + inspect.getsource(NexusInitiativeService._maybe_start_prereview_probe)
           + inspect.getsource(NexusInitiativeService._maybe_start_free_local_work))
    names = set(re.findall(r"from (modules\.\w+) import", src))
    assert {"modules.speed_probe_scheduler", "modules.prereview_probe_scheduler",
            "modules.function_fill_probe_scheduler"} <= names
    release = threading.Event()
    for module_name in sorted(names):
        module = importlib.import_module(module_name)
        name = getattr(module, "THREAD_NAME", None) or module.PROBE_THREAD_PREFIX + "guard"
        release.clear()
        thread = threading.Thread(target=release.wait, args=(30,), daemon=True, name=name)
        thread.start()
        waiter = threading.Thread(target=nexus_tick._wait_for_experiments, daemon=True)
        waiter.start()
        try:
            waiter.join(1)
            assert waiter.is_alive(), name
        finally:
            release.set()
        waiter.join(30)
        thread.join(30)
        assert not waiter.is_alive(), name
