"""#1313: prereview probe scheduler tests; fake run_prompt, temporary database, no network."""
import json, sqlite3, threading
from types import SimpleNamespace
import pytest
from modules import prereview_probe_scheduler as sched, prereview_replay as prereview
from modules.idle_probe_status import idle_probe_status
from modules.run_store import init_db
from scripts.local_prereview_replay import ReplayCase
@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv(sched.ENV_ENABLED, "1")
    monkeypatch.setattr("scripts.local_prereview_replay.rebuild_diff",
                        lambda repo, base, branch: "diff --git a/m.py b/m.py\n+B = 1\n")
    db = str(tmp_path / "agent.db")
    init_db(db).close()
    mk = lambda eid, b: ReplayCase(experiment_id=eid, issue="1", title=f"t-{eid}", branch="experiment/b1",
                                   base="abc123", reason="r", blocked=b)
    cases = [mk("exp-b1", True), mk("exp-c1", False)]
    return {"db": db, "cases": cases,
            "load": lambda _d, _l: ([c for c in cases if c.blocked],
                                     [c for c in cases if not c.blocked])}
def _ok_factory(log):
    def factory(via, mailbox_dir, model_id):
        return lambda kind, payload: (log.append(model_id), SimpleNamespace(
            host=f"free:{model_id}", answer="NONE", seconds=1.0))[1]
    return factory
def _start(env, **kwargs):
    kwargs.setdefault("repo_root", "/tmp"); kwargs.setdefault("load_cases_fn", env["load"])
    started = sched.maybe_start_probe(env["db"], **kwargs)
    if sched._probe_thread is not None:
        sched._probe_thread.join(30)
    return started
def test_second_start_resumes_and_does_not_repeat_finished_cases(env):
    log, limited = [], {"hit": False}
    def factory(via, mailbox_dir, model_id):
        def ask(kind, payload):
            log.append(model_id)
            if model_id == "codestral" and len([c for c in log if c == model_id]) == 2 \
                    and not limited["hit"]:
                limited["hit"] = True
                raise RuntimeError(f"free provider {model_id} failed: rate_limited")
            return SimpleNamespace(host=f"free:{model_id}", answer="NONE", seconds=1.0)
        return ask
    assert _start(env, make_run_prompt_fn=factory)
    assert sched._settings(env["db"])["models"]["codestral"] == {"status": "partial", "errors": 1}
    assert len(log) == 2
    assert _start(env, make_run_prompt_fn=factory)
    assert len([c for c in log if c == "codestral"]) == 3
    assert sched._settings(env["db"])["models"]["codestral"]["status"] == "done"
def test_both_models_get_the_same_case_ids_despite_newer_experiments(env):
    log = []
    assert _start(env, make_run_prompt_fn=_ok_factory(log))
    first_ids = sched._settings(env["db"])["case_ids"]
    env["cases"].append(ReplayCase(experiment_id="exp-new", issue="9", title="N",
                                   branch="experiment/b1", base="", reason="r", blocked=False))
    assert _start(env, make_run_prompt_fn=_ok_factory(log))
    assert sched._settings(env["db"])["case_ids"] == first_ids == ["exp-b1", "exp-c1"]
    for mid in ("codestral", "mistral-small"):
        ids = {json.loads(ln)["experiment_id"]
               for ln in sched._out_path(env["db"], mid).read_text().splitlines()}
        assert ids == {"exp-b1", "exp-c1"}
def test_missing_key_stores_provider_unavailable_and_moves_on(env):
    log = []
    def factory(via, mailbox_dir, model_id):
        if model_id == "codestral":
            raise ValueError(f"provider_unavailable: {model_id} (API key MISTRAL_API_KEY is not set)")
        return _ok_factory(log)(via, mailbox_dir, model_id)
    assert _start(env, make_run_prompt_fn=factory)
    last = sched._settings(env["db"])
    assert last["models"]["codestral"]["status"].startswith("provider_unavailable")
    assert "MISTRAL_API_KEY" in last["models"]["codestral"]["status"]
    assert last["models"]["mistral-small"]["status"] == "done"
    assert len(log) == 2
def test_429_ends_the_start_and_leaves_the_case_unfinished(env):
    log = []
    def factory(via, mailbox_dir, model_id):
        def ask(kind, payload):
            log.append(model_id)
            raise RuntimeError(f"free provider {model_id} failed: rate_limited")
        return ask
    assert _start(env, make_run_prompt_fn=factory)
    assert sched._settings(env["db"])["models"]["codestral"] == {"status": "partial", "errors": 1}
    assert len(log) == 1
    path = sched._out_path(env["db"], "codestral")
    assert not path.exists() or not path.read_text().strip()
def test_off_switch_and_already_done_start_nothing(env, monkeypatch):
    monkeypatch.setenv(sched.ENV_ENABLED, "0")
    assert not _start(env, make_run_prompt_fn=_ok_factory([]))
    monkeypatch.setenv(sched.ENV_ENABLED, "1")
    sched._settings(env["db"], {
        "case_ids": ["exp-b1", "exp-c1"],
        "cases": [{"experiment_id": c.experiment_id, "issue": c.issue, "title": c.title,
                   "branch": c.branch, "base": c.base, "reason": c.reason,
                   "blocked": c.blocked} for c in env["cases"]],
        "models": {m: {"status": "done", "errors": 0} for m in sched.MODELS},
        "finished_at": "2026-01-01T00:00:00+00:00"})
    assert not _start(env, make_run_prompt_fn=_ok_factory([]))

def test_the_tick_waits_for_a_running_probe(env):
    """#1399: the tick is a oneshot process; exiting early would kill the probe thread."""
    import nexus_tick
    release = threading.Event()
    def factory(via, mailbox_dir, model_id):
        def ask(kind, payload):
            release.wait(30)
            return SimpleNamespace(host=f"free:{model_id}", answer="NONE", seconds=1.0)
        return ask
    assert sched.maybe_start_probe(env["db"], repo_root="/tmp", load_cases_fn=env["load"],
                                   make_run_prompt_fn=factory)
    waiter = threading.Thread(target=nexus_tick._wait_for_experiments, daemon=True)
    waiter.start()
    try:
        waiter.join(1)
        assert waiter.is_alive()
    finally:
        release.set()
    waiter.join(30)
    assert not waiter.is_alive()
    sched._probe_thread.join(30)


def _factory(log, fail=None):
    def factory(via, mailbox_dir, model_id):
        def ask(kind, payload):
            log.append((model_id, payload["prompt"]))
            exc = fail(model_id, payload["prompt"]) if fail else None
            if exc is not None:
                raise exc
            return SimpleNamespace(host=f"free:{model_id}", answer="NONE", seconds=1.0)
        return ask
    return factory


def _seed(env, models):
    keys = ("experiment_id", "issue", "title", "branch", "base", "reason", "blocked")
    cases = [{k: getattr(c, k) for k in keys} for c in env["cases"]]
    sched._settings(env["db"], {"case_ids": [c["experiment_id"] for c in cases], "cases": cases,
                                "models": models, "finished_at": "2026-01-01T00:00:00+00:00"})


def _jsonl_ids(env, model_id):
    return {json.loads(ln)["experiment_id"] for ln in sched._out_path(env["db"], model_id).read_text().splitlines()}


def test_one_failing_case_is_given_up_and_the_next_model_runs(env):
    log, fail = [], lambda m, p: ValueError("too long") if m == "codestral" and "t-exp-b1" in p else None
    for _ in range(3):
        assert _start(env, make_run_prompt_fn=_factory(log, fail))
    assert sched._settings(env["db"])["models"]["codestral"] == {"status": "done", "errors": 3, "case_errors": {"exp-b1": 3}}
    assert sum(1 for m, p in log if m == "codestral" and "t-exp-b1" in p) == 3
    assert _start(env, make_run_prompt_fn=_factory(log, fail))
    assert sched._settings(env["db"])["models"]["mistral-small"]["status"] == "done"


def test_every_case_failing_marks_provider_unavailable_and_the_next_model_runs(env):
    log, fail = [], lambda m, p: ValueError("too long for sk-SECRET") if m == "codestral" else None
    for _ in range(3):
        assert _start(env, make_run_prompt_fn=_factory(log, fail))
    cs = sched._settings(env["db"])["models"]["codestral"]
    assert cs["status"] == "provider_unavailable: every case failed (ValueError)" and cs["case_errors"] == {"exp-b1": 3, "exp-c1": 3}
    assert "sk-SECRET" not in json.dumps(sched._settings(env["db"]))
    assert _start(env, make_run_prompt_fn=_factory(log, fail))
    assert sched._settings(env["db"])["models"]["mistral-small"]["status"] == "done"


def test_rate_limits_never_count_as_attempts(env):
    log, fail = [], lambda m, p: RuntimeError("free provider failed: rate_limited") if m == "codestral" else None
    for _ in range(5):
        assert _start(env, make_run_prompt_fn=_factory(log, fail))
    assert sched._settings(env["db"])["models"]["codestral"] == {"status": "partial", "errors": 5}
    assert len(log) == 5  # still attempted on every start: nothing given up


def test_case_failing_twice_then_working_is_finished(env):
    log, n = [], {"c": 0}
    def fail(m, p):
        n["c"] += m == "codestral" and "t-exp-b1" in p
        return ValueError("too long") if n["c"] <= 2 and m == "codestral" and "t-exp-b1" in p else None
    for _ in range(3):
        assert _start(env, make_run_prompt_fn=_factory(log, fail))
    assert sched._settings(env["db"])["models"]["codestral"]["status"] == "done"
    assert _jsonl_ids(env, "codestral") == {"exp-b1", "exp-c1"}


def test_old_record_without_case_errors_resumes(env):
    _seed(env, {"codestral": {"status": "partial", "errors": 1}})
    prereview.append_case(sched._out_path(env["db"], "codestral"), {"experiment_id": "exp-b1", "model": "codestral", "answer": "NONE"})
    log = []
    assert _start(env, make_run_prompt_fn=_ok_factory(log))
    assert sched._settings(env["db"])["models"]["codestral"] == {"status": "done", "errors": 1}
    assert log == ["codestral"]


def test_given_up_case_is_not_called_and_costs_no_slot(env):
    for i in range(2, 7):
        env["cases"].append(ReplayCase(experiment_id=f"exp-c{i}", issue="1", title=f"t-exp-c{i}", branch="experiment/b1", base="abc123", reason="r", blocked=False))
    _seed(env, {"codestral": {"status": "partial", "errors": 3, "case_errors": {"exp-b1": 3}}})
    log = []
    assert _start(env, make_run_prompt_fn=_ok_factory(log))
    assert len(log) == 6  # exp-b1 given up: skipped without using one of the 6 places
    assert _jsonl_ids(env, "codestral") == {f"exp-c{i}" for i in range(1, 7)}
    assert sched._settings(env["db"])["models"]["codestral"]["status"] == "done"


def test_idle_probe_status_reads_case_errors_without_returning_them(env):
    log, fail = [], lambda m, p: ValueError("too long") if m == "codestral" and "t-exp-b1" in p else None
    assert _start(env, make_run_prompt_fn=_factory(log, fail))
    assert sched._settings(env["db"])["models"]["codestral"]["case_errors"] == {"exp-b1": 1}
    pr = idle_probe_status(env["db"])["prereview"]
    assert pr["state"] == "partial" and pr["models"]["codestral"] == {"status": "partial", "errors": 1}
    assert "case_errors" not in json.dumps(pr)
