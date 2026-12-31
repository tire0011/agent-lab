"""#1313: prereview probe scheduler tests; fake run_prompt, temporary database, no network."""
import json, sqlite3, threading
from types import SimpleNamespace
import pytest
from modules import prereview_probe_scheduler as sched
from modules.run_store import init_db
from scripts.local_prereview_replay import ReplayCase
@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv(sched.ENV_ENABLED, "1")
    monkeypatch.setattr("scripts.local_prereview_replay.rebuild_diff",
                        lambda repo, base, branch: "diff --git a/m.py b/m.py\n+B = 1\n")
    db = str(tmp_path / "agent.db")
    init_db(db).close()
    mk = lambda eid, b: ReplayCase(experiment_id=eid, issue="1", title="t", branch="experiment/b1",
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
