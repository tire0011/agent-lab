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
def _run(env, fail, starts=1):  # returns the codestral calls; fail(title) gives the exception to raise
    log = []
    def factory(via, mailbox_dir, model_id):
        def ask(kind, payload):
            title = next(c.title for c in env["cases"] if c.title in payload["prompt"])
            if model_id == "codestral":
                log.append(title)
                if exc := fail(title):
                    raise exc
            return SimpleNamespace(answer="NONE")
        return ask
    assert all([_start(env, make_run_prompt_fn=factory) for _ in range(starts)])
    return log
_b1_fails = lambda title: ValueError("sk-SECRET") if title == "t-exp-b1" else None
def _models(env):
    assert "sk-SECRET" not in json.dumps(record := sched._settings(env["db"]))
    return record["models"]
def _raise(exc):
    raise exc
def test_failing_case_is_given_up_and_the_next_model_runs(env, monkeypatch):
    monkeypatch.setattr(sched, "MAX_CASES_PER_START", 1)
    assert _run(env, _b1_fails, 2) == ["t-exp-b1"] * 2
    shown = idle_probe_status(env["db"])["prereview"]
    assert shown["models"]["codestral"] == {"status": "partial", "errors": 2} and "case_errors" not in str(shown)
    assert _run(env, _b1_fails, 3) == ["t-exp-b1", "t-exp-c1"]  # given up: costs no place
    assert _models(env) == {"codestral": {"status": "done", "errors": 3, "case_errors": {"exp-b1": 3}},
                            "mistral-small": {"status": "partial", "errors": 0}}
def test_every_case_failing_ends_as_provider_unavailable(env):
    assert len(_run(env, lambda title: ValueError("sk-SECRET"), 4)) == 6
    assert _models(env)["codestral"]["status"] == "provider_unavailable: every case failed (ValueError)"
    assert _models(env)["mistral-small"]["status"] == "done"
def test_rate_limits_give_nothing_up_and_a_record_without_case_errors_resumes(env):
    _run(env, lambda title: RuntimeError("rate_limited"), 5)
    assert _models(env) == {"codestral": {"status": "partial", "errors": 5}}  # the old record shape
    _run(env, lambda title: None)
    assert _models(env) == {"codestral": {"status": "done", "errors": 5}}
def test_case_that_fails_twice_then_works_is_finished(env):
    assert len(_run(env, _b1_fails, 2) + _run(env, lambda title: None)) == 4
    assert _models(env)["codestral"] == {"status": "done", "errors": 2, "case_errors": {"exp-b1": 2}}
@pytest.mark.parametrize("step", ["append_case", "summary_markdown"])
def test_interrupted_batches_keep_the_attempt_limit(env, monkeypatch, step):
    with monkeypatch.context() as patch:
        patch.setattr(prereview, step, lambda *a: _raise(OSError("disk")))
        assert _run(env, _b1_fails, 4).count("t-exp-b1") == 3
    _run(env, _b1_fails)
    assert _models(env)["codestral"] == {"status": "done", "errors": 3, "case_errors": {"exp-b1": 3}}
def test_factory_failure_keeps_the_counts_and_hides_the_text(env):
    _run(env, _b1_fails)
    assert _start(env, make_run_prompt_fn=lambda *a: _raise(RuntimeError("provider_unavailable: sk-SECRET")))
    assert _models(env)["codestral"] == {"errors": 1, "case_errors": {"exp-b1": 1},
                                         "status": "provider_unavailable: codestral (RuntimeError)"}
def test_failed_save_ends_the_start_and_failed_read_does_not_reset(env, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(sched, "_settings", lambda *a: None)
        assert _run(env, lambda title: ValueError("x")) == ["t-exp-b1"]
    _run(env, _b1_fails)
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", lambda *a: _raise(sqlite3.OperationalError("locked")))
        assert not _start(env)
    assert _models(env)["codestral"]["case_errors"] == {"exp-b1": 1}
def test_corrupt_stored_json_is_reraised_and_not_treated_as_missing(env, tmp_path):
    """#1403: json.loads raises ValueError, not sqlite3.Error; the record must not look missing."""
    with sqlite3.connect(env["db"]) as conn:
        conn.execute("INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)",
                     (sched.SETTING_KEY, "{corrupt", "2026-01-01T00:00:00+00:00"))
    with pytest.raises(ValueError):
        sched._settings(env["db"])
    assert not _start(env)  # starting over would overwrite the record and drop case_errors
    with sqlite3.connect(env["db"]) as conn:
        assert conn.execute("SELECT value FROM service_settings WHERE key = ?",
                            (sched.SETTING_KEY,)).fetchone()[0] == "{corrupt"
    assert sched._settings(str(tmp_path / "fresh.db")) is None  # a missing table is still missing
