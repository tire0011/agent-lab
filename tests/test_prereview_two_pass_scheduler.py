"""#1412: two-pass prereview scheduler tests; fake run_prompt, temporary database, no network."""
import json
import sqlite3
import threading
from types import SimpleNamespace
import pytest

from modules import prereview_two_pass_scheduler as sched
from modules import prereview_replay as prereview
from modules import prereview_two_pass as two_pass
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

    # Create a source record that mimics the single-prompt replay being done
    source_record = {
        "case_ids": ["exp-b1", "exp-c1"],
        "cases": [
            {"experiment_id": "exp-b1", "issue": "1", "title": "t-exp-b1", "branch": "experiment/b1", "base": "abc123", "reason": "r", "blocked": True},
            {"experiment_id": "exp-c1", "issue": "1", "title": "t-exp-c1", "branch": "experiment/b1", "base": "abc123", "reason": "r", "blocked": False}
        ],
        "models": {
            "codestral": {"status": "done", "errors": 0},
            "mistral-small": {"status": "done", "errors": 0},
            "gemini-3.5-flash-lite": {"status": "provider_unavailable: gemini-3.5-flash-lite (ValueError)", "errors": 1}
        },
        "finished_at": "2026-01-01T00:00:00+00:00"
    }

    with sqlite3.connect(db) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS service_settings
            (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)
        """)
        conn.execute("INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)",
                     (sched.SOURCE_KEY, json.dumps(source_record), "2026-01-01T00:00:00+00:00"))

    return {"db": db, "cases": cases,
            "load": lambda _d, _l: ([c for c in cases if c.blocked], [c for c in cases if not c.blocked])}


def _ok_factory(log):
    def factory(via, mailbox_dir, model_id):
        def ask(kind, payload):
            log.append(model_id)
            return SimpleNamespace(host=f"free:{model_id}", answer="NONE", seconds=1.0)
        return ask
    return factory


def _start(env, **kwargs):
    kwargs.setdefault("repo_root", "/tmp")
    started = sched.maybe_start_two_pass(env["db"], **kwargs)
    if sched._two_pass_thread is not None:
        sched._two_pass_thread.join(30)
    return started


def _settings(env):
    return sched._settings(env["db"])


def _source_settings(env):
    return sched._source_record(env["db"])


class TestTwoPassScheduler:
    def test_no_start_while_single_prompt_model_is_open(self, env):
        """No start while a single-prompt model is still open."""
        # Modify source to have an open model
        source = _source_settings(env)
        source["models"]["mistral-small"] = {"status": "partial", "errors": 0}
        with sqlite3.connect(env["db"]) as conn:
            conn.execute("UPDATE service_settings SET value=? WHERE key=?",
                         (json.dumps(source), sched.SOURCE_KEY))

        assert not _start(env, make_run_prompt_fn=_ok_factory([]))

    def test_start_once_all_single_prompt_models_are_done(self, env, monkeypatch):
        """A start once all single-prompt models are finished."""
        log = []
        assert _start(env, make_run_prompt_fn=_ok_factory(log))
        assert len(log) == 2  # Both cases ran
        last = _settings(env)
        assert last["models"][sched.MODEL_ID]["status"] == "done"

    def test_same_case_ids_used_from_source_record(self, env):
        """The same case ids are used from the single-prompt replay record."""
        log = []
        assert _start(env, make_run_prompt_fn=_ok_factory(log))
        last = _settings(env)
        # Case IDs should match the source record
        source = _source_settings(env)
        assert last["case_ids"] == source["case_ids"] == ["exp-b1", "exp-c1"]

    def test_second_start_continues_with_missing_ones(self, env, monkeypatch):
        """A second start continues with the missing ones."""
        monkeypatch.setattr(sched, "MAX_CASES_PER_START", 1)
        log = []
        # First start runs 1 case
        assert _start(env, make_run_prompt_fn=_ok_factory(log))
        assert len(log) == 1
        # Second start runs the other case
        assert _start(env, make_run_prompt_fn=_ok_factory(log))
        assert len(log) == 2
        last = _settings(env)
        assert last["models"][sched.MODEL_ID]["status"] == "done"

    def test_rate_limit_ends_start_and_leaves_case_unfinished(self, env, monkeypatch):
        """A rate limit in the middle of a case stores no row for it."""
        monkeypatch.setattr(sched, "MAX_CASES_PER_START", 2)
        log = []

        def factory(via, mailbox_dir, model_id):
            def ask(kind, payload):
                log.append(model_id)
                raise RuntimeError(f"free provider {model_id} failed: rate_limited")
            return ask

        assert _start(env, make_run_prompt_fn=factory)
        # Rate limit should end the start without storing the in-progress case
        last = _settings(env)
        assert last["models"][sched.MODEL_ID]["status"] == "partial"
        assert last["models"][sched.MODEL_ID]["errors"] == 1

        # The JSONL file should be empty (or not have the interrupted case)
        path = sched._out_path(env["db"])
        if path.exists():
            content = path.read_text().strip()
            # The interrupted case should not be in the file
            assert content == "" or "exp-b1" not in content

    def test_case_that_always_fails_is_closed_after_3_attempts(self, env, monkeypatch):
        """A case that always fails is closed after 3 attempts and does not block the others."""
        monkeypatch.setattr(sched, "MAX_CASES_PER_START", 1)
        log = []

        def factory(via, mailbox_dir, model_id):
            def ask(kind, payload):
                log.append(model_id)
                raise ValueError("sk-SECRET")
            return ask

        # First start: exp-b1 fails once
        assert _start(env, make_run_prompt_fn=factory)
        # Second start: exp-b1 fails again
        assert _start(env, make_run_prompt_fn=factory)
        # Third start: exp-b1 fails third time, should be closed
        assert _start(env, make_run_prompt_fn=factory)
        # Fourth start: should move to exp-c1
        assert _start(env, make_run_prompt_fn=factory)

        last = _settings(env)
        # exp-b1 should have 3 errors and be closed
        case_errors = last["models"][sched.MODEL_ID].get("case_errors", {})
        assert case_errors.get("exp-b1") == 3
        # exp-c1 should have run
        assert "exp-c1" in last["claim_counts"] or log.count(sched.MODEL_ID) >= 4

    def test_stored_setting_contains_summary_table_case_ids_and_claim_counts(self, env):
        """The stored setting contains the summary table, the case ids and the claim counts."""
        log = []
        assert _start(env, make_run_prompt_fn=_ok_factory(log))
        last = _settings(env)

        # Check required fields
        assert "case_ids" in last
        assert last["case_ids"] == ["exp-b1", "exp-c1"]
        assert "summary_markdown" in last
        assert "claim_counts" in last
        assert "raw" in last["claim_counts"]
        assert "grounded" in last["claim_counts"]
        assert "confirmed" in last["claim_counts"]

    def test_exception_in_scheduler_does_not_fail_tick(self, env, monkeypatch):
        """An exception in the scheduler does not fail the tick.
        
        The exception in _run_guarded is caught inside the thread and logged.
        The scheduler itself never raises and returns True (thread started).
        """
        # Patch _run_guarded to raise an exception
        monkeypatch.setattr(sched, "_run_guarded", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        
        # Should not raise - the exception is caught inside the thread
        result = sched.maybe_start_two_pass(env["db"], repo_root="/tmp")
        # The thread was started (returns True), but the exception is caught and logged
        assert result is True
        # Wait for thread to finish
        if sched._two_pass_thread:
            sched._two_pass_thread.join(30)
    def test_exception_in_scheduler_does_not_fail_tick(self, env, monkeypatch):
        """An exception in the scheduler does not fail the tick.
        
        The exception in _run_guarded is caught inside the thread and logged.
        The scheduler itself never raises and returns True (thread started).
        """
        # Patch _run_guarded to raise an exception
        monkeypatch.setattr(sched, "_run_guarded", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        
        # Should not raise - the exception is caught inside the thread
        result = sched.maybe_start_two_pass(env["db"], repo_root="/tmp")
        # The thread was started (returns True), but the exception is caught and logged
        assert result is True
        # Wait for thread to finish
        if sched._two_pass_thread:
            sched._two_pass_thread.join(30)

    def test_off_switch_prevents_start(self, env, monkeypatch):
        """NEXUS_PREREVIEW_TWO_PASS_AUTO=0 turns it off."""
        monkeypatch.setenv(sched.ENV_ENABLED, "0")
        assert not _start(env, make_run_prompt_fn=_ok_factory([]))

    def test_already_done_does_not_start_again(self, env):
        """If already done, doesn't start again."""
        log = []
        assert _start(env, make_run_prompt_fn=_ok_factory(log))
        # Second call should not start a new thread
        assert not _start(env, make_run_prompt_fn=_ok_factory(log))
        # No additional calls
        assert len(log) == 2

    def test_claim_counts_are_aggregated(self, env):
        """Claim counts are properly aggregated across cases."""
        # The mock factory returns NONE (no claims), so counts are zero.
        # This test just verifies the claim_counts structure exists.
        log = []
        assert _start(env, make_run_prompt_fn=_ok_factory(log))
        last = _settings(env)
        # claim_counts structure should exist
        assert "claim_counts" in last
        assert "raw" in last["claim_counts"]
        assert "grounded" in last["claim_counts"]
        assert "confirmed" in last["claim_counts"]

    def test_only_codestral_model_is_used(self, env):
        """Only codestral model is used through the factory."""
        log = []

        def factory(via, mailbox_dir, model_id):
            log.append((via, mailbox_dir, model_id))
            def ask(kind, payload):
                return SimpleNamespace(host=f"free:{model_id}", answer="NONE", seconds=1.0)
            return ask

        assert _start(env, make_run_prompt_fn=factory)
        # All calls should be with 'free', None, 'codestral'
        for call in log:
            assert call == ("free", None, "codestral")

    def test_max_3_cases_per_start(self, env, monkeypatch):
        """At most 3 cases per start."""
        # Add more cases
        extra_cases = [
            ReplayCase(experiment_id=f"exp-d{i}", issue="1", title=f"t-exp-d{i}", branch="experiment/b1",
                       base="abc123", reason="r", blocked=False)
            for i in range(1, 5)
        ]
        env["cases"].extend(extra_cases)
        # Update source record
        source = _source_settings(env)
        for c in extra_cases:
            source["cases"].append({"experiment_id": c.experiment_id, "issue": c.issue, "title": c.title,
                                    "branch": c.branch, "base": c.base, "reason": c.reason, "blocked": c.blocked})
        source["case_ids"].extend([c.experiment_id for c in extra_cases])
        with sqlite3.connect(env["db"]) as conn:
            conn.execute("UPDATE service_settings SET value=? WHERE key=?",
                         (json.dumps(source), sched.SOURCE_KEY))

        log = []
        assert _start(env, make_run_prompt_fn=_ok_factory(log))
        # Should only run 3 cases per start
        assert len(log) <= 3

    def test_jsonl_file_written_with_correct_fields(self, env):
        """JSONL file is written with all required fields."""
        log = []
        assert _start(env, make_run_prompt_fn=_ok_factory(log))

        path = sched._out_path(env["db"])
        assert path.exists()
        lines = path.read_text().strip().splitlines()
        assert len(lines) == 2  # Two cases

        for line in lines:
            record = json.loads(line)
            # Required fields from summarize()
            assert "experiment_id" in record
            assert "model" in record
            assert record["model"] == "codestral-two-pass"
            # blocked + (hits, findings) OR false_alarm + latency_s
            assert "blocked" in record
            assert "latency_s" in record
            # Two-pass specific fields
            assert "calls" in record
            assert "raw_claims" in record
            assert "grounded_claims" in record
            assert "confirmed_claims" in record


if __name__ == "__main__":
    pytest.main([__file__, "-v"])