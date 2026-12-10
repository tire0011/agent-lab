"""Issue #1017: SR grammar probe part 1 (#707).

``scripts/hunk_replay.py --arm off|on`` runs one probe arm with
``NEXUS_LOCAL_SR_GRAMMAR`` set for the run only and the variant labels
``sr_off``/``sr_on``; ``--resume`` skips every unit that already has a row for
this variant and seed. ``modules.sr_grammar_probe.compare`` is the pure
comparison of the two arms' rows: rates and generation tok/s per arm, the
#707 verdict rule, and ``incomplete`` with the missing unit ids when the arms
did not cover the same units.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules import sr_grammar
from modules.run_store import init_db
from modules.sr_grammar_probe import (
    VERDICT_INCOMPLETE,
    VERDICT_OFF,
    VERDICT_ON,
    compare,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("hunk_replay_script_1017",
                                              ROOT / "scripts/hunk_replay.py")
assert SPEC and SPEC.loader
hunk_replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hunk_replay)


def row(experiment_id, file, symbol, *, passed=1, format_rounds=0, tps=10.0):
    return {
        "experiment_id": experiment_id,
        "file": file,
        "symbol": symbol,
        "tests_passed": passed,
        "format_rounds": format_rounds,
        "generation_tokens_per_second": tps,
    }


def four_units(prefix, *, passed=1, tps=10.0):
    return [row("exp1", f"pkg/{prefix}{i}.py", f"fn{i}", passed=passed, tps=tps)
            for i in range(4)]


# ---- compare: verdict rule on equal unit sets --------------------------------

class TestCompareVerdict:
    def test_slower_but_better_is_on(self):
        off = [row("exp1", f"pkg/off{i}.py", f"fn{i}", passed=1 if i < 2 else 0)
               for i in range(4)]
        on = [row("exp1", f"pkg/off{i}.py", f"fn{i}", passed=1 if i < 3 else 0, tps=7.0)
              for i in range(4)]
        verdict = compare(off, on)
        assert verdict.verdict == VERDICT_ON
        # tok/s dropped 30 % (> 20 %) but the pass rate rose 0.75 > 0.5.
        assert verdict.generation_tokens_per_second_off == 10.0
        assert verdict.generation_tokens_per_second_on == 7.0
        assert verdict.unit_pass_rate_off == 0.5
        assert verdict.unit_pass_rate_on == 0.75
        assert verdict.missing_units == []

    def test_slower_and_not_better_is_off(self):
        off = [row("exp1", f"pkg/off{i}.py", f"fn{i}", passed=1 if i < 2 else 0)
               for i in range(4)]
        on = [row("exp1", f"pkg/off{i}.py", f"fn{i}", passed=1 if i < 2 else 0, tps=7.9)
              for i in range(4)]
        verdict = compare(off, on)
        assert verdict.verdict == VERDICT_OFF
        # 21 % slower and the pass rate did not improve (0.5 vs 0.5).
        assert verdict.unit_pass_rate_on == verdict.unit_pass_rate_off == 0.5

    def test_faster_is_on(self):
        off = four_units("off", passed=0)
        on = [row("exp1", f"pkg/off{i}.py", f"fn{i}", passed=0, tps=12.0)
              for i in range(4)]
        verdict = compare(off, on)
        assert verdict.verdict == VERDICT_ON
        assert verdict.generation_tokens_per_second_on > verdict.generation_tokens_per_second_off

    def test_exactly_twenty_percent_slower_is_on(self):
        off = four_units("off")
        on = [row("exp1", f"pkg/off{i}.py", f"fn{i}", passed=1, tps=8.0)
              for i in range(4)]
        # "more than 20 %" is strict: an exact 20 % drop is not a rejection.
        assert compare(off, on).verdict == VERDICT_ON

    def test_rates_per_arm(self):
        off = [row("exp1", "pkg/a.py", "f", passed=1, format_rounds=2, tps=10.0),
               row("exp1", "pkg/b.py", "g", passed=0, format_rounds=0, tps=20.0)]
        on = [row("exp1", "pkg/a.py", "f", passed=1, format_rounds=1, tps=10.0),
              row("exp1", "pkg/b.py", "g", passed=1, format_rounds=1, tps=10.0)]
        verdict = compare(off, on)
        assert verdict.format_round_rate_off == 1.0
        assert verdict.format_round_rate_on == 1.0
        assert verdict.unit_pass_rate_off == 0.5
        assert verdict.unit_pass_rate_on == 1.0
        assert verdict.generation_tokens_per_second_off == 15.0
        assert verdict.generation_tokens_per_second_on == 10.0
        assert verdict.to_dict()["verdict"] == verdict.verdict


# ---- compare: unequal unit sets give no verdict -------------------------------

class TestCompareIncomplete:
    def test_unequal_sets_give_incomplete_with_missing_ids(self):
        off = [row("exp1", "pkg/a.py", "f"), row("exp1", "pkg/b.py", "g"),
               row("exp1", "pkg/c.py", "h")]
        on = [row("exp1", "pkg/a.py", "f"), row("exp1", "pkg/d.py", "i")]
        verdict = compare(off, on)
        assert verdict.verdict == VERDICT_INCOMPLETE
        assert verdict.missing_units == ["exp1:pkg/b.py:g", "exp1:pkg/c.py:h",
                                         "exp1:pkg/d.py:i"]

    def test_empty_arms_give_incomplete(self):
        verdict = compare([], [])
        assert verdict.verdict == VERDICT_INCOMPLETE
        assert verdict.missing_units == []


# ---- --resume: the runner is called only for the missing units ----------------

def _fake_cases(*names):
    return [{"experiment_id": "exp1",
             "unit": SimpleNamespace(file=f"pkg/{name}.py", symbol=name)}
            for name in names]


def _fixture_db(tmp_path, variant="sr_off", done=("a",)):
    db_path = str(tmp_path / "probe.db")
    conn = init_db(db_path)
    try:
        for name in done:
            conn.execute(
                "INSERT INTO local_replay_units "
                "(experiment_id, file, symbol, prompt_variant, host, model, status, created_at) "
                "VALUES (?, ?, ?, ?, 'vm', 'm', 'scored', '2026-08-13T00:00:00Z')",
                ("exp1", f"pkg/{name}.py", name, variant),
            )
        conn.commit()
    finally:
        conn.close()
    return db_path


class TestResume:
    def test_resume_calls_runner_only_for_missing_units(self, tmp_path):
        db_path = _fixture_db(tmp_path, done=("a", "b"))
        runner = MagicMock(return_value={"status": "done"})
        with patch.object(hunk_replay, "resolve_cases",
                          return_value=_fake_cases("a", "b", "c", "d")):
            report = hunk_replay.run_arm(
                ["exp1"], arm="off", resume=True, db_path=db_path,
                repo_root=str(ROOT), runner=runner,
            )
        called = sorted(call.args[1].symbol for call in runner.call_args_list)
        assert called == ["c", "d"]
        entry = report["experiments"][0]
        assert sorted(u["symbol"] for u in entry["done"]) == ["a", "b"]
        assert sorted(u["symbol"] for u in entry["units"]) == ["c", "d"]
        assert report["variant"] == "sr_off"

    def test_without_resume_every_unit_is_todo(self, tmp_path):
        db_path = _fixture_db(tmp_path, done=("a",))
        runner = MagicMock(return_value={"status": "done"})
        with patch.object(hunk_replay, "resolve_cases",
                          return_value=_fake_cases("a", "b")):
            report = hunk_replay.run_arm(
                ["exp1"], arm="off", resume=False, db_path=db_path,
                repo_root=str(ROOT), runner=runner,
            )
        called = sorted(call.args[1].symbol for call in runner.call_args_list)
        assert called == ["a", "b"]
        assert report["experiments"][0]["done"] == []

    def test_resume_ignores_rows_of_the_other_variant(self, tmp_path):
        db_path = _fixture_db(tmp_path, variant="sr_on", done=("a",))
        runner = MagicMock(return_value={"status": "done"})
        with patch.object(hunk_replay, "resolve_cases",
                          return_value=_fake_cases("a", "b")):
            hunk_replay.run_arm(["exp1"], arm="off", resume=True, db_path=db_path,
                                repo_root=str(ROOT), runner=runner)
        called = sorted(call.args[1].symbol for call in runner.call_args_list)
        assert called == ["a", "b"]

    def test_main_routes_arm_and_resume(self, tmp_path):
        db_path = str(tmp_path / "probe.db")
        with patch.object(hunk_replay, "run_arm", return_value={"ok": True}) as run_arm_mock:
            rc = hunk_replay.main(["exp1", "--arm", "on", "--resume", "--seed", "7",
                                   "--db-path", db_path])
        assert rc == 0
        assert run_arm_mock.call_args.kwargs["arm"] == "on"
        assert run_arm_mock.call_args.kwargs["resume"] is True
        assert run_arm_mock.call_args.kwargs["seed"] == 7


# ---- --arm: the env var is set only inside the run -----------------------------

class TestArmEnvironment:
    def test_arm_on_sets_env_only_inside_run(self, tmp_path):
        os.environ.pop(sr_grammar.ENV_SR_GRAMMAR, None)
        seen = {}

        def runner(experiment_id, unit, **kwargs):
            seen["env"] = os.environ.get(sr_grammar.ENV_SR_GRAMMAR)
            return {"status": "done"}

        db_path = _fixture_db(tmp_path, variant="sr_on")
        with patch.object(hunk_replay, "resolve_cases", return_value=_fake_cases("a")):
            report = hunk_replay.run_arm(["exp1"], arm="on", db_path=db_path,
                                         repo_root=str(ROOT), runner=runner)
        assert seen["env"] == "1"
        assert os.environ.get(sr_grammar.ENV_SR_GRAMMAR) is None
        assert report["variant"] == "sr_on"

    def test_arm_off_restores_a_previous_value(self, tmp_path):
        os.environ[sr_grammar.ENV_SR_GRAMMAR] = "1"
        seen = {}

        def runner(experiment_id, unit, **kwargs):
            seen["env"] = os.environ.get(sr_grammar.ENV_SR_GRAMMAR)
            return {"status": "done"}

        db_path = _fixture_db(tmp_path, variant="sr_off")
        try:
            with patch.object(hunk_replay, "resolve_cases", return_value=_fake_cases("a")):
                report = hunk_replay.run_arm(["exp1"], arm="off", db_path=db_path,
                                             repo_root=str(ROOT), runner=runner)
            assert seen["env"] == "0"
            assert os.environ[sr_grammar.ENV_SR_GRAMMAR] == "1"
            assert report["variant"] == "sr_off"
        finally:
            os.environ.pop(sr_grammar.ENV_SR_GRAMMAR, None)

    def test_env_restored_even_when_the_runner_raises(self, tmp_path):
        os.environ.pop(sr_grammar.ENV_SR_GRAMMAR, None)

        def runner(experiment_id, unit, **kwargs):
            raise RuntimeError("boom")

        db_path = _fixture_db(tmp_path, variant="sr_on")
        with patch.object(hunk_replay, "resolve_cases", return_value=_fake_cases("a")):
            report = hunk_replay.run_arm(["exp1"], arm="on", db_path=db_path,
                                         repo_root=str(ROOT), runner=runner)
        assert os.environ.get(sr_grammar.ENV_SR_GRAMMAR) is None
        assert report["experiments"][0]["units"][0]["status"] == "error"


def test_unscored_units_are_missing_even_when_both_arms_have_rows():
    scored = row("exp1", "pkg/a.py", "a")
    interrupted = dict(row("exp1", "pkg/b.py", "b"), status="running")
    failed = dict(interrupted, status="error")
    verdict = compare([scored, interrupted], [scored, failed])
    assert verdict.verdict == VERDICT_INCOMPLETE
    assert verdict.missing_units == ["exp1:pkg/b.py:b"]
    assert verdict.unit_pass_rate_off == verdict.unit_pass_rate_on == 1


def test_resume_isolated_by_seed(tmp_path, monkeypatch):
    db_path = _fixture_db(tmp_path, variant="sr_off")
    _fixture_db(tmp_path, variant="sr_off_s7", done=("b",))
    monkeypatch.setattr(hunk_replay, "resolve_cases", lambda *a, **kw: _fake_cases("a", "b"))
    runner = MagicMock(return_value={"status": "scored"})
    report = hunk_replay.run_arm(["exp1"], arm="off", seed=7, resume=True,
                                db_path=db_path, runner=runner)
    runner.assert_called_once()
    assert runner.call_args.args[1].symbol == "a"
    assert runner.call_args.kwargs["seed"] == 7
    assert report["variant"] == "sr_off_s7"
    assert [unit["symbol"] for unit in report["experiments"][0]["done"]] == ["b"]


def test_seed_reaches_chat_completion():
    complete = AsyncMock(return_value={"choices": [{"message": {"content": "stub"}}]})
    with patch.object(hunk_replay.lsr._UsageCountingClient, "chat_completion", complete):
        assert asyncio.run(hunk_replay._SeededReplayClient(7).complete("stub")) == "stub"
    assert complete.call_args.kwargs["seed"] == 7


@pytest.fixture
def stub_replay(tmp_path, monkeypatch):
    lsh, lsr = hunk_replay.lsh, hunk_replay.lsr
    cases = _fake_cases("a", "b")
    monkeypatch.setattr(hunk_replay, "resolve_cases", lambda *a, **kw: cases)
    monkeypatch.setattr(lsr, "_load", lambda *a: (
        {"base_commit_sha": "base", "goal": "goal"},
        {"integrated_commit_sha": "new", "experiment_commit_sha": "new"},
    ))
    monkeypatch.setattr(lsr, "merged_range", lambda *a: ("old", "new"))
    monkeypatch.setattr(lsr, "_git", lambda *a: SimpleNamespace(stdout="summary"))
    monkeypatch.setattr(lsr, "merged_test_changes", lambda *a: [])
    monkeypatch.setattr(lsr, "_create_worktree", MagicMock(return_value=str(tmp_path)))
    monkeypatch.setattr(lsr, "remove_worktree", lambda *a: None)
    monkeypatch.setattr(lsh, "hunk_units", lambda *a: [case["unit"] for case in cases])
    monkeypatch.setattr(lsh, "unit_test_files", lambda *a: [])
    score = MagicMock(return_value=lsh.UnitOutcome(status="scored"))
    monkeypatch.setattr(lsh, "_score_unit", score)
    return score


def test_real_runner_resumes_after_interrupt_and_scoring_error(tmp_path, monkeypatch, stub_replay):
    db_path = _fixture_db(tmp_path, variant="sr_on", done=())
    monkeypatch.setenv(sr_grammar.ENV_SR_GRAMMAR, "previous")
    opts = {"arm": "on", "resume": True, "db_path": db_path}
    stub_replay.side_effect = [hunk_replay.lsh.UnitOutcome(status="scored"), KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        hunk_replay.run_arm(["exp1"], **opts)
    assert os.environ[sr_grammar.ENV_SR_GRAMMAR] == "previous"

    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT symbol, status FROM local_replay_units ORDER BY symbol").fetchall() == [
        ("a", "scored"), ("b", "running"),
    ]
    with conn:
        conn.execute("UPDATE local_replay_unit_runs SET status='done'")
    stub_replay.side_effect = RuntimeError("unit scorer failed")
    report = hunk_replay.run_arm(["exp1"], **opts)["experiments"][0]
    assert [(unit["symbol"], unit["status"]) for unit in report["units"]] == [("b", "error")]
    assert "unit scorer failed" in report["units"][0]["error"]

    with conn:
        conn.execute("UPDATE local_replay_unit_runs SET status='error'")
    stub_replay.side_effect = None
    report = hunk_replay.run_arm(["exp1"], **opts)["experiments"][0]
    assert [(unit["symbol"], unit["status"]) for unit in report["units"]] == [("b", "scored")]
    assert [call.args[2].symbol for call in stub_replay.call_args_list] == ["a", "b", "b", "b"]
    assert conn.execute("SELECT status FROM local_replay_unit_runs").fetchone() == ("done",)
    assert conn.execute("SELECT attempts FROM local_replay_units WHERE symbol='b'").fetchone() == (3,)

    report = hunk_replay.run_arm(["exp1"], **opts)["experiments"][0]
    assert not report["units"]
    assert len(report["done"]) == 2
    assert stub_replay.call_count == 4
    conn.close()


def test_setup_failure_after_claim_is_reported_and_retried(tmp_path, stub_replay):
    db_path = _fixture_db(tmp_path, done=("a",))
    opts = {"arm": "off", "resume": True, "db_path": db_path}
    create = hunk_replay.lsr._create_worktree
    create.side_effect = OSError("setup failed")
    report = hunk_replay.run_arm(["exp1"], **opts)["experiments"][0]
    assert report["units"][0]["status"] == "error"
    assert "setup failed" in report["units"][0]["error"]
    stub_replay.assert_not_called()
    create.side_effect = None
    report = hunk_replay.run_arm(["exp1"], **opts)["experiments"][0]
    assert [(unit["symbol"], unit["status"]) for unit in report["units"]] == [("b", "scored")]
    stub_replay.assert_called_once()


def test_resume_respects_live_lease_and_recovers_dead_owner(tmp_path, monkeypatch, stub_replay):
    db_path = _fixture_db(tmp_path, done=("a",))
    lsr = hunk_replay.lsr
    conn = lsr._connect(db_path)
    try:
        assert lsr._acquire_global_lease(conn, 3600) is not None
        opts = {"arm": "off", "resume": True, "db_path": db_path}
        report = hunk_replay.run_arm(["exp1"], **opts)["experiments"][0]
        assert report["units"][0]["status"] == "busy"
        stub_replay.assert_not_called()

        monkeypatch.setattr(lsr, "_owner_is_dead", lambda *args: True)
        report = hunk_replay.run_arm(["exp1"], **opts)["experiments"][0]
        assert report["units"][0]["status"] == "scored"
        stub_replay.assert_called_once()
        assert conn.execute("SELECT COUNT(*) FROM local_replay_lease").fetchone()[0] == 0
    finally:
        conn.close()


def test_interrupt_during_finalization_rolls_back_last_score(tmp_path, stub_replay):
    db_path = _fixture_db(tmp_path, done=("a",))
    opts = {"arm": "off", "resume": True, "db_path": db_path}
    with patch.object(hunk_replay.lsh, "_finish_run", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            hunk_replay.run_arm(["exp1"], **opts)
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT status FROM local_replay_units WHERE symbol='b'").fetchone() == ("running",)
        assert conn.execute("SELECT status FROM local_replay_unit_runs").fetchone() == ("running",)
    finally:
        conn.close()

    report = hunk_replay.run_arm(["exp1"], **opts)["experiments"][0]
    assert report["units"][0]["status"] == "scored"
    assert [call.args[2].symbol for call in stub_replay.call_args_list] == ["b", "b"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
