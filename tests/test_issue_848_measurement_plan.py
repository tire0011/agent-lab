"""Offline lookback, budget coverage and recovery for the #715 measurement."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from modules.implementation_dispatch import TABLE, run_dispatch
from modules.run_store import init_db
from scripts import verify_715_followup as verifier

ROOT = Path(__file__).resolve().parents[1]
EDGE = datetime(2020, 11, 28, tzinfo=timezone.utc)


def stamp(minutes):
    return (EDGE + timedelta(minutes=minutes)).isoformat()


@pytest.fixture
def snapshot(tmp_path):
    path = tmp_path / "source #1?.db"
    with closing(init_db(str(path))) as db, db:
        for index in range(-20, 40):
            start = index * 10
            db.execute("""
                INSERT INTO experiments
                    (id, goal, status, created_at, ended_at, source_type, source_id, error)
                VALUES (?, 'fixture', 'failed', ?, ?, 'issue', ?, 'unresolved fixture collision')
            """, (str(index), stamp(start), stamp(start + 1), str(index) if index >= 0 else "baseline"))
        db.execute("""
            INSERT INTO experiments (id, goal, status, created_at, ended_at)
            VALUES ('straddler', 'fixture', 'failed', ?, ?)
        """, (stamp(-2), stamp(1)))
        for run_kind, provider, minute in [
            ("implementation", "codex", -1), ("implementation", "irrelevant", 0),
            ("review", "codex", 0), ("implementation_repair", "claude", 1),
        ]:
            db.execute("""
                INSERT INTO runs (timestamp, model, input_tokens, output_tokens, total_tokens,
                                  runtime_ms, input_description, provider, run_kind, cost_status, success)
                VALUES (?, 'fixture', 0, 0, 0, 0, '', ?, ?, 'unknown', 0)
            """, (stamp(minute), provider, run_kind))
    return path


def arguments(tmp_path, snapshot):
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps([
        dict(worker="codex", model="fixture-model", max_input_tokens=90, source="fixture record"),
    ]))
    return [
        "--db", str(snapshot), "--boundary", EDGE.isoformat(), "--deployment-evidence", "rollout fixture",
        "--ledger", str(tmp_path / "cohorts.db"), "--limits", str(limits),
    ]


def invoke(args, expected):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [sys.executable, "-m", "scripts.verify_715_followup", *args],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=15,
    )
    assert completed.returncode == expected, completed.stdout + completed.stderr
    return json.loads(completed.stdout)


def make_dispatch(snapshot, *, stage="initial", section=50, tokens=65, model="fixture-model", success=True):
    worker = SimpleNamespace(provider="codex", run=lambda **kwargs: SimpleNamespace(
        usage={"input_tokens": tokens}, billing_model=model, success=success,
        timed_out=False, model_usage=None,
    ))
    run_dispatch(snapshot, "straddler", worker, stage=stage, section_chars=section, task="private task")


def test_entry_point_and_catch_up_after_pending_block(tmp_path, snapshot):
    args = arguments(tmp_path, snapshot)
    with closing(sqlite3.connect(snapshot)) as db, db:
        db.execute("UPDATE experiments SET status='verifying', ended_at=NULL WHERE id='0'")
    report = invoke(args, 1)
    assert report["prompt_size"]["historical_audit_attempts"] == 1
    assert report["prompt_size"]["historical_audit_attempts_with_usage"] == 0
    assert report["recurrence"]["after_blocks"] == []
    assert report["recurrence"]["excluded_pre_boundary"] == 1
    assert report["verdict"]["ac2_prompt_size_within_budget"] is None

    with closing(sqlite3.connect(snapshot)) as db, db:
        db.execute("UPDATE experiments SET status='failed', ended_at=? WHERE id='0'", (stamp(1),))
    for stage in (
        "initial", "repair", "local_fallback", "provider_retry",
        "timing_local_repair", "local_review_fix",
    ):
        make_dispatch(snapshot, stage=stage)
    # A pre-boundary dispatch is out of scope even though its experiment is present.
    make_dispatch(snapshot, section=2000)
    with closing(sqlite3.connect(snapshot)) as db, db:
        db.execute(f"UPDATE {TABLE} SET started_at=? WHERE section_chars=2000", (stamp(-1),))
        # Historical audit can coexist with instrumented records during catch-up.
        db.execute("DELETE FROM runs WHERE run_kind='implementation_repair'")

    args.extend(["--telemetry-since", EDGE.isoformat()])
    result = invoke(args, 0)
    assert result["recurrence"]["before"]["repeated"] == 19
    assert [row["experiment_ids"] for row in result["recurrence"]["after_blocks"]] == [
        [str(i) for i in range(20)], [str(i) for i in range(20, 40)],
    ]
    assert result["prompt_size"]["covered_dispatches"] == 6
    assert invoke(args, 0) == result
    with closing(sqlite3.connect(tmp_path / "cohorts.db")) as ledger:
        assert ledger.execute("SELECT COUNT(*) FROM issue_848_cohorts").fetchone() == (3,)


def test_ac2_independent_and_requires_complete_evidence(tmp_path, snapshot):
    args = arguments(tmp_path, snapshot) + ["--telemetry-since", EDGE.isoformat()]
    with closing(sqlite3.connect(snapshot)) as db, db:
        db.execute("UPDATE experiments SET status='verifying', ended_at=NULL WHERE id='0'")
        db.execute("DELETE FROM runs WHERE run_kind='implementation_repair'")
    assert invoke(args, 1)["verdict"]["ac2_prompt_size_within_budget"] is None
    make_dispatch(snapshot, section=0, tokens=90)
    result = invoke(args, 1)
    assert result["verdict"]["ac1_repeat_rate_after_lower_than_before"] is None
    assert result["verdict"]["ac2_prompt_size_within_budget"] is True

    make_dispatch(snapshot, stage="repair", model="unapproved")
    make_dispatch(snapshot, stage="provider_retry", tokens=None)
    with closing(sqlite3.connect(snapshot)) as db, db:
        # Simulate a partial telemetry record from an older writer.
        db.execute(f"ALTER TABLE {TABLE} RENAME TO original_dispatches")
        db.execute(f"""CREATE TABLE {TABLE} (
            id INTEGER PRIMARY KEY, experiment_id TEXT, started_at TEXT, stage TEXT, worker TEXT,
            section_chars INTEGER, model TEXT, input_tokens INTEGER, usage_complete INTEGER
        )""")
        db.execute(f"INSERT INTO {TABLE} SELECT * FROM original_dispatches")
        db.execute(f"UPDATE {TABLE} SET section_chars=NULL WHERE stage='repair'")
    prompt = invoke(args, 1)["prompt_size"]
    assert prompt["within_budget"] is None
    assert prompt["known_eligible_dispatches"] == 3
    assert prompt["covered_dispatches"] == 1

    make_dispatch(snapshot, section=1601, tokens=91)
    prompt = invoke(args, 1)["prompt_size"]
    assert prompt["within_budget"] is False
    assert prompt["dispatches"][-1]["section_within_budget"] is False
    assert prompt["dispatches"][-1]["tokens_within_budget"] is False


def test_late_telemetry_never_passes_the_full_interval(tmp_path, snapshot):
    make_dispatch(snapshot)
    args = arguments(tmp_path, snapshot) + ["--telemetry-since", stamp(2)]
    prompt = invoke(args, 1)["prompt_size"]
    assert prompt["within_budget"] is None
    assert prompt["known_eligible_dispatches"] == 2
    prospective = invoke(args + ["--prompt-since", stamp(2)], 0)["prompt_size"]
    assert prospective["observation_start"] == stamp(2)
    assert prospective["known_eligible_dispatches"] == prospective["covered_dispatches"] == 1


@pytest.mark.parametrize("alias", ["same", "hardlink", "symlink"])
def test_refuses_configured_live_file_and_aliases(tmp_path, snapshot, monkeypatch, alias):
    monkeypatch.setenv("AGENT_DB_PATH", str(snapshot))
    path = tmp_path / "alias"
    if alias == "hardlink":
        os.link(snapshot, path)
    elif alias == "symlink":
        path.symlink_to(snapshot)
    else:
        path = snapshot
    assert "refusing" in invoke(["--db", str(path)], 2)["error"]


def test_unusable_snapshot_and_boundary(tmp_path, snapshot):
    args = arguments(tmp_path, snapshot)
    bad_boundary = args.copy()
    bad_boundary[3] = "not a timestamp"
    assert "--boundary" in invoke(bad_boundary, 2)["error"]
    with closing(sqlite3.connect(snapshot)) as db, db:
        db.execute("UPDATE experiments SET created_at='broken' WHERE id='0'")
    assert "experiments.created_at" in invoke(args, 2)["error"]
    with closing(sqlite3.connect(snapshot)) as db, db:
        db.execute("DROP TABLE verification_runs")
    assert "snapshot schema verification_runs" in invoke(args, 2)["error"]
    snapshot.write_bytes(b"invalid sqlite file")
    assert invoke(args, 2)["status"] == "unusable_input"
    assert not (tmp_path / "cohorts.db").exists()


def test_interrupted_ledger_batch_rolls_back(tmp_path, snapshot, monkeypatch, capsys):
    args = arguments(tmp_path, snapshot)
    original = verifier.cohort_record

    def stop_after_first_block(conn, rows, boundary, block):
        if block == 2:
            raise KeyboardInterrupt
        return original(conn, rows, boundary, block)

    with monkeypatch.context() as patch:
        patch.setattr(verifier, "cohort_record", stop_after_first_block)
        with pytest.raises(KeyboardInterrupt):
            verifier.main(args)
    assert not capsys.readouterr().out
    with closing(sqlite3.connect(tmp_path / "cohorts.db")) as db:
        assert db.execute("SELECT name FROM sqlite_schema WHERE name='issue_848_cohorts'").fetchone() is None
    assert len(invoke(args, 1)["recurrence"]["after_blocks"]) == 2


def test_dispatch_crash_and_retry_preserve_attempts(snapshot):
    def interrupted(**kwargs):
        raise SystemExit(99)

    worker = SimpleNamespace(provider="codex", run=interrupted)
    with pytest.raises(SystemExit):
        run_dispatch(snapshot, "0", worker, stage="initial", section_chars=5, task="private")
    make_dispatch(snapshot, stage="provider_retry")
    with closing(sqlite3.connect(snapshot)) as db:
        assert db.execute(f"""
            SELECT stage, section_chars, input_tokens, usage_complete FROM {TABLE} ORDER BY id
        """).fetchall() == [("initial", 5, None, None), ("provider_retry", 50, 65, 1)]


def test_dispatch_does_not_run_if_telemetry_cannot_start(snapshot):
    worker = SimpleNamespace(provider="codex", run=lambda **kwargs: pytest.fail("untracked dispatch"))
    with closing(sqlite3.connect(snapshot)) as db, db:
        db.execute(f"CREATE TABLE {TABLE} (id INTEGER PRIMARY KEY)")
    with pytest.raises(sqlite3.OperationalError):
        run_dispatch(snapshot, "0", worker, stage="initial", section_chars=5, task="private")


def test_unmatched_audit_prevents_pass_and_linked_audit_counts_once(tmp_path, snapshot):
    from modules.worker_audit import audit_run

    args = arguments(tmp_path, snapshot) + ["--telemetry-since", EDGE.isoformat()]

    def audited_worker(**kwargs):
        with audit_run(str(snapshot), "codex", "implementation", "fixture") as audit:
            audit.finish(model="fixture-model", success=True, error=None, runtime_ms=1,
                         usage={"input_tokens": 25, "output_tokens": 1})
        return SimpleNamespace(
            usage={"input_tokens": 25}, billing_model="fixture-model", success=True,
            timed_out=False, model_usage=None,
        )

    worker = SimpleNamespace(provider="codex", run=audited_worker)
    run_dispatch(snapshot, "straddler", worker, stage="initial", section_chars=20)
    prompt = invoke(args, 1)["prompt_size"]
    assert prompt["historical_audit_attempts"] == 1
    assert prompt["known_eligible_dispatches"] == 2
    assert prompt["status"] == "insufficient_coverage"
    with closing(sqlite3.connect(snapshot)) as db, db:
        db.execute("DELETE FROM runs WHERE run_kind='implementation_repair'")
    prompt = invoke(args, 0)["prompt_size"]
    assert prompt["known_eligible_dispatches"] == 1


def test_usage_write_failure_is_incomplete_and_preserves_worker_result(snapshot):
    make_dispatch(snapshot)
    with closing(sqlite3.connect(snapshot)) as db, db:
        db.execute(f"""CREATE TRIGGER reject_usage BEFORE UPDATE ON {TABLE}
                       BEGIN SELECT RAISE(ABORT, 'fixture write failure'); END""")
    make_dispatch(snapshot, stage="repair")
    with closing(sqlite3.connect(snapshot)) as db, db:
        assert db.execute(f"SELECT input_tokens FROM {TABLE} ORDER BY id").fetchall() == [(65,), (None,)]
        db.execute("DROP TRIGGER reject_usage")
    make_dispatch(snapshot, stage="repair")
    with closing(sqlite3.connect(snapshot)) as db:
        assert db.execute(f"SELECT input_tokens FROM {TABLE} ORDER BY id").fetchall() == [
            (65,), (None,), (65,),
        ]


def test_process_death_mid_transaction_and_concurrent_replays(tmp_path, snapshot):
    from concurrent.futures import ThreadPoolExecutor

    args = arguments(tmp_path, snapshot)
    completed = subprocess.run(
        [sys.executable, "-c", """
import os
import sys
from scripts import verify_715_followup as verifier
cohort_record = verifier.cohort_record
def crash_after_writes(conn, rows, boundary, block):
    if block == 2:
        os._exit(47)
    return cohort_record(conn, rows, boundary, block)
verifier.cohort_record = crash_after_writes
verifier.main(sys.argv[1:])
""", *args],
        cwd=ROOT, timeout=15, check=False,
    )
    assert completed.returncode == 47
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(invoke, args, 1)
        second = pool.submit(invoke, args, 1)
        assert first.result() == second.result()
    with closing(sqlite3.connect(tmp_path / "cohorts.db")) as db:
        assert db.execute("SELECT block FROM issue_848_cohorts ORDER BY block").fetchall() == [
            (0,), (1,), (2,),
        ]


def test_old_snapshot_cannot_change_saved_membership(tmp_path, snapshot):
    args = arguments(tmp_path, snapshot)
    cohorts = invoke(args, 1)["recurrence"]["after_blocks"]
    with closing(sqlite3.connect(snapshot)) as db, db:
        db.execute("DELETE FROM experiments WHERE id='0'")
    assert "saved cohort membership" in invoke(args, 2)["error"]
    with closing(sqlite3.connect(tmp_path / "cohorts.db")) as db:
        payload = db.execute("SELECT result FROM issue_848_cohorts WHERE block=1").fetchone()[0]
    assert json.loads(payload)["cohort_id"] == cohorts[0]["cohort_id"]


def test_partial_worker_usage_cannot_pass(tmp_path, snapshot):
    args = arguments(tmp_path, snapshot) + ["--telemetry-since", EDGE.isoformat()]
    with closing(sqlite3.connect(snapshot)) as db, db:
        db.execute("DELETE FROM runs WHERE run_kind='implementation_repair'")
    worker = SimpleNamespace(provider="codex", run=lambda **kwargs: SimpleNamespace(
        usage={"input_tokens": 25}, billing_model="fixture-model", success=True,
        timed_out=False, model_usage=None, input_usage_complete=False,
    ))
    run_dispatch(snapshot, "straddler", worker, stage="initial", section_chars=20)
    result = invoke(args, 1)["prompt_size"]
    assert result["covered_dispatches"] == 0
    assert result["status"] == "insufficient_coverage"
