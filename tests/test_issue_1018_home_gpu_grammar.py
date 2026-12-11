"""Issue #1018: the home-GPU hunk/bakeoff job payload carries the GBNF grammar.

With ``--arm on --via home-gpu`` (and the SR grammar enabled) every inbox file's
payload has a non-empty ``grammar`` field built by
``modules.sr_grammar.build_sr_grammar([unit.file])``; with ``--arm off`` the
field is absent. ``--collect`` records ``sr_grammar`` from the payload that was
actually sent - 1 for the on arm, 0 for the off arm - never from the VM's
``NEXUS_LOCAL_SR_GRAMMAR``. Jobs that expired while the PC was off stay listed
as ``waiting`` and are never scored.

The worker on the PC passes the payload's ``grammar`` unchanged to llama-server's
``/completion`` (one line in the worker handler notes, docs/home-gpu.md); only
repository code goes to the PC, never company data - ``check_payload`` still
runs on the grammar-bearing payload.
"""

from __future__ import annotations

import importlib.util
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

os.environ.setdefault("AGENT_API_KEY", "test-key")

from modules import home_gpu  # noqa: E402
from modules.run_store import init_db  # noqa: E402
from tests.test_issue_858_home_gpu_hunk_replay import (  # noqa: E402
    SHAPES,
    SR_ANSWER,
    _inbox,
    _job_ids,
    _rows,
    _submit,
    _unit_rows,
    _write_reply,
    hunk_replay,
    workspace,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "local_model_bakeoff_script_1018", ROOT / "scripts/local_model_bakeoff.py")
assert SPEC and SPEC.loader
bakeoff = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bakeoff)


def _queued_job_ids(db_path, kind):
    return [r["job_id"] for r in _rows(
        db_path, "SELECT job_id FROM home_gpu_jobs WHERE kind=? AND status='queued'",
        (kind,))]


# ---- --arm on: every inbox file carries a non-empty grammar field --------------


def test_arm_on_puts_a_non_empty_grammar_in_every_inbox_file(workspace):
    report = _submit(workspace, arm="on")
    assert report["submitted"] == 2 and report["fallback"] == 0
    inbox = _inbox(workspace["mailbox"])
    assert len(inbox) == 2
    for meta, payload in inbox:
        assert meta["kind"] == hunk_replay.KIND
        assert set(payload) == {"prompt", "base_commit", "grammar"}
        grammar = payload["grammar"]
        assert isinstance(grammar, str) and grammar.strip()
        # The grammar is path-constrained to the unit's file (repository code only).
        assert f'"{SHAPES}"' in grammar
        assert grammar.startswith("root ::=")


def test_cli_arm_on_via_home_gpu_writes_grammar_into_each_inbox_file(workspace):
    code = hunk_replay.main([
        "exp-1", "--via", "home-gpu", "--arm", "on",
        "--db-path", workspace["db"], "--repo-root", workspace["repo"],
        "--mailbox-dir", str(workspace["mailbox"]), "--no-commit",
    ])
    assert code == 0
    inbox = _inbox(workspace["mailbox"])
    assert len(inbox) == 2
    for _meta, payload in inbox:
        assert isinstance(payload.get("grammar"), str) and payload["grammar"].strip()


def test_arm_on_with_the_grammar_disabled_by_env_omits_the_field(workspace, monkeypatch):
    monkeypatch.setenv("NEXUS_LOCAL_SR_GRAMMAR", "0")
    report = _submit(workspace, arm="on")
    assert report["submitted"] == 2
    for _meta, payload in _inbox(workspace["mailbox"]):
        assert "grammar" not in payload


# ---- --arm off: the grammar field is absent ------------------------------------


def test_arm_off_omits_the_grammar_field(workspace):
    report = _submit(workspace, arm="off")
    assert report["submitted"] == 2
    inbox = _inbox(workspace["mailbox"])
    assert len(inbox) == 2
    for _meta, payload in inbox:
        assert "grammar" not in payload
        assert set(payload) == {"prompt", "base_commit"}


def test_both_arms_can_be_in_flight_for_the_same_unit(workspace):
    # The grammar changes the payload body (and its sha256), so the off-arm
    # case is not a duplicate of the in-flight on-arm case.
    on = _submit(workspace, arm="on", variant="arm-on")
    off = _submit(workspace, arm="off", variant="arm-off")
    assert on["submitted"] == 2 and off["submitted"] == 2
    assert off["skipped"] == 0
    assert len(_inbox(workspace["mailbox"])) == 4
    grammars = [payload.get("grammar") for _meta, payload in _inbox(workspace["mailbox"])]
    assert sum(isinstance(g, str) and bool(g.strip()) for g in grammars) == 2
    assert sum(g is None for g in grammars) == 2


def test_bakeoff_lane_carries_the_grammar_on_the_on_arm(workspace):
    report = bakeoff.submit_home_gpu_bakeoff(
        [{"experiment_id": "exp-1"}], db_path=workspace["db"], repo_root=workspace["repo"],
        mailbox_dir=workspace["mailbox"], variant="arm-on", arm="on", commit=False)
    assert report["submitted"] == 1
    inbox = _inbox(workspace["mailbox"])
    assert len(inbox) == 1
    meta, payload = inbox[0]
    assert meta["kind"] == bakeoff.KIND
    assert isinstance(payload.get("grammar"), str) and payload["grammar"].strip()
    report = bakeoff.submit_home_gpu_bakeoff(
        [{"experiment_id": "exp-1"}], db_path=workspace["db"], repo_root=workspace["repo"],
        mailbox_dir=workspace["mailbox"], variant="arm-off", arm="off", commit=False)
    assert report["submitted"] == 1
    inbox = _inbox(workspace["mailbox"])
    assert len(inbox) == 2
    grammars = [payload.get("grammar") for _meta, payload in inbox]
    assert sum(isinstance(g, str) and bool(g.strip()) for g in grammars) == 1
    assert sum(g is None for g in grammars) == 1


# ---- --collect records sr_grammar from the payload, not the VM env --------------


def test_collect_stores_sr_grammar_matching_the_payload(workspace, monkeypatch):
    _submit(workspace, arm="on", variant="arm-on")
    for job_id in _queued_job_ids(workspace["db"], hunk_replay.KIND):
        _write_reply(workspace["mailbox"], job_id, SR_ANSWER)
    # The VM env says "off", but the payload the PC was sent carried a grammar:
    # the collected row must record sr_grammar=1 from the payload.
    monkeypatch.setenv("NEXUS_LOCAL_SR_GRAMMAR", "0")
    report = _submit_collect(workspace, variant="arm-on")
    assert report["written"] == 2
    rows = [r for r in _unit_rows(workspace["db"], host="home-gpu")
            if r["prompt_variant"] == "arm-on"]
    assert len(rows) == 2
    assert all(r["sr_grammar"] == 1 for r in rows)

    # The off arm records 0 even with the VM env on.
    monkeypatch.setenv("NEXUS_LOCAL_SR_GRAMMAR", "1")
    _submit(workspace, arm="off", variant="arm-off")
    for job_id in _queued_job_ids(workspace["db"], hunk_replay.KIND):
        _write_reply(workspace["mailbox"], job_id, SR_ANSWER)
    report = _submit_collect(workspace, variant="arm-off")
    assert report["written"] == 2
    rows = [r for r in _unit_rows(workspace["db"], host="home-gpu")
            if r["prompt_variant"] == "arm-off"]
    assert len(rows) == 2
    assert all(r["sr_grammar"] == 0 for r in rows)


def _submit_collect(ws, **kwargs):
    return hunk_replay.collect_home_gpu_hunks(
        db_path=ws["db"], repo_root=ws["repo"], mailbox_dir=ws["mailbox"], **kwargs)


# ---- fallback: expired-while-PC-off jobs stay waiting and are never scored ------


def test_jobs_expired_while_the_pc_was_off_stay_waiting_and_are_never_scored(workspace):
    _submit(workspace, arm="on")
    assert len(_queued_job_ids(workspace["db"], hunk_replay.KIND)) == 2
    # The PC never answered: the deadline passes while it is off.
    conn = init_db(workspace["db"])
    try:
        expired = home_gpu.expire_jobs(
            conn, now=datetime.now(timezone.utc) + timedelta(hours=7))
        conn.commit()
    finally:
        conn.close()
    assert expired == 2
    report = _submit_collect(workspace)
    assert report["written"] == 0
    assert len(report["waiting"]) == 2
    assert all(w["status"] == "expired" for w in report["waiting"])
    assert _unit_rows(workspace["db"]) == []
    # A later collect still does not score them.
    again = _submit_collect(workspace)
    assert again["written"] == 0
    assert len(again["waiting"]) == 2
    assert _unit_rows(workspace["db"]) == []
