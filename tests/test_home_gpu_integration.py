"""Issue #1084: end-to-end integration test for the home-gpu batch lane.

Drives the public entry point :func:`modules.home_gpu_batch_lane.run_prompt`
against a real on-disk mailbox working copy (inbox + outbox under
``tmp_path``) with git stubbed out, and verifies:

- an empty mailbox outbox falls back to the VM local model;
- a wait that times out without an outbox answer also falls back
  (``timed_out=True``);
- an outbox answer present within the wait is used (host ``home-gpu``) and
  the local model never runs;
- the cost savings aggregate correctly end to end: a home-gpu answer read
  from the mailbox outbox plus a VM fallback execution recorded in the
  usage log combine into one :func:`home_gpu_savings_report.build_report`
  snapshot with the exact saved-token and saved-cost totals, and the
  DB-side :func:`modules.home_gpu.fallback.savings_summary` aggregates
  answered rows and fallback share the same way.

Deterministic only: fake clock, fixed ``NOW``, fixed prices, stubbed git.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from modules import home_gpu_batch_lane as lane
from modules import home_gpu_savings_report as savings
from modules.home_gpu import fallback as hg_fallback
from modules.home_gpu.collect import _ensure_schema
from modules.mailbox import core as mailbox_core

NOW = datetime(2026, 8, 13, 12, 0, 0, tzinfo=timezone.utc)
JOB_GPU = "hg-20260813T110000Z-aaaaaaaaaaaa"
JOB_VM = "hg-20260813T113000Z-bbbbbbbbbbbb"
PAYLOAD = {"prompt": "Draft a hello-world function.", "max_tokens": 256}

#: Tokens chosen so the baseline costs are exact in decimal:
#: gpt-4o list prices 2.50 USD/1M input + 10.00 USD/1M output.
GPU_PROMPT_TOKENS = 1_000
GPU_COMPLETION_TOKENS = 200
VM_PROMPT_TOKENS = 2_000
VM_COMPLETION_TOKENS = 300
GPU_COST = GPU_PROMPT_TOKENS * 2.50 / 1e6 + GPU_COMPLETION_TOKENS * 10.00 / 1e6  # 0.0045
VM_COST = VM_PROMPT_TOKENS * 2.50 / 1e6 + VM_COMPLETION_TOKENS * 10.00 / 1e6  # 0.008


def _reply(job_id: str, *, prompt: int, completion: int, seconds: float = 1.5) -> str:
    return (
        "---\n"
        f"reply_to: {job_id}\n"
        "status: done\n"
        "model: ornith-1.5-9b\n"
        f"prompt_tokens: {prompt}\n"
        f"completion_tokens: {completion}\n"
        f"seconds: {seconds}\n"
        "---\n"
        "def hello(): return 'hi'\n"
    )


@pytest.fixture
def mailbox(tmp_path):
    repo = tmp_path / "mailbox"
    (repo / "inbox").mkdir(parents=True)
    (repo / "outbox").mkdir()
    return repo


@pytest.fixture
def db(tmp_path):
    conn = sqlite3.connect(":memory:")
    _ensure_schema(conn)
    yield conn
    conn.close()


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("NEXUS_HOME_GPU", "1")


@pytest.fixture
def no_git(monkeypatch):
    """Keep the real git out of the tests (same pattern as the #1070 tests)."""
    monkeypatch.setattr(mailbox_core, "git_add_and_commit",
                        lambda repo_path, files, message, **kw: True)
    monkeypatch.setattr(mailbox_core, "git_push", lambda repo_path: True)

    def _no_real_git(*_args, **_kwargs):  # pragma: no cover - must never run
        raise AssertionError("real git must not run in these tests")

    monkeypatch.setattr(mailbox_core, "_git", _no_real_git)


def _fake_clock(start: float = 1000.0):
    """A controllable (clock, sleep) pair; sleep advances the clock."""
    state = {"t": start}

    def clock() -> float:
        return state["t"]

    def sleep(seconds: float) -> None:
        state["t"] += seconds

    return clock, sleep, state


# --- fallback behaviour through the lane entry point --------------------------


def test_empty_outbox_falls_back_to_local_model(enabled, no_git, mailbox, db):
    """Home-gpu on, mailbox present, PC not off, but the outbox is empty:
    the prompt is published and, with no answer at once, the VM local model
    runs instead."""
    runner_calls = []

    def runner(prompt, *, system, max_tokens, timeout_s):
        runner_calls.append(prompt)
        return "vm draft"

    result = lane.run_prompt(
        "code_draft", PAYLOAD, mailbox_dir=mailbox, db=db,
        wait_s=0, job_id=JOB_VM, runner=runner, now=NOW,
    )
    assert result.host == lane.HOST_VM
    assert result.answer == "vm draft"
    assert result.timed_out is True  # a job was published but never answered
    assert result.job_id == JOB_VM
    assert runner_calls == [PAYLOAD["prompt"]]
    # the job went to the mailbox inbox addressed to home-gpu
    assert (mailbox / "inbox" / f"{JOB_VM}.md").is_file()
    assert list((mailbox / "outbox").iterdir()) == []


def test_wait_timeout_without_answer_falls_back(enabled, no_git, mailbox, db):
    """The outbox stays empty for the whole wait budget: after exactly the
    budget the lane falls back to the VM with timed_out=True."""
    clock, sleep, state = _fake_clock()
    result = lane.run_prompt(
        "review_draft", PAYLOAD, mailbox_dir=mailbox, db=db,
        wait_s=10.0, poll_interval_s=5.0, job_id=JOB_VM,
        runner=lambda prompt, **_kw: f"local: {prompt}",
        sleep=sleep, clock=clock, now=NOW,
    )
    assert result.host == lane.HOST_VM
    assert result.answer == f"local: {PAYLOAD['prompt']}"
    assert result.timed_out is True
    assert result.job_id == JOB_VM
    assert state["t"] == pytest.approx(1000.0 + 10.0)  # waited the full budget


def test_outbox_answer_within_wait_uses_home_gpu(enabled, no_git, mailbox, db):
    """The PC answers in the outbox before the wait ends: host home-gpu, no
    local model call, no timeout flag."""
    (mailbox / "outbox" / "answer.md").write_text(
        _reply(JOB_GPU, prompt=GPU_PROMPT_TOKENS, completion=GPU_COMPLETION_TOKENS),
        encoding="utf-8",
    )

    def runner(*_args, **_kwargs):  # pragma: no cover - must not run
        raise AssertionError("VM fallback must not run when home-gpu answers")

    result = lane.run_prompt(
        "code_draft", PAYLOAD, mailbox_dir=mailbox, db=db,
        wait_s=30.0, job_id=JOB_GPU, runner=runner, now=NOW,
    )
    assert result.host == lane.HOST_HOME_GPU
    assert result.answer == "def hello(): return 'hi'"
    assert result.model == "ornith-1.5-9b"
    assert result.job_id == JOB_GPU
    assert result.timed_out is False


# --- end-to-end savings aggregation -------------------------------------------


def test_savings_report_aggregates_home_gpu_and_vm_lane_runs(
    enabled, no_git, mailbox, db, tmp_path
):
    """One lane run answered by the home GPU plus one that timed out and ran
    on the VM: the report built from the mailbox outbox and the usage log
    carries both, with the exact combined saved cost."""
    # Run 1: home-gpu answers from the outbox.
    (mailbox / "outbox" / "answer.md").write_text(
        _reply(JOB_GPU, prompt=GPU_PROMPT_TOKENS, completion=GPU_COMPLETION_TOKENS),
        encoding="utf-8",
    )
    gpu_result = lane.run_prompt(
        "code_draft", PAYLOAD, mailbox_dir=mailbox, db=db,
        wait_s=30.0, job_id=JOB_GPU,
        runner=lambda *a, **k: pytest.fail("unexpected VM run"), now=NOW,
    )
    assert gpu_result.host == lane.HOST_HOME_GPU

    # Run 2: empty outbox for this job id -> VM fallback; the caller records
    # the local execution in the lane usage log, as the lane contract expects.
    vm_result = lane.run_prompt(
        "review_draft", PAYLOAD, mailbox_dir=mailbox, db=db,
        wait_s=0, job_id=JOB_VM, runner=lambda prompt, **_kw: "vm review", now=NOW,
    )
    assert vm_result.host == lane.HOST_VM and vm_result.timed_out
    usage_log = tmp_path / "lane-results.jsonl"
    usage_log.write_text(json.dumps({
        "kind": "review_draft",
        "host": lane.HOST_VM,
        "model": "vm-local",
        "prompt_tokens": VM_PROMPT_TOKENS,
        "completion_tokens": VM_COMPLETION_TOKENS,
        "seconds": 42.0,
        "job_id": vm_result.job_id,
        "source": "integration-test",
    }) + "\n", encoding="utf-8")

    savings_log = tmp_path / "savings.jsonl"
    report = savings.build_report(
        mailbox_dir=mailbox, log_path=usage_log, savings_log=savings_log, now=NOW,
    )

    assert report["jobs"] == 2
    assert report["prompt_tokens"] == GPU_PROMPT_TOKENS + VM_PROMPT_TOKENS
    assert report["completion_tokens"] == GPU_COMPLETION_TOKENS + VM_COMPLETION_TOKENS
    assert report["saved_tokens"] == 3_500
    assert report["lane_cost"] == 0.0
    assert report["saved_cost"] == pytest.approx(GPU_COST + VM_COST)
    assert report["hosts"] == {
        lane.HOST_HOME_GPU: {
            "jobs": 1, "tokens": GPU_PROMPT_TOKENS + GPU_COMPLETION_TOKENS,
            "saved_cost": pytest.approx(GPU_COST),
        },
        lane.HOST_VM: {
            "jobs": 1, "tokens": VM_PROMPT_TOKENS + VM_COMPLETION_TOKENS,
            "saved_cost": pytest.approx(VM_COST),
        },
    }
    # the durable snapshot log got exactly this report as one JSON line
    lines = savings_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == report


def test_db_savings_summary_aggregates_answered_and_fallback_rows(db):
    """The DB-side summary sees the same split: the answered home-gpu row
    prices its tokens at the VM rate, and the timed-out/fallback lane run
    counts into the expired-or-fallback share."""
    answered_at = "2026-08-13T11:30:00Z"
    db.execute(
        "INSERT INTO home_gpu_jobs (job_id, kind, status, submitted_at, deadline, "
        "answered_at, model, prompt_tokens, completion_tokens, seconds, "
        "input_sha256, host) VALUES (?, 'code_draft', 'answered', "
        "'2026-08-13T11:00:00Z', '2026-08-13T17:00:00Z', ?, 'ornith-1.5-9b', "
        "1000, 100, 12.0, 'x', 'home-gpu')",
        (JOB_GPU, answered_at),
    )
    db.execute(
        "INSERT INTO home_gpu_jobs (job_id, kind, status, submitted_at, deadline, "
        "input_sha256) VALUES (?, 'review_draft', 'fallback', "
        "'2026-08-13T11:30:00Z', '2026-08-13T17:30:00Z', 'y')",
        (JOB_VM,),
    )
    db.commit()

    summary = hg_fallback.savings_summary(db, days=7, now=NOW, vm_rate=2.0)
    assert summary["answered_jobs"] == 1
    assert summary["completion_tokens"] == 100
    assert summary["pc_seconds"] == 12.0
    assert summary["vm_seconds_saved"] == pytest.approx(100 / 2.0)
    assert summary["total_jobs"] == 2
    assert summary["expired_or_fallback_jobs"] == 1
    assert summary["expired_or_fallback_share"] == pytest.approx(0.5)
