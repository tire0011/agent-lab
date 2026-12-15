"""Issue #1078: home-gpu batch lane savings measurement and report generator.

Deterministic fixtures only: an injected mailbox outbox, a JSONL usage log,
an in-memory ``home_gpu_jobs`` table, fixed prices and a fixed clock.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from modules import home_gpu_savings_report as savings
from modules.home_gpu.collect import _ensure_schema
from modules.home_gpu_batch_lane import HOST_HOME_GPU, HOST_VM

NOW = datetime(2026, 8, 13, 12, 0, 0, tzinfo=timezone.utc)
JOB_A = "hg-20260813T110000Z-aaaaaaaaaaaa"
JOB_B = "hg-20260813T113000Z-bbbbbbbbbbbb"


def _reply(job_id: str, *, model: str = "ornith-1.5-9b", prompt: int, completion: int,
           seconds: float = 1.5, answer: str = "draft text") -> str:
    return (
        "---\n"
        f"reply_to: {job_id}\n"
        "status: done\n"
        f"model: {model}\n"
        f"prompt_tokens: {prompt}\n"
        f"completion_tokens: {completion}\n"
        f"seconds: {seconds}\n"
        "---\n"
        f"{answer}\n"
    )


def _inbox_job(mailbox: Path, job_id: str, kind: str) -> None:
    (mailbox / "inbox" / f"{job_id}.md").write_text(
        f"---\ntype: batch_job\njob_id: {job_id}\nkind: {kind}\n---\n{{}}\n",
        encoding="utf-8",
    )


@pytest.fixture
def mailbox(tmp_path):
    (tmp_path / "inbox").mkdir()
    (tmp_path / "outbox").mkdir()
    return tmp_path


@pytest.fixture
def stocked_mailbox(mailbox):
    """Two answered lane jobs: a draft and a review, both on the home GPU."""
    _inbox_job(mailbox, JOB_A, "code_draft")
    _inbox_job(mailbox, JOB_B, "review_draft")
    (mailbox / "outbox" / "a.md").write_text(
        _reply(JOB_A, prompt=1_000_000, completion=500_000, seconds=12.5), encoding="utf-8"
    )
    (mailbox / "outbox" / "b.md").write_text(
        _reply(JOB_B, prompt=2_000_000, completion=250_000, seconds=8.0), encoding="utf-8"
    )
    return mailbox


# --- baseline cost convention --------------------------------------------------


def test_baseline_cost_matches_run_store_convention():
    # gpt-4o list prices: 2.50 USD per 1M input, 10.00 USD per 1M output tokens.
    assert savings.baseline_cost(1_000_000, 1_000_000) == 2.50 + 10.00
    assert savings.baseline_cost(1_000, 500) == pytest.approx(0.0025 + 0.005)
    assert savings.baseline_cost(0, 0) == 0.0


def test_baseline_cost_rejects_bad_prices():
    with pytest.raises(ValueError):
        savings.baseline_cost(1, 1, input_price_per_million=-1.0)
    with pytest.raises(ValueError):
        savings.baseline_cost(1, 1, output_price_per_million=float("nan"))
    with pytest.raises(ValueError):
        savings.baseline_cost(1, 1, input_price_per_million=True)


# --- usage loaders -------------------------------------------------------------


def test_load_usage_from_outbox(stocked_mailbox):
    records = savings.load_usage_from_outbox(stocked_mailbox)
    assert len(records) == 2
    by_job = {r.job_id: r for r in records}
    assert by_job[JOB_A].kind == "code_draft"
    assert by_job[JOB_B].kind == "review_draft"
    assert all(r.host == HOST_HOME_GPU for r in records)
    assert by_job[JOB_A].prompt_tokens == 1_000_000
    assert by_job[JOB_A].completion_tokens == 500_000
    assert by_job[JOB_A].seconds == 12.5
    assert by_job[JOB_A].source == "a.md"


def test_load_usage_from_outbox_dedupes_and_skips(mailbox):
    # The first reply per job id wins, like find_answer; junk files are skipped.
    (mailbox / "outbox" / "1-first.md").write_text(
        _reply(JOB_A, prompt=10, completion=5), encoding="utf-8"
    )
    (mailbox / "outbox" / "2-second.md").write_text(
        _reply(JOB_A, prompt=999, completion=999), encoding="utf-8"
    )
    (mailbox / "outbox" / "3-not-a-reply.md").write_text("no front matter", encoding="utf-8")
    (mailbox / "outbox" / "4.txt").write_text(_reply(JOB_B, prompt=1, completion=1), encoding="utf-8")
    records = savings.load_usage_from_outbox(mailbox)
    assert len(records) == 1
    assert records[0].job_id == JOB_A
    assert records[0].prompt_tokens == 10
    assert records[0].kind == savings.UNKNOWN_KIND  # no inbox file for the job
    assert savings.load_usage_from_outbox(mailbox / "missing") == []


def test_load_usage_from_log(tmp_path):
    log = tmp_path / "lane-results.jsonl"
    good = {"kind": "code_draft", "host": HOST_HOME_GPU, "model": "m", "job_id": JOB_A,
            "prompt_tokens": 100, "completion_tokens": 40, "seconds": 2.0}
    log.write_text(
        json.dumps(good) + "\n"
        + "\n"
        + json.dumps({**good, "host": HOST_VM, "job_id": JOB_B}) + "\n"
        + "not json\n"
        + json.dumps({"kind": "x", "host": "alien", "prompt_tokens": 1,
                      "completion_tokens": 1, "seconds": 1.0}) + "\n",
        encoding="utf-8",
    )
    records = savings.load_usage_from_log(log)
    assert [r.job_id for r in records] == [JOB_A, JOB_B]
    assert records[1].host == HOST_VM
    assert savings.load_usage_from_log(tmp_path / "missing.jsonl") == []


def test_load_usage_from_db():
    db = sqlite3.connect(":memory:")
    _ensure_schema(db)
    db.execute(
        "INSERT INTO home_gpu_jobs (job_id, kind, status, submitted_at, deadline, "
        "answered_at, model, prompt_tokens, completion_tokens, seconds, input_sha256, host) "
        "VALUES (?, 'code_draft', 'answered', '2026-08-13T11:00:00Z', '2026-08-13T17:00:00Z', "
        "'2026-08-13T11:01:00Z', 'ornith-1.5-9b', 300, 120, 4.0, 'x', 'home-gpu')",
        (JOB_A,),
    )
    db.execute(
        "INSERT INTO home_gpu_jobs (job_id, kind, status, submitted_at, deadline, "
        "input_sha256) VALUES (?, 'review_draft', 'queued', '2026-08-13T11:30:00Z', "
        "'2026-08-13T17:30:00Z', 'y')",
        (JOB_B,),
    )
    records = savings.load_usage_from_db(db)
    assert len(records) == 1  # queued rows are not lane usage
    assert records[0].job_id == JOB_A
    assert (records[0].prompt_tokens, records[0].completion_tokens) == (300, 120)
    assert records[0].host == HOST_HOME_GPU
    assert records[0].source == "db"
    db.close()


# --- report generation -----------------------------------------------------------


def test_generate_report_from_outbox_is_exact(stocked_mailbox):
    records = savings.load_usage_from_outbox(stocked_mailbox)
    report = savings.generate_report(records, now=NOW)
    # 3M prompt tokens * 2.50/1M + 750k completion tokens * 10/1M.
    assert report["generated_at"] == "2026-08-13T12:00:00+00:00"
    assert report["currency"] == "USD"
    assert report["baseline"] == {
        "provider": "azure_openai", "model": "gpt-4o",
        "input_price_per_million_tokens": 2.50,
        "output_price_per_million_tokens": 10.00,
    }
    assert report["jobs"] == 2
    assert report["prompt_tokens"] == 3_000_000
    assert report["completion_tokens"] == 750_000
    assert report["total_tokens"] == 3_750_000
    assert report["saved_tokens"] == 3_750_000
    assert report["baseline_cost"] == 7.5 + 7.5
    assert report["lane_cost"] == 0.0
    assert report["saved_cost"] == 15.0
    assert report["seconds"] == 20.5
    assert report["hosts"] == {
        HOST_HOME_GPU: {"jobs": 2, "tokens": 3_750_000, "saved_cost": 15.0},
    }
    assert report["kinds"]["code_draft"] == {"jobs": 1, "tokens": 1_500_000, "saved_cost": 7.5}
    assert report["kinds"]["review_draft"] == {"jobs": 1, "tokens": 2_250_000, "saved_cost": 7.5}


def test_generate_report_splits_hosts_and_custom_prices():
    records = [
        savings.LaneUsage("code_draft", HOST_HOME_GPU, "pc-model", 1000, 0, 1.0, job_id=JOB_A),
        savings.LaneUsage("review_draft", HOST_VM, "vm-model", 2000, 500, 9.0, job_id=JOB_B),
    ]
    report = savings.generate_report(
        records, now=NOW,
        input_price_per_million=1.0, output_price_per_million=4.0, currency="EUR",
    )
    assert report["currency"] == "EUR"
    # home-gpu: 1000 * 1/1M = 0.001; vm: 2000 * 1/1M + 500 * 4/1M = 0.004
    assert report["saved_cost"] == pytest.approx(0.005)
    assert report["hosts"][HOST_HOME_GPU]["saved_cost"] == pytest.approx(0.001)
    assert report["hosts"][HOST_VM]["saved_cost"] == pytest.approx(0.004)
    assert report["hosts"][HOST_VM]["tokens"] == 2500
    assert report["saved_tokens"] == 3500


def test_generate_report_empty():
    report = savings.generate_report([], now=NOW)
    assert report["jobs"] == 0
    assert report["saved_tokens"] == 0
    assert report["saved_cost"] == 0.0
    assert report["hosts"] == {} and report["kinds"] == {}


def test_generate_report_rejects_bad_currency():
    with pytest.raises(ValueError):
        savings.generate_report([], currency=" ")


def test_render_report_contains_the_numbers(stocked_mailbox):
    report = savings.generate_report(
        savings.load_usage_from_outbox(stocked_mailbox), now=NOW
    )
    text = savings.render_report(report)
    assert "# Home-GPU lane savings report" in text
    assert "azure_openai/gpt-4o" in text
    assert "- Jobs: 2" in text
    assert "- Saved tokens: 3750000" in text
    assert "- Saved cost: 15.0 USD" in text
    assert f"| {HOST_HOME_GPU} | 2 | 3750000 | 15.0 USD |" in text
    assert "| code_draft | 1 | 1500000 | 7.5 USD |" in text
    assert text.endswith("\n")


# --- logging and durable report log ---------------------------------------------


def test_log_report_emits_one_structured_line(stocked_mailbox, caplog):
    report = savings.generate_report(
        savings.load_usage_from_outbox(stocked_mailbox), now=NOW
    )
    with caplog.at_level(logging.INFO, logger=savings.logger.name):
        savings.log_report(report)
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "home-gpu lane savings" in message
    assert "jobs=2" in message and "saved_tokens=3750000" in message
    assert "saved_cost=15.0 USD" in message


def test_append_report_log_writes_jsonl(tmp_path, stocked_mailbox):
    log = tmp_path / "logs" / "savings.jsonl"
    report = savings.generate_report(
        savings.load_usage_from_outbox(stocked_mailbox), now=NOW
    )
    savings.append_report_log(log, report)
    savings.append_report_log(log, report)
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert all(p["saved_cost"] == 15.0 and p["saved_tokens"] == 3_750_000 for p in parsed)


def test_build_report_end_to_end(tmp_path, stocked_mailbox, caplog):
    savings_log = tmp_path / "savings.jsonl"
    with caplog.at_level(logging.INFO, logger=savings.logger.name):
        report = savings.build_report(
            mailbox_dir=stocked_mailbox, savings_log=savings_log, now=NOW
        )
    assert report["jobs"] == 2 and report["saved_cost"] == 15.0
    assert any("home-gpu lane savings" in r.getMessage() for r in caplog.records)
    appended = [json.loads(line) for line in savings_log.read_text(encoding="utf-8").splitlines()]
    assert len(appended) == 1 and appended[0]["jobs"] == 2


def test_default_savings_log_path(monkeypatch, tmp_path):
    monkeypatch.delenv(savings.ENV_SAVINGS_LOG, raising=False)
    monkeypatch.setenv("AGENT_DB_PATH", str(tmp_path / "agent.db"))
    assert savings.default_savings_log_path() == tmp_path / savings.SAVINGS_LOG_NAME
    explicit = tmp_path / "elsewhere.jsonl"
    monkeypatch.setenv(savings.ENV_SAVINGS_LOG, str(explicit))
    assert savings.default_savings_log_path() == explicit
