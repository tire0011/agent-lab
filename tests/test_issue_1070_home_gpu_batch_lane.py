"""Issue #1070: home-gpu batch queue client - mailbox formatting, answer
parsing, timeout handling and the VM local model fallback."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from modules import home_gpu_batch_lane as lane
from modules.home_gpu import jobs as home_gpu_jobs
from modules.home_gpu.collect import MAX_ANSWER_BYTES, _ensure_schema
from modules.mailbox import core as mailbox_core
from modules.mailbox import routing

JOB_ID = "hg-20260101T000000Z-0123456789ab"
DEADLINE = "2026-01-01T06:00:00Z"
PAYLOAD = {"prompt": "Draft a hello-world function.", "max_tokens": 256}


def _reply(job_id: str = JOB_ID, answer: str = "def hello(): return 'hi'") -> str:
    return (
        "---\n"
        f"reply_to: {job_id}\n"
        "status: done\n"
        "model: ornith-1.5-9b\n"
        "prompt_tokens: 17\n"
        "completion_tokens: 5\n"
        "seconds: 1.25\n"
        "---\n"
        f"{answer}\n"
    )


@pytest.fixture
def mailbox(tmp_path):
    (tmp_path / "inbox").mkdir()
    (tmp_path / "outbox").mkdir()
    return tmp_path


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("NEXUS_HOME_GPU", "1")


@pytest.fixture
def no_git(monkeypatch):
    """Keep the real git out of the tests (same pattern as test_home_gpu_jobs)."""

    def fake_commit(repo_path, files, message, extra_allowed_prefixes=None):
        return True

    def fake_push(repo_path):
        return True

    monkeypatch.setattr(mailbox_core, "git_add_and_commit", fake_commit)
    monkeypatch.setattr(mailbox_core, "git_push", fake_push)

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


# --- message serialization ---------------------------------------------------


def test_serialize_message_exact_format():
    body = home_gpu_jobs.payload_body(PAYLOAD)
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    message = lane.serialize_message(
        "code_draft", PAYLOAD, job_id=JOB_ID, deadline=DEADLINE, input_sha256=digest
    )
    assert message == (
        "---\n"
        "type: batch_job\n"
        "to: home-gpu\n"
        "created_by: nexus\n"
        f"job_id: {JOB_ID}\n"
        "kind: code_draft\n"
        f"deadline: {DEADLINE}\n"
        f"input_sha256: {digest}\n"
        "---\n"
        f"{body}\n"
    )


def test_serialize_message_matches_submit_job_file(enabled, mailbox, no_git):
    """The serialized message is byte-identical to what jobs.submit_job writes."""
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    submitted = home_gpu_jobs.submit_job(
        "review_draft", PAYLOAD, 3600, mailbox_dir=mailbox, commit=True,
        job_id=JOB_ID, now=now,
    )
    on_disk = submitted.path.read_text(encoding="utf-8")
    reserialized = lane.serialize_message(
        "review_draft", PAYLOAD, job_id=JOB_ID, deadline=submitted.deadline,
        input_sha256=submitted.input_sha256,
    )
    assert reserialized == on_disk
    # Addressed to home-gpu: Nexus' own processor must leave it alone.
    assert routing.is_for_nexus(submitted.path) is False


def test_serialize_message_payload_is_deterministic_json():
    body = home_gpu_jobs.payload_body({"b": 1, "a": [2, 3]})
    assert body == json.dumps({"b": 1, "a": [2, 3]}, sort_keys=True, indent=2)
    message = lane.serialize_message(
        "code_draft", {"b": 1, "a": [2, 3]}, job_id=JOB_ID, deadline=DEADLINE,
        input_sha256="0" * 64,
    )
    meta, parsed_body = mailbox_core.parse_front_matter(message)
    assert meta["to"] == "home-gpu"
    assert json.loads(parsed_body) == {"a": [2, 3], "b": 1}


def test_serialize_message_rejects_unsafe_payload():
    with pytest.raises(home_gpu_jobs.PayloadRejected):
        lane.serialize_message(
            "code_draft", {"prompt": "see https://evil.example.com/x"},
            job_id=JOB_ID, deadline=DEADLINE, input_sha256="0" * 64,
        )


# --- reply parsing -------------------------------------------------------------


def test_parse_reply_valid():
    answer = lane.parse_reply(_reply())
    assert answer is not None
    assert answer.job_id == JOB_ID
    assert answer.answer == "def hello(): return 'hi'"
    assert answer.model == "ornith-1.5-9b"
    assert (answer.prompt_tokens, answer.completion_tokens, answer.seconds) == (17, 5, 1.25)


def test_parse_reply_filters():
    assert lane.parse_reply("no front matter at all") is None
    assert lane.parse_reply("---\nstatus: done\n---\nbody\n") is None  # no reply_to
    assert lane.parse_reply("---\nreply_to: ../evil\nstatus: done\nmodel: m\n"
                            "prompt_tokens: 1\ncompletion_tokens: 1\nseconds: 1\n---\nx\n") is None
    # right reply_to, but another job is asked for
    assert lane.parse_reply(_reply(), job_id="hg-other") is None
    # malformed metrics
    bad = _reply().replace("seconds: 1.25", "seconds: soon")
    assert lane.parse_reply(bad) is None
    missing = _reply().replace("model: ornith-1.5-9b\n", "")
    assert lane.parse_reply(missing) is None
    # answer over the cap
    huge = _reply(answer="x" * (MAX_ANSWER_BYTES + 1))
    assert lane.parse_reply(huge) is None


def test_find_answer_scans_outbox(mailbox):
    (mailbox / "outbox" / "20260101-reply-a.md").write_text(
        "---\ntype: task\nstatus: done\n---\nnot a reply\n", encoding="utf-8"
    )
    (mailbox / "outbox" / "20260101-reply-b.md").write_text(_reply(), encoding="utf-8")
    (mailbox / "outbox" / "notes.txt").write_text(_reply(), encoding="utf-8")
    answer = lane.find_answer(mailbox, JOB_ID)
    assert answer is not None
    assert answer.file_name == "20260101-reply-b.md"
    assert lane.find_answer(mailbox, "hg-unknown") is None
    assert lane.find_answer(mailbox / "missing", JOB_ID) is None


# --- waiting / timeout ---------------------------------------------------------


def test_wait_for_answer_finds_existing_reply(mailbox):
    (mailbox / "outbox" / "r.md").write_text(_reply(), encoding="utf-8")
    answer = lane.wait_for_answer(mailbox, JOB_ID, timeout_s=10.0)
    assert answer is not None and answer.answer.startswith("def hello")


def test_wait_for_answer_timeout(mailbox):
    clock, sleep, _state = _fake_clock()
    answer = lane.wait_for_answer(
        mailbox, JOB_ID, timeout_s=12.0, poll_interval_s=5.0, sleep=sleep, clock=clock
    )
    assert answer is None


def test_wait_for_answer_picks_up_late_reply(mailbox):
    """The reply appears after two polls; the waiter must see it."""
    clock, sleep, state = _fake_clock()
    polls = {"n": 0}
    real_sleep = sleep

    def sleep_then_answer(seconds: float) -> None:
        polls["n"] += 1
        real_sleep(seconds)
        if polls["n"] == 2:
            (mailbox / "outbox" / "late.md").write_text(_reply(), encoding="utf-8")

    answer = lane.wait_for_answer(
        mailbox, JOB_ID, timeout_s=60.0, poll_interval_s=5.0, sleep=sleep_then_answer,
        clock=clock,
    )
    assert answer is not None and polls["n"] == 2 and state["t"] < 1000.0 + 60.0


def test_wait_for_answer_zero_timeout_is_single_check(mailbox):
    clock, sleep, state = _fake_clock()
    assert lane.wait_for_answer(
        mailbox, JOB_ID, timeout_s=0.0, sleep=sleep, clock=clock
    ) is None
    assert state["t"] == 1000.0  # no sleep happened


def test_wait_for_answer_rejects_bad_job_id(mailbox):
    with pytest.raises(lane.LaneError):
        lane.wait_for_answer(mailbox, "../evil", timeout_s=1.0)


# --- run_prompt: home-gpu path and fallback -----------------------------------


def test_run_prompt_home_gpu_answer(enabled, mailbox, no_git):
    (mailbox / "outbox" / "r.md").write_text(_reply(), encoding="utf-8")
    runner_calls = []

    def runner(*_args, **_kwargs):  # pragma: no cover - must not run
        runner_calls.append(1)
        raise AssertionError("fallback must not run when home-gpu answers")

    result = lane.run_prompt(
        "code_draft", PAYLOAD, mailbox_dir=mailbox, wait_s=30.0, runner=runner,
        job_id=JOB_ID,
    )
    assert result.host == lane.HOST_HOME_GPU
    assert result.answer == "def hello(): return 'hi'"
    assert result.model == "ornith-1.5-9b"
    assert result.job_id == JOB_ID
    assert result.timed_out is False
    assert runner_calls == []
    # the job file went to the inbox addressed to home-gpu
    inbox_files = list((mailbox / "inbox").iterdir())
    assert len(inbox_files) == 1
    assert routing.is_for_nexus(inbox_files[0]) is False


def test_run_prompt_timeout_falls_back_to_vm(enabled, mailbox, no_git):
    clock, sleep, _state = _fake_clock()
    result = lane.run_prompt(
        "review_draft", PAYLOAD, mailbox_dir=mailbox, wait_s=10.0, poll_interval_s=5.0,
        runner=lambda prompt, **_kw: f"local answer to: {prompt}",
        sleep=sleep, clock=clock,
    )
    assert result.host == lane.HOST_VM
    assert result.answer == "local answer to: Draft a hello-world function."
    assert result.timed_out is True
    assert result.job_id is not None  # the submitted job that timed out


def test_run_prompt_home_gpu_off_falls_back_without_mailbox(monkeypatch, mailbox):
    monkeypatch.delenv("NEXUS_HOME_GPU", raising=False)
    runner_calls = []

    def runner(prompt, *, system, max_tokens, timeout_s):
        runner_calls.append((prompt, system, max_tokens, timeout_s))
        return "vm draft"

    result = lane.run_prompt(
        "code_draft", {"prompt": "p", "system": "s", "max_tokens": 64},
        mailbox_dir=mailbox, runner=runner,
    )
    assert result.host == lane.HOST_VM
    assert result.answer == "vm draft"
    assert result.timed_out is False
    assert result.job_id is None
    assert runner_calls == [("p", "s", 64, lane.lane_local_timeout_s())]
    assert list((mailbox / "inbox").iterdir()) == []  # nothing written


def test_run_prompt_pc_off_falls_back_immediately(enabled, mailbox, no_git):
    """With a db whose PC counts as off, no mailbox file is written and the
    local model runs at once (no waiting)."""
    db = sqlite3.connect(":memory:")
    _ensure_schema(db)
    old = "2020-01-01T00:00:00Z"
    db.execute(
        "INSERT INTO home_gpu_jobs (job_id, kind, status, submitted_at, deadline, input_sha256)"
        " VALUES ('hg-old', 'code_draft', 'queued', ?, '2020-01-02T00:00:00Z', 'x')",
        (old,),
    )
    db.commit()
    clock, sleep, state = _fake_clock()
    result = lane.run_prompt(
        "code_draft", {"prompt": "p"}, mailbox_dir=mailbox, db=db,
        runner=lambda prompt, **_kw: "vm draft", sleep=sleep, clock=clock,
        now=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    assert result.host == lane.HOST_VM
    assert result.timed_out is False
    assert state["t"] == 1000.0  # no waiting happened
    assert list((mailbox / "inbox").iterdir()) == []
    db.close()


def test_run_prompt_rejects_bad_kind_and_payload(mailbox):
    with pytest.raises(lane.LaneError):
        lane.run_prompt("hunk_replay", {"prompt": "p"}, mailbox_dir=mailbox)
    with pytest.raises(lane.LaneError):
        lane.run_prompt("code_draft", {"prompt": "  "}, mailbox_dir=mailbox)
    with pytest.raises(lane.LaneError):
        lane.run_prompt("code_draft", ["not", "a", "dict"], mailbox_dir=mailbox)


def test_run_local_wraps_failures(monkeypatch):
    monkeypatch.delenv("NEXUS_HOME_GPU", raising=False)

    def boom(*_args, **_kwargs):
        raise RuntimeError("server down")

    with pytest.raises(lane.LocalFallbackError, match="server down"):
        lane.run_local("p", runner=boom)


@pytest.mark.parametrize("reply", [
    _reply().replace("status: done", "status: failed"),
    _reply().replace("status: done", "status: running"),
    _reply(answer=""), _reply(answer=" \t "),
])
def test_unusable_reply_falls_back(reply, mailbox, enabled, no_git):
    assert lane.parse_reply(reply) is None
    (mailbox / "outbox/r.md").write_text(reply)
    result = lane.run_prompt("review_draft", PAYLOAD, mailbox_dir=mailbox,
                             job_id=JOB_ID, wait_s=0, runner=lambda *a, **k: "local")
    assert result.host == lane.HOST_VM and result.timed_out


@pytest.mark.parametrize("target, name, error", [
    (lane.home_gpu_fallback, "pc_is_off", sqlite3.OperationalError("locked")),
    (home_gpu_jobs, "submit_job", home_gpu_jobs.HomeGpuJobError("offline")),
    (mailbox_core, "_atomic_write", OSError("disk full")),
    (lane, "find_answer", PermissionError("outbox")),
])
def test_operational_failure(target, name, error, mailbox, enabled, no_git, monkeypatch):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(target, name, fail)
    calls = []
    result = lane.run_prompt(
        "review_draft", PAYLOAD, mailbox_dir=mailbox, job_id=JOB_ID,
        db=object() if name == "pc_is_off" else None,
        runner=lambda prompt, **kw: calls.append(prompt) or "local",
    )
    assert calls == [PAYLOAD["prompt"]]
    assert result.host == lane.HOST_VM and not result.timed_out
    assert result.job_id == (None if name == "pc_is_off" else JOB_ID)


@pytest.mark.parametrize("options", [
    {"deadline_s": 0}, {"job_id": "../bad"}, {"wait_s": float("nan")},
    {"poll_interval_s": 0}, {"commit": "false"},
])
def test_validation_never_falls_back(options, enabled, mailbox, no_git):
    with pytest.raises(lane.LaneError):
        lane.run_prompt("review_draft", PAYLOAD, mailbox_dir=mailbox,
                        runner=lambda *a, **k: pytest.fail("unexpected VM"), **options)
    assert not list((mailbox / "inbox").iterdir())


def test_unsafe_prompt_never_published_or_run(enabled, mailbox, no_git):
    with pytest.raises(home_gpu_jobs.PayloadRejected):
        lane.run_prompt("code_draft", {"prompt": "../private"}, mailbox_dir=mailbox,
                        runner=lambda *a, **k: pytest.fail("unexpected VM"))
    assert not list((mailbox / "inbox").iterdir())


@pytest.mark.parametrize("failure", ["commit", "push", "crash"])
def test_retry_partial_publish(failure, enabled, mailbox, no_git, monkeypatch):
    from types import SimpleNamespace

    commits = []

    def commit(*args):
        commits.append(args)
        if len(commits) == 1 and failure == "crash":
            raise SystemExit
        return len(commits) > 1 or failure != "commit"

    monkeypatch.setattr(mailbox_core, "git_add_and_commit", commit)
    monkeypatch.setattr(mailbox_core, "git_push", lambda repo: failure != "push")
    opts = dict(mailbox_dir=mailbox, runner=lambda *a, **k: "vm", wait_s=0)
    if failure == "crash":
        with pytest.raises(SystemExit):
            lane.run_prompt("code_draft", PAYLOAD, job_id=JOB_ID, **opts)
        job_id = JOB_ID
    else:
        first = lane.run_prompt("code_draft", PAYLOAD, **opts)
        assert first.host == lane.HOST_VM and not first.timed_out
        job_id = first.job_id
    path = mailbox / "inbox" / f"{job_id}.md"
    original = path.read_bytes()
    monkeypatch.setattr(mailbox_core, "_git", lambda *a: SimpleNamespace(
        stdout="" if failure == "push" else "?? inbox/job.md"))
    monkeypatch.setattr(mailbox_core, "git_push", lambda repo: True)
    (mailbox / "outbox/r.md").write_text(_reply(job_id))
    retry = lane.run_prompt("code_draft", PAYLOAD, job_id=job_id, deadline_s=20, **opts)
    assert retry.host == lane.HOST_HOME_GPU
    assert len(commits) == (1 if failure == "push" else 2)
    with pytest.raises(lane.LaneError):
        lane.run_prompt("code_draft", {"prompt": "different"}, job_id=job_id, **opts)
    assert list(path.parent.iterdir()) == [path]
    assert path.read_bytes() == original


@pytest.mark.asyncio
async def test_async_review_cancel_and_resume(enabled, mailbox, no_git, monkeypatch):
    loop = asyncio.get_running_loop()
    scanned = asyncio.Event()
    real_find = lane.find_answer

    def scan(*args):
        answer = real_find(*args)
        loop.call_soon_threadsafe(scanned.set)
        return answer

    monkeypatch.setattr(lane, "find_answer", scan)
    opts = dict(mailbox_dir=mailbox, job_id=JOB_ID, commit=False, wait_s=2,
                runner=lambda *a, **k: pytest.fail("unexpected VM"))
    task = asyncio.create_task(lane.async_run_prompt("review_draft", PAYLOAD, **opts))
    await asyncio.wait_for(scanned.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    scanned.clear()
    task = asyncio.create_task(lane.async_run_prompt(
        "review_draft", PAYLOAD, poll_interval_s=0.01, **opts))
    await asyncio.wait_for(scanned.wait(), 1)
    (mailbox / "outbox/r.md").write_text(_reply())
    result = await task
    assert result.host == lane.HOST_HOME_GPU and result.job_id == JOB_ID
    assert len(list((mailbox / "inbox").iterdir())) == 1


@pytest.mark.asyncio
async def test_async_default_vm_fallback(mailbox, monkeypatch):
    from modules.llama_cpp_client import LlamaCppClient

    async def complete(self, prompt, **kwargs):
        await asyncio.sleep(0)
        return "reviewed " + prompt

    monkeypatch.delenv("NEXUS_HOME_GPU", raising=False)
    monkeypatch.setattr(LlamaCppClient, "complete", complete)
    result = await lane.async_run_prompt("review_draft", PAYLOAD, mailbox_dir=mailbox)
    assert result.host == lane.HOST_VM
    assert result.answer == "reviewed " + PAYLOAD["prompt"]


@pytest.mark.asyncio
async def test_concurrent_duplicate_writes_once(enabled, mailbox, no_git, monkeypatch):
    writes = []
    write = mailbox_core._atomic_write

    def record(path, content):
        writes.append(path)
        write(path, content)

    monkeypatch.setattr(mailbox_core, "_atomic_write", record)
    (mailbox / "outbox/r.md").write_text(_reply())
    results = await asyncio.gather(*(
        lane.async_run_prompt("code_draft", PAYLOAD, mailbox_dir=mailbox,
                              job_id=JOB_ID, commit=False, wait_s=0)
        for _ in range(2)
    ))
    assert all(result.host == lane.HOST_HOME_GPU for result in results)
    assert writes == [mailbox / "inbox" / f"{JOB_ID}.md"]


# --- runs twice / interrupted / fails halfway ---------------------------------


@pytest.mark.asyncio
async def test_sync_entry_points_refuse_running_loop(mailbox):
    """Sync wrappers inside a loop raise LaneError instead of asyncio.run's
    RuntimeError, and never run the VM model."""
    with pytest.raises(lane.LaneError, match="running event loop"):
        lane.run_prompt("review_draft", PAYLOAD, mailbox_dir=mailbox,
                        runner=lambda *a, **k: pytest.fail("unexpected VM"))
    with pytest.raises(lane.LaneError, match="running event loop"):
        lane.run_local("p", runner=lambda *a, **k: pytest.fail("unexpected VM"))


def test_rerun_after_answer_returns_it_without_waiting(enabled, mailbox, no_git):
    """A second run of an answered job returns the stored answer at once, even
    when the PC already consumed the inbox file (the job file is rewritten
    byte-identically under the same id; the first scan finds the answer)."""
    clock, sleep, state = _fake_clock()
    (mailbox / "outbox" / "r.md").write_text(_reply(), encoding="utf-8")
    opts = dict(mailbox_dir=mailbox, job_id=JOB_ID, wait_s=60, sleep=sleep, clock=clock,
                now=datetime(2026, 1, 1, tzinfo=timezone.utc),
                runner=lambda *a, **k: pytest.fail("unexpected VM"))
    first = lane.run_prompt("code_draft", PAYLOAD, **opts)
    path = mailbox / "inbox" / f"{JOB_ID}.md"
    original = path.read_bytes()
    path.unlink()  # consumed by the PC
    second = lane.run_prompt("code_draft", PAYLOAD, **opts)
    assert first == second and second.host == lane.HOST_HOME_GPU
    assert state["t"] == 1000.0  # never waited
    assert path.read_bytes() == original


def _committed(monkeypatch):
    """git status of the job file is clean: the first run committed it."""
    from types import SimpleNamespace

    monkeypatch.setattr(mailbox_core, "_git", lambda *a: SimpleNamespace(stdout=""))


def test_late_reply_after_timeout_is_used_on_retry(enabled, mailbox, no_git, monkeypatch):
    """A timeout falls back to the VM; the job stays queued, so a retry with
    the same job_id picks up the late home-GPU answer without a second file."""
    first = lane.run_prompt("review_draft", PAYLOAD, mailbox_dir=mailbox, job_id=JOB_ID,
                            wait_s=0, runner=lambda *a, **k: "vm")
    assert first.host == lane.HOST_VM and first.timed_out
    _committed(monkeypatch)
    (mailbox / "outbox" / "late.md").write_text(_reply(), encoding="utf-8")
    retry = lane.run_prompt("review_draft", PAYLOAD, mailbox_dir=mailbox, job_id=JOB_ID,
                            wait_s=0, runner=lambda *a, **k: pytest.fail("unexpected VM"))
    assert retry.host == lane.HOST_HOME_GPU
    assert len(list((mailbox / "inbox").iterdir())) == 1


def test_failed_fallback_after_timeout_keeps_job_for_retry(enabled, mailbox, no_git,
                                                         monkeypatch):
    def boom(*_a, **_k):
        raise ConnectionError("llama down")

    with pytest.raises(lane.LocalFallbackError, match="llama down"):
        lane.run_prompt("review_draft", PAYLOAD, mailbox_dir=mailbox, job_id=JOB_ID,
                        wait_s=0, runner=boom)
    path = mailbox / "inbox" / f"{JOB_ID}.md"
    assert path.is_file()
    _committed(monkeypatch)
    (mailbox / "outbox" / "r.md").write_text(_reply(), encoding="utf-8")
    retry = lane.run_prompt("review_draft", PAYLOAD, mailbox_dir=mailbox, job_id=JOB_ID,
                            wait_s=0, runner=boom)
    assert retry.host == lane.HOST_HOME_GPU


@pytest.mark.parametrize("garbage", ["", "no front matter", "---\ntype: batch_job\n---\n{}\n"])
def test_corrupt_existing_inbox_file_falls_back_untouched(garbage, enabled, mailbox, no_git):
    """A damaged inbox file under our job_id is an operational failure: the VM
    answers and the file is left for a human, never overwritten."""
    path = mailbox / "inbox" / f"{JOB_ID}.md"
    path.write_text(garbage, encoding="utf-8")
    result = lane.run_prompt("code_draft", PAYLOAD, mailbox_dir=mailbox, job_id=JOB_ID,
                             wait_s=0, runner=lambda *a, **k: "vm")
    assert result.host == lane.HOST_VM and not result.timed_out
    assert path.read_text(encoding="utf-8") == garbage
