"""Local batch-queue client for the home-GPU lane (#1070).

A thin local helper for pending *draft generation* (``code_draft``) and
*review* (``review_draft``) prompts: it serializes the prompt into a
``batch_job`` mailbox message addressed ``to: home-gpu`` (the exact format of
``modules.home_gpu.jobs.submit_job``), waits for the answer the PC's worker
writes into the mailbox ``outbox/`` and parses it back. When home-gpu is off -
``NEXUS_HOME_GPU`` unset, the mailbox working copy missing, the PC counting as
off, or no answer arriving within the wait budget - it falls back to running the
same prompt on the VM's local model (``modules.llama_cpp_client``), so a draft
or review never blocks on the PC.

The lane is a *client* of the existing machinery, not a replacement:
submission reuses :func:`modules.home_gpu.jobs.submit_job` (payload checks,
atomic write, optional commit/push) and reply parsing follows the
``mailbox_client`` reply contract of :mod:`modules.home_gpu.collect`
(``reply_to`` + ``status``/``model`` + numeric metrics, answer capped at
``MAX_ANSWER_BYTES``).

Besides the waiting :func:`run_prompt` / :func:`async_run_prompt`,
:func:`submit_job` publishes a job and returns its id at once, without waiting
or falling back (#1138): the local-draft refusal path queues the draft prompt
on the PC and collects the answer on a later tick via :func:`find_answer`.

Environment variables:

- ``NEXUS_HOME_GPU_LANE_WAIT_S`` (default 300): how long :func:`run_prompt`
  waits for an outbox answer before falling back to the VM local model.
- ``NEXUS_HOME_GPU_LANE_POLL_S`` (default 5): outbox poll interval while waiting.
- ``NEXUS_HOME_GPU_LANE_LOCAL_TIMEOUT_S`` (default 600): timeout of one local
  model call in the fallback.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from modules.home_gpu import fallback as home_gpu_fallback
from modules.home_gpu import jobs as home_gpu_jobs
from modules.home_gpu.collect import MAX_ANSWER_BYTES
from modules.mailbox import core as mailbox_core

logger = logging.getLogger(__name__)

#: The lane only handles local draft generation and review prompts; the batch
#: kinds (``hunk_replay``, ``bakeoff_prompt``) stay with the queue worker.
LANE_KINDS = frozenset({"code_draft", "review_draft"})

#: Host labels, matching ``local_shadow_replay_hunks.HOST_*``.
HOST_HOME_GPU = "home-gpu"
HOST_VM = "vm"

ENV_WAIT_S = "NEXUS_HOME_GPU_LANE_WAIT_S"
ENV_POLL_S = "NEXUS_HOME_GPU_LANE_POLL_S"
ENV_LOCAL_TIMEOUT_S = "NEXUS_HOME_GPU_LANE_LOCAL_TIMEOUT_S"
DEFAULT_WAIT_S = 300.0
DEFAULT_POLL_S = 5.0
DEFAULT_LOCAL_TIMEOUT_S = 600.0
DEFAULT_MAX_TOKENS = 1024

#: Job ids are ``hg-<timestamp>-<hex>``; anything else in ``reply_to`` cannot
#: name one of our jobs and is never matched (same rule as the collector).
_JOB_ID = re.compile(r"[A-Za-z0-9-]+\Z")


class LaneError(Exception):
    """The batch lane could not run the prompt."""


class LocalFallbackError(LaneError):
    """The VM local model fallback failed."""


@dataclass(frozen=True)
class LaneAnswer:
    """One parsed home-GPU reply from the mailbox outbox."""

    job_id: str
    answer: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    file_name: str = ""


@dataclass(frozen=True)
class LaneResult:
    """Outcome of :func:`run_prompt`: an answer from the home GPU or the VM."""

    kind: str
    host: str  # HOST_HOME_GPU or HOST_VM
    answer: str
    prompt: str
    job_id: str | None
    model: str | None
    timed_out: bool


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; using %g", name, raw, default)
        return default
    return value if math.isfinite(value) and value >= minimum else default


def lane_wait_s() -> float:
    """Seconds :func:`run_prompt` waits for an outbox answer before falling back."""
    return _env_float(ENV_WAIT_S, DEFAULT_WAIT_S)


def lane_poll_s() -> float:
    """Outbox poll interval while waiting for an answer."""
    return _env_float(ENV_POLL_S, DEFAULT_POLL_S, minimum=0.001)


def lane_local_timeout_s() -> float:
    """Timeout of one VM local model call in the fallback."""
    return _env_float(ENV_LOCAL_TIMEOUT_S, DEFAULT_LOCAL_TIMEOUT_S, minimum=1.0)


def serialize_message(
    kind: str,
    payload: Any,
    *,
    job_id: str,
    deadline: str,
    input_sha256: str,
) -> str:
    """The deterministic ``batch_job`` mailbox message for *payload*.

    Byte-identical to the file :func:`modules.home_gpu.jobs.submit_job` writes
    for the same inputs: ``to: home-gpu`` so Nexus' own mailbox processor
    leaves it alone, and the payload as deterministic JSON (sorted keys,
    2-space indent) after all public-data checks - a rejected payload raises
    ``PayloadRejected`` and nothing is serialized.
    """
    body = home_gpu_jobs.payload_body(payload)
    return (
        "---\n"
        f"type: {home_gpu_jobs.JOB_TYPE}\n"
        f"to: {home_gpu_jobs.RECIPIENT}\n"
        f"created_by: {home_gpu_jobs.CREATED_BY}\n"
        f"job_id: {job_id}\n"
        f"kind: {kind}\n"
        f"deadline: {deadline}\n"
        f"input_sha256: {input_sha256}\n"
        "---\n"
        f"{body}\n"
    )


def parse_reply(text: str, *, job_id: str | None = None) -> LaneAnswer | None:
    """Parse one outbox file text into a :class:`LaneAnswer`.

    Returns ``None`` for anything that is not a usable home-GPU reply: no
    front matter, no ``reply_to`` (``in_reply_to`` is not used), a malformed
    job id, a different job than *job_id*, unfinished status, missing model or empty body,
    non-numeric metrics, or an answer over ``MAX_ANSWER_BYTES``.
    """
    try:
        meta, body = mailbox_core.parse_front_matter(text)
    except ValueError:
        return None
    reply_to = (meta.get("reply_to") or "").strip()
    if not reply_to or _JOB_ID.fullmatch(reply_to) is None:
        return None
    if job_id is not None and reply_to != job_id:
        return None
    if meta.get("status") != "done" or not meta.get("model") or not body.strip():
        return None
    try:
        prompt_tokens = int(meta["prompt_tokens"])
        completion_tokens = int(meta["completion_tokens"])
        seconds = float(meta["seconds"])
    except (KeyError, TypeError, ValueError):
        return None
    if prompt_tokens < 0 or completion_tokens < 0:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    if len(body.encode("utf-8")) > MAX_ANSWER_BYTES:
        return None
    return LaneAnswer(
        job_id=reply_to,
        answer=body,
        model=meta["model"],
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        seconds=seconds,
    )


def find_answer(mailbox_dir: Path | str, job_id: str) -> LaneAnswer | None:
    """The first valid outbox reply answering *job_id*, or ``None``.

    Scans ``<mailbox_dir>/outbox/*.md`` oldest-name-first, skipping symlinks,
    non-Markdown files and unreadable files.
    """
    outbox = Path(mailbox_dir) / "outbox"
    if not outbox.is_dir():
        return None
    for path in sorted(outbox.iterdir()):
        if path.suffix != ".md" or path.is_symlink() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        answer = parse_reply(text, job_id=job_id)
        if answer is not None:
            return LaneAnswer(
                job_id=answer.job_id,
                answer=answer.answer,
                model=answer.model,
                prompt_tokens=answer.prompt_tokens,
                completion_tokens=answer.completion_tokens,
                seconds=answer.seconds,
                file_name=path.name,
            )
    return None


def wait_for_answer(
    mailbox_dir: Path | str,
    job_id: str,
    *,
    timeout_s: float,
    poll_interval_s: float = DEFAULT_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> LaneAnswer | None:
    """Poll the outbox for an answer to *job_id* until *timeout_s* elapses.

    Returns the answer, or ``None`` on timeout. The outbox is checked once
    before any sleeping, so ``timeout_s == 0`` is a single non-blocking
    check. *sleep* and *clock* are injectable for tests.
    """
    _validate_wait(job_id, timeout_s, poll_interval_s)
    end = clock() + timeout_s
    while True:
        answer = find_answer(mailbox_dir, job_id)
        remaining = end - clock()
        if answer is not None or remaining <= 0:
            return answer
        sleep(min(poll_interval_s, remaining))


def _validate_job_id(job_id: str) -> None:
    if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
        raise LaneError("invalid job_id")


def _validate_wait(job_id: str, timeout: float, interval: float) -> None:
    _validate_job_id(job_id)
    for value in (timeout, interval):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise LaneError("wait and poll interval must be finite numbers")
    if timeout < 0 or interval <= 0:
        raise LaneError("wait must be non-negative and poll interval positive")


async def _wait(repo, job_id, timeout, interval, sleep, clock) -> LaneAnswer | None:
    _validate_wait(job_id, timeout, interval)
    end = clock() + timeout
    while True:
        answer = await asyncio.to_thread(find_answer, repo, job_id)
        remaining = end - clock()
        if answer is not None or remaining <= 0:
            return answer
        delay = min(interval, remaining)
        if sleep is None:
            await asyncio.sleep(delay)
        else:
            await asyncio.to_thread(sleep, delay)


async def _default_local_runner(
    prompt: str, *, system: str, max_tokens: int, timeout_s: float
) -> str:
    """Run *prompt* on the VM's local model via ``LlamaCppClient``."""
    from modules.llama_cpp_client import LlamaCppClient

    client = LlamaCppClient(timeout=timeout_s)
    return await client.complete(prompt, system=system, temperature=0.0, max_tokens=max_tokens)


def run_local(
    prompt: str,
    *,
    system: str = "",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    runner: Callable[..., str] | None = None,
    timeout_s: float | None = None,
) -> str:
    """The VM local model fallback: run *prompt* locally and return the text.

    *runner* (injectable for tests) is called as
    ``runner(prompt, system=..., max_tokens=..., timeout_s=...)``; the default
    runner uses :class:`modules.llama_cpp_client.LlamaCppClient` against
    ``LOCAL_MODEL_URL``. Any failure is wrapped in :class:`LocalFallbackError`.
    """
    return asyncio.run(_async_local(prompt, system, max_tokens, runner, timeout_s))


async def _async_local(prompt, system, max_tokens, runner, timeout_s=None) -> str:
    if timeout_s is None:
        timeout_s = lane_local_timeout_s()
    try:
        if runner is None:
            return await _default_local_runner(
                prompt, system=system, max_tokens=max_tokens, timeout_s=timeout_s
            )
        return str(await asyncio.to_thread(
            runner, prompt, system=system, max_tokens=max_tokens, timeout_s=timeout_s
        ))
    except LocalFallbackError:
        raise
    except Exception as exc:
        raise LocalFallbackError(
            f"VM local model fallback failed ({type(exc).__name__}): {exc}"
        ) from exc


def _unpack_payload(payload: Any) -> tuple[str, str, int]:
    """(prompt, system, max_tokens) of a lane payload; raises ``LaneError``."""
    if not isinstance(payload, dict):
        raise LaneError(f"lane payload must be a dict, got {type(payload).__name__}")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise LaneError("lane payload needs a non-empty string 'prompt'")
    system = payload.get("system", "")
    if not isinstance(system, str):
        raise LaneError("lane payload 'system' must be a string")
    max_tokens = payload.get("max_tokens", DEFAULT_MAX_TOKENS)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise LaneError(f"lane payload 'max_tokens' must be a positive int, got {max_tokens!r}")
    return prompt, system, max_tokens


# The mailbox Git index is shared by concurrent reviews. Keep the existence
# check, atomic write and publication together, without locking during polling.
_publish_lock = threading.Lock()


def _publish(repo, kind, payload, deadline_s, commit, job_id, now) -> bool:
    with _publish_lock:
        return _publish_locked(repo, kind, payload, deadline_s, commit, job_id, now)


def _publish_locked(repo, kind, payload, deadline_s, commit, job_id, now) -> bool:
    """Retry the exact original file after a crash, including its deadline."""
    path = repo / "inbox" / f"{job_id}.md"
    if path.is_symlink():
        raise LaneError("unsafe inbox path")
    if path.exists():
        original = path.read_text(encoding="utf-8")
        meta, _ = mailbox_core.parse_front_matter(original)
        digest = hashlib.sha256(home_gpu_jobs.payload_body(payload).encode()).hexdigest()
        expected = serialize_message(
            kind, payload, job_id=job_id, deadline=meta["deadline"], input_sha256=digest
        )
        if original != expected:
            raise LaneError("job_id already belongs to a different request")
        if not commit:
            return True
        # A previous commit may have succeeded before push failed. Avoid
        # treating an empty commit as a failed retry.
        status = mailbox_core._git(["status", "--porcelain", "--", str(path.relative_to(repo))], repo)
        if status.stdout.strip():
            message = f"home-gpu: submit {kind} job [{job_id}]"
            if not mailbox_core.git_add_and_commit(repo, [path], message):
                return False
        return mailbox_core.git_push(repo)

    submitted = home_gpu_jobs.submit_job(
        kind, payload, deadline_s, mailbox_dir=repo, commit=commit, job_id=job_id, now=now,
    )
    return not commit or submitted.pushed


def submit_job(
    kind: str,
    payload: Any,
    *,
    mailbox_dir: Path | str,
    deadline_s: int = home_gpu_jobs.DEFAULT_DEADLINE_S,
    commit: bool = True,
    job_id: str | None = None,
    now: datetime | None = None,
) -> str:
    """Publish one lane job into the mailbox inbox and return its job id.

    The submit-only counterpart of :func:`run_prompt` (#1138): the job is
    written through the same ``_publish`` machinery (payload checks, atomic
    write, optional commit/push, crash-safe retry under the same job id), but
    nothing waits for an answer and no VM local fallback runs - the caller
    collects the answer later via :func:`find_answer`. Every check runs before
    anything is written; a rejected payload, a disabled flag or a missing
    mailbox working copy raises and leaves the mailbox untouched.
    """
    if not isinstance(kind, str) or kind not in LANE_KINDS:
        raise LaneError(
            f"lane kind must be one of {', '.join(sorted(LANE_KINDS))}, got {kind!r}"
        )
    _unpack_payload(payload)
    if isinstance(deadline_s, bool) or not isinstance(deadline_s, int) or deadline_s <= 0:
        raise LaneError("deadline_s must be a positive integer")
    if now is None:
        now = datetime.now(timezone.utc)
    if not isinstance(now, datetime):
        raise LaneError("now must be a datetime")
    try:
        now + timedelta(seconds=deadline_s)
    except OverflowError as exc:
        raise LaneError("deadline out of range") from exc
    if not isinstance(commit, bool):
        raise LaneError("commit must be a boolean")
    repo = Path(mailbox_dir)
    if job_id is None:
        job_id = home_gpu_jobs._new_job_id(now)
    _validate_job_id(job_id)
    home_gpu_jobs.check_payload(payload)
    if not home_gpu_jobs.home_gpu_enabled():
        raise LaneError(f"{home_gpu_jobs.ENV_FLAG}=1 is not set; home-GPU jobs are off")
    if not repo.is_dir():
        raise LaneError(f"mailbox working copy not found: {repo}")
    if not _publish(repo, kind, payload, deadline_s, commit, job_id, now):
        raise LaneError(f"job {job_id} was written but the mailbox commit/push failed")
    return job_id


def run_prompt(
    kind: str,
    payload: Any,
    *,
    mailbox_dir: Path | str,
    wait_s: float | None = None,
    poll_interval_s: float | None = None,
    deadline_s: int = home_gpu_jobs.DEFAULT_DEADLINE_S,
    db: Any = None,
    commit: bool = True,
    runner: Callable[..., str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    now: datetime | None = None,
    job_id: str | None = None,
) -> LaneResult:
    """Synchronous entry point.

    Raises :class:`LaneError` when called from a running event loop - await
    :func:`async_run_prompt` there instead of letting ``asyncio.run`` fail.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise LaneError(
            "run_prompt cannot be called from a running event loop; "
            "await async_run_prompt instead"
        )
    return asyncio.run(async_run_prompt(
        kind, payload, mailbox_dir=mailbox_dir, wait_s=wait_s,
        poll_interval_s=poll_interval_s, deadline_s=deadline_s, db=db, commit=commit,
        runner=runner, sleep=sleep, clock=clock, now=now, job_id=job_id,
    ))


async def async_run_prompt(
    kind: str,
    payload: Any,
    *,
    mailbox_dir: Path | str,
    wait_s: float | None = None,
    poll_interval_s: float | None = None,
    deadline_s: int = home_gpu_jobs.DEFAULT_DEADLINE_S,
    db: Any = None,
    commit: bool = True,
    runner: Callable[..., str] | None = None,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    now: datetime | None = None,
    job_id: str | None = None,
    on_fallback: Callable[[str, str | None], Awaitable[str]] | None = None,
) -> LaneResult:
    """Run one draft/review prompt through the home-GPU lane, with VM fallback.

    When home-gpu is on (``NEXUS_HOME_GPU=1``, the mailbox working copy exists
    and - when *db* is given - the PC does not count as off) the prompt is
    submitted as a ``batch_job`` addressed ``to: home-gpu`` and the outbox is
    polled for the answer for up to *wait_s* seconds. Any other case - home-gpu
    off, the PC off, or a timeout - falls back to the VM local model at once.

    Supply a persistent, unique job_id to resume after cancellation or a crash.
    The optional on_fallback(reason, attempted_job_id) supplies the VM answer
    once outside the mailbox exception handler, so local errors propagate.

    Publication already in progress may finish after cancellation. Reusing the
    ID preserves the existing inbox file and rejects conflicting prompts.

    Returns a :class:`LaneResult` with ``host`` ``home-gpu`` or ``vm``;
    ``timed_out`` is true when a job was submitted but no answer arrived in
    time. A failing local fallback raises :class:`LocalFallbackError`.
    """
    if not isinstance(kind, str) or kind not in LANE_KINDS:
        raise LaneError(
            f"lane kind must be one of {', '.join(sorted(LANE_KINDS))}, got {kind!r}"
        )
    prompt, system, max_tokens = _unpack_payload(payload)
    if wait_s is None:
        wait_s = lane_wait_s()
    if poll_interval_s is None:
        poll_interval_s = lane_poll_s()
    if now is None:
        now = datetime.now(timezone.utc)

    # Supply a stable job_id before starting for crash recovery. Even if
    # publication fails halfway, the VM result carries the attempted ID.
    repo = Path(mailbox_dir)
    if isinstance(deadline_s, bool) or not isinstance(deadline_s, int) or deadline_s <= 0:
        raise LaneError("deadline_s must be a positive integer")
    if not isinstance(now, datetime):
        raise LaneError("now must be a datetime")
    try:
        now + timedelta(seconds=deadline_s)
    except OverflowError as exc:
        raise LaneError("deadline out of range") from exc
    if not isinstance(commit, bool):
        raise LaneError("commit must be a boolean")
    if job_id is None:
        job_id = home_gpu_jobs._new_job_id(now)
    _validate_wait(job_id, wait_s, poll_interval_s)
    home_gpu_jobs.check_payload(payload)

    reason = "unavailable"
    attempted = None
    timed_out = False
    try:
        # Keep caller-owned SQLite connections on their creating thread.
        if (home_gpu_jobs.home_gpu_enabled() and await asyncio.to_thread(repo.is_dir)
                and (db is None or not home_gpu_fallback.pc_is_off(db, now))):
            reason = "publication_failed"
            attempted = job_id
            published = await asyncio.to_thread(
                _publish, repo, kind, payload, deadline_s, commit, job_id, now
            )
            if published:
                reason = "poll_failed"
                answer = await _wait(repo, job_id, wait_s, poll_interval_s, sleep, clock)
                if answer is not None:
                    return LaneResult(kind, HOST_HOME_GPU, answer.answer, prompt,
                                      job_id, answer.model, False)
                reason = "timeout"
                timed_out = True
    except (LaneError, home_gpu_jobs.PayloadRejected):
        raise
    except Exception as exc:
        reason = f"{reason} ({type(exc).__name__})"

    if on_fallback is not None:
        text = await on_fallback(reason, attempted)
    else:
        logger.warning("home-gpu %s job_id=%s; routing to VM", reason, attempted)
        text = await _async_local(prompt, system, max_tokens, runner)
    return LaneResult(kind, HOST_VM, text, prompt, attempted, None, timed_out)
