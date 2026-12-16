"""Automated fallback and local simulation runner for the home-gpu batch lane (#1082).

When the home-gpu worker mailbox is unreachable or inactive, batch
review/draft jobs (``code_draft`` / ``review_draft`` - the
:class:`modules.home_gpu_batch_lane.LANE_KINDS` lane) must not block and must
never spend a paid API call. This module is the routing layer in front of the
lane client (:mod:`modules.home_gpu_batch_lane`):

* :func:`check_mailbox_health` detects the mailbox state: the feature flag
  (``NEXUS_HOME_GPU``), the presence of the mailbox working copy, and - when a
  database is given - whether the PC counts as off
  (:func:`modules.home_gpu.fallback.pc_is_off`). The result is a
  :class:`MailboxHealth` with a machine-readable ``reason``
  (``disabled`` / ``unreachable`` / ``inactive``) that is empty when healthy.

* :func:`async_route_job` / :func:`route_job` route one lane job. A healthy
  mailbox is delegated to the lane client unchanged (submit, wait, and the
  lane's own timeout fallback). Any unhealthy state is logged and the prompt
  is routed straight to the local VM model runner - no mailbox file is
  written and no waiting happens. The returned
  :class:`modules.home_gpu_batch_lane.LaneResult` has the same shape either
  way, so the failover is seamless for the caller.

* :func:`simulate_local` is the pure local simulation runner: it runs a lane
  prompt on the VM local model without touching the mailbox at all, for
  exercising the lane while home-gpu is offline.

Zero paid API calls: the only model path in this module is the VM's local
model (:class:`modules.llama_cpp_client.LlamaCppClient` against
``LOCAL_MODEL_URL``). Nothing here imports or constructs the paid Azure/OpenAI
client (:mod:`modules.agent_clients`); the failover path is local-only by
construction.

Environment variables (inherited from the lane client):

- ``NEXUS_HOME_GPU_LANE_WAIT_S``, ``NEXUS_HOME_GPU_LANE_POLL_S``,
  ``NEXUS_HOME_GPU_LANE_LOCAL_TIMEOUT_S`` - forwarded to the lane client.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import sqlite3
import threading
import time
import weakref
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from modules import home_gpu_batch_lane as lane
from modules.home_gpu import fallback as home_gpu_fallback
from modules.home_gpu import jobs as home_gpu_jobs

logger = logging.getLogger(__name__)

#: ``reason`` when ``NEXUS_HOME_GPU`` is not ``1``.
REASON_DISABLED = "disabled"
#: ``reason`` when the mailbox working copy is missing or not a directory.
REASON_UNREACHABLE = "unreachable"
#: ``reason`` when the PC counts as off (no answer within 24 h with older work).
REASON_INACTIVE = "inactive"


@dataclass(frozen=True)
class MailboxHealth:
    """The detected state of the home-gpu worker mailbox.

    ``reason`` is empty exactly when the mailbox is usable (``healthy``).
    """

    enabled: bool
    reachable: bool
    pc_off: bool
    reason: str

    @property
    def healthy(self) -> bool:
        return not self.reason


def check_mailbox_health(
    mailbox_dir: Path | str,
    *,
    db: Any = None,
    now: datetime | None = None,
) -> MailboxHealth:
    """Detect whether the home-gpu worker mailbox is usable right now.

    Checks, in order: the ``NEXUS_HOME_GPU`` flag, the existence of the
    mailbox working copy, and - only when *db* is given and the first two
    pass - :func:`modules.home_gpu.fallback.pc_is_off`. A database error
    during the PC-off probe counts as inactive (fail-safe: better a local run
    than a job stuck on a mailbox the PC is not answering).
    """
    path = Path(mailbox_dir)
    try:
        reachable = path.is_dir()
    except OSError:
        reachable = False
    enabled = home_gpu_jobs.home_gpu_enabled()
    pc_off = False
    if enabled and reachable and db is not None:
        try:
            pc_off = home_gpu_fallback.pc_is_off(db, now)
        except Exception as exc:  # noqa: BLE001 - fail-safe detection
            logger.warning(
                "home-gpu PC-off probe failed (%s: %s); treating the PC as off",
                type(exc).__name__, exc,
            )
            pc_off = True
    if not enabled:
        reason = REASON_DISABLED
    elif not reachable:
        reason = REASON_UNREACHABLE
    elif pc_off:
        reason = REASON_INACTIVE
    else:
        reason = ""
    health = MailboxHealth(
        enabled=enabled, reachable=reachable, pc_off=pc_off, reason=reason
    )
    if reason:
        logger.info("home-gpu mailbox health check: unhealthy (%s) dir=%s", reason, path)
    else:
        logger.debug("home-gpu mailbox health check: healthy dir=%s", path)
    return health


async def simulate_local(
    kind: str,
    payload: Any,
    *,
    runner: Callable[..., str] | None = None,
    timeout_s: float | None = None,
) -> lane.LaneResult:
    """Run one lane prompt purely on the local VM model (the simulation runner).

    Never touches the mailbox: no ``batch_job`` file, no waiting, no paid
    API call. *runner* is injectable for tests and called as
    ``runner(prompt, system=..., max_tokens=..., timeout_s=...)``; the default
    is the VM local model via :class:`modules.llama_cpp_client.LlamaCppClient`.
    A failing local model raises :class:`lane.LocalFallbackError`.
    """
    prompt, system, max_tokens = lane._unpack_payload(payload)
    if not isinstance(kind, str) or kind not in lane.LANE_KINDS:
        raise lane.LaneError(
            f"lane kind must be one of {', '.join(sorted(lane.LANE_KINDS))}, got {kind!r}"
        )
    home_gpu_jobs.check_payload(payload)
    logger.info("local simulation runner: %s job on the VM local model", kind)
    text = await lane._async_local(prompt, system, max_tokens, runner, timeout_s)
    return lane.LaneResult(kind, lane.HOST_VM, text, prompt, None, None, False)


# Keep receipts outside the mailbox. Commit the claim before inference so a
# crash between inference and saving the answer cannot trigger a second call.
_RECEIPTS = Path(__file__).resolve().parents[1] / "state" / "home_gpu_vm.db"
_locks = weakref.WeakValueDictionary()
_guard = threading.Lock()


def _receipt(key, digest, answer=None, *, check_only=False):
    """Check identity, atomically claim a VM attempt, or save its answer."""
    if check_only and not _RECEIPTS.exists():
        return
    _RECEIPTS.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(_RECEIPTS)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS vm_runs (
            mailbox TEXT, job_id TEXT, digest TEXT, answer TEXT,
            PRIMARY KEY(mailbox, job_id))""")
        if answer is not None:
            db.execute("UPDATE vm_runs SET answer=? WHERE mailbox=? AND job_id=? AND digest=?",
                       (answer, *key, digest))
            return
        if not check_only and db.execute("INSERT OR IGNORE INTO vm_runs VALUES (?, ?, ?, NULL)",
                      (*key, digest)).rowcount:
            return
        row = db.execute(
            "SELECT digest, answer FROM vm_runs WHERE mailbox=? AND job_id=?", key
        ).fetchone()
        if row is None:
            return
        previous, cached = row
        if previous != digest:
            raise lane.LaneError("job_id already belongs to a different request")
        if cached is None and not check_only:
            raise lane.LocalFallbackError(
                "VM attempt in progress or interrupted; verify before using a new job_id"
            )
        return cached


def _digest(kind, payload):
    return hashlib.sha256(
        (kind + "\n" + home_gpu_jobs.payload_body(payload)).encode()
    ).hexdigest()


async def _local_once(key, kind, payload, runner):
    digest = _digest(kind, payload)
    # Coalesce simultaneous callers across event loops without blocking a
    # loop or holding a SQLite transaction during the model call.
    with _guard:
        lock = _locks.setdefault(key, threading.Lock())
    while not lock.acquire(blocking=False):
        await asyncio.sleep(0.05)
    try:
        cached = await asyncio.to_thread(_receipt, key, digest)
        if cached is not None:
            return cached
        result = await simulate_local(kind, payload, runner=runner)
        await asyncio.to_thread(_receipt, key, digest, result.answer)
        return result.answer
    finally:
        lock.release()


async def async_route_job(
    kind: str,
    payload: Any,
    *,
    mailbox_dir: Path | str,
    db: Any = None,
    wait_s: float | None = None,
    poll_interval_s: float | None = None,
    deadline_s: int = home_gpu_jobs.DEFAULT_DEADLINE_S,
    commit: bool = True,
    runner: Callable[..., str] | None = None,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    now: datetime | None = None,
    job_id: str | None = None,
) -> lane.LaneResult:
    """Route one batch review/draft job, failing over to the local VM model.

    A healthy home-gpu mailbox is handled by the lane client
    (:func:`modules.home_gpu_batch_lane.async_run_prompt`): the job is
    submitted and the outbox awaited, with the lane's own timeout fallback.
    When the mailbox is unhealthy (``disabled`` / ``unreachable`` /
    ``inactive``) the failover is logged and the prompt runs on the local VM
    model at once - nothing is written to the mailbox and no time is spent
    waiting. The result is a :class:`lane.LaneResult` either way, with
    ``host`` ``home-gpu`` or ``vm``.

    Supply a stable job_id for retry protection. VM answers are retained in
    state/home_gpu_vm.db by mailbox and ID. An interrupted or failed attempt
    without a saved answer requires verification before retrying with a new ID.
    A retry may still finish publication and return a home-GPU answer.
    """
    if not isinstance(kind, str) or kind not in lane.LANE_KINDS:
        raise lane.LaneError(
            f"lane kind must be one of {', '.join(sorted(lane.LANE_KINDS))}, got {kind!r}"
        )
    prompt, _, _ = lane._unpack_payload(payload)
    home_gpu_jobs.check_payload(payload)
    payload = deepcopy(payload)
    repo = str(Path(mailbox_dir).absolute())
    if job_id is not None:
        lane._validate_job_id(job_id)

    async def fallback(reason, attempted):
        identity = attempted or job_id
        logger.warning(
            "home-gpu mailbox %s job_id=%s; routing %s job to the local VM model runner",
            reason, identity, kind,
        )
        if identity is None:
            return (await simulate_local(kind, payload, runner=runner)).answer
        key = (repo, identity)
        return await _local_once(key, kind, payload, runner)

    health = check_mailbox_health(mailbox_dir, db=db, now=now)
    if not health.healthy:
        text = await fallback(health.reason, None)
        return lane.LaneResult(kind, lane.HOST_VM, text, prompt, None, None, False)
    if job_id is not None:
        # A previous offline run may have no inbox file to protect its ID.
        await asyncio.to_thread(_receipt, (repo, job_id), _digest(kind, payload), check_only=True)
    return await lane.async_run_prompt(
        kind, payload, mailbox_dir=mailbox_dir, wait_s=wait_s,
        poll_interval_s=poll_interval_s, deadline_s=deadline_s, db=db,
        commit=commit, runner=runner, sleep=sleep, clock=clock, now=now,
        job_id=job_id, on_fallback=fallback,
    )


def route_job(
    kind: str,
    payload: Any,
    *,
    mailbox_dir: Path | str,
    db: Any = None,
    wait_s: float | None = None,
    poll_interval_s: float | None = None,
    deadline_s: int = home_gpu_jobs.DEFAULT_DEADLINE_S,
    commit: bool = True,
    runner: Callable[..., str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    now: datetime | None = None,
    job_id: str | None = None,
) -> lane.LaneResult:
    """Synchronous :func:`route_job`; raises :class:`lane.LaneError` inside a
    running event loop - await :func:`async_route_job` there instead."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise lane.LaneError(
            "route_job cannot be called from a running event loop; "
            "await async_route_job instead"
        )
    return asyncio.run(async_route_job(
        kind, payload, mailbox_dir=mailbox_dir, db=db, wait_s=wait_s,
        poll_interval_s=poll_interval_s, deadline_s=deadline_s, commit=commit,
        runner=runner, sleep=sleep, clock=clock, now=now, job_id=job_id,
    ))


__all__ = [
    "REASON_DISABLED",
    "REASON_INACTIVE",
    "REASON_UNREACHABLE",
    "MailboxHealth",
    "async_route_job",
    "check_mailbox_health",
    "route_job",
    "simulate_local",
]
