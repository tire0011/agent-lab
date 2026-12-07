"""Deadline fallback to the VM path and the savings number (#761, part 3 of #743).

Three things live here:

* :func:`expire_jobs` - a ``queued`` ``home_gpu_jobs`` row whose deadline has
  passed becomes ``expired``. Deadlines are compared as parsed timestamps, not
  as strings, so a row written in a different ISO format still expires. Expiry
  also runs during normal mailbox polling (``modules.mailbox.poll_runner``) and
  when a reply is claimed (``modules.home_gpu.collect``), so a final queued job
  cannot stay queued indefinitely and a late reply is never accepted.

* PC-off detection and :func:`submit_job` - when no job has been ``answered``
  in the last 24 h *and* the PC had work older than that (at least one row
  submitted at or before the 24 h cutoff - without that evidence a fresh queue
  with in-flight jobs would read as "off" and the home GPU could never boot),
  the PC counts as off. New :func:`submit_job` calls then return
  ``"fallback"`` at once and write nothing of the caller's job to the mailbox,
  so nothing in the paid path ever waits on a home-GPU job. Batch kinds
  (``hunk_replay``, ``bakeoff_prompt``) are put on the existing VM local path
  (``local_llm_jobs`` with role ``home_gpu``) and run in the night window only
  (:func:`in_vm_window`, ``NEXUS_HOME_GPU_VM_HOURS``, default ``0-6`` UTC; the
  queue worker reuses the shared idle check from
  :func:`modules.local_shadow_replay.server_state` and enforces the closing
  boundary during execution); interactive kinds (``code_draft``,
  ``review_draft``, ``chat_completion``) are recorded as ``home_gpu_expired``
  and dropped. Both cases still get a ``home_gpu_jobs`` row (status
  ``fallback`` / ``home_gpu_expired``) so the savings share can see them; only
  the mailbox is left untouched. Because a permanently "off" verdict would
  never recover, at most one tiny liveness probe per
  ``NEXUS_HOME_GPU_PC_PROBE_HOURS`` (default 6) is still sent to the PC
  (:func:`_maybe_send_probe`); once the PC answers it, ``pc_is_off`` is false
  again and ordinary submissions go to the GPU at once.

  Every mutation is ordered for crash safety: the flag is checked before any
  schema or row is touched, the payload is validated before anything is
  written, the VM-queue row and the tracking row are written in one
  transaction, and the online branch inserts its ``queued`` row *before*
  publishing the mailbox file under the same job id, so a retry after either
  partial failure reuses that id instead of leaving a published job the
  collector would treat as unknown.

* :func:`savings_summary` - answered jobs, completion tokens and PC seconds
  over the last ``days`` days, plus the VM seconds those tokens would have
  taken at the measured VM rate (the latest ``LocalModelRates`` generation
  figure, ~2.6 tok/s; ``vm_seconds_saved = tokens / vm_rate``), and the share
  of expired-or-fallback jobs. :func:`home_gpu_status` bundles this for
  ``/status`` under ``home_gpu``.

All functions take an optional ``now`` (fake clock in tests); timestamps are
always normalized to UTC before any hour or deadline comparison. Database
work runs in uniquely named savepoints exactly like
:mod:`modules.home_gpu.collect`, so a caller's open transaction on the shared
connection is never committed here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from modules.home_gpu import jobs
from modules.home_gpu.collect import _ensure_schema, _read_only_uri, _tx
from modules.local_model_rates import LocalModelRates

logger = logging.getLogger(__name__)

STATUS_QUEUED = "queued"
STATUS_ANSWERED = "answered"
STATUS_EXPIRED = "expired"
#: Row status for a batch job that went to the VM local path instead.
STATUS_FALLBACK = "fallback"
#: Row status for an interactive job that was dropped because the PC is off.
STATUS_HOME_GPU_EXPIRED = "home_gpu_expired"

#: Return value of :func:`submit_job` when the job did not go to the home GPU.
FALLBACK = "fallback"

#: Batch kinds may run on the VM in the night window; interactive kinds may not.
BATCH_KINDS = frozenset({"hunk_replay", "bakeoff_prompt"})
INTERACTIVE_KINDS = jobs.ALLOWED_KINDS - BATCH_KINDS

#: No ``answered`` row within this window (with older work as evidence) means
#: the PC counts as off.
PC_OFF_AFTER = timedelta(hours=24)

#: Night window for VM-run fallback jobs, as UTC hours ``"start-end"``
#: (start inclusive, end exclusive; wraps past midnight, e.g. ``"22-6"``).
ENV_VM_HOURS = "NEXUS_HOME_GPU_VM_HOURS"
DEFAULT_VM_HOURS = "0-6"

#: Used when no VM rate has been measured yet (~2.6 tok/s on the VM).
DEFAULT_VM_TOKENS_PER_SECOND = 2.6

#: Key read from ``LocalModelRates`` for the VM-seconds estimate.
_VM_RATE_KEY = "generation_tokens_per_second"

#: Liveness probe sent to the PC at most once per this interval while the PC
#: counts as off, so a PC that comes back is detected and ``pc_is_off`` flips
#: back to false when the probe is answered.
ENV_PC_PROBE_HOURS = "NEXUS_HOME_GPU_PC_PROBE_HOURS"
DEFAULT_PC_PROBE_HOURS = 6
PROBE_KIND = "chat_completion"
PROBE_PAYLOAD = {"kind": "pc_probe", "text": "ping"}
#: ``service_settings`` key holding the ISO time of the last liveness probe.
PROBE_SETTING = "home_gpu.fallback.last_pc_probe_at"

_JOB_ID_RE = re.compile(r"[A-Za-z0-9-]+\Z")


def _utc(now: datetime | None = None) -> datetime:
    """*now* as an aware UTC datetime; naive values are read as UTC.

    Aware values are converted with ``astimezone``, so an offset-aware fake
    clock is compared by its UTC instant, never by its local hour.
    """
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _iso(moment: datetime) -> str:
    return _utc(moment).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp (``Z`` or offset); ``None`` when unparseable."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _table_exists(db: sqlite3.Connection, name: str) -> bool:
    row = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def _get_setting(db: sqlite3.Connection, key: str) -> str | None:
    if not _table_exists(db, "service_settings"):
        return None
    row = db.execute("SELECT value FROM service_settings WHERE key = ?", (key,)).fetchone()
    return str(row[0]) if row is not None else None


def _set_setting(db: sqlite3.Connection, key: str, value: str) -> None:
    """Persist one setting; must run inside the caller's transaction."""
    db.execute(
        """
        INSERT INTO service_settings (key, value, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
        """,
        (key, value, _iso(datetime.now(timezone.utc))),
    )


# --- deadline expiry ---------------------------------------------------------


def expire_jobs(db: sqlite3.Connection, now: datetime | None = None) -> int:
    """Mark every ``queued`` row whose deadline has passed as ``expired``.

    Returns the number of rows expired. A row exactly at its deadline counts
    as past it. ``answered`` (and already ``expired``) rows are never touched.
    """
    now = _utc(now)
    _ensure_schema(db)
    expired: list[str] = []
    for job_id, deadline in db.execute(
        "SELECT job_id, deadline FROM home_gpu_jobs WHERE status = ?", (STATUS_QUEUED,)
    ):
        parsed = _parse_iso(deadline)
        if parsed is not None and parsed <= now:
            expired.append(str(job_id))
    if not expired:
        return 0
    placeholders = ",".join("?" for _ in expired)
    with _tx(db):
        updated = db.execute(
            f"UPDATE home_gpu_jobs SET status = ? "
            f"WHERE status = ? AND job_id IN ({placeholders})",
            (STATUS_EXPIRED, STATUS_QUEUED, *expired),
        ).rowcount
    if updated:
        logger.info("home-GPU jobs expired past their deadline: %d job(s)", updated)
    return updated


# --- PC-off detection --------------------------------------------------------


def pc_is_off(db: sqlite3.Connection, now: datetime | None = None) -> bool:
    """True when the home PC counts as off at *now*.

    The PC counts as off when no job has been ``answered`` in the last 24 h
    and there is evidence the PC had work for at least that long (a row
    submitted at or before the 24 h cutoff). A fresh queue whose jobs are
    still inside their deadline is not evidence - those may simply be in
    flight - and an empty table is not either, so the first job ever still
    goes to the GPU. An answered liveness probe flips this back to false.
    """
    if not _table_exists(db, "home_gpu_jobs"):
        return False
    now = _utc(now)
    cutoff = now - PC_OFF_AFTER
    latest_answered: datetime | None = None
    has_old_work = False
    for submitted_at, answered_at, status in db.execute(
        "SELECT submitted_at, answered_at, status FROM home_gpu_jobs"
    ):
        submitted = _parse_iso(submitted_at)
        if submitted is not None and submitted <= cutoff:
            has_old_work = True
        if status == STATUS_ANSWERED:
            answered = _parse_iso(answered_at)
            if answered is not None and (latest_answered is None or answered > latest_answered):
                latest_answered = answered
    if latest_answered is not None and latest_answered >= cutoff:
        return False
    return has_old_work


def pc_probe_interval() -> timedelta:
    """How often a liveness probe may be sent while the PC counts as off."""
    raw = (os.environ.get(ENV_PC_PROBE_HOURS) or "").strip()
    if not raw:
        return timedelta(hours=DEFAULT_PC_PROBE_HOURS)
    try:
        hours = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; using %sh", ENV_PC_PROBE_HOURS, raw,
                       DEFAULT_PC_PROBE_HOURS)
        return timedelta(hours=DEFAULT_PC_PROBE_HOURS)
    if hours <= 0:
        return timedelta(hours=DEFAULT_PC_PROBE_HOURS)
    return timedelta(hours=hours)


def _maybe_send_probe(
    db: sqlite3.Connection,
    *,
    mailbox_dir: Path | str,
    commit: bool,
    now: datetime,
) -> None:
    """Send one liveness probe to the PC, at most once per probe interval.

    Best-effort and bounded: while the PC counts as off, ordinary submissions
    still return ``fallback`` immediately, but one tiny job goes to the
    mailbox per interval. When the PC is back it answers the probe, and the
    fresh ``answered`` row makes :func:`pc_is_off` false again. Any failure
    here is logged and swallowed - a broken probe must never break the
    fallback return. The tracking row is inserted before the mailbox file
    (same job id), so an interrupted probe is recovered by deadline expiry,
    not by an unknown reply.
    """
    try:
        last = _parse_iso(_get_setting(db, PROBE_SETTING))
        if last is not None and now - last < pc_probe_interval():
            return
        with _tx(db):
            _set_setting(db, PROBE_SETTING, _iso(now))
        interval_s = max(1, int(pc_probe_interval().total_seconds()))
        job_id = jobs._new_job_id(now)
        body = jobs.payload_body(PROBE_PAYLOAD)
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        with _tx(db):
            db.execute(
                """
                INSERT INTO home_gpu_jobs
                    (job_id, kind, status, submitted_at, deadline, input_sha256)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_id, PROBE_KIND, STATUS_QUEUED, _iso(now),
                 _iso(now + timedelta(seconds=interval_s)), digest),
            )
        jobs.submit_job(
            PROBE_KIND, PROBE_PAYLOAD, interval_s,
            mailbox_dir=mailbox_dir, commit=commit, job_id=job_id, now=now,
        )
        logger.info("sent home-GPU PC liveness probe job_id=%s", job_id)
    except Exception as exc:  # noqa: BLE001 - the probe is best-effort only
        logger.warning(
            "home-GPU PC liveness probe not sent: %s: %s", type(exc).__name__, exc
        )


# --- night window for VM-run fallback jobs -----------------------------------


def vm_hours_spec() -> str:
    """The configured ``NEXUS_HOME_GPU_VM_HOURS`` value, default ``"0-6"``."""
    raw = (os.environ.get(ENV_VM_HOURS) or "").strip()
    return raw or DEFAULT_VM_HOURS


def _parse_hours(spec: str) -> tuple[int, int] | None:
    """``"start-end"`` UTC hours to ``(start, end)``; ``None`` when malformed."""
    parts = spec.split("-")
    if len(parts) != 2:
        return None
    try:
        start, end = int(parts[0].strip()), int(parts[1].strip())
    except ValueError:
        return None
    if not (0 <= start <= 23 and 0 <= end <= 24 and start != end):
        return None
    return start, end


def vm_window() -> tuple[int, int]:
    """The active VM window as ``(start_hour, end_hour)`` UTC.

    A malformed ``NEXUS_HOME_GPU_VM_HOURS`` falls back to the default ``0-6``
    (with a warning) rather than disabling or widening the window silently.
    """
    spec = vm_hours_spec()
    parsed = _parse_hours(spec)
    if parsed is None:
        logger.warning("%s=%r is not 'start-end' UTC hours; using %s", ENV_VM_HOURS, spec,
                       DEFAULT_VM_HOURS)
        parsed = _parse_hours(DEFAULT_VM_HOURS) or (0, 6)
    return parsed


def in_vm_window(now: datetime | None = None) -> bool:
    """True when *now* (normalized to UTC) is inside the configured VM night window."""
    now = _utc(now)
    start, end = vm_window()
    hour = now.hour
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end  # wraps past midnight, e.g. 22-6


def vm_window_end(now: datetime | None = None) -> datetime | None:
    """The closing boundary (UTC) of the VM window containing *now*.

    ``None`` when *now* is outside the window. Used to bound the execution of
    a fallback job that was admitted just before the window closes, so it
    cannot run into the day.
    """
    now = _utc(now)
    if not in_vm_window(now):
        return None
    _, end = vm_window()
    candidate = now.replace(hour=end % 24, minute=0, second=0, microsecond=0)
    if candidate <= now:
        candidate += timedelta(days=1)
    return candidate


def vm_window_info(now: datetime | None = None) -> dict[str, Any]:
    """The window description for ``/status``: spec, bounds, active flag."""
    now = _utc(now)
    start, end = vm_window()
    return {
        "spec": vm_hours_spec(),
        "start_hour_utc": start,
        "end_hour_utc": end,
        "utc_hour": now.hour,
        "active": in_vm_window(now),
    }


# --- submission with fallback ------------------------------------------------


def _insert_vm_local_row(
    db: sqlite3.Connection, kind: str, payload: Any, *, now: datetime
) -> str:
    """Insert a row into the existing VM local path (``local_llm_jobs``).

    The row gets role ``home_gpu``; the queue worker only claims such rows
    inside the VM night window and while the shared idle check passes, so the
    job waits there until then. The prompt is the deterministic JSON envelope
    of the kind and the payload. Must run inside the caller's transaction:
    together with the ``home_gpu_jobs`` tracking row it is written atomically,
    so a failure can never leave runnable VM work behind.
    """
    from modules.local_llm_jobs import ROLE_HOME_GPU  # lazy: local_llm_jobs imports this module lazily too

    _ensure_local_llm_jobs_table(db)
    prompt = json.dumps(
        {"home_gpu_kind": kind, "payload": payload},
        sort_keys=True, ensure_ascii=False, allow_nan=False,
    )
    max_tokens = 1024
    if isinstance(payload, dict):
        candidate = payload.get("max_tokens")
        if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate > 0:
            max_tokens = candidate
    job_id = uuid.uuid4().hex
    db.execute(
        """
        INSERT INTO local_llm_jobs
            (id, status, prompt, temperature, max_tokens, session_id, created_at, role)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            job_id, STATUS_QUEUED, prompt, 0.0, max_tokens, None, _iso(now), ROLE_HOME_GPU,
        ),
    )
    logger.info("home-GPU batch job fell back to the VM local queue job_id=%s kind=%s",
                job_id, kind)
    return job_id


def enqueue_vm_local(
    db: sqlite3.Connection, kind: str, payload: Any, *, now: datetime | None = None
) -> str:
    """Put a batch job on the VM local path in its own transaction.

    Standalone helper (tests/tools); :func:`submit_job` uses the inner
    :func:`_insert_vm_local_row` so the VM row and its tracking row commit
    together.
    """
    now = _utc(now)
    with _tx(db):
        return _insert_vm_local_row(db, kind, payload, now=now)


_LOCAL_LLM_JOBS_DDL = """
CREATE TABLE IF NOT EXISTS local_llm_jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    prompt TEXT NOT NULL,
    temperature REAL NOT NULL,
    max_tokens INTEGER NOT NULL,
    response_format TEXT,
    session_id TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    result TEXT,
    error TEXT,
    role TEXT NOT NULL DEFAULT 'controller',
    system TEXT,
    error_kind TEXT,
    worker_id TEXT,
    lease_expires_at TEXT,
    top_logprobs INTEGER
)
"""


def _ensure_local_llm_jobs_table(db: sqlite3.Connection) -> None:
    """Create ``local_llm_jobs`` when missing (mirrors the service DDL).

    Normally :class:`LocalLlmJobService` creates the table; the fallback only
    queues, it never runs the worker, so it creates the same shape itself when
    no service ever ran against this database. Existing tables are only
    checked for the ``role`` column and altered, exactly like the service.
    """
    if not _table_exists(db, "local_llm_jobs"):
        with _tx(db):
            db.execute(_LOCAL_LLM_JOBS_DDL)
        return
    columns = {row[1] for row in db.execute("PRAGMA table_info(local_llm_jobs)")}
    if "role" not in columns:
        with _tx(db):
            db.execute("ALTER TABLE local_llm_jobs ADD COLUMN role TEXT NOT NULL DEFAULT 'controller'")


def _insert_tracking_row(
    db: sqlite3.Connection,
    *,
    job_id: str,
    kind: str,
    status: str,
    deadline_s: int,
    digest: str,
    now: datetime,
) -> None:
    """Insert the ``home_gpu_jobs`` row; must run inside the caller's transaction."""
    db.execute(
        """
        INSERT INTO home_gpu_jobs
            (job_id, kind, status, submitted_at, deadline, input_sha256)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (job_id, kind, status, _iso(now), _iso(now + timedelta(seconds=deadline_s)), digest),
    )


def _validate(kind: str, payload: Any, deadline_s: int, job_id: str | None) -> str:
    """All input checks, before anything is written anywhere.

    Returns the sha256 of the deterministic payload body, so the tracking row
    and the mailbox file always carry the same ``input_sha256``.
    """
    if kind not in jobs.ALLOWED_KINDS:
        raise jobs.HomeGpuJobError(
            f"unknown job kind {kind!r}; allowed: {', '.join(sorted(jobs.ALLOWED_KINDS))}"
        )
    if isinstance(deadline_s, bool) or not isinstance(deadline_s, int) or deadline_s <= 0:
        raise jobs.HomeGpuJobError(f"deadline_s must be a positive int, got {deadline_s!r}")
    if job_id is not None and not _JOB_ID_RE.fullmatch(str(job_id)):
        raise jobs.HomeGpuJobError(f"job_id must be plain [A-Za-z0-9-], got {job_id!r}")
    body = jobs.payload_body(payload)  # PayloadRejected before any write
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def submit_job(
    db: sqlite3.Connection,
    kind: str,
    payload: Any,
    deadline_s: int = jobs.DEFAULT_DEADLINE_S,
    *,
    mailbox_dir: Path | str,
    commit: bool,
    now: datetime | None = None,
    enqueue_vm: Callable[[sqlite3.Connection, str, Any], str] | None = None,
    job_id: str | None = None,
) -> str:
    """Submit a job, falling back to the VM path when the PC counts as off.

    This is the canonical entry point (``modules.home_gpu.submit_job``). It
    returns the ``hg-...`` job id when the job went to the home GPU, or
    ``"fallback"`` when the PC is off. In the fallback case nothing of the
    caller's job is written to the mailbox and nothing waits: batch kinds are
    enqueued on the VM local path via *enqueue_vm* (default
    :func:`enqueue_vm_local`; the worker only claims such rows inside the
    night window while the VM is idle) and recorded as ``fallback``;
    interactive kinds are recorded as ``home_gpu_expired`` and dropped. The
    return happens at once either way, so the paid path never waits on a
    home-GPU job.

    Ordering, for crash safety: the ``NEXUS_HOME_GPU`` flag and all input
    validation run before any schema or row is touched; the batch fallback
    writes the VM-queue row and its tracking row in one transaction; the
    online branch inserts its ``queued`` row *before* publishing the mailbox
    file, and *job_id* lets a retry after a partial failure republish under
    the same id instead of leaving an unknown job behind.
    """
    if not jobs.home_gpu_enabled():
        raise jobs.HomeGpuDisabled(
            f"{jobs.ENV_FLAG}=1 is not set; home-GPU jobs are off"
        )
    now = _utc(now)
    digest = _validate(kind, payload, deadline_s, job_id)
    _ensure_schema(db)
    expire_jobs(db, now)
    job_id = str(job_id) if job_id is not None else jobs._new_job_id(now)

    if pc_is_off(db, now):
        _maybe_send_probe(db, mailbox_dir=mailbox_dir, commit=commit, now=now)
        existing = db.execute(
            "SELECT 1 FROM home_gpu_jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
        if existing is None:
            # One transaction for the VM row and the tracking row: a rejected
            # payload, a failed insert or a deadline overflow can never leave
            # runnable work behind, and a retry with the same job id neither
            # duplicates the VM row nor the tracking row.
            if kind in BATCH_KINDS:
                with _tx(db):
                    if enqueue_vm is not None:
                        enqueue_vm(db, kind, payload)
                    else:
                        _insert_vm_local_row(db, kind, payload, now=now)
                    _insert_tracking_row(
                        db, job_id=job_id, kind=kind, status=STATUS_FALLBACK,
                        deadline_s=deadline_s, digest=digest, now=now,
                    )
                logger.info("home-GPU job %s (kind=%s) fell back to the VM path; PC off",
                            job_id, kind)
            else:
                with _tx(db):
                    _insert_tracking_row(
                        db, job_id=job_id, kind=kind, status=STATUS_HOME_GPU_EXPIRED,
                        deadline_s=deadline_s, digest=digest, now=now,
                    )
                logger.info("home-GPU job %s (kind=%s) dropped as home_gpu_expired; PC off",
                            job_id, kind)
        else:
            logger.info("home-GPU job %s already tracked; fallback not duplicated", job_id)
        return FALLBACK

    # Online branch: tracking row first, then the mailbox file under the same
    # job id. A crash between the two leaves a queued row that deadline expiry
    # (run by the poll) retires; a retry with the same job id republishes
    # instead of creating an unknown job.
    with _tx(db):
        existing = db.execute(
            "SELECT 1 FROM home_gpu_jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
        if existing is None:
            _insert_tracking_row(
                db, job_id=job_id, kind=kind, status=STATUS_QUEUED,
                deadline_s=deadline_s, digest=digest, now=now,
            )
    submitted = jobs.submit_job(
        kind, payload, deadline_s, mailbox_dir=mailbox_dir, commit=commit,
        job_id=job_id, now=now,
    )
    return submitted.job_id


# --- savings -----------------------------------------------------------------


def _vm_rate(
    rates: LocalModelRates | None, vm_rate: float | None
) -> float:
    """The VM generation rate to price saved VM seconds with."""
    if vm_rate is not None:
        if not (isinstance(vm_rate, (int, float)) and not isinstance(vm_rate, bool)
                and vm_rate > 0):
            raise ValueError(f"vm_rate must be a positive number, got {vm_rate!r}")
        return float(vm_rate)
    rates = rates or LocalModelRates()
    latest = rates.latest_rate(_VM_RATE_KEY)
    return latest if latest is not None and latest > 0 else DEFAULT_VM_TOKENS_PER_SECOND


def savings_summary(
    db: sqlite3.Connection,
    days: int = 7,
    *,
    now: datetime | None = None,
    rates: LocalModelRates | None = None,
    vm_rate: float | None = None,
) -> dict[str, Any]:
    """What the home GPU spared the VM over the last *days* days.

    ``answered_jobs``, ``completion_tokens`` and ``pc_seconds`` count the rows
    ``answered`` within the window. ``vm_seconds_saved`` is what those
    completion tokens would have taken on the VM at the measured VM rate (the
    latest ``LocalModelRates`` generation figure, default ~2.6 tok/s):
    ``vm_seconds_saved = completion_tokens / vm_rate``. ``expired_or_fallback_share``
    is the share of all rows that never ran on the PC (``expired``,
    ``fallback`` or ``home_gpu_expired``). A missing table reads as zeros, so
    this is safe on a read-only connection for ``/status``.
    """
    if isinstance(days, bool) or not isinstance(days, int) or days <= 0:
        raise ValueError(f"days must be a positive int, got {days!r}")
    now = _utc(now)
    cutoff = now - timedelta(days=days)
    answered_jobs = 0
    completion_tokens = 0
    pc_seconds = 0.0
    total_jobs = 0
    expired_or_fallback_jobs = 0
    if _table_exists(db, "home_gpu_jobs"):
        for status, answered_at, completion, seconds in db.execute(
            "SELECT status, answered_at, completion_tokens, seconds FROM home_gpu_jobs"
        ):
            total_jobs += 1
            if status in (STATUS_EXPIRED, STATUS_FALLBACK, STATUS_HOME_GPU_EXPIRED):
                expired_or_fallback_jobs += 1
            if status != STATUS_ANSWERED:
                continue
            answered = _parse_iso(answered_at)
            if answered is None or answered < cutoff:
                continue
            answered_jobs += 1
            if isinstance(completion, (int, float)) and not isinstance(completion, bool):
                completion_tokens += int(completion)
            if isinstance(seconds, (int, float)) and not isinstance(seconds, bool):
                pc_seconds += float(seconds)
    rate = _vm_rate(rates, vm_rate)
    vm_seconds_saved = completion_tokens / rate if rate > 0 else 0.0
    return {
        "days": days,
        "window_start": _iso(cutoff),
        "answered_jobs": answered_jobs,
        "completion_tokens": completion_tokens,
        "pc_seconds": pc_seconds,
        "vm_rate_tokens_per_second": rate,
        "vm_seconds_saved": vm_seconds_saved,
        "total_jobs": total_jobs,
        "expired_or_fallback_jobs": expired_or_fallback_jobs,
        "expired_or_fallback_share": (expired_or_fallback_jobs / total_jobs) if total_jobs else 0.0,
    }


def home_gpu_status(
    db_path: Path | str, *, now: datetime | None = None, days: int = 7
) -> dict[str, Any]:
    """The ``home_gpu`` block for ``/status``.

    Opens *db_path* read-only (never creating it) and reports whether the
    feature is enabled, whether the PC counts as off, the VM night window and
    the savings summary. No path is ever included in the result.
    """
    now = _utc(now)
    info: dict[str, Any] = {
        "enabled": jobs.home_gpu_enabled(),
        "vm_window": vm_window_info(now),
    }
    try:
        conn = sqlite3.connect(_read_only_uri(db_path), uri=True)
    except sqlite3.Error:
        info["available"] = False
        return info
    try:
        info["available"] = True
        info["pc_off"] = pc_is_off(conn, now)
        info["savings"] = savings_summary(conn, days=days, now=now)
    finally:
        conn.close()
    return info


__all__ = [
    "BATCH_KINDS",
    "DEFAULT_PC_PROBE_HOURS",
    "DEFAULT_VM_HOURS",
    "DEFAULT_VM_TOKENS_PER_SECOND",
    "ENV_PC_PROBE_HOURS",
    "ENV_VM_HOURS",
    "FALLBACK",
    "INTERACTIVE_KINDS",
    "PC_OFF_AFTER",
    "PROBE_KIND",
    "PROBE_PAYLOAD",
    "PROBE_SETTING",
    "STATUS_ANSWERED",
    "STATUS_EXPIRED",
    "STATUS_FALLBACK",
    "STATUS_HOME_GPU_EXPIRED",
    "STATUS_QUEUED",
    "enqueue_vm_local",
    "expire_jobs",
    "home_gpu_status",
    "in_vm_window",
    "pc_is_off",
    "pc_probe_interval",
    "savings_summary",
    "submit_job",
    "vm_hours_spec",
    "vm_window",
    "vm_window_end",
    "vm_window_info",
]
