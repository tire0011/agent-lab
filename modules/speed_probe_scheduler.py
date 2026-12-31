"""#1168: run the #1160 speed-admission probe automatically on idle ticks.

The probe (:mod:`scripts.speed_admission_probe`) was merged on 2026-12-22 but
nothing called it, so ``local_model_bakeoffs`` stayed empty while every local
draft was refused ``local_too_slow``. This scheduler closes that gap: on a
budget-exhausted / providers-cooling-down tick where no local draft started
(:mod:`modules.nexus_initiative`), it runs the probe in a daemon thread, at
most once per 24 h and per change of the downloaded model set.

Gating, in order:

1. ``NEXUS_SPEED_PROBE_AUTO=0`` disables the scheduler entirely.
2. No ``*.gguf`` in the model dir (``NEXUS_LLAMA_MODEL_DIR``, default
   ``/opt/local-models``) means there is nothing to measure. The live
   model is removed from the candidates first (#1369): the probe never
   loads it a second time next to the running server. The fingerprint and
   the probe get the same filtered list; with no candidate left the
   scheduler returns False, so the tick can run a function-fill case
   (#1344). An unknown live model keeps every GGUF a candidate.
3. A last run stored in ``service_settings`` key ``speed_probe_last`` that is
   younger than 24 h with an unchanged fingerprint (sorted name/size/mtime of
   every ``*.gguf``) means the numbers are still fresh.
4. A held :data:`modules.local_draft._draft_lock` or an unexpired hunk-replay
   lease (``local_replay_lease``) means the CPU/RAM is in use; the probe never
   competes with a local draft or a replay.

When the probe starts it **holds the draft lock for its whole run**, so a
later tick can start neither a local draft nor a second probe while it
measures. The thread stores ``{fingerprint, finished_at, rows: [{model,
status}]}`` - or an ``error`` field when the probe raised - back into
``speed_probe_last``.

Everything here is best effort and never raises: a scheduler failure must not
fail the initiative tick. The probe keeps its own safety (isolated server, a
MemAvailable guard and fail-closed cleanup, #987); this module adds no new way
to touch the live llama-server.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

ENV_ENABLED = "NEXUS_SPEED_PROBE_AUTO"
ENV_MODEL_DIR = "NEXUS_LLAMA_MODEL_DIR"
DEFAULT_MODEL_DIR = Path("/opt/local-models")
SETTING_KEY = "speed_probe_last"
MIN_INTERVAL_SECONDS = 24 * 3600
THREAD_NAME = "nexus-speed-probe"

# The running probe thread (test helper, like modules.local_draft._draft_thread).
_probe_thread: threading.Thread | None = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def enabled() -> bool:
    """Whether the automatic probe is on; ``NEXUS_SPEED_PROBE_AUTO=0`` turns it off."""
    return (os.environ.get(ENV_ENABLED) or "").strip().lower() not in {"0", "false", "off", "no"}


def default_model_dir() -> Path:
    """The directory with the downloaded GGUFs (``$NEXUS_LLAMA_MODEL_DIR``)."""
    return Path(os.environ.get(ENV_MODEL_DIR) or str(DEFAULT_MODEL_DIR))


def fingerprint_models(model_dir: Path, paths: list[Path] | None = None) -> list[list[Any]]:
    """The model-set fingerprint: sorted ``[name, size, mtime_ns]`` per ``*.gguf``.

    Unreadable entries are skipped; a missing or unreadable directory
    fingerprints as empty (nothing to measure). *paths* replaces the glob
    when the caller already filtered the candidates (#1369).
    """
    if paths is None:
        try:
            paths = sorted(Path(model_dir).glob("*.gguf"))
        except OSError:
            return []
    fingerprint: list[list[Any]] = []
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            continue
        fingerprint.append([path.name, stat.st_size, stat.st_mtime_ns])
    return fingerprint


def _live_model_path() -> Path | None:
    """The model the live llama-server has loaded, or None when unknown (#1369).

    Read-only (#987); unknown keeps every GGUF a candidate, as before.
    """
    try:
        from scripts.speed_admission_probe import live_model_path

        return live_model_path()
    except Exception as exc:  # noqa: BLE001 - best effort, never fails the tick
        logger.warning("speed probe: cannot read the live model: %s", exc)
        return None


def _candidate_models(model_dir: Path) -> list[Path]:
    """The ``*.gguf`` probe candidates, without the live model (#1369).

    Compared as resolved paths, so a symlinked model dir still matches.
    """
    try:
        paths = sorted(Path(model_dir).glob("*.gguf"))
    except OSError:
        return []
    live = _live_model_path()
    if live is None:
        return paths
    try:
        live_resolved = live.resolve()
        return [path for path in paths if path.resolve() != live_resolved]
    except OSError:
        return paths


def _parse_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _load_last(db_path: str) -> dict[str, Any] | None:
    """The stored ``speed_probe_last`` record, or None when absent or unreadable."""
    try:
        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT value FROM service_settings WHERE key = ?", (SETTING_KEY,)
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    if row is None:
        return None
    try:
        data = json.loads(str(row[0]))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _store_last(db_path: str, record: dict[str, Any]) -> None:
    """Upsert the ``speed_probe_last`` record; never raises."""
    try:
        finished_at = str(record.get("finished_at") or _utcnow().isoformat())
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS service_settings ("
                "key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (SETTING_KEY, json.dumps(record), finished_at),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - a lost record must not fail anything
        logger.warning("speed probe: could not store %s: %s", SETTING_KEY, exc)


def _replay_lease_held(db_path: str, now: datetime) -> bool:
    """Whether the hunk-replay lease (``local_replay_lease``) is unexpired at *now*.

    Fail closed on an unparseable expiry (counted as held); a missing table or
    row (database not initialised, no replay ever ran) counts as not held.
    """
    try:
        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT lease_expires_at FROM local_replay_lease WHERE singleton = 1"
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return False
    if row is None:
        return False
    expires = _parse_timestamp(row[0])
    if expires is None:
        return True
    return expires > now


def _default_draft_lock() -> Any | None:
    """``modules.local_draft._draft_lock``, or None when it cannot be resolved."""
    try:
        from modules import local_draft

        return local_draft._draft_lock
    except Exception as exc:  # noqa: BLE001 - without the lock the lease check still guards
        logger.warning("speed probe: cannot resolve the draft lock: %s", exc)
        return None


def _default_run_probe() -> Callable[..., Any]:
    from scripts.speed_admission_probe import run_probe

    return run_probe


def _run_probe_guarded(*, db_path: str, models: list[Path], fingerprint: list[list[Any]],
                       run_probe: Callable[..., Any], lock: Any | None) -> None:
    """Thread body: run the probe, store the record, always release the lock."""
    try:
        try:
            rows = run_probe(models, db_path=db_path)
            record: dict[str, Any] = {
                "fingerprint": fingerprint,
                "finished_at": _utcnow().isoformat(),
                "rows": [
                    {"model": row.get("model"), "status": row.get("status")}
                    for row in rows
                    if isinstance(row, dict)
                ] if isinstance(rows, list) else [],
            }
        except Exception as exc:  # noqa: BLE001 - the failure is itself the record
            logger.warning("speed probe: run_probe failed: %s", exc)
            record = {
                "fingerprint": fingerprint,
                "finished_at": _utcnow().isoformat(),
                "error": f"{type(exc).__name__}: {exc}"[:500],
                "rows": [],
            }
        _store_last(db_path, record)
    finally:
        if lock is not None:
            try:
                lock.release()
            except Exception:  # noqa: BLE001
                logger.warning("speed probe: could not release the draft lock", exc_info=True)


def maybe_start_probe(db_path: str, *, model_dir: Any | None = None,
                      now: datetime | None = None,
                      run_probe: Callable[..., Any] | None = None,
                      lock: Any | None = None) -> bool:
    """Start the speed-admission probe in a daemon thread when it is due.

    Returns True when a probe thread was started. Never raises: every gating
    or startup failure means False (disabled, not due, nothing to measure or
    the CPU/RAM is busy), and a failure inside the probe thread is recorded in
    ``speed_probe_last`` instead of propagating.

    *model_dir* defaults to ``$NEXUS_LLAMA_MODEL_DIR`` / ``/opt/local-models``;
    *now* is the gating clock (default: the real UTC now); *run_probe* defaults
    to :func:`scripts.speed_admission_probe.run_probe`; *lock* defaults to
    :data:`modules.local_draft._draft_lock`. A resolved *lock* is acquired
    non-blocking and held for the whole probe run, so the probe never competes
    with a local draft for CPU or RAM - and no draft starts mid-probe.
    """
    global _probe_thread
    try:
        if not enabled():
            return False
        now = now or _utcnow()
        dir_path = Path(model_dir) if model_dir is not None else default_model_dir()
        models = _candidate_models(dir_path)
        if not models:
            # Nothing to measure: no GGUF, or only the live model, which is
            # never probed next to itself (#1369). False lets the same idle
            # tick run a function-fill case (#1344).
            return False
        fingerprint = fingerprint_models(dir_path, models)
        last = _load_last(db_path)
        if last is not None:
            finished_at = _parse_timestamp(last.get("finished_at"))
            if (finished_at is not None
                    and (now - finished_at).total_seconds() < MIN_INTERVAL_SECONDS
                    and last.get("fingerprint") == fingerprint):
                return False
        if lock is None:
            lock = _default_draft_lock()
        held_here = False
        if lock is not None:
            held_here = bool(lock.acquire(blocking=False))
            if not held_here:
                # A local draft (or another probe) holds the CPU/RAM.
                return False
        started = False
        try:
            if _replay_lease_held(db_path, now):
                return False
            probe = run_probe if run_probe is not None else _default_run_probe()
            thread = threading.Thread(
                target=_run_probe_guarded,
                kwargs={
                    "db_path": db_path,
                    "models": models,
                    "fingerprint": fingerprint,
                    "run_probe": probe,
                    "lock": lock,
                },
                daemon=True,
                name=THREAD_NAME,
            )
            _probe_thread = thread
            thread.start()
            started = True
            return True
        finally:
            if not started and held_here:
                lock.release()
    except Exception as exc:  # noqa: BLE001 - never fails the initiative tick
        logger.warning("speed probe: scheduler failed: %s", exc)
        return False


def wait_idle(timeout: float | None = None) -> None:
    """Wait for the running probe thread (test helper); the record is the real guard."""
    thread = _probe_thread
    if thread is not None:
        thread.join(timeout)
