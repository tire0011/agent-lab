#!/usr/bin/env python3
"""Compare local GGUF models on speed and ten fixed hunk replays (#690).

The script never keeps the winning model active. It restores the model that
was active at startup even when a candidate fails, an exception escapes, or
the process is interrupted.

Default (``--via vm``) runs the bake-off on the VM's local model. ``--via
home-gpu`` (#762) sends one ``bakeoff_prompt`` batch job per bake-off fixture
case to the owner's PC through :func:`modules.home_gpu.submit_job` (the
canonical entry point, which tracks the job in ``home_gpu_jobs`` and falls
back to the VM path when the PC counts as off) and returns at once; it writes
**no** rows. The payload is the micro-task prompt plus the base commit id only,
exactly like the hunk-replay lane (#858). A later ``--collect`` scores the
answered jobs with the same checker and SR applier as the VM path (the tests
stay the judge; the PC never decides anything) and writes the normal
``local_replay_units`` rows with ``host='home-gpu'``, so VM and PC numbers
never mix. Unanswered jobs stay ``queued`` and are never scored.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import home_gpu  # noqa: E402
from modules.home_gpu import jobs as home_gpu_jobs  # noqa: E402
from modules.home_gpu.collect import (  # noqa: E402
    _ensure_schema as _ensure_home_gpu_schema,
    collect_replies,
)
from modules.local_model_bakeoff import (  # noqa: E402
    choose_winner,
    insert_bakeoff_row,
    passing_hunks_per_hour,
)
from modules.local_shadow_replay_hunks import replay_hunks  # noqa: E402
from modules import local_shadow_replay as lsr  # noqa: E402
from modules import local_shadow_replay_hunks as lsh  # noqa: E402
from modules.local_model_rates import LocalModelRates  # noqa: E402
from modules.run_store import DEFAULT_DB_PATH, init_db  # noqa: E402

from scripts import bench_local_speed  # noqa: E402
from scripts import hunk_replay as hunk_replay_script  # noqa: E402

logger = logging.getLogger(__name__)

MODEL_COMMAND = ("sudo", "-n", "/usr/local/sbin/nexus-llama-model")
DEFAULT_FIXTURE = ROOT / "benchmarks" / "bakeoff_hunks.json"


def command(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False, timeout=300)


def current_model(run_command: Callable[[list[str]], Any] = command) -> str:
    result = run_command([*MODEL_COMMAND, "list"])
    if int(getattr(result, "returncode", 1)) != 0:
        raise RuntimeError(getattr(result, "stderr", "model list failed").strip())
    match = re.search(r"^\s*MODEL=([^\s]+)\s*$", str(result.stdout), re.MULTILINE)
    if not match:
        raise RuntimeError("nexus-llama-model list did not report MODEL")
    return match.group(1)


def switch_model(model: str, run_command: Callable[[list[str]], Any] = command) -> None:
    result = run_command([*MODEL_COMMAND, "switch", f"MODEL={model}"])
    if int(getattr(result, "returncode", 1)) != 0:
        message = str(getattr(result, "stderr", "") or getattr(result, "stdout", "")).strip()
        raise RuntimeError(message or f"model switch exited {result.returncode}")


def _slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")[:60]


def _units(summary: dict[str, Any] | None) -> list[dict[str, Any]]:
    return list((summary or {}).get("units") or [])


def fixture_experiment_id(item: dict[str, Any], _db_path: str) -> str:
    """Return the immutable experiment identity stored in the fixture.

    In particular, never resolve an issue number to its newest retry: that made
    previous bake-offs silently compare different work over time.
    """
    value = item.get("experiment_id")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("fixture entry needs a non-empty fixed experiment_id")
    return value.strip()


class SeededReplayClient(lsr._UsageCountingClient):
    """Production replay client pinned to the candidate and bake-off seed."""

    def __init__(self, *, model: str | None, seed: int, timeout: float) -> None:
        super().__init__(model=model, timeout=timeout)
        self._bakeoff_seed = seed

    async def chat_completion(self, messages, temperature=0.0, max_tokens=1024, **kwargs):
        kwargs["seed"] = self._bakeoff_seed
        return await super().chat_completion(
            messages, temperature=temperature, max_tokens=max_tokens, **kwargs)


def _record_benchmark_rates(model: str, speed: dict[str, Any], rates_path: str | None) -> None:
    """Make hunk admission use this candidate's measured rates immediately."""
    rates = (speed.get("summary") or {}).get("all") or {}
    prompt = rates.get("prompt_tokens_per_second")
    output = rates.get("output_tokens_per_second")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
               for v in (prompt, output)):
        raise RuntimeError("speed benchmark did not produce positive prompt/output rates")
    # LocalModelRates consumes llama-server timing fields. One second of
    # synthetic timing exactly preserves each aggregate measured rate.
    store = LocalModelRates(rates_path, model=model)
    stored = store.record({
        "prompt_n": float(prompt), "prompt_ms": 1000.0,
        "predicted_n": float(output), "predicted_ms": 1000.0,
    })
    measured = store.medians()
    if not stored or any(value is None for value in measured):
        raise RuntimeError("could not store candidate-specific benchmark rates")


@contextlib.contextmanager
def _replay_environment(timeout: float, rates_path: str | None):
    changes = {lsh.ENV_UNIT_TIMEOUT: str(timeout)}
    if rates_path:
        changes["LOCAL_MODEL_RATES_PATH"] = rates_path
    old = {key: os.environ.get(key) for key in changes}
    os.environ.update(changes)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _replay_when_available(replay_fn: Callable[..., dict[str, Any] | None],
                           experiment_id: str, *, lease_wait_seconds: float,
                           sleep_fn: Callable[[float], None] = time.sleep,
                           monotonic_fn: Callable[[], float] = time.monotonic,
                           **kwargs: Any) -> dict[str, Any]:
    deadline = monotonic_fn() + max(0.0, lease_wait_seconds)
    while True:
        result = replay_fn(experiment_id, **kwargs)
        if result is not None:
            return result
        if monotonic_fn() >= deadline:
            raise TimeoutError("shadow replay global lease remained busy")
        sleep_fn(min(1.0, max(0.0, deadline - monotonic_fn())))


def score_candidate(
    model: str,
    fixture: list[dict[str, Any]],
    *,
    repo_root: str,
    db_path: str,
    url: str,
    seed: int,
    timeout: float,
    run_id: str,
    bench_fn: Callable[..., dict[str, Any]] = bench_local_speed.bench,
    replay_fn: Callable[..., dict[str, Any] | None] = replay_hunks,
    client: Any | None = None,
    rates_path: str | None = None,
    lease_wait_seconds: float = 60.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    speed = bench_fn(url, seed=seed, timeout=timeout)
    _record_benchmark_rates(model, speed, rates_path)
    # ``timeout`` becomes the hunk unit timeout in _replay_environment below.
    call_timeout = min(lsr.offline_local_call_timeout_seconds(), timeout)
    replay_client = client or SeededReplayClient(model=model, seed=seed, timeout=call_timeout)
    # Test doubles and injected transports are supported, but admission must
    # still key rates by the candidate that was actually switched in.
    replay_client.model = model
    all_speed = (speed.get("summary") or {}).get("all") or {}
    outcomes: list[dict[str, Any]] = []
    started = time.monotonic()
    for index, item in enumerate(fixture):
        variant = f"bakeoff-{run_id[:8]}-{_slug(model)}-{index:02d}"
        try:
            experiment_id = fixture_experiment_id(item, db_path)
            with _replay_environment(timeout, rates_path):
                summary = _replay_when_available(
                    replay_fn, experiment_id, lease_wait_seconds=lease_wait_seconds,
                    sleep_fn=sleep_fn, monotonic_fn=monotonic_fn,
                    repo_root=repo_root, db_path=db_path, variant=variant,
                    client=replay_client, max_units=1,
                )
        except TimeoutError as exc:
            # Contention is a run condition, never evidence that the model
            # failed a hunk. Preserve it distinctly and stop this candidate.
            outcomes.append({"status": "lease_busy", "error": str(exc)})
            break
        except (ValueError, sqlite3.Error) as exc:
            outcomes.append({"status": "fixture_error", "error": f"{type(exc).__name__}: {exc}"})
            continue
        units = _units(summary)
        if units:
            # A fresh variant and max_units=1 yield exactly one scored unit.
            outcomes.append(units[-1])
        else:
            outcomes.append({"status": (summary or {}).get("status", "error")})
    seconds = sum(float(u.get("seconds") or 0) for u in outcomes)
    if seconds <= 0:
        seconds = time.monotonic() - started
    row: dict[str, Any] = {
        "model": model,
        "status": "lease_busy" if any(u.get("status") == "lease_busy" for u in outcomes)
                  else "completed",
        "prompt_tokens_per_second": all_speed.get("prompt_tokens_per_second"),
        "output_tokens_per_second": all_speed.get("output_tokens_per_second"),
        "hunks_total": len(outcomes),
        "hunks_applied": sum(bool(u.get("applied")) for u in outcomes),
        "hunks_compiled": sum(bool(u.get("compiled")) for u in outcomes),
        "passing_hunks": sum(bool(u.get("tests_passed")) for u in outcomes),
        "local_too_slow": sum(u.get("status") == "local_too_slow" for u in outcomes),
        "seconds": round(seconds, 3),
        "details": {"speed": speed, "hunks": outcomes, "seed": seed,
                    "timeout_seconds": timeout, "model": model},
    }
    row["passing_hunks_per_hour"] = round(passing_hunks_per_hour(row), 3)
    return row


def run_bakeoff(
    candidates: list[str],
    *,
    repo_root: str = str(ROOT),
    db_path: str = DEFAULT_DB_PATH,
    fixture_path: Path = DEFAULT_FIXTURE,
    url: str = "http://127.0.0.1:8080",
    seed: int = 42,
    timeout: float = 600.0,
    run_command: Callable[[list[str]], Any] = command,
    bench_fn: Callable[..., dict[str, Any]] = bench_local_speed.bench,
    replay_fn: Callable[..., dict[str, Any] | None] = replay_hunks,
    client: Any | None = None,
    rates_path: str | None = None,
    lease_wait_seconds: float = 60.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    if not candidates:
        raise ValueError("at least one candidate is required")
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    if (not isinstance(fixture, list) or len(fixture) != 10
            or any(not isinstance(item, dict) or not isinstance(item.get("experiment_id"), str)
                   or not item["experiment_id"].strip() for item in fixture)):
        raise ValueError("bakeoff fixture must contain exactly 10 fixed experiment_id entries")
    original = current_model(run_command)
    run_id = uuid.uuid4().hex
    ephemeral_rates = rates_path is None
    rates_path = rates_path or str(Path(db_path).parent / f".bakeoff-rates-{run_id}.json")
    created_at = datetime.now(timezone.utc).isoformat()
    conn = init_db(db_path)
    rows: list[dict[str, Any]] = []
    try:
        for candidate_index, model in enumerate(candidates):
            base = {"run_id": run_id, "created_at": created_at, "model": model,
                    "is_current": int(model == original), "winner": 0,
                    "recommend_switch": 0}
            try:
                switch_model(model, run_command)
            except Exception as exc:  # one unavailable candidate does not invalidate the run
                row = {**base, "status": "switch_failed", "hunks_total": 0,
                       "hunks_applied": 0, "hunks_compiled": 0, "passing_hunks": 0,
                       "local_too_slow": 0, "seconds": 0, "passing_hunks_per_hour": 0,
                       "details_json": None, "error": f"{type(exc).__name__}: {exc}"[:1000]}
                insert_bakeoff_row(conn, row)
                rows.append(row)
                continue
            try:
                scored = score_candidate(
                    model, fixture, repo_root=repo_root, db_path=db_path, url=url,
                    seed=seed, timeout=timeout, run_id=run_id, bench_fn=bench_fn,
                    replay_fn=replay_fn, client=client, rates_path=rates_path,
                    lease_wait_seconds=lease_wait_seconds, sleep_fn=sleep_fn,
                    monotonic_fn=monotonic_fn,
                )
            except BaseException as exc:
                # A durable partial row makes interruption/crash observable;
                # BaseException is immediately re-raised after persistence.
                row = {**base, "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
                       "hunks_total": 0, "hunks_applied": 0, "hunks_compiled": 0,
                       "passing_hunks": 0, "local_too_slow": 0, "seconds": 0,
                       "passing_hunks_per_hour": 0, "details_json": json.dumps({
                           "seed": seed, "timeout_seconds": timeout, "model": model}),
                       "error": f"{type(exc).__name__}: {exc}"[:1000]}
                insert_bakeoff_row(conn, row)
                rows.append(row)
                for pending_model in candidates[candidate_index + 1:]:
                    pending = {
                        "run_id": run_id, "created_at": created_at, "model": pending_model,
                        "is_current": int(pending_model == original), "status": "not_run",
                        "hunks_total": 0, "hunks_applied": 0, "hunks_compiled": 0,
                        "passing_hunks": 0, "local_too_slow": 0, "seconds": 0,
                        "passing_hunks_per_hour": 0, "winner": 0, "recommend_switch": 0,
                        "details_json": json.dumps({"seed": seed,
                                                    "timeout_seconds": timeout,
                                                    "model": pending_model}),
                        "error": "an earlier candidate interrupted the run",
                    }
                    insert_bakeoff_row(conn, pending)
                    rows.append(pending)
                raise
            details = scored.pop("details")
            row = {**base, **scored, "details_json": json.dumps(details), "error": None}
            insert_bakeoff_row(conn, row)
            rows.append(row)
        selection = choose_winner(rows, original)
        winner = selection["winner"]
        if winner is not None:
            winner["winner"] = 1
            winner["recommend_switch"] = int(selection["recommend_switch"])
            conn.execute(
                "UPDATE local_model_bakeoffs SET winner=1, recommend_switch=? WHERE run_id=? AND model=?",
                (int(selection["recommend_switch"]), run_id, winner["model"]),
            )
            conn.commit()
        return {"run_id": run_id, "original_model": original, "rows": rows,
                "winner": winner["model"] if winner else None,
                "recommend_switch": bool(selection["recommend_switch"])}
    finally:
        try:
            switch_model(original, run_command)
        finally:
            try:
                conn.close()
            finally:
                if ephemeral_rates:
                    try:
                        Path(rates_path).unlink()
                    except FileNotFoundError:
                        pass


# ---- home-GPU lane (#762: --via home-gpu / --collect) --------------------------

KIND = "bakeoff_prompt"
HOST_VM = lsh.HOST_VM
HOST_HOME_GPU = lsh.HOST_HOME_GPU

CASE_SUBMITTING = "submitting"
CASE_SUBMITTED = "submitted"
CASE_FALLBACK = "fallback"
CASE_COLLECTED = "collected"

# The bake-off case table lives next to the replay tables; created on demand so a
# database whose schema predates #762 works too. Individual statements on
# purpose: executescript would COMMIT a pending transaction.
_BAKEOFF_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS local_bakeoff_home_gpu_cases (
        job_id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        experiment_id TEXT NOT NULL,
        file TEXT NOT NULL,
        symbol TEXT NOT NULL,
        prompt_variant TEXT NOT NULL,
        base_commit TEXT NOT NULL,
        input_sha256 TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'submitting',
        error TEXT NULL,
        collected_at TEXT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_local_bakeoff_home_gpu_cases_input
        ON local_bakeoff_home_gpu_cases(input_sha256)
    """,
)


def _ensure_bakeoff_schema(conn: sqlite3.Connection) -> None:
    """Create the bake-off case table when missing; never commits a caller transaction."""
    found = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE name = 'local_bakeoff_home_gpu_cases'"
    ).fetchone()[0]
    if found:
        return
    for statement in _BAKEOFF_SCHEMA_STATEMENTS:
        conn.execute(statement)


def next_bakeoff_case(
    conn: sqlite3.Connection,
    experiment_id: str,
    *,
    repo_root: str,
    db_path: str,
    variant: str,
) -> dict[str, Any] | None:
    """The one hunk case of *experiment_id* a home-GPU bake-off run scores next.

    The VM path scores at most one unit per fixture entry (``max_units=1``); the
    home-GPU lane mirrors that: the first merged unit that has no
    ``host='home-gpu'`` row yet for *variant*. ``None`` when every unit of the
    experiment already has one.
    """
    cases = hunk_replay_script.resolve_cases(experiment_id, repo_root=repo_root, db_path=db_path)
    stored = {(u["file"], u["symbol"]) for u in lsh.stored_units(
        conn, experiment_id, variant, host=HOST_HOME_GPU)}
    for case in cases:
        if (case["unit"].file, case["unit"].symbol) not in stored:
            return case
    return None


def _pending_case(conn: sqlite3.Connection, digest: str) -> sqlite3.Row | None:
    """The newest uncollected bake-off case for *digest* that is still in flight, if any.

    In flight means its job is ``queued`` or ``answered`` (waiting for
    ``--collect``), or the submission never finished (status ``submitting``).
    Expired and fallback jobs are not in flight - that case may be sent again.
    """
    return conn.execute(
        """
        SELECT c.job_id, c.status AS case_status, j.status AS job_status
        FROM local_bakeoff_home_gpu_cases AS c
        LEFT JOIN home_gpu_jobs AS j ON j.job_id = c.job_id
        WHERE c.input_sha256 = ? AND c.collected_at IS NULL
          AND (j.status IN ('queued', 'answered')
               OR (j.job_id IS NULL AND c.status = ?))
        ORDER BY c.created_at DESC, c.job_id DESC LIMIT 1
        """,
        (digest, CASE_SUBMITTING),
    ).fetchone()


def _reconcile_submitting(conn: sqlite3.Connection) -> None:
    """Settle cases a crash left in ``submitting`` although ``submit_job`` finished.

    A job that fell back to the VM (or was dropped) or already expired must not
    be re-submitted under its id: the fallback would queue the VM work a second
    time. Only cases without a job row, or with a still ``queued`` one (the
    mailbox file may be missing), stay ``submitting`` and are resumed.
    """
    conn.execute(
        f"""
        UPDATE local_bakeoff_home_gpu_cases
        SET status = CASE (SELECT j.status FROM home_gpu_jobs AS j
                           WHERE j.job_id = local_bakeoff_home_gpu_cases.job_id)
                     WHEN 'expired' THEN '{CASE_SUBMITTED}' ELSE '{CASE_FALLBACK}' END
        WHERE status = ? AND job_id IN (
            SELECT job_id FROM home_gpu_jobs
            WHERE status IN ('fallback', 'home_gpu_expired', 'expired'))
        """,
        (CASE_SUBMITTING,),
    )


def submit_home_gpu_bakeoff(
    fixture: list[dict[str, Any]],
    *,
    db_path: str,
    repo_root: str = str(ROOT),
    mailbox_dir: Path | str,
    variant: str | None = None,
    deadline_s: int = home_gpu_jobs.DEFAULT_DEADLINE_S,
    arm: str = hunk_replay_script.ARM_OFF,
    commit: bool = True,
    now: datetime | None = None,
    submit_fn: Callable[..., str] | None = None,
    payload_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Submit one ``bakeoff_prompt`` job per bake-off fixture case via the home GPU (#762).

    Every case goes through :func:`modules.home_gpu.submit_job` (the canonical
    entry point: it tracks the job in ``home_gpu_jobs`` and falls back to the VM
    path when the PC counts as off). Returns at once and writes **no** rows;
    :func:`collect_home_gpu_bakeoff` does that once the PC answered. The
    payload per case is the micro-task prompt plus the base commit id only (the
    same shape as the hunk-replay lane, #858) - the PC works from its own clone
    at that base commit. With *arm* ``on`` (#1018) and the SR grammar enabled,
    the payload also carries the GBNF ``grammar`` field for the unit's file.

    Crash and re-run safety: identical to the hunk-replay lane - the case row
    (with its payload) is committed under a fresh job id *before* ``submit_job``
    runs, a case whose job is still queued or answered-but-not-collected is not
    sent again, and a case whose every unit already has a ``host='home-gpu'``
    row is skipped. Raises ``HomeGpuDisabled`` before anything is written when
    ``NEXUS_HOME_GPU`` is not ``1``.
    """
    if not home_gpu.home_gpu_enabled():
        raise home_gpu.HomeGpuDisabled(
            f"{home_gpu_jobs.ENV_FLAG}=1 is not set; home-GPU jobs are off")
    if (not isinstance(fixture, list) or not fixture
            or any(not isinstance(item, dict) for item in fixture)):
        raise ValueError("bakeoff fixture must be a non-empty list of experiment_id entries")
    if arm not in hunk_replay_script.ARMS:
        raise ValueError(f"arm must be one of {hunk_replay_script.ARMS}, got {arm!r}")
    variant = variant or lsr.prompt_variant()
    submit = submit_fn or home_gpu.submit_job
    build = payload_fn or (lambda case: hunk_replay_script.hunk_case_payload(case, arm=arm))
    conn = init_db(db_path)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_home_gpu_schema(conn)
        _ensure_bakeoff_schema(conn)
        home_gpu.expire_jobs(conn, now)
        _reconcile_submitting(conn)
        conn.commit()
        report: list[dict[str, Any]] = []
        counts = {"submitted": 0, "fallback": 0, "rejected": 0, "skipped": 0, "errors": 0}
        for item in fixture:
            try:
                experiment_id = fixture_experiment_id(item, db_path)
            except (TypeError, ValueError) as exc:
                counts["errors"] += 1
                report.append({"status": "fixture_error",
                               "error": f"{type(exc).__name__}: {exc}"})
                continue
            entry: dict[str, Any] = {"experiment_id": experiment_id}
            report.append(entry)
            try:
                case = next_bakeoff_case(conn, experiment_id, repo_root=repo_root,
                                         db_path=db_path, variant=variant)
            except Exception as exc:  # noqa: BLE001 - one bad experiment must not stop the others
                logger.warning("bake-off --via home-gpu: %s: %s", experiment_id, exc)
                counts["errors"] += 1
                entry.update(status="fixture_error", error=f"{type(exc).__name__}: {exc}")
                continue
            if case is None:
                entry.update(status="skipped", reason="every unit already has a home-gpu row")
                counts["skipped"] += 1
                continue
            unit = case["unit"]
            entry.update(file=unit.file, symbol=unit.symbol)
            try:
                payload = build(case)
                body = home_gpu.payload_body(payload)
            except home_gpu.PayloadRejected as exc:
                entry.update(status="rejected", error=str(exc))
                counts["rejected"] += 1
                continue
            except Exception as exc:  # noqa: BLE001 - one bad case must not stop the others
                entry.update(status="fixture_error", error=f"{type(exc).__name__}: {exc}")
                counts["errors"] += 1
                continue
            digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
            if _pending_case(conn, digest) is not None:
                entry.update(status="skipped", reason="already in flight")
                counts["skipped"] += 1
                continue
            job_id = home_gpu_jobs._new_job_id(now or datetime.now(timezone.utc))
            conn.execute(
                "INSERT INTO local_bakeoff_home_gpu_cases "
                "(job_id, created_at, experiment_id, file, symbol, prompt_variant, "
                " base_commit, input_sha256, payload_json, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job_id, hunk_replay_script._now_iso(now), experiment_id, unit.file, unit.symbol,
                 variant, case["base"], digest, body, CASE_SUBMITTING),
            )
            conn.commit()
            entry["job_id"] = job_id
            try:
                result = submit(conn, KIND, payload, deadline_s,
                                mailbox_dir=mailbox_dir, commit=commit, now=now, job_id=job_id)
            except Exception as exc:  # noqa: BLE001 - stays 'submitting', resumed next run
                conn.execute(
                    "UPDATE local_bakeoff_home_gpu_cases SET error=? WHERE job_id=?",
                    (f"{type(exc).__name__}: {exc}", job_id),
                )
                conn.commit()
                entry.update(status="submitting", error=f"{type(exc).__name__}: {exc}")
                counts["errors"] += 1
                continue
            status = CASE_FALLBACK if result == home_gpu.FALLBACK else CASE_SUBMITTED
            conn.execute(
                "UPDATE local_bakeoff_home_gpu_cases SET status=?, error=NULL WHERE job_id=?",
                (status, job_id),
            )
            conn.commit()
            entry["status"] = status
            counts["fallback" if status == CASE_FALLBACK else "submitted"] += 1
        return {"via": HOST_HOME_GPU, "kind": KIND, "prompt_variant": variant,
                "jobs": report, **counts}
    finally:
        conn.close()


def _uncollected_bakeoff_cases(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT c.*, j.status AS job_status, j.model AS job_model, j.seconds AS job_seconds,
               j.prompt_tokens AS job_prompt_tokens, j.completion_tokens AS job_completion_tokens,
               j.answer_sha256 AS answer_sha256, j.answer_path AS answer_path
        FROM local_bakeoff_home_gpu_cases AS c
        LEFT JOIN home_gpu_jobs AS j ON j.job_id = c.job_id
        WHERE c.collected_at IS NULL
        ORDER BY c.created_at, c.job_id
        """
    ).fetchall()


def collect_home_gpu_bakeoff(
    *,
    db_path: str,
    repo_root: str = str(ROOT),
    mailbox_dir: Path | str | None = None,
    variant: str | None = None,
    collect_fn: Callable[..., int] | None = None,
    score_fn: Callable[..., dict[str, Any]] | None = None,
    test_runner: Callable[[str, list[str], float], lsr.MergedTestRun] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Score answered home-GPU bake-off jobs into ``local_replay_units`` rows (``host='home-gpu'``).

    With *mailbox_dir* and ``NEXUS_HOME_GPU=1`` pending outbox replies are
    collected first (:func:`modules.home_gpu.collect.collect_replies`, the call
    the mailbox poll makes, answers under ``<repo_root>/state``). Then every
    submitted bake-off case whose ``home_gpu_jobs`` row is ``answered`` is scored
    with the same checker and SR applier as the VM path
    (:func:`scripts.hunk_replay.score_home_gpu_hunk`: the answer's SEARCH/REPLACE
    blocks are applied in a temporary worktree at the base commit and the case's
    merged tests decide) and one normal replay row per case is written with
    ``host='home-gpu'``. Queued, expired, fallback and never-submitted cases are
    reported as ``waiting`` and never scored; a later ``--collect`` picks them
    up once answered.

    Crash and re-run safety: scoring writes nothing. The rows and the
    ``collected_at`` marks of their cases are written in one ``BEGIN IMMEDIATE``
    transaction that first re-checks which cases are still uncollected, so an
    interrupted run writes nothing and a repeated run never writes a case twice.
    """
    conn = init_db(db_path)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_home_gpu_schema(conn)
        _ensure_bakeoff_schema(conn)
        conn.commit()
        if mailbox_dir is not None and home_gpu.home_gpu_enabled():
            (collect_fn or collect_replies)(mailbox_dir, conn, Path(repo_root) / "state")
            conn.commit()
        score = score_fn or (lambda case, answer: hunk_replay_script.score_home_gpu_hunk(
            case, answer, repo_root=repo_root, db_path=db_path, test_runner=test_runner))
        scored: list[dict[str, Any]] = []
        waiting: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        for case in _uncollected_bakeoff_cases(conn):
            job_id = str(case["job_id"])
            if case["job_status"] != "answered" or not case["answer_path"]:
                waiting.append({"job_id": job_id, "experiment_id": str(case["experiment_id"]),
                                "file": str(case["file"]), "symbol": str(case["symbol"]),
                                "status": case["job_status"] or case["status"]})
                continue
            try:
                raw = Path(str(case["answer_path"])).read_bytes()
            except OSError as exc:
                skipped.append({"job_id": job_id, "reason": f"answer file unreadable: {exc}"})
                continue
            if case["answer_sha256"] and hashlib.sha256(raw).hexdigest() != case["answer_sha256"]:
                skipped.append({"job_id": job_id,
                                "reason": "answer file does not match its recorded sha256"})
                continue
            try:
                outcome = score(dict(case), raw.decode("utf-8"))
            except Exception as exc:  # noqa: BLE001 - one bad case must not stop the others
                outcome = {"status": lsh.UNIT_ERROR, "error": f"{type(exc).__name__}: {exc}"}
            scored.append({"job_id": job_id, "case": case, "outcome": outcome})

        written: list[dict[str, Any]] = []
        if scored:
            conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            try:
                ids = [entry["job_id"] for entry in scored]
                still = {str(r[0]) for r in conn.execute(
                    "SELECT job_id FROM local_bakeoff_home_gpu_cases WHERE collected_at IS NULL "
                    f"AND job_id IN ({','.join('?' for _ in ids)})", ids)}
                for entry in scored:
                    if entry["job_id"] not in still:
                        skipped.append({"job_id": entry["job_id"], "reason": "already collected"})
                        continue
                    case = entry["case"]
                    columns, values = hunk_replay_script._case_row(case, entry["outcome"])
                    placeholders = ", ".join("?" for _ in columns)
                    updates = ", ".join(f"{c}=excluded.{c}" for c in columns if c != "experiment_id")
                    conn.execute(
                        f"INSERT INTO local_replay_units ({', '.join(columns)}) VALUES ({placeholders}) "
                        f"ON CONFLICT(experiment_id, file, symbol, prompt_variant, host) DO UPDATE SET {updates}",
                        values,
                    )
                    conn.execute(
                        "UPDATE local_bakeoff_home_gpu_cases SET collected_at=?, status=? "
                        "WHERE job_id=? AND collected_at IS NULL",
                        (hunk_replay_script._now_iso(now), CASE_COLLECTED, entry["job_id"]),
                    )
                    written.append({"job_id": entry["job_id"],
                                    "experiment_id": str(case["experiment_id"]),
                                    "file": str(case["file"]), "symbol": str(case["symbol"]),
                                    "host": HOST_HOME_GPU, **entry["outcome"]})
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return {"via": HOST_HOME_GPU, "kind": KIND,
                "prompt_variant": variant or lsr.prompt_variant(),
                "written": len(written), "waiting": waiting, "skipped": skipped, "rows": written}
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("candidates", nargs="*",
                        help="downloaded GGUF filenames, in scoring order (vm mode)")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--via", choices=(HOST_VM, HOST_HOME_GPU), default=HOST_VM,
                        help="vm: run the bake-off here; home-gpu: submit bakeoff_prompt jobs")
    parser.add_argument("--arm", choices=hunk_replay_script.ARMS,
                        default=hunk_replay_script.ARM_OFF,
                        help="SR grammar probe arm for home-gpu jobs (#1018): on adds the "
                             "GBNF grammar field to the payload, off omits it")
    parser.add_argument("--collect", action="store_true",
                        help="collect answered home-gpu jobs into host=home-gpu replay rows")
    parser.add_argument("--mailbox-dir", default=hunk_replay_script._default_mailbox_dir(),
                        help="mailbox working copy (default: AGENT_MAILBOX_REPO_PATH)")
    parser.add_argument("--variant", default=None, help="prompt variant label")
    parser.add_argument("--deadline-s", type=int, default=home_gpu_jobs.DEFAULT_DEADLINE_S)
    parser.add_argument("--no-commit", action="store_true",
                        help="write the mailbox job file without committing/pushing it")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.collect:
        if not args.mailbox_dir:
            parser.error("--collect needs --mailbox-dir (or AGENT_MAILBOX_REPO_PATH)")
        report = collect_home_gpu_bakeoff(
            db_path=args.db_path, repo_root=args.repo_root, mailbox_dir=args.mailbox_dir,
            variant=args.variant,
        )
        print(json.dumps(report, indent=2, default=str))
        return 0

    if args.via == HOST_HOME_GPU:
        if not args.mailbox_dir:
            parser.error("--via home-gpu needs --mailbox-dir (or AGENT_MAILBOX_REPO_PATH)")
        fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
        if (not isinstance(fixture, list) or not fixture
                or any(not isinstance(item, dict) for item in fixture)):
            parser.error("--via home-gpu needs a fixture of experiment_id entries")
        report = submit_home_gpu_bakeoff(
            fixture, db_path=args.db_path, repo_root=args.repo_root,
            mailbox_dir=args.mailbox_dir, variant=args.variant, deadline_s=args.deadline_s,
            arm=args.arm, commit=not args.no_commit,
        )
        print(json.dumps(report, indent=2, default=str))
        return 0

    if not args.candidates:
        parser.error("candidates are required unless --via home-gpu or --collect is used")
    report = run_bakeoff(args.candidates, repo_root=args.repo_root, db_path=args.db_path,
                         fixture_path=args.fixture, url=args.url, seed=args.seed,
                         timeout=args.timeout)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
