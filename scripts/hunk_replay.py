#!/usr/bin/env python3
"""Hunk-level shadow replay driver (#649) with a home-GPU lane (#858).

Default (``--via vm``) runs the VM hunk replay for the given experiments
(:func:`modules.local_shadow_replay_hunks.replay_hunks`); without experiment
ids it runs one sweep step (:func:`modules.local_shadow_replay.replay_next`).

``--via home-gpu`` sends one ``hunk_replay`` batch job per hunk case to the
owner's PC through :func:`modules.home_gpu.submit_job` (the canonical entry
point, which tracks the job in ``home_gpu_jobs`` and falls back to the VM path
when the PC counts as off). The payload is the micro-task prompt plus the base
commit id only - no repo data beyond what the VM path already sends to the
local model; the PC works from its own clone of this repository at that base
commit. This mode writes **no** replay rows.

``--collect`` picks up the answered jobs: each answer is a SEARCH/REPLACE edit,
which is applied with the existing SR applier
(:func:`modules.local_edit_format.edits_to_diff` +
:func:`modules.local_coding_worker.apply_and_check`) in a temporary worktree at
the base commit, then the case's merged tests run and the normal
``local_replay_units`` row is written with ``host='home-gpu'``. The PC only
drafts text; Nexus applies the edit and the tests decide. Unanswered jobs write
no row; a malformed reply writes a format-failure row, as the VM path does.

``--arm off|on`` (#1017, part 1 of #707) runs the SR-grammar probe arm: it sets
``NEXUS_LOCAL_SR_GRAMMAR=0``/``1`` for the duration of the run only and labels
the rows with the variant ``sr_off``/``sr_on``. Other seeds append ``_s<seed>``.
``--resume`` skips units with a scored row for the selected arm and seed,
so a run interrupted by a tick or a reboot can continue where it stopped.
:func:`modules.sr_grammar_probe.compare` compares the two arms' rows.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import home_gpu  # noqa: E402
from modules import local_shadow_replay as lsr  # noqa: E402
from modules import local_shadow_replay_hunks as lsh  # noqa: E402
from modules import sr_grammar  # noqa: E402
from modules.home_gpu import jobs as home_gpu_jobs  # noqa: E402
from modules.home_gpu.collect import _ensure_schema as _ensure_home_gpu_schema  # noqa: E402
from modules.home_gpu.collect import collect_replies  # noqa: E402
from modules.local_edit_format import EditFormatError, edits_to_diff  # noqa: E402
from modules.run_store import DEFAULT_DB_PATH, init_db  # noqa: E402

logger = logging.getLogger(__name__)

KIND = "hunk_replay"
HOST_VM = lsh.HOST_VM
HOST_HOME_GPU = lsh.HOST_HOME_GPU

# The case table lives next to the replay tables; created on demand so a
# database whose schema predates #858 works too. Individual statements on
# purpose: executescript would COMMIT a pending transaction.
_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS local_replay_home_gpu_cases (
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
    CREATE INDEX IF NOT EXISTS idx_local_replay_home_gpu_cases_input
        ON local_replay_home_gpu_cases(input_sha256)
    """,
)


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the case table when missing; never commits a caller transaction."""
    found = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE name = 'local_replay_home_gpu_cases'"
    ).fetchone()[0]
    if found:
        return
    for statement in _SCHEMA_STATEMENTS:
        conn.execute(statement)


def _now_iso(now: datetime | None = None) -> str:
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- case resolution and payloads --------------------------------------------

def resolve_cases(experiment_id: str, *, repo_root: str, db_path: str) -> list[dict[str, Any]]:
    """Every hunk case of *experiment_id*: one entry per unit, with its context.

    Raises ``ValueError`` for an unknown, unmerged or unpaid experiment and
    for a diff without non-test Python code.
    """
    conn = lsr._connect(db_path)
    try:
        row, adoption = lsr._load(conn, experiment_id)
        goal = str(row["goal"] or "")
        base = str(row["base_commit_sha"]).strip()
    finally:
        conn.close()
    old, new = lsr.merged_range(repo_root, adoption["integrated_commit_sha"],
                                adoption["experiment_commit_sha"], base)
    units = lsh.hunk_units(repo_root, old, new)
    if not units:
        raise ValueError("the merged diff changes no non-test Python code")
    summary = lsr._git(repo_root, ["show", "-s", "--format=%s", new]).stdout.strip()
    title = lsh.issue_title(goal)
    return [{
        "experiment_id": experiment_id, "unit": unit, "old": old, "new": new,
        "base": base, "title": title, "summary": summary,
    } for unit in units]


def hunk_case_payload(case: dict[str, Any]) -> dict[str, Any]:
    """The ``hunk_replay`` payload for one case: the prompt plus the base commit id only.

    No repo data beyond what the VM path already sends to the local model: the
    prompt is the micro-task (issue title, goal line, file and symbol); the PC
    reads the file content from its own clone at ``base_commit``.
    """
    unit = case["unit"]
    prompt = lsh.micro_task(case["title"], case["summary"], unit, reduced=False) + REPLY_INSTRUCTIONS
    return {"base_commit": case["base"], "prompt": prompt}


# ---- submission (#858 --via home-gpu) ----------------------------------------

def _pending_case(conn: sqlite3.Connection, digest: str) -> sqlite3.Row | None:
    """The newest uncollected case for *digest* that is still in flight, if any.

    In flight means its job is ``queued`` or ``answered`` (waiting for
    ``--collect``), or the submission never finished (status ``submitting``).
    Expired and fallback jobs are not in flight - that case may be sent again.
    """
    return conn.execute(
        """
        SELECT c.job_id, c.status AS case_status, j.status AS job_status
        FROM local_replay_home_gpu_cases AS c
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
        UPDATE local_replay_home_gpu_cases
        SET status = CASE (SELECT j.status FROM home_gpu_jobs AS j
                           WHERE j.job_id = local_replay_home_gpu_cases.job_id)
                     WHEN 'expired' THEN '{CASE_SUBMITTED}' ELSE '{CASE_FALLBACK}' END
        WHERE status = ? AND job_id IN (
            SELECT job_id FROM home_gpu_jobs
            WHERE status IN ('fallback', 'home_gpu_expired', 'expired'))
        """,
        (CASE_SUBMITTING,),
    )


def submit_home_gpu_hunks(
    experiment_ids: list[str],
    *,
    db_path: str,
    repo_root: str = str(ROOT),
    mailbox_dir: Path | str,
    variant: str | None = None,
    deadline_s: int = home_gpu_jobs.DEFAULT_DEADLINE_S,
    commit: bool = True,
    now: datetime | None = None,
    submit_fn: Callable[..., str] | None = None,
    payload_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Submit one ``hunk_replay`` job per hunk case via the home GPU (#858).

    Every case goes through :func:`modules.home_gpu.submit_job` (the canonical
    entry point: it tracks the job in ``home_gpu_jobs`` and falls back to the VM
    path when the PC counts as off). Returns at once and writes **no** replay
    rows; :func:`collect_home_gpu_hunks` does that once the PC answered.

    Crash and re-run safety: the case row (with its payload) is committed under
    a fresh job id *before* ``submit_job`` runs. A run interrupted between the
    two leaves the case in ``submitting``; the next run re-submits it under the
    same job id, which ``submit_job`` turns into a republish, never a second
    job. A case whose job is still queued or answered-but-not-collected is not
    sent again. Raises ``HomeGpuDisabled`` before anything is written when
    ``NEXUS_HOME_GPU`` is not ``1``.
    """
    if not home_gpu.home_gpu_enabled():
        raise home_gpu.HomeGpuDisabled(
            f"{home_gpu_jobs.ENV_FLAG}=1 is not set; home-GPU jobs are off")
    variant = variant or lsr.prompt_variant()
    submit = submit_fn or home_gpu.submit_job
    build = payload_fn or hunk_case_payload
    conn = init_db(db_path)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_home_gpu_schema(conn)
        _ensure_schema(conn)
        home_gpu.expire_jobs(conn, now)
        _reconcile_submitting(conn)
        conn.commit()
        report: list[dict[str, Any]] = []
        counts = {"submitted": 0, "fallback": 0, "rejected": 0, "skipped": 0, "errors": 0}
        for experiment_id in experiment_ids:
            try:
                cases = resolve_cases(experiment_id, repo_root=repo_root, db_path=db_path)
            except Exception as exc:  # noqa: BLE001 - one bad experiment must not stop the others
                logger.warning("hunk replay --via home-gpu: %s: %s", experiment_id, exc)
                counts["errors"] += 1
                report.append({"experiment_id": experiment_id, "status": "fixture_error",
                               "error": f"{type(exc).__name__}: {exc}"})
                continue
            for case in cases:
                unit = case["unit"]
                entry = {"experiment_id": experiment_id, "file": unit.file, "symbol": unit.symbol}
                report.append(entry)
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
                    "INSERT INTO local_replay_home_gpu_cases "
                    "(job_id, created_at, experiment_id, file, symbol, prompt_variant, "
                    " base_commit, input_sha256, payload_json, status) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (job_id, _now_iso(now), experiment_id, unit.file, unit.symbol, variant,
                     case["base"], digest, body, CASE_SUBMITTING),
                )
                conn.commit()
                entry["job_id"] = job_id
                try:
                    result = submit(conn, KIND, payload, deadline_s,
                                    mailbox_dir=mailbox_dir, commit=commit, now=now, job_id=job_id)
                except Exception as exc:  # noqa: BLE001 - stays 'submitting', resumed next run
                    conn.execute(
                        "UPDATE local_replay_home_gpu_cases SET error=? WHERE job_id=?",
                        (f"{type(exc).__name__}: {exc}", job_id),
                    )
                    conn.commit()
                    entry.update(status="submitting", error=f"{type(exc).__name__}: {exc}")
                    counts["errors"] += 1
                    continue
                status = CASE_FALLBACK if result == home_gpu.FALLBACK else CASE_SUBMITTED
                conn.execute(
                    "UPDATE local_replay_home_gpu_cases SET status=?, error=NULL WHERE job_id=?",
                    (status, job_id),
                )
                conn.commit()
                entry["status"] = status
                counts["fallback" if status == CASE_FALLBACK else "submitted"] += 1
        return {"via": HOST_HOME_GPU, "prompt_variant": variant, "jobs": report, **counts}
    finally:
        conn.close()


# ---- collection (#858 --collect) ----------------------------------------------

def _uncollected_cases(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT c.*, j.status AS job_status, j.model AS job_model, j.seconds AS job_seconds,
               j.prompt_tokens AS job_prompt_tokens, j.completion_tokens AS job_completion_tokens,
               j.answer_sha256 AS answer_sha256, j.answer_path AS answer_path
        FROM local_replay_home_gpu_cases AS c
        LEFT JOIN home_gpu_jobs AS j ON j.job_id = c.job_id
        WHERE c.collected_at IS NULL
        ORDER BY c.created_at, c.job_id
        """
    ).fetchall()


def score_home_gpu_hunk(
    case: dict[str, Any],
    answer: str,
    *,
    repo_root: str,
    db_path: str,
    test_runner: Callable[[str, list[str], float], lsr.MergedTestRun] | None = None,
) -> dict[str, Any]:
    """Apply one answered SR edit and run the case's tests; the row fields.

    The temporary worktree starts at the merged commit (the merged-tree
    baseline of the case's tests runs first, exactly like the VM path), is then
    reset to the base commit the PC was told to work from, the answer's
    SEARCH/REPLACE blocks are applied with the existing SR applier
    (:func:`modules.local_edit_format.edits_to_diff` plus
    :func:`modules.local_coding_worker.apply_and_check`, restricted to the
    unit's file), the merged tests are imported and the case's tests run. A
    malformed reply (no SEARCH/REPLACE blocks, or one that does not apply) is a
    format-failure row, as the VM path records it.
    """
    from modules.local_coding_worker import apply_and_check

    experiment_id = str(case["experiment_id"])
    conn = lsr._connect(db_path)
    try:
        row, adoption = lsr._load(conn, experiment_id)
        base = str(case.get("base_commit") or row["base_commit_sha"] or "").strip()
    finally:
        conn.close()
    old, new = lsr.merged_range(repo_root, adoption["integrated_commit_sha"],
                                adoption["experiment_commit_sha"], base)
    unit = next((u for u in lsh.hunk_units(repo_root, old, new)
                 if u.file == case["file"] and u.symbol == case["symbol"]), None)
    if unit is None:
        raise ValueError(f"the merged diff has no unit {case['file']}:{case['symbol']}")
    changes = lsr.merged_test_changes(repo_root, old, new)
    tests = lsh.unit_test_files(repo_root, new, changes, unit.file)
    module = lsh.module_name(unit.file)
    runner = test_runner or (lambda wt, t, timeout, _m=module: lsh.run_unit_tests(wt, t, _m, timeout))
    tests_timeout = lsr.tests_timeout_seconds()
    patch_timeout = min(lsr.offline_local_call_timeout_seconds(), lsh.unit_timeout_seconds())

    outcome: dict[str, Any] = {
        "status": lsh.UNIT_SCORED, "applied": 0, "compiled": 0, "has_tests": 0,
        "tests_passed": 0, "tests_total": 0, "tests_ok": 0, "overlap": 0.0,
        "rounds": 1, "format_rounds": 0, "error": None,
    }
    worktree = lsr._create_worktree(repo_root, new)
    try:
        # Baseline on the merged tree: the case counts as tested only when the
        # merged tests pass there (same rule as the VM path).
        baseline = (runner(worktree, tests, tests_timeout) if tests
                    else lsr.MergedTestRun(0, 0, "no merged tests touch this module"))
        outcome["has_tests"] = int(lsh._all_passed(baseline))
        notes: list[str] = []
        if not outcome["has_tests"]:
            notes.append("not tested: " + (baseline.error or
                                            f"merged tests fail on the merged tree "
                                            f"({baseline.passed}/{baseline.total})"))
        # The PC worked from the base commit: reset the worktree there.
        lsr._git(worktree, ["reset", "-q", "--hard", base], timeout=120)
        lsr._git(worktree, ["clean", "-q", "-ffdx"], timeout=120)
        base_text = lsr._source_at(repo_root, base, unit.file)
        try:
            diff = edits_to_diff(answer, worktree, patch_timeout, allowed_paths={unit.file})
        except EditFormatError as exc:
            # A malformed reply: a format-failure row, as the VM path records it.
            outcome.update(status=lsh.UNIT_ERROR, format_rounds=1,
                           error=f"edit_format: local model SEARCH/REPLACE edits were "
                                 f"rejected: {exc}")
            return outcome
        try:
            apply_and_check(str(diff), worktree, patch_timeout, allowed_paths={unit.file})
        except Exception as exc:  # noqa: BLE001 - a rejected edit is a failed unit, not a crash
            outcome.update(status=lsh.UNIT_ERROR,
                           error=f"{type(exc).__name__}: {exc}"[:lsr._MAX_ERROR_CHARS])
            return outcome
        changed = lsr._changed_paths(worktree)
        outcome["applied"] = int(bool(changed))
        outcome["compiled"] = int(bool(changed) and lsr._compiles(worktree, changed))
        applied_text = lsh._read_text(worktree, unit.file)
        outcome["overlap"] = round(lsh.changed_line_overlap(
            lsh._change_set(unit.start_text, unit.merged_text),
            lsh._change_set(base_text, applied_text)), 6)
        if not outcome["applied"]:
            notes.append("the PC edit did not change this unit")
        elif not outcome["compiled"]:
            notes.append("the edited file does not compile")
        # Only now the merged tests come in; the PC never saw them.
        lsr.import_merged_tests(repo_root, worktree, new, changes)
        if outcome["applied"] and outcome["compiled"] and outcome["has_tests"]:
            run = runner(worktree, tests, tests_timeout)
            outcome["tests_total"], outcome["tests_ok"] = int(run.total), int(run.passed)
            outcome["tests_passed"] = int(lsh._all_passed(run))
            if run.error:
                notes.append(run.error)
        outcome["error"] = "; ".join(notes)[:lsr._MAX_ERROR_CHARS] if notes else None
        return outcome
    finally:
        lsr.remove_worktree(repo_root, worktree)


def _case_row(case: sqlite3.Row, outcome: dict[str, Any]) -> tuple[list[str], list[Any]]:
    """The ``local_replay_units`` column values for one collected case (host='home-gpu')."""
    columns = [
        "experiment_id", "file", "symbol", "prompt_variant", "host", "model", "status",
        "applied", "compiled", "has_tests", "tests_passed", "tests_total", "tests_ok",
        "overlap", "seconds", "rounds", "prompt_tokens", "cached_tokens", "sr_grammar",
        "format_rounds", "generation_tokens_per_second", "error", "attempts",
        "created_at", "finished_at",
    ]
    seconds = float(case["job_seconds"] or 0.0)
    completion = int(case["job_completion_tokens"] or 0)
    generation_tps = (round(completion / seconds, 3) if seconds > 0 and completion > 0 else None)
    values = [
        str(case["experiment_id"]), str(case["file"]), str(case["symbol"]),
        str(case["prompt_variant"]), HOST_HOME_GPU, str(case["job_model"] or HOST_HOME_GPU),
        str(outcome.get("status") or lsh.UNIT_ERROR), int(outcome.get("applied") or 0),
        int(outcome.get("compiled") or 0), int(outcome.get("has_tests") or 0),
        int(outcome.get("tests_passed") or 0), int(outcome.get("tests_total") or 0),
        int(outcome.get("tests_ok") or 0), round(float(outcome.get("overlap") or 0.0), 6),
        round(seconds, 3), int(outcome.get("rounds") or 0),
        int(case["job_prompt_tokens"] or 0), 0, None,
        int(outcome.get("format_rounds") or 0), generation_tps,
        (str(outcome["error"])[:lsr._MAX_ERROR_CHARS] if outcome.get("error") else None),
        1, _now_iso(), _now_iso(),
    ]
    return columns, values


def collect_home_gpu_hunks(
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
    """Score answered home-GPU hunk jobs into ``local_replay_units`` rows (``host='home-gpu'``).

    With *mailbox_dir* and ``NEXUS_HOME_GPU=1`` pending outbox replies are
    collected first (:func:`modules.home_gpu.collect.collect_replies`, the call
    the mailbox poll makes, answers under ``<repo_root>/state``). Then every
    submitted case whose ``home_gpu_jobs`` row is ``answered`` is scored and one
    normal replay row per case is written with ``host='home-gpu'``. Queued,
    expired, fallback and never-submitted cases are reported as ``waiting`` and
    never scored; a later ``--collect`` picks them up once answered.

    Crash and re-run safety: scoring writes nothing. The rows and the
    ``collected_at`` marks of their cases are written in one ``BEGIN IMMEDIATE``
    transaction that first re-checks which cases are still uncollected, so an
    interrupted run writes nothing and a repeated run never writes a case twice.
    """
    conn = init_db(db_path)
    conn.row_factory = sqlite3.Row
    try:
        _ensure_home_gpu_schema(conn)
        _ensure_schema(conn)
        conn.commit()
        if mailbox_dir is not None and home_gpu.home_gpu_enabled():
            (collect_fn or collect_replies)(mailbox_dir, conn, Path(repo_root) / "state")
            conn.commit()
        score = score_fn or (lambda case, answer: score_home_gpu_hunk(
            case, answer, repo_root=repo_root, db_path=db_path, test_runner=test_runner))
        scored: list[dict[str, Any]] = []
        waiting: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        for case in _uncollected_cases(conn):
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
                    "SELECT job_id FROM local_replay_home_gpu_cases WHERE collected_at IS NULL "
                    f"AND job_id IN ({','.join('?' for _ in ids)})", ids)}
                for entry in scored:
                    if entry["job_id"] not in still:
                        skipped.append({"job_id": entry["job_id"], "reason": "already collected"})
                        continue
                    case = entry["case"]
                    columns, values = _case_row(case, entry["outcome"])
                    placeholders = ", ".join("?" for _ in columns)
                    updates = ", ".join(f"{c}=excluded.{c}" for c in columns if c != "experiment_id")
                    conn.execute(
                        f"INSERT INTO local_replay_units ({', '.join(columns)}) VALUES ({placeholders}) "
                        f"ON CONFLICT(experiment_id, file, symbol, prompt_variant, host) DO UPDATE SET {updates}",
                        values,
                    )
                    conn.execute(
                        "UPDATE local_replay_home_gpu_cases SET collected_at=?, status=? "
                        "WHERE job_id=? AND collected_at IS NULL",
                        (_now_iso(now), CASE_COLLECTED, entry["job_id"]),
                    )
                    written.append({"job_id": entry["job_id"],
                                    "experiment_id": str(case["experiment_id"]),
                                    "file": str(case["file"]), "symbol": str(case["symbol"]),
                                    "host": HOST_HOME_GPU, **entry["outcome"]})
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return {"via": HOST_HOME_GPU, "prompt_variant": variant or lsr.prompt_variant(),
                "written": len(written), "waiting": waiting, "skipped": skipped, "rows": written}
    finally:
        conn.close()


# ---- SR grammar probe arms (#1017, part 1 of #707) ---------------------------

#: Variant label per ``--arm``: the two arms of the #707 probe.
ARM_VARIANTS = {"off": "sr_off", "on": "sr_on"}
#: ``NEXUS_LOCAL_SR_GRAMMAR`` value per ``--arm``, set only inside the run.
ARM_ENV_VALUES = {"off": "0", "on": "1"}
#: Keep the canonical arm labels for the default seed.
DEFAULT_SEED = 42


@contextlib.contextmanager
def _arm_environment(arm: str):
    """Set ``NEXUS_LOCAL_SR_GRAMMAR`` for *arm* for the run only.

    The previous value (or its absence) is restored afterwards, even when the
    run raises, so the probe never leaks its arm into the surrounding process.
    """
    name = sr_grammar.ENV_SR_GRAMMAR
    old = os.environ.get(name)
    os.environ[name] = ARM_ENV_VALUES[arm]
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def stored_unit_keys(db_path: str, experiment_id: str, variant: str, *,
                     host: str = HOST_VM) -> set[tuple[str, str]]:
    """The ``(file, symbol)`` pairs that have a scored row for the seed-specific variant."""
    conn = init_db(db_path)
    try:
        return {(str(row[0]), str(row[1])) for row in conn.execute(
            "SELECT file, symbol FROM local_replay_units "
            "WHERE experiment_id=? AND prompt_variant=? AND host=? AND status=?",
            (experiment_id, variant, host, lsh.UNIT_SCORED),
        )}
    finally:
        conn.close()


def pending_cases(experiment_id: str, *, repo_root: str, db_path: str, variant: str,
                  host: str = HOST_VM, resume: bool = False) -> dict[str, list[dict[str, Any]]]:
    """The hunk cases of *experiment_id*, split into ``todo`` and ``done``.

    Without *resume* every case is todo. With *resume* a case is ``done`` when
    its (experiment_id, file, symbol) has a scored row for this variant and seed.
    """
    cases = resolve_cases(experiment_id, repo_root=repo_root, db_path=db_path)
    if not resume:
        return {"todo": cases, "done": []}
    done_keys = stored_unit_keys(db_path, experiment_id, variant, host=host)
    todo, done = [], []
    for case in cases:
        unit = case["unit"]
        (done if (unit.file, unit.symbol) in done_keys else todo).append(case)
    return {"todo": todo, "done": done}


class _SeededReplayClient(lsr._UsageCountingClient):
    def __init__(self, seed: int):
        super().__init__(timeout=min(lsr.offline_local_call_timeout_seconds(), lsh.unit_timeout_seconds()))
        self.seed = seed

    async def chat_completion(self, messages, temperature=0.0, max_tokens=1024, **kwargs):
        kwargs["seed"] = self.seed
        return await super().chat_completion(messages, temperature, max_tokens, **kwargs)


def replay_unit(experiment_id: str, unit: lsh.HunkUnit, *, variant: str, repo_root: str,
                db_path: str, seed: int | None = None) -> dict[str, Any]:
    """Return the requested unit's row, or its execution status if no score was written."""
    key = (unit.file, unit.symbol)
    summary = lsh.replay_hunks(
        experiment_id, repo_root=repo_root, db_path=db_path, variant=variant,
        unit_key=key, client=_SeededReplayClient(seed) if seed is not None else None,
    )
    if summary is None:
        return {"status": "busy"}
    for row in summary["units"]:
        if (row["file"], row["symbol"]) == key:
            if row["status"] != lsh.UNIT_RUNNING or not summary["error"]:
                return row
            break
    return {"status": "error", "error": summary["error"] or "unit row was not written"}


def run_arm(
    experiment_ids: list[str],
    *,
    arm: str | None = None,
    seed: int = DEFAULT_SEED,
    resume: bool = False,
    db_path: str = DEFAULT_DB_PATH,
    repo_root: str = str(ROOT),
    variant: str | None = None,
    host: str = HOST_VM,
    runner: Callable[..., Any] | None = None,
    max_units: int | None = None,
) -> dict[str, Any]:
    """Run one SR-grammar probe arm (#1017): the runner is called per todo unit only.

    With *arm* ``off``/``on`` the run executes inside :func:`_arm_environment`,
    so ``NEXUS_LOCAL_SR_GRAMMAR`` is ``0``/``1`` while the runner runs and the
    previous value is restored afterwards; the variant label is ``sr_off``/
    ``sr_on``. With *resume* every unit that already has a scored row for this variant
    and seed is skipped and reported under ``done``.
    """
    if arm is not None and arm not in ARM_VARIANTS:
        raise ValueError(f"arm must be one of {sorted(ARM_VARIANTS)}, got {arm!r}")
    variant = ARM_VARIANTS.get(arm or "") or variant or lsr.prompt_variant()
    if arm is not None and seed != DEFAULT_SEED:
        variant = f"{variant}_s{seed}"
    if arm is None and seed != DEFAULT_SEED:
        raise ValueError("a custom seed requires an arm")
    if host != HOST_VM and runner is None:
        raise ValueError("the default arm runner only supports the VM host")
    run = runner or replay_unit
    report: dict[str, Any] = {"arm": arm, "variant": variant, "seed": seed if arm is not None else None,
                              "resume": bool(resume), "host": host, "experiments": []}
    environment = _arm_environment(arm) if arm is not None else contextlib.nullcontext()
    with environment:
        for experiment_id in experiment_ids:
            entry: dict[str, Any] = {"experiment_id": experiment_id, "units": [], "done": []}
            report["experiments"].append(entry)
            try:
                pending = pending_cases(experiment_id, repo_root=repo_root, db_path=db_path,
                                        variant=variant, host=host, resume=resume)
            except Exception as exc:  # noqa: BLE001 - one bad experiment must not stop the others
                logger.warning("sr grammar probe: %s: %s", experiment_id, exc)
                entry["error"] = f"{type(exc).__name__}: {exc}"
                continue
            for case in pending["todo"][:max_units]:
                unit = case["unit"]
                record = {"experiment_id": experiment_id, "file": unit.file, "symbol": unit.symbol}
                entry["units"].append(record)
                try:
                    summary = run(experiment_id, unit, variant=variant, repo_root=repo_root,
                                  db_path=db_path, seed=seed if arm is not None else None)
                    result = summary or {}
                    record["status"] = result.get("status", "error")
                    if result.get("error"):
                        record["error"] = result["error"]
                except Exception as exc:  # noqa: BLE001 - one bad unit must not stop the others
                    logger.warning("sr grammar probe: %s %s:%s failed: %s",
                                   experiment_id, unit.file, unit.symbol, exc)
                    record["status"] = "error"
                    record["error"] = f"{type(exc).__name__}: {exc}"
            entry["done"] = [{"experiment_id": experiment_id, "file": case["unit"].file,
                              "symbol": case["unit"].symbol} for case in pending["done"]]
    return report

#: Appended to the micro-task prompt: the PC answers in one shot, so it must
#: return the edit as SEARCH/REPLACE blocks, not prose.
REPLY_INSTRUCTIONS = (
    "\n\nReply with the edit only, as SEARCH/REPLACE blocks for the file named above "
    "(<<<<<<< SEARCH / ======= / >>>>>>> REPLACE), no explanation."
)

CASE_SUBMITTING = "submitting"
CASE_SUBMITTED = "submitted"
CASE_FALLBACK = "fallback"
CASE_COLLECTED = "collected"


# ---- CLI -----------------------------------------------------------------------

def _default_mailbox_dir() -> str | None:
    return os.environ.get("AGENT_MAILBOX_REPO_PATH") or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("experiments", nargs="*",
                        help="experiment ids to replay (default: the next hunk candidate)")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--mailbox-dir", default=_default_mailbox_dir(),
                        help="mailbox working copy (default: AGENT_MAILBOX_REPO_PATH)")
    parser.add_argument("--via", choices=(HOST_VM, HOST_HOME_GPU), default=HOST_VM,
                        help="vm: run the local replay here; home-gpu: submit hunk_replay jobs")
    parser.add_argument("--collect", action="store_true",
                        help="collect answered home-gpu jobs into host=home-gpu replay rows")
    parser.add_argument("--variant", default=None, help="prompt variant label")
    parser.add_argument("--deadline-s", type=int, default=home_gpu_jobs.DEFAULT_DEADLINE_S)
    parser.add_argument("--no-commit", action="store_true",
                        help="write the mailbox job file without committing/pushing it")
    parser.add_argument("--max-units", type=int, default=None,
                        help="vm mode: at most this many new units per experiment")
    parser.add_argument("--arm", choices=tuple(ARM_VARIANTS), default=None,
                        help="SR grammar probe arm (#1017): set NEXUS_LOCAL_SR_GRAMMAR=0/1 for "
                             "this run only and label the rows sr_off/sr_on")
    parser.add_argument("--resume", action="store_true",
                        help="skip scored units for this variant and seed")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="generation seed for the arm run (default: %(default)s)")
    args = parser.parse_args(argv)

    if args.seed != DEFAULT_SEED and args.arm is None:
        parser.error("--seed requires --arm")
    if (args.arm is not None or args.resume) and (args.collect or args.via != HOST_VM):
        parser.error("--arm and --resume are only supported for VM replay")
    if args.max_units is not None and args.max_units < 0:
        parser.error("--max-units must be nonnegative")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.collect:
        if not args.mailbox_dir:
            parser.error("--collect needs --mailbox-dir (or AGENT_MAILBOX_REPO_PATH)")
        report = collect_home_gpu_hunks(
            db_path=args.db_path, repo_root=args.repo_root, mailbox_dir=args.mailbox_dir,
            variant=args.variant,
        )
        print(json.dumps(report, indent=2, default=str))
        return 0

    if args.via == HOST_HOME_GPU:
        if not args.mailbox_dir:
            parser.error("--via home-gpu needs --mailbox-dir (or AGENT_MAILBOX_REPO_PATH)")
        if not args.experiments:
            parser.error("--via home-gpu needs at least one experiment id")
        report = submit_home_gpu_hunks(
            args.experiments, db_path=args.db_path, repo_root=args.repo_root,
            mailbox_dir=args.mailbox_dir, variant=args.variant, deadline_s=args.deadline_s,
            commit=not args.no_commit,
        )
        print(json.dumps(report, indent=2, default=str))
        return 0

    if args.arm is not None or args.resume:
        if not args.experiments:
            parser.error("--arm/--resume need at least one experiment id")
        report = run_arm(
            args.experiments, arm=args.arm, seed=args.seed, resume=args.resume,
            db_path=args.db_path, repo_root=args.repo_root, variant=args.variant,
            max_units=args.max_units,
        )
        print(json.dumps(report, indent=2, default=str))
        return 0

    if args.experiments:
        for experiment_id in args.experiments:
            summary = lsh.replay_hunks(
                experiment_id, repo_root=args.repo_root, db_path=args.db_path,
                variant=args.variant, max_units=args.max_units,
            )
            print(json.dumps(summary, indent=2, default=str))
    else:
        outcome = lsr.replay_next(repo_root=args.repo_root, db_path=args.db_path,
                                  variant=args.variant, unit="hunk")
        print(json.dumps(outcome, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
