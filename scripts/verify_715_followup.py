"""Measure #715 from an offline production snapshot and an append-only cohort ledger."""

import argparse
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from modules.experiment_lessons import (
    LESSONS_SECTION_MAX_CHARS,
    failure_recurrence_for_cohort,
)
from modules.experiment_service.models import _TERMINAL_STATUSES
from modules.implementation_dispatch import TABLE

WINDOW = 20
DEFAULT_LIVE_DB = "/var/lib/nexus/agent.db"
REQUIRED = {
    "experiments": (
        "id created_at ended_at status source_type source_id error test_exit_code "
        "test_output quality_evaluation_json"
    ),
    "experiment_adoptions": "experiment_id status started_at ended_at reason",
    "verification_runs": "experiment_id iteration started_at ended_at status exit_code error output",
    "experiment_lesson_injections": "experiment_id injected_at",
    "runs": "id timestamp run_kind provider input_tokens",
}
DISPATCH_COLUMNS = (
    "id experiment_id started_at stage worker section_chars model input_tokens usage_complete"
)
HISTORICAL_RUNS = """
    SELECT id, timestamp, provider, input_tokens, {dispatch_id} AS dispatch_id FROM runs
    WHERE run_kind IN ('implementation', 'implementation_repair')
      AND provider IN ('codex', 'claude', 'mistral', 'vibe', 'local')
"""


def timestamp(value, location, *, allow_naive=False):
    try:
        # fromisoformat also accepts date-only strings; a boundary needs a time.
        if len(value) < 19:
            raise ValueError
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            if not allow_naive:
                raise ValueError
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (ValueError, TypeError, AttributeError, OverflowError):
        raise ValueError(f"{location}: invalid ISO timestamp") from None


def row_time(row, table, column, *, nullable=False):
    if nullable and row[column] is None:
        return None
    return timestamp(row[column], f"{table}.{column} (row {row[0]})", allow_naive=True)


def check_path(raw, *, other=None):
    original = Path(raw).absolute()
    forbidden = Path("/agent")
    if original.is_relative_to(forbidden):
        raise ValueError("refusing a path in /agent")
    path = original.resolve()
    live = Path(os.environ.get("AGENT_DB_PATH") or DEFAULT_LIVE_DB).absolute()
    if live.is_relative_to(forbidden):
        raise ValueError("cannot validate file identity against a configured live path in /agent")
    if path.is_relative_to(forbidden) or path in (live, Path(DEFAULT_LIVE_DB)):
        raise ValueError("refusing the live database or /agent path")
    paths = (live, Path(DEFAULT_LIVE_DB), other)
    protected_paths = [candidate for candidate in paths if candidate is not None]
    protected_paths += [
        Path(f"{candidate}{suffix}") for candidate in protected_paths
        for suffix in ("-wal", "-shm", "-journal")
    ]
    for protected in protected_paths:
        if path == protected:
            raise ValueError("refusing a protected database or sidecar path")
        try:
            if path.samefile(protected):
                raise ValueError("refusing an alias of the live database or snapshot")
        except FileNotFoundError:
            pass
    return path


def require_columns(conn, table, columns):
    actual = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    missing = set(columns.split()) - actual
    if missing:
        raise ValueError(f"snapshot schema {table}: missing {', '.join(sorted(missing))}")


def read_snapshot(conn):
    if [row[0] for row in conn.execute("PRAGMA quick_check")] != ["ok"]:
        raise ValueError("snapshot failed SQLite quick_check")
    for table, columns in REQUIRED.items():
        require_columns(conn, table, columns)
    telemetry = conn.execute(
        "SELECT 1 FROM sqlite_schema WHERE name=? AND type='table'", (TABLE,)
    ).fetchone() is not None
    if telemetry:
        require_columns(conn, TABLE, DISPATCH_COLUMNS)

    experiments = {}
    experiment_columns = ", ".join(REQUIRED["experiments"].split())
    for row in conn.execute(f"SELECT {experiment_columns} FROM experiments"):
        start = row_time(row, "experiments", "created_at")
        end = row_time(row, "experiments", "ended_at", nullable=True)
        if end is not None and end < start:
            raise ValueError(f"experiments.ended_at precedes creation (row {row[0]})")
        experiments[row["id"]] = (start, end, row)

    adoptions = {}
    outcome_times = {}
    for table in ("verification_runs", "experiment_adoptions"):
        for row in conn.execute(f"SELECT experiment_id, status, started_at, ended_at FROM {table}"):
            nullable = table == "experiment_adoptions"
            start = row_time(row, table, "started_at", nullable=nullable)
            end = row_time(row, table, "ended_at", nullable=nullable)
            if start is not None and end is not None and end < start:
                raise ValueError(f"{table}.ended_at precedes start (experiment {row[0]})")
            if end is not None:
                outcome_times[row[0]] = max(end, outcome_times.get(row[0], end))
            if nullable:
                adoptions[row[0]] = (row["status"], end)

    injections = [
        row_time(row, "experiment_lesson_injections", "injected_at")
        for row in conn.execute("SELECT experiment_id, injected_at FROM experiment_lesson_injections")
    ]
    run_columns = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
    dispatch_id = "implementation_dispatch_id" if "implementation_dispatch_id" in run_columns else "NULL"
    historical = [
        (row_time(row, "runs", "timestamp"), row)
        for row in conn.execute(HISTORICAL_RUNS.format(dispatch_id=dispatch_id))
    ]
    dispatches = [
        (row_time(row, TABLE, "started_at"), row)
        for row in conn.execute(f"SELECT * FROM {TABLE} ORDER BY id")
    ] if telemetry else []
    return experiments, adoptions, outcome_times, injections, historical, dispatches


def cohort_candidates(experiments, adoptions, outcome_times, boundary):
    before, after = [], []
    excluded = 0
    adoption_final = {"adopted", "failed", "needs_review", "interrupted"}
    for experiment_id, (start, end, row) in sorted(
        experiments.items(), key=lambda item: (item[1][0], item[0])
    ):
        adoption = adoptions.get(experiment_id)
        adoption_settled = (
            adoption[0] in adoption_final and adoption[1] is not None
            if adoption is not None else row["status"] != "succeeded"
        )
        settled = end is not None and row["status"] in _TERMINAL_STATUSES and adoption_settled
        if start >= boundary:
            after.append((row, settled))
        elif settled and max(end, outcome_times.get(experiment_id, end)) < boundary:
            before.append(row)
        else:
            excluded += 1
    return before[-WINDOW:], after, excluded


def cohort_record(conn, rows, boundary, block):
    ids = [row["id"] for row in rows]
    identity = hashlib.sha256(json.dumps([boundary, block, ids]).encode()).hexdigest()
    stats = failure_recurrence_for_cohort(conn, rows)
    return dict(block=block, cohort_id=identity, experiment_ids=ids, **stats)


def commit_cohorts(conn, ledger, boundary, evidence, before, after):
    """Freeze outcomes and membership together. SQLite rolls back interrupted batches."""
    with closing(sqlite3.connect(ledger, timeout=10)) as journal, journal:
        journal.execute("BEGIN IMMEDIATE")
        tables = {row[0] for row in journal.execute(
            "SELECT name FROM sqlite_schema WHERE type='table'"
        )}
        if tables - {"issue_848_cohorts"}:
            raise ValueError("ledger must be a dedicated cohort database")
        journal.execute("""
            CREATE TABLE IF NOT EXISTS issue_848_cohorts (
                block INTEGER PRIMARY KEY,
                deployment TEXT NOT NULL,
                evidence TEXT NOT NULL,
                result TEXT NOT NULL
            )
        """)
        records = []
        for block, deployment, saved_evidence, payload in journal.execute(
            "SELECT block, deployment, evidence, result FROM issue_848_cohorts ORDER BY block"
        ):
            if deployment != boundary or saved_evidence != evidence or block != len(records):
                raise ValueError("cohort ledger has a different deployment or invalid block sequence")
            record = json.loads(payload)
            if not isinstance(record, dict) or not isinstance(record.get("experiment_ids"), list):
                raise ValueError("cohort ledger has an invalid record")
            rows = before if block == 0 else [
                row for row, _ in after[(block - 1) * WINDOW:block * WINDOW]
            ]
            if record["experiment_ids"] != [row["id"] for row in rows]:
                raise ValueError("snapshot does not reproduce the saved cohort membership")
            records.append(record)

        def append(rows):
            block = len(records)
            record = cohort_record(conn, rows, boundary, block)
            journal.execute(
                "INSERT INTO issue_848_cohorts VALUES (?, ?, ?, ?)",
                (block, boundary, evidence, json.dumps(record)),
            )
            records.append(record)

        if not records and len(before) == WINDOW:
            append(before)
        if records:
            for offset in range((len(records) - 1) * WINDOW, len(after), WINDOW):
                chunk = after[offset:offset + WINDOW]
                if len(chunk) < WINDOW or not all(settled for _, settled in chunk):
                    break
                append([row for row, _ in chunk])
    return records


def recurrence(conn, ledger, boundary, evidence, experiments, adoptions, outcome_times):
    before, after, excluded = cohort_candidates(experiments, adoptions, outcome_times, boundary)
    records = commit_cohorts(conn, ledger, boundary.isoformat(), evidence, before, after)
    baseline = records[0] if records else None
    comparisons = []

    def rate(cohort):
        return Fraction(cohort["repeated"], cohort["failure_events"])

    for record in records[1:]:
        sufficient = baseline["failure_events"] > 0 and record["failure_events"] > 0
        delta = rate(record) - rate(baseline) if sufficient else None
        comparisons.append({
            **record, "repeat_rate_delta": float(delta) if delta is not None else None,
            "improved": delta < 0 if delta is not None else None,
        })
    outcomes = [record["improved"] for record in comparisons]
    ac1 = False if False in outcomes else True if outcomes and None not in outcomes else None
    return dict(before=baseline, after_blocks=comparisons, baseline_candidates=len(before),
                post_candidates=len(after), excluded_pre_boundary=excluded,
                pending_post_candidates=len(after) - len(comparisons) * WINDOW, ac1=ac1)


def prompt_size_within_budget(boundary, telemetry_since, historical, dispatches, limits):
    rows = []
    linked_dispatches = {row["id"] for _, row in dispatches}
    for stamp, row in dispatches:
        if stamp < boundary:
            continue
        if row["stage"] not in {
            "initial", "local_fallback", "provider_retry", "repair",
            "timing_local_repair", "local_review_fix",
        }:
            raise ValueError(f"{TABLE}: unknown stage (row {row['id']})")
        section = row["section_chars"]
        tokens = row["input_tokens"]
        limit = limits.get((row["worker"], row["model"]))
        section_ok = section <= LESSONS_SECTION_MAX_CHARS if type(section) is int and section >= 0 else None
        tokens_ok = None
        if limit and type(tokens) is int and tokens > 0:
            if tokens > limit["max_input_tokens"]:
                tokens_ok = False
            elif row["usage_complete"] == 1:
                tokens_ok = True
        rows.append(dict(
            id=row["id"], stage=row["stage"], worker=row["worker"], model=row["model"],
            section_chars=section, section_within_budget=section_ok,
            input_tokens=tokens, token_limit=limit, tokens_within_budget=tokens_ok,
        ))

    legacy = [
        row for stamp, row in historical
        if stamp >= boundary and row["dispatch_id"] not in linked_dispatches
    ]
    covered = sum(
        item["section_within_budget"] is not None and item["tokens_within_budget"] is not None
        for item in rows
    )
    complete_interval = telemetry_since is not None and telemetry_since <= boundary and not legacy
    violation = any(
        item["section_within_budget"] is False or item["tokens_within_budget"] is False
        for item in rows
    )
    verdict = False if violation else True if complete_interval and rows and covered == len(rows) else None
    status = "within_budget" if verdict is True else "over_budget" if verdict is False else "insufficient_coverage"
    return dict(
        status=status, within_budget=verdict, complete_interval=complete_interval,
        observation_start=boundary.isoformat(),
        known_eligible_dispatches=len(rows) + len(legacy),
        covered_dispatches=covered, instrumented_dispatches=len(rows),
        historical_audit_attempts=len(legacy),
        historical_audit_attempts_with_usage=sum(row["input_tokens"] > 0 for row in legacy
                                                 if type(row["input_tokens"]) is int),
        dispatches=rows,
    )


def load_limits(path):
    if path is None:
        return {}
    data = json.loads(check_path(path).read_text())
    if not isinstance(data, list):
        raise ValueError("limits must be a JSON array")
    limits = {}
    for entry in data:
        if not isinstance(entry, dict):
            raise ValueError("each limit must be a JSON object")
        fields = [entry.get(key) for key in ("worker", "model", "source")]
        limit = entry.get("max_input_tokens")
        if not all(isinstance(value, str) and value.strip() for value in fields) or (
            type(limit) is not int or limit <= 0
        ):
            raise ValueError("limits require worker, model, source and positive max_input_tokens")
        key = tuple(fields[:2])
        if key in limits:
            raise ValueError("duplicate worker/model limit")
        limits[key] = {"max_input_tokens": limit, "source": fields[2]}
    return limits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get("NEXUS_PROD_DB_SNAPSHOT"), help="offline snapshot")
    parser.add_argument("--boundary", help="verified UTC deployment timestamp for #715")
    parser.add_argument("--deployment-evidence", help="reference to production rollout evidence")
    parser.add_argument("--ledger", help="durable local SQLite cohort ledger")
    parser.add_argument("--telemetry-since", help="verified start of complete dispatch instrumentation")
    parser.add_argument("--prompt-since", help="explicit prospective M2 start; defaults to #715 deployment")
    parser.add_argument("--limits", help="JSON file of approved per-worker/model input-token limits")
    args = parser.parse_args(argv)
    try:
        if not args.db:
            raise ValueError("provide --db or NEXUS_PROD_DB_SNAPSHOT")
        snapshot = check_path(args.db)
        if not snapshot.is_file():
            raise ValueError("snapshot file is missing")
        boundary = timestamp(args.boundary, "--boundary") if args.boundary is not None else None
        telemetry_since = (
            timestamp(args.telemetry_since, "--telemetry-since")
            if args.telemetry_since is not None else None
        )
        prompt_since = (
            timestamp(args.prompt_since, "--prompt-since") if args.prompt_since is not None else boundary
        )
        if prompt_since is not None and (boundary is None or prompt_since < boundary):
            raise ValueError("--prompt-since must be at or after the production deployment boundary")
        if boundary is not None and (not (args.deployment_evidence or "").strip() or not args.ledger):
            raise ValueError("--boundary requires --deployment-evidence and --ledger")
        ledger = check_path(args.ledger, other=snapshot) if args.ledger else None
        limits = load_limits(args.limits)
        with closing(sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True, timeout=10)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN")
            experiments, adoptions, outcome_times, injections, historical, dispatches = read_snapshot(conn)
            first_injection = min(injections, default=None)
            evidence = dict(
                experiments=len(experiments),
                first_recorded_injection=first_injection.isoformat() if first_injection else None,
                known_audit_attempts_since_first_injection=sum(
                    stamp >= first_injection for stamp, _ in historical
                ) if first_injection else None,
                instrumented_dispatches_in_snapshot=len(dispatches),
            )
            if boundary is None:
                print(json.dumps({**evidence, "status": "insufficient_evidence",
                                  "reason": "verified production deployment boundary required"}))
                return 1
            if first_injection and boundary > first_injection:
                raise ValueError("deployment boundary follows the first recorded #715 injection")
            prompt = prompt_size_within_budget(prompt_since, telemetry_since, historical, dispatches, limits)
            m1 = recurrence(conn, ledger, boundary, args.deployment_evidence,
                            experiments, adoptions, outcome_times)
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(json.dumps({"status": "unusable_input", "error": str(exc)}))
        return 2

    ac1, ac2 = m1["ac1"], prompt["within_budget"]
    passed = ac1 is True and ac2 is True
    verdict = dict(ac1_repeat_rate_after_lower_than_before=ac1,
                   ac2_prompt_size_within_budget=ac2, passed=passed)
    print(json.dumps({**evidence, "boundary": boundary.isoformat(), "recurrence": m1,
                      "prompt_size": prompt, "verdict": verdict}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
