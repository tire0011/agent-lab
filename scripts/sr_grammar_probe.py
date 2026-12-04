#!/usr/bin/env python3
"""#707 probe: SR grammar on vs off on the fixed hunk replay set (#649).

Runs the fixed hunk-level replay set twice with the same seed - once with
``NEXUS_LOCAL_SR_GRAMMAR=0`` and once with ``=1`` - and decides the
``NEXUS_LOCAL_SR_GRAMMAR`` default from the numbers
(:func:`modules.sr_grammar.grammar_default_verdict`).

The fixed set is every merged paid experiment with a base commit, in the same
canonical order the sweep (:func:`modules.local_shadow_replay_hunks.
next_hunk_candidate`) walks them. Both arms run greedy with one sample
(``NEXUS_LOCAL_SAMPLES=1``, temperature 0), so the seed is identical and the
only difference between the arms is the grammar constraint.

Every scored unit is appended to ``--out`` as one JSON record (flushed and
fsynced immediately), so an interrupted run keeps what it already measured;
re-running the same command resumes, because the replay skips units and
experiments that are already stored for the arm's variant label.

``--compare`` only reads the ``--out`` records (or the database summaries of
the two arm variants) and prints the ``format_round_rate`` /
``unit_pass_rate`` / ``generation_tokens_per_second`` comparison plus the
verdict. The numbers are meant to be posted on #637 and #694.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import local_shadow_replay as lsr  # noqa: E402
from modules import local_shadow_replay_hunks as lsh  # noqa: E402
from modules.run_store import DEFAULT_DB_PATH  # noqa: E402
from modules.sr_grammar import ENV_SR_GRAMMAR, grammar_default_verdict  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_VARIANT_OFF = "probe707-off"
DEFAULT_VARIANT_ON = "probe707-on"
ARM_OFF = "off"
ARM_ON = "on"
ARMS = (ARM_OFF, ARM_ON)

# Same seed on both arms: one greedy sample (temperature 0, no server seed).
ENV_LOCAL_SAMPLES = "NEXUS_LOCAL_SAMPLES"


def fixed_hunk_replay_set(db_path: str) -> list[str]:
    """The fixed #649 replay set: merged paid experiments with a base commit.

    Canonical order (oldest adoption first), exactly what
    :func:`modules.local_shadow_replay_hunks.next_hunk_candidate` walks, so
    both arms replay the same experiments in the same order.
    """
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            f"""SELECT e.id FROM experiments AS e
                JOIN experiment_adoptions AS a ON a.experiment_id = e.id
                WHERE a.status = ?
                  AND e.implementation_provider IN ({','.join('?' for _ in lsr.PAID_PROVIDERS)})
                  AND TRIM(COALESCE(e.base_commit_sha, '')) != ''
                ORDER BY COALESCE(a.ended_at, a.updated_at, e.created_at), e.id""",
            (lsr.MERGED_ADOPTION_STATUS, *lsr.PAID_PROVIDERS),
        ).fetchall()
        return [str(row["id"]) for row in rows]
    finally:
        conn.close()


def append_record(out_path: str, record: dict[str, Any]) -> None:
    """Append one JSON line to *out_path*, flushed and fsynced at once.

    The record is the unit of durability: an interrupted probe keeps every
    record written so far.
    """
    with open(out_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_records(out_path: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(out_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def unit_record(arm: str, variant: str, summary: dict[str, Any]) -> dict[str, Any]:
    """One incremental ``--out`` record per scored unit of a replay summary."""
    experiment_id = str(summary.get("experiment_id") or "")
    return {
        "kind": "unit",
        "arm": arm,
        "prompt_variant": variant,
        "experiment_id": experiment_id,
        "run_status": summary.get("status"),
        "units": [
            {
                "file": unit.get("file"),
                "symbol": unit.get("symbol"),
                "status": unit.get("status"),
                "rounds": unit.get("rounds"),
                "format_rounds": unit.get("format_rounds"),
                "tests_passed": unit.get("tests_passed"),
                "sr_grammar": unit.get("sr_grammar"),
                "generation_tokens_per_second": unit.get("generation_tokens_per_second"),
                "seconds": unit.get("seconds"),
                "error": unit.get("error"),
            }
            for unit in summary.get("units") or []
        ],
    }


def arm_summaries(db_path: str, variant_off: str, variant_on: str) -> dict[str, dict[str, Any]]:
    """The ``unit_variant_summary`` rows of the two probe variants (vm host)."""
    wanted = {variant_off: ARM_OFF, variant_on: ARM_ON}
    out: dict[str, dict[str, Any]] = {}
    for row in lsh.unit_variant_summary(db_path=db_path):
        arm = wanted.get(str(row.get("prompt_variant")))
        if arm is not None and row.get("host") in (None, lsh.HOST_VM):
            out[arm] = row
    return out


def compare(db_path: str, *, variant_off: str, variant_on: str) -> dict[str, Any]:
    """Compare the two arms from the database summaries and decide the default."""
    summaries = arm_summaries(db_path, variant_off, variant_on)
    off = summaries.get(ARM_OFF) or {}
    on = summaries.get(ARM_ON) or {}
    verdict = grammar_default_verdict(off, on)
    return {
        "variant_off": variant_off,
        "variant_on": variant_on,
        "off": off,
        "on": on,
        "verdict": verdict,
    }


def run_arm(
    arm: str,
    experiments: list[str],
    *,
    db_path: str,
    repo_root: str,
    variant: str,
    out_path: str,
    max_units: int | None = None,
    grammar: bool,
    client: Any | None = None,
    worker_factory: Any | None = None,
    test_runner: Any | None = None,
) -> dict[str, Any]:
    """Replay the fixed set for one arm, appending one record per experiment.

    Resumable: finished experiments and units are skipped by the replay
    itself, so a re-run continues where an interrupted run stopped. *max_units*
    bounds the units this invocation may score in total (across experiments).
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    os.environ[ENV_LOCAL_SAMPLES] = "1"  # greedy, same seed on both arms
    os.environ[ENV_SR_GRAMMAR] = "1" if grammar else "0"
    budget = max_units
    scored = 0
    for experiment_id in experiments:
        if budget is not None and budget <= 0:
            break
        per_experiment = budget
        summary = lsr.replay(
            experiment_id, repo_root=repo_root, db_path=db_path, variant=variant,
            client=client, worker_factory=worker_factory, test_runner=test_runner,
            unit="hunk", max_units=per_experiment,
        )
        if summary is None:
            continue
        record = unit_record(arm, variant, summary)
        record["scored_now"] = int(summary.get("ran_units") or 0)
        append_record(out_path, record)
        scored += record["scored_now"]
        if budget is not None:
            budget -= record["scored_now"]
    return {"arm": arm, "variant": variant, "grammar": grammar,
            "experiments": len(experiments), "scored_now": scored}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--out", help="incremental JSONL record file (run mode)")
    parser.add_argument("--experiments", nargs="*", default=None,
                        help="experiment ids (default: the whole fixed #649 set)")
    parser.add_argument("--max-experiments", type=int, default=None,
                        help="only the first N experiments of the fixed set, per arm")
    parser.add_argument("--max-units", type=int, default=None,
                        help="global unit budget per arm for this invocation")
    parser.add_argument("--arms", default="both", choices=("off", "on", "both"),
                        help="which arm(s) to run")
    parser.add_argument("--variant-off", default=DEFAULT_VARIANT_OFF)
    parser.add_argument("--variant-on", default=DEFAULT_VARIANT_ON)
    parser.add_argument("--compare", action="store_true",
                        help="only compare the two arms and print the #707 verdict")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.compare:
        report = compare(args.db_path, variant_off=args.variant_off, variant_on=args.variant_on)
        print(json.dumps(report, indent=2, default=str))
        return 0

    if not args.out:
        parser.error("run mode needs --out (incremental records)")

    experiments = args.experiments
    if experiments is None:
        experiments = fixed_hunk_replay_set(args.db_path)
        if args.max_experiments is not None:
            experiments = experiments[:args.max_experiments]
    if not experiments:
        print(json.dumps({"error": "empty fixed replay set"}, indent=2))
        return 1

    arms = ARMS if args.arms == "both" else (args.arms,)
    ran = []
    for arm in arms:
        variant = args.variant_on if arm == ARM_ON else args.variant_off
        ran.append(run_arm(
            arm, experiments, db_path=args.db_path, repo_root=args.repo_root,
            variant=variant, out_path=args.out, max_units=args.max_units, grammar=(arm == ARM_ON),
        ))
    report = compare(args.db_path, variant_off=args.variant_off, variant_on=args.variant_on)
    report["ran"] = ran
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
