#!/usr/bin/env python3
"""Measure SR grammar on the full fixed #649 hunk replay set with a shared seed."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import logging
import os
import sys
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules import local_shadow_replay as lsr  # noqa: E402
from modules import local_shadow_replay_hunks as lsh  # noqa: E402
from modules.local_model_rates import ENV_RATES_PATH  # noqa: E402
from modules.sr_grammar import ENV_SR_GRAMMAR, grammar_default_verdict  # noqa: E402
from scripts.local_model_bakeoff import SeededReplayClient  # noqa: E402

DEFAULT_SEED = 42
DEFAULT_VARIANT_OFF = "probe707-seeded-off"
DEFAULT_VARIANT_ON = "probe707-seeded-on"
ARMS = ("off", "on")
METRICS = ("format_round_rate", "unit_pass_rate", "generation_tokens_per_second")


def fixed_hunk_replay_set(db_path: str) -> list[str]:
    with closing(lsr._read_conn(db_path)) as conn:
        return [row["id"] for row in conn.execute(
            f"""SELECT e.id FROM experiments AS e
                JOIN experiment_adoptions AS a ON a.experiment_id = e.id
                WHERE a.status = ?
                  AND e.implementation_provider IN ({','.join('?' for _ in lsr.PAID_PROVIDERS)})
                  AND TRIM(COALESCE(e.base_commit_sha, '')) != ''
                ORDER BY COALESCE(a.ended_at, a.updated_at, e.created_at), e.id""",
            (lsr.MERGED_ADOPTION_STATUS, *lsr.PAID_PROVIDERS),
        )]


def read_records(out_path: str) -> list[dict]:
    with open(out_path, "rb") as handle:
        return [json.loads(line) for line in handle if line.endswith(b"\n")]


@contextmanager
def journal(out_path: str):
    """Lock the output and discard a torn last record before resuming."""
    with open(out_path, "a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handle.seek(0)
        records = []
        while line := handle.readline():
            if not line.endswith(b"\n"):
                handle.truncate(handle.tell() - len(line))
                break
            records.append(json.loads(line))

        def append(record):
            handle.write(json.dumps(record, sort_keys=True).encode() + b"\n")
            handle.flush()
            os.fsync(handle.fileno())

        yield records, append


def manifest_for(db_path, seed, variant_off, variant_on, model):
    if not 0 <= seed < 2**32 - 1:
        raise ValueError("seed must be an explicit llama-server seed (0 through 4294967294)")
    if variant_off == variant_on:
        raise ValueError("the arms need distinct variant labels")
    experiments = fixed_hunk_replay_set(db_path)
    if not experiments:
        raise ValueError("empty fixed replay set")
    return {"kind": "manifest", "seed": seed, "model": model,
            "variants": {"off": variant_off, "on": variant_on}, "experiments": experiments}


def register(db_path, manifest):
    """Bind variant labels to one probe configuration for this database."""
    encoded = json.dumps(manifest, sort_keys=True)
    with closing(lsr._connect(db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("CREATE TABLE IF NOT EXISTS sr_grammar_probe_variants "
                     "(variant TEXT PRIMARY KEY, manifest TEXT NOT NULL)")
        for variant in manifest["variants"].values():
            row = conn.execute("SELECT manifest FROM sr_grammar_probe_variants WHERE variant=?",
                               (variant,)).fetchone()
            if row:
                if row["manifest"] != encoded:
                    raise ValueError(f"probe configuration changed for {variant}")
                continue
            legacy = conn.execute(
                "SELECT 1 FROM local_replay_unit_runs WHERE prompt_variant=? UNION ALL "
                "SELECT 1 FROM local_replay_units WHERE prompt_variant=? LIMIT 1", (variant, variant),
            ).fetchone()
            if legacy:
                raise ValueError(f"variant {variant} already has unregistered replay results")
            conn.execute("INSERT INTO sr_grammar_probe_variants VALUES (?, ?)", (variant, encoded))
        conn.execute("COMMIT")


def run_arm(arm, manifest, *, db_path, repo_root, records, append, client,
            max_units=None, worker_factory=None, test_runner=None):
    variant = manifest["variants"][arm]
    exported = {(r["experiment_id"], r["file"], r["symbol"]): r
                for r in records if r.get("kind") == "unit" and r["arm"] == arm}
    scored = 0

    def export(unit):
        if unit["status"] == lsh.UNIT_RUNNING:
            return
        key = (unit["experiment_id"], unit["file"], unit["symbol"])
        record = {"kind": "unit", "arm": arm, **unit}
        if exported.get(key) != record:
            append(record)
            exported[key] = record

    # Each lane learns from its own calls and keeps those rates on resume.
    # Never use the deployment's rate file in an offline probe.
    variant_digest = hashlib.sha256(variant.encode()).hexdigest()[:16]
    rates_path = Path(db_path).with_suffix(f".{variant_digest}.rates.json")
    with patch.dict(os.environ, {"NEXUS_SHADOW_REPLAY_UNIT": "hunk",
                                 "NEXUS_LOCAL_SAMPLES": "1",
                                 "LOCAL_EDIT_FORMAT": "search_replace",
                                 ENV_RATES_PATH: str(rates_path),
                                 ENV_SR_GRAMMAR: str(int(arm == "on"))}):
        for experiment in manifest["experiments"]:
            # Replay commits before exporting. Backfill any committed records
            # that did not reach the journal before the previous process died.
            with closing(lsr._read_conn(db_path)) as conn:
                for unit in lsh.stored_units(conn, experiment, variant):
                    export(unit)
            budget = None if max_units is None else max_units - scored
            if budget == 0:
                continue
            summary = lsh.replay_hunks(
                experiment, repo_root=repo_root, db_path=db_path, variant=variant,
                client=client, worker_factory=worker_factory, test_runner=test_runner,
                max_units=budget, on_unit_stored=export, retry_errors=True,
            )
            if summary is None:
                raise RuntimeError("another replay holds the database lease")
            for unit in summary["units"]:
                export(unit)
            if summary["status"] == lsh.RUN_ERROR:
                raise RuntimeError(f"{experiment}: {summary['error']}")
            scored += summary["ran_units"]
    return scored


def compare(db_path, manifest):
    """Issue a verdict only for the same complete, successfully measured unit set."""
    variants = manifest["variants"]
    pending = {}
    identities = {}
    revisions = {}
    with closing(lsr._read_conn(db_path)) as conn:
        for arm, variant in variants.items():
            runs = {r["experiment_id"]: r for r in conn.execute(
                "SELECT * FROM local_replay_unit_runs WHERE prompt_variant=?", (variant,))}
            units = list(conn.execute(
                "SELECT * FROM local_replay_units WHERE prompt_variant=? AND host=?",
                (variant, lsh.HOST_VM)))
            identities[arm] = {(u["experiment_id"], u["file"], u["symbol"]) for u in units}
            revisions[arm] = {experiment: run["merged_commit"] for experiment, run in runs.items()}
            counts = {experiment: 0 for experiment in runs}
            for unit in units:
                if (unit["status"] not in (lsh.UNIT_RUNNING, lsh.UNIT_ERROR)
                        and unit["experiment_id"] in counts):
                    counts[unit["experiment_id"]] += 1
            expected = set(manifest["experiments"])
            unexpected = {unit["experiment_id"] for unit in units} - expected
            unfinished = {experiment for experiment, run in runs.items()
                          if run["status"] not in (lsh.RUN_DONE, lsh.RUN_NO_UNITS)
                          or counts[experiment] != (run["units"] or 0)}
            pending[arm] = sorted((expected ^ runs.keys()) | unexpected | unfinished)
    if (any(pending.values()) or not identities["off"] or identities["off"] != identities["on"]
            or revisions["off"] != revisions["on"]):
        return {"pending": pending, "verdict": None}
    summaries = {row["prompt_variant"]: row for row in lsh.unit_variant_summary(db_path=db_path)
                 if row["host"] == lsh.HOST_VM}
    off, on = (summaries.get(variants[arm], {}) for arm in ARMS)
    report = {"seed": manifest["seed"], "off": off, "on": on, "verdict": None}
    if off.get("sr_grammar_units") != 0 or not on.get("sr_grammar_units"):
        report["reason"] = "unit telemetry did not confirm both grammar settings"
    elif any(row.get(metric) is None for row in (off, on) for metric in METRICS):
        report["reason"] = "the completed arms lack one or more requested metrics"
    else:
        report["verdict"] = grammar_default_verdict(off, on)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", required=True, help="writable copy of the snapshot")
    parser.add_argument("--repo-root", default=str(ROOT))
    parser.add_argument("--out", required=True, help="incremental JSONL journal")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-units", type=int, help="new unit budget per arm for this invocation")
    parser.add_argument("--arms", default="both", choices=(*ARMS, "both"))
    parser.add_argument("--variant-off", default=DEFAULT_VARIANT_OFF)
    parser.add_argument("--variant-on", default=DEFAULT_VARIANT_ON)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args(argv)
    if args.max_units is not None and args.max_units < 1:
        parser.error("--max-units must be positive")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    db_path, out_path = Path(args.db_path), Path(args.out)
    if not db_path.is_file():
        parser.error("--db-path must point to an existing writable database copy")
    if out_path.exists() and db_path.samefile(out_path):
        parser.error("--out must be a different file from --db-path")
    if args.compare and not out_path.is_file():
        parser.error("comparison requires an existing probe journal")
    snapshot = os.getenv("NEXUS_PROD_DB_SNAPSHOT")
    if snapshot and Path(snapshot).is_file():
        snapshot_path = Path(snapshot)
        if db_path.samefile(snapshot_path):
            parser.error("--db-path must point to a writable copy of the snapshot")
        if out_path.exists() and out_path.samefile(snapshot_path):
            parser.error("--out must be a different file from the snapshot")
    timeout = min(lsr.offline_local_call_timeout_seconds(), lsh.unit_timeout_seconds())
    client = SeededReplayClient(model=None, seed=args.seed, timeout=timeout)
    manifest = manifest_for(args.db_path, args.seed, args.variant_off, args.variant_on, client.model)
    with journal(args.out) as (records, append):
        if records and records[0] != manifest:
            parser.error("output journal belongs to a different probe configuration")
        if args.compare:
            if not records:
                parser.error("comparison requires an existing probe journal")
            with closing(lsr._read_conn(args.db_path)) as conn:
                registered = conn.execute(
                    "SELECT COUNT(*) FROM sr_grammar_probe_variants WHERE manifest=?",
                    (json.dumps(manifest, sort_keys=True),),
                ).fetchone()[0]
            if registered != 2:
                parser.error("database lacks this probe configuration")
        else:
            if not asyncio.run(client.is_available()):
                parser.error("the local llama-server is unavailable")
            register(args.db_path, manifest)
            if not records:
                append(manifest)
            for arm in ARMS if args.arms == "both" else (args.arms,):
                run_arm(arm, manifest, db_path=args.db_path, repo_root=args.repo_root,
                        records=records, append=append, client=client, max_units=args.max_units)
        report = compare(args.db_path, manifest)
    print(json.dumps(report, indent=2))
    expects_verdict = args.compare or (args.arms == "both" and args.max_units is None)
    return int(expects_verdict and report["verdict"] is None)


if __name__ == "__main__":
    raise SystemExit(main())
