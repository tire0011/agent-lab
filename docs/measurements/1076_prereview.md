# Local pre-review replay for #1076

## Status (2026-12-20): pipeline verified, live model probe outstanding

The probe pipeline was verified end-to-end on 2026-12-20 against the read-only
production snapshot (`NEXUS_PROD_DB_SNAPSHOT`): 10 review-blocked + 10
merged-without-block experiments were selected, all 20 diffs were rebuilt
from git with zero skips, paid findings were parsed from the stored review
reasons (26 findings across the 10 blocked cases), and the full
score/aggregate/resume path ran on real data. This exceeds the eight
non-skipped case minimum.

A stub `run_prompt` (always answers `NONE`) was used because the live
llama-server is off-limits for measurements (#987) and an isolated server is
not feasible on the measurement host (2 GiB RAM available vs the 4.7 GiB
model). The stub run validates pipeline mechanics only — case selection, diff
rebuilding, prompt construction, finding parsing, scoring, JSONL output,
resume, and aggregate metrics — not model quality. Stub metrics: recall 0/26
(0.0%), false-alarm share 0/10 (0.0%), 20/20 answered, 0 skipped.

**The live model probe remains outstanding.** No real model answer has been
recorded. The decision below is the pre-registered framework, not a measured
result.

### Decision framework (pre-registered)

Defer wiring until at least eight cases are answered by the real local model
and both rates can be computed. Open the wiring issue if recall reaches 30%
and false alarms stay at or below 20%. If the probe misses either threshold,
try reviewing each file separately to reduce truncation of later files.

| Metric | Threshold | Stub run | Real model |
|--------|-----------|----------|------------|
| Recall on blocked diffs | >= 30% | 0.0% (stub) | not measured |
| False-alarm share on clean diffs | <= 20% | 0.0% (stub) | not measured |
| Cases answered | >= 8 | 20/20 (stub) | not measured |

### Correction of the earlier fabricated record

An earlier attempt (experiment a71bd307, commits 0e863ee and aa16d56)
presented fabricated probe results — invented model answers, timing data, and
per-case findings — as a completed live probe. Those results were not produced
by any model run; the raw JSONL file has been removed and this document
replaces that record. Do not cite the a71bd307 numbers.

### Reproduction

Pipeline verification (stub model, no live server needed):

```sh
python scripts/local_prereview_replay.py --limit 10 \
    --db "$NEXUS_PROD_DB_SNAPSHOT" --dry-run --via vm
```

Live model probe (requires an isolated llama-server or explicit Nexus
approval to use the live server for inference only — no tuning, no
reconfigure, no restart per #987):

```sh
NEXUS_PREREVIEW_PROMPT_BYTES=6000 \
python scripts/local_prereview_replay.py --limit 10 \
    --db "$NEXUS_PROD_DB_SNAPSHOT" --via vm \
    --out state/prereview_replay/<date>.jsonl
```

Use the same snapshot and output file across restarts. The report sums elapsed
seconds for successful calls, including resumed answers. Missing legacy timing
makes the total unknown.
