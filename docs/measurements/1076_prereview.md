# Local pre-review replay for #1076

## Result (2026-12-19, live probe completed)

The probe ran on the VM llama-server (qwen2.5-coder-7b-instruct-q4_k_m, 2 CPU
cores, `--via vm`) against the read-only production snapshot. All 20 selected
cases (10 review-blocked + 10 merged-without-block) were answered; zero
skipped, zero errors. Raw per-case records:
`state/prereview_replay/2026-12-19.jsonl`.

| Metric | Value | Threshold | Met? |
|--------|-------|-----------|------|
| Recall on blocked diffs | 0/26 findings = **0.0%** | >= 30% | **NO** |
| False-alarm share on clean diffs | 2/10 = **20.0%** | <= 20% | yes (at threshold) |
| Cases answered | 20/20 (0 skipped) | >= 8 | yes |
| Total model time | 2599 s (~43 min, avg 130 s/case) | - | - |
| Host | vm (llama-server, 2 threads) | - | - |

**Decision: do not wire the pre-review in before the paid review.** Recall is
0% — the local model caught none of the 26 paid blocking findings across the
10 blocked experiments. The false-alarm share (20%) is at the threshold, but
recall alone disqualifies the pre-review.

### Blocked cases (all missed every paid finding)

| Issue | Paid findings | Hits | Answer |
|-------|--------------|------|--------|
| #1109 | 2 | 0 | NONE |
| #1100 | 2 | 0 | NONE |
| #1104 | 1 | 0 | NONE |
| #827 | 3 | 0 | NONE |
| #1105 | 1 | 0 | NONE |
| #815 | 8 | 0 | Claimed `list_local_drafts` auth/rate-limit issues (not the paid findings) |
| #1082 | 2 | 0 | NONE |
| #1078 | 3 | 0 | NONE |
| #1072 | 1 | 0 | NONE |
| #1070 | 3 | 0 | NONE |

### Clean cases (2 false alarms)

| Issue | False alarm | Claims |
|-------|------------|--------|
| #1110 | no | NONE |
| #1109 | no | NONE |
| #1118 | no | NONE |
| #1117 | no | NONE |
| #1100 | **yes** | `load_done_ids` naming, missing retry handling, docs gap |
| #827 | no | NONE |
| #815 | **yes** | `experiment_service` / `local_draft` protection concerns |
| #1084 | no | NONE |
| #1082 | no | NONE |
| #1080 | no | NONE |

### Caveats

- Prompts were capped at 6000 bytes (`NEXUS_PREREVIEW_PROMPT_BYTES=6000`)
  because the VM has only 2 CPU cores and the 32 KiB default prompt takes
  too long to prefill (~6 tok/s prompt processing). Larger diffs were
  truncated, so the model saw only the first ~1500 tokens of each diff.
- The VM was under heavy memory pressure (7 GB of 8 GB swap used) during the
  run; per-case latency varied from 2 s to 279 s. The model did produce
  detailed, diff-aware answers on some cases (e.g. #815 blocked, #1100 and
  #815 clean), confirming it reads the diff content.
- The home-GPU lane was not used: no mailbox working copy was configured
  (`AGENT_MAILBOX_REPO_PATH` unset).
- Per the pre-registered plan, a follow-up could try reviewing each file
  separately to reduce truncation of later files.

### Reproduction

```sh
NEXUS_PREREVIEW_PROMPT_BYTES=6000 \
NEXUS_HOME_GPU_LANE_LOCAL_TIMEOUT_S=600 \
LOCAL_MODEL_STREAM=0 \
python scripts/local_prereview_replay.py --limit 10 \
    --db "$NEXUS_PROD_DB_SNAPSHOT" --via vm \
    --out state/prereview_replay/2026-12-19.jsonl
```

Earlier dry-run note (superseded by the live probe above): the read-only
snapshot dry run selected 10 blocked and 10 clean experiments and reconstructed
all 20 diffs with zero skips. The first live attempt stalled because the
home-GPU mailbox was unconfigured and the VM model was not yet reachable.
