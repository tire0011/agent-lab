# Local pre-review replay for #1076

On 2026-12-19 the read-only snapshot dry run selected 10 blocked and 10
clean experiments. A separate diff check with `scripts/local_prereview_replay.py`
and its rebuild_diff function reconstructed all 20 diffs. Zero were skipped.

## Result

The live probes ran on the VM llama-server (qwen2.5-coder-7b-instruct-q4_k_m,
2 CPU cores, `--via vm`) against the read-only production snapshot. The
numbers below were posted on #1076.

### Live probe 2026-12-19 (20 cases)

| Metric | Value | Threshold | Met? |
|--------|-------|-----------|------|
| Recall on blocked diffs | 0/26 findings = 0.0% | >= 30% | NO |
| False-alarm share on clean diffs | 2/10 = 20.0% | <= 20% | yes (at threshold) |
| Cases answered | 20/20 (0 skipped, 0 errors) | >= 8 | yes |
| Total model time | 2599 s (~43 min, avg 130 s/case) | - | - |
| Host | vm (llama-server, 2 threads) | - | - |

Nine of ten blocked cases answered `NONE`; one (#815) produced a detailed
answer about a `list_local_drafts` endpoint but matched no paid finding. The
two false alarms on clean diffs (#1100, #815) were diff-aware claims about
naming, retry handling and protection concerns, not random noise.

### Live probe 2026-12-20 (vm8 run, 8 cases)

| Metric | Value |
|--------|-------|
| Cases | 8 (skipped: 0) |
| Blocked cases answered | 3/8 |
| Findings | 5 |
| Hits | 0 |
| Recall on blocked diffs | 0/5 = 0.0% |
| Clean cases answered | 5/8 |
| False alarms | 1 |
| False-alarm share on clean diffs | 1/5 = 20.0% |
| Total model time | 254.645 s |
| Throughput | 0.464 tok/s |
| Host | vm |

### Decision

Do not wire the pre-review in front of the paid review: recall fails the
>=30% threshold (0.0% in both runs). The false-alarm share sits at or under
the <=20% threshold, but recall alone disqualifies the pre-review. Per the
pre-registered plan, a follow-up could try per-file review to reduce
truncation.

### Caveats

- Prompt truncation: prompts were capped at 6000 bytes
  (`NEXUS_PREREVIEW_PROMPT_BYTES=6000`) because the VM has only 2 CPU cores
  (~6 tok/s prefill); larger diffs were truncated to ~1500 tokens.
- Swap pressure: heavy memory pressure during the 2026-12-19 run (7 GB of
  8 GB swap used); per-case latency varied 2-279 s.
- Home-GPU lane not used: no mailbox working copy was configured.

Per-case data lives in `state/prereview_replay/2026-12-19.jsonl` and
`state/prereview_replay/2026-12-20-vm8.jsonl` (gitignored probe output, not
committed). Use the same snapshot and output file across restarts. The report
sums elapsed seconds for successful calls, including resumed answers. Missing
legacy timing makes the total unknown.

```sh
python scripts/local_prereview_replay.py --limit 10 --db "$NEXUS_PROD_DB_SNAPSHOT" --via vm --out state/prereview_replay/2026-12-19.jsonl
```
