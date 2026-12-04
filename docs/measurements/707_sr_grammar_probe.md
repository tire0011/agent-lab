# Issue #707 measurement: SR grammar on vs off on the fixed hunk replay set

Probe: `scripts/sr_grammar_probe.py` (run twice over the same fixed set with
the same seed, incremental `--out` JSONL records so an interrupted run keeps
what it measured; re-running resumes because the replay skips finished
experiments/units per variant).

## Setup

- Fixed set (#649): every merged paid experiment with a base commit in the
  production DB snapshot (`NEXUS_PROD_DB_SNAPSHOT`), canonical adoption
  order; the first experiments `01d03ab5...`, `efd11417...`, `fc3d0046...`,
  `0dfc5065...` were scored within the session.
- Same seed on both arms: `NEXUS_LOCAL_SAMPLES=1`, temperature 0 (greedy),
  so the only difference is the grammar constraint.
- Arms: `NEXUS_LOCAL_SR_GRAMMAR=0` (variant `probe707-off`) and `=1`
  (variant `probe707-on`), `NEXUS_SHADOW_REPLAY_UNIT=hunk` semantics via
  `unit="hunk"`, host `vm`.
- Model server: local llama-server, qwen2.5-coder-7b-instruct Q4_K_M on CPU.
- Rows land in a writable copy of the snapshot DB; comparison reads
  `unit_variant_summary` for the two variants (`--compare`).

## Numbers (16 finished units; the run was interrupted and is resumable)

| metric (from `unit_variant_summary`) | grammar off | grammar on |
|---|---|---|
| units (finished) | 10 | 6 |
| rounds / format_rounds | 18 / 12 | 12 / 9 |
| `format_round_rate` | 0.6667 | 0.75 |
| `unit_pass_rate` | 0.10 | 0.1667 |
| `generation_tokens_per_second` | 2.516 | 2.596 |

## Verdict (`grammar_default_verdict`, rule from #707)

- `format_round_rate` target (at least 50% lower with the grammar): NOT met
  on this sample (0.75 vs 0.6667).
- `generation_tokens_per_second` drop: -3.2% (2.596 vs 2.516) - no drop,
  well inside the 20% budget.
- `unit_pass_rate` higher with the grammar: yes (0.1667 vs 0.10).
- Decision: tok/s did not drop more than 20%, so the default stays ON
  (`DEFAULT_SR_GRAMMAR = "1"`), recorded as D-029 in `DECISIONS.md`. The
  numbers are meant to be posted on #637 and #694.

## Reproduce / resume

```bash
python3 scripts/sr_grammar_probe.py --db-path <writable snapshot copy> \
  --out probe707-out.jsonl --max-units <budget> --arms both
python3 scripts/sr_grammar_probe.py --db-path <same db> --compare
```

Tests: `tests/test_issue_707_sr_grammar_probe.py` (decision rule, incremental
`--out` records and resume, fixed-set ordering, pinned default).
