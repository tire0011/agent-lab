# Issue #707 SR grammar probe

The earlier trial ended after 10 grammar-off units and 6 grammar-on units.
It sent no explicit seed. A complete paired result and a default decision
are pending.

The supplied snapshot contains 74 eligible experiments and 313 hunks per
arm. All historical commits resolved against a standalone GitHub clone.
The paired replay uses Qwen2.5-Coder-7B-Instruct Q4_K_M on a local CPU
llama-server with seed 42 and an 8192-token context.

## Live verification

The incremental journal contains one result per arm for the same hunk
(`modules/prompt_budget.py`, module scope). Both requests used seed 42, and
the unit telemetry confirms grammar was off and on respectively. Each
request stopped after 16 generated tokens because its projected finish
exceeded the 900-second call budget. The hunk took 187 seconds with grammar
off and 200 seconds with it on, including prompt evaluation and replay
overhead.

The host trial was capped before the remaining 312 hunks per arm. The
journal is diagnostic evidence. The comparison returned no verdict, so
the default decision and the posts to #637 and #694 are pending.
[Incremental journal](707_sr_grammar_probe.jsonl)

## Run and resume

In a checkout with the historical Git objects and a reachable llama-server,
copy the production DB snapshot to a writable file. Use the same DB copy
and journal for both arms and all retries. The worktree used for the live
trial retains the writable copy at `.probe-tmp/replay.db` and the clone at
`.probe-tmp/history`.

```bash
python scripts/sr_grammar_probe.py --db-path probe707.db \
  --repo-root <standalone-checkout> --out probe707.jsonl --seed 42 --arms both
python scripts/sr_grammar_probe.py --db-path probe707.db \
  --out probe707.jsonl --seed 42 --compare
```

The probe sends the seed with every model request and uses one greedy
sample per arm. The journal stores each committed unit. On resume the
probe repairs a torn last record and backfills any committed units missing
from the journal. A dead process's replay lease must expire before another
process can take over. Use `--max-units` to cap each arm's new work per
invocation.

Comparison uses the VM rows from the replay's `unit_variants` summary
after both arms finish the full fixed set and match on unit identity and
merged commit. A valid report includes format round rate, unit pass rate,
and generation tokens per second. Post the completed comparison on #637
and #694, then record the default decision in D-029.
