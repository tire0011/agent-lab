# Issue #1019 probe record: SR grammar probe part 3, a bounded --resume tick of both arms

> **Correction (#1066):** the compare verdict and the --resume/--seed options
> cited below came from the unmerged #1017 branch (PR #1020, blocked in
> review), not from main. The numbers in this record are informational only
> until #1017's parts merge.
Planned: `modules.sr_grammar_probe.compare`
Planned: `scripts/hunk_replay.py --arm off|on --resume --seed 42`

Part 3 of #707 (split into #1017 part 1, #1018 part 2, #1019 part 3). This
document records one bounded run of the two probe arms; per the issue, an
`incomplete` compare means progress is posted on #707 and no code change is
made (the `NEXUS_LOCAL_SR_GRAMMAR` default in `modules/sr_grammar.py` is
untouched and #707 stays open).

## Setup

- Fixed #649 hunk set: the 98 merged paid experiments (adoption status
  `adopted`, provider `codex`/`claude`, non-empty `base_commit_sha`) in
  canonical adoption order (`COALESCE(a.ended_at, a.updated_at, e.created_at)`),
  derived from the production DB snapshot named by `NEXUS_PROD_DB_SNAPSHOT`
  (read-only copy; the live database is never opened).
- Both arms run through the part-1 driver (`scripts/hunk_replay.py --arm
  off|on`, experiment `2584e63f` / commit `e2c4270`); per the correction
  above, the extra options were part of unmerged PR #1020:
Planned: `scripts/hunk_replay.py --arm off|on --resume --seed 42`
  `--resume` skips units with a scored row for the arm's variant and retries
  interrupted unscored ones, seed 42 is passed to the local model, and the
  rows land in `local_replay_units` with variant `sr_off`/`sr_on` and
  `sr_grammar` 0/1.
- Host: `vm` - home-gpu is off (`NEXUS_HOME_GPU` is not set, the PC did not
  answer), local `qwen2.5-coder-7b-instruct Q4_K_M` at ~2.6 tok/s, so a full
  pass over the 98-experiment set takes hours and proceeds across ticks.
- This tick was bounded to the first experiment of the set
  (`01d03ab57e454f8c8670850e239507d1`, 5 hunk units) with at most 2 todo units
  per arm invocation.

## Result this tick

Units done per arm:

- `sr_off`: 5 finished units (4 scored, 1 timeout after 3 format rounds);
  experiment 1 of 98 done.
- `sr_on`: 4 finished units (4 scored); experiment 1 of 98 done,
  `compute_budget` still todo.

Planned: `modules.sr_grammar_probe.compare` (part 1) over the two arms' rows:

- verdict: `incomplete`
- missing: `01d03ab57e454f8c8670850e239507d1:modules/prompt_budget.py:compute_budget`
  (sr_off timed out, sr_on has not run it yet)
- observed metrics (context only, not a verdict): format_round_rate 1.5 vs
  1.5, unit_pass_rate 0.0 vs 0.0, generation tok/s 2.64 vs 2.57.

Progress was posted on #707 (comment 7656075963). No code change: the
default of `NEXUS_LOCAL_SR_GRAMMAR` stays as it is, DECISIONS.md is unchanged,
and #707 stays open until both arms cover the same unit set over the fixed
hunk set, at which point the numbers go to #637 and #694 and the default is
set from the verdict.
