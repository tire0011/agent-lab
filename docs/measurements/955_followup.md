# Issue #955 follow-up measurement: tick replay on the real experiment history

Review follow-up for #950 (found by the mistral review of PR #954). Two
deferred items are addressed here:

1. No replay had been run on the real stored experiment history, so the
   saved-starts figure of the #945/#946 policies was unmeasured. This document
   records that measurement on the production snapshot.
2. `replay()` deep-copied the full history for every policy on every candidate
   (`modules/tick_replay.py`), O(policies x candidates x history). #955
   changed the isolation copies to one deep-copied history master per policy
   plus a fresh prefix slice per candidate; the scaling numbers below quantify
   the change.

## Metric definitions

- A *finished* row is an `experiments` row with a terminal status and both
  `implementation_started_at` and `ended_at` set. `scripts/tick_replay.py`
  maps them to the `modules/tick_replay.replay` row dicts (read-only
  `mode=ro`); a run counts as merged when its `experiment_adoptions` row is
  `adopted`.
- *saved* starts are finished rows in the window that at least one policy
  skipped; *lost merges* are skipped rows that ended merged. The report is
  the `Report` of `modules/tick_replay.replay` (`actual_starts`,
  `simulated_starts`, `saved`, `lost_merges`, first 5 `skips`).
- The default provider list is what the CLI resolves from the live
  configuration (`configured_providers()`: the `AGENT_CODING_PROVIDER` pin,
  then available providers, then the allow list). In the measurement
  environment no pin or availability applied, so it resolved to the allow
  list `codex,claude,mistral`.

## Data sources

Read only the SQLite copy supplied via `NEXUS_PROD_DB_SNAPSHOT`, opened by the
CLI in read-only mode. The snapshot held 460 experiments, 454 of them
finished, with implementation starts from `2026-08-13T12:46:15+00:00` to
`2026-12-07T17:27:07+00:00`. Providers among the finished rows: codex 170,
claude 146, mistral 101, none 34, local 3. The measurement was taken
2026-12-07 ~17:30 UTC.

## Commands

```bash
DB="$NEXUS_PROD_DB_SNAPSHOT"
ALL=already_on_main_repeat,issue_loop_guard,provider_cooldown,same_gate_reason_x3
python3 scripts/tick_replay.py --db "$DB" --since 2026-11-01 --policy "$ALL"   # 2026-11-01..now
python3 scripts/tick_replay.py --db "$DB" --since 2026-08-13 --policy "$ALL"   # full history
python3 scripts/tick_replay.py --db "$DB" --since 2026-11-01 --policy provider_cooldown --providers codex,claude
```

Scaling: the 454 real rows were tiled k times with all timestamps shifted by
k x 400 days (preserving the relative structure), then replayed with all four
policies and `providers=["codex", "claude", "mistral"]` in-process.

## Results log

Real history, window 2026-11-01..2026-12-07 (336 actual starts), default
providers `codex,claude,mistral`:

| policies | actual | simulated | saved | lost merges |
|---|---|---|---|---|
| all four | 336 | 336 | 0 | 0 |
| each of the four alone | 336 | 336 | 0 | 0 |

Real history, full window 2026-08-13..2026-12-07 (454 actual starts), default
providers:

| policies | actual | simulated | saved | lost merges |
|---|---|---|---|---|
| all four | 454 | 454 | 0 | 0 |
| already_on_main_repeat / issue_loop_guard / same_gate_reason_x3 alone | 454 | 454 | 0 | 0 |
| all four, `--providers codex,claude` | 454 | 442 | 12 | 0 |

So the "saved starts 0, lost merges 0" figure is real, not a loading
artifact. The counterfactual explains it: on 2026-11-18 claude ended five
runs on "weekly limit" (ends 08:49:51..09:21:48 UTC, cooling it until
~09:49-10:21) and codex ended nine ~4 s `retired` runs with empty usage
(quick-empty cooldown, cooling it until ~09:49-09:52). With only
`codex,claude` in play, all twelve starts between 08:50:00 and 09:21:41 UTC
that day are skipped (`providers_cooling_down` naming both providers) - 12
saved, 0 lost merges, none of the skipped runs had merged. With the default
configured list, mistral was also in play and never cooling, so per the #950
semantics those starts were still allowed and the total stays 0/0. The other
three policies never triggered on the real history.

Scaling of `replay()` with all four policies (seconds, wall clock, this VM):

| rows | before #955 (per-policy-per-candidate deep copies) | after #955 (master + slice) |
|---|---|---|
| 454 | 5.2-6.5 | 0.61 |
| 908 | 23.6-25.6 | 1.0 |
| 1816 | 114.8 | 3.6 |
| 3632 | ~460 (extrapolated, quadratic) | 15.0 |

Before #955 the runtime grew ~4x per doubling of rows (quadratic, matching
O(policies x candidates x history) deep copies); after #955 the deep copies
are O(policies x rows) and the remaining per-candidate work is a list slice
plus one row copy, ~25-32x faster at 908-1816 rows. The CLI over the real
454-row snapshot ran in ~3 s wall clock before and ~1 s after (including
interpreter start and the read-only DB load).

## Code change and tests

- `modules/tick_replay.py` `replay()`: one `copy.deepcopy` of the full
  end-ordered history per policy (its master) at the start of the replay; per
  candidate each policy gets a fresh prefix slice `master[:bisect_right(end_times, started)]`
  and its own deep copy of the candidate row. The #950 isolation contract is
  unchanged - a mutating policy still cannot change the caller's rows or what
  another policy sees - and the module docstring states the one narrowing: a
  policy that mutates history rows can now only corrupt its own later
  candidate views, deterministically.
- `tests/test_issue_955_tick_replay_review.py`: 9 tests - isolation contract
  under master+slice (mutating policies, caller-row identity, list mutation,
  prefix boundary with tied end times), deep-copy counts equal the policy
  count instead of policies x candidates, and a 2000-row / all-policies
  timing guard. The 83 existing #945/#946/#947/#950 tests pass unchanged (92
  total), and the CLI output on the snapshot is byte-identical before and
  after the change.
