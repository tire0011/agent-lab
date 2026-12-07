# Issue #939 probe: free-tier format handoff over the first 10 mistral-started runs after part 2

Part 3 of #763. No code change, no paid model: a measurement over the
production database snapshot (`NEXUS_PROD_DB_SNAPSHOT`, opened read-only),
taken 2026-12-07 ~23:30 UTC. The same numbers are posted as one comment on
#763.

## Window

Part 2 (#938) merged as commit `4c7577d` at 2026-12-06T17:37:55Z. The window is
the first 10 `experiments` rows with `implementation_provider='mistral'` and
`implementation_started_at > 2026-12-06T17:37:55Z`, ordered by start:

| # | experiment | started (UTC) | issue | final status | diff files |
|---|------------|---------------|-------|--------------|------------|
| 1 | cd2e1158226543d883e8fc4cc5d3e3b0 | 2026-12-06T18:18:20Z | #698 | succeeded | 7 |
| 2 | 1f301ed2579748c2c2c178edbaec4509 | 2026-12-06T19:23:25Z | #698 | succeeded | 1 |
| 3 | 52e54b6379d346abba95d322956c8f60 | 2026-12-06T20:55:22Z | #945 | succeeded | 2 |
| 4 | b08aba56b07347719038955dfea34be5 | 2026-12-06T23:10:08Z | #946 | succeeded | 2 |
| 5 | e1d5bb93ae6643f1b47a776f64d36fa6 | 2026-12-07T00:33:31Z | #946 | succeeded | 5 |
| 6 | 46c91c6f8cff4240bb71a3a3fe0e32d9 | 2026-12-07T01:47:22Z | #947 | succeeded | 2 |
| 7 | 4b2a44976ab24d2593fbdadd3b9f9e23 | 2026-12-07T03:13:10Z | #950 | succeeded | 4 |
| 8 | c00a3ebbaca5454586f9838d43f3016e | 2026-12-07T16:10:44Z | #856 | succeeded | 5 |
| 9 | 5c2e632f3f29456eb4e45ea8eda662ca | 2026-12-07T17:27:07Z | #955 | succeeded | 3 |
| 10 | 6e013374a79041778d878c2bd6135bc7 | 2026-12-07T18:47:47Z | #699 | timed_out (test safety cap; diff present) | 4 |

## Metric definitions

- *format failure*: a row in `free_tier_format_failures` (created lazily by
  `modules/free_tier_handoff.py` on first record) for the experiment, or a
  linked `runs` row whose `error` starts with `patch rejected (`.
- *handoff*: an `implementation_provider_fallback` event with
  `reason=free_tier_format_failure`, which in the database is an
  `implementation_dispatches` row with `stage='free_tier_handoff'`.
- *handoff that merged*: a handoff experiment whose `experiment_adoptions` row
  is `adopted`.
- *ended with no changes*: experiment `error` contains
  `no publishable ... changes`, or `diff_files` is 0/NULL.
- *paid calls*: `runs` rows linked to the experiment's dispatches with a paid
  provider (`codex`, `claude`, `azure_openai`); the free tier here is
  `vibe`-worker runs backed by mistral.

## Numbers

- Format failures: **0 of 10** (the `free_tier_format_failures` table does not
  exist in the snapshot, and no `runs` row after the merge has a
  `patch rejected` error).
- Handoffs (`implementation_provider_fallback`, reason=free_tier_format_failure):
  **0** (zero `stage='free_tier_handoff'` dispatches in the whole snapshot).
- Handoffs that then merged: **0** (no handoffs occurred; 3 of the 10 were
  adopted overall — e1d5bb93, c00a3ebb, 5c2e632f — none via a handoff).
- Attempts that still ended with no changes: **0** (all 10 produced diffs of
  1-7 files; none ended with "no publishable changes").
- Paid calls used: **0** (every run linked to these 10 experiments is
  provider `vibe`, the mistral-backed free tier).

Format-failure share: **0/10 = 0%**, at or below the 50% threshold, so no
issue proposing to stop sending `complexity != small` work to mistral is
opened.
