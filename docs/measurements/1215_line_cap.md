# #1215 part 1 probe: stated line limits vs diff size (#1319)

Read-only measurement; no gate added, no model call. Why: the #1215 forecast
gate failed its precision test (0.577 < 0.70, backtest on #1184), so this
probes a simpler rule. Run 2026-12-27T20:11:36Z on the production snapshot
named by `NEXUS_PROD_DB_SNAPSHOT`, opened `mode=ro` (snapshot present; live DB
never opened). Window: trailing 30 days, 2026-11-27T20:11Z to 2026-12-27T20:11Z;
315 sized rows, 17 excluded (`{'ended_at': 17, 'no_heading': 0}`).

Exact command (`--db` defaults to `NEXUS_PROD_DB_SNAPSHOT`):

```sh
python scripts/diff_forecast_backtest.py --by-cap --days 30
```

`explicit_line_cap()` already recognises "under N lines", so
`forecast_diff_lines` is unchanged; grouping reuses that wording via
`cap_group_of` and `line_cap_stats` in `modules/review_size_stats.py`.

## Per issue (each issue counted once, by its first sized experiment)

| group | experiments | issues | median lines | share over 300 | within stated cap |
| --- | --- | --- | --- | --- | --- |
| whole_diff_cap | 27 | 27 | 179 | 0.037 | 20/27 |
| tests_only_cap | 2 | 2 | 465.5 | 0.500 | n/a |
| no_cap | 161 | 161 | 283 | 0.453 | n/a |

## Per experiment (all rows)

| group | experiments | issues | median lines | share over 300 | within stated cap |
| --- | --- | --- | --- | --- | --- |
| whole_diff_cap | 44 | 29 | 173 | 0.114 | 32/44 |
| tests_only_cap | 4 | 3 | 202 | 0.250 | n/a |
| no_cap | 267 | 161 | 298 | 0.487 | n/a |

## Decision rule (fixed before measuring)

Passes if `whole_diff_cap` and `no_cap` each have >= 15 different issues and
the share over 300 lines is >= 20 percentage points lower with a whole-diff
limit; fewer issues means "not decided". Result: **PASS** - 27 vs 161 issues,
share 0.037 vs 0.453 (lower by 0.416); within the stated cap 20 of 27.

This is a comparison, not proof: issues with a limit may have been smaller
from the start, so the lower share does not show the limit caused it.
`tests_only_cap` has only 2 issues - too few to read into. A retry's goal text
can state a cap the first attempt did not, so a few issues sit in different
groups across the tables; the per-issue table uses the first experiment's text.
