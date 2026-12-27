# #1215 part 1 probe: stated line limits vs diff size (#1319)

Nexus read `NEXUS_PROD_DB_SNAPSHOT` with `mode=ro` for the 30 days from
2026-11-27T20:53Z to 2026-12-27T20:53Z. Of 333 sized rows, 18 were outside
the window. Scope is inferred from wording and may misclassify quoted limits.

```sh
python3 scripts/diff_forecast_backtest.py --by-cap --days 30
```

## Per issue (each issue counted once, by its first sized experiment)

| group | experiments | issues | median lines | share over 300 | within stated cap |
| --- | --- | --- | --- | --- | --- |
| whole_diff_cap | 25 | 25 | 179 | 0.040 | 18/25 |
| tests_only_cap | 3 | 3 | 215 | 0.333 | n/a |
| no_cap | 161 | 161 | 283 | 0.447 | n/a |

## Per experiment (all rows)

| group | experiments | issues | median lines | share over 300 | within stated cap |
| --- | --- | --- | --- | --- | --- |
| whole_diff_cap | 42 | 27 | 178 | 0.119 | 29/42 |
| tests_only_cap | 5 | 4 | 189 | 0.200 | n/a |
| no_cap | 268 | 161 | 297.5 | 0.481 | n/a |

The rule fixed before measuring passes if `whole_diff_cap` and `no_cap` each have >= 15 different issues and
the share over 300 lines is >= 20 percentage points lower with a whole-diff
limit. With fewer issues the result is "not decided". **PASS** by a gap of
40.7 percentage points. The forecast gate remains off.

This is a comparison, not proof: issues with a limit may have been smaller
from the start, so the lower share does not show the limit caused it.
