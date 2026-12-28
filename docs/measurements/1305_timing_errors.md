# Timing-error baseline for #1305 (#1328 part 1, #1337)

Read-only runs of scripts/timing_error_report.py on the production DB snapshot named by NEXUS_PROD_DB_SNAPSHOT
(copy taken 2026-12-28T22:15 UTC; the live DB was never opened). No code change, no model call; run 2026-12-28T22:16 UTC.

## Commands and windows

```sh
# baseline 2026-12-13T23:06:00+00:00 .. 2026-12-27T23:06:00+00:00 (run twice; byte-identical output)
python3 scripts/timing_error_report.py --db "$NEXUS_PROD_DB_SNAPSHOT" --since 2026-12-13T23:06:00+00:00 --until 2026-12-27T23:06:00+00:00
# interim 2026-12-27T17:00:00+00:00 .. 2026-12-28T22:16:56+00:00 (time of run; preflight table only)
python3 scripts/timing_error_report.py --db "$NEXUS_PROD_DB_SNAPSHOT" --since 2026-12-27T17:00:00+00:00 --until 2026-12-28T22:16:56+00:00
```

Snapshot coverage: baseline window fully covered; interim window covered up to the copy time
2026-12-28T22:15 UTC (last ~2 min before the run not in the copy; no preflight_blocked row after 2026-12-28T18:45 UTC).

## Baseline tables (2026-12-13T23:06Z .. 2026-12-27T23:06Z, UTC half-open)

| metric | count | issues |
| --- | --- | --- |
| bare_error | 0 | - |
| host_faults | 0 | - |
| repeated_on_same_main | 0 | - |
| unknown_main | 0 | - |

| signature | blocks | issues | mains | first test |
| --- | --- | --- | --- | --- |
| 059d881031f37eed736808ade195f25db388d08ff84198cb8e54fee62286d006 | 1 | #1313 | 1 | tests/test_external_pull_request.py::CheckTests::test_the_new_test_must_need_the_fix |
| b7505e7e7fca24b29b3eec0b4b9ee6e6fbd1714704790d5413f9aefce66beb61 | 1 | #1207 | 1 | tests/test_issue_1178_pre_review_diff_size.py::AdoptionReviewDispatchTests::test_count_matches_parse_numstat_on_the_kept_tree |

## Interim preflight table (2026-12-27T17:00Z .. 2026-12-28T22:16:56Z; all metrics 0)

| signature | blocks | issues | mains | first test |
| --- | --- | --- | --- | --- |
| 059d881031f37eed736808ade195f25db388d08ff84198cb8e54fee62286d006 | 5 | #1313 | 5 | tests/test_external_pull_request.py::CheckTests::test_the_new_test_must_need_the_fix |

## After #1305

The second window ends on 2027-01-10 at 23:06 UTC and is still open. The interim run above is
only a preflight peek at it; no conclusion about #1305 yet.

## Preflight blocks

Signatures whose issues include #1313 (report showed the test name; preflight_blocked rows in nexus_initiative_log confirm it):

- 059d881031f37eed736808ade195f25db388d08ff84198cb8e54fee62286d006: baseline 1 block / 1 main commit; interim 5 blocks / 5 main commits; first failing test
  tests/test_external_pull_request.py::CheckTests::test_the_new_test_must_need_the_fix (all rows share one tail: scripts/external_check.py line 16, import tomllib, fails with ModuleNotFoundError on the gate's Python 3.10).
