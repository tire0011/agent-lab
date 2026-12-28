# Timing-error baseline for #1305 (#1328 part 1, #1337)

Both windows are half-open in UTC. Two read-only baseline runs gave identical output.
The snapshot covers the baseline. Its timestamp is 2026-12-28T22:53:59Z, so the final 19 seconds of the interim window are unobserved.

```sh
python scripts/timing_error_report.py --db "$NEXUS_PROD_DB_SNAPSHOT" --since 2026-12-13T23:06:00+00:00 --until 2026-12-27T23:06:00+00:00
python scripts/timing_error_report.py --db "$NEXUS_PROD_DB_SNAPSHOT" --since 2026-12-27T17:00:00+00:00 --until 2026-12-28T22:54:18+00:00
```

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

## After #1305
The second window starts at 2026-12-27 23:06 UTC and ends on 2027-01-10 at 23:06 UTC. It is still open.

## Preflight blocks
The only #1313 signature had one baseline block on one main commit. The interim table below overlaps the baseline, so counts are not additive.

| signature | blocks | issues | mains | first test |
| --- | --- | --- | --- | --- |
| 059d881031f37eed736808ade195f25db388d08ff84198cb8e54fee62286d006 | 5 | #1313 | 5 | tests/test_external_pull_request.py::CheckTests::test_the_new_test_must_need_the_fix |

[Follow-up on #1313](https://github.com/tire0011/agent-lab/issues/1313#issuecomment-8166157688) includes the failure tail and suggested fix.
A fresh run on main 2e93d32 reproduced the missing `tomllib` import at scripts/external_check.py line 16 on Python 3.10.12.
