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

### Interim measurement (#1324 follow-up, snapshot 2027-01-01T09:22:33Z)

Measured with `scripts/verify_issue_1324_followup.py`, which wraps
`scripts/timing_error_report.py` and adds the `paid_retries_saved` breakdown:
host faults in `needs_review` experiments plus activity-log
(`nexus_initiative_log`) `preflight_blocked` entries whose `detail.error` is
a host fault (#1305 blocks preflight on host faults, so no paid coding start
ran). Both are paid retries #1305 saved.

```sh
python scripts/verify_issue_1324_followup.py --db "$NEXUS_PROD_DB_SNAPSHOT" \
    --since 2026-12-27T23:06:00+00:00 --until 2027-01-01T09:22:33+00:00
```

| metric | baseline (14d) | post-merge interim (~3.4d of 14d) |
| --- | --- | --- |
| bare_error | 0 | 0 |
| paid_retries_saved.total | 0 | 0 |
| paid_retries_saved.host_faults | 0 | 0 |
| paid_retries_saved.preflight_host_fault_blocks | 0 | 0 |

No bare timing-check errors and no host faults occurred in either window, so
no paid retries were saved yet. The 8 post-merge preflight blocks (signature
`059d8810…`, issues #1313/#1362) are regular test-failure blocks (empty
`detail.error`), not host-fault blocks, so they are not counted as paid
retries saved by #1305. The window is still open; re-run the command above
after 2027-01-10T23:06Z for the full 14-day result.

## Preflight blocks
The only #1313 signature had one baseline block on one main commit. The interim table below overlaps the baseline, so counts are not additive.

| signature | blocks | issues | mains | first test |
| --- | --- | --- | --- | --- |
| 059d881031f37eed736808ade195f25db388d08ff84198cb8e54fee62286d006 | 5 | #1313 | 5 | tests/test_external_pull_request.py::CheckTests::test_the_new_test_must_need_the_fix |

[Follow-up on #1313](https://github.com/tire0011/agent-lab/issues/1313#issuecomment-8166157688) includes the failure tail and suggested fix.
A fresh run on main 2e93d32 reproduced the missing `tomllib` import at scripts/external_check.py line 16 on Python 3.10.12.
