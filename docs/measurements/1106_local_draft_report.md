# Issue #1106 probe record: #1102 part 3, local-draft report on production (run 1)

Probe, no new logic. Run 2027-01-02T08:22:41Z against the production database
copy named by `NEXUS_PROD_DB_SNAPSHOT`, opened read-only (`file:...?mode=ro`;
the live database is never opened). The same numbers are posted as one comment
on #1102.

## Start gate

Part 1 of #1102 is #1104 (record which paid experiment got a local draft handed
over). Its history on `main`:

- original merge `72b6303` at 2026-12-18T15:53:41Z, reverted the same evening
  by #1112 (`3a9dec9`, 2026-12-18T22:05:59Z);
- re-landed 2026-12-19 as #1117 part a (`11482fb`, 15:43:52Z, the
  `local_draft_handovers` table + `record_handover()`) and #1118 part b
  (`6608cac`, 16:27:57Z, wiring `record_handover` into
  `handover_for_experiment` - without part b no handover row can exist).

Part 1 has therefore been continuously on main since 2026-12-19. In the date
frame the owner uses ("es darf erst ab 2027-01-02 starten", released
2027-01-02), 2026-12-19 + 14 days = 2027-01-02 = the run date, so "Teil 1 seit
mindestens 14 Tagen übernommen" holds (14 days from the re-land, 15 from the
original merge) and the absolute start date 2027-01-02 is reached. At
timestamp granularity the full 14 days since the re-land complete only at
15:43-16:27Z on 2027-01-02; the owner released the issue for 2027-01-02 and
the snapshot covers all data through 08:22:32Z, so the probe runs now with
that caveat noted.

## Window and command

The 14 days since part 1 merged (re-land completed, part b):
`[2026-12-19T16:27:57+00:00, 2027-01-02T16:27:57+00:00)`.

    python3 scripts/local_draft_report.py --db "$NEXUS_PROD_DB_SNAPSHOT" \
        --since 2026-12-19T16:27:57+00:00 --until 2027-01-02T16:27:57+00:00

Boundary robustness (all read-only runs against the same snapshot): anchoring
at part a (15:43:52Z) or truncating `--until` at the snapshot time gives
identical numbers (no paid start falls between those bounds); anchoring at the
reverted original merge (2026-12-18T15:53:41Z) would give no_draft n=43,
median 144.8, attempt share 0.581 - same verdict. The verdict is insensitive
to the boundary choice.

## Report (exact script output)

    window: 2026-12-19T16:27:57+00:00 .. 2027-01-02T16:27:57+00:00

    | arm | n | retries | median s | first_try_merge_share | attempt_merge_share |
    | --- | --- | --- | --- | --- | --- |
    | draft | 0 | 0 | - | - | - |
    | no_draft | 41 | 40 | 143.6 | 1.000 | 0.561 |

    applied_tests_pass: 0/193 (share 0.000)
    verdict: insufficient

The five numbers: n per arm draft 0 / no_draft 41; median
implementing->verifying seconds no_draft 143.6 (draft: no data, n=0);
first-try merge share no_draft 1.000 (1/1; draft: no data); applied_tests_pass
rate 0/193 = 0.000; verdict insufficient. Extra context: no_draft retries 40,
attempt merge share 0.561 (23/41).

## Why the draft arm is empty

`local_draft_handovers` has 0 rows (all time). Handover eligibility
(`modules/local_draft._rows_for_issue`) only considers `applied_tests_pass` /
`applied_tests_fail` drafts, and of the 193 finished `local_drafts` rows none
reached `applied_tests_*` (outcomes: too_slow 81, not_called 77, no_diff 35).
No draft was ever eligible, so no handover was ever recorded and no paid start
could land in the draft arm.

## Verdict and follow-up

Verdict `insufficient` (draft arm n=0 < MIN_ARM_SIZE=5; small arms are checked
first, so no share is meaningful). This is insufficient run 1 (no earlier
#1106 report exists in `docs/measurements/` or git history; the issue was
released today). Per the issue: the counts are posted as a comment on #1102
and the probe runs again 7 days later (on/after 2027-01-09); after 2
insufficient runs a proposal goes to the owner. No code change: the
`NEXUS_LOCAL_DRAFTS` default in `modules/local_draft.enabled()` is untouched
and #1102 stays open.
