# Issue #1102 follow-up: the local-draft impact measurement (part 2, #1105)

Review follow-up for #815 (found by the mistral review of PR #1101, deferred so
the change could merge). #815 asked for a 2-week measurement comparing paid
experiments that got a local draft handed over against those that did not:
implementation seconds, first-try merge share, and the drafts' own
`applied_tests_pass` rate - success at +15 points first-try merge or -25 % paid
seconds, otherwise disable `NEXUS_LOCAL_DRAFTS`. That measurement can only run
on production data after the merge, so #1102 was split into three parts:

1. **#1104 (merged 2026-12-18, commit 72b6303)** - record which paid experiment
   got a local draft handed over: the `local_draft_handovers` table plus
   `modules/local_draft.record_handover`, called from
   `handover_for_experiment` whenever it returns a non-empty section.
2. **#1105 (this change)** - the measurement tooling: a pure
   `modules/local_draft_impact.measure(conn, since, until) -> Report` and the
   CLI `scripts/local_draft_report.py`, with tests and this document defining
   the window and cohort definitions.
3. **#1106 (date-gated probe, not before 2027-01-02 and not before 14 days
   after part 1 merged)** - run the report on the production snapshot for the
   window since part 1 merged, post the numbers on #1102, and act on the
   verdict (keep / disable / insufficient).

**Status: the tooling is implemented and tested; the production measurement
itself has NOT run yet** - the 2-week window since part 1 merged (2026-12-18)
has not elapsed, and #1106 owns that run. A smoke run of the CLI against the
production snapshot on 2026-12-18 (window 2026-12-18T00:00Z..now) exited 0 and
reported `insufficient` with draft arm n=0 (no handovers recorded yet, as
expected on day one) - proof the read-only tooling runs, not a measurement
result. The Results section below is intentionally left for #1106.

## Cohort definitions

All definitions are implemented in `modules/local_draft_impact.py` (module
docstring) and pinned by `tests/test_issue_1105_local_draft_impact.py`.

- **Issue experiment**: an `experiments` row whose GitHub issue number
  resolves - `source_type == 'issue'` with a numeric `source_id`, or a
  `GitHub Issue #N` mark in the goal text. This is exactly the rule
  `modules/local_draft.issue_number` uses for handover recording, so the cohort
  and the handover records cannot disagree about which issue an experiment
  belongs to.
- **Paid start**: `implementation_provider` is one of `codex`, `claude`,
  `mistral` (`PAID_PROVIDERS`, mirroring `modules/coding_provider.KNOWN_PROVIDERS`
  - a test pins the mirror). `local` runs the free local model and `NULL`
  predates the column; neither is a paid start.
- **Measurement window**: half-open `[since, until)` on the experiment's
  **paid-start timestamp** - `implementation_started_at`, else its first
  `activity_log` transition into `implementing`, else `created_at`. For the
  #1106 probe: `--since` = the part-1 merge time (2026-12-18T16:53Z),
  `--until` = 14 days later.
- **Arms**: a cohort experiment is in the `draft` arm when
  `local_draft_handovers` has a row for its id (part 1), otherwise in
  `no_draft`.
- **First try**: the earliest-created experiment row of the issue anywhere in
  the database (any provider, including never-started rows such as policy
  rejections - #1105 says "the first experiment of the issue"), ordered by
  `created_at` with an id tie-break; an unparseable `created_at` sorts last.
  A pre-window, free (`local`), or never-started earlier row therefore makes
  an in-window paid run a retry, and a retry's merge never counts as a
  first-try merge. Only cohort experiments that are their issue's first try
  count toward an arm's share. (This literal reading means a never-started
  earlier row removes the issue from both arms' first-try denominators; it is
  pinned by `test_never_started_earlier_row_claims_first_try` and flagged here
  so Nexus can revisit it if the probe's samples look too small.)

## Metric definitions

- **n** per arm: cohort experiments in the arm. `open` reports how many are
  still in a non-terminal status; an open first try counts as not merged
  (conservative) and is visible in the report.
- **Median implementation seconds** per arm: from the `activity_log` pair
  transition into `implementing` / transition `implementing -> verifying` (the
  #1105 definition). When that pair is incomplete, the
  `implementation_started_at` / `implementation_ended_at` columns are the
  fallback - they cover runs that ended inside `implementing` (failed, timed
  out), which the activity pair cannot see. An experiment with neither counts
  in `n` but not in the seconds sample (`seconds_sample`, and
  `in_window_missing_seconds` in the cohort section, make this auditable).
- **First-try merge share** per arm: among the arm's first tries, the share
  whose `experiment_adoptions` row ended `adopted`/`merged` (`MERGED_STATUSES`,
  mirroring `modules/tick_replay.py`).
- **Drafts' `applied_tests_pass` rate**: over all finished `local_drafts` rows
  (every outcome but `running`) - the free capability measure of the local
  model on real open issues that #815 asked for. The report also gives the
  same rate restricted to drafts created inside the window, plus the full
  outcome breakdown.
- **Cohort integrity**: handover rows pointing at an unknown experiment or at
  a different issue than the experiment resolves to are counted
  (`handovers_unknown_experiment`, `handovers_issue_mismatch`), so a broken
  part-1 recording shows up in the report instead of silently mis-arming the
  cohort.

## Verdict rule (from #815)

- `insufficient` when either arm has fewer than 5 experiments (`MIN_ARM_SIZE`).
- `keep` when the draft arm's first-try merge share is at least 15 percentage
  points higher than the no-draft arm's, **or** its median paid implementation
  seconds are at least 25 % lower.
- `disable` otherwise - #1106 then turns `NEXUS_LOCAL_DRAFTS` off by default
  and links the report.

A criterion whose inputs are undefined in an arm (no first tries, no seconds
sample) cannot fire; the report's `verdict_reasons` list states which
criteria were evaluated and why the verdict came out. All comparisons use
full-precision values - rounding is display-only - so a keep/disable decision
at the threshold can never flip on rounded numbers (a review finding during
#1105: shares rounded to 4 decimals made a true +14.995-point delta subtract
to exactly +15.0; `tests/test_issue_1105_local_draft_impact.py`
`test_delta_just_below_15_points_is_not_keep_end_to_end` pins the fix).

## Data sources

Read only the SQLite copy supplied via `NEXUS_PROD_DB_SNAPSHOT` (or `--db`),
opened read-only (`mode=ro`); the live database is never opened, and a missing
file is an error, never created. Tables that do not exist yet (a snapshot from
before #815/#1104) read as empty, so the tooling runs against any snapshot.
The smoke run on 2026-12-18 read a snapshot with 590 experiments (528 with a
resolvable issue, 491 paid issue experiments), 4578 activity rows, 443
adoptions, 5 `local_drafts` rows (all `too_slow`) and 0
`local_draft_handovers` rows.

## Commands

```bash
# The #1106 probe (window = 14 days since part 1 merged):
python3 scripts/local_draft_report.py \
  --since 2026-12-18T16:53:00+00:00 --until 2027-01-01T16:53:00+00:00 \
  --db "$NEXUS_PROD_DB_SNAPSHOT"            # Markdown + fenced JSON (default)

python3 scripts/local_draft_report.py --since ... --until ... --format json     # pure JSON
python3 scripts/local_draft_report.py --since ... --until ... --format markdown  # pure Markdown

python3 -m pytest tests/test_issue_1105_local_draft_impact.py -q   # 54 tests
python3 -m pytest tests/test_issue_815_local_drafts.py -q         # 36 tests (part 1)
```

Exit codes: 0 = report produced, 1 = failed (bad window, missing snapshot
file, missing `experiments` table), 2 = incomplete (no snapshot provided).

## Results

Left for #1106: the 2-week window since part 1 merged has not elapsed, so no
production numbers exist yet. The smoke run on 2026-12-18 (window
2026-12-18T00:00Z..21:41Z) produced `insufficient` (draft arm n=0, no_draft
arm n=7, 0 handovers recorded) - tooling proof only, not a measurement.
