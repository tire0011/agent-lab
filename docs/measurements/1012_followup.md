# Issue #1012 follow-up measurement: how often would the #1008 disagreement fallback fire in production?

Review follow-up for #1008 (found by the claude review of PR #1011, deferred
so #1008 could merge): `modules/targeted_verification.py`
`parse_changed_paths` was changed to also return `None` (full-suite fallback)
whenever the `timing_check.changed_paths` regex and the strict
`diff --git`/`+++` header parse disagree - which includes CRLF diffs, which
used to parse. Safe, but possibly more full-suite fallbacks than before.
This document records that frequency on the real production verification
history, measured by `scripts/verify_issue_1012_followup.py`.

Note: #1008 was reverted by #1013, so this is a replay of the *historical*
guard on stored data, not of the current code. The snapshot cannot establish
why no stored diff contains a carriage return; it only shows that none of the
stored `diff_text` values does.

## Metric definitions

- The *verification cohort* is every distinct non-empty `experiments.diff_text`
  of an experiment that has at least one `verification_runs` row (407 distinct
  stored diffs from 407 experiments in the snapshot). The total
  `verification_runs` row count (536) is reported separately: retries of one
  experiment can verify different diffs, and a stored `diff_text` can be
  truncated or updated after a repair, so the replayed cohort does **not**
  cover every historical run input - the disagreement counts below apply only
  to the stored text. The *all_experiments* cohort (427 distinct stored diffs)
  is reported for context.
- Each distinct stored diff is replayed once through both parsers exactly as
  #1008 saw them: the `timing_check` MULTILINE regex (`diff --git` headers and
  `+++` lines) and the strict per-line parse (`splitlines()` plus the strict
  header/file-line regexes). The comparison uses the strict header and `+++`
  set only; the `---` old side, which the historical guard excluded from its
  comparison, is not part of the path differences. Outcomes:
  - `agree` - both extract the same header/`+++` paths; no fallback from
    parsing,
  - `disagreement` - the two differ, so the #1008 guard would newly return
    `None` and force the full suite (split into `disagreement_cr` when the
    diff contains a carriage return anywhere - not proven to be CRLF line
    endings - and `disagreement_other` otherwise),
  - `strict_error` - a header/file line already fails the strict parse, so
    the result was `None` before #1008 too,
  - `empty` - both find no paths, `None` either way.
- Note on the production path: the subset planner calls
  `select_tests(None, worktree, changed_paths=...)` with paths from
  `git diff --name-only -z`, not with a diff string, so `parse_changed_paths`
  is not on the live verification path today; the measurement replays the
  stored diffs through both parsers to quantify what the guard would have
  caught.

## Review findings addressed

Each numbered finding of the blocking review of experiment 79533b79, and the
file that addresses it:

1. Run count vs replayable diffs: `scripts/verify_issue_1012_followup.py`
   now replays and counts disagreements per distinct stored diff, reports
   `verification_runs` (total rows) separately from `replayed_diffs`, drops
   any claim that the cohort covers every run input, limits the zero result
   to the stored text (see `caveats` in the report), and this document notes
   that #1008 was reverted by #1013 and that the snapshot cannot establish
   why no carriage return occurs.
2. Empty-cohort handling: `scripts/verify_issue_1012_followup.py` `main()`
   now requires a non-empty verification cohort for exit 0 and returns the
   documented incomplete status (exit 2) when the snapshot is omitted;
   `tests/test_issue_1012_followup.py` pins both.
3. `--out` safety: `scripts/verify_issue_1012_followup.py` rejects
   destinations resolving to the input database (same path, symlink alias,
   or hard link via device+inode) and writes the report through a temporary
   file plus atomic `os.replace`, so a failed or interrupted write never
   truncates an existing report; `tests/test_issue_1012_followup.py` covers
   all of these.
4. Categorization: `scripts/verify_issue_1012_followup.py` labels the
   breakdown `disagreement_cr` = diffs containing a carriage return anywhere
   (CRLF not proven) and compares example path differences against the strict
   header and `+++` set only, excluding old-side (`---`) paths;
   `tests/test_issue_1012_followup.py` pins both.

## Data sources

Read only the SQLite copy supplied via `NEXUS_PROD_DB_SNAPSHOT`, opened
read-only (`mode=ro`); the live database is never opened. The snapshot held
506 experiments (created 2026-08-13T12:44:34Z .. 2026-12-10T14:48:04Z) and
536 verification runs (started 2026-09-04T16:48:12Z .. 2026-12-10T14:23:26Z;
377 succeeded, 99 failed, 37 needs_review, 23 timed_out). Measurement taken
2026-12-10 14:53 UTC.

## Commands

```bash
python3 scripts/verify_issue_1012_followup.py --db "$NEXUS_PROD_DB_SNAPSHOT" --max-examples 20
python3 -m unittest tests.test_issue_1012_followup -v   # 26 tests, OK
```

## Results

| cohort | experiments | replayed diffs | agree | disagreement (cr / other) | strict_error | empty |
|---|---|---|---|---|---|---|
| verification (has `verification_runs`; 536 run rows) | 407 | 407 | 407 | **0 (0 / 0), 0.0%** | 0 | 0 |
| all_experiments | 427 | 427 | 427 | **0 (0 / 0), 0.0%** | 0 | 0 |

No stored production diff contains a carriage return (checked directly:
0 of 506 `diff_text` values match `'%\r%'`), and no header fails the strict
parse. Both parsers agree on every stored diff text.

## Conclusion

On the stored production verification history the #1008 disagreement guard
would have added zero extra full-suite fallbacks: 0 of the 407 replayed
verification-linked stored diffs (0 of 427 overall) would newly fall back,
and none of those stored diffs even contains a carriage return. This says
nothing about diffs whose stored text was later truncated or updated, and the
snapshot cannot establish why carriage returns are absent from the stored
text. #1008 has since been reverted by #1013; the measurement can be re-run
any time with the command above.
