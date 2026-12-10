# Issue #1012 follow-up measurement: how often would the #1008 disagreement fallback fire in production?

Review follow-up for #1008 (found by the claude review of PR #1011, deferred
so #1008 could merge): `modules/targeted_verification.py`
`parse_changed_paths` was changed to also return `None` (full-suite fallback)
whenever the `timing_check.changed_paths` regex and the strict
`diff --git`/`+++` header parse disagree - which includes CRLF diffs, which
used to parse. Safe, but possibly more full-suite fallbacks than before.
This document records that frequency on the real production verification
history, measured by `scripts/verify_issue_1012_followup.py`.

## Metric definitions

- The *verification cohort* is every `experiments` row with a non-empty
  `diff_text` that has at least one `verification_runs` row (406 experiments
  covering 535 production verification runs in the snapshot). The
  *all_experiments* cohort (426 rows with a non-empty `diff_text`) is reported
  for context.
- Each stored diff is replayed through both parsers exactly as #1008 saw
  them: the `timing_check` MULTILINE regex (`diff --git` headers and `+++`
  lines) and the strict per-line parse (`splitlines()` plus the strict
  header/file-line regexes). Outcomes:
  - `agree` - both extract the same header/`+++` paths; no fallback from
    parsing,
  - `disagreement` - the two differ, so the #1008 guard would newly return
    `None` and force the full suite (split into `crlf` when the diff contains
    a carriage return, `other` otherwise),
  - `strict_error` - a header/file line already fails the strict parse, so
    the result was `None` before #1008 too,
  - `empty` - both find no paths, `None` either way.
- Note on the production path: the subset planner calls
  `select_tests(None, worktree, changed_paths=...)` with paths from
  `git diff --name-only -z`, not with a diff string, so `parse_changed_paths`
  is not on the live verification path today; the measurement replays the
  stored diffs through both parsers to quantify what the guard would catch.

## Data sources

Read only the SQLite copy supplied via `NEXUS_PROD_DB_SNAPSHOT`, opened
read-only (`mode=ro`); the live database is never opened. The snapshot held
505 experiments (created 2026-08-13T12:44:34Z .. 2026-12-10T14:05:24Z) and
535 verification runs (2026-09-04T16:48:12Z .. 2026-12-10T12:31:47Z; 376
succeeded, 99 failed, 37 needs_review, 23 timed_out). Measurement taken
2026-12-10 14:11 UTC.

## Commands

```bash
python3 scripts/verify_issue_1012_followup.py --db "$NEXUS_PROD_DB_SNAPSHOT" --max-examples 20
python3 -m unittest tests.test_issue_1012_followup -v   # 12 tests, OK
```

## Results

| cohort | experiments | agree | disagreement (crlf / other) | strict_error | empty |
|---|---|---|---|---|---|
| verification (has `verification_runs`) | 406 | 406 | **0 (0 / 0), 0.0%** | 0 | 0 |
| all_experiments | 426 | 426 | **0 (0 / 0), 0.0%** | 0 | 0 |

No stored production diff contains a carriage return (checked directly:
0 of 505 `diff_text` values match `'%\r%'`), and no header fails the strict
parse. Both parsers agree on every recorded diff.

## Conclusion

On the production verification history the #1008 disagreement guard adds
zero extra full-suite fallbacks: 0/406 verification-linked diffs (0/426
overall) would newly fall back, and none of those would be CRLF-driven.
The CRLF case the review worried about does not occur in practice because
git on the production VM emits LF diffs. The guard remains a cheap safety
net for the day a diff arrives with different line endings; the measurement
can be re-run any time with the command above.
