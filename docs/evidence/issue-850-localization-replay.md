# #850 localization replay follow-up

The JSON evidence preserves all 20 scored commits from the November 30, 2026
VM replay for #721. The source was the saved replay database from experiment
`5df5ea8cbdbe4bba9fea07cc4daace2a`. The rows include the original predictions,
changed files, per-commit scores, and elapsed times.

| Measure | Result | Threshold |
| --- | ---: | ---: |
| Mean recall@5 | 0.033333 | ≥ 0.60 |
| Mean precision@5 | 0.050000 | |
| Median elapsed time | 53.60 s | < 60 s |
| p90 elapsed time | 71.32 s | |

Recall failed the gate. Keep `NEXUS_LOCAL_LOCALIZE` off by default. The
five-before/five-after prompt-token comparison was conditional on enabling it.

## Provenance and verification

That source database (`localization_replay_850.db`) lived in `/tmp` on the
replay VM and was never committed; the temp directory was cleaned up, so the
rows can no longer be re-read from the source. The `verification` block in the
JSON records this and how the tracked rows were verified anyway:

- each row's `recall_at_5`/`precision_at_5` equals `metrics(predicted, actual)`
  recomputed from the stored predictions and changed files;
- commit SHAs are distinct 40-hex strings and every `seconds` value is finite
  and non-negative;
- the stored `summary` (including its row count and `misses`) equals
  `summarize_rows(rows)` recomputed from the rows;
- `verification.rows_sha256` pins the exact row payload (SHA-256 over the
  canonical JSON of `rows`), so any later edit to the file is detectable even
  when the consistency checks alone would still pass.

`scripts/localization_replay_followup.py` enforces all of these on every
preview and `--apply`, and `tests/test_issue_850_localization_followup.py`
covers them. The script derives the expected row count, thresholds and missed
gates from the evidence itself, so a future replay evidence file can be
followed up with `--evidence <file>` without editing the script.

This command previews the two GitHub comments and the close action.

```sh
python scripts/localization_replay_followup.py
```

After review, apply the same actions through the repository's GitHub work
tracker.

```sh
python scripts/localization_replay_followup.py --apply
```

The apply command confirms both comments before closing #696. If a request
fails or the command is interrupted, rerun it from the same checkout once the
GitHub state is visible. It checks for each exact comment and the issue state
before writing. Apply from one checkout at a time.
