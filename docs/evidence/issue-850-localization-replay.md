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
JSON records this. What the tracked file can still show:

- each row's `recall_at_5`/`precision_at_5` equals `metrics(predicted, actual)`
  recomputed from the stored predictions and changed files;
- commit SHAs are distinct 40-hex strings and every `seconds` value is finite
  and non-negative;
- the stored `summary` (row count, thresholds, `misses`) equals
  `summarize_rows(rows, ...)` recomputed with the stored thresholds;
- `verification.rows_sha256` equals the SHA-256 over the canonical JSON of
  `rows`, and equals the digest pinned for this file in `REVIEWED_REPLAYS`
  in `scripts/localization_replay_followup.py`. A missing or `null` digest is
  rejected.

What it cannot show: that these rows are the rows of the original VM
database. The digest was computed from the copied rows when they were
committed, so it only proves that the committed row payload has not changed
since then. The internal checks only prove that the rows and summary agree.

`scripts/localization_replay_followup.py` runs these checks on every preview
and `--apply`, and `tests/test_issue_850_localization_followup.py` covers
them.

## Reviewed action plan

GitHub actions come only from the `REVIEWED_REPLAYS` entry for this file. It
pins the row digest, the #721 thresholds, the replay context, the comment
targets (#696, #637) and the issue to close (#696, only because recall
missed). The preview prints that plan, and `--apply` runs the same plan.

Any other evidence file passed with `--evidence <file>` is validation-only.
The row count, thresholds and missed gates come from that file, so a future
replay can be checked without editing the script. The preview shows the
rendered comment with an empty `actions` list, and `--apply` refuses the file.
To act on a future replay, add a `REVIEWED_REPLAYS` entry for it in a reviewed
change.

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
fails or the command is interrupted, rerun it from the same checkout. It
checks for each exact comment and the issue state before writing, so a rerun
does not post a comment twice or close the issue again. If an issue already
has a different comment with the `nexus-issue-850-localization-replay`
marker, the command stops without posting. Apply from one checkout at a time.

The apply command does not run automatically after the merge. Someone must
run it and then confirm on GitHub that both comments are visible and #696 is
closed.
