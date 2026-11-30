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
