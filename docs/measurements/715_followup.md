# #848 measurement plan: before/after for the #715 lessons store

Follow-up for the review of PR #847 (issue #715, "Lessons store: learn from
failed-then-fixed experiments and feed the matching lessons into the next
coding run"). The review deferred the issue's own measure so the change could
merge: **the repeat rate of the same failure reason per 20 experiments before
vs after the merge, and prompt-size-within-budget on live runs, can only be
evaluated on production data after the merge.** `failure_recurrence_stats`
exists (`modules/experiment_lessons.py`), but no before/after comparison has
been recorded yet, and no prompt-size-within-budget metric exists for live
runs. This document is the plan that makes that evaluation reliable once
production data is available. It is documentation only: no code changes, no
wiring yet.

- Change under measurement: commit `178a1c2` ("Lessons store ... (#715)",
  merged 2026-11-27T21:31:58+01:00 = **2026-11-27T20:31:58Z** via PR #847).
- Merge boundary (the "before/after" split): the commit timestamp above.
  Experiments with `created_at < boundary` are "before", the rest "after".
- Status: planned, not started. No measurement has been run; the results log
  at the bottom is empty by design.

## Scope and non-goals

- In scope: metric definitions, data sources, collection workflow, data
  quality checks, required telemetry, retention, scheduling, acceptance
  criteria, owners, and a placeholder verification script that can be wired
  when data arrives.
- Out of scope: any code change to the lessons store or the measurement
  functions, any change to the live database, any GitHub write. The
  placeholder below is embedded in this document on purpose; it is not
  imported by any module and runs only when invoked by hand against a
  snapshot.

## Metric definitions

### M1 — failure repeat rate per 20 experiments (before vs after)

Computed by `failure_recurrence_stats(db_path, window=20)` in
`modules/experiment_lessons.py:1426`, unchanged. Semantics, so the numbers are
interpreted the same way everywhere:

- Window: the newest `window` (20) rows of `experiments` by
  `created_at DESC, id DESC`. For the before/after comparison the window is
  split at the merge boundary (see workflow): the "before" window is the
  newest 20 experiments with `created_at < boundary`, the "after" window the
  newest 20 with `created_at >= boundary` (i.e. the first 20 post-merge
  experiments once they exist).
- Failure events of one experiment (`_failure_events`): every
  `verification_runs` row with status `failed`/`needs_review`/`hung_test` that
  has an error or a non-zero exit code; the experiment row's own finding when
  its status is `failed`/`timed_out`/`needs_review`; the linked
  `experiment_adoptions` row's `reason` when its status is
  `failed`/`needs_review` (review-blocked merges count). Identical
  signatures within one experiment are deduplicated.
- Signature (`_signature`): redacted, lowercased tokens of length >= 4 that
  are not digits and not stopwords, sorted and deduplicated, capped at 24
  tokens. Generic reasons such as "tests failed (exit code 1)" produce an
  empty signature and never count as repeats.
- Repeat: an event whose signature was already seen **earlier in the window
  on the same source** (`source_type`, `source_id` pair). Cross-issue repeats
  do not count.
- Output: `{window, failure_events, repeated, repeat_rate}` with
  `repeat_rate = repeated / failure_events` (0.0 when there are no events).
- Comparison: `repeat_rate_after < repeat_rate_before` is the expected effect
  of injecting lessons; the delta `after - before` is reported alongside the
  absolute rates. The measure also rides along on the read side today:
  the `lessons_list` operation (`modules/operations_registry.py`) and is
  informational only there.

### M2 — prompt-size-within-budget on live runs

Two sub-metrics over live post-merge coding runs (initial implementation and
`implementation_repair` prompts — the ones that get a lessons section):

- M2a (section bound): every rendered "Lessons from earlier runs" section is
  `<= LESSONS_SECTION_MAX_CHARS` (1600 chars,
  `modules/experiment_lessons.py:70`). Enforced by construction in
  `render_lessons_section` (whole entries are fitted or left out, never
  truncated mid-entry; at most `MAX_LESSONS_PER_PROMPT` = 5 entries). On live
  runs the check is: for each post-merge experiment with rows in
  `experiment_lesson_injections`, the dispatched section stayed within the
  bound. Direct per-run verification needs the missing telemetry field
  `experiments.lessons_section_chars` (gap G2) — today it is only verifiable
  by construction plus unit tests, or reconstructed from a stored full prompt
  when one exists.
- M2b (whole-prompt budget): the dispatched prompt (including the section)
  stays within the worker's budget for that model. Observable today through
  `runs.input_tokens` for `run_kind LIKE 'implementation%'` (the worker audit
  in `modules/worker_audit.py` records actual usage per call) and
  `experiments.implementation_usage_json`; there is no per-run `prompt_chars`
  field (gap G2).

## Data sources

Single source of truth: the production SQLite run store, `AGENT_DB_PATH`
(default `/var/lib/nexus/agent.db`). **The live database is never opened for
measurement.** A measurement reads a private snapshot copy only:
`NEXUS_PROD_DB_SNAPSHOT` (see `production_db_snapshot()` in
`modules/coding_worker.py:163`): a fresh copy of the production DB via the
SQLite backup API from a `mode=ro` connection, placed in the measurement
agent's own TMPDIR and pruned after 6 h. All queries below run against that
copy, opened `mode=ro`.

Tables and fields used:

| Table | Fields used | For |
| --- | --- | --- |
| `experiments` | `id`, `created_at`, `status`, `source_type`, `source_id`, `error`, `test_exit_code`, `test_output`, `quality_evaluation_json`, `implementation_usage_json` | window split, failure events, M2b |
| `verification_runs` | `experiment_id`, `iteration`, `status`, `exit_code`, `error`, `output` | failed verification iterations |
| `experiment_adoptions` | `experiment_id`, `status`, `reason` | review-blocked merges |
| `experiment_lessons` | `id`, `status`, `injected_count`, `ineffective_count`, `last_injected_at` | M1 context, lesson effectiveness |
| `experiment_lesson_injections` | `lesson_id`, `experiment_id`, `injected_at` | which live runs got which lessons (M2) |
| `runs` | `run_kind`, `input_tokens`, `timestamp`, `input_description` | M2b live prompt tokens per worker call |
| `codex_tasks` | — | **not** a source for experiment prompts (see DQ8) |

Read-only surfaces that already expose parts of this: the `lessons_list`
controller operation (includes the current recurrence line), `GET /lessons`
(`api_routers/experiments.py:164`).

## Data collection workflow

1. Obtain a snapshot: run inside an agent/experiment that receives
   `NEXUS_PROD_DB_SNAPSHOT` (or copy `AGENT_DB_PATH` with the SQLite backup
   API from a `mode=ro` connection into a TMPDIR file). Never point the
   measurement at the live path; the placeholder refuses it.
2. Split the window at the merge boundary `2026-11-27T20:31:58+00:00`
   (overridable with `--boundary`): read all `experiments(id, created_at)`,
   parse timestamps, take the newest 20 on each side.
3. For each side, make a private temp copy of the snapshot (backup API) and
   `DELETE FROM experiments WHERE id NOT IN (<window ids>)` on the copy. The
   production function `failure_recurrence_stats` takes only a newest-N
   window (gap G3), so pruning the copy makes its window exactly the side's
   window without changing any code. Orphaned `verification_runs` /
   `experiment_adoptions` rows left behind are harmless: both are queried per
   kept experiment id only.
4. Call `failure_recurrence_stats(copy, window=20)` on each pruned copy.
   Record `{before, after, repeat_rate_delta, window sizes, failure_events}`.
5. M2: count `experiment_lesson_injections` for post-boundary experiments,
   read `runs` (`run_kind LIKE 'implementation%'`, `input_tokens > 0`) for
   live prompt-token maxima, and — once the wiring adds it —
   `experiments.lessons_section_chars` for the direct M2a check.
6. Write the aggregate result (never raw failure text, never the snapshot)
   to `docs/evidence/issue-848-<date>.json` plus a short
   `docs/evidence/issue-848-<date>.md` summary, append a row to the results
   log below, and post the summary as a comment on GitHub issue #848
   (controller-side GitHub work goes through `github_mcp_call`).

## Data quality checks

- DQ1 — snapshot integrity: the copy is produced with the SQLite backup API
  from a read-only source; run `PRAGMA quick_check` on the copy before use
  and abort on anything but `ok`.
- DQ2 — window completeness: report actual window sizes per side. If the
  after-window has fewer than 20 experiments, or either side has zero failure
  events, the comparison is "insufficient data" — do not compute a verdict.
- DQ3 — missing tables: `failure_recurrence_stats` treats a missing store as
  zeros (it catches `sqlite3.OperationalError`); a side reporting
  `failure_events == 0` is treated as a data problem, not as a perfect score.
- DQ4 — timestamps: parse with `datetime.fromisoformat` (accept a `Z`
  suffix, assume UTC when naive, epoch when unparseable) and count
  unparseable values; a large unparsable count invalidates the split.
- DQ5 — signatures: the denominator `failure_events` counts only events with a
  non-empty signature; generic reasons never inflate either side.
- DQ6 — redaction: all failure text passes through `redact()` before it
  becomes a signature or is stored; evidence files contain aggregate numbers
  only, no raw reasons, paths, or secrets.
- DQ7 — per-source bucketing: repeats count only within the same
  `(source_type, source_id)`; the report lists the top contributing sources so
  a single hot issue cannot be read as a system-wide repeat.
- DQ8 — stored prompt slices are not the prompt: `runs.input_description` is
  only `task[:500]` and the lessons section is appended at the **end** of the
  coding prompt, so it is not in that slice; `codex_tasks.prompt` is truncated
  at 16 KiB and is only written for mailbox-bridge tasks, not experiment
  workers. Neither may be used to measure the section; M2a needs the dedicated
  telemetry field (G2).
- DQ9 — replay safety: `experiment_lesson_injections` has PK
  `(lesson_id, experiment_id)` and `experiment_lesson_events` has PK
  `(lesson_id, experiment_id, signature)`, so replays never double-count;
  the measurement itself is read-only and idempotent.

## Required telemetry fields

Already present (no wiring needed):

- `experiments`: `id`, `created_at`, `status`, `source_type`, `source_id`,
  `error`, `test_exit_code`, `test_output`, `quality_evaluation_json`,
  `implementation_usage_json`.
- `verification_runs`: `experiment_id`, `iteration`, `status`, `exit_code`,
  `error`, `output`.
- `experiment_adoptions`: `experiment_id`, `status`, `reason`.
- `experiment_lessons` / `experiment_lesson_injections` /
  `experiment_lesson_events`: injection and effectiveness counters.
- `runs`: `run_kind`, `input_tokens`, `timestamp` (worker audit, M2b).

Missing (gaps to close when the script is wired; none blocks M1):

- G1 — no before/after comparison has ever been recorded; this plan plus the
  first run of the placeholder closes it.
- G2 — no per-run prompt-size field: add `experiments.lessons_section_chars`
  (chars of the rendered section actually dispatched, 0 when none) and/or a
  `prompt_chars` on the worker-audit `runs` row. Until then M2a is verified
  by construction (unit tests on `render_lessons_section`) and M2b via
  `runs.input_tokens`.
- G3 — `failure_recurrence_stats` has no time bound (newest-N only): either
  add optional `until`/`since` parameters when wiring, or keep the
  prune-the-private-copy approach from the workflow (no code change).
- G4 — no recorded merge boundary in the DB: either hardcode commit
  `178a1c2`'s timestamp as the default (as the placeholder does) or store a
  `service_settings` key at deploy time.
- G5 — window of 20 is small: report absolute counts next to rates; the
  acceptance criterion is directional, not a significance claim.

## Data retention and privacy

- Raw snapshots are private temp copies in TMPDIR, pruned after 6 h
  (`modules/coding_worker.py`); they are never committed, never copied to
  the repo, and never opened read-write.
- Only aggregate, redacted results are committed, under
  `docs/evidence/issue-848-*.{json,md}`; they contain counts and rates, no
  failure text, no paths, no secrets.
- The live database is opened `mode=ro` only by the snapshot mechanism; the
  measurement itself opens only the copy, `mode=ro`.
- Retention of evidence: keep all recorded runs in git history (the results
  log below indexes them); the lessons tables themselves are governed by
  `MAX_LESSONS_TOTAL` / `EVICTED_PAIRS_MAX` in `modules/experiment_lessons.py`.

## Scheduling

- Trigger: after each finalized experiment, Nexus checks how many
  post-boundary experiments exist. When the count reaches a multiple of 20
  (20, 40, 60, ...) and that block has not been measured yet, run the
  measurement for the newest complete 20-experiment after-window.
- First evaluation: as soon as >= 20 post-merge experiments with >= 1
  failure event exist; until then the verdict stays "insufficient data".
- Re-evaluation: per 20-experiment block thereafter, plus a weekly re-check
  in case a block was missed. Each run appends one row to the results log.
- Execution: as a Nexus experiment or mailbox `task` (so the agent gets
  `NEXUS_PROD_DB_SNAPSHOT`), stdlib only, no paid calls required for the
  computation itself.

## Acceptance criteria

- AC1 (M1): with sufficient data (20 experiments and >= 1 failure event on
  each side of the boundary), `repeat_rate_after < repeat_rate_before`.
  Report `before`, `after`, and `delta` in absolute terms next to the
  verdict. If AC1 fails, check `ineffective_count` / demotions on the
  injected lessons before concluding the lessons store does not work — a
  repeat despite injection is exactly what the demotion path is for.
- AC2 (M2): 100% of live post-merge coding runs stay within budget —
  every dispatched lessons section `<= 1600` chars (M2a) and every
  implementation prompt within the worker budget (M2b, observed via
  `runs.input_tokens`). Any single over-budget run fails AC2 and is
  investigated as a `render_lessons_section` regression.
- Insufficient data (either window < 20 experiments or zero failure events on
  a side): no verdict; the run is recorded as "insufficient data".
- Overall: the follow-up is closed when at least one complete after-window
  has AC1 and AC2 evaluated on production data and the result is posted on
  issue #848.

## Owners

- Nexus (controller): schedules and runs the measurement, computes M1/M2,
  writes the evidence files and results-log row. Read-only against
  production.
- René (human owner): reviews each evidence file, approves the verdict, and
  posts/closes GitHub issue #848 (via `github_mcp_call` from the controller).
- Any worker running the placeholder: must hold `NEXUS_PROD_DB_SNAPSHOT` and
  must not write to the live database, GitHub, or any shared system.

## Verification script placeholder (not wired)

The block below is the lightweight placeholder to wire when production data
arrives: save it as e.g. `scripts/verify_715_followup.py` and run it with
`--db "$NEXUS_PROD_DB_SNAPSHOT"`. Stdlib plus the repo's own read-only
measure; it refuses the live database path, prunes private temp copies to
each side's window, reuses `failure_recurrence_stats` unchanged, and exits
non-zero when the acceptance criteria fail. It is intentionally not imported
anywhere yet.

```python
"""#848 placeholder: before/after measurement for the #715 lessons store.

NOT WIRED YET. Run against a private snapshot copy of the production database
(NEXUS_PROD_DB_SNAPSHOT), never against the live DB:

    python scripts/verify_715_followup.py --db "$NEXUS_PROD_DB_SNAPSHOT"

Stdlib + the repo's own read-only measure (modules.experiment_lessons).
Exit codes: 0 = acceptance criteria passed, 1 = failed or insufficient data,
2 = refused input (e.g. the live database path).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

WINDOW = 20  # the #715 measure: per-20-experiments window
LESSONS_SECTION_MAX_CHARS = 1600  # modules.experiment_lessons.LESSONS_SECTION_MAX_CHARS
# Merge boundary of PR #847: commit 178a1c2, 2026-11-27T21:31:58+01:00, in UTC.
DEFAULT_BOUNDARY = "2026-11-27T20:31:58+00:00"
LIVE_DB_PATH = "/var/lib/nexus/agent.db"


def _parse_ts(value: str) -> datetime:
    """Parse a stored timestamp; unparseable sorts as the epoch, naive as UTC."""
    text = str(value or "").strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return datetime.fromtimestamp(0, tz=timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _connect_ro(path: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)


def _window_ids(db_path: str, boundary: datetime, *, after: bool, window: int) -> list[str]:
    """Ids of the newest *window* experiments on one side of *boundary*."""
    conn = _connect_ro(db_path)
    try:
        rows = conn.execute("SELECT id, created_at FROM experiments").fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()
    side = [r for r in rows if (_parse_ts(r[1]) >= boundary) == after]
    side.sort(key=lambda r: (_parse_ts(r[1]), r[0]), reverse=True)
    return [r[0] for r in side[:window]]


def _window_copy(db_path: str, keep_ids: list[str], target: str) -> str:
    """Private temp copy of the snapshot with only *keep_ids* experiments left.

    failure_recurrence_stats takes a newest-N window only, so pruning the
    copy makes its window exactly this side's window without changing code.
    Orphaned verification_runs/adoption rows are never queried: both are read
    per kept experiment id only.
    """
    src = _connect_ro(db_path)
    dst = sqlite3.connect(target)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    conn = sqlite3.connect(target, timeout=10)
    try:
        with conn:
            if keep_ids:
                placeholders = ",".join("?" for _ in keep_ids)
                conn.execute(
                    f"DELETE FROM experiments WHERE id NOT IN ({placeholders})", keep_ids
                )
            else:
                conn.execute("DELETE FROM experiments")
    finally:
        conn.close()
    return target


def recurrence_before_after(db_path: str, boundary: str = DEFAULT_BOUNDARY,
                            window: int = WINDOW) -> dict:
    """M1: the #715 recurrence measure on both sides of the merge boundary."""
    from modules.experiment_lessons import failure_recurrence_stats

    edge = _parse_ts(boundary)
    before_ids = _window_ids(db_path, edge, after=False, window=window)
    after_ids = _window_ids(db_path, edge, after=True, window=window)
    result = {
        "boundary": boundary,
        "window": window,
        "before_window_size": len(before_ids),
        "after_window_size": len(after_ids),
    }
    with tempfile.TemporaryDirectory(prefix="issue848-") as tmp:
        before_copy = _window_copy(db_path, before_ids, str(Path(tmp) / "before.db"))
        after_copy = _window_copy(db_path, after_ids, str(Path(tmp) / "after.db"))
        result["before"] = failure_recurrence_stats(before_copy, window=window)
        result["after"] = failure_recurrence_stats(after_copy, window=window)
    result["repeat_rate_delta"] = round(
        result["after"]["repeat_rate"] - result["before"]["repeat_rate"], 3
    )
    result["sufficient_data"] = bool(
        len(before_ids) >= window
        and len(after_ids) >= window
        and result["before"]["failure_events"] > 0
        and result["after"]["failure_events"] > 0
    )
    return result


def prompt_size_within_budget(db_path: str,
                              *, max_chars: int = LESSONS_SECTION_MAX_CHARS) -> dict:
    """M2: live-run prompt size vs budget, from what is stored today.

    The per-run section length is not stored yet (gap G2); this reports the
    injection counts, the live prompt-token maxima per run kind, and checks
    the optional experiments.lessons_section_chars column when the wiring
    adds it.
    """
    conn = _connect_ro(db_path)
    try:
        try:
            injections = conn.execute(
                "SELECT COUNT(*) FROM experiment_lesson_injections"
            ).fetchone()[0]
        except sqlite3.OperationalError:
            injections = 0
        section_chars = None
        try:
            rows = conn.execute(
                "SELECT lessons_section_chars FROM experiments "
                "WHERE lessons_section_chars IS NOT NULL"
            ).fetchall()
            section_chars = [int(r[0]) for r in rows]
        except sqlite3.OperationalError:
            pass  # column not added yet: the direct-telemetry gap G2
        try:
            token_rows = conn.execute(
                "SELECT run_kind, COUNT(*), MAX(input_tokens) FROM runs "
                "WHERE input_tokens > 0 GROUP BY run_kind ORDER BY run_kind"
            ).fetchall()
        except sqlite3.OperationalError:
            token_rows = []
    finally:
        conn.close()
    over_budget = [c for c in (section_chars or []) if c > max_chars]
    return {
        "lesson_injections": injections,
        "section_chars_telemetry_available": section_chars is not None,
        "section_chars_samples": len(section_chars or []),
        "section_max_chars": max(section_chars) if section_chars else None,
        "over_budget_sections": len(over_budget),
        "within_budget": not over_budget,
        "max_input_tokens_by_run_kind": {
            str(r[0]): {"runs": int(r[1]), "max_input_tokens": int(r[2])}
            for r in token_rows
        },
    }


def evaluate(recurrence: dict, prompt: dict) -> dict:
    """AC1/AC2; AC values are None when the data is insufficient."""
    if not recurrence["sufficient_data"]:
        return {
            "ac1_repeat_rate_after_lower_than_before": None,
            "ac2_prompt_size_within_budget": None,
            "passed": False,
            "reason": "insufficient data: need 20 experiments and >=1 failure "
                      "event on each side of the boundary",
        }
    ac1 = recurrence["after"]["repeat_rate"] < recurrence["before"]["repeat_rate"]
    ac2 = bool(prompt["within_budget"])
    return {
        "ac1_repeat_rate_after_lower_than_before": ac1,
        "ac2_prompt_size_within_budget": ac2,
        "passed": bool(ac1 and ac2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", required=True,
        help="private snapshot copy of the production DB (NEXUS_PROD_DB_SNAPSHOT); "
             "never the live database",
    )
    parser.add_argument(
        "--boundary", default=DEFAULT_BOUNDARY,
        help="merge boundary ISO timestamp (default: PR #847 merge, commit 178a1c2)",
    )
    parser.add_argument("--window", type=int, default=WINDOW)
    args = parser.parse_args(argv)
    if Path(args.db).resolve() == Path(LIVE_DB_PATH).resolve():
        print("refusing to read the live database; pass a snapshot copy", file=sys.stderr)
        return 2
    recurrence = recurrence_before_after(args.db, args.boundary, window=args.window)
    prompt = prompt_size_within_budget(args.db)
    verdict = evaluate(recurrence, prompt)
    print(json.dumps(
        {"recurrence": recurrence, "prompt_size": prompt, "verdict": verdict},
        indent=2, sort_keys=True,
    ))
    return 0 if verdict.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
```

## Results log

One row per executed measurement. Empty until the first production run.

| Date (UTC) | After-window size | repeat_rate before | repeat_rate after | delta | M2 within budget | Verdict | Evidence |
| --- | ---: | ---: | ---: | ---: | :---: | --- | --- |
| — | — | — | — | — | — | not run yet | — |
