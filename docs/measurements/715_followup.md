# Issue #848 measurement of #715

## Metric definitions

- M1 counts repeated failure signatures on the same source per block of 20
  experiments. It uses the same event extraction and signature matching as
  `failure_recurrence_stats`. Compare each post-deployment block to the same
  baseline. The report includes event and repeat counts, rates, and the change
  in rate. It compares exact fractions before rounding displayed rates.
- M2 checks every initial, repair, local fallback, provider retry, local timing
  repair, and local review fix dispatch
  started at or after the verified production boundary by default. Each must have a
  lesson section of at most `LESSONS_SECTION_MAX_CHARS` (1,600 characters,
  including its heading) and observed input tokens within the approved
  whole-dispatch budget for its worker and exact model. A zero-character
  section is a valid observation.

## Data sources

Read only the SQLite backup supplied via `NEXUS_PROD_DB_SNAPSHOT`. M1 reads
`experiments`, `verification_runs`, and `experiment_adoptions`. M2 reads
`implementation_dispatches`. Before complete instrumentation, `runs` gives
a lower bound on known attempts and shows how many recorded nonzero usage.
An audit row linked to its dispatch counts once. An unmatched eligible audit
row remains an uncovered attempt, including after the declared telemetry start.
Historical audits omit some worker paths, and injection rows are deduplicated
per lesson and experiment. Neither source can establish per-dispatch section
length or full dispatch coverage.

## Data collection workflow

1. Obtain the timestamp and reference of the production restart or rollout
   record that establishes when all executing Nexus processes switched to a
   revision containing #715. Use the actual activation time in UTC, with an
   offset. PR #847's merge time only dates the code change. The earliest
   recorded injection confirms #715 was active by that time. If the rollout
   overlapped across processes, use separate verified last-old and first-new
   evidence to investigate the gap before running a single-boundary comparison.
2. Run the verifier from the repository root. Keep the same deployment
   evidence reference and ledger path on subsequent runs.

   ```bash
   python -m scripts.verify_715_followup \
     --db "$NEXUS_PROD_DB_SNAPSHOT" \
     --boundary "$VERIFIED_715_DEPLOYED_UTC" \
     --deployment-evidence "$VERIFIED_715_ROLLOUT_RECORD" \
     --ledger "$ISSUE_848_LEDGER" \
     --telemetry-since "$VERIFIED_DISPATCH_TELEMETRY_UTC" \
     --limits "$ISSUE_848_LIMITS_JSON"
   ```

   Omit `--telemetry-since` and `--limits` when their evidence is
   unavailable. Omit the boundary and ledger to inspect the snapshot and
   find the first recorded injection without issuing either acceptance verdict.
   For a prospective live M2 check, explicitly add `--prompt-since` with the
   observation start at or after verified telemetry activation. The JSON
   records that start and the result applies only to dispatches from that
   date. The default retrospective interval retains the historical gap.
3. The baseline is the latest 20 settled pre-deployment experiments, ordered
   by UTC creation timestamp and experiment ID. Both the experiment and
   associated verification and adoption outcomes must end before the boundary.
   Experiments created before the boundary whose outcome crosses it or is
   still open are excluded. Post-deployment experiments form consecutive
   blocks of 20 in creation order. Wait for all 20 to settle before recording
   the block or proceeding to the next. A successful experiment waits for its
   adoption outcome. A queued or in-progress adoption also blocks its cohort.
   A dispatch from a straddling experiment counts for M2 if the dispatch
   started after activation.

## Required telemetry fields

The dispatch entry point commits the experiment ID, dispatch timestamp, stage,
worker, and rendered section length before invoking the worker. A worker crash
leaves the attempt visible with unknown usage. The completion update stores
the exact billing model, provider-reported input usage, and whether a successful
completion reported it. Vibe and direct Mistral are separate workers for budget
lookup. Claude usage includes its separately reported cache-read and
cache-creation input counters. Codex, Vibe, and direct Mistral use their
`WorkerResult.usage.input_tokens` total. Mixed-model aggregate usage, unknown
model, missing usage, and local worker results without usage remain uncovered.

This measure uses an input-token ceiling for the entire worker dispatch,
including any provider-added context and subsequent requests charged to that
dispatch. The total is a stricter size measure than the tokens in the initial
handover alone. A context window or the repository's experiment-wide
input-plus-output spending cap does not define this dispatch budget.

The limits file is a JSON array with one entry per worker and exact billing
model. Each entry supplies `worker`, `model`, a positive integer
`max_input_tokens`, and a `source` reference to the approved operating
budget applicable to the measured runs. For example, the following is a
synthetic entry suitable for a test fixture.

```json
[
  {
    "worker": "codex",
    "model": "fixture-model",
    "max_input_tokens": 40000,
    "source": "synthetic fixture only"
  }
]
```

Supply historical limits from the applicable operating records. If limits
changed during the measured interval, resolve the historical budget evidence
before issuing a verdict. The verifier applies one limit per worker/model pair.

## Data quality checks

The verifier opens the encoded snapshot URI in read-only mode. It rejects the
default and configured live database and file aliases, runs SQLite
`quick_check`, checks required columns, and validates timestamps before
issuing a verdict. Legacy timezone-naive row timestamps are interpreted as UTC.
Deployment and telemetry timestamps require offsets. Exit codes are 0 for both
criteria met, 1 for an unmet criterion or insufficient evidence, and 2 for
unusable input.

M2 reports fully covered dispatches, instrumented dispatches, and known
historical audit attempts. The full population is unknown before verified
complete telemetry. Missing input usage, limits, or section telemetry leave a
dispatch uncovered. A known violation is reported even when other evidence
is incomplete. AC2 is evaluated independently of M1's cohort count.

## Data retention and scheduling

Keep the ledger and the rollout and limit references with the measurement
results before the supplied snapshot expires. The ledger records the member
IDs, stable cohort ID, and original counts for each complete block. It
rejects snapshots that cannot reproduce saved membership. One SQLite
transaction records the baseline and all newly eligible blocks together.
A crash before commit can be retried. A crash after commit can be rerun to
recover the same records. Reuse the ledger on each periodic run. Catch-up
processes every complete block in order, and reruns do not append duplicates.
Save any published JSON with its cohort IDs so publication can also deduplicate.

## Acceptance criteria

- AC1 is true when at least one complete block is available and every recorded
  block beat the baseline. A block with a tie or increase fails. A block or
  baseline without failure events yields insufficient evidence for its comparison.
- AC2 is true when verified instrumentation covers the full interval and every
  eligible dispatch in the reported observation interval has evidence that both
  limits were met. An empty population
  or any coverage gap yields insufficient evidence unless a violation is known.

## Owners

Nexus maintains the ledger and measurement records. The production operator
provides the rollout record and approved worker/model limits.

## Results log

The supplied snapshot contained 407 experiments. The first recorded #715
lesson injection was `2026-11-28T00:13:11.417372+00:00`. There were 38 known
implementation or repair audit attempts at or after that injection and zero
instrumented dispatches. The injection establishes that #715 was active by
that timestamp. The snapshot did not establish the production activation
timestamp or provide the evidence needed to issue either acceptance verdict.
