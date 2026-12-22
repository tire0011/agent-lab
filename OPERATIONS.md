# OPERATIONS.md

## Purpose

Operational runbook for running and maintaining `agent-lab` on local machine and Azure VM.

## Environments

### Local

- Used for fast iteration and baseline testing.

### Azure VM

- Host: `agent-lab-vm` (Ubuntu 22.04, `Standard_D2ds_v5`)
- Resource group: `agent-lab-rg`
- Region: `germanywestcentral`
- Public HTTPS host: `<vm-host>`
- Web stack: FastAPI + nginx + Let's Encrypt TLS

## Required environment variables

For `agent.py`:

- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_API_KEY`
- Optional: `AZURE_OPENAI_DEPLOYMENT` (default `gpt-4o`)
- Optional: `AGENT_FS_ROOT`
- Optional: `MCP_FILESYSTEM_SERVER_COMMAND`
- Optional: `MCP_FILESYSTEM_SERVER_ARGS`

For API auth in `api.py`:

- `AGENT_API_KEY`
- `AGENT_GITHUB_WEBHOOK_SECRET` (only required when using `POST /mailbox/webhook/github`)

For mailbox services:

- `AGENT_MAILBOX_REPO_PATH` is required and names the dedicated mailbox checkout.
  Its only supported layout is root-level `inbox/`, `outbox/`, and `archive/`;
  there is no fallback to `/agent/communication/`.

For the mandatory Nexus implementation lifecycle, `/etc/agent-lab/agent.env`
must also provide:

- `GITHUB_REPOSITORY=tire0011/agent-lab`
- `GITHUB_TOKEN=<fine-grained token>` with write access to Issues, Contents and
  Pull requests. The token value must never be logged.

For the GitHub MCP integration (#41, see `docs/github-mcp.md`), the
`github-mcp-server` binary must be on `PATH` (or `GITHUB_MCP_SERVER_COMMAND`
must name it), and `/etc/agent-lab/agent.env` must contain a token:
`GITHUB_PERSONAL_ACCESS_TOKEN`, falling back to `GITHUB_TOKEN`/`GH_TOKEN`.
Optional: `GITHUB_MCP_SERVER_ARGS` (default `stdio`), `GITHUB_MCP_TOOLSETS`
and `GITHUB_MCP_TIMEOUT_SECONDS` (default 60). Each call starts the server
itself, so no unit is needed and restarts need no extra step. Verify with
`python scripts/github_mcp_check.py [--write]`.

Optional, for controller work liveness (see ARCHITECTURE.md section 10):

- `NEXUS_HEARTBEAT_INTERVAL_SECONDS` (default 30) - how often a running
  controller turn reports itself alive.
- `NEXUS_STALE_HEARTBEAT_SECONDS` (default 900) - how long a claim may go
  without a heartbeat before it is marked abandoned. Clamped to a safe floor:
  zero, negative or unparsable values fall back to the default rather than
  reaping work that is still running.
- `NEXUS_STALE_SESSION_SECONDS` (default 6 h) - the older `updated_at`-based
  fallback, which now only applies to sessions that never reported a
  heartbeat at all.

Optional, for experiment worktree retention (issue #376). Every experiment
keeps its worktree under `~/agent-worktrees/<experiment-id>` after it ends; the
API at startup and every `nexus_tick` run remove those that are no longer needed.

- `NEXUS_EXPERIMENT_WORKTREE_RETENTION_HOURS` (default 168, i.e. 7 days) - how
  long after its `ended_at` a terminal experiment (`succeeded`, `failed`,
  `interrupted`, `timed_out`, `needs_review`, `cancelled`, `rejected`,
  `retired`) keeps its
  worktree. Only the directory is removed: the experiment row, its log and its
  branch are kept. Worktrees of non-terminal experiments, of experiments with
  an unfinished adoption, of experiments with no `ended_at`, and paths outside
  the worktrees root are never touched. `0` disables cleanup, and so does an
  unparsable or negative value. Each removal is recorded as a
  `worktree_removed` activity event, and each failure as
  `worktree_cleanup_failed`. A failure never blocks startup or a tick.

Optional, for the tick's parked-experiment retirement (issue #897). Every
`nexus_tick` run retires an experiment still in `needs_review` when every
GitHub issue linked to it (work-tracking link, progress link, `source_id`, or
a goal mention) is closed, or when it has no linked issue and is older than 14
days. Retirement sets the final `retired` status, removes the worktree
immediately, and records an `experiment_retired` activity event. Running
experiments are never touched, experiments with an unfinished adoption are
skipped, and an unreadable issue state retires nothing. An experiment whose
mailbox task is still open (`queued`, `submitted`, `running`,
`nexus_deciding`) is kept until the mailbox worker has ended the task; should
the tick still win that race, the mailbox worker treats `retired` like
`needs_review` and ends the task as `needs_review`. A retirement interrupted
after the status change (crash, failed removal) is finished by the next pass,
which removes the leftover worktree of an already-retired experiment; a path
outside the worktrees root is refused once and then left alone. Issue states cost one
`gh issue view` per issue per cache window:

- `NEXUS_ISSUE_STATE_CACHE_SECONDS` (default 21600, i.e. 6 h) - how long a
  cached issue state in `github_issue_state_cache` is reused before it is read
  again. `0` disables the cache (one read per issue per pass).

Optional, for per-experiment coding-agent token budgets (issues #532/#533):

- `NEXUS_EXPERIMENT_TOKEN_BUDGET` sets the total token limit across the
  experiment's implementation, fallback and repair runs. Claude usage is
  counted live: each stream-json `assistant` event's `message.usage` is the
  usage of that one API call, so the calls are summed and each `message.id`
  is counted once. Codex `exec --json` reports usage only in `turn.completed`
  (its `item.*` events carry none; see `_parse_jsonl` in
  `modules/codex_worker.py`), so a Codex run - like a local or unstreamed
  run - can only be checked when it ends.
- `NEXUS_EXPERIMENT_TOKEN_BUDGET_MODE=enforce`: when earlier runs plus the
  current count exceed the limit, a live Claude worker is stopped at once, a
  Codex run is judged at its end, and the experiment ends in `needs_review`
  with `experiment token budget exceeded: stop_reason=<live_count_worker_stopped|end_of_run_count>, budget=<N>, consumed=<M>`.
  No fallback, verification or repair run starts after that, and a
  cancellation or stall-sweep outcome is never overwritten. Any other value is
  shadow mode: usage and a single crossing warning are recorded, but
  execution continues.
- Live counting fails closed: if a live database write fails, the usage is
  kept and written with the next call or at the end of the run (logged as
  `token_budget_accounting_failed`), and enforce mode still stops the worker
  using the total from before the run plus every call seen. At the end of a
  live-counted run, usage the stream missed (final usage above the live
  count) is added once as `end_of_run_reconciled_tokens`, and enforce mode is
  checked again.

Optional, for the experiment stall sweep (issue #400). The API every 5 minutes,
and every `nexus_tick` run (at the start and every 5 minutes while it waits for
its experiment), fail active experiments (`queued`, `selecting`,
`implementing`, `verifying`) whose newest experiment log entry or activity
event is older than the phase's hard limit (the coding agent cap,
`NEXUS_AGENT_MAX_SECONDS`, default 3 h; for `verifying` the larger of that and
`NEXUS_TEST_SAFETY_CAP_SECONDS`) plus a grace. The worker's process group, if
still recorded and alive, is stopped; the experiment becomes `failed` with the
error `stalled: no progress for <N>s in phase <phase>` and its log gets a
`stalled_detected` entry naming the last event seen. A live coding agent logs
`coding_agent_progress` every 10 minutes, so a healthy run never reaches the
limit. A stalled experiment counts as a failed attempt for issue retries (#374).

- `NEXUS_EXPERIMENT_STALL_GRACE_SECONDS` (default 900, i.e. 15 minutes) - the
  grace on top of the phase limit. An unparsable or negative value falls back
  to the default.

Optional, for the local verification test watchdog (issue #209). Local
verification is bounded by *progress*, not by a fixed wall-clock timeout: the
run continues for as long as tests keep starting and finishing.

- `NEXUS_TEST_STALL_SECONDS` (default 900) - how long a run may go without a
  single test starting or finishing before it is aborted as stalled. Clamped
  to a 120 s floor, so a typo here cannot reintroduce a short fixed timeout.
- `NEXUS_TEST_WATCHDOG_INTERVAL_SECONDS` (default 60) - how often progress is
  checked, and therefore how often the test heartbeat reaches the experiment
  log.
- `NEXUS_TEST_SAFETY_CAP_SECONDS` (default 5400, i.e. 90 min) - the absolute
  ceiling on one local verification run. This is a final guard against a
  permanently orphaned process only; it must never be the mechanism that ends
  a healthy run, so it is clamped to at least 30 min and always kept above the
  stall timeout.
- `NEXUS_BASELINE_RECHECK_SECONDS` (default 120) - deadline for each failing
  or stalled test when it is re-run at the experiment's base commit (#386). The
  recheck runs only for local verification, and only if no failing test file
  is part of the change. If every failure also fails on base, the experiment
  ends `needs_review` with the classification in
  `baseline_test_classifications_json`; a test that passes on base, or whose
  base run shows nothing about it, is a `regression` and keeps the old outcome.
- `NEXUS_TARGETED_VERIFICATION` (default on; only `0` turns it off) - targeted
  local verification (#989). When the VM verifies locally (GitHub CI
  unavailable) or re-verifies a parked experiment, it runs only the
  `tests/test*.py` files selected by `modules.targeted_verification` from all
  paths changed since the experiment's base commit (committed and uncommitted):
  changed tests, tests importing a changed module, plus a smoke set. They run
  as explicit paths through the same unittest loader as `unittest discover -s
  tests -v`, so test IDs and the watchdog stream are unchanged; zero collected
  tests is exit 5. The full suite runs as before when the switch is `0`, a
  custom test command is configured, or the selection falls back
  (`shared_infrastructure`, `parse_error`, `unmapped_change`, `unsafe_tree`,
  `empty_selection`, `no_base_commit`, `diff_unavailable`). Each local run logs
  one `verification_subset` event (`subset_size`, `fallback_reason`,
  `runtime_seconds`, `verification_kind`, `selection_basis`). A
  re-verification (#1061) whose change is partly unmapped (docs, prompts,
  data files - also `tests/data.json` or `tests/README.md`) still runs a
  subset when it changed at least one test file: its own changed/added test
  files, importers of changed modules, likely fixture readers and the smoke set
  (`selection_basis=reverification_own_tests`). For changed data under
  `tests/`, a test counts as a likely reader if a string literal contains
  the filename as a path component. Duplicate filenames can add extra tests.
  Dynamic names, globs and indirect reads through helpers can escape detection.
  See [the #1064 measurement](docs/measurements/1064.md). It keeps the full suite for
  shared infrastructure (conftest, verification_env, run_store, ...), an
  executable Python helper inside `tests/`, or no changed test file
  (`unmapped_change`). A subset run never updates the remembered full-suite
  test total. The GitHub CI `unittest` check stays the merge gate.
- `NEXUS_TIMING_CHECK` (default on; only `0` turns it off, and then there is
  no second run) - slow-machine check (#681, #689). Once the normal tests are
  green (locally or on GitHub CI), `modules.timing_check.affected_tests` picks
  the test files the change adds or edits plus every test file that imports a
  changed module (changes since the experiment's base commit, uncommitted work
  included), and `run_timing_check` reruns them with pytest under
  `NEXUS_TEST_CLOCK_DRIFT_MS=50`: the `tests/conftest.py` fixture then moves
  every `time.time`/`monotonic`/`perf_counter` read forward by 50 ms per call.
  A test that by design measures real elapsed time against a fake sleeping in
  real time requests the `real_clock` fixture (unittest classes:
  `@pytest.mark.usefixtures("real_clock")`) and is exempt - currently the
  `StreamingClientTests` and one early-stop test in
  `tests/test_issue_667_llama_streaming.py`, which flagged green `main`
  commits. Tests flagged under drift run once more without drift
  (`control_check`), because the normal run may have been GitHub CI rather
  than this host. Outcomes:
  - `ok` (or no affected test) - verification continues to the quality gate.
  - a test fails only under drift - the experiment `failed` with
    `timing_sensitive: <test ids>; hint: inject the clock or compute the value
    from configured values, not from wall time`; the repair retry receives
    that error as feedback (event `timing_check_flagged`).
    Before that, the drift-only tests are rerun on the experiment's
    `base_commit_sha` in a temporary detached worktree under the identical
    drift environment (`timing_check.base_drift_check`, #725). A test that
    fails there too is `base_drift` (main already has the problem); a test
    that passes there, or does not exist there (new on the branch), is
    `regressed`. All `base_drift` - verdict `passed_with_known_drift` (event
    `timing_check_passed_with_known_drift`), verification continues. Any
    `regressed` - `failed` as above, listing only the regressed ids. Without
    a base commit or a base verdict the flag stays `failed` (fail closed).
    Base-drift tests are counted in the run_store table
    `known_drift_tests(test_id, first_seen_commit, last_seen_at, count, ...)`;
    the first sighting opens one issue per test, `Make <test> independent of
    wall-clock time` (small, local coding worker first, judged by the drift
    rerun; retried at the next sighting if opening failed). Read them with
    the operation / MCP tool `known_drift_tests_list`.
  - `error` (pytest missing, collection error, no test collected, a crash), an
    interruption, or flagged tests that fail on this host without drift too
    (e.g. `pytest-asyncio` missing on the VM, or `test_public_logs_api`
    reading the host journal) - `needs_review` with
    `timing check failed closed: ...` (event `timing_check_failed_closed`).
    The check fails closed: when it is on and gives no verdict, the change is
    never approved.
  Both events carry `tails: {node_id: text}` - at most 40 lines of each
  failing test's failure/error text, read from pytest's `--junitxml` report
  and matched by the exact node id, parameters included (`test_x[b]`, not
  `test_x`). `timing_check_flagged` has the drift run's text for the drift-only
  tests; `timing_check_failed_closed` has the control run's text for tests
  that fail without drift too, else the drift run's (#737).
- `NEXUS_TIMING_LOCAL_REPAIR` (default on; `0`/`false`/`off`/`no` turn it
  off) - local repair of drift-only timing failures (#711). When the check
  flags only drift-only regressions (no host failures, no known base drift),
  the local coding worker (no paid or free-tier model) gets the flagged ids,
  their failure tails, the drift value and the change's files, for at most 2
  rounds. A candidate passes when the flagged ids pass under the same drift
  environment and the affected test files pass without drift (tests that
  already failed on this host without drift may fail again). A passing
  repair is committed onto the experiment branch as `timing-check local
  repair` (only its delta; other uncommitted work stays uncommitted) and
  verification continues; otherwise the worktree is put back exactly and the
  old `failed` verdict stands. A candidate that touches the drift fixture or
  pytest's loading of it (any file containing `NEXUS_TEST_CLOCK_DRIFT_MS`,
  any `conftest.py`, or a root pytest or packaging config such as `pytest.ini`,
  `pyproject.toml`, `setup.cfg`, `setup.py`, or `tox.ini`) is rejected before
  it is judged, including when the patch creates a protected file; the check
  is by path name and does not depend on Git ignore rules or on the
  generated-file filter, and a rejected attempt restores those paths too, so
  an ignored `conftest.py` or root config cannot survive into the next
  retry. Patches that reference the drift marker are also rejected. The drift
  rerun is guarded by a canary: the injected clocks are checked before and
  after each flagged test's call and sampled while the call runs (a test may
  not temporarily put a real clock back), and every flagged node id must
  show a successful call with completed canary checks in the run's canary
  report - a run that exits 0 only because a flagged test was skipped gives
  no verdict. A patch that
  does not apply to the branch HEAD (it overlaps
  uncommitted work) is discarded, never committed file-whole. The commit is
  atomic: every fallible step runs before the branch ref moves, and a failure
  after `update-ref` rolls the ref back, so a crash or interruption can never
  leave HEAD on a repair commit whose worktree was restored. Events:
  `timing_check_local_repair_started`, `_passed`, `_failed` with `rounds`,
  `tokens`, `seconds`.
  The test suite itself runs with `NEXUS_TIMING_CHECK=0` and
  `NEXUS_TIMING_LOCAL_REPAIR=0` (set in
  `tests/conftest.py`); tests of the check opt in. To replay merged commits,
  run `python scripts/timing_check_replay.py <sha> ... | --last N [--ref main]`
  (`--drift-ms`, `--timeout` per commit, default 900 s; `--last` walks HEAD
  unless `--ref` is given, so use `--ref main` from an experiment branch). It
  prints one JSON line per commit whose `verdict` is what verification would
  conclude (`ok`, `failed` with `drift_only`, `needs_review` with
  `fails_without_drift`); `--out FILE` appends each line to FILE as soon as
  it is measured. A commit whose replay crashes (unknown sha, git failure)
  gets a `needs_review` record and the replay goes on. The last stderr line
  is `{"summary": ...}`: verdict counts and `false_positives` = `failed`
  verdicts among the commits given with `--green <sha> ...` (CI-green
  commits; put `--green` after the commits). Exit 0 = all ok, 1 = any other
  verdict, 130 = interrupted (Ctrl-C or SIGTERM; the temporary worktree is
  removed and the summary is still printed). Measured results of the #689
  replay: `docs/issue-689-timing-check-replay.md`. Commits older than the drift
  fixture get it appended to their conftest for the replay; they also predate
  today's `real_clock` exemptions. Expect ~40-150 s per commit on the VM.
- `NEXUS_TEST_LOG_DIR` (default `<AGENT_LOG_DIR>/test-runs`) - where the
  dedicated per-test logs and heartbeat files are written. They are kept out
  of the global Nexus feed deliberately: the feed would otherwise gain ~3800
  entries per verification run.

To see what a running verification is doing:

```bash
cat "${AGENT_LOG_DIR:-state/experiment-logs}/test-runs/test-<experiment-id>.heartbeat.json"
tail -f "${AGENT_LOG_DIR:-state/experiment-logs}/test-runs/test-<experiment-id>.jsonl"
```

Optional, for the coding agents that execute tasks and experiments (see
ARCHITECTURE.md section 13 and D-022):

- `AGENT_CODEX_BIN` (default `/home/agent/.local/bin/codex`) - path to the
  Codex CLI.
- `AGENT_CLAUDE_BIN` (default: `claude` as resolved on `PATH`) - path to the
  Claude Code CLI. Requires a CLI that understands `--permission-prompts` and
  `--tools` (Claude Code 2.x).
- `AGENT_CLAUDE_MODEL` - optional model override for the Claude worker; unset
  means the CLI's own configured model.
- `AGENT_CODING_PROVIDERS` (default `codex,claude`) - which agents may be
  drawn.
- `AGENT_CODING_PROVIDER` - pin every task to one agent. Use this to stand an
  agent down during an incident (quota exhausted, CLI broken); remove it to
  return to the random draw.

An agent whose CLI is not installed is never drawn, so adding the variables
before installing the CLI is harmless. To check what the VM would draw from:

```bash
cd /agent && .venv/bin/python -c \
  "from modules.coding_provider import available_providers; print(available_providers())"
```

A single task can be run against one agent by name, which is the quickest way
to verify a freshly installed CLI without touching the random path:

```bash
cd /agent && .venv/bin/python -m modules.claude_worker \
  --working-dir /agent "Summarize README.md. Do not change files."
cd /agent && .venv/bin/python -m modules.codex_task_service \
  --provider claude --working-dir /agent "Summarize README.md."
```

Which agent ran a given piece of work is recorded: `provider` on
`GET /codex/tasks/{id}` and `implementation_provider` on
`GET /experiments/{id}`.

Both `agent-api.service` and `nexus-mailbox.service` already load this shared
environment file. Missing configuration blocks only implementation/resume work;
the API and read-only operations remain available and log an actionable startup
error.

## Service behavior

- Public health endpoint: `GET /health`
- Protected endpoint example: `GET /secure-health` requires `x-api-key` header
- Mailbox task endpoints (read-only): `GET /mailbox/tasks`, `GET /mailbox/tasks/{id}` — require `x-api-key`
- GitHub mailbox webhook: `POST /mailbox/webhook/github` — authenticated via `X-Hub-Signature-256`
- `MailboxTaskWorker` daemon starts at API startup, polls every 10 s for queued tasks to hand to Nexus

### Parked branch re-verification

The initiative tick hands re-verification to the local API service as a
background job. One parked branch is checked at a time, once per experiment
and main commit, and the check uses no coding budget. Failed, stalled, and
timed-out attempts leave the experiment parked. After a confirmed closed issue
(`skipped:issue_closed`), the experiment is not picked again for 24 hours, even
on a new main commit (#807). Other verdicts apply only to their main commit.

- `NEXUS_REVERIFY_PARKED=0` disables the tick hand-off.
- `NEXUS_REVERIFY_URL` sets the hand-off endpoint. The default is
  `http://127.0.0.1:8000/internal/reverify-parked`. The tick waits at most
  2 seconds for the `202` response, so an API that does not respond cannot
  block the tick.
- `NEXUS_REVERIFY_TIMEOUT_SECONDS` sets the deadline for the whole branch
  attempt. The default is 2700 seconds (45 minutes). The worker kills the
  process group and records `reverify_timeout` at the deadline.
- `NEXUS_REVERIFY_STALL_SECONDS` sets the maximum time without a test start or
  completion. The default is 600 seconds (10 minutes). A stall stops the tests
  and records `hung_test` with the active test ID when available.
- `NEXUS_REVERIFY_MAX_ATTEMPTS_PER_RUN` sets how many real attempts one
  hand-off runs. The default is 1; invalid or non-positive values fall back
  to 1. `skipped:` verdicts do not count. Candidates are ordered by their
  last re-verification, oldest first, and never re-verified experiments come
  first, so a timed-out experiment goes to the back of the queue (#965).

The tick logs each start-to-start interval and the maximum interval ending in
the preceding 72 hours. Search the `nexus-tick.service` journal for
`initiative tick start gap`. A gap of 1200 seconds or more is logged as a warning.

The verification test environment (`build_verification_test_env`) also replaces
`AGENT_DB_PATH` with a temporary database when the parent sets it, so a suite run
inside the tick (`python -m unittest discover`, where `tests/conftest.py` does not
run) can never open or lock the production database. It also points
`LOCAL_MODEL_URL`, `LLAMA_CPP_BASE_URL` and `LLAMA_API_URL` at the unreachable
`http://127.0.0.1:9`, as `tests/conftest.py` does. This was the cause of the
2026-11-19 hang: under unittest discovery a mailbox test's background failure
analysis sent a real request to llama-server, and `LocalLlmJobService.close()`
waits for an in-flight job to finish. `MailboxTaskService.close()`
waits at most `NEXUS_FAILURE_ANALYSIS_CLOSE_GRACE_SECONDS` (default 5) for a running
failure analysis before abandoning it - a diagnosis stuck on the local LLM or a
locked database can never wedge the poll process again (#766).

## Operational checks

1. Verify API liveness via `/health`.
2. Verify protected endpoint rejects missing/invalid key.
3. Validate agent run writes new artifact in `state/runs/`.
4. Review run logs for token/runtime anomalies.
5. Check `GET /mailbox/tasks` for tasks in `needs_review`.
6. After deploying a change that touches the gate self-repair (#731/#882/#885/#887/#889):
   confirm in the agent-api journal that the `GateRepairReconciler` thread is
   ticking in the deployed API process every 60 s. It logs
   `GateRepairReconciler started (interval=60s)` once at startup and then a
   `GateRepairReconciler tick` heartbeat at the start of each tick (#887).
   Verify with:
   `journalctl -u agent-api --since "30 min ago" | grep -i "GateRepairReconciler tick"`.
   In a 30-minute window expect about 30 heartbeats, spaced ~60 s apart
   (check the timestamps). Count only heartbeat lines - not the
   `tick done (...)` / `tick failed` outcome lines - with a pattern that does
   not anchor at end of line, so trailing formatter fields after the message
   cannot zero the count (#889):
   `grep -cP "GateRepairReconciler tick(?! (?:done|failed)\b)"`.
   Or pipe the journal through the verification helper, which counts
   heartbeats regardless of trailing content and reports the cadence:
   `journalctl -u agent-api --since "30 min ago" | python scripts/verify_gate_repair_ticks.py`.
   Use a window of steady uptime.
   Successful calls log `GateRepairReconciler tick done (pending_record=...)`.
   An exception logs `GateRepairReconciler tick failed` with a traceback in
   the unfiltered journal. A tick still in progress or cut short by process
   shutdown can have only a heartbeat. Ticks can overlap, so outcome lines
   may appear out of order. Use heartbeat timestamps to verify cadence.

## Security operations

- Never commit secrets.
- Runtime secrets/config for `run-agent.sh` must be stored in `/etc/agent-lab/agent.env` (outside `/agent`).
- Set ownership/permissions so only `agent` and root can read it (owner `agent`, mode `600`).
- Keep `.env` local and excluded from VCS.
- Rotate keys immediately if accidental exposure is suspected.
- Apply least privilege for VM managed identity and Azure roles.

## Deployment/infra notes

- Git and GitHub CLI are configured on VM.
- Codex CLI is being installed/evaluated (not yet a required dependency).
- VM managed identity exists but currently has no broad Azure permissions.

## Refreshing the live checkout

`scripts/refresh.sh` -> `scripts/nexus-refresh.ps1` -> `scripts/nexus-pull.ps1`
updates `/agent` and restarts the services. The pull step runs
`python -m modules.nexus_refresh --repo-root /agent`, which treats `/agent` as
deployable state rather than a workspace and self-heals a dirty checkout before
updating it (issue #186):

1. Local **work** - tracked modifications, staged changes, and untracked files
   that are not recognizable runtime output - is committed onto a rescue branch
   `nexus/rescue/<timestamp>-<short-head>`. Nothing is reset or force-checked-out,
   so the work stays in the repository and is reachable by name.
2. **Runtime artifacts** - legacy `communication/outbox` and `communication/inbox`
   drops, `state/`, logs, caches, databases, temporary files - are *moved* out of
   the repository into `/var/lib/nexus/runtime-archive/<timestamp>/` instead of
   being committed. Set `NEXUS_RUNTIME_ARCHIVE_DIR` (or `--archive-root`) to
   archive elsewhere; add deployment-specific globs via
   `NEXUS_RUNTIME_ARTIFACT_PATTERNS` (comma-separated) or repeated
   `--artifact-pattern` arguments.
3. Unknown untracked files count as work, not as artifacts: an unrecognized file
   is preserved on the rescue branch and reported, never deleted.
4. Only then is `main` checked out, verified clean, fetched and fast-forwarded.
   If `main` carries local commits, they are first preserved on a rescue branch
   and the branch reference is moved forward - no `git reset --hard`, no force push.
5. Services are restarted only after the updated checkout is verified.

If preservation or archiving fails, the refresh aborts *before* `main` is touched
and the checkout is left exactly as it was - the archive step rolls back any file
it already moved. Re-running the refresh is safe: a clean checkout needs no rescue,
and an artifact whose content is already archived is deduplicated (via
`<archive-root>/archive-index.json`) instead of copied again.

Useful flags:

```bash
# Report only what the refresh would say, in machine-readable form.
python -m modules.nexus_refresh --repo-root /agent --json

# Restart units as part of the refresh itself.
python -m modules.nexus_refresh --repo-root /agent --restart-services agent-api
```

Recovering rescued work:

```bash
git -C /agent branch --list 'nexus/rescue/*'
git -C /agent show <rescue-branch>
ls -R /var/lib/nexus/runtime-archive/
```

Experiments should still run on their own branches; this is a safety net, not
the normal workflow.

## Experiment benchmark (#343)

`scripts/run_benchmark.py` runs the frozen task set through `ExperimentService`
and compares a run to a stored baseline; see `benchmarks/README.md`. A run makes
billed coding-agent calls. Results stay in `benchmark.db`, not in the production
database.

## Local shadow replay (#637)

`modules/local_shadow_replay.py` turns every merged experiment of a paid coder
(`implementation_provider` codex/claude, adoption status `adopted`) into a free
benchmark case for the local coding worker. After each initiative tick has
finished its own work, `nexus_tick.py` runs at most one replay, and only when
the local llama-server is reachable and idle: `GET /v1/models` answers, no
`local_llm_jobs` row is queued/running, no local experiment is
selecting/implementing/verifying, no other replay holds a live claim, and
`GET /slots` (when the server exposes it) shows no slot processing. Otherwise
it does nothing (fail closed).

One replay: a detached throwaway worktree at the experiment's
`base_commit_sha` (under `NEXUS_SHADOW_REPLAY_DIR`, default the system temp
dir), the rebuilt coder task (`_build_direct_implementation_prompt(goal)`),
`LocalCodingWorker` only (no paid fallback, free-tier planner disabled), then
the merged test paths under `tests/` are copied in from the merged commit
(`integrated_commit_sha` against its first parent; else the experiment commit
against its base). Deleted/renamed tests are removed at their old path; no
source file of the merged diff is ever copied. The test files among them
(`test_*.py`, `*_test.py`) run with pytest (JUnit counts; skipped tests are not
counted, a collection error counts as a failed test; `AGENT_DB_PATH` points at
a temporary database). The worktree is always removed; leftovers of a killed
process are removed before the next replay. Nothing is committed, fetched or
pushed.

One row per (experiment, variant) in `local_replays`: `experiment_id`,
`issue`, `model`, `prompt_variant`, `status` (`scored`, `no_tests` when the
merged diff changed no test file, `local_too_slow` when the worker refused
the call because the measured rates cannot afford a useful patch (#667),
`error` when the replay could not be set up), `patch_applied` (the local result changed the tree), `compiled` (it did
and every changed `.py` file compiles), `tests_total`, `tests_passed`,
`rounds` (local patch rounds), `tokens` (as reported by the server), `seconds`
(local worker wall time), `error`. A stored experiment/variant pair is never
replayed again; a claim of a killed process expires after its lease.

Configuration (environment of `nexus-tick.service`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `NEXUS_SHADOW_REPLAY_VARIANT` | `baseline` | label stored as `prompt_variant` |
| `NEXUS_SHADOW_REPLAY` | `1` | `0` disables the sweep |
| `NEXUS_SHADOW_REPLAY_TIMEOUT_SECONDS` | `1800` | timeout passed to the local worker |
| `NEXUS_SHADOW_REPLAY_TEST_TIMEOUT_SECONDS` | `600` | bound for the merged test run |
| `NEXUS_SHADOW_REPLAY_LEASE_SECONDS` | worker + test timeout + 900 | claim lifetime |
| `NEXUS_SHADOW_REPLAY_DIR` | system temp dir | parent of the throwaway worktrees |

The mailbox setting `shadow_replay_enabled` (1/0) and `paused` = 1 also stop it.
A replay runs inside the oneshot tick, so a tick that replays ends later (up to
the timeouts above).

Reading the numbers: `GET /local-replays?limit=` (authenticated) or the MCP
tool `local_replays_list`. `variants` gives per variant `tests_passed /
tests_total` (`test_pass_rate`) and `full_passes / scored`
(`full_pass_rate`: every merged test passed, the worker reported success, at
least one test); zero-test, `no_tests` and `error` rows are never full passes.
`common` repeats the numbers on only the experiments scored under every
variant.

Baseline and comparison: leave `NEXUS_SHADOW_REPLAY_VARIANT` unset for a week;
once `variants[baseline].replays` is at least 20, report `test_pass_rate` and
`full_pass_rate` as the baseline. To test a local-model change (prompt,
context, test-first #615, model swap, `LOCAL_TASK_SPLIT`), deploy it, set a new
variant label (for example `NEXUS_SHADOW_REPLAY_VARIANT=test-first-615`); the
sweep replays the same merged experiments again, oldest first, under that
label. Keep the change only if its numbers in `common` beat the baseline's on
the same experiments.

Hunk-level replay (#649): whole experiments are too large for the 7B model, so
`NEXUS_SHADOW_REPLAY_UNIT=hunk` (default `whole`) makes the sweep score one
merged *unit* per tick instead: the merge's non-test `.py` hunks grouped by
innermost function/class (qualified names, at most 5 per experiment). The
worker gets the merged tree with only that unit's hunks reverted and the
merged tests hidden, a small micro-task (issue title, commit summary + symbol)
and `split_tasks` off; `NEXUS_SHADOW_REPLAY_UNIT_TIMEOUT_SECONDS` (default
`900`) is its time limit. Scoring resets the worktree to the merged commit,
splices in only the local symbol (a local file that does not parse or lost the
symbol fails the unit), compiles, and runs the merged tests naming the module
(`pytest -k <module>`; only counted when they pass on the merged tree). Rows go
to `local_replay_units` (status `scored` / `timeout` / `error`, `running` while
in progress; an interrupted unit is retried once) and one row per experiment
to `local_replay_unit_runs` (`done`, `no_units`, `error`; never picked again).
`unit_variants` in `GET /local-replays` and `local_replays_list` give per
variant `completion_rate` (finished inside the limit), `unit_pass_rate`,
`average_overlap` (changed-line Jaccard with the merged hunk) and tokens. One
experiment by hand: `python3 -c "from modules import local_shadow_replay as l;
print(l.replay('<experiment id>', repo_root='.', unit='hunk'))"`.

Local model speed (#642): every local plan/patch call logs a `local_model_call`
event (`call_type`, `outcome` ok/timeout/error, `wall_seconds`, llama-server
`timings`, median `prompt_tokens_per_second` / `generation_tokens_per_second`).
The medians (last 21 successful calls, per model name) live in
`LOCAL_MODEL_RATES_PATH`, default `local-model-rates.json` next to
`AGENT_DB_PATH` (`/var/lib/nexus/`). With both rates measured, the prompt is fitted
so that prompt time + generation stays within 80 % of the client timeout:
generation gets at most half of that time (`max_tokens` is lowered to fit, never
below 256), the handover is cut first, then the files. The time budget is soft:
if even the minimal prompt is over it, that minimal prompt is still sent
(`time_budget_exceeded`) so a new rate is measured; only n_ctx refuses a call.
When the prompt is over the time budget, subtask planning is skipped. A
timed-out patch call is logged as `local_patch_round` outcome `model_timeout`
and ends the run. Deleting the file resets the measurements.

Automatic speed-admission probe (#1168): on a budget-exhausted or
providers-cooling-down tick where no free local draft (#815) started,
`modules/speed_probe_scheduler.py` runs `scripts/speed_admission_probe.py`
(#1160) in a daemon thread - at most once per 24 h and per change of the
downloaded model set (fingerprint: sorted name/size/mtime of every `*.gguf` in
`NEXUS_LLAMA_MODEL_DIR`, default `/opt/local-models`), and never while a local
draft or the hunk-replay lease holds the CPU/RAM (the probe holds the draft
lock for its whole run, so no draft starts mid-probe either). Each run stores
`{fingerprint, finished_at, rows}` - or an `error` when the probe raised - in
`service_settings` key `speed_probe_last`; `NEXUS_SPEED_PROBE_AUTO=0` disables
the scheduler. The probe's rows land in `local_model_bakeoffs` (`speed_only` /
`skipped_memory` / `error`, both admission verdicts in `details_json`) and are
visible via `local_model_bakeoffs_list`; the weekly review picks the fastest
admitted model from those numbers.

Streamed local calls (#667): `LOCAL_MODEL_STREAM` (default `1`; `0` = the old
single POST) reads `/v1/chat/completions` as SSE with llama-server's
`timings_per_token`. A call is cancelled early when no first token arrives
within `LOCAL_MODEL_TTFT_FRACTION` (default `0.6`) of the timeout
(`prompt_too_slow`), or when after `LOCAL_MODEL_STREAM_MIN_TOKENS` (default
`16`) tokens the projected finish (elapsed + remaining `max_tokens` at the live
rate) is beyond the timeout (`generation_too_slow`). The `local_model_call`
event then has `outcome` `early_stop`, `stop_reason`, `stop_rates` (TTFT,
tokens streamed, measured prompt/generation tok/s) and `busy_slots` from
`GET /slots` at the stop (it counts this call, so `>1` means a competing
request). Measured partial rates go into the rates file; a `prompt_too_slow`
stop stores prompt tokens / time waited (an upper bound). The guessed timeout
rates (`record_timeout`) are only the fallback when nothing was measured, and
they are kept under separate `estimated_*` keys: they size a prompt only for a
rate that was never measured. Admission: when the rates leave fewer than
`LOCAL_MIN_USEFUL_PATCH_TOKENS` (default `768`, capped at the worker's
`max_tokens`; `0` disables) output tokens, the model is not called and the run
ends `local_too_slow` with the numbers. The experiment hands over to the paid
coder as for `context_too_small`, and a shadow replay stores status
`local_too_slow`. Admission only applies to a measured generation rate (a guess
never locks the worker out). A refused call measures nothing, so before
refusing the worker may re-probe the rates (#772): one tiny llama-server call
(fixed ~150-token prompt, 48 output tokens, `cache_prompt` off, fixed seed)
whose timings replace the rate window. It runs when this would be the
`NEXUS_RATE_REPROBE_AFTER`-th refusal in a row (default `3`) or the newest
sample is older than `NEXUS_RATE_MAX_AGE_H` hours (default `12`), and not
within `NEXUS_RATE_REPROBE_COOLDOWN_MIN` minutes of the last probe (default
`60`); `0` disables a trigger. Each probe logs `rate_reprobe` (old/new medians,
admitted or not), and the refusal message ends with
`[rates: newest sample … h old; …]`. Samples carry UTC `sampled_at`
timestamps; the refusal counter and `last_probe_at` live in the same rates
file. Files without timestamps count as old. Deleting the rates file after
making the server faster still works. Rates files written before #667 may hold
guessed values among the measured ones; delete the file once after deploying
#667.

Best-of-N patch sampling (#639): `NEXUS_LOCAL_SAMPLES` (default `1`, at most
8) is the number of candidates the local worker asks for per patch round.
With `1` nothing changes (one greedy answer, checked in place). With N > 1 the
candidates are requested one after another (never in parallel): the first at
temperature 0.0, the rest at `NEXUS_LOCAL_SAMPLE_TEMPERATURES` (default
`0.4,0.7,1.0`, repeated when N is larger) with seeds 640, 641, ...
(llama-server honours `seed`; same seed, same answer). Each candidate is
applied, compiled and tested (the subtask's named tests) in its own detached
Git worktree under the system temp dir. The current tracked and untracked state
(including earlier subtasks) is overlaid, and `.venv`, `venv`, and
`node_modules` are linked when present, so tests retain Git metadata and local
dependencies. The worktree is deregistered and removed after every outcome.
The first candidate that passes everything wins and is then applied to the real
tree; sampling stops there, so extra samples cost time only when the greedy
answer fails. When none passes, the one that got furthest (compiled, then
fewest failing tests) feeds the next correction round.

Events: `local_patch_sample` per candidate (round, index, temperature, seed,
outcome, applied/compiled/passed, failing tests, wall and check seconds, tokens
in/out, tokens/s); `local_samples_result` per subtask or one-shot
(`samples_requested`, `samples_applied`, `samples_compiled`, `samples_passed`,
`winner_index`, `winner_temperature`, `winner_round`, `winner_reason`
tests/compile/apply, `local_tokens`, `local_seconds`); `local_run_metrics` per
run, N=1 included (wall time, per-sample wall times, llama-server CPU seconds
and average cores, mean 1-minute load, peak `VmRSS` seen during the run and
`VmHWM`, tokens in/out, tokens/s). llama-server is found by process name or
`NEXUS_LLAMA_SERVER_PID`; on another host those fields are empty.
`experiment_show` lists the last run's lines. Shadow replays store `samples`,
`samples_requested`, `samples_passed`, `cpu_seconds`, `load_average`,
`peak_rss_kb`, `tokens_per_second` and the full `metrics_json`;
`local_replays_list` shows them and the median seconds/CPU per variant.

To measure: set `NEXUS_LOCAL_SAMPLES=1` with
`NEXUS_SHADOW_REPLAY_VARIANT=samples1`, then `NEXUS_LOCAL_SAMPLES=4` with
`samples4`. Make N > 1 the default only if, on the `common` experiments,
`full_pass_rate` rises by at least 5 points and the median seconds per task stay
under 3x the `samples1` median.

### Slot persistence upgrade (#1172)

Existing VM installs need a maintenance window. Re-run
`sudo bash scripts/setup-llama-systemd.sh` from the worker checkout with the
original service and model settings. This refreshes the launcher, provisions
the private slot directory, sets `NEXUS_LLAMA_SLOT_DIR` in the unit and
restarts llama-server. Refresh the installed `nexus-llama-model` helper from
`scripts/nexus-llama-model.sh` as well for `switch SLOT_SAVE=0` and
`switch SLOT_SAVE=1`. Use the same absolute directory for server and worker.
Check the running arguments for `--slot-save-path` when enabled and inspect
the journal for permission warnings.

For post-merge measurement use an isolated instance of the VM build with a
private slot directory. Check `/props` for a nonempty `model_path`. Populate
a slot, save it and restore it after an isolated restart. Verify positive
`n_saved` and `n_restored`, byte counts `n_written` and `n_read` matching the
file size, and matching `filename` and `id_slot` when returned. Confirm the
worker reports a restore before comparing first-patch `ttft_s`. Keep split
mode consistent because planning can warm the prefix.

### Speculative decoding with a draft model (#669)

A small model with the same tokenizer as the 7B guesses tokens ahead, and the
7B checks those guesses. This should speed up output that mostly copies the
given file text, such as SEARCH blocks. The setting is off by default.

    bash scripts/fetch-draft-model.sh            # qwen2.5-coder-0.5b-instruct-q8_0.gguf, sha256-checked
    python scripts/bench_local_speed.py --url http://127.0.0.1:8080 > /tmp/no-draft.json
    sudo LLAMA_DRAFT_MODEL_FILE=qwen2.5-coder-0.5b-instruct-q8_0.gguf bash scripts/setup-llama-systemd.sh
    #   (or: nexus-llama-model switch DRAFT_MODEL=qwen2.5-coder-0.5b-instruct-q8_0.gguf DRAFT_MAX=16 DRAFT_MIN=4)
    python scripts/bench_local_speed.py --url http://127.0.0.1:8080 --baseline /tmp/no-draft.json

The setup writes `DRAFT_MODEL`/`DRAFT_MAX`/`DRAFT_MIN` to
`/etc/agent-lab/llama.env`. From those keys, `nexus-llama-start` adds
`--model-draft <file> --spec-draft-n-max 16 --spec-draft-n-min 4` (current
llama.cpp builds removed `--draft-max`/`--draft-min` in favour of the
`--spec-draft-n-*` names). If the draft file is
missing, `nexus-llama-start` starts without it and logs a warning. The
`fetch-draft-model.sh` script checks the download against `DRAFT_MODEL_SHA256`
if that is set. Otherwise it uses the sha256 that huggingface.co sends in
`X-Linked-Etag`, and it refuses the download if neither is available.

With a draft model, llama-server's `timings` contain `draft_n` and
`draft_n_accepted`. Each `local_model_call` event then logs them along with
`draft_acceptance_rate`. `local_run_metrics` adds the totals, and the rates file
keeps a rolling `draft_acceptance_rate`. The bench output includes
`speedup.edit`, the output tok/s ratio on the edit prompt. The draft is a
success at 1.4 or above and a negative result below 1.2. Compare
`memory.before`/`after` with `free -m`. After a switch, delete the rates file:
the old rates were measured without a draft.

### Draftless n-gram speculative decoding (#865)

llama-server can also speculate without a draft model: `--spec-type
ngram-simple` / `ngram-mod` guess tokens from n-gram matches in the recent
context, which is exactly the code-refactoring / SEARCH-REPLACE case. No extra
model and no extra RAM, which matters on the 2 vCPU / 8 GB VM. Off by default.
Set the keys in `/etc/agent-lab/llama.env` (or via
`nexus-llama-model switch SPEC_TYPE=ngram-simple`):

    SPEC_TYPE=ngram-simple          # empty/absent = off
    SPEC_DRAFT_N_MAX=16             # optional, default 16
    SPEC_DRAFT_N_MIN=4              # optional, default 4
    SPEC_NGRAM_MOD_N_MIN=           # optional; unset = llama-server default
    SPEC_NGRAM_MOD_N_MAX=
    SPEC_NGRAM_MOD_N_MATCH=
    SPEC_NGRAM_SIMPLE_SIZE_N=
    SPEC_NGRAM_SIMPLE_SIZE_M=
    SPEC_NGRAM_SIMPLE_MIN_HITS=

`nexus-llama-start` passes a non-empty `SPEC_TYPE` through as
`--spec-type <value> --spec-draft-n-max 16 --spec-draft-n-min 4` plus every
set `SPEC_NGRAM_*` key (`--spec-ngram-mod-n-min` etc.); unset n-gram keys keep
llama-server's own defaults. Flag names are build-specific — check
`llama-server --help` first; current builds removed `--draft-max`/`--draft-min`
and `--spec-ngram-size-*`. When `SPEC_TYPE` is set it wins over `DRAFT_MODEL`.
Measure with `scripts/bench_local_speed.py`:

    python scripts/bench_local_speed.py --url http://127.0.0.1:8080 > /tmp/no-spec.json
    sudo nexus-llama-model switch SPEC_TYPE=ngram-simple
    python scripts/bench_local_speed.py --url http://127.0.0.1:8080 --baseline /tmp/no-spec.json --label ngram-simple
    sudo nexus-llama-model switch SPEC_TYPE=ngram-mod
    python scripts/bench_local_speed.py --url http://127.0.0.1:8080 --baseline /tmp/no-spec.json --label ngram-mod
    sudo nexus-llama-model switch SPEC_TYPE=        # back off

Success is `speedup.edit >= 1.4`, a negative result below 1.2; also compare
`draft_acceptance_rate` (llama-server reports `draft_n`/`draft_n_accepted` for
n-gram speculation too) and `memory.before`/`after`.

### Measuring the NICE knob under load (#976 knob, #986 measurement, #699)

`nexus-llama-model tune NICE=-5..0` writes the systemd drop-in
`/etc/systemd/system/llama-server.service.d/20-nice.conf` and restarts
llama-server with the same snapshot/rollback as the MLOCK knob. Whether the
knob is worth keeping is decided by measurement on the VM (#986, the deferred
follow-up of #984): `scripts/measure_nice_knob.py` applies each NICE value,
runs `scripts/bench_local_speed.py` three times per value with a pytest file
running concurrently (the VM's 2 vCPUs are shared with the test run), applies
the 10 % rule from #699 and leaves the winning value applied:

    sudo python3 scripts/measure_nice_knob.py \
        --url http://127.0.0.1:8080 --out /var/tmp/nice-bench-$(date +%s)

Run it while Nexus is otherwise idle (every tune restarts llama-server).
Output per run is `<out>/nice-<value>-run-<i>.json`, plus `<out>/summary.json`
and `<out>/report.md` — the Markdown table to post on #699. The 10 % rule
(modules/nice_knob_bench.py): keep NICE=-5 only if the mean generation tok/s
improves by more than 10 % against NICE=0 and nothing else gets worse (prompt
tok/s, failed prompts, minimum MemAvailable after, maximum llama-server RSS);
otherwise the script tunes back to NICE=0. Command templates, run count,
NICE values, the concurrent pytest file and the health check are overridable
via CLI flags (`--tune-cmd`, `--bench-cmd`, `--load-cmd`, `--check-cmd`,
`--runs`, `--nice-values`, `--pytest-file`, `--load-cwd`, `--load-timeout`).

#999 (review follow-up for #997): NICE is only ever switched through Nexus'
own tune operation (`sudo nexus-llama-model tune NICE=...`, #987), and after
EVERY switch, including rollback, the harness runs
`--check-cmd` (default: `systemctl is-active llama-server` must report
`active` and `{url}/health` must answer) before any bench runs. A failed
check aborts the measurement like any other post-tune failure and rolls back
to `NICE=0`.

Failure handling: the concurrent pytest runs in its own process group and is
terminated and reaped after every bench, also when the bench crashes, times
out, prints no/invalid JSON, the load wait times out, or the script gets
Ctrl-C/SIGTERM. The pytest file must exist before anything is tuned, and a
nonzero pytest exit aborts the measurement (such a run never counts). Any
failure after the first tune - including a failed run/report/summary write
and a failed final winner tune - rolls back to `NICE=0`. Exit codes: `0`
completed, `1` failed (rolled back to `NICE=0`, or nothing tuned yet), `2`
the rollback or its health check failed (check `systemctl status llama-server` and
`/etc/systemd/system/llama-server.service.d/20-nice.conf` by hand), `130`
interrupted. `--out` must be absent or empty, so a rerun after a crash needs
a fresh directory; `summary.json` is written last and marks a completed run.

## Known limitations

- External ChatGPT direct access to project HTTP endpoint was not reliable; do not depend on this path yet.
- Persistent structured DB logging is not yet implemented (JSON logs are current source).

## Mailbox systemd service

The mailbox processor runs as a systemd oneshot service on a 1-minute timer.
Runtime state now defaults outside the Git worktree:

- SQLite DB: `/var/lib/nexus/agent.db`
- Mailbox lock: `/var/lib/nexus/mailbox.lock`

### Lock contention and inbox drain

Only one processor works the mailbox at a time. A timer invocation that finds
the lock already held logs

```
Mailbox poll skipped: another processor is already running
```

and **exits 0**, so normal contention never shows up as
`Failed to start Nexus mailbox processor`.

Nothing is lost by that early exit: the processor holding the lock re-scans the
inbox after each batch and keeps processing whatever arrived while it was busy,
until the inbox has no new messages. The inbox itself is the queue — there is no
separate pending-work flag.

The drain loop is bounded so continuous traffic cannot pin one worker forever.
Both bounds are checked *between* passes, so a batch in flight always finishes;
whatever is left stays in the inbox for the next timer run.

| Variable | Default | Meaning |
| --- | --- | --- |
| `AGENT_MAILBOX_DRAIN_MAX_PASSES` | `5` | Processing passes per invocation, including the first |
| `AGENT_MAILBOX_DRAIN_MAX_SECONDS` | `60` | How long a worker may keep starting new passes |

Reaching either bound is logged (`Mailbox drain stopped ... reason=max_passes`
or `reason=max_seconds`) and still exits 0. Defaults are defined in
`modules/mailbox/config.py` (`MailboxDrainLimits`).

A failed resync is different: it ends the drain, keeps and reports the work
already committed, and the run exits **non-zero** with status `sync_failed`.
Unlike a held lock, that means the checkout is out of step with its remote and
messages are not being delivered — check the mailbox repo and network before
assuming the next timer run will recover.

### Service unit (`deploy/nexus-mailbox.service`)

```
[Unit]
Description=Nexus mailbox processor
After=network.target

[Service]
Type=oneshot
User=agent
WorkingDirectory=/agent
StateDirectory=nexus
EnvironmentFile=/etc/agent-lab/agent.env
Environment=AGENT_DB_PATH=/var/lib/nexus/agent.db
Environment=AGENT_MAILBOX_LOCK_PATH=/var/lib/nexus/mailbox.lock
ExecStart=/agent/.venv/bin/python /agent/mailbox_processor.py
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

### Timer unit (`deploy/nexus-mailbox.timer`)

```
[Unit]
Description=Run Nexus mailbox processor every minute

[Timer]
OnBootSec=30s
OnUnitActiveSec=1min
Unit=nexus-mailbox.service

[Install]
WantedBy=timers.target
```

### Installation

```bash
sudo cp deploy/nexus-mailbox.service /etc/systemd/system/
sudo cp deploy/nexus-mailbox.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable nexus-mailbox.timer
sudo systemctl start nexus-mailbox.timer
# Let the service user schedule the transient agent-api restart after a finalized task
# (nexus-refresh.ps1 also runs this on every refresh).
sudo bash scripts/setup-nexus-permissions.sh
# Verify
systemctl status nexus-mailbox.timer
```

### Database migration (`/agent/state/agent.db` -> `/var/lib/nexus/agent.db`)

Do this once on the VM before/with service rollout.

```bash
sudo systemctl stop nexus-mailbox.timer nexus-mailbox.service
sudo install -d -o agent -g agent -m 770 /var/lib/nexus
sudo -u agent /agent/.venv/bin/python /agent/mailbox_processor.py --dry-run
```

The first DB open on the new path auto-migrates data from `/agent/state/agent.db`
when `/var/lib/nexus/agent.db` does not yet exist. After that:

```bash
sudo ls -l /var/lib/nexus/agent.db
sudo -u agent /agent/.venv/bin/python - <<'PY'
import sqlite3
conn = sqlite3.connect("/var/lib/nexus/agent.db")
print(conn.execute("SELECT COUNT(*) FROM mailbox_messages").fetchone()[0])
conn.close()
PY
```

Then remove the temporary index workaround and restart:

```bash
cd /agent
git update-index --no-skip-worktree state/agent.db || true
sudo systemctl daemon-reload
sudo systemctl start nexus-mailbox.timer
```

Keep `/agent/state/agent.db` as backup until validation is complete.

### Rollback

If needed, point services back to the in-repo DB temporarily by overriding env vars:

```bash
sudo systemctl stop nexus-mailbox.timer nexus-mailbox.service
echo 'AGENT_DB_PATH=/agent/state/agent.db' | sudo tee -a /etc/agent-lab/agent.env
echo 'AGENT_MAILBOX_LOCK_PATH=/agent/state/mailbox.lock' | sudo tee -a /etc/agent-lab/agent.env
sudo systemctl daemon-reload
sudo systemctl start nexus-mailbox.timer
```

For a clean rollback, remove duplicate keys from `/etc/agent-lab/agent.env` and
keep only the intended values.

## Automatic reboot check (#332)

`deploy/nexus-reboot-check.timer` runs `deploy/nexus-reboot-check.service`
every 2 hours. The service runs `nexus_reboot_check.py`: when
`/var/run/reboot-required` exists, it calls the `machine_reboot` operation
(`MACHINE_REBOOT_COMMAND` in `modules/operations_registry.py`, reboot in 60
seconds). That operation refuses while an experiment is `selecting`,
`implementing` or `verifying`; the check then does nothing and tries again on
the next run. No controller and no model call is involved. Every attempt is
written to `operations_audit`.

`scripts/nexus-refresh.ps1` installs and enables the timer on every refresh
via `scripts/setup-reboot-check.sh`. To check it manually:

```bash
systemctl list-timers nexus-reboot-check.timer --no-pager
journalctl -u nexus-reboot-check.service -n 20 --no-pager
```

To disable it: `sudo systemctl disable --now nexus-reboot-check.timer`.

## Incident triage (minimal)

If agent/API behavior regresses:

1. Capture failing request/task and timestamp.
2. Correlate with latest `state/runs/*.json` entries.
3. Confirm env var presence and endpoint credentials.
4. Re-run minimal known-good task.
5. For a controller session that looks stuck, ask
   `GET /diagnostics/nexus/liveness` (needs `x-api-key`): it names the owning
   worker, when it last reported itself alive, and whether that claim is
   already stale. A live heartbeat means slow, not dead; a stale one is reaped
   at the next API start or `nexus_tick`, with `terminal_reason` recorded on
   the session.
6. Log findings in `IDEAS.md`/`DECISIONS.md` before broad changes.

Steps 1-2 above are the manual version of the diagnostic commands below; reach
for those first.

## Nexus diagnostic commands (#188)

Diagnosing a Nexus failure should never require composing shell commands,
knowing log file paths, or guessing systemd unit names. These endpoints answer
the usual questions directly. All of them are **read-only**: the backend opens the
state database in SQLite's `mode=ro` and pins it with `PRAGMA query_only`, so
a write is refused by the connection itself rather than merely absent from the
code. Nothing here creates the database, applies a migration, reaps or
retries. All require `x-api-key`.

| Question | Command |
| --- | --- |
| Where is this piece of work now? | `GET /diagnostics/status/<reference>` |
| ...and what do its logs say? | `GET /diagnostics/logs/<reference>?lines=50` |
| What has this service been doing? | `GET /diagnostics/logs/service/<service>?lines=100&since_minutes=60` |
| What broke or stalled most recently? | `GET /diagnostics/logs/last-failure` |

### References

`<reference>` is whatever you have to hand. All of these resolve:

- a mailbox task id, an experiment id or a controller session id;
- a unique **prefix** of any of those (`nexus status 3ef5b93`);
- an **issue or PR number**: `188`, `%23188` (`#188` URL-encoded), `PR%20%23195`;
- an **inbox message filename**: `2026-09-15-implement-188.md`.

`<service>` accepts friendly names - `api`, `mailbox`, `llm` - as well as unit
names. An unrecognized name is validated as a unit name before it is used, so
nothing shell-shaped reaches `journalctl`.

### What comes back

One JSON envelope, the same for every route: `lifecycle` (the state), plus
`log_entries`, `log_sources`, `truncated` and `notes`. The lifecycle object is
flat and stably named, joined across the mailbox, experiment, adoption, GitHub
link and controller-session tables:

```
lifecycle         queued | running | waiting | needs_review | succeeded
                  | failed | rejected | merged | abandoned | cancelled
status            the owning subsystem's own status value
branch, commit, issue_number, pr_number
worker_id, service
last_error
correlation_ids   mailbox_task_id / experiment_id / session_id
progress          running | interrupted | completed | not_started | unknown
outcome           running | waiting | succeeded | failed | cancelled
                  | needs_review | stale | interrupted | unknown
```

`progress` is the part worth reading twice. A worker that died mid-run never
wrote a `failed` status - its log simply stops, which looks exactly like work
still in flight. So liveness is derived from the newest **progress signal**: a
controller heartbeat (#162) when one exists, otherwise the newest log entry,
otherwise the row's `updated_at`. `progress.source` says which of the three
answered, and `progress.reason` is a one-line explanation you can quote. The
staleness threshold is the clamped one from `NEXUS_STALE_HEARTBEAT_SECONDS`;
no query can lower it far enough to call live work dead.

`last-failure` counts a stalled subject as a failure for the same reason.

`outcome` (#163) answers the sharper question *what happened*, from the
durable terminal record and the heartbeat - `updated_at` alone is never
treated as proof of life:

| `outcome.outcome` | Meaning |
| --- | --- |
| `running` | working, heartbeat (or, inconclusively, a log entry) within the stale timeout |
| `waiting` | resting by design, or queued and not yet picked up |
| `succeeded` | reached a successful terminal state |
| `failed` | explicit failure; `probable_cause` quotes the recorded error |
| `cancelled` | stopped on purpose (cancelled, rejected, `turn_cancelled`) |
| `needs_review` | handed to a human |
| `stale` | the worker stopped heartbeating without recording an outcome |
| `interrupted` | a service restart is on record as having ended it |
| `unknown` | evidence missing or contradictory - never read this as success |

Alongside it: `conclusive` (false when the verdict rests on weaker evidence
than it needs), `evidence_gaps`, `last_healthy_heartbeat_at` (preserved from
the `heartbeat_timeout` event once a stale claim was reconciled),
`last_event` (newest meaningful step; liveness ticks are skipped) and a
`retry` hint (`not_needed`, `possible`, `not_recommended`,
`insufficient_evidence`). A restart is only reported when one was recorded;
silence alone is `stale`, because a crash leaves the same silence.

A task or experiment normally has no claim of its own, so while it is still
working the controller session driving it speaks for it - linked by the
session's source, the task's experiment, or `waiting_experiment_id`. A session
reconciled with `heartbeat_timeout` makes the work conclusively `stale`, and
`progress` then reads `interrupted`, whatever `updated_at` says; a session
abandoned by the older inactivity sweep gives an inconclusive `stale`. If the
work kept logging after that session stopped, the two records disagree and the
outcome is `unknown`. A subject that already reached a terminal state keeps its
own outcome: a session ending later says nothing about finished work.

Output is bounded by default (50 log entries; `lines=` up to 500).

### Worked example: a branch appeared but nothing followed

This is the #186/#187 shape - Nexus created the branch, then produced no
implementation commit and no PR:

```bash
curl -sH "x-api-key: $AGENT_API_KEY" \
  "https://<host>/diagnostics/logs/%23186" \
  | jq '{lifecycle: .lifecycle.lifecycle,
         progress: .lifecycle.progress.state,
         branch: .lifecycle.branch,
         pr: .lifecycle.pr_number,
         worker: .lifecycle.worker_id,
         last_event: .log_entries[-1].event}'
```

```json
{
  "lifecycle": "running",            // the row still claims to be working
  "progress": "interrupted",         // ...but nothing has reported progress since
  "branch": "nexus/issue-186",       // the branch exists
  "pr": null,                        // and nothing came after it
  "worker": "vm:1234:ab12",          // who owned it when it went quiet
  "last_event": "branch_created"     // where execution stopped
}
```

`lifecycle.progress.reason` spells the verdict out in one line, and
`notes` repeats it at the top level when the subject is interrupted.

### From the mailbox or chat

The same backend is in the operations catalog, so ChatGPT and the chat
interface reach it without HTTP:

- `nexus_status` - `reference`
- `nexus_logs` - `reference`, `limit`
- `nexus_last_failure` - `limit`
- `service_logs` - `service`, `limit`, `since_minutes`
- `nexus_llm_job` - `job_id`, `view` (#259)

All five are catalogued `mutates_state=False`, which is what makes them
available to the read-only diagnostic role. A reference that resolves to
nothing - or a database that cannot be read - comes back as an unsuccessful
result with a reason, not as an operation fault. The failure-analysis routine reads
the same backend, so a diagnosis and an operator looking at the same task see
the same facts.

### Local LLM call timeout (#236)

`NEXUS_LOCAL_LLM_JOB_WATCHDOG_SECONDS` limits one local model call, for every
role. Default 900 (15 minutes), clamped to 60-7200; an invalid value logs a
warning and uses the default. VM jobs up to 2026-10-31: controller p50 ~2 min,
p95 ~9 min, p99 ~15 min, so about 1% of controller calls exceed the default.

A controller call that reaches it logs `controller_local_inference_failed` with
`error_kind=timeout`, and the job row keeps that `error_kind`. The turn then goes
to the external-provider fallback. Time queued behind another job is not part
of the limit: each job in the queue has its own.

### Inspecting one local LLM job (#259)

`nexus debug llm-job <job-id> [--result|--prompt]` reads one `local_llm_jobs`
row by its exact id, read-only (same `mode=ro` connection as above). On the VM:

```bash
./scripts/nexus.ps1 debug llm-job <job-id>            # summary
./scripts/nexus.ps1 debug llm-job <job-id> --result   # full result
./scripts/nexus.ps1 debug llm-job <job-id> --prompt   # system prompt + prompt
```

`nexus.ps1 debug` runs `python -m modules.nexus_diagnostics debug ...` from the
repository venv against `AGENT_DB_PATH` (default `/var/lib/nexus/agent.db`;
override with `--db`). An unknown id prints `error: no local LLM job ...` and
exits 1. The same answer is available without a shell:

| CLI | HTTP `GET /diagnostics/llm-jobs/<id>` (`x-api-key`) | Operation `nexus_llm_job` |
| --- | --- | --- |
| *(default)* | `?view=summary` | `{"job_id": "<id>"}` |
| `--result` | `?view=result` | `{"job_id": "<id>", "view": "result"}` |
| `--prompt` | `?view=prompt` | `{"job_id": "<id>", "view": "prompt"}` |

The default view shows role, session, status, timestamps, duration,
prompt/result size, error and a result preview; `result` prints the full
result, `prompt` the system prompt and prompt. Credential values are masked
(configured secrets, `sk-`/`ghp_` keys, `Bearer` tokens, passwords in URLs,
and values assigned to `password`/`api_key`/`token`/`secret`/... keys), but
paths and URLs are shown unchanged, so the text stays analysable. The model
name is not stored per job, so only `provider: local` is shown.

## Maintenance API (temporary remote-maintenance bridge)

The maintenance API provides a fixed set of named operations for remote VM
maintenance without keeping SSH open.  **It is disabled by default** and must
be explicitly enabled for each maintenance window.

### Enabling the maintenance window

Add to `/etc/agent-lab/agent.env` (or export before starting the API):

```bash
MAINTENANCE_ENABLED=true
MAINTENANCE_TOKEN=<random-long-token>           # second auth factor
MAINTENANCE_EXPIRY=2026-08-20T22:00:00Z        # auto-disable after this UTC time
```

Reload the service:
```bash
sudo systemctl daemon-reload && sudo systemctl restart agent-api
```

### Disabling after use

Remove or unset `MAINTENANCE_ENABLED` and `MAINTENANCE_TOKEN`, then reload:
```bash
sudo systemctl daemon-reload && sudo systemctl restart agent-api
```

### Authentication

All `/maintenance/*` endpoints require **both**:
- `X-Api-Key: <AGENT_API_KEY>` (normal API key)
- `X-Maintenance-Token: <MAINTENANCE_TOKEN>` (second factor, only for `/maintenance/execute`)

`/maintenance/status` and `/maintenance/audit` need only `X-Api-Key`.

### Available operations

| Operation           | Required args              | Description                                      |
|---------------------|---------------------------|--------------------------------------------------|
| git_pull            | —                         | `git pull` in the repo root                      |
| git_status          | —                         | `git status --short`                             |
| git_log             | `lines` (1–50, default 10)| Recent one-line git log                          |
| run_router_test     | `prompt` (required)       | Start `agent.py --use-router <prompt>` in bg     |
| router_task_status  | `task_id`                 | Status of a background router test task          |
| router_task_result  | `task_id`                 | Output of a completed router test task           |
| run_tests           | —                         | Run the repo test suite in background            |
| test_task_status    | `task_id`                 | Status of a background test run                  |
| test_task_result    | `task_id`                 | Output of a completed test run                   |
| local_model_status  | —                         | `GET /v1/models` against local llama-server      |
| local_model_test    | `prompt` (optional)       | Short chat completion against local llama-server |
| service_status      | `service`                 | `systemctl is-active` for allowed service        |
| service_restart     | `service`                 | `sudo systemctl restart` for allowed service     |
| service_logs        | `service`, `lines`        | `journalctl` tail for allowed service            |
| process_status      | —                         | Filtered `ps aux` for known Nexus processes      |

Service names are not restricted to an allowlist — Nexus must be able to
operate its own units (`nexus-tick`, `nexus-mailbox`, …) as they are added.
Any non-empty unit name is accepted; only an absent name is refused.

### Example: run the test suite remotely

```bash
# Launch test run
curl -s -X POST https://<vm-host>/maintenance/execute \
  -H "X-Api-Key: $AGENT_API_KEY" \
  -H "X-Maintenance-Token: $MAINTENANCE_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"operation": "run_tests"}' | jq .

# Poll result (use task_id from above)
curl -s -X POST .../maintenance/execute \
  -H "X-Api-Key: $AGENT_API_KEY" \
  -H "X-Maintenance-Token: $MAINTENANCE_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"operation": "test_task_result", "args": {"task_id": "<id>"}}' | jq .
```

### Security properties

- Disabled by default; no operations execute unless `MAINTENANCE_ENABLED=true`.
- Requires two independent auth factors (`X-Api-Key` + `X-Maintenance-Token`).
- `MAINTENANCE_EXPIRY` auto-disables the window at a specified UTC time.
- No arbitrary command strings; only the named operations above are accepted.
- Any non-empty systemd unit name is accepted; `service_restart` runs
  `sudo systemctl restart` on it. The gate is the maintenance window itself
  (disabled by default, two tokens, optional expiry), not a name list.
- All output is truncated and redacted (API keys, tokens, secrets).
- Every operation call is written to an in-memory audit log (`GET /maintenance/audit`).

---

## Tool-router MCP stdio server

`python -m modules.tool_router_mcp` runs from the repository root and exposes
only `find_tool` and `call_tool`, read-only, for one client per process. It is
not a service: the MCP client starts it. Setup and Copilot CLI registration are
in `docs/issue-118-tool-router-mcp.md`.

---

## MCP write tools (`MCP_WRITE_ENABLED`)

The MCP server exposes write-capable tools (shell, git_pull, service_restart, …)
when `MCP_WRITE_ENABLED=true` is set.  These are disabled by default.

### Shell tool cgroup setup on the VM

The `shell` tool wraps every command in a transient systemd scope
(`systemd-run --scope`) to guarantee all spawned processes (including those
that call `setsid()`) are killed when the scope ends.  The tool refuses to
execute without a working scope.

Two modes are probed at startup:

1. **User scope** (`--user`): requires the service user to have an active user
   manager.  Enable this with:
   ```bash
   # Run once as root on the VM:
   loginctl enable-linger <service-user>   # e.g. loginctl enable-linger agent
   ```
   Then add `XDG_RUNTIME_DIR=/run/user/<uid>` to the service env file
   (`/etc/agent-api.env`) and restart `agent-api`.  User scope is the
   preferred mode.

2. **System scope** (no `--user` flag): used when the process has sufficient
   privileges (running as root or with `CAP_SYS_ADMIN`).  Applicable when
   `agent-api` runs as root or is granted the capability explicitly.

If neither probe succeeds the shell tool returns `success=False` with a
descriptive error message.  No unsafe pgid-only fallback is used.

Enable write tools at runtime:
```bash
# Add to /etc/agent-api.env, then restart:
MCP_WRITE_ENABLED=true
XDG_RUNTIME_DIR=/run/user/1001    # replace 1001 with the service user's UID
```
