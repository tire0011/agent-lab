# Home GPU: running Nexus batch jobs on the owner's PC (#743, #859)

Nexus can hand small batch jobs to a GPU on the owner's PC instead of paying
for Azure OpenAI or the VM's local model. The lane is:

- **Submit** (#759): `modules/home_gpu/jobs.py` writes a `batch_job` file into
  the shared mailbox inbox, addressed `to: home-gpu`. Nexus' own mailbox
  processor leaves those files alone (`modules/mailbox/routing.py`).
- **Answer** (#813): the PC's worker replies in the mailbox outbox;
  `modules/home_gpu/collect.py` collects the replies into the run database.
- **Fall back** (#761): when the PC counts as off, jobs divert to the VM local
  path or are dropped - the paid path never waits on the PC. The savings number
  shows up under `GET /status`.
- **Read** (#814): `GET /home-gpu/jobs` and the MCP tool `home_gpu_jobs_list`
  list the job rows.

Everything is behind `NEXUS_HOME_GPU=1` and **off by default**.

## 1. Owner steps on the PC

1. **Pull the mailbox repo on the PC.** Clone the same mailbox repository the
   VM polls and keep it current (a `git pull` loop or timer). The PC only ever
   makes *outbound* connections to GitHub; nothing on the VM connects to the PC.
2. **Add the `batch_job` handler to `mailbox_client`** - in the *mailbox repo*,
   not in this repo. The handler picks up `inbox/<job_id>.md` files with
   `type: batch_job` / `to: home-gpu`, runs the job on the local GPU and writes
   the reply into `outbox/` using the reply contract in section 2. Worker
   handler note (#1018): when the job payload carries an optional `grammar`
   field, the handler passes it unchanged as the `grammar` argument of
   llama-server's `/completion` call.
3. **Start llama-server** with the Q4_K_M quant of
   `ornith-ai/Ornith-1.5-9B-GGUF`, a 24576-token context, bound to loopback
   only (no inbound connections from anywhere else):

   ```bash
   llama-server -m /path/to/Ornith-1.5-9B-Q4_K_M.gguf -c 24576 \
     --host 127.0.0.1 --port 8080
   ```

4. **Set `NEXUS_HOME_GPU=1` in the VM service environment.** Add the line to
   `/etc/agent-lab/agent.env`, which both `agent-api.service` and
   `nexus-mailbox.service` load via `EnvironmentFile=` (see OPERATIONS.md),
   then `sudo systemctl restart agent-api`. The mailbox processor runs from
   `nexus-mailbox.timer` every minute and re-reads the same env file on each
   start, so reply collection and deadline expiry pick the flag up on the next
   poll (`modules/mailbox/poll_runner.py` only calls them when
   `NEXUS_HOME_GPU=1`).
5. **Check that a job was answered** with the read-only MCP tool
   `home_gpu_jobs_list` (listed in `READ_ONLY_TOOLS` in
   `modules/nexus_mcp_tools.py`) or directly against the API:

   ```bash
   curl -H "x-api-key: $AGENT_API_KEY" "https://<vm-host>/home-gpu/jobs?limit=20"
   ```

   `GET /home-gpu/jobs` (`api_routers/home_gpu.py`, #814) returns the
   `home_gpu_jobs` rows newest first, `limit` clamped to 1-200 (default 20).
   A row with `status: "answered"` plus `answer_sha256` / `answer_path` means
   the PC answered. Only row metadata is exposed - the answer text stays in
   its file (`<state_dir>/home_gpu/<job_id>.txt` on the VM) and never leaves
   the database via this route.

## 2. The `batch_job` reply contract

Taken from `modules/home_gpu/jobs.py` (submit side) and
`modules/home_gpu/collect.py` (collect side). The contract has four fields:
**`reply_to`**, **`kind`**, the **answer body** and the **size cap**.

**Job file** - Nexus writes `<mailbox>/inbox/<job_id>.md`:

```yaml
---
type: batch_job
to: home-gpu
created_by: nexus
job_id: <job_id>
kind: <kind>
deadline: <ISO UTC>
input_sha256: <sha256 of the body>
---
<payload as deterministic JSON>
```

- **`kind`** is a required front-matter field of the job the reply answers.
  Its accepted values are exactly `ALLOWED_KINDS` in `modules/home_gpu/jobs.py`:
  `chat_completion`, `hunk_replay`, `bakeoff_prompt`, `review_draft`,
  `code_draft`. The kind names the job: it is stored in the `kind` column of
  the `home_gpu_jobs` row that the reply answers (and is returned by
  `GET /home-gpu/jobs`), and the PC's `batch_job` handler dispatches on it.
  Rejection behavior: any other value raises `HomeGpuJobError` in `submit_job`
  *before anything is written* - no row, no mailbox file.
- The payload body is deterministic JSON (sorted keys, 2-space indent) and is
  capped at `MAX_PAYLOAD_BYTES` = 64 KiB. `check_payload` only lets public,
  repo-relative data through: no absolute path, no `..` path segment, no URL
  except `https://github.com/tire0011/agent-lab`, and nothing the mailbox
  secret scanner flags. Violations raise `PayloadRejected` and nothing is
  written.
- `deadline` is ISO UTC, `DEFAULT_DEADLINE_S` = 6 h after submission.

**Reply file** - the PC's `mailbox_client` handler writes
`<mailbox>/outbox/<reply>.md` in the `mailbox_client` reply format:

```yaml
---
reply_to: <job_id>
status: done
model: <model>
prompt_tokens: <int>
completion_tokens: <int>
seconds: <float>
---
<answer text>
```

- **`reply_to`** carries the job id of the job being answered - the job whose
  front matter carried the `kind` above; `in_reply_to` is **not** used, a
  reply without `reply_to` is not a home-GPU reply and is skipped.
- **Answer body** - everything after the reply's front matter. **Size cap**:
  the answer is capped at `MAX_ANSWER_BYTES` = 256 KiB UTF-8
  (`modules/home_gpu/collect.py`); larger answers are ignored.
- `status`, `model`, `prompt_tokens`, `completion_tokens` and `seconds` are
  required and must be present and numeric (non-negative tokens, finite
  non-negative seconds), otherwise the reply is ignored as malformed.
- The reply does not repeat `kind`: matching is by `reply_to` alone, and any
  extra front-matter key in a reply (a `kind` echo included) is ignored by
  the collector.

**`hunk_replay` jobs (#858)** - `scripts/hunk_replay.py --via home-gpu <experiment
id>...` sends one `hunk_replay` job per hunk case (the merged diff's non-test
Python hunks grouped by innermost symbol, at most 5 per experiment). The
payload is the micro-task prompt plus the base commit id **only** - no file
content or other repo data leaves the VM; the PC works from its own clone at
that base commit (with `--arm on`, #1018, the payload additionally carries the
GBNF `grammar` field for the unit's file when the SR grammar is enabled; with
`--arm off` it is absent). The answer body is the edit as SEARCH/REPLACE blocks
(`modules/local_edit_format.py`). `scripts/hunk_replay.py --collect` applies
each answered edit in a temporary worktree at the base commit, runs the case's
merged tests and writes the normal `local_replay_units` row with
`host='home-gpu'` (unanswered jobs write no row; a malformed reply writes a
format-failure row). The `unit_variants` summary of `GET /local-replays` and
`local_replays_list` groups by `host`, so `vm` and `home-gpu` rows of the same
unit sit side by side.

**`bakeoff_prompt` jobs (#762)** - `scripts/local_model_bakeoff.py --via home-gpu`
sends one `bakeoff_prompt` job per bake-off fixture case (the fixed
`benchmarks/bakeoff_hunks.json` experiment ids; per experiment the first merged
hunk unit that has no `host='home-gpu'` row yet, mirroring the VM path's
`max_units=1`) through `submit_job` and returns at once, writing **no** rows.
The payload is the same micro-task prompt plus the base commit id only - the PC
works from its own clone at that base commit. `scripts/local_model_bakeoff.py
--collect` applies each answered edit with the same SR applier and test checker
as the VM path in a temporary worktree at the base commit (the tests stay the
judge; the PC never decides anything) and writes the normal
`local_replay_units` row with `host='home-gpu'`, so VM and PC numbers never
mix. Unanswered jobs stay `queued` and are not scored as failures; a later
`--collect` picks them up once answered.

**Collection** - `collect_replies` runs in the mailbox poll when
`NEXUS_HOME_GPU=1`. It matches each outbox reply's `reply_to` to a `queued`
`home_gpu_jobs` row and, in one transaction, claims the row (`answered` with
the answer hash, the reply's numbers and the *absolute* answer path), writes
the answer atomically (temp file plus rename) to
`<state_dir>/home_gpu/<job_id>.txt` and marks the reply seen. The claiming
UPDATE runs before the file write, so an answer file is only ever published
while its connection holds the database write lock.

**Interrupted, crashed, half-done or repeated runs** - a failure after the file
write removes the file again *before* the rollback (still under the lock), and
the reply is not marked seen, so the next tick retries it from scratch; if the
commit itself failed and SQLite already ended the transaction, the file is kept
for the sweep to decide. A repeated reply for an already answered row never
overwrites the winner, and running collection twice over the same outbox is
idempotent. Every collection first runs `sweep_orphan_answers`, which removes
`<state_dir>/home_gpu/*.txt` files (and `*.txt.tmp-*` leftovers of an
interrupted write) that no committed answer references - a hard-crash orphan
whose job never gets another reply, or a file left behind when a caller rolled
back a transaction that contained the collection. The sweep holds the write
lock (`BEGIN IMMEDIATE`) across its reference read and its unlinks, so it never
deletes an answer another connection is about to commit; it is deferred (and
retried by a later collection) while another connection holds the lock or
while the caller's own connection has a transaction open. A file is referenced
by the canonical `<job_id>.txt` name of its answered row, so a legacy relative
`answer_path` is never resolved against the current working directory.

**Collection failures in the tick** - a failed collection or expiry is logged
as a warning with the exception type and a redacted, single-line message
bounded to 300 characters (paths and credentials masked); the tick goes on and
the next poll retries.

**Rejection behavior** - ignored (each file logged once, then kept in the
seen set under the `service_settings` key `home_gpu.collect.seen_reply_files`,
bounded at 4096 names, so a repeated copy is skipped silently):

- unknown job ids and replies with a malformed `reply_to`;
- malformed replies (missing `status`/`model` or non-numeric metrics);
- answers over the 256 KiB UTF-8 cap;
- repeated replies for an already answered row;
- replies for jobs whose deadline has passed (the row becomes `expired`, the
  reply is never claimed).

## 3. Hard limits, fallback behavior and the savings number

**Hard limits:**

- **No inbound connections.** The PC never accepts inbound connections:
  llama-server binds to `127.0.0.1` only, and the only channel between the PC
  and the VM is the mailbox git repository over outbound HTTPS to GitHub.
- **No company data.** Only public, repo-relative payloads leave the VM: the
  64 KiB cap, no absolute paths, no `..` segments, no URLs except this repo on
  GitHub, and the mailbox secret scanner all run in `check_payload`
  (`modules/home_gpu/jobs.py`) before a job file is written.
- **The PC may be off.** Nothing on the VM ever blocks on the PC.
  `pc_is_off` (`modules/home_gpu/fallback.py`) counts the PC as off when no
  job has been `answered` in the last 24 h while there is older submitted work
  as evidence; a fresh queue with in-flight jobs is not "off".

**Fallback behavior** - the canonical entry point is
`modules/home_gpu.fallback.submit_job`. When the PC counts as off it returns
`"fallback"` at once and writes nothing of the caller's job to the mailbox:

- batch kinds (`hunk_replay`, `bakeoff_prompt` - `BATCH_KINDS`) are enqueued on
  the VM local path (`local_llm_jobs` with role `home_gpu`) and run only inside
  the night window `NEXUS_HOME_GPU_VM_HOURS` (default `"0-6"` UTC, start
  inclusive / end exclusive) while the VM is idle; the row is recorded as
  `fallback`;
- interactive kinds (`chat_completion`, `code_draft`, `review_draft`) are
  recorded as `home_gpu_expired` and dropped;
- while the PC counts as off, one tiny liveness probe (kind `chat_completion`,
  payload `{"kind": "pc_probe", "text": "ping"}`) is still sent to the PC at
  most once per `NEXUS_HOME_GPU_PC_PROBE_HOURS` (default 6 h); once it is
  answered, `pc_is_off` flips back to false and ordinary submissions go to the
  GPU again;
- `queued` rows whose deadline passes become `expired` (`expire_jobs` runs on
  every mailbox poll), so a final queued job cannot stay queued indefinitely.

**Where the savings number appears** - `GET /status` includes a `home_gpu`
block (`chat.py` `build_status()` -> `home_gpu_status()` in
`modules/home_gpu/fallback.py`): `enabled`, `available`, `pc_off`,
`vm_window` and `savings`. The savings number is
`home_gpu.savings.vm_seconds_saved` in the `/status` response: the completion
tokens of jobs `answered` on the PC within the last 7 days divided by the
measured VM generation rate (the latest `LocalModelRates` generation figure,
default ~2.6 tok/s), i.e. the VM seconds those tokens would have taken. The
block also reports `answered_jobs`, `completion_tokens`, `pc_seconds`,
`total_jobs`, `expired_or_fallback_jobs` and `expired_or_fallback_share`.

## 4. Local batch-queue client (#1070)

`modules/home_gpu_batch_lane.py` is the local client side of the lane for
pending draft-generation (`code_draft`) and review (`review_draft`) prompts.
`run_prompt` serializes the prompt into the same `batch_job` message addressed
`to: home-gpu` (via `modules.home_gpu.jobs.submit_job`), polls the mailbox
`outbox/` for the reply (`reply_to` match, same reply contract as section 2)
for up to `NEXUS_HOME_GPU_LANE_WAIT_S` (default 300 s, poll interval
`NEXUS_HOME_GPU_LANE_POLL_S`, default 5 s), and falls back to the VM local
model (`LlamaCppClient`, timeout `NEXUS_HOME_GPU_LANE_LOCAL_TIMEOUT_S`,
default 600 s) whenever home-gpu is off - flag unset, mailbox missing, the PC
counting as off, or the wait timing out. The result records the host
(`home-gpu` or `vm`) and whether it timed out.

- **Async entry point** - `async_run_prompt` is the review runner for async
  callers: it polls with `asyncio.sleep`, does file and Git work in threads and
  awaits the VM fallback, so it never blocks the event loop. `run_prompt` is
  its sync wrapper; called inside a running event loop it raises `LaneError`.
- **Usable replies only** - a reply counts only with `status: done`, a model,
  valid metrics and a non-blank body; a failed or partially written reply is
  ignored and the VM fallback runs.
- **Failures** - operational errors (PC-off check, write, commit/push, outbox
  scan) fall back to the VM; argument and payload errors (`LaneError`,
  `PayloadRejected`) raise and run nothing. A failing VM model raises
  `LocalFallbackError`.
- **Retries** - pass a stable `job_id` to resume after a crash, timeout or
  cancellation: an existing inbox file is reused byte-identically (its original
  deadline kept), a missing commit or push is completed, a conflicting prompt
  under the same id is rejected, and a late answer in `outbox/` is returned.
  A damaged inbox file under that id is never overwritten (VM fallback).

## Environment variables read by `modules/home_gpu`

| Variable | Default | Meaning |
| --- | --- | --- |
| `NEXUS_HOME_GPU` | off | Master switch; only `1` enables the lane (`jobs.home_gpu_enabled`) |
| `NEXUS_HOME_GPU_VM_HOURS` | `0-6` | Night window ("start-end" UTC hours) for VM-run fallback jobs |
| `NEXUS_HOME_GPU_PC_PROBE_HOURS` | `6` | Hours between liveness probes while the PC counts as off |

`tests/test_home_gpu_doc.py` keeps this document in step with the code: every
job kind in `ALLOWED_KINDS` and every environment variable read by
`modules/home_gpu` must be named here.
