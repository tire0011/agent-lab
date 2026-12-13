# Issue #1049 decision record: MLOCK stays 0 (probe only — no model call, no restart)

Part 1 of #975. This is a read-only decision record: the PR #980 numbers are
posted on #699 and the live VM state is confirmed to run `MLOCK=0`. No
`nexus-llama-model tune MLOCK=1` was run — the deployed llama-server rejects
`--mlock`, and the last such attempt left it refusing connections. Nothing
under `scripts/` or `deploy/` changed.

## Six-run table from PR #980 (2026-12-08, VM)

| MLOCK | Run | Prompt tok/s | Generation tok/s | VmSwap | VmRSS | Major faults Δ | MemFree | MemAvailable | OOM journal matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 7.500 | 2.787 | 43,560 → 30,564 | 6,438,368 → 5,944,092 | +5,947 | 238,276 → 782,700 | 3,117,072 → 2,596,860 | 0 |
| 0 | 2 | 7.467 | 2.799 | 30,564 → 30,524 | 5,944,092 → 5,944,200 | +7 | 782,468 → 779,488 | 2,596,628 → 2,600,808 | 0 |
| 0 | 3 | 7.468 | 2.792 | 30,524 → 30,488 | 5,944,200 → 5,971,320 | +3 | 779,236 → 721,780 | 2,600,560 → 2,559,332 | 0 |
| 1 | 1 | 6.192 | 2.340 | 1,026,044 → 1,509,552 | 7,574,552 → 7,653,908 | +920,670 | 166,692 → 165,512 | 86,636 → 73,544 | 0 |
| 1 | 2 | 6.231 | 2.404 | 1,509,552 → 1,509,608 | 7,653,872 → 7,654,308 | +932,644 | 160,728 → 144,264 | 71,068 → 63,324 | 0 |
| 1 | 3 | 6.347 | 2.302 | 1,509,628 → 1,536,676 | 7,654,288 → 7,653,440 | +1,025,190 | 145,544 → 142,152 | 66,164 → 50,436 | 0 |

Memory values are in KiB and show before → after samples. Major faults are the
per-run change in the process counter. Benchmark: five fixed prompts, seed 42,
256-token limit (`scripts/bench_local_speed.py`).

- **MLOCK=0 average: 2.793 tok/s** (2.787 / 2.799 / 2.792)
- **MLOCK=1 average: 2.349 tok/s** (2.340 / 2.404 / 2.302)
- Delta: **-15.9 %** versus the repeated MLOCK=0 baseline (and -20.4 % versus
  the historical 2.95 tok/s baseline of 2026-12-05).

The MLOCK=1 arm is a **shim run**: the deployed llama-server binary
(0.5.0-dev, build 1, commit dd26678) has no `--mlock` flag and rejects it
(`error: invalid argument: --mlock`), so the three locked runs used a temporary
shim that translated the flag to `--load-mode mmap+mlock`. A later direct
retry with `--mlock` returned connection refusals for all 15 locked prompts.

## Owner rule (2026-11-26, #699)

Keep `MLOCK=1` only if generation tok/s improves by **at least +10 %** against
the baseline, with **no OOM** events, and a **test slowdown of at most 20 %**
(all 14 tests in `tests/test_home_gpu_jobs_api.py` passed in both settings:
2.99 s unlocked, 2.95 s locked).

## Verdict

**MLOCK=0.** The locked runs measured -15.9 % (2.793 → 2.349 tok/s), far
below the required +10 %, while VmSwap grew 1.0 GiB → 1.6 GiB and major
faults totaled +2,878,504 over the three locked runs. The owner rule is not
met, so MLOCK=1 does not qualify and the kept configuration is MLOCK=0.

## Live state observed (read-only, 2026-12-13)

No tune, switch, or restart was issued. Observed only:

- `scripts/nexus-llama-model.sh tune show` is unsupported: refused with
  `unknown tune argument 'show' (only MLOCK=0|1, NICE=-5..0 or restore)`,
  exit 2 — so the tune state was read from the configuration files instead.
- `/etc/agent-lab/llama.env` line 7: `MLOCK=0`.
- Systemd drop-in `/etc/systemd/system/llama-server.service.d/10-mlock.conf`
  present with only `LimitMEMLOCK=infinity` (no MLOCK override).
- `systemctl is-active llama-server` → `active`.
- `GET http://127.0.0.1:8080/health` → `{"status":"ok"}`.
- `llama-server --help` exposes no `--mlock` flag (0 matches), consistent with
  the shim note above.

Re-checked read-only at 2026-12-13 00:43 UTC (second attempt): `llama.env`
line 7 still `MLOCK=0`, drop-in `10-mlock.conf` still only
`[Service] LimitMEMLOCK=infinity`, `systemctl is-active llama-server` →
`active`, `GET /health` → `{"status":"ok"}`. `tune show` was not invoked
again: any `nexus-llama-model` invocation takes the tune lock and may recover
a killed tune, which is a write, so the state was read from the files only.

## Posted on #699

The same six-run table, both averages, the owner rule, the verdict MLOCK=0
and the live state are posted as one comment on #699:

- Comment: https://github.com/tire0011/agent-lab/issues/699#issuecomment-7662649970
- Comment ID: `7662649970`, created 2026-12-13T00:15:35Z, heading
  "MLOCK decision record (#1049, part 1 of #975)"

Idempotency: the comment was posted once by the first attempt (experiment
43732c6e). The second attempt fetched the #699 comments, found exactly one
comment containing `#1049`, checked that its table rows match this file, and
did **not** post a duplicate. A rerun should do the same: look for an existing
`#1049` comment on #699 before posting, and only post if none exists.
