# OS tuning part 2 — MLOCK probe (#975)

The six completed VM runs on 2026-12-08 averaged **2.793 tok/s with MLOCK=0** and **2.349 tok/s with MLOCK=1**. Locking reduced generation speed by **15.9% versus the repeated baseline** and **20.4% versus the historical 2.95 tok/s**. The owner required at least a 10% gain, zero OOM events, and at most 20% test slowdown. **Decision: restore MLOCK=0.**

| MLOCK | Run | Prompt tok/s | Generation tok/s | VmSwap | VmRSS | Major faults Δ | MemFree | MemAvailable | OOM journal matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 7.500 | 2.787 | 43,560 → 30,564 | 6,438,368 → 5,944,092 | +5,947 | 238,276 → 782,700 | 3,117,072 → 2,596,860 | 0 |
| 0 | 2 | 7.467 | 2.799 | 30,564 → 30,524 | 5,944,092 → 5,944,200 | +7 | 782,468 → 779,488 | 2,596,628 → 2,600,808 | 0 |
| 0 | 3 | 7.468 | 2.792 | 30,524 → 30,488 | 5,944,200 → 5,971,320 | +3 | 779,236 → 721,780 | 2,600,560 → 2,559,332 | 0 |
| 1 | 1 | 6.192 | 2.340 | 1,026,044 → 1,509,552 | 7,574,552 → 7,653,908 | +920,670 | 166,692 → 165,512 | 86,636 → 73,544 | 0 |
| 1 | 2 | 6.231 | 2.404 | 1,509,552 → 1,509,608 | 7,653,872 → 7,654,308 | +932,644 | 160,728 → 144,264 | 71,068 → 63,324 | 0 |
| 1 | 3 | 6.347 | 2.302 | 1,509,628 → 1,536,676 | 7,654,288 → 7,653,440 | +1,025,190 | 145,544 → 142,152 | 66,164 → 50,436 | 0 |

Memory values are in KiB and show before → after samples. Major faults are the per-run change in the process counter. The VM artifacts recorded zero OOM journal matches. All 14 tests in `tests/test_home_gpu_jobs_api.py` passed in both settings (2.99 s unlocked, 2.95 s locked).

The benchmark used five fixed prompts, seed 42, and a 256-token limit. The deployed binary rejects `--mlock`. The completed locked runs used a temporary shim that translated the flag to `--load-mode mmap+mlock`. A later direct retry returned connection refusals for all 15 locked prompts. The table uses the six successful benchmark JSON files and their matching snapshots in the VM handover artifacts.

The original #699 comment reports that `tune restore` succeeded after the completed probe. After the later retry, a read-only check found `MLOCK=1`, the local health endpoint refused connections, and the latest service journal showed `invalid argument: --mlock`. Restoring this later state remains pending. The installed restore command defaults to a snapshot in the off-limits deployed checkout, and this worktree task permits no deployment edits.

[Original #699 result](https://github.com/tire0011/agent-lab/issues/699#issuecomment-7512468609) · [Per-run measurements and correction](https://github.com/tire0011/agent-lab/issues/699#issuecomment-7513598615)
