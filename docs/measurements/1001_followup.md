# Issue #1001 follow-up: cross-boot visibility and boot-change awareness for llama health verification

Review follow-up for #994 (found by the claude review of PR #1000, deferred so
the change could merge). Two changes, both covered by
`tests/test_issue_1001_boot_visibility_followup.py`:

1. `scripts/verify_issue_994_followup.py` `latest_llama_restart()` previously
   queried `journalctl --boot` (current boot only). After a reboot with no
   restarts since, the journal section stayed `incomplete` until a new
   llama-server restart happened. It now searches **all system boots within
   `LLAMA_RESTART_WINDOW`** (`--since=@<now - 20 min> --until=@<now>`, no
   `--boot`), i.e. exactly the window the `_recent_llama_restarts` detector
   itself covers, so a restart from before the current boot is still a
   positive live confirmation.
2. `modules/host_health.py` `_record_health_tick()` now stores the boot id
   (`/proc/sys/kernel/random/boot_id`) with every tick and returns `None` when
   the previous tick was recorded under a different boot id. The non-blocking
   `health_tick_gap` warning therefore ignores gaps that cross a boot-id
   change (VM reboot, planned downtime, first tick after a deploy) and still
   fires for same-boot gaps beyond the 20-minute window. Existing databases
   are migrated in place (`ALTER TABLE host_health_ticks ADD COLUMN boot_id`);
   pre-#1001 rows have `NULL` boot id and count as a different boot, so the
   upgrade itself never produces a false alarm.

Unchanged semantics, still pinned by the #994 tests: NoNewPrivs=1 for all
three CLIs, the llama-server restart journal match, the tune snapshot under
`/var/lib/nexus/llama`, and the 20-minute tick cadence check
(`tick_cadence` still reports every recorded gap, including cross-boot ones).

## How to verify in production (as the Nexus user)

```
sudo -u agent NEXUS_PROD_DB_SNAPSHOT=/path/to/prod-snapshot.db \
    python3 scripts/verify_issue_994_followup.py --out /tmp/issue-994-report.json
```

Expected after this change: the `llama_journal` section can reach `passed`
even right after a reboot if a llama-server restart happened within the last
20 minutes in any boot; `health_tick_gap` owner messages no longer fire for
the first tick after a reboot. Nothing here tunes, restarts or reconfigures
the live llama-server (#987); the live database is never opened.
