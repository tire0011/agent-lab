"""#1344 (#1332 part 4): function-fill probe scheduler; one case per idle tick in a daemon thread
holding the draft lock, only where neither a draft nor the speed probe started. Completion tracks
distinct (module, function, commit) identities so duplicate rows cannot finish an incomplete run,
and a case whose runner keeps failing is finished as ``error`` after a bounded attempt count
(#1359) instead of blocking later cases; the last case stores summary_markdown under
service_settings function_fill_probe_last. #1432: once the first run is complete, the same cases
run a second time into local_function_fills_r2 with the summary under function_fill_probe_r2_last;
when both runs are finished the scheduler returns False so drafts come first again. Never raises;
NEXUS_FUNCTION_FILL_PROBE=0 turns it off; a held lock, lease or finished run starts nothing."""

import logging
import os
import sqlite3
import statistics
import threading
from collections import Counter
from datetime import datetime, timezone

from modules.local_function_probe import default_run_tests, run_next_case
from modules.speed_probe_scheduler import _default_draft_lock, _replay_lease_held

logger = logging.getLogger(__name__)

ENV_ENABLED, SETTING_KEY = "NEXUS_FUNCTION_FILL_PROBE", "function_fill_probe_last"
TABLE_R2, SETTING_KEY_R2 = "local_function_fills_r2", "function_fill_probe_r2_last"  # #1432
COMMIT = "336321ed020eaabc8befa3991576aeebb956f0cb"

# Selection rule (fixed before the run, at COMMIT on main): walk modules/*.py in name order (no subpackages,
# no __init__.py); per module take its top-level functions in name order with a 5-30 line span that a
# tests/test_*.py test calls via an import of that module; keep the first per module whose named tests (at
# most 2, node-id order) pass unmodified at COMMIT, fail after blank_function and whose fill_prompt builds;
# stop at 10 cases. Chosen by the rule, not by ease.
CASES = [
    {"module": "modules/benchmark.py", "function": "format_report", "commit": COMMIT, "tests": [
        "tests/test_benchmark.py::ReportTests::test_a_better_run", "tests/test_benchmark.py::ReportTests::test_a_missing_task_gives_no_verdict"]},
    {"module": "modules/central_logging.py", "function": "decode_log_cursor", "commit": COMMIT, "tests": [
        "tests/test_central_logging.py::BoundedReadAndCursorTests::test_legacy_or_malformed_cursor_is_treated_as_no_cursor"]},
    {"module": "modules/checkout_rescue.py", "function": "classify_untracked", "commit": COMMIT, "tests": [
        "tests/test_issue_186_refresh_self_heal.py::TestArtifactClassification::test_extra_patterns_extend_the_classification", "tests/test_issue_186_refresh_self_heal.py::TestArtifactClassification::test_unknown_files_are_classified_as_work"]},
    {"module": "modules/claude_worker.py", "function": "_usage_by_model", "commit": COMMIT, "tests": [
        "tests/test_claude_worker.py::ParseResultTests::test_model_name_falls_back_when_unreported"]},
    {"module": "modules/cli_updates.py", "function": "prune_codex_releases", "commit": COMMIT, "tests": [
        "tests/test_cli_updates.py::CliUpdateTests::test_codex_releases_stay_without_a_readable_current", "tests/test_cli_updates.py::CliUpdateTests::test_old_codex_releases_go_current_and_one_previous_stay"]},
    {"module": "modules/coding_provider.py", "function": "allowed_providers", "commit": COMMIT, "tests": [
        "tests/test_coding_provider.py::AllowedProvidersTests::test_allow_list_is_case_and_space_insensitive", "tests/test_coding_provider.py::AllowedProvidersTests::test_allow_list_narrows_and_orders"]},
    {"module": "modules/coding_worker.py", "function": "agent_watchdog_limits", "commit": COMMIT, "tests": [
        "tests/test_issue_327_agent_watchdog.py::RunWatchedTests::test_limits_come_from_the_environment_with_floors"]},
    {"module": "modules/diff_trim.py", "function": "protected_fingerprint", "commit": COMMIT, "tests": [
        "tests/test_issue_1241_part_a.py::test_fingerprint_missing_files_are_fine", "tests/test_issue_1241_part_a.py::test_fingerprint_tracks_only_protected_files"]},
    {"module": "modules/escalation_probes.py", "function": "issue_text", "commit": COMMIT, "tests": [
        "tests/test_issue_297_escalation_probes.py::test_issue_text_drops_the_metadata_line_and_chunk_prefixes"]},
    {"module": "modules/experiment_evaluation.py", "function": "extract_explicit_goal_artifacts", "commit": COMMIT, "tests": [
        "tests/test_experiment_evaluation.py::GoalHeuristicsTestCase::test_goal_extraction_finds_explicit_path", "tests/test_issue_416_change_section_artifacts.py::ChangeSectionArtifactsTest::test_bold_headings_take_paths_from_change_only"]},
]

PROBE_THREAD_PREFIX = "nexus-function-fill-"  # nexus_tick waits for these threads before it exits
_case_thread = None  # the running case thread (test helper, like modules.local_draft._draft_thread)

def summary_markdown(rows):
    outcomes = Counter(str(r.get("outcome")) for r in rows)
    valid = [r for r in rows if r.get("outcome") not in ("invalid_case", "error")]  # no measurement stored
    passes = [r for r in valid if r.get("outcome") == "pass"]
    repaired = sum(1 for r in passes if r.get("repair_round"))
    lines = ["## Function-fill probe summary", "", f"- cases: {len(rows)} (valid: {len(valid)})",
             "- outcomes: " + (", ".join(f"{k}={v}" for k, v in sorted(outcomes.items())) or "none"),
             f"- passes without repair round: {len(passes) - repaired}", f"- passes with repair round: {repaired}"]
    for label, key in (("seconds", "seconds"), ("prompt tokens", "prompt_tokens"), ("answer tokens", "answer_tokens")):
        values = [float(r[key]) for r in valid if r.get(key) is not None]
        lines.append(f"- median {label}: {format(statistics.median(values), 'g') if values else 'n/a'}")
    return "\n".join(lines) + "\n"

def _case_rows(db_path, cases, table="local_function_fills"):
    """One row per distinct case identity (the latest); empty when the table is missing or unreadable."""
    keys = {(c["module"], c["function"], c["commit"]) for c in cases}
    try:
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = [dict(r) for r in conn.execute(
                f'SELECT module, function, "commit", outcome, prompt_tokens, answer_tokens, seconds, repair_round'
                f' FROM {table} ORDER BY id')
                if (r["module"], r["function"], r["commit"]) in keys]
            return list({(r["module"], r["function"], r["commit"]): r for r in rows}.values())
    except sqlite3.Error:
        return []

def _all_done(rows, cases):
    """Every case identity has a row; duplicate rows for one case never finish the run."""
    done = {(r["module"], r["function"], r["commit"]) for r in rows}
    return all((c["module"], c["function"], c["commit"]) in done for c in cases)

def _store_summary(db_path, markdown, setting_key=SETTING_KEY):
    try:  # upsert guarded by WHERE, so storing the same summary twice writes nothing
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS service_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)")
            conn.execute("INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)"
                         " ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at"
                         " WHERE service_settings.value != excluded.value",
                         (setting_key, markdown, datetime.now(timezone.utc).isoformat()))
    except Exception as exc:  # noqa: BLE001 - a lost record must not fail anything
        logger.warning("function-fill probe: could not store %s: %s", setting_key, exc)

def _run_case_guarded(*, db_path, repo, cases, lock, table, setting_key):
    try:
        try:
            # Initialize inside the claimed run so setup failures also consume an attempt.
            client = None

            def complete(**kwargs):
                nonlocal client
                if client is None:
                    from modules.llama_cpp_client import LlamaCppClient
                    client = LlamaCppClient()
                return client.complete(**kwargs)

            run_next_case(db_path, repo, cases, complete, default_run_tests, table)
        except Exception as exc:  # noqa: BLE001 - a failed case is retried up to the runner's attempt bound
            logger.warning("function-fill probe: case runner failed: %s", exc)
        if _all_done(rows := _case_rows(db_path, cases, table), cases):
            _store_summary(db_path, summary_markdown(rows), setting_key)
    finally:
        try:
            lock.release()
        except Exception: logger.warning("function-fill probe: lock release failed", exc_info=True)  # noqa: BLE001

def maybe_start_case(db_path, repo, *, cases=None, lock=None):
    """Start one case in a daemon thread on an idle tick; never raises; the lock is held for the whole case.
    Once every case has a row in the first table, the same cases run again into the second (#1432);
    when both runs are finished, returns False so drafts come first again."""
    global _case_thread
    try:
        if (os.environ.get(ENV_ENABLED) or "").strip().lower() in {"0", "false", "off", "no"}:
            return False
        cases = list(cases) if cases is not None else CASES
        table, setting_key = "local_function_fills", SETTING_KEY
        if _all_done(rows := _case_rows(db_path, cases, table), cases):
            _store_summary(db_path, summary_markdown(rows), setting_key)  # heals a crash that lost the summary
            table, setting_key = TABLE_R2, SETTING_KEY_R2  # #1432: the same cases run a second time
            if _all_done(rows := _case_rows(db_path, cases, table), cases):
                _store_summary(db_path, summary_markdown(rows), setting_key)
                return False  # both runs finished: drafts come first again
        lock = lock or _default_draft_lock()
        if lock is None or not lock.acquire(blocking=False):
            return False  # no lock to hold, or a draft/probe holds the CPU/RAM
        try:
            if _replay_lease_held(db_path, datetime.now(timezone.utc)):
                lock.release()
                return False
            _case_thread = threading.Thread(target=_run_case_guarded, daemon=True, name=f"{PROBE_THREAD_PREFIX}probe",
                                            kwargs={"db_path": db_path, "repo": repo, "cases": cases, "lock": lock,
                                                    "table": table, "setting_key": setting_key})
            _case_thread.start()
            return True
        except Exception:
            lock.release()
            raise
    except Exception as exc:  # noqa: BLE001 - never fails the initiative tick
        logger.warning("function-fill probe: scheduler failed: %s", exc)
        return False
