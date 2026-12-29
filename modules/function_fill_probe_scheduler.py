"""#1344: one pinned function-fill case per idle tick under the draft lock."""

import logging
import os
import sqlite3
import statistics
import threading
from collections import Counter
from contextlib import closing
from operator import itemgetter
from datetime import datetime, timezone

from modules.local_function_probe import default_run_tests, run_next_case
from modules.speed_probe_scheduler import _default_draft_lock, _replay_lease_held

logger = logging.getLogger(__name__)

ENV_ENABLED, SETTING_KEY = "NEXUS_FUNCTION_FILL_PROBE", "function_fill_probe_last"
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

_case_thread = None  # the running case thread (test helper, like modules.local_draft._draft_thread)

def summary_markdown(rows):
    outcomes = Counter(str(r.get("outcome")) for r in rows)
    valid = [r for r in rows if r.get("outcome") != "invalid_case"]
    passes = [r for r in valid if r.get("outcome") == "pass"]
    repaired = sum(1 for r in passes if r.get("repair_round"))
    rate = f"{len(passes)}/{len(valid)} ({len(passes)/len(valid):.1%})" if valid else "n/a"
    if len(valid) < 8:
        decision = "No verdict. Replace invalid cases by the same rule."
    elif len(passes) >= 4:
        decision = "Open an issue for paid runs to delegate single function bodies locally."
    elif passes:
        decision = "Inspect rejected and failing answers and change one thing."
    else:
        decision = "This model is unsuitable for code in this form. Use only for short judgements."
    lines = ["## Function-fill probe summary", "", f"- cases: {len(rows)} (valid: {len(valid)})",
             f"- pass rate: {rate}", "- outcomes: " + (", ".join(f"{k}={v}" for k, v in sorted(outcomes.items())) or "none"),
             f"- passes without repair round: {len(passes) - repaired}", f"- passes with repair round: {repaired}"]
    for label, key in (("seconds", "seconds"), ("prompt tokens", "prompt_tokens"), ("answer tokens", "answer_tokens")):
        values = [float(r[key]) for r in valid if r.get(key) is not None]
        lines.append(f"- median {label}: {format(statistics.median(values), 'g') if values else 'n/a'}")
    lines.extend(["", decision, "", "#1332 reference only: 0/122 full passes on whole changes, not directly comparable."])
    return "\n".join(lines) + "\n"


def _finished(db_path, cases):
    """Recover a missing summary after a crash following the final insert."""
    key = itemgetter("module", "function", "commit")
    wanted = set(map(key, cases))
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.row_factory = sqlite3.Row
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='local_function_fills'").fetchone():
            return False
        rows = {key(r): dict(r) for r in conn.execute("SELECT * FROM local_function_fills ORDER BY id")
                if key(r) in wanted}
        if rows.keys() != wanted:
            return False
        markdown = summary_markdown(rows.values())
        conn.execute("CREATE TABLE IF NOT EXISTS service_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)")
        current = conn.execute("SELECT value FROM service_settings WHERE key=?", (SETTING_KEY,)).fetchone()
        if not current or current[0] != markdown:
            conn.execute("INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?)"
                         " ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                         (SETTING_KEY, markdown, datetime.now(timezone.utc).isoformat()))
        return True


def _run_case_guarded(*, db_path, repo, cases, lock):
    try:
        try:
            from modules.llama_cpp_client import LlamaCppClient
            run_next_case(db_path, repo, cases, LlamaCppClient(), default_run_tests)
        except Exception as exc:  # noqa: BLE001 - a failed case stays retryable
            logger.warning("function-fill probe: case runner failed: %s", exc)
        _finished(db_path, cases)
    except Exception:
        logger.exception("function-fill probe: summary failed")
    finally:
        lock.release()


def maybe_start_case(db_path, repo, *, cases=None, lock=None):
    """Start one case in a daemon thread on an idle tick; never raises; the lock is held for the whole case."""
    global _case_thread
    try:
        if (os.environ.get(ENV_ENABLED) or "").strip().lower() in {"0", "false", "off", "no"}:
            return False
        cases = list(cases) if cases is not None else CASES
        lock = lock or _default_draft_lock()
        if lock is None or not lock.acquire(blocking=False):
            return False  # no lock to hold, or a draft/probe holds the CPU/RAM
        try:
            if _replay_lease_held(db_path, datetime.now(timezone.utc)) or _finished(db_path, cases):
                lock.release()
                return False
            _case_thread = threading.Thread(target=_run_case_guarded, daemon=True, name="nexus-function-fill-probe",
                                            kwargs={"db_path": db_path, "repo": repo, "cases": cases, "lock": lock})
            _case_thread.start()
            return True
        except Exception:
            lock.release()
            raise
    except Exception as exc:  # noqa: BLE001 - never fails the initiative tick
        logger.warning("function-fill probe: scheduler failed: %s", exc)
        return False
