"""#1412 (#1189 part 2): two-pass free pre-review from the service tick.
Reads the same cases as the single-prompt replay, runs codestral through
make_run_prompt('free', None, 'codestral'), at most 3 cases per start,
JSONL next to the database, rate-limit ends the start, summary in
service_settings/prereview_two_pass_last. Never raises; NEXUS_PREREVIEW_TWO_PASS_AUTO=0 turns it off.
"""
import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

ENV_ENABLED = "NEXUS_PREREVIEW_TWO_PASS_AUTO"
SETTING_KEY = "prereview_two_pass_last"
SOURCE_KEY = "prereview_probe_last"
THREAD_NAME = "nexus-prereview-two-pass"  # nexus_tick waits for this thread before it exits
MODEL_ID = "codestral"
MODEL_LABEL = "codestral-two-pass"
CASE_LIMIT = 15
MAX_CASES_PER_START = 3
MAX_CASE_ATTEMPTS = 3

_two_pass_thread = None


def _out_path(db_path):
    return Path(db_path).resolve().parent / "prereview_two_pass_codestral.jsonl"


def _settings(db_path, record=None):
    """Load the stored record (record=None) or upsert it (True when saved); None on failure."""
    try:
        with sqlite3.connect(db_path) as conn:
            if record is None:
                row = conn.execute(
                    "SELECT value FROM service_settings WHERE key = ?",
                    (SETTING_KEY,)
                ).fetchone()
                return json.loads(str(row[0])) if row else None
            conn.execute("""
                CREATE TABLE IF NOT EXISTS service_settings
                (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)
            """)
            conn.execute("""
                INSERT INTO service_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
            """, (SETTING_KEY, json.dumps(record), record.get("finished_at") or datetime.now(timezone.utc).isoformat()))
            return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("prereview two-pass: settings %s failed: %s", SETTING_KEY, exc)
        if record is None and (isinstance(exc, ValueError)
                               or isinstance(exc, sqlite3.Error) and "no such table" not in str(exc)):
            raise
    return None


def _source_record(db_path):
    """Load the single-prompt replay's stored record to get the case list and model statuses."""
    try:
        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT value FROM service_settings WHERE key = ?",
                (SOURCE_KEY,)
            ).fetchone()
            return json.loads(str(row[0])) if row else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("prereview two-pass: source settings %s failed: %s", SOURCE_KEY, exc)
        return None


def _run_guarded(*, db_path, repo_root, record, make_run_prompt_fn):
    """Thread body: process the two-pass review, store progress, never raise."""
    try:
        from modules import prereview_replay as prereview
        from modules import prereview_two_pass as two_pass
        from scripts.local_prereview_replay import (ReplayCase, rebuild_diff,
                                                    make_run_prompt as real_factory)

        factory = make_run_prompt_fn or real_factory

        # Check that all single-prompt models are done or provider_unavailable
        source = _source_record(db_path)
        if not source:
            logger.warning("prereview two-pass: no source record found")
            return

        models = (source or {}).get("models") or {}
        for model in ("codestral", "mistral-small", "gemini-3.5-flash-lite"):
            state = models.get(model) or {}
            status = str(state.get("status") or "")
            if status != "done" and not status.startswith("provider_unavailable"):
                logger.info("prereview two-pass: single-prompt model %s not ready (%s)", model, status)
                return

        cases = [ReplayCase(**{k: d.get(k, "") for k in ("experiment_id", "issue", "title",
                                                         "branch", "base", "reason")} |
                            {"blocked": bool(d.get("blocked"))})
                 for d in record.get("cases", [])]

        def summary():
            records = {}
            p = _out_path(db_path)
            if p.is_file():
                for eid, rec in prereview.load_completed(p).items():
                    records[(str(eid), str(rec.get("model") or MODEL_LABEL))] = rec
            return prereview.summary_markdown(prereview.summarize(records.values()))

        def run_case(case, model_id, ask):
            """Run the two-pass review for one case."""
            entry = {
                "experiment_id": case.experiment_id,
                "blocked": case.blocked,
                "model": model_id,
            }
            diff = rebuild_diff(repo_root, case.base, case.branch)
            if diff is None:
                entry["skipped"] = True
                return entry

            started = time.monotonic()
            try:
                result = two_pass.review(diff, case.title, ask)
            except Exception as exc:  # noqa: BLE001
                raise

            entry.update(latency_s=time.monotonic() - started)
            entry.update(result)

            if case.blocked:
                findings = prereview.paid_findings(case.reason)
                outcome = prereview.match(entry.get("answer", ""), findings)
                entry.update(findings=len(findings), hits=len(outcome.hit_findings))
            else:
                entry["false_alarm"] = bool(prereview.local_claims(entry.get("answer", "")))

            return entry

        def store(status, errors, case_errors):
            record["models"] = {MODEL_ID: {"status": status, "errors": errors} |
                               ({"case_errors": case_errors} if case_errors else {})}
            record["finished_at"] = datetime.now(timezone.utc).isoformat()
            record["summary_markdown"] = summary()

            # Add claim counts to the record
            if record.get("claim_counts") is None:
                record["claim_counts"] = {"raw": 0, "grounded": 0, "confirmed": 0}

            return _settings(db_path, record)

        state = (record.get("models") or {}).get(MODEL_ID) or {}
        errors = int(state.get("errors") or 0)
        case_errors = dict(state.get("case_errors") or {})
        done_ids = set()
        err_type = "unknown"
        ids = {c.experiment_id for c in cases}

        out_path = _out_path(db_path)
        done_ids = set(prereview.load_completed(out_path))

        ran = 0
        for case in cases:
            if ran >= MAX_CASES_PER_START:
                break
            eid = case.experiment_id
            if eid in done_ids or case_errors.get(eid, 0) >= MAX_CASE_ATTEMPTS:
                continue

            ran += 1
            try:
                free_ask = factory("free", None, MODEL_ID)
            except Exception as exc:  # noqa: BLE001
                store(f"provider_unavailable: {MODEL_ID} ({type(exc).__name__})", errors, case_errors)
                return

            # Wrap the free_ask (which takes kind, payload) to match two_pass.review's
            # expected signature (prompt_string -> answer_string)
            def ask(prompt):
                result = free_ask("review_draft", {"prompt": prompt})
                # Extract answer string from LaneResult or similar object
                return getattr(result, "answer", str(result))

            try:
                entry = run_case(case, MODEL_LABEL, ask)
            except Exception as exc:  # noqa: BLE001
                if "rate_limited" in str(exc).lower():
                    errors += 1
                    break
                entry = None

            if entry is None:
                errors += 1
                err_type, case_errors[eid] = "Exception", case_errors.get(eid, 0) + 1
                if not store("partial", errors, case_errors):
                    break
                continue

            if "error" in entry:
                errors += 1
                err_type, case_errors[eid] = entry["error"], case_errors.get(eid, 0) + 1
                if not store("partial", errors, case_errors):
                    break
                continue

            # Update claim counts
            record["claim_counts"]["raw"] += len(entry.get("raw_claims", []))
            record["claim_counts"]["grounded"] += len(entry.get("grounded_claims", []))
            record["claim_counts"]["confirmed"] += len(entry.get("confirmed_claims", []))

            prereview.append_case(out_path, entry)
            done_ids.add(eid)

            # Save progress after each case
            store("partial", errors, case_errors)

        # Final save
        closed = done_ids | {e for e, n in case_errors.items() if n >= MAX_CASE_ATTEMPTS}
        if ids - closed:
            status = "partial"
        elif ids & done_ids:
            status = "done"
        else:
            status = f"provider_unavailable: every case failed ({err_type})"

        store(status, errors, case_errors)

    except Exception as exc:  # noqa: BLE001
        logger.warning("prereview two-pass: run failed: %s", exc)


def maybe_start_two_pass(db_path, *, repo_root=None, make_run_prompt_fn=None):
    """Start the two-pass pre-review in a daemon thread when due. Never raises."""
    global _two_pass_thread
    try:
        if (os.environ.get(ENV_ENABLED) or "").strip().lower() in {"0", "false", "off", "no"}:
            return False
        if _two_pass_thread is not None and _two_pass_thread.is_alive():
            return False

        source = _source_record(db_path)
        if not source:
            return False

        models = (source or {}).get("models") or {}
        if not all((str((models.get(m) or {}).get("status") or "")).startswith(("done", "provider_unavailable"))
                   for m in ("codestral", "mistral-small", "gemini-3.5-flash-lite")):
            return False

        last = _settings(db_path)
        if last:
            model_status = ((last.get("models") or {}).get(MODEL_ID, {}) or {}).get("status") or ""
            if model_status == "done" or model_status.startswith("provider_unavailable"):
                return False

        if last is None or not last.get("case_ids"):
            # Copy cases from the single-prompt replay record
            cases_data = source.get("cases", [])
            if not cases_data:
                return False
            last = {
                "case_ids": [c["experiment_id"] for c in cases_data],
                "cases": cases_data,
                "models": {},
                "claim_counts": {"raw": 0, "grounded": 0, "confirmed": 0},
                "finished_at": datetime.now(timezone.utc).isoformat()
            }
            _settings(db_path, last)

        _two_pass_thread = threading.Thread(
            target=_run_guarded,
            kwargs={"db_path": db_path,
                    "repo_root": repo_root or str(Path(__file__).resolve().parent.parent),
                    "record": last, "make_run_prompt_fn": make_run_prompt_fn},
            daemon=True, name=THREAD_NAME)
        _two_pass_thread.start()
        return True
    except Exception as exc:  # noqa: BLE001 - never fails the initiative tick
        logger.warning("prereview two-pass: scheduler failed: %s", exc)
        return False