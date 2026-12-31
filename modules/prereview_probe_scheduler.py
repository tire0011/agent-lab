"""#1313 (#1284 part 1): free pre-review replay from the idle tick in the service process (workers lack the free-tier keys, #1189). Free-cost models only, cases picked once, one model and <=6 cases per start, JSONL per model next to the database, rate-limit ends the start, summary in service_settings/prereview_probe_last. Never raises; NEXUS_PREREVIEW_PROBE_AUTO=0 turns it off."""
import json, logging, os, sqlite3, threading, time
from datetime import datetime, timezone; from pathlib import Path
logger = logging.getLogger(__name__)
ENV_ENABLED, SETTING_KEY = "NEXUS_PREREVIEW_PROBE_AUTO", "prereview_probe_last"
THREAD_NAME = "nexus-prereview-probe"  # nexus_tick waits for this thread before it exits
MODELS = ("codestral", "mistral-small", "gemini-3.5-flash-lite")
CASE_LIMIT, MAX_CASES_PER_START = 15, 6
MAX_CASE_ATTEMPTS = 3  # #1400: a case is given up after this many failed (non-rate-limit) attempts
_probe_thread = None
def _out_path(db_path, model_id):
    return Path(db_path).resolve().parent / f"prereview_probe_{model_id}.jsonl"
def _settings(db_path, record=None):
    """Load the stored record (record=None) or upsert it; None on any failure."""
    try:
        with sqlite3.connect(db_path) as conn:
            if record is None:
                row = conn.execute("SELECT value FROM service_settings WHERE key = ?",
                                   (SETTING_KEY,)).fetchone()
                return json.loads(str(row[0])) if row else None
            conn.execute("CREATE TABLE IF NOT EXISTS service_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)")
            conn.execute("INSERT INTO service_settings (key, value, updated_at) VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                         (SETTING_KEY, json.dumps(record), record.get("finished_at") or datetime.now(timezone.utc).isoformat()))
    except Exception as exc:  # noqa: BLE001
        logger.warning("prereview probe: settings %s failed: %s", SETTING_KEY, exc)
    return None
def _run_guarded(*, db_path, repo_root, record, make_run_prompt_fn):
    """Thread body: process models in order, store progress, never raise."""
    try:
        from modules import prereview_replay as prereview
        from scripts.local_prereview_replay import (ReplayCase, _payload, rebuild_diff,
                                                    make_run_prompt as real_factory)
        factory = make_run_prompt_fn or real_factory
        models_state = record.setdefault("models", {})
        cases = [ReplayCase(**{k: d.get(k, "") for k in ("experiment_id", "issue", "title",
                                                         "branch", "base", "reason")} |
                            {"blocked": bool(d.get("blocked"))})
                 for d in record.get("cases", [])]
        def summary():
            records = {}
            for mid in MODELS:
                p = _out_path(db_path, mid)
                if p.is_file():
                    for eid, rec in prereview.load_completed(p).items():
                        records[(str(eid), str(rec.get("model") or mid))] = rec
            return prereview.summary_markdown(prereview.summarize(records.values()))
        def run_case(case, model_id, ask):
            entry = {"experiment_id": case.experiment_id, "blocked": case.blocked, "model": model_id}
            diff = rebuild_diff(repo_root, case.base, case.branch)
            if diff is None:
                entry["skipped"] = True
                return entry
            started = time.monotonic()
            try:
                result = ask("review_draft", _payload(prereview.prompt(diff, case.title)))
            except Exception as exc:  # noqa: BLE001
                if "rate_limited" in str(exc).lower():
                    return None
                entry["error"] = type(exc).__name__  # #1400: type only, never the error text
                return entry
            answer = str(getattr(result, "answer", "") or "")
            entry.update(latency_s=time.monotonic() - started, answer=answer[:2000])
            if case.blocked:
                findings = prereview.paid_findings(case.reason)
                outcome = prereview.match(answer, findings)
                entry.update(findings=len(findings), hits=len(outcome.hit_findings))
            else:
                entry["false_alarm"] = bool(prereview.local_claims(answer))
            return entry
        for model_id in MODELS:
            state = models_state.get(model_id) or {}
            if (status := str(state.get("status") or "")) == "done" or status.startswith("provider_unavailable"):
                continue
            try:
                ask = factory("free", None, model_id)
            except ValueError as exc:
                why = str(exc)
                models_state[model_id] = {"status": why if "provider_unavailable" in why
                                          else f"provider_unavailable: {model_id} ({why})",
                                          "errors": state.get("errors", 0)}
                record.update(finished_at=datetime.now(timezone.utc).isoformat(), summary_markdown=summary())
                _settings(db_path, record)
                continue
            out_path = _out_path(db_path, model_id)
            done_ids = set(prereview.load_completed(out_path))
            case_errors = {k: v for k, v in (state.get("case_errors") or {}).items() if type(v) is int}
            errors, ran, err_type = int(state.get("errors") or 0), 0, None
            for case in cases:
                if ran >= MAX_CASES_PER_START:
                    break
                if case.experiment_id in done_ids or case_errors.get(case.experiment_id, 0) >= MAX_CASE_ATTEMPTS:
                    continue  # finished or given up: never retried, costs no slot (#1400)
                ran += 1
                entry = run_case(case, model_id, ask)
                if entry is None:  # rate limit: not an attempt
                    errors += 1
                    break
                if "error" in entry:
                    errors += 1
                    err_type = entry["error"]
                    case_errors[case.experiment_id] = case_errors.get(case.experiment_id, 0) + 1
                    continue
                prereview.append_case(out_path, entry)
            done_after = set(prereview.load_completed(out_path))
            status = ("partial" if (ids := {c.experiment_id for c in cases}) - done_after
                      - {e for e, n in case_errors.items() if n >= MAX_CASE_ATTEMPTS}
                      else "done" if done_after & ids
                      else f"provider_unavailable: every case failed ({err_type or 'unknown'})")
            models_state[model_id] = {"status": status, "errors": errors,
                                      **({"case_errors": case_errors} if case_errors else {})}
            record.update(finished_at=datetime.now(timezone.utc).isoformat(), summary_markdown=summary())
            _settings(db_path, record)
            break
    except Exception as exc:  # noqa: BLE001
        logger.warning("prereview probe: run failed: %s", exc)
def maybe_start_probe(db_path, *, repo_root=None, make_run_prompt_fn=None, load_cases_fn=None):
    """Start the pre-review probe in a daemon thread when due. Never raises."""
    global _probe_thread
    try:
        if (os.environ.get(ENV_ENABLED) or "").strip().lower() in {"0", "false", "off", "no"}:
            return False
        if _probe_thread is not None and _probe_thread.is_alive():
            return False
        last = _settings(db_path)
        models = (last or {}).get("models") or {}
        if last and all((lambda s: s == "done" or s.startswith("provider_unavailable"))(
                str((models.get(m) or {}).get("status") or "")) for m in MODELS):
            return False
        if last is None or not last.get("case_ids"):
            from scripts.local_prereview_replay import load_cases as real_load
            blocked, clean = (load_cases_fn or real_load)(db_path, CASE_LIMIT)
            cases = [*blocked, *clean]
            if not cases:
                return False
            last = {"case_ids": [c.experiment_id for c in cases],
                    "cases": [{"experiment_id": c.experiment_id, "issue": c.issue,
                               "title": c.title, "branch": c.branch, "base": c.base,
                               "reason": c.reason, "blocked": c.blocked} for c in cases],
                    "models": {}, "finished_at": datetime.now(timezone.utc).isoformat()}
            _settings(db_path, last)
        _probe_thread = threading.Thread(
            target=_run_guarded,
            kwargs={"db_path": db_path,
                    "repo_root": repo_root or str(Path(__file__).resolve().parent.parent),
                    "record": last, "make_run_prompt_fn": make_run_prompt_fn},
            daemon=True, name=THREAD_NAME)
        _probe_thread.start()
        return True
    except Exception as exc:  # noqa: BLE001 - never fails the initiative tick
        logger.warning("prereview probe: scheduler failed: %s", exc)
        return False
