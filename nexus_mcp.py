from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from mcp.server import MCPServer

from models import ChatRequest


def _api():
    import api as nexus_api

    return nexus_api


def _write_enabled() -> bool:
    """Return True when MCP write tools are active (``MCP_WRITE_ENABLED=true``)."""
    return os.environ.get("MCP_WRITE_ENABLED", "").lower() == "true"


def _require_write_enabled() -> None:
    """Raise ValueError if write tools are disabled."""
    if not _write_enabled():
        raise ValueError(
            "Write tools are disabled. Set MCP_WRITE_ENABLED=true to enable them."
        )

def _internal_api_key() -> str:
    nexus_api = _api()
    return getattr(nexus_api, "API_KEY", os.environ["AGENT_API_KEY"])


# ---------------------------------------------------------------------------
# Test-runner helper — module-level so it is importable and testable directly.
# ---------------------------------------------------------------------------

#: Hard cap on bytes buffered from the test runner during execution.
#: Output is additionally bounded to 200 lines before being returned.
_TESTS_MAX_OUTPUT_BYTES: int = 512 * 1024  # 512 KiB


def _run_tests_sync(timeout_seconds: int, repo_root: str) -> dict[str, Any]:
    """Run ``python -m unittest discover`` with bounded streaming output.

    A timer enforces the deadline even if the process closes its stdout early,
    and kills the whole process group.
    """
    from modules.redaction import bounded_lines

    t0 = time.monotonic()
    chunks: list[bytes] = []
    total_bytes = 0
    timed_out = False
    truncated = False
    returncode = -1

    try:
        with subprocess.Popen(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=repo_root,
        ) as proc:
            try:
                _pgid: int | None = os.getpgid(proc.pid)
            except (ProcessLookupError, OSError):
                _pgid = None

            def _kill_tests_group() -> None:
                if _pgid is not None:
                    try:
                        os.killpg(_pgid, signal.SIGKILL)
                    except (ProcessLookupError, OSError):
                        pass

            def _on_timeout() -> None:
                nonlocal timed_out
                timed_out = True
                _kill_tests_group()

            timer = threading.Timer(timeout_seconds, _on_timeout)
            timer.daemon = True
            timer.start()

            # killer_thread: wait for proc exit, set _proc_done, free pipe.
            _proc_done = threading.Event()

            def _killer() -> None:
                try:
                    proc.wait()
                except (ChildProcessError, OSError):
                    pass
                _proc_done.set()
                _kill_tests_group()

            killer_thread = threading.Thread(target=_killer, daemon=True)
            killer_thread.start()

            def _reader() -> None:
                nonlocal total_bytes, truncated
                assert proc.stdout is not None
                while True:
                    chunk = proc.stdout.read(4096)
                    if not chunk:
                        break
                    remaining = _TESTS_MAX_OUTPUT_BYTES - total_bytes
                    if remaining <= 0:
                        truncated = True
                        _kill_tests_group()
                        while proc.stdout.read(4096):
                            pass
                        break
                    if len(chunk) > remaining:
                        chunks.append(chunk[:remaining])
                        total_bytes += remaining
                        truncated = True
                        _kill_tests_group()
                        while proc.stdout.read(4096):
                            pass
                        break
                    chunks.append(chunk)
                    total_bytes += len(chunk)
                    if total_bytes >= _TESTS_MAX_OUTPUT_BYTES:
                        lookahead = proc.stdout.read(1)
                        if lookahead:
                            truncated = True
                            _kill_tests_group()
                            while proc.stdout.read(4096):
                                pass
                        break

            reader_thread = threading.Thread(target=_reader, daemon=True)
            reader_thread.start()

            reader_thread.join(timeout=timeout_seconds + 10)
            # Only cancel the timer when the process is confirmed dead.
            # If stdout was closed early (pipe-close bypass) the reader exits
            # but the process is still running; the timer must NOT be cancelled.
            if _proc_done.is_set():
                timer.cancel()

            if reader_thread.is_alive():
                timed_out = True
                _kill_tests_group()
                reader_thread.join(timeout=5)

            killer_thread.join(timeout=5)
            proc.wait()
            returncode = proc.returncode if proc.returncode is not None else -1
    except Exception as exc:
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return {
            "success": False,
            "exit_code": -1,
            "elapsed_ms": elapsed_ms,
            "lines": [f"[error: {exc}]"],
        }

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    if timed_out:
        return {
            "success": False,
            "exit_code": -1,
            "elapsed_ms": elapsed_ms,
            "lines": [f"[timed out after {timeout_seconds}s]"],
        }
    combined = b"".join(chunks).decode(errors="replace")
    return {
        "success": returncode == 0,
        "exit_code": returncode,
        "elapsed_ms": elapsed_ms,
        "truncated": truncated,
        "lines": bounded_lines(combined, max_lines=200, max_line_chars=500),
    }

def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def _call_api(route, /, *args: Any, **kwargs: Any) -> Any:
    try:
        return _jsonable(route(*args, **kwargs))
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        raise ValueError(f"{exc.status_code}: {detail}") from exc


def _read_command(argv: list[str], *, as_json: bool = False) -> Any:
    """Run a read-only command in the Nexus checkout (#384)."""
    import json as _json

    proc = subprocess.run(
        argv, cwd=os.environ.get("AGENT_FS_ROOT", "/agent"),
        capture_output=True, text=True, timeout=60, check=False,
    )
    if proc.returncode != 0:
        raise ValueError(proc.stderr.strip()[:400] or f"{argv[0]} exited {proc.returncode}")
    return _json.loads(proc.stdout or "[]") if as_json else proc.stdout


def _validate_limit(limit: int, *, minimum: int, maximum: int) -> int:
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise ValueError(f"invalid limit: must be an integer between {minimum} and {maximum}")
    if limit < minimum or limit > maximum:
        raise ValueError(f"invalid limit: must be between {minimum} and {maximum}")
    return limit


def _github_issue(number: int) -> dict[str, Any]:
    if not isinstance(number, int) or isinstance(number, bool) or number <= 0:
        raise ValueError("invalid issue number: must be a positive integer")
    return _read_command(
        [
            "gh", "issue", "view", str(number), "--json",
            "number,title,state,labels,body,closedAt,comments",
        ],
        as_json=True,
    )


def _github_issues(state: str = "open", limit: int = 50, body_chars: int = 300) -> dict[str, Any]:
    if state not in ("open", "closed", "all"):
        raise ValueError("invalid state: must be open, closed or all")
    limit = _validate_limit(limit, minimum=1, maximum=200)
    body_chars = _validate_limit(body_chars, minimum=0, maximum=5000)
    raw_issues = _read_command(
        [
            "gh", "issue", "list", "--state", state, "--limit", str(limit),
            "--json", "number,title,state,labels,body,closedAt",
        ],
        as_json=True,
    )
    issues = []
    for raw_issue in raw_issues:
        issue = dict(raw_issue)
        body = issue.get("body") or ""
        if body_chars == 0:
            issue.pop("body", None)
            if body:
                issue["body_truncated"] = True
        elif len(body) > body_chars:
            issue["body"] = body[:body_chars]
            issue["body_truncated"] = True
        issues.append(issue)
    return {"issues": issues}


@dataclass
class NexusMcpMount:
    app: FastAPI | None = field(default=None, init=False)

    @asynccontextmanager
    async def lifespan(self):
        app, session_manager = _build_mount_app()
        self.app = app
        async with session_manager.run():
            yield
        self.app = None

    async def __call__(self, scope, receive, send):
        if self.app is None:
            raise RuntimeError("MCP app not initialized")
        await self.app(scope, receive, send)


def _build_mount_app() -> tuple[FastAPI, Any]:
    mcp = MCPServer(
        name="nexus",
        title="Nexus MCP Adapter",
        description=(
            "Read-only MCP adapter for Nexus. Reuses the existing Nexus API and services, "
            "returns compact structured responses, and excludes write/shell operations."
        ),
        instructions=(
            "Use the read-only tools to inspect Nexus status, mailbox, experiments, activity, "
            "diagnostics, Codex task records, and maintenance state. No write tools are exposed."
        ),
        version="1.0.0",
    )

    @mcp.tool(description="GET /health", structured_output=True)
    def health() -> dict[str, Any]:
        return _call_api(_api().health)

    @mcp.tool(description="GET /secure-health", structured_output=True)
    def secure_health() -> dict[str, Any]:
        return _call_api(_api().secure_health, x_api_key=_internal_api_key())

    @mcp.tool(description="GET /status", structured_output=True)
    def status() -> dict[str, Any]:
        return _call_api(_api().status)

    @mcp.tool(description="GET /problems", structured_output=True)
    def problems(limit: int = 20, since: str | None = None) -> dict[str, Any]:
        parsed_since = datetime.fromisoformat(since.replace("Z", "+00:00")) if since else None
        return _call_api(_api().problems, limit=limit, since=parsed_since)

    @mcp.tool(description="GET /ideas", structured_output=True)
    def ideas() -> dict[str, Any]:
        return _call_api(_api().ideas)

    @mcp.tool(description="POST /chat (read-only)", structured_output=True)
    def chat(message: str) -> dict[str, Any]:
        return _call_api(_api().chat, ChatRequest(message=message))

    @mcp.tool(description="GET /codex/tasks", structured_output=True)
    def codex_tasks_list(limit: int | None = None) -> dict[str, Any]:
        nexus_api = _api()
        limit = nexus_api.CODEX_LIST_DEFAULT_LIMIT if limit is None else limit
        limit = _validate_limit(limit, minimum=nexus_api.LIMIT_MIN, maximum=nexus_api.CODEX_LIST_MAX_LIMIT)
        return _call_api(
            nexus_api.list_codex_tasks,
            x_api_key=_internal_api_key(),
            limit=limit,
            service=nexus_api._resolve_codex_service(),
        )

    @mcp.tool(description="GET /codex/tasks/{task_id}", structured_output=True)
    def codex_task_get(task_id: str) -> dict[str, Any]:
        nexus_api = _api()
        return _call_api(
            nexus_api.get_codex_task,
            task_id=task_id,
            x_api_key=_internal_api_key(),
            service=nexus_api._resolve_codex_service(),
        )

    @mcp.tool(description="GET /mailbox/tasks", structured_output=True)
    def mailbox_tasks_list(limit: int | None = None) -> dict[str, Any]:
        nexus_api = _api()
        limit = nexus_api.MAILBOX_TASKS_DEFAULT_LIMIT if limit is None else limit
        limit = _validate_limit(limit, minimum=nexus_api.LIMIT_MIN, maximum=nexus_api.MAILBOX_TASKS_MAX_LIMIT)
        return _call_api(
            nexus_api.list_mailbox_tasks,
            x_api_key=_internal_api_key(),
            limit=limit,
            service=nexus_api._resolve_mailbox_task_service(),
        )

    @mcp.tool(description="GET /mailbox/tasks/{approval_id}", structured_output=True)
    def mailbox_task_get(approval_id: str) -> dict[str, Any]:
        nexus_api = _api()
        return _call_api(
            nexus_api.get_mailbox_task,
            approval_id=approval_id,
            x_api_key=_internal_api_key(),
            service=nexus_api._resolve_mailbox_task_service(),
        )

    @mcp.tool(description="GET /mailbox/messages", structured_output=True)
    def mailbox_messages_list(limit: int | None = None) -> dict[str, Any]:
        nexus_api = _api()
        limit = nexus_api.MAILBOX_MESSAGES_DEFAULT_LIMIT if limit is None else limit
        limit = _validate_limit(limit, minimum=nexus_api.LIMIT_MIN, maximum=nexus_api.MAILBOX_MESSAGES_MAX_LIMIT)
        return _call_api(
            nexus_api.list_mailbox_messages,
            limit=limit,
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(description="GET /experiments", structured_output=True)
    def experiments_list(limit: int | None = None) -> dict[str, Any]:
        nexus_api = _api()
        limit = nexus_api.EXPERIMENTS_DEFAULT_LIMIT if limit is None else limit
        limit = _validate_limit(limit, minimum=nexus_api.LIMIT_MIN, maximum=nexus_api.EXPERIMENTS_MAX_LIMIT)
        return _call_api(
            nexus_api.list_experiments,
            x_api_key=_internal_api_key(),
            limit=limit,
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(
        description="Re-check rejected and quality-review experiments against current gates (read-only).",
        structured_output=True,
    )
    def experiments_gate_recheck() -> dict[str, Any]:
        from modules.experiment_service.gate_recheck import gate_recheck

        return {"experiments": gate_recheck(_api()._resolve_experiment_service())}

    @mcp.tool(description="List parked-experiment re-verification verdicts.", structured_output=True)
    def reverifications_list(limit: int | None = None) -> dict[str, Any]:
        from modules.experiment_service.reverify import list_reverifications

        value = 50 if limit is None else _validate_limit(limit, minimum=1, maximum=200)
        return {"reverifications": list_reverifications(_api()._resolve_experiment_service(), value)}

    @mcp.tool(
        description="Tests main already has that fail under the timing check's clock drift "
        "on the base commit too (#725): count, first commit, issue.",
        structured_output=True,
    )
    def known_drift_tests_list(limit: int | None = None) -> dict[str, Any]:
        from modules.known_drift_tests import list_known_drift

        value = 50 if limit is None else _validate_limit(limit, minimum=1, maximum=200)
        service = _api()._resolve_experiment_service()
        with service._lock:
            rows = list_known_drift(service._conn, value)
        return {"known_drift_tests": rows, "count": len(rows)}

    @mcp.tool(
        description="Read-only status of the two free idle-tick probes (#1394): pre-review "
        "replay (#1313) per-model status and function-fill probe (#1344) case outcomes. "
        "Counts and states only, never stored case text.",
        structured_output=True,
    )
    def idle_probes_status() -> dict[str, Any]:
        from modules.idle_probe_status import idle_probe_status

        return idle_probe_status(_api()._resolve_experiment_service().db_path)

    @mcp.tool(
        description="Stored failure-triage rows (#873): the grouped and labelled failure "
        "signatures of timing-check needs_review runs - experiment, signature, count, "
        "label (host_blocker/experiment_fault/unclear), why.",
        structured_output=True,
    )
    def failure_triage_list(limit: int | None = None) -> dict[str, Any]:
        from modules.run_store import list_failure_triage

        value = 50 if limit is None else _validate_limit(limit, minimum=1, maximum=200)
        service = _api()._resolve_experiment_service()
        with service._lock:
            rows = list_failure_triage(service._conn, value)
        return {"failure_triage": rows, "count": len(rows)}

    @mcp.tool(description="GET /experiments/{experiment_id}", structured_output=True)
    def experiment_get(experiment_id: str) -> dict[str, Any]:
        nexus_api = _api()
        return _call_api(
            nexus_api.get_experiment,
            experiment_id=experiment_id,
            x_api_key=_internal_api_key(),
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(description="GET /experiments/{experiment_id}/drift", structured_output=True)
    def experiment_drift_get(experiment_id: str) -> dict[str, Any]:
        nexus_api = _api()
        return _call_api(
            nexus_api.get_experiment_drift,
            experiment_id=experiment_id,
            x_api_key=_internal_api_key(),
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(description="GET /experiments/{experiment_id}/reflection", structured_output=True)
    def experiment_reflection_get(experiment_id: str) -> dict[str, Any]:
        nexus_api = _api()
        return _call_api(
            nexus_api.get_experiment_reflection,
            experiment_id=experiment_id,
            x_api_key=_internal_api_key(),
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(description="GET /reflections", structured_output=True)
    def reflections_list(limit: int | None = None) -> dict[str, Any]:
        nexus_api = _api()
        limit = nexus_api.REFLECTIONS_DEFAULT_LIMIT if limit is None else limit
        limit = _validate_limit(limit, minimum=nexus_api.LIMIT_MIN, maximum=nexus_api.REFLECTIONS_MAX_LIMIT)
        return _call_api(
            nexus_api.list_reflections,
            x_api_key=_internal_api_key(),
            limit=limit,
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(
        description="GET /local-replays - local shadow replays of merged paid experiments (#637) "
        "with the local test pass rate per prompt variant",
        structured_output=True,
    )
    def local_replays_list(limit: int | None = None) -> dict[str, Any]:
        nexus_api = _api()
        limit = nexus_api.LOCAL_REPLAYS_DEFAULT_LIMIT if limit is None else limit
        limit = _validate_limit(limit, minimum=nexus_api.LIMIT_MIN, maximum=nexus_api.LOCAL_REPLAYS_MAX_LIMIT)
        return _call_api(
            nexus_api.list_local_replays,
            x_api_key=_internal_api_key(),
            limit=limit,
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(
        description="GET /local-drafts - free local drafts of open issues made on budget-exhausted "
        "ticks (#815), with outcome, changed files and the stored diff path",
        structured_output=True,
    )
    def local_drafts_list(limit: int | None = None) -> dict[str, Any]:
        nexus_api = _api()
        limit = nexus_api.LOCAL_DRAFTS_DEFAULT_LIMIT if limit is None else limit
        limit = _validate_limit(limit, minimum=nexus_api.LIMIT_MIN, maximum=nexus_api.LOCAL_DRAFTS_MAX_LIMIT)
        return _call_api(
            nexus_api.list_local_drafts,
            x_api_key=_internal_api_key(),
            limit=limit,
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(description="Stored local GGUF model bake-off rows (#690)", structured_output=True)
    def local_model_bakeoffs_list(limit: int = 50) -> dict[str, Any]:
        from modules.local_model_bakeoff import list_bakeoffs

        limit = _validate_limit(limit, minimum=1, maximum=500)
        rows = list_bakeoffs(limit, db_path=_api()._resolve_experiment_service().db_path)
        return {"count": len(rows), "bakeoffs": rows}

    @mcp.tool(description="Stored local file-localization replay rows (#696)", structured_output=True)
    def local_localizations_list(limit: int = 20) -> dict[str, Any]:
        from scripts.localization_replay import list_localizations

        limit = _validate_limit(limit, minimum=1, maximum=500)
        rows = list_localizations(limit, db_path=_api()._resolve_experiment_service().db_path)
        return {"count": len(rows), "localizations": rows}

    @mcp.tool(description="GET /planner/shadow - local/paid planner agreement", structured_output=True)
    def planner_shadow_list(limit: int | None = None) -> dict[str, Any]:
        nexus_api = _api()
        limit = nexus_api.PLANNER_SHADOW_DEFAULT_LIMIT if limit is None else limit
        limit = _validate_limit(limit, minimum=nexus_api.LIMIT_MIN,
                                maximum=nexus_api.PLANNER_SHADOW_MAX_LIMIT)
        return _call_api(
            nexus_api.list_planner_shadow,
            x_api_key=_internal_api_key(), limit=limit,
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(
        description="GET /review-size-stats - finished experiments grouped by changed diff lines "
        "(<=80, 81-200, 201-500, >500) with the share that merged, was blocked by the review "
        "or ended needs_review (#821)",
        structured_output=True,
    )
    def review_size_stats(days: int | None = None) -> dict[str, Any]:
        nexus_api = _api()
        days = nexus_api.REVIEW_SIZE_STATS_DEFAULT_DAYS if days is None else days
        days = _validate_limit(days, minimum=1, maximum=nexus_api.REVIEW_SIZE_STATS_MAX_DAYS)
        return _call_api(
            nexus_api.get_review_size_stats,
            x_api_key=_internal_api_key(), days=days,
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(
        description=(
            "GET /home-gpu/jobs - home-GPU job rows, newest first, with the answer hash "
            "and path only (never the answer text); limit is clamped to 1-200 (#814)."
        ),
        structured_output=True,
    )
    def home_gpu_jobs_list(limit: int | None = None) -> dict[str, Any]:
        nexus_api = _api()
        limit = nexus_api.HOME_GPU_JOBS_DEFAULT_LIMIT if limit is None else limit
        return _call_api(
            nexus_api.list_home_gpu_jobs,
            x_api_key=_internal_api_key(),
            limit=limit,
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(description="GET /experiments/{experiment_id}/logs", structured_output=True)
    def experiment_logs(
        experiment_id: str,
        limit: int | None = None,
        level: str | None = None,
        phase: str | None = None,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        nexus_api = _api()
        limit = nexus_api.EXPERIMENT_LOGS_DEFAULT_LIMIT if limit is None else limit
        limit = _validate_limit(limit, minimum=nexus_api.LIMIT_MIN, maximum=nexus_api.EXPERIMENT_LOGS_MAX_LIMIT)
        return _call_api(
            nexus_api.get_experiment_logs,
            experiment_id=experiment_id,
            x_api_key=_internal_api_key(),
            level=level,
            phase=phase,
            cursor=cursor,
            limit=limit,
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(description="GET /experiments/{experiment_id}/adoption", structured_output=True)
    def experiment_adoption_get(experiment_id: str) -> dict[str, Any]:
        nexus_api = _api()
        return _call_api(
            nexus_api.get_experiment_adoption,
            experiment_id=experiment_id,
            x_api_key=_internal_api_key(),
            service=nexus_api._resolve_experiment_service(),
            adoption_service=nexus_api._resolve_experiment_adoption_service(),
        )

    @mcp.tool(description="GET /experiments/{experiment_id}/public", structured_output=True)
    def experiment_public_get(experiment_id: str) -> dict[str, Any]:
        nexus_api = _api()
        return _call_api(
            nexus_api.get_public_experiment,
            experiment_id=experiment_id,
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(description="GET /activity/public", structured_output=True)
    def activity_public_list() -> dict[str, Any]:
        nexus_api = _api()
        return _call_api(
            nexus_api.list_public_activity,
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(description="GET /activity", structured_output=True)
    def activity_list(
        limit: int | None = None,
        experiment_id: str | None = None,
        mailbox_task_id: str | None = None,
    ) -> dict[str, Any]:
        nexus_api = _api()
        limit = nexus_api.ACTIVITY_DEFAULT_LIMIT if limit is None else limit
        limit = _validate_limit(limit, minimum=nexus_api.LIMIT_MIN, maximum=nexus_api.ACTIVITY_MAX_LIMIT)
        return _call_api(
            nexus_api.list_activity,
            x_api_key=_internal_api_key(),
            limit=limit,
            experiment_id=experiment_id,
            mailbox_task_id=mailbox_task_id,
            service=nexus_api._resolve_experiment_service(),
        )

    @mcp.tool(description="GET /diagnostics/public", structured_output=True)
    def diagnostics_public_get(limit: int | None = None) -> dict[str, Any]:
        nexus_api = _api()
        limit = nexus_api.DIAGNOSTICS_DEFAULT_LIMIT if limit is None else limit
        limit = _validate_limit(limit, minimum=nexus_api.LIMIT_MIN, maximum=nexus_api.DIAGNOSTICS_MAX_LIMIT)
        return _call_api(
            nexus_api.get_public_diagnostics,
            limit=limit,
            service=nexus_api._resolve_experiment_service(),
            mailbox_service=nexus_api._resolve_mailbox_task_service(),
        )

    @mcp.tool(description="GET /operations/catalog", structured_output=True)
    def operations_catalog_get() -> dict[str, Any]:
        nexus_api = _api()
        return _call_api(
            nexus_api.get_operations_catalog,
            x_api_key=_internal_api_key(),
            operations_service=nexus_api._resolve_operations_service(),
        )

    @mcp.tool(description="GET /operations/chains", structured_output=True)
    def operation_chains_list(limit: int | None = None) -> list[dict[str, Any]]:
        nexus_api = _api()
        limit = nexus_api.OPERATION_CHAINS_DEFAULT_LIMIT if limit is None else limit
        limit = _validate_limit(limit, minimum=nexus_api.LIMIT_MIN, maximum=nexus_api.OPERATION_CHAINS_MAX_LIMIT)
        return _call_api(
            nexus_api.list_operation_chains,
            limit=limit,
            x_api_key=_internal_api_key(),
            service=nexus_api._resolve_operation_chain_service(),
        )

    @mcp.tool(description="GET /operations/chains/{request_id}", structured_output=True)
    def operation_chain_get(request_id: str) -> dict[str, Any]:
        nexus_api = _api()
        return _call_api(
            nexus_api.get_operation_chain,
            request_id=request_id,
            x_api_key=_internal_api_key(),
            service=nexus_api._resolve_operation_chain_service(),
        )

    @mcp.tool(description="GET /maintenance/status", structured_output=True)
    def maintenance_status_get() -> dict[str, Any]:
        nexus_api = _api()
        return _call_api(
            nexus_api.get_maintenance_status,
            x_api_key=_internal_api_key(),
            service=nexus_api._resolve_maintenance_service(),
        )

    @mcp.tool(description="GET /maintenance/audit", structured_output=True)
    def maintenance_audit_get() -> dict[str, Any]:
        nexus_api = _api()
        return _call_api(
            nexus_api.get_maintenance_audit,
            x_api_key=_internal_api_key(),
            service=nexus_api._resolve_maintenance_service(),
        )

    @mcp.tool(
        description=(
            "GitHub issues of the Nexus repository with body previews. state is 'open', "
            "'closed' or 'all'; limit 1-200; body_chars 0-5000 (0 omits bodies)."
        ),
        structured_output=True,
    )
    def github_issues(state: str = "open", limit: int = 50, body_chars: int = 300) -> dict[str, Any]:
        return _github_issues(state=state, limit=limit, body_chars=body_chars)

    @mcp.tool(
        description="One GitHub issue of the Nexus repository, including its full body and comments.",
        structured_output=True,
    )
    def github_issue(number: int) -> dict[str, Any]:
        return _github_issue(number)

    @mcp.tool(description="Recent commits of the Nexus repository (git log); limit 1-200.", structured_output=True)
    def git_log(limit: int = 30) -> dict[str, Any]:
        limit = _validate_limit(limit, minimum=1, maximum=200)
        return {"log": _read_command(["git", "log", f"-{limit}", "--format=%h %ad %s", "--date=short"])}

    # Write tools, only with MCP_WRITE_ENABLED=true: each calls
    # _require_write_enabled() first.

    @mcp.tool(
        description=(
            "Pull the latest commits for /agent via git pull --ff-only. "
            "Requires MCP_WRITE_ENABLED=true."
        ),
        structured_output=True,
    )
    async def git_pull() -> dict[str, Any]:
        _require_write_enabled()
        nexus_api = _api()
        executor = nexus_api.get_operations_executor()
        result = await executor.execute("git/pull", {})
        return {"success": result.success, "data": result.data, "error": result.error}

    @mcp.tool(
        description=(
            "Restart a systemd service by name. Allowed names: agent-api, nexus-mailbox, "
            "llama-server, all. Requires MCP_WRITE_ENABLED=true."
        ),
        structured_output=True,
    )
    async def service_restart(service: str) -> dict[str, Any]:
        _require_write_enabled()
        nexus_api = _api()
        executor = nexus_api.get_operations_executor()
        result = await executor.execute("services/restart", {"service": service})
        return {"success": result.success, "data": result.data, "error": result.error}

    @mcp.tool(
        description=(
            "Return the systemd status of all allowed services. "
            "Requires MCP_WRITE_ENABLED=true."
        ),
        structured_output=True,
    )
    async def service_status() -> dict[str, Any]:
        _require_write_enabled()
        nexus_api = _api()
        executor = nexus_api.get_operations_executor()
        result = await executor.execute("services/status", {})
        return {"success": result.success, "data": result.data, "error": result.error}

    @mcp.tool(
        description=(
            "Run the bounded test suite (python -m unittest discover -s tests -q) "
            "with a configurable timeout (default 120 s, max 300 s). "
            "Returns redacted, truncated output. "
            "Requires MCP_WRITE_ENABLED=true."
        ),
        structured_output=True,
    )
    async def run_tests(timeout_seconds: int = 120) -> dict[str, Any]:
        _require_write_enabled()
        import asyncio as _asyncio

        timeout_seconds = max(10, min(timeout_seconds, 300))
        repo_root = os.environ.get("AGENT_FS_ROOT", "/agent")
        return await _asyncio.to_thread(_run_tests_sync, timeout_seconds, repo_root)

    @mcp.tool(
        description=(
            "Create and start a self-improvement experiment with the given goal. "
            "Returns experiment_id immediately; poll experiment_get for status. "
            "Requires MCP_WRITE_ENABLED=true."
        ),
        structured_output=True,
    )
    async def experiment_start(goal: str) -> dict[str, Any]:
        _require_write_enabled()
        import asyncio as _asyncio
        import threading

        nexus_api = _api()
        svc = nexus_api._resolve_experiment_service()
        # create_experiment does SQLite I/O; run it off the event loop thread.
        experiment = await _asyncio.to_thread(svc.create_experiment, goal)

        def _run():
            try:
                svc.run_experiment(experiment.id)
            except Exception:
                pass

        t = threading.Thread(target=_run, daemon=True, name=f"mcp-exp-{experiment.id[:8]}")
        t.start()
        return {"experiment_id": experiment.id, "status": experiment.status}

    @mcp.tool(
        description=(
            "Route a task through the local llama-cpp router and return the decision. "
            "Returns decision, provider, role, and reasoning. "
            "Requires MCP_WRITE_ENABLED=true and a running llama-server."
        ),
        structured_output=True,
    )
    async def router_run(task: str) -> dict[str, Any]:
        _require_write_enabled()
        from modules.llama_router import LlamaRouter

        router = LlamaRouter()
        decision = await router.route(task)
        return {
            "decision": decision.decision,
            "provider": decision.provider,
            "role": decision.role,
            "reasoning": decision.reasoning,
            "confidence": decision.confidence,
        }

    @mcp.tool(
        description=(
            "Execute an arbitrary shell command as the service user with cwd /agent. "
            "Bounded timeout (default 30 s, max 120 s) and output (16 KiB). "
            "Output is redacted. Command and result are audit-logged. "
            "TEMPORARY bootstrap tool — only available when MCP_WRITE_ENABLED=true."
        ),
        structured_output=True,
    )
    async def shell(command: str, timeout_seconds: int = 30) -> dict[str, Any]:
        _require_write_enabled()
        nexus_api = _api()
        executor = nexus_api.get_operations_executor()
        result = await executor.execute(
            "shell", {"command": command, "timeout_seconds": timeout_seconds}
        )
        return {"success": result.success, "data": result.data, "error": result.error}

    subapp = FastAPI()

    @subapp.middleware("http")
    async def require_api_key(request: Request, call_next):
        if request.headers.get("x-api-key") != _internal_api_key():
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
        return await call_next(request)

    mcp_http_app = mcp.streamable_http_app(
        streamable_http_path="/",
        json_response=True,
        stateless_http=True,
        host="0.0.0.0",
    )
    subapp.mount("", mcp_http_app)
    return subapp, mcp.session_manager


def create_mcp_mount() -> NexusMcpMount:
    return NexusMcpMount()
