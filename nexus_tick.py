#!/usr/bin/env python3
"""Nexus initiative tick - decide and start one piece of Nexus's own work.

Runs on a timer, looks at Nexus's own state, picks the single most useful
next step, records why, and hands it to the existing pipeline. Services are
built as ``api.py`` builds them.
"""

from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from modules import github_authorization
from modules.logging_config import configure_logging
from modules.nexus_initiative import NexusInitiativeService
from modules.nexus_task_store import NexusTaskStore
from modules.run_store import DEFAULT_DB_PATH

configure_logging()
logger = logging.getLogger("nexus_tick")

_ISSUE_LIMIT = 100

# The exploring planner (#384) reads code and calls tools; bound it.
_PLANNER_TIMEOUT_SECONDS = 900
_PLANNER_STALL_SECONDS = 300

# Things worth telling Claude about, collected during one tick (#365).
_events: list[str] = []
# How often the stall sweep (#400) runs while the tick waits for its experiment.
_STALL_SWEEP_INTERVAL_SECONDS = 5 * 60


def _service_diagnostics() -> dict:
    url = os.environ.get(
        "NEXUS_DIAGNOSTICS_URL", "http://127.0.0.1:8000/diagnostics/public"
    )
    with urllib.request.urlopen(url, timeout=10) as response:  # noqa: S310 - fixed/operator URL
        return json.loads(response.read().decode("utf-8"))


_REVERIFY_URL_ENV = "NEXUS_REVERIFY_URL"
_DEFAULT_REVERIFY_URL = "http://127.0.0.1:8000/internal/reverify-parked"


def _launch_parked_reverification() -> None:
    """Hand parked re-verification to the API service; never wait for it (#766).

    The short timeout bounds only the hand-off itself. The API answers 202 at
    once and runs the attempt in its own background thread.
    """
    key = os.environ.get("AGENT_API_KEY")
    if not key:
        return
    # Configurable like NEXUS_DIAGNOSTICS_URL and NEXUS_MCP_URL; plain HTTP
    # only, because the endpoint is the loopback uvicorn behind nginx.
    url = urllib.parse.urlsplit(os.environ.get(_REVERIFY_URL_ENV) or _DEFAULT_REVERIFY_URL)
    if url.scheme != "http" or not url.hostname:
        raise RuntimeError(f"{_REVERIFY_URL_ENV} must be an http:// URL")
    connection = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=2)
    try:
        connection.request("POST", url.path or "/", headers={"x-api-key": key})
        with connection.getresponse() as response:
            if response.status != 202:
                raise RuntimeError(f"re-verification hand-off returned HTTP {response.status}")
    finally:
        connection.close()


def _restart_stale_service() -> None:
    from modules.task_finalization import TaskFinalizationCoordinator

    TaskFinalizationCoordinator._restart_services(
        TaskFinalizationCoordinator._restart_service_names()
    )


def _checkout_revision(repo_root: str) -> str:
    """Read the revision of the checkout executing this initiative tick."""
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    return proc.stdout.strip()


def _main_commit_date(repo_root: str) -> str:
    """Read the date of the newest commit on the local ``origin/main`` ref."""
    proc = subprocess.run(
        ["git", "log", "-1", "--format=%cI", "origin/main"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    return proc.stdout.strip()


def _list_open_issues(repo_root: str) -> list[dict]:
    """The open GitHub issue backlog available to Nexus (no label gate).

    The budget and the one-at-a-time gate are the safety boundary; pull
    requests are excluded and linked issues are filtered before dispatch.
    """
    try:
        proc = subprocess.run(
            [
                "gh", "issue", "list",
                "--state", "open",
                "--limit", str(_ISSUE_LIMIT),
                # ``author`` decides whether the content-hash check applies
                # (trusted authors may edit their issue after approval).
                # createdAt and comments: own proposals release themselves after
                # a wait unless the owner said stop (#683).
                "--json", "number,title,body,labels,author,createdAt,comments",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("issue lookup failed: %s", exc)
        return []
    if proc.returncode != 0:
        logger.warning("issue lookup failed: %s", proc.stderr.strip()[:400])
        return []
    try:
        return json.loads(proc.stdout or "[]")
    except json.JSONDecodeError:
        logger.warning("issue lookup returned unparsable JSON")
        return []


def _gh(repo_root: str, argv: list[str]) -> None:
    """Run one ``gh`` write for the planning step; raise on failure."""
    proc = subprocess.run(
        ["gh", *argv], cwd=repo_root, capture_output=True, text=True, timeout=60, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:400] or f"gh exited {proc.returncode}")


def _comment_on_issue(repo_root: str, number: int, text: str) -> None:
    _gh(repo_root, ["issue", "comment", str(number), "--body", text])


def _open_proposal(repo_root: str, title: str, body: str) -> None:
    from modules.nexus_planner import PROPOSAL_LABEL

    # The label exists in the repository; the VM's gh has no `label` command.
    footer = "\n\n---\nSuggested by the Nexus planning step. Remove the `proposal` label to let Nexus work on it."
    _gh(repo_root, ["issue", "create", "--title", title, "--body", body + footer, "--label", PROPOSAL_LABEL])
    _events.append(f"New proposal issue: {title}")


_EU_RESULT_FILES = ("results/DISCOVERY.md", "results/OPPORTUNITIES.md")


_EU_ARTIFACT = "european-open-ai-opportunities"


_EU_ISSUES_READ = 12
# 800 characters hid that a project wanted benchmarks first (2026-12-28, #1339).
_EU_ISSUE_CHARS = 4000


def _eu_flat(text: object, limit: int) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else f"{flat[:limit]} [cut, {len(flat) - limit} more characters]"


def _eu_issue_text(api, repo: str, number: int) -> str:
    """One candidate as its people wrote it. Word lists called a TPU bug
    solvable and missed claimed issues (2026-12-23), so the planner reads it."""
    issue = json.loads(api(f"repos/{repo}/issues/{number}"))
    if issue.get("state") != "open":
        return ""
    comments = json.loads(api(f"repos/{repo}/issues/{number}/comments?per_page=100")) if issue.get("comments") else []
    lines = [
        f"### {repo}#{number}: {issue.get('title')}",
        f"opened {str(issue.get('created_at'))[:10]}, last change {str(issue.get('updated_at'))[:10]}, "
        f"assigned: {', '.join(a['login'] for a in issue.get('assignees') or []) or 'nobody'}, "
        f"{len(comments)} comment(s)",
        _eu_flat(issue.get("body"), _EU_ISSUE_CHARS),
    ]
    lines += [f"- {c['user']['login']} ({c.get('author_association')}, {str(c.get('created_at'))[:10]}): "
              + _eu_flat(c.get("body"), 500) for c in comments[-3:]]
    return "\n".join(lines)


def _eu_issue_texts(api, reviewed: list[dict]) -> str:
    order = {"solvable": 0, "unclear": 1}
    chosen = sorted((c for c in reviewed if (c.get("solvability") or {}).get("status") in order),
                    key=lambda c: order[c["solvability"]["status"]])[:_EU_ISSUES_READ]
    texts = []
    for card in chosen:
        try:
            texts.append(_eu_issue_text(api, card["repository"], int(card["issue_number"])))
        except Exception as exc:  # noqa: BLE001 - the other candidates still count
            logger.warning("EU candidate %s#%s unreadable: %s", card.get("repository"), card.get("issue_number"), exc)
    return "\n\n".join(t for t in texts if t)


def _read_eu_wide_report(repo_root: str) -> str:
    """The weekly report over all European projects (owner 2026-12-23). It is
    only published as a workflow artifact, never committed."""
    import io
    import zipfile

    from modules.nexus_planner import EU_RESEARCH_REPO

    def api(path: str) -> bytes:
        proc = subprocess.run(["gh", "api", path], cwd=repo_root, capture_output=True, timeout=60, check=False)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip()[:300])
        return proc.stdout

    base = f"repos/{EU_RESEARCH_REPO}/actions/artifacts"
    listed = json.loads(api(f"{base}?name={_EU_ARTIFACT}&per_page=20"))["artifacts"]
    # Pull requests upload the same artifact; only main's report counts.
    fresh = [a for a in listed if not a["expired"] and (a.get("workflow_run") or {}).get("head_branch") == "main"]
    if not fresh:
        raise RuntimeError("no current artifact")
    newest = max(fresh, key=lambda a: a["created_at"])
    with zipfile.ZipFile(io.BytesIO(api(f"{base}/{int(newest['id'])}/zip"))) as archive:
        reviewed = json.loads(archive.read("opportunities.json")).get("all_reviewed") or []
        report = archive.read("OPPORTUNITIES.md").decode("utf-8", "replace")
    texts = _eu_issue_texts(api, reviewed)
    return (f"## Issue texts, all European projects ({newest['created_at'][:10]})\n{texts or '(none readable)'}"
            f"\n\n## Report\n{report[:3000]}")


def _read_eu_candidates(repo_root: str) -> str:
    """The latest ai-research-graph results (owner 2026-12-16), public raw files."""
    from modules.nexus_planner import EU_RESEARCH_REPO

    parts = []
    try:
        parts.append(_read_eu_wide_report(repo_root))
    except Exception as exc:  # noqa: BLE001 - the committed results still help
        logger.warning("EU report over all projects unavailable: %s", exc)
    for path in _EU_RESULT_FILES:
        url = f"https://raw.githubusercontent.com/{EU_RESEARCH_REPO}/main/{path}"
        with urllib.request.urlopen(url, timeout=20) as response:  # noqa: S310 - fixed URL
            parts.append(f"## {path}\n" + response.read(20000).decode("utf-8", "replace"))
    return "\n\n".join(parts)


def _eu_repo_runner(db_path: str, repo_root: str):
    """EU steps run in a checkout beside the database, outside /agent, with the
    same provider rotation as experiments."""
    from modules.eu_repo_runner import EuRepoRunner
    from modules.rotating_worker import RotatingWorker

    return EuRepoRunner(str(Path(db_path).resolve().parent / "repos"), RotatingWorker(db_path, repo_root))


def _external_issue_runner(db_path: str):
    """Issues of other projects: no network for the coding agent, so it can send
    nothing. Tests run on GitHub; Azure reviews, as it only sees text."""
    from modules.codex_worker import CodexWorker
    from modules.external_check import ExternalCheck
    from modules.external_issue_runner import ExternalIssueRunner
    from modules.nexus_reviewer import _run_azure

    root = str(Path(db_path).resolve().parent / "repos")
    return ExternalIssueRunner(
        root, CodexWorker(db_path=db_path, offline=True),
        checker=ExternalCheck(str(Path(db_path).resolve().parent)),
        review=lambda prompt: _run_azure(prompt, root, db_path, phase="external_review"),
    )


def _open_part_issue(repo_root: str, title: str, body: str) -> int | None:
    """A part of a split issue (#626): no proposal label, it is ready to work on."""
    proc = subprocess.run(
        ["gh", "issue", "create", "--title", title, "--body", body],
        cwd=repo_root, capture_output=True, text=True, timeout=60, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:400] or f"gh exited {proc.returncode}")
    match = re.search(r"/issues/(\d+)", proc.stdout or "")
    _events.append(f"New part issue: {title}")
    return int(match.group(1)) if match else None


def _release_proposal(repo_root: str, number: int, text: str) -> None:
    from modules.nexus_planner import PROPOSAL_LABEL

    _gh(repo_root, ["issue", "edit", str(number), "--remove-label", PROPOSAL_LABEL])
    _gh(repo_root, ["issue", "comment", str(number), "--body", text])
    _events.append(f"Released own proposal #{number}")


def _split_note_writer(issue_number: int, body: str, findings: str) -> str | None:
    """#827: the free local model's 'simpler design' note before a split.

    Best effort: a failed call returns None and the split runs without it.
    """
    from modules.review_trend import simpler_design_note

    return simpler_design_note(issue_number, body, findings)


def _close_issue(repo_root: str, number: int, text: str) -> None:
    # The VM's gh has no `issue close --comment`: comment first, then close.
    _gh(repo_root, ["issue", "comment", str(number), "--body", text])
    _gh(repo_root, ["issue", "close", str(number)])
    _events.append(f"Closed issue #{number}: {text[:300]}")


def _list_open_pull_requests(repo_root: str) -> list[dict]:
    proc = subprocess.run(
        ["gh", "pr", "list", "--state", "open", "--limit", "200", "--json", "number,headRefName,body"],
        cwd=repo_root, capture_output=True, text=True, timeout=60, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:400] or f"gh exited {proc.returncode}")
    return list(json.loads(proc.stdout or "[]"))


def _close_stale_pull_request(repo_root: str, pr: int, issue: int, text: str, split: bool = False) -> bool:
    """Close *pr* of a *split* issue, or after confirming *issue* is closed; ``False`` otherwise."""
    if not split:
        proc = subprocess.run(
            ["gh", "issue", "view", str(issue), "--json", "state"],
            cwd=repo_root, capture_output=True, text=True, timeout=60, check=False,
        )
        if proc.returncode != 0 or str(json.loads(proc.stdout or "{}").get("state")).upper() != "CLOSED":
            return False
    # Like issues: comment first, then close; the branch is not deleted.
    _gh(repo_root, ["pr", "comment", str(pr), "--body", text])
    _gh(repo_root, ["pr", "close", str(pr)])
    _events.append(f"Closed PR #{pr}: issue #{issue} is {'split' if split else 'closed'}")
    return True


def _count_open_proposals(repo_root: str) -> int:
    """All open proposals; the issue list itself stops at ``_ISSUE_LIMIT``."""
    from modules.nexus_planner import PROPOSAL_LABEL

    proc = subprocess.run(
        ["gh", "issue", "list", "--state", "open", "--label", PROPOSAL_LABEL,
         "--limit", "1000", "--json", "number"],
        cwd=repo_root, capture_output=True, text=True, timeout=60, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:400] or f"gh exited {proc.returncode}")
    return len(json.loads(proc.stdout or "[]"))


def _owner_decisions(repo_root: str, days: int = 30, limit: int = 15) -> list[dict[str, str]]:
    """Proposals the owner closed lately, with the closing comment as the reason.

    A rejected proposal keeps its label; its last comment says why. The
    planner sees these so it does not suggest the same thing again.
    """
    from modules.nexus_planner import PROPOSAL_LABEL

    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    proc = subprocess.run(
        ["gh", "api", f"repos/{{owner}}/{{repo}}/issues?state=closed&labels={PROPOSAL_LABEL}"
         f"&since={since}&per_page={limit}"],
        cwd=repo_root, capture_output=True, text=True, timeout=60, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:400] or f"gh exited {proc.returncode}")
    decisions = []
    for issue in json.loads(proc.stdout or "[]")[:limit]:
        if issue.get("state_reason") == "completed":
            decisions.append({"title": str(issue.get("title") or ""), "reason": "implemented"})
            continue
        comments = subprocess.run(
            ["gh", "api", f"repos/{{owner}}/{{repo}}/issues/{issue['number']}/comments?per_page=100"],
            cwd=repo_root, capture_output=True, text=True, timeout=60, check=False,
        )
        bodies = json.loads(comments.stdout or "[]") if comments.returncode == 0 else []
        # Only comments whose API-verified author is a trusted actor count as
        # the owner's decision; comment text itself is never trusted.
        trusted_bodies = [
            c for c in bodies
            if isinstance(c, dict) and github_authorization.classify_comment(c).trusted
        ]
        reason = str(trusted_bodies[-1].get("body") or "") if trusted_bodies else ""
        reason = reason.split("\n---\n", 1)[0]
        decisions.append({
            "title": str(issue.get("title") or ""),
            "reason": " ".join(reason.split())[:400] or f"closed ({issue.get('state_reason') or 'no reason'})",
        })
    return decisions


def _explore_with_claude(repo_root: str, prompt: str, db_path: str | None = None) -> str:
    """Plan as a read-only Claude agent with the Nexus MCP read tools (#384).

    #1140: db_path falls back to the persistent default so the ClaudeWorker
    always enforces the persisted provider cooldown - a None db_path would
    bypass the cooldown lookup and persistence in modules/claude_worker.py
    (the 89 rejected calls on 2026-12-15/16).
    """
    import tempfile

    from modules.claude_worker import ClaudeWorker
    from modules.nexus_mcp_tools import READ_ONLY_TOOLS, WRITE_TOOLS

    db_path = db_path or DEFAULT_DB_PATH
    key = os.environ.get("AGENT_API_KEY", "")
    if not key:
        raise RuntimeError("AGENT_API_KEY is not set")
    config = {"mcpServers": {"nexus": {
        "type": "http",
        "url": os.environ.get("NEXUS_MCP_URL", "http://127.0.0.1:8000/mcp/"),
        "headers": {"x-api-key": key},
    }}}
    allowed = ",".join(f"mcp__nexus__{name}" for name in READ_ONLY_TOOLS)
    # Not pre-approved is already denied; naming the write tools makes it explicit.
    denied = ",".join(f"mcp__nexus__{name}" for name in WRITE_TOOLS)
    with tempfile.NamedTemporaryFile("w", suffix=".json") as handle:
        json.dump(config, handle)
        handle.flush()
        result = ClaudeWorker(db_path=db_path).run(
            task=prompt,
            working_dir=repo_root,
            sandbox="read-only",
            timeout_seconds=_PLANNER_TIMEOUT_SECONDS,
            stall_seconds=_PLANNER_STALL_SECONDS,
            phase="planning",
            extra_args=[
                "--mcp-config", handle.name,
                "--allowedTools", allowed,
                "--disallowedTools", denied,
            ],
        )
    if not result.success:
        raise RuntimeError(result.error or "claude planning failed")
    return result.final_message or ""


def _planner(repo_root: str, db_path: str | None = None):
    """Plan as an exploring agent; a single Azure call is the fallback (#337, #354, #384).

    #1140: db_path falls back to the persistent default so every planning
    invocation (including the _explore_with_claude path) enforces the persisted
    provider cooldown instead of bypassing it with None.
    """
    import asyncio

    from modules.nexus_reviewer import _run_azure
    from modules.nexus_planner import IssuePlanner

    db_path = db_path or DEFAULT_DB_PATH

    def complete(prompt: str) -> str:
        # Free registry models first (#552), Azure only when none answers.
        from modules import model_registry

        free = model_registry.chat_first(prompt, role="planning", max_cost="free", max_tokens=2000)
        if free.success:
            return free.content
        return _run_azure(prompt, repo_root, db_path, phase="planning", max_tokens=2000)

    from modules.llama_cpp_client import LlamaCppClient, json_schema_response_format
    from modules.local_model_rates import LocalModelRates

    def shadow(prompt: str, timeout: float, allowed: set[int]) -> tuple[str, object]:
        # #796: the same rate-based timeout T that the monitor joins on bounds
        # this request, so the request can never outlive the monitor.
        client = LlamaCppClient(timeout=timeout, stream=False)
        response = asyncio.run(client.chat_completion(
            [{"role": "user", "content": prompt}], max_tokens=120,
            response_format=json_schema_response_format(
                "planner_shadow",
                # #798: the enum pins the answer to the allowed issue numbers
                # and maxLength caps the reason, so the wire schema rejects
                # anything else before the monitor ever has to.
                {"type": "object", "properties": {
                    "issue": {"type": "integer", "enum": sorted(allowed)},
                    "reason": {"type": "string", "maxLength": 160}},
                 "required": ["issue", "reason"], "additionalProperties": False},
            ),
        ))
        timings = response.get("timings")
        cached = timings.get("cache_n") if isinstance(timings, dict) else None
        return str(response["choices"][0]["message"]["content"]), cached

    return IssuePlanner(
        complete, explore=lambda prompt: _explore_with_claude(repo_root, prompt, db_path),
        shadow=shadow,
        # The shadow timeout is computed from the rates measured for the model
        # the shadow client sends (#642, #796).
        rates=LocalModelRates(model=LlamaCppClient().model),
        db_path=db_path,
    )


def _build_service(args) -> NexusInitiativeService:
    from modules.experiment_adoption_service import ExperimentAdoptionService
    from modules.experiment_service import ExperimentService
    from modules.nexus_controller_service import NexusControllerService
    from modules.operations_registry import OperationsRegistry
    from modules.task_orchestrator import NexusTaskOrchestrator

    experiment_service = ExperimentService(db_path=args.db_path)
    from modules.nexus_reviewer import default_reviewer

    adoption_service = ExperimentAdoptionService(
        experiment_service=experiment_service, reviewer=default_reviewer(args.db_path),
    )
    controller = None
    if not args.integration_only:
        registry = OperationsRegistry(experiment_service=experiment_service)
        controller = NexusControllerService(
            orchestrator=NexusTaskOrchestrator(
                operations_registry=registry,
                experiment_service=experiment_service,
            )
        )
    # The local API owns its configured repository and database. A tick run
    # pointed at an alternate checkout or database must not trigger it.
    use_api_reverification = (
        controller is not None
        and Path(args.db_path).resolve() == Path(DEFAULT_DB_PATH).resolve()
        and Path(args.repo_root).resolve() == Path(__file__).resolve().parent
    )
    return NexusInitiativeService(
        db_path=args.db_path,
        experiment_service=experiment_service,
        adoption_service=adoption_service,
        controller=controller,
        issue_lister=(lambda: _list_open_issues(args.repo_root)) if controller else None,
        reverification_launcher=_launch_parked_reverification if use_api_reverification else None,
        planner=_planner(args.repo_root, args.db_path) if controller else None,
        issue_commenter=lambda number, text: _comment_on_issue(args.repo_root, number, text),
        proposal_creator=lambda title, body: _open_proposal(args.repo_root, title, body),
        eu_candidate_reader=lambda: _read_eu_candidates(args.repo_root),
        external_issue_runner=_external_issue_runner(args.db_path) if controller else None,
        eu_repo_runner=_eu_repo_runner(args.db_path, args.repo_root) if controller else None,
        issue_creator=lambda title, body: _open_part_issue(args.repo_root, title, body),
        issue_closer=lambda number, text: _close_issue(args.repo_root, number, text),
        proposal_releaser=lambda number, text: _release_proposal(args.repo_root, number, text),
        pr_lister=lambda: _list_open_pull_requests(args.repo_root),
        stale_pr_closer=lambda pr, issue, text, split: _close_stale_pull_request(
            args.repo_root, pr, issue, text, split),
        proposal_counter=lambda: _count_open_proposals(args.repo_root),
        decision_lister=lambda: _owner_decisions(args.repo_root),
        diagnostics_client=_service_diagnostics,
        checkout_revision=lambda: _checkout_revision(args.repo_root),
        main_commit_date=lambda: _main_commit_date(args.repo_root),
        restart_hook=_restart_stale_service,
        daily_budget=args.daily_budget,
        split_note_writer=_split_note_writer,
    )


def _reconcile_stale_claims(db_path: str) -> None:
    """Release controller claims whose worker stopped heartbeating (#162).

    The API only reconciles at startup, so the timer is where a dead worker is
    noticed. Never resumes work and never fails the tick.
    """
    store = None
    try:
        store = NexusTaskStore(db_path=db_path)
        released = store.reconcile_stale_heartbeats()
        for session in released:
            logger.warning(
                "released stale claim: session=%s worker=%s status=%s",
                session.id, session.worker_id, session.status,
            )
    except Exception as exc:  # noqa: BLE001 - reaping must not break a tick
        logger.warning("could not reconcile stale controller claims: %s", exc)
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:  # noqa: BLE001
                pass


def _recover_interrupted_local_drafts(db_path: str, repo_root: str) -> None:
    """Reap local drafts whose owner process died mid-run (#815).

    A tick killed between claim and finalize would otherwise leave a permanent
    ``running`` row (blocking the single-flight slot) and a leaked worktree.
    Never fails the tick.
    """
    try:
        from modules import local_draft

        reaped = local_draft.recover_interrupted_drafts(db_path, repo_root=repo_root)
        for entry in reaped:
            logger.warning(
                "reaped interrupted local draft: issue #%s @ %s",
                entry["issue"], str(entry["main_sha"])[:12],
            )
    except Exception as exc:  # noqa: BLE001 - reaping must not break a tick
        logger.warning("could not recover interrupted local drafts: %s", exc)


def _issue_state(repo_root: str, number: int) -> str | None:
    """One GitHub read: the state of issue *number* (``open``/``closed``), or ``None``.

    ``None`` means unknown (no gh, no auth, unparsable answer); callers must
    treat it as "not known closed", never as closed.
    """
    try:
        proc = subprocess.run(
            ["gh", "issue", "view", str(number), "--json", "state"],
            cwd=repo_root, capture_output=True, text=True, timeout=60, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        state = str(json.loads(proc.stdout or "{}").get("state") or "").strip().lower()
    except json.JSONDecodeError:
        return None
    return state if state in {"open", "closed"} else None


# #928: marker key of the one comment posted on the issue of a resumed run,
# and the comment text itself. The marker makes the post idempotent: a tick
# that runs again never posts it twice.
RESUME_COMMENT_TEXT = "resumed after restart, no new paid start"


def _resume_marker(experiment_id: str) -> str:
    return f"<!-- nexus-resumed-after-restart:{experiment_id} -->"


def _issue_comment_has_marker(repo_root: str, number: int, marker: str) -> bool:
    """Read GitHub's comment list or raise if absence cannot be confirmed."""
    proc = subprocess.run(
        ["gh", "issue", "view", str(number), "--json", "comments"],
        cwd=repo_root, capture_output=True, text=True, timeout=60, check=True,
    )
    response = json.loads(proc.stdout)
    comments = response.get("comments") if isinstance(response, dict) else None
    if not isinstance(comments, list) or any(
        not isinstance(comment, dict) or not isinstance(comment.get("body"), str)
        for comment in comments
    ):
        raise ValueError("unexpected GitHub issue comments response")
    return any(marker in comment["body"] for comment in comments)


def _report_resumes(experiment_service, repo_root: str) -> None:
    """Drain saved verdicts. The tick lock serializes marker checks and posts."""
    from modules.experiment_service import STATUS_SUCCEEDED
    from modules.run_store import insert_activity

    conn = experiment_service._conn
    with experiment_service._lock:
        reports = conn.execute(
            "SELECT id, resume_finished_at, resume_finished_status, resume_issues_json "
            "FROM experiments WHERE resume_finished_at IS NOT NULL "
            "AND COALESCE(resume_comments_delivered, 0)=0 ORDER BY resume_finished_at, id"
        ).fetchall()
    for report in reports:
        experiment_id = report["id"]
        status = report["resume_finished_status"]
        outcome = "passed" if status == STATUS_SUCCEEDED else "failed"
        try:
            with experiment_service._lock, conn:
                conn.execute("BEGIN IMMEDIATE")
                exists = conn.execute(
                    "SELECT 1 FROM activity_log WHERE entity_type='experiment' "
                    "AND entity_id=? AND event='experiment_resumed' LIMIT 1",
                    (experiment_id,),
                ).fetchone()
                if exists is None:
                    insert_activity(
                        conn, timestamp=report["resume_finished_at"], entity_type="experiment",
                        entity_id=experiment_id, event="experiment_resumed",
                        to_status=status, message=f"outcome={outcome}",
                    )
            marker = _resume_marker(experiment_id)
            for number in json.loads(report["resume_issues_json"]):
                if not _issue_comment_has_marker(repo_root, number, marker):
                    _comment_on_issue(
                        repo_root, number,
                        f"{marker}\n{RESUME_COMMENT_TEXT}\n\n"
                        f"Experiment `{experiment_id[:8]}` resume outcome: {outcome}.",
                    )
            with experiment_service._lock, conn:
                conn.execute(
                    "UPDATE experiments SET resume_comments_delivered=1 WHERE id=?",
                    (experiment_id,),
                )
        except Exception as exc:  # noqa: BLE001 - next tick retries the durable report
            logger.warning("resume report for %s could not be delivered: %s", experiment_id, exc)


def _resume_before_planning(service):
    """Run after the initiative gates and ahead of all controller dispatch."""
    from modules.experiment_service.resume import resume_interrupted
    from modules.nexus_initiative import InitiativeDecision

    experiment_service = service.experiment_service
    if experiment_service is not None:
        now = datetime.now(timezone.utc)
        try:
            resumed_id = resume_interrupted(experiment_service, now, repository=service._repository)
        except Exception:  # noqa: BLE001 - a claim may already be durable
            logger.exception("could not finish an interrupted experiment resume")
            return InitiativeDecision("error", detail="interrupted experiment resume failed")
        if resumed_id is not None:
            with experiment_service._lock:
                row = experiment_service._conn.execute(
                    "SELECT resume_issues_json FROM experiments WHERE id=?", (resumed_id,),
                ).fetchone()
            service.resumed_issue_numbers.update(json.loads(row["resume_issues_json"]))
            # A capability continuation can itself dispatch a new experiment.
            # Give this resume priority, then let ordinary planning see other issues.
            return None

    if service.resumed_issue_numbers:
        return None
    if service.controller is not None:
        continuation = service.resume_blocked_capability()
        if continuation.decision in {"dispatched", "busy", "error"}:
            return continuation
    return None


def _retire_parked_experiments(service, issue_state_reader) -> None:
    """Retire parked needs_review experiments whose issues are all closed (#897).

    Runs from every tick next to the worktree retention pass: one cached
    GitHub issue-state read per experiment at most, never for running
    experiments. Never fails the tick.
    """
    experiment_service = getattr(service, "experiment_service", None)
    if experiment_service is None or not hasattr(experiment_service, "retire_orphaned_needs_review"):
        return
    try:
        result = experiment_service.retire_orphaned_needs_review(
            issue_state_reader=issue_state_reader
        )
    except Exception as exc:  # noqa: BLE001 - retirement must not break a tick
        logger.warning("could not retire parked experiments: %s", exc)
        return
    for experiment_id in result.retired:
        logger.info(
            "retired parked experiment %s (%d GitHub issue read(s) this pass)",
            experiment_id[:8], result.issue_reads,
        )
    for experiment_id in getattr(result, "worktrees_removed_on_retry", ()):
        logger.info("removed leftover worktree of retired experiment %s", experiment_id[:8])
    for experiment_id, reason in result.errors.items():
        logger.warning(
            "could not remove worktree of retired experiment %s: %s", experiment_id[:8], reason
        )


def _cleanup_expired_worktrees(service) -> None:
    """Remove worktrees of terminal experiments past their retention (#376).

    The API only cleans up at startup; the tick is what keeps a long-running
    deployment from filling its disk. Never fails the tick.
    """
    experiment_service = getattr(service, "experiment_service", None)
    if experiment_service is None:
        return
    try:
        result = experiment_service.cleanup_expired_worktrees()
        if result.removed:
            logger.info("removed %d expired experiment worktree(s)", len(result.removed))
        for experiment_id, reason in result.errors.items():
            logger.warning("could not remove worktree of experiment %s: %s", experiment_id, reason)
    except Exception as exc:  # noqa: BLE001 - cleanup must not break a tick
        logger.warning("could not clean up expired experiment worktrees: %s", exc)


def _outlook(db_path: str, repo_root: str) -> None:
    """Every 14 days a look outward (owner rule). Never fails the tick."""
    try:
        from modules import outlook

        line = outlook.run(db_path, repo_root, lambda title, body: _open_proposal(repo_root, title, body),
                           open_task=lambda title, body: _open_part_issue(repo_root, title, body))
    except Exception as exc:  # noqa: BLE001 - the outlook must not break a tick
        logger.warning("outlook failed: %s", exc)
        return
    if line:
        logger.info("%s", line)
        _events.append(line)


# The production database path, deliberately independent of AGENT_DB_PATH:
# modules/run_store derives DEFAULT_DB_PATH from that variable, so a test that
# overrides AGENT_DB_PATH to a temporary database would otherwise pass a guard
# built on DEFAULT_DB_PATH and trigger a real weekly review (#1130 review).
PRODUCTION_DB_PATH = "/var/lib/nexus/agent.db"


def _weekly_review(db_path: str, repo_root: str) -> None:
    """Weekly open review by one of Nexus's AIs (owner rule). Never fails the tick."""
    try:
        # Only a tick on the production database may start a review: it spends a
        # real model call and opens an issue. A tick pointed at ``:memory:`` or any
        # other database - a test, a measurement on a snapshot - must never trigger
        # one. tests/conftest.py sets NEXUS_WEEKLY_REVIEW=0, but a direct
        # ``python -m unittest`` run does not load conftest.py, and on a fresh
        # database the review is always due (#1130).
        #
        # The guard sits inside the try block on purpose: a Path.resolve()
        # failure (e.g. a symlink loop on the db path) must skip the optional
        # review, not abort the tick (#1130 review).
        if db_path == ":memory:" or Path(db_path).resolve() != Path(PRODUCTION_DB_PATH).resolve():
            logger.info("weekly review skipped: %s is not the production database", db_path)
            return
        from modules import weekly_review

        line = weekly_review.run(db_path, repo_root,
                                 lambda title, body: _open_proposal(repo_root, title, body))
    except Exception as exc:  # noqa: BLE001 - the review must not break a tick
        logger.warning("weekly review failed: %s", exc)
        return
    if line:
        logger.info("%s", line)
        _events.append(line)


def _update_clis(db_path: str) -> None:
    """Weekly coding-agent CLI update (owner rule). Never fails the tick."""
    try:
        from modules.cli_updates import update_all

        summary = update_all(db_path)
    except Exception as exc:  # noqa: BLE001 - maintenance must not break a tick
        logger.warning("CLI update failed: %s", exc)
        return
    if summary:
        logger.info("%s", summary)
        _events.append(summary)


def _prune_old_logs(repo_root: str, db_path: str) -> None:
    """Experiment logs after 14 days, Vibe sessions after 7 (owner rule). Never fails the tick."""
    try:
        from modules.log_retention import prune_all

        line = prune_all(repo_root, db_path)
    except Exception as exc:  # noqa: BLE001 - cleanup must not break a tick
        logger.warning("log retention failed: %s", exc)
        return
    if line:
        logger.info("%s", line)


def _prune_test_tmp() -> None:
    """Remove old per-run TMPDIRs of verification test runs. Never fails the tick."""
    try:
        from modules.verification_env import prune_test_tmp

        removed = prune_test_tmp()
        if removed:
            logger.info("removed %d old test temp director(ies)", removed)
    except Exception as exc:  # noqa: BLE001 - cleanup must not break a tick
        logger.warning("could not prune test temp directories: %s", exc)


def _health_check(db_path: str) -> str | None:
    """Host checks (disk, memory, /tmp); a blocking problem's text, else ``None``.
    Owner messages go to ``_events``. Never fails the tick.
    ``NEXUS_HEALTH_CHECK=0`` turns it off (test runs set it: the check would
    look at, and clean, the test machine's own temp dir)."""
    if os.environ.get("NEXUS_HEALTH_CHECK", "1").strip().lower() in {"0", "false", "off", "no"}:
        return None
    try:
        from modules import host_health
        from modules.verification_env import prune_test_tmp

        result = host_health.run(
            db_path, cleanups=[prune_test_tmp, host_health.clean_own_tmp],
        )
    except Exception as exc:  # noqa: BLE001 - a broken check must not stop Nexus
        logger.warning("health check failed: %s", exc)
        return None
    for problem in result.problems:
        logger.warning("health: %s", problem.detail)
    _events.extend(result.messages)
    blocking = result.blocking
    return "; ".join(p.detail for p in blocking) if blocking else None


def _sweep_stalled_experiments(service) -> None:
    """Fail experiments that logged nothing past their phase limit (#400).

    A hung worker otherwise holds the issue, the daily budget and this tick's
    wait until a restart. Never fails the tick.
    """
    experiment_service = getattr(service, "experiment_service", None)
    if experiment_service is None:
        return
    try:
        stalled = experiment_service.sweep_stalled_experiments()
    except Exception as exc:  # noqa: BLE001 - the sweep must not break a tick
        logger.warning("could not sweep stalled experiments: %s", exc)
        return
    # The notification picks them up through _finished_badly.
    for experiment_id in stalled:
        logger.warning("experiment %s stalled and was marked failed", experiment_id)


def _wait_for_experiments(service=None) -> None:
    """Keep the process alive until the work it started has ended (#358).

    Experiments, adoptions, local drafts (#815), function-fill probe cases
    (#1344), the pre-review probe (#1313), the two-pass pre-review (#1412)
    and the speed probe (#1168) run in daemon threads; the oneshot unit would
    otherwise kill them on exit.
    """
    from modules import prereview_probe_scheduler, prereview_two_pass_scheduler, speed_probe_scheduler
    from modules.experiment_adoption_service import ADOPTION_THREAD_PREFIX
    from modules.function_fill_probe_scheduler import PROBE_THREAD_PREFIX
    from modules.local_draft import DRAFT_THREAD_PREFIX
    from modules.nexus_controller_service import EXPERIMENT_THREAD_PREFIX

    # A thread can start the next one - a controller session that resumes
    # after a rejected experiment starts a new one (#388) - so look again
    # until none is left.
    while True:
        pending = [
            thread for thread in threading.enumerate()
            if thread.is_alive() and thread.name.startswith(
                (EXPERIMENT_THREAD_PREFIX, ADOPTION_THREAD_PREFIX, DRAFT_THREAD_PREFIX,
                 PROBE_THREAD_PREFIX, prereview_probe_scheduler.THREAD_NAME,
                 prereview_two_pass_scheduler.THREAD_NAME,
                 speed_probe_scheduler.THREAD_NAME)
            )
        ]
        if not pending:
            return
        for thread in pending:
            logger.info("waiting for %s to finish", thread.name)
            # Wake up now and then: the experiment this tick waits for may be
            # the one whose worker hangs (#400).
            while thread.is_alive():
                thread.join(timeout=_STALL_SWEEP_INTERVAL_SECONDS)
                if thread.is_alive() and service is not None:
                    _sweep_stalled_experiments(service)


def _shadow_replay(repo_root: str, db_path: str) -> None:
    """One local shadow replay of a merged paid experiment (#637), best effort.

    Runs after this tick's own work has ended, only when the local
    llama-server is reachable and idle; free resources only, it never touches
    main, a branch or GitHub. A failure never fails the tick.
    """
    from modules import local_shadow_replay

    try:
        outcome = local_shadow_replay.replay_next(repo_root=repo_root, db_path=db_path)
    except Exception as exc:  # noqa: BLE001 - the replay never owns the tick
        logger.warning("local shadow replay failed: %s", exc)
        return
    if outcome["ran"]:
        row = outcome["replay"] or {}
        logger.info(
            "local shadow replay of %s (%s): %s, %s/%s tests passed",
            outcome["experiment_id"], row.get("prompt_variant"), row.get("status"),
            row.get("tests_passed"), row.get("tests_total"),
        )
    else:
        logger.info("no local shadow replay: %s", outcome["reason"])


def _finished_badly(db_path: str, since: str) -> list[str]:
    """Experiments and adoptions that ended without success since *since*."""
    found: list[str] = []
    try:
        db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return found
    try:
        for exp_id, status, goal, error in db.execute(
            "SELECT id, status, goal, error FROM experiments "
            "WHERE ended_at >= ? AND status != 'succeeded'",
            (since,),
        ):
            lines = str(goal or "").strip().splitlines()
            title = lines[0][:100] if lines else ""
            found.append(f"Experiment {exp_id[:8]} ({title}) ended {status}: {str(error or '')[:300]}")
        for exp_id, status, reason in db.execute(
            "SELECT experiment_id, status, reason FROM experiment_adoptions "
            "WHERE updated_at >= ? AND status IN ('failed', 'needs_review')",
            (since,),
        ):
            found.append(f"Adoption of experiment {exp_id[:8]} ended {status}: {str(reason or '')[:300]}")
    except sqlite3.Error as exc:
        logger.warning("notify: could not read outcomes: %s", exc)
    finally:
        db.close()
    return found


# Nexus stood still for 17 hours after #506 and every tick only said "idle"
# (#521). After this long without starting work, the owner hears about it,
# at most once a day.
_STALL_ALARM_HOURS = 6
_STALL_ALARM_REPEAT_HOURS = 24
_STALL_ALARM = "stall_alarm"
# Decisions that explain a quiet stretch on their own.
_EXPECTED_QUIET = ("busy", "budget_exhausted", "paused")


def _stall_alarm(db_path: str, now: datetime | None = None) -> str | None:
    """A message when Nexus has started no work for a long time, else ``None``.

    Records the alarm in the initiative log so it is sent once a day.
    """
    now = now or datetime.now(timezone.utc)
    try:
        db = sqlite3.connect(db_path, timeout=30)
    except sqlite3.Error:
        return None
    try:
        rows = db.execute(
            "SELECT created_at, decision, detail FROM nexus_initiative_log ORDER BY created_at"
        ).fetchall()
        if not rows:
            return None
        dispatched = [r[0] for r in rows if r[1] == "dispatched"]
        since = dispatched[-1] if dispatched else rows[0][0]
        window = [r for r in rows if r[0] > since and r[1] != _STALL_ALARM]
        quiet_for = now - datetime.fromisoformat(since)
        if quiet_for < timedelta(hours=_STALL_ALARM_HOURS):
            return None
        if window and window[-1][1] in _EXPECTED_QUIET:
            return None
        alarms = [r[0] for r in rows if r[1] == _STALL_ALARM and r[0] > since]
        if alarms and now - datetime.fromisoformat(alarms[-1]) < timedelta(hours=_STALL_ALARM_REPEAT_HOURS):
            return None
        counts: dict[str, int] = {}
        for _created, decision, _detail in window:
            counts[decision] = counts.get(decision, 0) + 1
        seen = ", ".join(f"{d} x{n}" for d, n in sorted(counts.items(), key=lambda kv: -kv[1]))
        examples = list(dict.fromkeys(
            str(detail)[:150] for _c, decision, detail in reversed(window)
            if detail and decision != "idle"
        ))[:3]
        message = (
            f"Nexus has started no work for {int(quiet_for.total_seconds() // 3600)}h "
            f"(decisions since: {seen or 'none'})"
            + (f"; e.g. {' | '.join(examples)}" if examples else "")
        )
        with db:
            db.execute(
                "INSERT INTO nexus_initiative_log (tick_id, created_at, decision, detail) "
                "VALUES (?, ?, ?, ?)",
                (f"stall-{now.isoformat()}", now.isoformat(), _STALL_ALARM, message[:1000]),
            )
        return message
    except (sqlite3.Error, ValueError, TypeError) as exc:
        logger.warning("stall alarm: %s", exc)
        return None
    finally:
        db.close()


def _notify(repo_root: str, messages: list[str]) -> None:
    """Comment on the watched notification PR so Claude wakes up (#365).

    ``NEXUS_NOTIFY_PR`` is ``owner/repo#number``; unset means no notifications.
    Best effort: a failed comment must not fail the tick.
    """
    target = os.environ.get("NEXUS_NOTIFY_PR", "").strip()
    if not target or not messages or "#" not in target:
        return
    repo, number = target.rsplit("#", 1)
    body = "Nexus:\n\n" + "\n".join(f"- {m}" for m in messages)
    try:
        _gh(repo_root, ["pr", "comment", number, "--repo", repo, "--body", body])
    except Exception as exc:  # noqa: BLE001
        logger.warning("notify: comment failed: %s", exc)


def _guard_main_with_store(db_path: str, repo_root: str, runner=subprocess.run) -> str | None:
    """Run the main guard with the tick's run-store connection.

    Passing the connection lets ``guard_main`` revisit pending main-CI rerun
    rows every tick (#1033) and claim reruns for newly red Nexus tips (#1034).
    The connection is opened directly and only the guard's table is ensured.
    """
    from modules.main_ci_rerun import ensure_schema
    from modules.main_guard import guard_main

    conn = sqlite3.connect(db_path, timeout=5)
    try:
        ensure_schema(conn)
        return guard_main(repo_root, runner=runner, conn=conn)
    finally:
        conn.close()


def _record_tick_start(db_path: str, started_at: datetime) -> None:
    """Keep and log the maximum interval ending in the last three days."""
    if db_path == ":memory:":
        return
    try:
        conn = sqlite3.connect(db_path, timeout=1)
        try:
            with conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS initiative_tick_starts "
                    "(started_at REAL PRIMARY KEY, gap_seconds REAL)"
                )
                current = started_at.timestamp()
                previous = conn.execute(
                    "SELECT MAX(started_at) FROM initiative_tick_starts WHERE started_at < ?",
                    (current,),
                ).fetchone()[0]
                gap = current - previous if previous is not None else None
                conn.execute("INSERT OR IGNORE INTO initiative_tick_starts VALUES (?, ?)",
                             (current, gap))
                conn.execute("DELETE FROM initiative_tick_starts WHERE started_at < ?",
                             (current - timedelta(days=3).total_seconds(),))
                maximum = conn.execute(
                    "SELECT MAX(gap_seconds) FROM initiative_tick_starts"
                ).fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.warning("could not record initiative tick start: %s", exc)
        return
    if gap is None:
        logger.info("initiative tick start recorded; waiting for the next start to measure cadence")
    else:
        logger.log(
            logging.WARNING if gap >= 20 * 60 else logging.INFO,
            "initiative tick start gap %.1fs; maximum over the last 72h %.1fs (target <1200s)",
            gap, maximum,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--repo-root", default="/agent")
    parser.add_argument("--daily-budget", type=int, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would be started without starting it",
    )
    parser.add_argument(
        "--integration-only",
        action="store_true",
        help="only drain unintegrated verified work; never start new work "
             "(no LLM controller is constructed)",
    )
    args = parser.parse_args(argv)
    if args.dry_run or args.db_path == ":memory:":
        return _run_tick(args)

    # Keep overlapping ticks out of the resume, reporting and dispatch sequence.
    # The kernel releases this lock if a tick exits between any of those steps.
    db = Path(args.db_path).resolve()
    db.parent.mkdir(parents=True, exist_ok=True)
    with db.with_name(f"{db.name}.tick.lock").open("a") as tick_lock:
        try:
            fcntl.flock(tick_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info("another initiative tick holds the database tick lock")
            return 0
        return _run_tick(args)


def _run_tick(args: argparse.Namespace) -> int:
    tick_start = datetime.now(timezone.utc)
    started_at = tick_start.isoformat()
    _events.clear()
    decision = None

    # --dry-run reports what would happen and changes nothing, reaping
    # included.
    if not args.dry_run:
        if not args.integration_only:
            _record_tick_start(args.db_path, tick_start)
        _reconcile_stale_claims(args.db_path)
        _recover_interrupted_local_drafts(args.db_path, args.repo_root)
        reverted = _guard_main_with_store(args.db_path, args.repo_root)
        if reverted:
            logger.warning("main guard: %s", reverted)
            _events.append(reverted)
        unhealthy = _health_check(args.db_path)
        if unhealthy:
            logger.warning("host unhealthy, no new work this tick: %s", unhealthy)
            _notify(args.repo_root, list(_events))
            return 0

    service = _build_service(args)
    try:
        if not args.dry_run:
            if not args.integration_only:
                service.before_planning = lambda: _resume_before_planning(service)
                if isinstance(service, NexusInitiativeService):
                    from modules.experiment_service.resume import recover_abandoned_resumes

                    service.resumed_issue_numbers = recover_abandoned_resumes(
                        service.experiment_service, tick_start,
                    )
            # Before the busy check, so a hung experiment does not block this tick.
            _sweep_stalled_experiments(service)

        for entry in service.abandoned_work():
            logger.warning(
                "abandoned rows left in a running state: %s x%s",
                entry["table"], entry["count"],
            )

        if args.dry_run:
            busy = service.busy_reason()
            if busy:
                logger.info("would do nothing: %s", busy)
                return 0
            candidates = service.candidates(record_skips=False)
            if not candidates:
                logger.info("would do nothing: no actionable work")
                return 0
            chosen = candidates[0]
            logger.info(
                "would start [%s] %s - %s (%d candidate(s) total)",
                chosen.kind, chosen.ref, chosen.reason, len(candidates),
            )
            return 0

        decision = service.tick()
        if decision.acted and decision.candidate is not None:
            logger.info(
                "started [%s] %s - %s",
                decision.candidate.kind, decision.candidate.ref, decision.candidate.reason,
            )
        else:
            logger.info("no work started (%s): %s", decision.decision, decision.detail)
        return 0 if decision.decision != "error" else 1
    finally:
        if not args.dry_run:
            if not args.integration_only and isinstance(service, NexusInitiativeService):
                try:
                    _report_resumes(service.experiment_service, args.repo_root)
                except sqlite3.Error:
                    logger.exception("could not read pending resume reports")
            from modules import nexus_status_issue

            nexus_status_issue.update_for(service, args.repo_root)
        _wait_for_experiments(None if args.dry_run else service)
        if not args.dry_run:
            # Before the retention pass: a retired parked experiment loses its
            # worktree immediately instead of after the retention window (#897).
            _retire_parked_experiments(
                service, lambda number: _issue_state(args.repo_root, number)
            )
            _cleanup_expired_worktrees(service)
            _prune_test_tmp()
            _prune_old_logs(args.repo_root, args.db_path)
            _update_clis(args.db_path)
            if not args.integration_only:
                _weekly_review(args.db_path, args.repo_root)
                _outlook(args.db_path, args.repo_root)
            if not args.integration_only:
                _shadow_replay(args.repo_root, args.db_path)
        service.close()
        if not args.dry_run:
            if decision is not None and decision.decision == "error":
                _events.append(f"Tick error: {str(decision.detail or '')[:300]}")
            stalled = _stall_alarm(args.db_path)
            _notify(
                args.repo_root,
                _events + _finished_badly(args.db_path, started_at) + ([stalled] if stalled else []),
            )


if __name__ == "__main__":
    sys.exit(main())
