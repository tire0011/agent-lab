"""#908 (part 1): rule-only cause classification for 'no publishable changes'.

Fixed rules over the stored error text and the experiment's JSONL log events -
no model call. Rules apply in the order of ``CAUSES``; the first match wins.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

from modules.checkout_guard import EVENT as OUTSIDE_WORKTREE_EVENT

OUTSIDE_WORKTREE = "outside_worktree"
LIMIT_OR_TIMEOUT = "limit_or_timeout"
EDIT_FORMAT = "edit_format"
ALREADY_ON_MAIN = "already_on_main"
ANSWERED_WITHOUT_EDIT = "answered_without_edit"
OTHER = "other"

CAUSES = (
    OUTSIDE_WORKTREE,
    LIMIT_OR_TIMEOUT,
    EDIT_FORMAT,
    ALREADY_ON_MAIN,
    ANSWERED_WITHOUT_EDIT,
    OTHER,
)

_LIMIT_OR_TIMEOUT_TOKENS = ("http_402", "http_429", "timed out", "step limit", "budget")
_EDIT_FORMAT_TOKENS = ("editformaterror", "patch rejected", "patch_rejected")
_ALREADY_ON_MAIN_TOKENS = ("already", "nothing to change")
_EDIT_TOOLS = {"edit", "multiedit", "write", "apply_patch", "edit_file", "write_file", "replace_in_file"}
_EDIT_EVENTS = {"edit", "file_change", "edit_applied", "patch_applied"}
_START_EVENTS = {"implementation_started", "agent_started", "codex_call_start", "claude_call_start"}
_FAILED_EVENTS = {"worker_crashed", "codex_call_failed", "claude_call_failed"}
_COMPLETED_EVENTS = {"codex_call_completed", "claude_call_completed"}


def _event_text(event: dict) -> str:
    keys = ("event", "message", "exception_type", "exception_message")
    return " ".join(str(event.get(key) or "") for key in keys).lower()


def _is_edit(event: dict) -> bool:
    tool = str(event.get("tool_name") or event.get("tool") or event.get("name") or "").lower()
    return tool in _EDIT_TOOLS or (
        str(event.get("event") or "") in _EDIT_EVENTS
        or (event.get("event") == "local_patch_round" and event.get("outcome") == "applied")
    )


def _worker_records(stdout: str) -> Iterator[dict]:
    for line in stdout.splitlines():
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(record, dict):
            yield record


def _worker_completion(event: dict) -> tuple[str | None, bool]:
    """Recover the answer and edit evidence from the stored worker transcript."""
    answer = None
    codex_message = ""
    edited = False
    for record in _worker_records(str(event.get("stdout") or "")):
        kind = record.get("type")
        if kind in ("item.started", "item.completed"):
            item = record.get("item")
            if isinstance(item, dict):
                edited |= item.get("type") == "file_change"
                if kind == "item.completed" and item.get("type") == "agent_message":
                    codex_message = str(item.get("text") or "")
        elif kind in ("turn.started", "turn.failed"):
            answer = None
            codex_message = ""
        elif kind == "turn.completed":
            answer = codex_message
        elif kind == "assistant":
            message = record.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), list):
                edited |= any(
                    isinstance(block, dict) and block.get("type") == "tool_use" and _is_edit(block)
                    for block in message["content"]
                )
        elif kind == "result" and not record.get("is_error"):
            answer = str(record.get("result") or "")
    return answer, edited


def classify(error_text: str, events: list[dict]) -> str:
    """Return exactly one cause for a 'no publishable changes' failure."""
    if any(e.get("event") == OUTSIDE_WORKTREE_EVENT for e in events):
        return OUTSIDE_WORKTREE
    error = error_text.lower()
    event_text = " ".join(_event_text(e) for e in events)
    # Routine telemetry such as local_prompt_budget reports allocations.
    failure_text = " ".join(
        _event_text(e) for e in events if e.get("level") in ("WARNING", "ERROR", "CRITICAL")
    )
    if any(token in error or token in failure_text for token in _LIMIT_OR_TIMEOUT_TOKENS):
        return LIMIT_OR_TIMEOUT
    if any(token in error or token in event_text for token in _EDIT_FORMAT_TOKENS) or any(
        e.get("event") == "local_patch_round" and e.get("outcome") == "edit_format" for e in events
    ):
        return EDIT_FORMAT

    answer = None
    edited = False
    for event in events:
        name = str(event.get("event") or "")
        if name in _START_EVENTS:
            answer, edited = None, False
        elif name in _FAILED_EVENTS:
            answer = None
        elif name == "final_answer" and isinstance(event.get("answer"), str):
            answer = event["answer"]
        elif name in _COMPLETED_EVENTS:
            answer, worker_edited = _worker_completion(event)
            edited |= worker_edited
        edited |= _is_edit(event)
    if answer is not None:
        if any(token in answer.lower() for token in _ALREADY_ON_MAIN_TOKENS):
            return ALREADY_ON_MAIN
        if not edited:
            return ANSWERED_WITHOUT_EDIT
    return OTHER
