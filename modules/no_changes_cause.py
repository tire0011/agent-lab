"""#908 (part 1): rule-only cause classification for 'no publishable changes'.

Fixed rules over the stored error text and the experiment's JSONL log events -
no model call. Rules apply in the order of ``CAUSES``; the first match wins.

#912: nothing in ``modules/`` emits a ``final_answer`` event, so in production
the answer and the edit evidence can only come from the worker completion
events' ``stdout`` transcripts (``codex_call_completed``,
``claude_call_completed``, ``vibe_call_completed`` - see the ``*_worker.py``
modules). The edit signals are derived from the worker modules themselves
(``claude_worker``'s tool lists, ``vibe_worker``'s read-only tools, the codex
``file_change`` item type and the local worker's ``local_patch_round``
outcome), so a newly added worker edit tool cannot silently be counted as
``answered_without_edit``; tests/test_no_changes_cause.py keeps the remaining
literals in sync. ``modules/central_logging`` clips ``stdout`` to 4,000
characters, so the workers also persist a bounded ``final_message`` /
``edit_tools`` summary on the call events before clipping, and a clipped
historical transcript is not sufficient evidence for
``answered_without_edit`` (it falls through to ``other``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from modules import claude_worker as _claude_worker
from modules import vibe_worker as _vibe_worker
from modules.checkout_guard import EVENT as OUTSIDE_WORKTREE_EVENT

# Substring of a stored terminal error that marks a "no publishable changes"
# run. #909 (part 2): when the experiment service ends a run with this outcome
# it appends `` no_changes_cause=<cause>`` to the error text and logs one
# ``no_changes_cause`` event, so the weekly review and scripts/no_changes_causes.py
# can read the recorded cause straight from the error without re-classifying.
NO_PUBLISHABLE = "no publishable source/test/documentation changes"
NO_CHANGES_CAUSE_TOKEN = "no_changes_cause="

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


_RECORDED_CAUSE_RE = re.compile(re.escape(NO_CHANGES_CAUSE_TOKEN) + r"([a-z_]+)")


def recorded_cause(error_text: Any) -> str | None:
    """The cause a run recorded in its error text via ``no_changes_cause=`` (#909).

    Returns None when the error carries no (valid) token - e.g. a run from
    before #909 part 2 - so callers can fall back to their own checks instead
    of mistaking an untagged failure for a classified empty-diff end.
    """
    match = _RECORDED_CAUSE_RE.search(str(error_text or ""))
    if match and match.group(1) in CAUSES:
        return match.group(1)
    return None


def has_worker_failure_tokens(error_text: Any) -> bool:
    """Whether the error text names a worker failure, limit or format problem.

    For runs without a recorded ``no_changes_cause`` token: a failed or
    edit-format run whose interrupted checkpoint appended the no-publishable
    text still carries these tokens, so they must not count as empty-diff ends.
    #920: a usage-limit refusal ("You've hit your weekly limit") is a worker
    failure too, so the #753 usage-limit tokens from
    ``coding_provider.is_provider_limit`` count here as well.
    """
    lowered = str(error_text or "").lower()
    if any(
        token in lowered
        for token in _LIMIT_OR_TIMEOUT_TOKENS + _EDIT_FORMAT_TOKENS
    ):
        return True
    # Lazy import: coding_provider pulls in every worker module, and
    # nexus_initiative already imports this module at load time.
    from modules.coding_provider import is_provider_limit

    return is_provider_limit(lowered)


def _csv_tool_names(csv: str) -> set[str]:
    return {tool.strip().lower() for tool in csv.split(",") if tool.strip()}


# Claude's workspace-write file-edit tools, derived from the worker-owned
# set (claude_worker.EDIT_TOOLS) so a newly configured write tool is picked
# up automatically (#912).
_CLAUDE_EDIT_TOOLS = set(_claude_worker.EDIT_TOOLS)
# Vibe's read-only tools (worker-owned). In workspace-write mode the CLI's
# default tool set is enabled, so every journal tool outside this set can
# modify the workspace - a new vibe edit tool is covered without a list edit.
_VIBE_READ_ONLY_TOOLS = frozenset(_csv_tool_names(",".join(_vibe_worker._READ_ONLY_TOOLS)))

_EDIT_TOOLS = _CLAUDE_EDIT_TOOLS | {
    "multiedit", "apply_patch", "edit_file", "write_file", "replace_in_file",
}
_EDIT_EVENTS = {"edit", "file_change", "edit_applied", "patch_applied"}
_START_EVENTS = {
    "implementation_started", "agent_started",
    "codex_call_start", "claude_call_start", "vibe_call_start",
}
# Every worker's failure/timeout event resets the pending answer (#912: the
# workers emit these, e.g. vibe_worker's vibe_call_failed).
_FAILED_EVENTS = {
    "worker_crashed",
    "codex_call_failed",
    "codex_call_timeout",
    "claude_call_failed",
    "claude_call_timeout",
    "vibe_call_failed",
    "mistral_call_failed",
}
# Every worker's success event carries the stdout transcript with the answer
# and the edit evidence (#912: vibe_call_completed was missing here, so
# vibe-dispatched runs always fell through to ``other``).
_COMPLETED_EVENTS = {"codex_call_completed", "claude_call_completed", "vibe_call_completed"}


def _event_text(event: dict) -> str:
    keys = ("event", "message", "exception_type", "exception_message")
    return " ".join(str(event.get(key) or "") for key in keys).lower()


def _record_tool_name(record: dict) -> str:
    """The tool name of one worker transcript record, lowercased.

    The installed vibe 3.x journal puts the tool name of an ``effect`` entry
    in ``detail.toolName``; claude ``tool_use`` blocks and generic tool
    records carry it at the top level (#912).
    """
    for key in ("tool_name", "tool", "name"):
        value = record.get(key)
        if isinstance(value, str) and value:
            return value.lower()
    detail = record.get("detail")
    if isinstance(detail, dict):
        for key in ("toolName", "tool_name", "name"):
            value = detail.get(key)
            if isinstance(value, str) and value:
                return value.lower()
    return ""


def _is_edit_tool_name(name: str) -> bool:
    """Is a vibe journal tool name edit-capable?

    Workspace-write mode enables the CLI's default tool set, so every tool
    outside the worker-owned read-only set can modify the workspace (#912).
    """
    return bool(name) and (name in _EDIT_TOOLS or name not in _VIBE_READ_ONLY_TOOLS)


def _is_edit(event: dict) -> bool:
    tool = _record_tool_name(event)
    return tool in _EDIT_TOOLS or (
        str(event.get("event") or "") in _EDIT_EVENTS
        or (event.get("event") == "local_patch_round" and event.get("outcome") == "applied")
    )


def _worker_records(stdout: str) -> Iterator[dict]:
    records = 0
    for line in stdout.splitlines():
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(record, dict):
            records += 1
            yield record
    if records:
        return
    # Not a JSONL stream: claude's non-stream ``--output-format json`` prints
    # one result object, possibly pretty-printed over several lines (#912).
    try:
        whole = json.loads(stdout)
    except (ValueError, RecursionError):
        return
    if isinstance(whole, dict):
        yield whole
    elif isinstance(whole, list):
        for item in whole:
            if isinstance(item, dict):
                yield item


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
        elif kind == "message" and record.get("role") == "assistant":
            # vibe 3.x streaming journal: the last assistant text is the answer.
            content = record.get("content")
            if isinstance(content, list):
                # Only string text parts: a null/odd part must not abort the
                # whole report with a TypeError (#912).
                text = "".join(
                    part["text"]
                    for part in content
                    if isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                )
                if text.strip():
                    codex_message = text
                    answer = text
            elif isinstance(content, str) and content.strip():
                answer = content
        elif kind in ("effect", "tool_use", "tool_call"):
            # vibe 3.x journal effect (tool name in detail.toolName) / generic
            # tool records: edit evidence.
            if kind == "effect":
                edited |= _is_edit_tool_name(_record_tool_name(record))
            else:
                edited |= _is_edit(record)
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
    # Whether the answer / edit evidence survived intact: modules/central_logging
    # clips stdout to 4,000 chars and flags the entry ``truncated``, and clipping
    # can drop the final answer or the edit evidence. A clipped historical
    # transcript is insufficient evidence for answered_without_edit (#912); the
    # workers persist a bounded final_message/edit_tools summary on the call
    # events before clipping, which counts as complete evidence for future runs.
    answer_complete = False
    edits_complete = False
    for event in events:
        name = str(event.get("event") or "")
        if name in _START_EVENTS:
            answer, edited = None, False
            answer_complete = edits_complete = False
        elif name in _FAILED_EVENTS:
            answer = None
            answer_complete = False
        elif name == "final_answer" and isinstance(event.get("answer"), str):
            answer = event["answer"]
            answer_complete = edits_complete = True
        elif name in _COMPLETED_EVENTS:
            answer, worker_edited = _worker_completion(event)
            edited |= worker_edited
            clipped = bool(event.get("truncated"))
            answer_complete = not clipped
            edits_complete = not clipped
            final_message = event.get("final_message")
            if isinstance(final_message, str) and final_message.strip():
                answer = final_message
                answer_complete = True
            edit_tools = event.get("edit_tools")
            if isinstance(edit_tools, str):
                edited |= any(
                    _is_edit_tool_name(tool.strip().lower())
                    for tool in edit_tools.split(",")
                    if tool.strip()
                )
                edits_complete = True
        edited |= _is_edit(event)
    if answer is not None:
        if any(token in answer.lower() for token in _ALREADY_ON_MAIN_TOKENS):
            return ALREADY_ON_MAIN
        if not edited and answer_complete and edits_complete:
            return ANSWERED_WITHOUT_EDIT
    return OTHER
