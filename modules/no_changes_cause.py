"""#908 (part 1): rule-only cause classification for 'no publishable changes'.

Fixed rules over the stored error text and the experiment's JSONL log events -
no model call. Rules apply in the order of ``CAUSES``; the first match wins.
"""

from __future__ import annotations

from typing import Any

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

# modules.checkout_guard records this event when an agent edits the deployed checkout.
_OUTSIDE_WORKTREE_EVENT = "agent_wrote_outside_worktree"

# Error-text substrings meaning the run was cut short by a limit, quota or
# budget rather than by the work itself.
_LIMIT_OR_TIMEOUT_TOKENS = ("http_402", "http_429", "timed out", "step limit", "budget")
_EDIT_FORMAT_TOKENS = ("editformaterror", "patch rejected")
_ALREADY_ON_MAIN_TOKENS = ("already", "nothing to change")
_EDIT_EVENT_TOKENS = ("edit", "tool_call", "apply", "write")  # event names counting as a tool edit


def _event_text(event: dict[str, Any]) -> str:
    keys = ("event", "message", "exception_type", "exception_message")
    return " ".join(str(event.get(key) or "") for key in keys).lower()


def _final_answer(events: list[dict[str, Any]]) -> str:
    # The agent's final answer: the newest non-empty log message, lowercased.
    for event in reversed(events):
        message = str(event.get("message") or "")
        if message:
            return message.lower()
    return ""


def _has_tool_edit(events: list[dict[str, Any]]) -> bool:
    for event in events:
        name = str(event.get("event") or "").lower()
        if any(token in name for token in _EDIT_EVENT_TOKENS):
            return True
        if event.get("tool") or event.get("tool_name"):
            return True
    return False


def classify(error_text: str, events: list[dict]) -> str:
    """Return exactly one cause for a 'no publishable changes' failure."""
    if any(str(e.get("event") or "") == _OUTSIDE_WORKTREE_EVENT for e in events):
        return OUTSIDE_WORKTREE
    error = (error_text or "").lower()
    if any(token in error for token in _LIMIT_OR_TIMEOUT_TOKENS):
        return LIMIT_OR_TIMEOUT
    event_text = " ".join(_event_text(e) for e in events)
    if any(token in error or token in event_text for token in _EDIT_FORMAT_TOKENS):
        return EDIT_FORMAT
    if any(token in _final_answer(events) for token in _ALREADY_ON_MAIN_TOKENS):
        return ALREADY_ON_MAIN
    if not _has_tool_edit(events):
        return ANSWERED_WITHOUT_EDIT
    return OTHER
