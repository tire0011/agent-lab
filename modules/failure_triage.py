"""#871 (part 1 of #727): deterministic failure signatures and grouping.

``signature`` reduces a failure tail (the trailing lines of a traceback or
pytest summary) to one stable string - exception type plus the first message
line, with numbers, absolute paths, hex ids and durations normalised - so the
same failure maps to the same signature across runs, hosts and test ids.
``group_failures`` buckets ``{test_id: tail}`` pairs by signature, largest
group first. Pure functions only: no DB, no model, no wiring into
verification (later parts of #727 wire it in).
"""

from __future__ import annotations

import re
from typing import TypedDict

UNKNOWN_SIGNATURE = "unknown"

# ``ExceptionType[: message]``, the type possibly dotted; only the last
# segment is kept so asyncio.TimeoutError and TimeoutError share a signature.
_EXC_LINE_RE = re.compile(r"^([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?::\s*(.*))?$")
# pytest traceback lines carry a leading "E "; summary lines look like
# "FAILED <node> - <exception line>". Both are unwrapped while scanning.
_PYTEST_E_RE = re.compile(r"^E\s+(.*)$")
_PYTEST_SUMMARY_RE = re.compile(r"^(?:FAILED|ERROR)\s+\S+\s+-\s+(.*)$")
# A type counts as an exception when it is a known builtin or its last
# segment ends in one of these suffixes; anything else is garbage.
_KNOWN_EXCEPTIONS = frozenset(
    {"BaseException", "SystemExit", "KeyboardInterrupt", "GeneratorExit", "StopIteration"})
_EXCEPTION_SUFFIXES = ("Error", "Exception", "Warning", "Exit", "Interrupt",
                       "Timeout", "Failure", "Iteration", "Abort")
# Normalisation order matters: paths first (they contain digits/dots), then
# durations (they end in digits), then hex ids, then plain numbers.
_ABS_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|/)(?:[\w.\-]+[\\/])+[\w.\-]*")
_DURATION_RE = re.compile(r"\b(?:\d+(?:\.\d+)?(?:ns|µs|us|ms|min|h|s|m))+\b")
_HEX_PREFIX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_BARE_HEX_RE = re.compile(r"\b(?=\w*[a-fA-F])(?=\w*\d)[0-9a-fA-F]{8,}\b")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def _is_exception_type(name: str) -> bool:
    last = name.split(".")[-1]
    return last in _KNOWN_EXCEPTIONS or last.endswith(_EXCEPTION_SUFFIXES)


def _normalize_message(message: str) -> str:
    text = _ABS_PATH_RE.sub("<path>", message)
    text = _DURATION_RE.sub("<duration>", text)
    text = _HEX_PREFIX_RE.sub("<hex>", text)
    text = _BARE_HEX_RE.sub("<hex>", text)
    text = _NUMBER_RE.sub("<n>", text)
    return " ".join(text.split())


def _candidates(line: str):
    stripped = line.strip()
    if not stripped:
        return
    yield stripped
    for pattern in (_PYTEST_E_RE, _PYTEST_SUMMARY_RE):
        match = pattern.match(stripped)
        if match:
            yield match.group(1).strip()


def signature(tail: str) -> str:
    """Reduce a failure tail to ``ExceptionType: normalised message``.

    The last exception-looking line wins (a pytest ``FAILED ...`` summary may
    follow the traceback). Empty or garbage tails yield UNKNOWN_SIGNATURE.
    """
    for line in reversed(tail.splitlines()):
        for candidate in _candidates(line):
            match = _EXC_LINE_RE.match(candidate)
            if match and _is_exception_type(match.group(1)):
                exc_type = match.group(1).split(".")[-1]
                message = _normalize_message(match.group(2) or "")
                return f"{exc_type}: {message}" if message else exc_type
    return UNKNOWN_SIGNATURE


class FailureGroup(TypedDict):
    signature: str
    test_ids: list[str]
    count: int


def group_failures(tails: dict[str, str]) -> list[FailureGroup]:
    """Group ``{test_id: tail}`` by signature: count descending, then signature.

    ``test_ids`` are sorted within a group, so the same input always yields
    the same output regardless of dict ordering.
    """
    by_signature: dict[str, list[str]] = {}
    for test_id, tail in tails.items():
        by_signature.setdefault(signature(tail), []).append(test_id)
    groups = [FailureGroup(signature=sig, test_ids=sorted(ids), count=len(ids))
              for sig, ids in by_signature.items()]
    groups.sort(key=lambda group: (-group["count"], group["signature"]))
    return groups
