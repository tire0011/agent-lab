"""#871 (part 1 of #727): deterministic failure signatures and grouping.

``signature`` reduces a failure tail (the trailing lines of a traceback or
pytest summary) to one stable string - exception type plus the first message
line, with numbers, absolute paths, hex ids and durations normalised - so the
same failure maps to the same signature across runs, hosts and test ids.
``group_failures`` buckets ``{test_id: tail}`` pairs by signature, largest
group first.

#872 (part 2 of #727): rule-first triage labels. ``triage`` labels each group
``host_blocker`` / ``experiment_fault`` / ``unclear``. A group of at least
``HOST_BLOCKER_MIN_TESTS`` tests whose test files neither are changed nor
import a changed module is ``host_blocker`` by rule alone, with no model call
(a repeated host-level blocker like #770 then costs no paid start). Every
other group is labelled by the local llama-server with a JSON-schema answer;
when the model is unavailable, too slow, or answers malformed or off-schema
JSON, the label falls back to ``unclear``.

#873 (part 3 of #727): wired into the fail-closed timing check in
``modules/experiment_service/service_parts/verification.py`` - confirmed
host failures are grouped and labelled here, stored through
``run_store.replace_failure_triage`` and summarised (top groups) in the
needs_review reason.
"""

from __future__ import annotations

import ast
import asyncio
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, TypedDict

from modules import timing_check
from modules.llama_cpp_client import (
    LlamaCppClient,
    LlamaCppClientError,
    extract_json,
    json_schema_response_format,
)
from modules.local_model_rates import LocalModelRates
from modules.redaction import redact_credentials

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


# --- #872 (part 2 of #727): triage labels -----------------------------------

LABEL_HOST_BLOCKER = "host_blocker"
LABEL_EXPERIMENT_FAULT = "experiment_fault"
LABEL_UNCLEAR = "unclear"
LABELS = (LABEL_HOST_BLOCKER, LABEL_EXPERIMENT_FAULT, LABEL_UNCLEAR)

# A group at least this large whose tests all miss the change is host-level.
HOST_BLOCKER_MIN_TESTS = 10
# The model answer is one small JSON object; never ask for more than this.
MAX_LABEL_TOKENS = 120
# Below this many affordable output tokens a {label, why} answer is hopeless,
# so the model is not called at all (local_too_slow).
MIN_LABEL_TOKENS = 24
# Fallback call timeout when the client does not expose one.
TRIAGE_TIMEOUT = 120.0
# Same shares as the local worker's time budget (#642): 80% of the timeout,
# at most half of that reserved for generation.
TIME_BUDGET_FRACTION = 0.8
MAX_GENERATION_TIME_SHARE = 0.5
# How many redacted sample tails go into the prompt.
SAMPLE_TAILS = 2


class TriageGroup(FailureGroup, total=False):
    """A :class:`FailureGroup` that also carries the raw tails to sample.

    ``group_failures`` output can be passed to :func:`triage` as is; adding
    ``tails`` (the ``{test_id: tail}`` mapping the group was built from) lets
    the model path quote redacted sample tails.
    """

    tails: dict[str, str]


class TriageResult(TypedDict):
    signature: str
    label: str
    why: str


_TRIAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(LABELS)},
        "why": {"type": "string"},
    },
    "required": ["label", "why"],
    "additionalProperties": False,
}
TRIAGE_RESPONSE_FORMAT: dict[str, Any] = json_schema_response_format(
    "failure_triage_label", _TRIAGE_SCHEMA
)

_TRIAGE_SYSTEM = (
    "You are Nexus's failure-triage assistant. You label one group of identical "
    "test failures from a verification run: host_blocker (the host or environment "
    "broke these tests, the change under test is unrelated), experiment_fault "
    "(the change under test likely broke them), or unclear. Answer only with the "
    "JSON object the response schema requires."
)


def _changed_module_names(changed_files: Iterable[str]) -> set[str]:
    """Dotted module names of the changed Python files (timing_check's mapping)."""
    names: set[str] = set()
    for path in changed_files:
        names |= timing_check._module_names(str(path))
    return names


def _resolved_imports(test_path: str, repo: Path) -> set[str] | None:
    """Absolute dotted names the test file imports; ``None`` when unknown.

    Relative imports are resolved against the test file's own package. A
    missing or unparseable file, or a relative import reaching beyond the
    repository top level, leaves the dependency set unknown (``None``), which
    callers treat as touching the change.
    """
    try:
        tree = ast.parse((repo / test_path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeError):
        return None
    package = PurePosixPath(test_path).parent.parts
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if node.level > len(package):
                    return None  # beyond the top level: unresolvable
                base = package[: len(package) - (node.level - 1)]
                prefix = ".".join(base)
            else:
                prefix = ""
            module = node.module or ""
            full = f"{prefix}.{module}" if prefix and module else (prefix or module)
            if full:
                found.add(full)
                found.update(f"{full}.{alias.name}" for alias in node.names)
    return found


def _test_touches_change(
    test_path: str,
    changed_modules: set[str],
    changed_paths: set[str],
    repo: Path,
) -> bool:
    """Whether one test file is changed or imports a changed module.

    Unknown dependencies (unreadable file, unresolvable relative import)
    count as touching, so the rule can only fire when every test file's
    imports were actually seen.
    """
    if test_path in changed_paths:
        return True
    names = _resolved_imports(test_path, repo)
    if names is None:
        return True
    return any(
        name == module or name.startswith(module + ".")
        for name in names for module in changed_modules
    )


def _group_touches_change(
    group: FailureGroup,
    changed_modules: set[str],
    changed_paths: set[str],
    repo: Path,
) -> bool:
    return any(
        _test_touches_change(test_id.split("::", 1)[0], changed_modules, changed_paths, repo)
        for test_id in group["test_ids"]
    )


def _build_prompt(group: FailureGroup, changed_files: list[str]) -> str:
    """The model prompt: signature, redacted sample tails, changed files.

    Every tail is redacted *before* the prompt is assembled, so no intermediate
    string holds a credential.
    """
    tails = group.get("tails") or {}  # type: ignore[typeddict-item]
    samples = [
        redact_credentials(str(tails[test_id]))
        for test_id in group["test_ids"] if test_id in tails
    ][:SAMPLE_TAILS]
    lines = [
        "Label this group of identical test failures from a verification run.",
        f"Signature: {redact_credentials(str(group['signature']))}",
        f"Tests in the group: {group['count']}",
        "Changed files in the run:",
    ]
    lines.extend(f"- {redact_credentials(path)}" for path in changed_files)
    if not changed_files:
        lines.append("- (none)")
    lines.append("Sample failure tails (credentials redacted):")
    if samples:
        lines.extend(f"--- sample tail ---\n{sample}" for sample in samples)
    else:
        lines.append("(no tails recorded)")
    lines.append(
        'Reply with only {"label": "host_blocker"|"experiment_fault"|"unclear", '
        '"why": "one sentence"}.'
    )
    return "\n".join(lines)


def _client_timeout(client: Any) -> float:
    timeout = getattr(client, "timeout", None)
    if (isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
            and math.isfinite(timeout) and timeout > 0):
        return float(timeout)
    return TRIAGE_TIMEOUT


def _output_token_budget(timeout: float, rates: tuple[float | None, float | None]) -> int:
    """At most ``MAX_LABEL_TOKENS``, cut to what the measured rates afford.

    The budget comes from the measured local rates (the same shares as the
    worker's time budget, #642): the generation reservation is capped at
    ``MAX_GENERATION_TIME_SHARE`` of the call's time. Without a measured
    generation rate the full cap is used and the client timeout guards the call.
    """
    _prompt_rate, generation_rate = rates
    if (isinstance(generation_rate, (int, float)) and not isinstance(generation_rate, bool)
            and math.isfinite(generation_rate) and generation_rate > 0):
        seconds = timeout * TIME_BUDGET_FRACTION
        generation_seconds = min(
            MAX_LABEL_TOKENS / generation_rate, seconds * MAX_GENERATION_TIME_SHARE
        )
        return min(MAX_LABEL_TOKENS, int(generation_seconds * generation_rate))
    return MAX_LABEL_TOKENS


def _parse_label_answer(text: Any) -> tuple[str, str] | None:
    """``(label, why)`` of a schema-valid answer, else ``None`` (malformed or
    off-schema: wrong keys, label outside the enum, missing/empty why)."""
    try:
        data = extract_json(str(text))
    except LlamaCppClientError:
        return None
    if not isinstance(data, dict) or set(data) != {"label", "why"}:
        return None
    label, why = data["label"], data["why"]
    if label not in LABELS or not isinstance(why, str) or not why.strip():
        return None
    return label, why.strip()


async def _classify_with_model(
    group: FailureGroup,
    changed_files: list[str],
    client: Any,
    timeout: float,
    budget: int,
) -> TriageResult:
    """One model call per group; every failure mode degrades to ``unclear``."""
    sig = str(group["signature"])
    if budget < MIN_LABEL_TOKENS:
        return TriageResult(
            signature=sig, label=LABEL_UNCLEAR,
            why=(f"local_too_slow: the measured rates allow only {budget} output tokens "
                 f"within the {timeout:g}s call budget, fewer than the {MIN_LABEL_TOKENS} "
                 "a label needs; the model was not called"),
        )
    prompt = _build_prompt(group, changed_files)
    try:
        answer = await asyncio.wait_for(
            client.complete(
                prompt,
                system=_TRIAGE_SYSTEM,
                temperature=0.0,
                max_tokens=budget,
                response_format=TRIAGE_RESPONSE_FORMAT,
            ),
            timeout=timeout,
        )
    except Exception as exc:  # unavailable, timed out or stopped early
        return TriageResult(
            signature=sig, label=LABEL_UNCLEAR,
            why=f"local model call failed ({type(exc).__name__}); label unclear",
        )
    parsed = _parse_label_answer(answer)
    if parsed is None:
        return TriageResult(
            signature=sig, label=LABEL_UNCLEAR,
            why="model answer was malformed or off-schema JSON; label unclear",
        )
    label, why = parsed
    return TriageResult(signature=sig, label=label, why=why)


def triage(
    groups: Iterable[FailureGroup | TriageGroup],
    changed_files: Iterable[str],
    client: Any | None = None,
    *,
    worktree_path: str | Path | None = None,
) -> list[TriageResult]:
    """Label each failure group ``host_blocker`` / ``experiment_fault`` / ``unclear``.

    Rule first: a group of at least ``HOST_BLOCKER_MIN_TESTS`` tests in which no
    test file is changed or imports (directly or via a resolved relative
    import) a changed module - reusing timing_check's module-name mapping -
    is ``host_blocker`` without any model call; unknown dependencies count as
    touching. Every other group is labelled by the local llama-server
    (*client*, a :class:`~modules.llama_cpp_client.LlamaCppClient` by default)
    with a JSON-schema ``{label, why}`` answer of at most ``MAX_LABEL_TOKENS``
    output tokens, sized by the measured local rates. An unavailable or too
    slow model, or a malformed / off-schema answer, yields ``unclear``.

    Groups are ``group_failures`` output, optionally with a ``tails`` mapping
    per group for the sample tails in the prompt. The result list keeps the
    input order. Resolve test imports from worktree_path when provided.
    Do not call from inside a running event loop.
    """
    group_list = list(groups)
    changed = [str(path) for path in changed_files]
    changed_paths = set(changed)
    changed_modules = _changed_module_names(changed)
    repo = Path(worktree_path) if worktree_path is not None else Path.cwd()
    results: list[TriageResult | None] = [None] * len(group_list)
    pending: list[int] = []
    for index, group in enumerate(group_list):
        if (group["count"] >= HOST_BLOCKER_MIN_TESTS
                and not _group_touches_change(group, changed_modules, changed_paths, repo)):
            results[index] = TriageResult(
                signature=str(group["signature"]),
                label=LABEL_HOST_BLOCKER,
                why=(f"rule: {group['count']} tests share this signature and none of their "
                     f"test files imports or is a changed module "
                     f"({', '.join(changed) if changed else 'no changed files'}); "
                     "host-level blocker, no model call"),
            )
        else:
            pending.append(index)
    if pending:
        model_client = client if client is not None else LlamaCppClient()
        timeout = _client_timeout(model_client)
        rates = LocalModelRates(model=getattr(model_client, "model", None)).medians()
        budget = _output_token_budget(timeout, rates)

        async def label_pending() -> None:
            for index in pending:
                results[index] = await _classify_with_model(
                    group_list[index], changed, model_client, timeout, budget
                )

        asyncio.run(label_pending())
    return [result for result in results if result is not None]
