"""Pure helpers for the local pre-review replay (#1076).

Before a free local model is wired in front of the paid review, we measure
whether it can find the blockers the paid reviewer found. This module holds
the pure, model-free half of that measurement:

- :func:`paid_findings` parses the ``Blocking problems: (1) In <path> ...``
  lists out of stored review-block reasons, reusing the parser of
  :func:`modules.local_review_fix._findings`;
- :func:`match` decides whether a local answer caught a paid finding: it must
  name the same file and share at least two rare identifiers (a function
  name, a constant like ``MAX_UNIT_ATTEMPTS``);
- :func:`prompt` renders the compact review prompt, capped in bytes so the
  payload stays under the home-GPU lane's ``MAX_PAYLOAD_BYTES`` and the
  local model's context window;
- :func:`summarize`, :func:`summary_markdown` and :func:`load_rows` serve the
  ``--summarize`` CLI arm: a per-model table over stored ``--out`` rows.

Nothing here calls a model or touches the network; the script
``scripts/local_prereview_replay.py`` does the IO.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import median

#: Byte cap of :func:`prompt` output. The home-GPU lane rejects payloads over
#: 64 KiB of JSON and the local model's context is a few thousand tokens, so
#: 32 KiB (about 8k tokens at 4 chars/token) is a safe budget.
PROMPT_BYTE_CAP = 32_000

#: ``NEXUS_PREREVIEW_PROMPT_BYTES`` overrides the cap (the local model's
#: context or prompt-processing speed may need a smaller review window).
PROMPT_BYTE_CAP_ENV = "NEXUS_PREREVIEW_PROMPT_BYTES"


def prompt_byte_cap() -> int:
    """The active byte cap of :func:`prompt` (``PROMPT_BYTE_CAP`` by default)."""
    raw = (os.environ.get(PROMPT_BYTE_CAP_ENV) or "").strip()
    if not raw:
        return PROMPT_BYTE_CAP
    try:
        value = int(raw)
    except ValueError:
        return PROMPT_BYTE_CAP
    return value if value > 0 else PROMPT_BYTE_CAP

#: The review prompt asks for at most this many blocking problems.
MAX_FINDINGS = 3

#: A finding counts as hit only when the local answer shares at least this
#: many rare identifiers with it.
MIN_SHARED_IDENTIFIERS = 2

_TITLE_CAP = 200
_TRUNCATED = "\n... [diff truncated to fit the prompt budget]\n"

_PROMPT_HEAD = (
    "You are a strict pre-reviewer standing in front of a paid code review.\n"
    f"Report at most {MAX_FINDINGS} blocking problems in this diff: concrete issues that would "
    "make a reviewer block the merge (correctness bugs, security or trust-boundary holes, "
    "bypassed limits, unrelated changes).\n"
    "Answer with one line per problem, formatted exactly as \"(N) <file path>: <problem>\", "
    "most severe first.\n"
    "If nothing is blocking, answer exactly \"NONE\".\n"
    "\n"
    "Issue: "
)
_PROMPT_MID = "\n\nDiff:\n"

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MIN_IDENTIFIER_LEN = 4


@dataclass(frozen=True, slots=True)
class Finding:
    """One numbered blocking problem of a paid review: its file and text."""

    path: str
    text: str


@dataclass(frozen=True, slots=True)
class MatchResult:
    """Outcome of :func:`match`: which findings the local answer caught."""

    hit_paths: frozenset[str]
    hit_findings: tuple[Finding, ...]
    recall: float


def _primary_path(text: str, paths: set[str]) -> str:
    """The path named first in the finding text (``""`` when it names none)."""
    best = ""
    best_at = None
    for path in paths:
        for candidate in (path, f"./{path}"):
            at = text.find(candidate)
            if at >= 0 and (best_at is None or at < best_at):
                best, best_at = path, at
    return best


def paid_findings(summary: str) -> list[Finding]:
    """Parse the ``Blocking problems: (1) ... (2) ...`` list of a stored reason.

    Reuses :func:`modules.local_review_fix._findings`; without a repo the
    tracked-path set is empty, so paths come from the path-shaped tokens of
    the finding text itself. Each finding's ``path`` is the first file it
    names (``""`` when it names none).
    """
    from modules.local_review_fix import _findings

    findings = []
    for _number, text, paths in _findings(str(summary or ""), frozenset()):
        findings.append(Finding(path=_primary_path(text, set(paths)), text=text))
    return findings


def local_claims(answer: str) -> list[Finding]:
    """The blocking problems a local review answer claims, same format as paid."""
    return paid_findings(answer)


def _identifiers(text: str) -> set[str]:
    """Rare identifiers of a finding: snake_case, CamelCase or ALL_CAPS tokens.

    Plain English words (``applies``, ``blocking``) are not identifiers;
    ``_claim_unit``, ``retry_unscored``, ``MAX_UNIT_ATTEMPTS`` and
    ``score_home_gpu_answer`` are.
    """
    out = set()
    for token in _TOKEN.findall(text or ""):
        if len(token) < _MIN_IDENTIFIER_LEN:
            continue
        if "_" in token or token.isupper() or any(ch.isupper() for ch in token[1:]):
            out.add(token)
    return out


def _hits(local_text: str, finding: Finding) -> bool:
    if not finding.path:
        return False
    named = finding.path in local_text or finding.path.rsplit("/", 1)[-1] in local_text
    if not named:
        return False
    shared = sum(1 for ident in _identifiers(finding.text) if ident in local_text)
    return shared >= MIN_SHARED_IDENTIFIERS


def match(local_text: str, findings) -> MatchResult:
    """Which of *findings* the local answer caught.

    A finding is a hit when the answer names the same file and shares at
    least :data:`MIN_SHARED_IDENTIFIERS` rare identifiers with the finding.
    ``recall`` is hits over findings (``0.0`` for an empty list).
    """
    text = str(local_text or "")
    hits = tuple(finding for finding in findings if _hits(text, finding))
    recall = (len(hits) / len(findings)) if findings else 0.0
    return MatchResult(
        hit_paths=frozenset(finding.path for finding in hits),
        hit_findings=hits,
        recall=recall,
    )


def prompt(diff: str, issue_title: str) -> str:
    """The compact pre-review prompt for *diff*, under the active byte cap.

    Asks for at most :data:`MAX_FINDINGS` blocking problems, one
    ``(N) <file path>: <problem>`` line each, or ``NONE``. A diff larger than
    :func:`prompt_byte_cap` is truncated with a marker.
    """
    cap = prompt_byte_cap()
    head = _PROMPT_HEAD + str(issue_title or "")[:_TITLE_CAP] + _PROMPT_MID
    body = str(diff or "")
    full = head + body
    if len(full.encode("utf-8")) <= cap:
        return full
    budget = cap - len(head.encode("utf-8")) - len(_TRUNCATED.encode("utf-8"))
    truncated = body.encode("utf-8")[: max(0, budget)].decode("utf-8", errors="ignore")
    return head + truncated + _TRUNCATED


def load_completed(path: str | Path) -> dict[str, dict]:
    """Read successful answers and explicit skips, ignoring torn writes and old errors."""
    done = {}
    try:
        stream = Path(path).open("rb")
    except FileNotFoundError:
        return done
    with stream:
        for line in stream:
            try:
                record = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(record, dict) or "error" in record:
                continue
            key = record.get("experiment_id")
            if key and (record.get("skipped") is True or isinstance(record.get("answer"), str)):
                done[str(key)] = record
    return done


def load_done_ids(path: str | Path) -> set[str]:
    return set(load_completed(path))


def append_case(path: str | Path, record: dict) -> None:
    """Durably append one result, separating it from any interrupted last line."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(record, default=str).encode() + b"\n"
    with file_path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell():
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                data = b"\n" + data
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


#: Host prefix of the free-tier provider arm (#1187): ``free:<registry id>``.
_FREE_HOST_PREFIX = "free:"


def _row_model(row: dict) -> str:
    """The model label of a row: its ``model`` field, or derived from the host
    for legacy rows (``free:<id>`` names the registry id, any other host is local)."""
    model = row.get("model")
    if model:
        return str(model)
    host = str(row.get("host") or "")
    if host.startswith(_FREE_HOST_PREFIX):
        return host[len(_FREE_HOST_PREFIX):]
    return "local"


def load_rows(paths) -> list[dict]:
    """Read every valid JSON object line of one or more JSONL files.

    Unlike :func:`load_completed` this keeps duplicate ``experiment_id``s (the
    same experiment under two models stays two rows). Torn lines are skipped. File errors propagate
    so the CLI cannot silently report a partial comparison.
    """
    rows = []
    for path in paths:
        for line in Path(path).read_bytes().splitlines():
            try:
                record = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if isinstance(record, dict):
                rows.append(record)
    return rows


def summarize(rows) -> dict[str, dict]:
    """Aggregate stored replay rows per model (pure, no IO).

    Only answered rows count (a string ``answer`` and no ``error``); skipped
    rows are ignored. Returns ``{model: {n, recall, false_alarm_share,
    median_latency_s}}``: ``n`` answered rows; ``recall`` = summed ``hits``
    over summed ``findings`` of the blocked rows; ``false_alarm_share`` =
    share of the clean rows with a truthy ``false_alarm``; ``median_latency_s``
    = median of ``latency_s`` (legacy rows fall back to ``seconds``). A metric
    is ``None`` when its denominator is empty.

    Legacy checkpoints may contain only an ``answer`` with no ``blocked``,
    ``hits``/``findings`` or ``false_alarm`` fields. Such rows count toward
    ``n`` and ``median_latency_s`` but are excluded from the ``recall`` and
    ``false_alarm_share`` denominators: a metric only sees rows that
    explicitly record the fields it aggregates (``blocked is True`` with
    numeric ``hits`` and ``findings`` for recall; ``blocked is False`` with a
    boolean ``false_alarm`` for false_alarm_share). This keeps incomplete
    legacy rows from silently lowering either rate.
    """
    groups: dict[str, dict] = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("skipped") or "error" in row:
            continue
        if not isinstance(row.get("answer"), str):
            continue
        group = groups.setdefault(
            _row_model(row),
            {"n": 0, "hits": 0, "findings": 0, "clean": 0, "false_alarms": 0, "lat": []},
        )
        group["n"] += 1
        blocked = row.get("blocked")
        if blocked is True:
            hits = row.get("hits")
            findings = row.get("findings")
            if isinstance(hits, (int, float)) and isinstance(findings, (int, float)):
                group["hits"] += int(hits)
                group["findings"] += int(findings)
        elif blocked is False:
            false_alarm = row.get("false_alarm")
            if isinstance(false_alarm, bool):
                group["clean"] += 1
                group["false_alarms"] += int(false_alarm)
        latency = row.get("latency_s")
        if not isinstance(latency, (int, float)):
            latency = row.get("seconds")
        if isinstance(latency, (int, float)):
            group["lat"].append(float(latency))
    return {
        model: {
            "n": group["n"],
            "recall": group["hits"] / group["findings"] if group["findings"] else None,
            "false_alarm_share": (group["false_alarms"] / group["clean"])
            if group["clean"] else None,
            "median_latency_s": median(group["lat"]) if group["lat"] else None,
        }
        for model, group in groups.items()
    }


def summary_markdown(summary: dict) -> str:
    """Render :func:`summarize` output as a Markdown table, one row per model."""
    def fmt(value: float | None, digits: int) -> str:
        return "-" if value is None else f"{value:.{digits}f}"

    lines = [
        "| model | n | recall | false_alarm_share | median_latency_s |",
        "| --- | --- | --- | --- | --- |",
    ]
    for model in sorted(summary):
        row = summary[model]
        lines.append(
            f"| {model} | {row['n']} | {fmt(row['recall'], 3)} | "
            f"{fmt(row['false_alarm_share'], 3)} | {fmt(row['median_latency_s'], 2)} |"
        )
    return "\n".join(lines)
