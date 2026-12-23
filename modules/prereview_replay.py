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
- :func:`summarize` / :func:`summarize_markdown` recap the stored rows per
  provider arm (#1170): recall on paid findings, false-block rate on merged
  PRs, median latency and row count, as a Markdown table.

Nothing here calls a model or touches the network; the script
``scripts/local_prereview_replay.py`` does the IO.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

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


# ---------------------------------------------------------------------------
# #1170: per-provider summary of stored replay rows (pure, no IO).

#: The issue titles the adoption opens for deferred review findings
#: (modules/experiment_adoption_parts/github_pr._open_review_follow_ups).
_FOLLOW_UP = re.compile(
    r"(?:Review follow-up for|outside change from review of)\s+#(\d+)", re.IGNORECASE
)


def followed_up_issues(goals) -> set[str]:
    """Issue numbers that got a review follow-up, from experiment goal texts.

    A merged PR whose review deferred findings into a ``Review follow-up for
    #N`` issue did not merge *without* a follow-up, so a blocking claim on it
    is not a false block (#1170).
    """
    issues: set[str] = set()
    for goal in goals or ():
        issues.update(_FOLLOW_UP.findall(str(goal or "")))
    return issues


def _row_latency(row: dict) -> float | None:
    """The call latency of a stored row (``latency_s``, legacy ``seconds``)."""
    for key in ("latency_s", "seconds"):
        value = row.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _row_measured(row: dict) -> bool:
    """Whether a stored row holds a real model answer (not a skip or an error)."""
    if row.get("skipped") or "error" in row:
        return False
    if isinstance(row.get("answer"), str):
        return True
    return _row_latency(row) is not None


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def summarize(rows) -> dict[str, dict]:
    """Per-provider recall, false-block rate, median latency and row count.

    *rows* are the case dicts ``scripts/local_prereview_replay.py`` stores
    (one per replayed experiment): ``provider``, ``model``, ``latency_s``,
    ``blocked`` (the PR was blocked by the paid review), ``findings``/``hits``
    on blocked rows and ``false_block`` on merged rows. Rows without a
    ``provider`` key are pre-#1170 local-arm checkpoints and count as
    ``local``; skipped rows and rows with an ``error`` are not measured.

    Returns ``{provider: {recall, false_block_rate, median_latency_s, n}}``
    where ``recall`` is hits over paid findings on blocked rows,
    ``false_block_rate`` the share of scored merged rows whose answer claims
    a blocking problem (a false block: the PR merged without a follow-up),
    ``median_latency_s`` the median call latency in seconds and ``n`` the
    number of measured rows. A metric is ``None`` when its denominator is
    empty.
    """
    groups: dict[str, dict] = {}
    for row in rows or ():
        if not isinstance(row, dict) or not _row_measured(row):
            continue
        provider = str(row.get("provider") or "local")
        group = groups.setdefault(provider, {
            "findings": 0, "hits": 0, "merged": 0, "false_blocks": 0,
            "latencies": [], "n": 0,
        })
        group["n"] += 1
        latency = _row_latency(row)
        if latency is not None:
            group["latencies"].append(latency)
        if row.get("blocked"):
            findings, hits = row.get("findings"), row.get("hits")
            if (isinstance(findings, (int, float)) and not isinstance(findings, bool)
                    and isinstance(hits, (int, float)) and not isinstance(hits, bool)):
                group["findings"] += int(findings)
                group["hits"] += int(hits)
        elif "false_block" in row or "false_alarm" in row:
            group["merged"] += 1
            # false_block wins: a claim on a followed-up merge is a false
            # alarm but not a false block; pre-#1170 rows only have false_alarm.
            flag = row["false_block"] if "false_block" in row else row.get("false_alarm")
            if flag:
                group["false_blocks"] += 1
    summary = {}
    for provider, group in groups.items():
        findings = group["findings"]
        merged = group["merged"]
        latencies = group["latencies"]
        summary[provider] = {
            "recall": (group["hits"] / findings) if findings else None,
            "false_block_rate": (group["false_blocks"] / merged) if merged else None,
            "median_latency_s": _median(latencies) if latencies else None,
            "n": group["n"],
        }
    return summary


def _format_rate(value) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.3f}"
    return "n/a"


def _format_seconds(value) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.1f}"
    return "n/a"


def summarize_markdown(summary: dict) -> str:
    """Render :func:`summarize` output as a Markdown table (postable on the issue)."""
    lines = [
        "| provider | n | recall | false_block_rate | median_latency_s |",
        "| --- | --- | --- | --- | --- |",
    ]
    for provider in sorted(summary or {}):
        row = summary[provider] or {}
        lines.append(
            f"| {provider} | {row.get('n', 0)} | {_format_rate(row.get('recall'))} "
            f"| {_format_rate(row.get('false_block_rate'))} "
            f"| {_format_seconds(row.get('median_latency_s'))} |"
        )
    return "\n".join(lines)
