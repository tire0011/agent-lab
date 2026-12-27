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
- :func:`summarize` aggregates stored replay rows per model (``n``,
  ``scored``, ``unscored``, ``recall``, ``false_alarm_share``,
  ``median_latency_s``), counting rows that lack their score fields as
  unscored instead of guessing them (#1188 part B, #1199);
- :func:`summary_markdown` renders that per-model summary as a markdown
  table, one row per model (#1188 part C, #1200);
- :func:`prereview_decision` applies the #1170 pass/fail rule to a summary
  with an overall verdict, and :func:`decision_markdown` renders the table
  plus one verdict line per model (#1314 part 1, #1316).

Nothing here calls a model or touches the network; the script
``scripts/local_prereview_replay.py`` does the IO.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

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


def _is_number(value: Any) -> bool:
    """A finite int/float that is not a bool: ``true`` is not a count or a latency."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def summarize(rows: Iterable[dict]) -> dict[str, dict]:
    """Aggregate stored replay rows per model (pure, no IO; #1188 part B, #1199).

    Rows are the JSONL records written by ``scripts/local_prereview_replay.py
    --out``; a row without a ``model`` field groups under ``'local'``.
    Returns ``{model: {n, scored, unscored, recall, false_alarm_share,
    median_latency_s}}``: ``n`` counts every dict row of the group and each
    row is scored or unscored, never both:

    - ``blocked is True`` with numeric ``hits`` and ``findings`` is scored;
      ``recall`` is the summed hits over the summed findings of those rows;
    - ``blocked is False`` with a boolean ``false_alarm`` is scored;
      ``false_alarm_share`` is the share of those rows with ``false_alarm``
      True;
    - anything else - a missing ``blocked``, a clean row without
      ``false_alarm``, a blocked row without ``hits``/``findings`` - is
      unscored and never enters a metric denominator. This is the PR #1193
      review block: an incomplete legacy checkpoint must not be guessed
      into a clean row or into zero findings.

    Latency is ``latency_s`` falling back to the legacy ``seconds``;
    ``median_latency_s`` is the median over the rows that record one, None
    when none does. A rate is None when its denominator is empty. Non-dict
    rows are ignored.
    """
    groups: dict[str, dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        model = row.get("model")
        group = groups.setdefault(
            str(model) if model else "local",
            {"n": 0, "scored": 0, "unscored": 0, "hits": 0, "findings": 0,
             "clean": 0, "false_alarms": 0, "latencies": []},
        )
        group["n"] += 1
        latency = row.get("latency_s")
        if not _is_number(latency):
            latency = row.get("seconds")
        if _is_number(latency):
            group["latencies"].append(float(latency))
        blocked = row.get("blocked")
        if blocked is True:
            hits, findings = row.get("hits"), row.get("findings")
            if _is_number(hits) and _is_number(findings):
                group["scored"] += 1
                group["hits"] += hits
                group["findings"] += findings
            else:
                group["unscored"] += 1
        elif blocked is False:
            false_alarm = row.get("false_alarm")
            if isinstance(false_alarm, bool):
                group["scored"] += 1
                group["clean"] += 1
                group["false_alarms"] += int(false_alarm)
            else:
                group["unscored"] += 1
        else:
            group["unscored"] += 1
    return {
        model: {
            "n": group["n"],
            "scored": group["scored"],
            "unscored": group["unscored"],
            "recall": (group["hits"] / group["findings"]) if group["findings"] else None,
            "false_alarm_share": (group["false_alarms"] / group["clean"])
            if group["clean"] else None,
            "median_latency_s": median(group["latencies"]) if group["latencies"] else None,
        }
        for model, group in groups.items()
    }


#: Columns of the :func:`summary_markdown` table, after the model name.
SUMMARY_COLUMNS = ("n", "scored", "unscored", "recall", "false_alarm_share",
                   "median_latency_s")


def _markdown_cell(value: Any) -> str:
    """One table cell: ``-`` for None (an empty denominator), floats at 3 decimals."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def summary_markdown(summary: dict[str, dict]) -> str:
    """Render a :func:`summarize` result as a markdown table (#1188 part C, #1200).

    One header row, one separator row and one row per model (sorted by model
    name), with the columns ``model``, ``n``, ``scored``, ``unscored``,
    ``recall``, ``false_alarm_share`` and ``median_latency_s``. A metric with
    an empty denominator (None) renders as ``-``. An empty summary yields
    just the header and separator. Pure string building, no IO.
    """
    lines = [
        "| model | " + " | ".join(SUMMARY_COLUMNS) + " |",
        "| --- | " + " | ".join("---" for _ in SUMMARY_COLUMNS) + " |",
    ]
    for model in sorted(summary):
        group = summary[model]
        cells = [_markdown_cell(group.get(column)) for column in SUMMARY_COLUMNS]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


#: Pass limits of the #1170 rule applied by :func:`prereview_decision`: a model
#: passes when recall >= MIN_RECALL, false_alarm_share <= MAX_FALSE_ALARM_SHARE
#: and median_latency_s < MAX_MEDIAN_LATENCY_S (exactly 60 s fails).
MIN_RECALL = 0.50
MAX_FALSE_ALARM_SHARE = 0.20
MAX_MEDIAN_LATENCY_S = 60.0

#: Default ``min_scored``: fewer scored rows make a model ``insufficient``.
MIN_SCORED = 20

_METRICS = ("recall", "false_alarm_share", "median_latency_s")


def prereview_decision(summary: dict[str, dict], *, unavailable: dict | None = None,
                       min_scored: int = MIN_SCORED) -> dict:
    """Apply the #1170 rule to a :func:`summarize` result (pure; #1314 part 1).

    Returns ``{"models": {model: verdict}, "overall": ...}``, one verdict per
    model of *summary* plus every model of *unavailable*: ``unavailable``
    with the given reason; ``insufficient`` when scored rows < *min_scored*
    or a metric is None or not finite (never treated as 0); ``fail`` with
    ``missed`` listing each missed limit and its unrounded value; ``pass`` when
    all limits hold. ``overall`` is ``use_free_model`` when any model passes,
    ``no_free_model`` when every model fails, otherwise ``not_decided``.
    """
    unavailable = dict(unavailable or {})
    models = {}
    for model in sorted(set(summary) | set(unavailable)):
        if model in unavailable:
            models[model] = {"verdict": "unavailable", "reason": str(unavailable[model])}
            continue
        group = summary[model]
        scored = group.get("scored")
        if not _is_number(scored) or scored < min_scored:
            models[model] = {"verdict": "insufficient",
                             "reason": f"scored {scored} < min_scored {min_scored}"}
            continue
        missing = [name for name in _METRICS if not _is_number(group.get(name))]
        if missing:
            models[model] = {"verdict": "insufficient", "reason": ", ".join(
                f"{name} is {group.get(name)}" for name in missing)}
            continue
        recall, share, latency = (group[name] for name in _METRICS)
        missed = []
        # Unrounded: 60.01 must not be reported as 60.0, nor 0.4999 as 0.500.
        if recall < MIN_RECALL:
            missed.append(f"recall {recall} < {MIN_RECALL}")
        if share > MAX_FALSE_ALARM_SHARE:
            missed.append(f"false_alarm_share {share} > {MAX_FALSE_ALARM_SHARE}")
        if latency >= MAX_MEDIAN_LATENCY_S:
            missed.append(f"median_latency_s {latency} >= {MAX_MEDIAN_LATENCY_S}")
        models[model] = {"verdict": "fail", "missed": missed} if missed else {"verdict": "pass"}
    verdicts = {verdict["verdict"] for verdict in models.values()}
    overall = ("use_free_model" if "pass" in verdicts
               else "no_free_model" if verdicts == {"fail"}
               else "not_decided")
    return {"models": models, "overall": overall}


def decision_markdown(summary: dict[str, dict], decision: dict) -> str:
    """The :func:`summary_markdown` table plus one verdict line per model.

    Each model of ``decision["models"]`` gets exactly one ``- <model>:
    <verdict>`` line (``fail`` lists the missed limits, ``insufficient`` /
    ``unavailable`` the reason), then an ``Overall: <overall>`` line. Pure.
    """
    lines = [summary_markdown(summary), ""]
    for model in sorted(decision["models"]):
        verdict = decision["models"][model]
        kind = verdict["verdict"]
        detail = ("; ".join(verdict["missed"]) if kind == "fail"
                  else " ".join(verdict.get("reason", "").split()))
        lines.append(f"- {model}: {kind}" + (f" ({detail})" if detail else ""))
    lines.append(f"Overall: {decision['overall']}")
    return "\n".join(lines)
