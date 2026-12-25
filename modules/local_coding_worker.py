"""Local-model coding worker for small experiments. The prompt is fitted
into the model's context window (#569): the window is read from the server per run
(``GET /props``; fallback ``LOCAL_MODEL_CONTEXT`` then 8192) and the prompt measured
with the server's tokenizer (``POST /tokenize``; fallback a safe bytes-per-token
estimate). Room is filled by priority: instructions+goal (never cut), then the
named files, then the handover cut from the end. When the first two do not fit, the
model is not called: the run ends ``context_too_small`` and the experiment hands
the task to an external agent.

Admission (#667): when the measured rates leave the call fewer output tokens
than ``MIN_USEFUL_PATCH_TOKENS`` (``LOCAL_MIN_USEFUL_PATCH_TOKENS``, default 768,
capped at the worker's ``max_tokens``), the model is not called either: the run
ends ``local_too_slow`` with the numbers and is handed over like
``context_too_small``. Admission only applies to a measured generation rate:
a ``record_timeout`` guess is built to afford exactly ``MIN_OUTPUT_TOKENS`` and
would otherwise lock the worker out after one timeout. A streamed call that the client stops early
(``prompt_too_slow`` / ``generation_too_slow``) or that times out stores its
measured partial rates (for ``prompt_too_slow``: prompt tokens / time waited,
an upper bound); the guessed ``record_timeout`` rates are only a fallback when
nothing was measured.

Correction loop (#597): each answer is converted to a unified diff
(SEARCH/REPLACE blocks by default), must pass ``git apply --check``, apply, and
leave every changed ``.py`` file passing
``python -m py_compile``. On a failure the round's changes are rolled back to the
pre-round working tree (pre-existing changes kept, new files removed) and the model
is asked again with the same fitted prompt plus a bounded feedback section: the
last error (up to ~1500 chars) and the previous diff, cut to fit. Room for it is
made by cutting the handover; the request still fits the run's ``n_ctx``. Feedback
is never accumulated: only the last round's is sent. After ``MAX_PATCH_ROUNDS``
failed rounds the run fails with the last reason and the number of rounds. Each
round is logged as ``local_patch_round``.

Subtasks (#598, ``split_tasks=True``; the production factory sets it from
``LOCAL_TASK_SPLIT``, default on): before patching, the local model is asked for
an ordered JSON plan of small subtasks (each one or two files, optional named
tests). If its plan is unusable, exactly one free-tier registry model is asked
once (:func:`free_tier_plan`); a paid model is never called and a failed call is
not retried elsewhere. Without a usable plan of at least two subtasks the task
runs one-shot as before. Subtasks run in order on the same working tree, each
through the correction loop with its own prompt (its files, the diff of the
earlier subtasks, the overall goal as cuttable context); a patch may only touch
the subtask's one or two declared files, and the named tests must pass. Named
tests are verification only: a patch may not edit them unless the subtask also
declares them in ``files`` (so a model cannot weaken its own checks). The first
failing subtask stops the run: the result fails and names it, earlier subtasks'
changes stay in the tree but never count as success. Every run logs
``local_task_split`` (when planned) and ``local_task_split_result`` (split,
subtasks, subtasks_succeeded, failed_subtask, success).

Best-of-N sampling (#639, ``NEXUS_LOCAL_SAMPLES``, default 1 = the behaviour
above, unchanged): with N > 1 every patch round asks the local model for up to N
candidates, one after another (llama-server never gets parallel requests): the
first at temperature 0.0, the others at ``NEXUS_LOCAL_SAMPLE_TEMPERATURES``
(default 0.4, 0.7, 1.0, repeated when N is larger) with distinct seeds. Each
candidate is applied, compiled and tested in its own detached Git worktree.
The source tree's tracked/untracked state is overlaid and repository-local
dependency directories are linked, so tests see Git metadata and the same
installed dependencies. The worktree is always deregistered and removed. The
first candidate that passes everything
wins and only then is applied to the real tree (``apply_and_check`` again), so
the real tree only ever holds the winner's patch; sampling stops there. When
none passes, the candidate that got furthest (compiled, then fewest failing
tests, then lowest index) feeds the next correction round. Every patch sample
is logged as ``local_patch_sample``, every subtask/one-shot as
``local_samples_result`` and every run as ``local_run_metrics`` (wall time,
llama-server CPU time, load, peak memory, tokens; :mod:`modules.local_run_metrics`).

Localization (#720, ``NEXUS_LOCAL_LOCALIZE``, default off): an existing
``Likely files:`` line in the task is reused; otherwise one bounded local call
(:mod:`modules.local_file_localizer`) runs only when the measured rates afford
its own ``LOCALIZE_SECONDS`` budget, and its elapsed time is taken off the run's
``timeout_seconds``. One ``local_localization`` event records the paths and
seconds, or the skip reason. The hint narrows the round-one files: files both
named and predicted first, then predicted ones, at most ``_MAX_FILES``; files
only the task names are dropped. A paid fallback gets the same hint line.
"""

from __future__ import annotations

import asyncio
import codecs
import inspect
import logging
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from modules.coding_worker import WorkerResult, validate_worker_config, worker_command
from modules.experiment_handover import HANDOVER_HEADING
from modules.llama_cpp_client import EARLY_STOP_REASONS, LlamaCppClient
from modules.local_edit_format import EditDiff, EditFormatError, edits_to_diff
from modules.local_model_rates import LocalModelRates, rates_from_timings
from modules.local_run_metrics import CallRecord, RunMetrics, call_record, summary_line
from modules.local_slot_cache import loaded_model, prefix_key, restore as slot_restore, save as slot_save
from modules.local_test_first import generate_failing_tests
from modules.sr_grammar import build_sr_grammar, sr_grammar_enabled, usable_path

logger = logging.getLogger(__name__)

PROVIDER = "local"
# Error prefix the experiment pipeline recognises to hand over at once.
CONTEXT_TOO_SMALL = "context_too_small"
DEFAULT_CONTEXT_TOKENS = 8192
# Head-room for the chat template and tokenizer differences between the
# separately counted sections and the rendered request.
CONTEXT_MARGIN_TOKENS = 256
# /tokenize fallback: code/English average ~4 bytes per token; 3 over-counts on
# purpose so an estimate never overflows the window.
SAFE_BYTES_PER_TOKEN = 3
_MAX_FILES = 8
_MAX_FILE_BYTES = 16 * 1024
_SYSTEM_PROMPT = "You are a repository coding worker. Follow the requested output format exactly."
_DIFF_CLOSING = "Return only one unified git diff. Do not use Markdown prose or fences."
_SR_CLOSING = (
    "Return only SEARCH/REPLACE edit blocks, one or more, in exactly this form:\n"
    "path/to/file.py\n<<<<<<< SEARCH\nexact existing text\n=======\nreplacement text\n>>>>>>> REPLACE\n"
    "Do not use Markdown prose or fences. Use an empty SEARCH only to create a new file."
)
_CUT_MARKER = "\n...[handover cut to fit the local model's context]"
_DIFF_CUT_MARKER = "\n...[previous diff cut to fit the local model's context]"
_ERROR_CUT_MARKER = "\n...[error cut]"
MAX_PATCH_ROUNDS = 3
# #642: a local call should finish within this share of the client timeout.
TIME_BUDGET_FRACTION = 0.8
# At most this share of that time is reserved for generation, so a slow
# generation rate or a large max_tokens can never leave the prompt nothing.
MAX_GENERATION_TIME_SHARE = 0.5
# Never ask a time-fitted call for fewer output tokens than this.
MIN_OUTPUT_TOKENS = 256
# #667: below this many affordable output tokens a patch is hopeless, so the
# model is not called at all (``local_too_slow``).
LOCAL_TOO_SLOW = "local_too_slow"
ENV_MIN_USEFUL_PATCH_TOKENS = "LOCAL_MIN_USEFUL_PATCH_TOKENS"
DEFAULT_MIN_USEFUL_PATCH_TOKENS = 768


def _min_useful_patch_tokens() -> int:
    try:
        value = int(os.environ.get(ENV_MIN_USEFUL_PATCH_TOKENS, "") or DEFAULT_MIN_USEFUL_PATCH_TOKENS)
    except ValueError:
        return DEFAULT_MIN_USEFUL_PATCH_TOKENS
    return max(0, value)


# Import-time default for documentation and tests; the check reads the env.
MIN_USEFUL_PATCH_TOKENS = _min_useful_patch_tokens()
# #772: a refused call never measures anything, so a median below the line
# would hold forever. Before refusing, a tiny probe call re-measures the rates
# when admission keeps refusing or the newest sample is old - at most once per
# cooldown.
ENV_RATE_REPROBE_AFTER = "NEXUS_RATE_REPROBE_AFTER"
DEFAULT_RATE_REPROBE_AFTER = 3
ENV_RATE_MAX_AGE_H = "NEXUS_RATE_MAX_AGE_H"
DEFAULT_RATE_MAX_AGE_H = 12.0
ENV_RATE_REPROBE_COOLDOWN_MIN = "NEXUS_RATE_REPROBE_COOLDOWN_MIN"
DEFAULT_RATE_REPROBE_COOLDOWN_MIN = 60.0
PROBE_MAX_TOKENS = 48
PROBE_SEED = 772
# About 150 tokens; fixed so every probe measures the same work.
PROBE_PROMPT = (
    "This is a short throughput measurement for a local language model server. "
    "Read the following list and then answer the question at the end in plain text.\n"
    "1. The repository keeps its decisions in DECISIONS.md and its costs in COSTS.md.\n"
    "2. Experiments run in isolated git worktrees and are verified by the test suite.\n"
    "3. Each local model call reports prompt and generation timings in tokens per second.\n"
    "4. A call that cannot afford a useful patch inside the time budget is not made.\n"
    "5. Measurements are stored as a rolling window and summarized by their median.\n"
    "Question: describe in two or three sentences why a rolling median of recent "
    "measurements is more robust than the single most recent measurement."
)


def _env_number(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, "") or default)
    except ValueError:
        return default
    return value if math.isfinite(value) else default
FEEDBACK_ERROR_CHARS = 1500
# #685: the first fit leaves this many tokens free behind the handover so a
# correction round can append its feedback without shortening the handover.
# Everything of round 1 before the feedback then stays byte-identical, and the
# llama-server slot can reuse it as a cached prefix.
FEEDBACK_RESERVE_TOKENS = 768
# Where the handover ends inside the experiment prompt templates
# (modules/experiment_service/prompts.py).
_HANDOVER_END_MARKERS = ("\n\nVerification feedback (bounded):\n", "\n\nInstructions:\n1. ")
# Excerpt levels for named files, from whole file to the essential minimum:
# (lines of context around each relevant line, head lines when none matches).
_FILE_LEVELS: tuple[tuple[int | None, int], ...] = ((None, 0), (40, 120), (15, 60), (5, 25))
_PATH_RE = re.compile(r"(?<![\w/.-])([\w.-]+(?:/[\w.-]+)+\.[A-Za-z0-9]+|[\w.-]+\.[A-Za-z0-9]+)")
_BACKTICK_RE = re.compile(r"`([^`\n]{2,80})`")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


class ContextTooSmallError(RuntimeError):
    """The instructions, the goal and the named files do not fit the context."""


class LocalTooSlowError(RuntimeError):
    """The measured rates leave too few output tokens for a useful patch (#667)."""


# Splitting the task and reading the named files

def split_handover(task: str) -> tuple[str, str]:
    """``(task without handover, handover)``; the handover is the cuttable part."""
    start = task.find(HANDOVER_HEADING)
    if start < 0:
        return task, ""
    ends = [pos for pos in (task.rfind(m) for m in _HANDOVER_END_MARKERS) if pos > start]
    end = min(ends) if ends else len(task)
    handover = task[start:end].strip()
    essential = task[:start].rstrip()
    if end < len(task):
        essential += "\n\n" + task[end:].lstrip("\n")
    return essential, handover


def _goal_text(task: str) -> str:
    """The task before the handover and earlier attempts (what localization reads)."""
    from modules.experiment_handover import EARLIER_ATTEMPTS_HEADING

    return task.split(HANDOVER_HEADING, 1)[0].split(EARLIER_ATTEMPTS_HEADING, 1)[0].strip()


def _named_files(text: str, working_dir: str) -> list[tuple[str, str]]:
    root = Path(working_dir).resolve()
    files: list[tuple[str, str]] = []
    seen: set[Path] = set()
    for match in _PATH_RE.finditer(text):
        candidate = (root / match.group(1)).resolve()
        if candidate in seen or root not in candidate.parents or not candidate.is_file():
            continue
        seen.add(candidate)
        content = candidate.read_bytes().decode("utf-8", errors="replace")
        files.append((str(candidate.relative_to(root)), content))
        if len(files) >= _MAX_FILES:
            break
    return files


def _hinted_files(text: str, working_dir: str, likely_files: tuple[str, ...] | list[str]) -> list[tuple[str, str]]:
    """Round-one files narrowed by a ``Likely files:`` hint (#720).

    Without a hint this is exactly :func:`_named_files`. With one, the files
    the task names *and* the hint predicts come first, then the predicted
    files the task does not name; files only the task names are dropped, and
    the list stays within ``_MAX_FILES``. When no predicted path exists the
    named files are used unchanged.
    """
    if not likely_files:
        return _named_files(text, working_dir)
    from modules.local_file_localizer import LIKELY_FILES_HEADING

    unhinted = "\n".join(line for line in text.splitlines()
                         if not line.startswith(LIKELY_FILES_HEADING))
    predicted = _named_files("\n".join(likely_files), working_dir)
    if not predicted:
        return _named_files(text, working_dir)
    predicted_paths = {path for path, _ in predicted}
    both = [item for item in _named_files(unhinted, working_dir) if item[0] in predicted_paths]
    seen = {path for path, _ in both}
    rest = [item for item in predicted if item[0] not in seen]
    return (both + rest)[:_MAX_FILES]


def _keywords(goal: str) -> set[str]:
    """Code-like names in the goal: backticked terms and identifiers with ``_``/case/digits."""
    words: set[str] = set()
    for quoted in _BACKTICK_RE.findall(goal):
        words.update(w for w in _IDENT_RE.findall(quoted) if len(w) >= 3)
    for word in _IDENT_RE.findall(goal):
        mixed_case = word[1:] != word[1:].lower() and word != word.upper()
        if "_" in word or any(c.isdigit() for c in word) or mixed_case:
            words.add(word)
    return words


def _excerpt(content: str, keywords: set[str], radius: int | None, head: int) -> str:
    """The relevant part of a file: lines naming a goal keyword, with context."""
    if radius is None:
        if len(content.encode()) <= _MAX_FILE_BYTES:
            return content
        radius, head = _FILE_LEVELS[1]
    lines = content.splitlines()
    hits = [i for i, line in enumerate(lines) if any(k in line for k in keywords)]
    if not hits:
        kept = lines[:head]
        suffix = f"\n...[{len(lines) - head} more lines]" if len(lines) > head else ""
        return "\n".join(kept) + suffix
    ranges: list[list[int]] = []
    for i in hits:
        lo, hi = max(0, i - radius), min(len(lines), i + radius + 1)
        if ranges and lo <= ranges[-1][1]:
            ranges[-1][1] = max(ranges[-1][1], hi)
        else:
            ranges.append([lo, hi])
    parts: list[str] = []
    for lo, hi in ranges:
        parts.append(f"...[lines {lo + 1}-{hi}]")
        parts.extend(lines[lo:hi])
    if ranges[-1][1] < len(lines):
        parts.append("...[end of excerpt]")
    return "\n".join(parts)


def _render_files(files: list[tuple[str, str]], keywords: set[str], level: tuple[int | None, int]) -> str:
    return "".join(f"\n--- {path} ---\n{_excerpt(content, keywords, *level)}" for path, content in files)


# #1155: last-resort context diet, used only where every _FILE_LEVELS level
# overflows n_ctx and the old code raised context_too_small.
_DEF_CLASS_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")


@dataclass
class _Window:
    """One excerpt window of a named file, scored for the #1155 context diet."""
    start: int        # first line, 0-based
    end: int          # one past the last line
    hits: int         # distinct goal keywords inside the window
    named_def: bool   # the window defines a def/class the goal names
    lines: list[str]


def _file_windows(lines: list[str], keywords: set[str], radius: int) -> list[_Window]:
    """The excerpt windows of one file at *radius*: merged keyword-hit ranges."""
    line_hits = [{k for k in keywords if k in line} for line in lines]
    ranges: list[list[int]] = []
    for i, hits in enumerate(line_hits):
        if not hits:
            continue
        lo, hi = max(0, i - radius), min(len(lines), i + radius + 1)
        if ranges and lo <= ranges[-1][1]:
            ranges[-1][1] = max(ranges[-1][1], hi)
        else:
            ranges.append([lo, hi])
    windows: list[_Window] = []
    for lo, hi in ranges:
        named_def = False
        for line in lines[lo:hi]:
            match = _DEF_CLASS_RE.match(line)
            if match and match.group(1) in keywords:
                named_def = True
                break
        distinct = set().union(*line_hits[lo:hi])
        windows.append(_Window(lo, hi, len(distinct), named_def, lines[lo:hi]))
    return windows


def _diet_block(path: str, line_count: int, windows: list[_Window]) -> str:
    """One file's block in a dieted prompt: its kept windows or one omitted line."""
    if not windows:
        return f"\n--- {path} --- ({line_count} lines, not shown)"
    ordered = sorted(windows, key=lambda window: window.start)
    parts: list[str] = []
    for window in ordered:
        parts.append(f"...[lines {window.start + 1}-{window.end}]")
        parts.extend(window.lines)
    if ordered[-1].end < line_count:
        parts.append("...[end of excerpt]")
    return f"\n--- {path} ---\n" + "\n".join(parts)


def _norm_path(path: str) -> str:
    return path.strip().strip("`").replace("\\", "/").removeprefix("./")


def _hint_paths(essential: str, likely_files: tuple[str, ...] | list[str]) -> set[str]:
    """Normalized paths of the ``Likely files:`` hint (#720), from the argument or the text."""
    from modules.local_file_localizer import parse_likely_files

    raw = list(likely_files) or parse_likely_files(essential)
    paths = {_norm_path(path) for path in raw}
    return {path for path in paths if path}


def _render_feedback(round_no: int, error: str, previous_diff: str) -> str:
    text = (
        f"Correction (round {round_no} of {MAX_PATCH_ROUNDS}): your previous answer was rejected.\n"
        f"Error:\n{error}\n"
    )
    if previous_diff:
        label = "edit answer" if local_edit_format() == "search_replace" else "diff"
        text += f"\nPrevious {label} (fix it, do not repeat the mistake):\n{previous_diff}\n"
    return text


def _render_prompt(essential: str, files_text: str, handover: str, feedback: str = "") -> str:
    # Keep the expensive, run-stable repository snapshot first. llama-server
    # can then reuse its KV prefix while goals and correction feedback change.
    prompt = _render_stable_prefix(files_text) + f"Goal and instructions:\n{essential}\n\n"
    if handover:
        prompt += f"{handover}\n\n"
    if feedback:
        prompt += f"{feedback}\n"
    return prompt + (_SR_CLOSING if local_edit_format() == "search_replace" else _DIFF_CLOSING)


def _render_stable_prefix(files_text: str) -> str:
    """Deterministic portion preceding every changing instruction or error."""
    return (
        "Repository context:\n"
        f"Contents of target files (relevant parts):{files_text or ' none'}\n\n"
    )


def _extract_diff(text: str) -> str:
    fenced = re.search(r"```(?:diff)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else text
    starts = [p for p in (candidate.find("diff --git "), candidate.find("--- a/")) if p >= 0]
    return candidate[min(starts):].strip() + "\n" if starts else ""


# A SEARCH marker counts only at the start of a line: inside a unified diff
# every content line carries a ``+``/``-``/`` `` prefix, so a diff that edits
# text containing the marker never matches this.
_SR_MARKER_RE = re.compile(r"(?m)^<<<<<<< SEARCH[ \t]*\r?$")
_DIFF_HEADER_RE = re.compile(r"(?m)^(?:diff --git |--- (?:a/|/dev/null))")


def _is_search_replace_answer(text: str) -> bool:
    """True when *text* is structurally SEARCH/REPLACE rather than a unified diff.

    The decision is made from the structure of the answer, not its content: a
    line-start SEARCH marker must exist and must come before any line-start
    unified-diff header.  A SEARCH block whose text contains a diff header
    stays SEARCH/REPLACE; a diff whose hunks contain the marker stays a diff.
    """
    marker = _SR_MARKER_RE.search(text)
    if not marker:
        return False
    header = _DIFF_HEADER_RE.search(text)
    return header is None or marker.start() < header.start()


def _response_patch(text: str, working_dir: str, timeout: float,
                    allowed_paths: set[str] | None) -> EditDiff:
    """Convert the configured answer format to the worker's internal Git diff.

    Every successful path returns an :class:`EditDiff`, so the caller can read
    ``lenient_creates`` (#679) without guessing: SEARCH/REPLACE conversions
    carry the count from :func:`edits_to_diff`, raw unified diffs carry 0.
    Malformed answers still raise :class:`EditFormatError`.
    """
    if local_edit_format() == "search_replace" and _is_search_replace_answer(text):
        return _as_edit_diff(edits_to_diff(text, working_dir, timeout, allowed_paths))
    # A diff remains a supported escape hatch even when SEARCH/REPLACE is the prompt.
    diff = _extract_diff(text)
    if diff:
        return EditDiff(diff)
    if local_edit_format() == "diff":
        return EditDiff("")
    return _as_edit_diff(edits_to_diff(text, working_dir, timeout, allowed_paths))


def _as_edit_diff(patch: str) -> EditDiff:
    """Keep *patch*'s ``lenient_creates`` count; a plain string counts as 0."""
    if isinstance(patch, EditDiff):
        return patch
    return EditDiff(patch, lenient_creates=int(getattr(patch, "lenient_creates", 0) or 0))


# Context size and token counting

def _env_context() -> int | None:
    try:
        value = int(os.environ.get("LOCAL_MODEL_CONTEXT", ""))
    except ValueError:
        return None
    return value if value > 0 else None


async def discover_context_size(client: Any) -> tuple[int, str]:
    """``(n_ctx, source)`` from the server, ``LOCAL_MODEL_CONTEXT`` or the default."""
    probe = getattr(client, "context_size", None)
    if callable(probe):
        try:
            value = int(await probe())
            if value > 0:
                return value, "server"
        except Exception as exc:  # any failure means: use the configured fallback
            logger.info("llama-server /props unavailable (%s); using fallback context size", exc)
    env = _env_context()
    if env is not None:
        return env, "LOCAL_MODEL_CONTEXT"
    return DEFAULT_CONTEXT_TOKENS, "default"


class TokenCounter:
    """Counts with the server's ``/tokenize``; falls back to a safe estimate for the run."""

    def __init__(self, client: Any) -> None:
        self._exact: Callable[[str], Awaitable[int]] | None = getattr(client, "count_tokens", None)
        if not callable(self._exact):
            self._exact = None
        self.source = "tokenize" if self._exact else "estimate"

    async def __call__(self, text: str) -> int:
        if self._exact is not None:
            try:
                return int(await self._exact(text))
            except Exception as exc:
                logger.info("llama-server /tokenize unavailable (%s); estimating tokens", exc)
                self._exact = None
                self.source = "estimate"
        return math.ceil(len(text.encode("utf-8")) / SAFE_BYTES_PER_TOKEN)


@dataclass
class PromptPlan:
    prompt: str
    n_ctx: int
    n_ctx_source: str
    budget_tokens: int
    prompt_tokens: int
    token_source: str
    named_files: list[str] = field(default_factory=list)
    file_level: int = 0
    handover_tokens_kept: int = 0
    handover_cut: bool = False
    time_budget_tokens: int | None = None
    time_budget_limited: bool = False
    time_budget_exceeded: bool = False
    cold_time_limited: bool = False
    # max_tokens for the model calls on this prompt; the time budget may lower it.
    output_tokens: int = 0
    # Parts of the fitted prompt, kept for the correction rounds (#597).
    essential: str = field(default="", repr=False)
    files_text: str = field(default="", repr=False)
    handover: str = field(default="", repr=False)
    # #685: the handover exactly as sent in round 1. Correction rounds reuse it
    # verbatim (never refit it) so their prompt keeps round 1 as its prefix.
    handover_kept: str = field(default="", repr=False)
    counter: "TokenCounter | None" = field(default=None, repr=False)
    # Optional renderer for plans whose stable prefix is shared with a parent
    # run while their fresh file state lives in the tail (subtasks).
    prompt_renderer: Callable[[str, str], str] | None = field(default=None, repr=False)
    stable_prefix: str = field(default="", repr=False)
    # #685: the slot-cached tokens credited to the time budget, and the common
    # token prefix this prompt shares with the last prompt sent on the slot.
    cached_prefix_tokens: int = 0
    prefix_reuse_tokens: int = 0
    # #1155: what the last-resort context diet cut, so the replay log shows it.
    files_dropped: list[str] = field(default_factory=list)
    windows_kept: int = 0

    @property
    def prefix_reuse_ratio(self) -> float:
        return _reuse_ratio(self.prefix_reuse_tokens, self.prompt_tokens)

    def log_fields(self) -> dict[str, Any]:
        return {
            "n_ctx": self.n_ctx, "n_ctx_source": self.n_ctx_source,
            "budget_tokens": self.budget_tokens, "prompt_tokens": self.prompt_tokens,
            "token_source": self.token_source, "named_files": self.named_files,
            "file_level": self.file_level, "handover_tokens_kept": self.handover_tokens_kept,
            "handover_cut": self.handover_cut,
            "time_budget_tokens": self.time_budget_tokens,
            "time_budget_limited": self.time_budget_limited,
            "time_budget_exceeded": self.time_budget_exceeded,
            "cold_time_limited": self.cold_time_limited,
            "output_tokens": self.output_tokens,
            "cached_prefix_tokens": self.cached_prefix_tokens,
            "prefix_reuse_tokens": self.prefix_reuse_tokens,
            "prefix_reuse_ratio": self.prefix_reuse_ratio,
            "files_dropped": self.files_dropped,
            "windows_kept": self.windows_kept,
        }


def _reuse_ratio(reused: int, total: Any) -> float:
    if not isinstance(total, (int, float)) or isinstance(total, bool) or total <= 0:
        return 0.0
    return round(min(1.0, max(0.0, reused / total)), 4)


@dataclass(frozen=True)
class TimeBudget:
    """What one local call can afford within ``TIME_BUDGET_FRACTION`` of the timeout."""

    prompt_tokens: int
    output_tokens: int
    seconds: float


def time_budget(timeout: Any, max_output_tokens: int,
                rates: tuple[float | None, float | None],
                cached_prefix_tokens: int = 0) -> TimeBudget | None:
    """The prompt/output allowance from measured rates; ``None`` without both rates.

    #685: *cached_prefix_tokens* that llama-server already holds in the slot are
    not read again, so only the rest of the prompt is charged at the prompt
    rate: the ``prompt_tokens`` allowance grows by the cached amount. ``0``
    (the default) is the cold budget exactly as before.

    The generation reservation is capped at ``MAX_GENERATION_TIME_SHARE`` of the
    time, and ``output_tokens`` is lowered to what that reservation can produce.
    A slow generation rate therefore shortens the answer instead of zeroing the
    prompt budget (the bug that blocked experiment 689600ce).
    """
    prompt_rate, generation_rate = rates
    if not (isinstance(timeout, (int, float)) and math.isfinite(timeout) and timeout > 0):
        return None
    if not all(isinstance(r, (int, float)) and math.isfinite(r) and r > 0
               for r in (prompt_rate, generation_rate)):
        return None
    seconds = float(timeout) * TIME_BUDGET_FRACTION
    generation_seconds = min(max_output_tokens / generation_rate, seconds * MAX_GENERATION_TIME_SHARE)
    output_tokens = min(max_output_tokens,
                        max(MIN_OUTPUT_TOKENS, int(generation_seconds * generation_rate)))
    # The minimum useful answer can take slightly longer than the nominal
    # generation share at a slow measured rate. Charge that real estimate to
    # the call budget instead of silently exceeding the 80% target.
    generation_seconds = min(seconds, output_tokens / generation_rate)
    prompt_tokens = max(0, int((seconds - generation_seconds) * prompt_rate))
    if (isinstance(cached_prefix_tokens, (int, float)) and not isinstance(cached_prefix_tokens, bool)
            and math.isfinite(cached_prefix_tokens) and cached_prefix_tokens > 0):
        prompt_tokens += int(cached_prefix_tokens)
    return TimeBudget(prompt_tokens=prompt_tokens, output_tokens=output_tokens, seconds=seconds)


@dataclass(frozen=True)
class SentPrompt:
    """The last prompt the worker sent to llama-server, for cache-aware admission (#685)."""

    slot: int | None
    system: str
    prompt: str
    tokens_cached: int | None
    completed: bool

    def reusable_on(self, slot: Any, system: str) -> bool:
        """Whether the slot plausibly still holds this prompt for a call on *slot*.

        Only when the earlier call went to the same explicit ``id_slot``, ran to
        the end, used the same system message, and the server reported
        ``tokens_cached > 0`` (proof that it reuses prompt prefixes at all).
        """
        return (isinstance(self.slot, int) and not isinstance(self.slot, bool)
                and slot == self.slot and self.completed and system == self.system
                and isinstance(self.tokens_cached, (int, float)) and self.tokens_cached > 0)


async def common_prefix_tokens(client: Any, count: "TokenCounter", previous: str, current: str) -> int:
    """Length of the common token prefix of two prompts.

    With the server's ``/tokenize`` token ids (``client.tokenize``) the ids are
    compared directly. Otherwise the common text prefix, cut back to its last
    full line, is counted with *count* minus one boundary token - an
    under-estimate, so a cached prefix is never over-credited.
    """
    if not previous or not current:
        return 0
    tokenize = getattr(client, "tokenize", None)
    if callable(tokenize):
        try:
            old, new = await tokenize(previous), await tokenize(current)
            if isinstance(old, list) and isinstance(new, list):
                same = 0
                for a, b in zip(old, new):
                    if a != b:
                        break
                    same += 1
                return same
        except Exception as exc:
            logger.info("llama-server /tokenize ids unavailable (%s); estimating the shared prefix", exc)
    chars = 0
    for a, b in zip(previous, current):
        if a != b:
            break
        chars += 1
    if chars == len(previous) == len(current):
        return max(0, await count(current))
    cut = current.rfind("\n", 0, chars)
    if cut <= 0:
        return 0
    return max(0, await count(current[:cut + 1]) - 1)


async def _cut_to(text: str, limit: int, count: TokenCounter, marker: str = _CUT_MARKER) -> str:
    """The longest prefix of *text* (plus a cut marker) within *limit* tokens."""
    if limit <= 0 or not text:
        return ""
    tokens = await count(text)
    if tokens <= limit:
        return text
    keep = len(text)
    for _ in range(12):
        keep = int(keep * min(0.95, limit / max(tokens, 1) * 0.95))
        if keep <= 0:
            return ""
        candidate = text[:keep].rstrip() + marker
        tokens = await count(candidate)
        if tokens <= limit:
            return candidate
    return ""


async def _fit_part(text: str, budget: int, measure: Callable[[str], Awaitable[int]],
                    count: TokenCounter, marker: str = _CUT_MARKER) -> str:
    """The longest prefix of *text* whose rendered prompt (``measure``) stays in *budget*."""
    if not text:
        return ""
    limit = budget - await measure("") - 8  # the blank lines joining it
    for _ in range(6):
        kept = await _cut_to(text, limit, count, marker)
        if not kept or await measure(kept) <= budget:
            return kept
        limit -= max(16, limit // 10)
    return ""


# Rate re-probe (#772)

async def probe_rates(client: Any, rates: LocalModelRates,
                      max_tokens: int = PROBE_MAX_TOKENS, *, replace: bool = True) -> dict[str, Any]:
    """One tiny llama-server call whose ``timings`` go into *rates* (#772).

    By default the probe's sample replaces the suspect rate window
    (:meth:`LocalModelRates.record` with ``replace``); a probe that fails keeps
    the window and only adds its partial timings.

    Fixed ~150-token prompt, greedy with a fixed seed and ``cache_prompt`` off,
    so it measures real prompt processing and is comparable between probes.
    Returns ``{"stored", "timings", "wall_seconds"}``; a failed call still
    stores its partial timings, then the error propagates.
    """
    had_cache = hasattr(client, "cache_prompt")
    saved_cache = getattr(client, "cache_prompt", None)
    if had_cache:
        client.cache_prompt = False
    if hasattr(client, "last_timings"):
        client.last_timings = None
    options: dict[str, Any] = {}
    if _accepts_seed(client):
        options["seed"] = PROBE_SEED
    started = time.monotonic()
    timings: Any = None
    try:
        await client.complete(PROBE_PROMPT, system=_SYSTEM_PROMPT, temperature=0.0,
                              max_tokens=max_tokens, **options)
        timings = getattr(client, "last_timings", None)
        return {"stored": rates.record(timings, replace=replace), "timings": timings,
                "wall_seconds": time.monotonic() - started}
    except BaseException:
        timings = getattr(client, "last_timings", None)
        rates.record(timings)  # never raises; partial timings are real measurements
        raise
    finally:
        if had_cache:
            client.cache_prompt = saved_cache


def _rate_text(value: Any) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else "unknown"


def _hours(seconds: Any) -> str:
    if seconds is None:
        return "no sample"
    if seconds == math.inf:
        return "unknown age"
    return f"{seconds / 3600:.1f} h old"


async def _maybe_reprobe(client: Any, store: LocalModelRates,
                         rates: tuple[float | None, float | None], affordable_output: int,
                         useful: int) -> dict[str, Any]:
    """Run :func:`probe_rates` once if refusals repeat or the rates are old.

    Triggers: this would be the ``NEXUS_RATE_REPROBE_AFTER``-th refusal in a
    row (``<= 0`` disables), or the newest sample is older than
    ``NEXUS_RATE_MAX_AGE_H`` hours (``<= 0`` disables). Not within
    ``NEXUS_RATE_REPROBE_COOLDOWN_MIN`` minutes of the last probe. Never raises.
    """
    info: dict[str, Any] = {"probed": False}
    try:
        after = int(_env_number(ENV_RATE_REPROBE_AFTER, DEFAULT_RATE_REPROBE_AFTER))
        max_age_h = _env_number(ENV_RATE_MAX_AGE_H, DEFAULT_RATE_MAX_AGE_H)
        cooldown_min = _env_number(ENV_RATE_REPROBE_COOLDOWN_MIN, DEFAULT_RATE_REPROBE_COOLDOWN_MIN)
        refusals = store.consecutive_refusals()
        age = store.newest_sample_age()
        since_probe = store.seconds_since_probe()
        info.update(sample_age_seconds=age, consecutive_refusals=refusals,
                    seconds_since_probe=since_probe)
        reasons = []
        if after > 0 and refusals + 1 >= after:
            reasons.append("refusals")
        if max_age_h > 0 and age is not None and age > max_age_h * 3600:
            reasons.append("old_rates")
        if not reasons:
            info["skipped"] = "not_due"
            return info
        if since_probe is not None and since_probe < max(0.0, cooldown_min) * 60:
            info["skipped"] = "cooldown"
            return info
        info.update(probed=True, trigger="+".join(reasons), old_prompt_tokens_per_second=rates[0],
                    old_generation_tokens_per_second=rates[1],
                    old_affordable_output_tokens=affordable_output, min_useful_patch_tokens=useful)
        store.record_probe_attempt()
        try:
            result = await probe_rates(client, store)
        except Exception as exc:
            info.update(ok=False, error=(str(exc).strip() or type(exc).__name__)[:300])
        else:
            info.update(ok=bool(result.get("stored")), wall_seconds=result.get("wall_seconds"),
                        probe_rates=rates_from_timings(result.get("timings")))
            if not result.get("stored"):
                info["error"] = "the probe returned no usable timings"
        new_prompt, new_generation = store.medians()
        info.update(new_prompt_tokens_per_second=new_prompt,
                    new_generation_tokens_per_second=new_generation)
    except Exception as exc:  # the probe must never break prompt building
        logger.warning("rate re-probe failed", exc_info=True)
        info.setdefault("error", type(exc).__name__)
    return info


def _reprobe_note(info: dict[str, Any]) -> str:
    """The bounded ``[rates: ...]`` suffix of a refusal message (#772)."""
    age = _hours(info.get("sample_age_seconds")) if "sample_age_seconds" in info else "unknown age"
    if info.get("probed"):
        if info.get("ok"):
            measured = info.get("probe_rates") or {}
            probe = (f"re-probe measured generation "
                     f"{_rate_text(measured.get('generation_tokens_per_second'))} tok/s, "
                     f"prompt {_rate_text(measured.get('prompt_tokens_per_second'))} tok/s; "
                     f"medians now generation {_rate_text(info.get('new_generation_tokens_per_second'))}"
                     f" tok/s, still too slow")
        else:
            probe = "re-probe failed"
    elif info.get("skipped") == "cooldown":
        since = info.get("seconds_since_probe")
        probe = (f"last re-probe {since / 60:.0f} min ago (cooldown)"
                 if isinstance(since, (int, float)) else "re-probe in cooldown")
    elif info.get("skipped") == "not_due":
        probe = f"no re-probe yet ({info.get('consecutive_refusals', 0)} refusals in a row)"
    else:
        probe = "re-probe unavailable"
    return f" [rates: newest sample {age}; {probe}]"


async def _keep_best_windows(files: list[tuple[str, str]], keywords: set[str],
                             measure: Callable[[str], Awaitable[int]], count: TokenCounter,
                             context_budget: int) -> tuple[str, int, int] | None:
    """#1155 step (a): keep the best-scored excerpt windows until the prompt fits.

    Windows are ranked across all files by distinct keyword hits, then by
    whether they define a ``def``/``class`` the goal names; the best are kept
    while the rendered prompt stays within *context_budget*. Files with no kept
    window shrink to one omitted line. Returns ``(files_text, prompt_tokens,
    windows_kept)``, or ``None`` when even the omitted-line skeleton of every
    file overflows the budget.
    """
    radius = _FILE_LEVELS[-1][0] or 0
    per_file: list[tuple[list[str], str]] = []
    ranked: list[tuple[int, _Window]] = []
    for index, (path, content) in enumerate(files):
        lines = content.splitlines()
        omitted = f"\n--- {path} --- ({len(lines)} lines, not shown)"
        per_file.append((lines, omitted))
        ranked.extend((index, window) for window in _file_windows(lines, keywords, radius))
    skeleton = "".join(omitted for _lines, omitted in per_file)
    estimate = await measure(skeleton)
    if estimate > context_budget:
        return None
    # Best first: most distinct keyword hits, then a task-named def/class.
    ranked.sort(key=lambda item: (-item[1].hits, -item[1].named_def))
    kept: dict[int, list[_Window]] = {}
    block_tokens = [await count(omitted) for _lines, omitted in per_file]
    for index, window in ranked:
        if index in kept:
            # One more joined part group: a separator, the marker, the lines.
            chunk = (f"\n...[lines {window.start + 1}-{window.end}]\n"
                     + "\n".join(window.lines))
            delta = await count(chunk)
        else:
            block = _diet_block(files[index][0], len(per_file[index][0]), [window])
            delta = await count(block) - block_tokens[index]
        if estimate + delta > context_budget:
            continue
        kept.setdefault(index, []).append(window)
        block_tokens[index] += delta
        estimate += delta

    def render() -> str:
        return "".join(
            _diet_block(path, len(per_file[index][0]), kept.get(index, []))
            for index, (path, _content) in enumerate(files)
        )

    files_text = render()
    prompt_tokens = await measure(files_text)
    # The counter may not be additive; drop the worst kept windows until it fits.
    while prompt_tokens > context_budget and kept:
        for index, window in reversed(ranked):
            if window in kept.get(index, []):
                kept[index].remove(window)
                if not kept[index]:
                    del kept[index]
                break
        files_text = render()
        prompt_tokens = await measure(files_text)
    if prompt_tokens > context_budget:
        return None
    return files_text, prompt_tokens, sum(len(windows) for windows in kept.values())


async def _shrink_files(essential: str, files: list[tuple[str, str]], keywords: set[str],
                        likely_files: tuple[str, ...] | list[str], context_budget: int,
                        base_tokens: int, count: TokenCounter,
                        total: Callable[[str], Awaitable[int]]) -> tuple[str, int, list[str], int]:
    """#1155: fit the named files when even the smallest excerpt level overflows.

    (a) keeps the best-scored excerpt windows across all files; (b) when even
    that skeleton overflows, keeps only the ``Likely files:`` hint's files, or
    else the first two named files, and ranks again; when even those overflow,
    sends no file content at all - the instructions and the goal alone were
    already measured to fit, so this never raises ``context_too_small`` here.
    Returns ``(files_text, prompt_tokens, files_dropped, windows_kept)``.
    """

    async def measure(files_text: str) -> int:
        return await total(_render_prompt(essential, files_text, ""))

    fit = await _keep_best_windows(files, keywords, measure, count, context_budget)
    if fit is not None:
        files_text, prompt_tokens, windows_kept = fit
        return files_text, prompt_tokens, [], windows_kept
    hint = _hint_paths(essential, likely_files)
    kept_files = [item for item in files if _norm_path(item[0]) in hint] if hint else []
    if not kept_files:
        kept_files = files[:2]
    kept_paths = {path for path, _content in kept_files}
    dropped = [path for path, _content in files if path not in kept_paths]
    fit = await _keep_best_windows(kept_files, keywords, measure, count, context_budget)
    if fit is not None:
        files_text, prompt_tokens, windows_kept = fit
        return files_text, prompt_tokens, dropped, windows_kept
    return "", base_tokens, [path for path, _content in files], 0


async def build_prompt(task: str, working_dir: str, client: Any, *, max_output_tokens: int,
                       margin_tokens: int = CONTEXT_MARGIN_TOKENS,
                       rates: tuple[float | None, float | None] = (None, None),
                       admission: bool = True, cold: bool = True,
                       cached_prefix_tokens: int = 0,
                       likely_files: tuple[str, ...] = (),
                       rate_store: LocalModelRates | None = None,
                       on_reprobe: Callable[[dict[str, Any]], None] | None = None) -> PromptPlan:
    """Fit the local prompt into the server's context, or raise :class:`ContextTooSmallError`
    (or :class:`LocalTooSlowError` when *admission* is on and the rates cannot afford a patch).

    *likely_files* (#720) narrows the named files, see :func:`_hinted_files`.
    *cached_prefix_tokens* (#1164) is the part of the prompt a restored slot
    already holds; it is not charged against the time budget."""
    n_ctx, n_ctx_source = await discover_context_size(client)
    essential, handover = split_handover(task)
    return await build_prompt_parts(
        essential, handover, working_dir, client, max_output_tokens=max_output_tokens,
        margin_tokens=margin_tokens, n_ctx=n_ctx, n_ctx_source=n_ctx_source, rates=rates,
        admission=admission, cold=cold, cached_prefix_tokens=cached_prefix_tokens,
        likely_files=likely_files,
        rate_store=rate_store, on_reprobe=on_reprobe,
    )


async def build_prompt_parts(essential: str, handover: str, working_dir: str, client: Any, *,
                             max_output_tokens: int, n_ctx: int, n_ctx_source: str,
                             margin_tokens: int = CONTEXT_MARGIN_TOKENS,
                             counter: TokenCounter | None = None,
                             rates: tuple[float | None, float | None] = (None, None),
                             admission: bool = True, cold: bool = True,
                             cached_prefix_tokens: int = 0,
                             likely_files: tuple[str, ...] = (),
                             rate_store: LocalModelRates | None = None,
                             on_reprobe: Callable[[dict[str, Any]], None] | None = None,
                             ) -> PromptPlan:
    """:func:`build_prompt` for an already split task and an already known ``n_ctx``.

    *cached_prefix_tokens* (#685) is the part of the prompt the server's slot
    already holds; it is not charged against the time budget.

    *rate_store* (#772) is the store *rates* came from. With it, a refusal is
    counted and may first trigger one :func:`probe_rates` call (see
    :func:`_maybe_reprobe`); *on_reprobe* receives the ``rate_reprobe`` record."""
    count = counter or TokenCounter(client)
    # n_ctx is a hard limit; the time budget (#642) is a soft one. It cuts the
    # handover first, then the files, but never refuses the call: if even the
    # minimal prompt is over it, the minimal prompt is sent anyway
    # (``time_budget_exceeded``). Refusing would stop the worker from ever
    # making the call that measures a better rate - it could never recover.
    context_budget = n_ctx - max_output_tokens - margin_tokens
    allowance = time_budget(getattr(client, "timeout", None), max_output_tokens, rates,
                            cached_prefix_tokens)
    # #667 admission: a slow generation rate cannot be fixed by a smaller
    # prompt, so a call that cannot afford a useful answer is not made. The
    # Estimates are deliberately eligible here.  A zero-token TTFT stop has no
    # generation measurement, but its conservative fallback is exactly what
    # prevents the next call from repeating the same hopeless cycle.
    useful = _min_useful_patch_tokens()
    affordable_output = allowance.output_tokens if allowance is not None else max_output_tokens
    reprobe_note = ""
    if admission and affordable_output < useful and rate_store is not None:
        # #772: re-measure before refusing on possibly stale rates.
        probe = await _maybe_reprobe(client, rate_store, rates, affordable_output, useful)
        probe["admitted"] = False
        if probe.get("probed") and probe.get("ok"):
            # The probe replaced the slot, even when the original fit was warm.
            cached_prefix_tokens = 0
            rates = rate_store.medians()
            allowance = time_budget(getattr(client, "timeout", None), max_output_tokens, rates,
                                    cached_prefix_tokens)
            affordable_output = (allowance.output_tokens if allowance is not None
                                 else max_output_tokens)
            probe["affordable_output_tokens"] = affordable_output
            probe["admitted"] = affordable_output >= useful
        if probe.get("probed"):
            logger.info("rate_reprobe: %s", probe)
            if on_reprobe is not None:
                try:
                    on_reprobe(probe)
                except Exception:  # logging must never fail the run
                    logger.debug("rate_reprobe hook failed", exc_info=True)
        reprobe_note = _reprobe_note(probe)
    if admission and affordable_output < useful:
        if rate_store is not None:
            rate_store.record_refusal()  # never raises
        prompt_rate, generation_rate = rates
        rate_detail = (
            f"generation {generation_rate:.2f} tok/s, prompt {prompt_rate:.2f} tok/s, "
            f"{allowance.seconds:g}s of the {float(getattr(client, 'timeout')):g}s timeout, at most "
            f"{MAX_GENERATION_TIME_SHARE:.0%} of it for generation"
            if allowance is not None else f"configured max_output_tokens {max_output_tokens}"
        )
        raise LocalTooSlowError(
            f"{LOCAL_TOO_SLOW}: the time budget allows only {affordable_output} output tokens "
            f"({rate_detail}); a useful patch needs {useful}; "
            f"the local model was not called{reprobe_note}"
        )
    time_budget_tokens = allowance.prompt_tokens if allowance else None
    output_tokens = allowance.output_tokens if allowance else max_output_tokens
    budget = context_budget if time_budget_tokens is None else min(context_budget, time_budget_tokens)
    exceeded = False
    files = _hinted_files(essential, working_dir, likely_files)
    keywords = _keywords(essential)
    names = [path for path, _ in files]

    async def total(prompt: str) -> int:
        return await count(_SYSTEM_PROMPT) + await count(prompt)

    def too_small(detail: str, tokens: int) -> ContextTooSmallError:
        return ContextTooSmallError(
            f"{CONTEXT_TOO_SMALL}: {detail} need {tokens} tokens, but n_ctx {n_ctx} ({n_ctx_source}) "
            f"leaves {context_budget} for the prompt after {max_output_tokens} output and {margin_tokens} "
            "margin tokens; the local model was not called"
        )

    # 1. Instructions and goal - never cut.
    base_tokens = await total(_render_prompt(essential, "", ""))
    if base_tokens > context_budget:
        raise too_small("the instructions and the goal", base_tokens)
    if base_tokens > budget:
        budget, exceeded = base_tokens, True

    # 2. Named files, from whole to the essential excerpt. On the first call,
    # there is no cached prefix yet, so fit the files to the time budget as
    # well as n_ctx. Warm calls retain the historical n_ctx-only choice.
    files_text = ""
    level_used = 0
    cold_time_limited = False
    files_dropped: list[str] = []
    windows_kept = 0
    if files:
        file_budget = budget if cold and time_budget_tokens is not None else context_budget
        for level_used, level in enumerate(_FILE_LEVELS):
            files_text = _render_files(files, keywords, level)
            with_files = await total(_render_prompt(essential, files_text, ""))
            if with_files <= file_budget:
                break
            if with_files <= context_budget:
                cold_time_limited = True
        else:
            if with_files > context_budget:
                # #1155: diet the context instead of refusing. This runs only
                # where the old code raised context_too_small, so every prompt
                # that fits today (and its #685 cached prefix) stays
                # byte-identical.
                files_text, with_files, files_dropped, windows_kept = await _shrink_files(
                    essential, files, keywords, likely_files, context_budget,
                    base_tokens, count, total,
                )
                level_used = len(_FILE_LEVELS)  # beyond every excerpt level
                if with_files > file_budget:
                    cold_time_limited = True
            else:
                # The smallest excerpt still exceeds the soft time budget. Send it
                # so the worker can measure a better rate; n_ctx remains hard.
                budget, exceeded = with_files, True
        if with_files > budget:
            budget, exceeded = with_files, True

    # 3. The handover, cut from the end, re-checked on the rendered prompt.
    # #685: it leaves FEEDBACK_RESERVE_TOKENS free, so a correction round never
    # has to shorten it (which would change the prompt before the feedback and
    # throw away the slot's cached prefix).
    kept = await _fit_part(
        handover, budget - FEEDBACK_RESERVE_TOKENS,
        lambda h: total(_render_prompt(essential, files_text, h)), count,
    )

    prompt = _render_prompt(essential, files_text, kept)
    prompt_tokens = await total(prompt)
    if prompt_tokens > budget:  # only reachable if the counter is not additive at all
        if prompt_tokens > context_budget:
            raise too_small("the rendered prompt", prompt_tokens)
        exceeded = True
    handover_cut = bool(handover) and kept != handover
    # The full prompt is over the time budget: the time budget cut something
    # (it is the tighter limit) or the minimal prompt is already over it.
    limited = time_budget_tokens is not None and (
        exceeded or (time_budget_tokens < context_budget and (handover_cut or level_used > 0))
    )
    return PromptPlan(
        prompt=prompt, n_ctx=n_ctx, n_ctx_source=n_ctx_source, budget_tokens=budget,
        prompt_tokens=prompt_tokens, token_source=count.source, named_files=names,
        file_level=level_used, handover_tokens_kept=await count(kept) if kept else 0,
        handover_cut=handover_cut,
        time_budget_tokens=time_budget_tokens, time_budget_limited=limited,
        time_budget_exceeded=exceeded, cold_time_limited=cold_time_limited,
        output_tokens=output_tokens,
        essential=essential, files_text=files_text, handover=handover, handover_kept=kept,
        counter=count, stable_prefix=_render_stable_prefix(files_text),
        cached_prefix_tokens=max(0, int(cached_prefix_tokens or 0)) if allowance else 0,
        files_dropped=files_dropped, windows_kept=windows_kept,
    )


@dataclass
class FeedbackPrompt:
    prompt: str
    prompt_tokens: int
    error_chars: int
    diff_cut: bool
    handover_tokens_kept: int


async def build_feedback_prompt(plan: PromptPlan, client: Any, *, round_no: int, error: str,
                                previous_diff: str, budget: int | None = None) -> FeedbackPrompt:
    """The fitted prompt plus one bounded feedback section, within ``plan.budget_tokens``.

    Priority: instructions+goal, named files and handover exactly as sent in
    round 1, then the error (at most ``FEEDBACK_ERROR_CHARS``), then the previous
    diff cut from the end. ``n_ctx`` is not read again. *budget* overrides
    ``plan.budget_tokens`` (#685: a warm slot affords more); the caller keeps it
    within ``n_ctx``.

    Layout (#685): the feedback section follows everything of round 1 except the
    closing format line, and the handover is ``plan.handover_kept`` verbatim -
    never refitted - so round 1's prompt up to there is always a prefix of this
    one and llama-server can reuse it. The room for the feedback was reserved
    by the first fit (``FEEDBACK_RESERVE_TOKENS``); if it still does not fit,
    the diff and then the error shrink, never the handover.
    """
    count = plan.counter or TokenCounter(client)
    budget = plan.budget_tokens if budget is None else budget
    system_tokens = await count(_SYSTEM_PROMPT)
    handover = plan.handover_kept

    def render(handover: str, feedback: str) -> str:
        if plan.prompt_renderer is not None:
            return plan.prompt_renderer(handover, feedback)
        return _render_prompt(plan.essential, plan.files_text, handover, feedback)

    async def total(err: str, diff: str) -> int:
        feedback = _render_feedback(round_no, err, diff) if err else ""
        return system_tokens + await count(render(handover, feedback))

    err = error.strip() or "unknown error"
    if len(err) > FEEDBACK_ERROR_CHARS:
        err = err[:FEEDBACK_ERROR_CHARS].rstrip() + _ERROR_CUT_MARKER
    if await total(err, "") > budget:
        err = await _fit_part(err, budget, lambda e: total(e, ""), count, _ERROR_CUT_MARKER)
    diff = ""
    if err:
        diff = await _fit_part(previous_diff, budget, lambda d: total(err, d), count, _DIFF_CUT_MARKER)
    tokens = await total(err, diff)
    if tokens > budget:  # counter not additive: shrink the feedback, never the handover
        diff = ""
        tokens = await total(err, "")
        if tokens > budget:
            err = ""
            tokens = await total("", "")
    feedback = _render_feedback(round_no, err, diff) if err else ""
    return FeedbackPrompt(
        prompt=render(handover, feedback),
        prompt_tokens=tokens, error_chars=len(err),
        diff_cut=bool(previous_diff) and diff != previous_diff,
        handover_tokens_kept=await count(handover) if handover else 0,
    )


# Splitting a task into small subtasks (#598)

@dataclass(frozen=True)
class Subtask:
    goal: str
    files: tuple[str, ...]
    tests: tuple[str, ...] = ()


class PlanUnusable(ValueError):
    """A planner's answer is not a usable ordered list of small subtasks."""


@dataclass
class SplitOutcome:
    """What was logged as ``local_task_split`` / ``local_task_split_result``."""

    split: bool = False
    planner: str = ""  # "local", "free_tier" or "" (not split)
    planner_model: str = ""
    reason: str = ""
    subtasks: list[Subtask] = field(default_factory=list)
    succeeded: int = 0
    failed_subtask: int | None = None
    free_tier_calls: int = 0
    model_timed_out: bool = False

    def log_fields(self) -> dict[str, Any]:
        return {
            "split": self.split, "planner": self.planner, "planner_model": self.planner_model,
            "reason": self.reason, "subtasks": len(self.subtasks),
            "subtasks_succeeded": self.succeeded, "failed_subtask": self.failed_subtask,
            "free_tier_calls": self.free_tier_calls, "model_timed_out": self.model_timed_out,
        }


ENV_TASK_SPLIT = "LOCAL_TASK_SPLIT"
ENV_TEST_FIRST = "LOCAL_TEST_FIRST"
ENV_EDIT_FORMAT = "LOCAL_EDIT_FORMAT"
MAX_SUBTASKS = 6
MAX_SUBTASK_FILES = 2
MAX_SUBTASK_TESTS = 3
PLAN_MAX_TOKENS = 1024
NAMED_TEST_TIMEOUT_SECONDS = 300.0
# The neutral system message is part of llama-server's cached prefix. Planning
# and patching deliberately share it; format-specific rules live in the user
# message so they cannot conflict.
_PLAN_SYSTEM_PROMPT = _SYSTEM_PROMPT
_PLAN_INSTRUCTIONS = (
    "Split the coding task below into an ordered list of small subtasks for a small local "
    f"model. At most {MAX_SUBTASKS} subtasks. Each subtask is one small change to one or two "
    "files (repository-relative paths) and must leave the code compiling. A later subtask "
    "sees the changes of the earlier ones. Name test files only if they already exist or an "
    "earlier or the same subtask creates them. Tests are only run, never edited: a "
    "subtask that must change a test file lists it in files.\n"
    "Answer with JSON only, no prose, in exactly this shape:\n"
    '{"subtasks": [{"goal": "what to change", "files": ["path/a.py"], '
    '"tests": ["tests/test_a.py"]}]}'
)
_FREE_TIER_ESSENTIAL_CHARS = 12000
_FREE_TIER_HANDOVER_CHARS = 6000


ENV_LOCAL_SAMPLES = "NEXUS_LOCAL_SAMPLES"
ENV_SAMPLE_TEMPERATURES = "NEXUS_LOCAL_SAMPLE_TEMPERATURES"
DEFAULT_SAMPLE_TEMPERATURES: tuple[float, ...] = (0.4, 0.7, 1.0)
MAX_LOCAL_SAMPLES = 8
# Seeds of the sampled candidates: SAMPLE_SEED_BASE + candidate index, so a
# replay of the same prompt draws the same candidates.
SAMPLE_SEED_BASE = 639
_SAMPLE_WORKTREE_PREFIX = "nexus-local-sample-"
# Large repository-local installations are shared read-only in practice. They
# are ignored by Git and therefore are not populated by ``git worktree add``.
_SAMPLE_DEPENDENCY_DIRS = (".venv", "venv", "node_modules")


def local_samples() -> int:
    """``NEXUS_LOCAL_SAMPLES`` (default 1), clamped to 1..``MAX_LOCAL_SAMPLES``."""
    try:
        value = int(os.environ.get(ENV_LOCAL_SAMPLES, "").strip() or 1)
    except ValueError:
        return 1
    return max(1, min(MAX_LOCAL_SAMPLES, value))


def sample_temperatures() -> tuple[float, ...]:
    """``NEXUS_LOCAL_SAMPLE_TEMPERATURES`` (comma separated, 0..2), else the default spread."""
    raw = os.environ.get(ENV_SAMPLE_TEMPERATURES, "")
    values: list[float] = []
    for part in raw.split(","):
        try:
            value = float(part)
        except ValueError:
            continue
        if math.isfinite(value) and 0.0 <= value <= 2.0:
            values.append(value)
    return tuple(values) or DEFAULT_SAMPLE_TEMPERATURES


def sample_schedule(samples: int, spread: tuple[float, ...] = DEFAULT_SAMPLE_TEMPERATURES
                    ) -> list[tuple[float, int | None]]:
    """``(temperature, seed)`` per candidate: the first greedy without seed, then the spread."""
    spread = tuple(spread) or DEFAULT_SAMPLE_TEMPERATURES
    schedule: list[tuple[float, int | None]] = [(0.0, None)]
    for index in range(1, max(1, samples)):
        schedule.append((float(spread[(index - 1) % len(spread)]), SAMPLE_SEED_BASE + index))
    return schedule


def task_split_enabled() -> bool:
    """``LOCAL_TASK_SPLIT`` (default on); ``0``/``false``/``off`` runs one-shot."""
    return os.environ.get(ENV_TASK_SPLIT, "1").strip().lower() not in {"0", "false", "no", "off"}


def local_edit_format() -> str:
    """Configured model answer format; SEARCH/REPLACE is the safe default."""
    configured = os.environ.get(ENV_EDIT_FORMAT, "search_replace").strip().lower()
    return "diff" if configured == "diff" else "search_replace"


_NEW_FILE_RE = re.compile(r"(?m)^NEW FILE:\s*(\S+)")
MAX_GRAMMAR_PATHS = 64


def sr_grammar_paths(plan: PromptPlan, working_dir: str,
                     allowed_paths: set[str] | None = None) -> list[str]:
    """Return the bounded repository paths a generated SR answer may edit."""
    if allowed_paths is not None:
        candidates = list(allowed_paths)
    else:
        candidates = list(plan.named_files) + _NEW_FILE_RE.findall(plan.essential)
        candidates += [match.group(1) for match in _PATH_RE.finditer(plan.essential)]
    root = Path(working_dir).resolve()
    paths: list[str] = []
    for path in candidates:
        if path in paths or not usable_path(path):
            continue
        full = (root / path).resolve()
        if root not in full.parents or full.is_dir():
            continue
        paths.append(path)
    return paths[:MAX_GRAMMAR_PATHS]


def patch_grammar(plan: PromptPlan, working_dir: str,
                  allowed_paths: set[str] | None = None) -> str | None:
    """Build the grammar only for enabled SEARCH/REPLACE patch generation."""
    if local_edit_format() != "search_replace" or not sr_grammar_enabled():
        return None
    paths = sr_grammar_paths(plan, working_dir, allowed_paths)
    return build_sr_grammar(paths) if paths else None


def test_first_enabled() -> bool:
    """``LOCAL_TEST_FIRST`` (default off); explicit truthy values enable it."""
    return os.environ.get(ENV_TEST_FIRST, "").strip().lower() in {"1", "true", "yes", "on"}


def _render_plan_prompt(essential: str, names: list[str], handover: str) -> str:
    prompt = f"{_PLAN_INSTRUCTIONS}\n\nTask:\n{essential}\n\n"
    prompt += f"Files named in the task: {', '.join(names) if names else 'none'}\n\n"
    if handover:
        prompt += f"{handover}\n\n"
    return prompt + "Return only the JSON object."


def _relative_path(value: Any, root: Path, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PlanUnusable(f"{what} is not a path")
    path = value.strip().replace("\\", "/")
    if path.startswith("./"):
        path = path[2:]
    if path.startswith("/") or ".." in path.split("/") or _inside(root, path) is None:
        raise PlanUnusable(f"{what} {value!r} is not inside the repository")
    return path


def parse_plan(text: str, working_dir: str) -> list[Subtask]:
    """The ordered subtasks in a planner answer, or raise :class:`PlanUnusable`."""
    import json

    fenced = re.search(r"```(?:json)?\s*\n(.*?)```", text or "", re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else (text or "")
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end <= start:
        raise PlanUnusable("no JSON object in the answer")
    try:
        data = json.loads(candidate[start:end + 1])
    except ValueError as exc:
        raise PlanUnusable(f"invalid JSON: {exc}") from exc
    raw = data.get("subtasks") if isinstance(data, dict) else None
    if not isinstance(raw, list) or not raw:
        raise PlanUnusable("no subtasks list")
    if len(raw) > MAX_SUBTASKS:
        raise PlanUnusable(f"{len(raw)} subtasks, at most {MAX_SUBTASKS} allowed")
    root = Path(working_dir).resolve()
    subtasks: list[Subtask] = []
    for number, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise PlanUnusable(f"subtask {number} is not an object")
        goal = item.get("goal")
        if not isinstance(goal, str) or not goal.strip():
            raise PlanUnusable(f"subtask {number} has no goal")
        files = item.get("files")
        if isinstance(files, str):
            files = [files]
        if not isinstance(files, list) or not 1 <= len(files) <= MAX_SUBTASK_FILES:
            raise PlanUnusable(f"subtask {number} must name 1 to {MAX_SUBTASK_FILES} files")
        paths = tuple(dict.fromkeys(_relative_path(f, root, f"subtask {number} file") for f in files))
        tests = item.get("tests") or []
        if isinstance(tests, str):
            tests = [tests]
        if not isinstance(tests, list) or len(tests) > MAX_SUBTASK_TESTS:
            raise PlanUnusable(f"subtask {number} names more than {MAX_SUBTASK_TESTS} tests")
        named_tests: list[str] = []
        for test in tests:
            if not isinstance(test, str):
                raise PlanUnusable(f"subtask {number} test is not a path")
            path, _, node = test.strip().partition("::")
            path = _relative_path(path, root, f"subtask {number} test")
            if not path.endswith(".py"):
                raise PlanUnusable(f"subtask {number} test {test!r} is not a .py file")
            named_tests.append(f"{path}::{node}" if node else path)
        subtasks.append(Subtask(goal=goal.strip()[:2000], files=paths, tests=tuple(named_tests)))
    return subtasks


def free_tier_plan(prompt: str, *, models: list[Any] | None = None, transport: Any | None = None) -> Any:
    """Exactly one call to the first available free registry model, never a paid one.

    Returns the :class:`modules.model_registry.ChatResult`, or ``None`` when no free
    model is configured. A failed call is not retried on another model: the codex
    finding on experiment 26c4f98d was a loop over paid providers.
    """
    from modules import model_registry

    pool = models if models is not None else model_registry.load_models()
    free = [m for m in model_registry.candidates(pool, role="planning", max_cost="free") if m.cost == "free"]
    if not free:
        return None
    return model_registry.chat(free[0], prompt, max_tokens=PLAN_MAX_TOKENS, transport=transport)


# Applying, checking and rolling back one round's patch

class RollbackError(RuntimeError):
    """The working tree could not be restored to its pre-round state."""


class _PatchRejected(Exception):
    def __init__(self, outcome: str, reason: str) -> None:
        super().__init__(reason)
        self.outcome = outcome
        self.reason = reason


_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')


def _unquote(path: str) -> str:
    """Undo git's C-style path quoting (``"a/t\\303\\244b"``)."""
    path = path.strip()
    match = _QUOTED_RE.fullmatch(path)
    if not match:
        return path
    raw = match.group(1).encode("latin-1", errors="backslashreplace")
    return codecs.escape_decode(raw)[0].decode("utf-8", errors="replace")


def _strip_prefix(path: str) -> str | None:
    """Strip git apply's default ``-p1`` component; ``None`` for ``/dev/null``."""
    path = _unquote(path)
    if path == "/dev/null" or not path:
        return None
    return path.split("/", 1)[1] if "/" in path else None


def patch_paths(patch: str) -> set[str]:
    """Every path a patch may touch: old and new names, created and deleted files."""
    paths: set[str] = set()
    for line in patch.splitlines():
        if line.startswith(("--- ", "+++ ")):
            target = line[4:]
            if not target.startswith('"'):
                target = target.split("\t", 1)[0]
            found = _strip_prefix(target)
            if found:
                paths.add(found)
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            paths.add(_unquote(line.split(" ", 2)[2]))
        elif line.startswith("diff --git "):
            rest = line[len("diff --git "):]
            quoted = _QUOTED_RE.findall(rest)
            if len(quoted) == 2:
                candidates = [f'"{q}"' for q in quoted]
            else:
                match = re.match(r"^(a/.+?) (b/.+)$", rest)
                candidates = list(match.groups()) if match else []
            for candidate in candidates:
                found = _strip_prefix(candidate)
                if found:
                    paths.add(found)
    return paths


def _inside(root: Path, rel: str) -> Path | None:
    full = (root / rel)
    try:
        resolved = full.parent.resolve() / full.name
    except OSError:
        return None
    return full if root == resolved or root in resolved.parents else None


@dataclass
class _Snapshot:
    """The pre-round state of the paths a patch touches."""

    root: Path
    files: dict[str, tuple[str, bytes, int] | None]
    new_dirs: list[Path]
    status: str


def _git_status(working_dir: str, timeout: float) -> str:
    done = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=working_dir, capture_output=True, timeout=timeout,
    )
    if done.returncode != 0:
        raise RollbackError(f"git status failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout.decode("utf-8", errors="replace")


def _read_state(full: Path) -> tuple[str, bytes, int] | None:
    if full.is_symlink():
        return ("link", os.readlink(full).encode(), 0)
    if full.is_file():
        return ("file", full.read_bytes(), stat.S_IMODE(full.stat().st_mode))
    if full.exists():
        return ("other", b"", 0)
    return None


def take_snapshot(working_dir: str, paths: set[str], timeout: float) -> _Snapshot:
    root = Path(working_dir).resolve()
    files: dict[str, tuple[str, bytes, int] | None] = {}
    new_dirs: set[Path] = set()
    for rel in paths:
        full = _inside(root, rel)
        if full is None:
            continue  # git apply refuses paths outside the tree
        state = _read_state(full)
        files[rel] = state
        if state is None:
            parent = full.parent
            while parent != root and root in parent.parents and not parent.exists():
                new_dirs.add(parent)
                parent = parent.parent
    ordered = sorted(new_dirs, key=lambda d: len(d.parts), reverse=True)
    return _Snapshot(root=root, files=files, new_dirs=ordered, status=_git_status(working_dir, timeout))


def restore_snapshot(snapshot: _Snapshot, timeout: float) -> None:
    """Put every touched path back as it was before the round, then verify it."""
    try:
        for rel, state in snapshot.files.items():
            full = snapshot.root / rel
            if state is not None and state[0] == "other":
                continue  # a directory or special file: git apply does not replace those
            if full.is_symlink() or full.is_file():
                full.unlink()
            elif full.is_dir():
                shutil.rmtree(full)
            if state is None:
                continue
            kind, data, mode = state
            full.parent.mkdir(parents=True, exist_ok=True)
            if kind == "link":
                os.symlink(data.decode(), full)
            else:
                full.write_bytes(data)
                os.chmod(full, mode)
        for directory in snapshot.new_dirs:
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
    except OSError as exc:
        raise RollbackError(f"could not restore the working tree: {exc}") from exc
    changed = [rel for rel, state in snapshot.files.items() if _read_state(snapshot.root / rel) != state]
    if changed:
        raise RollbackError(f"working tree differs after rollback: {', '.join(sorted(changed))}")
    if _git_status(str(snapshot.root), timeout) != snapshot.status:
        raise RollbackError("git status differs after rollback")


def _compile_check(working_dir: str, paths: list[str], timeout: float) -> str | None:
    """``None`` when every file compiles, else the compiler's error text."""
    if not paths:
        return None
    with tempfile.TemporaryDirectory(prefix="local-worker-pyc-") as cache:
        # -I: the repo's own modules cannot shadow py_compile; bytecode goes to *cache*,
        # so no __pycache__ is left in the working tree.
        done = subprocess.run(
            [sys.executable, "-I", "-X", f"pycache_prefix={cache}", "-m", "py_compile", *paths],
            cwd=working_dir, text=True, capture_output=True, timeout=timeout,
        )
    if done.returncode == 0:
        return None
    return (done.stderr.strip() or done.stdout.strip() or f"py_compile exited {done.returncode}")


def _git_apply(args: list[str], working_dir: str, patch: str, timeout: float) -> str | None:
    done = subprocess.run(["git", "apply", *args, "-"], cwd=working_dir, input=patch,
                          text=True, capture_output=True, timeout=timeout)
    if done.returncode == 0:
        return None
    # Small models commonly produce correct hunks with stale line counts.  Git
    # can reconstruct those counts without weakening context matching.
    if "--recount" not in args:
        retried = subprocess.run(["git", "apply", *args, "--recount", "-"], cwd=working_dir,
                                 input=patch, text=True, capture_output=True, timeout=timeout)
        if retried.returncode == 0:
            return None
        done = retried
    return done.stderr.strip() or done.stdout.strip() or "unknown git apply error"


def run_named_tests(working_dir: str, tests: list[str] | tuple[str, ...], timeout: float) -> str | None:
    """``None`` when the named tests pass, else why not (#598).

    No bytecode or pytest cache is written, so a rollback leaves the tree as it was.
    """
    return run_named_tests_detail(working_dir, tests, timeout)[0]


_PYTEST_FAIL_RE = re.compile(r"\b(\d+) (?:failed|errors?)\b")
_UNITTEST_FAIL_RE = re.compile(r"\b(?:failures|errors)=(\d+)")


def failing_test_count(output: str, tests: list[str] | tuple[str, ...]) -> int:
    """How many tests failed according to a pytest/unittest summary in *output*.

    Unknown (no summary, a crash, a timeout): one per named test, at least one.
    """
    found = sum(int(n) for n in _PYTEST_FAIL_RE.findall(output))
    found += sum(int(n) for n in _UNITTEST_FAIL_RE.findall(output))
    return found if found > 0 else max(1, len(tests))


def run_named_tests_detail(working_dir: str, tests: list[str] | tuple[str, ...],
                           timeout: float) -> tuple[str | None, int]:
    """:func:`run_named_tests` plus the number of failing tests (#639)."""
    if not tests:
        return None, 0
    root = Path(working_dir).resolve()
    pytest_tests = [test for test in tests if "::" in test or test.endswith(".py")]
    unittest_tests = [test for test in tests if test not in pytest_tests]
    for test in pytest_tests:
        path = test.split("::", 1)[0]
        full = _inside(root, path)
        if full is None or not full.is_file():
            return f"named test {test} not found", max(1, len(tests))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    limit = min(timeout, NAMED_TEST_TIMEOUT_SECONDS)
    try:
        commands = []
        if pytest_tests:
            commands.append([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *pytest_tests])
        if unittest_tests:
            commands.append([sys.executable, "-B", "-m", "unittest", "-q", *unittest_tests])
        results = [subprocess.run(worker_command(command), cwd=working_dir, env=env, text=True,
                                  capture_output=True, timeout=limit) for command in commands]
    except subprocess.TimeoutExpired:
        return f"named tests timed out after {limit:g}s: {', '.join(tests)}", max(1, len(tests))
    failures = [done for done in results if done.returncode != 0]
    if not failures:
        return None, 0
    failed = failures[0]
    count = sum(failing_test_count(done.stdout + "\n" + done.stderr, tests) for done in failures)
    output = (failed.stdout + "\n" + failed.stderr).strip()
    return f"named test runner exited {failed.returncode}:\n{output[-FEEDBACK_ERROR_CHARS:]}", count


def _generated_test_path(test_ids: list[str], working_dir: str) -> Path | None:
    """Recover the generated module path from ``module.Class.method`` IDs."""
    if not test_ids:
        return None
    module = test_ids[0].rsplit(".", 2)[0]
    if not module or any(test.rsplit(".", 2)[0] != module for test in test_ids):
        return None
    root = Path(working_dir).resolve()
    return _inside(root, module.replace(".", "/") + ".py")


def _install_generated_test(target: Path, content: str) -> bool:
    """Atomically install a generated test without replacing an existing file.

    The temporary file lives beside *target*, so linking it into place is an
    atomic same-filesystem operation.  ``False`` means another file already
    occupied the target; in all cases the private temporary file is removed.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent,
    )
    temporary = Path(temporary_name)
    stream = None
    try:
        stream = os.fdopen(fd, "w", encoding="utf-8")
        fd = -1  # ownership passed to the stream
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
        stream.close()
        stream = None
        try:
            os.link(temporary, target)
        except FileExistsError:
            return False
        return True
    finally:
        try:
            if stream is not None:
                stream.close()
        finally:
            try:
                if fd >= 0:
                    os.close(fd)
            finally:
                temporary.unlink(missing_ok=True)


def apply_and_check(patch: str, working_dir: str, timeout: float, *,
                    allowed_paths: set[str] | None = None,
                    tests: list[str] | tuple[str, ...] = ()) -> None:
    """Apply *patch* and compile its ``.py`` files, or roll back and raise.

    For a subtask (#598) the patch may only touch *allowed_paths*, and the named
    *tests* must pass after it is applied.

    Raises :class:`_PatchRejected` after a successful rollback, and
    :class:`RollbackError` when the tree could not be restored.
    """
    if not patch:
        raise _PatchRejected("no_diff", "local model did not return a unified diff")
    if allowed_paths is not None:
        outside = sorted(patch_paths(patch) - allowed_paths)
        if outside:
            raise _PatchRejected(
                "outside_subtask",
                f"local model patch touches files outside this subtask: {', '.join(outside)}; "
                f"only change {', '.join(sorted(allowed_paths))}",
            )
    reason = _git_apply(["--check"], working_dir, patch, timeout)
    if reason is not None:
        raise _PatchRejected("does_not_apply", f"local model patch does not apply: {reason}")
    paths = patch_paths(patch)
    snapshot = take_snapshot(working_dir, paths, timeout)
    try:
        reason = _git_apply([], working_dir, patch, timeout)
        if reason is not None:
            raise _PatchRejected("apply_failed", f"local model patch failed to apply: {reason}")
        root = snapshot.root
        changed_py = sorted(rel for rel in snapshot.files
                            if rel.endswith(".py") and (root / rel).is_file() and not (root / rel).is_symlink()
                            and _read_state(root / rel) != snapshot.files[rel])
        reason = _compile_check(working_dir, changed_py, timeout)
        if reason is not None:
            raise _PatchRejected("compile_failed", f"local model patch breaks py_compile: {reason}")
        reason = run_named_tests(working_dir, tests, timeout)
        if reason is not None:
            raise _PatchRejected("tests_failed", f"named tests fail after the patch: {reason}")
    except BaseException:
        restore_snapshot(snapshot, timeout)
        raise


# Best-of-N candidates (#639)

# How far a candidate got; a higher stage is a better fallback.
_STAGE_NONE, _STAGE_APPLIED, _STAGE_COMPILED, _STAGE_PASSED = range(4)
_OUTCOME_STAGE = {
    "no_diff": _STAGE_NONE, "edit_format": _STAGE_NONE,
    "outside_subtask": _STAGE_NONE, "does_not_apply": _STAGE_NONE,
    "apply_failed": _STAGE_NONE, "compile_failed": _STAGE_APPLIED, "tests_failed": _STAGE_COMPILED,
    "applied": _STAGE_PASSED,
}


@dataclass
class CandidateCheck:
    """The outcome of applying, compiling and testing one candidate patch."""

    outcome: str
    reason: str = ""
    stage: int = _STAGE_NONE
    failing_tests: int = 0
    # The check that decided a passing candidate: "tests", "compile" or "apply".
    decided_by: str = ""

    @property
    def applied(self) -> bool:
        return self.stage >= _STAGE_APPLIED

    @property
    def compiled(self) -> bool:
        return self.stage >= _STAGE_COMPILED

    @property
    def passed(self) -> bool:
        return self.stage >= _STAGE_PASSED


def _decided_by(tests: Any, changed_py: Any) -> str:
    return "tests" if tests else "compile" if changed_py else "apply"


def check_rejection(exc: _PatchRejected, tests: list[str] | tuple[str, ...]) -> CandidateCheck:
    """A :class:`CandidateCheck` for a patch :func:`apply_and_check` rejected."""
    stage = _OUTCOME_STAGE.get(exc.outcome, _STAGE_NONE)
    failing = failing_test_count(exc.reason, tests) if exc.outcome == "tests_failed" else 0
    return CandidateCheck(exc.outcome, exc.reason, stage, failing)


def _git_output(args: list[str], working_dir: str, timeout: float) -> str:
    done = subprocess.run(["git", *args], cwd=working_dir, text=True,
                          capture_output=True, timeout=timeout)
    if done.returncode:
        raise OSError(done.stderr.strip() or done.stdout.strip() or
                      f"git {' '.join(args)} exited {done.returncode}")
    return done.stdout


def _overlay_working_state(source: Path, target: Path, timeout: float) -> None:
    """Make a fresh worktree reflect *source*'s tracked and untracked state.

    This is intentionally file based rather than a diff: it preserves symlinks,
    untracked generated tests and deletions, including changes from an earlier
    local subtask. Ignored dependency installations are linked separately.
    """
    listed = _git_output(["ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         str(source), timeout)
    for rel in listed.split("\0"):
        if not rel:
            continue
        src = source / rel
        dst = target / rel
        if not src.exists() and not src.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink(missing_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if src.is_symlink():
            os.symlink(os.readlink(src), dst)
        elif src.is_dir():
            shutil.copytree(src, dst, symlinks=True)
        else:
            shutil.copy2(src, dst)
    for name in _SAMPLE_DEPENDENCY_DIRS:
        src, dst = source / name, target / name
        if (src.is_dir() or src.is_symlink()) and not (dst.exists() or dst.is_symlink()):
            os.symlink(src.resolve(), dst, target_is_directory=True)


def _remove_sample_worktree(source: str, tree: Path, parent: Path, timeout: float) -> None:
    """Best-effort removal plus registry pruning, safe after partial setup."""
    try:
        try:
            subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=source,
                           text=True, capture_output=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            pass
    finally:
        shutil.rmtree(parent, ignore_errors=True)
        # If setup/removal died halfway, do not leave a registration that makes
        # a retry accumulate broken worktrees.
        try:
            subprocess.run(["git", "worktree", "prune"], cwd=source, text=True,
                           capture_output=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            pass


def check_in_worktree(patch: str, working_dir: str, timeout: float, *,
                      allowed_paths: set[str] | None = None,
                      tests: list[str] | tuple[str, ...] = (),
                      tmp_root: str | None = None) -> CandidateCheck:
    """Apply, compile and test *patch* in a faithful throwaway Git worktree."""
    if not patch:
        return CandidateCheck("no_diff", "local model did not return a unified diff")
    if allowed_paths is not None:
        outside = sorted(patch_paths(patch) - allowed_paths)
        if outside:
            return CandidateCheck(
                "outside_subtask",
                f"local model patch touches files outside this subtask: {', '.join(outside)}; "
                f"only change {', '.join(sorted(allowed_paths))}",
            )
    parent = Path(tempfile.mkdtemp(prefix=_SAMPLE_WORKTREE_PREFIX, dir=tmp_root))
    tree = parent / "tree"
    try:
        _git_output(["worktree", "add", "--detach", str(tree), "HEAD"], working_dir, timeout)
        _overlay_working_state(Path(working_dir).resolve(), tree, timeout)
        reason = _git_apply(["--check"], str(tree), patch, timeout)
        if reason is not None:
            return CandidateCheck("does_not_apply", f"local model patch does not apply: {reason}")
        root = tree.resolve()
        paths = patch_paths(patch)
        before = {rel: _read_state(full) for rel in paths if (full := _inside(root, rel)) is not None}
        reason = _git_apply([], str(tree), patch, timeout)
        if reason is not None:
            return CandidateCheck("apply_failed", f"local model patch failed to apply: {reason}")
        changed_py = sorted(rel for rel in before
                            if rel.endswith(".py") and (root / rel).is_file() and not (root / rel).is_symlink()
                            and _read_state(root / rel) != before[rel])
        reason = _compile_check(str(tree), changed_py, timeout)
        if reason is not None:
            return CandidateCheck("compile_failed", f"local model patch breaks py_compile: {reason}",
                                  _STAGE_APPLIED)
        reason, failing = run_named_tests_detail(str(tree), tests, timeout)
        if reason is not None:
            return CandidateCheck("tests_failed", f"named tests fail after the patch: {reason}",
                                  _STAGE_COMPILED, failing)
        return CandidateCheck("applied", "", _STAGE_PASSED, 0, _decided_by(tests, changed_py))
    except subprocess.TimeoutExpired as exc:
        return CandidateCheck("timed_out", f"checking the candidate timed out: {exc}")
    except OSError as exc:
        return CandidateCheck("worktree_failed", f"could not prepare the candidate worktree: {exc}")
    finally:
        _remove_sample_worktree(working_dir, tree, parent, timeout)


def better_candidate(current: tuple[CandidateCheck, int] | None,
                     new: tuple[CandidateCheck, int]) -> tuple[CandidateCheck, int]:
    """The better fallback: further stage, then fewer failing tests, then the earlier one."""
    if current is None:
        return new
    (old, old_index), (cand, index) = current, new
    key_old = (-old.stage, old.failing_tests if old.compiled else 0, old_index)
    key_new = (-cand.stage, cand.failing_tests if cand.compiled else 0, index)
    return new if key_new < key_old else current


@dataclass
class SampleStats:
    """What one subtask's (or the one-shot's) patch rounds sampled (``local_samples_result``)."""

    samples_setting: int = 1
    requested: int = 0
    applied: int = 0
    compiled: int = 0
    passed: int = 0
    rounds: int = 0
    winner_index: int | None = None
    winner_temperature: float | None = None
    winner_round: int | None = None
    winner_reason: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    model_seconds: float = 0.0
    check_seconds: float = 0.0
    samples: list[dict[str, Any]] = field(default_factory=list)

    def add(self, sample: dict[str, Any], check: CandidateCheck | None) -> None:
        self.requested += 1
        if check is not None:
            self.applied += int(check.applied)
            self.compiled += int(check.compiled)
            self.passed += int(check.passed)
        self.tokens_in += int(sample.get("tokens_in") or 0)
        self.tokens_out += int(sample.get("tokens_out") or 0)
        self.model_seconds += float(sample.get("wall_seconds") or 0.0)
        self.check_seconds += float(sample.get("check_seconds") or 0.0)
        self.samples.append(sample)

    def log_fields(self) -> dict[str, Any]:
        return {
            "samples_setting": self.samples_setting,
            "samples_requested": self.requested, "samples_applied": self.applied,
            "samples_compiled": self.compiled, "samples_passed": self.passed,
            "rounds": self.rounds,
            "winner_index": self.winner_index, "winner_temperature": self.winner_temperature,
            "winner_round": self.winner_round, "winner_reason": self.winner_reason,
            "local_tokens_in": self.tokens_in, "local_tokens_out": self.tokens_out,
            "local_tokens": self.tokens_in + self.tokens_out,
            "local_seconds": round(self.model_seconds + self.check_seconds, 3),
            "local_model_seconds": round(self.model_seconds, 3),
            "local_check_seconds": round(self.check_seconds, 3),
            "samples": [dict(s) for s in self.samples],
        }


class _CallTracker:
    """Proxy for a llama client that records whether ``complete`` was called (#735)."""

    def __init__(self, client: Any):
        self._client = client
        self.called = False

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._client, name)
        if name == "complete" and callable(attr):
            def complete(*args: Any, **kwargs: Any) -> Any:
                self.called = True
                return attr(*args, **kwargs)
            return complete
        return attr


class LocalCodingWorker:
    provider = PROVIDER

    def __init__(self, *, client: LlamaCppClient | None = None, max_tokens: int = 4096,
                 split_tasks: bool = False, planner: Callable[[str], Any] | None = None,
                 test_first: bool = False, rates_path: str | Path | None = None,
                 samples: int = 1, sample_temperatures: tuple[float, ...] | None = None,
                 sample_tmp_root: str | None = None, patch_rounds: int = MAX_PATCH_ROUNDS,
                 likely_files: tuple[str, ...] = (),
                 rate_snapshot: tuple[float | None, float | None] | None = None,
                 **_: Any) -> None:
        self.client = client or LlamaCppClient()
        self.max_tokens = max_tokens
        # #598: split the task into small subtasks first. Off by default here; the
        # production factory turns it on via ``LOCAL_TASK_SPLIT``.
        self.split_tasks = split_tasks
        # The one free-tier fallback call when the local split is unusable.
        self.planner = planner or free_tier_plan
        self.test_first = test_first
        # Measured per model, so a smaller or quantized model starts fresh (#642).
        self.rates = LocalModelRates(rates_path, model=getattr(self.client, "model", None))
        # #1262: medians pinned by the caller (the local draft budget raise) for
        # this run's first admission, so the raise and the admission decision
        # read one consistent snapshot instead of two separate readings.
        self.rate_snapshot = rate_snapshot
        self.last_plan: PromptPlan | None = None
        self.last_split: SplitOutcome | None = None
        self.generated_tests: tuple[str, ...] = ()
        # Where the generated tests were installed and what was written (#636), so a
        # paid fallback can take them out of the tree and hand them over instead.
        self.generated_test_file: str | None = None
        self.generated_test_content: str = ""
        self.local_attempt_passed_generated_tests: bool | None = None
        # #639: best-of-N patch sampling. 1 keeps the single greedy answer per round.
        self.samples = max(1, min(MAX_LOCAL_SAMPLES, int(samples or 1)))
        self.sample_temperatures = tuple(sample_temperatures or DEFAULT_SAMPLE_TEMPERATURES)
        # Where candidates' throwaway copies go (default: the system temp dir).
        self.sample_tmp_root = sample_tmp_root
        self.patch_rounds = max(1, patch_rounds)
        self._provided_likely_files = likely_files
        # #685: the last prompt sent on the client's slot and this run's reuse totals.
        self._last_sent: SentPrompt | None = None
        # (experiment_logger, phase) of the running task for ``rate_reprobe`` (#772).
        self._reprobe_context: tuple[Any | None, str] = (None, "")
        self._last_prefix_reuse = 0
        self._reuse_tokens = 0
        self._reuse_prompt_tokens = 0
        self._metrics: RunMetrics | None = None
        self._last_call: CallRecord | None = None
        self.last_run_metrics: dict[str, Any] | None = None
        self.last_sample_stats: list[SampleStats] = []
        self.lenient_creates = 0
        self.sr_grammar = False
        # #720: the ``Likely files:`` line of this run, for the paid handover.
        self.likely_files: tuple[str, ...] = ()
        self.last_attempted_patch = ""
        self.likely_files_hint = ""
        # #735: this run's ``Repo facts:`` block, for the paid handover.
        self.repo_facts_block = ""
        self.repo_facts_checked = False
        # #1164: slot cache restore state for this run.
        self.slot_restored = False
        self.slot_cache_key = ""
        self.last_ttft_s: float | None = None
        self._slot_saved = False
        self._first_patch_pending = True

    def _admission_rates(self) -> tuple[float | None, float | None]:
        """The rates for this run's first admission, then fresh medians (#1262).

        A pinned ``rate_snapshot`` is consumed by the first admission only:
        later decisions read the store again, so the run's own measurements
        still count.
        """
        if self.rate_snapshot is not None:
            rates, self.rate_snapshot = self.rate_snapshot, None
            return rates
        return self.rates.medians()

    def run(self, *, task: str, working_dir: str, sandbox: str,
            timeout_seconds: float = 300, experiment_logger: Any | None = None,
            phase: str = "implementation", **_: Any) -> WorkerResult:
        started = time.monotonic()
        self.last_plan = None
        self.generated_tests = ()
        self.generated_test_file = None
        self.generated_test_content = ""
        self.local_attempt_passed_generated_tests = None
        self.last_sample_stats = []
        self.last_run_metrics = None
        self.lenient_creates = 0
        self.sr_grammar = False
        self.likely_files = self._provided_likely_files
        self.likely_files_hint = ""
        self.last_attempted_patch = ""
        self.repo_facts_block = ""
        self.repo_facts_checked = False
        # #1164: slot cache state starts fresh each run.
        self.slot_restored = False
        self.slot_cache_key = ""
        self.last_ttft_s = None
        self._slot_saved = False
        self._first_patch_pending = True
        # #685: another process may use the slot between runs; start cold.
        self._last_sent = None
        self._last_prefix_reuse = self._reuse_tokens = self._reuse_prompt_tokens = 0
        self._metrics = RunMetrics.start()
        # Replaced by _plan_subtasks when splitting is on and the task reaches planning.
        self.last_split = SplitOutcome(
            reason="not planned" if self.split_tasks else f"splitting is off ({ENV_TASK_SPLIT})",
        )
        result: WorkerResult | None = None
        try:
            result = self._run(task, working_dir, sandbox, timeout_seconds, experiment_logger, phase, started)
            return result
        finally:
            if self.test_first:
                self._log(
                    experiment_logger, phase, "local_test_first_result",
                    ("Local attempt passed generated tests"
                     if self.local_attempt_passed_generated_tests is True
                     else "Local attempt did not pass generated tests"
                     if self.local_attempt_passed_generated_tests is False
                     else "No generated acceptance tests were retained"),
                    warning=self.local_attempt_passed_generated_tests is False,
                    tests_generated=len(self.generated_tests),
                    tests_failing_on_base=len(self.generated_tests),
                    local_attempt_passed_generated_tests=self.local_attempt_passed_generated_tests,
                    paid_fallback_used=False,
                )
            # One record per run, split or not, so split vs. one-shot success can be compared.
            split = self.last_split
            success = bool(result and result.success)
            self._log(
                experiment_logger, phase, "local_task_split_result",
                (f"Local subtasks: {split.succeeded}/{len(split.subtasks)} succeeded"
                 + (f", subtask {split.failed_subtask} failed" if split.failed_subtask else "")
                 if split.split else f"Local task ran one-shot ({split.reason})"),
                warning=not success, success=success, **split.log_fields(),
                lenient_creates=self.lenient_creates,
            )
            self._log_run_metrics(experiment_logger, phase, success)

    # Slot cache persistence (#1164)

    async def _restore_slot_cache(self, n_ctx: int) -> int:
        """Restore the slot's cached prefix from disk; returns the cached token count.

        Computes the prefix key from the system prompt, model and n_ctx, then
        asks the server to restore the slot from the matching ``<key>.bin``
        file. On success, returns the system prompt's token count (the part
        guaranteed to be in the restored slot and shared by every prompt); on
        any failure, returns 0. Never raises.
        """
        self.slot_restored = False
        self.slot_cache_key = ""
        try:
            model_id = await loaded_model(self.client)
            if not model_id:
                return 0
            key = prefix_key(_SYSTEM_PROMPT, model_id, n_ctx)
            self._slot_model = model_id
            self.slot_cache_key = key
            if not await slot_restore(self.client, key):
                return 0
            self.slot_restored = True
            return max(0, int(await self.client.count_tokens(_SYSTEM_PROMPT)))
        except Exception as exc:
            logger.info("slot cache restore failed: %s", exc)
            return 0

    async def _save_slot_cache(self) -> None:
        """Persist the slot after the first successful call of a run (#1164).

        Saves the slot state (which holds the prefix KV cache) to
        ``<key>.bin`` so the next cold start can restore it. Failed writes can be retried
        after the next matching call.
        """
        if self._slot_saved or not self.slot_cache_key:
            return
        try:
            if await loaded_model(self.client) == self._slot_model:
                self._slot_saved = await slot_save(self.client, self.slot_cache_key)
        except Exception as exc:
            logger.info("slot cache save failed: %s", exc)

    def _run(self, task: str, working_dir: str, sandbox: str, timeout_seconds: float,
             experiment_logger: Any | None, phase: str, started: float) -> WorkerResult:
        try:
            validate_worker_config(task, working_dir, sandbox)
            if self.test_first:
                ids, content = generate_failing_tests(task, working_dir, self.client)
                # That call used the slot without going through _model_call.
                self._last_sent = None
                target = _generated_test_path(ids, working_dir)
                if ids and content and target is not None and not target.exists():
                    if _install_generated_test(target, content):
                        self.generated_tests = tuple(ids)
                        self.generated_test_file = target.relative_to(
                            Path(working_dir).resolve()).as_posix()
                        self.generated_test_content = content
                self._log(
                    experiment_logger, phase, "local_test_first_generated",
                    f"Generated {len(self.generated_tests)} failing acceptance test(s)",
                    tests_generated=len(ids), tests_failing_on_base=len(self.generated_tests),
                    local_attempt_passed_generated_tests=None, paid_fallback_used=False,
                    tests=list(self.generated_tests),
                )
            # #735: the names the task gives, checked against the repo first.
            prompt_task, facts_spent = self._fact_check(task, working_dir, experiment_logger, phase)
            timeout_seconds = max(0.0, float(timeout_seconds) - facts_spent)
            # #720: optional localization, charged to this run's time budget.
            prompt_task, spent = self._localize(prompt_task, working_dir, timeout_seconds,
                                                experiment_logger, phase)
            timeout_seconds = max(0.0, float(timeout_seconds) - spent)
            self._reprobe_context = (experiment_logger, phase)
            try:
                # n_ctx is read once here and holds for this whole run.
                n_ctx, n_ctx_source = asyncio.run(discover_context_size(self.client))
                # #1164: restore the slot's cached prefix from disk before the
                # first call, so a cold start does not re-read the static prefix.
                cached_prefix = asyncio.run(self._restore_slot_cache(n_ctx))
                essential, handover = split_handover(prompt_task)
                plan = asyncio.run(build_prompt_parts(
                    essential, handover, working_dir, self.client,
                    max_output_tokens=self.max_tokens,
                    n_ctx=n_ctx, n_ctx_source=n_ctx_source,
                    rates=self._admission_rates(),
                    admission=True,
                    cached_prefix_tokens=cached_prefix,
                    likely_files=self.likely_files,
                    rate_store=self.rates,
                    on_reprobe=self._on_reprobe,
                ))
            except ContextTooSmallError as exc:
                self._log(experiment_logger, phase, "local_context_too_small", str(exc), warning=True)
                return self._result(task, working_dir, "", str(exc), started, success=False, exit_code=1)
            except LocalTooSlowError as exc:
                self._log_too_slow(experiment_logger, phase, exc)
                return self._result(task, working_dir, "", str(exc), started, success=False, exit_code=1)
            self.last_plan = plan
            self._log(
                experiment_logger, phase, "local_prompt_budget",
                f"Local prompt: {plan.prompt_tokens} tokens of n_ctx {plan.n_ctx} "
                f"({plan.n_ctx_source}, counted by {plan.token_source})",
                **plan.log_fields(),
            )
            if self.split_tasks:
                if plan.time_budget_limited:
                    # #642: the prompt is over the time budget, so the one call
                    # we can afford goes to the patch, not to planning.
                    self.last_split.reason = "planning skipped: prompt is over the local time budget"
                    self._log(
                        experiment_logger, phase, "local_task_split",
                        "Task planning skipped to reserve the affordable model call for the patch",
                        warning=True, **self.last_split.log_fields(),
                        time_budget_tokens=plan.time_budget_tokens,
                        time_budget_exceeded=plan.time_budget_exceeded, skipped=True,
                    )
                    split = self.last_split
                else:
                    split = self._plan_subtasks(plan, working_dir, experiment_logger, phase)
                    if split.model_timed_out:
                        # The timeout supplied the conservative bootstrap rates
                        # that were unavailable when this run first fitted its
                        # prompt. Refit now instead of repeating the same full
                        # prompt for the patch in this run.
                        plan = asyncio.run(build_prompt(
                            prompt_task, working_dir, self.client,
                            max_output_tokens=self.max_tokens,
                            rates=self.rates.medians(),
                            admission=True,
                            cached_prefix_tokens=0,  # planner timeout invalidated the slot
                            likely_files=self.likely_files,
                            rate_store=self.rates, on_reprobe=self._on_reprobe,
                        ))
                        self.last_plan = plan
                        self._log(
                            experiment_logger, phase, "local_prompt_budget",
                            f"Local prompt refitted after planner timeout: {plan.prompt_tokens} tokens",
                            refitted_after_timeout=True, **plan.log_fields(),
                        )
                if split.split:
                    split.subtasks = [Subtask(s.goal, s.files,
                                              tuple(dict.fromkeys((*s.tests, *self.generated_tests))))
                                      for s in split.subtasks]
                    return self._run_subtasks(split, plan, task, working_dir, timeout_seconds,
                                              experiment_logger, phase, started)
            return self._correction_loop(plan, task, working_dir, timeout_seconds,
                                         experiment_logger, phase, started,
                                         tests=self.generated_tests)
        except subprocess.TimeoutExpired:
            return self._result(task, working_dir, "", "local model patch application timed out", started,
                                success=False, exit_code=None, timed_out=True)
        except LocalTooSlowError as exc:  # a refit or a subtask prompt after new measurements
            self._log_too_slow(experiment_logger, phase, exc)
            return self._result(task, working_dir, "", str(exc), started, success=False, exit_code=1)
        except Exception as exc:  # worker failures are represented, never leaked into the pipeline
            # An httpx timeout stringifies to "" - never record an empty error (#642).
            error = str(exc).strip() or f"{type(exc).__name__} (no message)"
            return self._result(task, working_dir, "", error, started, success=False, exit_code=1)

    # Handover fact check (#735)

    def _fact_check(self, task: str, working_dir: str, experiment_logger: Any | None,
                    phase: str) -> tuple[str, float]:
        """``(task with the Repo facts block, seconds spent)`` behind ``NEXUS_HANDOVER_FACT_CHECK``.

        A task that already carries the block (the launcher's) is reused
        without a second check. Otherwise the goal is checked once; only an
        ambiguous ``moved`` name costs one bounded call on this worker's client.
        """
        from modules import handover_fact_check as hfc

        if not hfc.enabled():
            return task, 0.0
        self.repo_facts_checked = True
        if hfc.has_facts(task):
            return task, 0.0
        started = time.monotonic()
        client = _CallTracker(self.client) if self.client is not None else None
        try:
            block = hfc.run_check(_goal_text(task), working_dir, client=client,
                                  experiment_logger=experiment_logger, phase=phase) or ""
        finally:
            # A disambiguation call used the slot without going through _model_call.
            self._last_sent = None
        self.repo_facts_block = block
        # Only a disambiguation call is charged; the deterministic check is free.
        spent = round(time.monotonic() - started, 3) if client is not None and client.called else 0.0
        return hfc.with_facts(task, block), spent

    # Localization (#720)

    def _localize(self, task: str, working_dir: str, timeout_seconds: float,
                  experiment_logger: Any | None, phase: str) -> tuple[str, float]:
        """``(task for the prompt, seconds spent)`` behind ``NEXUS_LOCAL_LOCALIZE``.

        Off: the task is returned unchanged, nothing is called or logged. On:
        an existing ``Likely files:`` hint is reused; otherwise one bounded
        local call runs only when the measured rates afford its own
        ``LOCALIZE_SECONDS`` budget. Exactly one ``local_localization`` event
        records the paths and seconds, or the skip reason.
        """
        from modules import local_file_localizer as lfl

        if self._provided_likely_files or not lfl.enabled():
            return task, 0.0
        event = "local_localization"
        existing = lfl.parse_likely_files(task)
        if existing:
            self.likely_files = tuple(existing)
            self.likely_files_hint = lfl.hint_line(existing)
            self._log(experiment_logger, phase, event,
                      f"Reused the existing hint: {', '.join(existing)}",
                      paths=list(existing), seconds=0.0, skipped=False, reused=True, reason=None)
            return task, 0.0
        issue = _goal_text(task)
        rates = self.rates.medians()
        reason = lfl.unaffordable_reason(issue, rates, seconds_budget=lfl.LOCALIZE_SECONDS)
        if reason is None and not float(timeout_seconds) > lfl.LOCALIZE_SECONDS:
            reason = (f"remaining run budget {float(timeout_seconds):g}s does not exceed the "
                      f"{lfl.LOCALIZE_SECONDS:g}s localization budget")
        if reason is not None:
            self._log(experiment_logger, phase, event, f"Localization skipped: {reason}",
                      paths=[], seconds=0.0, skipped=True, reused=False, reason=reason)
            return task, 0.0
        started = time.monotonic()
        try:
            paths = asyncio.run(lfl.localize(issue, working_dir, self.client,
                                             seconds_budget=lfl.LOCALIZE_SECONDS, rates=rates))
        except Exception as exc:  # localization is optional; the patch still runs
            logger.info("local localization failed: %s", exc)
            paths = []
        finally:
            # That call used the slot without going through _model_call.
            self._last_sent = None
        seconds = round(time.monotonic() - started, 3)
        self.likely_files = tuple(paths)
        self.likely_files_hint = lfl.hint_line(paths)
        self._log(experiment_logger, phase, event,
                  f"Localized {len(paths)} file(s) in {seconds:g}s"
                  + (f": {', '.join(paths)}" if paths else ""),
                  paths=list(paths), seconds=seconds, skipped=False, reused=False, reason=None)
        return lfl.with_hint(task, self.likely_files_hint), seconds

    # Splitting (#598)

    def _plan_subtasks(self, plan: PromptPlan, working_dir: str, experiment_logger: Any | None,
                       phase: str) -> SplitOutcome:
        """Local model first; if its plan is unusable, exactly one free-tier call."""
        outcome = SplitOutcome()
        self.last_split = outcome
        local_reason = ""
        subtasks: list[Subtask] = []
        unreachable = False
        try:
            prompt = asyncio.run(self._local_plan_prompt(plan))
            count = plan.counter or TokenCounter(self.client)
            prompt_tokens = asyncio.run(count(_PLAN_SYSTEM_PROMPT)) + asyncio.run(count(prompt))
            answer = self._model_call(
                prompt, _PLAN_SYSTEM_PROMPT, min(plan.output_tokens or self.max_tokens, PLAN_MAX_TOKENS),
                experiment_logger, phase, call_type="plan", prompt_tokens=prompt_tokens,
            )
            subtasks = parse_plan(answer, working_dir)
            outcome.planner, outcome.planner_model = "local", "local"
            if len(subtasks) == 1:
                # One subtask is no split: as unusable as a broken plan.
                raise PlanUnusable("a single subtask is not a split")
        except PlanUnusable as exc:  # the free-tier planner is next
            subtasks = []
            outcome.planner = outcome.planner_model = ""
            local_reason = f"local plan unusable: {exc}"
        except Exception as exc:
            # The local model is down: the one-shot fails the same way, so a
            # free-tier call would be wasted.
            unreachable = True
            outcome.model_timed_out = self._is_model_timeout(exc)
            outcome.reason = f"local planner call failed: {type(exc).__name__}: {exc}"
        if not subtasks and not unreachable:
            subtasks, fallback_reason = self._free_tier_subtasks(plan, working_dir, outcome)
            if not subtasks:
                outcome.reason = f"{local_reason}; {fallback_reason}"
        if len(subtasks) == 1:
            outcome.reason = f"{outcome.planner} planner returned a single subtask; running one-shot"
            subtasks = []
        if subtasks:
            outcome.split = True
            outcome.subtasks = subtasks
            outcome.reason = local_reason
        else:
            outcome.planner = outcome.planner_model = ""
        self._log(
            experiment_logger, phase, "local_task_split",
            (f"Task split into {len(subtasks)} subtasks by the {outcome.planner} planner"
             if outcome.split else f"Task not split: {outcome.reason}"),
            warning=not outcome.split, **outcome.log_fields(),
            subtask_goals=[s.goal[:200] for s in subtasks],
        )
        return outcome

    async def _local_plan_prompt(self, plan: PromptPlan) -> str:
        count = plan.counter or TokenCounter(self.client)
        budget = plan.n_ctx - min(self.max_tokens, PLAN_MAX_TOKENS) - CONTEXT_MARGIN_TOKENS
        stable = plan.stable_prefix or _render_stable_prefix(plan.files_text)

        async def total(handover: str) -> int:
            return await count(_PLAN_SYSTEM_PROMPT) + await count(
                stable + "\n\n" + _render_plan_prompt(plan.essential, plan.named_files, handover))

        if await total("") > budget:
            raise PlanUnusable("the planning prompt does not fit the local context")
        kept = await _fit_part(plan.handover, budget, total, count)
        return stable + "\n\n" + _render_plan_prompt(plan.essential, plan.named_files, kept)

    def _free_tier_subtasks(self, plan: PromptPlan, working_dir: str,
                            outcome: SplitOutcome) -> tuple[list[Subtask], str]:
        handover = plan.handover
        if len(handover) > _FREE_TIER_HANDOVER_CHARS:
            handover = handover[:_FREE_TIER_HANDOVER_CHARS].rstrip() + _CUT_MARKER
        prompt = _render_plan_prompt(plan.essential[:_FREE_TIER_ESSENTIAL_CHARS], plan.named_files, handover)
        outcome.free_tier_calls += 1
        try:
            answer = self.planner(prompt)
        except Exception as exc:
            return [], f"free-tier planner failed: {type(exc).__name__}: {exc}"
        if answer is None:
            outcome.free_tier_calls -= 1  # no free model configured: nothing was called
            return [], "no free-tier planner configured"
        if getattr(answer, "cost", "free") not in ("free", "local"):
            return [], f"planner answered from a {answer.cost} model; refused"
        if not getattr(answer, "success", True):
            return [], f"free-tier planner failed: {getattr(answer, 'error', 'unknown')}"
        content = answer if isinstance(answer, str) else getattr(answer, "content", "")
        try:
            subtasks = parse_plan(content, working_dir)
        except PlanUnusable as exc:
            return [], f"free-tier plan unusable: {exc}"
        outcome.planner = "free_tier"
        outcome.planner_model = str(getattr(answer, "model_id", "") or "free_tier")
        return subtasks, ""

    def _run_subtasks(self, split: SplitOutcome, plan: PromptPlan, task: str, working_dir: str,
                      timeout: float, experiment_logger: Any | None, phase: str,
                      started: float) -> WorkerResult:
        """Each subtask on the same tree, seeing the earlier diffs; stop at the first failure."""
        total = len(split.subtasks)
        applied: list[str] = []
        outputs: list[str] = []
        for number, subtask in enumerate(split.subtasks, start=1):
            label = f"subtask {number}/{total}"
            self._log(experiment_logger, phase, "local_subtask_started",
                      f"Local {label}: {subtask.goal[:200]}", subtask=number, subtasks=total,
                      files=list(subtask.files), tests=list(subtask.tests))
            try:
                sub_plan = asyncio.run(self._subtask_plan(plan, subtask, number, total, applied, working_dir))
            except ContextTooSmallError as exc:
                ok, output, reason = False, "", f"subtask prompt does not fit: {exc}"
            else:
                ok, output, reason = self._patch_rounds(
                    sub_plan, working_dir, timeout, experiment_logger, phase,
                    # Only the declared files: named tests are checks, editable only
                    # when the subtask lists them in ``files`` too.
                    allowed_paths=set(subtask.files),
                    tests=subtask.tests, subtask=number,
                )
            self._log(experiment_logger, phase, "local_subtask_finished",
                      f"Local {label}: {'applied' if ok else 'failed'}" + (f" ({reason[:300]})" if reason else ""),
                      warning=not ok, subtask=number, subtasks=total, success=ok, reason=reason)
            if not ok:
                split.failed_subtask = number
                kept = (f"; the changes of subtasks 1-{number - 1} stay in the working tree "
                        "but the task is not done") if number > 1 else ""
                return self._result(
                    task, working_dir, "",
                    f"local {label} failed ({subtask.goal[:200]}): {reason}{kept}",
                    started, success=False, exit_code=1,
                )
            split.succeeded += 1
            applied.append(_extract_diff(output))
            outputs.append(output)
        return self._result(task, working_dir, "\n".join(outputs), None, started, success=True, exit_code=0)

    async def _subtask_plan(self, plan: PromptPlan, subtask: Subtask, number: int, total: int,
                            applied: list[str], working_dir: str) -> PromptPlan:
        tests = ", ".join(subtask.tests) if subtask.tests else "none named"
        essential = (
            f"Subtask {number} of {total} of a larger task. Make only this change now; "
            "the other subtasks do the rest.\n"
            f"Subtask: {subtask.goal}\n"
            f"Files to change (only these): {', '.join(subtask.files)}\n"
            f"Tests that must pass afterwards (run only; do not edit them unless listed "
            f"above): {tests}"
        )
        # #679: a 7B model guesses SEARCH text for files that do not exist yet;
        # name them explicitly so it writes an empty SEARCH instead.
        missing = [path for path in subtask.files if not (Path(working_dir) / path).exists()]
        if missing:
            essential += "\n" + "\n".join(
                f"NEW FILE: {path} (use an empty SEARCH)" for path in missing
            )
        earlier = "".join(applied).strip() or "(none yet)"
        context = (
            f"Changes already made by the earlier subtasks (git diff, already applied):\n{earlier}\n\n"
            f"Overall task (context only; do not do the other subtasks):\n{plan.essential}"
        )
        # Re-read and fit exactly the files that will be sent. This preserves
        # #598 (later subtasks see earlier edits), includes files named only by
        # the subtask, and avoids duplicating a stale parent snapshot.
        rates = self.rates.medians()

        async def build(cached: int) -> PromptPlan:
            return await build_prompt_parts(
                essential, context, working_dir, self.client, max_output_tokens=self.max_tokens,
                n_ctx=plan.n_ctx, n_ctx_source=plan.n_ctx_source, counter=plan.counter,
                rates=rates, admission=True, cached_prefix_tokens=cached,
                rate_store=self.rates, on_reprobe=self._on_reprobe,
            )

        return await self._warm_plan(build)

    # Cache-aware admission (#685)

    async def _prefix_reuse(self, system: str, prompt: str, counter: TokenCounter | None = None) -> int:
        """Tokens of *prompt* the slot still holds from the last call; 0 when unsure."""
        last = self._last_sent
        if last is None or not last.reusable_on(getattr(self.client, "id_slot", None), system):
            return 0
        try:
            return await common_prefix_tokens(self.client, counter or TokenCounter(self.client),
                                              last.prompt, prompt)
        except Exception:  # measuring must never fail the run
            logger.debug("prefix reuse measurement failed", exc_info=True)
            return 0

    async def _warm_plan(self, build: Callable[[int], Awaitable[PromptPlan]]) -> PromptPlan:
        """The cold plan, or a richer one the slot cache pays for.

        The cold fit is measured against the last prompt on the slot; if the time
        budget limited it, it is refitted with that prefix credited. The richer
        prompt is kept only if its own uncached part still costs no more than the
        cold allowance (or the cold prompt), because more file text can move the
        point where it departs from the cached prompt forward.
        """
        cold = await build(0)
        cold.prefix_reuse_tokens = await self._prefix_reuse(_SYSTEM_PROMPT, cold.prompt, cold.counter)
        if (cold.prefix_reuse_tokens <= 0 or cold.time_budget_tokens is None
                or not cold.time_budget_limited):
            return cold
        warm = await build(cold.prefix_reuse_tokens)
        warm.prefix_reuse_tokens = await self._prefix_reuse(_SYSTEM_PROMPT, warm.prompt, warm.counter)
        affordable = max(cold.time_budget_tokens, cold.prompt_tokens - cold.prefix_reuse_tokens)
        if warm.prompt_tokens - warm.prefix_reuse_tokens <= affordable:
            return warm
        return cold

    # The correction loop (#597)

    def _correction_loop(self, plan: PromptPlan, task: str, working_dir: str, timeout: float,
                         experiment_logger: Any | None, phase: str, started: float,
                         tests: tuple[str, ...] = ()) -> WorkerResult:
        ok, output, reason = self._patch_rounds(plan, working_dir, timeout, experiment_logger, phase,
                                                tests=tests)
        if ok:
            return self._result(task, working_dir, output, None, started, success=True, exit_code=0)
        return self._result(task, working_dir, "", reason, started, success=False, exit_code=1)

    def _patch_rounds(self, plan: PromptPlan, working_dir: str, timeout: float,
                      experiment_logger: Any | None, phase: str, *,
                      allowed_paths: set[str] | None = None, tests: tuple[str, ...] = (),
                      subtask: int | None = None) -> tuple[bool, str, str]:
        """``(applied, model output, failure reason)`` within the configured round limit."""
        stats = SampleStats(samples_setting=self.samples)
        self.last_sample_stats.append(stats)
        try:
            return self._sampled_rounds(plan, working_dir, timeout, experiment_logger, phase, stats,
                                        allowed_paths=allowed_paths, tests=tests, subtask=subtask)
        finally:
            self._log_samples(experiment_logger, phase, stats, subtask)

    def _sampled_rounds(self, plan: PromptPlan, working_dir: str, timeout: float,
                        experiment_logger: Any | None, phase: str, stats: SampleStats, *,
                        allowed_paths: set[str] | None, tests: tuple[str, ...],
                        subtask: int | None) -> tuple[bool, str, str]:
        reason = ""
        previous_diff = ""
        tag: dict[str, Any] = {"subtask": subtask} if subtask is not None else {}
        sampling = self.samples > 1
        schedule = sample_schedule(self.samples, self.sample_temperatures)
        try:
            grammar = patch_grammar(plan, working_dir, allowed_paths)
        except Exception:
            logger.debug("SR grammar could not be built; sending none", exc_info=True)
            grammar = None
        if grammar is not None and not _accepts_option(self.client, "grammar"):
            grammar = None
        if grammar is not None:
            self.sr_grammar = True
        for round_no in range(1, self.patch_rounds + 1):
            stats.rounds = round_no
            prompt, extra = plan.prompt, {"prompt_tokens": plan.prompt_tokens, **tag}
            if round_no > 1:
                fb, credited = asyncio.run(self._feedback_prompt(plan, round_no, reason, previous_diff))
                prompt = fb.prompt
                extra = {"prompt_tokens": fb.prompt_tokens, "feedback_error_chars": fb.error_chars,
                         "feedback_diff_cut": fb.diff_cut, "handover_tokens_kept": fb.handover_tokens_kept,
                         "cached_prefix_tokens": credited, **tag}
            extra["sr_grammar"] = grammar is not None
            best: tuple[CandidateCheck, int] | None = None
            best_diff = ""
            for index, (temperature, seed) in enumerate(schedule):
                sample_fields = {"sample": index, "samples": self.samples} if sampling else {}
                self._last_call = None
                try:
                    output = self._model_call(
                        prompt, _SYSTEM_PROMPT, plan.output_tokens or self.max_tokens, experiment_logger, phase,
                        call_type="patch", round=round_no,
                        prompt_tokens=extra["prompt_tokens"], temperature=temperature, seed=seed,
                        grammar=grammar, **tag, **sample_fields,
                    )
                    if index == 0:
                        extra.update(self._reuse_fields(extra["prompt_tokens"]))
                except Exception as exc:
                    if index == 0:
                        extra.update(self._reuse_fields(extra["prompt_tokens"]))
                    self._record_sample(stats, experiment_logger, phase, round_no, index, temperature, seed,
                                        None, 0.0, tag, outcome="model_timeout"
                                        if self._is_model_timeout(exc) else "model_error")
                    if self._is_model_timeout(exc):
                        limit = getattr(self.client, "timeout", timeout)
                        reason = str(exc) or f"local model call timed out after {limit}s"
                        self._log_round(experiment_logger, phase, round_no, "model_timeout", reason,
                                        stop_reason=getattr(exc, "reason", None) or "timeout", **extra)
                        return False, "", reason
                    raise
                format_error = ""
                lenient_creates = 0
                try:
                    patch = _response_patch(output, working_dir, timeout, allowed_paths)
                    lenient_creates = patch.lenient_creates
                except EditFormatError as exc:
                    patch = ""
                    format_error = f"local model SEARCH/REPLACE edits were rejected: {exc}"
                if patch:
                    self.last_attempted_patch = patch
                checked = time.monotonic()
                if format_error:
                    outcome = "no_diff" if "did not return any SEARCH/REPLACE" in format_error else "edit_format"
                    check = CandidateCheck(outcome, format_error)
                elif sampling:
                    check = check_in_worktree(patch, working_dir, timeout, allowed_paths=allowed_paths,
                                              tests=tests, tmp_root=self.sample_tmp_root)
                    if check.passed:
                        # Only the winner ever reaches the real tree, checked there again.
                        check = self._apply_real(patch, working_dir, timeout, allowed_paths, tests,
                                                 experiment_logger, phase, round_no, extra, check)
                else:
                    check = self._apply_real(patch, working_dir, timeout, allowed_paths, tests,
                                             experiment_logger, phase, round_no, extra, None)
                check_seconds = time.monotonic() - checked
                if isinstance(check, tuple):  # a rollback failure ends the patch rounds
                    self._record_sample(stats, experiment_logger, phase, round_no, index, temperature, seed,
                                        None, check_seconds, tag, outcome="rollback_failed")
                    return check
                self._record_sample(stats, experiment_logger, phase, round_no, index, temperature, seed,
                                    check, check_seconds, tag)
                if check.passed:
                    stats.winner_index, stats.winner_temperature = index, temperature
                    stats.winner_round, stats.winner_reason = round_no, check.decided_by
                    # Count only lenient creates that reached the real tree (#679):
                    # rejected samples and failed rounds were never applied.
                    self.lenient_creates += lenient_creates
                    self._log_round(experiment_logger, phase, round_no, "applied", "", **extra,
                                    **({"lenient_creates": lenient_creates} if lenient_creates else {}),
                                    **({"winner_index": index, "winner_temperature": temperature}
                                       if sampling else {}))
                    if self.generated_tests and set(self.generated_tests).issubset(tests):
                        self.local_attempt_passed_generated_tests = True
                    return True, output, ""
                previous = best
                best = better_candidate(best, (check, index))
                if best is not previous:
                    # In SEARCH/REPLACE mode correction feedback must show the
                    # answer the model can revise, not our generated unified
                    # diff.  Diff mode retains its historical normalized patch.
                    best_diff = (output.strip() if local_edit_format() == "search_replace"
                                 else (patch or output.strip()))
            assert best is not None
            check, index = best
            reason = check.reason
            previous_diff = best_diff
            self._log_round(experiment_logger, phase, round_no, check.outcome, reason, **extra,
                            **({"best_index": index, "best_temperature": schedule[index][0],
                                "best_failing_tests": check.failing_tests} if sampling else {}))
        if self.generated_tests and set(self.generated_tests).issubset(tests):
            # A prior subtask may already have satisfied the generated tests even
            # though this subtask exhausted its rounds for an unrelated reason
            # (for example, an empty or out-of-scope patch).  Judge fallback from
            # the current tree, not from the outcome of the last patch round.
            # Clear a result from an earlier subtask first so an unexpected runner
            # failure cannot leave a stale ``True`` that suppresses normal failure
            # handling.
            self.local_attempt_passed_generated_tests = None
            generated_test_failure = run_named_tests(working_dir, self.generated_tests, timeout)
            self.local_attempt_passed_generated_tests = generated_test_failure is None
        return False, "", f"local model patch failed after {self.patch_rounds} rounds; last reason: {reason}"

    async def _feedback_prompt(self, plan: PromptPlan, round_no: int, error: str,
                               previous_diff: str) -> tuple[FeedbackPrompt, int]:
        """The round's feedback prompt and the cached tokens credited to its budget (#685)."""
        fb = await build_feedback_prompt(plan, self.client, round_no=round_no, error=error,
                                         previous_diff=previous_diff)
        if plan.time_budget_tokens is None:
            return fb, 0
        reuse = await self._prefix_reuse(_SYSTEM_PROMPT, fb.prompt, plan.counter)
        cold_allowance = plan.time_budget_tokens - plan.cached_prefix_tokens
        context_budget = plan.n_ctx - self.max_tokens - CONTEXT_MARGIN_TOKENS
        budget = min(context_budget, max(plan.budget_tokens, cold_allowance + reuse))
        if reuse <= 0 or budget <= plan.budget_tokens:
            return fb, 0
        warm = await build_feedback_prompt(plan, self.client, round_no=round_no, error=error,
                                           previous_diff=previous_diff, budget=budget)
        warm_reuse = await self._prefix_reuse(_SYSTEM_PROMPT, warm.prompt, plan.counter)
        if warm.prompt_tokens - warm_reuse <= max(cold_allowance, fb.prompt_tokens - reuse):
            return warm, reuse
        return fb, 0

    def _reuse_fields(self, prompt_tokens: Any) -> dict[str, Any]:
        reused = self._last_prefix_reuse
        return {"prefix_reuse_tokens": reused, "prefix_reuse_ratio": _reuse_ratio(reused, prompt_tokens)}

    def _apply_real(self, patch: str, working_dir: str, timeout: float, allowed_paths: set[str] | None,
                    tests: tuple[str, ...], experiment_logger: Any | None, phase: str, round_no: int,
                    extra: dict[str, Any], copy_check: CandidateCheck | None
                    ) -> CandidateCheck | tuple[bool, str, str]:
        """Apply *patch* to the real tree; a tuple is the patch rounds' final failure."""
        try:
            apply_and_check(patch, working_dir, timeout, allowed_paths=allowed_paths, tests=tests)
        except _PatchRejected as exc:
            check = check_rejection(exc, tests)
            if copy_check is not None:
                # Passed in the copy, not in the real tree: report it as such.
                check.outcome = f"real_tree_{exc.outcome}"
            return check
        except RollbackError as exc:
            reason = f"local model patch rollback failed in round {round_no}: {exc}"
            self._log_round(experiment_logger, phase, round_no, "rollback_failed", reason, **extra)
            return False, "", reason
        except subprocess.TimeoutExpired:
            self._log_round(experiment_logger, phase, round_no, "timed_out",
                            "local model patch application timed out", **extra)
            raise
        if copy_check is not None:
            return copy_check
        changed_py = [p for p in patch_paths(patch) if p.endswith(".py")]
        return CandidateCheck("applied", "", _STAGE_PASSED, 0, _decided_by(tests, changed_py))

    def _record_sample(self, stats: SampleStats, experiment_logger: Any | None, phase: str,
                       round_no: int, index: int, temperature: float, seed: int | None,
                       check: CandidateCheck | None, check_seconds: float, tag: dict[str, Any],
                       outcome: str | None = None) -> None:
        call = self._last_call
        sample = {
            "round": round_no, "index": index, "temperature": temperature, "seed": seed,
            "outcome": outcome or (check.outcome if check else "unknown"),
            "applied": bool(check and check.applied), "compiled": bool(check and check.compiled),
            "passed": bool(check and check.passed),
            "failing_tests": check.failing_tests if check else None,
            "decided_by": (check.decided_by or None) if check else None,
            "wall_seconds": round(call.wall_seconds, 3) if call else 0.0,
            "check_seconds": round(check_seconds, 3),
            "tokens_in": call.tokens_in if call else None,
            "tokens_out": call.tokens_out if call else None,
            "tokens_per_second": (round(call.tokens_per_second, 3)
                                  if call and call.tokens_per_second is not None else None),
            **tag,
        }
        stats.add(sample, check)
        if self._metrics is not None:
            self._metrics.record_sample(sample)
        self._log(
            experiment_logger, phase, "local_patch_sample",
            f"Local patch sample {index + 1}/{self.samples} (round {round_no}, T={temperature:g}): "
            f"{sample['outcome']}",
            warning=not sample["passed"], samples_setting=self.samples, **sample,
        )

    def _log_samples(self, experiment_logger: Any | None, phase: str, stats: SampleStats,
                     subtask: int | None) -> None:
        winner = ("no winner" if stats.winner_index is None else
                  f"winner #{stats.winner_index + 1} at T={stats.winner_temperature:g} "
                  f"in round {stats.winner_round} (by {stats.winner_reason})")
        self._log(
            experiment_logger, phase, "local_samples_result",
            (f"Local samples{f' (subtask {subtask})' if subtask is not None else ''}: "
             f"{stats.requested} requested, {stats.applied} applied, {stats.compiled} compiled, "
             f"{stats.passed} passed; {winner}; {stats.tokens_in + stats.tokens_out} tokens, "
             f"{stats.model_seconds + stats.check_seconds:.1f}s"),
            warning=stats.winner_index is None,
            **({"subtask": subtask} if subtask is not None else {}), **stats.log_fields(),
        )

    def _log_run_metrics(self, experiment_logger: Any | None, phase: str, success: bool) -> None:
        metrics, self._metrics = self._metrics, None
        if metrics is None:
            return
        try:
            fields = metrics.finish()
        except Exception:  # measuring must never fail the run
            logger.debug("local run metrics failed", exc_info=True)
            return
        winners = [s for s in self.last_sample_stats if s.winner_index is not None]
        fields.update(
            call_timeout_seconds=getattr(self.client, "timeout", None),
            samples_setting=self.samples,
            sample_temperatures=list(self.sample_temperatures) if self.samples > 1 else [0.0],
            samples_requested=sum(s.requested for s in self.last_sample_stats),
            samples_applied=sum(s.applied for s in self.last_sample_stats),
            samples_compiled=sum(s.compiled for s in self.last_sample_stats),
            samples_passed=sum(s.passed for s in self.last_sample_stats),
            winners=[{"index": s.winner_index, "temperature": s.winner_temperature,
                      "round": s.winner_round, "reason": s.winner_reason} for s in winners],
            success=success,
            # #685: prompt tokens the slot already held, over all calls of the run.
            prefix_reuse_tokens=self._reuse_tokens,
            prefix_reuse_ratio=_reuse_ratio(self._reuse_tokens, self._reuse_prompt_tokens),
            sr_grammar=self.sr_grammar,
            # #1164: slot cache restore state and measured TTFT.
            slot_restored=self.slot_restored,
            ttft_s=self.last_ttft_s,
        )
        if self.last_plan is not None:
            fields.update(file_level=self.last_plan.file_level,
                          cold_time_limited=self.last_plan.cold_time_limited,
                          files_dropped=self.last_plan.files_dropped,
                          windows_kept=self.last_plan.windows_kept)
        self.last_run_metrics = fields
        self._log(experiment_logger, phase, "local_run_metrics",
                  summary_line(fields) + f", samples N={self.samples}", **fields)

    def _on_reprobe(self, info: dict[str, Any]) -> None:
        """Log one ``rate_reprobe`` (#772): old vs new medians and the probe result."""
        # The probe ran in the slot without prompt caching; nothing reusable is left.
        self._last_sent = None
        experiment_logger, phase = self._reprobe_context
        old, new = info.get("old_generation_tokens_per_second"), info.get(
            "new_generation_tokens_per_second")
        self._log(
            experiment_logger, phase, "rate_reprobe",
            f"Local rate re-probe ({info.get('trigger')}): generation {_rate_text(old)} -> "
            f"{_rate_text(new)} tok/s, " + ("admitted" if info.get("admitted") else "still refused"),
            warning=not info.get("admitted"), **info,
        )

    def _log_too_slow(self, experiment_logger: Any | None, phase: str, exc: Exception) -> None:
        prompt_rate, generation_rate = self.rates.medians()
        self._log(experiment_logger, phase, "local_too_slow", str(exc), warning=True,
                  prompt_tokens_per_second=prompt_rate,
                  generation_tokens_per_second=generation_rate,
                  min_useful_patch_tokens=_min_useful_patch_tokens(),
                  timeout_seconds=getattr(self.client, "timeout", None))

    def budgeted_call(self, prompt: str, experiment_logger: Any | None = None,
                      phase: str = "verifying", call_type: str = "trim") -> str:
        """One plain local call under the rate-based prompt and output allowance (#1254).

        Unaffordable: :class:`LocalTooSlowError`; over the model's context window
        (#1259, a hard limit even without measured rates): :class:`ContextTooSmallError`.
        The model is not called either way."""
        allowance = time_budget(getattr(self.client, "timeout", None), self.max_tokens,
                                self.rates.medians())
        output = allowance.output_tokens if allowance else self.max_tokens
        tokens = asyncio.run(TokenCounter(self.client)(_SYSTEM_PROMPT + "\n" + prompt))
        if output < _min_useful_patch_tokens() or (allowance and tokens > allowance.prompt_tokens):
            self.rates.record_refusal()  # never raises
            exc = LocalTooSlowError(
                f"{LOCAL_TOO_SLOW}: {tokens} prompt / {output} output tokens exceed the "
                f"time budget {allowance}; the local model was not called")
            self._log_too_slow(experiment_logger, phase, exc)
            raise exc
        # #1259: n_ctx is a hard limit (#569), with or without measured rates.
        n_ctx, n_ctx_source = asyncio.run(discover_context_size(self.client))
        if tokens > n_ctx - output - CONTEXT_MARGIN_TOKENS:
            exc = ContextTooSmallError(
                f"{CONTEXT_TOO_SMALL}: {tokens} prompt / {output} output tokens exceed "
                f"n_ctx {n_ctx} ({n_ctx_source}); the local model was not called")
            self._log(experiment_logger, phase, "local_context_too_small", str(exc), warning=True,
                      prompt_tokens=tokens, output_tokens=output, n_ctx=n_ctx,
                      n_ctx_source=n_ctx_source)
            raise exc
        return self._model_call(prompt, _SYSTEM_PROMPT, output, experiment_logger, phase,
                                call_type=call_type, prompt_tokens=tokens)

    @staticmethod
    def _stop_reason(exc: BaseException) -> str | None:
        reason = getattr(exc, "reason", None)
        return reason if reason in EARLY_STOP_REASONS else None

    @classmethod
    def _is_model_timeout(cls, exc: Exception) -> bool:
        # An early stop (#667) is a timeout that was cut short: same handling.
        return (cls._stop_reason(exc) is not None
                or isinstance(exc, (TimeoutError, asyncio.TimeoutError))
                or "timed out" in str(exc).lower()
                or "timeout" in type(exc).__name__.lower())

    def _model_call(self, prompt: str, system: str, max_tokens: int,
                    experiment_logger: Any | None, phase: str, *, call_type: str,
                    temperature: float = 0.0, seed: int | None = None,
                    grammar: str | None = None, **fields: Any) -> str:
        """Call the local model and always leave a latency/outcome event."""
        counter = self.last_plan.counter if self.last_plan is not None else None
        try:
            reused = asyncio.run(self._prefix_reuse(system, prompt, counter))
        except Exception:  # measuring must never fail the call
            reused = 0
        self._last_prefix_reuse = reused
        prompt_tokens_counted = fields.get("prompt_tokens")
        if isinstance(prompt_tokens_counted, int) and not isinstance(prompt_tokens_counted, bool):
            self._reuse_tokens += reused
            self._reuse_prompt_tokens += prompt_tokens_counted
        started = time.monotonic()
        if hasattr(self.client, "last_timings"):
            self.client.last_timings = None
        outcome = "ok"
        stop: dict[str, Any] = {}
        options: dict[str, Any] = {}
        if seed is not None and _accepts_seed(self.client):
            options["seed"] = seed
        if grammar is not None and _accepts_option(self.client, "grammar"):
            options["grammar"] = grammar
        if call_type == "patch":
            fields["sr_grammar"] = "grammar" in options
        try:
            answer = asyncio.run(self.client.complete(
                prompt, system=system, temperature=temperature, max_tokens=max_tokens, **options,
            ))
            return answer
        except BaseException as exc:
            outcome = ("early_stop" if self._stop_reason(exc) else
                       "timeout" if isinstance(exc, Exception) and self._is_model_timeout(exc) else
                       "error" if isinstance(exc, Exception) else "interrupted")
            if outcome in ("early_stop", "timeout"):
                stop = {"stop_reason": getattr(exc, "reason", None) or "timeout",
                        "stop_rates": getattr(exc, "rates", None) or None,
                        "busy_slots": getattr(exc, "busy_slots", None)}
            raise
        finally:
            wall_seconds = time.monotonic() - started
            timings = getattr(self.client, "last_timings", None)
            reported_cached = timings.get("tokens_cached") if isinstance(timings, dict) else None
            self._last_sent = SentPrompt(
                slot=getattr(self.client, "id_slot", None)
                if getattr(self.client, "cache_prompt", True) else None,
                system=system, prompt=prompt,
                tokens_cached=reported_cached if isinstance(reported_cached, (int, float))
                and not isinstance(reported_cached, bool) else None,
                completed=outcome == "ok",
            )
            self._last_call = call_record(call_type, outcome, wall_seconds, timings,
                                          fields.get("prompt_tokens"), temperature=temperature, seed=seed)
            if self._metrics is not None:
                self._metrics.record_call(self._last_call)
            # Measure only the first patch attempt, even if it has no stream.
            stream = getattr(self.client, "last_stream", None)
            if self._first_patch_pending and call_type == "patch":
                self._first_patch_pending = False
                ttft = stream.get("ttft_seconds") if isinstance(stream, dict) else None
                if isinstance(ttft, (int, float)) and not isinstance(ttft, bool):
                    self.last_ttft_s = float(ttft)
            if outcome == "ok":
                self.rates.record(timings)  # never raises
                # #1164: persist the slot after the first successful call so
                # the prefix KV cache survives restarts.
                if system == _SYSTEM_PROMPT and not self._slot_saved and self.slot_cache_key:
                    try:
                        asyncio.run(self._save_slot_cache())
                    except Exception:
                        logger.debug("slot cache save failed", exc_info=True)
            elif stop.get("stop_reason") == "prompt_too_slow":
                # Do this before the generic partial-timings path.  A server may
                # report prompt timings without producing a content token; if
                # record() consumed that sample first, generation would remain
                # unknown and admission could repeat the hopeless call.
                # record_prompt_stop writes the measured prompt and generation
                # fallback in one atomic rates-file replacement.
                timeout = getattr(self.client, "timeout", None)
                prompt_tokens = fields.get("prompt_tokens")
                if (isinstance(timeout, (int, float)) and math.isfinite(timeout)
                        and timeout > 0 and isinstance(prompt_tokens, int)):
                    prompt_timings = (timings if rates_from_timings(timings).get(
                        "prompt_tokens_per_second") else _prompt_bound_timings(prompt_tokens, stop))
                    stored = self.rates.record_prompt_stop(
                        prompt_timings, prompt_tokens=prompt_tokens,
                        timeout_seconds=float(timeout),
                        minimum_output_tokens=MIN_OUTPUT_TOKENS,
                    )
                    if not stored:
                        self.rates.record_timeout(
                            prompt_tokens=prompt_tokens, timeout_seconds=float(timeout),
                            minimum_output_tokens=MIN_OUTPUT_TOKENS,
                        )
            elif outcome in ("timeout", "early_stop") and self.rates.record(timings):
                pass  # #667: the measured partial rates, not guesses
            elif outcome in ("timeout", "early_stop"):
                # Not one usable measurement arrived: fall back to the guess.
                timeout = getattr(self.client, "timeout", None)
                prompt_tokens = fields.get("prompt_tokens")
                if (isinstance(timeout, (int, float)) and math.isfinite(timeout)
                        and timeout > 0 and isinstance(prompt_tokens, int)):
                    self.rates.record_timeout(
                        prompt_tokens=prompt_tokens, timeout_seconds=float(timeout),
                        minimum_output_tokens=MIN_OUTPUT_TOKENS,
                    )
            prompt_rate, generation_rate = self.rates.medians()
            prompt_total = None
            prompt_cached = None
            if isinstance(timings, dict):
                processed_value = timings.get("prompt_n")
                cached_value = timings.get("tokens_cached")
                if isinstance(cached_value, (int, float)) and not isinstance(cached_value, bool):
                    prompt_cached = max(0, cached_value)
                if isinstance(processed_value, (int, float)) and not isinstance(processed_value, bool):
                    # llama-server's prompt_n is the number evaluated on this
                    # call, excluding a reused prefix.
                    prompt_total = max(0, processed_value) + (prompt_cached or 0)
            cache_ratio = (prompt_cached / prompt_total
                           if prompt_cached is not None and prompt_total and prompt_total > 0 else None)
            if cache_ratio is not None:
                cache_ratio = min(1.0, max(0.0, cache_ratio))
            self._log(
                experiment_logger, phase, "local_model_call",
                f"Local {call_type} model call: {outcome} in {wall_seconds:.1f}s",
                warning=outcome != "ok", call_type=call_type, outcome=outcome,
                wall_seconds=wall_seconds, timings=timings,
                prompt_tokens_per_second=prompt_rate,
                generation_tokens_per_second=generation_rate,
                prompt_tokens_cached=prompt_cached,
                prompt_tokens_total=prompt_total,
                prompt_cache_ratio=cache_ratio,
                prefix_reuse_tokens=reused,
                prefix_reuse_ratio=_reuse_ratio(reused, fields.get("prompt_tokens")),
                **({"draft_n": self._last_call.draft_n,
                    "draft_n_accepted": self._last_call.draft_n_accepted,
                    "draft_acceptance_rate": self._last_call.draft_acceptance_rate}
                   if self._last_call.draft_n else {}),
                max_tokens=max_tokens,
                **({"stream": stream} if (stream := getattr(self.client, "last_stream", None))
                   and isinstance(stream, dict) else {}),
                **stop,
                **({"temperature": temperature, "seed": seed} if "sample" in fields else {}),
                **fields,
            )

    def _log_round(self, experiment_logger: Any | None, phase: str, round_no: int, outcome: str,
                   reason: str, **fields: Any) -> None:
        self._log(
            experiment_logger, phase, "local_patch_round",
            f"Local patch round {round_no}/{self.patch_rounds}: {outcome}" + (f" ({reason[:300]})" if reason else ""),
            warning=outcome != "applied", round=round_no, outcome=outcome, reason=reason, **fields,
        )

    @staticmethod
    def _log(experiment_logger: Any | None, phase: str, event: str, message: str,
             *, warning: bool = False, **fields: Any) -> None:
        (logger.warning if warning else logger.info)("%s: %s", event, message)
        if experiment_logger is None:
            return
        method = getattr(experiment_logger, "warning" if warning else "info", None)
        if callable(method):
            try:
                method(phase, event, message, **fields)
            except Exception:  # logging must never fail the run
                logger.debug("experiment logger rejected %s", event, exc_info=True)

    @staticmethod
    def _result(task: str, working_dir: str, stdout: str, error: str | None,
                started: float, *, success: bool, exit_code: int | None,
                timed_out: bool = False) -> WorkerResult:
        return WorkerResult(
            success=success, exit_code=exit_code, stdout=stdout, stderr="",
            runtime_ms=int((time.monotonic() - started) * 1000), timed_out=timed_out,
            stdout_truncated=False, stderr_truncated=False, thread_id=None,
            final_message=stdout or None, usage=None, task=task, working_dir=working_dir,
            sandbox="workspace-write", error=error, provider=PROVIDER,
        )


def _prompt_bound_timings(prompt_tokens: Any, stop: dict[str, Any]) -> dict[str, Any] | None:
    """Timings for "the prompt took longer than this" after a ``prompt_too_slow`` stop."""
    rates = stop.get("stop_rates") or {}
    elapsed = rates.get("elapsed_seconds") if isinstance(rates, dict) else None
    if not (isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) and prompt_tokens > 0
            and isinstance(elapsed, (int, float)) and elapsed > 0):
        return None
    return {"prompt_n": prompt_tokens, "prompt_ms": float(elapsed) * 1000.0}


def _accepts_option(client: Any, name: str) -> bool:
    """Return whether ``client.complete`` accepts *name* or arbitrary keywords."""
    try:
        parameters = inspect.signature(client.complete).parameters
    except (TypeError, ValueError, AttributeError):
        return False
    return name in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())


def _accepts_seed(client: Any) -> bool:
    return _accepts_option(client, "seed")


def is_context_too_small(error: str | None) -> bool:
    return bool(error) and str(error).startswith(CONTEXT_TOO_SMALL)


def is_local_too_slow(error: str | None) -> bool:
    return bool(error) and str(error).startswith(LOCAL_TOO_SLOW)


def local_not_called_reason(error: str | None) -> str | None:
    """``context_too_small`` / ``local_too_slow`` when the local model was never called."""
    if is_context_too_small(error):
        return CONTEXT_TOO_SMALL
    if is_local_too_slow(error):
        return LOCAL_TOO_SLOW
    return None
