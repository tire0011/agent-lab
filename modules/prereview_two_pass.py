"""Pure two-pass free pre-review (#1411, #1189 part 1): one prompt per changed
file, then one refutation check per claim. No provider import, network or
wiring; the caller injects ``ask`` and its exceptions propagate. Claim parsing
and the byte cap reuse ``modules/prereview_replay.py``."""

from __future__ import annotations

import re
from collections.abc import Callable

from modules.prereview_replay import local_claims, prompt_byte_cap

MAX_FILE_FINDINGS = 2  # a file prompt asks for at most this many problems
MIN_QUOTE_LEN = 8  # a shorter backtick quote cannot ground a claim

_TRUNCATED = "\n... [diff truncated to fit the prompt budget]\n"
_QUOTE = re.compile(r"`([^`\n]+)`")
_DIFF_HEAD = re.compile(r"^diff --git a/(.*?) b/(.*)$")
_SKIP_LINES = ("deleted file mode", "Binary files ", "GIT binary patch", "+++ /dev/null")


def _is_test_path(path: str) -> bool:
    parts = path.split("/")
    return (any(part in ("test", "tests") for part in parts)
            or parts[-1].startswith("test_") or parts[-1].endswith("_test.py"))


def split_diff(diff: str) -> list[tuple[str, str]]:
    """``(path, file_diff)`` pairs of a git diff, non-test Python first; deleted and binary files skipped."""
    chunks = []
    for line in str(diff or "").splitlines():
        if line.startswith("diff --git "):
            chunks.append([line])
        elif chunks:
            chunks[-1].append(line)
    files = []
    for chunk in chunks:
        head = _DIFF_HEAD.match(chunk[0])
        path = (head.group(2) if head else chunk[0]).strip().strip('"')
        if any(line.startswith(_SKIP_LINES) for line in chunk):
            continue
        files.append((path, "\n".join(chunk)))
    files.sort(key=lambda item: 0 if item[0].endswith(".py") and not _is_test_path(item[0]) else 1)
    return files


def file_prompt(title: str, path: str, file_diff: str) -> str:
    """The per-file prompt under ``prompt_byte_cap()``: at most
    ``MAX_FILE_FINDINGS`` blocking problems of this file, each quoting an
    added line in backticks, or exactly ``NONE``."""
    cap = prompt_byte_cap()
    head = (
        "You are a strict pre-reviewer standing in front of a paid code review.\n"
        f"Report at most {MAX_FILE_FINDINGS} blocking problems in this one file: concrete issues "
        "that would make a reviewer block the merge (correctness bugs, security holes, bypassed limits).\n"
        "Answer one line per problem, exactly \"(N) <file path>: <problem>\", most severe first; "
        "each problem must quote one added line of the diff in backticks. If nothing is blocking, "
        "answer exactly \"NONE\".\n"
        f"\nIssue: {str(title or '')}\n\nFile: {path}\n\nDiff:\n"
    )
    body = str(file_diff or "")
    if len((head + body).encode("utf-8")) <= cap:
        return head + body
    budget = cap - len(head.encode("utf-8")) - len(_TRUNCATED.encode("utf-8"))
    cut = body.encode("utf-8")[: max(0, budget)].decode("utf-8", errors="ignore")
    return head + cut + _TRUNCATED


def _squash(text: str) -> str:
    return " ".join(str(text or "").split())


def is_grounded(claim: str, file_diff: str) -> bool:
    """True only if a backtick quote of at least ``MIN_QUOTE_LEN`` characters
    of *claim* appears in an added line of *file_diff*, ignoring whitespace."""
    added = [_squash(line[1:]) for line in str(file_diff or "").splitlines()
             if line.startswith("+") and not line.startswith("+++")]
    for quote in _QUOTE.findall(str(claim or "")):
        if len(quote) < MIN_QUOTE_LEN:
            continue
        squashed = _squash(quote)
        if squashed and any(squashed in line for line in added):
            return True
    return False


def check_prompt(claim: str, file_diff: str) -> str:
    """The refutation prompt; the answer must start with ``CONFIRMED`` or
    ``REFUTED``, anything else counts as refuted."""
    return (
        "You are a strict reviewer trying to REFUTE a blocking-problem claim about a diff.\n"
        f"Claim: {claim}\n\nDiff of the file:\n{file_diff}\n\n"
        "If the claim is wrong, already handled, or not grounded in an added line, it is refuted. "
        "Start your answer with exactly CONFIRMED (real blocker) or REFUTED (not a blocker)."
    )


def review(diff: str, title: str, ask: Callable[[str], str],
           max_files: int = 6, max_checks: int = 6) -> dict:
    """Run both passes over *diff* with the injected *ask*; returns ``answer``
    (the confirmed claims as one ``Blocking problems: (N) ...`` list parseable
    by ``local_claims``, or ``NONE``), ``calls``, ``raw_claims``,
    ``grounded_claims``, ``confirmed_claims`` and ``files_skipped`` (split
    files beyond *max_files*). Exceptions from *ask* propagate to the caller.
    """
    files = split_diff(diff)
    reviewed = files[: max(0, max_files)]
    calls, raw = 0, []
    for path, file_diff in reviewed:
        answer = ask(file_prompt(title, path, file_diff))
        calls += 1
        for finding in local_claims(answer):
            claim = finding.text
            if finding.path and finding.path not in claim:
                claim = f"{finding.path}: {claim}"
            raw.append((claim, file_diff))
    grounded = [(claim, fd) for claim, fd in raw if is_grounded(claim, fd)]
    confirmed = []
    for claim, file_diff in grounded[: max(0, max_checks)]:
        verdict = ask(check_prompt(claim, file_diff))
        calls += 1
        if str(verdict or "").startswith("CONFIRMED"):
            confirmed.append(claim)
    answer = ("Blocking problems: " + " ".join(f"({n}) {c}" for n, c in enumerate(confirmed, 1))) \
        if confirmed else "NONE"
    return {"answer": answer, "calls": calls, "files_skipped": len(files) - len(reviewed),
            "raw_claims": [c for c, _ in raw], "grounded_claims": [c for c, _ in grounded],
            "confirmed_claims": confirmed}
