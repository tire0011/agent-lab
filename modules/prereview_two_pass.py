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
TITLE_CAP = 200  # a long title must not push the path and diff out of the prompt

_TRUNCATED = "\n... [diff truncated to fit the prompt budget]\n"
_QUOTE = re.compile(r"`([^`\n]+)`")
_DIFF_HEAD = re.compile(r'^diff --git "?a/(.*?)"? "?b/(.*?)"?$')
_SKIP_LINES = ("deleted file mode", "Binary files ", "GIT binary patch")


def _is_test_path(path: str) -> bool:
    parts = path.split("/")
    return (any(part in ("test", "tests") for part in parts)
            or parts[-1].startswith("test_") or parts[-1].endswith("_test.py"))


def split_diff(diff: str) -> list[tuple[str, str]]:
    """``(path, file_diff)`` pairs of a git diff, non-test Python first; deleted and binary files skipped."""
    chunks = []
    for line in str(diff or "").split("\n"):  # splitlines() would also split at form feeds
        if line.startswith("diff --git "):
            chunks.append([line])
        elif chunks:
            chunks[-1].append(line)
    files = []
    for chunk in chunks:
        head = _DIFF_HEAD.match(chunk[0])
        path = (head.group(2) if head else chunk[0]).strip()
        if not any(line.startswith(_SKIP_LINES) for line in chunk):
            files.append((path, "\n".join(chunk)))
    files.sort(key=lambda item: 0 if item[0].endswith(".py") and not _is_test_path(item[0]) else 1)
    return files


def _cut(text: str, size: int) -> str:
    return text.encode("utf-8")[: max(0, size)].decode("utf-8", errors="ignore")


def _fit(text: str) -> str:
    """*text* cut from its end, marker included, to at most ``prompt_byte_cap()`` bytes."""
    cap = prompt_byte_cap()
    if len(text.encode("utf-8")) <= cap:
        return text
    return _cut(_cut(text, cap - len(_TRUNCATED.encode("utf-8"))) + _TRUNCATED, cap)


def file_prompt(title: str, path: str, file_diff: str) -> str:
    """The prompt for one file; the complete text respects ``prompt_byte_cap()``."""
    return _fit(
        "You are a strict pre-reviewer standing in front of a paid code review.\n"
        f"Report at most {MAX_FILE_FINDINGS} blocking problems in this one file: concrete issues "
        "that would make a reviewer block the merge (correctness bugs, security holes, bypassed limits).\n"
        "Answer one line per problem, exactly \"(N) <file path>: <problem>\", most severe first; "
        "each problem must quote one added line of the diff in backticks. If nothing is blocking, "
        "answer exactly \"NONE\".\n"
        f"\nIssue: {str(title or '')[:TITLE_CAP]}\n\nFile: {path}\n\nDiff:\n{file_diff}"
    )


def is_grounded(claim: str, file_diff: str) -> bool:
    """True only if a backtick quote of at least ``MIN_QUOTE_LEN`` characters
    of *claim* appears in an added line of *file_diff*, ignoring whitespace."""
    added = ["".join(line[1:].split()) for line in str(file_diff or "").split("\n")
             if line.startswith("+") and not line.startswith("+++ ")]
    quotes = [quote.split() for quote in _QUOTE.findall(str(claim or ""))]
    return any("".join(words) in line for words in quotes
               if len(" ".join(words)) >= MIN_QUOTE_LEN for line in added)


def check_prompt(claim: str, file_diff: str) -> str:
    """The refutation prompt, under the same byte cap; instructions come first
    so that a cut only ever shortens the diff or an oversized claim."""
    return _fit(
        "You are a strict reviewer trying to REFUTE a blocking-problem claim about a diff.\n"
        "If the claim is wrong, already handled, or not grounded in an added line, it is refuted. "
        "Start your answer with exactly CONFIRMED (real blocker) or REFUTED (not a blocker).\n"
        f"\nClaim: {claim}\n\nDiff of the file:\n{file_diff}"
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
        calls += 1
        for finding in local_claims(ask(file_prompt(title, path, file_diff))):
            # match() needs the reviewed file named
            claim = finding.text if finding.path == path else f"{path}: {finding.text}"
            raw.append((claim, file_diff))
    grounded = [(claim, fd) for claim, fd in raw if is_grounded(claim, fd)]
    confirmed = []
    for claim, file_diff in grounded[: max(0, max_checks)]:
        verdict = ask(check_prompt(claim, file_diff))
        calls += 1
        if re.match(r"CONFIRMED\b", str(verdict or "")):
            confirmed.append(claim)
    answer = ("Blocking problems: " + " ".join(f"({n}) {c}" for n, c in enumerate(confirmed, 1))) \
        if confirmed else "NONE"
    return {"answer": answer, "calls": calls, "files_skipped": len(files) - len(reviewed),
            "raw_claims": [c for c, _ in raw], "grounded_claims": [c for c, _ in grounded],
            "confirmed_claims": confirmed}
