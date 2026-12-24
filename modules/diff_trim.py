"""Near-miss diff trim (#1209 part 1, #1241): trim prompt, protected fingerprint, safe apply
with a hard ban on test files and Git metadata; failures restore every touched file."""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from modules.local_edit_format import EditBlock, EditFormatError, _safe_path, parse_edit_blocks
from modules.review_size_stats import parse_numstat_files

PROTECTED_NAMES = frozenset({"conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg"})


def is_protected_path(path: str) -> bool:
    """Owner rule (#1241): True for tests/, the test configs and .git metadata."""
    parts = path.replace("\\", "/").lower().split("/")
    return "tests" in parts[:-1] or ".git" in parts or parts[-1] in PROTECTED_NAMES


def protected_fingerprint(worktree: str) -> dict[str, str]:
    """sha256 of every protected file, relative path -> hexdigest."""
    root = Path(worktree).resolve()
    fingerprint: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for name in filenames:
            rel = (Path(dirpath) / name).relative_to(root).as_posix()
            if name != ".git" and is_protected_path(rel):
                fingerprint[rel] = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    return fingerprint


def trim_prompt(diff: str, threshold: int, numstat: Iterable[tuple[str, int, int]]) -> str:
    """Comments, long docstrings and reformatting may go; tests, error handling,
    validation, logging and checks must stay (owner rule #1241)."""
    files = ", ".join(f"{p}:+{a}/-{r}" for p, a, r in numstat)
    return (
        f"The diff below is over the {threshold}-line limit. Cut ONLY optional material:\n"
        "comments, long docstrings, blank lines, unrelated reformatting. NEVER touch test\n"
        "files or test configuration; error handling, validation, logging and checks must\n"
        "stay. Answer ONLY in SEARCH/REPLACE blocks, each headed by its relative path:\n"
        "path/to/file.py\n<<<<<<< SEARCH\nexact text\n=======\nreplacement\n>>>>>>> REPLACE\n\n"
        f"Files: {files}\n\n{diff}"
    )


@dataclass(frozen=True)
class TrimResult:
    """Outcome of apply_trim; numstat is the worktree diff vs its Git baseline."""

    applied: bool
    numstat: tuple[tuple[str, int, int], ...]
    reason: str


def _git_numstat(root: Path, baseline: str) -> tuple[tuple[str, int, int], ...]:
    """Worktree diff against *baseline* as (path, added, removed) rows."""
    done = subprocess.run(["git", "diff", "--no-renames", "--numstat", baseline, "--"],
                          cwd=root, capture_output=True, timeout=30)
    if done.returncode != 0:
        raise EditFormatError(done.stderr.decode("utf-8", "replace").strip() or "git diff failed")
    return tuple(parse_numstat_files(done.stdout.decode("utf-8", "replace")))


def _restore(root: Path, originals: dict[str, bytes], attempted: Iterable[str]) -> list[str]:
    """Write back every attempted file that differs; return unrecovered paths."""
    problems = []
    for rel in attempted:
        target = root / rel
        try:
            if target.read_bytes() != originals[rel]:
                target.write_bytes(originals[rel])
            if target.read_bytes() != originals[rel]:
                problems.append(rel)
        except OSError:
            problems.append(rel)
    return problems


def apply_trim(worktree: str, blocks: str | Iterable[EditBlock], baseline: str = "HEAD") -> TrimResult:
    """Apply SEARCH/REPLACE *blocks* (raw text or parsed). Protected or unsafe paths are
    refused before any write; on any failure every touched file is restored byte for byte
    and applied is False (unrecovered files named; interrupts re-raised after restore)."""
    root = Path(worktree).resolve()
    before_fp = protected_fingerprint(str(root))
    originals: dict[str, bytes] = {}
    updated: dict[str, str] = {}
    attempted: list[str] = []
    try:
        parsed = parse_edit_blocks(blocks) if isinstance(blocks, str) else list(blocks)
        if not parsed:
            raise EditFormatError("no edit blocks to apply")
        for block in parsed:
            full = _safe_path(root, block.path, block.number)
            rel = full.relative_to(root).as_posix()  # canonical key: ./f.py == f.py
            if is_protected_path(rel):
                raise EditFormatError(f"block {block.number}: protected path {block.path!r}")
            if full.resolve() != full or not full.is_file():
                raise EditFormatError(f"block {block.number}: not a regular file {block.path!r}")
            if rel not in originals:
                originals[rel] = full.read_bytes()
                updated[rel] = originals[rel].decode("utf-8")
            if not block.search or updated[rel].count(block.search) != 1:
                raise EditFormatError(f"block {block.number}: SEARCH not found exactly once")
            updated[rel] = updated[rel].replace(block.search, block.replacement, 1)
    except Exception as exc:
        return TrimResult(False, (), f"trim refused, nothing written: {exc}")
    try:
        for rel, text in updated.items():
            attempted.append(rel)  # record before writing: a write may fail halfway
            (root / rel).write_bytes(text.encode("utf-8"))
        if protected_fingerprint(str(root)) != before_fp:
            raise EditFormatError("protected files changed during the trim")
        numstat = _git_numstat(root, baseline)
    except BaseException as exc:
        problems = _restore(root, originals, attempted)
        if not isinstance(exc, Exception):
            raise  # interrupted: everything restorable is restored, then propagate
        reason = f"trim rolled back, originals restored: {exc}"
        if problems:
            reason += f"; UNRECOVERED: {', '.join(problems)}"
        return TrimResult(False, (), reason)
    return TrimResult(True, numstat, f"applied {len(parsed)} block(s) to {len(updated)} file(s)")
