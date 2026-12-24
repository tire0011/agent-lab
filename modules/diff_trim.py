"""Near-miss diff trim (#1209 part 1, #1241): trim prompt, protected fingerprint
and safe apply with a hard ban on test files. Pure helpers; verification.py
is not touched. Paths go through ``local_edit_format._safe_path``; on any
failure every touched file is restored byte for byte.
"""

from __future__ import annotations

import difflib
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from modules.local_edit_format import EditBlock, EditFormatError, _safe_path, parse_edit_blocks

# Owner rule (#1241): test files and test configuration a trim must never touch.
PROTECTED_NAMES = frozenset({"conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg"})


class TrimRestoreError(RuntimeError):
    """A rolled-back trim could not restore the original bytes."""


def is_protected_path(path: str) -> bool:
    """True for everything under a ``tests/`` directory and the test configs."""
    parts = path.replace("\\", "/").lower().split("/")
    return "tests" in parts[:-1] or parts[-1] in PROTECTED_NAMES


def protected_fingerprint(worktree: str) -> dict[str, str]:
    """sha256 of every protected file (relative path -> hexdigest), .git excluded."""
    root = Path(worktree).resolve()
    fingerprint: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for name in filenames:
            full = Path(dirpath) / name
            rel = full.relative_to(root).as_posix()
            if is_protected_path(rel):
                fingerprint[rel] = hashlib.sha256(full.read_bytes()).hexdigest()
    return fingerprint


def trim_prompt(diff: str, threshold: int, numstat: Iterable[tuple[str, int, int]]) -> str:
    """Owner rule: comments, long docstrings and unrelated reformatting may go;
    tests, error handling, validation, logging and checks must stay."""
    files = ", ".join(f"{path}:+{added}/-{removed}" for path, added, removed in numstat)
    return (
        f"The diff below is over the {threshold}-line limit. Cut ONLY optional material:\n"
        "comments, long docstrings, blank lines, unrelated reformatting. NEVER touch test\n"
        "files or test configuration; error handling, validation, logging and checks must\n"
        "stay. Answer ONLY in SEARCH/REPLACE blocks:\n<<<<<<< SEARCH\nexact text\n=======\n"
        f"replacement\n>>>>>>> REPLACE\n\nFiles: {files}\n\n{diff}"
    )


@dataclass(frozen=True)
class TrimResult:
    """Outcome of :func:`apply_trim`; ``numstat`` holds the per-file
    ``(path, added, removed)`` rows of the applied change (empty on refusal)."""

    applied: bool
    numstat: tuple[tuple[str, int, int], ...]
    reason: str


def _line_delta(before: str, after: str) -> tuple[int, int]:
    """(added, removed) line counts between two versions of one file."""
    added = removed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
        None, before.splitlines(), after.splitlines()
    ).get_opcodes():
        removed += (i2 - i1) if tag in ("replace", "delete") else 0
        added += (j2 - j1) if tag in ("replace", "insert") else 0
    return added, removed


def _restore(root: Path, originals: dict[str, bytes]) -> None:
    """Write every touched file back byte for byte; raise if any restore fails."""
    for path, data in originals.items():
        target = root / path
        target.write_bytes(data)
        if target.read_bytes() != data:
            raise TrimRestoreError(f"could not restore {path} after a failed trim")


def apply_trim(worktree: str, blocks: str | Iterable[EditBlock]) -> TrimResult:
    """Apply SEARCH/REPLACE *blocks* (raw model text or parsed blocks). Protected
    paths (under ``tests/``, ``conftest.py``, ``pytest.ini``, ``pyproject.toml``,
    ``setup.cfg``) are refused before any write. If a block fails to apply or the
    protected fingerprint taken before and after differs, every touched file is
    restored byte for byte and the result is ``applied=False``."""
    root = Path(worktree).resolve()
    before_fp = protected_fingerprint(str(root))
    originals: dict[str, bytes] = {}
    try:
        parsed = parse_edit_blocks(blocks) if isinstance(blocks, str) else list(blocks)
        if not parsed:
            raise EditFormatError("no edit blocks to apply")
        updated: dict[str, str] = {}
        for block in parsed:
            full = _safe_path(root, block.path, block.number)
            if is_protected_path(block.path):
                raise EditFormatError(f"block {block.number}: protected test path {block.path!r}")
            if full.resolve() != full or not full.is_file():
                raise EditFormatError(f"block {block.number}: not a regular file {block.path!r}")
            if block.path not in originals:
                originals[block.path] = full.read_bytes()
                updated[block.path] = originals[block.path].decode("utf-8")
            if not block.search or updated[block.path].count(block.search) != 1:
                raise EditFormatError(f"block {block.number}: SEARCH not found exactly once")
            updated[block.path] = updated[block.path].replace(block.search, block.replacement, 1)
    except Exception as exc:
        return TrimResult(False, (), f"trim refused, nothing written: {exc}")
    try:
        for path, text in updated.items():
            (root / path).write_bytes(text.encode("utf-8"))
        if protected_fingerprint(str(root)) != before_fp:
            raise EditFormatError("protected files changed during the trim")
    except BaseException as exc:
        _restore(root, originals)
        if not isinstance(exc, Exception):
            raise
        return TrimResult(False, (), f"trim rolled back, originals restored: {exc}")
    numstat = tuple(
        (path, *_line_delta(originals[path].decode("utf-8"), text))
        for path, text in updated.items()
    )
    return TrimResult(True, numstat, f"applied {len(parsed)} block(s) to {len(updated)} file(s)")
