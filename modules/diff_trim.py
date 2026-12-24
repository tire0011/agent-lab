"""Diff trim for #1241: protected_fingerprint (part A) plus trim_prompt() and
apply_trim() with _safe_path checks and byte-exact rollback (part B).

``protected_fingerprint`` hashes the relative path and bytes of every file
under ``tests/`` plus the root files in ``PROTECTED_ROOT_FILES``, in sorted
order; missing files are skipped.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections import namedtuple
from pathlib import Path

from modules.local_edit_format import _safe_path, parse_edit_blocks
from modules.review_size_stats import parse_numstat_files

PROTECTED_ROOT_FILES = ("conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg")

TrimResult = namedtuple("TrimResult", "applied numstat reason")


def protected_fingerprint(worktree: str) -> str:
    """SHA-256 over the sorted relative paths and bytes of protected files."""
    root = os.path.abspath(worktree)
    rel_paths = [os.path.relpath(os.path.join(folder, name), root)
                 for folder, _dirs, files in os.walk(os.path.join(root, "tests"))
                 for name in files]
    rel_paths.extend(PROTECTED_ROOT_FILES)
    digest = hashlib.sha256()
    for rel in sorted(set(rel_paths)):
        path = os.path.join(root, rel)
        if os.path.isfile(path):
            digest.update(rel.encode() + b"\0" + Path(path).read_bytes() + b"\0")
    return digest.hexdigest()


def trim_prompt(diff: str, threshold: int, numstat: list[tuple[str, int, int]]) -> str:
    """Prompt to trim *diff* to *threshold* lines under the owner rule."""
    return (f"Trim this diff to at most {threshold} lines. Remove only comments, long "
            "docstrings and unrelated reformatting. Keep tests, error handling, "
            "validation, logging and checks. Return only SEARCH/REPLACE edit blocks.\n"
            f"numstat: {list(numstat)}\n{diff}")


def apply_trim(worktree: str, blocks, baseline: str = "HEAD") -> TrimResult:
    """Apply edit *blocks*; on any failure restore every attempted file byte for byte."""
    root = Path(worktree).resolve()
    originals: dict[Path, bytes] = {}
    attempted: list[Path] = []
    try:
        before = protected_fingerprint(str(root))
        edits: dict[Path, str] = {}
        for block in (parse_edit_blocks(blocks) if isinstance(blocks, str) else blocks):
            path = _safe_path(root, block.path, block.number)
            if ".git" in path.relative_to(root).parts or path.resolve() != path:
                raise ValueError(f"unsafe path: {block.path}")
            if path not in originals:
                originals[path] = path.read_bytes()
                edits[path] = originals[path].decode()
            if not block.search or edits[path].count(block.search) != 1:
                raise ValueError(f"SEARCH must match exactly once in {block.path}")
            edits[path] = edits[path].replace(block.search, block.replacement, 1)
        if not edits:
            raise ValueError("no edits")
        for path, content in edits.items():
            attempted.append(path)
            path.write_bytes(content.encode())
        if protected_fingerprint(str(root)) != before:
            raise ValueError("protected files changed")
        stats = subprocess.check_output(
            ["git", "diff", "--no-renames", "--numstat", baseline, "--"],
            cwd=root, timeout=30, text=True)
        return TrimResult(True, tuple(parse_numstat_files(stats)), "applied")
    except Exception as error:
        for path in reversed(attempted):
            if not path.exists() or path.read_bytes() != originals[path]:
                path.write_bytes(originals[path])
        return TrimResult(False, (), str(error))
