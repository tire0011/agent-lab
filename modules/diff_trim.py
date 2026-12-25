"""Trim proposed edits while preserving protected files."""

from __future__ import annotations

import hashlib
import os
import re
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
    return (f"Trim to {threshold} lines. Remove only comments, long docstrings and unrelated reformatting. "
            "Keep tests, test configuration, error handling, validation, logging and checks. "
            "Return only blocks like:\npath/to/file.py\n<<<<<<< SEARCH\nexact text\n=======\n"
            f"replacement\n>>>>>>> REPLACE\n{list(numstat)}\n{diff}")


def apply_trim(worktree: str, blocks, baseline: str = "HEAD") -> TrimResult:
    """Apply edit *blocks*; on any failure restore every attempted file byte for byte."""
    root = Path(worktree).resolve()
    originals, attempted = {}, []
    try:
        if isinstance(blocks, str):
            text = blocks.strip()
            fence = re.fullmatch(r"```\w*[ \t]*\r?\n(.*)\r?\n```[ \t]*", text, re.S)
            # Only a fence wrapping the whole text is an outer wrapper; fences
            # inside SEARCH/REPLACE content are legitimate (e.g. trimming a
            # Markdown file) and stray fence lines fail as residue (#1251).
            body = fence[1] if fence else text
            blocks = parse_edit_blocks(body, strip_fence=False)
        before = protected_fingerprint(str(root))
        edits: dict[Path, str] = {}
        for block in blocks:
            path = _safe_path(root, block.path, block.number)
            if (".git" in path.relative_to(root).parts or path.resolve() != path
                    or not path.is_file() or path.stat().st_nlink != 1):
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
    except BaseException as error:
        failures, interrupt = [], None
        for path in reversed(attempted):
            try:
                path.write_bytes(originals[path])
            except BaseException as exc:
                failures.append(f"rollback failed for {path}: {exc}")
                if interrupt is None and not isinstance(exc, Exception):
                    interrupt = exc
        if isinstance(error, Exception):
            if interrupt is not None:
                # Every file was still attempted, but a BaseException raised by
                # a restore write (e.g. KeyboardInterrupt) must not be
                # swallowed; it propagates with the original error as context.
                if hasattr(interrupt, "add_note"):
                    interrupt.add_note("; ".join([f"while handling: {error}", *failures]))
                raise interrupt
            return TrimResult(False, (), "; ".join([str(error), *failures]))
        if failures and hasattr(error, "add_note"):
            error.add_note("; ".join(failures))
        raise
