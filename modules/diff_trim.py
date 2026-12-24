"""Near-miss diff trim (#1209). Owner rule (2026-12-23) enforced in code, not
just in the prompt: test files and test configuration are off limits, and every
changed line must be blank, a comment or docstring text - no check, validation,
logging or error handling can be cut, and no code line can be added."""

from __future__ import annotations

import difflib
from pathlib import Path, PurePosixPath
from typing import Iterable

from modules.local_edit_format import EditFormatError, _safe_path, parse_edit_blocks

_ROOT_CONFIGS = {"pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml",
                 "pyproject.toml", "setup.cfg", "setup.py", "tox.ini"}


def is_protected_path(path: str) -> bool:
    """Test files and test configuration a trim must never change (#1209)."""
    p = path.replace("\\", "/").lower()
    name, parts = p.rsplit("/", 1)[-1], p.split("/")
    return (name.startswith("test_") or "_test." in name or name == "conftest.py"
            or "test" in parts or "tests" in parts or p in _ROOT_CONFIGS)


def trim_prompt(diff: str, threshold: int, per_file_numstat: Iterable[tuple[str, int, int]]) -> str:
    files = ", ".join(f"{p}:+{a}/-{r}" for p, a, r in per_file_numstat)
    return (
        f"The diff below is over the {threshold}-line limit. Cut ONLY optional material: long\n"
        "docstrings, comment blocks, blank lines. NEVER change test files or test configuration,\n"
        "and never add, remove or edit a code line (error handling, validation, logging, safety\n"
        "checks must stay). Answer ONLY in SEARCH/REPLACE blocks:\n"
        "path/to/file.py\n<<<<<<< SEARCH\nexact text\n=======\nreplacement\n>>>>>>> REPLACE\n\n"
        f"Files: {files}\n\n{diff}"
    )


def _optional_flags(text: str) -> tuple[list[bool], bool]:
    """Per-line optional flags (blank, comment, docstring text, bare delimiter) and
    the final triple-quote state. Only bare or in-doc delimiter lines toggle the
    state, so a code line like ``x = \"\"\"`` never opens a docstring: fail closed."""
    flags, in_doc = [], False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            flags.append(True)
            continue
        quote = min((i for i in (line.find('"""'), line.find("'''")) if i >= 0), default=-1)
        bare = quote >= 0 and not line[:quote].strip(" \t\rbufRBFU\"'")
        flags.append(in_doc or bare)
        if (bare or in_doc) and (line.count('"""') + line.count("'''")) % 2:
            in_doc = not in_doc
    return flags, in_doc


def _only_optional_edits(search: str, replacement: str) -> bool:
    """True when every added or removed line is blank, comment or docstring text."""
    s_flags, s_state = _optional_flags(search)
    r_flags, r_state = _optional_flags(replacement)
    if s_state or r_state:
        return False
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
        None, search.splitlines(), replacement.splitlines()
    ).get_opcodes():
        if tag in ("delete", "replace") and not all(s_flags[i1:i2]):
            return False
        if tag in ("insert", "replace") and not all(r_flags[j1:j2]):
            return False
    return True


def apply_trim(worktree: str, model_output: str, eligible: Iterable[str]) -> tuple[bool, str]:
    """Apply SEARCH/REPLACE blocks; (ok, detail). Byte-identical on failure.
    Targets must stay inside the worktree (no absolute paths, .., symlinks, .git),
    be existing files of the original diff and not protected; an empty SEARCH is
    refused; each SEARCH must match exactly once; changed lines must be optional."""
    root = Path(worktree)
    try:
        blocks = parse_edit_blocks(model_output)
    except EditFormatError as exc:
        return False, str(exc)
    eligible, snapshots, targets = set(eligible), {}, []
    try:
        for block in blocks:
            full = _safe_path(root, block.path, block.number)
            if (".git" in PurePosixPath(block.path).parts or full.is_symlink()
                    or block.path not in eligible or not full.is_file()):
                raise EditFormatError(f"block {block.number}: unsafe or ineligible path {block.path!r}")
            if is_protected_path(block.path):
                raise EditFormatError(f"block {block.number}: protected test file {block.path}")
            if not block.search:
                raise EditFormatError(f"block {block.number}: empty SEARCH (whole-file rewrite)")
            if not _only_optional_edits(block.search, block.replacement):
                raise EditFormatError(f"block {block.number}: changes code lines in {block.path}")
            if block.path not in snapshots:
                snapshots[block.path] = full.read_bytes()
            targets.append((full, block))
        for full, block in targets:
            content = full.read_text()
            if content.count(block.search) != 1:
                raise EditFormatError(f"SEARCH not found exactly once in {block.path}")
            full.write_text(content.replace(block.search, block.replacement, 1))
    except Exception as exc:
        for path, data in snapshots.items():
            (root / path).write_bytes(data)
        return False, str(exc)
    return True, "applied"
