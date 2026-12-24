"""Near-miss diff trim (#1209): free local pass cutting optional material from
a verified diff at most 1.5x the pre-review limit. Owner rule (2026-12-23):
test files are off limits; any trim touching one is rejected."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from modules.local_edit_format import EditFormatError, parse_edit_blocks


def is_test_file(path: str) -> bool:
    p = path.replace("\\", "/").lower()
    name = p.rsplit("/", 1)[-1]
    return (name.startswith("test_") or "_test." in name
            or p.startswith("tests/") or "/tests/" in p or "/test/" in p)


def trim_prompt(diff: str, threshold: int, per_file_numstat: Iterable[tuple[str, int, int]]) -> str:
    files = ", ".join(f"{p}:+{a}/-{r}" for p, a, r in per_file_numstat)
    return (
        f"The diff below is over the {threshold}-line limit. Cut ONLY optional material:\n"
        "- long docstrings and comment blocks\n- unrelated reformatting\n"
        "- unused code that this same diff added\n"
        "NEVER change test files, error handling, validation, logging or safety checks.\n"
        "Keep the asked behaviour and at least one test per new function.\n"
        "Answer ONLY in SEARCH/REPLACE blocks:\n"
        "path/to/file.py\n<<<<<<< SEARCH\nexact text\n=======\nreplacement\n>>>>>>> REPLACE\n\n"
        f"Files: {files}\n\n{diff}"
    )


def apply_trim(worktree: str, model_output: str) -> tuple[bool, str]:
    """Apply SEARCH/REPLACE blocks; (ok, detail). Byte-identical on failure.
    Owner rule: a trim touching a test file is rejected before any write."""
    root = Path(worktree)
    try:
        blocks = parse_edit_blocks(model_output)
    except EditFormatError as exc:
        return False, str(exc)
    for block in blocks:
        if is_test_file(block.path):
            return False, f"trim touches test file {block.path} (owner rule)"
    snapshots: dict[str, bytes | None] = {}
    try:
        for block in blocks:
            full = root / block.path
            if block.path not in snapshots:
                snapshots[block.path] = full.read_bytes() if full.is_file() else None
        for block in blocks:
            full = root / block.path
            content = full.read_text() if full.is_file() else ""
            if block.search:
                if block.search not in content:
                    raise EditFormatError(f"SEARCH not found in {block.path}")
                content = content.replace(block.search, block.replacement, 1)
            else:
                content = block.replacement
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content)
    except Exception as exc:
        for path, data in snapshots.items():
            full = root / path
            if data is None:
                full.unlink(missing_ok=True)
            else:
                full.write_bytes(data)
        return False, str(exc)
    return True, "applied"
