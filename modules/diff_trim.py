"""Near-miss diff trim (#1209), part 1: prompt and safe apply.

Owner rule (2026-12-23) is enforced in code, not only in the prompt: test files
and test configuration are off limits, and a trimmed Python file must have the
same AST as before once docstrings are ignored. So only comments, blank lines,
docstrings and reformatting can go; no check, validation, logging or error
handling can be cut or weakened. Nothing is written unless every block passes.
"""

from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path, PurePosixPath
from typing import Iterable

from modules.local_edit_format import EditFormatError, _safe_path, parse_edit_blocks

_ROOT_CONFIGS = {"pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml",
                 "pyproject.toml", "setup.cfg", "setup.py", "tox.ini", "noxfile.py"}


class TrimRestoreError(RuntimeError):
    """A failed trim could not restore the original bytes; the worktree needs recovery."""


def is_protected_path(path: str) -> bool:
    """Test files and test configuration a trim must never change."""
    p = path.replace("\\", "/").lower().lstrip("./")
    name, parts = p.rsplit("/", 1)[-1], p.split("/")
    return (name.startswith("test_") or "_test." in name or name == "conftest.py"
            or "test" in parts or "tests" in parts or name in _ROOT_CONFIGS)


def protected_fingerprint(worktree: str) -> dict[str, str]:
    """sha256 of every protected file (ignored and untracked included, .git
    excluded), so a caller can prove the trim and its test run changed none."""
    root, result = Path(worktree), {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for name in filenames:
            full = Path(dirpath) / name
            rel = full.relative_to(root).as_posix()
            if is_protected_path(rel):
                data = os.readlink(full).encode() if full.is_symlink() else full.read_bytes()
                result[rel] = hashlib.sha256(data).hexdigest()
    return result


def trim_prompt(diff: str, threshold: int, per_file_numstat: Iterable[tuple[str, int, int]]) -> str:
    files = ", ".join(f"{p}:+{a}/-{r}" for p, a, r in per_file_numstat)
    return (
        f"The diff below is over the {threshold}-line limit. Cut ONLY optional material in\n"
        "Python production files: comments, long docstrings, blank lines, unrelated\n"
        "reformatting. NEVER touch test files or test configuration, and never change code:\n"
        "error handling, validation, logging and safety checks must stay. Edits that change\n"
        "the code are rejected. Answer ONLY in SEARCH/REPLACE blocks:\n"
        "path/to/file.py\n<<<<<<< SEARCH\nexact text\n=======\nreplacement\n>>>>>>> REPLACE\n\n"
        f"Files: {files}\n\n{diff}"
    )


class _DropDocstrings(ast.NodeTransformer):
    def visit_Expr(self, node: ast.Expr):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        return node


def _code_shape(source: str) -> str:
    return ast.dump(_DropDocstrings().visit(ast.parse(source)))


def apply_trim(worktree: str, model_output: str, eligible: Iterable[str]) -> tuple[bool, str]:
    """Apply SEARCH/REPLACE blocks; (ok, detail). On any refusal nothing is written.
    Targets must be existing, non-protected ``.py`` files of the original diff
    (*eligible*) inside the worktree, with no symlink anywhere on the path; an
    empty SEARCH is refused; each SEARCH must match exactly once."""
    root = Path(worktree).resolve()
    eligible = set(eligible)
    try:
        blocks = parse_edit_blocks(model_output)
        before: dict[str, bytes] = {}
        after: dict[str, str] = {}
        for block in blocks:
            full = _safe_path(root, block.path, block.number)
            parts = PurePosixPath(block.path).parts
            if (".git" in parts or block.path not in eligible or not block.path.endswith(".py")
                    or full.resolve() != root.joinpath(*parts) or not full.is_file()):
                raise EditFormatError(f"block {block.number}: unsafe or ineligible path {block.path!r}")
            if is_protected_path(block.path):
                raise EditFormatError(f"block {block.number}: protected test file {block.path}")
            if not block.search:
                raise EditFormatError(f"block {block.number}: empty SEARCH (whole-file rewrite)")
            if block.path not in before:
                before[block.path] = full.read_bytes()
                after[block.path] = before[block.path].decode("utf-8")
            if after[block.path].count(block.search) != 1:
                raise EditFormatError(f"block {block.number}: SEARCH not found exactly once")
            after[block.path] = after[block.path].replace(block.search, block.replacement, 1)
        for path, text in after.items():
            if _code_shape(text) != _code_shape(before[path].decode("utf-8")):
                raise EditFormatError(f"{path}: trim changes code, not only comments/docstrings")
    except (EditFormatError, SyntaxError, UnicodeDecodeError, ValueError, OSError) as exc:
        return False, str(exc)
    written: list[str] = []
    try:
        for path, text in after.items():
            written.append(path)
            (root / path).write_bytes(text.encode("utf-8"))
    except Exception as exc:
        for path in written:
            try:
                (root / path).write_bytes(before[path])
                restored = (root / path).read_bytes() == before[path]
            except OSError:
                restored = False
            if not restored:
                raise TrimRestoreError(f"could not restore {path} after failed trim") from exc
        return False, f"write failed, original restored: {exc}"
    return True, f"applied {len(blocks)} block(s) to {len(after)} file(s)"
