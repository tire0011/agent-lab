"""Measurement records may only cite code that exists on the branch (#1066).

A ``docs/measurements/*.md`` record that cites a module, script or flag which
is not on the branch it lands on cannot be reproduced from that branch: the
#1019 probe record reported a verdict from ``modules.sr_grammar_probe.compare``
and ran ``scripts/hunk_replay.py --resume --seed`` - all of it from the
unmerged #1017 branch (PR #1020, blocked in review). This module extracts such
references from Markdown and checks them against a worktree, so the
verification gate can fail an experiment whose measurement record cites code
that is not on its branch.

Only backticked spans are scanned: dotted module refs (``modules.x.y[.func]``),
repo paths (``modules/…py``, ``scripts/…py``, ``tests/…py``) and
``scripts/<name>.py --flag`` invocations, where the flags count when they sit
in the same backticked span as the script. Refs inside a fenced block marked
``proposed`` and refs on lines that start with ``Planned:`` are skipped.
"""

from __future__ import annotations

import ast
import os
import re
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

#: Kill switch for the verification-gate wiring: ``NEXUS_MEASUREMENT_REF_CHECK=0``.
MEASUREMENT_REF_CHECK_ENV_VAR = "NEXUS_MEASUREMENT_REF_CHECK"

MEASUREMENT_DOC_PREFIX = "docs/measurements/"

#: Failure message of the verification gate, followed by the missing refs.
FAILURE_PREFIX = "measurement record cites code not on this branch: "

# Backticked dotted module refs: `modules.x.y` or `modules.x.y.func`.
_DOTTED_MODULE_RE = re.compile(r"\bmodules(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
# Repo paths: modules/…py, scripts/…py, tests/…py.
_PATH_RE = re.compile(r"\b(?:modules|scripts|tests)/[A-Za-z0-9_./-]+\.py\b")
# A scripts/…py path; flags in the same backticked span belong to it.
_SCRIPT_PATH_RE = re.compile(r"\bscripts/[A-Za-z0-9_./-]+\.py\b")
# Long options inside a backticked script invocation.
_FLAG_RE = re.compile(r"--[A-Za-z][A-Za-z0-9-]*")
# Inline code span; DOTALL so an invocation wrapped over lines still is one span.
_SPAN_RE = re.compile(r"`([^`]*)`", re.DOTALL)
# Fenced code block delimiter (``` or ~~~) with its info string.
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*(\S*)")
_PLANNED_PREFIX = "Planned:"


@dataclass(frozen=True, slots=True)
class Ref:
    """One code reference found in a measurement record."""

    kind: str  # "module" | "path" | "flag"
    text: str  # as written in the document
    script: str | None = None  # kind == "flag": the scripts/…py of the same span
    name: str | None = None  # kind == "module": trailing attribute, when given


def measurement_ref_check_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Whether the gate check is on; ``NEXUS_MEASUREMENT_REF_CHECK=0`` disables it."""
    source: Mapping[str, str] = os.environ if env is None else env
    return source.get(MEASUREMENT_REF_CHECK_ENV_VAR, "1").strip() != "0"


def _mask_fences(md_text: str) -> tuple[str, set[int]]:
    """Blank out fence delimiters and ``proposed`` fenced blocks, keeping offsets.

    Returns the masked text (same length, so offsets still map to lines) and
    the indices of all lines inside a fenced block marked ``proposed``. Fence
    delimiters must be masked: their backticks would otherwise pair into a fake
    span swallowing the whole fenced command block.
    """
    lines = md_text.splitlines(keepends=True)
    masked: list[str] = []
    proposed: set[int] = set()
    in_fence = False
    fence_is_proposed = False
    for index, line in enumerate(lines):
        match = _FENCE_RE.match(line.rstrip("\r\n"))
        if match is not None:
            if not in_fence:
                in_fence = True
                fence_is_proposed = match.group(2).lower().startswith("proposed")
            else:
                in_fence = False
            if fence_is_proposed:
                proposed.add(index)
            if not in_fence:
                fence_is_proposed = False
            masked.append(" " * len(line))
            continue
        if in_fence and fence_is_proposed:
            proposed.add(index)
            masked.append(" " * len(line))
        else:
            masked.append(line)
    return "".join(masked), proposed


def extract_refs(md_text: str) -> list[Ref]:
    """All code references in *md_text*, in order of appearance, deduplicated.

    Only backticked spans are scanned. A ref is skipped when it sits inside a
    fenced block marked ``proposed`` or on a line that starts with ``Planned:``.
    """
    lines = md_text.splitlines()
    line_starts = [0]
    offset = 0
    for line in lines:
        offset += len(line) + 1
        line_starts.append(offset)

    def line_index(position: int) -> int:
        return bisect_right(line_starts, position) - 1

    masked, proposed = _mask_fences(md_text)
    refs: list[Ref] = []
    seen: set[tuple[str, str, str]] = set()

    def add(kind: str, text: str, position: int, script: str | None = None, name: str | None = None) -> None:
        line = line_index(position)
        if line in proposed or lines[line].lstrip().startswith(_PLANNED_PREFIX):
            return
        key = (kind, text, script or "")
        if key in seen:
            return
        seen.add(key)
        refs.append(Ref(kind, text, script=script, name=name))

    for span in _SPAN_RE.finditer(masked):
        body = span.group(1)
        base = span.start(1)
        for match in _DOTTED_MODULE_RE.finditer(body):
            text = match.group(0)
            if text.endswith(".py"):
                continue
            parts = text.split(".")
            add(
                "module", text, base + match.start(),
                name=parts[-1] if len(parts) > 2 else None,
            )
        script: str | None = None
        for match in _PATH_RE.finditer(body):
            add("path", match.group(0), base + match.start())
            if script is None and match.group(0).startswith("scripts/"):
                script = match.group(0)
        if script is not None:
            for match in _FLAG_RE.finditer(body):
                add("flag", match.group(0), base + match.start(), script=script)
    return refs


def _target_defines(target: ast.expr, name: str) -> bool:
    if isinstance(target, ast.Name):
        return target.id == name
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(_target_defines(element, name) for element in target.elts)
    if isinstance(target, ast.Starred):
        return _target_defines(target.value, name)
    return False


def _name_defined(path: Path, name: str) -> bool:
    """Whether *path* defines *name* by def/class/assignment (AST, no import)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                return True
        if isinstance(node, ast.Assign) and any(_target_defines(t, name) for t in node.targets):
            return True
        if isinstance(node, ast.AnnAssign) and _target_defines(node.target, name):
            return True
    return False


def _module_ref_exists(text: str, root: Path) -> bool:
    """A dotted ref exists when its module file exists and, when a name is
    given, that name is defined in it."""
    rest = text.split(".")[1:]
    if not rest:
        return False
    full_rel = "modules/" + "/".join(rest) + ".py"
    if (root / full_rel).is_file():
        return True
    if len(rest) >= 2:
        module_rel = "modules/" + "/".join(rest[:-1]) + ".py"
        module_file = root / module_rel
        if module_file.is_file():
            return _name_defined(module_file, rest[-1])
    return False


def _ref_exists(ref: Ref, root: Path) -> bool:
    if ref.kind == "path":
        return (root / ref.text).is_file()
    if ref.kind == "module":
        return _module_ref_exists(ref.text, root)
    if ref.kind == "flag":
        if not ref.script:
            return False
        try:
            source = (root / ref.script).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        return f'add_argument("{ref.text}"' in source
    return False


def missing_refs(md_text: str, repo_root: str | Path) -> list[str]:
    """The refs in *md_text* that do not exist in the *repo_root* worktree.

    A path must exist as a file; a dotted ref needs its module file (and the
    named def/class/assignment, when given); a flag needs
    ``add_argument("--flag")`` in its script's source.
    """
    root = Path(repo_root)
    missing: list[str] = []
    seen: set[str] = set()
    for ref in extract_refs(md_text):
        if ref.text in seen:
            continue
        seen.add(ref.text)
        if not _ref_exists(ref, root):
            missing.append(ref.text)
    return missing


def changed_measurement_docs(changed_paths: Iterable[str]) -> list[str]:
    """The ``docs/measurements/*.md`` paths among *changed_paths*, sorted."""
    return sorted(
        path for path in changed_paths
        if path.startswith(MEASUREMENT_DOC_PREFIX) and path.endswith(".md")
    )


def check_changed_measurement_docs(
    changed_paths: Iterable[str],
    repo_root: str | Path,
    *,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Missing refs across every added/changed measurement doc; ``[]`` when off.

    This is the gate logic: the kill switch ``NEXUS_MEASUREMENT_REF_CHECK=0``
    disables it, and docs that no longer exist (deleted in the diff) are skipped.
    """
    if not measurement_ref_check_enabled(env):
        return []
    root = Path(repo_root)
    missing: list[str] = []
    seen: set[str] = set()
    for doc in changed_measurement_docs(changed_paths):
        try:
            text = (root / doc).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for ref in missing_refs(text, root):
            if ref not in seen:
                seen.add(ref)
                missing.append(ref)
    return missing


def measurement_ref_failure(
    changed_paths: Iterable[str],
    repo_root: str | Path,
    *,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """The gate's failure message when any changed measurement doc cites
    missing code, else ``None``."""
    hits = check_changed_measurement_docs(changed_paths, repo_root, env=env)
    if not hits:
        return None
    return FAILURE_PREFIX + ", ".join(hits)
