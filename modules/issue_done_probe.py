"""Conservative, local evidence for issue completion. Never import issue code."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class DoneProbe:
    found: list[str]
    missing: list[str]
    ratio: float
    verdict: Literal["likely_done", "partial", "not_done"]


_PATH = re.compile(r"(?:[\w-]+/)*[\w-]+\.(?:py|js|ts|sql|md|html|css|toml|yaml|yml|json|sh|txt)")
_SYMBOL = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")


def _anchors(body: str) -> dict[str, str]:
    anchors = {}
    for token in re.findall(r"`([^`\n]+)`", body):
        name = token.strip().removesuffix("()")
        if _PATH.fullmatch(name):
            anchors[name] = "path"
        elif _SYMBOL.fullmatch(name):
            anchors[name] = "symbol"
    for symbol in re.findall(r"\b(?:modules|scripts)(?:\.[A-Za-z_]\w*){2,}\b", body):
        anchors.setdefault(symbol, "symbol")
    for flag in re.findall(r"(?<![\w-])--[A-Za-z][\w-]*", body):
        anchors[flag] = "flag"
    for _, value in re.findall(r"""(?<!\w)(['"])([\w][\w .:/-]{0,119})\1(?!\w)""", body):
        anchors.setdefault(value, "literal")
    return anchors


def _definitions(source: str) -> tuple[set[str], set[str]]:
    symbols, flags = set(), set()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return symbols, flags
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Assign):
            symbols.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols.add(node.target.id)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "add_argument"):
            flags.update(a.value for a in node.args if isinstance(a, ast.Constant)
                         and isinstance(a.value, str))
    return symbols, flags


def probe(issue_body: str, repo_root: str) -> DoneProbe:
    anchors = _anchors(issue_body)
    root = Path(repo_root).resolve()
    files = {a for a, kind in anchors.items() if kind == "path"}
    qualified = {
        a: a.rsplit(".", 1)[0].replace(".", "/") + ".py"
        for a, kind in anchors.items() if kind == "symbol" and "." in a
    }
    sources, definitions, flags = {}, {}, set()
    for name in files.union(qualified.values()):
        try:
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                continue
            sources[name] = ""
            if path.stat().st_size > 2_000_000:
                continue
            sources[name] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError, RuntimeError):
            continue
        if name.endswith(".py"):
            definitions[name], options = _definitions(sources[name])
            flags.update(options)

    found, missing = [], []
    for anchor, kind in anchors.items():
        if kind == "path":
            present = anchor in sources
        elif kind == "flag":
            present = anchor in flags
        elif kind == "literal":
            present = any(re.search(rf"(?<!\w){re.escape(anchor)}(?!\w)", s) for s in sources.values())
        elif anchor in qualified:
            present = anchor.rsplit(".", 1)[1] in definitions.get(qualified[anchor], ())
        else:
            present = any(anchor in names for names in definitions.values())
        (found if present else missing).append(anchor)
    ratio = len(found) / len(anchors) if anchors else 0.0
    verdict = "likely_done" if ratio >= 0.8 and len(anchors) >= 3 else (
        "not_done" if ratio < 0.4 else "partial"
    )
    return DoneProbe(found, missing, ratio, verdict)
