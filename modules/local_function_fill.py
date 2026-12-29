"""Pure blanking and filling of one top-level function (#1341, part 1 of #1332).

Standard library only: no model call, no prompt, no file names."""

from __future__ import annotations

import ast
import re

FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


def _functions(tree: ast.Module, name: str | None = None) -> list:
    return [node for node in tree.body
            if isinstance(node, FUNCTION_NODES) and (name is None or node.name == name)]


def _line_starts(data: bytes) -> list[int]:
    """Byte offset of each line start; lines are \\n-separated like the tokenizer."""
    return [0] + [i + 1 for i, byte in enumerate(data) if byte == 0x0A]


def _docstring(node) -> ast.Expr | None:
    first = node.body[0]
    if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)):
        return first
    return None


def blank_function(source: str, name: str) -> str:
    """Replace the body of the one top-level *name* function with `raise NotImplementedError`.

    Signature, decorators, docstring and every byte outside the replaced statements
    are kept. Raises ValueError if *name* is missing or defined more than once."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"source does not parse: {exc}") from exc
    matches = _functions(tree, name)
    if len(matches) != 1:
        raise ValueError(f"expected one top-level function {name!r}, found {len(matches)}")
    node = matches[0]
    data = source.encode("utf-8")
    starts = _line_starts(data)
    # AST col offsets are UTF-8 byte offsets, so the surgery runs on bytes.
    doc = _docstring(node)
    rest = node.body[1:] if doc else node.body
    if not rest:
        # Body is only a docstring: append the raise on a new line after it.
        start = starts[doc.end_lineno - 1] + doc.end_col_offset
        ending = b"\r\n" if b"\r\n" in data else b"\n"
        if doc.lineno > node.lineno:
            indent = data[starts[doc.lineno - 1]:starts[doc.lineno - 1] + doc.col_offset]
        else:
            indent = b" " * (node.col_offset + 4)
        replacement = ending + indent + b"raise NotImplementedError"
    else:
        first = rest[0]
        decorators = getattr(first, "decorator_list", None)
        if decorators and first.lineno > node.lineno:
            # Decorated def/class first: start at its decorator line (no orphan).
            start = starts[decorators[0].lineno - 1]
            replacement = data[start:start + first.col_offset] + b"raise NotImplementedError"
        else:
            # Anchor on the statement: indentation and prior bytes stay untouched.
            start = starts[first.lineno - 1] + first.col_offset
            replacement = b"raise NotImplementedError"
    end = starts[node.end_lineno - 1] + node.end_col_offset
    return (data[:start] + replacement + data[end:]).decode("utf-8")


def insert_function(source: str, name: str, answer: str) -> tuple[str | None, str]:
    """Splice the single top-level function in *answer* into *source* at *name*.

    *answer* is plain Python or one fenced block (surrounding text ignored); the
    function must match *name* and the source arguments. Original decorators are
    kept. Returns (new_source, "") or (None, fixed reason code)."""
    blocks = re.findall(r"```[^\n]*\n(.*?)```", answer, re.S)
    if len(blocks) > 1:
        return None, "several_blocks"
    code = blocks[0] if blocks else answer
    try:
        answer_tree = ast.parse(code)
    except SyntaxError:
        return None, "syntax_error"
    functions = _functions(answer_tree)
    if not functions:
        return None, "no_function"
    if len(functions) > 1:
        return None, "several_functions"
    new_fn = functions[0]
    if new_fn.name != name:
        return None, "wrong_name"
    try:
        source_tree = ast.parse(source)
    except SyntaxError:
        return None, "syntax_error"
    matches = _functions(source_tree, name)
    if not matches:
        return None, "no_function"
    if len(matches) > 1:
        return None, "several_functions"
    old_fn = matches[0]
    if ast.dump(old_fn.args) != ast.dump(new_fn.args):
        return None, "wrong_arguments"
    data = source.encode("utf-8")
    starts = _line_starts(data)
    region_end = starts[old_fn.end_lineno] if old_fn.end_lineno < len(starts) else len(data)
    newline = "\r\n" if "\r\n" in source else "\n"
    # Drop the \r of CRLF answer lines; they are rejoined with the source's newline.
    ans_lines = [line[:-1] if line.endswith("\r") else line for line in code.split("\n")]
    # Whole-line splice from the answer's def line: the answer's own decorators are
    # dropped, the source's decorators above old_fn.lineno are kept.
    replacement = (newline.join(ans_lines[new_fn.lineno - 1:new_fn.end_lineno])
                   + newline).encode("utf-8")
    new_source = (data[:starts[old_fn.lineno - 1]] + replacement
                  + data[region_end:]).decode("utf-8")
    try:
        ast.parse(new_source)
    except SyntaxError:
        return None, "syntax_error"
    return new_source, ""
