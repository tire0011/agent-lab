"""Pure blanking and filling of one top-level function (#1341, #1342); stdlib only."""

from __future__ import annotations

import ast
import re


def _functions(tree: ast.Module, name: str | None = None) -> list:
    return [node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and (name is None or node.name == name)]


def _line_starts(data: bytes) -> list[int]:
    """Byte offset of each line start; boundaries are \\n, \\r and \\r\\n like the tokenizer."""
    starts, i = [0], 0
    while i < len(data):
        byte = data[i]
        if byte == 0x0D:
            i += data[i + 1:i + 2] == b"\n"
        if byte in (0x0D, 0x0A):
            starts.append(i + 1)
        i += 1
    return starts


def _at_line(data: bytes, starts: list[int], lineno: int) -> int:
    """Line of the `@` introducing the decorator whose expression starts at *lineno*."""
    for line in range(lineno, 0, -1):
        end = starts[line] if line < len(starts) else len(data)
        if data[starts[line - 1]:end].lstrip().startswith(b"@"):
            return line
    return lineno


def blank_function(source: str, name: str) -> str:
    """Replace the body of the one top-level *name* function with `raise NotImplementedError`.

    Everything outside the body is kept; ValueError if *name* is missing or duplicated."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"source does not parse: {exc}") from exc
    matches = _functions(tree, name)
    if len(matches) != 1:
        raise ValueError(f"expected one top-level function {name!r}, found {len(matches)}")
    node = matches[0]
    data = source.encode("utf-8")
    starts = _line_starts(data)
    # AST col offsets are UTF-8 byte offsets, so the surgery runs on bytes.
    first = node.body[0]
    doc = first if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)) else None
    rest = node.body[1:] if doc else node.body
    end = starts[node.end_lineno - 1] + node.end_col_offset
    if not rest:
        # Docstring-only body: try "; raise" (inline suite) and a new line, keep what parses.
        start = starts[doc.end_lineno - 1] + doc.end_col_offset
        before = data[starts[doc.lineno - 1]:starts[doc.lineno - 1] + doc.col_offset]
        ending = next((e for e in (b"\r\n", b"\n", b"\r") if data[start:].startswith(e)), b"\n")
        same, new = b"; raise NotImplementedError", ending + before + b"raise NotImplementedError"
        candidates = [same, new] if before.strip() else [new, same]
    else:
        first = rest[0]
        decorators = getattr(first, "decorator_list", None)
        if decorators:
            # Decorated def/class first: start at its `@` line (no orphan `@(`).
            start = starts[_at_line(data, starts, decorators[0].lineno) - 1]
            candidates = [data[start:start + first.col_offset] + b"raise NotImplementedError"]
        else:
            start = starts[first.lineno - 1] + first.col_offset
            candidates = [b"raise NotImplementedError"]
    for replacement in candidates:
        result = (data[:start] + replacement + data[end:]).decode("utf-8")
        try:
            ast.parse(result)
            return result
        except SyntaxError:
            continue
    raise ValueError(f"could not blank {name!r}")


def _answer_code(answer: str) -> tuple[str | None, str]:
    """The answer itself if it parses as Python, else its single fenced block."""
    try:
        ast.parse(answer)
        return answer, ""
    except (SyntaxError, ValueError):
        pass
    blocks, current, fence = [], None, None
    for line in answer.splitlines():
        stripped = line.lstrip()
        if not stripped.startswith("```"):
            if current is not None:
                current.append(line)
            continue
        ticks = len(stripped) - len(stripped.lstrip("`"))
        indent = len(line) - len(stripped)
        if current is None:
            current, fence = [], (indent, ticks)
        elif indent <= fence[0] + 3 and ticks >= fence[1] and not stripped[ticks:].strip():
            blocks.append("\n".join(current))
            current, fence = None, None
        else:
            current.append(line)
    if current is not None:
        blocks.append("\n".join(current))
    if len(blocks) > 1:
        return None, "several_blocks"
    return (blocks[0], "") if blocks else (None, "syntax_error")


def insert_function(source: str, name: str, answer: str) -> tuple[str | None, str]:
    """Splice the single top-level function in *answer* into *source* at *name*.

    Plain Python or one fenced block; same name and arguments; original decorators
    are kept. Returns (new_source, "") or (None, a fixed reason code)."""
    code, reason = _answer_code(answer)
    if code is None:
        return None, reason
    try:
        answer_tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None, "syntax_error"
    functions = _functions(answer_tree)
    if len(functions) != 1:
        return None, "no_function" if not functions else "several_functions"
    new_fn = functions[0]
    if new_fn.name != name:
        return None, "wrong_name"
    try:
        source_tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None, "syntax_error"
    matches = _functions(source_tree, name)
    if len(matches) != 1:
        return None, "no_function" if not matches else "several_functions"
    old_fn = matches[0]
    if ast.dump(old_fn.args) != ast.dump(new_fn.args):
        return None, "wrong_arguments"
    data = source.encode("utf-8")
    starts = _line_starts(data)
    region_end = starts[old_fn.end_lineno] if old_fn.end_lineno < len(starts) else len(data)
    newline = next((e for e in (b"\r\n", b"\n", b"\r") if e in data), b"\n")
    ans_data = code.encode("utf-8")
    ans_starts = _line_starts(ans_data)
    piece = ans_data[ans_starts[new_fn.lineno - 1]:
                     ans_starts[new_fn.end_lineno - 1] + new_fn.end_col_offset]
    piece = piece.replace(b"\r\n", b"\n").replace(b"\r", b"\n").replace(b"\n", newline)
    new_source = (data[:starts[old_fn.lineno - 1]] + piece + newline
                  + data[region_end:]).decode("utf-8")
    try:
        ast.parse(new_source)
    except (SyntaxError, ValueError):
        return None, "syntax_error"
    return new_source, ""


_PATH_RE = re.compile(r"(?<![\w.)\]}])(?:[A-Za-z]:[/\\]|/)(?:[\w.@+-]+[/\\])*[\w.@+-]+"
                      r"|\b[\w.@+-]+(?:[/\\][\w.@+-]+)+\.py\b")
_MARKER_RE = re.compile(r"(?m)^[^\n]*(?:<{7}|={7}|>{7})[^\n]*$")


def _sanitize(text: str) -> str:
    """Drop file paths and SEARCH/REPLACE marker lines from prompt text."""
    return _PATH_RE.sub("", _MARKER_RE.sub("", text))


def _segment(data: bytes, starts: list[int], node: ast.AST) -> str:
    """Exact source text of *node*; AST column offsets are UTF-8 byte offsets."""
    return data[starts[node.lineno - 1] + node.col_offset:
                starts[node.end_lineno - 1] + node.end_col_offset].decode("utf-8")


def _header(data: bytes, starts: list[int], node: ast.AST) -> str:
    """The `def ...` lines of *node*, without the body."""
    first = node.body[0]
    return data[starts[node.lineno - 1] + node.col_offset:
                starts[first.lineno - 1] + first.col_offset].decode("utf-8").strip()


def _bindings(stmt: ast.stmt) -> list[str]:
    """Names that a module-level import or assignment binds."""
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return [a.asname or a.name.split(".")[0] for a in stmt.names]
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        return [t.id for t in targets if isinstance(t, ast.Name)]
    return []


def _test_text(test_source: str) -> str:
    """The first top-level function of *test_source*, or the whole text."""
    try:
        node = _functions(ast.parse(test_source))[0]
    except (SyntaxError, ValueError, IndexError):
        return test_source
    lines = test_source.splitlines(keepends=True)
    start = min([node.lineno, *[d.lineno for d in node.decorator_list]]) - 1
    return "".join(lines[start:node.end_lineno]).strip("\n")


def fill_prompt(source: str, name: str, test_source: str, max_chars: int = 3000) -> str:
    """Prompt for writing one top-level function, never containing its body.

    Over *max_chars* helpers are dropped first, then the test is shortened
    from its end; ValueError if the core alone exceeds *max_chars*."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"source does not parse: {exc}") from exc
    matches = _functions(tree, name)
    if len(matches) != 1:
        raise ValueError(f"expected one top-level function {name!r}, found {len(matches)}")
    node = matches[0]
    data = source.encode("utf-8")
    starts = _line_starts(data)
    used = {n.id for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    target = _header(data, starts, node)
    first = node.body[0]
    if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)):
        target += "\n    " + _segment(data, starts, first)
    instruction = (f"Write the function {name}. "
                   "Answer with this one complete function and nothing else.")
    if len(instruction) + 2 + len(target) > max_chars:
        raise ValueError(f"instruction, signature and docstring exceed {max_chars} chars")
    constants, helpers = [], []
    for stmt in tree.body:
        if stmt is node:
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name in used:
                doc = ast.get_docstring(stmt)
                helpers.append(_header(data, starts, stmt)
                               + ('\n    """' + doc.splitlines()[0] + '"""' if doc else ""))
        elif any(b in used for b in _bindings(stmt)):
            constants.append(_segment(data, starts, stmt))
    test = _test_text(test_source)

    def render() -> str:
        parts = [instruction, *constants, *helpers, test, target]
        return "\n\n".join(p for p in parts if p)

    while True:
        prompt = render()
        if len(prompt) <= max_chars:
            return _sanitize(prompt)
        if helpers:
            helpers.pop()
        elif test:
            head = "\n\n".join([instruction, *constants])
            test = test[:max(0, max_chars - len(head) - len(target) - 4)]
        elif constants:
            constants.pop()


def _first_failure(failure: str) -> str:
    """The first failing assertion line of *failure* (pytest output or text)."""
    lines = [line.strip() for line in failure.splitlines() if line.strip()]
    return next((line for line in lines if "assert" in line), lines[0] if lines else "")


def repair_prompt(prompt: str, answer: str, failure: str, max_chars: int = 3000) -> str:
    """One repair round: *prompt* plus the last answer and first failure.

    Over *max_chars* the answer is shortened first, then the failure line,
    then the prompt's middle."""
    line = _first_failure(failure)
    closing = "Answer with the corrected complete function and nothing else."

    def render(a: str, f: str, p: str) -> str:
        parts = [p, f"Previous answer:\n{a}" if a else "",
                 f"First failing assertion:\n{f}" if f else "", closing]
        return "\n\n".join(x for x in parts if x)

    while True:
        text = render(answer, line, prompt)
        if len(text) <= max_chars:
            return _sanitize(text)
        if answer:
            fixed = render("", line, prompt)
            answer = answer[:max(0, max_chars - len(fixed) - len("Previous answer:\n") - 2)]
        elif line:
            fixed = render("", "", prompt)
            line = line[:max(0, max_chars - len(fixed) - len("First failing assertion:\n") - 2)]
        else:
            nl = prompt.find("\n")
            cuts = [m.start() for m in re.finditer(r"\n\n(?:async )?def ", prompt)]
            middle = prompt[nl + 1:cuts[-1]] if nl >= 0 and cuts else ""
            overflow = len(text) - max_chars
            if len(middle) <= overflow:
                raise ValueError(f"repair prompt exceeds {max_chars} chars")
            prompt = prompt[:nl + 1] + middle[:len(middle) - overflow] + prompt[cuts[-1]:]
