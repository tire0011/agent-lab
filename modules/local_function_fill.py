"""Pure blanking and filling of one top-level function (#1341); stdlib only."""

from __future__ import annotations

import ast
import io
import re
import tokenize


def _functions(tree: ast.Module, name: str | None = None) -> list:
    return [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and (name is None or n.name == name)]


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
    """Blank the one top-level *name* function to `raise NotImplementedError`, keeping every byte
    outside the body; ValueError if *name* is missing or duplicated."""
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
    """Splice the top-level function named *name* out of *answer* into *source*: plain Python or
    one fenced block, same arguments, original decorators and bytes past the last token (e.g. a
    trailing comment) kept; other functions in the answer are ignored (#1430). Returns
    (new_source, "") or (None, a fixed reason code)."""
    code, reason = _answer_code(answer)
    if code is None:
        return None, reason
    try:
        answer_tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None, "syntax_error"
    functions = _functions(answer_tree)
    named = [f for f in functions if f.name == name]
    if len(named) > 1:
        return None, "several_functions"
    if not named:
        return None, "no_function" if not functions else "wrong_name"
    new_fn = named[0]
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
    # Cut at the exact end offset: bytes past the last token (a trailing comment) are kept.
    end = starts[old_fn.end_lineno - 1] + old_fn.end_col_offset
    newline = next((e for e in (b"\r\n", b"\n", b"\r") if e in data), b"\n")
    ans_data = code.encode("utf-8")
    ans_starts = _line_starts(ans_data)
    piece = ans_data[ans_starts[new_fn.lineno - 1]:
                     ans_starts[new_fn.end_lineno - 1] + new_fn.end_col_offset]
    piece = piece.replace(b"\r\n", b"\n").replace(b"\r", b"\n").replace(b"\n", newline)
    new_source = (data[:starts[old_fn.lineno - 1]] + piece + data[end:]).decode("utf-8")
    try:
        ast.parse(new_source)
    except (SyntaxError, ValueError):
        return None, "syntax_error"
    return new_source, ""


_PATH_RE = re.compile(r"(?<![\w.)\]}])(?:[A-Za-z]:[/\\]|/)(?:[\w.@+-]+[/\\])*[\w.@+-]+"
                      r"|\b[\w.@+-]+(?:[/\\][\w.@+-]+)*\.py\b")
_MARKER_RE = re.compile(r"<{7,}(?:[ \t]*SEARCH)?|={7,}|>{7,}(?:[ \t]*REPLACE)?")


def _sanitize(text: str) -> str:
    """Drop file paths and SEARCH/REPLACE marker lines from prompt text."""
    return _PATH_RE.sub("", _MARKER_RE.sub("", text))


def _segment(data: bytes, starts: list[int], node: ast.AST) -> str:
    """Exact source text of *node*; AST column offsets are UTF-8 byte offsets."""
    return data[starts[node.lineno - 1] + node.col_offset:
                starts[node.end_lineno - 1] + node.end_col_offset].decode("utf-8")


def _header(data: bytes, starts: list[int], node: ast.AST) -> str:
    """The `def ...:` signature of *node*, ending at its closing colon."""
    text, depth = _segment(data, starts, node), 0
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type != tokenize.OP:
            continue
        depth += (tok.string in "([{") - (tok.string in ")]}")
        if tok.string == ":" and depth == 0:
            lines = text.splitlines(keepends=True)
            return text[:sum(map(len, lines[:tok.end[0] - 1])) + tok.end[1]].strip()
    raise ValueError("missing signature colon")


def _test_text(test_source: str) -> str:
    """The first top-level test function of *test_source*, or the whole text."""
    try:
        functions = _functions(ast.parse(test_source))
        node = next((f for f in functions if f.name.startswith("test")),
                    functions[0] if functions else None)
    except (SyntaxError, ValueError):
        return test_source
    if node is None:
        return test_source
    lines = test_source.splitlines(keepends=True)
    start = min([node.lineno, *[d.lineno for d in node.decorator_list]]) - 1
    return "".join(lines[start:node.end_lineno]).strip("\n")


def fill_prompt(source: str, name: str, test_source: str, max_chars: int = 3000) -> str:
    """Prompt for writing one top-level function, never containing its body; over
    *max_chars* helpers drop first."""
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
    called = {n.func.id for n in ast.walk(node)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    target = _header(data, starts, node)
    if _sanitize(target) != target:
        raise ValueError("signature contains a path or marker")
    if ast.get_docstring(node) is not None:
        target += "\n    " + _sanitize(_segment(data, starts, node.body[0]))
    instruction = "Answer with this one complete function and nothing else."
    room = max_chars - len(instruction) - len(target) - 2
    if room < 0:
        raise ValueError("instruction, signature and docstring exceed limit")
    constants, helpers = [], []
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            stmt.names = [a for a in stmt.names if (a.asname or a.name.split(".")[0]) in used]
            if stmt.names:
                constants.append(ast.unparse(stmt))
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            if any(isinstance(t, ast.Name) and t.id in used for t in targets):
                constants.append(_sanitize(_segment(data, starts, stmt)))
        elif (isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
              and stmt is not node and stmt.name in called):
            doc = ast.get_docstring(stmt)
            helpers.append(_sanitize(_header(data, starts, stmt) +
                                     ('\n    """' + doc.splitlines()[0] + '"""' if doc else "")))
    context = ""
    for item in constants:
        if len(context) + len(item) + 2 <= room:
            context += item + "\n\n"
    test = _sanitize(_test_text(test_source))[:max(0, room - len(context) - 2)]
    for helper in helpers:
        if len(context) + len(helper) + len(test) + (4 if test else 2) > room:
            break
        context += helper + "\n\n"
    return instruction + "\n\n" + context + (test + "\n\n" if test else "") + target


def _first_failure(failure: str) -> str:
    lines = [line.strip() for line in failure.splitlines() if line.strip()]
    assertions = [line for line in lines if re.search(r"\bassert\b", line)]
    marked = [line for line in assertions if line.startswith((">", "E "))]
    return (marked or assertions or lines or [""])[0]


def _first_body_indent(suffix: str) -> str:
    """Indentation of the first body statement of the function heading *suffix*.

    The `pass` _is_target appends must copy the body's own indentation: a hardcoded four
    spaces raises IndentationError/TabError for a docstring statement indented with tabs or
    two spaces (#1376). Four spaces are kept when no indented body line follows the header
    (a lone header) or the suffix stops tokenizing first, where any indent parses or none does.
    """
    try:
        depth, header = 0, False
        for tok in tokenize.generate_tokens(io.StringIO(suffix).readline):
            if header and tok.type == tokenize.INDENT:
                return tok.string
            if tok.type != tokenize.OP:
                continue
            depth += (tok.string in "([{") - (tok.string in ")]}")
            header = header or (tok.string == ":" and depth == 0)
    except (tokenize.TokenError, SyntaxError):
        pass
    return "    "


def _is_target(suffix: str) -> bool:
    """True when *suffix* is one whole target: a lone header, optionally with its docstring.

    A column-0 `def` line inside the target docstring strands the string's closing quotes in
    its own suffix, so it never parses as a single function; any earlier context definition
    has the target after it, so its suffix holds several top-level functions. The appended
    `pass` copies the suffix's own body indentation, so tab- or two-space-indented targets
    parse too (#1376)."""
    try:
        tree = ast.parse(suffix + "\n" + _first_body_indent(suffix) + "pass\n")
    except (SyntaxError, ValueError):
        return False
    return (len(tree.body) == 1
            and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)))


def _target_cut(rest: str) -> int:
    """Index of the "\\n\\n" before the target header, or -1 when *rest* starts with it.

    Each column-0 `def`/`async def` candidate is judged by parsing its own suffix to the end
    of the prompt, so a truncated optional test earlier in the prompt cannot hide the real
    header. When no candidate checks out, nothing is trimmable rather than a textual guess.
    """
    cuts = [m.start() for m in re.finditer(r"\n\n(?=(?:async[ \t]+)?def[ \t])", rest)]
    if re.match(r"(?:async[ \t]+)?def[ \t]", rest):
        cuts.append(-1)
    for cut in sorted(cuts, reverse=True):
        if _is_target(rest[cut + 2:] if cut >= 0 else rest):
            return cut
    return -1


def repair_prompt(prompt: str, answer: str, failure: str, max_chars: int = 3000) -> str:
    """Reserve space for feedback before retaining optional context."""
    head, sep, rest = _sanitize(prompt).partition("\n\n")
    cut = _target_cut(rest)
    middle, target = (rest[:cut + 2], rest[cut + 2:]) if cut >= 0 else ("", rest)
    prefix = "\n\nPrevious answer:\n"
    label = "\n\nFirst failing assertion:\n"
    room = max_chars - len(head + sep + target + prefix + label)
    if room < 0:
        raise ValueError("repair prompt exceeds limit")
    answer = _sanitize(answer)
    line = _sanitize(_first_failure(failure))[:room - min(len(answer), room // 2)]
    answer = answer[:room - len(line)]
    available = room - len(answer) - len(line)
    if len(middle) > available:
        middle = middle[:available - 2] + "\n\n" if available > 2 else ""
    return head + sep + middle + target + prefix + answer + label + line
