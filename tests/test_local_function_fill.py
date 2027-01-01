"""Tests for modules/local_function_fill.py (#1341): pure, no network, no model."""

import ast
import io
import tokenize

import pytest

from modules.local_function_fill import (blank_function, fill_prompt, insert_function,
                                         repair_prompt)

SOURCE = ('# café — non-ASCII text before the function\n@cache\n@log(level=2)\n'
          'def target(alpha: int,\n'
          '           beta: str = "x") -> str:\n    """Docstring with ünicode text."""\n'
          '    value = alpha + len(beta)\n    return str(value)\nRESULT = target(1)\n')
BODY = "    value = alpha + len(beta)\n    return str(value)\n"
BLANKED = SOURCE.replace(BODY, "    raise NotImplementedError\n")

SIMPLE = "def target(a, b):\n    return a + b\n"
SIMPLE_BLANKED = "def target(a, b):\n    raise NotImplementedError\n"


def test_blank_keeps_every_byte_outside_the_body():
    # Decorators, multi-line signature, docstring, non-ASCII text before.
    assert blank_function(SOURCE, "target") == BLANKED
    assert blank_function(SIMPLE, "target") == SIMPLE_BLANKED
    body = ast.parse(BLANKED).body[0].body
    assert [type(stmt) for stmt in body] == [ast.Expr, ast.Raise]


def test_blank_docstring_only_body():
    source = 'def target(a):\n    """Only a docstring."""\n'
    assert blank_function(source, "target") == source + "    raise NotImplementedError\n"


def test_blank_inline_suite_docstring():
    # Inline suites take "; raise" on the same logical line, not an indented line.
    assert blank_function('def f(): "doc"', "f") == 'def f(): "doc"; raise NotImplementedError'
    assert blank_function('def f(a,\n      b): "doc"\n', "f") == (
        'def f(a,\n      b): "doc"; raise NotImplementedError\n')
    assert blank_function('def f(): \\\n    "doc"\n', "f") == (
        'def f(): \\\n    "doc"; raise NotImplementedError\n')


def test_blank_decorator_introducer_line():
    # The decorator expression starts below its `@(` line: no orphan `@(` may remain.
    source = "def target():\n    @(\n    dec\n    )\n    def g(): pass\n"
    assert blank_function(source, "target") == "def target():\n    raise NotImplementedError\n"


@pytest.mark.parametrize("source, name", [
    (SOURCE, "missing"),
    (SOURCE + "\n\ndef target(alpha):\n    return alpha\n", "target"),
    ("def target(a, b)\n    pass\n", "target"),
    ("\x00", "target"),
])
def test_blank_raises_value_error(source, name):
    with pytest.raises(ValueError):
        blank_function(source, name)


def test_blank_then_insert_original_gives_same_ast():
    new_source, reason = insert_function(blank_function(SOURCE, "target"), "target", SOURCE)
    assert reason == "" and new_source is not None
    assert ast.dump(ast.parse(new_source)) == ast.dump(ast.parse(SOURCE))


def test_cr_and_crlf_sources():
    # Standalone CR and CRLF are line boundaries for the tokenizer too.
    assert blank_function("def f():\r    pass\r", "f") == (
        "def f():\r    raise NotImplementedError\r")
    assert blank_function("def f():\r\n    pass\r\n", "f") == (
        "def f():\r\n    raise NotImplementedError\r\n")
    assert blank_function('def f():\r    "doc"\r', "f") == (
        'def f():\r    "doc"\r    raise NotImplementedError\r')


@pytest.mark.parametrize("nl", ["\r", "\r\n"])
def test_insert_universal_newlines(nl):
    source = f"def target(a, b):{nl}    raise NotImplementedError{nl}"
    expected = f"def target(a, b):{nl}    return a + b{nl}"
    assert insert_function(source, "target", SIMPLE) == (expected, "")


@pytest.mark.parametrize("answer, reason", [
    ("def target(a, b)\n    pass\n", "syntax_error"),  # missing colon
    ("x = 1\n", "no_function"),
    ("def target(a, b):\n    return a\n\ndef target(a, b):\n    return b\n", "several_functions"),
    ("def other(a, b):\n    return a\n\ndef another():\n    pass\n", "wrong_name"),
    ("def other(a, b):\n    return a\n", "wrong_name"),
    ("def target(a):\n    return a\n", "wrong_arguments"),
    ("def target(a):\n    return a\n\ndef other():\n    pass\n", "wrong_arguments"),
    ("```python\ndef target(a, b):\n    return a\n```\ntext\n```\ndef other():\n    pass\n```\n",
     "several_blocks"),
])
def test_reason_codes(answer, reason):
    assert insert_function(SIMPLE_BLANKED, "target", answer) == (None, reason)


def test_insert_picks_only_the_target_out_of_several_functions():
    # A repeated test or an extra helper in the answer is ignored; nothing else is
    # added to the source, in either order (#1430).
    extras = ["def test_target():\n    assert target(1, 2) == 3\n",
              "def helper(x):\n    return x * 2\n"]
    for extra in extras:
        for answer in (SIMPLE + "\n" + extra, extra + "\n" + SIMPLE):
            assert insert_function(SIMPLE_BLANKED, "target", answer) == (SIMPLE, "")


def test_text_around_single_fenced_block_is_ignored():
    answer = "Here it is:\n```python\ndef target(a, b):\n    return a + b\n```\nThanks!\n"
    assert insert_function(SIMPLE_BLANKED, "target", answer) == (SIMPLE, "")


def test_insert_plain_answer_with_fenced_docstring():
    # Backticks inside a valid Python docstring are not Markdown fences.
    answer = ('def target(a, b):\n    """Example::\n\n        ```python\n        target(1, 2)\n'
              '        ```\n    """\n    return a + b\n')
    assert insert_function(SIMPLE_BLANKED, "target", answer) == (answer, "")


def test_insert_fenced_block_with_inner_backticks():
    # Indented ``` inside the block's docstring is content, not a closing fence.
    answer = '```python\ndef target(a, b):\n    """\n    ```\n    """\n    return a + b\n```\n'
    expected = 'def target(a, b):\n    """\n    ```\n    """\n    return a + b\n'
    assert insert_function(SIMPLE_BLANKED, "target", answer) == (expected, "")


def test_insert_keeps_original_decorators():
    source = "@cache\ndef target(a, b):\n    raise NotImplementedError\n"
    answer = "@other\ndef target(a, b):\n    return a + b\n"
    expected = "@cache\ndef target(a, b):\n    return a + b\n"
    assert insert_function(source, "target", answer) == (expected, "")


def test_insert_keeps_comment_trailing_the_last_line():
    # Bytes past the function's end offset survive a blank+insert round trip (#1348).
    source = "def target(a, b):\n    return a + b  # note\nRESULT = 1\n"
    blanked = blank_function(source, "target")
    assert blanked == "def target(a, b):\n    raise NotImplementedError  # note\nRESULT = 1\n"
    assert insert_function(blanked, "target", source) == (source, "")


def test_insert_retains_trailing_comment_with_a_longer_answer():
    blanked = "def target(a, b):\r\n    raise NotImplementedError  # note\r\n"
    answer = "def target(a, b):\n    total = a + b\n    return total\n"
    expected = "def target(a, b):\r\n    total = a + b\r\n    return total  # note\r\n"
    assert insert_function(blanked, "target", answer) == (expected, "")


def test_blank_and_insert_are_idempotent():
    # Re-running a step (retry after a crash or timeout) changes nothing.
    once = blank_function(SOURCE, "target")
    assert blank_function(once, "target") == once
    first, reason = insert_function(once, "target", SOURCE)
    assert reason == "" and insert_function(first, "target", SOURCE) == (first, "")
    assert insert_function(SIMPLE, "target", SIMPLE) == (SIMPLE, "")


@pytest.mark.parametrize("answer", ["", "def target(", "\x00\x01", "def target(a, b):\n\tpass\n"])
def test_insert_never_raises_on_garbage(answer):
    # A crashed or truncated model answer yields a reason code, never an exception.
    new_source, reason = insert_function(SIMPLE_BLANKED, "target", answer)
    if new_source is None:
        assert reason
    else:
        assert reason == ""
        ast.parse(new_source)


def test_interrupted_step_inputs_yield_reason_codes():
    # A step interrupted mid-write hands over text cut inside the function, not in a
    # leading comment: a fixed reason code or ValueError, never an exception or a
    # half-written splice.
    def_at = SOURCE.index("def target")
    for cut in (12, 33):  # inside the signature, then deeper inside the function
        for text in (SIMPLE[:cut], SOURCE[:def_at + cut]):
            with pytest.raises(ValueError):
                blank_function(text, "target")
            assert insert_function(text, "target", SIMPLE) == (None, "syntax_error")
            assert insert_function(SIMPLE_BLANKED, "target", text) == (None, "syntax_error")
    # A cut at a body statement boundary still parses: the blanking keeps exact bytes
    # and the argument mismatch with the other fixture reports its own reason code.
    text = SOURCE[:SOURCE.index("    return str(value)\n")]
    assert blank_function(text, "target") == text.replace(
        "    value = alpha + len(beta)\n", "    raise NotImplementedError\n")
    assert insert_function(text, "target", SIMPLE) == (None, "wrong_arguments")
    assert insert_function(SIMPLE_BLANKED, "target", text) == (None, "wrong_arguments")


def test_failed_insert_leaves_the_source_untouched_and_a_retry_recovers():
    # A step that fails halfway changes nothing; a retry with a full answer recovers.
    blanked = blank_function(SIMPLE, "target")
    assert insert_function(blanked, "target", "def target(a, b)\n") == (None, "syntax_error")
    assert insert_function(blanked, "target", SIMPLE) == (SIMPLE, "")


FILL_SOURCE = ('import os, sys\nLIMIT = 10\ndef helper(x: int) -> int:\n    """Double the input.\n'
               '    Hidden details."""\n    return x * 2\ndef unused(): pass\n'
               'def target(alpha: int) -> int:\n'
               '    """Compute the thing."""\n    marker = "BODY-MARKER"\n'
               '    return helper(alpha) + LIMIT + len(os.name) + len(marker), unused\n')
FILL_TEST = "def make(): return 1\ndef test_target(): assert target(make())"


def test_fill_prompt_selects_context_in_order():
    prompt = fill_prompt(FILL_SOURCE, "target", FILL_TEST)
    parts = ["nothing else", "import os", "LIMIT = 10", "def helper(x: int) -> int:",
             "Double the input.", "def test_target()", "def target(alpha: int) -> int:",
             "Compute the thing."]
    assert list(map(prompt.index, parts)) == sorted(map(prompt.index, parts))
    for hidden in ("sys", "def unused", "Hidden details", "return x", "BODY-MARKER",
                   "len(marker)", "def make"):
        assert hidden not in prompt


def test_fill_prompt_header_ends_at_the_signature_colon():
    source = ('def helper(a):\n    # HELPER-BODY-MARKER\n    return a\n'
              'def target(a):\n    # TARGET-BODY-MARKER\n    @wraps(helper)\n'
              '    def inner(): pass\n    return helper(a)\n')
    prompt = fill_prompt(source, "target", FILL_TEST)
    assert "def target(a):" in prompt and "def helper(a):" in prompt
    assert all(word not in prompt for word in ("MARKER", "wraps", "inner"))


def test_fill_prompt_rejects_unrepresentable_target():
    for default in ('"/tmp/x.py"', '"======="'):
        with pytest.raises(ValueError):
            fill_prompt(f'def target(p={default}): return p', "target", FILL_TEST)
    with pytest.raises(ValueError):
        fill_prompt('def target():\n    """' + "x" * 200 + '"""', "target", FILL_TEST, 150)


def test_prompts_contain_no_file_paths_or_search_replace_markers():
    source = ('import os\n\n\ndef target(a):\n    """Doc. See /home/agent/repo/x.py."""\n'
              '    return a + len(os.name)\n')
    test = ('def test_target():\n    """<<<<<<< SEARCH\n    =======\n    >>>>>>> REPLACE"""\n'
            '    assert target(1) == 1 + len(os.name)\n')
    prompt = fill_prompt(source, "target", test)
    answer = ('<<<<<<< SEARCH\nold\n=======\ndef target(a):\n    return a  # /tmp/out.py\n'
              '>>>>>>> REPLACE\n')
    repair = repair_prompt(prompt, answer, "tests/test_x.py:9: assert 1 == 2\n")
    for text in (prompt, repair):
        for bad in ("/home/agent", "/tmp/out.py", "tests/test_x.py", "x.py", "SEARCH",
                    "REPLACE", "<<<<<<<", "=======", ">>>>>>>"):
            assert bad not in text, bad
    assert "assert 1 == 2" in repair and "def target(a):" in repair


def test_fill_and_repair_prioritize_required_context():
    helpers = "".join(f"def h{i}(x): return x\n" for i in range(80))
    calls = " + ".join(f"h{i}(a)" for i in range(80))
    source = f'{helpers}def target(a):\n    """Doc."""\n    return {calls}'
    short = fill_prompt(source, "target", FILL_TEST, 500)
    assert len(short) <= 500 and "def h0" in short and "def h79" not in short
    prompt = fill_prompt(source, "target", FILL_TEST + "  # " + "x" * 4000)
    assert len(prompt) == 3000 and "def h0" not in prompt and "def test_target" in prompt
    failure = ("def test_assert_x():\n    assert target(1) == 1\n"
               "> assert target(2) == 4\nE assert 3 == 4")
    answer = "def target(a): return a * 2"
    repair = repair_prompt(prompt, answer, failure)
    assert len(repair) <= 3000 and answer in repair and 'def target(a):\n    """Doc."""' in repair
    assert repair.endswith("> assert target(2) == 4")
    repair = repair_prompt(prompt, answer, "E assert " + "x" * 4000, 500)
    assert len(repair) <= 500 and answer in repair and "E assert " in repair
    repair = repair_prompt(prompt, answer * 500, "E assert 1 == 2", 500)
    assert len(repair) <= 500 and answer in repair and "E assert 1 == 2" in repair


def test_prompts_are_pure_and_survive_crashed_steps():
    prompt = fill_prompt(FILL_SOURCE, "target", FILL_TEST)
    with pytest.raises(ValueError):
        repair_prompt(prompt, "answer", "failure", 40)
    assert fill_prompt(FILL_SOURCE, "target", FILL_TEST) == prompt
    for answer, failure in (("", ""), ("def target(", "\x00"),
                            (SIMPLE, "output\nassert False\nmore")):
        text = repair_prompt(prompt, answer, failure)
        assert text == repair_prompt(prompt, answer, failure)
        assert "def target(alpha: int) -> int:" in text and "nothing else" in text
        assert answer in text
    assert text.endswith("assert False")


def _docstring_def_source(keyword: str) -> str:
    # A column-0 `def` line inside the target docstring is string content, not a header.
    return (f'{keyword} target(a):\n    """Summary.\n\ndef fake(x):\n    garbage.\n    """\n'
            f'    return a\n')


def test_repair_prompt_splits_on_the_target_header_not_a_docstring_def_line():
    # The real signature must stay in the untrimmable target, not the trimmable middle.
    helpers = "".join(f"def h{i}(x):\n    return x\n" for i in range(80))
    calls = " + ".join(f"h{i}(a)" for i in range(80))
    for keyword in ("def", "async def"):
        source = helpers + _docstring_def_source(keyword).replace("return a", f"return {calls}")
        prompt = fill_prompt(source, "target", FILL_TEST)
        assert "\n\ndef fake(x):" in prompt
        repair = repair_prompt(prompt, "return a", "E assert 1 == 2", 500)
        assert len(repair) <= 500
        assert f'{keyword} target(a):\n    """Summary.' in repair
        assert repair.index(f"{keyword} target(a):") < repair.index("def fake(x):")


def test_repair_prompt_finds_target_when_test_context_is_truncated():
    # The optional test is cut inside an open parenthesis, so the prompt body no longer
    # tokenizes; the target must still be found from its own suffix, with no textual fallback.
    for keyword in ("def", "async def"):
        test = "def test_target():\n    assert target(" + "1, " * 300 + "1) == 2\n"
        prompt = fill_prompt(_docstring_def_source(keyword), "target", test, 600)
        rest = prompt.split("\n\n", 1)[1]
        with pytest.raises(tokenize.TokenError):
            list(tokenize.generate_tokens(io.StringIO(rest).readline))
        repair = repair_prompt(prompt, "return a", "E assert 1 == 2", 600)
        assert len(repair) <= 600
        assert f'{keyword} target(a):\n    """Summary.' in repair
        assert repair.index(f"{keyword} target(a):") < repair.index("def fake(x):")


@pytest.mark.parametrize("header, indent", [
    ("def target(a):", "\t"),
    ("def target(a):", "  "),
    ("def target(\n        a: int\n) -> int:", "\t"),
])
def test_repair_prompt_splits_a_target_whose_body_keeps_its_own_indent(header, indent):
    # fill_prompt writes the target docstring at four spaces; a prompt whose target body
    # statement keeps its own indentation is still well formed and must split the same way,
    # or no candidate validates and a tight budget raises ValueError (#1376).
    prompt = ("Answer with this one complete function and nothing else.\n\n"
              'def helper(x: int) -> int:\n    """Double the input."""\n\n'
              "def test_target():\n    assert target(1) == 2\n\n"
              f'{header}\n{indent}"""Compute the thing."""')
    answer = "def target(a):\n    return a\n"
    repair = repair_prompt(prompt, answer, "E assert 1 == 2", 230)
    assert len(repair) <= 230
    assert f'{header}\n{indent}"""Compute the thing."""' in repair
    assert answer in repair and repair.endswith("E assert 1 == 2")
    assert "Double the input" not in repair and "def test_target" not in repair


def test_repair_prompt_target_split_survives_crashes_and_repeated_runs():
    prompt = fill_prompt(_docstring_def_source("def"), "target", FILL_TEST)
    first = repair_prompt(prompt, "return a", "E assert 1 == 2")
    assert repair_prompt(prompt, "return a", "E assert 1 == 2") == first  # runs twice
    with pytest.raises(ValueError):  # crashes halfway: too small a budget
        repair_prompt(prompt, "return a", "E assert 1 == 2", 40)
    assert repair_prompt(prompt, "return a", "E assert 1 == 2") == first  # retry recovers
    assert "def target(a):" in first and first.index("def target(a):") < first.index("def fake(x):")
    # No identifiable target: nothing is trimmable, and no textual guess is made.
    repair = repair_prompt("Instruction line.\n\nprose without any definition", "answer", "failure")
    assert "prose without any definition" in repair
