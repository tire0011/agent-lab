"""Tests for modules/local_function_fill.py (#1341): pure, no network, no model."""

import ast

import pytest

from modules.local_function_fill import (blank_function, fill_prompt, insert_function,
                                         repair_prompt)

SOURCE = '''# café — non-ASCII text before the function
@cache
@log(level=2)
def target(alpha: int,
           beta: str = "x") -> str:
    """Docstring with ünicode text."""
    value = alpha + len(beta)
    return str(value)
RESULT = target(1)
'''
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
    assert blank_function('def f(a,\n      b): "doc"\n', "f") == \
        'def f(a,\n      b): "doc"; raise NotImplementedError\n'
    assert blank_function('def f(): \\\n    "doc"\n', "f") == \
        'def f(): \\\n    "doc"; raise NotImplementedError\n'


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
    assert blank_function("def f():\r    pass\r", "f") == "def f():\r    raise NotImplementedError\r"
    assert blank_function("def f():\r\n    pass\r\n", "f") == \
        "def f():\r\n    raise NotImplementedError\r\n"
    assert blank_function('def f():\r    "doc"\r', "f") == \
        'def f():\r    "doc"\r    raise NotImplementedError\r'


@pytest.mark.parametrize("nl", ["\r", "\r\n"])
def test_insert_universal_newlines(nl):
    source = f"def target(a, b):{nl}    raise NotImplementedError{nl}"
    expected = f"def target(a, b):{nl}    return a + b{nl}"
    assert insert_function(source, "target", SIMPLE) == (expected, "")


@pytest.mark.parametrize("answer, reason", [
    ("def target(a, b)\n    pass\n", "syntax_error"),  # missing colon
    ("x = 1\n", "no_function"),
    ("def target(a, b):\n    return a\n\ndef other():\n    pass\n", "several_functions"),
    ("def other(a, b):\n    return a\n", "wrong_name"),
    ("def target(a):\n    return a\n", "wrong_arguments"),
    ("```python\ndef target(a, b):\n    return a\n```\ntext\n```\ndef other():\n    pass\n```\n",
     "several_blocks"),
])
def test_reason_codes(answer, reason):
    assert insert_function(SIMPLE_BLANKED, "target", answer) == (None, reason)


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


def test_blank_and_insert_are_idempotent():
    # Re-running a step (retry after a crash or timeout) changes nothing.
    once = blank_function(SOURCE, "target")
    assert blank_function(once, "target") == once
    first, reason = insert_function(once, "target", SOURCE)
    assert reason == "" and insert_function(first, "target", SOURCE) == (first, "")


@pytest.mark.parametrize("answer", ["", "def target(", "\x00\x01",
                                   "def target(a, b):\n\tpass\n"])
def test_insert_never_raises_on_garbage(answer):
    # A crashed or truncated model answer yields a reason code, never an exception.
    new_source, reason = insert_function(SIMPLE_BLANKED, "target", answer)
    if new_source is None:
        assert reason
    else:
        assert reason == ""
        ast.parse(new_source)


FILL_SOURCE = '''import os
import sys
LIMIT = 10

def helper(x: int) -> int:
    """Double the input."""
    return x * 2

def target(alpha: int) -> int:
    """Compute the thing."""
    marker = "BODY-MARKER-zqx"
    return helper(alpha) + LIMIT + len(os.name) + len(marker)
'''

FILL_TEST = '''def test_target():
    assert target(2) == 4 + LIMIT + len(os.name)
'''


def test_fill_prompt_shows_used_names_but_never_the_body():
    prompt = fill_prompt(FILL_SOURCE, "target", FILL_TEST)
    assert "BODY-MARKER-zqx" not in prompt and "len(marker)" not in prompt
    assert "import os" in prompt and "import sys" not in prompt and "LIMIT = 10" in prompt
    assert "def helper(x: int) -> int:" in prompt and "Double the input." in prompt
    assert "return x * 2" not in prompt
    assert "def target(alpha: int) -> int:" in prompt and "Compute the thing." in prompt
    assert "def test_target():" in prompt and "nothing else" in prompt


def test_fill_prompt_limit_holds_for_many_helpers_and_a_long_test():
    helpers = "\n\n".join(f'def h{i}(x):\n    """Help {i}."""\n    return x + {i}'
                          for i in range(40))
    calls = " + ".join(f"h{i}(a)" for i in range(40))
    source = f'{helpers}\n\n\ndef target(a):\n    """Doc."""\n    return {calls}\n'
    test = "def test_target():\n" + "".join(f"    assert target({i}) == {i}\n" for i in range(400))
    prompt = fill_prompt(source, "target", test, max_chars=1200)
    assert len(prompt) <= 1200 and "def target(a):" in prompt and "Doc." in prompt
    prompt = fill_prompt(FILL_SOURCE, "target", test, max_chars=800)
    assert len(prompt) <= 800 and "def test_target():" in prompt and "nothing else" in prompt


def test_fill_prompt_value_error_when_core_alone_is_too_long():
    with pytest.raises(ValueError):
        fill_prompt(FILL_SOURCE, "target", FILL_TEST, max_chars=50)
    source = 'def target(a):\n    """' + "x" * 200 + '"""\n    return a\n'
    with pytest.raises(ValueError):
        fill_prompt(source, "target", FILL_TEST, max_chars=150)
    # insert_function compares argument defaults, so a signature that
    # sanitizing would alter is refused instead of shown changed.
    for default in ('"/tmp/x.py"', '"======="'):
        with pytest.raises(ValueError):
            fill_prompt(f'def target(p={default}):\n    return p\n', "target", FILL_TEST)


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


def test_repair_prompt_adds_answer_and_failure_within_the_limit():
    prompt = fill_prompt(FILL_SOURCE, "target", FILL_TEST)
    answer = "def target(alpha: int) -> int:\n    return " + "1 + " * 500 + "1\n"
    repair = repair_prompt(prompt, answer, "E       assert 1 == 2\n", max_chars=1500)
    assert len(repair) <= 1500 and "assert 1 == 2" in repair
    assert "Previous answer:" in repair and "First failing assertion:" in repair
    assert "def target(alpha: int) -> int:" in repair and "nothing else" in repair


def test_fill_prompt_header_ends_at_the_signature_colon():
    # Comments and decorated nested defs before the first statement are body
    # text; neither they nor a helper's may leak into the prompt.
    source = ('def helper(a):\n    # HELPER-BODY-MARKER\n    return a\n\n\n'
              'def target(a):\n    # TARGET-BODY-MARKER\n    @wraps(helper)\n'
              '    def inner():\n        pass\n    return helper(a)\n')
    prompt = fill_prompt(source, "target", FILL_TEST)
    assert "def target(a):" in prompt and "def helper(a):" in prompt
    for leaked in ("TARGET-BODY-MARKER", "HELPER-BODY-MARKER", "wraps", "inner"):
        assert leaked not in prompt


def test_fill_prompt_shows_the_test_function_not_a_leading_helper():
    test_source = ('def make_thing():\n    return 1\n\n\n'
                   'def test_target():\n    assert target(make_thing()) == 1\n')
    prompt = fill_prompt(FILL_SOURCE, "target", test_source)
    assert "def test_target():" in prompt and "def make_thing" not in prompt


def test_repair_prompt_reports_the_marked_failing_assertion():
    # A passing assertion and a test name containing "assert" come first in
    # pytest output; the marked failing line must be reported instead.
    failure = ('def test_assert_x():\n    assert target(1) == 1\n'
               '>       assert target(2) == 4\nE       assert 3 == 4\n')
    prompt = fill_prompt(FILL_SOURCE, "target", FILL_TEST)
    repair = repair_prompt(prompt, "def target(alpha: int) -> int:\n    return 0\n", failure)
    shown = repair.split("First failing assertion:\n")[1].splitlines()[0]
    assert shown.endswith("assert target(2) == 4") and "test_assert_x" not in shown
    plain = repair_prompt(prompt, "answer", "output\nassert 1 == 2\ntrailing")
    assert "First failing assertion:\nassert 1 == 2" in plain


def test_repair_prompt_keeps_answer_and_failure_when_the_prompt_is_full():
    # The prompt nearly fills the limit (its long test was shortened); the
    # repair round must still show the answer and the failing assertion.
    test = "def test_target():\n" + "".join(f"    assert target({i}) == {i}\n"
                                            for i in range(400))
    prompt = fill_prompt(FILL_SOURCE, "target", test, max_chars=1200)
    answer = "def target(alpha: int) -> int:\n    return " + "1 + " * 100 + "1\n"
    repair = repair_prompt(prompt, answer, "E       assert 1 == 2\n", max_chars=1200)
    assert len(repair) <= 1200
    assert "Previous answer:\ndef target(alpha" in repair
    assert "First failing assertion:\nE       assert 1 == 2" in repair
    assert "def target(alpha: int) -> int:" in repair and "nothing else" in repair


def test_prompts_are_pure_and_survive_crashed_steps():
    # Retries recompute the same prompt; empty or garbage steps still yield one.
    prompt = fill_prompt(FILL_SOURCE, "target", FILL_TEST)
    answer = "def target(alpha: int) -> int:\n    return 1\n"
    assert fill_prompt(FILL_SOURCE, "target", FILL_TEST) == prompt
    assert repair_prompt(prompt, answer, "E       assert 1 == 2\n") == \
        repair_prompt(prompt, answer, "E       assert 1 == 2\n")
    with pytest.raises(ValueError):
        repair_prompt(prompt, answer, "E       assert 1 == 2\n", max_chars=40)
    for a, f in (("", ""), ("def target(", "\x00\x01")):
        text = repair_prompt(prompt, a, f)
        assert "def target(alpha: int) -> int:" in text and "nothing else" in text
