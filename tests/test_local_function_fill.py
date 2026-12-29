"""Tests for modules/local_function_fill.py (#1341): pure, no network, no model."""

import ast

import pytest

from modules.local_function_fill import blank_function, insert_function

SOURCE = '''# café au lait — non-ASCII text before the function
import math


@cache
@log(level=2)
def target(alpha: int,
           beta: str = "x") -> str:
    """Docstring with ünicode text."""
    value = alpha + len(beta)
    return str(value)


RESULT = target(1)
'''

BLANKED = '''# café au lait — non-ASCII text before the function
import math


@cache
@log(level=2)
def target(alpha: int,
           beta: str = "x") -> str:
    """Docstring with ünicode text."""
    raise NotImplementedError


RESULT = target(1)
'''

SIMPLE = "def target(a, b):\n    return a + b\n"
SIMPLE_BLANKED = "def target(a, b):\n    raise NotImplementedError\n"


def test_blank_keeps_every_byte_outside_the_body():
    # Decorators, multi-line signature, docstring, non-ASCII text before.
    assert blank_function(SOURCE, "target") == BLANKED
    assert blank_function(SIMPLE, "target") == SIMPLE_BLANKED
    body = ast.parse(BLANKED).body[1].body
    assert [type(stmt) for stmt in body] == [ast.Expr, ast.Raise]


def test_blank_docstring_only_body():
    source = 'def target(a):\n    """Only a docstring."""\n'
    expected = ('def target(a):\n    """Only a docstring."""\n'
                '    raise NotImplementedError\n')
    assert blank_function(source, "target") == expected


def test_blank_raises_value_error_for_missing_or_duplicate():
    with pytest.raises(ValueError):
        blank_function(SOURCE, "missing")
    with pytest.raises(ValueError):
        blank_function(SOURCE + "\n\ndef target(alpha):\n    return alpha\n", "target")


def test_blank_then_insert_original_gives_same_ast():
    new_source, reason = insert_function(blank_function(SOURCE, "target"), "target", SOURCE)
    assert reason == "" and new_source is not None
    assert ast.dump(ast.parse(new_source)) == ast.dump(ast.parse(SOURCE))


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


def test_insert_keeps_original_decorators():
    source = "@cache\ndef target(a, b):\n    raise NotImplementedError\n"
    answer = "@other\ndef target(a, b):\n    return a + b\n"
    expected = "@cache\ndef target(a, b):\n    return a + b\n"
    assert insert_function(source, "target", answer) == (expected, "")
