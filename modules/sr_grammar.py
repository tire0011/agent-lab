"""GBNF grammar for SEARCH/REPLACE edit answers (#694); #707 default probe."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping
from decimal import Decimal
from pathlib import PurePosixPath
from typing import Any

ENV_SR_GRAMMAR = "NEXUS_LOCAL_SR_GRAMMAR"
#: The shipped default pending the complete #707 probe.
DEFAULT_SR_GRAMMAR = "1"
_FALSE_VALUES = {"0", "false", "no", "off"}
SEARCH_MARKER = "<<<<<<< SEARCH"
DIVIDER_MARKER = "======="
REPLACE_MARKER = ">>>>>>> REPLACE"
_MARKER_CHARS = ("<", "=", ">")
_MARKER_LENGTH = 7

#: #707: tok/s may drop at most this much (relative to the no-grammar arm)
#: before the grammar default flips to off, unless the pass rate improves.
MAX_TOKENS_PER_SECOND_DROP = 0.20
#: #707 target: the grammar should at least halve the format round rate.
FORMAT_ROUND_RATE_TARGET = 0.50


def sr_grammar_enabled() -> bool:
    """Return whether SR grammar constraints are enabled (default: ``DEFAULT_SR_GRAMMAR``)."""
    return os.environ.get(ENV_SR_GRAMMAR, DEFAULT_SR_GRAMMAR).strip().lower() not in _FALSE_VALUES


def usable_path(path: str) -> bool:
    """Return whether *path* is a repository-relative path accepted by the parser."""
    if not path or path != path.strip() or any(char in path for char in "\r\n\\\0"):
        return False
    posix = PurePosixPath(path)
    if posix.is_absolute() or ".." in posix.parts or "." in posix.parts:
        return False
    return not any(path.startswith(char * _MARKER_LENGTH) for char in _MARKER_CHARS)


def _literal(text: str) -> str:
    escaped = []
    for char in text:
        escaped.append({"\\": "\\\\", '"': '\\"', "\n": "\\n", "\t": "\\t"}.get(char, char))
    return '"' + "".join(escaped) + '"'


def _class_char(char: str) -> str:
    return {"\\": "\\\\", "]": "\\]"}.get(char, char)


def build_sr_grammar(allowed_paths: Iterable[str]) -> str:
    """Build a GBNF grammar for one or more SR blocks on *allowed_paths*.

    Unusable and duplicate paths are omitted. A grammar without an allowed
    path could never produce a valid answer, so that case raises ``ValueError``.
    """
    paths = sorted({path for path in allowed_paths
                    if isinstance(path, str) and usable_path(path)})
    if not paths:
        raise ValueError("build_sr_grammar needs at least one usable allowed path")
    marker_set = "".join(_class_char(char) for char in _MARKER_CHARS)
    lines = [
        'root ::= block ("\\n"? block)*',
        "block ::= path " + _literal("\n" + SEARCH_MARKER + "\n") + " body "
        + _literal(DIVIDER_MARKER + "\n") + " body " + _literal(REPLACE_MARKER + "\n"),
        "path ::= " + " | ".join(_literal(path) for path in paths),
        "body ::= line*",
        "line ::= (plain | " + " | ".join(f"run{i}" for i in range(len(_MARKER_CHARS)))
        + ')? "\\n"',
        f"plain ::= [^{marker_set}\\n] rest",
        "rest ::= [^\\n]*",
    ]
    for index, char in enumerate(_MARKER_CHARS):
        runs = " | ".join(_literal(char * size) for size in range(1, _MARKER_LENGTH))
        lines.append(f"run{index} ::= ({runs}) ([^{_class_char(char)}\\n] rest)?")
    return "\n".join(lines) + "\n"


def _rate(summary: Mapping[str, Any], key: str) -> float | None:
    value = summary.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    rate = float(value)
    return rate if math.isfinite(rate) else None


def grammar_default_verdict(off: Mapping[str, Any], on: Mapping[str, Any]) -> dict[str, Any]:
    """The #707 decision: should ``NEXUS_LOCAL_SR_GRAMMAR`` default to on or off?

    *off* and *on* are one row each of
    :func:`modules.local_shadow_replay_hunks.unit_variant_summary` for the
    grammar-off and grammar-on arms of the same fixed hunk replay set (same
    seed). The rule from issue #707:

    - report whether the grammar reached its target of at least halving
      ``format_round_rate`` (``on <= FORMAT_ROUND_RATE_TARGET * off``);
    - if ``generation_tokens_per_second`` drops by more than
      ``MAX_TOKENS_PER_SECOND_DROP`` (relative) **without** a higher
      ``unit_pass_rate``, the default becomes ``off``;
    - otherwise the default stays ``on``.

    A missing generation rate cannot prove a drop, so it never flips the
    default. Returns the compared metrics plus ``default`` (``"on"``/``"off"``)
    and the reasons for the verdict.
    """
    off_frr = _rate(off, "format_round_rate")
    on_frr = _rate(on, "format_round_rate")
    off_pass = _rate(off, "unit_pass_rate")
    on_pass = _rate(on, "unit_pass_rate")
    off_tps = _rate(off, "generation_tokens_per_second")
    on_tps = _rate(on, "generation_tokens_per_second")

    format_target_met = None
    if off_frr is not None and on_frr is not None and off_frr > 0:
        format_target_met = on_frr <= FORMAT_ROUND_RATE_TARGET * off_frr

    tps_drop = None
    exceeds_budget = False
    if off_tps is not None and on_tps is not None and off_tps > 0:
        off_decimal, on_decimal = Decimal(str(off_tps)), Decimal(str(on_tps))
        drop = (off_decimal - on_decimal) / off_decimal
        tps_drop = float(drop)
        exceeds_budget = drop > Decimal(str(MAX_TOKENS_PER_SECOND_DROP))
    pass_higher = (on_pass is not None and off_pass is not None
                   and on_pass > off_pass)

    reasons: list[str] = []
    if format_target_met is True:
        reasons.append("format_round_rate at least halved with the grammar "
                       f"({on_frr:.4f} vs {off_frr:.4f})")
    elif format_target_met is False:
        reasons.append("format_round_rate target missed "
                       f"({on_frr:.4f} vs {off_frr:.4f} off)")
    else:
        reasons.append("format_round_rate not measurable on both arms")
    if tps_drop is None:
        reasons.append("generation_tokens_per_second not measurable on both arms; "
                       "no tok/s drop can be shown")
    elif exceeds_budget and not pass_higher:
        reasons.append(f"tok/s dropped {tps_drop:.1%} (> {MAX_TOKENS_PER_SECOND_DROP:.0%}) "
                       f"({on_tps:.3f} vs {off_tps:.3f}) without a higher unit_pass_rate "
                       f"({on_pass} vs {off_pass})")
    elif exceeds_budget:
        reasons.append(f"tok/s dropped {tps_drop:.1%} but unit_pass_rate is higher "
                       f"({on_pass} vs {off_pass})")
    else:
        reasons.append(f"tok/s drop {tps_drop:.1%} within the {MAX_TOKENS_PER_SECOND_DROP:.0%} "
                       f"budget ({on_tps:.3f} vs {off_tps:.3f})")

    default = "on"
    if exceeds_budget and not pass_higher:
        default = "off"
    return {
        "default": default,
        "format_round_rate_off": off_frr,
        "format_round_rate_on": on_frr,
        "format_round_rate_target_met": format_target_met,
        "unit_pass_rate_off": off_pass,
        "unit_pass_rate_on": on_pass,
        "pass_rate_higher_with_grammar": pass_higher if (on_pass is not None
                                                          and off_pass is not None) else None,
        "generation_tokens_per_second_off": off_tps,
        "generation_tokens_per_second_on": on_tps,
        "tok_s_drop": tps_drop,
        "reasons": reasons,
    }
