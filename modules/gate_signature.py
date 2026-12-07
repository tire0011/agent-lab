"""#730 gate failure signature: the pure, side-effect-free core of the
repeated timing-check blocker detection.

:func:`timing_failure_signature` normalizes a timing-check failure error to
the JSON array of its flagged pytest node ids - sorted and deduplicated, so
the same failure written in a different order still matches and the
``; hint:`` suffix is ignored. Complete node ids are preserved: the hint is
split off only at the literal ``"; hint: "`` marker and ids only at the
``", "`` joiner the producer uses, so a parameter id such as
``test_clock[slow;1]`` or ``test_clock[slow,1]`` stays whole and distinct
from ``test_clock[slow;2]``. Errors whose id boundaries cannot be recovered
unambiguously (a stray second hint marker, an id split across the joiner
leaving unbalanced brackets, an empty id) are ambiguous legacy errors and
conservatively give None, as does anything that does not start with the
timing-sensitive prefix.

This module is deliberately side-effect-free (no imports beyond ``json``) so
both ``modules/gate_self_repair.py`` (the persisted switch-off state) and the
pure counterfactual replay ``modules/tick_replay.py`` can share one
implementation. The wire-format constants mirror
``modules/timing_check.TIMING_SENSITIVE_PREFIX`` and the producer in
``modules/experiment_service/service_parts/verification.py``
(``timing_sensitive: <id>, <id>; hint: <text>``) as plain strings: importing
``modules.timing_check`` here would drag in its subprocess machinery.
"""

from __future__ import annotations

import json

# Wire format of a timing failure (see
# modules/experiment_service/service_parts/verification.py):
# ``timing_sensitive: <id>, <id>; hint: <text>``.
TIMING_SENSITIVE_PREFIX = "timing_sensitive: "
HINT_SEPARATOR = "; hint: "
ID_SEPARATOR = ", "


def unbalanced_brackets(test_id: str) -> bool:
    return test_id.count("[") != test_id.count("]")


def timing_failure_signature(error: str | None) -> str | None:
    """The normalized signature of a timing-check failure error, else None.

    The signature is the JSON array of the flagged test ids, sorted and
    deduplicated, so the same failure written in a different order still
    matches and the ``; hint:`` suffix is ignored. Complete node ids are
    preserved: the hint is split off only at the literal ``"; hint: "``
    marker and ids only at the ``", "`` joiner the producer uses, so a
    parameter id such as ``test_clock[slow;1]`` or ``test_clock[slow,1]``
    stays whole and distinct from ``test_clock[slow;2]``. Errors whose id
    boundaries cannot be recovered - a second hint marker inside the text, an
    id that the joiner split into unbalanced bracket pieces, or an empty id -
    are ambiguous legacy errors and conservatively give None, as does
    anything that does not start with the timing-sensitive prefix (including
    fail-closed ``needs_review`` errors).
    """
    if not error or not error.startswith(TIMING_SENSITIVE_PREFIX):
        return None
    body = error[len(TIMING_SENSITIVE_PREFIX):]
    if body.count(HINT_SEPARATOR) > 1:
        return None
    ids_part = body.split(HINT_SEPARATOR, 1)[0]
    ids = ids_part.split(ID_SEPARATOR)
    if any(not test_id for test_id in ids):
        return None
    if any(unbalanced_brackets(test_id) for test_id in ids):
        return None
    return json.dumps(sorted(set(ids)), separators=(",", ":"))
