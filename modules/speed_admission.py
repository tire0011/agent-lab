"""Speed-admission verdict for downloaded local GGUF models (#1160).

Local-draft admission (#667) refuses a model call when the measured rates
leave the call fewer output tokens than ``LOCAL_MIN_USEFUL_PATCH_TOKENS``.
This module answers the same question offline, for a model that is not
running: given prompt and generation rates measured on an isolated
llama-server (:mod:`scripts.speed_admission_probe`), would the local-draft
call or the shadow-replay call be admitted?

The arithmetic is deliberately the worker's own: :func:`admission_verdict`
reuses :func:`modules.local_coding_worker.time_budget` and
:func:`modules.local_coding_worker._min_useful_patch_tokens`, so a verdict
here cannot drift from the refusal the worker would make with the same rates.
"""

from __future__ import annotations

from typing import Any

from modules.local_coding_worker import _min_useful_patch_tokens, time_budget


def admission_verdict(prompt_tps: Any, gen_tps: Any, *, timeout: Any,
                      max_output_tokens: int, cached_prefix_tokens: int = 0) -> dict[str, Any]:
    """Whether *prompt_tps* / *gen_tps* afford a useful patch inside *timeout*.

    Returns ``{affordable_output_tokens, needed_output_tokens, admitted}``:
    the output tokens the time budget allows, the tokens a useful patch needs
    (:func:`_min_useful_patch_tokens`), and whether the former reaches the
    latter. The boundary counts as admitted, exactly like the worker's
    refusal (``affordable < needed`` refuses, so ``affordable == needed`` is
    admitted). Rates or a timeout that :func:`time_budget` cannot use mean
    nothing was measured: the verdict is then ``affordable_output_tokens=0``
    and not admitted - a probe that measured nothing proves nothing.
    """
    needed = _min_useful_patch_tokens()
    allowance = time_budget(timeout, max_output_tokens, (prompt_tps, gen_tps),
                            cached_prefix_tokens)
    affordable = allowance.output_tokens if allowance is not None else 0
    return {
        "affordable_output_tokens": affordable,
        "needed_output_tokens": needed,
        "admitted": bool(allowance is not None and affordable >= needed),
    }
