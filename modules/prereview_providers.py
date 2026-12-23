"""Free-tier provider arms for the pre-review replay (#1170).

Before a free model is wired in front of the paid review, the replay measures
whether it finds the blockers the paid reviewer found. #1076 targeted only the
local model; this module adds the free cloud tiers through the existing
provider abstraction, :mod:`modules.model_registry` (``config/models.json``):
one OpenAI-compatible ``/chat/completions`` call per case.

Two arms exist, ``gemini_free`` and ``codestral_free``. Each arm sends the
unchanged :func:`modules.prereview_replay.prompt` text to that provider's
free-cost models only. There is never a paid fallback and never a fallthrough
to another provider: when the free-tier key is missing,
:func:`make_run_prompt` raises :class:`ProviderUnavailableError` before any
case runs, and a failed call is an error, not a silent switch to a paid model.

Nothing here is paid: only registry entries with ``cost == "free"`` are ever
selected, and the local llama-server is not reachable from this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from modules import model_registry
from modules.home_gpu_batch_lane import DEFAULT_MAX_TOKENS

PROVIDER_LOCAL = "local"
PROVIDER_GEMINI_FREE = "gemini_free"
PROVIDER_CODESTRAL_FREE = "codestral_free"

#: The free-tier arms (everything except the local model).
FREE_PROVIDERS: tuple[str, ...] = (PROVIDER_GEMINI_FREE, PROVIDER_CODESTRAL_FREE)

#: All selectable arms, for the CLI ``--provider`` choices.
PROVIDERS: tuple[str, ...] = (PROVIDER_LOCAL, *FREE_PROVIDERS)


class ProviderUnavailableError(RuntimeError):
    """The requested free-tier arm cannot run here (its API key is unset).

    The message starts with ``provider_unavailable:`` so the CLI can exit
    with a clear, greppable reason; no paid fallback is attempted.
    """


@dataclass(frozen=True, slots=True)
class ProviderAnswer:
    """One free-tier answer, shaped like ``home_gpu_batch_lane.LaneResult``.

    ``replay()`` reads ``answer``, ``host``, ``model`` and ``provider`` off
    the result object; ``seconds`` stays ``None`` because the caller measures
    the latency itself.
    """

    kind: str
    host: str
    answer: str
    prompt: str
    model: str
    provider: str
    seconds: float | None = None
    completion_tokens: int | None = None


def _matches(provider: str, spec: model_registry.ModelSpec) -> bool:
    """Whether a registry entry belongs to the *provider* arm."""
    haystack = f"{spec.id} {spec.model} {spec.base_url}".lower()
    if provider == PROVIDER_GEMINI_FREE:
        return "gemini" in haystack or "generativelanguage" in haystack
    if provider == PROVIDER_CODESTRAL_FREE:
        return "codestral" in haystack
    return False


def free_model_specs(
    provider: str, models: list[model_registry.ModelSpec] | None = None
) -> list[model_registry.ModelSpec]:
    """The registry's free-cost models of *provider* - never paid, never local."""
    pool = models if models is not None else model_registry.load_models()
    return [spec for spec in pool if spec.cost == "free" and _matches(provider, spec)]


def available_specs(
    provider: str, models: list[model_registry.ModelSpec] | None = None
) -> list[model_registry.ModelSpec]:
    """The free models of *provider* whose API key is set in the environment."""
    return [spec for spec in free_model_specs(provider, models) if spec.available]


def make_run_prompt(
    provider: str,
    *,
    models: list[model_registry.ModelSpec] | None = None,
    transport: model_registry.Transport | None = None,
) -> Callable[[str, dict[str, Any]], ProviderAnswer]:
    """The ``run_prompt(kind, payload)`` callable for a free-tier arm.

    Sends ``payload["prompt"]`` unchanged (the exact
    :func:`modules.prereview_replay.prompt` text the local arm gets) to the
    arm's available free models, in registry order, and returns the first
    success as a :class:`ProviderAnswer`. Raises
    :class:`ProviderUnavailableError` when no free model of the arm has its
    key set - before any prompt is sent. A call that fails on every free
    model of the arm raises :class:`RuntimeError`; no paid model is ever
    tried.
    """
    if provider not in FREE_PROVIDERS:
        raise ValueError(f"unknown free provider {provider!r}; known: {FREE_PROVIDERS}")
    specs = available_specs(provider, models)
    if not specs:
        matching = free_model_specs(provider, models)
        keys = sorted({spec.api_key_env for spec in matching if spec.api_key_env})
        detail = f" (set {', '.join(keys)})" if keys else " (no free model configured)"
        raise ProviderUnavailableError(
            f"provider_unavailable: {provider} has no free-tier key configured{detail}; "
            "no paid fallback is attempted"
        )

    def ask(kind: str, payload: dict[str, Any]) -> ProviderAnswer:
        prompt_text = str(payload.get("prompt") or "")
        max_tokens = int(payload.get("max_tokens") or DEFAULT_MAX_TOKENS)
        errors: list[str] = []
        for spec in specs:
            result = model_registry.chat(
                spec, prompt_text, max_tokens=max_tokens, transport=transport
            )
            if result.success:
                completion = (result.usage or {}).get("completion_tokens")
                return ProviderAnswer(
                    kind=kind,
                    host=provider,
                    answer=result.content,
                    prompt=prompt_text,
                    model=result.model_id or spec.id,
                    provider=provider,
                    completion_tokens=(
                        completion if isinstance(completion, int) else None
                    ),
                )
            errors.append(f"{spec.id}:{result.error}")
        raise RuntimeError(f"{provider} call failed ({', '.join(errors)})")

    return ask


__all__ = [
    "FREE_PROVIDERS",
    "PROVIDERS",
    "PROVIDER_CODESTRAL_FREE",
    "PROVIDER_GEMINI_FREE",
    "PROVIDER_LOCAL",
    "ProviderAnswer",
    "ProviderUnavailableError",
    "available_specs",
    "free_model_specs",
    "make_run_prompt",
]
