"""A coding worker that takes its provider from the same rotation as the
experiments (owner 2026-12-23): Codex, Claude and Mistral take turns, an extra
start goes to its provider, and usage limits cool a provider down. When the
provider itself is overloaded, another one takes over once.
"""

from __future__ import annotations

import logging
from typing import Any

from modules.checkout_guard import GuardedWorker
from modules.coding_provider import (
    build_random_worker,
    build_worker,
    is_provider_overload,
    note_provider_limit,
    other_provider,
)

logger = logging.getLogger(__name__)


class RotatingWorker:
    """Drop-in for a provider's worker; ``provider`` names the last one used."""

    def __init__(self, db_path: str, repo_root: str) -> None:
        self._db_path = db_path
        self._repo_root = repo_root
        self.provider: str | None = None

    def _run_with(self, provider: str, worker: Any, args: tuple, kwargs: dict[str, Any]) -> Any:
        self.provider = provider
        result = GuardedWorker(worker, self._repo_root).run(*args, **kwargs)
        if result.error and not result.timed_out:
            try:
                note_provider_limit(provider, result.error, db_path=self._db_path)
            except Exception as exc:  # noqa: BLE001 - the result matters more
                logger.warning("could not store the cooldown of %s: %s", provider, exc)
        return result

    def run(self, *args: Any, **kwargs: Any) -> Any:
        # Chosen per run, not at start-up: building it early would use up the
        # rotation or an extra start in ticks that never run a step.
        result = self._run_with(*build_random_worker(db_path=self._db_path), args, kwargs)
        if result.error and not result.timed_out and is_provider_overload(result.error):
            fallback = other_provider(self.provider, db_path=self._db_path)
            if fallback is not None:
                logger.warning("%s is overloaded; the step runs on %s", self.provider, fallback)
                result = self._run_with(fallback, build_worker(fallback, db_path=self._db_path), args, kwargs)
        return result
