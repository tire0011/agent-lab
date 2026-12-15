"""Local model context pre-warming for zero-cost routine analysis (#1080).

On startup (or on a timer) this module sends one cheap ``cache_prompt``
request to the local llama-server whose prompt is a stable, combined context
of core repository files: the README and architecture/decision docs plus
the modules this repository touches most often (from ``git log``). With
llama-server's prompt cache enabled (the default, ``cache_prompt=True`` on
every request - see :class:`modules.llama_cpp_client.LlamaCppClient`) the
prefix is evaluated once and kept in the slot's KV cache, so the free local
analysis and drafting steps that follow start from a warm context instead of
re-ingesting thousands of tokens: lower time-to-first-token and better
reasoning quality at zero marginal cost.

The pre-warm deliberately shares the slot ordinary analysis uses
(``LLAMA_CPP_SLOT``, default 0) - the cache is per slot, so warming any other
slot would not help the real calls. To avoid interfering with normal
analysis the warm request (a) is skipped while the server reports busy slots,
(b) asks for only a handful of completion tokens, and (c) fails gracefully:
an unreachable server or a failed request is logged and reported, never
raised into the caller.

Environment variables:

- ``NEXUS_PRE_WARM_ENABLED`` (default unset): ``1`` starts the background
  daemon from :func:`start_from_env` (startup use).
- ``NEXUS_PRE_WARM_REPO_ROOT``: repository root (default: the parent of
  this module's ``modules/`` directory).
- ``NEXUS_PRE_WARM_FILES``: comma-separated repository-relative paths that
  replace the default core file list when set.
- ``NEXUS_PRE_WARM_FREQUENT_MODULES`` (default 8): how many frequently
  touched ``modules/*.py`` files (by recent commit count) are appended to
  the core docs. ``0`` disables the git-derived part.
- ``NEXUS_PRE_WARM_MAX_CHARS`` (default 24000): total character budget of
  the combined context; files are taken in order and the last one is
  truncated with a marker.
- ``NEXUS_PRE_WARM_MAX_TOKENS`` (default 8): completion budget of the warm
  request - the prompt is what gets cached, the reply is discarded.
- ``NEXUS_PRE_WARM_TIMEOUT_S`` (default 120): timeout of one warm request.
- ``NEXUS_PRE_WARM_INTERVAL_S`` (default 3600): daemon re-warm interval.
- ``NEXUS_PRE_WARM_SKIP_BUSY`` (default ``1``): skip the warm while
  ``GET /slots`` reports a processing slot.

The benchmark entry point (:func:`run_benchmark`) runs a standard local
analysis prompt a few times and reports time-to-first-token and the task
success rate, using the measurements the existing client already records
(``last_stream`` client-side TTFT on a streaming call, else the server's
``timings.prompt_ms``).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

import httpx

from modules.llama_cpp_client import LlamaCppClient, LlamaCppClientError

logger = logging.getLogger(__name__)

ENV_ENABLED = "NEXUS_PRE_WARM_ENABLED"
ENV_REPO_ROOT = "NEXUS_PRE_WARM_REPO_ROOT"
ENV_FILES = "NEXUS_PRE_WARM_FILES"
ENV_FREQUENT = "NEXUS_PRE_WARM_FREQUENT_MODULES"
ENV_MAX_CHARS = "NEXUS_PRE_WARM_MAX_CHARS"
ENV_MAX_TOKENS = "NEXUS_PRE_WARM_MAX_TOKENS"
ENV_TIMEOUT = "NEXUS_PRE_WARM_TIMEOUT_S"
ENV_INTERVAL = "NEXUS_PRE_WARM_INTERVAL_S"
ENV_SKIP_BUSY = "NEXUS_PRE_WARM_SKIP_BUSY"

DEFAULT_FREQUENT_MODULES = 8
DEFAULT_MAX_CHARS = 24_000
DEFAULT_MAX_TOKENS = 8
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_INTERVAL_S = 3600.0
DEFAULT_GIT_COMMITS = 300
_TRUNCATED_MARKER = "\n... [truncated by NEXUS_PRE_WARM_MAX_CHARS]\n"

#: Core repository files every warm context starts from, in this stable
#: order. Only files that exist are used (see :func:`resolve_file_list`).
DEFAULT_CORE_FILES: tuple[str, ...] = (
    "AGENTS.md",
    "README.md",
    "ARCHITECTURE.md",
    "PROJECT.md",
    "DECISIONS.md",
    "OPERATIONS.md",
    "modules/llama_cpp_client.py",
    "modules/local_llm_jobs.py",
)

#: The standard local analysis prompt the benchmark runs (#1080).
STANDARD_ANALYSIS_PROMPT = (
    "You are analyzing the Nexus agent repository. Read the context below and "
    "answer with a JSON object {\"summary\": string, \"hotspots\": [string]} "
    "naming the two modules most worth reviewing next and why, in one sentence "
    "each. Be brief.\n\n"
    "Repository context:\n"
)

_SYSTEM_PROMPT = (
    "You are the local model of the Nexus self-improving agent system. "
    "Answer briefly."
)


def default_repo_root() -> Path:
    """The repository root: the parent of this module's ``modules/`` dir."""
    return Path(__file__).resolve().parent.parent


def _env_str_list(name: str) -> list[str] | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, "") or default)
    except ValueError:
        return default
    return value


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, "") or default)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_enabled(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() not in {"0", "false", "no", "off"}


def _git_log_paths(repo_root: Path, max_commits: int = DEFAULT_GIT_COMMITS) -> list[str]:
    """Repository-relative paths touched by the last *max_commits* commits.

    Never raises: a missing git binary, a directory that is not a work tree
    or a failed command all yield an empty list, so pre-warming degrades to
    the static core list instead of breaking startup.
    """
    try:
        result = subprocess.run(
            ["git", "log", f"--max-count={max(1, max_commits)}", "--pretty=format:", "--name-only"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def frequently_touched_modules(
    repo_root: Path | str, limit: int = DEFAULT_FREQUENT_MODULES
) -> list[str]:
    """The *limit* most frequently touched ``modules/*.py`` files, by recent
    commit count (ties broken by path, so the result is stable)."""
    if limit <= 0:
        return []
    counts: dict[str, int] = {}
    for path in _git_log_paths(Path(repo_root)):
        if path.startswith("modules/") and path.endswith(".py"):
            counts[path] = counts.get(path, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [path for path, _count in ranked[:limit]]


def resolve_file_list(
    repo_root: Path | str | None = None,
    *,
    files: list[str] | None = None,
    frequent_limit: int | None = None,
) -> list[str]:
    """The repository-relative files to warm, in stable order.

    An explicit *files* list (or ``NEXUS_PRE_WARM_FILES``) replaces the
    default core list; otherwise the core docs come first, followed by the
    frequently touched modules. Missing files are dropped and duplicates
    removed, so the result only ever names files that exist.
    """
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    if files is None:
        files = _env_str_list(ENV_FILES)
    if frequent_limit is None:
        frequent_limit = _env_int(ENV_FREQUENT, DEFAULT_FREQUENT_MODULES)
    if files is None:
        files = [*DEFAULT_CORE_FILES, *frequently_touched_modules(root, frequent_limit)]
    selected: list[str] = []
    for rel in files:
        rel = rel.strip().lstrip("/")
        if not rel or rel in selected:
            continue
        if (root / rel).is_file():
            selected.append(rel)
    return selected


def build_context(
    repo_root: Path | str,
    files: list[str],
    *,
    max_chars: int | None = None,
) -> str:
    """One stable combined context string from *files* under *repo_root*.

    Each file contributes a ``=== <path> ===`` header followed by its
    contents; the whole context is capped at *max_chars* characters (the last
    file is truncated with a marker). Identical inputs always produce an
    identical string, which is what makes the server-side cache hit stable
    across runs.
    """
    root = Path(repo_root)
    if max_chars is None:
        max_chars = _env_int(ENV_MAX_CHARS, DEFAULT_MAX_CHARS)
    max_chars = max(0, max_chars)
    parts: list[str] = []
    remaining = max_chars
    for rel in files:
        header = f"=== {rel} ===\n"
        if remaining <= 0:
            break
        try:
            content = (root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        budget = remaining - len(header)
        if budget <= 0:
            break
        if len(content) > budget:
            content = content[:budget] + _TRUNCATED_MARKER
        parts.append(header + content + "\n")
        remaining -= len(parts[-1])
    return "".join(parts)


def warm_messages(context: str) -> list[dict[str, str]]:
    """The chat messages of one warm request: the combined *context* plus a
    tiny instruction whose few completion tokens are all we pay for."""
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": context + "Acknowledge with OK."},
    ]


async def warm_once(
    client: LlamaCppClient,
    repo_root: Path | str | None = None,
    *,
    files: list[str] | None = None,
    max_tokens: int | None = None,
    max_chars: int | None = None,
    skip_busy: bool | None = None,
) -> dict[str, Any]:
    """Send one ``cache_prompt`` warm request; never raises on server trouble.

    Returns a result dict: ``ok`` plus, on success, the selected files, the
    prompt size and the server timings (``tokens_cached`` shows how much of
    the context the slot reused). On any failure ``ok`` is False and
    ``reason`` says why (``no_files``, ``busy``, ``unavailable``, ``error``).
    """
    root = Path(repo_root) if repo_root is not None else default_repo_root()
    if skip_busy is None:
        skip_busy = _env_enabled(ENV_SKIP_BUSY, True)
    if max_tokens is None:
        max_tokens = max(1, _env_int(ENV_MAX_TOKENS, DEFAULT_MAX_TOKENS))
    selected = resolve_file_list(root, files=files)
    if not selected:
        return {"ok": False, "reason": "no_files", "files": []}
    if skip_busy:
        try:
            busy = await client.busy_slots()
        except Exception as exc:  # noqa: BLE001 - a failed probe must not block warming
            logger.info("pre-warm busy-slot probe failed (%s); warming anyway", type(exc).__name__)
            busy = None
        if busy:
            return {"ok": False, "reason": "busy", "busy_slots": busy, "files": selected}
    context = build_context(root, selected, max_chars=max_chars)
    if not context.strip():
        return {"ok": False, "reason": "no_files", "files": selected}
    try:
        await client.chat_completion(
            warm_messages(context),
            max_tokens=max_tokens,
            cache_prompt=True,
        )
    except (httpx.ConnectError, httpx.TimeoutException) as exc:
        logger.warning("pre-warm skipped: local model server unreachable (%s)", exc)
        return {"ok": False, "reason": "unavailable", "files": selected,
                "prompt_chars": len(context), "error": f"{type(exc).__name__}: {exc}"}
    except LlamaCppClientError as exc:
        logger.warning("pre-warm request failed: %s", exc)
        return {"ok": False, "reason": "error", "files": selected,
                "prompt_chars": len(context), "error": str(exc)[:500]}
    result: dict[str, Any] = {
        "ok": True,
        "files": selected,
        "prompt_chars": len(context),
        "max_tokens": max_tokens,
        "timings": client.last_timings,
    }
    logger.info(
        "pre-warm done files=%s prompt_chars=%s max_tokens=%s tokens_cached=%s",
        len(selected), len(context), max_tokens,
        (client.last_timings or {}).get("tokens_cached"),
    )
    return result


async def run_benchmark(
    client: LlamaCppClient,
    *,
    runs: int = 3,
    prompt: str = STANDARD_ANALYSIS_PROMPT,
) -> dict[str, Any]:
    """Run the standard local analysis prompt *runs* times and report
    time-to-first-token and task success rate.

    TTFT comes from the measurements the existing client already records:
    ``last_stream['ttft_seconds']`` on a streaming call, else the server's
    ``timings.prompt_ms``. A run succeeds when the call returns non-empty
    content. Never raises for individual failed runs; they count as
    unsuccessful.
    """
    runs = max(1, runs)
    ttfts: list[float] = []
    succeeded = 0
    errors: list[str] = []
    for _ in range(runs):
        try:
            data = await client.chat_completion(
                warm_messages(prompt),
                max_tokens=256,
                cache_prompt=True,
            )
        except Exception as exc:  # noqa: BLE001 - a failed run is a measurement, not a crash
            errors.append(f"{type(exc).__name__}: {str(exc)[:200]}")
            continue
        content = ""
        choices = data.get("choices") if isinstance(data, dict) else None
        if choices and isinstance(choices[0], dict):
            content = str((choices[0].get("message") or {}).get("content") or "")
        if not content:
            errors.append("empty completion")
            continue
        succeeded += 1
        stream = client.last_stream or {}
        ttft = stream.get("ttft_seconds")
        if ttft is None and client.last_timings and client.last_timings.get("prompt_ms"):
            ttft = float(client.last_timings["prompt_ms"]) / 1000.0
        if ttft is not None:
            ttfts.append(float(ttft))
    return {
        "runs": runs,
        "succeeded": succeeded,
        "success_rate": succeeded / runs,
        "ttft_seconds": ttfts,
        "mean_ttft_seconds": (sum(ttfts) / len(ttfts)) if ttfts else None,
        "errors": errors,
    }


class PreWarmDaemon:
    """Background thread that pre-warms the local model context on startup
    and then every *interval_seconds*.

    Every iteration goes through :func:`warm_once`, so an unreachable server
    or a busy slot only produces a logged, reported skip - the loop itself
    never raises and never blocks the process it runs in.
    """

    def __init__(
        self,
        client: LlamaCppClient | None = None,
        *,
        repo_root: Path | str | None = None,
        interval_seconds: float | None = None,
        files: list[str] | None = None,
    ) -> None:
        self.client = client or LlamaCppClient(
            timeout=_env_float(ENV_TIMEOUT, DEFAULT_TIMEOUT_S)
        )
        self.repo_root = Path(repo_root) if repo_root is not None else default_repo_root()
        self.interval_seconds = (
            _env_float(ENV_INTERVAL, DEFAULT_INTERVAL_S)
            if interval_seconds is None else max(1.0, float(interval_seconds))
        )
        self.files = files
        self.last_result: dict[str, Any] | None = None
        self.warm_count = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the background warm loop (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="local-pre-warm", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.last_result = asyncio.run(
                    warm_once(self.client, self.repo_root, files=self.files)
                )
                self.warm_count += 1
            except Exception:  # noqa: BLE001 - the daemon must never take the process down
                logger.exception("pre-warm iteration failed")
                self.last_result = {"ok": False, "reason": "error"}
            self._stop.wait(self.interval_seconds)

    def run_forever(self) -> None:
        """Blocking variant for ``python -m modules.local_pre_warm --loop``."""
        self.start()
        try:
            while not self._stop.wait(3600.0):
                pass
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()


_DAEMON_LOCK = threading.Lock()
_DAEMON: PreWarmDaemon | None = None


def start_from_env() -> PreWarmDaemon | None:
    """Start the shared pre-warm daemon when ``NEXUS_PRE_WARM_ENABLED=1``.

    Returns the running daemon, or None when disabled (the default), so a
    startup hook can call this unconditionally and stay a no-op unless
    pre-warming was asked for.
    """
    global _DAEMON
    if not _env_enabled(ENV_ENABLED, False):
        return None
    with _DAEMON_LOCK:
        if _DAEMON is None:
            _DAEMON = PreWarmDaemon()
            _DAEMON.start()
            logger.info("pre-warm daemon started interval=%.0fs", _DAEMON.interval_seconds)
        return _DAEMON


def main(argv: list[str] | None = None) -> int:
    """CLI: ``--once`` warms a single time, ``--loop`` runs the daemon,
    ``--benchmark`` measures TTFT and success rate of the standard analysis."""
    parser = argparse.ArgumentParser(description="Pre-warm the local llama-server context cache (#1080).")
    parser.add_argument("--once", action="store_true", help="warm once and exit (default)")
    parser.add_argument("--loop", action="store_true", help="keep warming on the configured interval")
    parser.add_argument("--benchmark", action="store_true", help="run the standard analysis benchmark")
    parser.add_argument("--runs", type=int, default=3, help="benchmark runs (default 3)")
    parser.add_argument("--repo-root", default=None, help="repository root override")
    parser.add_argument("--files", default=None,
                        help="comma-separated repository-relative files to warm")
    parser.add_argument("--url", default=None, help="local server base URL (default LOCAL_MODEL_URL)")
    parser.add_argument("--model", default=None, help="model name (default LOCAL_MODEL_NAME)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    root = args.repo_root or os.environ.get(ENV_REPO_ROOT) or str(default_repo_root())
    files = [part.strip() for part in args.files.split(",") if part.strip()] if args.files else None
    # The benchmark streams so the client measures time-to-first-token; the
    # warm request itself is non-streamed - the prompt is what gets cached,
    # and the plain path has no early-stop that could cut ingestion short.
    client = LlamaCppClient(
        base_url=args.url,
        timeout=_env_float(ENV_TIMEOUT, DEFAULT_TIMEOUT_S),
        model=args.model,
        stream=args.benchmark,
    )
    if args.benchmark:
        report = asyncio.run(run_benchmark(client, runs=args.runs))
        logger.info("benchmark result: %s", report)
        print(report)
        return 0 if report["succeeded"] == report["runs"] else 1
    if args.loop:
        PreWarmDaemon(client, repo_root=root, files=files).run_forever()
        return 0
    result = asyncio.run(warm_once(client, root, files=files))
    logger.info("pre-warm result: %s", result)
    print(result)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
