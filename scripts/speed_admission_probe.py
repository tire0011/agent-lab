#!/usr/bin/env python3
"""Speed-admission probe: measure every downloaded GGUF on an isolated llama-server (#1160).

Local drafts on the VM are always refused as ``local_too_slow`` and
``scripts/local_model_bakeoff.py`` has never run (it needs a live
``nexus-llama-model switch``, which experiments may not do, #987). This probe
answers the narrower question without touching the live server: for each
downloaded GGUF, would the local-draft call or the shadow-replay call pass
admission (#667) at the measured speed?

For every ``*.gguf`` in ``NEXUS_LLAMA_MODEL_DIR`` (default ``/opt/local-models``,
or the names passed with ``--models``) it:

1. checks MemAvailable from ``/proc/meminfo`` against the file size plus 1 GiB
   and records ``skipped_memory`` without starting anything when there is not
   enough room - and fails closed with an ``error`` row, still starting
   nothing, when MemAvailable cannot be determined at all (unreadable or
   malformed ``meminfo``). A ``skipped_memory`` row also records (#1174,
   read-only) whether the model would fit if it **replaced** the live server:
   the live llama-server's VmRSS is read from ``/proc/<pid>/status`` (the
   process whose ``/proc/<pid>/exe`` symlink resolves to ``llama-server`` -
   the kernel-recorded identity, not the spoofable argv[0] - **and** whose
   cmdline carries ``--port 8080``; both are required, because the port
   alone could belong to an unrelated application) and added to
   MemAvailable; ``details.fits_if_swapped`` says yes/no/unknown. Nothing is
   swapped, stopped or signalled - that decision needs an owner run (#987);
2. starts one **isolated** ``llama-server`` for that model on a free loopback
   port (never 8080, never via ``nexus-llama-model`` or the production start
   script) with the same CTX/THREADS as ``/etc/agent-lab/llama.env`` (read
   only, as plain KEY=VALUE lines - never sourced, never written);
3. runs ``scripts/bench_local_speed.bench(url, seed=42, timeout=...)`` against
   it, then stops the server before the next model (one server at a time, also
   when the bench raises);
4. computes both admission verdicts with
   :func:`modules.speed_admission.admission_verdict` - once with the
   local-draft settings (``max_tokens=1024``, the draft call timeout) and once
   with the replay settings - and writes one ``local_model_bakeoffs`` row per
   model: ``status='speed_only'``, ``hunks_total=0``, the prompt/output tok/s
   and a ``details_json`` with both verdicts and the model file size.

An incomplete benchmark is never recorded as a successful measurement:
``bench_local_speed.bench`` aggregates its rates over the successful prompts
only, so a report with a nonzero ``summary.all.failed`` count (or no usable
failure count at all) yields an ``error`` row with the per-prompt diagnostics
and no verdicts, not a ``speed_only`` admission.

Every server is terminated **and reaped** before the next model starts. When
termination cannot be confirmed (:class:`ServerCleanupError`) the run aborts:
every remaining model gets an ``error`` row and no further server is launched,
so two servers can never overlap. The same fail-closed rule applies when the
launcher raises before returning a handle (#1162) without confirming that no
server is left running: whether it spawned one first is then unknown, so the
run aborts. A launcher that reaped the server before raising says so by
marking its exception (:func:`mark_server_reaped`, which
:func:`start_isolated_server` does for its plain RuntimeError/TimeoutError);
that is an ordinary per-model error and the run continues with the next model.

The ``local_model_bakeoffs.status`` column has no CHECK constraint (neither in
the #690 original nor now), so ``speed_only``/``skipped_memory`` need no
schema migration; ``GET local_model_bakeoffs_list`` shows the rows.

The result is printed as a Markdown table with a ``fits if swapped`` column
(yes/no/unknown); ``--comment N`` posts it as a comment on issue/PR N and
names every candidate with ``fits_if_swapped=yes`` as "measurable only with a
swap; owner run needed" - the evidence for a later owner proposal for a swap
window. Nothing here switches, tunes, restarts or writes the live llama-server
or its configuration (#987).

Exit code 0 when every model was probed or deliberately skipped, 1 when at
least one row is ``error``, 2 on usage errors (no models found).
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.local_model_bakeoff import insert_bakeoff_row  # noqa: E402
from modules.run_store import DEFAULT_DB_PATH, init_db  # noqa: E402
from modules.speed_admission import admission_verdict  # noqa: E402
from scripts import bench_local_speed  # noqa: E402

ENV_MODEL_DIR = "NEXUS_LLAMA_MODEL_DIR"
ENV_CONF = "NEXUS_LLAMA_CONF"
ENV_SERVER_BIN = "LLAMA_SERVER_BIN"
DEFAULT_MODEL_DIR = Path("/opt/local-models")
DEFAULT_CONF = Path("/etc/agent-lab/llama.env")
DEFAULT_MEMINFO = Path("/proc/meminfo")
# The production llama-server port. The probe never binds it (#987): the live
# server keeps serving local drafts while the isolated one measures.
LIVE_PORT = 8080
# Memory guard: the GGUF size plus this headroom must fit in MemAvailable.
MEM_HEADROOM_BYTES = 1024 ** 3  # 1 GiB
# nexus-llama-start.sh defaults when the conf file or key is absent.
DEFAULT_CTX = 8192
DEFAULT_THREADS = 2
SEED = 42

# Local-draft call settings (modules/local_draft.py): the draft worker runs
# with max_tokens=1024 and gives the model client 45% of the draft seconds
# budget as its per-call timeout ("Give test generation and one patch up to
# 45% each").
DRAFT_MAX_TOKENS = 1024
DRAFT_TIMEOUT_SHARE = 0.45

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2


def draft_settings() -> dict[str, Any]:
    """The local-draft call settings the first verdict is computed with."""
    from modules import local_draft
    from modules.llama_cpp_client import _DEFAULT_MODEL_NAME

    # The production draft client's model, so the budget reads its own rates
    # key instead of another model's (#1237).
    model = (os.environ.get("LOCAL_MODEL_NAME") or os.environ.get("LLAMA_CPP_MODEL")
             or _DEFAULT_MODEL_NAME)
    seconds, _source = local_draft.draft_seconds_budget(model=model)
    return {"timeout": seconds * DRAFT_TIMEOUT_SHARE, "max_output_tokens": DRAFT_MAX_TOKENS}


def replay_settings() -> dict[str, Any]:
    """The shadow-replay call settings the second verdict is computed with.

    Mirrors :func:`modules.local_shadow_replay.default_replay_client` (the
    offline call timeout bounded by the worker timeout) and the production
    worker factory, which keeps :class:`LocalCodingWorker`'s default
    ``max_tokens``.
    """
    from modules import local_shadow_replay as lsr
    from modules.local_coding_worker import LocalCodingWorker

    max_tokens = inspect.signature(LocalCodingWorker.__init__).parameters["max_tokens"].default
    return {
        "timeout": min(lsr.offline_local_call_timeout_seconds(), lsr.worker_timeout_seconds()),
        "max_output_tokens": max_tokens,
    }


# ---- isolated llama-server -------------------------------------------------


class ServerCleanupError(RuntimeError):
    """An isolated server could not be confirmed dead.

    One-server-at-a-time depends on every server being reaped before the next
    one starts, so this error aborts the run instead of risking an overlap.
    """


# Attribute set on a launcher exception that was raised only after the
# launcher confirmed no server is left running (#1162).
REAPED_ATTRIBUTE = "server_reaped"


def mark_server_reaped(exc: BaseException) -> BaseException:
    """Mark *exc* as raised only after the launcher confirmed the server dead.

    :func:`start_isolated_server` terminates and reaps the process before
    re-raising, so its plain RuntimeError/TimeoutError carry this mark, and
    :func:`probe_model` treats a marked launch failure as an ordinary
    per-model error: the run continues with the next model. An unmarked
    launcher exception raised before a handle was returned means a server may
    still be alive, so the run fails closed and aborts. Returns *exc* so a
    launcher can raise it inline.
    """
    setattr(exc, REAPED_ATTRIBUTE, True)
    return exc


def server_reaped(exc: BaseException) -> bool:
    """Whether *exc* carries the :func:`mark_server_reaped` mark (#1162)."""
    return bool(getattr(exc, REAPED_ATTRIBUTE, False))


def _terminate_and_reap(proc: Any, *, what: str) -> None:
    """Terminate *proc* and confirm it exited.

    Raises :class:`ServerCleanupError` when the process is still alive after
    terminate and kill; the caller must then start no further server.
    """
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
        return
    except subprocess.TimeoutExpired:
        pass
    proc.kill()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired as exc:
        raise ServerCleanupError(
            f"{what} (pid {getattr(proc, 'pid', '?')}) did not exit within 10s of "
            "terminate or 10s of kill; whether it is still alive is unknown, so "
            "no further server may be started") from exc


class ServerHandle:
    """A running isolated llama-server; :meth:`stop` always terminates it."""

    def __init__(self, process: Any) -> None:
        self._process = process

    def stop(self) -> None:
        """Terminate the server and confirm it exited.

        Raises :class:`ServerCleanupError` when termination cannot be
        confirmed; the caller must then launch no further server.
        """
        _terminate_and_reap(self._process, what="isolated llama-server")


def start_isolated_server(argv: list[str], *, url: str, ready_timeout: float = 180.0,
                          popen: Callable[..., Any] = subprocess.Popen) -> ServerHandle:
    """Start the isolated ``llama-server`` in *argv* and wait for ``url``/health.

    The caller owns the returned handle and must :meth:`ServerHandle.stop` it.
    Raises when the server binary cannot be executed, the server exits early
    or never becomes ready; the process is terminated and reaped first either
    way, and :class:`ServerCleanupError` propagates when that cannot be
    confirmed. An error raised after a successful reap (or by *popen* itself,
    which leaves no process behind) is marked with :func:`mark_server_reaped`,
    so :func:`probe_model` can tell a cleanly reaped launch failure apart from
    an unconfirmed cleanup (#1162).
    """
    try:
        proc = popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as exc:
        # Popen itself failed (e.g. the server binary is missing): it raises
        # only after the child has exited and been reaped, so no server is
        # left running - a cleanly failed launch, marked like the errors below.
        mark_server_reaped(exc)
        raise
    try:
        deadline = time.monotonic() + ready_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited with code {proc.returncode} before becoming ready")
            try:
                # Loopback URL built by the caller from the picked port.
                with urllib.request.urlopen(f"{url}/health", timeout=5) as response:  # noqa: S310
                    if response.status == 200:
                        return ServerHandle(proc)
            except (urllib.error.URLError, OSError):
                time.sleep(0.5)
        raise TimeoutError(f"llama-server did not answer {url}/health within {ready_timeout:g}s")
    except BaseException as exc:
        # The server never became ready (or the wait was interrupted):
        # terminate and reap it before the error propagates, so the next model
        # can never overlap with it. When the reap itself fails,
        # ServerCleanupError propagates instead, unmarked.
        _terminate_and_reap(proc, what="llama-server that never became ready")
        # The reap succeeded, so the launch failed cleanly; mark the error so
        # probe_model continues with the next model (#1162).
        mark_server_reaped(exc)
        raise


def free_loopback_port(exclude: tuple[int, ...] = (LIVE_PORT,)) -> int:
    """An ephemeral loopback port outside *exclude* (never the live port 8080)."""
    for _ in range(100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        if port not in exclude:
            return port
    raise RuntimeError(f"no free loopback port outside {exclude}")


def server_argv(server_bin: str, model_path: Path, *, port: int, ctx: int,
                threads: int) -> list[str]:
    """The isolated server command: the candidate model alone on a loopback port.

    Deliberately not ``nexus-llama-model`` and not the production start script
    (both touch the live server, #987). Only CTX/THREADS mirror
    ``/etc/agent-lab/llama.env``; the port, the model and the absent draft
    model are this probe's own.
    """
    return [server_bin, "--model", str(model_path), "--host", "127.0.0.1",
            "--port", str(port), "--threads", str(threads), "--ctx-size", str(ctx),
            "--parallel", "1"]


# ---- read-only environment inputs ------------------------------------------


def read_llama_env(conf_path: Path) -> dict[str, str]:
    """Plain ``KEY=VALUE`` lines of the llama env file, read only (never sourced)."""
    values: dict[str, str] = {}
    try:
        text = conf_path.read_text(encoding="utf-8")
    except OSError:
        return values
    for line in text.splitlines():
        match = re.match(r"^([A-Z_]+)=(.*)$", line.strip())
        if match:
            values[match.group(1)] = match.group(2).strip()
    return values


def _positive_int(values: dict[str, str], key: str, default: int) -> int:
    try:
        value = int(values.get(key, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def mem_available_bytes(meminfo_path: Path = DEFAULT_MEMINFO) -> int | None:
    """MemAvailable from ``/proc/meminfo`` in bytes; ``None`` when unreadable."""
    try:
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024  # the file reports kB
    except (OSError, ValueError, IndexError):
        pass
    return None


def _cmdline_has_port(cmdline: bytes, port: int) -> bool:
    """Whether a NUL-separated cmdline carries ``--port <port>`` (or ``--port=<port>``)."""
    args = cmdline.decode("utf-8", "replace").split("\x00")
    for index, arg in enumerate(args):
        if arg == "--port":
            if index + 1 < len(args) and args[index + 1] == str(port):
                return True
        elif arg == f"--port={port}":
            return True
    return False


def _is_llama_server_exe(entry: Path) -> bool:
    """Whether ``<proc_root>/<pid>/exe`` resolves to a ``llama-server`` executable.

    The exe symlink is recorded by the kernel at exec time, so - unlike
    argv[0] in the cmdline - it cannot be spoofed with ``exec -a``; a
    process invoked with a forged argv[0] must not supply a false RSS
    (#1176 review). Compared on raw bytes (the basename after the last
    ``/``, read through a bytes path so an undecodable byte can neither
    raise nor fake a match). A trailing ``" (deleted)"`` marker (the binary
    was replaced while the process runs) is stripped. An unreadable symlink
    - the process exited mid-scan, or permissions hide it - yields False: a
    miss fails safe to unknown, never to a false match. The port alone does
    not identify the live server either: an unrelated application can carry
    the same ``--port`` argument and would supply a wrong RSS, i.e. a false
    swap verdict (#1174 review).
    """
    try:
        target = os.readlink(os.fsencode(entry / "exe"))
    except OSError:
        return False
    executable = target.rsplit(b"/", 1)[-1]
    if executable.endswith(b" (deleted)"):
        executable = executable[: -len(b" (deleted)")]
    return executable == b"llama-server"


def _vm_rss_bytes(status: bytes) -> int | None:
    """VmRSS from raw ``/proc/<pid>/status`` bytes, in bytes; ``None`` when absent.

    Parsed as bytes on purpose: a strict UTF-8 decode of the file raised
    ``UnicodeDecodeError`` on undecodable bytes, which escaped
    :func:`live_server_rss_bytes` and aborted the whole probe run (#1174
    review). Byte parsing cannot fail on encoding, and a malformed VmRSS
    line yields ``None`` (unknown), never an exception.
    """
    for line in status.splitlines():
        if line.startswith(b"VmRSS:"):
            try:
                return int(line.split()[1]) * 1024  # the file reports kB
            except (ValueError, IndexError):
                return None
    return None


def live_server_rss_bytes(proc_root: Path = Path("/proc"),
                          port: int = LIVE_PORT) -> int | None:
    """VmRSS of the live llama-server in bytes; ``None`` when it cannot be read.

    Read-only (#987): scans ``<proc_root>/<pid>`` for the process whose
    ``exe`` symlink resolves to a ``llama-server`` executable (the
    kernel-recorded identity, not the spoofable argv[0], #1176 review)
    **and** whose cmdline carries ``--port <port>`` (the live port, which
    this probe never binds) - both are required, because the port alone
    could belong to an unrelated application whose RSS would produce a
    false swap verdict - and reads ``VmRSS`` from its
    ``<proc_root>/<pid>/status``. The scan continues past a matching
    process whose status is unreadable or has no usable VmRSS line, so
    another matching llama-server on the same port can still supply the
    RSS (#1176 review). Returns ``None`` when no matching process yields a
    usable VmRSS. No signals are sent and nothing is written; a process
    that exits mid-scan (unreadable cmdline or exe symlink) is simply
    skipped.
    """
    try:
        entries = sorted((entry for entry in proc_root.iterdir() if entry.name.isdigit()),
                         key=lambda entry: int(entry.name))
    except OSError:
        return None
    for entry in entries:
        try:
            cmdline = (entry / "cmdline").read_bytes()
        except OSError:
            continue  # the process exited between iterdir and read
        if not _cmdline_has_port(cmdline, port) or not _is_llama_server_exe(entry):
            continue
        try:
            # Raw bytes: an undecodable status file must yield None (unknown
            # RSS), never a UnicodeDecodeError that aborts the probe run.
            status = (entry / "status").read_bytes()
        except OSError:
            # #1176 review: keep scanning - another matching llama-server on
            # the same port may still supply a readable RSS. Fail-safe
            # direction throughout: unknown, never a false yes.
            continue
        rss = _vm_rss_bytes(status)
        if rss is not None:
            return rss
        # A matching process without a usable VmRSS line supplies no RSS;
        # keep scanning rather than failing the whole lookup.
    return None


def _cmdline_model_path(cmdline: bytes) -> Path | None:
    """The ``--model``/``-m`` value of a NUL-separated cmdline; None when absent.

    ``--model-draft`` is a different option and never matches.
    """
    args = cmdline.decode("utf-8", "replace").split("\x00")
    for index, arg in enumerate(args):
        if arg in ("--model", "-m"):
            if index + 1 < len(args) and args[index + 1]:
                return Path(args[index + 1])
            return None
        if arg.startswith("--model="):
            value = arg[len("--model="):]
            return Path(value) if value else None
    return None


def live_model_path(proc_root: Path = Path("/proc"), port: int = LIVE_PORT) -> Path | None:
    """The model file the live llama-server has loaded; None when unknown (#1369).

    Read-only (#987): finds the process whose ``exe`` resolves to
    ``llama-server`` and whose cmdline carries ``--port <port>`` (as
    :func:`live_server_rss_bytes` - the port alone could belong to an
    unrelated application) and reads its ``--model``/``-m`` value. No
    signal, no request. None keeps today's behaviour.
    """
    try:
        entries = sorted((entry for entry in proc_root.iterdir() if entry.name.isdigit()),
                         key=lambda entry: int(entry.name))
    except OSError:
        return None
    for entry in entries:
        try:
            cmdline = (entry / "cmdline").read_bytes()
        except OSError:
            continue  # the process exited between iterdir and read
        if not _cmdline_has_port(cmdline, port) or not _is_llama_server_exe(entry):
            continue
        model = _cmdline_model_path(cmdline)
        if model is not None:
            return model
    return None


def discover_models(model_dir: Path, names: list[str] | None = None) -> list[Path]:
    """The GGUF files to probe: *names* (resolved against *model_dir*) or all there."""
    if names:
        paths = []
        for name in names:
            candidate = Path(name)
            paths.append(candidate if candidate.is_file() else model_dir / name)
        return paths
    return sorted(model_dir.glob("*.gguf"))


# ---- the probe --------------------------------------------------------------


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def probe_model(model_path: Path, *, ctx: int, threads: int, server_bin: str,
                launcher: Callable[..., Any], bench_fn: Callable[..., dict[str, Any]],
                port_picker: Callable[[], int], seed: int, bench_timeout: float,
                meminfo_path: Path, draft: dict[str, Any],
                replay: dict[str, Any], proc_root: Path = Path("/proc")) -> dict[str, Any]:
    """Measure one model on an isolated server; returns the row fields (no DB).

    The server is always stopped and reaped again - also when the bench
    raises - before this returns, so the next model never overlaps with it.
    A launcher that raises before returning a handle (#1162) is failed closed
    as ``cleanup_failed=True`` unless its exception carries the
    :func:`mark_server_reaped` mark, i.e. the launcher confirmed no server is
    left running (:func:`start_isolated_server` marks its plain RuntimeError
    and TimeoutError that way after reaping); a marked failure is an ordinary
    per-model error and the run continues with the next model. A row with
    ``cleanup_failed=True`` means no server may be assumed dead: the caller
    must launch no further server. Nothing is recorded as a successful
    measurement unless the bench provably completed (zero failed prompts) and
    produced usable rates. On the ``skipped_memory`` path the row also carries
    the read-only swap-fit evidence of #1174 (``live_rss_bytes``,
    ``mem_if_swapped_bytes``, ``fits_if_swapped``); *proc_root* is injectable
    so tests can point the ``/proc`` scan at a fake tree.
    """
    row: dict[str, Any] = {"model": model_path.name}
    details: dict[str, Any] = {"model_path": str(model_path)}

    def finish(status: str, error: str | None = None, **extra: Any) -> dict[str, Any]:
        row.update(status=status, **extra)
        if error:
            row["error"] = error[:1000]
        row["details"] = details
        return row

    try:
        size = model_path.stat().st_size
    except OSError as exc:
        return finish("error", f"model file unreadable: {exc}")
    details["model_file_bytes"] = size
    available = mem_available_bytes(meminfo_path)
    details["mem_available_bytes"] = available
    if available is None:
        # Fail closed: without a MemAvailable reading the memory guard cannot
        # be evaluated, so the server is never started.
        return finish("error",
                      f"MemAvailable could not be determined from {meminfo_path}; "
                      "the server was not started (fail closed)")
    if available < size + MEM_HEADROOM_BYTES:
        details["required_bytes"] = size + MEM_HEADROOM_BYTES
        # #1174: would the model fit if it *replaced* the live server? The
        # live server's RSS is read-only information (live_server_rss_bytes
        # sends no signals); nothing is swapped or stopped here - that needs
        # an owner run (#987). When the RSS is unknown the swap verdict is
        # unknown too, not a no. The read is auxiliary evidence: if it
        # crashes unexpectedly the row keeps skipped_memory with an unknown
        # verdict - it must never become an error or abort the run, because
        # nothing was ever started on this path.
        try:
            live_rss = live_server_rss_bytes(proc_root)
        except Exception:  # noqa: BLE001 - auxiliary read-only evidence
            live_rss = None
        details["live_rss_bytes"] = live_rss
        if live_rss is None:
            details["mem_if_swapped_bytes"] = None
            details["fits_if_swapped"] = None
        else:
            mem_if_swapped = available + live_rss
            details["mem_if_swapped_bytes"] = mem_if_swapped
            details["fits_if_swapped"] = size + MEM_HEADROOM_BYTES <= mem_if_swapped
        note = ""
        if details["fits_if_swapped"] is True:
            note = ("; it would fit if it replaced the live model "
                    "(measurable only with a swap; owner run needed)")
        return finish("skipped_memory",
                      f"MemAvailable {available} bytes does not cover the model "
                      f"({size} bytes) plus 1 GiB headroom; the server was not started"
                      f"{note}")
    port = port_picker()
    if port == LIVE_PORT or not 1 <= port <= 65535:
        return finish("error",
                      f"refusing port {port}: the live llama-server port {LIVE_PORT} "
                      "is never used (#987)")
    url = f"http://127.0.0.1:{port}"
    argv = server_argv(server_bin, model_path, port=port, ctx=ctx, threads=threads)
    details.update(port=port, url=url, ctx=ctx, threads=threads, argv=argv)
    handle = None
    speed: Any = None
    failure: str | None = None
    cleanup_failed = False
    try:
        handle = launcher(argv, url=url)
        speed = bench_fn(url, seed=seed, timeout=bench_timeout)
    except Exception as exc:  # noqa: BLE001 - one failed model must not stop the others
        failure = f"{type(exc).__name__}: {exc}"
        if handle is not None:
            # The launcher returned a handle, so this is a bench failure; the
            # finally block below stops the server.
            cleanup_failed = isinstance(exc, ServerCleanupError)
        elif isinstance(exc, ServerCleanupError):
            # The launcher itself could not confirm the server dead.
            cleanup_failed = True
        elif server_reaped(exc):
            # The launcher reaped the server before raising (marked error,
            # e.g. start_isolated_server's RuntimeError/TimeoutError): the
            # launch failed cleanly, so this is an ordinary per-model error
            # and the run continues with the next model (#1162).
            cleanup_failed = False
        else:
            # The launcher raised before returning a handle without confirming
            # any server dead, so whether it spawned one first is unknown.
            # Fail closed: unconfirmed cleanup, the run aborts (#1162).
            cleanup_failed = True
            failure += ("; the launcher raised before returning a handle, so "
                        "whether a server is still alive is unknown")
    finally:
        if handle is not None:
            try:
                handle.stop()
            except ServerCleanupError as exc:
                cleanup_failed = True
                failure = (f"{failure}; " if failure else "") + f"server cleanup failed: {exc}"
    if cleanup_failed:
        # The server may still be alive: the caller must not start the next one.
        details["cleanup_failed"] = True
        return finish("error", failure or "server cleanup could not be confirmed",
                      cleanup_failed=True)
    if failure is not None:
        return finish("error", failure)
    if not isinstance(speed, dict):
        return finish("error", f"benchmark returned no report ({type(speed).__name__})")
    summary = (speed.get("summary") or {}).get("all") or {}
    details["speed"] = speed
    details["seed"] = seed
    details["bench_timeout_seconds"] = bench_timeout
    details["settings"] = {"local_draft": draft, "replay": replay}
    prompt_tps = summary.get("prompt_tokens_per_second")
    gen_tps = summary.get("output_tokens_per_second")
    rates = {
        "prompt_tokens_per_second": prompt_tps if _number(prompt_tps) else None,
        "output_tokens_per_second": gen_tps if _number(gen_tps) else None,
        "seconds": summary.get("wall_seconds") if _number(summary.get("wall_seconds")) else 0,
    }
    failed = summary.get("failed")
    if not _number(failed):
        # Without a failure count the bench cannot prove it measured every
        # prompt, so its rates are not an admission measurement.
        return finish("error",
                      "benchmark summary has no usable failure count; the "
                      "measurement cannot be proven complete", **rates)
    if failed > 0:
        # bench_local_speed aggregates rates over the successful prompts only;
        # positive rates from a partial run must not read as an admission.
        details["incomplete"] = True
        details["bench_errors"] = [
            {"name": result.get("name"), "error": result.get("error")}
            for result in speed.get("results") or []
            if isinstance(result, dict) and result.get("error")
        ]
        return finish("error",
                      f"benchmark incomplete: {failed} of {summary.get('prompts')} prompts "
                      "failed; the rates of the remaining prompts are not an "
                      "admission measurement", **rates)
    if not (_number(prompt_tps) and prompt_tps > 0 and _number(gen_tps) and gen_tps > 0):
        return finish("error", "benchmark produced no usable prompt/output rate", **rates)
    details["verdicts"] = {
        "local_draft": admission_verdict(prompt_tps, gen_tps, timeout=draft["timeout"],
                                         max_output_tokens=draft["max_output_tokens"]),
        "replay": admission_verdict(prompt_tps, gen_tps, timeout=replay["timeout"],
                                    max_output_tokens=replay["max_output_tokens"]),
    }
    return finish("speed_only", **rates)


def run_probe(models: list[Path], *, db_path: str = DEFAULT_DB_PATH,
              conf_path: Path = DEFAULT_CONF, meminfo_path: Path = DEFAULT_MEMINFO,
              proc_root: Path = Path("/proc"),
              server_bin: str | None = None,
              launcher: Callable[..., Any] = start_isolated_server,
              bench_fn: Callable[..., dict[str, Any]] = bench_local_speed.bench,
              port_picker: Callable[[], int] = free_loopback_port,
              seed: int = SEED, bench_timeout: float = bench_local_speed.DEFAULT_TIMEOUT,
              draft: dict[str, Any] | None = None, replay: dict[str, Any] | None = None,
              run_id: str | None = None, created_at: str | None = None) -> list[dict[str, Any]]:
    """Probe every model one at a time and write one ``local_model_bakeoffs`` row each.

    *launcher*, *bench_fn* and *port_picker* are injectable so tests can run
    the whole flow without a real server; *meminfo_path* and *proc_root*
    likewise point the read-only /proc inputs at fake trees. *draft*/*replay* default to
    :func:`draft_settings`/:func:`replay_settings`. A launcher must either
    return a handle, raise :class:`ServerCleanupError`, or raise an exception
    marked with :func:`mark_server_reaped` (confirming no server is left
    running); any other exception before a handle aborts the run fail-closed
    (#1162).

    When a server cannot be confirmed stopped, or the probe of a model crashes
    with a server possibly still alive, the run aborts: every remaining model
    gets an ``error`` row and no further server is launched.
    """
    conf = read_llama_env(conf_path)
    ctx = _positive_int(conf, "CTX", DEFAULT_CTX)
    threads = _positive_int(conf, "THREADS", DEFAULT_THREADS)
    server_bin = (server_bin or os.environ.get(ENV_SERVER_BIN)
                  or shutil.which("llama-server") or "llama-server")
    draft = draft if draft is not None else draft_settings()
    replay = replay if replay is not None else replay_settings()
    run_id = run_id or uuid.uuid4().hex
    created_at = created_at or datetime.now(timezone.utc).isoformat()
    conn = init_db(db_path)
    rows: list[dict[str, Any]] = []
    abort_reason: str | None = None
    try:
        for model_path in models:
            if abort_reason is not None:
                # A previous server could not be confirmed dead (or its probe
                # crashed): fail closed and start nothing further.
                measured = {
                    "model": model_path.name,
                    "status": "error",
                    "error": f"not probed: {abort_reason}"[:1000],
                    "details": {"model_path": str(model_path), "aborted": True},
                }
            else:
                try:
                    measured = probe_model(
                        model_path, ctx=ctx, threads=threads, server_bin=server_bin,
                        launcher=launcher, bench_fn=bench_fn, port_picker=port_picker,
                        seed=seed, bench_timeout=bench_timeout, meminfo_path=meminfo_path,
                        draft=draft, replay=replay, proc_root=proc_root,
                    )
                except Exception as exc:  # noqa: BLE001 - fail closed, see below
                    # An exception escaped probe_model, so the state of any
                    # server it started is unknown: record the failure and
                    # start no further server.
                    abort_reason = (f"the probe of {model_path.name} crashed "
                                    f"({type(exc).__name__}: {exc}); "
                                    "no further server is started")
                    measured = {
                        "model": model_path.name,
                        "status": "error",
                        "error": f"probe crashed: {type(exc).__name__}: {exc}"[:1000],
                        "details": {"model_path": str(model_path)},
                    }
                if measured.pop("cleanup_failed", False):
                    abort_reason = (f"the isolated server for {model_path.name} could not "
                                    "be confirmed stopped; no further server is started")
            details = measured.pop("details", None)
            row = {
                "run_id": run_id,
                "created_at": created_at,
                "model": measured.pop("model"),
                "is_current": 0,  # the live model is never queried (#987)
                "winner": 0,
                "recommend_switch": 0,
                "hunks_total": 0,
                "hunks_applied": 0,
                "hunks_compiled": 0,
                "passing_hunks": 0,
                "local_too_slow": 0,
                "passing_hunks_per_hour": 0,
                "prompt_tokens_per_second": None,
                "output_tokens_per_second": None,
                "seconds": 0,
                "details_json": json.dumps(details) if details is not None else None,
                "error": None,
                **measured,
            }
            insert_bakeoff_row(conn, row)
            rows.append(row)
    finally:
        conn.close()
    return rows


# ---- reporting ---------------------------------------------------------------


def _fmt_rate(value: Any) -> str:
    return f"{value:.1f}" if _number(value) else "-"


def _fmt_verdict(verdict: Any) -> str:
    if not isinstance(verdict, dict):
        return "-"
    affordable = verdict.get("affordable_output_tokens")
    needed = verdict.get("needed_output_tokens")
    decision = "admitted" if verdict.get("admitted") else "refused"
    return f"{affordable}/{needed} {decision}"


def _fmt_swap_fit(value: Any) -> str:
    """The 'fits if swapped' column: yes/no/unknown (#1174)."""
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "unknown"


def _row_details(row: dict[str, Any]) -> dict[str, Any]:
    try:
        details = json.loads(row["details_json"]) if row.get("details_json") else {}
    except (TypeError, ValueError):
        details = {}
    return details if isinstance(details, dict) else {}


def format_markdown(rows: list[dict[str, Any]]) -> str:
    """The probe rows as a Markdown table (printed and posted with ``--comment``)."""
    lines = [
        "| model | size (MiB) | prompt tok/s | output tok/s | local-draft verdict "
        "(affordable/needed) | replay verdict (affordable/needed) | fits if swapped "
        "| status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        details = _row_details(row)
        verdicts = details.get("verdicts") or {}
        size = details.get("model_file_bytes")
        lines.append(
            "| {model} | {size} | {prompt} | {output} | {draft} | {replay} "
            "| {swap} | {status} |".format(
                model=row.get("model"),
                size=f"{size / 1024 ** 2:.0f}" if _number(size) else "-",
                prompt=_fmt_rate(row.get("prompt_tokens_per_second")),
                output=_fmt_rate(row.get("output_tokens_per_second")),
                draft=_fmt_verdict(verdicts.get("local_draft")),
                replay=_fmt_verdict(verdicts.get("replay")),
                swap=_fmt_swap_fit(details.get("fits_if_swapped")),
                status=row.get("status"),
            ))
    return "\n".join(lines)


def swap_fit_note(rows: list[dict[str, Any]]) -> str:
    """The ``--comment`` addendum naming swap-only candidates (#1174).

    Every candidate with ``fits_if_swapped=yes`` is named as "measurable only
    with a swap; owner run needed" - the evidence for a later owner proposal
    for a swap window. Empty when no candidate has a yes verdict.
    """
    names = [str(row.get("model")) for row in rows
             if _row_details(row).get("fits_if_swapped") is True]
    if not names:
        return ""
    return ("Candidates measurable only with a swap; owner run needed: "
            + ", ".join(names)
            + ". Each fits only if it replaces the live model, so measuring it "
              "needs an owner-approved swap window (#987); this probe never "
              "swaps, stops or signals the live server.")


def post_comment(number: int, body: str, *, repo_root: str = str(ROOT)) -> None:
    """Post *body* as a comment on issue/PR *number* (``--comment N``)."""
    from modules.github_work_tracking import GitHubWorkTrackingService

    with closing(GitHubWorkTrackingService(db_path=":memory:", repo_root=repo_root)) as tracker:
        tracker.require_lifecycle_ready()
        tracker.comment(number, body)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", metavar="GGUF",
                        help="model file names in the model dir (default: every *.gguf there)")
    parser.add_argument("--model-dir", type=Path,
                        default=Path(os.environ.get(ENV_MODEL_DIR, str(DEFAULT_MODEL_DIR))),
                        help=f"directory with the downloaded GGUFs (default: ${ENV_MODEL_DIR} "
                             f"or {DEFAULT_MODEL_DIR})")
    parser.add_argument("--conf", type=Path,
                        default=Path(os.environ.get(ENV_CONF, str(DEFAULT_CONF))),
                        help="llama.env to read CTX/THREADS from, read only "
                             f"(default: ${ENV_CONF} or {DEFAULT_CONF})")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--bench-timeout", type=float, default=bench_local_speed.DEFAULT_TIMEOUT,
                        help="seconds per benchmark request")
    parser.add_argument("--comment", type=int, metavar="N",
                        help="post the Markdown table as a comment on issue/PR N")
    args = parser.parse_args(argv)

    models = discover_models(args.model_dir, args.models)
    if not models:
        print(f"error: no .gguf models found in {args.model_dir}", file=sys.stderr)
        return EXIT_USAGE
    rows = run_probe(models, db_path=args.db_path, conf_path=args.conf,
                     seed=args.seed, bench_timeout=args.bench_timeout)
    table = format_markdown(rows)
    print(table)
    if args.comment is not None:
        note = swap_fit_note(rows)
        post_comment(args.comment, table + ("\n\n" + note if note else ""))
    return EXIT_ERROR if any(row.get("status") == "error" for row in rows) else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
