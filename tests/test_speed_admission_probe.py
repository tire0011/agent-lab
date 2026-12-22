"""Issue #1160: speed-admission probe for downloaded GGUF models.

Covers the pure :func:`modules.speed_admission.admission_verdict` (thresholds
and the affordable == needed boundary) and ``scripts/speed_admission_probe.py``
with a fake server launcher and a fake bench: one ``speed_only`` row per model,
``skipped_memory`` without ever launching, the server always stopped (also when
the bench raises), and the live port 8080 / ``nexus-llama-model`` never used.
No real server is started.

Review follow-ups for experiment 07da8eca, also covered here:

- the memory guard fails closed: when MemAvailable cannot be determined the
  server is never launched and the row is an ``error``;
- an incomplete benchmark (nonzero ``summary.all.failed``, or no usable
  failure count) is never recorded as a successful admission measurement;
- server termination must be confirmed: when a server survives terminate and
  kill, :class:`ServerCleanupError` aborts the run and no further server is
  launched;
- a launcher that raises before returning a handle (#1162) is failed closed as
  an unconfirmed cleanup unless its error is marked as reaped
  (:func:`mark_server_reaped`): the production launcher marks its plain
  RuntimeError/TimeoutError after reaping, so one broken or slow-loading GGUF
  stays an ordinary per-model error and later models are still probed, while
  an unmarked post-spawn failure aborts the run and prevents further launches;
- interruption (also during a launch), a halfway crash and running the probe
  twice - including a rerun after an aborted run - leave consistent rows
  behind.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from modules.local_model_bakeoff import list_bakeoffs
from modules.run_store import init_db
from modules.speed_admission import admission_verdict

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "speed_admission_probe", ROOT / "scripts" / "speed_admission_probe.py")
assert SPEC and SPEC.loader
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)

# The local-draft call settings: 1800 s default draft budget * 0.45 (see
# modules/local_draft.py) and the draft worker's max_tokens=1024.
DRAFT = {"timeout": 810.0, "max_output_tokens": 1024}
# The replay call settings: min(900 s offline call timeout, 1800 s worker
# timeout) and LocalCodingWorker's default max_tokens=4096.
REPLAY = {"timeout": 900.0, "max_output_tokens": 4096}


class AdmissionVerdictTests(unittest.TestCase):
    """admission_verdict with fixed rates, under both call settings."""

    def setUp(self):
        patcher = mock.patch.dict(os.environ, {"LOCAL_MIN_USEFUL_PATCH_TOKENS": "768"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_measured_vm_rates_are_refused_under_both_settings(self):
        # The rates the VM replays measured: ~7 tok/s prompt, ~2 tok/s generation.
        for settings in (DRAFT, REPLAY):
            with self.subTest(settings=settings):
                verdict = admission_verdict(7.0, 2.0, timeout=settings["timeout"],
                                           max_output_tokens=settings["max_output_tokens"])
                self.assertFalse(verdict["admitted"])
                self.assertEqual(768, verdict["needed_output_tokens"])
                self.assertLess(verdict["affordable_output_tokens"], 768)

    def test_fast_rates_are_admitted_under_both_settings(self):
        for settings in (DRAFT, REPLAY):
            with self.subTest(settings=settings):
                verdict = admission_verdict(40.0, 8.0, timeout=settings["timeout"],
                                           max_output_tokens=settings["max_output_tokens"])
                self.assertTrue(verdict["admitted"])
                self.assertEqual(768, verdict["needed_output_tokens"])
                self.assertGreaterEqual(verdict["affordable_output_tokens"], 768)

    def test_boundary_affordable_equals_needed_is_admitted(self):
        verdict = admission_verdict(40.0, 8.0, timeout=300.0, max_output_tokens=768)
        self.assertEqual(verdict["needed_output_tokens"], 768)
        self.assertEqual(verdict["affordable_output_tokens"],
                         verdict["needed_output_tokens"])
        self.assertTrue(verdict["admitted"])
        # One output token less than needed is refused.
        below = admission_verdict(40.0, 8.0, timeout=300.0, max_output_tokens=767)
        self.assertLess(below["affordable_output_tokens"], below["needed_output_tokens"])
        self.assertFalse(below["admitted"])

    def test_unmeasured_rates_admit_nothing(self):
        verdict = admission_verdict(None, None, timeout=810.0, max_output_tokens=1024)
        self.assertFalse(verdict["admitted"])
        self.assertEqual(0, verdict["affordable_output_tokens"])
        self.assertEqual(768, verdict["needed_output_tokens"])


class _FakeHandle:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


class _UnstoppableHandle:
    """A handle whose server survives terminate and kill (review finding 3)."""

    def __init__(self) -> None:
        self.stop_calls = 0

    def stop(self) -> None:
        self.stop_calls += 1
        raise probe.ServerCleanupError("did not exit within 10s of kill")


class _FakeProc:
    """A subprocess stand-in that never exits, however often it is killed."""

    def __init__(self) -> None:
        self.terminated = 0
        self.killed = 0
        self.pid = 4242

    def poll(self):
        return None

    def terminate(self) -> None:
        self.terminated += 1

    def kill(self) -> None:
        self.killed += 1

    def wait(self, timeout=None):
        raise subprocess.TimeoutExpired(cmd="llama-server", timeout=timeout)


class _ControllableProc:
    """A subprocess stand-in whose exit the test controls.

    ``exit_code=None`` means still running; :meth:`terminate` and
    :meth:`kill` make it exit, so a reap succeeds.
    """

    def __init__(self, exit_code: int | None = None, pid: int = 4242) -> None:
        self.exit_code = exit_code
        self.returncode = exit_code
        self.terminated = 0
        self.killed = 0
        self.pid = pid

    def poll(self):
        return self.exit_code

    def terminate(self) -> None:
        self.terminated += 1
        self.exit_code = 0
        self.returncode = 0

    def kill(self) -> None:
        self.killed += 1
        self.exit_code = -9
        self.returncode = -9

    def wait(self, timeout=None):
        if self.exit_code is None:
            raise subprocess.TimeoutExpired(cmd="llama-server", timeout=timeout)
        return self.exit_code


class _HealthResponse:
    """A stand-in for the urlopen response of a healthy server."""

    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeLauncher:
    """Records every argv/url it is called with; returns stoppable handles."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], str]] = []
        self.handles: list[_FakeHandle] = []

    def __call__(self, argv: list[str], *, url: str) -> _FakeHandle:
        self.calls.append((list(argv), url))
        handle = _FakeHandle()
        self.handles.append(handle)
        return handle


def _fake_bench(prompt_tps: float, gen_tps: float):
    def bench(url: str, *, seed: int, timeout: float, **_kwargs):
        return {
            "url": url, "seed": seed,
            "summary": {
                "all": {"prompt_tokens_per_second": prompt_tps,
                        "output_tokens_per_second": gen_tps,
                        "wall_seconds": 12.5, "failed": 0},
                "edit": {},
            },
        }
    return bench


class ProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.models_dir = self.root / "models"
        self.models_dir.mkdir()
        self.model_a = self.models_dir / "a.gguf"
        self.model_a.write_bytes(b"a" * 2048)
        self.model_b = self.models_dir / "b.gguf"
        self.model_b.write_bytes(b"b" * 4096)
        # The conf also names PORT=8080 and MODEL=live.gguf: the probe must
        # read CTX/THREADS only and never adopt the live port or model.
        self.conf = self.root / "llama.env"
        self.conf.write_text("MODEL=live.gguf\nPORT=8080\nCTX=4096\nTHREADS=4\n")
        self.meminfo = self.root / "meminfo"
        self.meminfo.write_text("MemTotal: 16000000 kB\nMemAvailable: 99999999 kB\n")
        self.db = str(self.root / "agent.db")
        init_db(self.db).close()
        self.launcher = _FakeLauncher()

    def run_probe(self, models=None, bench_fn=None, meminfo=None, launcher=None,
                 port_picker=lambda: 8123, **kwargs):
        kwargs.setdefault("run_id", "test-run")
        kwargs.setdefault("created_at", "2026-01-01T00:00:00+00:00")
        return probe.run_probe(
            models if models is not None else [self.model_a, self.model_b],
            db_path=self.db, conf_path=self.conf,
            meminfo_path=meminfo or self.meminfo,
            server_bin="llama-server", launcher=launcher or self.launcher,
            bench_fn=bench_fn or _fake_bench(40.0, 8.0),
            port_picker=port_picker,
            draft=DRAFT, replay=REPLAY,
            **kwargs,
        )

    def test_one_speed_only_row_per_model(self):
        rows = self.run_probe()
        self.assertEqual(2, len(rows))
        stored = list_bakeoffs(10, db_path=self.db)
        self.assertEqual(2, len(stored))
        by_model = {row["model"]: row for row in stored}
        self.assertEqual({"a.gguf", "b.gguf"}, set(by_model))
        for name, row in by_model.items():
            self.assertEqual("speed_only", row["status"])
            self.assertEqual(0, row["hunks_total"])
            self.assertEqual(40.0, row["prompt_tokens_per_second"])
            self.assertEqual(8.0, row["output_tokens_per_second"])
            details = row["details"]
            self.assertEqual((self.models_dir / name).stat().st_size,
                             details["model_file_bytes"])
            for key in ("local_draft", "replay"):
                verdict = details["verdicts"][key]
                self.assertTrue(verdict["admitted"], key)
                self.assertEqual(768, verdict["needed_output_tokens"])
        # One server at a time: two launches, each stopped before the next.
        self.assertEqual(2, len(self.launcher.calls))
        self.assertTrue(all(handle.stopped for handle in self.launcher.handles))

    def test_slow_bench_rates_are_refused_in_the_stored_verdicts(self):
        self.run_probe(bench_fn=_fake_bench(7.0, 2.0))
        stored = list_bakeoffs(10, db_path=self.db)
        for row in stored:
            self.assertEqual("speed_only", row["status"])
            for key in ("local_draft", "replay"):
                self.assertFalse(row["details"]["verdicts"][key]["admitted"], key)

    def test_too_little_memory_skips_without_launching(self):
        tight = self.root / "meminfo-tight"
        tight.write_text("MemTotal: 16000000 kB\nMemAvailable: 1 kB\n")
        rows = self.run_probe(meminfo=tight)
        self.assertEqual(["skipped_memory", "skipped_memory"],
                         [row["status"] for row in rows])
        self.assertEqual([], self.launcher.calls)
        stored = list_bakeoffs(10, db_path=self.db)
        self.assertEqual(2, len(stored))
        for row in stored:
            self.assertEqual("skipped_memory", row["status"])
            self.assertIsNone(row["prompt_tokens_per_second"])
            details = row["details"]
            self.assertEqual(1024, details["mem_available_bytes"])
            self.assertEqual(details["model_file_bytes"] + probe.MEM_HEADROOM_BYTES,
                             details["required_bytes"])

    def test_server_is_stopped_when_the_bench_raises_and_probe_continues(self):
        def broken(url, *, seed, timeout, **_kwargs):
            raise RuntimeError("boom")

        rows = self.run_probe(bench_fn=broken)
        self.assertEqual(["error", "error"], [row["status"] for row in rows])
        self.assertTrue(all("boom" in (row["error"] or "") for row in rows))
        # Both launches happened and both servers were stopped anyway.
        self.assertEqual(2, len(self.launcher.calls))
        self.assertTrue(all(handle.stopped for handle in self.launcher.handles))

    def test_launcher_never_uses_port_8080_or_nexus_llama_model(self):
        self.run_probe()
        self.assertEqual(2, len(self.launcher.calls))
        for argv, url in self.launcher.calls:
            self.assertNotIn("8080", argv)
            self.assertFalse(any("nexus-llama-model" in arg for arg in argv), argv)
            self.assertEqual("llama-server", argv[0])
            self.assertEqual("127.0.0.1", argv[argv.index("--host") + 1])
            self.assertEqual("8123", argv[argv.index("--port") + 1])
            self.assertEqual("http://127.0.0.1:8123", url)
            # CTX/THREADS come from the conf; PORT and MODEL from it do not.
            self.assertEqual("4096", argv[argv.index("--ctx-size") + 1])
            self.assertEqual("4", argv[argv.index("--threads") + 1])
            model_arg = argv[argv.index("--model") + 1]
            self.assertTrue(model_arg.endswith(".gguf"))
            self.assertNotEqual("live.gguf", Path(model_arg).name)

    def test_live_port_is_refused_even_if_the_picker_returns_it(self):
        rows = self.run_probe(port_picker=lambda: 8080)
        self.assertEqual(["error", "error"], [row["status"] for row in rows])
        self.assertEqual([], self.launcher.calls)

    def test_free_loopback_port_never_returns_8080(self):
        for _ in range(20):
            self.assertNotEqual(8080, probe.free_loopback_port())

    def test_markdown_table_lists_every_model(self):
        rows = self.run_probe()
        table = probe.format_markdown(rows)
        self.assertIn("| model |", table)
        self.assertIn("a.gguf", table)
        self.assertIn("b.gguf", table)
        self.assertIn("speed_only", table)
        self.assertIn("admitted", table)

    def test_main_without_models_is_a_usage_error(self):
        empty = self.root / "empty"
        empty.mkdir()
        self.assertEqual(2, probe.main(["--model-dir", str(empty),
                                        "--db-path", self.db]))

    # ---- review follow-ups (experiment 07da8eca) ---------------------------

    def test_unknown_memory_fails_closed_without_launching(self):
        """MemAvailable unreadable/malformed/absent: error row, never launch."""
        malformed = self.root / "meminfo-malformed"
        malformed.write_text("MemTotal: 16000000 kB\nMemAvailable: lots kB\n")
        no_available = self.root / "meminfo-no-available"
        no_available.write_text("MemTotal: 16000000 kB\nMemFree: 100 kB\n")
        cases = {
            "missing": self.root / "does-not-exist",
            "malformed": malformed,
            "no_memavailable": no_available,
        }
        for name, path in cases.items():
            with self.subTest(case=name):
                launcher = _FakeLauncher()
                rows = self.run_probe(meminfo=path, launcher=launcher,
                                      run_id=f"test-mem-{name}")
                self.assertEqual(["error", "error"], [row["status"] for row in rows])
                for row in rows:
                    self.assertIn("MemAvailable", row["error"])
                    self.assertIn("fail closed", row["error"])
                self.assertEqual([], launcher.calls)
                stored = [r for r in list_bakeoffs(10, db_path=self.db)
                          if r["run_id"] == f"test-mem-{name}"]
                self.assertEqual(2, len(stored))
                self.assertTrue(all(r["status"] == "error" for r in stored))
                self.assertTrue(all(r["details"]["mem_available_bytes"] is None
                                     for r in stored))

    def test_partial_bench_failure_is_an_error_not_an_admission(self):
        """Positive rates with failed prompts: error row, no verdicts."""
        def partial(url, *, seed, timeout, **_kwargs):
            return {
                "url": url, "seed": seed,
                "results": [
                    {"name": "task-1", "kind": "issue"},
                    {"name": "task-2", "kind": "issue", "error": "URLError: timed out"},
                    {"name": "task-3", "kind": "edit", "error": "response without timings"},
                ],
                "summary": {
                    "all": {"prompts": 3, "failed": 2,
                            "prompt_tokens_per_second": 40.0,
                            "output_tokens_per_second": 8.0,
                            "wall_seconds": 12.5},
                    "edit": {},
                },
            }

        rows = self.run_probe(bench_fn=partial)
        self.assertEqual(["error", "error"], [row["status"] for row in rows])
        for row in rows:
            self.assertIn("incomplete", row["error"])
            # The measured rates are kept as diagnostics ...
            self.assertEqual(40.0, row["prompt_tokens_per_second"])
            self.assertEqual(8.0, row["output_tokens_per_second"])
        stored = list_bakeoffs(10, db_path=self.db)
        self.assertEqual(2, len(stored))
        for row in stored:
            self.assertEqual("error", row["status"])
            details = row["details"]
            # ... but no admission verdict is computed from a partial run.
            self.assertNotIn("verdicts", details)
            self.assertTrue(details["incomplete"])
            self.assertEqual([{"name": "task-2", "error": "URLError: timed out"},
                              {"name": "task-3", "error": "response without timings"}],
                             details["bench_errors"])
        # The servers still ran and were stopped.
        self.assertEqual(2, len(self.launcher.calls))
        self.assertTrue(all(handle.stopped for handle in self.launcher.handles))

    def test_bench_without_a_failure_count_is_an_error(self):
        def no_count(url, *, seed, timeout, **_kwargs):
            return {
                "url": url, "seed": seed,
                "summary": {"all": {"prompt_tokens_per_second": 40.0,
                                    "output_tokens_per_second": 8.0,
                                    "wall_seconds": 1.0},
                            "edit": {}},
            }

        rows = self.run_probe(bench_fn=no_count)
        self.assertEqual(["error", "error"], [row["status"] for row in rows])
        self.assertIn("failure count", rows[0]["error"])
        for row in list_bakeoffs(10, db_path=self.db):
            self.assertEqual("error", row["status"])
            self.assertNotIn("verdicts", row["details"])

    def test_server_handle_stop_raises_when_the_process_survives_kill(self):
        proc = _FakeProc()
        handle = probe.ServerHandle(proc)
        with self.assertRaises(probe.ServerCleanupError):
            handle.stop()
        self.assertEqual(1, proc.terminated)
        self.assertEqual(1, proc.killed)

    def test_start_isolated_server_raises_cleanup_error_when_process_survives(self):
        proc = _FakeProc()

        def fake_popen(argv, **_kwargs):
            return proc

        # A loopback port that is closed right now, so /health never answers.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        with self.assertRaises(probe.ServerCleanupError) as cm:
            probe.start_isolated_server(
                ["llama-server", "--port", str(port)],
                url=f"http://127.0.0.1:{port}", ready_timeout=0.05, popen=fake_popen)
        self.assertEqual(1, proc.terminated)
        self.assertEqual(1, proc.killed)
        # An unconfirmed cleanup is never marked as reaped (#1162).
        self.assertFalse(probe.server_reaped(cm.exception))

    def test_start_isolated_server_marks_exit_before_ready_as_reaped(self):
        """#1162: the plain RuntimeError is raised only after the (trivial)
        reap of the already-dead process, so it carries the reaped mark."""
        proc = _ControllableProc(exit_code=1)

        def fake_popen(argv, **_kwargs):
            return proc

        with self.assertRaises(RuntimeError) as cm:
            probe.start_isolated_server(
                ["llama-server"], url="http://127.0.0.1:1", popen=fake_popen)
        self.assertIn("before becoming ready", str(cm.exception))
        self.assertTrue(probe.server_reaped(cm.exception))
        # The process was already dead: nothing to terminate.
        self.assertEqual(0, proc.terminated)

    def test_start_isolated_server_marks_timeout_as_reaped(self):
        """#1162: the plain TimeoutError is raised only after the server was
        terminated and reaped, so it carries the reaped mark."""
        proc = _ControllableProc()

        def fake_popen(argv, **_kwargs):
            return proc

        with mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("refused")):
            with self.assertRaises(TimeoutError) as cm:
                probe.start_isolated_server(
                    ["llama-server"], url="http://127.0.0.1:1", ready_timeout=0.05,
                    popen=fake_popen)
        self.assertIn("did not answer", str(cm.exception))
        self.assertTrue(probe.server_reaped(cm.exception))
        self.assertEqual(1, proc.terminated)

    def test_unconfirmed_server_stop_aborts_the_run(self):
        class Launcher:
            def __init__(self) -> None:
                self.calls: list[tuple[list[str], str]] = []
                self.handles: list[_UnstoppableHandle] = []

            def __call__(self, argv, *, url):
                self.calls.append((list(argv), url))
                handle = _UnstoppableHandle()
                self.handles.append(handle)
                return handle

        launcher = Launcher()
        rows = self.run_probe(launcher=launcher)
        # The first model's server could not be confirmed dead: error row with
        # the cleanup diagnostics, and the second model is never launched.
        self.assertEqual(1, len(launcher.calls))
        self.assertEqual(1, launcher.handles[0].stop_calls)
        self.assertEqual(["error", "error"], [row["status"] for row in rows])
        self.assertIn("cleanup", rows[0]["error"])
        self.assertIn("not probed", rows[1]["error"])
        by_model = {row["model"]: row for row in list_bakeoffs(10, db_path=self.db)}
        self.assertTrue(by_model["a.gguf"]["details"]["cleanup_failed"])
        self.assertTrue(by_model["b.gguf"]["details"]["aborted"])

    def test_launcher_cleanup_failure_aborts_the_run(self):
        """start_isolated_server itself failing to reap: no further launch."""
        class CleanupFailLauncher:
            def __init__(self) -> None:
                self.calls: list[tuple[list[str], str]] = []

            def __call__(self, argv, *, url):
                self.calls.append((list(argv), url))
                raise probe.ServerCleanupError(
                    "llama-server that never became ready did not exit after kill")

        launcher = CleanupFailLauncher()
        rows = self.run_probe(launcher=launcher)
        self.assertEqual(1, len(launcher.calls))
        self.assertEqual(["error", "error"], [row["status"] for row in rows])
        self.assertIn("not probed", rows[1]["error"])

    # ---- interruption, halfway crash, rerun --------------------------------

    def test_interrupt_stops_the_server_and_keeps_already_written_rows(self):
        calls = {"n": 0}
        good = _fake_bench(40.0, 8.0)

        def interrupting(url, *, seed, timeout, **_kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt
            return good(url, seed=seed, timeout=timeout)

        with self.assertRaises(KeyboardInterrupt):
            self.run_probe(bench_fn=interrupting)
        # Both launched servers were stopped, and the first model's row survived.
        self.assertEqual(2, len(self.launcher.calls))
        self.assertTrue(all(handle.stopped for handle in self.launcher.handles))
        stored = list_bakeoffs(10, db_path=self.db)
        self.assertEqual(1, len(stored))
        self.assertEqual("a.gguf", stored[0]["model"])
        self.assertEqual("speed_only", stored[0]["status"])

    def test_interrupt_during_launch_reaps_the_server_and_propagates(self):
        """KeyboardInterrupt while the production launcher waits for /health:
        the launcher reaps the half-started server, the interrupt propagates,
        and the rows already written survive (#1162)."""
        model_c = self.models_dir / "c.gguf"
        model_c.write_bytes(b"c" * 1024)
        procs: list[_ControllableProc] = []

        def fake_popen(argv, **_kwargs):
            proc = _ControllableProc(pid=4000 + len(procs))
            procs.append(proc)
            return proc

        def launcher(argv, *, url):
            return probe.start_isolated_server(argv, url=url, popen=fake_popen)

        health_calls = {"n": 0}

        def fake_urlopen(*args, **kwargs):
            health_calls["n"] += 1
            if health_calls["n"] == 2:
                raise KeyboardInterrupt
            return _HealthResponse()

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with self.assertRaises(KeyboardInterrupt):
                self.run_probe(models=[self.model_a, self.model_b, model_c],
                               launcher=launcher)
        # Model a was probed and its server stopped; model b's server was
        # reaped by the launcher when the interrupt hit; model c never launched.
        self.assertEqual(2, len(procs))
        self.assertEqual(1, procs[0].terminated)
        self.assertEqual(1, procs[1].terminated)
        stored = list_bakeoffs(10, db_path=self.db)
        self.assertEqual(1, len(stored))
        self.assertEqual("a.gguf", stored[0]["model"])
        self.assertEqual("speed_only", stored[0]["status"])

    def test_probe_crash_aborts_the_run(self):
        """An exception escaping probe_model (here: the port picker) fails
        closed: the crashing model gets an error row and no further server is
        launched, because a server may still be alive."""
        model_c = self.models_dir / "c.gguf"
        model_c.write_bytes(b"c" * 1024)
        picks = {"n": 0}

        def flaky_picker():
            picks["n"] += 1
            if picks["n"] == 2:
                raise RuntimeError("no free port")
            return 8123

        rows = self.run_probe(models=[self.model_a, self.model_b, model_c],
                              port_picker=flaky_picker)
        self.assertEqual(["speed_only", "error", "error"],
                         [row["status"] for row in rows])
        self.assertIn("probe crashed", rows[1]["error"])
        self.assertIn("not probed", rows[2]["error"])
        # Only the first model was ever launched.
        self.assertEqual(1, len(self.launcher.calls))
        by_model = {row["model"]: row for row in list_bakeoffs(10, db_path=self.db)}
        self.assertTrue(by_model["c.gguf"]["details"]["aborted"])

    def test_launcher_failure_before_returning_a_handle_aborts_the_run(self):
        """#1162: an unmarked launcher exception before a handle means a
        server may still be alive - fail closed, no further launch, even when
        the launcher failed before spawning anything. (A launcher that reaped
        first marks its error; see the continuation tests below.)"""
        model_c = self.models_dir / "c.gguf"
        model_c.write_bytes(b"c" * 1024)

        class FlakyLauncher:
            def __init__(self, inner) -> None:
                self.inner = inner
                self.calls: list[tuple[list[str], str]] = []

            def __call__(self, argv, *, url):
                self.calls.append((list(argv), url))
                if len(self.calls) == 2:
                    raise RuntimeError("exec failed")
                return self.inner(argv, url=url)

        flaky = FlakyLauncher(self.launcher)
        rows = self.run_probe(models=[self.model_a, self.model_b, model_c],
                              launcher=flaky)
        self.assertEqual(["speed_only", "error", "error"],
                         [row["status"] for row in rows])
        self.assertIn("exec failed", rows[1]["error"])
        self.assertIn("before returning a handle", rows[1]["error"])
        # The run aborted: the third model was never launched.
        self.assertEqual(2, len(flaky.calls))
        self.assertIn("not probed", rows[2]["error"])
        by_model = {row["model"]: row for row in list_bakeoffs(10, db_path=self.db)}
        self.assertTrue(by_model["b.gguf"]["details"]["cleanup_failed"])
        self.assertTrue(by_model["c.gguf"]["details"]["aborted"])
        # Only the first server was actually started, and it was stopped.
        self.assertEqual(1, len(self.launcher.handles))
        self.assertTrue(self.launcher.handles[0].stopped)

    def test_launcher_that_spawns_then_raises_aborts_the_run(self):
        """#1162: a launcher that spawned a server and then raised without
        returning the handle must not let the run continue - the spawned server
        cannot be stopped through probe_model, so no further server may start."""
        model_c = self.models_dir / "c.gguf"
        model_c.write_bytes(b"c" * 1024)

        class LeakyLauncher:
            def __init__(self, inner) -> None:
                self.inner = inner
                self.calls = 0

            def __call__(self, argv, *, url):
                self.calls += 1
                handle = self.inner(argv, url=url)  # the server is now running
                if self.calls == 2:
                    raise RuntimeError("launcher crashed after spawning")
                return handle

        leaky = LeakyLauncher(self.launcher)
        rows = self.run_probe(models=[self.model_a, self.model_b, model_c],
                              launcher=leaky)
        self.assertEqual(["speed_only", "error", "error"],
                         [row["status"] for row in rows])
        self.assertIn("launcher crashed after spawning", rows[1]["error"])
        self.assertIn("before returning a handle", rows[1]["error"])
        # The run aborted: the third model was never launched.
        self.assertEqual(2, leaky.calls)
        self.assertIn("not probed", rows[2]["error"])
        by_model = {row["model"]: row for row in list_bakeoffs(10, db_path=self.db)}
        self.assertTrue(by_model["b.gguf"]["details"]["cleanup_failed"])
        self.assertTrue(by_model["c.gguf"]["details"]["aborted"])
        # Both servers were spawned; only the returned handle could be stopped.
        self.assertEqual(2, len(self.launcher.handles))
        self.assertTrue(self.launcher.handles[0].stopped)
        self.assertFalse(self.launcher.handles[1].stopped)

    def test_launcher_failure_on_one_model_does_not_stop_the_others(self):
        """#1162: a launch failure the launcher reaped before raising (marked
        error) is an ordinary per-model error - the third model is probed."""
        model_c = self.models_dir / "c.gguf"
        model_c.write_bytes(b"c" * 1024)

        class ReapingLauncher:
            """Fails the second launch, but only after confirming no server is
            left running (marks the error like start_isolated_server does)."""

            def __init__(self, inner) -> None:
                self.inner = inner
                self.calls: list[tuple[list[str], str]] = []

            def __call__(self, argv, *, url):
                self.calls.append((list(argv), url))
                if len(self.calls) == 2:
                    raise probe.mark_server_reaped(RuntimeError("exec failed"))
                return self.inner(argv, url=url)

        reaping = ReapingLauncher(self.launcher)
        rows = self.run_probe(models=[self.model_a, self.model_b, model_c],
                              launcher=reaping)
        self.assertEqual(["speed_only", "error", "speed_only"],
                         [row["status"] for row in rows])
        self.assertIn("exec failed", rows[1]["error"])
        self.assertNotIn("before returning a handle", rows[1]["error"])
        # The run continued: the third model was launched and probed.
        self.assertEqual(3, len(reaping.calls))
        by_model = {row["model"]: row for row in list_bakeoffs(10, db_path=self.db)}
        self.assertNotIn("cleanup_failed", by_model["b.gguf"]["details"])
        self.assertNotIn("aborted", by_model["c.gguf"]["details"])
        self.assertEqual("speed_only", by_model["c.gguf"]["status"])
        # Only the two servers that started exist, and both were stopped.
        self.assertEqual(2, len(self.launcher.handles))
        self.assertTrue(all(handle.stopped for handle in self.launcher.handles))

    def test_production_launcher_exit_before_ready_does_not_stop_the_others(self):
        """#1162: start_isolated_server's plain RuntimeError (server exited
        before becoming ready) is raised only after the process was reaped,
        so one broken GGUF must not abort the probe."""
        model_c = self.models_dir / "c.gguf"
        model_c.write_bytes(b"c" * 1024)
        procs: list[_ControllableProc] = []

        def fake_popen(argv, **_kwargs):
            # The second model's server exits immediately (broken GGUF).
            proc = _ControllableProc(exit_code=1 if len(procs) == 1 else None,
                                     pid=4000 + len(procs))
            procs.append(proc)
            return proc

        def launcher(argv, *, url):
            return probe.start_isolated_server(argv, url=url, popen=fake_popen)

        with mock.patch("urllib.request.urlopen", return_value=_HealthResponse()):
            rows = self.run_probe(models=[self.model_a, self.model_b, model_c],
                                 launcher=launcher)
        self.assertEqual(["speed_only", "error", "speed_only"],
                         [row["status"] for row in rows])
        self.assertIn("before becoming ready", rows[1]["error"])
        self.assertIsNone(rows[2]["error"])
        by_model = {row["model"]: row for row in list_bakeoffs(10, db_path=self.db)}
        self.assertNotIn("cleanup_failed", by_model["b.gguf"]["details"])
        self.assertNotIn("aborted", by_model["c.gguf"]["details"])
        # All three servers were launched; the two live ones were stopped and
        # the already-dead one needed no reap.
        self.assertEqual(3, len(procs))
        self.assertEqual(1, procs[0].terminated)
        self.assertEqual(0, procs[1].terminated)
        self.assertEqual(1, procs[2].terminated)

    def test_production_launcher_popen_failure_does_not_abort_the_run(self):
        """#1162: a server binary that cannot be executed (Popen raises)
        leaves no process behind, so every model gets its own error row - the
        run must not abort with 'not probed' rows."""
        def fake_popen(argv, **_kwargs):
            raise FileNotFoundError("no such file: llama-server")

        def launcher(argv, *, url):
            return probe.start_isolated_server(argv, url=url, popen=fake_popen)

        rows = self.run_probe(launcher=launcher)
        self.assertEqual(["error", "error"], [row["status"] for row in rows])
        for row in rows:
            self.assertIn("FileNotFoundError", row["error"])
            self.assertNotIn("not probed", row["error"])
        by_model = {row["model"]: row for row in list_bakeoffs(10, db_path=self.db)}
        for row in by_model.values():
            self.assertNotIn("cleanup_failed", row["details"])
            self.assertNotIn("aborted", row["details"])

    def test_production_launcher_timeout_after_reap_does_not_abort_the_run(self):
        """#1162: a slow-loading GGUF (health timeout) is reaped by
        start_isolated_server before its TimeoutError propagates, so every
        model gets its own error row - none may be 'not probed'."""
        procs: list[_ControllableProc] = []

        def fake_popen(argv, **_kwargs):
            proc = _ControllableProc(pid=4000 + len(procs))
            procs.append(proc)
            return proc

        def launcher(argv, *, url):
            return probe.start_isolated_server(argv, url=url, ready_timeout=0.05,
                                               popen=fake_popen)

        with mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("connection refused")):
            rows = self.run_probe(launcher=launcher)
        self.assertEqual(["error", "error"], [row["status"] for row in rows])
        for row in rows:
            self.assertIn("did not answer", row["error"])
            self.assertNotIn("not probed", row["error"])
        # Both models were launched (the run did not abort) and both servers
        # were reaped after the timeout.
        self.assertEqual(2, len(procs))
        self.assertTrue(all(proc.terminated == 1 for proc in procs))
        by_model = {row["model"]: row for row in list_bakeoffs(10, db_path=self.db)}
        for row in by_model.values():
            self.assertNotIn("cleanup_failed", row["details"])
            self.assertNotIn("aborted", row["details"])

    def test_running_twice_writes_two_complete_runs(self):
        self.run_probe(run_id="run-1")
        self.run_probe(run_id="run-2")
        stored = list_bakeoffs(10, db_path=self.db)
        self.assertEqual(4, len(stored))
        self.assertEqual({"run-1", "run-2"}, {row["run_id"] for row in stored})
        for row in stored:
            self.assertEqual("speed_only", row["status"])
        # Each run launched and stopped its own two servers.
        self.assertEqual(4, len(self.launcher.calls))
        self.assertTrue(all(handle.stopped for handle in self.launcher.handles))

    def test_rerun_after_an_aborted_run_probes_every_model(self):
        """An aborted run leaves no sticky state: a rerun probes every model."""
        class FailingLauncher:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, argv, *, url):
                self.calls += 1
                raise RuntimeError("exec failed")  # unmarked: fail closed

        rows = self.run_probe(launcher=FailingLauncher(), run_id="run-aborted")
        self.assertEqual(["error", "error"], [row["status"] for row in rows])
        self.assertIn("not probed", rows[1]["error"])

        rows = self.run_probe(run_id="run-rerun")
        self.assertEqual(["speed_only", "speed_only"],
                         [row["status"] for row in rows])
        stored = list_bakeoffs(10, db_path=self.db)
        self.assertEqual(4, len(stored))
        rerun = [row for row in stored if row["run_id"] == "run-rerun"]
        self.assertEqual(2, len(rerun))
        self.assertTrue(all(row["status"] == "speed_only" for row in rerun))


if __name__ == "__main__":
    unittest.main()
