"""Issue #1160: speed-admission probe for downloaded GGUF models.

Covers the pure :func:`modules.speed_admission.admission_verdict` (thresholds
and the affordable == needed boundary) and ``scripts/speed_admission_probe.py``
with a fake server launcher and a fake bench: one ``speed_only`` row per model,
``skipped_memory`` without ever launching, the server always stopped (also when
the bench raises), and the live port 8080 / ``nexus-llama-model`` never used.
No real server is started.
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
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

    def run_probe(self, models=None, bench_fn=None, meminfo=None,
                 port_picker=lambda: 8123, **kwargs):
        return probe.run_probe(
            models if models is not None else [self.model_a, self.model_b],
            db_path=self.db, conf_path=self.conf,
            meminfo_path=meminfo or self.meminfo,
            server_bin="llama-server", launcher=self.launcher,
            bench_fn=bench_fn or _fake_bench(40.0, 8.0),
            port_picker=port_picker,
            draft=DRAFT, replay=REPLAY,
            run_id="test-run", created_at="2026-01-01T00:00:00+00:00",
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


if __name__ == "__main__":
    unittest.main()
