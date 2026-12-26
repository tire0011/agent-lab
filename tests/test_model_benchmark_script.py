"""scripts/model-benchmark.sh: an option is never taken for a branch, and a
download never fills the disk (2026-12-24: --help started all 17 candidates)."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "model-benchmark.sh"


def _tool(directory: Path, name: str, body: str) -> None:
    path = directory / name
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)


class ModelBenchmarkScriptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out, tools = self.root / "out", self.root / "bin"
        tools.mkdir()
        # No real server, service or network: curl -I reports 5000 MiB, a
        # call to the server port fails (port free).
        _tool(tools, "curl", 'case "$*" in *huggingface*) echo "content-length: 5242880000";; *) exit 7;; esac')
        _tool(tools, "df", 'echo header; echo "/dev/root 9 9 5500 9% /"')
        for name in ("sudo", "systemctl", "llama-server", "runuser", "pkill"):
            _tool(tools, name, "exit 0")
        self.env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "OUT_DIR": str(self.out),
                    "LOCAL_MODEL_PATH": str(self.root / "live"), "CANDIDATES": "big|org/repo|big.gguf"}

    def _run(self, *args):
        return subprocess.run(["bash", str(SCRIPT), *args], env=self.env, capture_output=True,
                              text=True, timeout=60)

    def test_help_and_unknown_options_start_nothing(self):
        for option, code in (("--help", 0), ("-h", 0), ("--list", 2)):
            result = self._run(option)
            self.assertEqual(result.returncode, code, option)
            self.assertIn("usage:", result.stdout + result.stderr)
            self.assertFalse(self.out.exists(), option)

    def test_a_model_that_does_not_fit_is_skipped_and_leftovers_are_removed(self):
        models = self.out / "models"
        models.mkdir(parents=True)
        (models / "old.gguf.downloading").write_bytes(b"x")
        result = self._run("main")
        self.assertIn("skipped: 5000 MiB do not fit", result.stdout)
        self.assertEqual(list(models.iterdir()), [])

    def test_extra_server_flags_are_passed_to_llama_server(self):
        """A candidate's optional 4th field reaches the llama-server command line."""
        args_file = self.root / "llama_args.txt"
        tools = self.root / "bin"
        _tool(tools, "llama-server", f'echo "$@" >> "{args_file}"; exit 0')
        live = self.root / "live"
        live.mkdir(exist_ok=True)
        (live / "model.gguf").write_bytes(b"x")
        self.env["CANDIDATES"] = (
            'test-model|org/repo|model.gguf|--chat-template-kwargs={"enable_thinking":false}'
        )
        result = self._run("main")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = args_file.read_text()
        self.assertIn('--chat-template-kwargs={"enable_thinking":false}', args)


class QwenComparisonTests(unittest.TestCase):
    def enterContext(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def setUp(self):
        import json
        from unittest.mock import patch
        from scripts import qwen_ab as ab

        self.ab = ab
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        _tool(self.root, "python3", 'printf "%s" "$3"')
        self.enterContext(patch.dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}",
                                     OUT_DIR=tmp.name))
        self.specs = subprocess.check_output(["bash", SCRIPT, "--qwen-ab"], text=True)
        self.launch = self.enterContext(patch.object(ab.subprocess, "Popen"))
        self.server = self.launch.return_value
        self.server.poll.return_value = None
        self.enterContext(patch.object(ab.socket, "socket"))
        response = self.enterContext(patch.object(ab.urllib.request, "urlopen"))
        response.return_value.__enter__.return_value.read.side_effect = lambda: json.dumps(
            {"data": [{"id": self.model()}]})
        self.run_probe = self.enterContext(patch.object(ab.subprocess, "run", side_effect=self.probe))
        self.failure = None

    def model(self):
        return Path(self.launch.call_args.args[0][2]).name

    def probe(self, args, env, **kwargs):
        import json
        source = env["BENCHMARK_SOURCE_ID"]
        candidate = "qwen3.5" in source
        if "--label" in args:
            self.assertEqual(args[-1], source)
            rate = 8 if candidate else 4
            results = [dict(name=str(i), output_tokens_per_second=rate) for i in range(5)]
            if candidate and self.failure == "partial":
                results[-1]["output_tokens_per_second"] = None
            return subprocess.CompletedProcess(args, 0, json.dumps(dict(
                label=source, results=results, summary={"all": dict(
                    failed=0, prompts=5, output_tokens_per_second=rate)})))
        if candidate and self.failure == "interrupt":
            raise KeyboardInterrupt
        if candidate and self.failure == "crash":
            self.server.poll.return_value = -9
        lines = ["live results (json)"]
        drop = candidate and self.failure == "drop"
        for case in self.ab.CASES:
            ok = not (drop and case == "question")
            lines.append(json.dumps(dict(source_id=source, model=self.model(), scenario=case,
                                         provider="local", action="answer", verdict=ok, outcome="passed" if ok else "failed")))
        return subprocess.CompletedProcess(args, int(drop), "\n".join(lines))

    def test_builtin_pair_and_repeat(self):
        import json
        sources = set()
        for failure in (None, "drop"):
            self.failure = failure
            self.ab.main(self.root, self.specs)
            command = self.launch.call_args.args[0]
            self.assertEqual(command[-2:], ["--chat-template-kwargs", '{"enable_thinking":false}'])
            self.assertEqual(self.model(), "Qwen3.5-4B-Q4_K_M.gguf")
        summaries = [json.loads(p.read_text()) for p in self.root.glob("*/summary.json")]
        self.assertEqual(len(summaries), 2)
        for summary in summaries:
            a, b = summary["results"]
            sources.update([a["source_id"], b["source_id"]])
            self.assertEqual([a["tokens_per_second"], b["tokens_per_second"]], [4, 8])
            self.assertEqual(summary["eligible"], b["pass_rate"] == 1)
        self.assertEqual(len(sources), 4)
        self.assertEqual({s["results"][1]["pass_rate"] for s in summaries}, {1, .75})
        self.assertEqual(self.server.terminate.call_count, 4)

    def test_no_decision_after_failure(self):
        for failure in ("partial", "interrupt", "crash"):
            self.failure = failure
            with self.assertRaises((ValueError, KeyboardInterrupt)):
                self.ab.main(self.root, self.specs)
            self.assertFalse(list(self.root.glob("*/summary.json")))
        self.assertEqual(self.server.wait.call_count, 6)


if __name__ == "__main__":
    unittest.main()
