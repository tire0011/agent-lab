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


if __name__ == "__main__":
    unittest.main()
