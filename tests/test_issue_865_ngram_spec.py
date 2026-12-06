"""Draftless n-gram speculative decoding via SPEC_TYPE in llama.env (#865)."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from modules.operations_registry import LLAMA_MODEL_COMMAND, OperationsRegistry

ROOT = Path(__file__).resolve().parents[1]
START = ROOT / "scripts" / "nexus-llama-start.sh"
MODEL_SCRIPT = ROOT / "scripts" / "nexus-llama-model.sh"

BASE_CONF = "MODEL_DIR={models}\nMODEL=a.gguf\nCTX=16384\nTHREADS=2\nPARALLEL=1\nPORT=8080\n"


def start_args(conf_text: str, extra_files: dict[str, str] | None = None):
    """Run nexus-llama-start.sh with a fake llama-server that echoes its args."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        models = tmp_path / "m"
        models.mkdir()
        (models / "a.gguf").write_text("main")
        for name, content in (extra_files or {}).items():
            (models / name).write_text(content)
        conf = tmp_path / "llama.env"
        conf.write_text(conf_text.format(models=models))
        fake = tmp_path / "llama-server"
        fake.write_text('#!/usr/bin/env bash\necho "$@"\n')
        fake.chmod(0o755)
        out = subprocess.run(["bash", str(START)], capture_output=True, text=True,
                             env={**os.environ, "NEXUS_LLAMA_CONF": str(conf),
                                  "LLAMA_SERVER_BIN": str(fake)})
    assert out.returncode == 0, out.stderr
    return shlex.split(out.stdout), out.stderr


class LlamaStartSpecTypeTests(unittest.TestCase):
    def test_default_has_no_spec_flags(self):
        args, _ = start_args(BASE_CONF)
        self.assertNotIn("--spec-type", args)
        for flag in ("--spec-draft-n-max", "--spec-draft-n-min", "--spec-ngram-mod-n-min",
                     "--spec-ngram-simple-size-n"):
            self.assertNotIn(flag, args)

    def test_spec_keys_without_spec_type_stay_off(self):
        args, _ = start_args(BASE_CONF + "SPEC_DRAFT_N_MAX=8\nSPEC_NGRAM_MOD_N_MATCH=24\n")
        self.assertNotIn("--spec-type", args)
        self.assertNotIn("--spec-draft-n-max", args)

    def test_empty_spec_type_is_off(self):
        args, _ = start_args(BASE_CONF + "SPEC_TYPE=\n")
        self.assertNotIn("--spec-type", args)

    def test_ngram_simple_adds_spec_type_with_default_draft_n(self):
        args, _ = start_args(BASE_CONF + "SPEC_TYPE=ngram-simple\n")
        i = args.index("--spec-type")
        self.assertEqual(args[i:i + 5],
                         ["--spec-type", "ngram-simple", "--spec-draft-n-max", "16", "--spec-draft-n-min"])
        self.assertEqual(args[i + 5], "4")
        # unset n-gram keys are left to llama-server's own defaults
        self.assertNotIn("--spec-ngram-simple-size-n", args)
        self.assertNotIn("--spec-ngram-mod-n-min", args)

    def test_ngram_mod_keys_are_passed_through(self):
        args, _ = start_args(BASE_CONF + "SPEC_TYPE=ngram-mod\nSPEC_NGRAM_MOD_N_MIN=8\n"
                                          "SPEC_NGRAM_MOD_N_MAX=32\nSPEC_NGRAM_MOD_N_MATCH=16\n")
        self.assertEqual(args[args.index("--spec-ngram-mod-n-min") + 1], "8")
        self.assertEqual(args[args.index("--spec-ngram-mod-n-max") + 1], "32")
        self.assertEqual(args[args.index("--spec-ngram-mod-n-match") + 1], "16")

    def test_ngram_simple_size_keys_are_passed_through(self):
        args, _ = start_args(BASE_CONF + "SPEC_TYPE=ngram-simple\nSPEC_NGRAM_SIMPLE_SIZE_N=12\n"
                                          "SPEC_NGRAM_SIMPLE_SIZE_M=48\nSPEC_NGRAM_SIMPLE_MIN_HITS=2\n")
        self.assertEqual(args[args.index("--spec-ngram-simple-size-n") + 1], "12")
        self.assertEqual(args[args.index("--spec-ngram-simple-size-m") + 1], "48")
        self.assertEqual(args[args.index("--spec-ngram-simple-min-hits") + 1], "2")

    def test_custom_spec_draft_n_max_min(self):
        args, _ = start_args(BASE_CONF + "SPEC_TYPE=ngram-simple\nSPEC_DRAFT_N_MAX=8\nSPEC_DRAFT_N_MIN=2\n")
        self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "8")
        self.assertEqual(args[args.index("--spec-draft-n-min") + 1], "2")

    def test_spec_type_takes_precedence_over_draft_model(self):
        args, err = start_args(BASE_CONF + "DRAFT_MODEL=d.gguf\nSPEC_TYPE=ngram-simple\n",
                               extra_files={"d.gguf": "draft"})
        self.assertNotIn("--model-draft", args)
        self.assertIn("ignoring DRAFT_MODEL", err)

    def test_draft_spec_type_still_loads_the_draft_file(self):
        args, _ = start_args(BASE_CONF + "DRAFT_MODEL=d.gguf\nSPEC_TYPE=draft-simple\n",
                             extra_files={"d.gguf": "draft"})
        self.assertIn("--model-draft", args)
        self.assertEqual(args[args.index("--spec-type") + 1], "draft-simple")

    def test_draft_model_without_spec_type_uses_the_renamed_flags(self):
        # this llama.cpp build removed --draft-max/--draft-min (hard error);
        # the renamed flags are --spec-draft-n-max/--spec-draft-n-min
        args, _ = start_args(BASE_CONF + "DRAFT_MODEL=d.gguf\nDRAFT_MAX=8\nDRAFT_MIN=2\n",
                             extra_files={"d.gguf": "draft"})
        i = args.index("--model-draft")
        self.assertEqual(args[i:i + 6], ["--model-draft", args[i + 1],
                                         "--spec-draft-n-max", "8", "--spec-draft-n-min", "2"])
        self.assertNotIn("--draft-max", args)
        self.assertNotIn("--draft-min", args)

    def test_a_missing_draft_file_still_gives_no_flag(self):
        args, err = start_args(BASE_CONF + "DRAFT_MODEL=missing.gguf\n")
        self.assertNotIn("--model-draft", args)
        self.assertIn("not found", err)


class _ModelScriptHarness(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        self.models = self.dir / "models"
        self.models.mkdir()
        (self.models / "base.gguf").write_text("base")
        self.conf = self.dir / "llama.env"
        self.conf.write_text(BASE_CONF.format(models=self.models))
        self.calls = self.dir / "calls.log"
        self._fake("systemctl", f'echo "systemctl $*" >> {self.calls}\n'
                                f'if [[ "$1" == show ]]; then echo {os.getpid()}; fi')
        self._fake("logger", "true")
        self._fake("curl", (
            f'echo "curl $*" >> {self.calls}\n'
            'case "$*" in\n'
            '  */health*) [[ -z "$FAKE_UNHEALTHY" ]];;\n'
            'esac'
        ))

    def _fake(self, name, body):
        path = self.bin / name
        path.write_text("#!/usr/bin/env bash\n" + body + "\n")
        path.chmod(0o755)

    def _run(self, *args, **env):
        full = {
            **os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}",
            "NEXUS_LLAMA_CONF": str(self.conf), "NEXUS_LLAMA_MODEL_DIR": str(self.models),
            "NEXUS_LLAMA_HEALTH_WAIT": "2", "NEXUS_LLAMA_STOCK_BIN": sys.executable, **env,
        }
        return subprocess.run(["bash", str(MODEL_SCRIPT), *args], env=full,
                              capture_output=True, text=True)


class LlamaModelSwitchSpecTests(_ModelScriptHarness):
    def test_switch_spec_type_persists_and_keeps_other_keys(self):
        result = self._run("switch", "SPEC_TYPE=ngram-simple")
        self.assertEqual(result.returncode, 0, result.stderr)
        conf = self.conf.read_text()
        self.assertIn("SPEC_TYPE=ngram-simple", conf)
        self.assertIn("CTX=16384", conf)
        self.assertIn("systemctl restart llama-server", self.calls.read_text())

    def test_switch_passes_all_spec_keys_through(self):
        result = self._run("switch", "SPEC_TYPE=ngram-mod", "SPEC_NGRAM_MOD_N_MATCH=24",
                           "SPEC_DRAFT_N_MAX=16")
        self.assertEqual(result.returncode, 0, result.stderr)
        conf = self.conf.read_text()
        self.assertIn("SPEC_TYPE=ngram-mod", conf)
        self.assertIn("SPEC_NGRAM_MOD_N_MATCH=24", conf)
        self.assertIn("SPEC_DRAFT_N_MAX=16", conf)

    def test_an_empty_spec_type_removes_the_key(self):
        self.assertEqual(self._run("switch", "SPEC_TYPE=ngram-simple").returncode, 0)
        result = self._run("switch", "SPEC_TYPE=")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("SPEC_TYPE", self.conf.read_text())

    def test_an_existing_spec_type_survives_an_unrelated_switch(self):
        self.assertEqual(self._run("switch", "SPEC_TYPE=ngram-simple").returncode, 0)
        self.assertEqual(self._run("switch", "CTX=8192").returncode, 0)
        self.assertIn("SPEC_TYPE=ngram-simple", self.conf.read_text())
        self.assertIn("CTX=8192", self.conf.read_text())

    def test_switch_refuses_a_bad_spec_type_or_numbers(self):
        for pair in ("SPEC_TYPE=bogus", "SPEC_TYPE=ngram-simple;rm", "SPEC_TYPE=",
                     "SPEC_DRAFT_N_MAX=0", "SPEC_DRAFT_N_MAX=65", "SPEC_NGRAM_MOD_N_MATCH=x",
                     "SPEC_NGRAM_SIMPLE_SIZE_M=9999"):
            if pair == "SPEC_TYPE=":
                continue  # empty is the documented way to switch it off
            result = self._run("switch", pair)
            self.assertEqual(result.returncode, 2, pair)
            self.assertIn("refused", result.stderr)
        self.assertNotIn("restart", self.calls.read_text() if self.calls.exists() else "")

    def test_switch_accepts_a_comma_separated_spec_type(self):
        result = self._run("switch", "SPEC_TYPE=ngram-simple,ngram-mod")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SPEC_TYPE=ngram-simple,ngram-mod", self.conf.read_text())


class LlamaModelSwitchSpecOperationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runner = Mock(return_value=subprocess.CompletedProcess([], 0, stdout="ok\n", stderr=""))
        self.registry = OperationsRegistry(
            experiment_service=SimpleNamespace(), db_path=str(Path(tmp.name) / "agent.db"),
            repo_root=tmp.name, subprocess_runner=self.runner,
            github_work_tracking_factory=lambda **_kwargs: SimpleNamespace(),
        )
        self.addCleanup(self.registry.close)

    def test_spec_type_is_mapped_to_the_conf_key(self):
        self.registry.execute("llama_model_switch", {"spec_type": "ngram-simple",
                                                    "spec_ngram_mod_n_match": 24})
        self.assertEqual(self.runner.call_args.args[0],
                         [*LLAMA_MODEL_COMMAND, "switch", "SPEC_TYPE=ngram-simple",
                          "SPEC_NGRAM_MOD_N_MATCH=24"])

    def test_an_empty_spec_type_switches_it_off(self):
        self.registry.execute("llama_model_switch", {"spec_type": ""})
        self.assertEqual(self.runner.call_args.args[0],
                         [*LLAMA_MODEL_COMMAND, "switch", "SPEC_TYPE="])

    def test_unknown_keys_are_still_refused(self):
        from modules.operations_registry import OperationValidationError
        with self.assertRaises(OperationValidationError):
            self.registry.execute("llama_model_switch", {"spec_typ": "ngram-simple"})
        self.runner.assert_not_called()


if __name__ == "__main__":
    unittest.main()
