"""SERVER_BIN: Nexus may point llama-server at an own llama.cpp build (#698).

`nexus-llama-model switch SERVER_BIN=...` accepts only the stock binary or an
executable inside the build directory (symlink-safe), keeps the rollback for a
binary that does not start, and `nexus-llama-start` uses it with a safe fallback.
`llama_model_switch server_bin=...` passes it through the operations registry.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from modules.operations_registry import LLAMA_MODEL_COMMAND, OperationsRegistry, OperationValidationError

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "nexus-llama-model.sh"
START = ROOT / "scripts" / "nexus-llama-start.sh"
BUILD = ROOT / "scripts" / "build-own-llama-cpp.sh"


class ServerBinScriptTests(unittest.TestCase):
    """The root script: SERVER_BIN validation, persistence, rollback."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        self.models = self.dir / "models"
        self.models.mkdir()
        (self.models / "base.gguf").write_text("base")
        self.build = self.dir / "llama-build"
        self.build.mkdir()
        self.own_server = self.build / "llama-server"
        self.own_server.write_text("#!/usr/bin/env bash\ntrue\n")
        self.own_server.chmod(0o755)
        (self.build / "notexec").write_text("x")
        (self.build / "notexec").chmod(0o644)
        self.stock = self.dir / "usr-local-bin" / "llama-server"
        self.stock.parent.mkdir()
        self.stock.write_text("#!/usr/bin/env bash\ntrue\n")
        self.stock.chmod(0o755)
        # symlinks must not smuggle a binary from outside into the build dir
        self.outside = self.dir / "outside"
        self.outside.mkdir()
        (self.outside / "evil").write_text("#!/usr/bin/env bash\ntrue\n")
        (self.outside / "evil").chmod(0o755)
        (self.build / "link-file").symlink_to(self.outside / "evil")
        (self.build / "link-dir").symlink_to(self.outside)
        self.conf = self.dir / "llama.env"
        self.conf.write_text("MODEL_DIR=%s\nMODEL=base.gguf\nCTX=16384\nTHREADS=2\nPARALLEL=1\nPORT=8080\n" % self.models)
        self.calls = self.dir / "calls.log"
        self._fake("systemctl", f'echo "systemctl $*" >> {self.calls}')
        self._fake("logger", "true")
        self._fake("curl", self._curl_script())

    def _fake(self, name, body):
        path = self.bin / name
        path.write_text("#!/usr/bin/env bash\n" + body + "\n")
        path.chmod(0o755)

    def _curl_script(self):
        return (
            f'echo "curl $*" >> {self.calls}\n'
            'case "$*" in\n'
            '  */health*) [[ -z "$FAKE_UNHEALTHY" ]];;\n'
            'esac'
        )

    def _run(self, *args, **env):
        full = {
            **os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}",
            "NEXUS_LLAMA_CONF": str(self.conf), "NEXUS_LLAMA_MODEL_DIR": str(self.models),
            "NEXUS_LLAMA_BUILD_DIR": str(self.build), "NEXUS_LLAMA_STOCK_BIN": str(self.stock),
            "NEXUS_LLAMA_HEALTH_WAIT": "2", "NEXUS_LLAMA_SPARE_BYTES": "0", **env,
        }
        return subprocess.run(["bash", str(SCRIPT), *args], env=full, capture_output=True, text=True)

    def test_switch_to_an_own_build_binary_is_persisted(self):
        result = self._run("switch", f"SERVER_BIN={self.own_server}")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"SERVER_BIN={self.own_server}", self.conf.read_text())
        self.assertIn("systemctl restart llama-server", self.calls.read_text())

    def test_switch_to_the_stock_binary_and_back_to_empty(self):
        self.assertEqual(self._run("switch", f"SERVER_BIN={self.stock}").returncode, 0)
        self.assertIn(f"SERVER_BIN={self.stock}", self.conf.read_text())
        result = self._run("switch", "SERVER_BIN=")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("SERVER_BIN", self.conf.read_text())

    def test_switch_refuses_binaries_outside_the_allowed_paths(self):
        for pair in (
            "SERVER_BIN=relative/llama-server",
            "SERVER_BIN=/etc/../bin/true",
            f"SERVER_BIN={self.outside}/evil",
            f"SERVER_BIN={self.build}/missing",
            f"SERVER_BIN={self.build}/notexec",
            f"SERVER_BIN={self.build}/link-file",
            f"SERVER_BIN={self.build}/link-dir/evil",
        ):
            result = self._run("switch", pair)
            self.assertEqual(result.returncode, 2, pair)
            self.assertIn("SERVER_BIN", result.stderr, pair)
        self.assertNotIn("restart", self.calls.read_text() if self.calls.exists() else "")

    def test_a_binary_that_does_not_start_is_rolled_back(self):
        self.assertEqual(self._run("switch", f"SERVER_BIN={self.own_server}").returncode, 0)
        before = self.conf.read_text()
        restarts_before = self.calls.read_text().count("systemctl restart llama-server")
        result = self._run("switch", "CTX=8192", FAKE_UNHEALTHY="1")
        self.assertEqual(result.returncode, 4)
        self.assertEqual(self.conf.read_text(), before)
        # one restart for the failed switch, one for the rollback
        self.assertEqual(self.calls.read_text().count("systemctl restart llama-server"),
                         restarts_before + 2)
        # the own binary survives a rollback of an unrelated switch
        self.assertIn(f"SERVER_BIN={self.own_server}", self.conf.read_text())


class ServerBinStartTests(unittest.TestCase):
    """nexus-llama-start execs a valid SERVER_BIN and ignores an invalid one."""

    def _fake_server(self, path: Path):
        path.write_text('#!/usr/bin/env bash\necho "EXEC $(readlink -f "$0") $*"\n')
        path.chmod(0o755)

    def _start(self, conf_text, **env):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            build = tmp / "llama-build"
            build.mkdir()
            own = build / "llama-server"
            self._fake_server(own)
            stock = tmp / "stock-llama-server"
            self._fake_server(stock)
            envbin = tmp / "env-llama-server"
            self._fake_server(envbin)
            models = tmp / "m"
            models.mkdir()
            (models / "a.gguf").write_text("x")
            conf = tmp / "llama.env"
            conf.write_text(conf_text.format(models=models, build=build, stock=stock))
            out = subprocess.run(
                ["bash", str(START)], capture_output=True, text=True,
                env={**os.environ, "NEXUS_LLAMA_CONF": str(conf),
                     "NEXUS_LLAMA_BUILD_DIR": str(build), "NEXUS_LLAMA_STOCK_BIN": str(stock),
                     "LLAMA_SERVER_BIN": str(envbin), **env})
            return out, own, stock, envbin

    def test_a_valid_server_bin_from_the_conf_is_execed(self):
        out, own, _, _ = self._start("MODEL_DIR={models}\nMODEL=a.gguf\nSERVER_BIN={build}/llama-server\n")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(f"EXEC {own} ", out.stdout)
        self.assertIn(f"--model ", out.stdout)

    def test_the_stock_binary_is_accepted_as_server_bin(self):
        out, _, stock, _ = self._start("MODEL_DIR={models}\nMODEL=a.gguf\nSERVER_BIN={stock}\n")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(f"EXEC {stock} ", out.stdout)

    def test_an_invalid_server_bin_falls_back_to_the_env_binary(self):
        for bad in ("/bin/true", "{build}/missing", "relative"):
            out, _, _, envbin = self._start(
                "MODEL_DIR={models}\nMODEL=a.gguf\nSERVER_BIN=" + bad + "\n")
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(f"EXEC {envbin} ", out.stdout, bad)
            self.assertIn("ignoring invalid SERVER_BIN", out.stderr, bad)

    def test_without_server_bin_the_env_binary_is_used(self):
        out, _, _, envbin = self._start("MODEL_DIR={models}\nMODEL=a.gguf\n")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(f"EXEC {envbin} ", out.stdout)


class ServerBinOperationTests(unittest.TestCase):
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

    def test_server_bin_is_passed_through_as_SERVER_BIN(self):
        self.registry.execute("llama_model_switch",
                              {"server_bin": "/var/lib/nexus/llama-build/build/bin/llama-server"})
        self.assertEqual(self.runner.call_args.args[0],
                         [*LLAMA_MODEL_COMMAND, "switch",
                          "SERVER_BIN=/var/lib/nexus/llama-build/build/bin/llama-server"])

    def test_empty_server_bin_switches_back_to_stock(self):
        self.registry.execute("llama_model_switch", {"server_bin": ""})
        self.assertEqual(self.runner.call_args.args[0], [*LLAMA_MODEL_COMMAND, "switch", "SERVER_BIN="])

    def test_bad_server_bin_values_never_reach_the_script(self):
        for value in ("relative/path", "/tmp/x;rm -rf /", "/tmp/a b", "..", "/tmp/$(id)"):
            with self.assertRaises(OperationValidationError, msg=value):
                self.registry.execute("llama_model_switch", {"server_bin": value})
        self.runner.assert_not_called()


class BuildOwnLlamaCppTests(unittest.TestCase):
    """The build helper: disk floor and argument checks (no real build in tests)."""

    def _run(self, *args, **env):
        full = {**os.environ, **env}
        return subprocess.run(["bash", str(BUILD), *args], env=full, capture_output=True, text=True)

    def test_check_reports_disk_and_a_missing_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run("check", NEXUS_LLAMA_BUILD_DIR=tmp,
                               NEXUS_LLAMA_BUILD_MIN_FREE_BYTES="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("free_bytes=", result.stdout)
        self.assertIn("binary=missing", result.stdout)

    def test_check_refuses_below_the_disk_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run("check", NEXUS_LLAMA_BUILD_DIR=tmp,
                               NEXUS_LLAMA_BUILD_MIN_FREE_BYTES="1000000000000000000")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not enough disk space", result.stderr)

    def test_build_needs_a_pinned_tag(self):
        for env in ({}, {"LLAMA_CPP_TAG": "../evil"}, {"LLAMA_CPP_TAG": "a b"}):
            with tempfile.TemporaryDirectory() as tmp:
                result = self._run("build", NEXUS_LLAMA_BUILD_DIR=tmp, **env)
            self.assertEqual(result.returncode, 2, env)
            self.assertIn("LLAMA_CPP_TAG", result.stderr)


if __name__ == "__main__":
    unittest.main()
