"""SERVER_BIN: Nexus may point llama-server at an own llama.cpp build (#698).

`nexus-llama-model switch SERVER_BIN=...` accepts only the stock binary or an
executable inside the build directory (symlink-safe), keeps the rollback for a
binary that does not start, and `nexus-llama-start` rejects invalid explicit selections.
`llama_model_switch server_bin=...` passes it through the operations registry.
"""

from __future__ import annotations

import fcntl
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
        self.running = self.dir / "running"
        self._fake("systemctl", f"""
echo "systemctl $*" >> {self.calls}
if [[ "$1" == show ]]; then
    echo 123
    exit 0
fi
binary=$(sed -n 's/^SERVER_BIN=//p' {self.conf} 2>/dev/null)
binary=${{binary:-{self.stock}}}
if grep -qx 'CTX=8192' {self.conf}; then
    case "${{FAKE_FAILURE:-}}" in
        restart) exit 1 ;;
        wrong_binary) binary={self.stock} ;;
        disappear) rm -f -- "$binary"; binary={self.stock} ;;
        term|kill)
            parent=$(ps -o ppid= -p "$PPID" | tr -d ' ')
            if [[ "$FAKE_FAILURE" == term ]]; then kill -TERM "$parent"; else kill -KILL "$parent"; fi
            exit 1 ;;
    esac
fi
printf '%s' "$binary" > {self.running}
""")
        self._fake("stat", f"""
if [[ "${{@: -1}}" == /proc/123/exe ]]; then
    set -- -Lc '%d:%i' -- "$(cat {self.running})"
fi
exec /usr/bin/stat "$@"
""")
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
            f'  */health*) if grep -qx "CTX=8192" {self.conf}; then\n'
            '    case "$FAKE_FAILURE" in\n'
            '      health) exit 22 ;;\n'
            '      stall) while [[ "$1" != --max-time ]]; do shift; done; sleep "$2"; exit 28 ;;\n'
            f'      health_term) if [[ ! -f {self.dir}/term-marker ]]; then\n'
            f'        touch {self.dir}/term-marker; kill -TERM "$PPID"\n'
            '      fi; exit 28 ;;\n'
            '    esac\n'
            '  fi ;;\n'
            'esac'
        )

    def _run(self, *args, **env):
        full = {
            **os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}",
            "NEXUS_LLAMA_CONF": str(self.conf), "NEXUS_LLAMA_MODEL_DIR": str(self.models),
            "NEXUS_LLAMA_BUILD_DIR": str(self.build), "NEXUS_LLAMA_STOCK_BIN": str(self.stock),
            "NEXUS_LLAMA_HEALTH_WAIT": "2", "NEXUS_LLAMA_SPARE_BYTES": "0", **env,
        }
        return subprocess.run(["bash", str(SCRIPT), *args], env=full, capture_output=True,
                              text=True, timeout=15)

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
        result = self._run("switch", "CTX=8192", FAKE_FAILURE="health")
        self.assertEqual(result.returncode, 4)
        self.assertEqual(self.conf.read_text(), before)
        # one restart for the failed switch, one for the rollback
        self.assertEqual(self.calls.read_text().count("systemctl restart llama-server"),
                         restarts_before + 2)
        # the own binary survives a rollback of an unrelated switch
        self.assertIn(f"SERVER_BIN={self.own_server}", self.conf.read_text())

    def test_restart_failure_timeout_and_wrong_binary_roll_back(self):
        before = self.conf.read_bytes()
        for failure in ("restart", "stall", "wrong_binary", "term", "disappear"):
            with self.subTest(failure=failure):
                result = self._run("switch", "CTX=8192", f"SERVER_BIN={self.own_server}",
                                   FAKE_FAILURE=failure)
                self.assertEqual(result.returncode, 4, result.stderr)
                self.assertIn("verified healthy", result.stderr)
                self.assertEqual(self.conf.read_bytes(), before)
                self.assertEqual(self.running.read_text(), str(self.stock))
                self.assertFalse(Path(f"{self.conf}.pending").exists())

    def test_sigterm_during_health_wait_rolls_back(self):
        before = self.conf.read_bytes()
        result = self._run("switch", "CTX=8192", f"SERVER_BIN={self.own_server}",
                           FAKE_FAILURE="health_term")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertIn("verified healthy", result.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertFalse(Path(f"{self.conf}.pending").exists())
        self.assertEqual(self.running.read_text(), str(self.stock))

    def test_switching_twice_to_the_same_binary_is_idempotent(self):
        self.assertEqual(self._run("switch", f"SERVER_BIN={self.own_server}").returncode, 0)
        self.assertEqual(self._run("switch", f"SERVER_BIN={self.own_server}").returncode, 0)
        lines = [line for line in self.conf.read_text().splitlines()
                 if line.startswith("SERVER_BIN=")]
        self.assertEqual(lines, [f"SERVER_BIN={self.own_server}"])

    def test_rollback_incomplete_when_the_previous_binary_vanished(self):
        self.assertEqual(self._run("switch", f"SERVER_BIN={self.own_server}").returncode, 0)
        before = self.conf.read_bytes()
        # the fake deletes the selected binary during the failed switch, so the
        # rollback cannot verify recovery: it must report that, keep the journal
        result = self._run("switch", "CTX=8192", f"SERVER_BIN={self.own_server}",
                           FAKE_FAILURE="disappear")
        self.assertEqual(result.returncode, 5, result.stderr)
        self.assertIn("rollback incomplete", result.stderr)
        self.assertNotIn("verified healthy", result.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertTrue(Path(f"{self.conf}.pending").exists())
        # with the binary back, the next switch finishes the interrupted
        # rollback first and the requested switch succeeds afterwards
        self.own_server.write_text("#!/usr/bin/env bash\ntrue\n")
        self.own_server.chmod(0o755)
        self.assertEqual(self._run("switch", "CTX=2048").returncode, 4)
        self.assertFalse(Path(f"{self.conf}.pending").exists())
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertEqual(self._run("switch", "CTX=2048").returncode, 0)

    def test_newline_in_an_existing_filename_is_refused(self):
        injected = self.build / "llama-server\nMODEL_DIR=injected"
        injected.hardlink_to(self.own_server)
        before = self.conf.read_bytes()
        self.assertEqual(self._run("switch", f"SERVER_BIN={injected}").returncode, 2)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertFalse(self.calls.exists())

    def test_redirected_build_root_is_refused_at_switch_and_launch(self):
        self.build.rename(self.dir / "old-build")
        self.build.symlink_to(self.dir / "old-build", target_is_directory=True)
        self.assertEqual(self._run("switch", f"SERVER_BIN={self.own_server}").returncode, 2)
        with self.conf.open("a") as conf:
            conf.write(f"SERVER_BIN={self.own_server}\n")
        result = subprocess.run(
            ["bash", str(START)], capture_output=True, text=True,
            env={**os.environ, "NEXUS_LLAMA_CONF": str(self.conf),
                 "NEXUS_LLAMA_BUILD_DIR": str(self.build), "LLAMA_SERVER_BIN": str(self.stock)},
        )
        self.assertEqual(result.returncode, 2, result.stderr)

    def test_recovery_after_hard_stop_restores_previous_config_before_retry(self):
        pending = Path(f"{self.conf}.pending")
        before = self.conf.read_bytes()
        interrupted = self._run("switch", "CTX=8192", f"SERVER_BIN={self.own_server}",
                                FAKE_FAILURE="kill")
        self.assertLess(interrupted.returncode, 0)
        self.assertEqual(pending.read_bytes(), before)
        self.assertIn(f"SERVER_BIN={self.own_server}", self.conf.read_text())
        result = self._run("switch", "CTX=2048")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertIn(":8080/health", self.calls.read_text())
        self.assertFalse(pending.exists())
        self.assertEqual(self._run("switch", "CTX=2048").returncode, 0)

    def test_rollback_restores_absence_of_config_and_ignores_stale_backup(self):
        self.conf.unlink()
        Path(f"{self.conf}.previous").write_text("CTX=999\n")
        result = self._run("switch", "CTX=8192", FAKE_FAILURE="restart")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertFalse(self.conf.exists())
        self.assertEqual(self.running.read_text(), str(self.stock))

    def test_failed_rollback_retains_journal_and_never_reports_recovery(self):
        before = self.conf.read_bytes()
        curl_script = self._curl_script()
        self._fake("curl", "exit 22")
        result = self._run("switch", "CTX=8192")
        self.assertEqual(result.returncode, 5, result.stderr)
        self.assertNotIn("verified healthy", result.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertTrue(Path(f"{self.conf}.pending").exists())
        self._fake("curl", curl_script)
        self.assertEqual(self._run("switch", "CTX=8192").returncode, 4)
        self.assertEqual(self.conf.read_bytes(), before)

    def test_competing_switch_cannot_replace_the_journal(self):
        with Path(f"{self.conf}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = self._run("switch", "CTX=8192")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("in progress", result.stderr)
        self.assertIn("CTX=16384", self.conf.read_text())
        self.assertFalse(self.calls.exists())


class ServerBinStartTests(unittest.TestCase):
    """nexus-llama-start execs a valid SERVER_BIN and rejects an invalid one."""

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
            outside = tmp / "outside"
            outside.mkdir()
            self._fake_server(outside / "evil")
            (build / "link").symlink_to(outside / "evil")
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

    def test_an_invalid_explicit_server_bin_fails_startup(self):
        for bad in ("/bin/true", "{build}/missing", "relative"):
            out, _, _, envbin = self._start(
                "MODEL_DIR={models}\nMODEL=a.gguf\nSERVER_BIN=" + bad + "\n")
            self.assertEqual(out.returncode, 2, out.stderr)
            self.assertEqual(out.stdout, "", bad)
            self.assertIn("invalid SERVER_BIN", out.stderr, bad)

    def test_a_symlink_inside_the_build_dir_is_refused_at_launch(self):
        out, _, _, _ = self._start(
            "MODEL_DIR={models}\nMODEL=a.gguf\nSERVER_BIN={build}/link\n")
        self.assertEqual(out.returncode, 2, out.stderr)
        self.assertEqual(out.stdout, "")
        self.assertIn("invalid SERVER_BIN", out.stderr)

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
        for value in ("relative/path", "/tmp/x;rm -rf /", "/tmp/a b", "..", "/tmp/$(id)",
                      "/tmp/a\nMODEL=x", "/var/lib/nexus/llama-build/x\nPORT=1"):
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

    def test_check_does_not_execute_published_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / "candidate.fixture"
            binary = candidate / "build/bin/llama-server"
            binary.parent.mkdir(parents=True)
            marker = candidate / "executed"
            binary.write_text(f"#!/bin/bash\ntouch '{marker}'\n")
            binary.chmod(0o755)
            (candidate / "release").write_text("tag=b123\ncommit=fixture\n")
            result = self._run("check", NEXUS_LLAMA_BUILD_DIR=tmp,
                               NEXUS_LLAMA_BUILD_MIN_FREE_BYTES="0")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"binary=present path={binary}", result.stdout)
            self.assertFalse(marker.exists())

    def _fake_toolbin(self, root: Path, id_output="12345"):
        fake_bin = root / "fake-bin"
        fake_bin.mkdir()
        for name, script in {
            "id": f"echo {id_output}",
            "git": "exit 0",
            "cmake": "exit 0",
            "pkg-config": "exit 0",
        }.items():
            tool = fake_bin / name
            tool.write_text("#!/bin/bash\n" + script + "\n")
            tool.chmod(0o755)
        return fake_bin

    def test_build_is_refused_as_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            builds = root / "builds"
            fake_bin = self._fake_toolbin(root, id_output="0")
            result = self._run("build", LLAMA_CPP_TAG="b123",
                               NEXUS_LLAMA_BUILD_DIR=str(builds),
                               NEXUS_LLAMA_BUILD_MIN_FREE_BYTES="0",
                               PATH=f"{fake_bin}:{os.environ['PATH']}")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("agent user", result.stderr)
        self.assertFalse(builds.exists())

    def test_a_second_concurrent_build_is_refused_by_the_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            builds = root / "builds"
            builds.mkdir()
            fake_bin = self._fake_toolbin(root)
            with (builds / ".build.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                result = self._run("build", LLAMA_CPP_TAG="b123",
                                   NEXUS_LLAMA_BUILD_DIR=str(builds),
                                   NEXUS_LLAMA_BUILD_MIN_FREE_BYTES="0",
                                   PATH=f"{fake_bin}:{os.environ['PATH']}")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("another llama.cpp build is in progress", result.stderr)
        self.assertEqual(list(builds.glob("candidate.*")), [])

    def test_check_refuses_a_redirected_build_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real"
            real.mkdir()
            link = root / "link"
            link.symlink_to(real, target_is_directory=True)
            result = self._run("check", NEXUS_LLAMA_BUILD_DIR=str(link),
                               NEXUS_LLAMA_BUILD_MIN_FREE_BYTES="0")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("canonical", result.stderr)

    def test_exact_tag_and_isolated_publication_survive_build_failures_and_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            upstream = root / "upstream"
            upstream.mkdir()

            def git(*args):
                return subprocess.check_output(
                    ["git", "-C", str(upstream), "-c", "user.name=Fixture",
                     "-c", "user.email=fixture@example.invalid", *args],
                    text=True,
                ).strip()

            git("init", "-q", "--initial-branch=main")
            # CI can check out this repository with only one commit.
            git("commit", "-q", "--allow-empty", "-m", "Tagged release")
            previous = git("rev-parse", "HEAD")
            git("commit", "-q", "--allow-empty", "-m", "Branch tip")
            head = git("rev-parse", "HEAD")
            git("update-ref", "refs/heads/branch-only", head)
            git("update-ref", "refs/heads/b123", head)
            git("update-ref", "refs/tags/b123", previous)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            for name, script in {
                "id": "echo 12345",
                "pkg-config": "exit 0",
                "cmake": """
[[ "$1" == --build ]] || exit 0
mkdir -p "$2/bin"
case "$BUILD_FAILURE" in
    term) kill -TERM "$PPID"; exit 1 ;;
    kill) kill -KILL "$PPID"; exit 1 ;;
    compile) exit 1 ;;
    version) printf '#!/bin/bash\nexit 1\n' > "$2/bin/llama-server" ;;
    *) printf '#!/bin/bash\necho fixture\n' > "$2/bin/llama-server" ;;
esac
chmod +x "$2/bin/llama-server"
""",
            }.items():
                tool = fake_bin / name
                tool.write_text("#!/bin/bash\n" + script + "\n")
                tool.chmod(0o755)

            builds = root / "builds"
            env = {"PATH": f"{fake_bin}:{os.environ['PATH']}", "LLAMA_CPP_REPO": str(upstream),
                   "NEXUS_LLAMA_BUILD_DIR": str(builds), "NEXUS_LLAMA_BUILD_MIN_FREE_BYTES": "0"}
            self.assertNotEqual(self._run("build", LLAMA_CPP_TAG="branch-only", **env).returncode, 0)
            self.assertEqual(list(builds.glob("candidate.*")), [])
            env["LLAMA_CPP_TAG"] = "b123"
            first = self._run("build", **env)
            self.assertEqual(first.returncode, 0, first.stderr)
            release, = builds.glob("candidate.*/release")
            self.assertEqual(release.read_text(), f"tag=b123\ncommit={previous}\n")
            source = release.parent / "src"
            self.assertEqual(subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(), previous)
            self.assertEqual(subprocess.run(
                ["git", "-C", str(source), "symbolic-ref", "-q", "HEAD"]).returncode, 1)
            binary = release.parent / "build/bin/llama-server"
            original = binary.stat().st_ino, binary.read_bytes(), release.read_bytes()

            for failure in ("compile", "version", "term", "kill"):
                with self.subTest(failure=failure):
                    failed = self._run("build", BUILD_FAILURE=failure, **env)
                    self.assertNotEqual(failed.returncode, 0)
                    self.assertEqual(list(builds.glob("candidate.*/release")), [release])
                    self.assertEqual((binary.stat().st_ino, binary.read_bytes(), release.read_bytes()),
                                     original)
                    status = self._run("check", **env)
                    self.assertEqual(status.stdout.count("binary=present"), 1)
            second = self._run("build", **env)
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(len(list(builds.glob("candidate.*/release"))), 2)
            self.assertEqual((binary.stat().st_ino, binary.read_bytes(), release.read_bytes()), original)


if __name__ == "__main__":
    unittest.main()
