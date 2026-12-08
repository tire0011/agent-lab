"""OS tuning part 1: MLOCK=0|1 knob for llama-server only (#974).

MLOCK is a fixed key of nexus-llama-model switch (kept across model/context
switches), nexus-llama-start adds --mlock only when MLOCK=1, and
`nexus-llama-model tune MLOCK=0|1` snapshots the old llama.env to
state/llama-tune.snapshot, restarts, polls the health check for at most 120 s
and rolls back when llama-server does not become healthy. `tune restore`
writes the snapshot back.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_SCRIPT = ROOT / "scripts" / "nexus-llama-model.sh"
START = ROOT / "scripts" / "nexus-llama-start.sh"
DROPIN_DIR = ROOT / "deploy" / "llama-server.service.d"

BASE_CONF = "MODEL_DIR={models}\nMODEL=base.gguf\nCTX=16384\nTHREADS=2\nPARALLEL=1\nPORT=8080\n"


def start_args(conf_text: str) -> list[str]:
    """Run nexus-llama-start.sh with a fake llama-server that echoes its args."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        models = tmp_path / "m"
        models.mkdir()
        (models / "base.gguf").write_text("base")
        conf = tmp_path / "llama.env"
        conf.write_text(conf_text.format(models=models))
        fake = tmp_path / "llama-server"
        fake.write_text('#!/usr/bin/env bash\necho "$@"\n')
        fake.chmod(0o755)
        out = subprocess.run(["bash", str(START)], capture_output=True, text=True,
                             env={**os.environ, "NEXUS_LLAMA_CONF": str(conf),
                                  "LLAMA_SERVER_BIN": str(fake)})
    assert out.returncode == 0, out.stderr
    return shlex.split(out.stdout)


class LlamaMlockHarness(unittest.TestCase):
    """The root script against fake systemctl/curl/logger and a temp env dir."""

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
        self.conf.write_text(BASE_CONF.format(models=self.models) + "MLOCK=0\n")
        self.state = self.dir / "state"
        self.snapshot = self.state / "llama-tune.snapshot"
        self.pending = self.state / "llama-tune.pending"
        self.calls = self.dir / "calls.log"
        self._fake("systemctl", (
            f'echo "systemctl $*" >> "{self.calls}"\n'
            f'count=$(grep -c "^systemctl " "{self.calls}")\n'
            'if [[ "$count" == 1 && -n "$FAKE_INTERRUPT" ]]; then\n'
            '    kill -s "$FAKE_INTERRUPT" "$PPID"\n'
            'fi\n'
            '[[ " $FAKE_FAILED_RESTARTS " != *" $count "* ]]'
        ))
        self._fake("logger", "true")
        self._fake("curl", (
            f'echo "curl $*" >> {self.calls}\n'
            'case "$*" in\n'
            '  */health*) [[ -z "$FAKE_SLOW_HEALTH" ]] || sleep "$FAKE_SLOW_HEALTH";\n'
            '             [[ -z "$FAKE_UNHEALTHY" ]];;\n'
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
            "NEXUS_LLAMA_STATE_DIR": str(self.state),
            "NEXUS_LLAMA_HEALTH_WAIT": "2", "NEXUS_LLAMA_TUNE_HEALTH_WAIT": "1", **env,
        }
        return subprocess.run(["bash", str(MODEL_SCRIPT), *args], env=full,
                              capture_output=True, text=True, timeout=10)

    def restarts(self) -> int:
        if not self.calls.exists():
            return 0
        return self.calls.read_text().count("systemctl restart llama-server")


class SwitchKeepsMlockTests(LlamaMlockHarness):
    def test_switch_keeps_mlock_across_a_context_switch(self):
        self.conf.write_text(BASE_CONF.format(models=self.models) + "MLOCK=1\n")
        result = self._run("switch", "CTX=8192")
        self.assertEqual(result.returncode, 0, result.stderr)
        conf = self.conf.read_text()
        self.assertIn("MLOCK=1", conf)
        self.assertIn("CTX=8192", conf)

    def test_switch_keeps_mlock_across_a_model_switch(self):
        (self.models / "other.gguf").write_text("other")
        self.conf.write_text(BASE_CONF.format(models=self.models) + "MLOCK=1\n")
        result = self._run("switch", "MODEL=other.gguf")
        self.assertEqual(result.returncode, 0, result.stderr)
        conf = self.conf.read_text()
        self.assertIn("MLOCK=1", conf)
        self.assertIn("MODEL=other.gguf", conf)

    def test_switch_accepts_mlock_0_or_1_and_refuses_other_values(self):
        self.assertEqual(self._run("switch", "MLOCK=1").returncode, 0)
        self.assertIn("MLOCK=1", self.conf.read_text())
        self.assertEqual(self._run("switch", "MLOCK=0").returncode, 0)
        self.assertIn("MLOCK=0", self.conf.read_text())
        before = self.conf.read_text()
        for bad in ("MLOCK=2", "MLOCK=yes", "MLOCK="):
            self.assertEqual(self._run("switch", bad).returncode, 2, bad)
        self.assertEqual(self.conf.read_text(), before)


class TuneCommandTests(LlamaMlockHarness):
    def test_tune_rejects_bad_values_and_unknown_keys_without_writing(self):
        before = self.conf.read_bytes()
        for args in (("tune", "MLOCK=2"), ("tune", "FOO=1"), ("tune", "MLOCK=yes"),
                     ("tune", "MLOCK=1", "EXTRA=1"), ("tune",)):
            result = self._run(*args)
            self.assertNotEqual(result.returncode, 0, args)
            self.assertIn("refused", result.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertFalse(self.snapshot.exists())
        self.assertEqual(self.restarts(), 0)

    def test_tune_mlock_success_keeps_the_snapshot(self):
        before = self.conf.read_bytes()
        result = self._run("tune", "MLOCK=1")
        self.assertEqual(result.returncode, 0, result.stderr)
        conf = self.conf.read_text()
        self.assertIn("MLOCK=1", conf)
        self.assertIn("CTX=16384", conf)
        self.assertTrue(self.snapshot.exists())
        self.assertEqual(self.snapshot.read_bytes(), before)
        self.assertEqual(self.restarts(), 1)

    def test_tune_rolls_back_when_the_health_check_fails(self):
        before = self.conf.read_bytes()
        result = self._run("tune", "MLOCK=1", FAKE_SLOW_HEALTH="60")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertEqual(self.restarts(), 2)
        self.assertTrue(self.snapshot.exists())
        self.assertEqual(self.snapshot.read_bytes(), before)

    def test_tune_restore_gives_back_the_earlier_content_byte_for_byte(self):
        before = self.conf.read_bytes() + b"# preserved comment without final newline"
        self.conf.write_bytes(before)
        self.assertEqual(self._run("tune", "MLOCK=1").returncode, 0)
        self.assertNotEqual(self.conf.read_bytes(), before)
        self.assertTrue(self.conf.read_bytes().endswith(b"\nMLOCK=1\n"))
        for arg in ("MLOCK=1", "restore", "restore"):
            result = self._run("tune", arg)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.snapshot.read_bytes(), before)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertEqual(self.restarts(), 2)
        self.assertFalse(self.pending.exists())

    def test_tune_rejects_invalid_health_wait_without_writing(self):
        before = self.conf.read_bytes()
        for wait in ("121", "9999999999999999999999", "-1"):
            with self.subTest(wait=wait):
                result = self._run("tune", "MLOCK=1", NEXUS_LLAMA_TUNE_HEALTH_WAIT=wait)
                self.assertEqual(result.returncode, 2)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertFalse(self.state.exists())
        self.assertFalse(self.calls.exists())

    def test_failed_restart_rolls_back_tune_and_restore_before_any_health_probe(self):
        self.assertEqual(self._run("tune", "MLOCK=1").returncode, 0)
        snapshot = self.snapshot.read_bytes()
        before = self.conf.read_bytes()
        for arg in ("MLOCK=0", "restore"):
            with self.subTest(arg=arg):
                self.calls.unlink()
                result = self._run("tune", arg, FAKE_FAILED_RESTARTS="1")
                self.assertEqual(result.returncode, 4, result.stderr)
                self.assertEqual(self.conf.read_bytes(), before)
                self.assertEqual(self.snapshot.read_bytes(), snapshot)
                self.assertEqual(self.calls.read_text().splitlines(), ["systemctl restart llama-server"] * 2)
                self.assertFalse(self.pending.exists())

    def test_restore_probes_restored_port_and_rolls_back_if_unhealthy(self):
        before = self.conf.read_bytes()
        self.assertEqual(self._run("tune", "MLOCK=1").returncode, 0)
        self.conf.write_bytes(self.conf.read_bytes().replace(b"8080", b"8081"))
        tuned = self.conf.read_bytes()
        self.calls.unlink()
        self.assertEqual(self._run("tune", "restore", FAKE_UNHEALTHY="1").returncode, 4)
        self.assertIn("127.0.0.1:8080/health", self.calls.read_text())
        self.assertEqual(self.conf.read_bytes(), tuned)
        self.assertEqual(self.snapshot.read_bytes(), before)

    def test_failed_rollback_restart_is_recovered_on_retry(self):
        before = self.conf.read_bytes()
        result = self._run("tune", "MLOCK=1", FAKE_FAILED_RESTARTS="1 2")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertEqual(self.pending.read_bytes(), before)
        self.assertEqual(self._run("tune", "MLOCK=1").returncode, 0)
        self.assertFalse(self.pending.exists())
        self.assertEqual(self.snapshot.read_bytes(), before)

    def test_failed_staging_copy_never_publishes_partial_config(self):
        before = self.conf.read_bytes()
        self._fake("cp", (
            'if [[ "$4" == "$NEXUS_LLAMA_CONF".tmp.* && ! -e "$FAKE_COPY_MARKER" ]]; then\n'
            '    printf "partial" > "$4"\n'
            '    touch "$FAKE_COPY_MARKER"\n'
            '    exit 1\n'
            'fi\n'
            'exec /bin/cp "$@"'
        ))
        marker = self.dir / "copy-failed"
        self.assertNotEqual(self._run("tune", "MLOCK=1", FAKE_COPY_MARKER=str(marker)).returncode, 0)
        self.assertTrue(marker.exists())
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertFalse(self.pending.exists())
        self.assertFalse(list(self.dir.glob("llama.env.tmp.*")))
        self.assertEqual(self._run("tune", "MLOCK=1", FAKE_COPY_MARKER=str(marker)).returncode, 0)
        self.assertEqual(self.snapshot.read_bytes(), before)

    def test_termination_rolls_back_and_hard_kill_recovers_on_retry(self):
        before = self.conf.read_bytes()
        result = self._run("tune", "MLOCK=1", FAKE_INTERRUPT="TERM")
        self.assertEqual(result.returncode, 143, result.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertFalse(self.pending.exists())
        self.calls.unlink()
        result = self._run("tune", "MLOCK=1", FAKE_INTERRUPT="KILL")
        self.assertEqual(result.returncode, -9, result.stderr)
        self.assertEqual(self.conf.read_bytes(), before.replace(b"MLOCK=0\n", b"MLOCK=1\n"))
        self.assertEqual(self.pending.read_bytes(), before)
        result = self._run("tune", "MLOCK=1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.pending.exists())
        self.assertEqual(self.snapshot.read_bytes(), before)

    def test_tune_restore_without_a_snapshot_is_refused(self):
        before = self.conf.read_bytes()
        result = self._run("tune", "restore")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertEqual(self.restarts(), 0)


class LlamaStartMlockTests(unittest.TestCase):
    def test_mlock_1_adds_the_flag(self):
        self.assertIn("--mlock", start_args(BASE_CONF + "MLOCK=1\n"))

    def test_mlock_0_adds_no_flag(self):
        self.assertNotIn("--mlock", start_args(BASE_CONF + "MLOCK=0\n"))

    def test_unset_mlock_adds_no_flag(self):
        self.assertNotIn("--mlock", start_args(BASE_CONF))


class LlamaServerDropinTests(unittest.TestCase):
    def test_dropin_grants_unlimited_memlock(self):
        confs = sorted(DROPIN_DIR.glob("*.conf"))
        self.assertTrue(confs, "no drop-in in deploy/llama-server.service.d")
        text = "\n".join(p.read_text() for p in confs)
        self.assertIn("[Service]", text)
        self.assertRegex(text, r"(?m)^LimitMEMLOCK=infinity\s*$")


if __name__ == "__main__":
    unittest.main()
