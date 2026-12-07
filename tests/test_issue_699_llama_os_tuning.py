"""The reversible OS-tuning allowlist for llama-server (#699).

nexus-llama-model tune KEY=VALUE accepts only MLOCK=0|1, THP=never|madvise|always,
NICE=-5..0 and SWAPPINESS=1..60, preserves prior values, restarts/reconfigures
llama-server only when needed, and rolls everything back when llama-server is
not healthy afterwards.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "nexus-llama-model.sh"
START = ROOT / "scripts" / "nexus-llama-start.sh"


class LlamaOsTuneTests(unittest.TestCase):
    """The tune subcommand against fake systemctl, curl and logger."""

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
        self.conf.write_text("MODEL_DIR=%s\nMODEL=base.gguf\nCTX=8192\nTHREADS=2\nPARALLEL=1\nPORT=8080\n" % self.models)
        self.calls = self.dir / "calls.log"
        self.dropin_dir = self.dir / "dropin.d"
        self.dropin = self.dropin_dir / "10-nexus-tune.conf"
        self.thp = self.dir / "thp-enabled"
        self.thp.write_text("always [madvise] never\n")  # current: madvise
        self.swappiness = self.dir / "swappiness"
        self.swappiness.write_text("10\n")
        self.state = self.dir / "llama-tune.state"
        self._fake("systemctl", f'echo "systemctl $*" >> {self.calls}\ncase "$*" in show*) echo 0;; esac')
        self._fake("logger", "true")
        self._fake("curl", self._curl_script())

    def _fake(self, name, body):
        path = self.bin / name
        path.write_text("#!/usr/bin/env bash\n" + body + "\n")
        path.chmod(0o755)

    def _curl_script(self):
        # Fail health while the candidate setting is present, then recover.
        return (
            f'echo "curl $*" >> {self.calls}\n'
            'case "$*" in\n'
            f'  */health*) [[ -z "$FAKE_UNHEALTHY" ]] || ! grep -qx MLOCK=1 "{self.conf}";;\n'
            'esac'
        )

    def _run(self, *args, **env):
        full = {
            **os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}", "TMPDIR": str(self.dir),
            "NEXUS_LLAMA_CONF": str(self.conf), "NEXUS_LLAMA_MODEL_DIR": str(self.models),
            "NEXUS_LLAMA_HEALTH_WAIT": "2",
            "NEXUS_LLAMA_TUNE_STATE": str(self.state),
            "NEXUS_LLAMA_DROPIN_DIR": str(self.dropin_dir),
            "NEXUS_LLAMA_THP_PATH": str(self.thp),
            "NEXUS_LLAMA_SWAPPINESS_PATH": str(self.swappiness), **env,
        }
        return subprocess.run(["bash", str(SCRIPT), *args], env=full, capture_output=True, text=True)

    def calls_text(self):
        return self.calls.read_text() if self.calls.exists() else ""

    def test_tune_refuses_everything_outside_the_allowlist(self):
        before = self.conf.read_text()
        for pair in ("MLOCK=2", "MLOCK=", "THP=sometimes", "THP=always;reboot", "NICE=-6", "NICE=1",
                     "NICE=-5x", "NICE", "NICE=-000", "SWAPPINESS=18446744073709551617", "SWAPPINESS=0", "SWAPPINESS=61", "SWAPPINESS=10;rm", "ROOT=1", "EXTRA=--foo"):
            result = self._run("tune", pair)
            self.assertEqual(result.returncode, 2, pair)
            self.assertIn("refused:", result.stderr, pair)
        self.assertEqual(self.conf.read_text(), before)
        self.assertNotIn("restart", self.calls_text())
        self.assertEqual(self.thp.read_text(), "always [madvise] never\n")
        self.assertEqual(self.swappiness.read_text(), "10\n")

    def test_tune_requires_at_least_one_pair(self):
        self.assertEqual(self._run("tune").returncode, 2)

    def test_tune_mlock_writes_conf_dropin_and_restarts(self):
        result = self._run("tune", "MLOCK=1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("MLOCK=1", self.conf.read_text())
        self.assertTrue(self.dropin.exists())
        self.assertIn("LimitMEMLOCK=infinity", self.dropin.read_text())
        calls = self.calls_text()
        self.assertIn("systemctl daemon-reload", calls)
        self.assertIn("systemctl restart llama-server", calls)
        state = self.state.read_text()
        self.assertIn("MLOCK=1", state)
        # MLOCK=0 disables the flag explicitly and, with no NICE set, removes
        # the drop-in again.
        result = self._run("tune", "MLOCK=0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("MLOCK=0", self.conf.read_text())
        self.assertNotIn("MLOCK=1", self.conf.read_text())
        self.assertFalse(self.dropin.exists())
        self.assertIn("MLOCK=0", self.state.read_text())

    def test_tune_nice_writes_the_dropin(self):
        result = self._run("tune", "NICE=-5")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Nice=-5", self.dropin.read_text())
        self.assertIn("systemctl restart llama-server", self.calls_text())
        self.assertIn("NICE=-5", self.state.read_text())

    def test_tune_thp_and_swappiness_do_not_restart(self):
        result = self._run("tune", "THP=always", "SWAPPINESS=5")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.thp.read_text(), "always\n")
        self.assertEqual(self.swappiness.read_text(), "5\n")
        self.assertNotIn("restart", self.calls_text())
        state = self.state.read_text()
        self.assertIn("THP=always", state)
        self.assertIn("SWAPPINESS=5", state)

    def test_tune_with_unchanged_values_is_a_noop(self):
        result = self._run("tune", "THP=madvise", "SWAPPINESS=10")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("restart", self.calls_text())
        self.assertNotIn("daemon-reload", self.calls_text())
        self.assertEqual(self.thp.read_text(), "always [madvise] never\n")

    def test_an_unhealthy_tune_is_rolled_back_completely(self):
        before = self.conf.read_text()
        result = self._run("tune", "MLOCK=1", "THP=always", "NICE=-5", "SWAPPINESS=1", FAKE_UNHEALTHY="1")
        self.assertEqual(result.returncode, 4)
        self.assertIn("rolled back:", result.stderr)
        self.assertEqual(self.conf.read_text(), before)
        self.assertFalse(self.dropin.exists())
        self.assertEqual(self.thp.read_text(), "madvise\n")
        self.assertEqual(self.swappiness.read_text(), "10\n")
        self.assertEqual(self.calls_text().count("systemctl restart llama-server"), 2)
        self.assertFalse(self.state.exists())

    def test_switch_preserves_mlock_and_keeps_it_out_of_switch_allowlist(self):
        self.assertEqual(self._run("tune", "MLOCK=1").returncode, 0)
        self.assertEqual(self._run("switch", "CTX=4096").returncode, 0)
        self.assertIn("MLOCK=1", self.conf.read_text())
        self.assertEqual(self._run("switch", "MLOCK=0").returncode, 2)

    def test_restart_failure_rolls_back_and_restarts_previous_configuration(self):
        before = self.conf.read_text()
        self._fake(
            "systemctl",
            f'echo "systemctl $*" >> "{self.calls}"\n'
            f'if [[ $1 == restart ]] && grep -qx MLOCK=1 "{self.conf}"; then exit 1; fi',
        )
        result = self._run("tune", "MLOCK=1")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertIn("restart llama-server failed", result.stderr)
        self.assertEqual(self.conf.read_text(), before)
        self.assertFalse(self.dropin.exists())
        self.assertEqual(self.calls_text().count("systemctl restart llama-server"), 2)

    def test_failed_service_recovery_reports_incomplete_rollback(self):
        before = self.conf.read_text()
        self._fake("systemctl", 'if [[ $1 == restart ]]; then exit 1; fi')
        result = self._run("tune", "MLOCK=1")
        self.assertEqual(result.returncode, 5, result.stderr)
        self.assertIn("rollback incomplete:", result.stderr)
        snapshot = Path(result.stderr.split("snapshot retained at ", 1)[1].split(")", 1)[0])
        self.assertEqual((snapshot / "conf").read_text(), before)
        self.assertEqual(self.conf.read_text(), before)

    def test_reload_failure_rolls_back_without_restarting(self):
        before = self.conf.read_text()
        self._fake(
            "systemctl",
            f'echo "systemctl $*" >> "{self.calls}"\n'
            f'if [[ $1 == daemon-reload && -f "{self.dropin}" ]]; then exit 1; fi',
        )
        result = self._run("tune", "MLOCK=1")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertIn("could not reload systemd", result.stderr)
        self.assertEqual(self.conf.read_text(), before)
        self.assertFalse(self.dropin.exists())
        self.assertNotIn("restart", self.calls_text())

    def test_state_write_failure_restores_kernel_setting(self):
        self.state.mkdir()
        result = self._run("tune", "THP=always")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertIn("could not record tune settings", result.stderr)
        self.assertEqual(self.thp.read_text(), "madvise\n")
        self.assertNotIn("restart", self.calls_text())

    def test_unknown_kernel_baseline_is_refused_before_any_changes(self):
        self.thp.write_text("always madvise never\n")
        result = self._run("tune", "MLOCK=1", "THP=always")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertNotIn("MLOCK=", self.conf.read_text())
        self.assertEqual(self.calls_text(), "")

    def test_nice_zero_overrides_priority_and_preserves_memlock(self):
        self.assertEqual(self._run("tune", "MLOCK=1", "NICE=-5").returncode, 0)
        self.assertEqual(self._run("tune", "NICE=0").returncode, 0)
        self.assertEqual(self.dropin.read_text(), "[Service]\nNice=0\nLimitMEMLOCK=infinity\n")

    def test_list_shows_the_applied_tune_state(self):
        self.assertEqual(self._run("tune", "THP=always").returncode, 0)
        result = self._run("list")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OS tuning (#699):", result.stdout)
        self.assertIn("THP=always", result.stdout)


class LlamaStartMlockTests(unittest.TestCase):
    def _args(self, conf_text):
        with tempfile.TemporaryDirectory() as tmp:
            conf = Path(tmp) / "llama.env"
            models = Path(tmp) / "m"
            models.mkdir()
            (models / "a.gguf").write_text("model")
            conf.write_text(conf_text.format(models=models))
            fake = Path(tmp) / "llama-server"
            fake.write_text('#!/usr/bin/env bash\necho "$@"\n')
            fake.chmod(0o755)
            out = subprocess.run(["bash", str(START)], capture_output=True, text=True,
                                 env={**os.environ, "NEXUS_LLAMA_CONF": str(conf), "LLAMA_SERVER_BIN": str(fake)})
        return out.stdout

    def test_mlock_1_adds_the_mlock_flag(self):
        args = self._args("MODEL_DIR={models}\nMODEL=a.gguf\nMLOCK=1\n")
        self.assertIn("--mlock", args)

    def test_without_mlock_there_is_no_mlock_flag(self):
        args = self._args("MODEL_DIR={models}\nMODEL=a.gguf\n")
        self.assertNotIn("--mlock", args)


if __name__ == "__main__":
    unittest.main()
