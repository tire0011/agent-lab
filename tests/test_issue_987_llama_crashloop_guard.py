"""Never leave llama-server crash-looping (#987).

2026-12-08 an unsupported --mlock flag crash-looped llama-server for ~5 h:
the MLOCK knob applied the flag unconditionally, the rollback snapshot lived
inside the deployed checkout (the checkout guard stashed it away), and no
health check noticed the local model was down.

Pinned here:

- `tune MLOCK=1` (and `switch ... MLOCK=1`) refuse with a clear message when
  the installed llama-server does not accept --mlock (probed once via
  `llama-server --help`, cached outside the checkout); MLOCK=0 always works.
- nexus-llama-start.sh passes --mlock only when the installed binary lists it
  in --help, so even a hand-edited llama.env cannot crash-loop the service.
- Tune snapshots/rollback state live under /var/lib/nexus (outside the
  deployed checkout) by default, and a failed health check restores BOTH the
  env and the systemd drop-in from that state.
- A crash-looping or long-inactive llama-server is a blocking host health
  problem with an owner message (see tests/test_host_health.py).
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_SCRIPT = ROOT / "scripts" / "nexus-llama-model.sh"
START_SCRIPT = ROOT / "scripts" / "nexus-llama-start.sh"

BASE_CONF = "MODEL_DIR={models}\nMODEL=base.gguf\nCTX=16384\nTHREADS=2\nPARALLEL=1\nPORT=8080\n"

MLOCK_HELP = "  --mlock                  use memory locking\n"
NO_MLOCK_HELP = "  --no-mlock               use this instead of --mlock on older builds\n"


class LlamaModelHarness(unittest.TestCase):
    """The root script against fake systemctl/curl/logger/llama-server."""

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
        self.caps = self.state / "llama-server.capabilities"
        self.dropin_dir = self.dir / "llama-server.service.d"
        self.dropin = self.dropin_dir / "20-nice.conf"
        self.calls = self.dir / "calls.log"
        self._fake("systemctl", f'echo "systemctl $*" >> "{self.calls}"\n')
        self._fake("logger", f'echo "logger $*" >> "{self.calls}"\n')
        self._fake("curl", (
            f'echo "curl $*" >> {self.calls}\n'
            'case "$*" in\n'
            '  */health*) [[ -z "$FAKE_UNHEALTHY" ]];;\n'
            'esac'
        ))
        self.set_mlock_help(MLOCK_HELP)

    def set_mlock_help(self, help_text: str):
        """Re-fake the installed llama-server with the given --help output."""
        self._fake("llama-server", (
            'if [[ "${1:-}" == "--help" ]]; then\n'
            f'    echo help >> "{self.calls}"\n'
            f'    printf %s "{help_text}"\n'
            '    exit "${FAKE_HELP_EXIT:-0}"\n'
            'fi\n'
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
            "NEXUS_LLAMA_DROPIN_DIR": str(self.dropin_dir),
            "NEXUS_LLAMA_HEALTH_WAIT": "2", "NEXUS_LLAMA_TUNE_HEALTH_WAIT": "1", **env,
        }
        return subprocess.run(["bash", str(MODEL_SCRIPT), *args], env=full,
                              capture_output=True, text=True, timeout=10)

    def restarts(self) -> int:
        if not self.calls.exists():
            return 0
        return sum(1 for line in self.calls.read_text().splitlines()
                   if line.startswith("systemctl restart llama-server"))


class MlockCapabilityTests(LlamaModelHarness):
    def test_mlock_tune_is_refused_when_the_flag_is_unsupported(self):
        self.set_mlock_help(NO_MLOCK_HELP)
        before = self.conf.read_bytes()
        result = self._run("tune", "MLOCK=1")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("refused", result.stderr)
        self.assertIn("--mlock", result.stderr)
        self.assertIn("MLOCK=0", result.stderr)
        # nothing was written, no restart, no snapshot
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertEqual(self.restarts(), 0)
        self.assertFalse(self.snapshot.exists())
        self.assertFalse(self.pending.exists())
        # the one-time probe result is cached outside the checkout
        self.assertTrue(self.caps.read_text().strip().endswith(" mlock=0"))
        # a second tune is refused from the cache as well
        result2 = self._run("tune", "MLOCK=1")
        self.assertEqual(result2.returncode, 2, result2.stderr)
        self.assertIn("--mlock", result2.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertEqual(self.calls.read_text().count("help\n"), 1)

    def test_mlock_zero_tune_works_even_when_the_flag_is_unsupported(self):
        self.set_mlock_help(NO_MLOCK_HELP)
        self.assertEqual(self._run("tune", "MLOCK=0").returncode, 0)
        self.assertIn("MLOCK=0", self.conf.read_text())

    def test_mlock_tune_is_allowed_when_the_flag_is_supported(self):
        before = self.conf.read_bytes()
        result = self._run("tune", "MLOCK=1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("MLOCK=1", self.conf.read_text())
        self.assertTrue(self.caps.read_text().strip().endswith(" mlock=1"))
        self.assertEqual(self.snapshot.read_bytes(), before)

    def test_switch_mlock_1_is_refused_when_the_flag_is_unsupported(self):
        self.set_mlock_help(NO_MLOCK_HELP)
        before = self.conf.read_bytes()
        result = self._run("switch", "MLOCK=1")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("refused", result.stderr)
        self.assertIn("--mlock", result.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertEqual(self.restarts(), 0)

    def test_cached_support_is_invalidated_after_binary_replacement(self):
        self.assertEqual(self._run("tune", "MLOCK=1").returncode, 0)
        self.assertEqual(self._run("tune", "MLOCK=0").returncode, 0)
        (self.bin / "llama-server").rename(self.bin / "old-llama-server")
        self.set_mlock_help(NO_MLOCK_HELP)

        result = self._run("tune", "MLOCK=1")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--mlock", result.stderr)
        self.assertIn("MLOCK=0", self.conf.read_text())
        self.assertEqual(self.restarts(), 2)
        self.assertEqual(self.calls.read_text().count("help\n"), 2)

    def test_failed_help_is_not_cached_and_cannot_enable_mlock(self):
        result = self._run("tune", "MLOCK=1", FAKE_HELP_EXIT="1",
                           NEXUS_LLAMA_MLOCK_SUPPORTED="1")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(self.caps.exists())
        self.assertEqual(self.restarts(), 0)
        result = self._run("tune", "MLOCK=1")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_cache_without_binary_identity_is_ignored(self):
        self.state.mkdir()
        self.caps.write_text("mlock=1\n")
        self.set_mlock_help(NO_MLOCK_HELP)
        result = self._run("tune", "MLOCK=1")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.restarts(), 0)


class StateOutsideTheCheckoutTests(LlamaModelHarness):
    def test_the_default_state_dir_is_outside_the_deployed_checkout(self):
        source = MODEL_SCRIPT.read_text()
        match = re.search(r'^STATE_DIR="\$\{NEXUS_LLAMA_STATE_DIR:-([^}]+)\}"', source, re.M)
        self.assertIsNotNone(match, "STATE_DIR default not found in nexus-llama-model.sh")
        default = match.group(1)
        self.assertTrue(default.startswith("/var/lib/nexus"),
                        f"tune state must live outside the checkout, got {default}")

    def test_a_failed_health_check_restores_env_and_dropin_from_the_state_dir(self):
        # The state dir here is a temp dir, i.e. outside any git checkout, so
        # nothing can stash the rollback state away.
        original = self.conf.read_bytes()
        self.assertEqual(self._run("tune", "MLOCK=1").returncode, 0)
        conf_after_mlock = self.conf.read_bytes()
        self.assertNotEqual(conf_after_mlock, original)
        self.assertEqual(self.snapshot.read_bytes(), original)
        # A NICE tune whose health check fails rolls BOTH halves back.
        result = self._run("tune", "NICE=-5", FAKE_UNHEALTHY="1")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertIn("rolling back", result.stderr)
        self.assertEqual(self.conf.read_bytes(), conf_after_mlock)
        self.assertFalse(self.dropin.exists())
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        # the first known-good snapshot survives; the pending file is consumed
        self.assertEqual(self.snapshot.read_bytes(), original)
        self.assertFalse(self.pending.exists())
        # and "tune restore" still returns to the pre-first-tune state
        self.assertEqual(self._run("tune", "restore").returncode, 0)
        self.assertEqual(self.conf.read_bytes(), original)

    def test_failed_restore_returns_both_live_files_to_pre_restore_values(self):
        self.assertEqual(self._run("tune", "MLOCK=1").returncode, 0)
        self.assertEqual(self._run("tune", "NICE=-5").returncode, 0)
        before = self.conf.read_bytes(), self.dropin.read_bytes()
        result = self._run("tune", "restore", FAKE_UNHEALTHY="1")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertEqual((self.conf.read_bytes(), self.dropin.read_bytes()), before)
        self.assertFalse(self.pending.exists())
        self.assertEqual(self._run("tune", "restore").returncode, 0)
        self.assertEqual(self.conf.read_bytes(), self.snapshot.read_bytes())
        self.assertFalse(self.dropin.exists())

    def test_interruption_during_backup_does_not_publish_partial_transaction(self):
        self.dropin_dir.mkdir()
        self.dropin.write_text("[Service]\nNice=-2\n")
        self._fake("cp", (
            'if [[ "$*" == *llama-tune.pending.nice.tmp.* && -n "$KILL_BACKUP" ]]; then\n'
            '    kill -KILL "$PPID"; exit 1\n'
            'fi\n'
            'exec /usr/bin/cp "$@"'
        ))
        before = self.conf.read_bytes(), self.dropin.read_bytes()
        result = self._run("tune", "NICE=-5", KILL_BACKUP="1")
        self.assertEqual(result.returncode, -9, result.stderr)
        self.assertFalse(self.pending.exists())
        self.assertEqual((self.conf.read_bytes(), self.dropin.read_bytes()), before)
        self.assertEqual(self.restarts(), 0)
        self.assertEqual(self._run("tune", "NICE=-5").returncode, 0)
        self.assertEqual(self._run("tune", "NICE=-5").returncode, 0)
        self.assertEqual(self.restarts(), 1)
        self.assertEqual((self.state / "llama-tune.snapshot.nice").read_bytes(), before[1])

    def test_rollback_retries_reload_after_dropin_was_already_restored(self):
        self._fake("systemctl", (
            f'echo "systemctl $*" >> "{self.calls}"\n'
            f'if [[ "$1" == daemon-reload && ! -e "{self.dropin}" && -n "$FAIL_RELOAD" ]]; then\n'
            '    exit 1\n'
            'fi'
        ))
        result = self._run("tune", "NICE=-5", FAKE_UNHEALTHY="1", FAIL_RELOAD="1")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertTrue(self.pending.exists())
        self.assertFalse(self.dropin.exists())
        self.assertEqual(self.restarts(), 1)
        result = self._run("tune", "MLOCK=0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.pending.exists())
        calls = [line for line in self.calls.read_text().splitlines() if line.startswith("systemctl")]
        self.assertEqual(calls, [
            "systemctl daemon-reload", "systemctl restart llama-server",
            "systemctl daemon-reload", "systemctl daemon-reload", "systemctl restart llama-server",
        ])


class LlamaStartMlockTests(unittest.TestCase):
    """nexus-llama-start.sh must never pass an --mlock the binary rejects."""

    def _start_args(self, mlock_help: str, conf_extra: str):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models = tmp_path / "m"
            models.mkdir()
            (models / "base.gguf").write_text("main")
            conf = tmp_path / "llama.env"
            conf.write_text(BASE_CONF.format(models=models) + conf_extra)
            fake = tmp_path / "llama-server"
            fake.write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "${1:-}" == "--help" ]]; then\n'
                f'    printf %s "{mlock_help}"\n'
                "    exit 0\n"
                "fi\n"
                'echo "$@"\n'
            )
            fake.chmod(0o755)
            out = subprocess.run(["bash", str(START_SCRIPT)], capture_output=True, text=True,
                                 env={**os.environ, "NEXUS_LLAMA_CONF": str(conf),
                                      "LLAMA_SERVER_BIN": str(fake)})
        self.assertEqual(out.returncode, 0, out.stderr)
        return shlex.split(out.stdout), out.stderr

    def test_mlock_1_passes_the_flag_when_supported(self):
        args, _ = self._start_args(MLOCK_HELP, "MLOCK=1\n")
        self.assertIn("--mlock", args)

    def test_mlock_1_without_the_flag_starts_without_it_instead_of_crash_looping(self):
        args, err = self._start_args(NO_MLOCK_HELP, "MLOCK=1\n")
        self.assertNotIn("--mlock", args)
        self.assertIn("WITHOUT --mlock", err)

    def test_mlock_0_never_passes_the_flag(self):
        args, _ = self._start_args(MLOCK_HELP, "MLOCK=0\n")
        self.assertNotIn("--mlock", args)


if __name__ == "__main__":
    unittest.main()
