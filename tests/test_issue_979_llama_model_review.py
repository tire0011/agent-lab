"""Review follow-up for #974 (#979): scripts/nexus-llama-model.sh.

Three deferred review findings:

- `switch` takes the directory configuration lock and therefore also rolls
  back a leftover llama-tune.pending from a killed tune before switching.
  Regression coverage proves the rollback runs first and that a failing
  rollback restart stops the switch with exit 4 and keeps the pending file.
- When the rollback restart also fails, the script exits 4 and keeps
  llama-tune.pending while llama-server may stay down. It now says so
  prominently on stderr and in the syslog (ALERT), with the action to take.
- NEXUS_LLAMA_TUNE_HEALTH_WAIT=0 is rejected: 0 would make every tune fail
  and roll back, so the accepted range is 1-120 seconds.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_SCRIPT = ROOT / "scripts" / "nexus-llama-model.sh"

BASE_CONF = "MODEL_DIR={models}\nMODEL=base.gguf\nCTX=16384\nTHREADS=2\nPARALLEL=1\nPORT=8080\n"


class LlamaModelHarness(unittest.TestCase):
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
        self._fake("logger", f'echo "logger $*" >> "{self.calls}"\n')
        self._fake("curl", (
            f'echo "curl $*" >> {self.calls}\n'
            'case "$*" in\n'
            '  */health*) [[ -z "$FAKE_SLOW_HEALTH" ]] || sleep "$FAKE_SLOW_HEALTH";\n'
            '             [[ -z "$FAKE_UNHEALTHY" ]];;\n'
            'esac'
        ))
        # #987: the installed llama-server accepts --mlock, so the MLOCK=1
        # tunes below pass the capability probe.
        self._fake("llama-server", (
            'if [[ "${1:-}" == "--help" ]]; then\n'
            '    echo "  --mlock                  use memory locking"\n'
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
            "NEXUS_LLAMA_HEALTH_WAIT": "2", "NEXUS_LLAMA_TUNE_HEALTH_WAIT": "1", **env,
        }
        return subprocess.run(["bash", str(MODEL_SCRIPT), *args], env=full,
                              capture_output=True, text=True, timeout=10)

    def restarts(self) -> int:
        # Count only real invocations: the logger ALERT line also quotes
        # "systemctl restart llama-server" as the action to take.
        if not self.calls.exists():
            return 0
        return sum(1 for line in self.calls.read_text().splitlines()
                   if line.startswith("systemctl restart llama-server"))

    def kill_tune_leaving_pending(self) -> bytes:
        """Run a tune that is hard-killed, leaving llama-tune.pending behind."""
        before = self.conf.read_bytes()
        result = self._run("tune", "MLOCK=1", FAKE_INTERRUPT="KILL")
        self.assertEqual(result.returncode, -9, result.stderr)
        self.assertEqual(self.conf.read_bytes(), before.replace(b"MLOCK=0\n", b"MLOCK=1\n"))
        self.assertEqual(self.pending.read_bytes(), before)
        self.calls.unlink()
        return before


class SwitchRollsBackLeftoverPendingTests(LlamaModelHarness):
    def test_switch_rolls_back_leftover_pending_before_applying_the_switch(self):
        before = self.kill_tune_leaving_pending()
        result = self._run("switch", "CTX=8192")
        self.assertEqual(result.returncode, 0, result.stderr)
        conf = self.conf.read_text()
        # Restored from the pending file (MLOCK=0), then switched (CTX=8192).
        self.assertIn("MLOCK=0", conf)
        self.assertIn("CTX=8192", conf)
        self.assertFalse(self.pending.exists())
        self.assertTrue(self.snapshot.exists())
        self.assertEqual(self.snapshot.read_bytes(), before)
        # The rollback restart ran before the switch's own restart, and the
        # health probes only happened after both.
        lines = self.calls.read_text().splitlines()
        self.assertEqual(lines[0], "systemctl restart llama-server")
        self.assertEqual(lines[1], "systemctl restart llama-server")
        self.assertTrue(lines[2].startswith("curl "), lines)
        self.assertEqual(self.restarts(), 2)

    def test_switch_keeps_pending_and_exits_4_when_the_rollback_restart_fails(self):
        before = self.kill_tune_leaving_pending()
        result = self._run("switch", "CTX=8192", FAKE_FAILED_RESTARTS="1")
        self.assertEqual(result.returncode, 4, result.stderr)
        # llama.env was restored from the pending file, but the switch never ran.
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertEqual(self.pending.read_bytes(), before)
        self.assertFalse(self.snapshot.exists())
        self.assertEqual(self.restarts(), 1)
        self.assertNotIn("curl ", self.calls.read_text())
        self.assertIn("ACTION NEEDED", result.stderr)
        self.assertIn("systemctl restart llama-server", result.stderr)
        self.assertIn(str(self.pending), result.stderr)
        self.assertIn("ALERT", self.calls.read_text())


class RollbackFailureAlertTests(LlamaModelHarness):
    def test_failed_rollback_restart_alerts_and_preserves_exit_4_and_pending(self):
        before = self.conf.read_bytes()
        result = self._run("tune", "MLOCK=1", FAKE_FAILED_RESTARTS="1 2")
        self.assertEqual(result.returncode, 4, result.stderr)
        # llama.env is already restored and the recovery copy is kept.
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertEqual(self.pending.read_bytes(), before)
        # The failure is prominent and actionable on stderr ...
        self.assertIn("ERROR: rollback restart failed", result.stderr)
        self.assertIn("llama-server may still be DOWN", result.stderr)
        self.assertIn("ACTION NEEDED", result.stderr)
        self.assertIn("systemctl restart llama-server", result.stderr)
        self.assertIn(str(self.pending), result.stderr)
        # ... and in the syslog.
        logged = [line for line in self.calls.read_text().splitlines()
                  if line.startswith("logger ")]
        self.assertTrue(any("ALERT" in line and "llama-server" in line for line in logged),
                        logged)
        # The next invocation still recovers from the kept pending file.
        self.assertEqual(self._run("tune", "MLOCK=1").returncode, 0)
        self.assertFalse(self.pending.exists())
        self.assertEqual(self.snapshot.read_bytes(), before)


class TuneHealthWaitTests(LlamaModelHarness):
    def test_zero_health_wait_is_rejected_without_writing(self):
        before = self.conf.read_bytes()
        result = self._run("tune", "MLOCK=1", NEXUS_LLAMA_TUNE_HEALTH_WAIT="0")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("refused", result.stderr)
        self.assertIn("1-120", result.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertFalse(self.state.exists())
        self.assertFalse(self.calls.exists())

    def test_boundaries_1_and_120_are_accepted(self):
        self.assertEqual(self._run("tune", "MLOCK=1",
                                   NEXUS_LLAMA_TUNE_HEALTH_WAIT="1").returncode, 0)
        self.assertEqual(self._run("tune", "MLOCK=0",
                                   NEXUS_LLAMA_TUNE_HEALTH_WAIT="120").returncode, 0)
        self.assertIn("MLOCK=0", self.conf.read_text())


if __name__ == "__main__":
    unittest.main()
