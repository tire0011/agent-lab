"""OS tuning part 3 (#976): the NICE=-5..0 knob in scripts/nexus-llama-model.sh.

``tune NICE=<-5..0>`` writes a systemd drop-in with exactly one ``Nice=`` line
for llama-server (``/etc/systemd/system/llama-server.service.d/20-nice.conf``,
explicit ``Nice=0`` for the default), then runs ``systemctl daemon-reload`` and
restarts llama-server with the same health-check rollback as the MLOCK knob
(#974). The tune snapshot (``llama-tune.snapshot``) is extended to cover the
drop-in: ``llama-tune.snapshot.nice`` holds a copy of the previous drop-in,
``llama-tune.snapshot.nice.absent`` marks that no drop-in existed, and
``tune restore`` puts that state back (or removes the drop-in).

Covered here: NICE=-6 and NICE=1 are rejected; every value in -5..0 writes
exactly one drop-in line; daemon-reload runs before the restart; restore
removes or puts back the earlier drop-in; an unhealthy or killed tune rolls
the drop-in back; MLOCK tunes snapshot the drop-in state as well.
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


class NiceTuneHarness(unittest.TestCase):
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
        self.dropin_dir = self.dir / "llama-server.service.d"
        self.dropin = self.dropin_dir / "20-nice.conf"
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

    def dropin_lines(self) -> list[str]:
        if not self.dropin.exists():
            return []
        return self.dropin.read_text().splitlines()

    def nice_lines(self) -> list[str]:
        return [line for line in self.dropin_lines() if line.startswith("Nice=")]

    def systemctl_calls(self) -> list[str]:
        if not self.calls.exists():
            return []
        return [line for line in self.calls.read_text().splitlines()
                if line.startswith("systemctl ")]


class NiceRangeTests(NiceTuneHarness):
    def test_nice_minus_six_is_rejected_without_writing(self):
        before = self.conf.read_bytes()
        result = self._run("tune", "NICE=-6")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("refused", result.stderr)
        self.assertIn("NICE must be -5..0", result.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertFalse(self.dropin.exists())
        self.assertFalse(self.state.exists())
        self.assertFalse(self.calls.exists())

    def test_nice_one_is_rejected_without_writing(self):
        before = self.conf.read_bytes()
        result = self._run("tune", "NICE=1")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("refused", result.stderr)
        self.assertIn("NICE must be -5..0", result.stderr)
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertFalse(self.dropin.exists())
        self.assertFalse(self.state.exists())
        self.assertFalse(self.calls.exists())

    def test_unknown_tune_argument_is_rejected(self):
        result = self._run("tune", "FOO=1")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("unknown tune argument", result.stderr)
        self.assertIn("NICE=-5..0", result.stderr)


class NiceDropinTests(NiceTuneHarness):
    def test_every_valid_value_writes_exactly_one_dropin_line(self):
        before = self.conf.read_bytes()
        for value in ("-5", "-4", "-3", "-2", "-1", "0"):
            result = self._run("tune", f"NICE={value}")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.nice_lines(), [f"Nice={value}"], self.dropin.read_text())
            self.assertEqual(self.dropin_lines()[0], "[Service]")
            self.assertIn(f"tuned: NICE={value}", result.stdout)
        # The conf is not touched by a NICE tune.
        self.assertEqual(self.conf.read_bytes(), before)

    def test_nice_zero_writes_explicit_nice_zero(self):
        result = self._run("tune", "NICE=0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.dropin.read_text(), "[Service]\nNice=0\n")

    def test_daemon_reload_runs_before_the_restart(self):
        result = self._run("tune", "NICE=-5")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.systemctl_calls()
        self.assertEqual(calls[0], "systemctl daemon-reload")
        self.assertEqual(calls[1], "systemctl restart llama-server")

    def test_repeated_value_is_already_configured(self):
        self.assertEqual(self._run("tune", "NICE=-5").returncode, 0)
        result = self._run("tune", "NICE=-5")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already configured: NICE=-5", result.stdout)
        self.assertEqual(self.nice_lines(), ["Nice=-5"])
        # Only the first tune restarted llama-server.
        restarts = [c for c in self.systemctl_calls() if c == "systemctl restart llama-server"]
        self.assertEqual(len(restarts), 1)

    def test_snapshot_covers_conf_and_dropin_absence(self):
        before = self.conf.read_bytes()
        self.assertEqual(self._run("tune", "NICE=-5").returncode, 0)
        self.assertEqual(self.snapshot.read_bytes(), before)
        # No drop-in existed before the tune: the snapshot says so.
        self.assertFalse((self.state / "llama-tune.snapshot.nice").exists())
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertFalse(self.pending.exists())


class NiceRestoreTests(NiceTuneHarness):
    def test_restore_puts_back_the_earlier_dropin(self):
        before = self.conf.read_bytes()
        self.assertEqual(self._run("tune", "NICE=-5").returncode, 0)
        self.assertEqual(self._run("tune", "NICE=0").returncode, 0)
        # The snapshot now holds the drop-in from before the second tune.
        self.assertEqual((self.state / "llama-tune.snapshot.nice").read_text(),
                         "[Service]\nNice=-5\n")
        result = self._run("tune", "restore")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("restored:", result.stdout)
        self.assertEqual(self.nice_lines(), ["Nice=-5"])
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertFalse(self.pending.exists())

    def test_restore_removes_the_dropin_when_the_snapshot_has_none(self):
        before = self.conf.read_bytes()
        self.assertEqual(self._run("tune", "NICE=-5").returncode, 0)
        self.assertTrue(self.dropin.exists())
        result = self._run("tune", "restore")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.dropin.exists())
        self.assertEqual(self.conf.read_bytes(), before)
        # Restoring again is a no-op.
        result = self._run("tune", "restore")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already restored", result.stdout)

    def test_restore_puts_back_a_preexisting_dropin_verbatim(self):
        self.dropin_dir.mkdir(parents=True)
        original = "[Service]\nNice=-2\n"
        self.dropin.write_text(original)
        self.assertEqual(self._run("tune", "NICE=-5").returncode, 0)
        self.assertEqual(self.nice_lines(), ["Nice=-5"])
        self.assertEqual((self.state / "llama-tune.snapshot.nice").read_text(), original)
        self.assertEqual(self._run("tune", "restore").returncode, 0)
        self.assertEqual(self.dropin.read_text(), original)


class NiceRollbackTests(NiceTuneHarness):
    def test_unhealthy_server_rolls_back_and_removes_the_dropin(self):
        before = self.conf.read_bytes()
        result = self._run("tune", "NICE=-5", FAKE_UNHEALTHY="1")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertIn("did not become healthy", result.stderr)
        # The drop-in is gone again and the conf is untouched.
        self.assertFalse(self.dropin.exists())
        self.assertEqual(self.conf.read_bytes(), before)
        # The rollback kept the first known-good state in the snapshot.
        self.assertEqual(self.snapshot.read_bytes(), before)
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        # The rollback restarted llama-server after a daemon-reload.
        calls = self.systemctl_calls()
        self.assertIn("systemctl daemon-reload", calls)
        self.assertIn("systemctl restart llama-server", calls)
        # A later restore sees the already-restored state.
        result = self._run("tune", "restore")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already restored", result.stdout)

    def test_killed_tune_recovers_the_dropin_on_the_next_run(self):
        before = self.conf.read_bytes()
        result = self._run("tune", "NICE=-5", FAKE_INTERRUPT="KILL")
        self.assertEqual(result.returncode, -9, result.stderr)
        self.assertEqual(self.nice_lines(), ["Nice=-5"])
        self.assertTrue(self.pending.exists())
        self.calls.unlink()
        # The next invocation rolls the leftover pending state back first,
        # then applies the new value.
        result = self._run("tune", "NICE=0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.nice_lines(), ["Nice=0"])
        self.assertEqual(self.conf.read_bytes(), before)
        self.assertFalse(self.pending.exists())
        self.assertEqual(self.snapshot.read_bytes(), before)
        calls = self.systemctl_calls()
        # rollback (daemon-reload + restart) ran before the new tune's own
        # daemon-reload + restart
        self.assertEqual(calls[:2], ["systemctl daemon-reload",
                                      "systemctl restart llama-server"])
        self.assertEqual(calls[2:4], ["systemctl daemon-reload",
                                      "systemctl restart llama-server"])


class MlockAndNiceShareTheSnapshotTests(NiceTuneHarness):
    def test_mlock_tune_snapshots_the_dropin_state_too(self):
        self.assertEqual(self._run("tune", "MLOCK=1").returncode, 0)
        self.assertIn("MLOCK=1", self.conf.read_text())
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertEqual(self._run("tune", "NICE=-5").returncode, 0)
        self.assertEqual(self.nice_lines(), ["Nice=-5"])
        # restore brings back the conf from before the NICE tune and removes
        # the drop-in (there was none before it).
        self.assertEqual(self._run("tune", "restore").returncode, 0)
        self.assertIn("MLOCK=1", self.conf.read_text())
        self.assertFalse(self.dropin.exists())


if __name__ == "__main__":
    unittest.main()
