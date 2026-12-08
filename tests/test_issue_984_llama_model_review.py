"""Review follow-up for #976 (#984): scripts/nexus-llama-model.sh.

Three deferred review findings from the PR #983 review; the VM benchmark is
not part of this file (see the bottom):

- Snapshot/drop-in pairing with a legacy snapshot: a llama-tune.snapshot
  written before #976 (an MLOCK-only tune) has no .nice/.nice.absent
  companion. The first tune afterwards promotes the drop-in state observed
  at its start next to the older conf, and once a companion exists it is
  never overwritten - the first known-good drop-in state wins, like the conf.
  The pairing rule is documented in the script and pinned here: a failed
  tune on a legacy snapshot keeps the old conf and promotes the drop-in
  half, a later tune does not replace an existing companion, and "tune
  restore" applies both halves as one state.
- write_dropin / dropin_get agree on what a Nice= line is (#984): indented
  or whitespace-padded Nice= lines ("  Nice=-5", "Nice = -5") are detected
  as "already configured", so the script does not restart llama-server
  needlessly, and they are removed again when a different value is tuned.
- Deferred (VM only, not testable here): run bench_local_speed 3 times each
  with NICE=0 and NICE=-5 while a pytest file runs at the same time, apply
  the 10 % rule, and post the numbers on #699.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_SCRIPT = ROOT / "scripts" / "nexus-llama-model.sh"

BASE_CONF = "MODEL_DIR={models}\nMODEL=base.gguf\nCTX=16384\nTHREADS=2\nPARALLEL=1\nPORT=8080\n"

NICE_LINE_RE = re.compile(r"^\s*Nice\s*=")


class LlamaModelReviewHarness(unittest.TestCase):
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
            'if [[ "$1" == "daemon-reload" ]]; then\n'
            f'    reloads=$(grep -c "^systemctl daemon-reload" "{self.calls}")\n'
            '    [[ " $FAKE_FAILED_RELOADS " != *" $reloads "* ]] || exit 1\n'
            'fi\n'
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

    def seed_dropin(self, text: str):
        self.dropin_dir.mkdir(parents=True, exist_ok=True)
        self.dropin.write_text(text)

    def seed_legacy_snapshot(self, conf_text: str | None = None):
        """A pre-#976 snapshot: conf only, no .nice/.nice.absent companion."""
        self.state.mkdir(parents=True, exist_ok=True)
        self.snapshot.write_text(conf_text if conf_text is not None
                                 else self.conf.read_text())

    def dropin_lines(self) -> list[str]:
        if not self.dropin.exists():
            return []
        return self.dropin.read_text().splitlines()

    def nice_lines(self) -> list[str]:
        return [line for line in self.dropin_lines() if NICE_LINE_RE.match(line)]

    def systemctl_calls(self) -> list[str]:
        if not self.calls.exists():
            return []
        return [line for line in self.calls.read_text().splitlines()
                if line.startswith("systemctl ")]


class FormattedNiceLineTests(LlamaModelReviewHarness):
    """#984 finding 2: detection and removal both accept indented/padded Nice=."""

    def test_indented_nice_line_counts_as_already_configured(self):
        self.seed_dropin("[Service]\n  Nice=-5\nLimitNOFILE=65536\n")
        result = self._run("tune", "NICE=-5")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already configured: NICE=-5", result.stdout)
        # No restart, no daemon-reload, drop-in untouched.
        self.assertEqual(self.systemctl_calls(), [])
        self.assertEqual(self.dropin.read_text(), "[Service]\n  Nice=-5\nLimitNOFILE=65536\n")

    def test_whitespace_padded_nice_line_counts_as_already_configured(self):
        self.seed_dropin("[Service]\nNice = -3  \n")
        result = self._run("tune", "NICE=-3")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already configured: NICE=-3", result.stdout)
        self.assertEqual(self.systemctl_calls(), [])

    def test_padded_nice_line_with_a_different_value_still_tunes(self):
        self.seed_dropin("[Service]\n  Nice = -5\nLimitNOFILE=65536\n")
        result = self._run("tune", "NICE=0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("tuned: NICE=0", result.stdout)
        # Exactly one Nice= line remains: the old padded one was removed.
        self.assertEqual(self.nice_lines(), ["Nice=0"], self.dropin.read_text())
        self.assertEqual(self.dropin.read_text(),
                         "[Service]\nNice=0\nLimitNOFILE=65536\n")

    def test_nice_lines_in_any_section_are_removed_and_rewritten_once(self):
        self.seed_dropin("[Unit]\nDescription=x\nNice=-1\n\n[Service]\n  Nice=-2\nLimitNOFILE=65536\n")
        result = self._run("tune", "NICE=-4")
        self.assertEqual(result.returncode, 0, result.stderr)
        text = self.dropin.read_text()
        self.assertEqual(self.nice_lines(), ["Nice=-4"], text)
        self.assertIn("Description=x", text)
        self.assertIn("LimitNOFILE=65536", text)
        # The single Nice= line sits in the [Service] section.
        service_idx = text.splitlines().index("[Service]")
        self.assertEqual(text.splitlines()[service_idx + 1], "Nice=-4")

    def test_indented_service_header_still_receives_the_nice_line(self):
        self.seed_dropin("[Unit]\nDescription=x\n\n  [Service]\nLimitNOFILE=65536\n")
        result = self._run("tune", "NICE=-5")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = self.dropin.read_text().splitlines()
        self.assertEqual(self.nice_lines(), ["Nice=-5"])
        self.assertEqual(lines[lines.index("  [Service]") + 1], "Nice=-5")


class LegacySnapshotPairingTests(LlamaModelReviewHarness):
    """#984 finding 1: a pre-#976 snapshot has no drop-in companion yet."""

    def test_failed_tune_on_legacy_snapshot_promotes_the_dropin_half(self):
        legacy_conf = self.conf.read_text()
        self.seed_legacy_snapshot(legacy_conf)
        self.assertFalse((self.state / "llama-tune.snapshot.nice").exists())
        self.assertFalse((self.state / "llama-tune.snapshot.nice.absent").exists())
        result = self._run("tune", "NICE=-5", FAKE_UNHEALTHY="1")
        self.assertEqual(result.returncode, 4, result.stderr)
        # The legacy conf snapshot is kept as first known-good ...
        self.assertEqual(self.snapshot.read_text(), legacy_conf)
        # ... and the drop-in state from the tune's start is promoted next
        # to it: no drop-in existed, so .nice.absent.
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertFalse((self.state / "llama-tune.snapshot.nice").exists())
        self.assertFalse(self.dropin.exists())
        self.assertFalse(self.pending.exists())
        # The pair is consistent: restore is a no-op.
        result = self._run("tune", "restore")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already restored", result.stdout)

    def test_legacy_snapshot_pairs_a_preexisting_dropin_on_failed_tune(self):
        legacy_conf = self.conf.read_text()
        self.seed_legacy_snapshot(legacy_conf)
        original_dropin = "[Service]\n  Nice=-2\nLimitNOFILE=65536\n"
        self.seed_dropin(original_dropin)
        result = self._run("tune", "NICE=-5", FAKE_UNHEALTHY="1")
        self.assertEqual(result.returncode, 4, result.stderr)
        # The promoted companion is the drop-in as it was at the tune's
        # start (paired with the conf current at that moment).
        self.assertEqual((self.state / "llama-tune.snapshot.nice").read_text(),
                         original_dropin)
        self.assertEqual(self.dropin.read_text(), original_dropin)
        self.assertEqual(self.snapshot.read_text(), legacy_conf)
        # Restore applies both halves: already restored here.
        result = self._run("tune", "restore")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already restored", result.stdout)

    def test_existing_companion_is_never_overwritten_by_a_later_tune(self):
        legacy_conf = self.conf.read_text()
        self.seed_legacy_snapshot(legacy_conf)
        # First tune fails and promotes .nice.absent.
        result = self._run("tune", "NICE=-5", FAKE_UNHEALTHY="1")
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        # A drop-in appears by other means, and the next tune fails too.
        self.seed_dropin("[Service]\nNice=-1\n")
        result = self._run("tune", "NICE=0", FAKE_UNHEALTHY="1")
        self.assertEqual(result.returncode, 4, result.stderr)
        # The first known-good companion still wins.
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertFalse((self.state / "llama-tune.snapshot.nice").exists())
        self.assertEqual(self.snapshot.read_text(), legacy_conf)
        # Rollback restored the drop-in from the pending state.
        self.assertEqual(self.dropin.read_text(), "[Service]\nNice=-1\n")
        # Restore applies the snapshotted pair: conf unchanged, drop-in gone.
        result = self._run("tune", "restore")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.conf.read_text(), legacy_conf)
        self.assertFalse(self.dropin.exists())

    def test_successful_tune_on_legacy_snapshot_pairs_both_halves(self):
        legacy_conf = self.conf.read_text()
        self.seed_legacy_snapshot(legacy_conf)
        result = self._run("tune", "NICE=-5")
        self.assertEqual(result.returncode, 0, result.stderr)
        # Conf and drop-in companion moved into the snapshot together.
        self.assertEqual(self.snapshot.read_text(), legacy_conf)
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertEqual(self.nice_lines(), ["Nice=-5"])
        # Restore applies the pair: drop-in removed, conf back to the snapshot.
        result = self._run("tune", "restore")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.dropin.exists())
        self.assertEqual(self.conf.read_text(), legacy_conf)

    def test_legacy_snapshot_is_accepted_by_restore_without_a_companion(self):
        # A pre-#976 snapshot alone (no tune since): restore treats the
        # drop-in as matching and only writes the conf back.
        legacy_conf = self.conf.read_text().replace("CTX=16384", "CTX=8192")
        self.seed_legacy_snapshot(legacy_conf)
        self.seed_dropin("[Service]\nNice=-5\n")
        result = self._run("tune", "restore")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("restored:", result.stdout)
        self.assertEqual(self.conf.read_text(), legacy_conf)
        # No companion existed, so the drop-in is left alone.
        self.assertEqual(self.dropin.read_text(), "[Service]\nNice=-5\n")


if __name__ == "__main__":
    unittest.main()
