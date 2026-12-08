"""Review follow-up for #976 (#984): scripts/nexus-llama-model.sh.

Fixes for the blocking findings of the review that stopped the previous
attempt (each finding names the file it is about: scripts/nexus-llama-model.sh
and this test file):

1. Successful snapshot promotion honors the documented retention rules:
   the first known-good conf and the first known-good drop-in companion win
   (an existing llama-tune.snapshot / .nice / .nice.absent is never
   overwritten by a later successful tune), and only a legacy pre-#976
   snapshot without a companion gets the pending drop-in half promoted.
   Pinned with a legacy snapshot whose conf DIFFERS from the live conf and
   a later successful tune.
2. Snapshot finalization is a recoverable transaction: llama-tune.finalizing
   plus llama-tune.pending stay in place until BOTH halves (drop-in
   companion first, conf last) are finalized, so an interrupted, crashed or
   half-failed finalization is completed by the next invocation instead of
   being mistaken for a legacy snapshot. Pinned with a failed companion
   publication followed by a retry, crashes at each finalization step, and
   repeated runs.
3. dropin_get / write_dropin in scripts/nexus-llama-model.sh are
   section-aware: only Nice= assignments inside [Service] count as
   "already configured" and are rewritten (indented or whitespace-padded
   ones included); Nice= lines in other sections are preserved verbatim,
   so a conflicting padded value in a later section no longer suppresses a
   tune and no longer gets destroyed.

Also still pinned: the legacy pairing rule for failed tunes and "tune
restore" applying both halves as one state.

Deferred (VM only, not testable here): run bench_local_speed 3 times each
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
        self._install_transaction_fakes()

    def _install_transaction_fakes(self):
        """Fake mv/rm hooks to fail or hard-kill the script at chosen
        finalization steps of scripts/nexus-llama-model.sh:
        - FAKE_FAIL_COMPANION=1: publishing the drop-in companion
          ($PENDING.nice* -> $SNAPSHOT.nice*) fails.
        - FAKE_KILL_AFTER_COMPANION=KILL: the companion move happens, then
          the script is killed (crash between the two finalization halves).
        - FAKE_KILL_BEFORE_MARKER_REMOVAL=KILL: the script is killed just
          before llama-tune.finalizing is removed (last step).
        """
        snap = str(self.snapshot)
        fin = str(self.state / "llama-tune.finalizing")
        self._fake("mv", (
            'case "$*" in\n'
            f'  *"{snap}.nice"*)\n'
            '    [[ -z "$FAKE_FAIL_COMPANION" ]] || exit 1\n'
            '    /usr/bin/mv "$@" || exit 1\n'
            '    [[ -z "$FAKE_KILL_AFTER_COMPANION" ]] || kill -s "$FAKE_KILL_AFTER_COMPANION" "$PPID"\n'
            '    exit 0 ;;\n'
            'esac\n'
            'exec /usr/bin/mv "$@"\n'
        ))
        self._fake("rm", (
            'case "$*" in\n'
            f'  *"{fin}"*)\n'
            '    if [[ -n "$FAKE_KILL_BEFORE_MARKER_REMOVAL" ]]; then\n'
            '      kill -s "$FAKE_KILL_BEFORE_MARKER_REMOVAL" "$PPID"\n'
            '      exit 0\n'
            '    fi\n'
            '    ;;\n'
            'esac\n'
            'exec /usr/bin/rm "$@"\n'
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

    def test_nice_lines_outside_service_are_preserved_and_service_is_rewritten(self):
        self.seed_dropin("[Unit]\nDescription=x\nNice=-1\n\n[Service]\n  Nice=-2\nLimitNOFILE=65536\n")
        result = self._run("tune", "NICE=-4")
        self.assertEqual(result.returncode, 0, result.stderr)
        text = self.dropin.read_text()
        lines = text.splitlines()
        # The [Unit] Nice= line is preserved verbatim ...
        unit_idx = lines.index("[Unit]")
        self.assertEqual(lines[unit_idx + 2], "Nice=-1")
        # ... while [Service] gets exactly one Nice= line, right after its
        # header, replacing the old padded one.
        service_idx = lines.index("[Service]")
        self.assertEqual(lines[service_idx + 1], "Nice=-4")
        self.assertEqual(self.nice_lines(), ["Nice=-1", "Nice=-4"], text)
        self.assertIn("Description=x", text)
        self.assertIn("LimitNOFILE=65536", text)

    def test_conflicting_padded_nice_in_a_later_section_still_tunes(self):
        # Review finding: Nice=-2 in [Service] followed by " Nice = -5" in
        # [Unit] must not count as "already configured: NICE=-5".
        self.seed_dropin("[Service]\nNice=-2\n\n[Unit]\n Nice = -5\n")
        result = self._run("tune", "NICE=-5")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("tuned: NICE=-5", result.stdout)
        # llama-server was actually restarted (no premature exit).
        self.assertIn("systemctl restart llama-server", self.systemctl_calls())
        lines = self.dropin.read_text().splitlines()
        service_idx = lines.index("[Service]")
        self.assertEqual(lines[service_idx + 1], "Nice=-5")
        # The conflicting padded line in [Unit] survives untouched.
        self.assertIn(" Nice = -5", lines)
        self.assertEqual(self.nice_lines(), ["Nice=-5", " Nice = -5"])

    def test_nice_in_unit_section_alone_does_not_count_as_configured(self):
        self.seed_dropin("[Unit]\nNice=-5\n")
        result = self._run("tune", "NICE=-5")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("tuned: NICE=-5", result.stdout)
        text = self.dropin.read_text()
        self.assertEqual(text, "[Unit]\nNice=-5\n[Service]\nNice=-5\n")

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

    def test_successful_tune_keeps_a_different_legacy_conf_and_pairs_the_companion(self):
        # Review finding 1: the live conf differs from the legacy snapshot
        # conf; a later successful tune must retain the original conf and
        # still promote the drop-in half observed at its start.
        legacy_conf = self.conf.read_text().replace("CTX=16384", "CTX=8192")
        self.seed_legacy_snapshot(legacy_conf)
        result = self._run("tune", "NICE=-5")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("tuned: NICE=-5", result.stdout)
        # Retention: the legacy conf snapshot is kept, not replaced by the
        # live conf; the companion (.nice.absent - no drop-in existed at the
        # tune's start) is promoted next to it.
        self.assertEqual(self.snapshot.read_text(), legacy_conf)
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertFalse((self.state / "llama-tune.snapshot.nice").exists())
        self.assertFalse(self.pending.exists())
        self.assertFalse((self.state / "llama-tune.finalizing").exists())
        self.assertEqual(self.nice_lines(), ["Nice=-5"])
        # Restore applies the retained pair as one state.
        result = self._run("tune", "restore")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.conf.read_text(), legacy_conf)
        self.assertFalse(self.dropin.exists())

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


class TransactionalFinalizationTests(LlamaModelReviewHarness):
    """#984 review finding 2: snapshot finalization is a recoverable
    transaction - $FINALIZING + $PENDING survive until both halves (drop-in
    companion first, conf last) are finalized, and the next invocation
    completes an interrupted or failed finalization."""

    def legacy_conf(self) -> str:
        return self.conf.read_text().replace("CTX=16384", "CTX=8192")

    def finalizing(self) -> Path:
        return self.state / "llama-tune.finalizing"

    def test_failed_companion_publication_is_recovered_by_the_next_run(self):
        legacy = self.legacy_conf()
        self.seed_legacy_snapshot(legacy)
        result = self._run("tune", "NICE=-5", FAKE_FAIL_COMPANION="1")
        # The tune itself succeeded and stays applied; only the snapshot
        # transaction is incomplete and left recoverable.
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("WARNING", result.stderr)
        self.assertEqual(self.nice_lines(), ["Nice=-5"])
        self.assertTrue(self.finalizing().exists())
        self.assertTrue(self.pending.exists())
        self.assertEqual(self.snapshot.read_text(), legacy)
        self.assertFalse((self.state / "llama-tune.snapshot.nice").exists())
        self.assertFalse((self.state / "llama-tune.snapshot.nice.absent").exists())
        # The retry completes the transaction, then applies the new tune.
        result = self._run("tune", "NICE=0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("tuned: NICE=0", result.stdout)
        self.assertFalse(self.pending.exists())
        self.assertFalse(self.finalizing().exists())
        self.assertEqual(self.snapshot.read_text(), legacy)
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertEqual(self.nice_lines(), ["Nice=0"])

    def test_crash_between_companion_and_conf_finalization_recovers(self):
        legacy = self.legacy_conf()
        self.seed_legacy_snapshot(legacy)
        result = self._run("tune", "NICE=-5", FAKE_KILL_AFTER_COMPANION="KILL")
        self.assertEqual(result.returncode, -9, result.stderr)
        # Killed mid-finalization: the companion was promoted, the conf half
        # and the marker are still pending - all recoverable.
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertTrue(self.pending.exists())
        self.assertTrue(self.finalizing().exists())
        self.assertEqual(self.snapshot.read_text(), legacy)
        self.assertEqual(self.nice_lines(), ["Nice=-5"])
        # The next invocation completes the transaction (retention: legacy
        # conf kept), then applies the requested tune.
        result = self._run("tune", "NICE=0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.pending.exists())
        self.assertFalse(self.finalizing().exists())
        self.assertEqual(self.snapshot.read_text(), legacy)
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertEqual(self.nice_lines(), ["Nice=0"])

    def test_crash_before_marker_removal_recovers_idempotently(self):
        result = self._run("tune", "NICE=-5", FAKE_KILL_BEFORE_MARKER_REMOVAL="KILL")
        self.assertEqual(result.returncode, -9, result.stderr)
        # Both halves were finalized; only the marker removal was interrupted.
        snapshot_bytes = self.snapshot.read_bytes()
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertFalse(self.pending.exists())
        self.assertTrue(self.finalizing().exists())
        # The next run's recovery is a no-op that just removes the marker.
        result = self._run("tune", "NICE=0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.finalizing().exists())
        self.assertFalse(self.pending.exists())
        self.assertEqual(self.snapshot.read_bytes(), snapshot_bytes)
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertEqual(self.nice_lines(), ["Nice=0"])

    def test_crash_during_rollback_finalization_recovers(self):
        live = self.conf.read_text()
        legacy = self.legacy_conf()
        self.seed_legacy_snapshot(legacy)
        result = self._run("tune", "NICE=-5", FAKE_UNHEALTHY="1",
                           FAKE_KILL_AFTER_COMPANION="KILL")
        self.assertEqual(result.returncode, -9, result.stderr)
        # The rollback had restored conf and drop-in and was killed while
        # finalizing the first known-good pair.
        self.assertFalse(self.dropin.exists())
        self.assertEqual(self.conf.read_text(), live)
        self.assertEqual(self.snapshot.read_text(), legacy)
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertTrue(self.pending.exists())
        self.assertTrue(self.finalizing().exists())
        # The next invocation completes the finalization, then runs restore.
        result = self._run("tune", "restore")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("restored:", result.stdout)
        self.assertFalse(self.pending.exists())
        self.assertFalse(self.finalizing().exists())
        self.assertEqual(self.snapshot.read_text(), legacy)
        self.assertTrue((self.state / "llama-tune.snapshot.nice.absent").exists())
        self.assertEqual(self.conf.read_text(), legacy)
        self.assertFalse(self.dropin.exists())

    def test_repeated_runs_after_recovery_are_idempotent(self):
        legacy = self.legacy_conf()
        self.seed_legacy_snapshot(legacy)
        result = self._run("tune", "NICE=-5", FAKE_FAIL_COMPANION="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self._run("tune", "NICE=0").returncode, 0)
        # Running restore twice: the second is a no-op, no state churn.
        first = self._run("tune", "restore")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("restored:", first.stdout)
        second = self._run("tune", "restore")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIn("already restored", second.stdout)
        self.assertFalse(self.pending.exists())
        self.assertFalse(self.finalizing().exists())
        self.assertEqual(self.conf.read_text(), legacy)
        self.assertFalse(self.dropin.exists())


if __name__ == "__main__":
    unittest.main()
