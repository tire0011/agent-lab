"""Pin MLOCK=0 as the decided default on agent-lab-vm (#1050, part 2 of #975).

PR #980 measured MLOCK=1 at 2.349 tok/s against 2.793 tok/s for MLOCK=0
(-15.9 %) on the VM, and the deployed llama-server binary has no --mlock
flag, so the decided default is MLOCK=0 (DECISIONS.md D-029). This file pins
that default without touching the live llama-server:

- With no MLOCK in the environment, the conf, or the tune state,
  `scripts/nexus-llama-start.sh` builds a command line WITHOUT --mlock - both
  when the installed binary would accept the flag and when it would not
  (dry-run harness pattern from tests/test_issue_987_llama_crashloop_guard.py).
- The tune machinery reports MLOCK=0 from an empty state: applying the
  default with `tune MLOCK=0` succeeds with no prior MLOCK anywhere and the
  reported configuration (`list`) then shows MLOCK=0. Note: `tune show` is
  not a supported subcommand on main (see
  docs/measurements/975_mlock_decision.md), so the reported tune state is
  read through `list` and the start-script dry run instead.
- DECISIONS.md carries the decision line.

No script is modified by this change: the default already exists on main
(`scripts/nexus-llama-start.sh` sets MLOCK="0").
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
DECISIONS = ROOT / "DECISIONS.md"

DECISION_LINE = (
    "MLOCK stays 0 on agent-lab-vm "
    "(#975: -15.9 % tok/s; the deployed binary has no --mlock)"
)

# Same conf the #987 harness uses, but WITHOUT any MLOCK line: "no MLOCK in
# the env or the tune state" starts from here.
BASE_CONF = "MODEL_DIR={models}\nMODEL=base.gguf\nCTX=16384\nTHREADS=2\nPARALLEL=1\nPORT=8080\n"

MLOCK_HELP = "  --mlock                  use memory locking\n"
NO_MLOCK_HELP = "  --no-mlock               use this instead of --mlock on older builds\n"


def env_without_mlock(extra: dict[str, str]) -> dict[str, str]:
    """The process environment with no MLOCK in it, plus the given overrides."""
    env = {k: v for k, v in os.environ.items() if k != "MLOCK"}
    env.update(extra)
    return env


class StartScriptMlockDefaultTests(unittest.TestCase):
    """With no MLOCK anywhere, nexus-llama-start.sh must not pass --mlock."""

    def _start_args(self, mlock_help: str):
        """Dry-run the start script with no MLOCK in env, conf, or tune state.

        Returns (argv, stderr) of the llama-server command line that would
        be exec'd.
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models = tmp_path / "m"
            models.mkdir()
            (models / "base.gguf").write_text("main")
            conf = tmp_path / "llama.env"
            conf.write_text(BASE_CONF.format(models=models))  # no MLOCK= line
            state = tmp_path / "state"  # tune state exists but is empty
            state.mkdir()
            self.assertFalse(any(state.iterdir()), "precondition: empty tune state")
            calls = tmp_path / "calls.log"
            fake = tmp_path / "llama-server"
            fake.write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "${1:-}" == "--help" ]]; then\n'
                f'    echo help >> "{calls}"\n'
                f'    printf %s "{mlock_help}"\n'
                "    exit 0\n"
                "fi\n"
                'echo "$@"\n'
            )
            fake.chmod(0o755)
            out = subprocess.run(
                ["bash", str(START_SCRIPT)], capture_output=True, text=True,
                env=env_without_mlock({
                    "NEXUS_LLAMA_CONF": str(conf),
                    "NEXUS_LLAMA_STATE_DIR": str(state),
                    "LLAMA_SERVER_BIN": str(fake),
                }),
            )
        self.assertEqual(out.returncode, 0, out.stderr)
        return shlex.split(out.stdout), out.stderr

    def test_no_mlock_anywhere_builds_command_line_without_mlock_even_if_supported(self):
        # The binary accepts --mlock, but the decided default MLOCK=0 means the
        # flag is never added - and the capability probe is not even needed.
        args, _ = self._start_args(MLOCK_HELP)
        self.assertNotIn("--mlock", args)

    def test_no_mlock_anywhere_builds_command_line_without_mlock_if_unsupported(self):
        # The deployed binary has no --mlock; the default must not pass it and
        # must not even warn (MLOCK is not 1, so the probe is skipped).
        args, err = self._start_args(NO_MLOCK_HELP)
        self.assertNotIn("--mlock", args)
        self.assertNotIn("WITHOUT --mlock", err)

    def test_start_script_source_default_is_mlock_zero(self):
        match = re.search(r'^MLOCK="([01])"', START_SCRIPT.read_text(), re.M)
        self.assertIsNotNone(match, "MLOCK default assignment not found in nexus-llama-start.sh")
        self.assertEqual(match.group(1), "0", "the decided default must be MLOCK=0 (#1050)")


class TuneStateMlockDefaultTests(unittest.TestCase):
    """With no MLOCK in the conf or the tune state, the tune default is 0."""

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
        self.conf.write_text(BASE_CONF.format(models=self.models))  # no MLOCK= line
        self.state = self.dir / "state"
        self.state.mkdir()  # empty: no llama-tune.snapshot, no pending state
        self.snapshot = self.state / "llama-tune.snapshot"
        self.dropin_dir = self.dir / "llama-server.service.d"
        self.calls = self.dir / "calls.log"
        self._fake("systemctl", f'echo "systemctl $*" >> "{self.calls}"\n')
        self._fake("logger", f'echo "logger $*" >> "{self.calls}"\n')
        self._fake("curl", (
            f'echo "curl $*" >> {self.calls}\n'
            'case "$*" in\n'
            '  */health*) exit 0;;\n'
            'esac'
        ))
        self._fake("llama-server", (
            'if [[ "${1:-}" == "--help" ]]; then\n'
            f'    printf %s "{MLOCK_HELP}"\n'
            '    exit 0\n'
            'fi\n'
        ))

    def _fake(self, name, body):
        path = self.bin / name
        path.write_text("#!/usr/bin/env bash\n" + body + "\n")
        path.chmod(0o755)

    def _run(self, *args, **env):
        full = {
            **env_without_mlock({}),
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "NEXUS_LLAMA_CONF": str(self.conf),
            "NEXUS_LLAMA_MODEL_DIR": str(self.models),
            "NEXUS_LLAMA_STATE_DIR": str(self.state),
            "NEXUS_LLAMA_DROPIN_DIR": str(self.dropin_dir),
            "NEXUS_LLAMA_TUNE_HEALTH_WAIT": "1",
            **env,
        }
        return subprocess.run(["bash", str(MODEL_SCRIPT), *args], env=full,
                              capture_output=True, text=True, timeout=10)

    def test_nothing_configured_means_no_mlock_in_conf_or_tune_state(self):
        self.assertNotRegex(self.conf.read_text(), r"(?m)^MLOCK=")
        self.assertFalse(self.snapshot.exists())
        self.assertEqual(list(self.state.iterdir()), [])

    def test_tune_reports_mlock_zero_from_empty_state(self):
        # The decided default is MLOCK=0: applying it needs no prior MLOCK in
        # the env or the tune state, and the reported configuration then shows
        # MLOCK=0 (`tune show` is unsupported on main, so `list` is the read
        # path - see docs/measurements/975_mlock_decision.md).
        result = self._run("tune", "MLOCK=0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("tuned: MLOCK=0", result.stdout)
        self.assertRegex(self.conf.read_text(), r"(?m)^MLOCK=0$")
        listing = self._run("list")
        self.assertEqual(listing.returncode, 0, listing.stderr)
        self.assertRegex(listing.stdout, r"(?m)^  MLOCK=0$")

    def test_default_tune_never_writes_mlock_1(self):
        self.assertEqual(self._run("tune", "MLOCK=0").returncode, 0)
        self.assertNotRegex(self.conf.read_text(), r"(?m)^MLOCK=1$")
        self.assertNotRegex(self.snapshot.read_text(), r"(?m)^MLOCK=1$")


class DecisionsEntryTests(unittest.TestCase):
    def test_decisions_md_records_the_mlock_zero_default(self):
        self.assertIn(DECISION_LINE, DECISIONS.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
