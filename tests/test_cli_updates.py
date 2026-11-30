"""Weekly update of the coding-agent CLIs (owner rule 2026-11-22)."""

from __future__ import annotations

import os
import sqlite3
import stat
import sys
import tempfile
import textwrap
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from modules import cli_updates

FAKE = textwrap.dedent("""\
    #!{python}
    import os, sys
    state = os.path.join(os.path.dirname(sys.argv[0]), "{name}.version")
    v = open(state).read().strip() if os.path.exists(state) else "1.0"
    if sys.argv[1:] == ["--version"]:
        print("{name} " + v)
    elif "{fail}" == "yes":
        print("network down", file=sys.stderr); sys.exit(1)
    else:
        open(state, "w").write("{new}")
""")


class CliUpdateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bin = Path(tmp.name)
        self.db = str(self.bin / "agent.db")
        env = mock.patch.dict(os.environ, {"PATH": str(self.bin), "NEXUS_CLI_UPDATE": "1"})
        env.start()
        self.addCleanup(env.stop)
        local = mock.patch.object(cli_updates, "_LOCAL_BIN", self.bin / "none")
        local.start()
        self.addCleanup(local.stop)
        releases = mock.patch.object(cli_updates, "CODEX_RELEASES", self.bin / "no-codex" / "releases")
        releases.start()
        self.addCleanup(releases.stop)

    def fake(self, name, *, new="2.0", fail="no", updater=None):
        for tool in {name, updater or name}:
            path = self.bin / tool
            path.write_text(FAKE.format(python=sys.executable, name=name, new=new, fail=fail))
            path.chmod(path.stat().st_mode | stat.S_IEXEC)

    def test_updates_installed_clis_once_a_week_and_reports_versions(self):
        self.fake("claude")
        self.fake("codex", new="1.0")
        now = datetime(2026, 11, 22, tzinfo=timezone.utc)
        summary = cli_updates.update_all(self.db, now)
        self.assertIn("claude claude 1.0 -> claude 2.0", summary)
        self.assertIn("codex unchanged", summary)
        self.assertNotIn("vibe", summary)  # not installed: skipped
        self.assertIsNone(cli_updates.update_all(self.db, now + timedelta(days=6)))
        self.assertIsNotNone(cli_updates.update_all(self.db, now + timedelta(days=7)))

    def test_a_failed_update_is_reported_and_still_counts_as_this_weeks_run(self):
        self.fake("claude", fail="yes")
        now = datetime(2026, 11, 22, tzinfo=timezone.utc)
        summary = cli_updates.update_all(self.db, now)
        self.assertIn("claude update failed (network down), still claude 1.0", summary)
        self.assertIsNone(cli_updates.update_all(self.db, now + timedelta(hours=1)))

    def test_old_codex_releases_go_current_and_one_previous_stay(self):
        """2026-11-30: every codex update left its release behind (1.3 GB)."""
        releases = self.bin / "standalone" / "releases"
        for age, name in enumerate(["0.172.0", "0.171.0", "0.147.0", "0.140.0"]):
            (releases / name / "bin").mkdir(parents=True)
            past = 1_000_000 - age * 1000
            os.utime(releases / name, (past, past))
        (releases.parent / "current").symlink_to(releases / "0.172.0")
        self.assertEqual(cli_updates.prune_codex_releases(releases), 2)
        self.assertEqual(sorted(p.name for p in releases.iterdir()), ["0.171.0", "0.172.0"])

    def test_codex_releases_stay_without_a_readable_current(self):
        releases = self.bin / "standalone" / "releases"
        for name in ["0.172.0", "0.171.0", "0.147.0"]:
            (releases / name).mkdir(parents=True)
        self.assertEqual(cli_updates.prune_codex_releases(releases), 0)
        self.assertEqual(len(list(releases.iterdir())), 3)

    def test_switched_off_does_nothing(self):
        self.fake("claude")
        with mock.patch.dict(os.environ, {"NEXUS_CLI_UPDATE": "0"}):
            self.assertIsNone(cli_updates.update_all(self.db))
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(conn.execute("SELECT name FROM sqlite_master").fetchall(), [])


if __name__ == "__main__":
    unittest.main()
