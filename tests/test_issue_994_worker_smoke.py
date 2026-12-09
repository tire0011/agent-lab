"""#994 (review follow-up for #991): startup smoke checks through the guarded
worker path. Each external CLI (claude, codex, vibe) must start with NoNewPrivs
set when run via GuardedWorker -> worker_command -> setpriv --no-new-privs.

The stub CLI records its own /proc/self/status NoNewPrivs line into the
working directory, so the check observes the real launched process; the
workers' on_process hook additionally reads /proc/<pid>/status of the process
they spawned (the setpriv wrapper execs into the CLI, same pid).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from modules import worker_smoke

STUB_CLI = textwrap.dedent('''\
    #!{python}
    import os, sys, time
    status = open("/proc/self/status", encoding="utf-8").read()
    line = next(l for l in status.splitlines() if l.startswith("NoNewPrivs:"))
    with open(os.path.join(os.getcwd(), "stub-nonewprivs.txt"), "w", encoding="utf-8") as fh:
        fh.write(line + "\\n")
        fh.write("argv0=" + sys.argv[0] + "\\n")
    print("stub cli ok", flush=True)
    time.sleep(0.2)
    ''')


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   check=True, capture_output=True)


class WorkerSmokeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / "agent"
        self.repo.mkdir()
        _git(self.repo, "init", "-q")
        self.wt = self.root / "wt"
        self.wt.mkdir()
        self.bin = self.root / "stub-cli"
        self.bin.write_text(STUB_CLI.format(python=sys.executable), encoding="utf-8")
        self.bin.chmod(0o755)

    @unittest.skipUnless(sys.platform == "linux", "/proc is Linux")
    def test_no_new_privs_reader(self):
        own = worker_smoke.no_new_privs(os.getpid())
        self.assertIn(own, ("0", "1"))
        self.assertIsNone(worker_smoke.no_new_privs(2 ** 22 + 12345))

    def test_inherited_no_new_privs_without_wrapper_does_not_pass(self):
        result = worker_smoke.SmokeResult(
            "codex", "codex", started=True, no_new_privs="1",
            argv_prefix=["codex", "exec"], exit_code=0,
        )
        self.assertFalse(result.ok)

    @unittest.skipUnless(sys.platform == "linux", "Linux NoNewPrivs + setpriv")
    def test_all_three_providers_start_with_no_new_privs_through_the_guard(self):
        for provider in worker_smoke.SMOKE_PROVIDERS:
            with self.subTest(provider=provider):
                (self.wt / "stub-nonewprivs.txt").unlink(missing_ok=True)
                result = worker_smoke.smoke_check_provider(
                    provider, str(self.wt), str(self.repo),
                    bins={provider: str(self.bin)}, timeout_seconds=60,
                )
                self.assertTrue(result.started, result.error)
                self.assertEqual(result.no_new_privs, "1")
                self.assertEqual(result.argv_prefix,
                                 ["/usr/bin/setpriv", "--no-new-privs", "--"])
                self.assertTrue(result.ok)
                # The stub itself (the exec'd CLI process) saw NoNewPrivs: 1.
                status = (self.wt / "stub-nonewprivs.txt").read_text(encoding="utf-8")
                self.assertIn("NoNewPrivs:\t1", status)

    @unittest.skipUnless(sys.platform == "linux", "Linux NoNewPrivs + setpriv")
    def test_run_all_reports_every_provider(self):
        results = worker_smoke.run_all(str(self.wt), str(self.repo),
                                       bins={p: str(self.bin) for p in worker_smoke.SMOKE_PROVIDERS},
                                       timeout_seconds=60)
        self.assertEqual([r.provider for r in results], list(worker_smoke.SMOKE_PROVIDERS))
        self.assertTrue(all(r.ok for r in results))

    def test_a_missing_cli_is_a_recorded_failure_not_a_crash(self):
        result = worker_smoke.smoke_check_provider(
            "codex", str(self.wt), str(self.repo),
            bins={"codex": str(self.root / "missing-cli")}, timeout_seconds=30,
        )
        # the setpriv wrapper starts with NoNewPrivs=1, but the CLI never ran
        self.assertTrue(result.started)
        self.assertEqual(result.no_new_privs, "1")
        self.assertNotEqual(result.exit_code, 0)
        self.assertFalse(result.ok)

    def test_main_reports_json_and_exit_code(self):
        code = worker_smoke.main([
            "--repo-root", str(self.repo), "--workdir", str(self.wt),
            "--bin", f"claude={self.bin}", "--bin", f"codex={self.bin}",
            "--bin", f"vibe={self.bin}", "--timeout", "60", "--json",
        ])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
