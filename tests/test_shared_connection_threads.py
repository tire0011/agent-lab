"""Concurrent threads must not share one SQLite connection unlocked (2026-12-10).

Flaky CI on main (tests #966 and #731, three reverted merges) came from
"bad parameter or other API misuse": adoption threads used the
GitHubWorkTrackingService connection and the gate-repair reads of the
adoption connection at the same time without a lock.
"""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from modules.github_work_tracking import GitHubCIVerification, GitHubWorkTrackingService


class TrackingConnectionThreadsTests(unittest.TestCase):
    def test_parallel_lookups_never_hit_an_api_misuse(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        service = GitHubWorkTrackingService(
            db_path=str(Path(tmp.name) / "nexus.db"), repo_root=tmp.name, repository="o/r",
        )
        self.addCleanup(service.close)
        errors: list[BaseException] = []
        barrier = threading.Barrier(8)

        def work(n):
            try:
                barrier.wait(timeout=10)
                for i in range(200):
                    if n % 2:
                        service.record_ci_verification(
                            GitHubCIVerification(status="passed", commit_sha=f"sha-{n}-{i}"),
                            experiment_id=f"exp-{n}",
                        )
                    service.for_experiment(f"exp-{i}")
                    service.recorded_ci_details(f"sha-{n}-{i}")
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

        threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        self.assertEqual(errors, [])

    def test_each_thread_gets_its_own_connection_and_memory_keeps_one(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        service = GitHubWorkTrackingService(
            db_path=str(Path(tmp.name) / "nexus.db"), repo_root=tmp.name, repository="o/r",
        )
        self.addCleanup(service.close)
        seen = []
        thread = threading.Thread(target=lambda: seen.append(service._conn))
        thread.start()
        thread.join()
        self.assertIsNot(seen[0], service._conn)

        memory = GitHubWorkTrackingService(db_path=":memory:", repo_root=tmp.name, repository="o/r")
        self.addCleanup(memory.close)
        seen = []
        thread = threading.Thread(target=lambda: seen.append(memory._conn))
        thread.start()
        thread.join()
        self.assertIs(seen[0], memory._conn)


if __name__ == "__main__":
    unittest.main()
