"""Tests for Issue #971: the #966 log lookup is tolerant, race-safe and bounded.

A review of the first #971 attempt blocked it for three reasons, each covered
here:

1. Reading whole files strictly as UTF-8 let one partial multibyte character
   (a crash mid-write) make the whole file unreadable, so the read-back failed
   on every poll until rotation. Lines are now decoded one by one with
   replacement, malformed records are skipped, and a record glued to a half
   line by a crash is still found.
2. A rotation between the existence check and the open raised
   ``FileNotFoundError`` and abandoned the lookup. A vanished file is now
   skipped, and a rotation during the scan repeats the lookup.
3. Full-file reads had no read-side bound. The lookup now reads backwards in
   blocks under an explicit byte budget and parses only candidate lines.

Every test also checks the #966 promise under failure: an interrupted,
crashed, half-done or repeated step costs at most one duplicate line and never
loses an assessment.
"""

from __future__ import annotations

import builtins
import io
import json
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import modules.experiment_adoption_parts.failure as failure_mod
from tests.test_issue_971_log_fallback_covers_rotated_logs import (
    RotatedLogFallbackFixture,
    _utcnow,
)

_REAL_OPEN = builtins.open


class _CountingHandle:
    """Wraps a binary file handle and counts the bytes read through it."""

    def __init__(self, handle, counter: list[int]) -> None:
        self._handle = handle
        self._counter = counter

    def read(self, size: int = -1) -> bytes:
        data = self._handle.read(size)
        self._counter[0] += len(data)
        return data

    def __getattr__(self, name):
        return getattr(self._handle, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self._handle.close()


class LinesBackwardTests(unittest.TestCase):
    """The block-wise backward line reader against a plain forward split."""

    def _read(self, data: bytes, chunk: int, budget: int | None = None) -> list[bytes]:
        with patch.object(failure_mod, "_ASSESSMENT_LOG_SCAN_CHUNK_BYTES", chunk):
            return list(
                failure_mod._lines_backward(
                    io.BytesIO(data), len(data), [budget if budget is not None else len(data) + 1]
                )
            )

    def test_matches_a_forward_split_for_any_block_size(self):
        rng = random.Random(971)
        for _ in range(200):
            pieces = [
                bytes(rng.choice(b"ab\n\xc3\xa4") for _ in range(rng.randint(0, 40)))
                for _ in range(rng.randint(0, 6))
            ]
            data = b"".join(pieces)
            expected = [line for line in reversed(data.split(b"\n")) if line]
            for chunk in (1, 2, 3, 7, 64):
                self.assertEqual(self._read(data, chunk), expected, (data, chunk))

    def test_a_long_line_spanning_many_blocks_is_whole(self):
        data = b"first\n" + b"x" * 1000 + b"\nlast"
        self.assertEqual(self._read(data, 7), [b"last", b"x" * 1000, b"first"])

    def test_the_budget_stops_the_read_before_the_start_of_the_file(self):
        data = b"a" * 100 + b"\n" + b"b" * 100 + b"\n"
        lines = []
        with self.assertRaises(failure_mod._LogScanBudgetExhausted):
            with patch.object(failure_mod, "_ASSESSMENT_LOG_SCAN_CHUNK_BYTES", 16):
                for line in failure_mod._lines_backward(io.BytesIO(data), len(data), [150]):
                    lines.append(line)
        self.assertEqual(lines, [b"b" * 100])

    def test_a_file_that_shrank_under_the_reader_is_a_race(self):
        data = b"short\n"
        with self.assertRaises(failure_mod._LogScanRaced):
            list(failure_mod._lines_backward(io.BytesIO(data), 100, [1000]))


class _ScanFixture(RotatedLogFallbackFixture):
    """Shared helpers of the lookup and failure-safety tests."""

    def _lookup(self, service=None) -> str | None:
        service = service or self.fx.adoption_service
        return service._last_logged_fingerprint_from_log(self.experiment_id)

    def _fingerprints(self) -> list[str]:
        return [
            event["assessment_fingerprint"]
            for event in self._events("stale_adoption_assessment")
        ]

    def _append_raw(self, data: bytes, path: Path | None = None) -> None:
        with _REAL_OPEN(path or self._log_path(), "ab") as fh:
            fh.write(data)

    def _noise_line(self, message: str = "noise") -> bytes:
        return (
            json.dumps(
                {
                    "timestamp": _utcnow(),
                    "level": "INFO",
                    "logger": "nexus.experiment",
                    "message": message,
                    "experiment_id": self.experiment_id,
                    "phase": "execution",
                    "event": "noise",
                },
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")

    def _rotated(self, index: int) -> Path:
        active = self._log_path()
        return active.parent / f"{active.stem}-{index}{active.suffix}"

    def _rotate_all(self) -> None:
        """Rotate like the writer: -2 -> -3, -1 -> -2, active -> -1."""
        for index in range(failure_mod.DEFAULT_LOG_BACKUP_COUNT - 1, 0, -1):
            source = self._rotated(index)
            if source.exists():
                source.replace(self._rotated(index + 1))
        if self._log_path().exists():
            self._log_path().replace(self._rotated(1))


class TolerantBoundedLookupTests(_ScanFixture):

    # ---- 1. tolerant decoding / malformed records ----------------------

    def test_a_partial_multibyte_character_does_not_hide_older_assessments(self):
        self._assess(self.fx.adoption_service, "no run for this commit")
        expected = self._fingerprints()[-1]
        # A crash mid-write: half a UTF-8 character, then later lines.
        self._append_raw(b'{"timestamp": "2026-12-08T00:00:00Z", "message": "\xc3')
        self._append_raw(b"\n" + self._noise_line("äöü"))
        self._append_raw(b"\xff\xfe not utf-8 at all\n")

        self.assertEqual(self._lookup(), expected)

    def test_a_record_glued_to_a_crashed_half_line_is_read_back(self):
        """The reviewer's case: the read-back must not fail on every poll."""
        self._assess(self.fx.adoption_service, "no run for this commit")
        # A crash leaves a half line with a partial multibyte character and no
        # newline; the next verdict is appended directly behind it.
        service = self.fx.adoption_service
        real_write = type(service)._write_assessment_event

        def write_after_crash_debris(svc, *args, **kwargs):
            self._append_raw(b'{"timestamp": "2026-12-08T00:00:00Z", "message": "\xe2\x82')
            return real_write(svc, *args, **kwargs)

        with patch.object(type(service), "_write_assessment_event", write_after_crash_debris):
            self._assess(service, "still no run for this commit")
        glued = [
            line for line in self._log_path().read_bytes().split(b"\n")
            if line.startswith(b'{"timestamp": "2026-12-08T00:00:00Z"')
        ]
        self.assertEqual(len(glued), 1)
        self.assertIn(b"stale_adoption_assessment", glued[0])

        events = self._fingerprints()
        self.assertEqual(len(events), 1, "the glued line is not valid JSON on its own")
        # ... but the lookup recovers it, so the state was stored at once ...
        stored = self._stored_last_stale_assessment()
        self.assertIsNotNone(stored)
        self.assertNotEqual(stored, events[0])
        self.assertEqual(self._lookup(), stored)
        # ... and further polls (also a fresh process) log nothing more.
        assessments_before = self._log_path().read_bytes().count(b'"stale_adoption_assessment"')
        self._assess(self.fx.adoption_service, "still no run for this commit")
        self._clear_last_stale_assessment()
        self._assess(self._fresh_service(), "still no run for this commit")
        self.assertEqual(
            self._log_path().read_bytes().count(b'"stale_adoption_assessment"'),
            assessments_before,
        )
        self.assertEqual(self._stored_last_stale_assessment(), stored)

    def test_malformed_and_look_alike_records_are_skipped(self):
        self._assess(self.fx.adoption_service, "no run for this commit")
        expected = self._fingerprints()[-1]
        bad = [
            b"not json stale_adoption_assessment\n",
            b'["stale_adoption_assessment"]\n',
            # Wrong type of a required field.
            b'{"timestamp": 1, "level": "INFO", "logger": "x", "phase": "assessment",'
            b' "event": "stale_adoption_assessment", "assessment_fingerprint": "bad1"}\n',
            # The event name in a message, but another event.
            self._noise_line("stale_adoption_assessment mentioned here"),
            # The right event name in another phase.
            json.dumps(
                {
                    "timestamp": _utcnow(), "level": "INFO", "logger": "nexus.experiment",
                    "phase": "execution", "event": "stale_adoption_assessment",
                    "assessment_fingerprint": "bad2",
                }
            ).encode() + b"\n",
            b"\n\n   \n",
        ]
        for line in bad:
            self._append_raw(line)

        self.assertEqual(self._lookup(), expected)

    def test_a_legacy_event_behind_a_broken_tail_is_rebuilt(self):
        self._assess(self.fx.adoption_service, "no run for this commit")
        expected = self._fingerprints()[-1]
        lines = self._log_path().read_text(encoding="utf-8").splitlines()
        legacy = [
            json.dumps({k: v for k, v in json.loads(line).items() if k != "assessment_fingerprint"})
            for line in lines
        ]
        self._log_path().write_text("\n".join(legacy) + "\n", encoding="utf-8")
        self._append_raw(b'{"timestamp": "x", "message": "\xc3')

        self.assertEqual(self._lookup(), expected)

    # ---- 2. disappearing files / rotation races --------------------------

    def test_a_file_vanishing_between_check_and_open_does_not_abort(self):
        self._assess(self.fx.adoption_service, "no run for this commit")
        expected = self._fingerprints()[-1]
        self._rotate_all()
        self._append_raw(self._noise_line())  # new active file without an event
        active = str(self._log_path())

        def racing_open(path, *args, **kwargs):
            # The writer rotates right before the reader opens the active file.
            if str(path) == active and Path(active).exists():
                self._rotate_all()
            return _REAL_OPEN(path, *args, **kwargs)

        with patch.object(failure_mod, "open", racing_open, create=True):
            self.assertEqual(self._lookup(), expected)

    def test_a_rotation_mid_scan_returns_the_newest_event_not_a_stale_one(self):
        """Without race detection the scan would return the older verdict X."""
        self._assess(self.fx.adoption_service, "no run for this commit")  # X
        older = self._fingerprints()[-1]
        self._rotate_all()
        self._append_raw(self._noise_line())  # active: noise only, -1: X
        active = str(self._log_path())
        rotated_once = []

        def racing_open(path, *args, **kwargs):
            handle = _REAL_OPEN(path, *args, **kwargs)
            if str(path) == active and not rotated_once:
                rotated_once.append(True)
                # After the reader opened the active file: rotate and log Y.
                self._rotate_all()
                self._assess(self.fx.adoption_service, "still no run for this commit")
            return handle

        with patch.object(failure_mod, "open", racing_open, create=True):
            found = self._lookup()

        newest = self._fingerprints()
        self.assertEqual(len(newest), 2)
        self.assertNotEqual(newest[-1], older)
        self.assertEqual(found, newest[-1])

    def test_endless_rotation_gives_up_with_none(self):
        self._assess(self.fx.adoption_service, "no run for this commit")
        calls = []

        def changing_identity(path):
            calls.append(path)
            return (0, len(calls))  # a different file every time

        with patch.object(failure_mod, "_file_identity", changing_identity), \
                self.assertLogs("modules.experiment_adoption_service", "WARNING"):
            self.assertIsNone(self._lookup())
        self.assertEqual(len(calls), 2 * failure_mod._ASSESSMENT_LOG_SCAN_ATTEMPTS)

    def test_an_unreadable_active_file_never_falls_back_to_an_older_verdict(self):
        """Returning -1's older verdict could suppress a changed one: a lost line."""
        self._assess(self.fx.adoption_service, "no run for this commit")
        self._rotate_all()
        self._append_raw(self._noise_line())
        active = str(self._log_path())

        def denied_open(path, *args, **kwargs):
            if str(path) == active:
                raise PermissionError(13, "denied", active)
            return _REAL_OPEN(path, *args, **kwargs)

        with patch.object(failure_mod, "open", denied_open, create=True), \
                self.assertLogs("modules.experiment_adoption_service", "WARNING"):
            self.assertIsNone(self._lookup())

    # ---- 3. bounded reads ------------------------------------------------

    def _counting_open(self, counter: list[int]):
        def counting_open(path, mode="r", *args, **kwargs):
            return _CountingHandle(_REAL_OPEN(path, mode, *args, **kwargs), counter)
        return counting_open

    def test_the_newest_event_is_found_without_reading_the_whole_file(self):
        self._append_noise(2 * 1024 * 1024)
        self._assess(self.fx.adoption_service, "no run for this commit")
        expected = self._fingerprints()[-1]
        counter = [0]
        with patch.object(failure_mod, "open", self._counting_open(counter), create=True):
            self.assertEqual(self._lookup(), expected)
        self.assertLessEqual(counter[0], failure_mod._ASSESSMENT_LOG_SCAN_CHUNK_BYTES)

    def test_reads_stop_at_the_budget_and_the_answer_is_none(self):
        self._assess(self.fx.adoption_service, "no run for this commit")
        self._append_noise(256 * 1024)
        counter = [0]
        budget = 100 * 1024
        with patch.object(failure_mod, "_ASSESSMENT_LOG_SCAN_BUDGET_BYTES", budget), \
                patch.object(failure_mod, "open", self._counting_open(counter), create=True), \
                self.assertLogs("modules.experiment_adoption_service", "WARNING"):
            self.assertIsNone(self._lookup())
        self.assertLessEqual(counter[0], budget)
        self.assertGreater(counter[0], 0)

    def test_the_budget_covers_the_retained_log_set(self):
        self.assertGreaterEqual(
            failure_mod._ASSESSMENT_LOG_SCAN_BUDGET_BYTES,
            (failure_mod.DEFAULT_LOG_BACKUP_COUNT + 1) * failure_mod.DEFAULT_MAX_LOG_FILE_BYTES,
        )

    def test_the_budget_spans_all_files_of_one_lookup(self):
        self._assess(self.fx.adoption_service, "no run for this commit")
        for _ in range(failure_mod.DEFAULT_LOG_BACKUP_COUNT):
            self._rotate_all()
            self._append_noise(64 * 1024)
        counter = [0]
        budget = 3 * 64 * 1024
        with patch.object(failure_mod, "_ASSESSMENT_LOG_SCAN_BUDGET_BYTES", budget), \
                patch.object(failure_mod, "open", self._counting_open(counter), create=True), \
                self.assertLogs("modules.experiment_adoption_service", "WARNING"):
            self.assertIsNone(self._lookup())
        self.assertLessEqual(counter[0], budget)


class FailureSafetyTests(_ScanFixture):
    """Interrupted, crashed, half-done and repeated steps (#966 promise, #971)."""


    def _assess_n(self, service, reason: str, times: int) -> None:
        for _ in range(times):
            self._assess(service, reason)

    def _count(self) -> int:
        return len(self._events("stale_adoption_assessment"))

    def test_crash_after_the_write_before_the_state_then_rotation_and_noise(self):
        service = self.fx.adoption_service
        with patch.object(
            type(service), "_remember_logged_assessment", side_effect=RuntimeError("crash")
        ):
            with self.assertRaises(RuntimeError):
                self._assess(service, "no run for this commit")
        self.assertEqual(self._count(), 1)
        self.assertIsNone(self._stored_last_stale_assessment())
        # The process is gone; the log moves on before anyone polls again.
        self._rotate_active_log()
        self._append_noise(512 * 1024)

        fresh = self._fresh_service()
        self._assess_n(fresh, "no run for this commit", 3)
        self._assess_n(self._fresh_service(), "no run for this commit", 2)

        self.assertEqual(self._count(), 1, "the crash cost no duplicate here")
        self.assertIsNotNone(self._stored_last_stale_assessment())

    def test_a_half_written_event_is_logged_again_never_lost(self):
        service = self.fx.adoption_service
        log_path = self._log_path()

        def half_write(_svc, elog, experiment_id, assessment, fingerprint):
            line = json.dumps(
                {
                    "timestamp": _utcnow(), "level": "INFO", "logger": "nexus.experiment",
                    "phase": "assessment", "event": "stale_adoption_assessment",
                    "message": "ä" * 20, "assessment_fingerprint": fingerprint,
                },
                ensure_ascii=False,
            ).encode("utf-8")
            with _REAL_OPEN(log_path, "ab") as fh:
                fh.write(line[: len(line) // 2 + 1])  # stops inside the record

        with patch.object(type(service), "_write_assessment_event", half_write):
            self._assess(service, "no run for this commit")
        self.assertEqual(self._count(), 0)
        self.assertIsNone(self._stored_last_stale_assessment(), "no state without the event")

        self._assess_n(service, "no run for this commit", 3)

        self.assertEqual(self._count(), 1, "logged once more, completely")
        self.assertIsNotNone(self._stored_last_stale_assessment())

    def test_an_interrupted_read_back_only_delays_the_state(self):
        service = self.fx.adoption_service
        real_lookup = type(service)._last_logged_fingerprint_from_log
        calls = []

        def flaky_lookup(svc, experiment_id):
            calls.append(experiment_id)
            if len(calls) == 2:  # the read-back right after the write
                with patch.object(
                    type(svc), "_scan_for_last_assessment",
                    side_effect=OSError(5, "I/O error interrupted"),
                ):
                    return real_lookup(svc, experiment_id)
            return real_lookup(svc, experiment_id)

        with patch.object(type(service), "_last_logged_fingerprint_from_log", flaky_lookup), \
                self.assertLogs("modules.experiment_adoption_service", "WARNING"):
            self._assess(service, "no run for this commit")
        self.assertEqual(self._count(), 1)
        self.assertIsNone(self._stored_last_stale_assessment())

        # The next poll finds the event in the log: no duplicate, state repaired.
        self._assess_n(service, "no run for this commit", 2)
        self.assertEqual(self._count(), 1)
        self.assertIsNotNone(self._stored_last_stale_assessment())

    def test_an_exhausted_budget_costs_at_most_one_duplicate(self):
        service = self.fx.adoption_service
        self._assess(service, "no run for this commit")
        self._clear_last_stale_assessment()
        self._append_noise(256 * 1024)

        with patch.object(failure_mod, "_ASSESSMENT_LOG_SCAN_BUDGET_BYTES", 64 * 1024), \
                self.assertLogs("modules.experiment_adoption_service", "WARNING"):
            self._assess_n(self._fresh_service(), "no run for this commit", 3)

        # One duplicate (the event was out of reach), then the read-back of the
        # fresh line - at the end of the file - stored the state.
        self.assertEqual(self._count(), 2)
        self.assertIsNotNone(self._stored_last_stale_assessment())

    def test_repeated_polls_across_processes_and_changing_verdicts(self):
        reasons = ["no run for this commit"] * 3 + ["still no run"] * 3 + ["no run for this commit"] * 2
        for index, reason in enumerate(reasons):
            service = self._fresh_service() if index % 2 else self.fx.adoption_service
            if index == 4:
                self._rotate_active_log()
            self._assess(service, reason)

        # One line per change of verdict: A, B, A.
        fingerprints = self._fingerprints()
        self.assertEqual(len(fingerprints), 3)
        self.assertEqual(fingerprints[0], fingerprints[2])
        self.assertNotEqual(fingerprints[0], fingerprints[1])
        self.assertEqual(self._stored_last_stale_assessment(), fingerprints[-1])


if __name__ == "__main__":
    unittest.main()
