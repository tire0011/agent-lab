"""Count ``GateRepairReconciler tick`` heartbeats in agent-api logs (#889).

Post-deploy verification helper for #887: after deploying a change that
touches the gate self-repair, the 60 s tick cadence of ``GateRepairReconciler``
in the deployed agent-api process is measured from the journal, e.g.

    journalctl -u agent-api --since "30 min ago" \
        | python scripts/verify_gate_repair_ticks.py

or against saved log files:

    python scripts/verify_gate_repair_ticks.py /var/log/agent-api.log ...

The heartbeat message is exactly ``GateRepairReconciler tick``; the outcome
lines ``GateRepairReconciler tick done (...)`` and ``GateRepairReconciler
tick failed`` are counted separately so only heartbeats feed the cadence
math. Matching is a plain substring/regex search with no end-of-line anchor,
so the count still works when the log formatter appends trailing fields
after the message (#889). When heartbeat lines carry a parseable timestamp
(journalctl ``short``/``short-iso`` prefix or the API's own ``%(asctime)s``
prefix), the span and mean interval between heartbeats are reported and
compared against the expected cadence. Stdlib only; safe to run on the VM.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Iterator, TextIO

TICK_PHRASE = "GateRepairReconciler tick"
HEARTBEAT = "heartbeat"
DONE = "done"
FAILED = "failed"

# Outcome lines continue the heartbeat phrase with " done"/" failed"; the
# word boundary keeps trailing fields like "done_something=1" from being
# misread as an outcome line.
_OUTCOME_RE = re.compile(r"GateRepairReconciler tick (done|failed)\b")

# journalctl -o short-iso / the API's own %(asctime)s prefix.
_ISO_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:?\d{2})?"
)
# journalctl default "short" prefix: "Nov 19 12:34:56 host unit[pid]: ...".
_SYSLOG_RE = re.compile(r"\b([A-Z][a-z]{2})\s+(\d{1,2})\s+(\d{2}:\d{2}:\d{2})\b")
_MONTHS = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}


def classify_line(line: str) -> str | None:
    """Classify one log line: heartbeat, done, failed, or None.

    No end-of-line anchor is used, so a heartbeat followed by trailing
    formatter fields is still classified as a heartbeat (#889).
    """
    if TICK_PHRASE not in line:
        return None
    match = _OUTCOME_RE.search(line)
    if match:
        return DONE if match.group(1) == "done" else FAILED
    return HEARTBEAT


def _parse_iso(match: re.Match) -> datetime | None:
    date_part, time_part, frac, _tz = match.groups()
    micro = int((frac or "0").ljust(6, "0")[:6])
    try:
        return datetime.fromisoformat(f"{date_part}T{time_part}").replace(
            microsecond=micro
        )
    except ValueError:
        return None


def _parse_syslog(match: re.Match, default_year: int | None) -> datetime | None:
    month = _MONTHS.get(match.group(1))
    if month is None:
        return None
    year = default_year if default_year is not None else datetime.now().year
    try:
        stamp = datetime.strptime(
            f"{year}-{month:02d}-{int(match.group(2)):02d} {match.group(3)}",
            "%Y-%m-%d %H:%M:%S",
        )
    except ValueError:
        return None
    # Syslog timestamps carry no year; if assuming the current year lands in
    # the future, the log is from the previous year (Dec/Jan rollover).
    if default_year is None and stamp > datetime.now() + timedelta(days=2):
        stamp = stamp.replace(year=year - 1)
    return stamp


def parse_timestamp(line: str, default_year: int | None = None) -> datetime | None:
    """Return the earliest timestamp found in a log line, if any.

    Timestamps are used only for intervals between heartbeats, so the
    timezone of an ISO offset is dropped and the wall clock is kept as
    written; that keeps all lines comparable as long as the offset is
    constant across the file, which it is for one journal window.
    """
    candidates: list[tuple[int, datetime]] = []
    for match in _ISO_RE.finditer(line):
        stamp = _parse_iso(match)
        if stamp is not None:
            candidates.append((match.start(), stamp))
    for match in _SYSLOG_RE.finditer(line):
        stamp = _parse_syslog(match, default_year)
        if stamp is not None:
            candidates.append((match.start(), stamp))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


@dataclass
class TickSummary:
    lines_read: int = 0
    heartbeats: int = 0
    done: int = 0
    failed: int = 0
    heartbeat_times: list[datetime] = field(default_factory=list)

    @property
    def tick_lines(self) -> int:
        return self.heartbeats + self.done + self.failed

    @property
    def span_seconds(self) -> float | None:
        if len(self.heartbeat_times) < 2:
            return None
        return (self.heartbeat_times[-1] - self.heartbeat_times[0]).total_seconds()

    @property
    def mean_interval_seconds(self) -> float | None:
        span = self.span_seconds
        if span is None or span <= 0:
            return None
        return span / (len(self.heartbeat_times) - 1)

    def expected_heartbeats(self, interval: float) -> float | None:
        span = self.span_seconds
        if span is None or interval <= 0:
            return None
        return span / interval + 1


def summarize(
    lines: Iterable[str], default_year: int | None = None
) -> TickSummary:
    """Count tick lines in ``lines`` and collect heartbeat timestamps."""
    summary = TickSummary()
    for line in lines:
        summary.lines_read += 1
        kind = classify_line(line)
        if kind == HEARTBEAT:
            summary.heartbeats += 1
            stamp = parse_timestamp(line, default_year)
            if stamp is not None:
                summary.heartbeat_times.append(stamp)
        elif kind == DONE:
            summary.done += 1
        elif kind == FAILED:
            summary.failed += 1
    summary.heartbeat_times.sort()
    return summary


def _read_lines(paths: list[str]) -> Iterator[str]:
    if not paths or paths == ["-"]:
        yield from sys.stdin
        return
    for raw in paths:
        with open(raw, "r", encoding="utf-8", errors="replace") as handle:
            yield from handle


def _report(summary: TickSummary, interval: float) -> str:
    lines = [
        f"lines_read={summary.lines_read}",
        f"tick_lines={summary.tick_lines} "
        f"(heartbeats={summary.heartbeats} done={summary.done} failed={summary.failed})",
    ]
    span = summary.span_seconds
    if span is not None:
        lines.append(
            f"heartbeat_window={summary.heartbeat_times[0]} .. "
            f"{summary.heartbeat_times[-1]} span_seconds={span:.1f}"
        )
        mean = summary.mean_interval_seconds
        expected = summary.expected_heartbeats(interval)
        if mean is not None:
            lines.append(f"heartbeat_mean_interval_seconds={mean:.1f}")
        if expected is not None:
            lines.append(
                f"expected_heartbeats_at_interval={expected:.1f} (interval={interval:.0f}s)"
            )
    else:
        lines.append("heartbeat timestamps not parseable; cadence not computed")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Count GateRepairReconciler tick heartbeats in agent-api logs "
            "regardless of trailing fields after the message (#889). Reads "
            "stdin by default, or the log files given as arguments."
        )
    )
    parser.add_argument(
        "logs",
        nargs="*",
        help="log files to read; default (or '-') reads stdin, e.g. "
        "journalctl -u agent-api --since '30 min ago' | %(prog)s",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=60.0,
        help="expected tick interval in seconds (default: 60)",
    )
    parser.add_argument(
        "--min-heartbeats",
        type=int,
        default=0,
        help="exit 1 when fewer heartbeat lines are found (default: 0)",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="year assumed for syslog timestamps that carry none",
    )
    args = parser.parse_args(argv)

    summary = summarize(_read_lines(args.logs), default_year=args.year)
    print(_report(summary, args.interval))
    if summary.heartbeats < args.min_heartbeats:
        print(
            f"verdict=FAIL heartbeats={summary.heartbeats} "
            f"below minimum={args.min_heartbeats}"
        )
        return 1
    print(f"verdict=OK heartbeats={summary.heartbeats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
