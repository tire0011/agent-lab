"""Pure failing-test parsing and revert decision for the main-CI rerun flow (#1025).

No GitHub API calls live here: callers fetch the Actions log text and the
rerun conclusion themselves and pass them in.
"""

from __future__ import annotations

import re
from typing import Literal

# Raw Actions log lines start with e.g. "2026-08-13T10:00:01.1234567Z ".
_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T[\d:.]+Z ")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
# "FAILED tests/...::... - <reason>"; the id itself contains no whitespace,
# so the " - reason" suffix falls off naturally.
_FAILED_RE = re.compile(r"^\s*FAILED\s+(tests/\S+::\S+)")

Decision = Literal["wait", "revert", "keep_flaky"]


def failing_tests(log_text: str) -> set[str]:
    """Extract ``tests/...::...`` ids from ``FAILED `` lines of an Actions log."""
    failed: set[str] = set()
    for raw_line in log_text.splitlines():
        line = _ANSI_RE.sub("", _TIMESTAMP_RE.sub("", raw_line))
        match = _FAILED_RE.match(line)
        if match:
            failed.add(match.group(1))
    return failed


def decide(
    first_failed: set[str],
    rerun_conclusion: str | None,
    rerun_failed: set[str] | None,
) -> Decision:
    """Decide what to do with a main-branch CI failure after a rerun.

    - rerun not completed -> ``wait``
    - rerun succeeded -> ``keep_flaky`` (first run was flaky)
    - rerun failed with overlapping failures, or with either set unknown
      (empty) -> ``revert`` (fail safe)
    - rerun failed with disjoint failures -> ``keep_flaky``
    """
    if rerun_conclusion not in ("success", "failure"):
        return "wait"
    if rerun_conclusion == "success":
        return "keep_flaky"
    if not first_failed or not rerun_failed:
        return "revert"
    if first_failed & rerun_failed:
        return "revert"
    return "keep_flaky"
