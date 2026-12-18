"""Shared parser for the numbered findings of a stored review summary (#827).

A paid review that blocks a merge stores its findings as a numbered list in
the adoption reason, usually after a ``Blocking problems: `` header::

    Review by codex blocked the merge: Wrong values.
    Blocking problems: (1) Fix values.py:1. (2) Fix other.py:1.

:func:`parse_findings` is the parser the local review fix has always used
(moved here from ``modules.local_review_fix`` so other readers share it);
:func:`count_findings` only counts the numbered items, for trend readers that
never need the paths.

Nothing here reads the database or the network.
"""

from __future__ import annotations

import re

_NUMBER = re.compile(r"(?:^|\s)\((\d+)\)\s+")
_PATH = re.compile(r"(?<![\w./-])(?:\./)?(?:[\w.-]+/)*[\w.-]+\.[\w-]+(?![\w/-])")
_PATH_TOKEN = re.compile(r"[\w./-]+")
_QUOTED_PATH = re.compile(r"`([^`\n]+)`")

BLOCKING_PROBLEMS_HEADER = "Blocking problems: "


def parse_findings(summary: str, tracked_paths: set[str]) -> list[tuple[int, str, set[str]]]:
    """The numbered findings of a review summary.

    Each finding is ``(number, text, paths)``; *paths* are the files the
    finding names, matched against *tracked_paths* (repo files) plus the
    path-shaped tokens and back-quoted paths of the finding text itself.
    Without a ``Blocking problems: `` header the whole summary is searched,
    so a bare ``(1) ... (2) ...`` list parses too.
    """
    _, _, listed = summary.partition(BLOCKING_PROBLEMS_HEADER)
    markers = list(_NUMBER.finditer(listed or summary))
    findings = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else None
        finding = (listed or summary)[marker.end():end].strip()
        paths = {path.removeprefix("./") for path in _PATH.findall(finding)}
        paths.update(
            path.removeprefix("./").rstrip(".")
            for path in _PATH_TOKEN.findall(finding)
            if path.removeprefix("./").rstrip(".") in tracked_paths
        )
        paths.update(path for path in _QUOTED_PATH.findall(finding) if path in tracked_paths)
        findings.append((int(marker[1]), finding, paths))
    return findings


def count_findings(summary: str) -> int | None:
    """How many numbered findings a review summary lists.

    ``None`` when the summary has no findings list at all (no
    ``Blocking problems: `` header and no ``(n)`` markers anywhere): there is
    nothing to count, and a trend reader must not read it as zero findings.
    A header with no numbered items counts as 0. The search text follows
    :func:`parse_findings` exactly, so both always agree on a summary.
    """
    text = str(summary or "")
    _, header, listed = text.partition(BLOCKING_PROBLEMS_HEADER)
    markers = list(_NUMBER.finditer(listed or text))
    if not markers and not header:
        return None
    return len(markers)
