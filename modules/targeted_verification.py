"""Pure test selection for a targeted verification run (#989, part 1).

Given a unified diff and a repo checkout, compute the small test subset a
local VM verification run should execute instead of the full suite: the
changed tests plus the tests that statically import a changed module (both
from :func:`modules.timing_check.affected_tests`) plus a fixed smoke set.

Whenever the subset cannot be trusted, ``select_tests`` returns a
``fallback_reason`` instead and the caller must run the full suite:

* ``shared_infrastructure`` - the diff touches files that steer every test
  run (see ``SHARED_INFRASTRUCTURE_PREFIXES``),
* ``parse_error`` - the diff is not text, or not blank but yields no
  recognizable changed paths, or scanning the tree raised,
* ``empty_selection`` - the diff is empty/whitespace-only, or it selects no
  changed or importing test (the smoke set alone never counts as a
  selection).

This module is deliberately pure: it only reads the diff and the repo tree,
and wires nothing into the verification runner.
"""

from __future__ import annotations

import os

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from modules import timing_check

#: Fixed smoke set: always part of a targeted selection when the file exists
#: in the tree. ``tests/test_suite_environment.py`` pins the environment the
#: suite itself needs; the other two are small api/tick smoke tests.
SMOKE_TESTS: tuple[str, ...] = (
    "tests/test_suite_environment.py",
    "tests/test_nexus_liveness_api.py",
    "tests/test_issue_356_tick_timer_setup.py",
)

#: A change to any path starting with one of these prefixes steers every test
#: run, so a targeted subset would not be representative: fall back to the
#: full suite. The ``endswith`` match covers the same files in subdirectories
#: (``tests/conftest.py``, ``live_tests/conftest.py``).
SHARED_INFRASTRUCTURE_PREFIXES: tuple[str, ...] = (
    "conftest.py",
    "modules/verification_env.py",
    "modules/run_store",
    "pytest.ini",
    "pyproject.toml",
    "requirements",
)

# Fallback reasons, stable strings for logs and tests.
FALLBACK_SHARED_INFRASTRUCTURE = "shared_infrastructure"
FALLBACK_PARSE_ERROR = "parse_error"
FALLBACK_EMPTY_SELECTION = "empty_selection"


@dataclass(frozen=True, slots=True)
class Selection:
    """Outcome of one selection: ``tests`` to run, or a ``fallback_reason``.

    ``fallback_reason`` is ``None`` exactly when ``tests`` is a usable subset;
    otherwise the full suite must run and the reason says why.
    """

    tests: list[str]
    fallback_reason: str | None

    @property
    def is_fallback(self) -> bool:
        return self.fallback_reason is not None


def is_shared_infrastructure(path: str) -> bool:
    """Whether a repo-relative diff path steers every test run."""
    normalized = str(PurePosixPath(path))
    return any(
        normalized.startswith(prefix) or normalized.endswith("/" + prefix)
        for prefix in SHARED_INFRASTRUCTURE_PREFIXES
    )


def select_tests(diff: str, repo: str | os.PathLike[str]) -> Selection:
    """Select the targeted test subset for *diff* in the checkout *repo*.

    Returns the changed tests, the tests importing a changed module, and the
    smoke tests present in the tree - or a ``fallback_reason`` telling the
    caller to run the full suite instead.
    """
    root = Path(repo)
    if not isinstance(diff, str):
        return Selection([], FALLBACK_PARSE_ERROR)
    if not diff.strip():
        # Nothing changed: decide before the smoke set is added, otherwise
        # smoke tests alone would pose as a targeted selection (#1004 review).
        return Selection([], FALLBACK_EMPTY_SELECTION)
    try:
        changed = timing_check._changed_paths(diff)
        if not changed:
            # Not blank, but no diff path lines: not a diff we can read.
            return Selection([], FALLBACK_PARSE_ERROR)
        if any(is_shared_infrastructure(path) for path in changed):
            return Selection([], FALLBACK_SHARED_INFRASTRUCTURE)
        affected = timing_check.affected_tests(diff, root)
        if not affected:
            # The smoke set alone never verifies the change itself.
            return Selection([], FALLBACK_EMPTY_SELECTION)
        selected = set(affected)
        selected.update(smoke for smoke in SMOKE_TESTS if (root / smoke).is_file())
    except Exception:  # a failed selection must fall back, never crash verification
        return Selection([], FALLBACK_PARSE_ERROR)
    return Selection(sorted(selected), None)
