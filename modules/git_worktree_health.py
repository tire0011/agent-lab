"""Repair broken git worktree admin entries that make ``git fetch`` fail (#1115).

On 2026-12-18 every attempt for several issues died in phase ``implementing``
with ``git fetch --no-tags failed: fatal: bad object worktrees/main1/HEAD``.
The likely source was ``modules/main_guard.py`` creating its revert worktree at
``{tmp}/main``: git named the admin directory ``.git/worktrees/main``,
``main1``, ... and the ``finally`` only ran ``git worktree remove --force``,
never ``git worktree prune``. When the revert failed or the temp directory
disappeared first, a stale admin entry stayed behind and its HEAD could point
at a missing object, which breaks every subsequent ``git fetch`` in the repo.

:func:`heal` runs ``git worktree prune`` and then removes any remaining admin
entry whose worktree path is gone or whose HEAD does not resolve. It never
touches the main worktree (which has no admin entry under ``.git/worktrees/``).

:func:`fetch_with_heal` wraps a fetch callable: when the fetch fails with the
``bad object worktrees/<name>/HEAD`` stderr, it heals once and retries once.
A fetch that still fails after the repair raises :class:`HostBlockerError`,
which the initiative does not count as an issue attempt (#1115).
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

#: stderr pattern of a fetch broken by a stale worktree admin entry (#1115).
BAD_OBJECT_WORKTREE_RE = re.compile(r"bad object worktrees/([^/]+)/HEAD")

#: Error prefix that marks a host blocker: the issue's attempt is not counted
#: and the tick stops starting new experiments until the host recovers (#1115).
HOST_BLOCKER_ERROR_PREFIX = "host blocker: "


class HostBlockerError(RuntimeError):
    """A host-level git fault (not the experiment's code) blocked the run.

    Raised when a fetch still fails after :func:`heal` repaired the worktree
    admin entries and retried once. The initiative recognises the
    :data:`HOST_BLOCKER_ERROR_PREFIX` and does not count the attempt (#1115).
    """


def is_bad_object_worktree_error(stderr: str) -> bool:
    """True when *stderr* matches ``bad object worktrees/<name>/HEAD``."""
    return bool(BAD_OBJECT_WORKTREE_RE.search(stderr or ""))


def _git(repo_root: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=False,
    )


def _git_dir(repo_root: Path) -> Path:
    """Absolute path of the repository's common git directory.

    Uses ``--git-common-dir`` so that calling :func:`heal` from inside a
    linked worktree still finds the main ``.git/worktrees/`` directory.
    """
    proc = _git(repo_root, ["rev-parse", "--path-format=absolute", "--git-common-dir"])
    if proc.returncode != 0:
        raise RuntimeError(f"cannot locate git dir of {repo_root}: {proc.stderr.strip()[:200]}")
    return Path(proc.stdout.strip())


def _head_resolves(repo_root: Path, head_content: str) -> bool:
    """True when the HEAD file content resolves to a commit."""
    content = head_content.strip()
    if not content:
        return False
    if content.startswith("ref:"):
        target = content[4:].strip()
    else:
        target = content
    if not target:
        return False
    proc = _git(repo_root, ["rev-parse", "--verify", f"{target}^{{commit}}"])
    return proc.returncode == 0


def heal(repo_root: str) -> list[str]:
    """Repair broken worktree admin entries; return the names removed.

    Runs ``git worktree prune`` first, then inspects each remaining
    ``.git/worktrees/<name>`` entry: when its ``gitdir`` target no longer
    exists or its HEAD does not resolve to a commit, the admin directory is
    removed - unless it is ``locked`` and its worktree path still exists.
    The main worktree is never touched (it has no admin entry here).
    """
    repo = Path(repo_root)
    removed: list[str] = []

    # Prune first: entries whose worktree directory is gone and that are not
    # locked are cleaned up by git itself.
    _git(repo, ["worktree", "prune"])

    git_dir = _git_dir(repo)
    worktrees_dir = git_dir / "worktrees"
    if not worktrees_dir.is_dir():
        return removed

    for entry in sorted(worktrees_dir.iterdir()):
        if not entry.is_dir():
            continue
        name = entry.name

        gitdir_file = entry / "gitdir"
        target_missing = True
        if gitdir_file.is_file():
            target = Path(gitdir_file.read_text(encoding="utf-8", errors="replace").strip())
            target_missing = not target.exists()

        head_file = entry / "HEAD"
        head_broken = True
        if head_file.is_file():
            head_broken = not _head_resolves(
                repo, head_file.read_text(encoding="utf-8", errors="replace")
            )

        if not target_missing and not head_broken:
            continue

        # A locked entry is only removed when its worktree path is gone;
        # a locked entry whose path still exists is left for the owner.
        if (entry / "locked").exists() and not target_missing:
            continue

        shutil.rmtree(entry, ignore_errors=True)
        removed.append(name)
        logger.info("git worktree health: removed broken admin entry %r", name)

    return removed


def fetch_with_heal(
    run_fetch: Callable[[], subprocess.CompletedProcess[str]],
    repo_root: str,
) -> subprocess.CompletedProcess[str]:
    """Run *run_fetch*; on a ``bad object worktrees/`` failure heal and retry once.

    Returns the completed process of the last fetch attempt. When the retry
    also fails, raises :class:`HostBlockerError` so the initiative does not
    count the attempt and stops starting new experiments (#1115).
    """
    proc = run_fetch()
    if proc.returncode == 0:
        return proc
    stderr = proc.stderr or ""
    if not is_bad_object_worktree_error(stderr):
        return proc
    removed = heal(repo_root)
    if removed:
        logger.warning(
            "git fetch hit bad object worktrees/%s/HEAD; healed admin entries: %s",
            BAD_OBJECT_WORKTREE_RE.search(stderr).group(1),
            ", ".join(removed),
        )
    else:
        logger.warning(
            "git fetch hit bad object worktrees/HEAD; heal found nothing to remove"
        )
    retry = run_fetch()
    if retry.returncode == 0:
        return retry
    retry_stderr = (retry.stderr or retry.stdout or "").strip()[:500]
    raise HostBlockerError(
        f"{HOST_BLOCKER_ERROR_PREFIX}git fetch still fails after worktree heal: "
        f"{retry_stderr}"
    )


__all__ = [
    "BAD_OBJECT_WORKTREE_RE",
    "HOST_BLOCKER_ERROR_PREFIX",
    "HostBlockerError",
    "fetch_with_heal",
    "heal",
    "is_bad_object_worktree_error",
]
