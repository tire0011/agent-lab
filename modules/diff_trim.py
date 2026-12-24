"""Protected-file fingerprint for the diff trim of #1241 (part A).

Pure, not wired in yet: hashes the relative path and bytes of every file
under ``tests/`` plus the root files in ``PROTECTED_ROOT_FILES``, in sorted
order; missing files are skipped.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

PROTECTED_ROOT_FILES = ("conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg")


def protected_fingerprint(worktree: str) -> str:
    """SHA-256 over the sorted relative paths and bytes of protected files."""
    root = os.path.abspath(worktree)
    rel_paths = [os.path.relpath(os.path.join(folder, name), root)
                 for folder, _dirs, files in os.walk(os.path.join(root, "tests"))
                 for name in files]
    rel_paths.extend(PROTECTED_ROOT_FILES)
    digest = hashlib.sha256()
    for rel in sorted(set(rel_paths)):
        path = os.path.join(root, rel)
        if os.path.isfile(path):
            digest.update(rel.encode() + b"\0" + Path(path).read_bytes() + b"\0")
    return digest.hexdigest()
