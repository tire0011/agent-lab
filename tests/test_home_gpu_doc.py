"""Issue #859: docs/home-gpu.md cannot drift from modules/home_gpu.

The doc test reads ``docs/home-gpu.md`` and asserts that

- every job kind in ``modules.home_gpu.jobs.ALLOWED_KINDS`` is named in the
  doc, and
- every environment variable read anywhere under ``modules/home_gpu/`` (both
  ``os.environ.get("...")`` / ``os.getenv("...")`` literals and references to
  module-level ``ENV_*`` constants, resolved through the imported modules) is
  named in the doc,

and that ``README.md`` links the doc.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_PATH = REPO_ROOT / "docs" / "home-gpu.md"
README_PATH = REPO_ROOT / "README.md"
HOME_GPU_DIR = REPO_ROOT / "modules" / "home_gpu"

_ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _env_vars_read_by_home_gpu() -> set[str]:
    """Every env var name read under ``modules/home_gpu``, from source + module globals."""
    from modules.home_gpu import collect, fallback, jobs

    modules = (jobs, collect, fallback)
    found: set[str] = set()
    for module in modules:
        source = Path(module.__file__).read_text(encoding="utf-8")
        # Direct string literals: os.environ.get("X"), os.environ["X"], os.getenv("X").
        for pattern in (
            r'os\.environ\.get\(\s*"([^"]+)"',
            r'os\.environ\[\s*"([^"]+)"',
            r"os\.getenv\(\s*\"([^\"]+)\"",
        ):
            found.update(re.findall(pattern, source))
        # Constant references: os.environ.get(ENV_FLAG), os.getenv(ENV_X).
        for pattern in (
            r"os\.environ\.get\(\s*([A-Za-z_][A-Za-z0-9_]*)",
            r"os\.environ\[\s*([A-Za-z_][A-Za-z0-9_]*)",
            r"os\.getenv\(\s*([A-Za-z_][A-Za-z0-9_]*)",
        ):
            for ref in re.findall(pattern, source):
                value = getattr(module, ref, None)
                if isinstance(value, str):
                    found.add(value)
        # Any ENV_* string constant, even one not currently passed to os.environ.
        for name in dir(module):
            if name.startswith("ENV"):
                value = getattr(module, name)
                if isinstance(value, str):
                    found.add(value)
    return {name for name in found if _ENV_NAME.match(name)}


class HomeGpuDocTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = DOC_PATH.read_text(encoding="utf-8")

    def test_doc_exists_and_is_linked_from_readme(self):
        self.assertTrue(DOC_PATH.is_file(), "docs/home-gpu.md is missing")
        readme = README_PATH.read_text(encoding="utf-8")
        self.assertIn("docs/home-gpu.md", readme, "README.md must link docs/home-gpu.md")

    def test_every_allowed_job_kind_is_named_in_the_doc(self):
        from modules.home_gpu.jobs import ALLOWED_KINDS

        self.assertTrue(ALLOWED_KINDS, "ALLOWED_KINDS must not be empty")
        missing = [
            kind for kind in sorted(ALLOWED_KINDS)
            if not re.search(rf"\b{re.escape(kind)}\b", self.doc)
        ]
        self.assertEqual(missing, [], f"job kinds missing from docs/home-gpu.md: {missing}")

    def test_every_home_gpu_env_var_is_named_in_the_doc(self):
        env_vars = _env_vars_read_by_home_gpu()
        self.assertIn("NEXUS_HOME_GPU", env_vars, "the scan must find the master switch")
        missing = [
            name for name in sorted(env_vars)
            if not re.search(rf"\b{re.escape(name)}\b", self.doc)
        ]
        self.assertEqual(missing, [], f"env vars missing from docs/home-gpu.md: {missing}")

    def test_doc_covers_the_reply_contract_and_caps(self):
        for token in (
            "reply_to",
            "in_reply_to",
            "MAX_ANSWER_BYTES",
            "256 KiB",
            "MAX_PAYLOAD_BYTES",
            "64 KiB",
            "batch_job",
            "home-gpu",
            "home_gpu_jobs_list",
            "/home-gpu/jobs",
            "vm_seconds_saved",
            "/status",
            "127.0.0.1",
            "ornith-ai/Ornith-1.5-9B-GGUF",
            "24576",
        ):
            self.assertIn(token, self.doc, f"docs/home-gpu.md must mention {token!r}")


if __name__ == "__main__":
    unittest.main()
