"""#878: review follow-up for #873 - stale docstrings after the wiring landed.

Part 3 (#873) wired ``modules.failure_triage`` into the fail-closed timing
check in ``modules/experiment_service/service_parts/verification.py``, but
the module docstring still claimed "no wiring into verification", and
``record_failure_triage`` stayed exported from ``modules.run_store`` although
production now writes only through ``replace_failure_triage``. Both findings
are cosmetic; this test pins the corrected documentation and the export
contract so they do not drift again.
"""

from __future__ import annotations

import unittest

import modules.failure_triage as failure_triage_module
import modules.run_store as run_store
from modules.experiment_service.service_parts import verification as verification_module
from modules.run_store import record_failure_triage, replace_failure_triage


class FailureTriageDocstringTests(unittest.TestCase):
    def test_docstring_no_longer_claims_unwired(self) -> None:
        doc = failure_triage_module.__doc__ or ""
        self.assertNotIn("Still no wiring into verification", doc)
        self.assertNotIn("later parts of #727 wire it in", doc)

    def test_docstring_records_the_part3_wiring(self) -> None:
        doc = failure_triage_module.__doc__ or ""
        self.assertIn("#873", doc)
        self.assertIn("verification.py", doc)
        self.assertIn("replace_failure_triage", doc)

    def test_verification_wiring_uses_replace_not_record(self) -> None:
        # Production imports replace_failure_triage for its writes ...
        self.assertIs(verification_module.replace_failure_triage, replace_failure_triage)
        # ... and never record_failure_triage.
        self.assertFalse(hasattr(verification_module, "record_failure_triage"))


class RecordFailureTriageExportTests(unittest.TestCase):
    def test_record_stays_exported_for_tests(self) -> None:
        self.assertIn("record_failure_triage", run_store.__all__)
        self.assertIs(run_store.record_failure_triage, record_failure_triage)
        self.assertIs(run_store.replace_failure_triage, replace_failure_triage)

    def test_record_docstring_marks_it_test_only(self) -> None:
        doc = record_failure_triage.__doc__ or ""
        self.assertIn("replace_failure_triage", doc)
        self.assertIn("test", doc.lower())

    def test_package_docstring_notes_the_test_only_export(self) -> None:
        doc = run_store.__doc__ or ""
        self.assertIn("record_failure_triage", doc)
        self.assertIn("replace_failure_triage", doc)


if __name__ == "__main__":
    unittest.main()
