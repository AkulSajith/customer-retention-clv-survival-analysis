"""Gates for the non-refitting Phase 4 validation addendum."""

import json
import unittest
from pathlib import Path

import pandas as pd


OUTPUTS = Path("outputs")


class Phase4ValidationAddendumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        audit_path = OUTPUTS / "phase4_tied_event_audit.csv"
        summary_path = OUTPUTS / "phase4_validation_addendum.json"
        if not audit_path.exists() or not summary_path.exists():
            raise unittest.SkipTest("Run the Phase 4 validation addendum first")
        cls.audit = pd.read_csv(audit_path)
        cls.summary = json.loads(summary_path.read_text(encoding="utf-8"))

    def test_exclusive_boundaries(self) -> None:
        self.assertTrue(self.summary["exclusive_boundaries_passed"])
        self.assertTrue(
            self.audit["observed_event_at_or_after_exclusive_boundary_rows"].eq(0).all()
        )
        self.assertTrue(self.audit["training_endpoint_after_boundary_rows"].eq(0).all())

    def test_tied_duration_counts_are_coherent(self) -> None:
        self.assertTrue(
            self.audit["unique_event_durations"].le(self.audit["observed_events"]).all()
        )
        self.assertTrue(
            self.audit["events_in_tied_duration_groups_percentage"].between(0, 1).all()
        )
        self.assertTrue(self.audit["maximum_tie_multiplicity"].ge(1).all())

    def test_phase6_bootstrap_and_candidate_status_registered(self) -> None:
        self.assertEqual(
            self.summary["customer_id_bootstrap_intervals_registered_for_phase"], 6
        )
        self.assertEqual(
            self.summary["model_status"], "leading_candidate_not_final_deployable"
        )
        self.assertEqual(self.summary["test_c_index_scope"], "discrimination_only")


if __name__ == "__main__":
    unittest.main()
