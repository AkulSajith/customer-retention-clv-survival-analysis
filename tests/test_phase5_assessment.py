"""Phase 5 scope and cancellation-audit gates."""

import json
import unittest
from pathlib import Path

import pandas as pd


OUTPUTS = Path("outputs")


class Phase5AssessmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        validation_path = OUTPUTS / "phase5_validation.json"
        audit_path = OUTPUTS / "phase5_cancellation_audit.csv"
        if not validation_path.exists() or not audit_path.exists():
            raise unittest.SkipTest("Run Phase 5 first")
        cls.validation = json.loads(validation_path.read_text(encoding="utf-8"))
        cls.audit = pd.read_csv(audit_path)

    def test_no_competing_risks_model_or_exit_causes_claimed(self) -> None:
        self.assertFalse(self.validation["has_defensible_mutually_exclusive_exit_causes"])
        self.assertFalse(self.validation["competing_risks_model_built"])
        self.assertFalse(self.validation["cox_model_altered"])

    def test_cancellation_prevalence_has_valid_denominator(self) -> None:
        self.assertGreater(self.validation["identifiable_customers"], 0)
        self.assertGreater(self.validation["customers_with_cancelled_invoice"], 0)
        self.assertTrue(self.audit["percentage"].between(0, 1).all())

    def test_cancelled_invoices_are_not_valid_purchases(self) -> None:
        self.assertEqual(
            self.validation["cancelled_rows_classified_as_valid_purchase"], 0
        )

    def test_cancellation_heavy_customers_continue_purchasing(self) -> None:
        self.assertGreater(
            self.validation[
                "cancellation_heavy_purchasing_after_first_cancellation_percentage"
            ],
            0,
        )
        self.assertGreater(
            self.validation["cancellation_heavy_subsequent_valid_orders"], 0
        )


if __name__ == "__main__":
    unittest.main()
