"""Phase 4 chronology, clustered-Cox, and survival-curve gates."""

import json
import unittest
from pathlib import Path

import pandas as pd


OUTPUTS = Path("outputs")


class Phase4GatingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        required = [
            OUTPUTS / "cox_coefficients.csv",
            OUTPUTS / "cox_performance.csv",
            OUTPUTS / "cox_ph_assumption_test.csv",
            OUTPUTS / "cox_baseline_survival.csv",
            OUTPUTS / "cox_representative_survival.csv",
            OUTPUTS / "phase4_validation.json",
            OUTPUTS / "km_numbers_at_risk.csv",
        ]
        if any(not path.exists() for path in required):
            raise unittest.SkipTest("Run Phase 4 first")
        cls.coefficients = pd.read_csv(required[0])
        cls.performance = pd.read_csv(required[1])
        cls.ph = pd.read_csv(required[2])
        cls.baseline = pd.read_csv(required[3])
        cls.representative = pd.read_csv(required[4])
        cls.validation = json.loads(required[5].read_text(encoding="utf-8"))
        cls.at_risk = pd.read_csv(required[6])

    def test_phase4_invariants_passed(self) -> None:
        self.assertTrue(self.validation["invariants"]["passed"])

    def test_customer_id_is_not_a_model_feature(self) -> None:
        self.assertNotIn("customer_id", set(self.coefficients["feature"]))
        self.assertIn("CustomerID-clustered", self.validation["repeated_customer_handling"])

    def test_chronological_splits_do_not_overlap(self) -> None:
        split = self.validation["split"]
        train, validation, test = map(set, (split["train"], split["validation"], split["test"]))
        self.assertFalse(train & validation or train & test or validation & test)

    def test_survival_curves_are_monotone_and_bounded(self) -> None:
        self.assertTrue(self.baseline["baseline_survival"].between(0, 1).all())
        self.assertTrue((self.baseline["baseline_survival"].diff().dropna() <= 1e-10).all())
        for _, group in self.representative.groupby("customer_id"):
            self.assertTrue(group["predicted_survival"].between(0, 1).all())
            self.assertTrue((group["predicted_survival"].diff().dropna() <= 1e-10).all())

    def test_km_numbers_at_risk_shrink(self) -> None:
        for _, group in self.at_risk.groupby(["dimension", "level"]):
            ordered = group.sort_values("time_days")
            self.assertTrue((ordered["number_at_risk"].diff().dropna() <= 0).all())

    def test_c_indices_and_hazard_ratios_are_valid(self) -> None:
        self.assertTrue(self.performance["c_index"].between(0, 1).all())
        self.assertTrue((self.coefficients["exp(coef)"] > 0).all())
        self.assertEqual(len(self.ph), len(self.coefficients))


if __name__ == "__main__":
    unittest.main()
