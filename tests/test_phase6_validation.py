"""Phase 6 matched-validation, calibration, and bootstrap gates."""

import json
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


OUTPUTS = Path("outputs")


class Phase6ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        required = [
            OUTPUTS / "phase6_validation.json",
            OUTPUTS / "phase6_model_status.json",
            OUTPUTS / "phase6_recalibration.json",
            OUTPUTS / "phase6_matched_predictions.parquet",
            OUTPUTS / "phase6_cutoff_horizon_metrics.csv",
            OUTPUTS / "phase6_integrated_brier.csv",
            OUTPUTS / "phase6_supported_horizons.csv",
            OUTPUTS / "phase6_bootstrap_coefficient_intervals.csv",
            OUTPUTS / "phase6_bootstrap_metric_intervals.csv",
            OUTPUTS / "phase6_threshold_sensitivity.csv",
        ]
        if any(not path.exists() for path in required):
            raise unittest.SkipTest("Run Phase 6 first")
        cls.validation = json.loads(required[0].read_text(encoding="utf-8"))
        cls.status = json.loads(required[1].read_text(encoding="utf-8"))
        cls.recalibration = json.loads(required[2].read_text(encoding="utf-8"))
        cls.metrics = pd.read_csv(required[4])
        cls.integrated = pd.read_csv(required[5])
        cls.support = pd.read_csv(required[6])
        cls.coefficient_intervals = pd.read_csv(required[7])
        cls.metric_intervals = pd.read_csv(required[8])
        cls.sensitivity = pd.read_csv(required[9])
        parquet_path = required[3].as_posix().replace("'", "''")
        cls.predictions = duckdb.sql(
            f"SELECT * FROM read_parquet('{parquet_path}')"
        ).df()

    def test_all_phase6_invariants_pass(self) -> None:
        self.assertTrue(self.validation["passed"])
        for key, value in self.validation.items():
            if key != "passed":
                self.assertEqual(value, 0, key)

    def test_matched_rows_are_unique_and_probabilities_bounded(self) -> None:
        keys = ["threshold_days", "scoring_date", "horizon_days", "customer_id"]
        self.assertFalse(self.predictions.duplicated(keys).any())
        for column in (
            "cox_survival_raw",
            "cox_survival_calibrated",
            "baseline_survival",
        ):
            self.assertTrue(self.predictions[column].between(0, 1).all(), column)
        self.assertTrue(
            self.metrics[
                [
                    "cox_ipcw_brier_raw",
                    "cox_ipcw_brier_calibrated",
                    "baseline_ipcw_brier",
                ]
            ]
            .apply(lambda series: series.between(0, 1).all())
            .all()
        )

    def test_recalibration_is_validation_only_and_not_back_projected(self) -> None:
        self.assertTrue(self.recalibration["selected"])
        self.assertFalse(self.recalibration["test_results_used_for_selection"])
        self.assertGreater(self.recalibration["alpha"], 0)
        historical = self.predictions.loc[
            self.predictions["split_role"].eq("historical_backtest")
        ]
        np.testing.assert_allclose(
            historical["cox_survival_calibrated"],
            historical["cox_survival_raw"],
            rtol=0,
            atol=0,
        )
        historical_ibs = self.integrated.loc[
            self.integrated["split_role"].eq("historical_backtest")
            & self.integrated["threshold_days"].eq(90)
        ]
        np.testing.assert_allclose(
            historical_ibs["cox_integrated_brier_calibrated"],
            historical_ibs["cox_integrated_brier_raw"],
            rtol=0,
            atol=0,
        )

    def test_horizon_support_never_claims_365_day_test_performance(self) -> None:
        test = self.support.loc[self.support["is_untouched_test"]]
        self.assertFalse(test["supported_horizons_days"].astype(str).str.contains("365").any())
        self.assertFalse(test["claims_365_day_test_performance"].any())
        historical = self.support.loc[
            self.support["split_role"].eq("historical_backtest")
        ]
        self.assertTrue(
            historical["supported_horizons_days"].astype(str).str.contains("365").all()
        )

    def test_customer_bootstrap_intervals_are_complete(self) -> None:
        self.assertTrue(
            self.coefficient_intervals["successful_replicates"].eq(1000).all()
        )
        self.assertTrue(self.metric_intervals["successful_replicates"].eq(1000).all())
        self.assertTrue(
            (
                self.coefficient_intervals["bootstrap_hazard_ratio_lower_95"]
                <= self.coefficient_intervals["bootstrap_hazard_ratio_upper_95"]
            ).all()
        )
        self.assertTrue(
            (
                self.metric_intervals["bootstrap_lower_95"]
                <= self.metric_intervals["bootstrap_upper_95"]
            ).all()
        )

    def test_frozen_threshold_sensitivity_and_model_status(self) -> None:
        self.assertEqual(set(self.sensitivity["threshold_days"]), {60, 90, 120})
        self.assertEqual(self.status["model_status"], "not_approved_for_clv")
        self.assertFalse(self.status["approved_for_clv"])
        self.assertFalse(self.status["untouched_test_365_day_performance_claimed"])
        self.assertFalse(self.status["phase7_started"])


if __name__ == "__main__":
    unittest.main()
