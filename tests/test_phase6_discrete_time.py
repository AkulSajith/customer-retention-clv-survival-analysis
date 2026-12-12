"""Phase 6 discrete-time remediation gates."""

import json
import unittest
from pathlib import Path

import duckdb
import pandas as pd


OUTPUTS = Path("outputs")


class Phase6DiscreteTimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        required = [
            OUTPUTS / "phase6_discrete_time_predeclaration.json",
            OUTPUTS / "phase6_discrete_time_validation.json",
            OUTPUTS / "phase6_discrete_time_model_status.json",
            OUTPUTS / "phase6_discrete_time_matched_predictions.parquet",
            OUTPUTS / "phase6_discrete_time_metrics.csv",
            OUTPUTS / "phase6_discrete_time_integrated_brier.csv",
            OUTPUTS / "phase6_discrete_time_calibration_summary.csv",
            OUTPUTS / "phase6_discrete_time_bootstrap_intervals.csv",
            OUTPUTS / "phase6_discrete_time_coefficients.csv",
        ]
        if any(not path.exists() for path in required):
            raise unittest.SkipTest("Run the Phase 6 discrete-time remediation first")
        cls.specification = json.loads(required[0].read_text(encoding="utf-8"))
        cls.validation = json.loads(required[1].read_text(encoding="utf-8"))
        cls.status = json.loads(required[2].read_text(encoding="utf-8"))
        parquet = required[3].as_posix().replace("'", "''")
        cls.predictions = duckdb.sql(
            f"SELECT * FROM read_parquet('{parquet}')"
        ).df()
        cls.metrics = pd.read_csv(required[4])
        cls.ibs = pd.read_csv(required[5])
        cls.calibration = pd.read_csv(required[6])
        cls.bootstrap = pd.read_csv(required[7])
        cls.coefficients = pd.read_csv(required[8])

    def test_model_specification_was_predeclared_without_search(self) -> None:
        self.assertTrue(self.specification["registered_before_test_evaluation"])
        self.assertEqual(self.specification["interval_width_days"], 30)
        self.assertEqual(self.specification["regularization_C"], 1.0)
        self.assertFalse(self.specification["hyperparameter_search"])
        self.assertFalse(self.specification["broad_interaction_search"])
        self.assertEqual(
            set(self.specification["predeclared_time_interactions"]),
            {
                "recency_months_z",
                "log_cumulative_frequency_z",
                "signed_log_purchase_frequency_trend_z",
            },
        )

    def test_chronology_and_survival_invariants_pass(self) -> None:
        self.assertTrue(self.validation["passed"])
        self.assertTrue(self.validation["chronological_split_before_expansion"])
        for key in (
            "landmark_key_duplicates",
            "matched_prediction_key_duplicates",
            "invalid_discrete_time_probabilities",
            "survival_monotonicity_violations",
            "survival_outside_unit_interval_values",
            "untouched_test_365_day_rows",
        ):
            self.assertEqual(self.validation[key], 0, key)

    def test_predictions_are_matched_bounded_and_unique(self) -> None:
        keys = ["customer_id", "scoring_date", "horizon_days"]
        self.assertFalse(self.predictions.duplicated(keys).any())
        self.assertTrue(self.predictions["discrete_time_survival"].between(0, 1).all())
        self.assertEqual(set(self.predictions["threshold_days"]), {90})
        self.assertFalse(
            (
                self.predictions["split_role"].eq("test")
                & self.predictions["horizon_days"].eq(365)
            ).any()
        )

    def test_all_four_models_share_metric_rows(self) -> None:
        brier_columns = [
            "discrete_time_ipcw_brier",
            "cox_raw_ipcw_brier",
            "cox_calibrated_ipcw_brier",
            "baseline_ipcw_brier",
        ]
        self.assertTrue(
            self.metrics[brier_columns]
            .apply(lambda series: series.between(0, 1).all())
            .all()
        )
        self.assertTrue(
            self.ibs[
                [
                    "discrete_time_integrated_brier",
                    "cox_integrated_brier_raw",
                    "cox_integrated_brier_calibrated",
                    "baseline_integrated_brier",
                ]
            ]
            .apply(lambda series: series.between(0, 1).all())
            .all()
        )
        test_calibration = self.calibration.loc[
            self.calibration["split_role"].eq("test")
        ]
        self.assertEqual(
            set(test_calibration["model"]),
            {"discrete_time", "cox_raw", "cox_calibrated", "baseline"},
        )

    def test_clustered_bootstrap_is_complete(self) -> None:
        self.assertTrue(self.bootstrap["successful_replicates"].eq(500).all())
        self.assertTrue(
            (self.bootstrap["bootstrap_lower_95"] <= self.bootstrap["bootstrap_upper_95"]).all()
        )
        self.assertTrue(
            self.bootstrap["training_resampling_unit"]
            .str.contains("person-period rows retained together", regex=False)
            .all()
        )

    def test_status_stops_before_phase7(self) -> None:
        self.assertEqual(
            self.status["model_status"], "no_survival_model_approved_for_clv"
        )
        self.assertFalse(self.status["discrete_time_approved_for_clv"])
        self.assertFalse(self.status["cox_approved_for_clv"])
        self.assertFalse(self.status["additional_recalibration_applied"])
        self.assertFalse(self.status["phase7_started"])
        self.assertGreater(len(self.coefficients), 7)


if __name__ == "__main__":
    unittest.main()
