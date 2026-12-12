"""Phase 7 frozen-decision, CLV sensitivity, SHAP, and scoring gates."""

import json
import unittest
from pathlib import Path

import duckdb
import pandas as pd


OUTPUTS = Path("outputs")


class Phase7GovernanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        required = [
            OUTPUTS / "phase7_validation.json",
            OUTPUTS / "phase7_clv_target_sensitivity.parquet",
            OUTPUTS / "phase7_clv_target_metrics.csv",
            OUTPUTS / "phase7_clv_reactivation_effect.csv",
            OUTPUTS / "phase7_model_approval_table.csv",
            OUTPUTS / "phase7_top_risk_drivers.csv",
            OUTPUTS / "phase7_scoring_candidate_2011_05_31_v1.parquet",
            OUTPUTS / "phase7_shap_global_summary.png",
            OUTPUTS / "phase7_shap_individual_customer.png",
        ]
        if any(not path.exists() for path in required):
            raise unittest.SkipTest("Run Phase 7 first")
        cls.validation = json.loads(required[0].read_text(encoding="utf-8"))
        cls.sensitivity = duckdb.sql(
            f"SELECT * FROM read_parquet('{required[1].as_posix()}')"
        ).df()
        cls.metrics = pd.read_csv(required[2])
        cls.effects = pd.read_csv(required[3])
        cls.approval = pd.read_csv(required[4])
        cls.drivers = pd.read_csv(required[5])
        cls.scoring = duckdb.sql(
            f"SELECT * FROM read_parquet('{required[6].as_posix()}')"
        ).df()

    def test_frozen_decision_was_not_modified(self) -> None:
        frozen = self.validation["frozen_decision"]
        self.assertEqual(frozen["cox_clv_status"], "NOT_APPROVED_FOR_CLV")
        self.assertEqual(
            frozen["discrete_time_clv_status"], "NOT_APPROVED_FOR_CLV"
        )
        self.assertFalse(frozen["survival_model_approved_for_financial_clv"])
        for key in (
            "model_refit",
            "model_tuned",
            "model_recalibrated",
            "new_model_added",
            "survival_model_clv_calculated",
            "phase8_snowflake_started",
        ):
            self.assertFalse(frozen[key], key)

    def test_phase3_primary_target_is_reproduced_and_spell_target_is_paired(self) -> None:
        registry = self.validation["clv_sensitivity"]
        self.assertLess(registry["maximum_primary_target_reproduction_difference"], 1e-8)
        self.assertEqual(registry["prediction_rows"], len(self.sensitivity))
        self.assertGreater(registry["post_inactivity_revenue_removed"], 0)
        self.assertGreater(registry["percentage_of_primary_revenue_removed"], 0)
        self.assertEqual(
            set(self.metrics["target_definition"]),
            {
                "primary_all_realized_revenue",
                "spell_consistent_until_first_90d_inactivity",
            },
        )
        self.assertTrue(
            {"segment", "first_purchase_cohort", "reactivation_status"}.issubset(
                set(self.metrics["scope"])
            )
        )

    def test_approval_register_withholds_probability_and_clv_use(self) -> None:
        self.assertEqual(len(self.approval), 4)
        self.assertEqual(
            set(self.approval["model"]),
            {
                "phase3_rule_baseline",
                "cox_raw",
                "cox_validation_calibrated",
                "discrete_time_raw",
            },
        )
        self.assertFalse(
            self.approval["approval_for_probability_use"].str.startswith("APPROVED").any()
        )
        self.assertFalse(
            self.approval["approval_for_clv_use"].str.startswith("APPROVED").any()
        )
        self.assertFalse(self.approval["untouched_test_365_day_support"].any())
        discrete = self.approval.loc[
            self.approval["model"].eq("discrete_time_raw")
        ].iloc[0]
        self.assertEqual(
            discrete["approval_for_ranking_use"], "RESEARCH_ONLY_SHORT_HORIZON"
        )

    def test_shap_is_customer_probability_diagnostic_only(self) -> None:
        registry = self.validation["shap"]
        self.assertEqual(
            registry["explained_output"], "customer-level 90-day event probability"
        )
        self.assertEqual(registry["explained_population"], "untouched 2011-05-31 test customers")
        self.assertEqual(registry["explained_customers"], len(self.drivers))
        self.assertLess(registry["maximum_probability_additivity_error"], 1e-6)
        self.assertTrue(registry["diagnostic_only"])
        self.assertFalse(registry["evidence_of_calibration_or_approval"])

    def test_scoring_artifact_enforces_governance_contract(self) -> None:
        scoring = self.scoring
        self.assertFalse(scoring.duplicated(["customer_id", "scoring_date"]).any())
        self.assertTrue(scoring["churn_probability_90d"].between(0, 1).all())
        self.assertTrue(scoring["churn_probability_180d"].between(0, 1).all())
        for column in (
            "churn_probability_365d",
            "expected_remaining_lifetime_months",
            "predicted_clv_12m",
        ):
            self.assertTrue(scoring[column].isna().all(), column)
        self.assertTrue(scoring["model_status"].eq("NOT_APPROVED_FOR_CLV").all())
        self.assertTrue(scoring["probability_use"].eq("RESEARCH_ONLY").all())
        for value in scoring["top_risk_drivers"]:
            drivers = json.loads(value)
            self.assertGreater(len(drivers), 0)
            for driver in drivers:
                self.assertTrue(
                    {"feature", "direction", "magnitude"}.issubset(driver)
                )


if __name__ == "__main__":
    unittest.main()
