"""Phase 2 event-definition, censoring, and leakage gates."""

import unittest
from pathlib import Path

import duckdb
import pandas as pd

from src.phase2 import assert_phase2_invariants, load_purchase_occasions


DB_PATH = Path("work/online_retail.duckdb")
LABEL_PATH = Path("outputs/landmark_labels_60_90_120.parquet")


class Phase2GatingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DB_PATH.exists() or not LABEL_PATH.exists():
            raise unittest.SkipTest("Run Phase 1 and then python 02_churn_definition.py first")
        cls.connection = duckdb.connect(str(DB_PATH))
        cls.events, cls.dataset_end = load_purchase_occasions(cls.connection)
        cls.labels = cls.connection.execute(
            f"""
            SELECT customer_id, scoring_date, scoring_boundary, threshold_days,
                   last_purchase_at_cutoff, inactivity_days_at_cutoff, duration_days,
                   event_observed, censored, event_time, censor_time,
                   reactivated_after_event, reactivation_time, available_followup_days
            FROM read_parquet('{LABEL_PATH.as_posix()}')
            """
        ).fetchdf()
        for column in ["scoring_date", "scoring_boundary", "last_purchase_at_cutoff", "event_time", "censor_time", "reactivation_time"]:
            cls.labels[column] = pd.to_datetime(cls.labels[column])

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "connection"):
            cls.connection.close()

    def test_event_and_censoring_invariants(self) -> None:
        self.assertTrue(assert_phase2_invariants(self.labels, self.events, self.dataset_end)["passed"])

    def test_all_thresholds_and_cutoffs_are_present(self) -> None:
        self.assertEqual(set(self.labels["threshold_days"].unique()), {60, 90, 120})
        self.assertEqual(self.labels["scoring_date"].nunique(), 7)

    def test_frozen_features_are_complete(self) -> None:
        result = self.connection.execute(
            f"""
            SELECT COUNT(*) FROM read_parquet('{LABEL_PATH.as_posix()}')
            WHERE first_purchase_cohort IS NULL OR country IS NULL
            """
        ).fetchone()[0]
        self.assertEqual(result, 0)


if __name__ == "__main__":
    unittest.main()
