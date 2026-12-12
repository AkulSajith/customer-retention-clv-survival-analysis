"""Phase 3 baseline chronology, support, and probability gates."""

import unittest
from pathlib import Path

import duckdb
import pandas as pd

from src.phase3 import assert_phase3_invariants


OUTPUTS = Path("outputs")
DB_PATH = Path("work/online_retail.duckdb")


class Phase3GatingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        required = [
            OUTPUTS / "baseline_retention_predictions.parquet",
            OUTPUTS / "baseline_clv_predictions.parquet",
            OUTPUTS / "baseline_segment_hazards.csv",
            OUTPUTS / "supported_cutoff_horizons.csv",
        ]
        if not DB_PATH.exists() or any(not path.exists() for path in required):
            raise unittest.SkipTest("Run Phases 1–3 first")
        cls.connection = duckdb.connect(str(DB_PATH))
        cls.retention = cls.connection.execute(
            f"SELECT * FROM read_parquet('{required[0].as_posix()}')"
        ).fetchdf()
        cls.clv = cls.connection.execute(
            f"SELECT * FROM read_parquet('{required[1].as_posix()}')"
        ).fetchdf()
        cls.hazards = pd.read_csv(required[2])
        cls.support = pd.read_csv(required[3])

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "connection"):
            cls.connection.close()

    def test_baseline_invariants(self) -> None:
        self.assertTrue(
            assert_phase3_invariants(
                self.retention, self.clv, self.hazards, self.support
            )["passed"]
        )

    def test_predictions_vary_by_horizon(self) -> None:
        multi = self.retention.groupby(["customer_id", "scoring_date"]).filter(
            lambda group: len(group) > 1
        )
        self.assertGreater(len(multi), 0)
        self.assertTrue(
            multi.groupby(["customer_id", "scoring_date"])["predicted_retention"]
            .nunique()
            .gt(1)
            .all()
        )

    def test_segment_definitions_are_frozen(self) -> None:
        thresholds = pd.read_csv(OUTPUTS / "baseline_frozen_segment_thresholds.csv")
        self.assertEqual(len(thresholds), 1)
        self.assertEqual(int(thresholds.loc[0, "training_rows"]), 1783)


if __name__ == "__main__":
    unittest.main()
