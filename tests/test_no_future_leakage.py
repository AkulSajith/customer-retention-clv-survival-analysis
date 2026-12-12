"""Phase 1 gating tests; runnable with pytest or as a unittest module."""

import unittest
from pathlib import Path

import duckdb

from src.phase1 import assert_no_future_leakage, assert_panel_invariants, assert_unique_panel_key


DB_PATH = Path("work/online_retail.duckdb")


class Phase1GatingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DB_PATH.exists():
            raise unittest.SkipTest("Run python 01_data_quality_and_panel.py first")
        cls.connection = duckdb.connect(str(DB_PATH))

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "connection"):
            cls.connection.close()

    def test_customer_month_key_is_unique(self) -> None:
        assert_unique_panel_key(self.connection, "customer_month_panel")

    def test_panel_feature_invariants(self) -> None:
        result = assert_panel_invariants(self.connection, "customer_month_panel")
        self.assertTrue(result["passed"])
        self.assertGreater(result["zero_purchase_month_rows"], 0)

    def test_later_transactions_do_not_change_earlier_features(self) -> None:
        assert_no_future_leakage(
            self.connection,
            cutoff_date="2011-06-30",
            full_panel="customer_month_panel",
        )


if __name__ == "__main__":
    unittest.main()
