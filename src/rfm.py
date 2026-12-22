"""Rule-based customer segmentation from the Phase 1 customer-month panel."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = ROOT / "outputs" / "customer_month_panel.parquet"
TEMPLATE_PATH = Path(__file__).with_name("rfm_dashboard.html")

# Evaluate rules from top to bottom. Every customer belongs to exactly one segment.
SEGMENT_RULES = (
    ("Hibernating", "Last purchase was six or more calendar months ago."),
    ("At risk", "Last purchase was three to five calendar months ago."),
    ("Champions", "Purchased recently, with at least three orders and £500 net spend in six months."),
    ("Loyal", "Purchased recently, with at least two orders in six months."),
    ("New or occasional", "Purchased recently, with one order in six months."),
)

RFM_SQL = """
WITH panel AS (
    SELECT customer_id, month_end, months_since_most_recent_valid_purchase AS recency_months,
           monthly_distinct_valid_order_count, net_monthly_spend
    FROM read_parquet(?)
    WHERE NOT is_partial_observation_month
),
features AS (
    SELECT customer_id, month_end, recency_months,
           SUM(monthly_distinct_valid_order_count) OVER six_months AS orders_6m,
           SUM(net_monthly_spend) OVER six_months AS net_spend_6m,
           net_monthly_spend,
           MIN(month_end) OVER () AS first_month
    FROM panel
    WINDOW six_months AS (
        PARTITION BY customer_id ORDER BY month_end ROWS BETWEEN 5 PRECEDING AND CURRENT ROW
    )
)
SELECT customer_id, month_end, recency_months, orders_6m::BIGINT AS orders_6m,
       net_spend_6m::DOUBLE AS net_spend_6m, net_monthly_spend::DOUBLE AS net_monthly_spend
FROM features
WHERE DATE_DIFF('month', first_month, month_end) >= 5
ORDER BY month_end, customer_id
"""


def assign_segments(frame: pd.DataFrame) -> pd.Series:
    recency = frame["recency_months"]
    orders = frame["orders_6m"]
    spend = frame["net_spend_6m"]
    segments = pd.Series("New or occasional", index=frame.index, dtype="string")
    recent = recency.lt(3)
    segments.loc[recent & orders.ge(2)] = "Loyal"
    segments.loc[recent & orders.ge(3) & spend.ge(500)] = "Champions"
    segments.loc[recency.between(3, 5)] = "At risk"
    segments.loc[recency.ge(6)] = "Hibernating"
    return segments


def load_segments(panel_path: Path = PANEL_PATH) -> pd.DataFrame:
    if not panel_path.is_file():
        raise FileNotFoundError(f"{panel_path} is missing. Run 01_data_quality_and_panel.py first.")
    with duckdb.connect() as connection:
        frame = connection.execute(RFM_SQL, [str(panel_path)]).fetchdf()
    if frame.empty:
        raise ValueError("The panel must contain at least six observed months.")
    if frame.duplicated(["customer_id", "month_end"]).any():
        raise ValueError("The panel contains duplicate customer-month keys.")
    invalid_recent = frame["recency_months"].lt(3) & frame["orders_6m"].lt(1)
    if frame.isna().any().any() or frame["recency_months"].lt(0).any() or invalid_recent.any():
        raise ValueError("The panel contains invalid RFM inputs.")
    frame["segment"] = assign_segments(frame)
    return frame


def dashboard_data(frame: pd.DataFrame) -> dict:
    """Build only aggregate rows for the standalone dashboard."""
    profiles = (
        frame.groupby(["month_end", "segment"], sort=False)
        .agg(
            customers=("segment", "size"),
            monthly_net_spend=("net_monthly_spend", "sum"),
            median_recency=("recency_months", "median"),
            median_orders=("orders_6m", "median"),
            median_spend=("net_spend_6m", "median"),
        )
        .reset_index()
    )
    profiles["month_end"] = profiles["month_end"].dt.strftime("%Y-%m-%d")
    profiles[["monthly_net_spend", "median_spend"]] = profiles[
        ["monthly_net_spend", "median_spend"]
    ].round(2)
    return {
        "segments": [{"name": name, "rule": rule} for name, rule in SEGMENT_RULES],
        "months": sorted(profiles["month_end"].unique()),
        "profiles": profiles.to_dict(orient="records"),
    }


def write_outputs(frame: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    data = json.dumps(dashboard_data(frame), allow_nan=False).replace("<", "\\u003c")
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)
    dashboard = output_dir / "rfm_dashboard.html"
    dashboard.write_text(template.replace("{{DATA}}", data), encoding="utf-8")
    latest_snapshot = output_dir / "rfm_latest_customer_segments.csv"
    frame.loc[frame["month_end"].eq(frame["month_end"].max())].to_csv(
        latest_snapshot, index=False, date_format="%Y-%m-%d"
    )
    return dashboard, latest_snapshot


def main() -> None:
    frame = load_segments()
    dashboard, latest_snapshot = write_outputs(frame, PANEL_PATH.parent)
    print(f"Dashboard: {dashboard}")
    print(f"Latest customer segment assignments: {latest_snapshot}")
