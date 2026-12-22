import json

import duckdb
import pandas as pd

from src.rfm import assign_segments, dashboard_data, load_segments, write_outputs


def test_segment_boundaries_use_recency_first_and_keep_signed_value():
    rows = pd.DataFrame(
        {
            "recency_months": [0, 2, 2, 0, 3, 5, 6],
            "orders_6m": [3, 3, 2, 1, 9, 4, 0],
            "net_spend_6m": [500, 499, -20, 600, 900, 700, -25],
        }
    )
    assert assign_segments(rows).tolist() == [
        "Champions", "Loyal", "Loyal", "New or occasional",
        "At risk", "At risk", "Hibernating",
    ]


def test_dashboard_reads_trailing_panel_only_and_embeds_aggregate_data(tmp_path):
    month_ends = list(pd.date_range("2011-01-31", periods=9, freq="ME"))
    panel = pd.DataFrame(
        {
            "customer_id": [12345] * 9 + [12346],
            "month_end": month_ends + [month_ends[7]],
            "months_since_most_recent_valid_purchase": [0, 0, 1, 2, 3, 4, 0, 1, 0, 0],
            "monthly_distinct_valid_order_count": [1, 2, 0, 0, 0, 0, 1, 0, 8, 1],
            "net_monthly_spend": [200, 120, 0, 0, 0, -20, 80, -10, 2000, 30],
            "is_partial_observation_month": [False] * 8 + [True, False],
        }
    )
    path = tmp_path / "panel.parquet"
    with duckdb.connect() as connection:
        connection.register("test_panel", panel)
        connection.table("test_panel").write_parquet(str(path))

    frame = load_segments(path)
    assert frame["segment"].tolist() == ["At risk", "Loyal", "New or occasional", "New or occasional"]
    assert frame["orders_6m"].tolist() == [3, 3, 1, 1]
    assert frame["net_spend_6m"].tolist() == [300.0, 180.0, 50.0, 30.0]

    data = dashboard_data(frame)
    assert data["months"] == ["2011-06-30", "2011-07-31", "2011-08-31"]
    latest = [row for row in data["profiles"] if row["month_end"] == "2011-08-31"]
    assert len(latest) == 1
    assert (latest[0]["customers"], latest[0]["monthly_net_spend"]) == (2, 20.0)
    assert latest[0]["median_spend"] == 40.0

    dashboard, snapshot = write_outputs(frame, tmp_path)
    html = dashboard.read_text(encoding="utf-8")
    embedded = html.split('id="rfm-data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == data
    assert "customer_id" not in embedded
    assert pd.read_csv(snapshot)["customer_id"].tolist() == [12345, 12346]
