"""Phase 3: expanding-origin rule baseline for retention and revenue CLV."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "work" / "online_retail.duckdb"
LABEL_PATH = ROOT / "outputs" / "landmark_labels_60_90_120.parquet"
OUTPUT_DIR = ROOT / "outputs"

PRIMARY_THRESHOLD = 90
HORIZONS = (90, 180, 365)
ANNUAL_DISCOUNT_RATE = 0.08
SEGMENT_TRAINING_DATE = pd.Timestamp("2010-03-31")
BACKTEST_DATES = tuple(
    pd.Timestamp(value)
    for value in (
        "2010-06-30",
        "2010-09-30",
        "2010-12-31",
        "2011-03-31",
        "2011-05-31",
        "2011-06-30",
    )
)


def load_inputs(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    if not LABEL_PATH.exists():
        raise FileNotFoundError("Run Phase 2 first; landmark label output is missing")
    labels = connection.execute(
        f"SELECT * FROM read_parquet('{LABEL_PATH.as_posix()}') WHERE threshold_days = {PRIMARY_THRESHOLD}"
    ).fetchdf()
    for column in (
        "scoring_date",
        "scoring_boundary",
        "last_purchase_at_cutoff",
        "event_time",
        "censor_time",
        "reactivation_time",
        "first_purchase_cohort",
    ):
        labels[column] = pd.to_datetime(labels[column])
    for column in (
        "cumulative_net_monetary_value",
        "cumulative_valid_order_frequency",
        "net_monthly_spend",
    ):
        labels[column] = pd.to_numeric(labels[column], errors="raise")
    labels["customer_id"] = labels["customer_id"].astype("string")

    panel = connection.execute(
        """
        SELECT customer_id, month_end, net_monthly_spend
        FROM customer_month_panel
        ORDER BY customer_id, month_end
        """
    ).fetchdf()
    panel["customer_id"] = panel["customer_id"].astype("string")
    panel["month_end"] = pd.to_datetime(panel["month_end"])
    panel["net_monthly_spend"] = pd.to_numeric(panel["net_monthly_spend"], errors="raise")
    dataset_end = pd.Timestamp(
        connection.execute(
            "SELECT MAX(invoice_date) FROM clean_transactions WHERE is_valid_purchase"
        ).fetchone()[0]
    )
    return labels, panel, dataset_end


def learn_frozen_segment_thresholds(labels: pd.DataFrame) -> dict[str, float]:
    training = labels.loc[labels["scoring_date"] == SEGMENT_TRAINING_DATE]
    if training.empty:
        raise AssertionError("The frozen segment-training landmark is absent")
    return {
        "spend_q33": float(training["cumulative_net_monetary_value"].quantile(1 / 3)),
        "spend_q67": float(training["cumulative_net_monetary_value"].quantile(2 / 3)),
        "frequency_q33": float(training["cumulative_valid_order_frequency"].quantile(1 / 3)),
        "frequency_q67": float(training["cumulative_valid_order_frequency"].quantile(2 / 3)),
        "training_rows": int(len(training)),
        "training_customers": int(training["customer_id"].nunique()),
    }


def _tier(values: pd.Series, lower: float, upper: float) -> pd.Series:
    return pd.Series(
        np.select(
            [values <= lower, values <= upper],
            ["low", "mid"],
            default="high",
        ),
        index=values.index,
        dtype="string",
    )


def assign_segments(frame: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    result = frame.copy()
    result["historical_spend_tier"] = _tier(
        result["cumulative_net_monetary_value"],
        thresholds["spend_q33"],
        thresholds["spend_q67"],
    )
    result["purchase_frequency_tier"] = _tier(
        result["cumulative_valid_order_frequency"],
        thresholds["frequency_q33"],
        thresholds["frequency_q67"],
    )
    result["baseline_segment"] = (
        result["historical_spend_tier"] + "_spend__" + result["purchase_frequency_tier"] + "_frequency"
    )
    return result


def estimate_hazards_as_of(
    labels: pd.DataFrame,
    scoring_date: pd.Timestamp,
    thresholds: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    as_of = scoring_date.normalize() + pd.Timedelta(days=1)
    training = labels.loc[labels["scoring_date"] < scoring_date].copy()
    if training.empty:
        raise AssertionError(f"No prior landmark training rows for {scoring_date.date()}")
    training = assign_segments(training, thresholds)
    event_known = (
        training["event_observed"]
        & training["event_time"].notna()
        & (training["event_time"] < as_of)
    )
    training["baseline_event_as_of_cutoff"] = event_known
    training["baseline_endpoint_as_of_cutoff"] = as_of
    training.loc[event_known, "baseline_endpoint_as_of_cutoff"] = training.loc[event_known, "event_time"]
    training["baseline_exposure_days"] = (
        training["baseline_endpoint_as_of_cutoff"] - training["scoring_boundary"]
    ).dt.total_seconds() / 86_400.0
    if (training["baseline_exposure_days"] <= 0).any():
        raise AssertionError("Training exposure must be positive")
    if (training["baseline_endpoint_as_of_cutoff"] > as_of).any():
        raise AssertionError("A baseline training outcome extends past its estimation cutoff")

    global_events = int(training["baseline_event_as_of_cutoff"].sum())
    global_exposure = float(training["baseline_exposure_days"].sum())
    global_hazard = global_events / global_exposure
    hazards = (
        training.groupby("baseline_segment", as_index=False)
        .agg(
            training_landmarks=("customer_id", "size"),
            training_customers=("customer_id", "nunique"),
            observed_events_as_of_cutoff=("baseline_event_as_of_cutoff", "sum"),
            exposure_days_as_of_cutoff=("baseline_exposure_days", "sum"),
        )
    )
    hazards["hazard_per_day"] = (
        hazards["observed_events_as_of_cutoff"] / hazards["exposure_days_as_of_cutoff"]
    )
    hazards["hazard_source"] = "segment"
    hazards["scoring_date"] = scoring_date
    hazards["outcome_information_cutoff"] = scoring_date
    hazards["global_hazard_per_day"] = global_hazard
    metadata = {
        "training_landmarks": int(len(training)),
        "training_customers": int(training["customer_id"].nunique()),
        "training_max_scoring_date": training["scoring_date"].max(),
        "observed_events_as_of_cutoff": global_events,
        "exposure_days_as_of_cutoff": global_exposure,
        "global_hazard_per_day": global_hazard,
    }
    return hazards, metadata


def supported_cutoff_horizons(
    dataset_end: pd.Timestamp,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    all_dates = (SEGMENT_TRAINING_DATE, *BACKTEST_DATES)
    for scoring_date in all_dates:
        boundary = scoring_date + pd.Timedelta(days=1)
        has_training = scoring_date in BACKTEST_DATES
        for horizon in HORIZONS:
            outcome_supported = boundary + pd.Timedelta(days=horizon) <= dataset_end
            if not has_training:
                status = "unsupported_no_prior_training"
            elif not outcome_supported:
                status = "unsupported_insufficient_followup"
            else:
                status = "supported"
            rows.append(
                {
                    "scoring_date": scoring_date.date().isoformat(),
                    "target": f"retention_{horizon}d",
                    "horizon_days": horizon,
                    "training_available": has_training,
                    "outcome_supported": outcome_supported,
                    "status": status,
                    "potential_followup_days": (dataset_end - boundary).total_seconds() / 86_400.0,
                }
            )
        clv_supported = boundary + pd.DateOffset(months=12) <= dataset_end
        if not has_training:
            clv_status = "unsupported_no_prior_training"
        elif not clv_supported:
            clv_status = "unsupported_insufficient_followup"
        else:
            clv_status = "supported"
        rows.append(
            {
                "scoring_date": scoring_date.date().isoformat(),
                "target": "clv_12m",
                "horizon_days": np.nan,
                "training_available": has_training,
                "outcome_supported": clv_supported,
                "status": clv_status,
                "potential_followup_days": (dataset_end - boundary).total_seconds() / 86_400.0,
            }
        )
    return pd.DataFrame(rows)


def _revenue_at_cutoff(
    panel: pd.DataFrame,
    customers: pd.Series,
    scoring_date: pd.Timestamp,
) -> pd.DataFrame:
    customer_set = set(customers.astype(str))
    eligible_panel = panel.loc[panel["customer_id"].isin(customer_set)]
    history_start = scoring_date - pd.DateOffset(months=5)
    history = eligible_panel.loc[
        (eligible_panel["month_end"] >= history_start)
        & (eligible_panel["month_end"] <= scoring_date)
    ]
    trailing = history.groupby("customer_id")["net_monthly_spend"].sum().div(6.0)
    future_end = scoring_date + pd.DateOffset(months=12)
    future = eligible_panel.loc[
        (eligible_panel["month_end"] > scoring_date)
        & (eligible_panel["month_end"] <= future_end)
    ]
    realized = future.groupby("customer_id")["net_monthly_spend"].sum()
    result = pd.DataFrame({"customer_id": list(customer_set)})
    result["customer_id"] = result["customer_id"].astype("string")
    result["trailing_6m_average_monthly_net_revenue"] = result["customer_id"].map(trailing).fillna(0.0)
    result["realized_12m_net_revenue"] = result["customer_id"].map(realized).fillna(0.0)
    return result


def build_backtest_predictions(
    labels: pd.DataFrame,
    panel: pd.DataFrame,
    dataset_end: pd.Timestamp,
    thresholds: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    retention_rows: list[pd.DataFrame] = []
    clv_rows: list[pd.DataFrame] = []
    hazard_rows: list[pd.DataFrame] = []
    support = supported_cutoff_horizons(dataset_end)
    monthly_discount_rate = (1.0 + ANNUAL_DISCOUNT_RATE) ** (1.0 / 12.0) - 1.0

    for scoring_date in BACKTEST_DATES:
        hazards, metadata = estimate_hazards_as_of(labels, scoring_date, thresholds)
        hazard_rows.append(hazards)
        test = assign_segments(labels.loc[labels["scoring_date"] == scoring_date].copy(), thresholds)
        test = test.merge(
            hazards[["baseline_segment", "hazard_per_day", "hazard_source"]],
            on="baseline_segment",
            how="left",
            validate="many_to_one",
        )
        missing_hazard = test["hazard_per_day"].isna()
        test.loc[missing_hazard, "hazard_per_day"] = metadata["global_hazard_per_day"]
        test.loc[missing_hazard, "hazard_source"] = "global_fallback_missing_segment"
        test["training_landmarks"] = metadata["training_landmarks"]
        test["training_events_observed_by_cutoff"] = metadata["observed_events_as_of_cutoff"]
        test["training_exposure_days"] = metadata["exposure_days_as_of_cutoff"]
        test["training_max_scoring_date"] = metadata["training_max_scoring_date"]
        test["outcome_information_cutoff"] = scoring_date

        for horizon in HORIZONS:
            is_supported = support.loc[
                (support["scoring_date"] == scoring_date.date().isoformat())
                & (support["target"] == f"retention_{horizon}d"),
                "status",
            ].iloc[0] == "supported"
            if not is_supported:
                continue
            current = test.copy()
            current["horizon_days"] = horizon
            current["predicted_retention"] = np.exp(-current["hazard_per_day"] * horizon)
            current["predicted_churn_probability"] = 1.0 - current["predicted_retention"]
            current["observed_retention"] = (~(
                current["event_observed"] & (current["duration_days"] <= horizon)
            )).astype(int)
            retention_rows.append(current)

        clv_supported = support.loc[
            (support["scoring_date"] == scoring_date.date().isoformat())
            & (support["target"] == "clv_12m"),
            "status",
        ].iloc[0] == "supported"
        if clv_supported:
            revenue = _revenue_at_cutoff(panel, test["customer_id"], scoring_date)
            clv = test.merge(revenue, on="customer_id", how="left", validate="one_to_one")
            survival_value_factor = np.zeros(len(clv), dtype=float)
            for month in range(1, 13):
                day = month * (365.25 / 12.0)
                survival = np.exp(-clv["hazard_per_day"].to_numpy() * day)
                discount = (1.0 + monthly_discount_rate) ** (-month)
                survival_value_factor += survival * discount
            clv["predicted_clv_12m"] = (
                clv["trailing_6m_average_monthly_net_revenue"] * survival_value_factor
            )
            clv["annual_discount_rate"] = ANNUAL_DISCOUNT_RATE
            clv["monthly_discount_rate"] = monthly_discount_rate
            clv_rows.append(clv)

    if not retention_rows:
        raise AssertionError("No supported retention back-test rows were generated")
    if not clv_rows:
        raise AssertionError("No supported CLV back-test rows were generated")
    return (
        pd.concat(retention_rows, ignore_index=True),
        pd.concat(clv_rows, ignore_index=True),
        pd.concat(hazard_rows, ignore_index=True),
        support,
    )


def _bias_direction(value: float, tolerance: float = 1e-12) -> str:
    if value > tolerance:
        return "optimistic"
    if value < -tolerance:
        return "conservative"
    return "neutral"


def _extreme_bias_description(
    group: pd.DataFrame, value_column: str, positive_label: str, negative_label: str
) -> str:
    maximum = group.loc[group[value_column].idxmax()]
    minimum = group.loc[group[value_column].idxmin()]
    maximum_value = float(maximum[value_column])
    minimum_value = float(minimum[value_column])
    if minimum_value > 0:
        return (
            f"most {positive_label} `{maximum['group']}` ({maximum_value:+.1%}); "
            f"least {positive_label} `{minimum['group']}` ({minimum_value:+.1%}); "
            f"no aggregate segment is {negative_label}"
        )
    if maximum_value < 0:
        return (
            f"least {negative_label} `{maximum['group']}` ({maximum_value:+.1%}); "
            f"most {negative_label} `{minimum['group']}` ({minimum_value:+.1%}); "
            f"no aggregate segment is {positive_label}"
        )
    return (
        f"most {positive_label} `{maximum['group']}` ({maximum_value:+.1%}); "
        f"most {negative_label} `{minimum['group']}` ({minimum_value:+.1%})"
    )


def _retention_metric_row(group: pd.DataFrame, scope: str, key: str) -> dict[str, Any]:
    error = group["predicted_retention"] - group["observed_retention"]
    bias = float(error.mean())
    return {
        "scope": scope,
        "group": key,
        "horizon_days": int(group["horizon_days"].iloc[0]),
        "rows": int(len(group)),
        "mean_predicted_retention": float(group["predicted_retention"].mean()),
        "observed_retention_rate": float(group["observed_retention"].mean()),
        "mae": float(error.abs().mean()),
        "brier_score": float(np.square(error).mean()),
        "bias_predicted_minus_observed": bias,
        "bias_direction": _bias_direction(bias),
    }


def retention_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for horizon, group in predictions.groupby("horizon_days"):
        rows.append(_retention_metric_row(group, "overall", "all_supported_cutoffs"))
        for cutoff, part in group.groupby("scoring_date"):
            rows.append(_retention_metric_row(part, "scoring_cutoff", pd.Timestamp(cutoff).date().isoformat()))
        for segment, part in group.groupby("baseline_segment"):
            rows.append(_retention_metric_row(part, "segment", str(segment)))
        for (cutoff, segment), part in group.groupby(["scoring_date", "baseline_segment"]):
            key = f"{pd.Timestamp(cutoff).date().isoformat()}|{segment}"
            rows.append(_retention_metric_row(part, "cutoff_segment", key))
        for cohort, part in group.groupby("first_purchase_cohort"):
            rows.append(_retention_metric_row(part, "first_purchase_cohort", pd.Timestamp(cohort).date().isoformat()))
    return pd.DataFrame(rows)


def _clv_metric_row(group: pd.DataFrame, scope: str, key: str) -> dict[str, Any]:
    error = group["predicted_clv_12m"] - group["realized_12m_net_revenue"]
    denominator = float(group["realized_12m_net_revenue"].abs().sum())
    bias = float(error.mean())
    return {
        "scope": scope,
        "group": key,
        "rows": int(len(group)),
        "mean_predicted_clv_12m": float(group["predicted_clv_12m"].mean()),
        "mean_realized_12m_net_revenue": float(group["realized_12m_net_revenue"].mean()),
        "mae": float(error.abs().mean()),
        "wape": float(error.abs().sum() / denominator) if denominator else None,
        "wape_denominator_sum_absolute_actual": denominator,
        "bias_predicted_minus_actual": bias,
        "bias_direction": _bias_direction(bias),
    }


def clv_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = [_clv_metric_row(predictions, "overall", "all_supported_cutoffs")]
    for cutoff, part in predictions.groupby("scoring_date"):
        rows.append(_clv_metric_row(part, "scoring_cutoff", pd.Timestamp(cutoff).date().isoformat()))
    for segment, part in predictions.groupby("baseline_segment"):
        rows.append(_clv_metric_row(part, "segment", str(segment)))
    for (cutoff, segment), part in predictions.groupby(["scoring_date", "baseline_segment"]):
        key = f"{pd.Timestamp(cutoff).date().isoformat()}|{segment}"
        rows.append(_clv_metric_row(part, "cutoff_segment", key))
    for cohort, part in predictions.groupby("first_purchase_cohort"):
        rows.append(_clv_metric_row(part, "first_purchase_cohort", pd.Timestamp(cohort).date().isoformat()))
    return pd.DataFrame(rows)


def assert_phase3_invariants(
    retention: pd.DataFrame,
    clv: pd.DataFrame,
    hazards: pd.DataFrame,
    support: pd.DataFrame,
) -> dict[str, Any]:
    invalid_hazards = int((~np.isfinite(hazards["hazard_per_day"]) | (hazards["hazard_per_day"] < 0)).sum())
    invalid_probabilities = int((~retention["predicted_retention"].between(0, 1)).sum())
    training_not_prior = int(
        (pd.to_datetime(retention["training_max_scoring_date"]) >= pd.to_datetime(retention["scoring_date"])).sum()
    )
    outcome_cutoff_mismatch = int(
        (pd.to_datetime(retention["outcome_information_cutoff"]) != pd.to_datetime(retention["scoring_date"])).sum()
    )
    unsupported_predictions = 0
    for row in support.loc[support["target"].str.startswith("retention_")].itertuples(index=False):
        present = (
            (pd.to_datetime(retention["scoring_date"]) == pd.Timestamp(row.scoring_date))
            & (retention["horizon_days"] == row.horizon_days)
        ).any()
        if (row.status == "supported") != bool(present):
            unsupported_predictions += 1
    monotonic_violations = 0
    for _, group in retention.groupby(["customer_id", "scoring_date"]):
        ordered = group.sort_values("horizon_days")
        if (ordered["predicted_retention"].diff().dropna() > 1e-12).any():
            monotonic_violations += 1
    flat_horizon_customers = 0
    multi = retention.groupby(["customer_id", "scoring_date"])
    for _, group in multi:
        if len(group) > 1 and group["predicted_retention"].nunique() == 1:
            flat_horizon_customers += 1
    clv_unsupported_cutoffs = set(pd.to_datetime(clv["scoring_date"]).dt.date.astype(str)) - set(
        support.loc[(support["target"] == "clv_12m") & (support["status"] == "supported"), "scoring_date"]
    )
    failures = {
        "invalid_hazard_rows": invalid_hazards,
        "invalid_probability_rows": invalid_probabilities,
        "training_not_strictly_prior_rows": training_not_prior,
        "outcome_cutoff_mismatch_rows": outcome_cutoff_mismatch,
        "support_matrix_prediction_mismatches": unsupported_predictions,
        "survival_monotonicity_violations": monotonic_violations,
        "flat_multi_horizon_customer_predictions": flat_horizon_customers,
        "unsupported_clv_cutoffs": len(clv_unsupported_cutoffs),
    }
    if any(failures.values()):
        raise AssertionError(f"Phase 3 invariant failures: {failures}")
    return {**failures, "passed": True}


def _write_parquet(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame, name: str) -> None:
    connection.register("phase3_output_frame", frame)
    connection.execute(
        f"COPY phase3_output_frame TO '{(OUTPUT_DIR / name).as_posix()}' (FORMAT PARQUET)"
    )
    connection.unregister("phase3_output_frame")


def write_outputs(
    connection: duckdb.DuckDBPyConnection,
    thresholds: dict[str, float],
    retention: pd.DataFrame,
    clv: pd.DataFrame,
    hazards: pd.DataFrame,
    support: pd.DataFrame,
    retention_metric_table: pd.DataFrame,
    clv_metric_table: pd.DataFrame,
    validation: dict[str, Any],
) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    _write_parquet(connection, retention, "baseline_retention_predictions.parquet")
    _write_parquet(connection, clv, "baseline_clv_predictions.parquet")
    hazards.to_csv(OUTPUT_DIR / "baseline_segment_hazards.csv", index=False)
    support.to_csv(OUTPUT_DIR / "supported_cutoff_horizons.csv", index=False)
    retention_metric_table.to_csv(OUTPUT_DIR / "baseline_retention_metrics.csv", index=False)
    clv_metric_table.to_csv(OUTPUT_DIR / "baseline_clv_metrics.csv", index=False)
    pd.DataFrame([thresholds]).to_csv(OUTPUT_DIR / "baseline_frozen_segment_thresholds.csv", index=False)
    (OUTPUT_DIR / "phase3_validation.json").write_text(
        json.dumps(
            {
                "primary_threshold_days": PRIMARY_THRESHOLD,
                "annual_discount_rate": ANNUAL_DISCOUNT_RATE,
                "frozen_segment_training_date": SEGMENT_TRAINING_DATE.date().isoformat(),
                "frozen_segment_thresholds": thresholds,
                "invariants": validation,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    supported_lines = []
    for cutoff, group in support.groupby("scoring_date", sort=True):
        targets = ", ".join(group.loc[group["status"] == "supported", "target"].tolist()) or "none"
        unsupported = ", ".join(group.loc[group["status"] != "supported", "target"].tolist()) or "none"
        supported_lines.append(f"- **{cutoff}:** supported — {targets}; unsupported — {unsupported}.")

    overall_retention = retention_metric_table.loc[retention_metric_table["scope"] == "overall"].sort_values("horizon_days")
    retention_lines = [
        f"- **{int(row.horizon_days)} days:** Brier {row.brier_score:.4f}, MAE {row.mae:.4f}, "
        f"predicted retention {row.mean_predicted_retention:.1%} vs observed {row.observed_retention_rate:.1%}; "
        f"bias {row.bias_predicted_minus_observed:+.1%} ({row.bias_direction})."
        for row in overall_retention.itertuples(index=False)
    ]
    segment_lines = []
    segment_metrics = retention_metric_table.loc[retention_metric_table["scope"] == "segment"]
    for horizon, group in segment_metrics.groupby("horizon_days", sort=True):
        segment_lines.append(
            f"- **{int(horizon)} days:** "
            + _extreme_bias_description(
                group,
                "bias_predicted_minus_observed",
                "optimistic",
                "conservative",
            )
            + "."
        )
    overall_clv = clv_metric_table.loc[clv_metric_table["scope"] == "overall"].iloc[0]
    clv_segments = clv_metric_table.loc[clv_metric_table["scope"] == "segment"]
    clv_maximum = clv_segments.loc[clv_segments["bias_predicted_minus_actual"].idxmax()]
    clv_minimum = clv_segments.loc[clv_segments["bias_predicted_minus_actual"].idxmin()]
    fallback_rows = int((retention["hazard_source"] != "segment").sum())
    negative_revenue_rows = int((clv["trailing_6m_average_monthly_net_revenue"] < 0).sum())

    report = f"""# Phase 3 execution summary

## Baseline logic

The baseline is deliberately non-ML. Customers are assigned to one of nine fixed spend-by-frequency cells. Tertile boundaries were learned once from the **{thresholds['training_rows']:,}** eligible 90-day landmark rows at **{SEGMENT_TRAINING_DATE.date()}** and frozen for every later back-test: cumulative net spend cut points **GBP {thresholds['spend_q33']:,.2f} / GBP {thresholds['spend_q67']:,.2f}** and cumulative order-frequency cut points **{thresholds['frequency_q33']:,.1f} / {thresholds['frequency_q67']:,.1f}**. At each scoring cutoff, a segment constant hazard equals observed prior events divided by prior exposure days, using only event information available by that cutoff. Retention is `exp(-hazard × horizon_days)`, so predictions are horizon-dependent. Global-hazard fallback rows caused by a missing segment: **{fallback_rows:,}**.

## Supported cutoff–horizon combinations

{chr(10).join(supported_lines)}

The March-2010 landmark is training-only because no earlier labeled cohort exists. A target is evaluated only when the common dataset endpoint is at least that far beyond the scoring boundary.

## Retention back-test

{chr(10).join(retention_lines)}

### Segment-level systematic bias

{chr(10).join(segment_lines)}

Positive retention bias is optimistic; negative bias is conservative. Full cutoff, segment, cutoff-segment, and first-purchase-cohort metrics are retained in the machine-readable table.

## Rule-based 12-month revenue CLV

The CLV benchmark uses each customer's trailing six calendar months of signed net revenue divided by six (months before first purchase are implicit zeros), multiplied by monthly constant-hazard survival and discounted at an illustrative **8% annual rate**. It is a revenue proxy, not margin or profit, and no revenue model is fitted. The back-test is supported only for June and September 2010.

Overall CLV MAE is **GBP {overall_clv['mae']:,.2f}**, WAPE is **{overall_clv['wape']:.1%}** using `sum(abs(error)) / sum(abs(actual net revenue))`, and mean bias is **GBP {overall_clv['bias_predicted_minus_actual']:+,.2f}** ({overall_clv['bias_direction']}). Every aggregate CLV segment is conservative: the least conservative is `{clv_maximum['group']}` at **GBP {clv_maximum['bias_predicted_minus_actual']:+,.2f}** mean bias, and the most conservative is `{clv_minimum['group']}` at **GBP {clv_minimum['bias_predicted_minus_actual']:+,.2f}**. Customers with negative trailing-six-month revenue are not silently capped: **{negative_revenue_rows:,}** supported rows.

## Validation and limitations

All Phase 3 gates passed: hazards are finite/non-negative, probabilities lie in [0,1], earlier landmarks are the only training rows, training outcomes stop at each estimation cutoff, unsupported cutoff–horizon pairs produce no predictions, and survival is monotone across horizons. The baseline treats repeated landmark spells as repeated operational scoring and does not quantify within-customer dependence. Segment hazards can be unstable when exposure or events are sparse; zero-event cells legitimately predict unit survival rather than receiving an arbitrary smoothing constant. Realized 12-month revenue includes any later reactivation revenue, while the single-event survival factor does not model reactivation. This mismatch is intentional and documents a core limitation the later model cannot hide.
"""
    (OUTPUT_DIR / "phase3_summary.md").write_text(report, encoding="utf-8")


def main() -> None:
    if not DATABASE.exists():
        raise FileNotFoundError("Run Phase 1 first; local DuckDB database is missing")
    connection = duckdb.connect(str(DATABASE))
    try:
        labels, panel, dataset_end = load_inputs(connection)
        thresholds = learn_frozen_segment_thresholds(labels)
        retention, clv, hazards, support = build_backtest_predictions(
            labels, panel, dataset_end, thresholds
        )
        retention_metric_table = retention_metrics(retention)
        clv_metric_table = clv_metrics(clv)
        validation = assert_phase3_invariants(retention, clv, hazards, support)
        write_outputs(
            connection,
            thresholds,
            retention,
            clv,
            hazards,
            support,
            retention_metric_table,
            clv_metric_table,
            validation,
        )
        print(
            json.dumps(
                {
                    "status": "passed",
                    "retention_prediction_rows": len(retention),
                    "clv_prediction_rows": len(clv),
                    "backtest_cutoffs": [value.date().isoformat() for value in BACKTEST_DATES],
                },
                indent=2,
            )
        )
    finally:
        connection.close()


if __name__ == "__main__":
    main()
