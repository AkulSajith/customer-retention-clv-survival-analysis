"""Additional Phase 3 support and zero-event audits over persisted baseline outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.phase3 import BACKTEST_DATES, assign_segments


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
DATABASE = ROOT / "work" / "online_retail.duckdb"


def _read_inputs(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    paths = {
        "labels": OUTPUT_DIR / "landmark_labels_60_90_120.parquet",
        "retention": OUTPUT_DIR / "baseline_retention_predictions.parquet",
        "clv": OUTPUT_DIR / "baseline_clv_predictions.parquet",
        "hazards": OUTPUT_DIR / "baseline_segment_hazards.csv",
        "support": OUTPUT_DIR / "supported_cutoff_horizons.csv",
        "thresholds": OUTPUT_DIR / "baseline_frozen_segment_thresholds.csv",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Phase 3 outputs are missing: {missing}")
    labels = connection.execute(
        f"SELECT * FROM read_parquet('{paths['labels'].as_posix()}') WHERE threshold_days = 90"
    ).fetchdf()
    retention = connection.execute(
        f"SELECT * FROM read_parquet('{paths['retention'].as_posix()}')"
    ).fetchdf()
    clv = connection.execute(
        f"SELECT * FROM read_parquet('{paths['clv'].as_posix()}')"
    ).fetchdf()
    for frame in (labels, retention, clv):
        for column in (
            "scoring_date",
            "scoring_boundary",
            "event_time",
            "censor_time",
        ):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column])
    labels["cumulative_net_monetary_value"] = pd.to_numeric(
        labels["cumulative_net_monetary_value"], errors="raise"
    )
    labels["cumulative_valid_order_frequency"] = pd.to_numeric(
        labels["cumulative_valid_order_frequency"], errors="raise"
    )
    thresholds = pd.read_csv(paths["thresholds"]).iloc[0].to_dict()
    hazards = pd.read_csv(paths["hazards"])
    hazards["scoring_date"] = pd.to_datetime(hazards["scoring_date"])
    support = pd.read_csv(paths["support"])
    return {
        "labels": labels,
        "retention": retention,
        "clv": clv,
        "hazards": hazards,
        "support": support,
        "thresholds": thresholds,
    }


def calculate_segment_estimation_support(
    labels: pd.DataFrame,
    hazards: pd.DataFrame,
    thresholds: dict[str, float],
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for scoring_date in BACKTEST_DATES:
        as_of = scoring_date + pd.Timedelta(days=1)
        training = assign_segments(labels.loc[labels["scoring_date"] < scoring_date].copy(), thresholds)
        event_known = (
            training["event_observed"]
            & training["event_time"].notna()
            & (training["event_time"] < as_of)
        )
        training["event_known_for_addendum"] = event_known
        training["endpoint_as_of_cutoff"] = as_of
        training.loc[event_known, "endpoint_as_of_cutoff"] = training.loc[event_known, "event_time"]
        training["exposure_days_as_of_cutoff"] = (
            training["endpoint_as_of_cutoff"] - training["scoring_boundary"]
        ).dt.total_seconds() / 86_400.0
        cell = (
            training.groupby("baseline_segment", as_index=False)
            .agg(
                training_landmarks_recomputed=("customer_id", "size"),
                observed_events_recomputed=("event_known_for_addendum", "sum"),
                maximum_followup_days_for_hazard=("exposure_days_as_of_cutoff", "max"),
            )
        )
        cell["observed_events_recomputed"] = cell["observed_events_recomputed"].astype(int)
        cell["scoring_date"] = scoring_date
        rows.append(cell)
    result = pd.concat(rows, ignore_index=True)
    audit = result.merge(
        hazards[
            [
                "scoring_date",
                "baseline_segment",
                "training_landmarks",
                "observed_events_as_of_cutoff",
                "exposure_days_as_of_cutoff",
                "hazard_per_day",
            ]
        ],
        on=["scoring_date", "baseline_segment"],
        how="outer",
        validate="one_to_one",
    )
    audit["zero_observed_events"] = audit["observed_events_as_of_cutoff"].eq(0)
    audit["unit_survival_hazard"] = audit["hazard_per_day"].eq(0)
    mismatch = (
        audit["training_landmarks_recomputed"].ne(audit["training_landmarks"])
        | audit["observed_events_recomputed"].ne(audit["observed_events_as_of_cutoff"])
        | audit["zero_observed_events"].ne(audit["unit_survival_hazard"])
    )
    if mismatch.any():
        raise AssertionError(f"{int(mismatch.sum())} persisted hazard cells fail recomputation")
    return audit.sort_values(["scoring_date", "baseline_segment"]).reset_index(drop=True)


def build_support_addendum(
    support: pd.DataFrame,
    retention: pd.DataFrame,
    clv: pd.DataFrame,
    cells: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in support.itertuples(index=False):
        scoring_date = pd.Timestamp(record.scoring_date)
        cutoff_cells = cells.loc[cells["scoring_date"] == scoring_date]
        if record.target.startswith("retention_"):
            horizon = float(record.horizon_days)
            predictions = retention.loc[
                (pd.to_datetime(retention["scoring_date"]) == scoring_date)
                & (retention["horizon_days"] == horizon)
            ].copy()
        else:
            horizon = 365.25
            predictions = clv.loc[pd.to_datetime(clv["scoring_date"]) == scoring_date].copy()
        prediction_generated = not predictions.empty
        if prediction_generated:
            predictions = predictions.merge(
                cutoff_cells[["baseline_segment", "maximum_followup_days_for_hazard"]],
                on="baseline_segment",
                how="left",
                validate="many_to_one",
            )
            if predictions["maximum_followup_days_for_hazard"].isna().any():
                raise AssertionError("A prediction lacks segment-specific estimation support")
            extrapolating = horizon > predictions["maximum_followup_days_for_hazard"] + 1e-12
            extrapolating_rows: int | None = int(extrapolating.sum())
            extrapolating_percentage: float | None = float(extrapolating.mean())
            extrapolation_status = "yes" if extrapolating.any() else "no"
        else:
            extrapolating_rows = None
            extrapolating_percentage = None
            extrapolation_status = "not_applicable_no_prediction"
        rows.append(
            {
                "scoring_date": record.scoring_date,
                "target": record.target,
                "prediction_horizon_days": horizon,
                "outcome_evaluation_supported": bool(record.outcome_supported),
                "prediction_generated": prediction_generated,
                "original_status": record.status,
                "global_maximum_estimation_followup_days": float(
                    cutoff_cells["maximum_followup_days_for_hazard"].max()
                )
                if not cutoff_cells.empty
                else None,
                "minimum_segment_maximum_followup_days": float(
                    cutoff_cells["maximum_followup_days_for_hazard"].min()
                )
                if not cutoff_cells.empty
                else None,
                "maximum_segment_maximum_followup_days": float(
                    cutoff_cells["maximum_followup_days_for_hazard"].max()
                )
                if not cutoff_cells.empty
                else None,
                "prediction_rows": int(len(predictions)),
                "extrapolating_prediction_rows": extrapolating_rows,
                "extrapolating_prediction_percentage": extrapolating_percentage,
                "extrapolates_beyond_segment_estimation_support": extrapolation_status,
            }
        )
    return pd.DataFrame(rows)


def write_phase7_registry() -> None:
    text = """# Registered Phase 7 sensitivity analysis

Registered before Phase 4; this does not change the Phase 3 baseline or primary business target.

## Primary target retained

The primary 12-month business target remains all subsequently realized signed net revenue within the supported 12-month window, including revenue after a customer's first inactivity event and any later reactivation. This is the operational cash-flow target used in Phase 3.

## Pre-specified sensitivity target

Phase 7 must additionally evaluate **spell-consistent realized revenue** using the same predictions and no new model:

- Start immediately after the scoring boundary.
- End at the earlier of the 12-month horizon or the first observed qualifying inactivity event.
- Include signed net transaction revenue with transaction timestamps strictly before the inactivity-event timestamp; a purchase at or after that timestamp is reactivation and is excluded.
- If no event is observed within 12 months, retain all realized revenue through 12 months.
- Do not refit, select, or recalibrate a model using this sensitivity target.

Phase 7 must report customer-level MAE, aggregate WAPE, mean bias, and segment/cohort bias under both targets, plus the amount and percentage of realized revenue removed by the spell-consistent definition. The difference quantifies the structural effect of post-inactivity reactivation without adding a competing-risk, recurrent-event, revenue, or other new model.
"""
    (OUTPUT_DIR / "phase7_sensitivity_registry.md").write_text(text, encoding="utf-8")


def write_addendum(
    support_addendum: pd.DataFrame,
    cells: pd.DataFrame,
    retention: pd.DataFrame,
) -> dict[str, Any]:
    zero_cells = cells.loc[cells["zero_observed_events"]]
    unit_rows = retention.loc[
        retention["hazard_per_day"].eq(0) & retention["predicted_retention"].eq(1)
    ]
    zero_cell_count = int(len(zero_cells))
    total_cell_count = int(len(cells))
    unit_row_count = int(len(unit_rows))
    total_prediction_rows = int(len(retention))
    unit_customer_cutoffs = int(
        unit_rows[["customer_id", "scoring_date"]].drop_duplicates().shape[0]
    )
    all_customer_cutoffs = int(
        retention[["customer_id", "scoring_date"]].drop_duplicates().shape[0]
    )
    extrapolated = support_addendum.loc[
        support_addendum["prediction_generated"]
        & support_addendum["extrapolating_prediction_rows"].fillna(0).gt(0)
    ]
    support_lines = []
    for row in support_addendum.itertuples(index=False):
        evaluation = "yes" if row.outcome_evaluation_supported else "no"
        estimation_support = (
            f"{row.global_maximum_estimation_followup_days:.3g} days"
            if pd.notna(row.global_maximum_estimation_followup_days)
            else "none (no prior training cohort)"
        )
        if row.prediction_generated:
            extrapolation = (
                f"{int(row.extrapolating_prediction_rows):,}/{int(row.prediction_rows):,} "
                f"({row.extrapolating_prediction_percentage:.1%})"
            )
        else:
            extrapolation = "not applicable (no prediction)"
        support_lines.append(
            f"- **{row.scoring_date} · {row.target}:** outcome support {evaluation}; "
            f"maximum estimation follow-up {estimation_support}; "
            f"extrapolating rows {extrapolation}."
        )
    report = f"""# Phase 3 validation addendum

This addendum audits the persisted Phase 3 baseline; it does not refit hazards, change predictions, or alter reported performance.

## Outcome support, estimation support, and extrapolation

Outcome/evaluation support means the common dataset endpoint is at least the requested horizon after scoring. Estimation support is the longest exposure actually available to estimate a segment hazard at prediction time. A prediction extrapolates when its horizon exceeds the maximum observed training exposure for that prediction's segment. Segment-specific minimum/maximum support and row-level extrapolation counts are preserved in `phase3_support_addendum.csv`.

{chr(10).join(support_lines)}

Predicted combinations with extrapolation: **{len(extrapolated)}**. This is not outcome-label leakage; it is parametric extrapolation of the segment constant-hazard assumption and must be interpreted separately from evaluation support.

## Zero-event hazard cells and unit survival

There are **{zero_cell_count:,} of {total_cell_count:,} segment-cutoff hazard cells** with zero observed events. A zero-event cell would generate a zero hazard and therefore unit survival. **{unit_row_count:,} of {total_prediction_rows:,} supported retention prediction rows ({unit_row_count / total_prediction_rows:.2%})** receive unit survival from such cells. On a unique customer-cutoff basis this is **{unit_customer_cutoffs:,} of {all_customer_cutoffs:,} ({unit_customer_cutoffs / all_customer_cutoffs:.2%})**. No smoothing constant was introduced after seeing these results.

## Inference and metric interpretation

Customer-clustered confidence intervals are explicitly deferred to Phase 6. Resampling must occur at `CustomerID` level, keeping all landmarks for a sampled customer together; landmark-row resampling would understate dependence.

Brier scores at 90, 180, and 365 days must **not** be compared directly. Event prevalence changes with horizon, and the evaluated cutoff/customer populations differ because later cutoffs lack long-horizon follow-up. Each score is a within-horizon benchmark only.

## Why retention is optimistic while CLV is conservative

The baseline overpredicts retention, but value depends on more than retention probabilities. Trailing-six-month revenue can understate future revenue for growing or seasonal customers, and dividing by six assigns implicit pre-acquisition zeros to newer customers. The primary realized-revenue target also includes post-inactivity reactivation revenue, whereas the single-event survival factor treats the first inactivity event as terminal. These mechanisms can make CLV conservative even when retention is optimistic; the signs are not contradictory.

## Registered Phase 7 sensitivity

The primary business CLV target remains all realized 12-month net revenue. A Phase 7 sensitivity is now pre-registered using spell-consistent revenue only through the first inactivity event, with unchanged predictions and no new model. It will quantify MAE, WAPE, bias, segment/cohort effects, and the revenue removed by excluding post-event reactivation. Full rules are in `phase7_sensitivity_registry.md`.

## Finding

No implementation error was exposed, so the Phase 3 baseline was not rebuilt. The addendum identifies where valid back-tests still rely on constant-hazard extrapolation and quantifies the unsmoothed zero-event behavior for later comparison.
"""
    (OUTPUT_DIR / "phase3_validation_addendum.md").write_text(report, encoding="utf-8")
    summary = {
        "baseline_rebuilt": False,
        "implementation_error_found": False,
        "hazard_cells": total_cell_count,
        "zero_event_hazard_cells": zero_cell_count,
        "supported_retention_prediction_rows": total_prediction_rows,
        "unit_survival_prediction_rows": unit_row_count,
        "unit_survival_prediction_percentage": unit_row_count / total_prediction_rows,
        "unique_customer_cutoffs": all_customer_cutoffs,
        "unit_survival_unique_customer_cutoffs": unit_customer_cutoffs,
        "unit_survival_unique_customer_cutoff_percentage": unit_customer_cutoffs
        / all_customer_cutoffs,
        "predicted_combinations_with_any_extrapolation": int(len(extrapolated)),
        "customer_clustered_confidence_intervals_deferred_to_phase": 6,
        "phase7_spell_consistent_revenue_sensitivity_registered": True,
    }
    (OUTPUT_DIR / "phase3_validation_addendum.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    connection = duckdb.connect(str(DATABASE))
    try:
        inputs = _read_inputs(connection)
        cells = calculate_segment_estimation_support(
            inputs["labels"], inputs["hazards"], inputs["thresholds"]
        )
        support_addendum = build_support_addendum(
            inputs["support"], inputs["retention"], inputs["clv"], cells
        )
        cells.to_csv(OUTPUT_DIR / "phase3_zero_event_hazard_audit.csv", index=False)
        support_addendum.to_csv(OUTPUT_DIR / "phase3_support_addendum.csv", index=False)
        write_phase7_registry()
        summary = write_addendum(support_addendum, cells, inputs["retention"])
        print(json.dumps({"status": "passed", **summary}, indent=2))
    finally:
        connection.close()


if __name__ == "__main__":
    main()
