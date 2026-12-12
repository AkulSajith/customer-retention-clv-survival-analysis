"""Phase 2: inactivity-threshold evidence, landmark labels, and reactivation audit."""

from __future__ import annotations

import bisect
import json
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "work" / "online_retail.duckdb"
OUTPUT_DIR = ROOT / "outputs"

THRESHOLDS = (60, 90, 120)
PRIMARY_THRESHOLD = 90
SCORING_DATES = tuple(
    pd.Timestamp(value)
    for value in (
        "2010-03-31",
        "2010-06-30",
        "2010-09-30",
        "2010-12-31",
        "2011-03-31",
        "2011-05-31",
        "2011-06-30",
    )
)


def load_purchase_occasions(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    events = connection.execute(
        """
        SELECT DISTINCT customer_id, invoice_date
        FROM clean_transactions
        WHERE is_valid_purchase
        ORDER BY customer_id, invoice_date
        """
    ).fetchdf()
    if events.empty:
        raise AssertionError("No valid purchase occasions found")
    events["customer_id"] = events["customer_id"].astype("string")
    events["invoice_date"] = pd.to_datetime(events["invoice_date"])
    return events, pd.Timestamp(events["invoice_date"].max())


def calculate_gap_statistics(events: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    ordered = events.sort_values(["customer_id", "invoice_date"]).copy()
    ordered["gap_days"] = (
        ordered.groupby("customer_id", sort=False)["invoice_date"].diff().dt.total_seconds()
        / 86_400.0
    )
    gaps = ordered.loc[ordered["gap_days"].notna(), ["customer_id", "invoice_date", "gap_days"]]
    if (gaps["gap_days"] <= 0).any():
        raise AssertionError("Inter-purchase gaps must be strictly positive after occasion deduplication")
    quantiles = gaps["gap_days"].quantile([0.50, 0.75, 0.90, 0.95, 0.99])
    stats: dict[str, Any] = {
        "purchase_occasions": int(len(events)),
        "customers_with_purchase": int(events["customer_id"].nunique()),
        "observed_interpurchase_gaps": int(len(gaps)),
        "minimum_gap_days": float(gaps["gap_days"].min()),
        "maximum_gap_days": float(gaps["gap_days"].max()),
    }
    for q, value in quantiles.items():
        stats[f"percentile_{int(q * 100)}_days"] = float(value)
    for threshold in THRESHOLDS:
        stats[f"share_gaps_exceeding_{threshold}_days"] = float(
            (gaps["gap_days"] > threshold).mean()
        )
    return gaps, stats


def plot_gap_distribution(gaps: pd.DataFrame, path: Path) -> None:
    values = gaps["gap_days"].to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(values[values <= 240], bins=np.arange(0, 245, 5), color="#3977a8", alpha=0.85)
    axes[0].set_title("Observed inter-purchase gaps (0–240 days)")
    axes[0].set_xlabel("Gap in days")
    axes[0].set_ylabel("Observed gaps")
    for threshold, color in zip(THRESHOLDS, ("#d98c10", "#c33d3d", "#6c4aa1")):
        axes[0].axvline(threshold, color=color, linestyle="--", linewidth=1.5, label=f"{threshold} days")
    axes[0].legend(frameon=False)
    sorted_values = np.sort(values)
    axes[1].plot(sorted_values, np.arange(1, len(sorted_values) + 1) / len(sorted_values), color="#275d38", linewidth=1.8)
    axes[1].set_xscale("log")
    axes[1].set_title("Empirical cumulative distribution (log x-axis)")
    axes[1].set_xlabel("Gap in days (log scale)")
    axes[1].set_ylabel("Cumulative share")
    axes[1].grid(alpha=0.2)
    for threshold, color in zip(THRESHOLDS, ("#d98c10", "#c33d3d", "#6c4aa1")):
        axes[1].axvline(threshold, color=color, linestyle="--", linewidth=1.2)
    fig.suptitle("Online Retail II purchase cadence", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def purchase_seasonality(events: pd.DataFrame) -> pd.DataFrame:
    result = (
        events.assign(month_number=events["invoice_date"].dt.month)
        .groupby("month_number", as_index=False)
        .agg(purchase_occasions=("invoice_date", "size"))
    )
    result["share_of_purchase_occasions"] = result["purchase_occasions"] / result["purchase_occasions"].sum()
    result["month_name"] = pd.to_datetime(result["month_number"], format="%m").dt.month_name()
    return result[["month_number", "month_name", "purchase_occasions", "share_of_purchase_occasions"]]


def _event_arrays(events: pd.DataFrame) -> dict[str, list[pd.Timestamp]]:
    return {
        str(customer): [pd.Timestamp(value) for value in group["invoice_date"].tolist()]
        for customer, group in events.groupby("customer_id", sort=False)
    }


def label_landmarks(
    events: pd.DataFrame,
    dataset_end: pd.Timestamp,
    scoring_dates: tuple[pd.Timestamp, ...] = SCORING_DATES,
    thresholds: tuple[int, ...] = THRESHOLDS,
) -> pd.DataFrame:
    histories = _event_arrays(events)
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        inactivity = pd.Timedelta(days=threshold)
        for scoring_date in scoring_dates:
            cutoff_boundary = scoring_date.normalize() + pd.Timedelta(days=1)
            if cutoff_boundary >= dataset_end:
                raise AssertionError(f"Scoring date {scoring_date.date()} has no positive follow-up")
            available_followup_days = (dataset_end - cutoff_boundary).total_seconds() / 86_400.0
            for customer_id, times in histories.items():
                prior_index = bisect.bisect_left(times, cutoff_boundary) - 1
                if prior_index < 0:
                    continue
                last_purchase = times[prior_index]
                inactivity_days_at_cutoff = (cutoff_boundary - last_purchase).total_seconds() / 86_400.0
                if last_purchase + inactivity <= cutoff_boundary:
                    continue
                spell_index = prior_index
                while True:
                    candidate_event_time = times[spell_index] + inactivity
                    next_purchase = times[spell_index + 1] if spell_index + 1 < len(times) else None
                    if next_purchase is not None and next_purchase < candidate_event_time:
                        spell_index += 1
                        continue
                    if candidate_event_time <= dataset_end:
                        event_observed = True
                        endpoint = candidate_event_time
                        reactivated = next_purchase is not None and next_purchase >= candidate_event_time
                        reactivation_time = next_purchase if reactivated else pd.NaT
                    else:
                        event_observed = False
                        endpoint = dataset_end
                        reactivated = False
                        reactivation_time = pd.NaT
                    break
                rows.append(
                    {
                        "customer_id": customer_id,
                        "scoring_date": scoring_date.normalize(),
                        "scoring_boundary": cutoff_boundary,
                        "threshold_days": threshold,
                        "last_purchase_at_cutoff": last_purchase,
                        "inactivity_days_at_cutoff": inactivity_days_at_cutoff,
                        "duration_days": (endpoint - cutoff_boundary).total_seconds() / 86_400.0,
                        "event_observed": event_observed,
                        "censored": not event_observed,
                        "event_time": candidate_event_time if event_observed else pd.NaT,
                        "censor_time": dataset_end if not event_observed else pd.NaT,
                        "reactivated_after_event": reactivated,
                        "reactivation_time": reactivation_time,
                        "available_followup_days": available_followup_days,
                    }
                )
    labels = pd.DataFrame(rows)
    if labels.empty:
        raise AssertionError("No eligible landmark observations were produced")
    return labels.sort_values(["threshold_days", "scoring_date", "customer_id"]).reset_index(drop=True)


def freeze_features(connection: duckdb.DuckDBPyConnection, labels: pd.DataFrame) -> pd.DataFrame:
    dates = ", ".join(f"DATE '{value.date().isoformat()}'" for value in SCORING_DATES)
    panel = connection.execute(
        f"SELECT * FROM customer_month_panel WHERE month_end IN ({dates})"
    ).fetchdf()
    panel["customer_id"] = panel["customer_id"].astype("string")
    panel["scoring_date"] = pd.to_datetime(panel.pop("month_end"))
    frozen = labels.merge(panel, on=["customer_id", "scoring_date"], how="left", validate="many_to_one")
    missing_features = int(frozen["first_purchase_cohort"].isna().sum())
    if missing_features:
        raise AssertionError(f"{missing_features} eligible landmark rows lack frozen Phase 1 features")
    return frozen


def kaplan_meier_median(durations: pd.Series, events: pd.Series) -> float | None:
    frame = pd.DataFrame({"duration": durations.astype(float), "event": events.astype(bool)})
    at_risk = len(frame)
    survival = 1.0
    for time, group in frame.groupby("duration", sort=True):
        deaths = int(group["event"].sum())
        if deaths:
            survival *= 1.0 - deaths / at_risk
            if survival <= 0.5:
                return float(time)
        at_risk -= len(group)
    return None


def summarize_labels(labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff_rows: list[dict[str, Any]] = []
    for (threshold, scoring_date), group in labels.groupby(["threshold_days", "scoring_date"], sort=True):
        events = group.loc[group["event_observed"]]
        cutoff_rows.append(
            {
                "threshold_days": int(threshold),
                "scoring_date": pd.Timestamp(scoring_date).date().isoformat(),
                "eligible_landmarks": int(len(group)),
                "observed_events": int(group["event_observed"].sum()),
                "event_rate": float(group["event_observed"].mean()),
                "censoring_rate": float(group["censored"].mean()),
                "reactivated_customers": int(events["reactivated_after_event"].sum()),
                "reactivation_rate_among_events": float(events["reactivated_after_event"].mean()) if len(events) else None,
                "km_median_time_to_event_days": kaplan_meier_median(group["duration_days"], group["event_observed"]),
                "potential_followup_days": float(group["available_followup_days"].iloc[0]),
            }
        )
    threshold_rows: list[dict[str, Any]] = []
    for threshold, group in labels.groupby("threshold_days", sort=True):
        event_rows = group.loc[group["event_observed"]]
        event_customers = set(event_rows["customer_id"])
        reactivated_customers = set(event_rows.loc[event_rows["reactivated_after_event"], "customer_id"])
        threshold_rows.append(
            {
                "threshold_days": int(threshold),
                "eligible_landmarks": int(len(group)),
                "eligible_customers_unique": int(group["customer_id"].nunique()),
                "observed_events": int(group["event_observed"].sum()),
                "event_rate": float(group["event_observed"].mean()),
                "censoring_rate": float(group["censored"].mean()),
                "reactivated_landmarks": int(event_rows["reactivated_after_event"].sum()),
                "reactivation_rate_among_event_landmarks": float(event_rows["reactivated_after_event"].mean()),
                "event_customers_unique": len(event_customers),
                "reactivated_customers_unique": len(reactivated_customers),
                "unique_customer_reactivation_rate": len(reactivated_customers) / len(event_customers) if event_customers else None,
                "km_median_time_to_event_days": kaplan_meier_median(group["duration_days"], group["event_observed"]),
            }
        )
    return pd.DataFrame(cutoff_rows), pd.DataFrame(threshold_rows)


def assert_phase2_invariants(
    labels: pd.DataFrame, events: pd.DataFrame, dataset_end: pd.Timestamp
) -> dict[str, Any]:
    failures = {
        "negative_duration_rows": int((labels["duration_days"] < 0).sum()),
        "censor_before_scoring_rows": int((labels["censored"] & (pd.to_datetime(labels["censor_time"]) < pd.to_datetime(labels["scoring_boundary"]))).sum()),
        "event_not_after_scoring_rows": int((labels["event_observed"] & (pd.to_datetime(labels["event_time"]) <= pd.to_datetime(labels["scoring_boundary"]))).sum()),
        "event_after_dataset_end_rows": int((labels["event_observed"] & (pd.to_datetime(labels["event_time"]) > dataset_end)).sum()),
        "ineligible_rows_in_labels": int((labels["inactivity_days_at_cutoff"] >= labels["threshold_days"]).sum()),
        "reactivation_without_event_rows": int((labels["reactivated_after_event"] & ~labels["event_observed"]).sum()),
        "reactivation_before_event_rows": int((labels["reactivated_after_event"] & (pd.to_datetime(labels["reactivation_time"]) < pd.to_datetime(labels["event_time"]))).sum()),
    }
    histories = _event_arrays(events)
    eligibility_mismatches = 0
    for (threshold, scoring_date), group in labels.groupby(["threshold_days", "scoring_date"]):
        boundary = pd.Timestamp(scoring_date).normalize() + pd.Timedelta(days=1)
        expected: set[str] = set()
        for customer_id, times in histories.items():
            truncated = [value for value in times if value < boundary]
            if truncated and truncated[-1] + pd.Timedelta(days=int(threshold)) > boundary:
                expected.add(customer_id)
        eligibility_mismatches += len(expected.symmetric_difference(set(group["customer_id"].astype(str))))
    failures["eligibility_set_mismatches_after_future_truncation"] = eligibility_mismatches
    if any(failures.values()):
        raise AssertionError(f"Phase 2 invariant failures: {failures}")
    return {**failures, "passed": True}


def _write_outputs(
    connection: duckdb.DuckDBPyConnection,
    gaps: pd.DataFrame,
    gap_stats: dict[str, Any],
    seasonality: pd.DataFrame,
    labels_with_features: pd.DataFrame,
    cutoff_summary: pd.DataFrame,
    threshold_summary: pd.DataFrame,
    validation: dict[str, Any],
    dataset_end: pd.Timestamp,
) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    plot_gap_distribution(gaps, OUTPUT_DIR / "interpurchase_gap_distribution.png")
    pd.DataFrame([{"metric": key, "value": value} for key, value in gap_stats.items()]).to_csv(
        OUTPUT_DIR / "interpurchase_gap_statistics.csv", index=False
    )
    seasonality.to_csv(OUTPUT_DIR / "purchase_seasonality_by_month.csv", index=False)
    cutoff_summary.to_csv(OUTPUT_DIR / "churn_threshold_by_cutoff.csv", index=False)
    threshold_summary.to_csv(OUTPUT_DIR / "churn_threshold_summary.csv", index=False)
    connection.register("phase2_labels_frame", labels_with_features)
    connection.execute(
        f"COPY phase2_labels_frame TO '{(OUTPUT_DIR / 'landmark_labels_60_90_120.parquet').as_posix()}' (FORMAT PARQUET)"
    )
    connection.unregister("phase2_labels_frame")
    (OUTPUT_DIR / "phase2_validation.json").write_text(
        json.dumps(
            {
                "dataset_end_timestamp": dataset_end.isoformat(),
                "scoring_dates": [value.date().isoformat() for value in SCORING_DATES],
                "primary_threshold_days": PRIMARY_THRESHOLD,
                "invariants": validation,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    primary = threshold_summary.loc[threshold_summary["threshold_days"] == PRIMARY_THRESHOLD].iloc[0]
    peak = seasonality.sort_values("purchase_occasions", ascending=False).iloc[0]
    low = seasonality.sort_values("purchase_occasions", ascending=True).iloc[0]
    sensitivity_lines = []
    for row in threshold_summary.itertuples(index=False):
        median_text = f"{row.km_median_time_to_event_days:,.1f}" if pd.notna(row.km_median_time_to_event_days) else "not estimable"
        sensitivity_lines.append(
            f"- **{row.threshold_days} days:** {row.eligible_landmarks:,} eligible landmark rows; "
            f"event rate {row.event_rate:.1%}; censoring {row.censoring_rate:.1%}; "
            f"{row.reactivated_customers_unique:,} unique customers later reactivated "
            f"({row.unique_customer_reactivation_rate:.1%} of unique event customers); "
            f"KM median time from scoring to event: {median_text} days."
        )
    report = f"""# Phase 2 execution summary

## What was built

Valid purchase lines were collapsed to **{gap_stats['purchase_occasions']:,} distinct customer purchase occasions** so multiple invoice lines at the same timestamp do not create artificial zero-day gaps. The analysis contains **{gap_stats['observed_interpurchase_gaps']:,} complete observed inter-purchase gaps**. Landmark labels were generated at seven predeclared month-end scoring dates for 60-, 90-, and 120-day inactivity definitions, with Phase 1 features frozen at each scoring date.

## Purchase-cadence evidence and the primary threshold

Gap percentiles are: 50th **{gap_stats['percentile_50_days']:,.1f}**, 75th **{gap_stats['percentile_75_days']:,.1f}**, 90th **{gap_stats['percentile_90_days']:,.1f}**, 95th **{gap_stats['percentile_95_days']:,.1f}**, and 99th **{gap_stats['percentile_99_days']:,.1f}** days. Shares exceeding 60/90/120 days are **{gap_stats['share_gaps_exceeding_60_days']:.1%} / {gap_stats['share_gaps_exceeding_90_days']:.1%} / {gap_stats['share_gaps_exceeding_120_days']:.1%}**.

Ninety days is retained as the primary business default because it lies well beyond the 75th percentile but below the 90th percentile: it identifies unusually long inactivity without treating every moderately long gap as terminal. The data does **not** prove that 90 days is true churn—**{gap_stats['share_gaps_exceeding_90_days']:.1%}** of completed gaps exceed it and are followed by another purchase.

## Labeling, censoring, and reactivation

At a cutoff, a customer is eligible only when their most recent purchase plus N days falls strictly after the scoring boundary. Features and eligibility use only pre-cutoff data. Future purchases are followed until the first uninterrupted N-day inactivity point. If it is not observable by **{dataset_end.isoformat()}**, the row is right-censored at that timestamp. A later purchase is recorded as reactivation, but the first inactivity event remains terminal for the primary single-event spell.

{chr(10).join(sensitivity_lines)}

For the 90-day primary definition, there are **{int(primary.eligible_landmarks):,}** eligible landmark rows and **{int(primary.eligible_customers_unique):,}** unique eligible customers; the event rate is **{primary.event_rate:.1%}** and censoring is **{primary.censoring_rate:.1%}**. Repeated customers across scoring dates represent repeated operational scoring and must later be handled with customer-level uncertainty/resampling.

## Seasonality and finite-window limitations

Purchase occasions peak in **{peak.month_name} ({int(peak.purchase_occasions):,})** and are lowest in **{low.month_name} ({int(low.purchase_occasions):,})**, so holiday purchasing and post-holiday pauses can mimic churn. The observed gap distribution includes only gaps closed by another purchase before the dataset ends; long open gaps near the end are absent, biasing the empirical distribution toward shorter durations. The final observation timestamp is the last valid recorded purchase, a conservative censoring boundary rather than proof that data collection continued through the full day.

## Tests and remaining limitations

All Phase 2 gates passed: no negative durations, no censoring before scoring, no events at/before scoring or after the dataset end, no ineligible labeled rows, and no eligibility changes when future purchases were physically discarded. The labels do not distinguish permanent loss, temporary dormancy, seasonality, or a naturally long buying cycle. Direction and stability of model coefficients cannot be assessed until models exist; the three threshold label sets are preserved so that required comparison can be performed in the later validation phase without redefining outcomes.
"""
    (OUTPUT_DIR / "phase2_summary.md").write_text(report, encoding="utf-8")


def main() -> None:
    if not DATABASE.exists():
        raise FileNotFoundError("Run Phase 1 first; work/online_retail.duckdb is missing")
    connection = duckdb.connect(str(DATABASE))
    try:
        events, dataset_end = load_purchase_occasions(connection)
        gaps, gap_stats = calculate_gap_statistics(events)
        seasonality = purchase_seasonality(events)
        labels = label_landmarks(events, dataset_end)
        validation = assert_phase2_invariants(labels, events, dataset_end)
        labels_with_features = freeze_features(connection, labels)
        cutoff_summary, threshold_summary = summarize_labels(labels)
        _write_outputs(
            connection,
            gaps,
            gap_stats,
            seasonality,
            labels_with_features,
            cutoff_summary,
            threshold_summary,
            validation,
            dataset_end,
        )
        print(json.dumps({"status": "passed", "dataset_end": dataset_end.isoformat(), "label_rows": len(labels), "primary_threshold_days": PRIMARY_THRESHOLD}, indent=2))
    finally:
        connection.close()


if __name__ == "__main__":
    main()

