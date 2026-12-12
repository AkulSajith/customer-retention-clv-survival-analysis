"""Phase 4 Kaplan–Meier analysis and chronological clustered Cox modeling."""

from __future__ import annotations

import contextlib
import io
import json
import pickle
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index

from src.phase3 import assign_segments


ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "work" / "online_retail.duckdb"
LABEL_PATH = ROOT / "outputs" / "landmark_labels_60_90_120.parquet"
OUTPUT_DIR = ROOT / "outputs"
THRESHOLD_PATH = OUTPUT_DIR / "baseline_frozen_segment_thresholds.csv"

TRAIN_DATES = tuple(pd.Timestamp(value) for value in ("2010-03-31", "2010-06-30", "2010-09-30"))
VALIDATION_DATES = tuple(pd.Timestamp(value) for value in ("2010-12-31", "2011-03-31"))
TEST_DATES = tuple(pd.Timestamp(value) for value in ("2011-05-31", "2011-06-30"))
DEVELOPMENT_OUTCOME_CUTOFF = pd.Timestamp("2011-01-01")
FINAL_OUTCOME_CUTOFF = pd.Timestamp("2011-06-01")
COX_PENALIZER = 0.01

RAW_FEATURES = (
    "recency_months",
    "log_cumulative_frequency",
    "signed_log_cumulative_net_value",
    "log_average_order_value",
    "log_product_diversity",
    "return_or_cancellation_rate",
    "signed_log_purchase_frequency_trend",
)
MODEL_FEATURES = tuple(f"{name}_z" for name in RAW_FEATURES)

FEATURE_LABELS = {
    "recency_months_z": "Months since most recent purchase",
    "log_cumulative_frequency_z": "Log cumulative order frequency",
    "signed_log_cumulative_net_value_z": "Signed-log cumulative net value",
    "log_average_order_value_z": "Log average order value",
    "log_product_diversity_z": "Log cumulative product diversity",
    "return_or_cancellation_rate_z": "Cumulative return/cancellation rate",
    "signed_log_purchase_frequency_trend_z": "Signed-log recent frequency trend",
}


def load_labels(connection: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, dict[str, float]]:
    if not LABEL_PATH.exists() or not THRESHOLD_PATH.exists():
        raise FileNotFoundError("Run Phases 1–3 first; Phase 4 inputs are missing")
    labels = connection.execute(
        f"SELECT * FROM read_parquet('{LABEL_PATH.as_posix()}') WHERE threshold_days = 90"
    ).fetchdf()
    for column in (
        "scoring_date",
        "scoring_boundary",
        "event_time",
        "censor_time",
        "first_purchase_cohort",
    ):
        labels[column] = pd.to_datetime(labels[column])
    labels["customer_id"] = labels["customer_id"].astype("string")
    numeric = (
        "months_since_most_recent_valid_purchase",
        "cumulative_valid_order_frequency",
        "cumulative_net_monetary_value",
        "average_order_value",
        "cumulative_product_diversity",
        "cumulative_return_or_cancellation_rate",
        "rolling_purchase_frequency_trend",
    )
    for column in numeric:
        labels[column] = pd.to_numeric(labels[column], errors="raise")
    thresholds = pd.read_csv(THRESHOLD_PATH).iloc[0].to_dict()
    return labels, thresholds


def engineer_raw_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["recency_months"] = result["months_since_most_recent_valid_purchase"].astype(float)
    result["log_cumulative_frequency"] = np.log1p(result["cumulative_valid_order_frequency"].clip(lower=0))
    net = result["cumulative_net_monetary_value"].astype(float)
    result["signed_log_cumulative_net_value"] = np.sign(net) * np.log1p(np.abs(net))
    result["log_average_order_value"] = np.log1p(result["average_order_value"].clip(lower=0))
    result["log_product_diversity"] = np.log1p(result["cumulative_product_diversity"].clip(lower=0))
    result["return_or_cancellation_rate"] = result["cumulative_return_or_cancellation_rate"].fillna(0).astype(float)
    trend = result["rolling_purchase_frequency_trend"].astype(float)
    result["signed_log_purchase_frequency_trend"] = np.sign(trend) * np.log1p(np.abs(trend))
    if result[list(RAW_FEATURES)].isna().any().any():
        raise AssertionError("Cox raw features contain missing values")
    return result


def fit_standardizer(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for feature in RAW_FEATURES:
        mean = float(frame[feature].mean())
        std = float(frame[feature].std(ddof=0))
        if not np.isfinite(std) or std <= 0:
            raise AssertionError(f"Feature {feature} has invalid training standard deviation")
        stats[feature] = {"mean": mean, "std": std}
    return stats


def apply_standardizer(
    frame: pd.DataFrame, stats: dict[str, dict[str, float]]
) -> pd.DataFrame:
    result = frame.copy()
    for feature in RAW_FEATURES:
        result[f"{feature}_z"] = (result[feature] - stats[feature]["mean"]) / stats[feature]["std"]
    return result


def truncate_training_outcomes(
    labels: pd.DataFrame,
    scoring_dates: tuple[pd.Timestamp, ...],
    outcome_cutoff: pd.Timestamp,
) -> pd.DataFrame:
    frame = labels.loc[labels["scoring_date"].isin(scoring_dates)].copy()
    event_known = (
        frame["event_observed"]
        & frame["event_time"].notna()
        & (frame["event_time"] < outcome_cutoff)
    )
    frame["model_endpoint"] = outcome_cutoff
    frame.loc[event_known, "model_endpoint"] = frame.loc[event_known, "event_time"]
    frame["model_duration_days"] = (
        frame["model_endpoint"] - frame["scoring_boundary"]
    ).dt.total_seconds() / 86_400.0
    frame["model_event_observed"] = event_known.astype(int)
    if (frame["model_duration_days"] <= 0).any():
        raise AssertionError("Chronological training contains non-positive duration")
    if (frame["model_endpoint"] > outcome_cutoff).any():
        raise AssertionError("Training outcome extends beyond its chronological cutoff")
    return engineer_raw_features(frame)


def evaluation_frame(labels: pd.DataFrame, scoring_dates: tuple[pd.Timestamp, ...]) -> pd.DataFrame:
    frame = labels.loc[labels["scoring_date"].isin(scoring_dates)].copy()
    frame["model_duration_days"] = frame["duration_days"].astype(float)
    frame["model_event_observed"] = frame["event_observed"].astype(int)
    return engineer_raw_features(frame)


def fit_clustered_cox(
    training: pd.DataFrame,
    standardizer: dict[str, dict[str, float]],
) -> tuple[CoxPHFitter, pd.DataFrame]:
    transformed = apply_standardizer(training, standardizer)
    fit_frame = transformed[
        ["model_duration_days", "model_event_observed", "customer_id", *MODEL_FEATURES]
    ].copy()
    cph = CoxPHFitter(penalizer=COX_PENALIZER)
    cph.fit(
        fit_frame,
        duration_col="model_duration_days",
        event_col="model_event_observed",
        cluster_col="customer_id",
        robust=True,
        show_progress=False,
    )
    return cph, fit_frame


def c_index_for(cph: CoxPHFitter, frame: pd.DataFrame, stats: dict[str, dict[str, float]]) -> float:
    transformed = apply_standardizer(frame, stats)
    risk = cph.predict_partial_hazard(transformed[list(MODEL_FEATURES)]).to_numpy().ravel()
    return float(
        concordance_index(
            transformed["model_duration_days"],
            -risk,
            transformed["model_event_observed"],
        )
    )


def performance_table(
    development_model: CoxPHFitter,
    development_stats: dict[str, dict[str, float]],
    development_train: pd.DataFrame,
    validation: pd.DataFrame,
    final_model: CoxPHFitter,
    final_stats: dict[str, dict[str, float]],
    final_train: pd.DataFrame,
    test: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        {
            "model_stage": "development",
            "evaluation_split": "train",
            "scoring_dates": ",".join(str(value.date()) for value in TRAIN_DATES),
            "rows": len(development_train),
            "events": int(development_train["model_event_observed"].sum()),
            "c_index": c_index_for(development_model, development_train, development_stats),
        },
        {
            "model_stage": "development",
            "evaluation_split": "validation",
            "scoring_dates": ",".join(str(value.date()) for value in VALIDATION_DATES),
            "rows": len(validation),
            "events": int(validation["model_event_observed"].sum()),
            "c_index": c_index_for(development_model, validation, development_stats),
        },
        {
            "model_stage": "final",
            "evaluation_split": "train_plus_validation",
            "scoring_dates": ",".join(str(value.date()) for value in (*TRAIN_DATES, *VALIDATION_DATES)),
            "rows": len(final_train),
            "events": int(final_train["model_event_observed"].sum()),
            "c_index": c_index_for(final_model, final_train, final_stats),
        },
        {
            "model_stage": "final",
            "evaluation_split": "test",
            "scoring_dates": ",".join(str(value.date()) for value in TEST_DATES),
            "rows": len(test),
            "events": int(test["model_event_observed"].sum()),
            "c_index": c_index_for(final_model, test, final_stats),
        },
    ]
    for cutoff, group in test.groupby("scoring_date"):
        rows.append(
            {
                "model_stage": "final",
                "evaluation_split": "test_cutoff",
                "scoring_dates": str(pd.Timestamp(cutoff).date()),
                "rows": len(group),
                "events": int(group["model_event_observed"].sum()),
                "c_index": c_index_for(final_model, group, final_stats),
            }
        )
    return pd.DataFrame(rows)


def _km_curve_rows(kmf: KaplanMeierFitter, dimension: str, level: str) -> pd.DataFrame:
    survival = kmf.survival_function_.reset_index()
    survival.columns = ["timeline_days", "survival_probability"]
    ci = kmf.confidence_interval_.reset_index(drop=True)
    ci.columns = ["ci_lower", "ci_upper"]
    result = pd.concat([survival, ci], axis=1)
    result["dimension"] = dimension
    result["level"] = level
    return result


def _risk_rows(frame: pd.DataFrame, dimension: str, level: str) -> list[dict[str, Any]]:
    rows = []
    for time in (0, 90, 180, 365, 540):
        rows.append(
            {
                "dimension": dimension,
                "level": level,
                "time_days": time,
                "number_at_risk": int((frame["duration_days"] >= time).sum()),
            }
        )
    return rows


def build_km_outputs(labels: pd.DataFrame, thresholds: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    earliest = (
        labels.sort_values(["customer_id", "scoring_date"])
        .drop_duplicates("customer_id", keep="first")
        .reset_index(drop=True)
    )
    earliest = assign_segments(earliest, thresholds)
    curve_frames: list[pd.DataFrame] = []
    risk_rows: list[dict[str, Any]] = []

    fig, ax = plt.subplots(figsize=(9, 6))
    overall = KaplanMeierFitter(label="All customers")
    overall.fit(earliest["duration_days"], event_observed=earliest["event_observed"])
    overall.plot_survival_function(ax=ax, ci_show=True, color="#24557a")
    add_at_risk_counts(overall, ax=ax, rows_to_show=["At risk"])
    ax.set(title="Overall survival: earliest eligible landmark per customer", xlabel="Days from scoring", ylabel="Probability not yet inactive for 90 days", xlim=(0, 620), ylim=(0, 1.02))
    ax.grid(alpha=0.2)
    fig.savefig(OUTPUT_DIR / "km_overall.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    curve_frames.append(_km_curve_rows(overall, "overall", "all_customers"))
    risk_rows.extend(_risk_rows(earliest, "overall", "all_customers"))

    for dimension, filename, title in (
        ("historical_spend_tier", "km_by_spend_tier.png", "Survival by frozen historical-spend tier"),
        ("purchase_frequency_tier", "km_by_frequency_tier.png", "Survival by frozen purchase-frequency tier"),
    ):
        fig, ax = plt.subplots(figsize=(10, 7))
        fitters = []
        for level in ("low", "mid", "high"):
            part = earliest.loc[earliest[dimension] == level]
            kmf = KaplanMeierFitter(label=level)
            kmf.fit(part["duration_days"], event_observed=part["event_observed"])
            kmf.plot_survival_function(ax=ax, ci_show=True)
            fitters.append(kmf)
            curve_frames.append(_km_curve_rows(kmf, dimension, level))
            risk_rows.extend(_risk_rows(part, dimension, level))
        add_at_risk_counts(*fitters, ax=ax, rows_to_show=["At risk"])
        ax.set(title=title, xlabel="Days from scoring", ylabel="Probability not yet inactive for 90 days", xlim=(0, 620), ylim=(0, 1.02))
        ax.grid(alpha=0.2)
        fig.savefig(OUTPUT_DIR / filename, dpi=160, bbox_inches="tight")
        plt.close(fig)

    km_summary = {
        "customers": int(len(earliest)),
        "events": int(earliest["event_observed"].sum()),
        "censored": int((~earliest["event_observed"]).sum()),
        "median_survival_days": float(overall.median_survival_time_),
        "maximum_followup_days": float(earliest["duration_days"].max()),
        "selection_rule": "earliest eligible landmark per CustomerID",
    }
    return pd.concat(curve_frames, ignore_index=True), pd.DataFrame(risk_rows), km_summary


def summarize_km_curves(curves: pd.DataFrame, risk: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (dimension, level), group in curves.groupby(["dimension", "level"], sort=False):
        group = group.sort_values("timeline_days")
        row: dict[str, Any] = {"dimension": dimension, "level": level}
        below_half = group.loc[group["survival_probability"] <= 0.5, "timeline_days"]
        row["median_survival_days"] = float(below_half.min()) if len(below_half) else np.nan
        for horizon in (90, 180, 365):
            estimate = group.loc[group["timeline_days"] <= horizon].iloc[-1]
            row[f"survival_{horizon}d"] = float(estimate["survival_probability"])
            row[f"ci_lower_{horizon}d"] = float(estimate["ci_lower"])
            row[f"ci_upper_{horizon}d"] = float(estimate["ci_upper"])
            at_risk = risk.loc[
                risk["dimension"].eq(dimension)
                & risk["level"].eq(level)
                & risk["time_days"].eq(horizon),
                "number_at_risk",
            ]
            row[f"at_risk_{horizon}d"] = int(at_risk.iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def coefficient_table(cph: CoxPHFitter, stats: dict[str, dict[str, float]]) -> pd.DataFrame:
    table = cph.summary.reset_index().rename(columns={"covariate": "feature"})
    keep = table[
        [
            "feature",
            "coef",
            "exp(coef)",
            "se(coef)",
            "coef lower 95%",
            "coef upper 95%",
            "exp(coef) lower 95%",
            "exp(coef) upper 95%",
            "p",
        ]
    ].copy()
    keep["feature_label"] = keep["feature"].map(FEATURE_LABELS)
    keep["interpretation_unit"] = "one final-training standard deviation"
    keep["raw_training_mean"] = keep["feature"].map(
        {f"{name}_z": stats[name]["mean"] for name in RAW_FEATURES}
    )
    keep["raw_training_std"] = keep["feature"].map(
        {f"{name}_z": stats[name]["std"] for name in RAW_FEATURES}
    )
    keep["direction"] = np.where(keep["exp(coef)"] > 1, "higher hazard", "lower hazard")
    return keep.sort_values("p").reset_index(drop=True)


def plot_hazard_ratios(coefficients: pd.DataFrame) -> None:
    ordered = coefficients.sort_values("exp(coef)")
    y = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    hr = ordered["exp(coef)"].to_numpy()
    lower = ordered["exp(coef) lower 95%"].to_numpy()
    upper = ordered["exp(coef) upper 95%"].to_numpy()
    ax.errorbar(hr, y, xerr=[hr - lower, upper - hr], fmt="o", color="#24557a", capsize=3)
    ax.axvline(1.0, color="#555555", linestyle="--")
    ax.set_yticks(y, ordered["feature_label"])
    ax.set_xscale("log")
    ax.set_xlabel("Hazard ratio per 1 training SD (log scale)")
    ax.set_title("Final clustered Cox model hazard ratios with 95% confidence intervals")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cox_hazard_ratios.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_ph_diagnostics(cph: CoxPHFitter, fit_frame: pd.DataFrame) -> tuple[pd.DataFrame, str, list[str]]:
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        cph.check_assumptions(fit_frame, p_value_threshold=0.05, show_plots=False)
    text = capture.getvalue()
    test = proportional_hazard_test(cph, fit_frame, time_transform="rank")
    table = test.summary.reset_index().rename(columns={"index": "feature", "p": "rank_test_p_value"})
    table["feature_label"] = table["feature"].map(FEATURE_LABELS)
    table["violates_at_0_05"] = table["rank_test_p_value"] < 0.05
    table["material_interpretation"] = np.where(
        table["violates_at_0_05"],
        "Evidence that this covariate's log-hazard effect changes with follow-up time.",
        "No Schoenfeld evidence of a time-varying effect at the 0.05 threshold.",
    )

    # Lifelines' optional check_assumptions plots repeatedly bootstrap LOWESS,
    # which is unnecessarily expensive for this landmark panel.  The formal
    # check above is unchanged; this compact diagnostic shows every scaled
    # Schoenfeld residual plus a deterministic quantile-bin mean trend.
    residuals = cph.compute_residuals(fit_frame, kind="scaled_schoenfeld")
    event_times = fit_frame.loc[residuals.index, "model_duration_days"].astype(float)
    rank_time = event_times.rank(method="average", pct=True)
    fig, axes = plt.subplots(2, 4, figsize=(15, 8), sharex=True)
    axes_flat = axes.ravel()
    for index, feature in enumerate(MODEL_FEATURES):
        ax = axes_flat[index]
        values = residuals[feature].astype(float)
        order = np.argsort(rank_time.to_numpy())
        if len(order) > 3_000:
            order = order[np.linspace(0, len(order) - 1, 3_000, dtype=int)]
        ax.scatter(rank_time.iloc[order], values.iloc[order], s=5, alpha=0.12, color="#24557a")
        bins = pd.qcut(rank_time, q=20, duplicates="drop")
        trend = pd.DataFrame({"rank_time": rank_time, "residual": values}).groupby(
            bins, observed=True
        ).mean()
        ax.plot(trend["rank_time"], trend["residual"], color="#a23b3b", linewidth=2)
        ax.axhline(0, color="#555555", linestyle="--", linewidth=1)
        p_value = float(table.loc[table["feature"].eq(feature), "rank_test_p_value"].iloc[0])
        ax.set_title(f"{FEATURE_LABELS[feature]}\nrank-test p={p_value:.3g}", fontsize=9)
        ax.grid(alpha=0.15)
    axes_flat[-1].axis("off")
    fig.supxlabel("Ranked event time (percentile)")
    fig.supylabel("Scaled Schoenfeld residual")
    fig.suptitle("Proportional-hazards diagnostics (points and 20-bin mean trend)")
    fig.tight_layout()
    plot_path = OUTPUT_DIR / "cox_schoenfeld_diagnostics.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return table.sort_values("rank_test_p_value"), text, [plot_path.name]


def baseline_and_representative_outputs(
    cph: CoxPHFitter,
    test: pd.DataFrame,
    stats: dict[str, dict[str, float]],
    final_training_max_followup: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    baseline = cph.baseline_survival_.reset_index()
    baseline.columns = ["timeline_days", "baseline_survival"]
    supported_baseline = baseline.loc[baseline["timeline_days"] <= final_training_max_followup].copy()
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.step(supported_baseline["timeline_days"], supported_baseline["baseline_survival"], where="post", color="#24557a")
    for horizon in (90, 180, 365):
        ax.axvline(horizon, linestyle="--", linewidth=1, alpha=0.6)
    ax.set(title="Final Cox baseline survival within estimation support", xlabel="Days from scoring", ylabel="Baseline survival", xlim=(0, final_training_max_followup), ylim=(0, 1.02))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cox_baseline_survival.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    transformed = apply_standardizer(test, stats)
    transformed["predicted_partial_hazard"] = cph.predict_partial_hazard(
        transformed[list(MODEL_FEATURES)]
    ).to_numpy().ravel()
    representative_pool = transformed.loc[transformed["scoring_date"] == TEST_DATES[0]].sort_values(
        "predicted_partial_hazard"
    )
    indices = [0, len(representative_pool) // 2, len(representative_pool) - 1]
    labels = ["low risk", "median risk", "high risk"]
    representatives = representative_pool.iloc[indices].copy()
    times = np.arange(0, 366, dtype=float)
    curves = cph.predict_survival_function(representatives[list(MODEL_FEATURES)], times=times)
    rows = []
    fig, ax = plt.subplots(figsize=(9, 5.8))
    test_observed_support = float(
        (pd.Timestamp("2011-12-09 12:50:00") - (TEST_DATES[0] + pd.Timedelta(days=1))).total_seconds()
        / 86_400.0
    )
    for column_index, label in enumerate(labels):
        customer = str(representatives.iloc[column_index]["customer_id"])
        values = curves.iloc[:, column_index].to_numpy()
        ax.plot(times, values, label=f"{label} (CustomerID {customer})")
        rows.extend(
            {
                "customer_id": customer,
                "risk_group": label,
                "predicted_partial_hazard": float(representatives.iloc[column_index]["predicted_partial_hazard"]),
                "timeline_days": float(time),
                "predicted_survival": float(value),
            }
            for time, value in zip(times, values)
        )
    ax.axvline(test_observed_support, color="#a23b3b", linestyle="--", label=f"May test follow-up limit ({test_observed_support:.1f}d)")
    ax.axvspan(test_observed_support, 365, color="#a23b3b", alpha=0.08, label="Not test-validated")
    ax.set(title="Representative final-model survival curves", xlabel="Days from scoring", ylabel="Predicted survival", xlim=(0, 365), ylim=(0, 1.02))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cox_representative_survival_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    metadata = {
        "final_training_maximum_followup_days": final_training_max_followup,
        "may_2011_test_observed_followup_days": test_observed_support,
        "curve_horizon_days": 365,
        "curve_within_final_training_estimation_support": 365 <= final_training_max_followup,
        "curve_beyond_test_evaluation_support_after_days": test_observed_support,
    }
    return supported_baseline, pd.DataFrame(rows), metadata


def observed_support_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, frame in frames.items():
        rows.append(
            {
                "population": name,
                "rows": len(frame),
                "events": int(frame["model_event_observed"].sum()),
                "censored": int((1 - frame["model_event_observed"]).sum()),
                "maximum_followup_days": float(frame["model_duration_days"].max()),
                "maximum_observed_event_time_days": float(
                    frame.loc[frame["model_event_observed"].eq(1), "model_duration_days"].max()
                ),
                "at_risk_90d": int((frame["model_duration_days"] >= 90).sum()),
                "at_risk_180d": int((frame["model_duration_days"] >= 180).sum()),
                "at_risk_365d": int((frame["model_duration_days"] >= 365).sum()),
            }
        )
    return pd.DataFrame(rows)


def assert_phase4_invariants(
    labels: pd.DataFrame,
    development_train: pd.DataFrame,
    validation: pd.DataFrame,
    final_train: pd.DataFrame,
    test: pd.DataFrame,
    performance: pd.DataFrame,
    coefficients: pd.DataFrame,
    representative: pd.DataFrame,
) -> dict[str, Any]:
    split_overlap = (
        set(TRAIN_DATES) & set(VALIDATION_DATES)
        | set(TRAIN_DATES) & set(TEST_DATES)
        | set(VALIDATION_DATES) & set(TEST_DATES)
    )
    failures = {
        "split_date_overlap_count": len(split_overlap),
        "development_outcome_after_cutoff_rows": int((development_train["model_endpoint"] > DEVELOPMENT_OUTCOME_CUTOFF).sum()),
        "final_outcome_after_cutoff_rows": int((final_train["model_endpoint"] > FINAL_OUTCOME_CUTOFF).sum()),
        "development_observed_event_at_or_after_exclusive_cutoff_rows": int(
            (
                development_train["model_event_observed"].eq(1)
                & development_train["event_time"].ge(DEVELOPMENT_OUTCOME_CUTOFF)
            ).sum()
        ),
        "final_observed_event_at_or_after_exclusive_cutoff_rows": int(
            (
                final_train["model_event_observed"].eq(1)
                & final_train["event_time"].ge(FINAL_OUTCOME_CUTOFF)
            ).sum()
        ),
        "nonpositive_training_duration_rows": int((final_train["model_duration_days"] <= 0).sum()),
        "customer_id_used_as_covariate": int("customer_id" in MODEL_FEATURES),
        "invalid_c_index_rows": int((~performance["c_index"].between(0, 1)).sum()),
        "invalid_hazard_ratio_rows": int((~np.isfinite(coefficients["exp(coef)"]) | (coefficients["exp(coef)"] <= 0)).sum()),
        "representative_survival_out_of_bounds_rows": int((~representative["predicted_survival"].between(0, 1)).sum()),
        "representative_survival_monotonicity_violations": int(
            representative.groupby("customer_id")["predicted_survival"]
            .apply(lambda series: (series.diff().dropna() > 1e-10).any())
            .sum()
        ),
    }
    if any(failures.values()):
        raise AssertionError(f"Phase 4 invariant failures: {failures}")
    return {**failures, "passed": True}


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    connection = duckdb.connect(str(DATABASE))
    try:
        labels, thresholds = load_labels(connection)
    finally:
        connection.close()

    km_curves, km_risk, km_summary = build_km_outputs(labels, thresholds)
    km_table = summarize_km_curves(km_curves, km_risk)
    km_curves.to_csv(OUTPUT_DIR / "km_survival_estimates.csv", index=False)
    km_risk.to_csv(OUTPUT_DIR / "km_numbers_at_risk.csv", index=False)
    km_table.to_csv(OUTPUT_DIR / "km_summary_by_segment.csv", index=False)

    development_train = truncate_training_outcomes(labels, TRAIN_DATES, DEVELOPMENT_OUTCOME_CUTOFF)
    validation = evaluation_frame(labels, VALIDATION_DATES)
    development_stats = fit_standardizer(development_train)
    development_model, _ = fit_clustered_cox(development_train, development_stats)

    final_dates = (*TRAIN_DATES, *VALIDATION_DATES)
    final_train = truncate_training_outcomes(labels, final_dates, FINAL_OUTCOME_CUTOFF)
    test = evaluation_frame(labels, TEST_DATES)
    final_stats = fit_standardizer(final_train)
    final_model, final_fit_frame = fit_clustered_cox(final_train, final_stats)

    performance = performance_table(
        development_model,
        development_stats,
        development_train,
        validation,
        final_model,
        final_stats,
        final_train,
        test,
    )
    coefficients = coefficient_table(final_model, final_stats)
    plot_hazard_ratios(coefficients)
    ph_table, ph_text, ph_plots = run_ph_diagnostics(final_model, final_fit_frame)
    (OUTPUT_DIR / "cox_check_assumptions.txt").write_text(ph_text, encoding="utf-8")
    ph_table.to_csv(OUTPUT_DIR / "cox_ph_assumption_test.csv", index=False)

    final_max_support = float(final_train["model_duration_days"].max())
    baseline, representative, curve_support = baseline_and_representative_outputs(
        final_model, test, final_stats, final_max_support
    )
    baseline.to_csv(OUTPUT_DIR / "cox_baseline_survival.csv", index=False)
    representative.to_csv(OUTPUT_DIR / "cox_representative_survival.csv", index=False)
    performance.to_csv(OUTPUT_DIR / "cox_performance.csv", index=False)
    coefficients.to_csv(OUTPUT_DIR / "cox_coefficients.csv", index=False)
    support = observed_support_table(
        {
            "development_train_truncated": development_train,
            "validation_evaluation": validation,
            "final_train_truncated": final_train,
            "test_evaluation": test,
        }
    )
    support.to_csv(OUTPUT_DIR / "phase4_observed_support.csv", index=False)

    validation_result = assert_phase4_invariants(
        labels,
        development_train,
        validation,
        final_train,
        test,
        performance,
        coefficients,
        representative,
    )
    model_payload = {
        "model": final_model,
        "standardizer": final_stats,
        "raw_features": RAW_FEATURES,
        "model_features": MODEL_FEATURES,
        "feature_labels": FEATURE_LABELS,
        "train_dates": [str(value.date()) for value in final_dates],
        "outcome_cutoff": str(FINAL_OUTCOME_CUTOFF.date()),
        "penalizer": COX_PENALIZER,
        "cluster_col": "customer_id",
        "model_version": "cox_landmark_90d_phase4_v1",
    }
    with (OUTPUT_DIR / "cox_model.pkl").open("wb") as handle:
        pickle.dump(model_payload, handle)

    material_violations = ph_table.loc[ph_table["violates_at_0_05"]]
    final_test = performance.loc[
        (performance["model_stage"] == "final")
        & (performance["evaluation_split"] == "test")
    ].iloc[0]
    validation_row = performance.loc[
        (performance["model_stage"] == "development")
        & (performance["evaluation_split"] == "validation")
    ].iloc[0]
    top_effects = coefficients.reindex(coefficients["coef"].abs().sort_values(ascending=False).index).head(4)
    overall_km = km_table.loc[km_table["dimension"].eq("overall")].iloc[0]
    spend_low = km_table.loc[km_table["dimension"].eq("historical_spend_tier") & km_table["level"].eq("low")].iloc[0]
    spend_high = km_table.loc[km_table["dimension"].eq("historical_spend_tier") & km_table["level"].eq("high")].iloc[0]
    frequency_low = km_table.loc[km_table["dimension"].eq("purchase_frequency_tier") & km_table["level"].eq("low")].iloc[0]
    frequency_high = km_table.loc[km_table["dimension"].eq("purchase_frequency_tier") & km_table["level"].eq("high")].iloc[0]
    effect_lines = [
        f"- **{row['feature_label']}:** HR {row['exp(coef)']:.3f} "
        f"(95% CI {row['exp(coef) lower 95%']:.3f}–{row['exp(coef) upper 95%']:.3f}) per one training SD; {row['direction']}."
        for _, row in top_effects.iterrows()
    ]
    if len(material_violations):
        violation_lines = [
            f"- **{row.feature_label}:** rank-based Schoenfeld p={row.rank_test_p_value:.4g}; the average HR is retained, but its effect is not constant over follow-up."
            for row in material_violations.itertuples(index=False)
        ]
        ph_conclusion = "The final model has material PH violations. No automatic time interaction or continuous-feature stratification was applied because either would change the estimand and require a time-varying or binning design; the limitation is retained for review rather than hidden."
    else:
        violation_lines = ["- No covariate crossed the pre-specified 0.05 Schoenfeld threshold."]
        ph_conclusion = "The diagnostics did not identify a material PH violation at the 0.05 threshold; this is absence of evidence, not proof of exact proportionality."

    report = f"""# Phase 4 execution summary

## Kaplan–Meier findings

The descriptive KM population uses one deterministic earliest eligible landmark per CustomerID, avoiding repeated-row independence in its confidence bands. It contains **{km_summary['customers']:,} customers**, **{km_summary['events']:,} events**, and **{km_summary['censored']:,} censored observations**; median survival to the 90-day inactivity event is **{km_summary['median_survival_days']:.1f} days**. Overall, frozen historical-spend-tier, and frozen purchase-frequency-tier curves include 95% confidence intervals and numbers at risk. Technically, each curve estimates the probability of not yet reaching 90 consecutive purchase-free days; operationally, a lower curve means the group becomes inactive sooner.

Overall survival is **{overall_km.survival_90d:.1%} at 90 days** and **{overall_km.survival_180d:.1%} at 180 days**. The separation is large and ordered: high-spend versus low-spend customers have 90-day survival of **{spend_high.survival_90d:.1%} versus {spend_low.survival_90d:.1%}** (median **{spend_high.median_survival_days:.1f} versus {spend_low.median_survival_days:.1f} days**), while high- versus low-frequency customers have 90-day survival of **{frequency_high.survival_90d:.1%} versus {frequency_low.survival_90d:.1%}** (median **{frequency_high.median_survival_days:.1f} versus {frequency_low.median_survival_days:.1f} days**). These are descriptive pre-cutoff segment associations, not causal effects.

## Chronological landmark Cox design

Development training uses scoring cutoffs **{', '.join(str(value.date()) for value in TRAIN_DATES)}**, with outcomes truncated at **{DEVELOPMENT_OUTCOME_CUTOFF.date()}**. Validation uses **{', '.join(str(value.date()) for value in VALIDATION_DATES)}**. The final model refits on those earlier landmarks with outcomes available by **{FINAL_OUTCOME_CUTOFF.date()}**, and **{', '.join(str(value.date()) for value in TEST_DATES)}** remains test-only. No random split was used.

Customers can appear at multiple landmarks because this mirrors repeated operational scoring. `CustomerID` is excluded from predictors and used as the Cox clustering key, producing customer-clustered robust standard errors and confidence intervals. The fixed L2 penalizer is **{COX_PENALIZER}** for numerical stability, not selected by a search.

Development validation C-index is **{validation_row.c_index:.3f}**. Final untouched-test C-index is **{final_test.c_index:.3f}** across **{int(final_test.rows):,} rows** and **{int(final_test.events):,} observed events**.

## Final feature effects

All hazard ratios are per one final-training standard deviation after documented log/signed-log transformations:

{chr(10).join(effect_lines)}

The full coefficient table includes every feature, clustered confidence interval, p-value, transformation scale, and direction.

## Proportional-hazards diagnostics

`lifelines.check_assumptions` was executed on the final chronologically truncated training data, with rank-based Schoenfeld tests persisted separately.

{chr(10).join(violation_lines)}

{ph_conclusion}

## Survival support and extrapolation

Final hazard estimation has observed follow-up through **{curve_support['final_training_maximum_followup_days']:.1f} days**. Baseline survival is exported only through that support. Representative test curves are shown through 365 days, which remains within final training estimation support, but the May-2011 test cohort has only **{curve_support['may_2011_test_observed_followup_days']:.1f} days** of evaluable follow-up. The plot shades later predictions as not test-validated. Test C-index uses each row's observed/censored follow-up and does not claim 365-day test validation.

## Assumptions and limitations

The 90-day inactivity proxy remains a business judgment, reactivation is not modeled, and repeated landmarks are dependent despite clustered inference. Cluster-robust intervals address within-customer score dependence but do not correct outcome-definition error, calendar drift, or a misspecified linear log-hazard. Cox coefficients describe relative hazard, not calibrated churn probabilities or CLV. Calibration, censoring-aware Brier scores, threshold sensitivity, and customer-level resampling belong to Phase 6 and were not performed here. The optional discrete-time model was not built.
"""
    (OUTPUT_DIR / "phase4_summary.md").write_text(report, encoding="utf-8")
    (OUTPUT_DIR / "phase4_validation.json").write_text(
        json.dumps(
            {
                "primary_threshold_days": 90,
                "split": {
                    "train": [str(value.date()) for value in TRAIN_DATES],
                    "validation": [str(value.date()) for value in VALIDATION_DATES],
                    "test": [str(value.date()) for value in TEST_DATES],
                    "development_outcome_cutoff": str(DEVELOPMENT_OUTCOME_CUTOFF.date()),
                    "final_outcome_cutoff": str(FINAL_OUTCOME_CUTOFF.date()),
                },
                "repeated_customer_handling": "CustomerID-clustered robust Cox inference; CustomerID excluded from predictors.",
                "km_repeated_customer_handling": "Earliest eligible landmark per CustomerID.",
                "material_ph_violations": material_violations[
                    ["feature", "feature_label", "rank_test_p_value"]
                ].to_dict(orient="records"),
                "schoenfeld_plot_files": ph_plots,
                "curve_support": curve_support,
                "invariants": validation_result,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "km_customers": km_summary["customers"],
                "validation_c_index": float(validation_row.c_index),
                "test_c_index": float(final_test.c_index),
                "material_ph_violations": int(len(material_violations)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
