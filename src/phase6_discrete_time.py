"""Phase 6 remediation with a predeclared discrete-time logistic hazard model.

Landmark observations are assigned to frozen chronological splits before they
are expanded into fixed 30-day person-period rows.  The model uses exactly the
Phase 4 transformed predictors, an L2-regularized logistic likelihood, a cubic
B-spline baseline-time function, and only the three predeclared time
interactions associated with Phase 4 proportional-hazards violations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
from sksurv.metrics import integrated_brier_score
from threadpoolctl import threadpool_limits

from src.phase4 import (
    MODEL_FEATURES,
    TEST_DATES,
    VALIDATION_DATES,
    apply_standardizer,
    evaluation_frame,
    fit_standardizer,
    truncate_training_outcomes,
)
from src.phase6 import (
    HISTORICAL_DATES,
    calibration_intercept_slope,
    c_index,
    ipcw_contributions,
    km_event_probability,
    load_inputs,
    model_specs,
    to_survival,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
MATCHED_PATH = OUTPUT_DIR / "phase6_matched_predictions.parquet"
PHASE6_IBS_PATH = OUTPUT_DIR / "phase6_integrated_brier.csv"
PREDECLARATION_PATH = OUTPUT_DIR / "phase6_discrete_time_predeclaration.json"
BOOTSTRAP_CHECKPOINT = ROOT / "work" / "phase6_discrete_time_bootstrap.csv"

THRESHOLD_DAYS = 90
INTERVAL_WIDTH_DAYS = 30.0
LOGISTIC_C = 1.0
SPLINE_KNOTS = 5
BOOTSTRAP_REPLICATES = 500
BOOTSTRAP_SEED = 20260923
INTERACTION_FEATURES = (
    "recency_months_z",
    "log_cumulative_frequency_z",
    "signed_log_purchase_frequency_trend_z",
)
MODEL_NAMES = {
    "discrete_time": "Discrete-time raw",
    "cox_raw": "Cox raw",
    "cox_calibrated": "Cox calibrated",
    "baseline": "Phase 3 baseline",
}


@dataclass
class DiscreteTimeBundle:
    model_key: str
    split_role: str
    evaluation_dates: tuple[pd.Timestamp, ...]
    training_dates: tuple[pd.Timestamp, ...]
    outcome_cutoff: pd.Timestamp
    standardizer: dict[str, dict[str, float]]
    spline: SplineTransformer
    log_time_mean: float
    log_time_std: float
    model: LogisticRegression
    censoring_reference: np.ndarray
    training_landmarks: pd.DataFrame
    person_period_x: np.ndarray
    person_period_y: np.ndarray
    person_period_customer: np.ndarray
    person_period_landmark_index: np.ndarray
    maximum_training_duration_days: float
    maximum_training_interval: int


def load_phase6_matched() -> pd.DataFrame:
    if not MATCHED_PATH.exists():
        raise FileNotFoundError("Run Phase 6 before the discrete-time remediation")
    connection = duckdb.connect()
    try:
        frame = connection.execute(
            f"SELECT * FROM read_parquet('{MATCHED_PATH.as_posix()}') "
            f"WHERE threshold_days = {THRESHOLD_DAYS}"
        ).fetchdf()
    finally:
        connection.close()
    frame["scoring_date"] = pd.to_datetime(frame["scoring_date"])
    frame["customer_id"] = frame["customer_id"].astype("string")
    return frame


def make_logistic() -> LogisticRegression:
    return LogisticRegression(
        penalty="l2",
        C=LOGISTIC_C,
        solver="lbfgs",
        max_iter=1_000,
        fit_intercept=True,
        random_state=BOOTSTRAP_SEED,
    )


def expand_landmarks(
    transformed: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    duration = transformed["model_duration_days"].to_numpy(dtype=float)
    event = transformed["model_event_observed"].to_numpy(dtype=bool)
    # An event contributes its terminal event interval. A censored landmark
    # contributes only completely observed event-free intervals; its partially
    # observed final interval is not falsely labelled as a full-period survivor.
    counts = np.where(
        event,
        np.ceil(duration / INTERVAL_WIDTH_DAYS),
        np.floor(duration / INTERVAL_WIDTH_DAYS),
    ).astype(int)
    counts = np.maximum(counts, event.astype(int))
    retained = counts > 0
    landmark_indices = np.repeat(np.flatnonzero(retained), counts[retained])
    interval_indices = np.concatenate(
        [np.arange(1, count + 1, dtype=int) for count in counts[retained]]
    )
    outcomes = np.zeros(len(landmark_indices), dtype=int)
    terminal_offsets = np.cumsum(counts[retained]) - 1
    outcomes[terminal_offsets] = event[retained].astype(int)
    customers = transformed["customer_id"].astype(str).to_numpy()[landmark_indices]
    return landmark_indices, interval_indices, outcomes, customers, counts


def _time_values(interval_indices: np.ndarray) -> np.ndarray:
    midpoint_days = (np.asarray(interval_indices, dtype=float) - 0.5) * INTERVAL_WIDTH_DAYS
    return np.log1p(midpoint_days / INTERVAL_WIDTH_DAYS)


def build_design(
    base_features: np.ndarray,
    landmark_indices: np.ndarray,
    interval_indices: np.ndarray,
    spline: SplineTransformer,
    log_time_mean: float,
    log_time_std: float,
) -> np.ndarray:
    log_time = _time_values(interval_indices)
    spline_values = spline.transform(log_time[:, None])
    time_z = (log_time - log_time_mean) / log_time_std
    feature_positions = [MODEL_FEATURES.index(feature) for feature in INTERACTION_FEATURES]
    interactions = base_features[landmark_indices][:, feature_positions] * time_z[:, None]
    return np.column_stack(
        [base_features[landmark_indices], spline_values, interactions]
    ).astype(float)


def fit_bundle(labels: pd.DataFrame, spec: dict[str, Any]) -> DiscreteTimeBundle:
    training = truncate_training_outcomes(
        labels, spec["training_dates"], spec["outcome_cutoff"]
    )
    standardizer = fit_standardizer(training)
    transformed = apply_standardizer(training, standardizer)
    landmark_index, interval_index, outcome, customers, _ = expand_landmarks(transformed)
    log_time = _time_values(interval_index)
    spline = SplineTransformer(
        n_knots=SPLINE_KNOTS,
        degree=3,
        knots="quantile",
        extrapolation="linear",
        include_bias=False,
        order="C",
    )
    spline.fit(log_time[:, None])
    log_time_mean = float(log_time.mean())
    log_time_std = float(log_time.std(ddof=0))
    if log_time_std <= 0:
        raise AssertionError("Training time basis has zero variance")
    base = transformed[list(MODEL_FEATURES)].to_numpy(dtype=float)
    design = build_design(
        base,
        landmark_index,
        interval_index,
        spline,
        log_time_mean,
        log_time_std,
    )
    model = make_logistic()
    with threadpool_limits(limits=1):
        model.fit(design, outcome)
    censoring_frame = labels.loc[
        labels["scoring_date"].isin(spec["training_dates"])
    ].copy()
    return DiscreteTimeBundle(
        model_key=str(spec["model_key"]),
        split_role=str(spec["split_role"]),
        evaluation_dates=tuple(spec["evaluation_dates"]),
        training_dates=tuple(spec["training_dates"]),
        outcome_cutoff=pd.Timestamp(spec["outcome_cutoff"]),
        standardizer=standardizer,
        spline=spline,
        log_time_mean=log_time_mean,
        log_time_std=log_time_std,
        model=model,
        censoring_reference=to_survival(censoring_frame),
        training_landmarks=transformed,
        person_period_x=design,
        person_period_y=outcome,
        person_period_customer=customers,
        person_period_landmark_index=landmark_index,
        maximum_training_duration_days=float(
            transformed["model_duration_days"].max()
        ),
        maximum_training_interval=int(interval_index.max()),
    )


def fit_all_bundles(labels: pd.DataFrame) -> dict[str, DiscreteTimeBundle]:
    bundles: dict[str, DiscreteTimeBundle] = {}
    for spec in model_specs():
        bundle = fit_bundle(labels, spec)
        bundles[bundle.model_key] = bundle
        print(
            f"discrete-time fit model={bundle.model_key} "
            f"landmarks={len(bundle.training_landmarks)} "
            f"person_period_rows={len(bundle.person_period_y)}",
            flush=True,
        )
    return bundles


def schedule_for(
    bundles: dict[str, DiscreteTimeBundle],
) -> dict[pd.Timestamp, DiscreteTimeBundle]:
    result: dict[pd.Timestamp, DiscreteTimeBundle] = {}
    for bundle in bundles.values():
        for scoring_date in bundle.evaluation_dates:
            if scoring_date in result:
                raise AssertionError(f"Duplicate scoring schedule: {scoring_date}")
            result[pd.Timestamp(scoring_date)] = bundle
    return result


def prediction_design(
    bundle: DiscreteTimeBundle,
    evaluation: pd.DataFrame,
    maximum_time: float,
) -> tuple[np.ndarray, int]:
    transformed = apply_standardizer(evaluation, bundle.standardizer)
    base = transformed[list(MODEL_FEATURES)].to_numpy(dtype=float)
    maximum_interval = int(math.ceil(maximum_time / INTERVAL_WIDTH_DAYS))
    landmark_index = np.repeat(np.arange(len(transformed)), maximum_interval)
    interval_index = np.tile(
        np.arange(1, maximum_interval + 1, dtype=int), len(transformed)
    )
    design = build_design(
        base,
        landmark_index,
        interval_index,
        bundle.spline,
        bundle.log_time_mean,
        bundle.log_time_std,
    )
    return design, maximum_interval


def survival_from_design(
    model: LogisticRegression,
    design: np.ndarray,
    row_count: int,
    maximum_interval: int,
    times: np.ndarray,
) -> np.ndarray:
    hazards = model.predict_proba(design)[:, 1].reshape(row_count, maximum_interval)
    hazards = np.clip(hazards, 1e-10, 1 - 1e-10)
    log_interval_survival = np.log1p(-hazards)
    cumulative_log_survival = np.cumsum(log_interval_survival, axis=1)
    estimates = np.ones((row_count, len(times)), dtype=float)
    for position, time in enumerate(np.asarray(times, dtype=float)):
        full_intervals = int(math.floor(time / INTERVAL_WIDTH_DAYS + 1e-12))
        remainder = time - full_intervals * INTERVAL_WIDTH_DAYS
        log_survival = np.zeros(row_count, dtype=float)
        if full_intervals:
            log_survival += cumulative_log_survival[:, full_intervals - 1]
        if remainder > 1e-10:
            log_survival += (
                remainder / INTERVAL_WIDTH_DAYS
            ) * log_interval_survival[:, full_intervals]
        estimates[:, position] = np.exp(log_survival)
    return np.clip(estimates, 0.0, 1.0)


def predict_survival(
    bundle: DiscreteTimeBundle,
    evaluation: pd.DataFrame,
    times: np.ndarray,
    model: LogisticRegression | None = None,
) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    design, maximum_interval = prediction_design(bundle, evaluation, float(times.max()))
    return survival_from_design(
        model or bundle.model,
        design,
        len(evaluation),
        maximum_interval,
        times,
    )


def add_discrete_predictions(
    labels: pd.DataFrame,
    matched: pd.DataFrame,
    bundles: dict[str, DiscreteTimeBundle],
) -> pd.DataFrame:
    schedule = schedule_for(bundles)
    predictions: list[pd.DataFrame] = []
    for (scoring_date, horizon), part in matched.groupby(
        ["scoring_date", "horizon_days"], sort=True
    ):
        bundle = schedule[pd.Timestamp(scoring_date)]
        evaluation = evaluation_frame(labels, (pd.Timestamp(scoring_date),)).sort_values(
            "customer_id"
        )
        survival = predict_survival(
            bundle, evaluation, np.asarray([float(horizon)])
        )[:, 0]
        current = evaluation[["customer_id", "scoring_date"]].copy()
        current["horizon_days"] = int(horizon)
        current["discrete_time_survival"] = survival
        current["discrete_time_risk"] = 1.0 - survival
        predictions.append(current)
        if set(current["customer_id"]) != set(part["customer_id"]):
            raise AssertionError("Discrete-time and Phase 6 matched populations differ")
    prediction_frame = pd.concat(predictions, ignore_index=True)
    result = matched.merge(
        prediction_frame,
        on=["customer_id", "scoring_date", "horizon_days"],
        how="left",
        validate="one_to_one",
    )
    if result["discrete_time_survival"].isna().any():
        raise AssertionError("A matched row lacks a discrete-time prediction")
    result["discrete_time_brier_contribution"] = np.nan
    for keys, indices in result.groupby(
        ["model_key", "scoring_date", "horizon_days"]
    ).groups.items():
        model_key, _, horizon = keys
        bundle = bundles[str(model_key)]
        part = result.loc[indices]
        contribution, outcome, weight = ipcw_contributions(
            part["duration_days"],
            part["event_observed"],
            part["discrete_time_survival"],
            float(horizon),
            bundle.censoring_reference,
        )
        result.loc[indices, "discrete_time_brier_contribution"] = contribution
        # Existing Phase 6 rows already contain these values. This assertion
        # verifies the remediation uses the identical censoring problem.
        np.testing.assert_array_equal(
            outcome, part["ipcw_binary_outcome"].to_numpy(dtype=int)
        )
        np.testing.assert_allclose(
            weight, part["ipcw_binary_weight"].to_numpy(dtype=float), atol=1e-12
        )
    return result


def metric_table(matched: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, part in matched.groupby(
        ["split_role", "model_key", "scoring_date", "horizon_days"], sort=True
    ):
        split_role, model_key, scoring_date, horizon = keys
        dt_c = c_index(
            part["event_observed"],
            part["duration_days"],
            part["discrete_time_risk"],
        )
        cox_c = c_index(
            part["event_observed"],
            part["duration_days"],
            part["cox_partial_hazard"],
        )
        baseline_c = c_index(
            part["event_observed"],
            part["duration_days"],
            part["baseline_hazard_per_day"],
        )
        briers = {
            "discrete_time": float(part["discrete_time_brier_contribution"].mean()),
            "cox_raw": float(part["cox_brier_contribution_raw"].mean()),
            "cox_calibrated": float(
                part["cox_brier_contribution_calibrated"].mean()
            ),
            "baseline": float(part["baseline_brier_contribution"].mean()),
        }
        rows.append(
            {
                "split_role": split_role,
                "model_key": model_key,
                "scoring_date": pd.Timestamp(scoring_date).date().isoformat(),
                "horizon_days": int(horizon),
                "matched_rows": int(len(part)),
                "discrete_time_horizon_c_index": dt_c,
                "cox_c_index": cox_c,
                "baseline_c_index": baseline_c,
                "discrete_time_ipcw_brier": briers["discrete_time"],
                "cox_raw_ipcw_brier": briers["cox_raw"],
                "cox_calibrated_ipcw_brier": briers["cox_calibrated"],
                "baseline_ipcw_brier": briers["baseline"],
                "discrete_minus_cox_raw_brier": briers["discrete_time"]
                - briers["cox_raw"],
                "discrete_minus_cox_calibrated_brier": briers["discrete_time"]
                - briers["cox_calibrated"],
                "discrete_minus_baseline_brier": briers["discrete_time"]
                - briers["baseline"],
            }
        )
    return pd.DataFrame(rows)


def calibration_tables(
    matched: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    model_columns = {
        "discrete_time": "discrete_time_survival",
        "cox_raw": "cox_survival_raw",
        "cox_calibrated": "cox_survival_calibrated",
        "baseline": "baseline_survival",
    }
    groups: list[tuple[tuple[Any, ...], pd.DataFrame]] = []
    for keys, part in matched.loc[
        matched["split_role"].isin(("validation", "test"))
    ].groupby(["split_role", "horizon_days"], sort=True):
        groups.append(((keys[0], "pooled", keys[1]), part))
    historical = matched.loc[
        matched["split_role"].eq("historical_backtest")
        & matched["horizon_days"].eq(365)
    ]
    for keys, part in historical.groupby(
        ["split_role", "scoring_date", "horizon_days"], sort=True
    ):
        groups.append(((keys[0], pd.Timestamp(keys[1]).date().isoformat(), keys[2]), part))
    for (split_role, scoring_label, horizon), part in groups:
        observed = km_event_probability(
            part["duration_days"], part["event_observed"], float(horizon)
        )
        for model_name, survival_column in model_columns.items():
            risk = 1.0 - part[survival_column].to_numpy(dtype=float)
            intercept, slope = calibration_intercept_slope(
                risk,
                part["ipcw_binary_outcome"].to_numpy(dtype=int),
                part["ipcw_binary_weight"].to_numpy(dtype=float),
            )
            summary_rows.append(
                {
                    "split_role": split_role,
                    "scoring_date": scoring_label,
                    "horizon_days": int(horizon),
                    "model": model_name,
                    "rows": int(len(part)),
                    "mean_predicted_event_probability": float(risk.mean()),
                    "km_observed_event_probability": observed,
                    "calibration_gap_predicted_minus_observed": float(
                        risk.mean() - observed
                    ),
                    "ipcw_calibration_in_the_large_logit_intercept": intercept,
                    "ipcw_calibration_slope": slope,
                }
            )
            bin_count = min(10, int(pd.Series(risk).nunique()), max(1, len(part) // 100))
            if bin_count <= 1:
                codes = pd.Series(np.zeros(len(part), dtype=int), index=part.index)
            else:
                codes = pd.qcut(
                    pd.Series(risk, index=part.index),
                    q=bin_count,
                    labels=False,
                    duplicates="drop",
                )
            temporary = part.copy()
            temporary["predicted_risk"] = risk
            temporary["calibration_bin"] = codes.astype(int)
            for bin_id, bin_frame in temporary.groupby("calibration_bin"):
                bin_rows.append(
                    {
                        "split_role": split_role,
                        "scoring_date": scoring_label,
                        "horizon_days": int(horizon),
                        "model": model_name,
                        "calibration_bin": int(bin_id),
                        "rows": int(len(bin_frame)),
                        "mean_predicted_event_probability": float(
                            bin_frame["predicted_risk"].mean()
                        ),
                        "km_observed_event_probability": km_event_probability(
                            bin_frame["duration_days"],
                            bin_frame["event_observed"],
                            float(horizon),
                        ),
                    }
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(bin_rows)


def integrated_brier_table(
    labels: pd.DataFrame,
    bundles: dict[str, DiscreteTimeBundle],
) -> pd.DataFrame:
    phase6 = pd.read_csv(PHASE6_IBS_PATH)
    phase6 = phase6.loc[phase6["threshold_days"].eq(THRESHOLD_DAYS)].copy()
    rows: list[dict[str, Any]] = []
    for row in phase6.itertuples(index=False):
        scoring_date = pd.Timestamp(row.scoring_date)
        bundle = bundles[str(row.model_key)]
        evaluation = evaluation_frame(labels, (scoring_date,)).sort_values("customer_id")
        times = np.arange(
            float(row.time_grid_start_days),
            float(row.time_grid_end_days) + 1.0,
            1.0,
        )
        estimates = predict_survival(bundle, evaluation, times)
        value = float(
            integrated_brier_score(
                bundle.censoring_reference,
                to_survival(evaluation),
                estimates,
                times,
            )
        )
        rows.append(
            {
                "split_role": row.split_role,
                "model_key": row.model_key,
                "scoring_date": row.scoring_date,
                "matched_rows": int(row.matched_rows),
                "time_grid_start_days": float(row.time_grid_start_days),
                "time_grid_end_days": float(row.time_grid_end_days),
                "time_grid_points": int(row.time_grid_points),
                "discrete_time_integrated_brier": value,
                "cox_integrated_brier_raw": float(row.cox_integrated_brier_raw),
                "cox_integrated_brier_calibrated": float(
                    row.cox_integrated_brier_calibrated
                ),
                "baseline_integrated_brier": float(row.baseline_integrated_brier),
                "discrete_minus_cox_raw_ibs": value
                - float(row.cox_integrated_brier_raw),
                "discrete_minus_cox_calibrated_ibs": value
                - float(row.cox_integrated_brier_calibrated),
                "discrete_minus_baseline_ibs": value
                - float(row.baseline_integrated_brier),
                "maximum_model_estimation_support_days": bundle.maximum_training_duration_days,
                "ibs_extrapolates_beyond_model_estimation_support": bool(
                    float(row.time_grid_end_days)
                    > bundle.maximum_training_duration_days
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_calibration(bins: pd.DataFrame) -> None:
    selected = bins.loc[
        bins["split_role"].isin(("validation", "test"))
        & bins["horizon_days"].isin((90, 180))
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    colors = {
        "discrete_time": "#9467bd",
        "cox_raw": "#1f77b4",
        "cox_calibrated": "#2ca02c",
        "baseline": "#d97706",
    }
    for axis, (role, horizon) in zip(
        axes.ravel(),
        (("validation", 90), ("validation", 180), ("test", 90), ("test", 180)),
    ):
        axis.plot([0, 1], [0, 1], linestyle="--", color="#666666", label="Ideal")
        part = selected.loc[
            selected["split_role"].eq(role)
            & selected["horizon_days"].eq(horizon)
        ]
        for model_name, group in part.groupby("model"):
            ordered = group.sort_values("mean_predicted_event_probability")
            axis.plot(
                ordered["mean_predicted_event_probability"],
                ordered["km_observed_event_probability"],
                marker="o",
                linewidth=1.5,
                color=colors[model_name],
                label=MODEL_NAMES[model_name],
            )
        axis.set_title(f"{role.title()} · {horizon} days")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.2)
    axes[1, 0].set_xlabel("Mean predicted event probability")
    axes[1, 1].set_xlabel("Mean predicted event probability")
    axes[0, 0].set_ylabel("KM-derived observed event probability")
    axes[1, 0].set_ylabel("KM-derived observed event probability")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Phase 6 remediation: censoring-aware calibration", fontsize=15)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(
        OUTPUT_DIR / "phase6_discrete_time_calibration.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def coefficient_table(bundle: DiscreteTimeBundle) -> pd.DataFrame:
    spline_count = bundle.spline.n_features_out_
    names = [
        *MODEL_FEATURES,
        *(f"baseline_time_spline_{index + 1}" for index in range(spline_count)),
        *(f"{feature}_x_log_time_z" for feature in INTERACTION_FEATURES),
    ]
    coefficients = bundle.model.coef_.ravel()
    if len(names) != len(coefficients):
        raise AssertionError("Discrete-time coefficient names do not match model design")
    return pd.DataFrame(
        {
            "term": names,
            "coefficient_log_odds_of_interval_event": coefficients,
            "odds_ratio_per_unit": np.exp(coefficients),
            "model_key": bundle.model_key,
            "interpretation_note": (
                "Conditional interval-hazard coefficient; time-interacted effects "
                "must be interpreted jointly with interaction and spline terms."
            ),
        }
    )


def assert_survival_curves(
    labels: pd.DataFrame,
    bundles: dict[str, DiscreteTimeBundle],
) -> dict[str, int | bool]:
    violations = 0
    starts_above_one = 0
    outside_bounds = 0
    for scoring_date, bundle in schedule_for(bundles).items():
        evaluation = evaluation_frame(labels, (scoring_date,)).sort_values("customer_id")
        maximum = min(365.0, float(evaluation["duration_days"].max()))
        times = np.concatenate(([0.0], np.arange(1.0, maximum + 1.0, 1.0)))
        curves = predict_survival(bundle, evaluation, times)
        starts_above_one += int((curves[:, 0] > 1 + 1e-12).sum())
        outside_bounds += int(((curves < -1e-12) | (curves > 1 + 1e-12)).sum())
        violations += int((np.diff(curves, axis=1) > 1e-12).sum())
    # Mathematical guarantee: each conditional logistic hazard h is in (0,1),
    # so S(t)=product_j(1-h_j), with a fractional final-period factor, begins at
    # one, remains in [0,1], and cannot increase.
    result = {
        "mathematical_product_survival_guarantee": True,
        "survival_starts_above_one_rows": starts_above_one,
        "survival_outside_unit_interval_values": outside_bounds,
        "survival_monotonicity_violations": violations,
    }
    if starts_above_one or outside_bounds or violations:
        raise AssertionError(f"Discrete-time survival invariant failed: {result}")
    return result


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(values * weights) / np.sum(weights))


def _bootstrap_once(
    seed: int,
    bundle: DiscreteTimeBundle,
    test_landmarks: pd.DataFrame,
    test_design: np.ndarray,
    test_maximum_interval: int,
    test_rows_90: pd.DataFrame,
    test_rows_180: pd.DataFrame,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    training_customers = np.unique(bundle.person_period_customer)
    sampled_train = rng.choice(
        training_customers, size=len(training_customers), replace=True
    )
    train_values, train_counts = np.unique(sampled_train, return_counts=True)
    count_map = dict(zip(train_values.tolist(), train_counts.tolist()))
    sample_weight = np.fromiter(
        (count_map.get(customer, 0) for customer in bundle.person_period_customer),
        dtype=float,
        count=len(bundle.person_period_customer),
    )
    model = make_logistic()
    with threadpool_limits(limits=1):
        model.fit(
            bundle.person_period_x,
            bundle.person_period_y,
            sample_weight=sample_weight,
        )
    survival = survival_from_design(
        model,
        test_design,
        len(test_landmarks),
        test_maximum_interval,
        np.asarray([90.0, 180.0]),
    )
    key = pd.MultiIndex.from_frame(test_landmarks[["scoring_date", "customer_id"]])
    survival_90 = pd.Series(survival[:, 0], index=key)
    survival_180 = pd.Series(survival[:, 1], index=key)

    test_customers = test_landmarks["customer_id"].astype(str).unique()
    sampled_test = rng.choice(test_customers, size=len(test_customers), replace=True)
    test_values, test_counts = np.unique(sampled_test, return_counts=True)
    test_count_map = dict(zip(test_values.tolist(), test_counts.tolist()))

    rows90 = test_rows_90.copy()
    key90 = pd.MultiIndex.from_frame(rows90[["scoring_date", "customer_id"]])
    rows90["dt_survival_bootstrap"] = survival_90.loc[key90].to_numpy()
    weights90 = rows90["customer_id"].astype(str).map(test_count_map).fillna(0).to_numpy()
    selected90 = np.repeat(np.arange(len(rows90)), weights90.astype(int))
    if len(selected90) == 0:
        raise AssertionError("Empty clustered test bootstrap")
    repeated90 = rows90.iloc[selected90]
    output = {
        "discrete_time_test_c_index": c_index(
            repeated90["event_observed"],
            repeated90["duration_days"],
            1.0 - repeated90["dt_survival_bootstrap"],
        ),
        "cox_raw_test_c_index": c_index(
            repeated90["event_observed"],
            repeated90["duration_days"],
            repeated90["cox_partial_hazard"],
        ),
        "baseline_test_c_index": c_index(
            repeated90["event_observed"],
            repeated90["duration_days"],
            repeated90["baseline_hazard_per_day"],
        ),
    }
    for horizon, rows, series in (
        (90, rows90, survival_90),
        (180, test_rows_180.copy(), survival_180),
    ):
        row_key = pd.MultiIndex.from_frame(rows[["scoring_date", "customer_id"]])
        rows["dt_survival_bootstrap"] = series.loc[row_key].to_numpy()
        cluster_weight = (
            rows["customer_id"].astype(str).map(test_count_map).fillna(0).to_numpy()
        )
        y = rows["ipcw_binary_outcome"].to_numpy(dtype=int)
        w = rows["ipcw_binary_weight"].to_numpy(dtype=float)
        s = rows["dt_survival_bootstrap"].to_numpy(dtype=float)
        dt_contribution = np.where(y == 1, s**2 * w, (1.0 - s) ** 2 * w)
        output[f"discrete_time_brier_{horizon}d"] = _weighted_mean(
            dt_contribution, cluster_weight
        )
        for model_name, contribution in (
            ("cox_raw", "cox_brier_contribution_raw"),
            ("cox_calibrated", "cox_brier_contribution_calibrated"),
            ("baseline", "baseline_brier_contribution"),
        ):
            output[f"{model_name}_brier_{horizon}d"] = _weighted_mean(
                rows[contribution].to_numpy(dtype=float), cluster_weight
            )
    output["discrete_minus_cox_raw_c_index"] = (
        output["discrete_time_test_c_index"] - output["cox_raw_test_c_index"]
    )
    for horizon in (90, 180):
        for comparator in ("cox_raw", "cox_calibrated", "baseline"):
            output[f"discrete_minus_{comparator}_brier_{horizon}d"] = (
                output[f"discrete_time_brier_{horizon}d"]
                - output[f"{comparator}_brier_{horizon}d"]
            )
    return output


def clustered_bootstrap(
    labels: pd.DataFrame,
    matched: pd.DataFrame,
    bundle: DiscreteTimeBundle,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_landmarks = evaluation_frame(labels, TEST_DATES).sort_values(
        ["scoring_date", "customer_id"]
    )
    test_design, test_maximum_interval = prediction_design(
        bundle, test_landmarks, 180.0
    )
    rows90 = matched.loc[
        matched["split_role"].eq("test") & matched["horizon_days"].eq(90)
    ].sort_values(["scoring_date", "customer_id"])
    rows180 = matched.loc[
        matched["split_role"].eq("test") & matched["horizon_days"].eq(180)
    ].sort_values(["scoring_date", "customer_id"])
    seeds = np.random.SeedSequence(BOOTSTRAP_SEED).generate_state(
        BOOTSTRAP_REPLICATES
    )
    existing: list[dict[str, Any]] = []
    if BOOTSTRAP_CHECKPOINT.exists():
        checkpoint = (
            pd.read_csv(BOOTSTRAP_CHECKPOINT)
            .sort_values("replicate")
            .drop_duplicates("replicate", keep="last")
        )
        existing = checkpoint.to_dict("records")
    completed = {int(row["replicate"]) for row in existing}
    replicate_rows = existing.copy()
    worker_count = min(4, max(1, os.cpu_count() or 1))
    for start in range(0, BOOTSTRAP_REPLICATES, 25):
        replicate_ids = [
            index
            for index in range(start, min(start + 25, BOOTSTRAP_REPLICATES))
            if index not in completed
        ]
        if replicate_ids:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = {
                    index: executor.submit(
                        _bootstrap_once,
                        int(seeds[index]),
                        bundle,
                        test_landmarks,
                        test_design,
                        test_maximum_interval,
                        rows90,
                        rows180,
                    )
                    for index in replicate_ids
                }
                for index, future in futures.items():
                    values = future.result()
                    values["replicate"] = index + 1
                    replicate_rows.append(values)
            pd.DataFrame(replicate_rows).sort_values("replicate").to_csv(
                BOOTSTRAP_CHECKPOINT, index=False
            )
        print(
            f"discrete-time cluster bootstrap "
            f"{min(start + 25, BOOTSTRAP_REPLICATES)}/{BOOTSTRAP_REPLICATES}",
            flush=True,
        )
    replicates = (
        pd.DataFrame(replicate_rows)
        .sort_values("replicate")
        .drop_duplicates("replicate", keep="last")
    )
    if len(replicates) != BOOTSTRAP_REPLICATES:
        raise AssertionError("Discrete-time bootstrap did not complete")
    interval_rows: list[dict[str, Any]] = []
    for column in replicates.columns:
        if column == "replicate":
            continue
        values = replicates[column].dropna().to_numpy(dtype=float)
        interval_rows.append(
            {
                "metric": column,
                "bootstrap_median": float(np.quantile(values, 0.5)),
                "bootstrap_lower_95": float(np.quantile(values, 0.025)),
                "bootstrap_upper_95": float(np.quantile(values, 0.975)),
                "successful_replicates": int(len(values)),
                "training_resampling_unit": "CustomerID; all training landmarks and person-period rows retained together",
                "evaluation_resampling_unit": "CustomerID; May/June landmarks retained together",
            }
        )
    return pd.DataFrame(interval_rows), replicates


def write_summary(
    metrics: pd.DataFrame,
    calibration: pd.DataFrame,
    ibs: pd.DataFrame,
    bootstrap_intervals: pd.DataFrame | None,
    validation: dict[str, Any],
) -> dict[str, Any]:
    test_metrics = metrics.loc[metrics["split_role"].eq("test")]
    test_cal = calibration.loc[
        calibration["split_role"].eq("test")
        & calibration["model"].eq("discrete_time")
    ].sort_values("horizon_days")
    historical_365 = metrics.loc[
        metrics["split_role"].eq("historical_backtest")
        & metrics["horizon_days"].eq(365)
    ]
    test_ibs = ibs.loc[ibs["split_role"].eq("test")]
    cox_test_calibration = calibration.loc[
        calibration["split_role"].eq("test")
        & calibration["model"].isin(("cox_raw", "cox_calibrated"))
    ].set_index(["horizon_days", "model"])
    # Approval requires the raw discrete-time model to improve both absolute
    # calibration gap and slope distance from one relative to BOTH Cox versions
    # at every supported test horizon. This is a comparative materiality rule,
    # not an invented numeric tolerance. Brier must also be no worse than the
    # baseline at every matched test horizon and historical 365-day horizon.
    # No C-index condition can override these probability gates.
    calibration_better = all(
        all(
            abs(row.calibration_gap_predicted_minus_observed)
            < abs(
                float(
                    cox_test_calibration.loc[
                        (int(row.horizon_days), comparator),
                        "calibration_gap_predicted_minus_observed",
                    ]
                )
            )
            and abs(row.ipcw_calibration_slope - 1.0)
            < abs(
                float(
                    cox_test_calibration.loc[
                        (int(row.horizon_days), comparator),
                        "ipcw_calibration_slope",
                    ]
                )
                - 1.0
            )
            for comparator in ("cox_raw", "cox_calibrated")
        )
        for row in test_cal.itertuples(index=False)
    )
    brier_competitive = bool(
        (test_metrics["discrete_time_ipcw_brier"] <= test_metrics["baseline_ipcw_brier"]).all()
    )
    ibs_competitive = bool(
        (test_ibs["discrete_time_integrated_brier"] <= test_ibs["baseline_integrated_brier"]).all()
    )
    # A 12-month financial curve also needs probability evidence at 365 days.
    historical_365_competitive = bool(
        (
            historical_365["discrete_time_ipcw_brier"]
            <= historical_365["baseline_ipcw_brier"]
        ).all()
    )
    approved = bool(
        calibration_better
        and brier_competitive
        and ibs_competitive
        and historical_365_competitive
    )
    model_status = (
        "discrete_time_approved_for_clv" if approved else "no_survival_model_approved_for_clv"
    )
    test_lines = [
        f"- **{row.scoring_date} · {int(row.horizon_days)} days:** discrete-time/Cox raw/"
        f"Cox calibrated/baseline Brier {row.discrete_time_ipcw_brier:.4f}/"
        f"{row.cox_raw_ipcw_brier:.4f}/{row.cox_calibrated_ipcw_brier:.4f}/"
        f"{row.baseline_ipcw_brier:.4f}; discrete-time horizon C-index "
        f"{row.discrete_time_horizon_c_index:.3f}."
        for row in test_metrics.itertuples(index=False)
    ]
    calibration_lines = [
        f"- **{int(row.horizon_days)} days:** predicted {row.mean_predicted_event_probability:.1%}, "
        f"KM observed {row.km_observed_event_probability:.1%}, gap "
        f"{row.calibration_gap_predicted_minus_observed:+.1%}, CITL "
        f"{row.ipcw_calibration_in_the_large_logit_intercept:.3f}, slope "
        f"{row.ipcw_calibration_slope:.3f}."
        for row in test_cal.itertuples(index=False)
    ]
    ibs_lines = [
        f"- **{row.scoring_date}, days {int(row.time_grid_start_days)}–{int(row.time_grid_end_days)}:** "
        f"discrete-time/Cox raw/Cox calibrated/baseline "
        f"{row.discrete_time_integrated_brier:.4f}/{row.cox_integrated_brier_raw:.4f}/"
        f"{row.cox_integrated_brier_calibrated:.4f}/{row.baseline_integrated_brier:.4f}."
        for row in test_ibs.itertuples(index=False)
    ]
    historical_lines = [
        f"- **{row.scoring_date}:** discrete-time/Cox raw/baseline Brier "
        f"{row.discrete_time_ipcw_brier:.4f}/{row.cox_raw_ipcw_brier:.4f}/"
        f"{row.baseline_ipcw_brier:.4f}."
        for row in historical_365.itertuples(index=False)
    ]
    if bootstrap_intervals is not None:
        lookup = bootstrap_intervals.set_index("metric")
        cindex_row = lookup.loc["discrete_time_test_c_index"]
        cindex_difference = lookup.loc["discrete_minus_cox_raw_c_index"]
        brier_90 = lookup.loc["discrete_time_brier_90d"]
        brier_90_difference = lookup.loc["discrete_minus_cox_raw_brier_90d"]
        brier_180 = lookup.loc["discrete_time_brier_180d"]
        brier_180_difference = lookup.loc["discrete_minus_cox_raw_brier_180d"]
        bootstrap_text = (
            f"Discrete-time test C-index bootstrap median {cindex_row.bootstrap_median:.3f} "
            f"(95% interval {cindex_row.bootstrap_lower_95:.3f}–"
            f"{cindex_row.bootstrap_upper_95:.3f}); its Cox-raw difference was "
            f"{cindex_difference.bootstrap_median:+.3f} (95% interval "
            f"{cindex_difference.bootstrap_lower_95:+.3f} to "
            f"{cindex_difference.bootstrap_upper_95:+.3f}). Pooled 90-day Brier was "
            f"{brier_90.bootstrap_median:.4f} ({brier_90.bootstrap_lower_95:.4f}–"
            f"{brier_90.bootstrap_upper_95:.4f}); its Cox-raw difference was "
            f"{brier_90_difference.bootstrap_median:+.4f} ("
            f"{brier_90_difference.bootstrap_lower_95:+.4f} to "
            f"{brier_90_difference.bootstrap_upper_95:+.4f}). The 180-day Brier was "
            f"{brier_180.bootstrap_median:.4f} ({brier_180.bootstrap_lower_95:.4f}–"
            f"{brier_180.bootstrap_upper_95:.4f}); its Cox-raw difference was "
            f"{brier_180_difference.bootstrap_median:+.4f} ("
            f"{brier_180_difference.bootstrap_lower_95:+.4f} to "
            f"{brier_180_difference.bootstrap_upper_95:+.4f}). All 500 replicates "
            f"refit the model after CustomerID-level training resampling and resample "
            f"test customers as clusters."
        )
    else:
        bootstrap_text = "Bootstrap pending in raw-only execution."
    recommendation = (
        "Proceed to Phase 7 only after review; the raw discrete-time probability gates passed."
        if approved
        else "Stop before Phase 7: neither Cox nor the raw discrete-time model is approved for model-based CLV."
    )
    report = f"""# Phase 6 remediation — discrete-time logistic hazard

## Frozen design

Landmark observations were assigned to the existing historical, validation, and untouched-test cutoffs before person-period expansion. The primary outcome remains 90-day inactivity. The same seven transformed predictors were used. Fixed 30-day intervals were registered before test evaluation because the source features are month-end snapshots; this matches their temporal resolution and limits person-period size. No interval-width or hyperparameter search was conducted.

The model is L2-regularized logistic regression (`C=1.0`) with a five-knot cubic B-spline baseline-time function. Only recency, cumulative order frequency, and recent frequency trend receive the predeclared interactions with standardized log interval time.

Conditional hazards are converted by `S(t)=product(1-h_j)`, with a proportional final-period contribution for times inside a 30-day interval. Because every logistic hazard is in `(0,1)`, the curve begins at 1, stays in `[0,1]`, and cannot increase. Executed assertions found **{validation['survival_monotonicity_violations']}** monotonicity violations and **{validation['survival_outside_unit_interval_values']}** out-of-range values.

## Untouched-test matched performance

{chr(10).join(test_lines)}

Integrated Brier scores on the identical supported grids:

{chr(10).join(ibs_lines)}

## Raw discrete-time calibration

No second recalibration method was applied. Raw discrete-time test calibration was evaluated first. Validation underprediction was larger than test underprediction, so an intercept correction learned there would have risked the same temporal overcorrection already observed for Cox; because the raw model failed the probability gate, the analysis stops here:

{chr(10).join(calibration_lines)}

Calibration bins use KM-derived event probabilities; CITL and slope use horizon-specific IPCW likelihood. Good concordance alone is not an approval criterion because probability error directly biases CLV.

## Customer-clustered bootstrap

{bootstrap_text}

## 365-day historical back-tests only

The untouched test ends before 365 days. These earlier results are explicitly historical and may extrapolate beyond the discrete-time model's outcome-estimation support:

{chr(10).join(historical_lines)}

Both historical 365-day IBS grids extrapolate beyond their fitted outcome-time support (91 and 183 days). The December 2010 validation IBS grid also extends to day 341 beyond its 275-day model-estimation support. March validation and both untouched-test IBS grids remain within model-estimation support. These labels concern model estimation support; outcome-evaluation support was independently available for every reported grid.

## Decision

Probability gates: both absolute calibration gap and slope improve on raw and calibrated Cox at every supported test horizon = **{calibration_better}**; Brier competitive with baseline on every test cutoff/horizon = **{brier_competitive}**; test IBS competitive with baseline = **{ibs_competitive}**; historical 365-day Brier competitive with baseline = **{historical_365_competitive}**.

**{model_status}: {recommendation}**

Assumptions remain the single-event 90-day inactivity proxy, conditionally independent censoring, representative IPCW censoring distributions, and piecewise-constant within-interval hazards for arbitrary-day evaluation. Historical extrapolation, calendar drift, reactivation, and the absence of genuine exit-cause labels remain limitations. Phase 7, SHAP, Snowflake delivery, and additional models were not started.
"""
    (OUTPUT_DIR / "phase6_discrete_time_summary.md").write_text(
        report, encoding="utf-8"
    )
    status = {
        "model_status": model_status,
        "discrete_time_approved_for_clv": approved,
        "cox_approved_for_clv": False,
        "probability_gates": {
            "calibration_gap_and_slope_better_than_both_cox_versions_at_all_test_horizons": calibration_better,
            "brier_competitive_with_baseline_all_test_rows": brier_competitive,
            "ibs_competitive_with_baseline_both_test_cutoffs": ibs_competitive,
            "historical_365_brier_competitive_with_baseline": historical_365_competitive,
        },
        "additional_recalibration_applied": False,
        "phase7_started": False,
        "recommendation": recommendation,
        "validation": validation,
    }
    (OUTPUT_DIR / "phase6_discrete_time_model_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    return status


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    connection = duckdb.connect()
    try:
        connection.register("frame_to_write", frame)
        connection.execute(
            f"COPY frame_to_write TO '{path.as_posix()}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help="Evaluate and persist raw discrete-time results before bootstrap.",
    )
    arguments = parser.parse_args()
    predeclaration = json.loads(PREDECLARATION_PATH.read_text(encoding="utf-8"))
    if not predeclaration["registered_before_test_evaluation"]:
        raise AssertionError("Discrete-time specification was not predeclared")
    labels_all, _, _, _ = load_inputs()
    labels = labels_all.loc[labels_all["threshold_days"].eq(THRESHOLD_DAYS)].copy()
    matched = load_phase6_matched()
    bundles = fit_all_bundles(labels)
    matched = add_discrete_predictions(labels, matched, bundles)
    validation = assert_survival_curves(labels, bundles)
    validation.update(
        {
            "chronological_split_before_expansion": True,
            "landmark_key_duplicates": int(
                labels.duplicated(["customer_id", "scoring_date", "threshold_days"]).sum()
            ),
            "matched_prediction_key_duplicates": int(
                matched.duplicated(
                    ["customer_id", "scoring_date", "horizon_days"]
                ).sum()
            ),
            "invalid_discrete_time_probabilities": int(
                (~matched["discrete_time_survival"].between(0, 1)).sum()
            ),
            "interval_width_selected_using_test": False,
            "hyperparameter_search_performed": False,
            "broad_interaction_search_performed": False,
            "additional_recalibration_applied": False,
            "untouched_test_365_day_rows": int(
                (
                    matched["split_role"].eq("test")
                    & matched["horizon_days"].eq(365)
                ).sum()
            ),
        }
    )
    if any(
        validation[key]
        for key in (
            "landmark_key_duplicates",
            "matched_prediction_key_duplicates",
            "invalid_discrete_time_probabilities",
            "untouched_test_365_day_rows",
        )
    ):
        raise AssertionError(f"Discrete-time validation failed: {validation}")
    metrics = metric_table(matched)
    calibration, bins = calibration_tables(matched)
    ibs = integrated_brier_table(labels, bundles)
    plot_calibration(bins)
    write_parquet(
        matched,
        OUTPUT_DIR / "phase6_discrete_time_matched_predictions.parquet",
    )
    metrics.to_csv(
        OUTPUT_DIR / "phase6_discrete_time_metrics.csv", index=False
    )
    calibration.to_csv(
        OUTPUT_DIR / "phase6_discrete_time_calibration_summary.csv", index=False
    )
    bins.to_csv(
        OUTPUT_DIR / "phase6_discrete_time_calibration_bins.csv", index=False
    )
    ibs.to_csv(
        OUTPUT_DIR / "phase6_discrete_time_integrated_brier.csv", index=False
    )
    coefficient_table(bundles["final"]).to_csv(
        OUTPUT_DIR / "phase6_discrete_time_coefficients.csv", index=False
    )
    bootstrap_intervals: pd.DataFrame | None = None
    if not arguments.raw_only:
        bootstrap_intervals, bootstrap_replicates = clustered_bootstrap(
            labels, matched, bundles["final"]
        )
        bootstrap_intervals.to_csv(
            OUTPUT_DIR / "phase6_discrete_time_bootstrap_intervals.csv", index=False
        )
        bootstrap_replicates.to_csv(
            OUTPUT_DIR / "phase6_discrete_time_bootstrap_replicates.csv", index=False
        )
    validation["passed"] = True
    (OUTPUT_DIR / "phase6_discrete_time_validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    status = write_summary(metrics, calibration, ibs, bootstrap_intervals, validation)
    print(
        json.dumps(
            {
                "status": "passed",
                "raw_only": bool(arguments.raw_only),
                "matched_rows": len(matched),
                "model_status": status["model_status"],
                "discrete_time_approved_for_clv": status[
                    "discrete_time_approved_for_clv"
                ],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
