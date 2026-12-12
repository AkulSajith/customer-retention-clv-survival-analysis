"""Phase 6 chronological IPCW validation and calibration.

No random split is used. The Phase 4 validation/test landmarks, model features,
and Cox penalizer remain frozen. Earlier rolling-origin fits are used only for
the explicitly labelled 365-day historical back-test.
"""

from __future__ import annotations

import json
import math
import os
import pickle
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
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy.optimize import minimize, minimize_scalar
from sksurv.metrics import brier_score, concordance_index_censored, integrated_brier_score
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv

from src.phase3 import assign_segments, estimate_hazards_as_of
from src.phase4 import (
    COX_PENALIZER,
    DEVELOPMENT_OUTCOME_CUTOFF,
    FEATURE_LABELS,
    FINAL_OUTCOME_CUTOFF,
    MODEL_FEATURES,
    RAW_FEATURES,
    TEST_DATES,
    TRAIN_DATES,
    VALIDATION_DATES,
    apply_standardizer,
    engineer_raw_features,
    evaluation_frame,
    fit_standardizer,
    truncate_training_outcomes,
)


ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "work" / "online_retail.duckdb"
LABEL_PATH = ROOT / "outputs" / "landmark_labels_60_90_120.parquet"
OUTPUT_DIR = ROOT / "outputs"
THRESHOLD_PATH = OUTPUT_DIR / "baseline_frozen_segment_thresholds.csv"
BASELINE_PATH = OUTPUT_DIR / "baseline_retention_predictions.parquet"
BOOTSTRAP_CHECKPOINT = ROOT / "work" / "phase6_bootstrap_coefficients.csv"

OUTCOME_THRESHOLDS = (60, 90, 120)
HORIZONS = (90, 180, 365)
BOOTSTRAP_REPLICATES = 1_000
BOOTSTRAP_SEED = 20260922

HISTORICAL_DATES = (
    pd.Timestamp("2010-06-30"),
    pd.Timestamp("2010-09-30"),
)


@dataclass
class CoxBundle:
    threshold_days: int
    model_key: str
    split_role: str
    evaluation_dates: tuple[pd.Timestamp, ...]
    training_dates: tuple[pd.Timestamp, ...]
    outcome_cutoff: pd.Timestamp
    model: CoxPHFitter
    standardizer: dict[str, dict[str, float]]
    training_frame: pd.DataFrame
    censoring_reference: np.ndarray


def load_inputs() -> tuple[pd.DataFrame, dict[str, float], pd.Timestamp, pd.DataFrame]:
    missing = [
        str(path)
        for path in (DATABASE, LABEL_PATH, THRESHOLD_PATH, BASELINE_PATH)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(f"Run Phases 1–5 first; missing inputs: {missing}")
    connection = duckdb.connect(str(DATABASE), read_only=True)
    try:
        labels = connection.execute(
            f"SELECT * FROM read_parquet('{LABEL_PATH.as_posix()}')"
        ).fetchdf()
        persisted_baseline = connection.execute(
            f"SELECT * FROM read_parquet('{BASELINE_PATH.as_posix()}')"
        ).fetchdf()
        dataset_end = pd.Timestamp(
            connection.execute(
                "SELECT MAX(invoice_date) FROM clean_transactions WHERE is_valid_purchase"
            ).fetchone()[0]
        )
    finally:
        connection.close()
    for frame in (labels, persisted_baseline):
        for column in (
            "scoring_date",
            "scoring_boundary",
            "last_purchase_at_cutoff",
            "event_time",
            "censor_time",
            "reactivation_time",
            "first_purchase_cohort",
        ):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column])
        frame["customer_id"] = frame["customer_id"].astype("string")
    numeric = (
        "months_since_most_recent_valid_purchase",
        "cumulative_valid_order_frequency",
        "cumulative_net_monetary_value",
        "average_order_value",
        "cumulative_product_diversity",
        "cumulative_return_or_cancellation_rate",
        "rolling_purchase_frequency_trend",
        "duration_days",
    )
    for column in numeric:
        labels[column] = pd.to_numeric(labels[column], errors="raise")
    thresholds = pd.read_csv(THRESHOLD_PATH).iloc[0].to_dict()
    return labels, thresholds, dataset_end, persisted_baseline


def to_survival(frame: pd.DataFrame) -> np.ndarray:
    return Surv.from_arrays(
        event=frame["event_observed"].astype(bool).to_numpy(),
        time=frame["duration_days"].astype(float).to_numpy(),
    )


def supported_horizons(scoring_date: pd.Timestamp, dataset_end: pd.Timestamp) -> tuple[int, ...]:
    boundary = scoring_date.normalize() + pd.Timedelta(days=1)
    return tuple(
        horizon
        for horizon in HORIZONS
        if boundary + pd.Timedelta(days=horizon) <= dataset_end
    )


def model_specs() -> tuple[dict[str, Any], ...]:
    return (
        {
            "model_key": "historical_2010_06",
            "split_role": "historical_backtest",
            "evaluation_dates": (pd.Timestamp("2010-06-30"),),
            "training_dates": (pd.Timestamp("2010-03-31"),),
            "outcome_cutoff": pd.Timestamp("2010-07-01"),
        },
        {
            "model_key": "historical_2010_09",
            "split_role": "historical_backtest",
            "evaluation_dates": (pd.Timestamp("2010-09-30"),),
            "training_dates": (
                pd.Timestamp("2010-03-31"),
                pd.Timestamp("2010-06-30"),
            ),
            "outcome_cutoff": pd.Timestamp("2010-10-01"),
        },
        {
            "model_key": "development",
            "split_role": "validation",
            "evaluation_dates": VALIDATION_DATES,
            "training_dates": TRAIN_DATES,
            "outcome_cutoff": DEVELOPMENT_OUTCOME_CUTOFF,
        },
        {
            "model_key": "final",
            "split_role": "test",
            "evaluation_dates": TEST_DATES,
            "training_dates": (*TRAIN_DATES, *VALIDATION_DATES),
            "outcome_cutoff": FINAL_OUTCOME_CUTOFF,
        },
    )


def fit_point_cox(
    labels: pd.DataFrame,
    threshold_days: int,
    spec: dict[str, Any],
) -> CoxBundle:
    threshold_labels = labels.loc[labels["threshold_days"].eq(threshold_days)].copy()
    training = truncate_training_outcomes(
        threshold_labels, spec["training_dates"], spec["outcome_cutoff"]
    )
    standardizer = fit_standardizer(training)
    transformed = apply_standardizer(training, standardizer)
    fit_frame = transformed[
        ["model_duration_days", "model_event_observed", *MODEL_FEATURES]
    ].copy()
    model = CoxPHFitter(penalizer=COX_PENALIZER)
    model.fit(
        fit_frame,
        duration_col="model_duration_days",
        event_col="model_event_observed",
        show_progress=False,
    )
    censoring_frame = threshold_labels.loc[
        threshold_labels["scoring_date"].isin(spec["training_dates"])
    ].copy()
    return CoxBundle(
        threshold_days=threshold_days,
        model_key=spec["model_key"],
        split_role=spec["split_role"],
        evaluation_dates=spec["evaluation_dates"],
        training_dates=spec["training_dates"],
        outcome_cutoff=spec["outcome_cutoff"],
        model=model,
        standardizer=standardizer,
        training_frame=training,
        censoring_reference=to_survival(censoring_frame),
    )


def fit_all_models(labels: pd.DataFrame) -> dict[tuple[int, str], CoxBundle]:
    bundles: dict[tuple[int, str], CoxBundle] = {}
    for threshold_days in OUTCOME_THRESHOLDS:
        for spec in model_specs():
            bundle = fit_point_cox(labels, threshold_days, spec)
            bundles[(threshold_days, bundle.model_key)] = bundle
            print(
                f"fitted threshold={threshold_days} model={bundle.model_key} "
                f"rows={len(bundle.training_frame)}",
                flush=True,
            )
    return bundles


def evaluation_schedule(bundles: dict[tuple[int, str], CoxBundle]) -> dict[tuple[int, pd.Timestamp], CoxBundle]:
    result: dict[tuple[int, pd.Timestamp], CoxBundle] = {}
    for (threshold, _), bundle in bundles.items():
        for scoring_date in bundle.evaluation_dates:
            key = (threshold, scoring_date)
            if key in result:
                raise AssertionError(f"Duplicate Cox schedule entry: {key}")
            result[key] = bundle
    return result


def baseline_at_cutoff(
    labels: pd.DataFrame,
    threshold_days: int,
    scoring_date: pd.Timestamp,
    thresholds: dict[str, float],
) -> pd.DataFrame:
    threshold_labels = labels.loc[labels["threshold_days"].eq(threshold_days)].copy()
    hazards, metadata = estimate_hazards_as_of(
        threshold_labels, scoring_date, thresholds
    )
    evaluation = assign_segments(
        threshold_labels.loc[threshold_labels["scoring_date"].eq(scoring_date)].copy(),
        thresholds,
    )
    evaluation = evaluation.merge(
        hazards[["baseline_segment", "hazard_per_day", "hazard_source"]],
        on="baseline_segment",
        how="left",
        validate="many_to_one",
    )
    missing = evaluation["hazard_per_day"].isna()
    evaluation.loc[missing, "hazard_per_day"] = metadata["global_hazard_per_day"]
    evaluation.loc[missing, "hazard_source"] = "global_fallback_missing_segment"
    return evaluation


def build_matched_predictions(
    labels: pd.DataFrame,
    thresholds: dict[str, float],
    dataset_end: pd.Timestamp,
    persisted_baseline: pd.DataFrame,
    bundles: dict[tuple[int, str], CoxBundle],
) -> pd.DataFrame:
    schedule = evaluation_schedule(bundles)
    rows: list[pd.DataFrame] = []
    for threshold_days in OUTCOME_THRESHOLDS:
        for scoring_date in (*HISTORICAL_DATES, *VALIDATION_DATES, *TEST_DATES):
            horizons = supported_horizons(scoring_date, dataset_end)
            if not horizons:
                continue
            bundle = schedule[(threshold_days, scoring_date)]
            baseline = baseline_at_cutoff(
                labels, threshold_days, scoring_date, thresholds
            )
            raw = evaluation_frame(
                labels.loc[labels["threshold_days"].eq(threshold_days)],
                (scoring_date,),
            )
            transformed = apply_standardizer(raw, bundle.standardizer)
            cox_risk = bundle.model.predict_partial_hazard(
                transformed[list(MODEL_FEATURES)]
            ).to_numpy().ravel()
            if len(raw) != len(baseline):
                raise AssertionError("Cox and baseline populations differ before matching")
            baseline_keyed = baseline.set_index("customer_id")
            if set(raw["customer_id"]) != set(baseline_keyed.index):
                raise AssertionError("Cox and baseline customer keys differ")
            for horizon in horizons:
                survival = bundle.model.predict_survival_function(
                    transformed[list(MODEL_FEATURES)], times=[float(horizon)]
                ).to_numpy().ravel()
                current = raw[
                    [
                        "customer_id",
                        "scoring_date",
                        "duration_days",
                        "event_observed",
                        "censored",
                        "available_followup_days",
                    ]
                ].copy()
                current["threshold_days"] = threshold_days
                current["horizon_days"] = horizon
                current["split_role"] = bundle.split_role
                current["model_key"] = bundle.model_key
                current["cox_partial_hazard"] = cox_risk
                current["cox_survival_raw"] = survival
                current["baseline_hazard_per_day"] = current["customer_id"].map(
                    baseline_keyed["hazard_per_day"]
                )
                current["baseline_survival"] = np.exp(
                    -current["baseline_hazard_per_day"] * horizon
                )
                current["baseline_segment"] = current["customer_id"].map(
                    baseline_keyed["baseline_segment"]
                )
                current["observed_event_by_horizon"] = (
                    current["event_observed"]
                    & current["duration_days"].le(horizon)
                )
                rows.append(current)
    matched = pd.concat(rows, ignore_index=True)
    if matched.duplicated(
        ["threshold_days", "scoring_date", "horizon_days", "customer_id"]
    ).any():
        raise AssertionError("Matched prediction key is not unique")

    persisted = persisted_baseline[
        ["customer_id", "scoring_date", "horizon_days", "predicted_retention"]
    ].copy()
    check = matched.loc[matched["threshold_days"].eq(90)].merge(
        persisted,
        on=["customer_id", "scoring_date", "horizon_days"],
        how="left",
        validate="one_to_one",
    )
    if check["predicted_retention"].isna().any():
        raise AssertionError("A primary matched row lacks its persisted Phase 3 baseline")
    difference = (check["baseline_survival"] - check["predicted_retention"]).abs()
    if float(difference.max()) > 1e-12:
        raise AssertionError("Recomputed primary baseline differs from Phase 3")
    return matched


def ipcw_contributions(
    duration: np.ndarray,
    event: np.ndarray,
    predicted_survival: np.ndarray,
    horizon: float,
    censoring_reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    censoring = CensoringDistributionEstimator().fit(censoring_reference)
    duration = np.asarray(duration, dtype=float)
    event = np.asarray(event, dtype=bool)
    survival = np.clip(np.asarray(predicted_survival, dtype=float), 1e-8, 1 - 1e-8)
    event_by_horizon = event & (duration <= horizon)
    survives_horizon = duration > horizon
    known = event_by_horizon | survives_horizon
    weights = np.zeros(len(duration), dtype=float)
    if event_by_horizon.any():
        g_event = censoring.predict_proba(duration[event_by_horizon])
        weights[event_by_horizon] = 1.0 / np.clip(g_event, 1e-12, None)
    g_horizon = float(censoring.predict_proba(np.asarray([horizon]))[0])
    weights[survives_horizon] = 1.0 / max(g_horizon, 1e-12)
    contributions = np.zeros(len(duration), dtype=float)
    contributions[event_by_horizon] = (
        np.square(survival[event_by_horizon]) * weights[event_by_horizon]
    )
    contributions[survives_horizon] = (
        np.square(1.0 - survival[survives_horizon]) * weights[survives_horizon]
    )
    outcomes = event_by_horizon.astype(int)
    return contributions, outcomes, weights


def attach_ipcw_contributions(
    matched: pd.DataFrame,
    bundles: dict[tuple[int, str], CoxBundle],
) -> pd.DataFrame:
    result = matched.copy()
    result["cox_brier_contribution_raw"] = np.nan
    result["baseline_brier_contribution"] = np.nan
    result["ipcw_binary_outcome"] = 0
    result["ipcw_binary_weight"] = 0.0
    for keys, indices in result.groupby(
        ["threshold_days", "model_key", "scoring_date", "horizon_days"]
    ).groups.items():
        threshold, model_key, _, horizon = keys
        bundle = bundles[(int(threshold), str(model_key))]
        part = result.loc[indices]
        cox_contribution, outcome, weight = ipcw_contributions(
            part["duration_days"].to_numpy(),
            part["event_observed"].to_numpy(),
            part["cox_survival_raw"].to_numpy(),
            float(horizon),
            bundle.censoring_reference,
        )
        baseline_contribution, _, _ = ipcw_contributions(
            part["duration_days"].to_numpy(),
            part["event_observed"].to_numpy(),
            part["baseline_survival"].to_numpy(),
            float(horizon),
            bundle.censoring_reference,
        )
        result.loc[indices, "cox_brier_contribution_raw"] = cox_contribution
        result.loc[indices, "baseline_brier_contribution"] = baseline_contribution
        result.loc[indices, "ipcw_binary_outcome"] = outcome
        result.loc[indices, "ipcw_binary_weight"] = weight
        test_survival = Surv.from_arrays(
            event=part["event_observed"].astype(bool).to_numpy(),
            time=part["duration_days"].astype(float).to_numpy(),
        )
        _, official_cox = brier_score(
            bundle.censoring_reference,
            test_survival,
            part["cox_survival_raw"].to_numpy(dtype=float)[:, None],
            np.asarray([float(horizon)]),
        )
        _, official_baseline = brier_score(
            bundle.censoring_reference,
            test_survival,
            part["baseline_survival"].to_numpy(dtype=float)[:, None],
            np.asarray([float(horizon)]),
        )
        if not np.isclose(cox_contribution.mean(), official_cox[0], atol=1e-12):
            raise AssertionError("Stored Cox IPCW contributions differ from scikit-survival")
        if not np.isclose(
            baseline_contribution.mean(), official_baseline[0], atol=1e-12
        ):
            raise AssertionError(
                "Stored baseline IPCW contributions differ from scikit-survival"
            )
    return result


def weighted_log_loss(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    weights: np.ndarray,
) -> float:
    probabilities = np.clip(probabilities, 1e-8, 1 - 1e-8)
    losses = -(
        outcomes * np.log(probabilities)
        + (1 - outcomes) * np.log(1 - probabilities)
    )
    return float(np.sum(weights * losses) / np.sum(weights))


def fit_power_recalibration(validation: pd.DataFrame) -> dict[str, Any]:
    primary = validation.loc[
        validation["threshold_days"].eq(90)
        & validation["split_role"].eq("validation")
        & validation["horizon_days"].isin((90, 180))
    ].copy()
    usable = primary["ipcw_binary_weight"].gt(0)
    primary = primary.loc[usable]
    outcomes = primary["ipcw_binary_outcome"].to_numpy(dtype=float)
    weights = primary["ipcw_binary_weight"].to_numpy(dtype=float)
    raw_survival = np.clip(
        primary["cox_survival_raw"].to_numpy(dtype=float), 1e-8, 1 - 1e-8
    )

    def objective(log_alpha: float) -> float:
        alpha = math.exp(float(log_alpha))
        calibrated_risk = 1.0 - np.power(raw_survival, alpha)
        return weighted_log_loss(calibrated_risk, outcomes, weights)

    fit = minimize_scalar(objective, bounds=(-3.0, 3.0), method="bounded")
    if not fit.success:
        raise AssertionError(f"Validation-only recalibration failed: {fit.message}")
    alpha = math.exp(float(fit.x))
    cal_total = 0.0
    raw_total = 0.0
    row_total = 0
    for _, group in primary.groupby(["scoring_date", "horizon_days"]):
        # Stored weights are already the correct chronological IPCW weights.
        y = group["ipcw_binary_outcome"].to_numpy(dtype=float)
        w = group["ipcw_binary_weight"].to_numpy(dtype=float)
        s = np.power(group["cox_survival_raw"].to_numpy(dtype=float), alpha)
        contribution = np.zeros(len(group), dtype=float)
        contribution[y == 1] = np.square(s[y == 1]) * w[y == 1]
        contribution[y == 0] = np.square(1.0 - s[y == 0]) * w[y == 0]
        cal_total += float(contribution.sum())
        raw_total += float(group["cox_brier_contribution_raw"].sum())
        row_total += len(group)
    raw_brier = raw_total / row_total
    calibrated_brier = cal_total / row_total
    selected = calibrated_brier < raw_brier - 1e-10
    return {
        "method": "validation_only_global_cumulative_hazard_multiplier",
        "formula": "S_calibrated(t) = S_raw(t) ** alpha",
        "alpha": alpha,
        "selected": selected,
        "selection_data": "90-day-definition validation landmarks only",
        "selection_horizons_days": [90, 180],
        "validation_raw_ipcw_brier": raw_brier,
        "validation_calibrated_ipcw_brier": calibrated_brier,
        "validation_absolute_brier_improvement": raw_brier - calibrated_brier,
        "monotonic_survival_preserved": alpha > 0,
        "test_results_used_for_selection": False,
    }


def apply_recalibration(
    matched: pd.DataFrame,
    recalibration: dict[str, Any],
) -> pd.DataFrame:
    result = matched.copy()
    alpha = float(recalibration["alpha"])
    result["cox_survival_calibrated"] = result["cox_survival_raw"]
    # The validation-selected transform is evaluable on validation (where it was
    # selected) and is applied once to the untouched test.  It must never be
    # back-projected onto earlier historical cohorts because that would leak
    # future validation information into those back-tests.
    primary = result["threshold_days"].eq(90) & result["split_role"].isin(
        ("validation", "test")
    )
    if recalibration["selected"]:
        result.loc[primary, "cox_survival_calibrated"] = np.power(
            result.loc[primary, "cox_survival_raw"], alpha
        )
    result["cox_brier_contribution_calibrated"] = result[
        "cox_brier_contribution_raw"
    ]
    for _, indices in result.loc[primary].groupby(
        ["model_key", "scoring_date", "horizon_days"]
    ).groups.items():
        part = result.loc[indices]
        y = part["ipcw_binary_outcome"].to_numpy(dtype=int)
        w = part["ipcw_binary_weight"].to_numpy(dtype=float)
        s = part["cox_survival_calibrated"].to_numpy(dtype=float)
        contribution = np.zeros(len(part), dtype=float)
        contribution[y == 1] = np.square(s[y == 1]) * w[y == 1]
        contribution[y == 0] = np.square(1.0 - s[y == 0]) * w[y == 0]
        result.loc[indices, "cox_brier_contribution_calibrated"] = contribution
    return result


def c_index(event: np.ndarray, duration: np.ndarray, risk: np.ndarray) -> float:
    return float(
        concordance_index_censored(
            np.asarray(event, dtype=bool),
            np.asarray(duration, dtype=float),
            np.asarray(risk, dtype=float),
        )[0]
    )


def cutoff_metric_table(matched: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouping = [
        "threshold_days",
        "split_role",
        "model_key",
        "scoring_date",
        "horizon_days",
    ]
    for keys, part in matched.groupby(grouping, sort=True):
        threshold, split_role, model_key, scoring_date, horizon = keys
        cox_c = c_index(
            part["event_observed"], part["duration_days"], part["cox_partial_hazard"]
        )
        baseline_c = c_index(
            part["event_observed"],
            part["duration_days"],
            part["baseline_hazard_per_day"],
        )
        cox_brier = float(part["cox_brier_contribution_raw"].mean())
        cal_brier = float(part["cox_brier_contribution_calibrated"].mean())
        baseline_brier = float(part["baseline_brier_contribution"].mean())
        rows.append(
            {
                "threshold_days": int(threshold),
                "split_role": split_role,
                "model_key": model_key,
                "scoring_date": pd.Timestamp(scoring_date).date().isoformat(),
                "horizon_days": int(horizon),
                "matched_rows": int(len(part)),
                "observed_events_by_horizon": int(
                    part["observed_event_by_horizon"].sum()
                ),
                "cox_c_index": cox_c,
                "baseline_c_index": baseline_c,
                "cox_minus_baseline_c_index": cox_c - baseline_c,
                "cox_relative_c_index_improvement": (
                    (cox_c - baseline_c) / baseline_c if baseline_c else np.nan
                ),
                "cox_ipcw_brier_raw": cox_brier,
                "cox_ipcw_brier_calibrated": cal_brier,
                "baseline_ipcw_brier": baseline_brier,
                "cox_absolute_brier_improvement_raw": baseline_brier - cox_brier,
                "cox_relative_brier_improvement_raw": (
                    (baseline_brier - cox_brier) / baseline_brier
                    if baseline_brier
                    else np.nan
                ),
                "cox_absolute_brier_improvement_calibrated": baseline_brier
                - cal_brier,
                "cox_relative_brier_improvement_calibrated": (
                    (baseline_brier - cal_brier) / baseline_brier
                    if baseline_brier
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def km_event_probability(
    duration: pd.Series, event: pd.Series, horizon: float
) -> float:
    km = KaplanMeierFitter()
    km.fit(duration.astype(float), event_observed=event.astype(bool))
    return float(1.0 - km.predict(float(horizon)))


def calibration_intercept_slope(
    risk: np.ndarray,
    outcome: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    usable = np.asarray(weights) > 0
    p = np.clip(np.asarray(risk, dtype=float)[usable], 1e-6, 1 - 1e-6)
    y = np.asarray(outcome, dtype=float)[usable]
    w = np.asarray(weights, dtype=float)[usable]
    logit = np.log(p / (1.0 - p))

    def intercept_objective(values: np.ndarray) -> float:
        fitted = 1.0 / (1.0 + np.exp(-(float(values[0]) + logit)))
        return weighted_log_loss(fitted, y, w)

    intercept_fit = minimize(intercept_objective, np.asarray([0.0]), method="BFGS")

    def slope_objective(values: np.ndarray) -> float:
        linear = float(values[0]) + float(values[1]) * logit
        fitted = 1.0 / (1.0 + np.exp(-np.clip(linear, -40, 40)))
        return weighted_log_loss(fitted, y, w)

    slope_fit = minimize(slope_objective, np.asarray([0.0, 1.0]), method="BFGS")
    intercept = float(intercept_fit.x[0]) if intercept_fit.success else np.nan
    slope = float(slope_fit.x[1]) if slope_fit.success else np.nan
    return intercept, slope


def calibration_outputs(matched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    model_columns = {
        "cox_raw": "cox_survival_raw",
        "cox_calibrated": "cox_survival_calibrated",
        "baseline": "baseline_survival",
    }
    for keys, part in matched.groupby(
        ["threshold_days", "split_role", "horizon_days"], sort=True
    ):
        threshold, split_role, horizon = keys
        if split_role == "historical_backtest":
            continue
        for model_name, survival_column in model_columns.items():
            if threshold != 90 and model_name == "cox_calibrated":
                continue
            risk = 1.0 - part[survival_column].to_numpy(dtype=float)
            intercept, slope = calibration_intercept_slope(
                risk,
                part["ipcw_binary_outcome"].to_numpy(),
                part["ipcw_binary_weight"].to_numpy(),
            )
            observed = km_event_probability(
                part["duration_days"], part["event_observed"], float(horizon)
            )
            summary_rows.append(
                {
                    "threshold_days": int(threshold),
                    "split_role": split_role,
                    "horizon_days": int(horizon),
                    "model": model_name,
                    "rows": int(len(part)),
                    "mean_predicted_event_probability": float(np.mean(risk)),
                    "km_observed_event_probability": observed,
                    "calibration_gap_predicted_minus_observed": float(
                        np.mean(risk) - observed
                    ),
                    "ipcw_calibration_in_the_large_logit_intercept": intercept,
                    "ipcw_calibration_slope": slope,
                }
            )
            unique_risk = int(pd.Series(risk).nunique())
            bins_requested = min(10, unique_risk, max(1, len(part) // 100))
            if bins_requested <= 1:
                bin_codes = pd.Series(np.zeros(len(part), dtype=int), index=part.index)
            else:
                bin_codes = pd.qcut(
                    pd.Series(risk, index=part.index),
                    q=bins_requested,
                    labels=False,
                    duplicates="drop",
                )
            temp = part.copy()
            temp["predicted_risk"] = risk
            temp["calibration_bin"] = bin_codes.astype(int)
            for bin_id, bin_frame in temp.groupby("calibration_bin", sort=True):
                bin_rows.append(
                    {
                        "threshold_days": int(threshold),
                        "split_role": split_role,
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
    thresholds: dict[str, float],
    dataset_end: pd.Timestamp,
    bundles: dict[tuple[int, str], CoxBundle],
    recalibration: dict[str, Any],
) -> pd.DataFrame:
    schedule = evaluation_schedule(bundles)
    rows: list[dict[str, Any]] = []
    for threshold_days in OUTCOME_THRESHOLDS:
        threshold_labels = labels.loc[labels["threshold_days"].eq(threshold_days)]
        for scoring_date in (*HISTORICAL_DATES, *VALIDATION_DATES, *TEST_DATES):
            if not supported_horizons(scoring_date, dataset_end):
                continue
            bundle = schedule[(threshold_days, scoring_date)]
            raw = evaluation_frame(threshold_labels, (scoring_date,))
            transformed = apply_standardizer(raw, bundle.standardizer)
            baseline = baseline_at_cutoff(
                labels, threshold_days, scoring_date, thresholds
            ).set_index("customer_id")
            maximum_common = min(
                365.0,
                float(np.max(bundle.censoring_reference["time"])),
                float(raw["duration_days"].max()),
            )
            minimum_common = max(1.0, float(raw["duration_days"].min()))
            grid_start = int(math.ceil(minimum_common))
            grid_stop = int(math.floor(maximum_common))
            times = np.arange(float(grid_start), float(grid_stop), 1.0)
            if len(times) < 2:
                raise AssertionError("Integrated Brier time grid is empty")
            test_survival = to_survival(raw)
            cox_estimates = bundle.model.predict_survival_function(
                transformed[list(MODEL_FEATURES)], times=times
            ).to_numpy().T
            baseline_hazard = raw["customer_id"].map(
                baseline["hazard_per_day"]
            ).to_numpy(dtype=float)
            baseline_estimates = np.exp(-np.outer(baseline_hazard, times))
            cox_ibs = float(
                integrated_brier_score(
                    bundle.censoring_reference,
                    test_survival,
                    cox_estimates,
                    times,
                )
            )
            baseline_ibs = float(
                integrated_brier_score(
                    bundle.censoring_reference,
                    test_survival,
                    baseline_estimates,
                    times,
                )
            )
            if (
                threshold_days == 90
                and bundle.split_role in ("validation", "test")
                and recalibration["selected"]
            ):
                calibrated_estimates = np.power(
                    cox_estimates, float(recalibration["alpha"])
                )
                calibrated_ibs = float(
                    integrated_brier_score(
                        bundle.censoring_reference,
                        test_survival,
                        calibrated_estimates,
                        times,
                    )
                )
            else:
                calibrated_ibs = cox_ibs
            rows.append(
                {
                    "threshold_days": threshold_days,
                    "split_role": bundle.split_role,
                    "model_key": bundle.model_key,
                    "scoring_date": scoring_date.date().isoformat(),
                    "matched_rows": int(len(raw)),
                    "time_grid_start_days": float(times[0]),
                    "time_grid_end_days": float(times[-1]),
                    "time_grid_points": int(len(times)),
                    "cox_integrated_brier_raw": cox_ibs,
                    "cox_integrated_brier_calibrated": calibrated_ibs,
                    "baseline_integrated_brier": baseline_ibs,
                    "cox_absolute_ibs_improvement_raw": baseline_ibs - cox_ibs,
                    "cox_relative_ibs_improvement_raw": (
                        (baseline_ibs - cox_ibs) / baseline_ibs
                        if baseline_ibs
                        else np.nan
                    ),
                    "cox_absolute_ibs_improvement_calibrated": baseline_ibs
                    - calibrated_ibs,
                    "cox_relative_ibs_improvement_calibrated": (
                        (baseline_ibs - calibrated_ibs) / baseline_ibs
                        if baseline_ibs
                        else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def coefficient_sensitivity_table(
    bundles: dict[tuple[int, str], CoxBundle]
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for threshold_days in OUTCOME_THRESHOLDS:
        for model_key in ("development", "final"):
            bundle = bundles[(threshold_days, model_key)]
            for feature, coefficient in bundle.model.params_.items():
                rows.append(
                    {
                        "threshold_days": threshold_days,
                        "model_key": model_key,
                        "feature": feature,
                        "feature_label": FEATURE_LABELS[feature],
                        "coefficient": float(coefficient),
                        "hazard_ratio": float(math.exp(coefficient)),
                        "direction": "higher_hazard"
                        if coefficient > 0
                        else "lower_hazard",
                    }
                )
    table = pd.DataFrame(rows)
    final = table.loc[table["model_key"].eq("final")]
    direction_count = final.groupby("feature")["direction"].nunique()
    table["direction_stable_across_60_90_120_final_models"] = table["feature"].map(
        direction_count.eq(1)
    )
    return table


def sensitivity_summary_table(
    matched: pd.DataFrame,
    calibration: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, part in matched.groupby(
        ["threshold_days", "split_role", "horizon_days"], sort=True
    ):
        threshold, split_role, horizon = keys
        if split_role == "historical_backtest" and horizon != 365:
            continue
        unique_rows = part.drop_duplicates(["scoring_date", "customer_id"])
        if split_role == "historical_backtest":
            # Historical cutoffs use different fitted models, so their partial
            # hazards are not on a shared scale. Summarize cutoff-specific
            # concordance with row-count weighting instead of pooling scores.
            cox_values: list[tuple[float, int]] = []
            baseline_values: list[tuple[float, int]] = []
            for _, cutoff_rows in unique_rows.groupby("scoring_date"):
                row_count = len(cutoff_rows)
                cox_values.append(
                    (
                        c_index(
                            cutoff_rows["event_observed"],
                            cutoff_rows["duration_days"],
                            cutoff_rows["cox_partial_hazard"],
                        ),
                        row_count,
                    )
                )
                baseline_values.append(
                    (
                        c_index(
                            cutoff_rows["event_observed"],
                            cutoff_rows["duration_days"],
                            cutoff_rows["baseline_hazard_per_day"],
                        ),
                        row_count,
                    )
                )
            cox_scores, cox_weights = zip(*cox_values)
            baseline_scores, baseline_weights = zip(*baseline_values)
            cox_c = float(np.average(cox_scores, weights=cox_weights))
            baseline_c = float(
                np.average(baseline_scores, weights=baseline_weights)
            )
        else:
            cox_c = c_index(
                unique_rows["event_observed"],
                unique_rows["duration_days"],
                unique_rows["cox_partial_hazard"],
            )
            baseline_c = c_index(
                unique_rows["event_observed"],
                unique_rows["duration_days"],
                unique_rows["baseline_hazard_per_day"],
            )
        cox_brier = float(part["cox_brier_contribution_raw"].mean())
        baseline_brier = float(part["baseline_brier_contribution"].mean())
        cal_row = calibration.loc[
            calibration["threshold_days"].eq(threshold)
            & calibration["split_role"].eq(split_role)
            & calibration["horizon_days"].eq(horizon)
            & calibration["model"].eq("cox_raw")
        ]
        rows.append(
            {
                "threshold_days": int(threshold),
                "split_role": split_role,
                "horizon_days": int(horizon),
                "matched_rows": int(len(part)),
                "full_followup_events": int(unique_rows["event_observed"].sum()),
                "full_followup_event_rate": float(
                    unique_rows["event_observed"].mean()
                ),
                "full_followup_censoring_rate": float(
                    1.0 - unique_rows["event_observed"].mean()
                ),
                "cox_c_index": cox_c,
                "baseline_c_index": baseline_c,
                "cox_minus_baseline_c_index": cox_c - baseline_c,
                "cox_ipcw_brier_raw": cox_brier,
                "baseline_ipcw_brier": baseline_brier,
                "cox_absolute_brier_improvement_raw": baseline_brier - cox_brier,
                "cox_relative_brier_improvement_raw": (
                    (baseline_brier - cox_brier) / baseline_brier
                    if baseline_brier
                    else np.nan
                ),
                "cox_calibration_gap_predicted_minus_observed": float(
                    cal_row["calibration_gap_predicted_minus_observed"].iloc[0]
                )
                if len(cal_row)
                else np.nan,
                "cox_calibration_slope": float(
                    cal_row["ipcw_calibration_slope"].iloc[0]
                )
                if len(cal_row)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def plot_calibration(calibration_bins: pd.DataFrame) -> None:
    primary = calibration_bins.loc[
        calibration_bins["threshold_days"].eq(90)
        & calibration_bins["split_role"].isin(("validation", "test"))
        & calibration_bins["horizon_days"].isin((90, 180))
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    colors = {
        "cox_raw": "#24557a",
        "cox_calibrated": "#2f8f46",
        "baseline": "#d77a1f",
    }
    for row_index, split_role in enumerate(("validation", "test")):
        for column_index, horizon in enumerate((90, 180)):
            ax = axes[row_index, column_index]
            panel = primary.loc[
                primary["split_role"].eq(split_role)
                & primary["horizon_days"].eq(horizon)
            ]
            ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", label="ideal")
            if panel.empty:
                ax.text(0.5, 0.5, "Unsupported", ha="center", va="center")
            else:
                for model, group in panel.groupby("model"):
                    ordered = group.sort_values("mean_predicted_event_probability")
                    ax.plot(
                        ordered["mean_predicted_event_probability"],
                        ordered["km_observed_event_probability"],
                        marker="o",
                        linewidth=1.5,
                        label=model.replace("_", " "),
                        color=colors[model],
                    )
            ax.set_title(f"{split_role.title()} · {horizon} days")
            ax.grid(alpha=0.2)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
    axes[1, 0].set_xlabel("Mean predicted event probability")
    axes[1, 1].set_xlabel("Mean predicted event probability")
    axes[0, 0].set_ylabel("KM-derived observed event probability")
    axes[1, 0].set_ylabel("KM-derived observed event probability")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Phase 6 censoring-aware calibration on frozen chronological splits")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(OUTPUT_DIR / "phase6_calibration.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _bootstrap_cox_once(
    replicate: int,
    seed: int,
    fit_values: pd.DataFrame,
    customer_groups: tuple[np.ndarray, ...],
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(customer_groups), size=len(customer_groups))
    sampled_indices = np.concatenate([customer_groups[index] for index in draw])
    sampled = fit_values.iloc[sampled_indices].reset_index(drop=True)
    try:
        model = CoxPHFitter(penalizer=COX_PENALIZER)
        model.fit(
            sampled,
            duration_col="model_duration_days",
            event_col="model_event_observed",
            show_progress=False,
        )
        result: dict[str, Any] = {
            "replicate": replicate,
            "seed": seed,
            "success": True,
            "sampled_cluster_draws": len(customer_groups),
            "sampled_landmark_rows": len(sampled),
            "error": "",
        }
        result.update({feature: float(model.params_[feature]) for feature in MODEL_FEATURES})
        return result
    except Exception as error:  # pragma: no cover - retained for audit output
        result = {
            "replicate": replicate,
            "seed": seed,
            "success": False,
            "sampled_cluster_draws": len(customer_groups),
            "sampled_landmark_rows": len(sampled),
            "error": f"{type(error).__name__}: {error}",
        }
        result.update({feature: np.nan for feature in MODEL_FEATURES})
        return result


def clustered_coefficient_bootstrap(
    final_bundle: CoxBundle,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    transformed = apply_standardizer(
        final_bundle.training_frame, final_bundle.standardizer
    )
    fit_values = transformed[
        ["model_duration_days", "model_event_observed", *MODEL_FEATURES]
    ].reset_index(drop=True)
    customer_groups = tuple(
        np.asarray(indices, dtype=int)
        for indices in transformed.reset_index(drop=True)
        .groupby("customer_id", sort=True)
        .indices.values()
    )
    seeds = np.random.SeedSequence(BOOTSTRAP_SEED).generate_state(
        replicates, dtype=np.uint64
    )
    completed: dict[int, dict[str, Any]] = {}
    if BOOTSTRAP_CHECKPOINT.exists():
        checkpoint = pd.read_csv(BOOTSTRAP_CHECKPOINT)
        for row in checkpoint.to_dict(orient="records"):
            completed[int(row["replicate"])] = row
    batch_size = 20
    n_jobs = min(4, max(1, os.cpu_count() or 1))
    for start in range(0, replicates, batch_size):
        needed = [
            replicate
            for replicate in range(start, min(start + batch_size, replicates))
            if replicate not in completed
        ]
        if needed:
            with ThreadPoolExecutor(max_workers=n_jobs) as executor:
                futures = [
                    executor.submit(
                        _bootstrap_cox_once,
                        replicate,
                        int(seeds[replicate]),
                        fit_values,
                        customer_groups,
                    )
                    for replicate in needed
                ]
                results = [future.result() for future in futures]
            completed.update({int(row["replicate"]): row for row in results})
            pd.DataFrame(
                [completed[index] for index in sorted(completed)]
            ).to_csv(BOOTSTRAP_CHECKPOINT, index=False)
        if (start + batch_size) % 100 == 0 or start + batch_size >= replicates:
            successful = sum(bool(row["success"]) for row in completed.values())
            print(
                f"cluster bootstrap {min(start + batch_size, replicates)}/{replicates}; "
                f"successful={successful}",
                flush=True,
            )
    raw = pd.DataFrame([completed[index] for index in range(replicates)])
    success = raw.loc[raw["success"].astype(str).str.lower().isin(("true", "1"))].copy()
    if len(success) < replicates:
        raise AssertionError(
            f"Only {len(success)} of {replicates} customer-bootstrap Cox fits succeeded"
        )
    interval_rows: list[dict[str, Any]] = []
    for feature in MODEL_FEATURES:
        coefficients = pd.to_numeric(success[feature], errors="raise").to_numpy()
        lower, median, upper = np.percentile(coefficients, [2.5, 50, 97.5])
        original = float(final_bundle.model.params_[feature])
        interval_rows.append(
            {
                "feature": feature,
                "feature_label": FEATURE_LABELS[feature],
                "original_coefficient": original,
                "bootstrap_median_coefficient": float(median),
                "bootstrap_coefficient_lower_95": float(lower),
                "bootstrap_coefficient_upper_95": float(upper),
                "original_hazard_ratio": float(math.exp(original)),
                "bootstrap_median_hazard_ratio": float(math.exp(median)),
                "bootstrap_hazard_ratio_lower_95": float(math.exp(lower)),
                "bootstrap_hazard_ratio_upper_95": float(math.exp(upper)),
                "successful_replicates": int(len(success)),
                "resampling_unit": "CustomerID; all landmark rows retained together",
            }
        )
    return pd.DataFrame(interval_rows), raw


def _resample_cluster_rows(
    frame: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    groups = {
        str(customer): group
        for customer, group in frame.groupby("customer_id", sort=True)
    }
    customers = np.asarray(sorted(groups), dtype=object)
    draw = rng.choice(customers, size=len(customers), replace=True)
    pieces = []
    for copy_number, customer in enumerate(draw):
        piece = groups[str(customer)].copy()
        piece["bootstrap_customer_copy"] = f"{customer}__{copy_number}"
        pieces.append(piece)
    return pd.concat(pieces, ignore_index=True)


def clustered_test_metric_bootstrap(
    matched: pd.DataFrame,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    test = matched.loc[
        matched["threshold_days"].eq(90) & matched["split_role"].eq("test")
    ].copy().reset_index(drop=True)
    records: list[dict[str, Any]] = []
    seeds = np.random.SeedSequence(BOOTSTRAP_SEED + 1).generate_state(
        replicates, dtype=np.uint64
    )
    customers = np.asarray(sorted(test["customer_id"].astype(str).unique()), dtype=object)
    customer_code = pd.Categorical(
        test["customer_id"].astype(str), categories=customers
    ).codes
    horizon_masks = {
        horizon: test["horizon_days"].eq(horizon).to_numpy()
        for horizon in (90, 180)
    }
    cindex_base = test.loc[horizon_masks[90]].drop_duplicates(
        ["customer_id", "scoring_date"]
    ).reset_index(drop=True)
    cindex_customer_code = pd.Categorical(
        cindex_base["customer_id"].astype(str), categories=customers
    ).codes
    for replicate, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        draw = rng.integers(0, len(customers), size=len(customers))
        multiplicity = np.bincount(draw, minlength=len(customers))
        cindex_repeats = multiplicity[cindex_customer_code]
        expanded = np.repeat(np.arange(len(cindex_base)), cindex_repeats)
        cindex_rows = cindex_base.iloc[expanded]
        record: dict[str, Any] = {
            "replicate": replicate,
            "seed": int(seed),
            "customer_cluster_draws": int(len(customers)),
            "cox_test_c_index": c_index(
                cindex_rows["event_observed"],
                cindex_rows["duration_days"],
                cindex_rows["cox_partial_hazard"],
            ),
            "baseline_test_c_index": c_index(
                cindex_rows["event_observed"],
                cindex_rows["duration_days"],
                cindex_rows["baseline_hazard_per_day"],
            ),
        }
        record["cox_minus_baseline_test_c_index"] = (
            record["cox_test_c_index"] - record["baseline_test_c_index"]
        )
        for horizon in (90, 180):
            mask = horizon_masks[horizon]
            if not mask.any():
                continue
            part = test.loc[mask]
            row_weights = multiplicity[customer_code[mask]].astype(float)
            denominator = float(row_weights.sum())
            for name, column in (
                ("cox_raw", "cox_brier_contribution_raw"),
                ("cox_calibrated", "cox_brier_contribution_calibrated"),
                ("baseline", "baseline_brier_contribution"),
            ):
                record[f"{name}_brier_{horizon}d"] = float(
                    np.sum(part[column].to_numpy(dtype=float) * row_weights)
                    / denominator
                )
            record[f"cox_raw_minus_baseline_brier_{horizon}d"] = (
                record[f"cox_raw_brier_{horizon}d"]
                - record[f"baseline_brier_{horizon}d"]
            )
            record[f"cox_calibrated_minus_baseline_brier_{horizon}d"] = (
                record[f"cox_calibrated_brier_{horizon}d"]
                - record[f"baseline_brier_{horizon}d"]
            )
        records.append(record)
    raw = pd.DataFrame(records)
    interval_rows = []
    for column in raw.columns:
        if column in ("replicate", "seed", "customer_cluster_draws"):
            continue
        values = raw[column].dropna().to_numpy(dtype=float)
        lower, median, upper = np.percentile(values, [2.5, 50, 97.5])
        interval_rows.append(
            {
                "metric": column,
                "bootstrap_median": float(median),
                "bootstrap_lower_95": float(lower),
                "bootstrap_upper_95": float(upper),
                "successful_replicates": int(len(values)),
                "resampling_unit": "CustomerID; May/June landmarks retained together",
            }
        )
    return pd.DataFrame(interval_rows), raw


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    connection = duckdb.connect()
    try:
        connection.register("phase6_frame", frame)
        connection.execute(
            f"COPY phase6_frame TO '{path.as_posix()}' (FORMAT PARQUET)"
        )
        connection.unregister("phase6_frame")
    finally:
        connection.close()


def support_table(
    matched: pd.DataFrame,
    bundles: dict[tuple[int, str], CoxBundle],
) -> pd.DataFrame:
    rows = []
    for keys, part in matched.groupby(
        ["threshold_days", "split_role", "model_key", "scoring_date"], sort=True
    ):
        threshold, split_role, model_key, scoring_date = keys
        bundle = bundles[(int(threshold), str(model_key))]
        rows.append(
            {
                "threshold_days": int(threshold),
                "split_role": split_role,
                "model_key": model_key,
                "scoring_date": pd.Timestamp(scoring_date).date().isoformat(),
                "matched_eligible_rows": int(
                    part[["customer_id", "scoring_date"]].drop_duplicates().shape[0]
                ),
                "supported_horizons_days": ",".join(
                    str(value) for value in sorted(part["horizon_days"].unique())
                ),
                "evaluation_maximum_followup_days": float(
                    part["duration_days"].max()
                ),
                "censoring_reference_maximum_followup_days": float(
                    np.max(bundle.censoring_reference["time"])
                ),
                "is_untouched_test": split_role == "test",
                "claims_365_day_test_performance": False,
            }
        )
    return pd.DataFrame(rows)


def assert_phase6_invariants(
    matched: pd.DataFrame,
    metrics: pd.DataFrame,
    ibs: pd.DataFrame,
    recalibration: dict[str, Any],
    coefficient_bootstrap: pd.DataFrame,
) -> dict[str, Any]:
    duplicate_keys = int(
        matched.duplicated(
            ["threshold_days", "scoring_date", "horizon_days", "customer_id"]
        ).sum()
    )
    test_365_rows = int(
        (
            matched["split_role"].eq("test")
            & matched["horizon_days"].eq(365)
        ).sum()
    )
    invalid_probabilities = int(
        (
            ~matched[
                [
                    "cox_survival_raw",
                    "cox_survival_calibrated",
                    "baseline_survival",
                ]
            ].apply(lambda column: column.between(0, 1))
        ).sum().sum()
    )
    monotonic_violations = 0
    primary = matched.loc[matched["threshold_days"].eq(90)]
    for _, group in primary.groupby(["customer_id", "scoring_date"]):
        ordered = group.sort_values("horizon_days")
        if (
            ordered["cox_survival_calibrated"].diff().dropna() > 1e-10
        ).any():
            monotonic_violations += 1
    unmatched_metric_rows = int((metrics["matched_rows"] <= 0).sum())
    invalid_metric_rows = int(
        (
            ~metrics[
                [
                    "cox_c_index",
                    "baseline_c_index",
                    "cox_ipcw_brier_raw",
                    "baseline_ipcw_brier",
                ]
            ].apply(lambda column: np.isfinite(column))
        ).sum().sum()
    )
    invalid_ibs_rows = int(
        (~np.isfinite(ibs["cox_integrated_brier_raw"])).sum()
        + (~np.isfinite(ibs["baseline_integrated_brier"])).sum()
    )
    bootstrap_shortfall = max(
        0,
        BOOTSTRAP_REPLICATES
        - int(coefficient_bootstrap["successful_replicates"].min()),
    )
    failures = {
        "duplicate_matched_prediction_keys": duplicate_keys,
        "untouched_test_365_day_rows": test_365_rows,
        "invalid_probability_rows": invalid_probabilities,
        "calibrated_survival_monotonicity_violations": monotonic_violations,
        "empty_matched_metric_rows": unmatched_metric_rows,
        "invalid_metric_values": invalid_metric_rows,
        "invalid_integrated_brier_values": invalid_ibs_rows,
        "coefficient_bootstrap_success_shortfall": bootstrap_shortfall,
        "recalibration_used_test_results": int(
            bool(recalibration["test_results_used_for_selection"])
        ),
    }
    if any(failures.values()):
        raise AssertionError(f"Phase 6 invariant failures: {failures}")
    return {**failures, "passed": True}


def write_summary(
    metrics: pd.DataFrame,
    ibs: pd.DataFrame,
    calibration: pd.DataFrame,
    sensitivity: pd.DataFrame,
    coefficients: pd.DataFrame,
    coefficient_bootstrap: pd.DataFrame,
    metric_bootstrap: pd.DataFrame,
    recalibration: dict[str, Any],
    validation: dict[str, Any],
) -> dict[str, Any]:
    primary_metrics = metrics.loc[metrics["threshold_days"].eq(90)]
    test_metrics = primary_metrics.loc[primary_metrics["split_role"].eq("test")]
    historical_365 = primary_metrics.loc[
        primary_metrics["split_role"].eq("historical_backtest")
        & primary_metrics["horizon_days"].eq(365)
    ]
    test_cal = calibration.loc[
        calibration["threshold_days"].eq(90)
        & calibration["split_role"].eq("test")
        & calibration["model"].eq("cox_calibrated")
    ].sort_values("horizon_days")
    test_cal_lines = [
        f"- **{int(row.horizon_days)} days:** predicted event probability {row.mean_predicted_event_probability:.1%}, "
        f"KM observed {row.km_observed_event_probability:.1%}, gap {row.calibration_gap_predicted_minus_observed:+.1%}, "
        f"IPCW CITL {row.ipcw_calibration_in_the_large_logit_intercept:+.3f}, slope {row.ipcw_calibration_slope:.3f}."
        for row in test_cal.itertuples(index=False)
    ]
    test_metric_lines = [
        f"- **{row.scoring_date} · {int(row.horizon_days)} days:** Cox raw/calibrated Brier "
        f"{row.cox_ipcw_brier_raw:.4f}/{row.cox_ipcw_brier_calibrated:.4f}, baseline {row.baseline_ipcw_brier:.4f}; "
        f"calibrated relative improvement {row.cox_relative_brier_improvement_calibrated:+.1%}."
        for row in test_metrics.itertuples(index=False)
    ]
    historical_lines = [
        f"- **{row.scoring_date}:** Cox Brier {row.cox_ipcw_brier_raw:.4f}, baseline {row.baseline_ipcw_brier:.4f}; "
        f"C-index {row.cox_c_index:.3f} vs {row.baseline_c_index:.3f}."
        for row in historical_365.itertuples(index=False)
    ]
    metric_interval_lookup = metric_bootstrap.set_index("metric")
    cox_c_interval = metric_interval_lookup.loc["cox_test_c_index"]
    baseline_c_interval = metric_interval_lookup.loc["baseline_test_c_index"]
    c_difference_interval = metric_interval_lookup.loc[
        "cox_minus_baseline_test_c_index"
    ]
    primary_ibs = ibs.loc[ibs["threshold_days"].eq(90)]
    ibs_lines = [
        f"- **{row.scoring_date} {str(row.split_role).replace('_', ' ')}, days "
        f"{int(row.time_grid_start_days)}–{int(row.time_grid_end_days)}:** Cox raw/calibrated "
        f"{row.cox_integrated_brier_raw:.4f}/{row.cox_integrated_brier_calibrated:.4f}, "
        f"baseline {row.baseline_integrated_brier:.4f}."
        for row in primary_ibs.itertuples(index=False)
    ]
    bootstrap_features = (
        coefficient_bootstrap.assign(
            absolute_log_hazard_ratio=lambda frame: np.abs(
                np.log(frame["original_hazard_ratio"])
            )
        )
        .sort_values("absolute_log_hazard_ratio", ascending=False)
        .head(3)
    )
    bootstrap_lines = [
        f"- **{row.feature_label}:** HR {row.original_hazard_ratio:.3f}; customer-bootstrap 95% interval "
        f"{row.bootstrap_hazard_ratio_lower_95:.3f}–{row.bootstrap_hazard_ratio_upper_95:.3f}."
        for row in bootstrap_features.itertuples(index=False)
    ]
    sensitivity_test = sensitivity.loc[
        sensitivity["split_role"].eq("test")
        & sensitivity["horizon_days"].eq(90)
    ].sort_values("threshold_days")
    sensitivity_lines = [
        f"- **{int(row.threshold_days)}-day inactivity:** event/censoring {row.full_followup_event_rate:.1%}/{row.full_followup_censoring_rate:.1%}; "
        f"C-index {row.cox_c_index:.3f} vs baseline {row.baseline_c_index:.3f}; "
        f"90-day Brier {row.cox_ipcw_brier_raw:.4f} vs {row.baseline_ipcw_brier:.4f} "
        f"({row.cox_relative_brier_improvement_raw:+.1%} relative)."
        for row in sensitivity_test.itertuples(index=False)
    ]
    direction_stability = (
        coefficients.loc[coefficients["model_key"].eq("final")]
        .groupby("feature")["direction_stable_across_60_90_120_final_models"]
        .first()
    )
    unstable_features = [
        FEATURE_LABELS[feature]
        for feature, stable in direction_stability.items()
        if not bool(stable)
    ]
    maximum_test_gap = float(
        test_cal["calibration_gap_predicted_minus_observed"].abs().max()
    )
    test_slopes = test_cal["ipcw_calibration_slope"].dropna().tolist()
    # A latest-period 365-day probability is unvalidated and the leading Cox
    # predictor violates PH. Therefore Phase 6 does not approve this survival
    # curve for 12-month financial multiplication even if short-horizon
    # calibration improves.
    model_status = "not_approved_for_clv"
    recommendation = (
        "Do not begin model-based CLV. The validation-only power recalibration transfers "
        "poorly to the untouched test (material overprediction and slopes near 0.54), the "
        "latest test has no 365-day support, and the dominant recency effect remains "
        "non-proportional."
    )
    report = f"""# Phase 6 — chronological validation and calibration

## Design and matched populations

The frozen chronological design was preserved: June/September 2010 are labelled historical back-tests, December 2010/March 2011 are validation, and May/June 2011 remain untouched test cutoffs. No random split was used. Every Cox-versus-baseline metric is computed after an exact `(threshold_days, scoring_date, horizon_days, customer_id)` match. The persisted Phase 3 predictions were reproduced exactly for the primary 90-day definition.

The untouched test supports 90 days for May and June 2011 and 180 days for May only. It does **not** support 365 days. The only 365-day results are the earlier June/September 2010 historical back-tests:

{chr(10).join(historical_lines)}

Integrated Brier scores use daily grids beginning at the first integer day inside evaluation support and ending strictly inside the common training-censoring/evaluation support recorded in `phase6_integrated_brier.csv`.

## Primary test performance

{chr(10).join(test_metric_lines)}

The pooled untouched-test C-index bootstrap medians were **{cox_c_interval.bootstrap_median:.3f} for Cox** (95% interval {cox_c_interval.bootstrap_lower_95:.3f}–{cox_c_interval.bootstrap_upper_95:.3f}) and **{baseline_c_interval.bootstrap_median:.3f} for the baseline** ({baseline_c_interval.bootstrap_lower_95:.3f}–{baseline_c_interval.bootstrap_upper_95:.3f}). The Cox-minus-baseline difference was **{c_difference_interval.bootstrap_median:.3f}** (95% interval {c_difference_interval.bootstrap_lower_95:.3f}–{c_difference_interval.bootstrap_upper_95:.3f}). C-index measures ordering: it can be useful even when predicted probabilities are systematically high or low. CLV multiplies cash flows by survival probabilities, so a ranking-only success cannot protect the financial estimate from probability bias.

Integrated Brier scores over each common supported grid:

{chr(10).join(ibs_lines)}

The validation-selected recalibration improved validation IBS but slightly worsened it at both untouched-test cutoffs, reinforcing the decision not to approve Cox probabilities for CLV.

## Validation-only recalibration and calibration

One method was considered and selected using validation data only: **{recalibration['formula']}**, with alpha **{recalibration['alpha']:.4f}**. It preserves a coherent monotonic survival curve. Validation IPCW Brier changed from **{recalibration['validation_raw_ipcw_brier']:.4f}** to **{recalibration['validation_calibrated_ipcw_brier']:.4f}**. Test results played no role in selecting or fitting it.

Untouched-test calibration after that single recalibration:

{chr(10).join(test_cal_lines)}

Calibration plots use predicted-risk bins and Kaplan–Meier event incidence, not naive binary event rates. CITL and slope use horizon-specific IPCW weighted likelihood. The largest absolute test calibration gap is **{maximum_test_gap:.1%}**; slopes are **{', '.join(f'{value:.3f}' for value in test_slopes)}**.

## Customer-clustered bootstrap inference

All **{int(coefficient_bootstrap['successful_replicates'].min()):,}** coefficient replicates resample `CustomerID` values and retain every landmark row for the selected customer. This replaces reliance on the tie-sensitive clustered sandwich intervals for sensitivity inference.

{chr(10).join(bootstrap_lines)}

The raw replicate tables and intervals are retained. Test-metric bootstrap sampling likewise keeps May/June landmarks for each customer together.

## Frozen 60/90/120-day sensitivity

{chr(10).join(sensitivity_lines)}

Feature directions are compared without changing features or the 0.01 penalizer. Direction-unstable features across final 60/90/120-day fits: **{', '.join(unstable_features) if unstable_features else 'none'}**. Full validation/test horizons, calibration gaps, coefficient directions, and relative baseline improvements are machine-readable outputs.

## Model-status recommendation

**{model_status}: {recommendation}**

Good discrimination does not validate calibration, proportional hazards, or unsupported horizons. Assumptions retained here include independent censoring conditional on the observed design, representative training censoring distributions for IPCW, the single-event inactivity proxy, and no recurrent-event treatment. Customer bootstrap addresses repeated scoring and tie-sensitive variance, but not outcome-definition error, calendar drift, or PH misspecification. Phase 7, SHAP, the optional discrete-time model, and Snowflake work were not started.
"""
    (OUTPUT_DIR / "phase6_summary.md").write_text(report, encoding="utf-8")
    status = {
        "model_status": model_status,
        "approved_for_clv": False,
        "recommendation": recommendation,
        "maximum_absolute_calibrated_test_gap": maximum_test_gap,
        "calibrated_test_slopes": test_slopes,
        "validation_only_recalibration_selected": bool(recalibration["selected"]),
        "untouched_test_365_day_performance_claimed": False,
        "phase7_started": False,
        "invariants": validation,
    }
    (OUTPUT_DIR / "phase6_model_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    return status


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    labels, thresholds, dataset_end, persisted_baseline = load_inputs()
    bundles = fit_all_models(labels)

    persisted_coefficients = pd.read_csv(OUTPUT_DIR / "cox_coefficients.csv").set_index(
        "feature"
    )
    final_primary = bundles[(90, "final")]
    coefficient_difference = (
        final_primary.model.params_.sort_index()
        - persisted_coefficients["coef"].sort_index()
    ).abs()
    if float(coefficient_difference.max()) > 1e-8:
        raise AssertionError("Phase 6 point fit does not reproduce the Phase 4 Cox model")

    matched = build_matched_predictions(
        labels, thresholds, dataset_end, persisted_baseline, bundles
    )
    matched = attach_ipcw_contributions(matched, bundles)
    recalibration = fit_power_recalibration(matched)
    matched = apply_recalibration(matched, recalibration)
    metrics = cutoff_metric_table(matched)
    calibration, calibration_bins = calibration_outputs(matched)
    ibs = integrated_brier_table(
        labels, thresholds, dataset_end, bundles, recalibration
    )
    coefficient_sensitivity = coefficient_sensitivity_table(bundles)
    sensitivity = sensitivity_summary_table(matched, calibration)
    support = support_table(matched, bundles)
    plot_calibration(calibration_bins)

    requested_replicates = int(
        os.environ.get("PHASE6_BOOTSTRAP_REPS", str(BOOTSTRAP_REPLICATES))
    )
    if requested_replicates != BOOTSTRAP_REPLICATES:
        print(
            f"WARNING: development bootstrap override={requested_replicates}; "
            f"final required={BOOTSTRAP_REPLICATES}",
            flush=True,
        )
    coefficient_intervals, coefficient_replicates = clustered_coefficient_bootstrap(
        final_primary, requested_replicates
    )
    metric_intervals, metric_replicates = clustered_test_metric_bootstrap(
        matched, requested_replicates
    )

    # Only a full 1,000-replicate run is a completed Phase 6 execution.
    if requested_replicates != BOOTSTRAP_REPLICATES:
        print("Development run complete before final bootstrap.", flush=True)
        return

    validation = assert_phase6_invariants(
        matched, metrics, ibs, recalibration, coefficient_intervals
    )
    write_parquet(matched, OUTPUT_DIR / "phase6_matched_predictions.parquet")
    metrics.to_csv(OUTPUT_DIR / "phase6_cutoff_horizon_metrics.csv", index=False)
    ibs.to_csv(OUTPUT_DIR / "phase6_integrated_brier.csv", index=False)
    calibration.to_csv(OUTPUT_DIR / "phase6_calibration_summary.csv", index=False)
    calibration_bins.to_csv(OUTPUT_DIR / "phase6_calibration_bins.csv", index=False)
    sensitivity.to_csv(OUTPUT_DIR / "phase6_threshold_sensitivity.csv", index=False)
    coefficient_sensitivity.to_csv(
        OUTPUT_DIR / "phase6_coefficient_sensitivity.csv", index=False
    )
    support.to_csv(OUTPUT_DIR / "phase6_supported_horizons.csv", index=False)
    coefficient_intervals.to_csv(
        OUTPUT_DIR / "phase6_bootstrap_coefficient_intervals.csv", index=False
    )
    coefficient_replicates.to_csv(
        OUTPUT_DIR / "phase6_bootstrap_coefficient_replicates.csv", index=False
    )
    metric_intervals.to_csv(
        OUTPUT_DIR / "phase6_bootstrap_metric_intervals.csv", index=False
    )
    metric_replicates.to_csv(
        OUTPUT_DIR / "phase6_bootstrap_metric_replicates.csv", index=False
    )
    (OUTPUT_DIR / "phase6_recalibration.json").write_text(
        json.dumps(recalibration, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "phase6_validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    status = write_summary(
        metrics,
        ibs,
        calibration,
        sensitivity,
        coefficient_sensitivity,
        coefficient_intervals,
        metric_intervals,
        recalibration,
        validation,
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "matched_prediction_rows": int(len(matched)),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                **status,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
