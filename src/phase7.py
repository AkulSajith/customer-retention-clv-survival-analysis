"""Phase 7 governance closeout for the frozen survival candidates.

This phase does not fit, tune, recalibrate, or select a model. It evaluates the
pre-registered rule-based CLV target sensitivity, records formal approval
states, explains the frozen discrete-time 90-day customer risk diagnostically,
and creates a governed research-only scoring artifact for Phase 8 review.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.preprocessing import SplineTransformer

from src.phase4 import (
    FEATURE_LABELS,
    MODEL_FEATURES,
    RAW_FEATURES,
    TEST_DATES,
    apply_standardizer,
    evaluation_frame,
    fit_standardizer,
    truncate_training_outcomes,
)
from src.phase6 import load_inputs, model_specs
from src.phase6_discrete_time import (
    INTERACTION_FEATURES,
    INTERVAL_WIDTH_DAYS,
    SPLINE_KNOTS,
    _time_values,
    build_design,
    expand_landmarks,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
DATABASE = ROOT / "work" / "online_retail.duckdb"
BASELINE_CLV_PATH = OUTPUT_DIR / "baseline_clv_predictions.parquet"
DISCRETE_MATCHED_PATH = OUTPUT_DIR / "phase6_discrete_time_matched_predictions.parquet"
DISCRETE_COEFFICIENT_PATH = OUTPUT_DIR / "phase6_discrete_time_coefficients.csv"
DISCRETE_METRIC_PATH = OUTPUT_DIR / "phase6_discrete_time_metrics.csv"
DISCRETE_IBS_PATH = OUTPUT_DIR / "phase6_discrete_time_integrated_brier.csv"
DISCRETE_CALIBRATION_PATH = OUTPUT_DIR / "phase6_discrete_time_calibration_summary.csv"
DISCRETE_BOOTSTRAP_PATH = OUTPUT_DIR / "phase6_discrete_time_bootstrap_intervals.csv"

SCORING_DATE = pd.Timestamp("2011-05-31")
MODEL_VERSION = "discrete_time_hazard_v1_frozen_20260923"
MODEL_STATUS = "NOT_APPROVED_FOR_CLV"
PROBABILITY_USE = "RESEARCH_ONLY"
SHAP_BACKGROUND_ROWS = 100
SHAP_EXPLANATION_SEED = 20260925

DISPLAY_FEATURES = {
    raw: FEATURE_LABELS[f"{raw}_z"] for raw in RAW_FEATURES
}


@dataclass
class FrozenDiscreteTimeScorer:
    """Frozen scorer reconstructed without optimizing model coefficients."""

    standardizer: dict[str, dict[str, float]]
    spline: SplineTransformer
    log_time_mean: float
    log_time_std: float
    coefficients: np.ndarray
    intercept: float
    training_landmarks: pd.DataFrame
    reconstruction_metadata: dict[str, Any]

    def _standardized_base(self, raw_features: pd.DataFrame) -> np.ndarray:
        frame = raw_features.copy()
        for feature in RAW_FEATURES:
            frame[f"{feature}_z"] = (
                frame[feature].astype(float) - self.standardizer[feature]["mean"]
            ) / self.standardizer[feature]["std"]
        return frame[list(MODEL_FEATURES)].to_numpy(dtype=float)

    def predict_survival(
        self, raw_features: pd.DataFrame, times: np.ndarray
    ) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        base = self._standardized_base(raw_features)
        maximum_interval = int(np.ceil(times.max() / INTERVAL_WIDTH_DAYS))
        landmark_index = np.repeat(np.arange(len(base)), maximum_interval)
        interval_index = np.tile(
            np.arange(1, maximum_interval + 1, dtype=int), len(base)
        )
        design = build_design(
            base,
            landmark_index,
            interval_index,
            self.spline,
            self.log_time_mean,
            self.log_time_std,
        )
        hazard = expit(design @ self.coefficients + self.intercept).reshape(
            len(base), maximum_interval
        )
        log_interval_survival = np.log1p(-np.clip(hazard, 1e-12, 1 - 1e-12))
        cumulative = np.cumsum(log_interval_survival, axis=1)
        survival = np.ones((len(base), len(times)), dtype=float)
        for position, time in enumerate(times):
            full = int(np.floor(time / INTERVAL_WIDTH_DAYS + 1e-12))
            remainder = time - full * INTERVAL_WIDTH_DAYS
            log_survival = np.zeros(len(base), dtype=float)
            if full:
                log_survival += cumulative[:, full - 1]
            if remainder > 1e-10:
                log_survival += (
                    remainder / INTERVAL_WIDTH_DAYS
                ) * log_interval_survival[:, full]
            survival[:, position] = np.exp(log_survival)
        return np.clip(survival, 0.0, 1.0)

    def predict_90d_risk(self, values: np.ndarray | pd.DataFrame) -> np.ndarray:
        if isinstance(values, pd.DataFrame):
            frame = values.loc[:, RAW_FEATURES]
        else:
            frame = pd.DataFrame(values, columns=RAW_FEATURES)
        return 1.0 - self.predict_survival(frame, np.asarray([90.0]))[:, 0]


def read_parquet(path: Path, where: str | None = None) -> pd.DataFrame:
    connection = duckdb.connect()
    try:
        query = f"SELECT * FROM read_parquet('{path.as_posix()}')"
        if where:
            query += f" WHERE {where}"
        return connection.execute(query).fetchdf()
    finally:
        connection.close()


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    connection = duckdb.connect()
    try:
        connection.register("phase7_frame", frame)
        connection.execute(
            f"COPY phase7_frame TO '{path.as_posix()}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    finally:
        connection.close()


def build_clv_sensitivity() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]
]:
    predictions = read_parquet(BASELINE_CLV_PATH)
    for column in (
        "scoring_date",
        "scoring_boundary",
        "event_time",
        "first_purchase_cohort",
    ):
        predictions[column] = pd.to_datetime(predictions[column])
    predictions["customer_id"] = predictions["customer_id"].astype("string")
    query_frame = predictions[
        [
            "customer_id",
            "scoring_date",
            "scoring_boundary",
            "event_observed",
            "event_time",
        ]
    ].copy()
    query_frame["future_end_exclusive"] = query_frame[
        "scoring_boundary"
    ] + pd.DateOffset(months=12)
    connection = duckdb.connect(str(DATABASE), read_only=True)
    try:
        connection.register("clv_landmarks", query_frame)
        realized = connection.execute(
            """
            SELECT
                c.customer_id,
                c.scoring_date,
                COALESCE(SUM(
                    CASE
                        WHEN t.has_financial_values
                         AND t.invoice_date >= c.scoring_boundary
                         AND t.invoice_date < c.future_end_exclusive
                        THEN t.line_value ELSE 0
                    END
                ), 0) AS primary_realized_12m_net_revenue,
                COALESCE(SUM(
                    CASE
                        WHEN t.has_financial_values
                         AND t.invoice_date >= c.scoring_boundary
                         AND t.invoice_date < CASE
                             WHEN c.event_observed
                              AND c.event_time IS NOT NULL
                              AND c.event_time < c.future_end_exclusive
                             THEN c.event_time
                             ELSE c.future_end_exclusive
                         END
                        THEN t.line_value ELSE 0
                    END
                ), 0) AS spell_consistent_realized_12m_net_revenue
            FROM clv_landmarks c
            LEFT JOIN clean_transactions t
              ON t.customer_id = c.customer_id
            GROUP BY c.customer_id, c.scoring_date
            """
        ).fetchdf()
    finally:
        connection.close()
    realized["customer_id"] = realized["customer_id"].astype("string")
    realized["scoring_date"] = pd.to_datetime(realized["scoring_date"])
    sensitivity = predictions.merge(
        realized,
        on=["customer_id", "scoring_date"],
        how="left",
        validate="one_to_one",
    )
    primary_difference = (
        sensitivity["primary_realized_12m_net_revenue"]
        - sensitivity["realized_12m_net_revenue"]
    ).abs()
    maximum_primary_difference = float(primary_difference.max())
    if maximum_primary_difference > 1e-8:
        raise AssertionError(
            "Transaction-level primary revenue does not reproduce Phase 3: "
            f"max difference={maximum_primary_difference}"
        )
    sensitivity["post_inactivity_revenue_removed"] = (
        sensitivity["primary_realized_12m_net_revenue"]
        - sensitivity["spell_consistent_realized_12m_net_revenue"]
    )

    def metric_row(
        group: pd.DataFrame, target_name: str, target_column: str, scope: str, key: str
    ) -> dict[str, Any]:
        actual = group[target_column].to_numpy(dtype=float)
        predicted = group["predicted_clv_12m"].to_numpy(dtype=float)
        error = predicted - actual
        denominator = float(np.abs(actual).sum())
        return {
            "target_definition": target_name,
            "scope": scope,
            "group": key,
            "rows": int(len(group)),
            "mean_predicted_rule_clv_12m": float(predicted.mean()),
            "mean_realized_12m_net_revenue": float(actual.mean()),
            "total_realized_12m_net_revenue": float(actual.sum()),
            "mae": float(np.abs(error).mean()),
            "wape": float(np.abs(error).sum() / denominator)
            if denominator
            else np.nan,
            "wape_denominator_sum_absolute_actual": denominator,
            "mean_bias_predicted_minus_actual": float(error.mean()),
        }

    metric_rows: list[dict[str, Any]] = []
    targets = {
        "primary_all_realized_revenue": "primary_realized_12m_net_revenue",
        "spell_consistent_until_first_90d_inactivity": (
            "spell_consistent_realized_12m_net_revenue"
        ),
    }
    for target_name, target_column in targets.items():
        metric_rows.append(
            metric_row(
                sensitivity,
                target_name,
                target_column,
                "overall",
                "all_supported_cutoffs",
            )
        )
        for cutoff, group in sensitivity.groupby("scoring_date"):
            metric_rows.append(
                metric_row(
                    group,
                    target_name,
                    target_column,
                    "scoring_cutoff",
                    pd.Timestamp(cutoff).date().isoformat(),
                )
            )
        for segment, group in sensitivity.groupby("baseline_segment"):
            metric_rows.append(
                metric_row(
                    group, target_name, target_column, "segment", str(segment)
                )
            )
        for cohort, group in sensitivity.groupby("first_purchase_cohort"):
            metric_rows.append(
                metric_row(
                    group,
                    target_name,
                    target_column,
                    "first_purchase_cohort",
                    pd.Timestamp(cohort).date().isoformat(),
                )
            )
        for reactivated, group in sensitivity.groupby("reactivated_after_event"):
            metric_rows.append(
                metric_row(
                    group,
                    target_name,
                    target_column,
                    "reactivation_status",
                    (
                        "reactivated_after_first_inactivity"
                        if bool(reactivated)
                        else "no_recorded_reactivation"
                    ),
                )
            )
    metrics = pd.DataFrame(metric_rows)

    effect_rows: list[dict[str, Any]] = []
    groupings: list[tuple[str, str, pd.DataFrame]] = [
        ("overall", "all_supported_cutoffs", sensitivity)
    ]
    groupings.extend(
        (
            "scoring_cutoff",
            pd.Timestamp(key).date().isoformat(),
            group,
        )
        for key, group in sensitivity.groupby("scoring_date")
    )
    groupings.extend(
        ("segment", str(key), group)
        for key, group in sensitivity.groupby("baseline_segment")
    )
    groupings.extend(
        (
            "first_purchase_cohort",
            pd.Timestamp(key).date().isoformat(),
            group,
        )
        for key, group in sensitivity.groupby("first_purchase_cohort")
    )
    groupings.extend(
        (
            "reactivation_status",
            (
                "reactivated_after_first_inactivity"
                if bool(key)
                else "no_recorded_reactivation"
            ),
            group,
        )
        for key, group in sensitivity.groupby("reactivated_after_event")
    )
    for scope, key, group in groupings:
        primary = metrics.loc[
            metrics["target_definition"].eq("primary_all_realized_revenue")
            & metrics["scope"].eq(scope)
            & metrics["group"].eq(key)
        ].iloc[0]
        spell = metrics.loc[
            metrics["target_definition"].eq(
                "spell_consistent_until_first_90d_inactivity"
            )
            & metrics["scope"].eq(scope)
            & metrics["group"].eq(key)
        ].iloc[0]
        removed = float(group["post_inactivity_revenue_removed"].sum())
        primary_total = float(group["primary_realized_12m_net_revenue"].sum())
        effect_rows.append(
            {
                "scope": scope,
                "group": key,
                "rows": int(len(group)),
                "primary_total_realized_revenue": primary_total,
                "spell_consistent_total_realized_revenue": float(
                    group["spell_consistent_realized_12m_net_revenue"].sum()
                ),
                "post_inactivity_revenue_removed": removed,
                "percentage_of_primary_revenue_removed": (
                    removed / primary_total if primary_total else np.nan
                ),
                "mae_change_spell_minus_primary": float(spell["mae"] - primary["mae"]),
                "wape_change_spell_minus_primary": float(
                    spell["wape"] - primary["wape"]
                ),
                "bias_change_spell_minus_primary": float(
                    spell["mean_bias_predicted_minus_actual"]
                    - primary["mean_bias_predicted_minus_actual"]
                ),
            }
        )
    effects = pd.DataFrame(effect_rows)
    overall_effect = effects.loc[effects["scope"].eq("overall")].iloc[0]
    registry = {
        "baseline_refit": False,
        "new_revenue_model": False,
        "prediction_rows": int(len(sensitivity)),
        "maximum_primary_target_reproduction_difference": maximum_primary_difference,
        "total_primary_realized_revenue": float(
            overall_effect["primary_total_realized_revenue"]
        ),
        "total_spell_consistent_realized_revenue": float(
            overall_effect["spell_consistent_total_realized_revenue"]
        ),
        "post_inactivity_revenue_removed": float(
            overall_effect["post_inactivity_revenue_removed"]
        ),
        "percentage_of_primary_revenue_removed": float(
            overall_effect["percentage_of_primary_revenue_removed"]
        ),
        "reactivated_rows": int(sensitivity["reactivated_after_event"].sum()),
        "post_inactivity_revenue_removed_for_reactivated_rows": float(
            sensitivity.loc[
                sensitivity["reactivated_after_event"],
                "post_inactivity_revenue_removed",
            ].sum()
        ),
        "post_inactivity_revenue_removed_for_nonreactivated_rows": float(
            sensitivity.loc[
                ~sensitivity["reactivated_after_event"],
                "post_inactivity_revenue_removed",
            ].sum()
        ),
        "rows_with_nonzero_post_inactivity_revenue": int(
            sensitivity["post_inactivity_revenue_removed"].abs().gt(1e-12).sum()
        ),
    }
    return sensitivity, metrics, effects, registry


def reconstruct_frozen_scorer(
    labels: pd.DataFrame,
) -> FrozenDiscreteTimeScorer:
    final_spec = next(spec for spec in model_specs() if spec["model_key"] == "final")
    training = truncate_training_outcomes(
        labels, final_spec["training_dates"], final_spec["outcome_cutoff"]
    )
    standardizer = fit_standardizer(training)
    transformed = apply_standardizer(training, standardizer)
    landmark_index, interval_index, outcome, _, _ = expand_landmarks(transformed)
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
    base = transformed[list(MODEL_FEATURES)].to_numpy(dtype=float)
    design = build_design(
        base,
        landmark_index,
        interval_index,
        spline,
        log_time_mean,
        log_time_std,
    )
    stored = pd.read_csv(DISCRETE_COEFFICIENT_PATH)
    expected_names = [
        *MODEL_FEATURES,
        *(f"baseline_time_spline_{index + 1}" for index in range(spline.n_features_out_)),
        *(f"{feature}_x_log_time_z" for feature in INTERACTION_FEATURES),
    ]
    if stored["term"].tolist() != expected_names:
        raise AssertionError("Stored frozen coefficient order differs from design")
    coefficients = stored["coefficient_log_odds_of_interval_event"].to_numpy(
        dtype=float
    )
    linear_without_intercept = design @ coefficients

    def intercept_score(intercept: float) -> float:
        return float(np.sum(expit(linear_without_intercept + intercept) - outcome))

    score_equation_intercept = float(
        brentq(intercept_score, -50.0, 50.0, xtol=1e-13)
    )
    # The original Phase 6 coefficient export omitted sklearn's unpenalized
    # scalar intercept. Recover it algebraically from one persisted frozen
    # probability identity—not from an outcome, metric, or calibration target.
    # This restores the already-produced scorer; it does not optimize or alter it.
    persisted = read_parquet(
        DISCRETE_MATCHED_PATH,
        "split_role = 'test' AND scoring_date = TIMESTAMP '2011-05-31'",
    )
    persisted["customer_id"] = persisted["customer_id"].astype("string")
    persisted["scoring_date"] = pd.to_datetime(persisted["scoring_date"])
    evaluation = evaluation_frame(labels, (SCORING_DATE,)).sort_values("customer_id")
    evaluation_transformed = apply_standardizer(evaluation, standardizer)
    evaluation_base = evaluation_transformed[list(MODEL_FEATURES)].to_numpy(dtype=float)
    first_design = build_design(
        evaluation_base,
        np.zeros(3, dtype=int),
        np.arange(1, 4, dtype=int),
        spline,
        log_time_mean,
        log_time_std,
    )
    first_customer = str(evaluation.iloc[0]["customer_id"])
    target_survival = float(
        persisted.loc[
            persisted["customer_id"].eq(first_customer)
            & persisted["horizon_days"].eq(90),
            "discrete_time_survival",
        ].iloc[0]
    )

    def frozen_probability_identity(intercept_value: float) -> float:
        hazard = expit(first_design @ coefficients + intercept_value)
        return float(np.prod(1.0 - hazard) - target_survival)

    intercept = float(
        brentq(frozen_probability_identity, -50.0, 50.0, xtol=1e-14)
    )
    gradient_at_solution = abs(intercept_score(intercept))
    scorer = FrozenDiscreteTimeScorer(
        standardizer=standardizer,
        spline=spline,
        log_time_mean=log_time_mean,
        log_time_std=log_time_std,
        coefficients=coefficients,
        intercept=intercept,
        training_landmarks=training,
        reconstruction_metadata={
            "classifier_refit": False,
            "coefficient_source": DISCRETE_COEFFICIENT_PATH.name,
            "intercept_recovery": (
                "Algebraic recovery from one persisted frozen 90-day probability; "
                "no outcome or performance target used"
            ),
            "training_score_equation_intercept": score_equation_intercept,
            "recovered_intercept_minus_score_equation_intercept": intercept
            - score_equation_intercept,
            "absolute_training_intercept_score_at_recovered_value": gradient_at_solution,
            "interval_width_days": INTERVAL_WIDTH_DAYS,
        },
    )
    predicted = scorer.predict_survival(
        evaluation[list(RAW_FEATURES)], np.asarray([90.0, 180.0])
    )
    verification = evaluation[["customer_id"]].copy()
    verification["reconstructed_90"] = predicted[:, 0]
    verification["reconstructed_180"] = predicted[:, 1]
    wide = persisted.pivot(
        index="customer_id", columns="horizon_days", values="discrete_time_survival"
    ).reset_index()
    check = verification.merge(wide, on="customer_id", validate="one_to_one")
    maximum_difference = max(
        float((check["reconstructed_90"] - check[90]).abs().max()),
        float((check["reconstructed_180"] - check[180]).abs().max()),
    )
    scorer.reconstruction_metadata[
        "maximum_survival_difference_from_persisted_scores"
    ] = maximum_difference
    if maximum_difference > 1e-10:
        raise AssertionError(
            "Frozen scorer reconstruction differs from persisted probabilities: "
            f"{maximum_difference}"
        )
    return scorer


def build_approval_table() -> pd.DataFrame:
    bootstrap = pd.read_csv(DISCRETE_BOOTSTRAP_PATH).set_index("metric")
    calibration = pd.read_csv(DISCRETE_CALIBRATION_PATH)
    calibration = calibration.loc[
        calibration["split_role"].eq("test")
        & calibration["scoring_date"].eq("pooled")
    ].set_index(["model", "horizon_days"])
    ibs = pd.read_csv(DISCRETE_IBS_PATH)
    ibs = ibs.loc[ibs["split_role"].eq("test")]

    def weighted_ibs(column: str) -> float:
        return float(
            np.average(
                ibs[column].to_numpy(dtype=float),
                weights=ibs["matched_rows"].to_numpy(dtype=float),
            )
        )

    specifications = [
        {
            "model": "phase3_rule_baseline",
            "bootstrap_prefix": "baseline",
            "calibration_model": "baseline",
            "ibs_column": "baseline_integrated_brier",
            "ph_validity": "NOT_APPLICABLE_RULE_BASELINE",
            "ranking": "BENCHMARK_ONLY",
            "probability": "NOT_APPROVED",
            "clv": "NOT_APPROVED_FINANCIAL_MODEL",
            "reason": (
                "Rule benchmark only; large CLV error and systematic bias. It is not "
                "an approved calibrated survival model."
            ),
        },
        {
            "model": "cox_raw",
            "bootstrap_prefix": "cox_raw",
            "calibration_model": "cox_raw",
            "ibs_column": "cox_integrated_brier_raw",
            "ph_validity": "FAILED_MATERIAL_RECENCY_VIOLATION",
            "ranking": "NOT_APPROVED",
            "probability": "NOT_APPROVED",
            "clv": "NOT_APPROVED_FOR_CLV",
            "reason": (
                "Material proportional-hazards violation, probability error, and no "
                "untouched-test 365-day support."
            ),
        },
        {
            "model": "cox_validation_calibrated",
            "bootstrap_prefix": "cox_calibrated",
            "calibration_model": "cox_calibrated",
            "ibs_column": "cox_integrated_brier_calibrated",
            "ph_validity": "FAILED_MATERIAL_RECENCY_VIOLATION",
            "ranking": "NOT_APPROVED",
            "probability": "NOT_APPROVED",
            "clv": "NOT_APPROVED_FOR_CLV",
            "reason": (
                "Validation-only recalibration overcorrected untouched-test risk; it "
                "does not repair proportional-hazards failure or 365-day support."
            ),
        },
        {
            "model": "discrete_time_raw",
            "bootstrap_prefix": "discrete_time",
            "calibration_model": "discrete_time",
            "ibs_column": "discrete_time_integrated_brier",
            "ph_validity": "NOT_APPLICABLE_TIME_VARYING_EFFECTS_INCLUDED",
            "ranking": "RESEARCH_ONLY_SHORT_HORIZON",
            "probability": "NOT_APPROVED_RESEARCH_ONLY",
            "clv": "NOT_APPROVED_FOR_CLV",
            "reason": (
                "Primary 90-day calibration remained weak and historical 365-day "
                "Brier was worse than the rule baseline."
            ),
        },
    ]
    rows: list[dict[str, Any]] = []
    for specification in specifications:
        prefix = specification["bootstrap_prefix"]
        c_index_metric = (
            "baseline_test_c_index"
            if prefix == "baseline"
            else "cox_raw_test_c_index"
            if prefix in ("cox_raw", "cox_calibrated")
            else "discrete_time_test_c_index"
        )
        brier_prefix = "cox_raw" if prefix == "cox_raw" else prefix
        row: dict[str, Any] = {
            "model": specification["model"],
            "c_index": float(bootstrap.loc[c_index_metric, "bootstrap_median"]),
            "c_index_lower_95": float(
                bootstrap.loc[c_index_metric, "bootstrap_lower_95"]
            ),
            "c_index_upper_95": float(
                bootstrap.loc[c_index_metric, "bootstrap_upper_95"]
            ),
            "brier_90d": float(
                bootstrap.loc[f"{brier_prefix}_brier_90d", "bootstrap_median"]
            ),
            "brier_180d": float(
                bootstrap.loc[f"{brier_prefix}_brier_180d", "bootstrap_median"]
            ),
            "integrated_brier_test_weighted_mean": weighted_ibs(
                specification["ibs_column"]
            ),
            "integrated_brier_note": (
                "Row-weighted descriptive mean of May days 1-190 and June days "
                "2-160; inspect cutoff rows before comparison."
            ),
            "proportional_hazards_validity": specification["ph_validity"],
            "untouched_test_365_day_support": False,
            "approval_for_ranking_use": specification["ranking"],
            "approval_for_probability_use": specification["probability"],
            "approval_for_clv_use": specification["clv"],
            "rejection_reason": specification["reason"],
        }
        for horizon in (90, 180):
            cal = calibration.loc[(specification["calibration_model"], horizon)]
            row[f"calibration_gap_{horizon}d"] = float(
                cal["calibration_gap_predicted_minus_observed"]
            )
            row[f"calibration_intercept_{horizon}d"] = float(
                cal["ipcw_calibration_in_the_large_logit_intercept"]
            )
            row[f"calibration_slope_{horizon}d"] = float(
                cal["ipcw_calibration_slope"]
            )
        rows.append(row)
    return pd.DataFrame(rows)


def run_shap_diagnostics(
    scorer: FrozenDiscreteTimeScorer,
    labels: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    import shap

    training = scorer.training_landmarks.loc[:, RAW_FEATURES]
    rng = np.random.default_rng(SHAP_EXPLANATION_SEED)
    background_indices = rng.choice(
        len(training), size=min(SHAP_BACKGROUND_ROWS, len(training)), replace=False
    )
    background = training.iloc[background_indices].to_numpy(dtype=float)
    test = evaluation_frame(labels, (SCORING_DATE,)).sort_values("customer_id")
    explain_frame = test.loc[:, RAW_FEATURES]

    def customer_90d_wrapper(values: np.ndarray) -> np.ndarray:
        return scorer.predict_90d_risk(values)

    feature_names = [DISPLAY_FEATURES[feature] for feature in RAW_FEATURES]
    masker = shap.maskers.Independent(background, max_samples=SHAP_BACKGROUND_ROWS)
    explainer = shap.Explainer(
        customer_90d_wrapper,
        masker,
        algorithm="permutation",
        feature_names=feature_names,
    )
    explanation = explainer(
        explain_frame.to_numpy(dtype=float),
        max_evals=2 * len(RAW_FEATURES) + 1,
        batch_size=128,
        silent=True,
    )
    predicted = scorer.predict_90d_risk(explain_frame)
    reconstructed = explanation.base_values + explanation.values.sum(axis=1)
    maximum_additivity_error = float(np.max(np.abs(reconstructed - predicted)))
    if maximum_additivity_error > 1e-6:
        raise AssertionError(
            f"SHAP probability additivity failed: {maximum_additivity_error}"
        )

    shap.summary_plot(
        explanation.values,
        explain_frame.rename(columns=DISPLAY_FEATURES),
        feature_names=feature_names,
        max_display=len(feature_names),
        show=False,
    )
    plt.title("Frozen discrete-time model: 90-day risk SHAP (research only)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "phase7_shap_global_summary.png", dpi=170, bbox_inches="tight")
    plt.close()

    representative_risk = float(np.quantile(predicted, 0.75))
    individual_position = int(np.argmin(np.abs(predicted - representative_risk)))
    shap.plots.waterfall(explanation[individual_position], max_display=10, show=False)
    plt.title("Representative upper-quartile 90-day risk · research-only explanation")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "phase7_shap_individual_customer.png",
        dpi=170,
        bbox_inches="tight",
    )
    plt.close()

    driver_rows: list[dict[str, Any]] = []
    all_feature_rows: list[dict[str, Any]] = []
    for row_position, customer_id in enumerate(test["customer_id"].astype(str)):
        contributions = explanation.values[row_position]
        order = np.argsort(np.abs(contributions))[::-1]
        drivers: list[dict[str, Any]] = []
        for feature_position in order[:3]:
            contribution = float(contributions[feature_position])
            driver = {
                "feature": feature_names[feature_position],
                "direction": (
                    "HIGHER_90D_INACTIVITY_RISK"
                    if contribution > 0
                    else "LOWER_90D_INACTIVITY_RISK"
                    if contribution < 0
                    else "NEUTRAL"
                ),
                "magnitude": abs(contribution),
                "signed_probability_contribution": contribution,
            }
            drivers.append(driver)
        driver_rows.append(
            {
                "customer_id": customer_id,
                "scoring_date": SCORING_DATE,
                "churn_probability_90d": float(predicted[row_position]),
                "shap_base_probability": float(explanation.base_values[row_position]),
                "top_risk_drivers": json.dumps(
                    drivers, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ),
            }
        )
        for feature_position, feature_name in enumerate(feature_names):
            all_feature_rows.append(
                {
                    "customer_id": customer_id,
                    "scoring_date": SCORING_DATE,
                    "feature": feature_name,
                    "feature_value": float(
                        explain_frame.iloc[row_position, feature_position]
                    ),
                    "shap_probability_contribution": float(
                        contributions[feature_position]
                    ),
                    "direction": (
                        "HIGHER_90D_INACTIVITY_RISK"
                        if contributions[feature_position] > 0
                        else "LOWER_90D_INACTIVITY_RISK"
                        if contributions[feature_position] < 0
                        else "NEUTRAL"
                    ),
                }
            )
    drivers = pd.DataFrame(driver_rows)
    detail = pd.DataFrame(all_feature_rows)
    global_summary = (
        detail.groupby("feature", as_index=False)
        .agg(
            mean_absolute_shap_probability_contribution=(
                "shap_probability_contribution",
                lambda values: float(np.mean(np.abs(values))),
            ),
            mean_signed_shap_probability_contribution=(
                "shap_probability_contribution",
                "mean",
            ),
        )
        .sort_values("mean_absolute_shap_probability_contribution", ascending=False)
    )
    global_summary.to_csv(OUTPUT_DIR / "phase7_shap_global_importance.csv", index=False)
    detail.to_csv(OUTPUT_DIR / "phase7_shap_customer_contributions.csv", index=False)
    drivers.to_csv(OUTPUT_DIR / "phase7_top_risk_drivers.csv", index=False)
    individual = driver_rows[individual_position]
    individual["selection_rule"] = (
        "customer nearest the frozen 90-day risk 75th percentile"
    )
    (OUTPUT_DIR / "phase7_shap_individual_customer.json").write_text(
        json.dumps(individual, indent=2, default=str), encoding="utf-8"
    )
    registry = {
        "shap_version": shap.__version__,
        "explained_output": "customer-level 90-day event probability",
        "person_period_wrapper": True,
        "background_source": "frozen final-model training landmarks",
        "background_rows": int(len(background)),
        "explained_population": "untouched 2011-05-31 test customers",
        "explained_customers": int(len(test)),
        "maximum_probability_additivity_error": maximum_additivity_error,
        "diagnostic_only": True,
        "evidence_of_calibration_or_approval": False,
    }
    return drivers, global_summary, registry


def build_scoring_artifact(
    shap_drivers: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    matched = read_parquet(
        DISCRETE_MATCHED_PATH,
        "split_role = 'test' AND scoring_date = TIMESTAMP '2011-05-31' "
        "AND horizon_days IN (90, 180)",
    )
    matched["customer_id"] = matched["customer_id"].astype("string")
    matched["scoring_date"] = pd.to_datetime(matched["scoring_date"])
    probability = matched.pivot(
        index=["customer_id", "scoring_date"],
        columns="horizon_days",
        values="discrete_time_risk",
    ).reset_index()
    probability = probability.rename(
        columns={90: "churn_probability_90d", 180: "churn_probability_180d"}
    )
    scoring = probability.merge(
        shap_drivers[["customer_id", "scoring_date", "top_risk_drivers"]],
        on=["customer_id", "scoring_date"],
        how="left",
        validate="one_to_one",
    )
    scoring["churn_probability_365d"] = np.nan
    scoring["expected_remaining_lifetime_months"] = np.nan
    scoring["predicted_clv_12m"] = np.nan
    scoring["model_version"] = MODEL_VERSION
    scoring["model_status"] = MODEL_STATUS
    scoring["probability_use"] = PROBABILITY_USE
    scored_at = pd.Timestamp.now(tz="UTC").isoformat()
    scoring["scored_at_timestamp"] = scored_at
    column_order = [
        "customer_id",
        "scoring_date",
        "churn_probability_90d",
        "churn_probability_180d",
        "churn_probability_365d",
        "expected_remaining_lifetime_months",
        "predicted_clv_12m",
        "top_risk_drivers",
        "model_version",
        "model_status",
        "probability_use",
        "scored_at_timestamp",
    ]
    scoring = scoring[column_order].sort_values("customer_id").reset_index(drop=True)

    duplicate_keys = int(scoring.duplicated(["customer_id", "scoring_date"]).sum())
    invalid_populated_probabilities = int(
        (~scoring["churn_probability_90d"].between(0, 1)).sum()
        + (~scoring["churn_probability_180d"].between(0, 1)).sum()
    )
    forbidden_non_null = int(
        scoring[
            [
                "churn_probability_365d",
                "expected_remaining_lifetime_months",
                "predicted_clv_12m",
            ]
        ]
        .notna()
        .sum()
        .sum()
    )
    invalid_status = int((scoring["model_status"] != MODEL_STATUS).sum())
    invalid_use = int((scoring["probability_use"] != PROBABILITY_USE).sum())
    invalid_json = 0
    invalid_json_schema = 0
    for value in scoring["top_risk_drivers"]:
        try:
            parsed = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            invalid_json += 1
            continue
        if not isinstance(parsed, list) or not parsed:
            invalid_json_schema += 1
            continue
        for driver in parsed:
            if set(("feature", "direction", "magnitude")) - set(driver):
                invalid_json_schema += 1
                break
            if driver["direction"] not in {
                "HIGHER_90D_INACTIVITY_RISK",
                "LOWER_90D_INACTIVITY_RISK",
                "NEUTRAL",
            }:
                invalid_json_schema += 1
                break
    validation = {
        "rows": int(len(scoring)),
        "duplicate_customer_scoring_keys": duplicate_keys,
        "invalid_populated_probabilities": invalid_populated_probabilities,
        "unsupported_or_financial_non_null_values": forbidden_non_null,
        "invalid_model_status_rows": invalid_status,
        "invalid_probability_use_rows": invalid_use,
        "invalid_top_risk_driver_json_rows": invalid_json,
        "invalid_top_risk_driver_schema_rows": invalid_json_schema,
        "required_model_status": MODEL_STATUS,
        "required_probability_use": PROBABILITY_USE,
        "scored_at_timestamp": scored_at,
    }
    numeric_failures = [
        value
        for key, value in validation.items()
        if key
        not in {
            "rows",
            "required_model_status",
            "required_probability_use",
            "scored_at_timestamp",
        }
    ]
    if any(numeric_failures):
        raise AssertionError(f"Phase 7 scoring governance failed: {validation}")
    return scoring, validation


def write_report(
    clv_metrics: pd.DataFrame,
    clv_effects: pd.DataFrame,
    clv_registry: dict[str, Any],
    approval: pd.DataFrame,
    shap_registry: dict[str, Any],
    scoring_validation: dict[str, Any],
    scorer: FrozenDiscreteTimeScorer,
) -> None:
    primary = clv_metrics.loc[
        clv_metrics["target_definition"].eq("primary_all_realized_revenue")
        & clv_metrics["scope"].eq("overall")
    ].iloc[0]
    spell = clv_metrics.loc[
        clv_metrics["target_definition"].eq(
            "spell_consistent_until_first_90d_inactivity"
        )
        & clv_metrics["scope"].eq("overall")
    ].iloc[0]
    effect = clv_effects.loc[clv_effects["scope"].eq("overall")].iloc[0]
    segment_effects = clv_effects.loc[clv_effects["scope"].eq("segment")]
    most_removed_segment = segment_effects.loc[
        segment_effects["post_inactivity_revenue_removed"].idxmax()
    ]
    least_removed_segment = segment_effects.loc[
        segment_effects["post_inactivity_revenue_removed"].idxmin()
    ]
    report = f"""# Phase 7 — governance closeout

## Frozen decision

Neither Cox nor the discrete-time hazard model is approved for financial CLV. No model was fitted, tuned, recalibrated, expanded with new predictors, or otherwise changed in Phase 7. No survival-model-based CLV was calculated. The discrete-time model is retained only as a research candidate for short-horizon ranking and diagnostic explainability; its probabilities are not production-calibrated.

## Pre-registered Phase 3 rule-benchmark sensitivity

The unchanged Phase 3 predictions were evaluated against two realized-revenue targets. The primary target includes all signed 12-month net revenue, including post-inactivity reactivation. The spell-consistent target ends strictly before the first observed 90-day inactivity event.

- **Primary target:** MAE GBP {primary.mae:,.2f}; WAPE {primary.wape:.1%}; mean bias GBP {primary.mean_bias_predicted_minus_actual:+,.2f}.
- **Spell-consistent target:** MAE GBP {spell.mae:,.2f}; WAPE {spell.wape:.1%}; mean bias GBP {spell.mean_bias_predicted_minus_actual:+,.2f}.
- Spell consistency removes **GBP {effect.post_inactivity_revenue_removed:,.2f}**, or **{effect.percentage_of_primary_revenue_removed:.1%}** of primary realized revenue. MAE changes by GBP {effect.mae_change_spell_minus_primary:+,.2f}, WAPE by {effect.wape_change_spell_minus_primary:+.1%}, and mean bias by GBP {effect.bias_change_spell_minus_primary:+,.2f}.
- Of the removed revenue, **GBP {clv_registry['post_inactivity_revenue_removed_for_reactivated_rows']:,.2f}** belongs to rows with observed reactivation and **GBP {clv_registry['post_inactivity_revenue_removed_for_nonreactivated_rows']:,.2f}** to rows without a later valid purchase flag (for example, post-event returns/cancellations can still affect signed revenue).
- The largest segment-level revenue removal is `{most_removed_segment.group}` at GBP {most_removed_segment.post_inactivity_revenue_removed:,.2f}; the smallest is `{least_removed_segment.group}` at GBP {least_removed_segment.post_inactivity_revenue_removed:,.2f}.

Post-inactivity revenue makes the primary benchmark appear more conservative because the fixed trailing-six-month revenue assumption does not capture all later reactivation cash flow. Removing that revenue changes the apparent error without changing any prediction. Full segment and first-purchase-cohort results are in `phase7_clv_target_metrics.csv` and `phase7_clv_reactivation_effect.csv`. This remains evaluation of a rule-based benchmark—not approved model-based CLV.

## Formal approval state

The machine-readable approval register compares matched C-index, 90/180-day IPCW Brier, test IBS, KM/IPCW calibration statistics, PH validity, horizon support, and permitted use. The final state is unchanged: Cox raw and calibrated are `NOT_APPROVED_FOR_CLV`; discrete-time is `NOT_APPROVED_FOR_CLV`; no survival model is approved for financial CLV.

Discrimination was insufficient because a useful C-index establishes ranking, not calibrated survival probabilities. Cox materially violated proportional hazards and its validation recalibration overcorrected test risk. Discrete-time improved IBS and 180-day error but retained weak primary 90-day calibration and failed to beat the rule baseline at historical 365-day Brier.

## Diagnostic SHAP

SHAP explains the frozen customer's **90-day event probability** through a wrapper that performs the fixed three-period expansion and hazard-to-survival product. Background rows come only from frozen training landmarks; all final explanations are for the untouched 2011-05-31 customers. Maximum SHAP probability additivity error was {shap_registry['maximum_probability_additivity_error']:.2e}. The scorer was reconstructed without classifier fitting; its maximum difference from persisted frozen survival scores was {scorer.reconstruction_metadata['maximum_survival_difference_from_persisted_scores']:.2e}.

The global plot, individual high-risk example, and JSON-ready customer drivers are diagnostic only. Contribution direction means movement toward higher or lower 90-day inactivity probability relative to the SHAP background expectation. It is not evidence of calibration, causality, or model approval.

## Governed Phase 8 scoring artifact

The local versioned file contains {scoring_validation['rows']:,} unique customers for 2011-05-31. Frozen 90/180-day discrete-time candidate scores are labelled `RESEARCH_ONLY`. The unsupported 365-day probability and unapproved expected-lifetime and CLV fields are null on every row. `top_risk_drivers` is valid JSON on every row. Snowflake was not started.

## Horizons, lifecycle ambiguity, and reconsideration evidence

The untouched test supports 90 days for May/June 2011 and 180 days for May only; it does not support 365 days. Earlier 365-day back-tests require substantial model-estimation extrapolation and cannot validate current 12-month financial probabilities. Inactivity can represent genuine loss, temporary dormancy, seasonality, or a natural purchase-cycle ending. Reactivation demonstrates why a terminal inactivity spell and realized business revenue are not interchangeable.

Approval should be reconsidered only with longer and more recent follow-up, stable temporal calibration at the financial horizon, external or prospective validation, direct renewal/termination or lifecycle-state labels, explicit reactivation handling, and finance-approved margin and discount inputs. Monitoring evidence would also need to establish defensible thresholds for calibration, Brier deterioration, population drift, and purchase-cadence changes rather than inventing them here.

Phase 8 Snowflake delivery, additional models, model refitting, and survival-based CLV were not started.
"""
    (OUTPUT_DIR / "phase7_governance_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    required = [
        DATABASE,
        BASELINE_CLV_PATH,
        DISCRETE_MATCHED_PATH,
        DISCRETE_COEFFICIENT_PATH,
        DISCRETE_METRIC_PATH,
        DISCRETE_IBS_PATH,
        DISCRETE_CALIBRATION_PATH,
        DISCRETE_BOOTSTRAP_PATH,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Phase 7 inputs are missing: {missing}")
    clv_predictions, clv_metrics, clv_effects, clv_registry = build_clv_sensitivity()
    labels_all, _, _, _ = load_inputs()
    labels = labels_all.loc[labels_all["threshold_days"].eq(90)].copy()
    scorer = reconstruct_frozen_scorer(labels)
    approval = build_approval_table()
    shap_drivers, _, shap_registry = run_shap_diagnostics(scorer, labels)
    scoring, scoring_validation = build_scoring_artifact(shap_drivers)

    write_parquet(
        clv_predictions,
        OUTPUT_DIR / "phase7_clv_target_sensitivity.parquet",
    )
    clv_metrics.to_csv(OUTPUT_DIR / "phase7_clv_target_metrics.csv", index=False)
    clv_effects.to_csv(
        OUTPUT_DIR / "phase7_clv_reactivation_effect.csv", index=False
    )
    approval.to_csv(OUTPUT_DIR / "phase7_model_approval_table.csv", index=False)
    write_parquet(
        scoring,
        OUTPUT_DIR / "phase7_scoring_candidate_2011_05_31_v1.parquet",
    )
    scoring.to_csv(
        OUTPUT_DIR / "phase7_scoring_candidate_2011_05_31_v1.csv", index=False
    )
    (OUTPUT_DIR / "phase7_frozen_scorer_registry.json").write_text(
        json.dumps(
            {
                **scorer.reconstruction_metadata,
                "intercept": scorer.intercept,
                "standardizer": scorer.standardizer,
                "spline_knots": scorer.spline.bsplines_[0].t.tolist()
                if hasattr(scorer.spline, "bsplines_")
                else scorer.spline.knots_.ravel().tolist(),
                "coefficient_count": int(len(scorer.coefficients)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    validation = {
        "frozen_decision": {
            "cox_clv_status": MODEL_STATUS,
            "discrete_time_clv_status": MODEL_STATUS,
            "survival_model_approved_for_financial_clv": False,
            "model_refit": False,
            "model_tuned": False,
            "model_recalibrated": False,
            "new_model_added": False,
            "survival_model_clv_calculated": False,
            "phase8_snowflake_started": False,
        },
        "clv_sensitivity": clv_registry,
        "frozen_scorer": scorer.reconstruction_metadata,
        "shap": shap_registry,
        "scoring_artifact": scoring_validation,
        "approval_table_rows": int(len(approval)),
        "passed": True,
    }
    (OUTPUT_DIR / "phase7_validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    write_report(
        clv_metrics,
        clv_effects,
        clv_registry,
        approval,
        shap_registry,
        scoring_validation,
        scorer,
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "clv_sensitivity_rows": len(clv_predictions),
                "approval_table_rows": len(approval),
                "shap_explained_customers": shap_registry["explained_customers"],
                "scoring_rows": len(scoring),
                "final_model_status": "NO_SURVIVAL_MODEL_APPROVED_FOR_FINANCIAL_CLV",
                "phase8_snowflake_started": False,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
