"""Phase 4 boundary and tie audit over the frozen Cox-model inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.phase4 import (
    DATABASE,
    DEVELOPMENT_OUTCOME_CUTOFF,
    FINAL_OUTCOME_CUTOFF,
    OUTPUT_DIR,
    TRAIN_DATES,
    VALIDATION_DATES,
    load_labels,
    truncate_training_outcomes,
)


ROOT = Path(__file__).resolve().parents[1]


def audit_training_panel(
    name: str,
    frame: pd.DataFrame,
    exclusive_boundary: pd.Timestamp,
    next_scoring_cutoff: str,
) -> dict[str, Any]:
    events = frame.loc[frame["model_event_observed"].eq(1)].copy()
    duration_counts = events["model_duration_days"].value_counts(dropna=False)
    tied_groups = duration_counts.loc[duration_counts > 1]
    event_at_or_after = int(events["event_time"].ge(exclusive_boundary).sum())
    endpoint_after = int(frame["model_endpoint"].gt(exclusive_boundary).sum())

    # An observed event must be strictly before the availability boundary.
    # Administrative censoring may occur exactly at the boundary, but no row
    # may use follow-up after it.
    assert event_at_or_after == 0, (
        f"{name}: observed training events must be strictly before "
        f"{exclusive_boundary.isoformat()}"
    )
    assert endpoint_after == 0, (
        f"{name}: a training endpoint exceeds {exclusive_boundary.isoformat()}"
    )
    assert events["event_time"].lt(exclusive_boundary).all()
    assert frame["model_endpoint"].le(exclusive_boundary).all()

    event_count = int(len(events))
    events_in_tied_groups = int(tied_groups.sum())
    return {
        "training_panel": name,
        "next_scoring_cutoff": next_scoring_cutoff,
        "exclusive_model_availability_boundary": exclusive_boundary.isoformat(),
        "training_rows": int(len(frame)),
        "observed_events": event_count,
        "administratively_censored_at_boundary": int(
            frame["model_endpoint"].eq(exclusive_boundary).sum()
        ),
        "maximum_observed_event_timestamp": events["event_time"].max().isoformat(),
        "maximum_training_endpoint": frame["model_endpoint"].max().isoformat(),
        "observed_event_at_or_after_exclusive_boundary_rows": event_at_or_after,
        "training_endpoint_after_boundary_rows": endpoint_after,
        "unique_event_durations": int(len(duration_counts)),
        "tied_duration_groups": int(len(tied_groups)),
        "events_in_tied_duration_groups": events_in_tied_groups,
        "events_in_tied_duration_groups_percentage": (
            events_in_tied_groups / event_count if event_count else 0.0
        ),
        "maximum_tie_multiplicity": int(duration_counts.max()) if event_count else 0,
    }


def write_phase6_registry() -> None:
    registry = """# Registered Phase 6 customer-bootstrap inference

This registration does not change or refit the Phase 4 model.

Phase 6 must estimate uncertainty by resampling unique `CustomerID` values with replacement. Every landmark row belonging to a selected customer must travel together; landmark rows must never be sampled independently. Repeated selections of the same customer must receive distinct bootstrap-copy cluster identifiers.

For each bootstrap replicate, keep the Phase 4 feature set, transformations, 90-day outcome, chronological final-training window, exclusive `2011-06-01` outcome boundary, fixed original training standardization, and L2 penalizer of 0.01 unchanged. Refit the Cox model and report 95% percentile intervals for coefficients and hazard ratios, the number of successful/failed fits, and convergence diagnostics. Use at least 1,000 successful replicates and a recorded random seed. These intervals are a sensitivity analysis for the tie limitation in lifelines' clustered sandwich variance; they do not resolve proportional-hazards violations or provide calibration.
"""
    (OUTPUT_DIR / "phase6_customer_bootstrap_registry.md").write_text(
        registry, encoding="utf-8"
    )


def main() -> None:
    required = (
        OUTPUT_DIR / "cox_coefficients.csv",
        OUTPUT_DIR / "cox_performance.csv",
        OUTPUT_DIR / "cox_ph_assumption_test.csv",
        OUTPUT_DIR / "phase4_validation.json",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Run Phase 4 first; missing outputs: {missing}")

    connection = duckdb.connect(str(DATABASE))
    try:
        labels, _ = load_labels(connection)
    finally:
        connection.close()

    development = truncate_training_outcomes(
        labels, TRAIN_DATES, DEVELOPMENT_OUTCOME_CUTOFF
    )
    final = truncate_training_outcomes(
        labels, (*TRAIN_DATES, *VALIDATION_DATES), FINAL_OUTCOME_CUTOFF
    )
    audit = pd.DataFrame(
        [
            audit_training_panel(
                "development_train",
                development,
                DEVELOPMENT_OUTCOME_CUTOFF,
                "2010-12-31 (scoring boundary 2011-01-01)",
            ),
            audit_training_panel(
                "final_train",
                final,
                FINAL_OUTCOME_CUTOFF,
                "2011-05-31 (scoring boundary 2011-06-01)",
            ),
        ]
    )
    audit.to_csv(OUTPUT_DIR / "phase4_tied_event_audit.csv", index=False)

    coefficients = pd.read_csv(required[0])
    performance = pd.read_csv(required[1])
    ph = pd.read_csv(required[2])
    final_row = audit.loc[audit["training_panel"].eq("final_train")].iloc[0]
    test_c_index = float(
        performance.loc[
            performance["model_stage"].eq("final")
            & performance["evaluation_split"].eq("test"),
            "c_index",
        ].iloc[0]
    )
    recency = coefficients.loc[
        coefficients["feature"].eq("recency_months_z")
    ].iloc[0]
    recency_ph = ph.loc[ph["feature"].eq("recency_months_z")].iloc[0]

    ties_substantial = bool(
        final_row["events_in_tied_duration_groups_percentage"] >= 0.05
    )
    interval_status = (
        "approximate because a non-trivial share of final-training events belongs to tied duration groups"
        if ties_substantial
        else "still subject to lifelines' documented clustered-sandwich tie limitation"
    )
    report = f"""# Phase 4 validation addendum

This audit recomputes Phase 4 training windows and diagnostics without tuning or refitting the Cox model.

## Exclusive outcome boundaries

The development training rule is `event_time < 2011-01-01 00:00:00`; therefore the validation cutoff `2010-12-31` has an exclusive scoring boundary at the opening instant of `2011-01-01`. The latest included event is **{audit.iloc[0]['maximum_observed_event_timestamp']}**. There are **0 observed events at or after the boundary** and **0 endpoints after it**. The **{int(audit.iloc[0]['administratively_censored_at_boundary']):,}** rows ending exactly at the boundary are administrative censoring records, not boundary-inclusive events.

The final-training rule is `event_time < 2011-06-01 00:00:00`; therefore the test cutoff `2011-05-31` has an exclusive scoring boundary at the opening instant of `2011-06-01`. The latest included event is **{final_row['maximum_observed_event_timestamp']}**. There are **0 observed events at or after the boundary** and **0 endpoints after it**. The **{int(final_row['administratively_censored_at_boundary']):,}** rows ending exactly at the boundary are administratively censored.

The audit contains executable assertions that every included event is strictly earlier than its boundary and every event/censoring endpoint is no later than the boundary. The same strict-event assertions have also been added to the main Phase 4 invariant checks for future runs.

## Tied event-duration audit

- Development training: **{int(audit.iloc[0]['unique_event_durations']):,} unique event durations** among **{int(audit.iloc[0]['observed_events']):,} events**; **{audit.iloc[0]['events_in_tied_duration_groups_percentage']:.2%}** of events belong to tied-duration groups; maximum multiplicity **{int(audit.iloc[0]['maximum_tie_multiplicity'])}**.
- Final training: **{int(final_row['unique_event_durations']):,} unique event durations** among **{int(final_row['observed_events']):,} events**; **{final_row['events_in_tied_duration_groups_percentage']:.2%}** of events belong to tied-duration groups; maximum multiplicity **{int(final_row['maximum_tie_multiplicity'])}**.

Ties are measured on Cox follow-up durations, not calendar event timestamps. Final-training ties are modest in maximum multiplicity but non-trivial in prevalence. Lifelines documents that its clustered sandwich variance may be unreliable when ties are numerous. The current customer-clustered confidence intervals are therefore **{interval_status}**. CustomerID-level bootstrap intervals are pre-registered for Phase 6; all rows for a sampled customer must remain together. No model was refit for this audit.

## Model status and interpretation

The Cox model is the **leading candidate, not the final deployable model**. Its strongest predictor, recency, has HR **{recency['exp(coef)']:.3f}** (95% clustered CI **{recency['exp(coef) lower 95%']:.3f}–{recency['exp(coef) upper 95%']:.3f}**) but materially violates proportional hazards (rank-test p={recency_ph['rank_test_p_value']:.3g}). That makes its reported HR an average effect rather than a stable effect over follow-up.

The held-out test C-index of **{test_c_index:.3f}** demonstrates ranking/discrimination only. It does **not** validate probability calibration, constant hazard ratios, or 365-day test performance. The test follow-up ends near 191.5 days; 365-day predictions remain within final-training estimation support but outside test evaluation support.
"""
    (OUTPUT_DIR / "phase4_validation_addendum.md").write_text(
        report, encoding="utf-8"
    )
    write_phase6_registry()
    summary = {
        "phase4_model_refit": False,
        "exclusive_boundaries_passed": True,
        "development_event_at_or_after_boundary_rows": int(
            audit.iloc[0]["observed_event_at_or_after_exclusive_boundary_rows"]
        ),
        "final_event_at_or_after_boundary_rows": int(
            final_row["observed_event_at_or_after_exclusive_boundary_rows"]
        ),
        "final_unique_event_durations": int(final_row["unique_event_durations"]),
        "final_events_in_tied_duration_groups_percentage": float(
            final_row["events_in_tied_duration_groups_percentage"]
        ),
        "final_maximum_tie_multiplicity": int(
            final_row["maximum_tie_multiplicity"]
        ),
        "clustered_confidence_intervals_status": interval_status,
        "customer_id_bootstrap_intervals_registered_for_phase": 6,
        "model_status": "leading_candidate_not_final_deployable",
        "test_c_index_scope": "discrimination_only",
    }
    (OUTPUT_DIR / "phase4_validation_addendum.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({"status": "passed", **summary}, indent=2))


if __name__ == "__main__":
    main()
