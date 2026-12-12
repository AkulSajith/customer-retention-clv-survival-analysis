# Phase 8 governed Snowflake handover

## Decision and delivered data product

The frozen governance decision remains unchanged: neither Cox nor the discrete-time hazard model is approved for financial CLV, and no survival model is approved for financial CLV. Phase 8 adds no model fitting, tuning, recalibration, features, extrapolated probabilities, expected lifetime, or model-based CLV.

The deliverable is a rerunnable Snowflake ingestion package for two controlled objects. `RAW_ONLINE_RETAIL_II` preserves all 1,067,371 workbook rows, including the 34,335 repeated rows that lack a defensible line identifier proving error. Its stable ingestion key is the workbook sheet plus the 1-based Excel source-row number. `GOVERNED_CUSTOMER_SCORES` carries the frozen 1,957-customer candidate file for 2011-05-31 and uses customer, scoring date, and model version as its idempotent key. The 90- and 180-day fields contain frozen discrete-time candidate scores; they are explicitly `RESEARCH_ONLY`.

The final table locations are `<SNOWFLAKE_DATABASE>.<SNOWFLAKE_SCHEMA>.RAW_ONLINE_RETAIL_II` and `<SNOWFLAKE_DATABASE>.<SNOWFLAKE_SCHEMA>.GOVERNED_CUSTOMER_SCORES`. The actual database and schema remain user-supplied environment configuration.

## Model evidence and rejection rationale

The frozen predictor set comprises months since most recent purchase, log cumulative order frequency, signed-log cumulative net value, log average order value, log cumulative product diversity, cumulative return/cancellation rate, and signed-log recent purchase-frequency trend. The discrete-time model also contains its fixed baseline-time spline and only the predeclared time interactions for recency, frequency, and frequency trend.

On matched untouched-test rows, the discrete-time candidate ranked customers well (C-index 0.797; customer-clustered 95% interval 0.787–0.806) and had test-weighted integrated Brier score 0.1285 versus 0.1913 for the rule baseline. That did not establish financially reliable probabilities. At 90 days its pooled Brier score was 0.2021 (95% interval 0.1938–0.2108), calibration gap was -0.0718, and calibration slope was 0.558. Raw Cox had a material proportional-hazards violation; validation-only Cox recalibration overcorrected test risk. The discrete-time candidate did not improve the primary calibration gate at every supported test horizon and performed worse than the rule baseline in historical 365-day Brier checks. Discrimination measures ordering, whereas CLV needs probability accuracy across time; good ranking therefore could not authorize financial valuation.

The untouched test supports 90 days for the May and June cutoffs and 180 days for May only. It ends roughly 191.5 days after the 2011-05-31 cutoff, so it cannot validate 365-day probabilities. Earlier 365-day analyses are historical back-tests and include substantial estimation extrapolation; they do not validate a current 12-month financial curve. Accordingly, `churn_probability_365d`, `expected_remaining_lifetime_months`, and `predicted_clv_12m` are null by construction. They must not be backfilled downstream.

## Permitted use and interpretation boundary

The 90- and 180-day candidate values may be used only for research into short-horizon ranking and diagnostic explanation. They are not production-calibrated probabilities, treatment effects, causal drivers, or financial forecasts. `top_risk_drivers` is a Snowflake `VARIANT` array derived from customer-level SHAP explanations of 90-day event probability; it is diagnostic and does not change model status.

The business outcome is a 90-day inactivity proxy, not an observed voluntary-exit label. Inactivity can reflect genuine customer loss, temporary dormancy, seasonality, or a natural purchase-cycle ending. Cancellations are transaction returns/cancellations, not churn causes. Reactivation matters materially: the Phase 7 spell-consistent sensitivity removed GBP 2.905 million, or 25.28% of realized 12-month net revenue, after first inactivity. This demonstrates that an inactivity event and the end of customer value are not interchangeable.

Observed evidence ends at the supported follow-up horizons and at the available transaction fields. Assumptions begin when inactivity is interpreted as customer loss, when historical purchase behavior is projected beyond observed follow-up, or when revenue after dormancy is treated as absent. Phase 8 encodes that boundary in null fields and governance labels rather than hiding it behind extrapolation.

## Reconsideration criteria

Approval should be reconsidered only after longer and more recent follow-up supports the financial horizon; temporal calibration is stable across truly untouched cohorts; external or prospective validation succeeds; direct renewal, termination, or lifecycle-state labels distinguish voluntary exit from dormancy and lifecycle completion; reactivation is explicitly handled; and finance supplies approved margin, discount, and value definitions. Operational monitoring thresholds for calibration, Brier deterioration, population drift, and cadence change must also be agreed before deployment. Those additions would trigger a governed retraining/revalidation cycle, not an in-place reinterpretation of these research scores.

## Execution status

Local acceptance passed on the full workbook and frozen scoring file: all expected raw counts matched, repeated rows were retained, ingestion keys were unique, all score probabilities were in range, all prohibited financial fields were null, all governance values were exact, and all risk-driver payloads were valid arrays. Six focused Phase 8 unit tests also passed.

Snowflake execution is pending because none of the seven required environment variables was available. No connection, DDL, upload, or remote validation query was attempted, and no successful Snowflake load is claimed. After credentials and provisioned objects are supplied, run the documented command and accept the delivery only if the persisted Snowflake validation result reports every check as passed.

