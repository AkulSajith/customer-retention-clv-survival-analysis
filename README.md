# Customer Retention & Governed CLV Modeling

An end-to-end customer analytics project that turns two years of raw e-commerce transactions into retention insights, churn-risk rankings, rigorously back-tested survival models, and a governed Snowflake delivery layer.

The most important result is not just a model score: the project demonstrates when **not** to approve a model. Both survival candidates discriminated well, but their probability calibration was not reliable enough for financial customer-lifetime-value decisions. The final 90- and 180-day scores are therefore explicitly retained as `RESEARCH_ONLY`, while unsupported 365-day probabilities and financial CLV fields remain null.

## Project highlights

- Audited **1,067,371** Online Retail II transaction rows covering December 2009 to December 2011.
- Built a **97,976-row customer-month panel** for **5,852 customers** without leaking future information.
- Defined churn as **90 days of inactivity**, with 60- and 120-day sensitivity analyses.
- Used chronological train/validation/test splits and historical landmark back-tests—never random splitting.
- Compared a transparent rule-based benchmark, Kaplan–Meier estimates, Cox proportional hazards, and a discrete-time logistic hazard model.
- Achieved test C-indexes of approximately **0.795 for Cox** and **0.797 for discrete time**.
- Improved test integrated Brier score from **0.1913 (baseline)** to **0.1285 (discrete time)** on matched rows.
- Detected material proportional-hazards and probability-calibration failures and withheld model-based financial CLV.
- Produced customer-level SHAP explanations for the frozen research model.
- Built idempotent Snowflake DDL, staging, `MERGE`, validation, and governance checks for raw transactions and **1,957** frozen customer scores.

## Business problem

The retailer has transactions but no explicit subscription cancellation or customer-exit field. The project therefore asks:

1. How long are customers likely to remain active?
2. Which customers are at higher risk of entering a long period of inactivity?
3. Can those probabilities safely support 12-month financial CLV decisions?
4. How should unsupported predictions be governed and delivered?

A cancelled invoice is treated as a product return or transaction cancellation—not as proof of voluntary customer churn. Churn is instead represented by an inactivity proxy, and reactivation is analyzed explicitly.

## Architecture

```text
Online Retail II workbook (2 sheets, 1.07M rows)
                         |
                         v
              Data-quality contracts
       schema | counts | duplicates | returns
                         |
                         v
              Customer-month panel
     RFM | tenure | trends | geography | seasonality
                         |
                         v
          Chronological landmark datasets
       train -> validation -> untouched test
                         |
          +--------------+---------------+
          |              |               |
          v              v               v
   Rule baseline   Kaplan-Meier/Cox   Discrete-time hazard
          |              |               |
          +--------------+---------------+
                         |
                         v
       Matched-row validation and governance
 C-index | IPCW Brier/IBS | KM calibration | bootstrap CIs
                         |
                         v
        Frozen research-only scoring artifact
       SHAP drivers | null unsupported/financial fields
                         |
                         v
          Snowflake staging + idempotent MERGE
       raw table | governed scores | acceptance queries
```

## Analytical design

### 1. Data preparation

The source workbook contains invoice number, stock code, description, quantity, invoice timestamp, unit price, customer ID, country, and source-sheet provenance. The pipeline preserves repeated source rows because no defensible line identifier proves they are erroneous. Returns and cancelled invoices remain part of net-revenue accounting.

Feature engineering uses information available at each scoring cutoff only, including:

- recency and customer tenure;
- cumulative and trailing-window order frequency;
- net monetary value and average order value;
- recent purchase-frequency and revenue trends;
- return/cancellation behavior;
- country, acquisition cohort, and pre-cutoff customer segments.

### 2. Outcome and censoring

The primary event is the first **90-day period without a valid purchase** after a landmark cutoff. Customers whose future cannot be observed long enough are right-censored rather than silently labeled as retained. The resulting primary landmark data contains **14,167 eligible rows from 4,904 customers**, with approximately **82.3% events** and **17.7% censoring**.

### 3. Modeling

- **Rule-based benchmark:** segment-level empirical retention combined with a trailing-six-month revenue assumption.
- **Kaplan–Meier:** overall and segment survival curves with confidence intervals and numbers at risk.
- **Cox PH model:** interpretable hazard ratios with customer-clustered inference and Schoenfeld-residual diagnostics.
- **Discrete-time model:** regularized logistic hazards in fixed monthly intervals, flexible baseline time, and predeclared time interactions for recency, cumulative frequency, and recent frequency trend.

All model development is chronological. Landmark rows are split before person-period expansion, so all periods from a landmark remain in one split.

## Validation results

| Model | Test C-index | 90-day Brier | 180-day Brier | Test IBS | Probability/CLV status |
|---|---:|---:|---:|---:|---|
| Rule baseline | ~0.596 | Matched comparison | Matched comparison | 0.1913 | Benchmark only |
| Cox, raw | ~0.795 | Evaluated | Evaluated | Evaluated | Rejected for CLV |
| Cox, calibrated | ~0.795 | Evaluated | Evaluated | Evaluated | Rejected for CLV |
| Discrete-time hazard | ~0.797 | 0.2021 | 0.1435 | **0.1285** | Research ranking only |

Customer-level bootstrap 95% intervals were used to keep repeated landmarks from the same customer together. The approximate C-index intervals were **0.786–0.804 for Cox** and **0.787–0.806 for discrete time**.

The discrete-time model still underpredicted inactivity:

- 90 days: predicted **49.0%**, KM-observed **56.2%**; gap **-7.2 percentage points**, slope **0.558**.
- 180 days: predicted **65.9%**, KM-observed **72.0%**; gap **-6.1 percentage points**, slope **0.895**.

Good ranking performance was therefore insufficient for financial use. Cox also had a material proportional-hazards violation in its strongest predictor, recency. The untouched test window supports only about **191.5 days** of follow-up, so 365-day test performance is not claimed.

![Discrete-time calibration](outputs/phase6_discrete_time_calibration.png)

## Model-governance decision

| Use case | Decision | Reason |
|---|---|---|
| Short-horizon customer ranking | Research use permitted | Discrimination is useful, with explicit caveats |
| Calibrated churn probability | Not approved | Material prediction-vs-observation gaps remain |
| Survival-model-based financial CLV | Not approved | CLV compounds probability error into monetary error |
| 365-day untouched-test probability | Unsupported | Test follow-up ends around 191.5 days |

The delivered score contract enforces:

```text
model_status = NOT_APPROVED_FOR_CLV
probability_use = RESEARCH_ONLY
churn_probability_365d = NULL
expected_remaining_lifetime_months = NULL
predicted_clv_12m = NULL
```

This is a deliberate project outcome, not missing work. It prevents a statistically attractive ranking model from being misrepresented as a financially calibrated production model.

## Reactivation and CLV sensitivity

The primary 12-month revenue target includes all realized net revenue, including purchases after reactivation. A pre-registered sensitivity stops revenue at the first 90-day inactivity event. The spell-consistent definition removes approximately **£2.905 million (25.3%)** of realized 12-month revenue, showing that temporary dormancy and reactivation materially affect apparent CLV error.

The rule-based CLV output is retained as an evaluation benchmark only; no survival-model-based CLV is approved or published.

## Explainability

SHAP is applied to the frozen discrete-time model through a customer-level wrapper that expands each customer into the fixed person-period structure and returns the resulting 90-day event probability. Training customers form the background set; explanations are generated only for untouched-test customers.

![Global SHAP summary](outputs/phase7_shap_global_summary.png)

SHAP explains research-model behavior. It is not presented as evidence of calibration or approval.

## Snowflake delivery

Phase 8 provides a rerunnable connector-based delivery package:

- `RAW_ONLINE_RETAIL_II` uses `(SOURCE_SHEET, SOURCE_ROW_NUMBER)` as its stable ingestion key.
- `GOVERNED_CUSTOMER_SCORES` uses `(CUSTOMER_ID, SCORING_DATE, MODEL_VERSION)` as its merge key.
- `TOP_RISK_DRIVERS` is stored as Snowflake `VARIANT` after JSON validation.
- Both uploads use temporary staging tables and idempotent `MERGE` operations.
- Automated acceptance queries validate exact row counts, key uniqueness, probability ranges, JSON validity, governance flags, required nulls, and second-run idempotency.

Credentials are read only from environment variables and are never stored in this repository. The code and local contracts are included; remote execution depends on a separately configured Snowflake account.

## Repository structure

```text
.
|-- 01_data_quality_and_panel.py       # Phase entry points
|-- ...
|-- 08_snowflake_delivery.py
|-- src/                               # Reusable phase implementations
|-- tests/                             # Data, model, governance, and SQL tests
|-- sql/                               # Snowflake DDL and acceptance queries
|-- outputs/                           # Selected portfolio figures only
|-- data/raw/.gitkeep                  # Raw workbook is intentionally excluded
|-- PHASE8_EXECUTION.md                # Snowflake run instructions/status
|-- PHASE8_HANDOVER.md                 # Delivery handover
|-- requirements.txt
`-- .env.example                       # Variable names only
```

## Reproducing the project

Python 3.11 is recommended.

```powershell
git clone https://github.com/AkulSajith/customer-retention-clv-survival-analysis.git
Set-Location customer-retention-clv-survival-analysis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place the UCI Online Retail II workbook at:

```text
data/raw/online_retail_II.xlsx
```

Then execute the numbered phase scripts in order. Run the complete test suite with:

```powershell
python -m pytest -q
```

For Snowflake delivery, copy `.env.example` to a local `.env` or provide the seven variables through your secret manager, then run `python 08_snowflake_delivery.py`. Never commit populated credential values.

## What this project demonstrates

- leakage-safe temporal feature engineering;
- survival analysis with censoring and repeated customers;
- chronological back-testing and matched-population comparison;
- calibration-aware model approval rather than C-index-only selection;
- customer-clustered bootstrap uncertainty;
- explainability at the actual customer prediction level;
- explicit support/extrapolation boundaries;
- governed, idempotent analytical delivery to Snowflake.

## Limitations and next evidence needed

The dataset has no defensible mutually exclusive exit-cause labels, so permanent customer loss cannot be separated from temporary dormancy or natural purchase-cycle completion. Reconsidering production probability or CLV approval would require a longer and more recent holdout, explicit customer-status or exit-reason data, stable calibration across cohorts and segments, and prospective monitoring against business outcomes.

## License

This project is available under the [MIT License](LICENSE). The Online Retail II dataset remains subject to its original publisher's terms and is not redistributed here.
