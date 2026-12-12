"""Phase 5: descriptive assessment of whether defensible exit causes exist."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "work" / "online_retail.duckdb"
OUTPUT_DIR = ROOT / "outputs"


CUSTOMER_SQL = """
WITH identifiable AS (
    SELECT *
    FROM clean_transactions
    WHERE NOT is_missing_customer_id
      AND NOT is_malformed_customer_id
),
customer_history AS (
    SELECT
        customer_id,
        COUNT(DISTINCT CASE WHEN is_cancelled THEN invoice_no END) AS cancelled_invoices,
        COUNT(DISTINCT CASE WHEN is_valid_purchase THEN invoice_no END) AS valid_purchase_invoices,
        MIN(CASE WHEN is_cancelled THEN invoice_date END) AS first_cancellation_at,
        MAX(CASE WHEN is_cancelled THEN invoice_date END) AS last_cancellation_at
    FROM identifiable
    GROUP BY customer_id
)
SELECT
    history.*,
    EXISTS (
        SELECT 1
        FROM identifiable transaction
        WHERE transaction.customer_id = history.customer_id
          AND transaction.is_valid_purchase
          AND transaction.invoice_date > history.first_cancellation_at
    ) AS purchased_after_first_cancellation,
    EXISTS (
        SELECT 1
        FROM identifiable transaction
        WHERE transaction.customer_id = history.customer_id
          AND transaction.is_valid_purchase
          AND transaction.invoice_date > history.last_cancellation_at
    ) AS purchased_after_last_cancellation,
    (
        SELECT COUNT(DISTINCT transaction.invoice_no)
        FROM identifiable transaction
        WHERE transaction.customer_id = history.customer_id
          AND transaction.is_valid_purchase
          AND transaction.invoice_date > history.first_cancellation_at
    ) AS valid_orders_after_first_cancellation
FROM customer_history history
"""


def safe_fraction(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        raise AssertionError("Phase 5 percentage has an empty denominator")
    return numerator / denominator


def build_audit(
    customers: pd.DataFrame,
    cancelled_rows: dict[str, int],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cancelled = customers.loc[customers["cancelled_invoices"] > 0].copy()
    modeling = customers.loc[customers["valid_purchase_invoices"] > 0].copy()
    cancelled_modeling = cancelled.loc[cancelled["valid_purchase_invoices"] > 0]
    heavy_threshold = int(cancelled["cancelled_invoices"].quantile(0.90))
    heavy = cancelled.loc[cancelled["cancelled_invoices"] >= heavy_threshold].copy()

    counts = {
        "identifiable_customers": int(len(customers)),
        "modeling_customers_with_valid_purchase": int(len(modeling)),
        "customers_with_cancelled_invoice": int(len(cancelled)),
        "modeling_customers_with_cancelled_invoice": int(len(cancelled_modeling)),
        "cancelled_customers_purchasing_after_first_cancellation": int(
            cancelled["purchased_after_first_cancellation"].sum()
        ),
        "cancelled_customers_purchasing_after_last_cancellation": int(
            cancelled["purchased_after_last_cancellation"].sum()
        ),
        "cancellation_heavy_threshold_cancelled_invoices": heavy_threshold,
        "cancellation_heavy_customers": int(len(heavy)),
        "cancellation_heavy_purchasing_after_first_cancellation": int(
            heavy["purchased_after_first_cancellation"].sum()
        ),
        "cancellation_heavy_purchasing_after_last_cancellation": int(
            heavy["purchased_after_last_cancellation"].sum()
        ),
        "cancellation_heavy_subsequent_valid_orders": int(
            heavy["valid_orders_after_first_cancellation"].sum()
        ),
        "cancellation_heavy_median_subsequent_valid_orders": float(
            heavy["valid_orders_after_first_cancellation"].median()
        ),
    }
    rates = {
        "customers_with_cancelled_invoice_percentage": safe_fraction(
            counts["customers_with_cancelled_invoice"], counts["identifiable_customers"]
        ),
        "modeling_customers_with_cancelled_invoice_percentage": safe_fraction(
            counts["modeling_customers_with_cancelled_invoice"],
            counts["modeling_customers_with_valid_purchase"],
        ),
        "cancelled_customers_purchasing_after_first_cancellation_percentage": safe_fraction(
            counts["cancelled_customers_purchasing_after_first_cancellation"],
            counts["customers_with_cancelled_invoice"],
        ),
        "cancelled_customers_purchasing_after_last_cancellation_percentage": safe_fraction(
            counts["cancelled_customers_purchasing_after_last_cancellation"],
            counts["customers_with_cancelled_invoice"],
        ),
        "cancellation_heavy_purchasing_after_first_cancellation_percentage": safe_fraction(
            counts["cancellation_heavy_purchasing_after_first_cancellation"],
            counts["cancellation_heavy_customers"],
        ),
        "cancellation_heavy_purchasing_after_last_cancellation_percentage": safe_fraction(
            counts["cancellation_heavy_purchasing_after_last_cancellation"],
            counts["cancellation_heavy_customers"],
        ),
    }

    assert counts["customers_with_cancelled_invoice"] <= counts["identifiable_customers"]
    assert (
        counts["cancelled_customers_purchasing_after_last_cancellation"]
        <= counts["cancelled_customers_purchasing_after_first_cancellation"]
    )
    assert cancelled_rows["cancelled_rows_classified_as_valid_purchase"] == 0
    assert cancelled_rows["cancelled_rows"] > 0

    rows = [
        {
            "measure": "customers_with_cancelled_invoice",
            "numerator": counts["customers_with_cancelled_invoice"],
            "denominator": counts["identifiable_customers"],
            "percentage": rates["customers_with_cancelled_invoice_percentage"],
            "definition": "Identifiable customers with at least one distinct InvoiceNo beginning C.",
        },
        {
            "measure": "cancelled_customers_with_subsequent_valid_purchase",
            "numerator": counts["cancelled_customers_purchasing_after_first_cancellation"],
            "denominator": counts["customers_with_cancelled_invoice"],
            "percentage": rates[
                "cancelled_customers_purchasing_after_first_cancellation_percentage"
            ],
            "definition": "A valid purchase timestamp strictly after the customer's first cancellation timestamp.",
        },
        {
            "measure": "cancelled_customers_purchasing_after_last_cancellation",
            "numerator": counts["cancelled_customers_purchasing_after_last_cancellation"],
            "denominator": counts["customers_with_cancelled_invoice"],
            "percentage": rates[
                "cancelled_customers_purchasing_after_last_cancellation_percentage"
            ],
            "definition": "A valid purchase timestamp strictly after the customer's final observed cancellation timestamp.",
        },
        {
            "measure": "cancellation_heavy_customers_with_subsequent_valid_purchase",
            "numerator": counts[
                "cancellation_heavy_purchasing_after_first_cancellation"
            ],
            "denominator": counts["cancellation_heavy_customers"],
            "percentage": rates[
                "cancellation_heavy_purchasing_after_first_cancellation_percentage"
            ],
            "definition": (
                "Whole-window descriptive upper decile by distinct cancelled-invoice count "
                f"(at least {heavy_threshold}); subsequent valid purchase after first cancellation."
            ),
        },
        {
            "measure": "cancellation_heavy_customers_purchasing_after_last_cancellation",
            "numerator": counts[
                "cancellation_heavy_purchasing_after_last_cancellation"
            ],
            "denominator": counts["cancellation_heavy_customers"],
            "percentage": rates[
                "cancellation_heavy_purchasing_after_last_cancellation_percentage"
            ],
            "definition": (
                "Whole-window descriptive upper decile by distinct cancelled-invoice count "
                f"(at least {heavy_threshold}); valid purchase after final cancellation."
            ),
        },
    ]
    summary: dict[str, Any] = {
        **counts,
        **rates,
        **cancelled_rows,
        "has_defensible_mutually_exclusive_exit_causes": False,
        "competing_risks_model_built": False,
        "cox_model_altered": False,
        "cancellation_heavy_definition_is_predictive_feature": False,
    }
    return pd.DataFrame(rows), summary


def write_report(summary: dict[str, Any]) -> None:
    report = f"""# Phase 5 — light-touch competing-risk assessment

No competing-risks model was built, and the Phase 4 Cox model was not changed.

## Minimal cancellation check

Among **{summary['identifiable_customers']:,} identifiable customers**, **{summary['customers_with_cancelled_invoice']:,} ({summary['customers_with_cancelled_invoice_percentage']:.2%})** have at least one cancelled invoice (`InvoiceNo` beginning with `C`). Within the valid-purchase modeling population, the corresponding count is **{summary['modeling_customers_with_cancelled_invoice']:,} of {summary['modeling_customers_with_valid_purchase']:,} ({summary['modeling_customers_with_cancelled_invoice_percentage']:.2%})**. Among all identifiable customers with a cancellation, **{summary['cancelled_customers_purchasing_after_first_cancellation']:,} ({summary['cancelled_customers_purchasing_after_first_cancellation_percentage']:.2%})** make a valid purchase strictly after their first cancellation; even after the last observed cancellation, **{summary['cancelled_customers_purchasing_after_last_cancellation']:,} ({summary['cancelled_customers_purchasing_after_last_cancellation_percentage']:.2%})** purchase again.

For a deliberately descriptive stress check, “cancellation-heavy” means the upper decile of cancelled-invoice counts among customers with a cancellation: at least **{summary['cancellation_heavy_threshold_cancelled_invoices']} distinct cancelled invoices**. This group contains **{summary['cancellation_heavy_customers']:,} customers**. **{summary['cancellation_heavy_purchasing_after_first_cancellation']:,} ({summary['cancellation_heavy_purchasing_after_first_cancellation_percentage']:.2%})** later purchase after their first cancellation, and **{summary['cancellation_heavy_purchasing_after_last_cancellation']:,} ({summary['cancellation_heavy_purchasing_after_last_cancellation_percentage']:.2%})** purchase after their final cancellation. They generate **{summary['cancellation_heavy_subsequent_valid_orders']:,} subsequent valid orders**, with a median of **{summary['cancellation_heavy_median_subsequent_valid_orders']:.0f}** per customer. Thus cancellation-heavy customers demonstrably continue purchasing. This whole-window grouping is descriptive—not a pre-cutoff predictor or causal comparison—and favors customers with more transaction opportunity.

Cancelled invoices are transaction returns/cancellations, **not voluntary customer churn**. Consistently, none of the **{summary['cancelled_rows']:,} cancelled-invoice rows** is classified as a valid purchase, and **{summary['cancelled_rows_with_negative_quantity']:,}** carry negative quantity.

## Cause-label conclusion

No available field supplies defensible, mutually exclusive customer-exit causes. The data contains transaction identifiers, dates, products/descriptions, quantities, prices, customer identifiers, country, and source provenance, but no account-closure status, contract end, departure reason, churn reason, or verified lifecycle state. Consequently, permanent customer loss, temporary dormancy, seasonality, natural purchase-cycle completion, and voluntary exit cannot be distinguished reliably. Treating invoice cancellation as customer exit would directly contradict both the data definition and the observed post-cancellation purchasing. Competing-risk estimation is therefore unsupported: cause-specific incidence would require manufactured labels rather than observed causes. This mirrors the real business problem that behavioral inactivity alone cannot separate genuine churn from a naturally completed or temporarily dormant customer lifecycle.
"""
    (ROOT / "05_competing_risk_assessment.md").write_text(report, encoding="utf-8")
    (OUTPUT_DIR / "phase5_summary.md").write_text(report, encoding="utf-8")


def main() -> None:
    if not DATABASE.exists():
        raise FileNotFoundError("Run Phase 1 first; the audited DuckDB database is missing")
    connection = duckdb.connect(str(DATABASE), read_only=True)
    try:
        customers = connection.execute(CUSTOMER_SQL).fetchdf()
        cancelled = connection.execute(
            """
            SELECT
                COUNT(*) AS cancelled_rows,
                COUNT(*) FILTER (WHERE quantity < 0) AS cancelled_rows_with_negative_quantity,
                COUNT(*) FILTER (WHERE is_valid_purchase) AS cancelled_rows_classified_as_valid_purchase,
                COUNT(DISTINCT invoice_no) AS distinct_cancelled_invoices
            FROM clean_transactions
            WHERE is_cancelled
            """
        ).fetchdf().iloc[0].to_dict()
        schema = connection.execute("DESCRIBE clean_transactions").fetchdf()
    finally:
        connection.close()

    cancelled_rows = {key: int(value) for key, value in cancelled.items()}
    audit, summary = build_audit(customers, cancelled_rows)
    summary["inspected_transaction_fields"] = schema["column_name"].tolist()
    audit.to_csv(OUTPUT_DIR / "phase5_cancellation_audit.csv", index=False)
    (OUTPUT_DIR / "phase5_validation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_report(summary)
    print(json.dumps({"status": "passed", **summary}, indent=2))


if __name__ == "__main__":
    main()
