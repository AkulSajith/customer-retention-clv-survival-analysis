"""Phase 1 ingestion, data-quality audit, DuckDB panel, and leakage checks."""

from __future__ import annotations

import json
import platform
import re
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "data" / "raw" / "online_retail_II.xlsx"
DATABASE = ROOT / "work" / "online_retail.duckdb"
SQL_PATH = ROOT / "sql" / "01_customer_month_panel.sql"
OUTPUT_DIR = ROOT / "outputs"

EXPECTED_SHEETS = ["Year 2009-2010", "Year 2010-2011"]
SOURCE_COLUMNS = [
    "invoice_no",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "unit_price",
    "customer_id",
    "country",
]

# Selected only after inspecting all non-product-shaped stock codes. These are
# explicit service, fee, manual, discount, bad-debt, sample, or test codes.
# Gift-voucher and unusual but merchandise-like DCGS codes are deliberately kept.
ADJUSTMENT_CODES = {
    "ADJUST",
    "ADJUST2",
    "AMAZONFEE",
    "B",
    "BANK CHARGES",
    "C2",
    "C3",
    "CRUK",
    "D",
    "DOT",
    "M",
    "PADS",
    "POST",
    "S",
    "TEST001",
    "TEST002",
}


def _stringify_code(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    return text if text else pd.NA


def _normalize_customer_id(raw: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    missing = raw.isna() | raw.astype("string").str.strip().eq("").fillna(False)
    numeric = pd.to_numeric(raw, errors="coerce")
    valid = (~missing) & numeric.notna() & (numeric > 0) & (numeric.mod(1) == 0)
    malformed = (~missing) & (~valid)
    normalized = pd.Series(pd.NA, index=raw.index, dtype="string")
    normalized.loc[valid] = numeric.loc[valid].astype("int64").astype("string")
    return normalized, missing.astype(bool), malformed.astype(bool)


def load_and_standardize_workbook(path: Path = WORKBOOK) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Official workbook not found at {path}. Follow data/README.md; no substitute data is allowed."
        )

    excel = pd.ExcelFile(path)
    if excel.sheet_names != EXPECTED_SHEETS:
        raise ValueError(f"Unexpected sheets: {excel.sheet_names}; expected {EXPECTED_SHEETS}")

    frames: list[pd.DataFrame] = []
    sheet_shapes: list[dict[str, Any]] = []
    for sheet in excel.sheet_names:
        frame = pd.read_excel(path, sheet_name=sheet, dtype=object)
        if frame.shape[1] != 8:
            raise ValueError(f"{sheet} has {frame.shape[1]} columns; expected 8")
        frame.columns = SOURCE_COLUMNS
        sheet_shapes.append({"scope": sheet, "row_count": len(frame), "source_column_count": 8})
        frame["source_sheet"] = sheet
        frame["source_row"] = np.arange(2, len(frame) + 2, dtype=np.int64)
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    sheet_shapes.append(
        {"scope": "union", "row_count": len(data), "source_column_count": 9}
    )

    # Capture exact source-cell duplication before any case or type normalization.
    data["is_source_exact_duplicate_beyond_first"] = data.duplicated(
        subset=SOURCE_COLUMNS, keep="first"
    )
    data["is_source_exact_duplicate_group_member"] = data.duplicated(
        subset=SOURCE_COLUMNS, keep=False
    )

    raw_customer_id = data["customer_id"].copy()
    data["invoice_no"] = data["invoice_no"].map(_stringify_code).astype("string").str.upper()
    data["stock_code"] = data["stock_code"].map(_stringify_code).astype("string").str.upper()
    data["description"] = data["description"].astype("string").str.strip()
    data["country"] = data["country"].astype("string").str.strip()

    raw_quantity = data["quantity"].copy()
    raw_unit_price = data["unit_price"].copy()
    raw_invoice_date = data["invoice_date"].copy()
    data["quantity"] = pd.to_numeric(raw_quantity, errors="coerce")
    data["unit_price"] = pd.to_numeric(raw_unit_price, errors="coerce")
    data["invoice_date"] = pd.to_datetime(raw_invoice_date, errors="coerce")
    data["customer_id"], missing_customer, malformed_customer = _normalize_customer_id(raw_customer_id)

    data["is_missing_customer_id"] = missing_customer
    data["is_malformed_customer_id"] = malformed_customer
    data["is_invalid_invoice_date"] = data["invoice_date"].isna()
    data["is_invalid_invoice_no"] = data["invoice_no"].isna()
    data["is_invalid_stock_code"] = data["stock_code"].isna()
    data["is_invalid_quantity"] = data["quantity"].isna()
    data["is_invalid_unit_price"] = data["unit_price"].isna()
    data["is_cancelled"] = data["invoice_no"].str.startswith("C", na=False)
    data["is_adjustment"] = data["stock_code"].isin(ADJUSTMENT_CODES)
    data["is_return_or_cancellation"] = data["is_cancelled"] | data["quantity"].lt(0).fillna(False)
    data["has_financial_values"] = data["quantity"].notna() & data["unit_price"].notna()
    data["line_value"] = data["quantity"] * data["unit_price"]
    data["is_valid_purchase"] = (
        data["customer_id"].notna()
        & data["invoice_date"].notna()
        & data["invoice_no"].notna()
        & data["stock_code"].notna()
        & ~data["is_cancelled"]
        & ~data["is_adjustment"]
        & data["quantity"].gt(0).fillna(False)
        & data["unit_price"].gt(0).fillna(False)
    )
    return data, sheet_shapes


def _safe_float(value: Any) -> float | None:
    if pd.isna(value):
        return None
    return float(value)


def _scope_metrics(frame: pd.DataFrame, scope: str, source_columns: int) -> dict[str, Any]:
    dated = frame["invoice_date"].dropna()
    valid_customer = frame["customer_id"].notna()
    financial = frame["has_financial_values"]
    gross_mask = (
        ~frame["is_cancelled"]
        & frame["quantity"].gt(0).fillna(False)
        & frame["unit_price"].gt(0).fillna(False)
    )
    return {
        "scope": scope,
        "row_count": int(len(frame)),
        "source_column_count": int(source_columns),
        "cleaned_column_count": int(frame.shape[1]),
        "date_min": dated.min().isoformat() if len(dated) else None,
        "date_max": dated.max().isoformat() if len(dated) else None,
        "missing_customer_id": int(frame["is_missing_customer_id"].sum()),
        "malformed_customer_id": int(frame["is_malformed_customer_id"].sum()),
        "invalid_invoice_date": int(frame["is_invalid_invoice_date"].sum()),
        "invalid_invoice_no": int(frame["is_invalid_invoice_no"].sum()),
        "invalid_stock_code": int(frame["is_invalid_stock_code"].sum()),
        "invalid_quantity": int(frame["is_invalid_quantity"].sum()),
        "invalid_unit_price": int(frame["is_invalid_unit_price"].sum()),
        "cancelled_invoice_rows": int(frame["is_cancelled"].sum()),
        "zero_quantity_rows": int(frame["quantity"].eq(0).sum()),
        "negative_quantity_rows": int(frame["quantity"].lt(0).sum()),
        "zero_unit_price_rows": int(frame["unit_price"].eq(0).sum()),
        "negative_unit_price_rows": int(frame["unit_price"].lt(0).sum()),
        "valid_purchase_rows": int(frame["is_valid_purchase"].sum()),
        "customers": int(frame.loc[valid_customer, "customer_id"].nunique()),
        "valid_purchase_customers": int(
            frame.loc[frame["is_valid_purchase"], "customer_id"].nunique()
        ),
        "invoices": int(frame["invoice_no"].nunique(dropna=True)),
        "products": int(frame["stock_code"].nunique(dropna=True)),
        "countries": int(frame["country"].nunique(dropna=True)),
        "gross_positive_sales_value": _safe_float(frame.loc[gross_mask, "line_value"].sum()),
        "valid_purchase_value": _safe_float(frame.loc[frame["is_valid_purchase"], "line_value"].sum()),
        "cancellation_return_value_signed": _safe_float(
            frame.loc[frame["is_return_or_cancellation"] & financial, "line_value"].sum()
        ),
        "cancellation_return_value_absolute": _safe_float(
            frame.loc[frame["is_return_or_cancellation"] & financial, "line_value"].abs().sum()
        ),
        "net_transaction_value": _safe_float(frame.loc[financial, "line_value"].sum()),
        "missing_customer_value": _safe_float(
            frame.loc[frame["is_missing_customer_id"] & financial, "line_value"].sum()
        ),
    }


def build_audit(data: pd.DataFrame, sheet_shapes: list[dict[str, Any]]) -> dict[str, Any]:
    shape_by_scope = {row["scope"]: row for row in sheet_shapes}
    scopes = []
    for scope in [*EXPECTED_SHEETS, "union"]:
        frame = data if scope == "union" else data.loc[data["source_sheet"] == scope]
        scopes.append(_scope_metrics(frame, scope, shape_by_scope[scope]["source_column_count"]))

    source_duplicated_beyond_first = data["is_source_exact_duplicate_beyond_first"]
    source_duplicated_all = data["is_source_exact_duplicate_group_member"]
    standardized_duplicated_beyond_first = data.duplicated(subset=SOURCE_COLUMNS, keep="first")
    standardized_duplicated_all = data.duplicated(subset=SOURCE_COLUMNS, keep=False)
    duplicate_value = data.loc[
        source_duplicated_beyond_first & data["line_value"].notna(), "line_value"
    ].sum()

    return {
        "source": {
            "workbook": str(WORKBOOK.relative_to(ROOT)),
            "workbook_bytes": WORKBOOK.stat().st_size,
            "sheets": EXPECTED_SHEETS,
        },
        "scopes": scopes,
        "duplicates": {
            "definition": "All eight original workbook cells match; source_sheet/source_row are excluded.",
            "rows_in_duplicate_groups": int(source_duplicated_all.sum()),
            "rows_beyond_first": int(source_duplicated_beyond_first.sum()),
            "signed_value_if_rows_beyond_first_were_dropped": float(duplicate_value),
            "standardized_rows_in_duplicate_groups": int(standardized_duplicated_all.sum()),
            "standardized_rows_beyond_first": int(standardized_duplicated_beyond_first.sum()),
            "standardized_definition": "All eight fields match after documented trim/case/type normalization.",
            "rule": "Retain all rows: no line identifier proves that repeated invoice lines are erroneous.",
            "rows_removed": 0,
            "transaction_value_change": 0.0,
        },
        "cleaning_decisions": [
            "Loaded every sheet and retained source_sheet plus 1-based Excel source_row provenance.",
            "Trimmed text; normalized InvoiceNo and StockCode to uppercase strings; parsed dates and numeric fields with invalid values flagged.",
            "Normalized only positive integral CustomerID values; missing/malformed IDs remain in the audited transaction table but cannot enter customer-level modeling.",
            "Retained exact duplicates after quantifying their counterfactual removal effect because the source has no line identifier.",
            "Flagged explicit fee/manual/discount/sample/test/service codes as adjustments; they do not count as purchases.",
            "Retained cancellations and negative-quantity rows for signed net value, but they never count as purchases or reset recency.",
        ],
        "adjustment_codes": sorted(ADJUSTMENT_CODES),
    }


def _duckdb_ready_frame(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    for col in ["invoice_no", "stock_code", "description", "customer_id", "country", "source_sheet"]:
        result[col] = result[col].astype(object).where(result[col].notna(), None)
    return result


def load_duckdb_transactions(connection: duckdb.DuckDBPyConnection, data: pd.DataFrame) -> None:
    ready = _duckdb_ready_frame(data)
    connection.register("transactions_frame", ready)
    connection.execute("CREATE OR REPLACE TABLE clean_transactions AS SELECT * FROM transactions_frame")
    connection.unregister("transactions_frame")


def _validated_identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError(f"Unsafe SQL identifier: {value}")
    return value


def build_panel(
    connection: duckdb.DuckDBPyConnection,
    source_table: str,
    output_table: str,
    dataset_end_date: str,
) -> None:
    sql = SQL_PATH.read_text(encoding="utf-8")
    sql = sql.replace("{{SOURCE_TABLE}}", _validated_identifier(source_table))
    sql = sql.replace("{{OUTPUT_TABLE}}", _validated_identifier(output_table))
    sql = sql.replace("{{DATASET_END_DATE}}", dataset_end_date)
    connection.execute(sql)


def assert_unique_panel_key(connection: duckdb.DuckDBPyConnection, table: str) -> None:
    table = _validated_identifier(table)
    duplicate_keys = connection.execute(
        f"""
        SELECT COUNT(*)
        FROM (
            SELECT customer_id, month_end, COUNT(*) AS n
            FROM {table}
            GROUP BY customer_id, month_end
            HAVING COUNT(*) <> 1
        )
        """
    ).fetchone()[0]
    if duplicate_keys:
        raise AssertionError(f"{table} has {duplicate_keys} non-unique customer-month keys")


def assert_panel_invariants(
    connection: duckdb.DuckDBPyConnection, table: str = "customer_month_panel"
) -> dict[str, Any]:
    table = _validated_identifier(table)
    values = connection.execute(
        f"""
        SELECT
            COUNT(*) FILTER (WHERE months_since_most_recent_valid_purchase < 0),
            COUNT(*) FILTER (
                WHERE cumulative_return_or_cancellation_rate < 0
                   OR cumulative_return_or_cancellation_rate > 1
            ),
            COUNT(*) FILTER (
                WHERE cumulative_valid_order_frequency < monthly_distinct_valid_order_count
            ),
            COUNT(*) FILTER (WHERE first_purchase_cohort > month_end),
            COUNT(*) FILTER (WHERE monthly_distinct_valid_order_count = 0),
            (
                SELECT COUNT(*)
                FROM (
                    SELECT customer_id
                    FROM {table}
                    GROUP BY customer_id
                    HAVING COUNT(*) <> DATE_DIFF('month', MIN(month_end), MAX(month_end)) + 1
                )
            )
        FROM {table}
        """
    ).fetchone()
    failures = {
        "negative_recency_rows": int(values[0]),
        "return_rate_out_of_bounds_rows": int(values[1]),
        "cumulative_frequency_below_monthly_rows": int(values[2]),
        "cohort_after_panel_month_rows": int(values[3]),
        "customers_with_month_spine_gaps": int(values[5]),
    }
    if any(failures.values()):
        raise AssertionError(f"Panel invariant failures: {failures}")
    return {
        **failures,
        "zero_purchase_month_rows": int(values[4]),
        "passed": True,
    }


def assert_no_future_leakage(
    connection: duckdb.DuckDBPyConnection,
    cutoff_date: str,
    full_panel: str = "customer_month_panel",
) -> dict[str, Any]:
    full_panel = _validated_identifier(full_panel)
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW transactions_truncated AS
        SELECT * FROM clean_transactions
        WHERE invoice_date IS NULL OR CAST(invoice_date AS DATE) <= DATE '{cutoff_date}'
        """
    )
    build_panel(connection, "transactions_truncated", "customer_month_panel_truncated", cutoff_date)
    assert_unique_panel_key(connection, "customer_month_panel_truncated")

    full_columns = [row[1] for row in connection.execute(f"PRAGMA table_info('{full_panel}')").fetchall()]
    truncated_columns = [
        row[1] for row in connection.execute("PRAGMA table_info('customer_month_panel_truncated')").fetchall()
    ]
    if full_columns != truncated_columns:
        raise AssertionError("Full and truncated panel schemas differ")
    columns = ", ".join(f'"{column}"' for column in full_columns)
    mismatch = connection.execute(
        f"""
        WITH full_history AS (
            SELECT {columns} FROM {full_panel} WHERE month_end <= DATE '{cutoff_date}'
        ),
        early_history AS (
            SELECT {columns} FROM customer_month_panel_truncated
        ),
        differences AS (
            (SELECT * FROM full_history EXCEPT ALL SELECT * FROM early_history)
            UNION ALL
            (SELECT * FROM early_history EXCEPT ALL SELECT * FROM full_history)
        )
        SELECT COUNT(*) FROM differences
        """
    ).fetchone()[0]
    full_rows = connection.execute(
        f"SELECT COUNT(*) FROM {full_panel} WHERE month_end <= DATE '{cutoff_date}'"
    ).fetchone()[0]
    truncated_rows = connection.execute("SELECT COUNT(*) FROM customer_month_panel_truncated").fetchone()[0]
    if mismatch:
        raise AssertionError(f"Leakage check failed with {mismatch} differing rows")
    if full_rows != truncated_rows:
        raise AssertionError(f"Leakage check row-count mismatch: {full_rows} vs {truncated_rows}")
    return {
        "cutoff_date": cutoff_date,
        "full_rows_through_cutoff": int(full_rows),
        "truncated_build_rows": int(truncated_rows),
        "differing_rows": int(mismatch),
        "passed": True,
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    raise TypeError(type(value).__name__)


def write_outputs(
    connection: duckdb.DuckDBPyConnection,
    audit: dict[str, Any],
    leakage: dict[str, Any],
    invariants: dict[str, Any],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "data_quality_audit.json").write_text(
        json.dumps(audit, indent=2, default=_json_default), encoding="utf-8"
    )
    pd.DataFrame(audit["scopes"]).to_csv(OUTPUT_DIR / "data_quality_by_sheet.csv", index=False)
    connection.execute(
        f"COPY customer_month_panel TO '{(OUTPUT_DIR / 'customer_month_panel.parquet').as_posix()}' (FORMAT PARQUET)"
    )
    connection.execute(
        f"""
        COPY (SELECT * FROM customer_month_panel ORDER BY customer_id, month_end LIMIT 500)
        TO '{(OUTPUT_DIR / 'customer_month_panel_sample.csv').as_posix()}' (HEADER, DELIMITER ',')
        """
    )
    panel = connection.execute(
        """
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT customer_id) AS customers,
            MIN(month_end) AS month_min,
            MAX(month_end) AS month_max,
            COUNT(*) FILTER (WHERE is_partial_observation_month) AS partial_month_rows
        FROM customer_month_panel
        """
    ).fetchone()
    summary = {
        "panel": {
            "rows": int(panel[0]),
            "customers": int(panel[1]),
            "month_min": str(panel[2]),
            "month_max": str(panel[3]),
            "partial_month_rows": int(panel[4]),
            "unique_customer_month_key": True,
        },
        "leakage_test": leakage,
        "panel_invariants": invariants,
    }
    (OUTPUT_DIR / "phase1_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    union = next(row for row in audit["scopes"] if row["scope"] == "union")
    duplicates = audit["duplicates"]
    report = f"""# Phase 1 execution summary

## What was built

Both official workbook sheets were unioned with source provenance, standardized and loaded into DuckDB as `clean_transactions`. A complete customer-month spine was generated in SQL from each customer's first valid purchase month through the dataset-end month, including zero-purchase months. The panel has **{panel[0]:,} rows** for **{panel[1]:,} customers**, spanning **{panel[2]} to {panel[3]}**.

## Data-quality findings

- Rows: **{union['row_count']:,}**; observed dates: **{union['date_min']} to {union['date_max']}**.
- Missing CustomerID: **{union['missing_customer_id']:,}**; malformed non-missing CustomerID: **{union['malformed_customer_id']:,}**.
- Cancelled-invoice rows: **{union['cancelled_invoice_rows']:,}**; negative quantities: **{union['negative_quantity_rows']:,}**; zero quantities: **{union['zero_quantity_rows']:,}**.
- Negative prices: **{union['negative_unit_price_rows']:,}**; zero prices: **{union['zero_unit_price_rows']:,}**.
- Exact repeated rows beyond the first: **{duplicates['rows_beyond_first']:,}** (signed counterfactual value **GBP {duplicates['signed_value_if_rows_beyond_first_were_dropped']:,.2f}**).
- Distinct valid CustomerID values / customers with at least one valid purchase: **{union['customers']:,} / {union['valid_purchase_customers']:,}**. The other **{union['customers'] - union['valid_purchase_customers']:,}** IDs cannot enter a first-purchase-based panel.
- Distinct invoices / products / countries: **{union['invoices']:,} / {union['products']:,} / {union['countries']:,}**.
- Gross positive non-cancelled value: **GBP {union['gross_positive_sales_value']:,.2f}**; signed cancellation/return value: **GBP {union['cancellation_return_value_signed']:,.2f}**; net transaction value: **GBP {union['net_transaction_value']:,.2f}**.
- Rows missing CustomerID contribute signed net value of **GBP {union['missing_customer_value']:,.2f}**; this value is retained in the audit but excluded from customer features.

The machine-readable audit contains sheet-level counts and all required invalid-field measures.

## Exclusions and transformations

Missing/malformed customer IDs remain in the audit and signed value totals, but cannot enter customer-level features. Invoice and stock codes were trimmed and uppercased; dates and numeric fields were parsed with failures flagged. Cancelled, negative/non-positive, and explicit adjustment/service rows remain in transaction and net-value history but never count as purchases or reset recency. Exact duplicates were retained: without a source line ID, deleting repeated invoice lines would impose an unverifiable assumption. Therefore the applied duplicate rule changes **0 rows and GBP 0.00**.

## Leakage and key gates

The panel key is unique. Panel invariants passed, including no negative recency, no month-spine gaps, bounded return rates, and **{invariants['zero_purchase_month_rows']:,} zero-purchase customer-months** proving that inactive months are present. For the automated leakage test, the SQL features were rebuilt after physically truncating raw history at **{leakage['cutoff_date']}**. All **{leakage['truncated_build_rows']:,}** rows in the truncated build were compared field-for-field with the full-data panel through the same cutoff; differing rows: **{leakage['differing_rows']}**. The test **passed**.

## Limitations and assumptions

The final source date is 2011-12-09, so **{panel[4]:,}** December-2011 customer rows are explicitly marked as partial-month observations. Adjustment classification is a documented code list based on the complete nonstandard-code audit. Customer inactivity/churn is not defined in Phase 1; Phase 2 must treat it as a modeling judgment. This run used **Python {platform.python_version()}** with the pinned Phase 1 dependencies.
"""
    (OUTPUT_DIR / "phase1_summary.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    data, sheet_shapes = load_and_standardize_workbook()
    audit = build_audit(data, sheet_shapes)

    connection = duckdb.connect(str(DATABASE))
    try:
        load_duckdb_transactions(connection, data)
        dataset_end = data["invoice_date"].max().date().isoformat()
        build_panel(connection, "clean_transactions", "customer_month_panel", dataset_end)
        assert_unique_panel_key(connection, "customer_month_panel")
        invariants = assert_panel_invariants(connection, "customer_month_panel")
        leakage = assert_no_future_leakage(
            connection,
            cutoff_date="2011-06-30",
            full_panel="customer_month_panel",
        )
        write_outputs(connection, audit, leakage, invariants)
        print(json.dumps({"status": "passed", "dataset_end": dataset_end, "leakage": leakage}, indent=2))
    finally:
        connection.close()


if __name__ == "__main__":
    main()
