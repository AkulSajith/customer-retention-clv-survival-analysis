"""Phase 8 governed Snowflake delivery and local contract validation."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.snowflake_config import SnowflakeConfig


ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "data" / "raw" / "online_retail_II.xlsx"
SCORE_PATH = ROOT / "outputs" / "phase7_scoring_candidate_2011_05_31_v1.parquet"
SCORE_CSV_PATH = ROOT / "outputs" / "phase7_scoring_candidate_2011_05_31_v1.csv"
DDL_PATH = ROOT / "sql" / "08_snowflake_objects.sql"
OUTPUT_DIR = ROOT / "outputs"

EXPECTED_SHEETS = ("Year 2009-2010", "Year 2010-2011")
EXPECTED_RAW_ROWS = 1_067_371
EXPECTED_SHEET_ROWS = {"Year 2009-2010": 525_461, "Year 2010-2011": 541_910}
EXPECTED_MISSING_CUSTOMERS = 243_007
EXPECTED_CANCELLED_ROWS = 19_494
EXPECTED_NEGATIVE_QUANTITY_ROWS = 22_950
EXPECTED_REPEATED_ROWS_BEYOND_FIRST = 34_335
EXPECTED_SCORE_ROWS = 1_957

RAW_TABLE = "RAW_ONLINE_RETAIL_II"
RAW_STAGE = "RAW_ONLINE_RETAIL_II_STAGE"
SCORE_TABLE = "GOVERNED_CUSTOMER_SCORES"
SCORE_STAGE = "GOVERNED_CUSTOMER_SCORES_STAGE"

RAW_COLUMNS = (
    "INVOICE_NO",
    "STOCK_CODE",
    "DESCRIPTION",
    "QUANTITY",
    "INVOICE_DATE",
    "UNIT_PRICE",
    "CUSTOMER_ID",
    "COUNTRY",
    "SOURCE_SHEET",
    "SOURCE_ROW_NUMBER",
)

SCORE_COLUMNS = (
    "CUSTOMER_ID",
    "SCORING_DATE",
    "CHURN_PROBABILITY_90D",
    "CHURN_PROBABILITY_180D",
    "CHURN_PROBABILITY_365D",
    "EXPECTED_REMAINING_LIFETIME_MONTHS",
    "PREDICTED_CLV_12M",
    "TOP_RISK_DRIVERS_JSON",
    "MODEL_VERSION",
    "MODEL_STATUS",
    "PROBABILITY_USE",
    "SCORED_AT_TIMESTAMP",
)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _preserved_text(value: Any) -> str | None:
    if pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def load_raw_workbook(path: Path = WORKBOOK) -> pd.DataFrame:
    """Load all source rows without deduplication and add stable Excel row provenance."""
    if not path.exists():
        raise FileNotFoundError(path)
    excel = pd.ExcelFile(path)
    if tuple(excel.sheet_names) != EXPECTED_SHEETS:
        raise AssertionError(
            f"Workbook sheets differ: {excel.sheet_names!r} != {list(EXPECTED_SHEETS)!r}"
        )

    frames: list[pd.DataFrame] = []
    for sheet in excel.sheet_names:
        source = pd.read_excel(path, sheet_name=sheet, dtype=object)
        if source.shape[1] != 8:
            raise AssertionError(f"{sheet} has {source.shape[1]} columns; expected 8")
        source.columns = RAW_COLUMNS[:8]
        source["SOURCE_SHEET"] = sheet
        # Excel row 1 is the header; data starts at row 2.
        source["SOURCE_ROW_NUMBER"] = np.arange(2, len(source) + 2, dtype=np.int64)
        frames.append(source)

    raw = pd.concat(frames, ignore_index=True)
    raw["INVOICE_NO"] = raw["INVOICE_NO"].map(_preserved_text).astype("string")
    raw["STOCK_CODE"] = raw["STOCK_CODE"].map(_preserved_text).astype("string")
    raw["DESCRIPTION"] = raw["DESCRIPTION"].map(_preserved_text).astype("string")
    raw["COUNTRY"] = raw["COUNTRY"].map(_preserved_text).astype("string")
    raw["QUANTITY"] = pd.to_numeric(raw["QUANTITY"], errors="raise").astype("int64")
    raw["INVOICE_DATE"] = pd.to_datetime(raw["INVOICE_DATE"], errors="raise")
    raw["UNIT_PRICE"] = pd.to_numeric(raw["UNIT_PRICE"], errors="raise").astype(float)
    customer_numeric = pd.to_numeric(raw["CUSTOMER_ID"], errors="coerce")
    nonmissing = customer_numeric.dropna()
    if not nonmissing.mod(1).eq(0).all():
        raise AssertionError("CustomerID contains a non-integral value")
    raw["CUSTOMER_ID"] = customer_numeric.astype("Int64")
    return raw.loc[:, RAW_COLUMNS]


def _read_scores(path: Path = SCORE_PATH) -> pd.DataFrame:
    if path.exists():
        try:
            return pd.read_parquet(path)
        except (ImportError, ModuleNotFoundError):
            pass
    if SCORE_CSV_PATH.exists():
        return pd.read_csv(SCORE_CSV_PATH)
    raise FileNotFoundError(f"Neither {path} nor {SCORE_CSV_PATH} exists")


def validate_scores(frame: pd.DataFrame) -> dict[str, Any]:
    required = {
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
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise AssertionError(f"Scoring artifact missing columns: {missing}")

    scoring_dates = pd.to_datetime(frame["scoring_date"], errors="raise")
    duplicate_keys = int(
        frame.assign(scoring_date=scoring_dates).duplicated(
            ["customer_id", "scoring_date", "model_version"]
        ).sum()
    )
    invalid_probabilities = 0
    for column in ("churn_probability_90d", "churn_probability_180d"):
        values = pd.to_numeric(frame[column], errors="coerce")
        invalid_probabilities += int((values.isna() | values.lt(0) | values.gt(1)).sum())

    unsupported_non_null = int(
        frame[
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
    invalid_json = 0
    invalid_driver_schema = 0
    for value in frame["top_risk_drivers"]:
        try:
            parsed = json.loads(value) if isinstance(value, str) else value
            if not isinstance(parsed, list):
                invalid_driver_schema += 1
                continue
            for item in parsed:
                if not isinstance(item, dict) or not {
                    "feature",
                    "direction",
                    "magnitude",
                }.issubset(item):
                    invalid_driver_schema += 1
                    break
        except (TypeError, ValueError, json.JSONDecodeError):
            invalid_json += 1

    checks = {
        "rows": int(len(frame)),
        "duplicate_merge_keys": duplicate_keys,
        "invalid_populated_probabilities": invalid_probabilities,
        "unsupported_or_financial_non_null_values": unsupported_non_null,
        "invalid_model_status_rows": int(
            frame["model_status"].ne("NOT_APPROVED_FOR_CLV").sum()
        ),
        "invalid_probability_use_rows": int(frame["probability_use"].ne("RESEARCH_ONLY").sum()),
        "invalid_scoring_date_rows": int(
            scoring_dates.ne(pd.Timestamp("2011-05-31")).sum()
        ),
        "invalid_top_risk_driver_json_rows": invalid_json,
        "invalid_top_risk_driver_schema_rows": invalid_driver_schema,
    }
    expected_zero = {key: value for key, value in checks.items() if key != "rows"}
    checks["passed"] = checks["rows"] == EXPECTED_SCORE_ROWS and all(
        value == 0 for value in expected_zero.values()
    )
    if not checks["passed"]:
        raise AssertionError(f"Governed score contract failed: {checks}")
    return checks


def prepare_scores(path: Path = SCORE_PATH) -> pd.DataFrame:
    frame = _read_scores(path).copy()
    validate_scores(frame)
    frame["customer_id"] = pd.to_numeric(frame["customer_id"], errors="raise").astype("int64")
    frame["scoring_date"] = pd.to_datetime(frame["scoring_date"], errors="raise").dt.date
    frame["scored_at_timestamp"] = pd.to_datetime(
        frame["scored_at_timestamp"], errors="raise", utc=True
    )
    frame["top_risk_drivers_json"] = frame["top_risk_drivers"].map(
        lambda value: value
        if isinstance(value, str)
        else json.dumps(value, separators=(",", ":"), allow_nan=False)
    )
    renamed = frame.drop(columns=["top_risk_drivers"]).rename(columns=str.upper)
    return renamed.loc[:, SCORE_COLUMNS]


def validate_raw_locally(raw: pd.DataFrame) -> dict[str, Any]:
    repeated = int(raw.duplicated(list(RAW_COLUMNS[:8]), keep="first").sum())
    sheet_counts = raw.groupby("SOURCE_SHEET", observed=True).size().to_dict()
    checks = {
        "raw_row_count": int(len(raw)),
        "sheet_row_counts": {str(key): int(value) for key, value in sheet_counts.items()},
        "missing_customer_id_count": int(raw["CUSTOMER_ID"].isna().sum()),
        "cancelled_row_count": int(raw["INVOICE_NO"].str.startswith("C", na=False).sum()),
        "negative_quantity_row_count": int(raw["QUANTITY"].lt(0).sum()),
        "repeated_source_rows_beyond_first": repeated,
        "duplicate_ingestion_keys": int(
            raw.duplicated(["SOURCE_SHEET", "SOURCE_ROW_NUMBER"]).sum()
        ),
    }
    checks["passed"] = bool(
        checks["raw_row_count"] == EXPECTED_RAW_ROWS
        and checks["sheet_row_counts"] == EXPECTED_SHEET_ROWS
        and checks["missing_customer_id_count"] == EXPECTED_MISSING_CUSTOMERS
        and checks["cancelled_row_count"] == EXPECTED_CANCELLED_ROWS
        and checks["negative_quantity_row_count"] == EXPECTED_NEGATIVE_QUANTITY_ROWS
        and checks["repeated_source_rows_beyond_first"]
        == EXPECTED_REPEATED_ROWS_BEYOND_FIRST
        and checks["duplicate_ingestion_keys"] == 0
    )
    if not checks["passed"]:
        raise AssertionError(f"Raw workbook contract failed: {checks}")
    return checks


def _split_sql_statements(sql: str) -> list[str]:
    """Split DDL on real terminators while discarding SQL comments and blanks."""
    statements: list[str] = []
    current: list[str] = []
    index = 0
    quote: str | None = None
    line_comment = False
    block_comment = False

    while index < len(sql):
        char = sql[index]
        next_char = sql[index + 1] if index + 1 < len(sql) else ""

        if line_comment:
            if char in "\r\n":
                line_comment = False
                current.append(char)
            index += 1
            continue

        if block_comment:
            if char == "*" and next_char == "/":
                block_comment = False
                index += 2
            else:
                index += 1
            continue

        if quote is not None:
            current.append(char)
            if char == quote:
                if next_char == quote:
                    current.append(next_char)
                    index += 2
                    continue
                quote = None
            index += 1
            continue

        if char == "-" and next_char == "-":
            line_comment = True
            index += 2
            continue
        if char == "/" and next_char == "*":
            block_comment = True
            index += 2
            continue
        if char in ("'", '"'):
            quote = char
            current.append(char)
            index += 1
            continue
        if char == ";":
            statement = "".join(current).strip()
            if statement:
                statements.append(statement)
            current = []
            index += 1
            continue

        current.append(char)
        index += 1

    statement = "".join(current).strip()
    if statement:
        statements.append(statement)
    return statements


def execute_ddl(connection, ddl_path: Path = DDL_PATH) -> None:
    sql = ddl_path.read_text(encoding="utf-8")
    statements = _split_sql_statements(sql)
    with connection.cursor() as cursor:
        for statement in statements:
            cursor.execute(statement)


def _scalar(connection, sql: str) -> int:
    with connection.cursor() as cursor:
        cursor.execute(sql)
        return int(cursor.fetchone()[0])


def _write_pandas(connection, frame: pd.DataFrame, table_name: str, config: SnowflakeConfig) -> None:
    from snowflake.connector.pandas_tools import write_pandas

    success, chunks, rows, output = write_pandas(
        connection,
        frame,
        table_name,
        database=config.database,
        schema=config.schema,
        chunk_size=100_000,
        quote_identifiers=True,
        auto_create_table=False,
        overwrite=False,
    )
    if not success or rows != len(frame):
        raise RuntimeError(
            f"write_pandas failed or loaded a partial staging set: success={success}, "
            f"chunks={chunks}, rows={rows}, expected={len(frame)}, output={output!r}"
        )


RAW_STAGE_DDL = f"""
CREATE OR REPLACE TEMP TABLE {RAW_STAGE} (
    INVOICE_NO VARCHAR,
    STOCK_CODE VARCHAR,
    DESCRIPTION VARCHAR,
    QUANTITY NUMBER(38, 0),
    INVOICE_DATE TIMESTAMP_NTZ(9),
    UNIT_PRICE NUMBER(18, 6),
    CUSTOMER_ID NUMBER(38, 0),
    COUNTRY VARCHAR,
    SOURCE_SHEET VARCHAR NOT NULL,
    SOURCE_ROW_NUMBER NUMBER(38, 0) NOT NULL
)
"""

SCORE_STAGE_DDL = f"""
CREATE OR REPLACE TEMP TABLE {SCORE_STAGE} (
    CUSTOMER_ID NUMBER(38, 0) NOT NULL,
    SCORING_DATE DATE NOT NULL,
    CHURN_PROBABILITY_90D FLOAT,
    CHURN_PROBABILITY_180D FLOAT,
    CHURN_PROBABILITY_365D FLOAT,
    EXPECTED_REMAINING_LIFETIME_MONTHS FLOAT,
    PREDICTED_CLV_12M FLOAT,
    TOP_RISK_DRIVERS_JSON VARCHAR,
    MODEL_VERSION VARCHAR NOT NULL,
    MODEL_STATUS VARCHAR NOT NULL,
    PROBABILITY_USE VARCHAR NOT NULL,
    SCORED_AT_TIMESTAMP TIMESTAMP_TZ(9) NOT NULL
)
"""


def raw_merge_sql(config: SnowflakeConfig) -> str:
    target = config.qualified_table(RAW_TABLE)
    source = config.qualified_table(RAW_STAGE)
    updates = ",\n        ".join(f"t.{name} = s.{name}" for name in RAW_COLUMNS[:8])
    columns = ", ".join(RAW_COLUMNS)
    values = ", ".join(f"s.{name}" for name in RAW_COLUMNS)
    return f"""
MERGE INTO {target} t
USING {source} s
ON t.SOURCE_SHEET = s.SOURCE_SHEET
AND t.SOURCE_ROW_NUMBER = s.SOURCE_ROW_NUMBER
WHEN MATCHED THEN UPDATE SET
        {updates},
        t.INGESTED_AT = CURRENT_TIMESTAMP()
WHEN NOT MATCHED THEN INSERT ({columns})
VALUES ({values})
""".strip()


def score_merge_sql(config: SnowflakeConfig) -> str:
    target = config.qualified_table(SCORE_TABLE)
    source = config.qualified_table(SCORE_STAGE)
    return f"""
MERGE INTO {target} t
USING {source} s
ON t.CUSTOMER_ID = s.CUSTOMER_ID
AND t.SCORING_DATE = s.SCORING_DATE
AND t.MODEL_VERSION = s.MODEL_VERSION
WHEN MATCHED THEN UPDATE SET
    t.CHURN_PROBABILITY_90D = s.CHURN_PROBABILITY_90D,
    t.CHURN_PROBABILITY_180D = s.CHURN_PROBABILITY_180D,
    t.CHURN_PROBABILITY_365D = s.CHURN_PROBABILITY_365D,
    t.EXPECTED_REMAINING_LIFETIME_MONTHS = s.EXPECTED_REMAINING_LIFETIME_MONTHS,
    t.PREDICTED_CLV_12M = s.PREDICTED_CLV_12M,
    t.TOP_RISK_DRIVERS = PARSE_JSON(s.TOP_RISK_DRIVERS_JSON),
    t.MODEL_STATUS = s.MODEL_STATUS,
    t.PROBABILITY_USE = s.PROBABILITY_USE,
    t.SCORED_AT_TIMESTAMP = s.SCORED_AT_TIMESTAMP,
    t.LOADED_AT = CURRENT_TIMESTAMP()
WHEN NOT MATCHED THEN INSERT (
    CUSTOMER_ID, SCORING_DATE, CHURN_PROBABILITY_90D, CHURN_PROBABILITY_180D,
    CHURN_PROBABILITY_365D, EXPECTED_REMAINING_LIFETIME_MONTHS, PREDICTED_CLV_12M,
    TOP_RISK_DRIVERS, MODEL_VERSION, MODEL_STATUS, PROBABILITY_USE, SCORED_AT_TIMESTAMP
)
VALUES (
    s.CUSTOMER_ID, s.SCORING_DATE, s.CHURN_PROBABILITY_90D, s.CHURN_PROBABILITY_180D,
    s.CHURN_PROBABILITY_365D, s.EXPECTED_REMAINING_LIFETIME_MONTHS, s.PREDICTED_CLV_12M,
    PARSE_JSON(s.TOP_RISK_DRIVERS_JSON), s.MODEL_VERSION, s.MODEL_STATUS,
    s.PROBABILITY_USE, s.SCORED_AT_TIMESTAMP
)
""".strip()


def _execute_twice_and_assert_stable(
    connection, merge_sql: str, target: str, expected_count: int
) -> dict[str, int]:
    before = _scalar(connection, f"SELECT COUNT(*) FROM {target}")
    with connection.cursor() as cursor:
        cursor.execute(merge_sql)
    after_first = _scalar(connection, f"SELECT COUNT(*) FROM {target}")
    with connection.cursor() as cursor:
        cursor.execute(merge_sql)
    after_second = _scalar(connection, f"SELECT COUNT(*) FROM {target}")
    if after_first != expected_count or after_second != after_first:
        raise AssertionError(
            f"Idempotency failed for {target}: before={before}, first={after_first}, "
            f"second={after_second}, expected={expected_count}"
        )
    return {
        "row_count_before": before,
        "row_count_after_first_merge": after_first,
        "row_count_after_second_merge": after_second,
        "second_merge_row_count_change": after_second - after_first,
    }


def upload_raw(connection, config: SnowflakeConfig, raw: pd.DataFrame) -> dict[str, int]:
    validate_raw_locally(raw)
    target = config.qualified_table(RAW_TABLE)
    stage = config.qualified_table(RAW_STAGE)
    with connection.cursor() as cursor:
        cursor.execute(RAW_STAGE_DDL)
    _write_pandas(connection, raw, RAW_STAGE, config)
    stage_count = _scalar(connection, f"SELECT COUNT(*) FROM {stage}")
    duplicate_stage_keys = _scalar(
        connection,
        f"""SELECT COUNT(*) FROM (
            SELECT SOURCE_SHEET, SOURCE_ROW_NUMBER
            FROM {stage}
            GROUP BY SOURCE_SHEET, SOURCE_ROW_NUMBER
            HAVING COUNT(*) > 1
        )""",
    )
    if stage_count != EXPECTED_RAW_ROWS or duplicate_stage_keys:
        raise AssertionError(
            f"Raw stage invalid: rows={stage_count}, duplicate_keys={duplicate_stage_keys}"
        )
    result = _execute_twice_and_assert_stable(
        connection, raw_merge_sql(config), target, EXPECTED_RAW_ROWS
    )
    result.update({"staging_rows": stage_count, "staging_duplicate_keys": duplicate_stage_keys})
    connection.commit()
    return result


def upload_scores(connection, config: SnowflakeConfig, scores: pd.DataFrame) -> dict[str, int]:
    target = config.qualified_table(SCORE_TABLE)
    stage = config.qualified_table(SCORE_STAGE)
    with connection.cursor() as cursor:
        cursor.execute(SCORE_STAGE_DDL)
    _write_pandas(connection, scores, SCORE_STAGE, config)
    stage_count = _scalar(connection, f"SELECT COUNT(*) FROM {stage}")
    invalid_json = _scalar(
        connection,
        f"SELECT COUNT(*) FROM {stage} WHERE CHECK_JSON(TOP_RISK_DRIVERS_JSON) IS NOT NULL",
    )
    duplicate_stage_keys = _scalar(
        connection,
        f"""SELECT COUNT(*) FROM (
            SELECT CUSTOMER_ID, SCORING_DATE, MODEL_VERSION
            FROM {stage}
            GROUP BY CUSTOMER_ID, SCORING_DATE, MODEL_VERSION
            HAVING COUNT(*) > 1
        )""",
    )
    if stage_count != EXPECTED_SCORE_ROWS or invalid_json or duplicate_stage_keys:
        raise AssertionError(
            f"Score stage invalid: rows={stage_count}, invalid_json={invalid_json}, "
            f"duplicate_keys={duplicate_stage_keys}"
        )
    result = _execute_twice_and_assert_stable(
        connection, score_merge_sql(config), target, EXPECTED_SCORE_ROWS
    )
    result.update(
        {
            "staging_rows": stage_count,
            "staging_invalid_json": invalid_json,
            "staging_duplicate_keys": duplicate_stage_keys,
        }
    )
    connection.commit()
    return result


def validation_queries(config: SnowflakeConfig) -> list[dict[str, Any]]:
    raw = config.qualified_table(RAW_TABLE)
    score = config.qualified_table(SCORE_TABLE)
    return [
        {"name": "raw_row_count", "expected": EXPECTED_RAW_ROWS, "sql": f"SELECT COUNT(*) FROM {raw}"},
        {"name": "first_sheet_row_count", "expected": 525_461, "sql": f"SELECT COUNT(*) FROM {raw} WHERE SOURCE_SHEET = 'Year 2009-2010'"},
        {"name": "second_sheet_row_count", "expected": 541_910, "sql": f"SELECT COUNT(*) FROM {raw} WHERE SOURCE_SHEET = 'Year 2010-2011'"},
        {"name": "missing_customer_id_count", "expected": EXPECTED_MISSING_CUSTOMERS, "sql": f"SELECT COUNT(*) FROM {raw} WHERE CUSTOMER_ID IS NULL"},
        {"name": "cancelled_row_count", "expected": EXPECTED_CANCELLED_ROWS, "sql": f"SELECT COUNT(*) FROM {raw} WHERE STARTSWITH(INVOICE_NO, 'C')"},
        {"name": "negative_quantity_row_count", "expected": EXPECTED_NEGATIVE_QUANTITY_ROWS, "sql": f"SELECT COUNT(*) FROM {raw} WHERE QUANTITY < 0"},
        {"name": "raw_duplicate_ingestion_keys", "expected": 0, "sql": f"""SELECT COUNT(*) FROM (
            SELECT SOURCE_SHEET, SOURCE_ROW_NUMBER FROM {raw}
            GROUP BY SOURCE_SHEET, SOURCE_ROW_NUMBER HAVING COUNT(*) > 1
        )"""},
        {"name": "repeated_source_rows_beyond_first", "expected": EXPECTED_REPEATED_ROWS_BEYOND_FIRST, "sql": f"""SELECT COUNT(*) FROM (
            SELECT ROW_NUMBER() OVER (
                PARTITION BY INVOICE_NO, STOCK_CODE, DESCRIPTION, QUANTITY, INVOICE_DATE,
                             UNIT_PRICE, CUSTOMER_ID, COUNTRY
                ORDER BY SOURCE_SHEET, SOURCE_ROW_NUMBER
            ) AS OCCURRENCE_NUMBER
            FROM {raw}
        ) WHERE OCCURRENCE_NUMBER > 1"""},
        {"name": "scoring_table_row_count", "expected": EXPECTED_SCORE_ROWS, "sql": f"SELECT COUNT(*) FROM {score}"},
        {"name": "score_duplicate_merge_keys", "expected": 0, "sql": f"""SELECT COUNT(*) FROM (
            SELECT CUSTOMER_ID, SCORING_DATE, MODEL_VERSION FROM {score}
            GROUP BY CUSTOMER_ID, SCORING_DATE, MODEL_VERSION HAVING COUNT(*) > 1
        )"""},
        {"name": "score_probabilities_out_of_range", "expected": 0, "sql": f"""SELECT COUNT(*) FROM {score}
            WHERE CHURN_PROBABILITY_90D IS NULL OR CHURN_PROBABILITY_90D < 0 OR CHURN_PROBABILITY_90D > 1
               OR CHURN_PROBABILITY_180D IS NULL OR CHURN_PROBABILITY_180D < 0 OR CHURN_PROBABILITY_180D > 1"""},
        {"name": "unapproved_financial_fields_non_null", "expected": 0, "sql": f"""SELECT COUNT(*) FROM {score}
            WHERE CHURN_PROBABILITY_365D IS NOT NULL
               OR EXPECTED_REMAINING_LIFETIME_MONTHS IS NOT NULL
               OR PREDICTED_CLV_12M IS NOT NULL"""},
        {"name": "invalid_governance_rows", "expected": 0, "sql": f"""SELECT COUNT(*) FROM {score}
            WHERE MODEL_STATUS <> 'NOT_APPROVED_FOR_CLV' OR PROBABILITY_USE <> 'RESEARCH_ONLY'"""},
        {"name": "invalid_top_risk_driver_json", "expected": 0, "sql": f"""SELECT COUNT(*) FROM {score}
            WHERE TOP_RISK_DRIVERS IS NOT NULL
              AND (CHECK_JSON(TO_JSON(TOP_RISK_DRIVERS)) IS NOT NULL OR TYPEOF(TOP_RISK_DRIVERS) <> 'ARRAY')"""},
    ]


def run_snowflake_validation(connection, config: SnowflakeConfig) -> dict[str, Any]:
    results = []
    for item in validation_queries(config):
        actual = _scalar(connection, item["sql"])
        results.append(
            {
                "name": item["name"],
                "expected": item["expected"],
                "actual": actual,
                "passed": actual == item["expected"],
                "sql": item["sql"],
            }
        )
    payload = {
        "status": "SUCCEEDED" if all(item["passed"] for item in results) else "FAILED",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "database": config.database,
        "schema": config.schema,
        "raw_table": RAW_TABLE,
        "score_table": SCORE_TABLE,
        "checks": results,
    }
    write_json(OUTPUT_DIR / "phase8_snowflake_validation_results.json", payload)
    if payload["status"] != "SUCCEEDED":
        failures = [item for item in results if not item["passed"]]
        raise AssertionError(f"Snowflake validation failed: {failures}")
    return payload


def run_local_contract_validation(raw: pd.DataFrame | None = None) -> dict[str, Any]:
    raw_frame = load_raw_workbook() if raw is None else raw
    raw_checks = validate_raw_locally(raw_frame)
    scores = _read_scores()
    score_checks = validate_scores(scores)
    payload = {
        "status": "LOCAL_CONTRACTS_PASSED",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "snowflake_execution": "NOT_ATTEMPTED",
        "raw_source": str(WORKBOOK),
        "score_source": str(SCORE_PATH if SCORE_PATH.exists() else SCORE_CSV_PATH),
        "raw_checks": raw_checks,
        "score_checks": score_checks,
        "governance": {
            "model_status": "NOT_APPROVED_FOR_CLV",
            "probability_use": "RESEARCH_ONLY",
            "financial_clv_withheld": True,
            "survival_model_clv_calculated": False,
        },
    }
    write_json(OUTPUT_DIR / "phase8_local_validation_results.json", payload)
    return payload

