"""Local tests for Phase 8 governance and Snowflake SQL contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.phase8 import (
    DDL_PATH,
    EXPECTED_SCORE_ROWS,
    execute_ddl,
    prepare_scores,
    raw_merge_sql,
    score_merge_sql,
    validate_scores,
    validation_queries,
)
from src.snowflake_config import (
    ENVIRONMENT_VARIABLES,
    MissingSnowflakeConfiguration,
    SnowflakeConfig,
    missing_environment_variables,
    normalize_identifier,
)


ROOT = Path(__file__).resolve().parents[1]


def sample_config() -> SnowflakeConfig:
    return SnowflakeConfig(
        account="account",
        user="user",
        password="secret",
        warehouse="WAREHOUSE",
        database="DATABASE",
        schema="SCHEMA",
        role="ROLE",
    )


def test_missing_environment_variables_are_names_only() -> None:
    environment = {name: "" for name in ENVIRONMENT_VARIABLES}
    assert missing_environment_variables(environment) == list(ENVIRONMENT_VARIABLES)
    with pytest.raises(MissingSnowflakeConfiguration) as error:
        SnowflakeConfig.from_environment(environment)
    assert "secret" not in str(error.value)


def test_identifiers_are_restricted_and_normalized() -> None:
    assert normalize_identifier("analytics_role", "ROLE") == "ANALYTICS_ROLE"
    with pytest.raises(ValueError):
        normalize_identifier("db; DROP TABLE x", "DATABASE")


def test_ddl_has_governed_types_and_keys() -> None:
    sql = DDL_PATH.read_text(encoding="utf-8").upper()
    assert "TOP_RISK_DRIVERS VARIANT" in sql
    assert "PRIMARY KEY (SOURCE_SHEET, SOURCE_ROW_NUMBER)" in sql
    assert "PRIMARY KEY (CUSTOMER_ID, SCORING_DATE, MODEL_VERSION)" in sql
    assert "CREATE OR REPLACE TABLE" not in sql


def test_execute_ddl_skips_comments_and_blank_fragments() -> None:
    calls: list[str] = []

    class RecordingCursor:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def execute(self, statement: str) -> None:
            calls.append(statement)

    class RecordingConnection:
        def cursor(self) -> RecordingCursor:
            return RecordingCursor()

    class DdlText:
        def read_text(self, encoding: str) -> str:
            assert encoding == "utf-8"
            return """
        -- A comment containing a semicolon; it is not a statement.
        ;

        CREATE TABLE IF NOT EXISTS FIRST_TABLE (VALUE VARCHAR);

        /* A block comment; also not a statement. */
        ; ;
        CREATE TABLE IF NOT EXISTS SECOND_TABLE (VALUE VARCHAR);
        """

    execute_ddl(RecordingConnection(), DdlText())

    assert calls == [
        "CREATE TABLE IF NOT EXISTS FIRST_TABLE (VALUE VARCHAR)",
        "CREATE TABLE IF NOT EXISTS SECOND_TABLE (VALUE VARCHAR)",
    ]
    assert all(statement.strip() for statement in calls)


def test_merges_use_frozen_keys_and_parse_json() -> None:
    config = sample_config()
    raw_sql = raw_merge_sql(config)
    score_sql = score_merge_sql(config)
    assert "t.SOURCE_SHEET = s.SOURCE_SHEET" in raw_sql
    assert "t.SOURCE_ROW_NUMBER = s.SOURCE_ROW_NUMBER" in raw_sql
    assert "t.CUSTOMER_ID = s.CUSTOMER_ID" in score_sql
    assert "t.SCORING_DATE = s.SCORING_DATE" in score_sql
    assert "t.MODEL_VERSION = s.MODEL_VERSION" in score_sql
    assert "PARSE_JSON(s.TOP_RISK_DRIVERS_JSON)" in score_sql


def test_frozen_score_artifact_contract_and_preparation() -> None:
    csv_path = ROOT / "outputs" / "phase7_scoring_candidate_2011_05_31_v1.csv"
    frame = pd.read_csv(csv_path)
    checks = validate_scores(frame)
    assert checks["passed"]
    assert checks["rows"] == EXPECTED_SCORE_ROWS
    prepared = prepare_scores()
    assert len(prepared) == EXPECTED_SCORE_ROWS
    assert prepared["CHURN_PROBABILITY_365D"].isna().all()
    assert prepared["EXPECTED_REMAINING_LIFETIME_MONTHS"].isna().all()
    assert prepared["PREDICTED_CLV_12M"].isna().all()
    assert prepared["MODEL_STATUS"].eq("NOT_APPROVED_FOR_CLV").all()
    assert prepared["PROBABILITY_USE"].eq("RESEARCH_ONLY").all()
    assert prepared["TOP_RISK_DRIVERS_JSON"].map(json.loads).map(type).eq(list).all()


def test_validation_registry_contains_all_required_acceptance_checks() -> None:
    names = {item["name"] for item in validation_queries(sample_config())}
    required = {
        "raw_row_count",
        "first_sheet_row_count",
        "second_sheet_row_count",
        "missing_customer_id_count",
        "cancelled_row_count",
        "negative_quantity_row_count",
        "scoring_table_row_count",
        "score_duplicate_merge_keys",
        "score_probabilities_out_of_range",
        "unapproved_financial_fields_non_null",
        "invalid_governance_rows",
        "invalid_top_risk_driver_json",
    }
    assert required.issubset(names)

