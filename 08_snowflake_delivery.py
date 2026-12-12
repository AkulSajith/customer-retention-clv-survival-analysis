"""Run Phase 8 locally, then execute Snowflake delivery when credentials exist."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from src.phase8 import (
    OUTPUT_DIR,
    execute_ddl,
    load_raw_workbook,
    prepare_scores,
    run_local_contract_validation,
    run_snowflake_validation,
    upload_raw,
    upload_scores,
    write_json,
)
from src.snowflake_config import SnowflakeConfig, missing_environment_variables


def main() -> None:
    local = run_local_contract_validation()
    missing = missing_environment_variables()
    if missing:
        status = {
            "status": "NOT_EXECUTED_MISSING_CREDENTIALS",
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "missing_environment_variables": missing,
            "local_contract_validation": local["status"],
            "snowflake_connection_attempted": False,
            "snowflake_ddl_executed": False,
            "snowflake_upload_executed": False,
            "snowflake_validation_queries_executed": False,
            "claim_of_success": False,
        }
        write_json(OUTPUT_DIR / "phase8_snowflake_execution_status.json", status)
        print(json.dumps(status, indent=2))
        return

    config = SnowflakeConfig.from_environment()
    raw = load_raw_workbook()
    scores = prepare_scores()
    with config.connect() as connection:
        execute_ddl(connection)
        raw_upload = upload_raw(connection, config, raw)
        score_upload = upload_scores(connection, config, scores)
        validation = run_snowflake_validation(connection, config)
    status = {
        "status": "SUCCEEDED",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "snowflake_connection_attempted": True,
        "snowflake_ddl_executed": True,
        "snowflake_upload_executed": True,
        "snowflake_validation_queries_executed": True,
        "claim_of_success": True,
        "raw_upload": raw_upload,
        "score_upload": score_upload,
        "validation_status": validation["status"],
    }
    write_json(OUTPUT_DIR / "phase8_snowflake_execution_status.json", status)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()

