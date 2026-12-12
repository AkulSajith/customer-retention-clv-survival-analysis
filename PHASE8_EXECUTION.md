# Phase 8 governed Snowflake execution

## Current state

The local source and scoring contracts pass. Snowflake has **not** been contacted because the required environment variables are absent. `outputs/phase8_snowflake_execution_status.json` is the authoritative execution record; it must say `SUCCEEDED` only after the remote validation queries run successfully.

## Prerequisites

Use Python 3.11 and install the pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a Snowflake trial account and provision a warehouse, database, schema, role, and user. The role needs `USAGE` on the warehouse, database, and schema plus `CREATE TABLE` and table DML rights in the target schema. Set the seven values in the current PowerShell session; do not create a committed credential file:

```powershell
$env:SNOWFLAKE_ACCOUNT = "<account_identifier>"
$env:SNOWFLAKE_USER = "<user>"
$env:SNOWFLAKE_PASSWORD = "<password>"
$env:SNOWFLAKE_WAREHOUSE = "<warehouse>"
$env:SNOWFLAKE_DATABASE = "<database>"
$env:SNOWFLAKE_SCHEMA = "<schema>"
$env:SNOWFLAKE_ROLE = "<role>"
```

The database, schema, warehouse, and role values must be conventional unquoted Snowflake identifiers. Credential values are read only from the process environment and are never printed or persisted. `.env`, private keys, and common credential files are ignored; `.env.example` intentionally contains names only.

The implementation follows Snowflake's Python connector `write_pandas` path, which stages Parquet and issues `PUT`/`COPY INTO`, and its documented `MERGE` semantics. Each temporary staging set is asserted unique on the MERGE key before execution, preventing ambiguous source matches. JSON is checked in staging and converted with `PARSE_JSON` into `VARIANT`.

Official references:

- [Python connector and `write_pandas`](https://docs.snowflake.com/en/developer-guide/python-connector/python-connector-api)
- [Snowflake `MERGE`](https://docs.snowflake.com/en/sql-reference/sql/merge)
- [`CHECK_JSON`](https://docs.snowflake.com/en/sql-reference/functions/check_json) and [`PARSE_JSON`](https://docs.snowflake.com/en/sql-reference/functions/parse_json)

## Run order

Recommended single command:

```powershell
.\.venv\Scripts\python.exe 08_snowflake_delivery.py
```

This command:

1. Revalidates the complete workbook and frozen score artifact locally.
2. Creates the two tables with `CREATE TABLE IF NOT EXISTS`.
3. Uploads all raw rows to a temporary stage and MERGEs on `(source_sheet, source_row_number)`.
4. Repeats that MERGE and asserts the target row count does not change.
5. Uploads governed scores to a temporary stage, checks JSON, and MERGEs on `(customer_id, scoring_date, model_version)`.
6. Repeats that MERGE and asserts the target row count does not change.
7. Runs every acceptance query and persists actual versus expected results to `outputs/phase8_snowflake_validation_results.json`.

The steps can also be run separately:

```powershell
.\.venv\Scripts\python.exe 08a_upload_raw_to_snowflake.py
.\.venv\Scripts\python.exe 08b_upload_governed_scores.py
.\.venv\Scripts\python.exe 08c_validate_snowflake_delivery.py
```

Do not treat upload-script completion alone as acceptance. Success requires `phase8_snowflake_validation_results.json` to have `status: "SUCCEEDED"` and every check to have `passed: true`. A numeric or timestamp discrepancy is a failed delivery requiring investigation; assertions must not be relaxed.

## Objects and recovery behavior

The selected schema receives:

- `<DATABASE>.<SCHEMA>.RAW_ONLINE_RETAIL_II`
- `<DATABASE>.<SCHEMA>.GOVERNED_CUSTOMER_SCORES`

The loader never truncates or replaces either target. Matching keys are updated and new keys are inserted. An unexpected extra row makes exact-count validation fail; it is not silently deleted. Staging tables are temporary and session-scoped.

