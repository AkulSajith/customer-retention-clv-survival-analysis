"""Create Phase 8 tables and idempotently load the complete raw workbook."""

from __future__ import annotations

import json

from src.phase8 import execute_ddl, load_raw_workbook, upload_raw
from src.snowflake_config import SnowflakeConfig


def main() -> None:
    config = SnowflakeConfig.from_environment()
    raw = load_raw_workbook()
    with config.connect() as connection:
        execute_ddl(connection)
        result = upload_raw(connection, config, raw)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

