"""Run and persist all Phase 8 Snowflake acceptance queries."""

from __future__ import annotations

import json

from src.phase8 import run_snowflake_validation
from src.snowflake_config import SnowflakeConfig


def main() -> None:
    config = SnowflakeConfig.from_environment()
    with config.connect() as connection:
        result = run_snowflake_validation(connection, config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

