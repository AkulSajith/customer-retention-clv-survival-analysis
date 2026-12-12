"""Create Phase 8 tables and idempotently load frozen governed research scores."""

from __future__ import annotations

import json

from src.phase8 import execute_ddl, prepare_scores, upload_scores
from src.snowflake_config import SnowflakeConfig


def main() -> None:
    config = SnowflakeConfig.from_environment()
    scores = prepare_scores()
    with config.connect() as connection:
        execute_ddl(connection)
        result = upload_scores(connection, config, scores)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

