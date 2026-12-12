"""Snowflake connection configuration loaded exclusively from environment variables."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Mapping


ENVIRONMENT_VARIABLES = (
    "SNOWFLAKE_ACCOUNT",
    "SNOWFLAKE_USER",
    "SNOWFLAKE_PASSWORD",
    "SNOWFLAKE_WAREHOUSE",
    "SNOWFLAKE_DATABASE",
    "SNOWFLAKE_SCHEMA",
    "SNOWFLAKE_ROLE",
)

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")


class MissingSnowflakeConfiguration(RuntimeError):
    """Raised when one or more required environment variables are absent."""


def _required(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name, "").strip()
    if not value:
        raise MissingSnowflakeConfiguration(name)
    return value


def normalize_identifier(value: str, variable_name: str) -> str:
    """Accept conventional unquoted identifiers and normalize them for Snowflake."""
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(
            f"{variable_name} must be an unquoted Snowflake identifier containing only "
            "letters, digits, underscores, or dollar signs and cannot start with a digit"
        )
    return value.upper()


def quote_identifier(value: str) -> str:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"Unsafe Snowflake identifier: {value!r}")
    return f'"{value.upper()}"'


def missing_environment_variables(environment: Mapping[str, str] | None = None) -> list[str]:
    source = os.environ if environment is None else environment
    return [name for name in ENVIRONMENT_VARIABLES if not source.get(name, "").strip()]


@dataclass(frozen=True)
class SnowflakeConfig:
    account: str
    user: str
    password: str
    warehouse: str
    database: str
    schema: str
    role: str

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str] | None = None
    ) -> "SnowflakeConfig":
        source = os.environ if environment is None else environment
        missing = missing_environment_variables(source)
        if missing:
            raise MissingSnowflakeConfiguration(
                "Missing required Snowflake environment variables: " + ", ".join(missing)
            )
        return cls(
            account=_required(source, "SNOWFLAKE_ACCOUNT"),
            user=_required(source, "SNOWFLAKE_USER"),
            password=_required(source, "SNOWFLAKE_PASSWORD"),
            warehouse=normalize_identifier(
                _required(source, "SNOWFLAKE_WAREHOUSE"), "SNOWFLAKE_WAREHOUSE"
            ),
            database=normalize_identifier(
                _required(source, "SNOWFLAKE_DATABASE"), "SNOWFLAKE_DATABASE"
            ),
            schema=normalize_identifier(
                _required(source, "SNOWFLAKE_SCHEMA"), "SNOWFLAKE_SCHEMA"
            ),
            role=normalize_identifier(_required(source, "SNOWFLAKE_ROLE"), "SNOWFLAKE_ROLE"),
        )

    def qualified_table(self, table_name: str) -> str:
        return ".".join(
            quote_identifier(name) for name in (self.database, self.schema, table_name)
        )

    def connect(self):
        """Create a connector session without exposing any credential value."""
        import snowflake.connector

        return snowflake.connector.connect(
            account=self.account,
            user=self.user,
            password=self.password,
            warehouse=self.warehouse,
            database=self.database,
            schema=self.schema,
            role=self.role,
            session_parameters={
                "QUERY_TAG": "online_retail_phase8_governed_delivery",
                "ERROR_ON_NONDETERMINISTIC_MERGE": True,
            },
        )

