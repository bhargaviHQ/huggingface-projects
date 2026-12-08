"""The tables and columns a reference query uses: the labels a retriever is scored against.

Columns are resolved with sqlglot's optimizer: `qualify` attaches every column to the table it comes
from, using the schema, and the query's scopes map table aliases and CTEs back to real tables. A
column read from a CTE or subquery counts where the CTE reads it, so `WITH x AS (SELECT a FROM t)
SELECT a FROM x` uses t.a.

Tables are also taken independently from DuckDB's own parser (`json_serialize_sql`), and
`check_tables` compares the two, so a sqlglot mistake on some query shows up instead of becoming a
wrong label.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

from .schema import Schema


@dataclass(frozen=True)
class Gold:
    tables: frozenset[str]  # lower case table names
    columns: frozenset[str]  # lower case 'table.column'


def _sqlglot_schema(schema: Schema) -> dict[str, dict[str, str]]:
    return {k: {c.name.lower(): c.type for c in t.columns} for k, t in schema.tables.items()}


def gold(sql: str, schema: Schema) -> Gold:
    """Tables and columns that `sql` reads. Raises ValueError if sqlglot cannot resolve the query."""
    try:
        tree = qualify(sqlglot.parse_one(sql, dialect="duckdb"), schema=_sqlglot_schema(schema), dialect="duckdb")
    except (sqlglot.errors.SqlglotError, KeyError) as e:
        raise ValueError(f"cannot resolve: {e}") from e
    tables: set[str] = set()
    columns: set[str] = set()
    for scope in traverse_scope(tree):
        for source in scope.sources.values():
            if isinstance(source, exp.Table) and source.name.lower() in schema:
                tables.add(source.name.lower())
        for col in scope.columns:
            source = scope.sources.get(col.table)
            if isinstance(source, exp.Table) and source.name.lower() in schema:
                columns.add(f"{source.name.lower()}.{col.name.lower()}")
    unknown = {c for c in columns if c not in schema.columns()}
    if unknown:
        raise ValueError(f"columns not in the schema: {sorted(unknown)}")
    return Gold(frozenset(tables), frozenset(columns))


def _base_tables(node) -> set[str]:
    found = set()
    if isinstance(node, dict):
        if node.get("type") == "BASE_TABLE" and node.get("table_name"):
            found.add(node["table_name"].lower())
        for v in node.values():
            found |= _base_tables(v)
    elif isinstance(node, list):
        for v in node:
            found |= _base_tables(v)
    return found


def duckdb_tables(sql: str, schema: Schema, con: duckdb.DuckDBPyConnection | None = None) -> frozenset[str]:
    """Tables referenced by `sql` according to DuckDB's parser (CTE names are dropped via the schema)."""
    con = con or duckdb.connect()
    tree = json.loads(con.execute("SELECT json_serialize_sql(?::VARCHAR)", [sql]).fetchone()[0])
    if tree.get("error"):
        raise ValueError(tree.get("error_message", "parse error"))
    return frozenset(t for t in _base_tables(tree) if t in schema)


def check_tables(sql: str, schema: Schema, labels: Gold, con: duckdb.DuckDBPyConnection | None = None) -> bool:
    """True when DuckDB's parser finds the same tables as the sqlglot labels."""
    return duckdb_tables(sql, schema, con) == labels.tables
