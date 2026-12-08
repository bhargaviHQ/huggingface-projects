"""Database schemas as tables and columns, parsed by DuckDB itself.

The text-to-SQL prompts in duckdb-text2sql contain a schema as CREATE TABLE statements, as written
by `SELECT sql FROM duckdb_tables()`. Running those statements in an empty in-memory DuckDB gives the
tables and columns exactly as DuckDB resolves them (quoting, case, types), and `ddl()` writes any
subset back in the same format, which is what a retriever hands to the SQL model.

Names are matched case-insensitively, like DuckDB does: keys are lower case, and the original
spelling is kept for display.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb


@dataclass(frozen=True)
class Column:
    name: str
    type: str


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    sql: str  # CREATE TABLE statement as DuckDB writes it, without the trailing ';'


class Schema:
    def __init__(self, tables: list[Table]):
        self.tables: dict[str, Table] = {t.name.lower(): t for t in tables}

    @classmethod
    def from_ddl(cls, ddl: str) -> Schema:
        with duckdb.connect() as con:
            con.execute(ddl)
            rows = con.execute("SELECT table_name, sql FROM duckdb_tables() ORDER BY table_name").fetchall()
            cols = con.execute("SELECT table_name, column_name, data_type FROM duckdb_columns() "
                               "ORDER BY table_name, column_index").fetchall()
        by_table: dict[str, list[Column]] = {}
        for table, name, type_ in cols:
            by_table.setdefault(table, []).append(Column(name, type_))
        return cls([Table(name, tuple(by_table.get(name, [])), sql.rstrip(";")) for name, sql in rows])

    def __len__(self) -> int:
        return len(self.tables)

    def __contains__(self, table: str) -> bool:
        return table.lower() in self.tables

    def table_names(self) -> list[str]:
        return sorted(self.tables)

    def columns(self) -> set[str]:
        """Every column as 'table.column', lower case."""
        return {f"{k}.{c.name.lower()}" for k, t in self.tables.items() for c in t.columns}

    def ddl(self, tables: list[str] | None = None) -> str:
        """CREATE TABLE statements for `tables` (all by default), in the order given.

        Same text as duckdb-text2sql's schema_ddl, so it can go straight into its prompt."""
        keys = [t.lower() for t in tables] if tables is not None else self.table_names()
        unknown = [k for k in keys if k not in self.tables]
        if unknown:
            raise KeyError(f"not in the schema: {', '.join(unknown)}")
        return "\n".join(self.tables[k].sql + ";;" for k in keys)
