"""Execution-based comparison of query results.

Two results match when they contain the same rows. Rules:
- numbers compare after rounding to 2 decimals (int 3 == float 3.0 == Decimal('3.00'))
- dates/timestamps compare by ISO string; a midnight timestamp equals the same date
- a missing value, a number, a boolean and a text never equal each other: NULL is not the text 'NULL',
  3 is not the text '3.0' and TRUE is not 1
- column order and column names are ignored (values within a row are compared as a multiset),
  but the number of columns must match
- row order matters only when the question asks for an ordering (``ordered=True``)
"""

from __future__ import annotations

import datetime as dt
import sys
import threading
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

Row = tuple[Any, ...]


def _norm_value(v: Any) -> str:
    """The value as text that starts with its kind, so values of different kinds never look the same."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return f"bool:{v}"
    if isinstance(v, (int, float, Decimal)):
        f = round(float(v), 2)
        return f"number:{0.0 if f == 0 else f!r}"  # avoid "-0.0"
    if isinstance(v, dt.datetime) and v.time() == dt.time(0) and v.tzinfo is None:
        v = v.date()  # midnight timestamp == date (e.g. date_trunc output)
    if isinstance(v, (dt.datetime, dt.date, dt.time)):
        return f"text:{v.isoformat()}"  # equal to the same date as text
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_norm_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(f"{k}:{_norm_value(x)}" for k, x in sorted(v.items())) + "}"
    return f"text:{v}"


def _norm_row(row: Row) -> tuple[str, ...]:
    return tuple(sorted(_norm_value(v) for v in row))


def results_match(gold: list[Row], pred: list[Row], ordered: bool) -> bool:
    if len(gold) != len(pred):
        return False
    if gold and len(gold[0]) != len(pred[0]):
        return False
    g, p = [_norm_row(r) for r in gold], [_norm_row(r) for r in pred]
    return g == p if ordered else Counter(g) == Counter(p)


class UnsafeQuery(ValueError):
    """The SQL is not a single read-only query."""


# For SQL written by a model: no files, network, extensions or other databases, and the settings
# cannot be changed back from SQL. The database itself is opened read-only.
SANDBOX_CONFIG = {"enable_external_access": False, "lock_configuration": True}


def run_query(db_path: Path, sql: str, timeout_s: float = 10.0, threads: int | None = None,
              sandbox: bool = False, max_rows: int | None = None) -> list[Row]:
    """Run SQL read-only against a database; raises on error or timeout. threads=1 makes the
    order of unordered results (and which tied row a LIMIT keeps) the same on every run.

    sandbox=True is for untrusted SQL: external access is disabled and the text must be exactly one
    SELECT-type statement (DuckDB would otherwise run every statement in "SELECT 1; SELECT 2").
    max_rows stops fetching after that many rows, so a runaway join cannot exhaust memory.

    In a browser (Pyodide) there are no threads, so timeout_s is not enforced here: the page has to
    stop the worker that runs the query."""
    return query_table(db_path, sql, timeout_s, threads, sandbox, max_rows)[1]


def query_table(db_path: Path, sql: str, timeout_s: float = 10.0, threads: int | None = None,
                sandbox: bool = False, max_rows: int | None = None) -> tuple[list[str], list[Row]]:
    """Like run_query, but also returns the column names."""
    config = dict(SANDBOX_CONFIG) if sandbox else {}
    if threads is not None:
        config["threads"] = int(threads)  # set at connect: a locked configuration rejects SET later
    with duckdb.connect(str(db_path), read_only=True, config=config) as con:
        if sandbox:
            statements = con.extract_statements(sql)
            if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                raise UnsafeQuery("expected exactly one SELECT statement")
        timer = threading.Timer(timeout_s, con.interrupt)
        if sys.platform != "emscripten":
            timer.start()
        try:
            result = con.execute(sql)
            rows = result.fetchall() if max_rows is None else result.fetchmany(max_rows)
            return [d[0] for d in result.description], rows
        finally:
            timer.cancel()
