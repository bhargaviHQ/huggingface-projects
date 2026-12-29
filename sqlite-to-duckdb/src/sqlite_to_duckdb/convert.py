"""SQLite query -> DuckDB query, with the reason for every rewrite.

The conversion is the one that built Spider-DuckDB and BIRD-DuckDB (text2sql.spider): sqlglot's
transpile, plus rewrites for SQLite behaviour that DuckDB does not share. Without a schema only the
syntax is converted, LIKE becomes ILIKE and columns next to an aggregate get one of their own. With a schema (column names and types) the rewrites that
need to know the columns are applied too, and expressions are typed, so that, for example,
SQLite's text-to-number conversions are written out.

    from sqlite_to_duckdb.convert import convert, schema_from_ddl
    c = convert("SELECT name FROM singer WHERE song_name LIKE '%Hey%'")
    c.sql        # SELECT name FROM singer WHERE song_name ILIKE '%Hey%'
    c.rewrites   # [Rewrite(name='like_to_ilike', reason='...')]
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from text2sql.spider import transpile_with_fixes

# why each rewrite is needed; the names are the ones text2sql.spider records
REASONS = {
    "like_to_ilike": "SQLite's LIKE ignores the case of ASCII letters and DuckDB's does not, so LIKE becomes ILIKE.",
    "double_quoted_string": 'SQLite reads "text" as a string when no column has that name; DuckDB always reads it '
                            "as a column name, so it becomes 'text'.",
    "grouped_column": "SQLite allows selecting a column that is neither grouped nor aggregated, and returns one row "
                      "per group. With one max() or min() it takes the column from that row, so the column becomes "
                      "ARG_MAX_NULL or ARG_MIN_NULL; otherwise it takes some row of the group, so it becomes FIRST, "
                      "which may pick another one.",
    "bare_column": "SQLite allows selecting a plain column next to an aggregate without GROUP BY. With one max() or "
                   "min() it takes the column from that row, so the column becomes ARG_MAX_NULL or ARG_MIN_NULL; "
                   "otherwise it takes any row, so it becomes ANY_VALUE, which may pick another one. An ORDER BY on "
                   "the single row is dropped.",
    "date_function": "SQLite's date functions return text, and take modifiers such as '+1 day'. DuckDB has no "
                     "julianday(), datetime() or modifiers. date, time and datetime become the same text from "
                     "strftime(), modifiers become intervals, seconds since 1970 become a timestamp, and julianday becomes julian() minus half a day, "
                     "because SQLite starts the day at noon. unixepoch() and strftime('%s') become epoch().",
    "total_function": "DuckDB has no total(). It is a sum that is 0.0 where SUM is NULL, such as without rows.",
    "boolean_number": "A comparison is 0 or 1 in SQLite and a boolean in DuckDB, which has no AVG or arithmetic for "
                      "it and is shown as true or false, so it is cast to an integer.",
    "text_to_number": "SQLite reads text as a number in arithmetic, SUM and AVG: the number it starts with, or 0 "
                      "('1988-05-01' is 1988, 'NA' is 0). DuckDB raises an error, so that is written out; parts "
                      "of a date from strftime are always numbers and only get TRY_CAST(... AS DOUBLE).",
    "cast": "SQLite's CAST to an integer cuts off the decimals, and its CAST of a text reads the number the text starts "
            "with, or 0. DuckDB rounds, and raises an error for text that is not a number.",
    "comparison_cast": "SQLite compares text with a number by reading the text as a number when all of it is one, and "
                       "otherwise as not equal; DuckDB raises an error or fails on the first text that is not a "
                       "number, so one side gets a cast.",
    "number_like": "SQLite's LIKE and GLOB read a number as text. DuckDB has them for text only, so the number is cast.",
    "number_to_text": "SQLite compares a text column with a number as text; DuckDB tries to convert the column to "
                      "a number, so the number is written as a string.",
}


METHODS = ("plain", "typed", "qualified")  # text2sql.spider.TRANSPILE_METHODS, in the order verify tries them


class NotAQuery(ValueError):
    """The input is not exactly one SELECT statement."""


@dataclass
class Rewrite:
    name: str
    reason: str


@dataclass
class Conversion:
    sql: str
    method: str                      # plain (syntax only), typed or qualified (with a schema)
    rewrites: list[Rewrite] = field(default_factory=list)


def check_query(sql: str) -> exp.Expression:
    """The parsed query; NotAQuery unless it is exactly one SELECT (UNION, WITH and so on included)."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise NotAQuery(f"cannot parse the query: {str(e).splitlines()[0]}") from e
    if len(statements) != 1:
        raise NotAQuery(f"expected one statement, got {len(statements)}")
    if not isinstance(statements[0], exp.Query):
        raise NotAQuery(f"only SELECT queries are converted, not {statements[0].key.upper()}")
    return statements[0]


def affinity(declared: str) -> str:
    """SQLite's type affinity of a declared column type (section 3.1 of the SQLite datatype docs)."""
    t = declared.upper()
    if "INT" in t:
        return "INTEGER"
    if any(s in t for s in ("CHAR", "CLOB", "TEXT")):
        return "TEXT"
    if not t or "BLOB" in t:
        return "BLOB"
    if any(s in t for s in ("REAL", "FLOA", "DOUB")):
        return "REAL"
    return "NUMERIC"


def schema_from_ddl(ddl: str) -> dict[str, dict[str, str]]:
    """{table: {column: affinity}} from CREATE TABLE statements, read by SQLite itself in an empty
    in-memory database. Anything other than CREATE TABLE is refused before SQLite sees it."""
    try:
        statements = [s for s in sqlglot.parse(ddl, read="sqlite") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise ValueError(f"cannot parse the schema: {str(e).splitlines()[0]}") from e
    for s in statements:
        if not (isinstance(s, exp.Create) and s.kind == "TABLE"):
            raise ValueError("the schema may only contain CREATE TABLE statements")
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(ddl)
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return {t: {r[1]: affinity(r[2]) for r in con.execute("SELECT * FROM pragma_table_info(?)", (t,))}
                for t in tables}
    except sqlite3.Error as e:
        raise ValueError(f"SQLite rejected the schema: {e}") from e
    finally:
        con.close()


def convert(sql: str, schema: dict[str, dict[str, str]] | None = None, method: str | None = None) -> Conversion:
    """Convert one SQLite SELECT. method: plain, typed or qualified; by default typed when a schema is given.
    typed knows the type of a column if it is written with its table (T1.grade), or if only one table of
    the query has it; qualified first adds the table to every column, so it also types the ones that come
    from a subquery, at the cost of a rewritten query."""
    check_query(sql)
    method = method or ("typed" if schema else "plain")
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    out, applied = transpile_with_fixes(sql, method, schema or None, text_numbers=bool(schema),
                                        later_fixes=True)
    return Conversion(out, method, [Rewrite(n, REASONS[n]) for n in applied])
