"""Convert Spider (SQLite) into an execution-verified DuckDB text-to-SQL dataset.

For every Spider example:
  1. the SQLite database is copied into DuckDB (column types inferred from the stored values),
  2. the SQLite gold query is transpiled to DuckDB with sqlglot,
  3. both queries are executed and kept only if they return the same result,
  4. examples whose LIMIT cuts through tied rows are rejected: their answer depends on how ties
     are broken, which SQLite and DuckDB (and different DuckDB runs) do differently,
  5. Spider's T1/T2 table aliases are replaced with table names (aliases.py), kept only if the
     result is still the same.

DuckDB runs single-threaded here, so a rebuild gives the same dataset.

Run: python -m text2sql.spider            (expects data/raw/spider_data, see README)
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.qualify import qualify

from .aliases import readable_aliases
from .compare import results_match, run_query
from .schemas import schema_ddl

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "spider_data"
OUT = ROOT / "data" / "processed" / "spider_duckdb"
SPLITS = {"train": "train_spider.json", "validation": "dev.json"}


# --------------------------------------------------------------------------- database copy
_NUMERIC_DECL = ("INT", "REAL", "FLOA", "DOUB", "NUMERIC", "DEC")


def _is_blank(v) -> bool:
    return isinstance(v, str) and not v.strip()


def _infer_type(declared: str, values: list) -> str:
    """Pick a DuckDB type that preserves SQLite's stored values.

    Blank strings in a column declared numeric are treated as NULL (they are missing values in
    Spider, e.g. bike_1.weather.max_temperature_f). Anything else non-numeric makes the column VARCHAR.
    """
    numeric_decl = any(t in declared.upper() for t in _NUMERIC_DECL)
    present = [v for v in values if v is not None and not (numeric_decl and _is_blank(v))]
    if present:
        kinds = {type(v) for v in present}
        if kinds <= {int}:
            return "BIGINT"
        if kinds <= {int, float}:
            return "DOUBLE"
        if kinds == {bytes}:
            return "BLOB"
        return "VARCHAR"
    d = declared.upper()
    if "INT" in d:
        return "BIGINT"
    if any(t in d for t in ("REAL", "FLOA", "DOUB", "NUMERIC", "DEC")):
        return "DOUBLE"
    return "VARCHAR"


def _sqlite_connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return con


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def copy_sqlite_to_duckdb(sqlite_path: Path, duck_path: Path) -> None:
    import pyarrow as pa  # imported here so that converting a query does not need it (a 17 MB download in a browser)

    src = _sqlite_connect(sqlite_path)
    duck_path.unlink(missing_ok=True)
    with duckdb.connect(str(duck_path)) as dst:
        tables = [r[0] for r in src.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        for table in tables:
            cols = src.execute(f"PRAGMA table_info({_q(table)})").fetchall()  # cid,name,type,...
            rows = src.execute(f"SELECT * FROM {_q(table)}").fetchall()
            types = [_infer_type(c[2] or "", [r[i] for r in rows]) for i, c in enumerate(cols)]
            col_defs = ", ".join(f"{_q(c[1])} {t}" for c, t in zip(cols, types))
            dst.execute(f"CREATE TABLE {_q(table)} ({col_defs})")
            if rows:
                arrow = pa.table([_arrow_column([r[i] for r in rows], t) for i, t in enumerate(types)],
                                 names=[f"c{i}" for i in range(len(cols))])
                dst.register("src_rows", arrow)
                dst.execute(f"INSERT INTO {_q(table)} SELECT * FROM src_rows")
                dst.unregister("src_rows")
    src.close()


_ARROW_TYPES = {"BIGINT": "int64", "DOUBLE": "float64", "BLOB": "binary", "VARCHAR": "string"}


def _arrow_column(values: list, duck_type: str):
    import pyarrow as pa

    if duck_type in ("BIGINT", "DOUBLE"):
        values = [None if v is None or _is_blank(v) else v for v in values]
    if duck_type == "DOUBLE":
        values = [None if v is None else float(v) for v in values]
    elif duck_type == "VARCHAR":  # mixed-type columns keep SQLite's text form of each value
        values = [v if v is None or isinstance(v, str) else str(v) for v in values]
    return pa.array(values, type=pa.type_for_alias(_ARROW_TYPES[duck_type]))


# --------------------------------------------------------------------------- per-example verification
@dataclass
class Result:
    id: str
    db_id: str
    question: str
    sqlite_sql: str
    sql: str | None
    ordered: bool
    status: str  # verified | empty_result | duplicate | transpile_error | sqlite_error | duckdb_error | mismatch
    error: str = ""
    num_rows: int = 0
    method: str = ""  # transpile method that produced the verified query
    rewrites: list[str] = field(default_factory=list)  # SQLite-quirk rewrites applied


def is_ordered(sql: str) -> bool:
    """True if the outermost query has an ORDER BY (row order is then part of the answer)."""
    try:
        return sqlglot.parse_one(sql, read="sqlite").args.get("order") is not None
    except Exception:
        return False


TRANSPILE_METHODS = ("plain", "typed", "qualified")


def _columns_outside_aggregates(node: exp.Expression):
    """Column refs in this SELECT's scope that are not inside an aggregate or a subquery."""
    for child in node.iter_expressions():
        if isinstance(child, (exp.AggFunc, exp.Filter, exp.Select, exp.Subquery)):
            continue
        if isinstance(child, exp.Column):
            yield child
        else:
            yield from _columns_outside_aggregates(child)


def like_to_ilike(expr: exp.Expression) -> bool:
    """Replace every LIKE by ILIKE, in place; True if there was one. NOT LIKE is a flag on the node
    (negate), so all of its arguments have to be kept."""
    likes = list(expr.find_all(exp.Like))
    for like in likes:
        like.replace(exp.ILike(**like.args))
    return bool(likes)


def fix_sqlite_quirks(expr: exp.Expression, schema: dict, extend_group: bool = True) -> tuple[exp.Expression, list[str]]:
    """Rewrite SQLite-only behaviour into standard SQL that DuckDB accepts.

    - double_quoted_string: SQLite treats "Village" as a string literal when no column has that
      name. Standard SQL (and DuckDB) read it as an identifier.
    - like_to_ilike: SQLite LIKE ignores case for ASCII letters; DuckDB LIKE does not.
    - bare_group_by_column: SQLite allows selecting columns that are neither grouped nor
      aggregated. They are added to GROUP BY; execution verification later rejects the rewrite
      if it changes the result. Off with extend_group=False (fix_grouped_columns does it better).
    """
    applied = ["like_to_ilike"] if like_to_ilike(expr) else []
    known = {c.lower() for cols in schema.values() for c in cols}
    for col in list(expr.find_all(exp.Column)):
        ident = col.this
        if (isinstance(ident, exp.Identifier) and ident.quoted and not col.table
                and ident.name.lower() not in known):
            col.replace(exp.Literal.string(ident.name))
            if "double_quoted_string" not in applied:
                applied.append("double_quoted_string")
    for select in expr.find_all(exp.Select):
        group = select.args.get("group")
        if not group or not extend_group:
            continue
        grouped = {g.sql().lower() for g in group.expressions}
        aliases = {e.alias.lower() for e in select.expressions if isinstance(e, exp.Alias)}
        scope = [*select.expressions, *([select.args["order"]] if select.args.get("order") else [])]
        for item in scope:
            if isinstance(item, exp.Alias):
                item = item.this
            if isinstance(item, (exp.AggFunc, exp.Select, exp.Subquery)):
                continue
            for col in ([item] if isinstance(item, exp.Column) else _columns_outside_aggregates(item)):
                key = col.sql().lower()
                if key not in grouped and col.name.lower() not in aliases:
                    group.append("expressions", col.copy())
                    grouped.add(key)
                    if "bare_group_by_column" not in applied:
                        applied.append("bare_group_by_column")
    return expr, applied


_ARITHMETIC = (exp.Add, exp.Sub, exp.Mul, exp.Div)


def _own_nodes(node: exp.Expression, kinds):
    """Nodes of the given kinds in this SELECT's scope, without looking inside subqueries."""
    for child in node.iter_expressions():
        if isinstance(child, (exp.Select, exp.Subquery)):
            continue
        if isinstance(child, kinds):
            yield child
        yield from _own_nodes(child, kinds)


def fix_bare_columns(expr: exp.Expression) -> tuple[exp.Expression, list[str]]:
    """bare_column: SQLite allows SELECT max(capacity), average FROM stadium, without GROUP BY, and
    takes average from the row that has the maximum. With any other aggregate, or several of min and
    max, it takes some row. DuckDB wants an aggregate: ARG_MAX_NULL / ARG_MIN_NULL (the plain ones
    skip rows where the column is NULL) or ANY_VALUE. The result is one row, so ORDER BY goes."""
    applied: list[str] = []
    for select in list(expr.find_all(exp.Select)):
        if select.args.get("group") or any(_own_nodes(select, exp.Window)):
            continue
        in_list = [a for item in select.expressions for a in _own_nodes(exp.Tuple(expressions=[item.copy()]), exp.AggFunc)]
        if not in_list:
            continue
        extremes = [a for a in in_list if isinstance(a, (exp.Max, exp.Min))]

        def aggregate(col: exp.Column) -> exp.Expression:
            if len(extremes) == 1 and not isinstance(extremes[0].this, exp.Distinct):
                name = "ARG_MAX_NULL" if isinstance(extremes[0], exp.Max) else "ARG_MIN_NULL"
                return exp.Anonymous(this=name, expressions=[col.copy(), extremes[0].this.copy()])
            return exp.AnyValue(this=col.copy())

        changed = False
        for item in list(select.expressions):
            if isinstance(item, exp.Column) and not isinstance(item.this, exp.Star):
                item.replace(exp.alias_(aggregate(item), item.this.copy()))  # keeps the column's name
                changed = True
            elif not isinstance(item, (exp.Column, exp.AggFunc, exp.Filter, exp.Select, exp.Subquery)):
                for col in list(_columns_outside_aggregates(item)):
                    col.replace(aggregate(col))
                    changed = True
        order = select.args.get("order")
        if order and any(_columns_outside_aggregates(order)):
            select.set("order", None)
            changed = True
        if changed:
            applied = ["bare_column"]
    return expr, applied


def fix_grouped_columns(expr: exp.Expression) -> tuple[exp.Expression, list[str]]:
    """grouped_column: SQLite allows SELECT name, max(price) FROM products GROUP BY maker, and returns
    one row per maker. With a single min or max, name comes from the row that has it (ARG_MAX_NULL /
    ARG_MIN_NULL); otherwise from some row of the group, in practice the first (FIRST, which unlike
    ANY_VALUE does not skip NULL). Covers the select list, HAVING and ORDER BY."""
    applied: list[str] = []
    for select in list(expr.find_all(exp.Select)):
        group = select.args.get("group")
        if not group or not group.expressions or any(_own_nodes(select, exp.Window)):
            continue
        keys = {g.sql().lower() for g in group.expressions}
        key_columns = [g for g in group.expressions if isinstance(g, exp.Column)]
        positions = {int(g.name) for g in group.expressions if isinstance(g, exp.Literal) and g.is_int}
        clauses = [select.args[k] for k in ("having", "order") if select.args.get(k)]
        extremes = {a.sql().lower(): a for part in (exp.Tuple(expressions=[e.copy() for e in select.expressions]), *clauses)
                    for a in _own_nodes(part, (exp.Max, exp.Min))}
        extreme = next(iter(extremes.values())).copy() if len(extremes) == 1 else None
        if extreme is not None and isinstance(extreme.this, exp.Distinct):
            extreme = None

        def is_key(node: exp.Expression) -> bool:
            if node.sql().lower() in keys:
                return True
            return isinstance(node, exp.Column) and any(  # T1.name and name are the same column
                node.name.lower() == k.name.lower() and not (node.table and k.table) for k in key_columns)

        def pick(col: exp.Column) -> exp.Expression:
            if extreme is None:
                return exp.Anonymous(this="FIRST", expressions=[col.copy()])
            name = "ARG_MAX_NULL" if isinstance(extreme, exp.Max) else "ARG_MIN_NULL"
            return exp.Anonymous(this=name, expressions=[col.copy(), extreme.this.copy()])

        def bare(node: exp.Expression):
            if is_key(node) or isinstance(node, (exp.AggFunc, exp.Filter, exp.Select, exp.Subquery)):
                return
            if isinstance(node, exp.Column):
                if not isinstance(node.this, exp.Star) and (not node.table or node.table.lower() in tables):
                    yield node
                return
            for child in node.iter_expressions():
                yield from bare(child)

        # tables of this SELECT; a column of any other table belongs to an outer query and has one value here
        tables = {t.alias_or_name.lower() for t in _own_nodes(select, exp.Table)}
        tables |= {t.alias_or_name.lower() for t in select.find_all(exp.Subquery) if t.alias}
        outputs = {e.alias.lower() for e in select.expressions if isinstance(e, exp.Alias)}
        renamed = set()  # columns now selected as FIRST(name) AS name: ORDER BY name means that one
        for i, item in enumerate(list(select.expressions), 1):
            if i in positions or (isinstance(item, exp.Alias) and item.alias.lower() in keys):
                continue
            for col in list(bare(item)):
                if col is item:
                    item.replace(exp.alias_(pick(col), col.this.copy()))  # keeps the column's name
                    renamed.add(col.name.lower())
                else:
                    col.replace(pick(col))
                applied = ["grouped_column"]
        for clause in clauses:
            for col in list(bare(clause)):
                if not col.table and col.name.lower() in outputs | renamed:
                    continue
                col.replace(pick(col))
                applied = ["grouped_column"]
    return expr, applied


def fix_numbers(expr: exp.Expression) -> tuple[exp.Expression, list[str]]:
    """Two things that are numbers in SQLite and not in DuckDB. Needs no types.

    - total_function: total(x) is sum(x) as a decimal number, and 0.0 where sum is NULL.
    - boolean_number: a comparison is 0 or 1, so avg(a > 3) and (a > 3) + 1 work. DuckDB's booleans only have SUM.
    """
    applied: list[str] = []
    for call in list(expr.find_all(exp.Anonymous)):
        if call.name.lower() == "total" and len(call.expressions) == 1:
            total = exp.Sum(this=call.expressions[0].copy())
            outer = call.parent if isinstance(call.parent, exp.Filter) else call
            if outer is not call:
                total = exp.Filter(this=total, expression=outer.expression.copy())
            outer.replace(exp.cast(exp.Coalesce(this=total, expressions=[exp.Literal.number(0)]), "DOUBLE"))
            applied = ["total_function"]
    for node in list(expr.find_all(exp.Avg, *_ARITHMETIC)):
        for side in [node.this] if isinstance(node, exp.Avg) else [node.this, node.expression]:
            if isinstance(side.unnest(), (exp.Predicate, exp.Connector, exp.Not)):
                side.replace(exp.cast(side.unnest().copy(), "INT"))
                if "boolean_number" not in applied:
                    applied.append("boolean_number")
    return expr, applied


def fix_boolean_output(expr: exp.Expression) -> tuple[exp.Expression, list[str]]:
    """boolean_number: a comparison that a query returns, as in SELECT age > 30, is 0 or 1 in SQLite and a boolean in
    DuckDB. Also in max and min. Needs no types."""
    applied: list[str] = []

    def to_int(node: exp.Expression) -> None:
        if isinstance(node.unnest(), (exp.Predicate, exp.Connector, exp.Not, exp.Escape, exp.Boolean)):
            node.replace(exp.cast(node.unnest().copy(), "INT"))
            applied[:] = ["boolean_number"]

    for agg in list(expr.find_all(exp.Max, exp.Min)):
        to_int(agg.this)
    for select in list(expr.find_all(exp.Select)):
        if isinstance(select.parent, exp.Exists):
            continue
        for item in list(select.expressions):
            to_int(item.this if isinstance(item, exp.Alias) else item)
        if select.args.get("distinct") and select.args.get("order"):  # has to be written as in the SELECT
            for key in select.args["order"].expressions:
                to_int(key.this if isinstance(key, exp.Ordered) else key)
    return expr, applied


_DATE_FORMATS = {"date": "%Y-%m-%d", "time": "%H:%M:%S", "datetime": "%Y-%m-%d %H:%M:%S"}
_STEP = re.compile(r"([+-]?\d+)\s+(second|minute|hour|day|month|year)s?", re.I)
_LAYOUT = re.compile(r"(%[dHjmMSwY%]|[^%])*")  # the parts that mean the same in both
_START = re.compile(r"start of (day|month|year)", re.I)


def _date_modifier(time_: exp.Expression, modifier: exp.Expression) -> exp.Expression | None:
    """The time after one of SQLite's modifiers; None for those that are not converted, such as 'localtime'."""
    text = modifier.name.strip() if modifier.is_string else ""

    def start(unit: str) -> exp.Expression:
        return exp.Anonymous(this="DATE_TRUNC", expressions=[exp.Literal.string(unit), time_.copy()])

    def interval(number: str, unit: str) -> exp.Expression:
        return exp.Interval(this=exp.Literal.string(str(int(number))), unit=exp.var(unit.upper()))

    if m := _START.fullmatch(text):
        return start(m[1].lower())
    if not (m := _STEP.fullmatch(text)):
        return None
    if m[2].lower() not in ("month", "year"):
        return exp.Paren(this=exp.Add(this=time_.copy(), expression=interval(m[1], m[2])))
    # 31 January plus a month is 2 March in SQLite, 29 February in DuckDB: move the month's first day, then add the rest
    rest = exp.Paren(this=exp.Sub(this=time_.copy(), expression=start("month")))
    return exp.Paren(this=exp.Add(this=exp.Add(this=start("month"), expression=interval(m[1], m[2])), expression=rest))


def fix_date_functions(expr: exp.Expression) -> tuple[exp.Expression, list[str]]:
    """date_function: SQLite's date, time, datetime and julianday, strftime with modifiers, and the seconds since
    1970 from unixepoch and strftime('%s', x). x is a text
    date or 'now' (also the default), which is in UTC. The first three give text, as in SQLite, so that they
    compare with a text column. DuckDB's julian() starts the day at midnight and SQLite's at noon, half a day
    earlier. Modifiers are converted if they add a whole number of a unit, such as '+1 day', or go to the start
    of one, and 'unixepoch' as the first one, which says that x is in seconds since 1970; calls with others, such as
    'localtime', are left as they are."""
    applied: list[str] = []
    timestamp = exp.DataType.build("TIMESTAMP")
    for call in reversed(list(expr.find_all(exp.Anonymous, exp.Date, exp.TimeToStr))):  # inner calls first
        if isinstance(call, exp.Date):  # what sqlglot makes of date(x) without modifiers
            if call.expressions or call.args.get("zone"):
                continue
            name, args = "date", [call.this] if call.this else []
        elif isinstance(call, exp.TimeToStr):  # strftime without modifiers: only %s is not in DuckDB
            if call.args["format"].name != "%s":
                continue
            value = call.this.this if isinstance(call.this, exp.TsOrDsToTimestamp) else call.this
            name, args = "strftime", [call.args["format"], value]
        else:
            name, args = call.name.lower(), list(call.expressions)
        if name == "strftime" and args and args[0].is_string and (
                args[0].name == "%s" or len(args) > 2 and _LAYOUT.fullmatch(args[0].name)):
            layout = args.pop(0).name
        elif name in _DATE_FORMATS or name == "julianday":
            layout = _DATE_FORMATS.get(name)
        elif name == "unixepoch":
            layout = "%s"
        else:
            continue
        value, *modifiers = args or [exp.Literal.string("now")]
        if modifiers and modifiers[0].is_string and modifiers[0].name.strip().lower() == "unixepoch":
            seconds = exp.TryCast(this=value.copy(), to=exp.DataType.build("DOUBLE"))
            time_ = exp.Anonymous(this="MAKE_TIMESTAMP", expressions=[
                exp.TryCast(this=exp.Mul(this=seconds, expression=exp.Literal.number(1000000)), to=exp.DataType.build("BIGINT"))])
            del modifiers[0]
        elif isinstance(value, exp.Literal) and not value.is_string:  # a day number, not a date
            continue
        elif isinstance(value, exp.AtTimeZone) or value.is_string and value.name.lower() == "now":
            time_ = exp.Anonymous(this="MAKE_TIMESTAMP", expressions=[
                exp.Anonymous(this="EPOCH_US", expressions=[exp.Anonymous(this="NOW")])])
        else:
            time_ = exp.TryCast(this=value.copy(), to=timestamp.copy())
            if name == "time":  # '10:20' alone is a time too
                alone = exp.DPipe(this=exp.Literal.string("2000-01-01 "), expression=exp.Nullif(
                    this=value.copy(), expression=exp.Literal.string("")), safe=True)
                time_ = exp.Coalesce(this=time_, expressions=[exp.TryCast(this=alone, to=timestamp.copy())])
        for modifier in modifiers:
            time_ = _date_modifier(time_, modifier)
            if time_ is None:
                break
        if time_ is None:
            continue
        if name == "julianday":
            new = exp.Paren(this=exp.Sub(this=exp.Anonymous(this="JULIAN", expressions=[time_]),
                                         expression=exp.Literal.number("0.5")))
        elif layout == "%s":
            whole = exp.Floor(this=exp.Anonymous(this="EPOCH", expressions=[time_]))
            new = exp.cast(whole, "BIGINT")
            outer = call.parent
            while isinstance(outer, exp.Paren):
                outer = outer.parent
            if name == "strftime" and not isinstance(outer, (*_ARITHMETIC, exp.Avg, exp.Sum)):  # it is text in SQLite
                new = exp.cast(new, "TEXT")
        else:
            new = exp.TimeToStr(this=time_, format=exp.Literal.string(layout))
        if call is expr:
            expr = new
        call.replace(new)
        applied = ["date_function"]
    return expr, applied


_COMPARISONS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)


def _is_text(node: exp.Expression) -> bool:
    return node.type is not None and node.type.is_type(*exp.DataType.TEXT_TYPES)


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _as_text(node: exp.Expression) -> bool:
    """Turn a numeric literal into the same text; False if `node` is not one."""
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and node.this.is_number:
        node.replace(exp.Literal.string(f"-{node.this.this}"))
        return True
    if isinstance(node, exp.Literal) and node.is_number:
        node.replace(exp.Literal.string(node.this))
        return True
    return False


# the number at the start of a text, as SQLite reads it: '1988-05-01' is 1988, ' 2.5kg' is 2.5
_LEADING_NUMBER = r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"


def _date_part(node: exp.Expression) -> bool:
    """One part of a date from strftime, such as '%Y': text that is always a number."""
    return isinstance(node, exp.TimeToStr) and bool(re.fullmatch(r"%\w", node.args["format"].name))


def _sqlite_number(node: exp.Expression) -> exp.Expression:
    """The number SQLite reads from a text: its leading number, 0 if it has none, NULL for NULL.
    One part of a date from strftime, such as '%Y', is always a number, so TRY_CAST is enough for it."""
    double = exp.DataType.build("DOUBLE")
    if _date_part(node):
        return exp.TryCast(this=node.copy(), to=double)
    number = exp.func("REGEXP_EXTRACT", node.copy(), exp.Literal.string(_LEADING_NUMBER), exp.Literal.number(1),
                      dialect="duckdb")
    number = exp.func("COALESCE", exp.TryCast(this=number, to=double), exp.Literal.number(0))
    return exp.Case().when(exp.Not(this=exp.Is(this=node.copy(), expression=exp.Null())), number)


def fix_text_numbers(expr: exp.Expression, sqlite_numbers: bool = False) -> tuple[exp.Expression, list[str]]:
    """SQLite converts between text and numbers where DuckDB raises an error. Needs an expression
    annotated with column types (the typed and qualified transpile methods).

    - text_to_number: arithmetic, AVG or SUM on text, such as strftime('%Y', a) - strftime('%Y', b)
      for an age. SQLite reads the text as a number; here it becomes TRY_CAST(... AS DOUBLE), which
      is NULL for text that is not a number. With sqlite_numbers it becomes the number SQLite
      reads (_sqlite_number): the leading digits, or 0.
    - number_to_text: a text column compared with a number, as in `Low Grade` = 9. SQLite gives the
      number the column's text affinity and compares text; here the number becomes a string.
    Where SQLite would answer differently (text that is not a number, numbers stored in a column
    declared numeric), execution verification rejects the rewrite.
    """
    applied: list[str] = []

    def note(name: str) -> None:
        if name not in applied:
            applied.append(name)

    def to_number(node: exp.Expression) -> None:
        if node.is_string and _is_number(node.this):  # '1999' - year: write the number itself
            node.replace(exp.Literal.number(node.this.strip()))
        elif sqlite_numbers:
            node.replace(_sqlite_number(node))
        else:
            node.replace(exp.TryCast(this=node.copy(), to=exp.DataType.build("DOUBLE")))
        note("text_to_number")

    for node in list(expr.find_all(*_ARITHMETIC)):
        for side in (node.this, node.expression):
            if _is_text(side):
                to_number(side)
    for agg in list(expr.find_all(exp.Avg, exp.Sum)):
        if _is_text(agg.this) and not isinstance(agg.this, _ARITHMETIC):  # those are fixed above
            to_number(agg.this)
    for node in list(expr.find_all(*_COMPARISONS)):
        for col, other in ((node.this, node.expression), (node.expression, node.this)):
            if isinstance(col, exp.Column) and _is_text(col) and _as_text(other):
                note("number_to_text")
    for node in list(expr.find_all(exp.Between, exp.In)):
        if isinstance(node.this, exp.Column) and _is_text(node.this):
            values = [node.args.get("low"), node.args.get("high")] if isinstance(node, exp.Between) else node.expressions
            if any([_as_text(v) for v in values if v is not None]):
                note("number_to_text")
    return expr, applied


def _is_int(node: exp.Expression) -> bool:
    return node.type is not None and node.type.is_type(*exp.DataType.INTEGER_TYPES)


def _is_numeric(node: exp.Expression) -> bool:
    return node.type is not None and node.type.is_type(*exp.DataType.NUMERIC_TYPES)


def fix_casts(expr: exp.Expression) -> tuple[exp.Expression, list[str]]:
    """cast: CAST to a number, where the type of the value is known. SQLite cuts off the decimals and DuckDB rounds;
    and SQLite reads the number that a text starts with, or 0, where DuckDB raises an error. Runs before
    fix_text_numbers, so that the numbers it makes have a type."""
    applied: list[str] = []
    for node in reversed(list(expr.find_all(exp.Cast))):  # inner casts first
        value, to_int = node.this, node.to.is_type(*exp.DataType.INTEGER_TYPES)
        if isinstance(node, exp.TryCast) or not (to_int or node.to.is_type(*exp.DataType.REAL_TYPES)):
            continue
        same = value.is_string and (re.fullmatch(r"\s*[+-]?\d+\s*", value.name) if to_int else _is_number(value.name))
        if _is_text(value) and not same and not _date_part(value):
            new = _sqlite_number(value)
            if to_int:
                digits = exp.func("REGEXP_EXTRACT", value.copy(), exp.Literal.string(r"^\s*([+-]?\d+)"),
                                  exp.Literal.number(1), dialect="duckdb")
                whole = exp.Coalesce(this=exp.TryCast(this=digits, to=exp.DataType.build("BIGINT")),
                                     expressions=[exp.Literal.number(0)])
                new = exp.Case().when(exp.Not(this=exp.Is(this=value.copy(), expression=exp.Null())), whole)
        elif to_int and _is_numeric(value) and not _is_int(value):
            new = exp.Cast(this=exp.Anonymous(this="TRUNC", expressions=[value.copy()]), to=exp.DataType.build("BIGINT"))
        else:
            continue
        new.type = exp.DataType.build("BIGINT" if to_int else "DOUBLE")  # an integer still divides as one
        node.replace(new)
        applied = ["cast"]
    return expr, applied


def fix_like_numbers(expr: exp.Expression) -> tuple[exp.Expression, list[str]]:
    """number_like: LIKE and GLOB with a number or a date, such as year LIKE '19%'. SQLite reads it as text; DuckDB
    has them for text only and raises an error. Needs types."""
    applied: list[str] = []
    for node in list(expr.find_all(exp.Like, exp.ILike, exp.Glob)):
        for side in (node.this, node.expression):
            if _is_numeric(side) or side.type is not None and side.type.is_type(*exp.DataType.TEMPORAL_TYPES):
                if not _as_text(side):
                    side.replace(exp.cast(side.copy(), "TEXT"))
                applied = ["number_like"]
    return expr, applied


def fix_mixed_comparisons(expr: exp.Expression) -> tuple[exp.Expression, list[str]]:
    """comparison_cast: text compared with a number where neither side is a number literal
    (fix_text_numbers handles those). DuckDB raises an error, or converts the text and fails on
    the first value that is not a number. Needs types, like fix_text_numbers, and runs after it.

    - a number column and a text column: SQLite reads the text as a number if all of it is one, and
      otherwise the two are not equal. Here TRY_CAST(text AS DOUBLE), which is NULL for other text.
      For <> and IN that NULL would lose rows (NOT IN returns none at all), so there an integer is
      compared as text instead; '01' and 1 then differ, which in SQLite they do not.
    - a number column = 'null' or IN ('null', ...), a string that is not a number: never equal; compared as text.
    - a text column and a computed number, such as (SELECT avg(x) ...): SQLite compares as text.
    """
    applied: list[str] = []

    def cast(node: exp.Expression, to: str) -> None:
        cls = exp.TryCast if to == "DOUBLE" else exp.Cast
        inner = node.this if isinstance(node, exp.Alias) else node
        inner.replace(cls(this=inner.copy(), to=exp.DataType.build(to)))
        applied[:] = ["comparison_cast"]

    for node in list(expr.find_all(*_COMPARISONS)):
        for num, text in ((node.this, node.expression), (node.expression, node.this)):
            if not (_is_numeric(num) and _is_text(text)) or isinstance(num, exp.Literal):
                continue
            if isinstance(num, exp.Column) and isinstance(text, exp.Column):
                if isinstance(node, exp.NEQ) and _is_int(num):
                    cast(num, "TEXT")
                else:
                    cast(text, "DOUBLE")
            elif isinstance(num, exp.Column) and text.is_string:
                if isinstance(node, (exp.EQ, exp.NEQ)) and not _is_number(text.this):
                    cast(num, "TEXT")
            elif isinstance(text, exp.Column) and not isinstance(num, exp.Neg):
                cast(num, "TEXT")
            break
    for node in list(expr.find_all(exp.In)):
        if _is_int(node.this) and any(v.is_string and not _is_number(v.this) for v in node.expressions):
            for v in node.expressions:
                _as_text(v)
            cast(node.this, "TEXT")
        query = node.args.get("query")
        select = query.unnest() if query else None
        if not isinstance(select, exp.Select) or len(select.expressions) != 1:
            continue
        item = select.expressions[0]
        value = item.this if isinstance(item, exp.Alias) else item
        if _is_int(node.this) and _is_text(value):
            cast(node.this, "TEXT")
        elif _is_text(node.this) and _is_int(value):
            cast(item, "TEXT")
    return expr, applied


def _name_tables(expr: exp.Expression, schema: dict) -> list[exp.Column]:
    """Write the table in front of columns that have none, where the schema leaves one choice, and return them.
    The types of a query need it. A column that may come from a subquery, a WITH or an alias is left alone."""
    columns = {t.lower(): {c.lower() for c in cols} for t, cols in schema.items()}
    ctes = {c.alias.lower() for c in expr.find_all(exp.CTE)}
    named = []
    for col in list(expr.find_all(exp.Column)):
        name, select = col.name.lower(), col.find_ancestor(exp.Select)
        if col.table or isinstance(col.this, exp.Star):
            continue
        while select is not None:
            if any(isinstance(e, exp.Alias) and e.alias.lower() == name for e in select.expressions) \
                    and not any(col is c for e in select.expressions for c in e.find_all(exp.Column)):
                break  # perhaps the alias, as in ORDER BY n
            sources = [s.this for s in [select.args.get("from_"), *(select.args.get("joins") or [])] if s is not None]
            if not all(isinstance(s, exp.Table) and s.name.lower() in columns.keys() - ctes for s in sources):
                break
            found = [s for s in sources if name in columns[s.name.lower()]]
            if found:
                if len(found) == 1:
                    col.set("table", exp.to_identifier(found[0].alias_or_name, quoted=True))
                    named.append(col)
                break
            select = select.find_ancestor(exp.Select)  # a column of the outer query
    return named


def transpile(sql: str, method: str = "plain", schema: dict | None = None) -> str:
    """SQLite -> DuckDB.

    plain:     syntax-only transpile; keeps the original query shape.
    typed:     annotate column types first, so e.g. SQLite integer division stays integer
               division. Only resolves columns that carry a table qualifier.
    qualified: qualify every column, then annotate types. Most robust, but rewrites the
               query (adds table prefixes and aliases), so it is the last resort.
    """
    return transpile_with_fixes(sql, method, schema)[0]


def transpile_with_fixes(sql: str, method: str = "plain", schema: dict | None = None,
                         text_numbers: bool = False, later_fixes: bool = False) -> tuple[str, list[str]]:
    """Like transpile(), also returning which SQLite-quirk rewrites were applied. text_numbers adds
    fix_text_numbers to the typed and qualified methods. later_fixes adds the rewrites written after
    the datasets were published (fix_numbers, fix_date_functions, fix_bare_columns, fix_grouped_columns, fix_boolean_output, fix_casts, fix_like_numbers, fix_mixed_comparisons, sqlite_numbers in
    fix_text_numbers, and ILIKE without a schema); off by default, so that a rebuild gives the same
    dataset."""
    expr = sqlglot.parse_one(sql, read="sqlite")
    applied: list[str] = []
    if schema:
        expr, applied = fix_sqlite_quirks(expr, schema, extend_group=not later_fixes)
    elif later_fixes and like_to_ilike(expr):  # needs no schema
        applied.append("like_to_ilike")
    if later_fixes:
        for fix in (fix_numbers, fix_date_functions, fix_bare_columns, fix_grouped_columns, fix_boolean_output):
            expr, more = fix(expr)
            applied += [name for name in more if name not in applied]
    if method == "qualified":
        expr = qualify(expr, schema=schema, dialect="sqlite", quote_identifiers=False, identify=False)
    if method in ("typed", "qualified"):
        named = _name_tables(expr, schema) if later_fixes and schema and method == "typed" else []
        expr = annotate_types(expr, schema=schema, dialect="sqlite")
        for col in named:  # only the types were needed
            col.set("table", None)
        if later_fixes:
            for fix in (fix_casts, fix_like_numbers):
                expr, more = fix(expr)
                applied += more
        if text_numbers:
            expr, more = fix_text_numbers(expr, sqlite_numbers=later_fixes)
            applied += more
        if later_fixes:
            expr, more = fix_mixed_comparisons(expr)
            applied += more
    elif later_fixes:  # the type of a constant is known without a schema
        for node in expr.find_all(exp.Cast):
            value = node.this.this if isinstance(node.this, exp.Neg) else node.this
            if isinstance(value, exp.Literal):
                annotate_types(node.this, dialect="sqlite")
        expr, more = fix_casts(expr)
        applied += more
    return expr.sql("duckdb"), applied


def duckdb_schema(duck_path: Path) -> dict[str, dict[str, str]]:
    with duckdb.connect(str(duck_path), read_only=True) as con:
        rows = con.execute("SELECT table_name, column_name, data_type FROM information_schema.columns "
                           "ORDER BY table_name, ordinal_position").fetchall()
    schema: dict[str, dict[str, str]] = {}
    for table, col, typ in rows:
        schema.setdefault(table, {})[col] = typ
    return schema


def run_sqlite(path: Path, sql: str, timeout_s: float = 10.0) -> list[tuple]:
    con = _sqlite_connect(path)
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


_NULLS_FIRST = re.compile(r"\s+NULLS FIRST\b")


def _run(duck_path: Path, sql: str) -> list:
    return run_query(duck_path, sql, threads=1)


def _order_keys(select: exp.Select) -> list[exp.Expression] | None:
    """ORDER BY expressions of a SELECT, with positional references (ORDER BY 1) resolved."""
    keys = []
    for o in select.args["order"].expressions:
        key = o.this
        if isinstance(key, exp.Literal) and key.is_int:
            i = int(key.name) - 1
            if not 0 <= i < len(select.expressions):
                return None
            key = select.expressions[i]
            key = key.this if isinstance(key, exp.Alias) else key
        keys.append(key.copy())
    return keys


def limit_tie(sql: str, duck_path: Path, run=None) -> bool:
    """True if some ORDER BY ... LIMIT k in the query (top level or an uncorrelated subquery) has
    a tie between row k and row k+1, so the rows it keeps depend on how ties are broken.
    run(duck_path, sql) runs the probe queries; pass a sandboxed one for SQL from strangers."""
    run = run or _run
    try:
        tree = sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        return False
    for select in tree.find_all(exp.Select):
        limit, order = select.args.get("limit"), select.args.get("order")
        if not limit or not order or select.args.get("offset"):
            continue
        n = limit.expression
        if not (isinstance(n, exp.Literal) and n.is_int):
            continue
        k = int(n.name)
        keys = _order_keys(select)
        if not keys or k < 1:
            continue
        probe = select.copy()
        probe.set("expressions", [*probe.expressions,
                                  *[exp.alias_(key, f"__tie_{i}") for i, key in enumerate(keys)]])
        probe.set("limit", exp.Limit(expression=exp.Literal.number(k + 1)))
        try:
            rows = run(duck_path, probe.sql(dialect="duckdb"))
        except Exception:
            continue  # e.g. a correlated subquery, which cannot run on its own
        if len(rows) > k and rows[k - 1][-len(keys):] == rows[k][-len(keys):]:
            return True
    return False


def _simplify(sql: str, gold: list, duck_path: Path, ordered: bool) -> str:
    """Drop the NULLS FIRST that sqlglot adds to mimic SQLite's NULL ordering, but only if the
    result is unchanged (i.e. the sorted columns have no NULLs that would move)."""
    simpler = _NULLS_FIRST.sub("", sql)
    if simpler == sql:
        return sql
    try:
        return simpler if results_match(gold, _run(duck_path, simpler), ordered) else sql
    except Exception:
        return sql


def _readable(sql: str, gold: list, duck_path: Path, ordered: bool) -> str | None:
    """Spider's SQL with T1/T2 aliases replaced by table names, if that still returns the SQLite
    result. None when there is nothing to rewrite or the result changes (e.g. LIMIT with ties)."""
    new = readable_aliases(sql)
    if new == sql:
        return None
    try:
        return new if results_match(gold, _run(duck_path, new), ordered) else None
    except Exception:
        return None


def verify_example(ex_id: str, db_id: str, question: str, sqlite_sql: str,
                   sqlite_path: Path, duck_path: Path, schema: dict | None = None,
                   text_numbers: bool = False) -> Result:
    """Try each transpile method in order; keep the first DuckDB query whose result matches SQLite.
    text_numbers: also rewrite SQLite's implicit conversions between text and numbers."""
    r = Result(ex_id, db_id, question.strip(), sqlite_sql.strip(), None, is_ordered(sqlite_sql), "")
    try:
        gold = run_sqlite(sqlite_path, sqlite_sql)
    except Exception as e:
        r.status, r.error = "sqlite_error", str(e)[:300]
        return r
    r.num_rows = len(gold)
    if schema is None:
        schema = duckdb_schema(duck_path)
    for method in TRANSPILE_METHODS:
        try:
            sql, applied = transpile_with_fixes(sqlite_sql, method, schema, text_numbers)
        except Exception as e:
            r.status, r.error = "transpile_error", str(e).splitlines()[0][:300]
            continue
        try:
            pred = _run(duck_path, sql)
        except Exception as e:
            r.status, r.error, r.sql = "duckdb_error", str(e).splitlines()[0][:300], sql
            continue
        if results_match(gold, pred, r.ordered):
            if limit_tie(sql, duck_path):
                r.status, r.sql, r.method = "tie", sql, method
                r.error = "LIMIT cuts through tied rows; the answer depends on tie-breaking"
                return r
            sql = _simplify(sql, gold, duck_path, r.ordered)
            readable = _readable(sql, gold, duck_path, r.ordered)
            if readable is not None:
                sql, applied = readable, [*applied, "readable_aliases"]
            r.sql, r.method, r.error, r.rewrites = sql, method, "", applied
            # an empty result "matches" trivially, so it doesn't count as verified
            r.status = "verified" if gold else "empty_result"
            return r
        r.status, r.sql = "mismatch", sql
        r.error = f"sqlite={gold[:3]!r} duckdb={pred[:3]!r}"[:300]
    return r


# --------------------------------------------------------------------------- pipeline
def build(raw: Path = RAW, out: Path = OUT) -> dict:
    db_out = out / "databases"
    db_out.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    for split, fname in SPLITS.items():
        examples = json.loads((raw / fname).read_text())
        results, seen, schemas = [], set(), {}
        for i, ex in enumerate(examples):
            db_id = ex["db_id"]
            sqlite_path = raw / "database" / db_id / f"{db_id}.sqlite"
            duck_path = db_out / f"{db_id}.duckdb"
            if db_id not in schemas:
                if not duck_path.exists():
                    copy_sqlite_to_duckdb(sqlite_path, duck_path)
                schemas[db_id] = duckdb_schema(duck_path)
            r = verify_example(f"spider_{split}_{i:05d}", db_id, ex["question"], ex["query"],
                               sqlite_path, duck_path, schemas[db_id])
            key = (db_id, " ".join(r.question.lower().split()))
            if r.status == "verified" and key in seen:
                r.status = "duplicate"
            seen.add(key)
            results.append(r)
        _write_split(out, split, results)
        report[split] = {
            "total": len(results),
            "status": dict(Counter(r.status for r in results).most_common()),
            "verified_by_method": dict(Counter(r.method for r in results if r.status == "verified")),
            "verified_with_rewrite": dict(Counter(w for r in results if r.status == "verified"
                                                  for w in r.rewrites)),
        }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def _write_split(out: Path, split: str, results: list[Result]) -> None:
    schemas: dict[str, str] = {}
    db_out = out / "databases"
    rows = []
    for r in results:
        if r.status != "verified":
            continue
        schema = schemas.setdefault(r.db_id, schema_ddl(db_out / f"{r.db_id}.duckdb"))
        rows.append({"id": r.id, "db_id": r.db_id, "question": r.question, "sql": r.sql,
                     "schema": schema, "ordered": r.ordered, "source": "spider",
                     "transpile_method": r.method, "rewrites": r.rewrites,
                     "original_sqlite_sql": r.sqlite_sql, "num_rows": r.num_rows})
    # every non-verified example is kept for analysis (e.g. sqlglot issues to report upstream)
    with open(out / f"{split}_rejected.jsonl", "w") as f:
        for r in results:
            if r.status != "verified":
                f.write(json.dumps(asdict(r)) + "\n")
    jsonl = out / f"{split}.jsonl"
    jsonl.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with duckdb.connect() as con:
        con.execute(f"COPY (SELECT * FROM read_json('{jsonl}', format='newline_delimited')) "
                    f"TO '{out / f'{split}.parquet'}' (FORMAT parquet)")


if __name__ == "__main__":
    t0 = time.time()
    print(json.dumps(build(), indent=2))
    print(f"done in {time.time() - t0:.0f}s, output: {OUT}")
