"""Run a SQLite query and its DuckDB conversion on the same data and compare the rows.

The SQLite file (for example uploaded to the Space) is copied into DuckDB the way the datasets were
built (text2sql.spider.copy_sqlite_to_duckdb: tables only, column types inferred from the stored
values). Then, as in the dataset build, the conversion methods are tried in order (plain, typed,
qualified) until one returns SQLite's rows.

Files and queries come from strangers, so:
  - the SQLite file must start with SQLite's header and be at most MAX_BYTES; it is opened read-only
    with SQLite's defensive mode on and untrusted schema off (functions in views and triggers);
  - DuckDB runs in text2sql's sandbox (no files, network or extensions; one SELECT), the tie check too;
  - both sides stop after TIMEOUT_S and fetch at most MAX_ROWS + 1 rows; larger results are not compared.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from text2sql.compare import query_table, results_match
from text2sql.spider import _q, copy_sqlite_to_duckdb, duckdb_schema, is_ordered, limit_tie

from .convert import METHODS, Conversion, check_query, convert

MAX_BYTES = 50 * 1024 * 1024
MAX_ROWS = 100_000
TIMEOUT_S = 10.0
HEADER = b"SQLite format 3\x00"

VERDICTS = {
    "same": "Both return the same rows.",
    "same_empty": "Both return no rows, so the data cannot tell whether the conversion is right.",
    "tie": "A LIMIT cuts through rows that tie on the ORDER BY, so which rows come back depends on "
           "tie-breaking, which differs between the engines: the rows cannot be compared.",
    "tie_order": "The same rows, but rows that tie on the ORDER BY come back in a different order; "
                 "neither engine promises an order for them.",
    "blank_text": "The rows differ only because of blank text in number columns. SQLite counts it as 0 in SUM and "
                  "AVG and as larger than any number in comparisons; the DuckDB copy stores it as NULL, a missing "
                  "value. With the blanks read as NULL, SQLite returns the same rows.",
    "different": "The DuckDB query returns different rows.",
    "duckdb_error": "The DuckDB query fails.",
    "sqlite_error": "The query fails in SQLite, so there is nothing to compare with.",
    "too_many_rows": f"More than {MAX_ROWS:,} rows; not compared.",
}


class BadDatabase(ValueError):
    """The file is not a SQLite database this tool will open."""


@dataclass
class Check:
    verdict: str
    conversion: Conversion | None   # the conversion the verdict is about
    sqlite_rows: list = field(default_factory=list)
    duckdb_rows: list = field(default_factory=list)
    sqlite_columns: list[str] = field(default_factory=list)  # each engine's own names
    duckdb_columns: list[str] = field(default_factory=list)
    detail: str = ""                # error text, or the first difference
    tried: list[str] = field(default_factory=list)  # methods tried, in order

    @property
    def explanation(self) -> str:
        return VERDICTS[self.verdict]


def check_file(path: Path) -> None:
    size = path.stat().st_size
    if size > MAX_BYTES:
        raise BadDatabase(f"the file is {size / 2**20:.0f} MB; the limit is {MAX_BYTES // 2**20} MB")
    with open(path, "rb") as f:
        if f.read(len(HEADER)) != HEADER:
            raise BadDatabase("not a SQLite database file")


def _connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    for name, on in (("SQLITE_DBCONFIG_DEFENSIVE", True), ("SQLITE_DBCONFIG_TRUSTED_SCHEMA", False)):
        if hasattr(sqlite3, name):  # Python 3.12+
            con.setconfig(getattr(sqlite3, name), on)
    return con


def run_sqlite(path: Path, sql: str, timeout_s: float = TIMEOUT_S,
               max_rows: int = MAX_ROWS) -> tuple[list[str], list[tuple]]:
    """Column names and rows of one query, read-only; raises sqlite3.Error on failure, including the timeout."""
    con = _connect(path)
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    try:
        cur = con.execute(sql)
        return [d[0] for d in cur.description], cur.fetchmany(max_rows + 1)
    finally:
        con.close()


def run_sqlite_without_blanks(path: Path, duck_schema: dict, sql: str, timeout_s: float = TIMEOUT_S,
                              max_rows: int = MAX_ROWS) -> list[tuple] | None:
    """The query's rows on a copy in memory where blank text is NULL in every column that DuckDB
    stores as numbers, as the database copy has it. None if there is no such text, or the file is too
    large to copy, or a constraint forbids the NULL."""
    if path.stat().st_size > MAX_BYTES:
        return None
    con = sqlite3.connect(":memory:")
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        src = _connect(path)
        try:
            src.backup(con)
        finally:
            src.close()
        for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall():
            con.execute(f"DROP TRIGGER {_q(name)}")  # they would run on the updates below
        changed = 0
        for table, columns in duck_schema.items():
            for column, kind in columns.items():
                if kind in ("BIGINT", "DOUBLE"):
                    changed += con.execute(
                        f"UPDATE {_q(table)} SET {_q(column)} = NULL WHERE typeof({_q(column)}) = 'text' "
                        f"AND trim({_q(column)}, char(9, 10, 11, 12, 13, 32)) = ''").rowcount
        if not changed:
            return None
        deadline = time.monotonic() + timeout_s
        con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        return con.execute(sql).fetchmany(max_rows + 1)
    except sqlite3.Error:
        return None
    finally:
        con.close()


def prepare(sqlite_path: Path, work: Path) -> Path:
    """Check the file and copy it to work/db.duckdb; returns the DuckDB path."""
    check_file(sqlite_path)
    try:
        _connect(sqlite_path).execute("SELECT count(*) FROM sqlite_master").fetchone()
    except sqlite3.Error as e:
        raise BadDatabase(f"SQLite cannot read the file: {e}") from e
    duck = work / "db.duckdb"
    copy_sqlite_to_duckdb(sqlite_path, duck)
    return duck


def _duck_table(duck_path: Path, sql: str, timeout_s: float = TIMEOUT_S,
                max_rows: int = MAX_ROWS) -> tuple[list[str], list]:
    return query_table(duck_path, sql, timeout_s=timeout_s, threads=1, sandbox=True, max_rows=max_rows + 1)


def _duck(duck_path: Path, sql: str, timeout_s: float = TIMEOUT_S, max_rows: int = MAX_ROWS) -> list:
    return _duck_table(duck_path, sql, timeout_s, max_rows)[1]


def first_difference(gold: list, pred: list) -> str:
    if len(gold) != len(pred):
        return f"SQLite returns {len(gold)} rows, DuckDB {len(pred)}"
    if gold and len(gold[0]) != len(pred[0]):
        return f"SQLite returns {len(gold[0])} columns, DuckDB {len(pred[0])}"
    for i, (g, p) in enumerate(zip(gold, pred)):
        if not results_match([g], [p], True):
            return f"row {i + 1}: SQLite {g!r}, DuckDB {p!r}"
    return "the same rows in a different order, and the query has an ORDER BY"


def order_keys_unique(sql: str, duck_path: Path) -> bool:
    """True if no two rows share the values of the top-level ORDER BY, so the order is fully decided.
    False when they do, or when the keys cannot be checked on their own (then the order is not trusted)."""
    from sqlglot import exp, parse_one

    try:
        tree = parse_one(sql, read="duckdb")
        order = tree.args.get("order")
        if not isinstance(tree, exp.Select) or not order:
            return False
        keys = [o.this.copy() for o in order.expressions]
        if any(isinstance(k, exp.Literal) for k in keys):  # ORDER BY 1: resolve to the select item
            items = [e.this if isinstance(e, exp.Alias) else e for e in tree.expressions]
            keys = [items[int(k.name) - 1].copy() if isinstance(k, exp.Literal) and k.is_int else k for k in keys]
        probe = tree.copy()
        probe.set("order", None)
        probe.set("limit", None)
        probe.set("expressions", [exp.alias_(k, f"__k{i}") for i, k in enumerate(keys)])
        counted = exp.select("count(*) = count(DISTINCT (" + ", ".join(f"__k{i}" for i in range(len(keys))) + "))") \
            .from_(probe.subquery("t"))
        return bool(_duck(duck_path, counted.sql("duckdb"))[0][0])
    except Exception:  # noqa: BLE001
        return False


def verify(sql: str, sqlite_path: Path, duck_path: Path, timeout_s: float = TIMEOUT_S,
           max_rows: int = MAX_ROWS) -> Check:
    check_query(sql)
    try:
        gold_cols, gold = run_sqlite(sqlite_path, sql, timeout_s, max_rows)
    except sqlite3.Error as e:
        return Check("sqlite_error", None, detail=str(e))
    if len(gold) > max_rows:
        return Check("too_many_rows", None)
    ordered, schema = is_ordered(sql), duckdb_schema(duck_path)
    check = None
    tried, answers = [], []
    for method in METHODS:
        conv = convert(sql, schema, method)
        tried.append(method)
        try:
            cols, pred = _duck_table(duck_path, conv.sql, timeout_s, max_rows)
        except Exception as e:  # noqa: BLE001 - any DuckDB failure is the verdict
            check = check or Check("duckdb_error", conv, gold, [], gold_cols, detail=str(e).splitlines()[0])
            continue
        if len(pred) > max_rows:
            return Check("too_many_rows", conv, gold, [], gold_cols, tried=tried)
        tie = limit_tie(conv.sql, duck_path, run=lambda d, s: _duck(d, s, timeout_s, max_rows))
        if tie:  # the same rows or not, they depend on tie-breaking
            return Check("tie", conv, gold, pred, gold_cols, cols, tried=tried)
        if results_match(gold, pred, ordered):
            return Check("same" if gold else "same_empty", conv, gold, pred, gold_cols, cols, tried=tried)
        if ordered and results_match(gold, pred, False) and not order_keys_unique(conv.sql, duck_path):
            return Check("tie_order", conv, gold, pred, gold_cols, cols, tried=tried)
        answers.append((conv, cols, pred))
        if check is None or check.verdict == "duckdb_error":
            check = Check("different", conv, gold, pred, gold_cols, cols, first_difference(gold, pred))
    if answers:
        without = run_sqlite_without_blanks(sqlite_path, schema, sql, timeout_s, max_rows)
        for conv, cols, pred in answers if without is not None else []:
            if results_match(without, pred, ordered):
                check = Check("blank_text", conv, gold, pred, gold_cols, cols, first_difference(gold, pred))
                break
    check.tried = tried
    return check
