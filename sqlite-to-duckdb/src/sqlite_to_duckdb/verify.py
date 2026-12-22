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

from text2sql.compare import results_match, run_query
from text2sql.spider import copy_sqlite_to_duckdb, duckdb_schema, is_ordered, limit_tie

from .convert import METHODS, Conversion, check_query, convert

MAX_BYTES = 50 * 1024 * 1024
MAX_ROWS = 100_000
TIMEOUT_S = 10.0
HEADER = b"SQLite format 3\x00"

VERDICTS = {
    "same": "Both return the same rows.",
    "same_empty": "Both return no rows, so the data cannot tell whether the conversion is right.",
    "tie": "Same rows, but a LIMIT cuts through rows that tie on the ORDER BY, so which rows come back "
           "depends on tie-breaking, which differs between the engines.",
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


def run_sqlite(path: Path, sql: str, timeout_s: float = TIMEOUT_S, max_rows: int = MAX_ROWS) -> list[tuple]:
    """Rows of one query, read-only; raises sqlite3.Error on failure, including the timeout."""
    con = _connect(path)
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    try:
        return con.execute(sql).fetchmany(max_rows + 1)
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


def _duck(duck_path: Path, sql: str, timeout_s: float = TIMEOUT_S, max_rows: int = MAX_ROWS) -> list:
    return run_query(duck_path, sql, timeout_s=timeout_s, threads=1, sandbox=True, max_rows=max_rows + 1)


def first_difference(gold: list, pred: list) -> str:
    if len(gold) != len(pred):
        return f"SQLite returns {len(gold)} rows, DuckDB {len(pred)}"
    if gold and len(gold[0]) != len(pred[0]):
        return f"SQLite returns {len(gold[0])} columns, DuckDB {len(pred[0])}"
    for i, (g, p) in enumerate(zip(gold, pred)):
        if not results_match([g], [p], True):
            return f"row {i + 1}: SQLite {g!r}, DuckDB {p!r}"
    return "the same rows in a different order, and the query has an ORDER BY"


def verify(sql: str, sqlite_path: Path, duck_path: Path, timeout_s: float = TIMEOUT_S,
           max_rows: int = MAX_ROWS) -> Check:
    check_query(sql)
    try:
        gold = run_sqlite(sqlite_path, sql, timeout_s, max_rows)
    except sqlite3.Error as e:
        return Check("sqlite_error", None, detail=str(e))
    if len(gold) > max_rows:
        return Check("too_many_rows", None)
    ordered, schema = is_ordered(sql), duckdb_schema(duck_path)
    check = None
    tried = []
    for method in METHODS:
        conv = convert(sql, schema, method)
        tried.append(method)
        try:
            pred = _duck(duck_path, conv.sql, timeout_s, max_rows)
        except Exception as e:  # noqa: BLE001 - any DuckDB failure is the verdict
            check = check or Check("duckdb_error", conv, gold, detail=str(e).splitlines()[0])
            continue
        if len(pred) > max_rows:
            return Check("too_many_rows", conv, gold, tried=tried)
        if results_match(gold, pred, ordered):
            if limit_tie(conv.sql, duck_path, run=lambda d, s: _duck(d, s, timeout_s, max_rows)):
                return Check("tie", conv, gold, pred, tried=tried)
            return Check("same" if gold else "same_empty", conv, gold, pred, tried=tried)
        if check is None or check.verdict == "duckdb_error":
            check = Check("different", conv, gold, pred, first_difference(gold, pred))
    check.tried = tried
    return check
