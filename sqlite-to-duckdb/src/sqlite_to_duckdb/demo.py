"""The Space's logic, kept out of the page so it can be tested without a browser.

space/worker.js runs this in the visitor's browser with Pyodide: open_database once per SQLite file,
then answer for each query, which converts it and, when there is a database, verifies it on that file.
to_json is what the page gets.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .convert import NotAQuery, convert, schema_from_ddl
from .verify import BadDatabase, prepare, verify

PREVIEW_ROWS = 20

# (label, SQLite query, schema as CREATE TABLE text); the schema matches example_db
EXAMPLE_SCHEMA = """CREATE TABLE singer (id INTEGER, name TEXT, song_name TEXT, grade TEXT);
CREATE TABLE score (singer_id INTEGER, points INTEGER);"""
EXAMPLES = [
    ("LIKE ignores case in SQLite", "SELECT name FROM singer WHERE song_name LIKE '%hey%'"),
    ("Double quotes around a string", 'SELECT name FROM singer WHERE name = "Ada"'),
    ("Text column compared with a number", "SELECT name FROM singer WHERE grade = 9"),
    ("Column neither grouped nor aggregated",
     "SELECT s.name, count(*) FROM score JOIN singer s ON s.id = score.singer_id GROUP BY s.id"),
    ("LIMIT through tied rows", "SELECT singer_id FROM score ORDER BY points DESC LIMIT 1"),
]


def example_db(path: Path) -> Path:
    """A small SQLite database for the examples."""
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(EXAMPLE_SCHEMA + """
        INSERT INTO singer VALUES (1, 'Ada', 'Hey Jude', '9'), (2, 'Bo', 'hey there', '12'),
                                  (3, 'Cy', 'Yesterday', '9'), (4, 'Di', 'Hello', 'K');
        INSERT INTO score VALUES (1, 10), (2, 10), (3, 5), (1, 3);
    """)
    con.commit()
    con.close()
    return path


@dataclass(frozen=True)
class Database:
    sqlite: Path
    duckdb: Path


def open_database(sqlite_path: Path, work: Path) -> Database:
    """Copy a SQLite file to DuckDB in the folder work, for any number of answer calls.
    Raises BadDatabase if it is not a SQLite file or is too large."""
    return Database(sqlite_path, prepare(sqlite_path, work))


@dataclass
class Answer:
    duckdb_sql: str = ""
    method: str = ""
    rewrites: list[tuple[str, str]] = field(default_factory=list)  # (name, reason)
    verdict: str = ""             # a verify verdict, or "" when there was no database
    verdict_text: str = ""
    detail: str = ""
    sqlite_columns: list[str] = field(default_factory=list)
    duckdb_columns: list[str] = field(default_factory=list)
    sqlite_rows: list = field(default_factory=list)
    duckdb_rows: list = field(default_factory=list)
    error: str = ""


def answer(sql: str, schema_text: str = "", db: Database | None = None) -> Answer:
    if not sql.strip():
        return Answer(error="Paste a SQLite query first.")
    try:
        if db is not None:
            c = verify(sql, db.sqlite, db.duckdb)
            a = Answer(verdict=c.verdict, verdict_text=c.explanation, detail=c.detail,
                       sqlite_columns=c.sqlite_columns, duckdb_columns=c.duckdb_columns,
                       sqlite_rows=c.sqlite_rows[:PREVIEW_ROWS], duckdb_rows=c.duckdb_rows[:PREVIEW_ROWS])
            conv = c.conversion or convert(sql)  # SQLite failed: still show the plain conversion
        else:
            a = Answer()
            conv = convert(sql, schema_from_ddl(schema_text) if schema_text.strip() else None)
    except (NotAQuery, BadDatabase, ValueError) as e:
        return Answer(error=str(e))
    a.duckdb_sql, a.method = conv.sql, conv.method
    a.rewrites = [(r.name, r.reason) for r in conv.rewrites]
    return a


def _cell(v):
    """A value JSON and JavaScript keep as it is, or its text."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int) and abs(v) < 2**53:  # larger integers would be rounded in JavaScript
        return v
    if isinstance(v, float) and math.isfinite(v):
        return v
    return str(v)


def to_json(a: Answer) -> str:
    d = asdict(a)
    for side in ("sqlite_rows", "duckdb_rows"):
        d[side] = [[_cell(v) for v in row] for row in d[side]]
    return json.dumps(d)
