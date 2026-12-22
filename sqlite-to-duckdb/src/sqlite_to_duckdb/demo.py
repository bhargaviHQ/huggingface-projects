"""The Space's logic, kept out of space/app.py so it can be tested without Gradio.

answer(sql, schema_text, db_file) converts one query and, when a SQLite file is given, verifies it on
that file. The uploaded file is copied to DuckDB in a temporary folder that is deleted before answer
returns; nothing is kept.
"""

from __future__ import annotations

import sqlite3
import tempfile
from dataclasses import dataclass, field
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


@dataclass
class Answer:
    duckdb_sql: str = ""
    method: str = ""
    rewrites: list[tuple[str, str]] = field(default_factory=list)  # (name, reason)
    verdict: str = ""             # a verify verdict, or "" when there was no database
    verdict_text: str = ""
    detail: str = ""
    sqlite_rows: list = field(default_factory=list)
    duckdb_rows: list = field(default_factory=list)
    error: str = ""


def answer(sql: str, schema_text: str = "", db_file: Path | None = None) -> Answer:
    if not sql.strip():
        return Answer(error="Paste a SQLite query first.")
    try:
        if db_file is not None:
            with tempfile.TemporaryDirectory() as work:
                c = verify(sql, Path(db_file), prepare(Path(db_file), Path(work)))
            a = Answer(verdict=c.verdict, verdict_text=c.explanation, detail=c.detail,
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


def markdown(a: Answer) -> str:
    """The explanation shown under the converted query."""
    if a.error:
        return f"**Error:** {a.error}"
    lines = []
    if a.verdict:
        lines.append(f"**{a.verdict_text}**" + (f" {a.detail}" if a.detail else ""))
    if a.rewrites:
        lines.append("Changes beyond syntax:")
        lines += [f"- `{name}`: {reason}" for name, reason in a.rewrites]
    else:
        lines.append("No changes beyond syntax.")
    if not a.verdict:
        lines.append("Upload the SQLite database to check that both queries return the same rows.")
    lines.append(f"Conversion method: {a.method}.")
    return "\n\n".join(lines)
