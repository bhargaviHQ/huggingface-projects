"""Where the column names that do not exist come from.

    uv run python -m rl_study.columns results/samples_run2_*.jsonl

Reruns every answer that failed with an unknown column (it fails before reading any data, so this is
quick), takes the name from DuckDB's message and looks it up in the question's database:

  other_table   a column of another table in the database: a missing join, or the wrong table
  punctuation   a column once case, spaces and punctuation are ignored, e.g. examination_date for
                "Examination Date"
  quoted_text   not a column, and written in double quotes: usually text that needed single quotes
  invented      no column in the database has this name
  unclear       the message names no column, or the query no longer fails
DuckDB stops at the first problem, so an answer with several wrong names counts once.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
from text2sql.compare import SANDBOX_CONFIG

from .data import load_set
from .report import load

CAUSES = ("other_table", "punctuation", "quoted_text", "invented", "unclear")
_NAME = re.compile(r'Referenced column "([^"]*)" not found|does not have a column named "([^"]*)"')


def _letters(name: str) -> str:
    return re.sub(r"[\W_]", "", name.lower())


def column_names(con: duckdb.DuckDBPyConnection) -> set[str]:
    return {c for (c,) in con.execute("SELECT column_name FROM duckdb_columns() WHERE NOT internal").fetchall()}


def cause(con: duckdb.DuckDBPyConnection, names: set[str], sql: str) -> str:
    """Why the query names a column that is not there. `names` are the database's columns."""
    try:
        con.execute(sql)
        return "unclear"
    except duckdb.Error as e:
        found = _NAME.search(str(e).splitlines()[0])
    if not found:
        return "unclear"
    name = found[1] or found[2] or ""
    if name.lower() in {n.lower() for n in names}:
        return "other_table"
    if _letters(name) and _letters(name) in {_letters(n) for n in names}:
        return "punctuation"
    return "quoted_text" if f'"{name}"' in sql else "invented"


def count_causes(records: list[dict], db_paths: dict[str, str]) -> Counter:
    """Causes over all answers with an unknown column. `db_paths` maps a database name to its file."""
    by_db: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        by_db[r["db"]].update(s for s, k in zip(r["sqls"], r.get("kinds", [])) if k == "unknown_column")
    out: Counter = Counter()
    for db, sqls in by_db.items():
        with duckdb.connect(db_paths[db], read_only=True, config=dict(SANDBOX_CONFIG)) as con:
            names = column_names(con)
            for sql, n in sqls.items():
                out[cause(con, names, sql)] += n
    return out


def table(rows: dict[tuple[str, str], Counter]) -> str:
    """One row per (model, set): answers with an unknown column and the share of each cause."""
    lines = ["| model | set | unknown columns | " + " | ".join(c.replace("_", " ") for c in CAUSES) + " |",
             "|---|---|---|" + "---|" * len(CAUSES)]
    for (model, name), c in rows.items():
        total = c.total()
        shares = " | ".join(f"{c[k] / total:.1%}" if total else "-" for k in CAUSES)
        lines.append(f"| {model} | {name} | {total} | {shares} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    paths: dict[str, dict[str, str]] = {}
    rows = {}
    for model, records in load(args.files).items():
        for name in sorted({r["set"] for r in records}):
            if name not in paths:
                paths[name] = {ex["db"]: ex["db_path"] for ex in load_set(name)}
            rows[model, name] = count_causes([r for r in records if r["set"] == name], paths[name])
    print(table(rows))


if __name__ == "__main__":
    main()
