"""Evaluation examples from Spider-DuckDB, each labelled with the tables and columns its SQL uses.

    uv run python -m schema_retrieval.data

downloads the dataset's Parquet files (a pinned revision, about 600 KB) into data/, labels every
example with text2sql-style gold tables and columns (schema_retrieval.gold), and writes
data/eval/spider_<split>.jsonl plus a report of the set's shape. Spider's validation databases do
not appear in its training split, so validation is the held-out evaluation set. It also writes the
validation questions on wide schemas (schema_retrieval.wide) as data/eval/wide<N>_validation.jsonl.
"""

from __future__ import annotations

import json
import statistics
import sys
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import duckdb

from .gold import check_tables, gold
from .schema import Schema

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DATASET = "bhargavis/spider-duckdb"
REVISION = "v2"  # tag on the Hub; pinned so the evaluation set does not change under us
SPLITS = ("train", "validation")
WIDE_SIZES = (5, 10)  # databases merged into one wide schema


@dataclass
class Example:
    id: str
    db_id: str
    question: str
    sql: str
    schema: str  # CREATE TABLE statements of the whole database
    tables: list[str]  # gold, lower case, sorted
    columns: list[str]  # gold 'table.column', lower case, sorted


def download(split: str, revision: str = REVISION, data_dir: Path = DATA_DIR) -> Path:
    path = data_dir / "spider_duckdb" / revision / f"{split}.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/data/{split}.parquet"
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def label(rows: list[tuple[str, str, str, str, str]]) -> tuple[list[Example], Counter]:
    """Gold labels for (id, db_id, question, sql, schema) rows; examples that cannot be labelled,
    or where DuckDB's parser disagrees on the tables, are dropped and counted."""
    examples, dropped = [], Counter()
    schemas: dict[str, Schema] = {}
    con = duckdb.connect()
    for id_, db_id, question, sql, ddl in rows:
        schema = schemas.get(ddl) or schemas.setdefault(ddl, Schema.from_ddl(ddl))
        try:
            g = gold(sql, schema)
        except ValueError:
            dropped["unresolved"] += 1
            continue
        if not check_tables(sql, schema, g, con):
            dropped["parsers disagree"] += 1
            continue
        examples.append(Example(id_, db_id, question, sql, ddl, sorted(g.tables), sorted(g.columns)))
    return examples, dropped


def load_split(split: str, data_dir: Path = DATA_DIR) -> tuple[list[Example], Counter]:
    rows = duckdb.sql(f"SELECT id, db_id, question, sql, schema FROM read_parquet('{download(split, data_dir=data_dir)}') "
                      "ORDER BY id").fetchall()
    return label(rows)


def report(examples: list[Example], dropped: Counter) -> dict:
    by_db = {e.db_id: len(Schema.from_ddl(e.schema)) for e in {e.db_id: e for e in examples}.values()}
    sizes = list(by_db.values())
    return {
        "examples": len(examples),
        "dropped": dict(dropped),
        "databases": len(by_db),
        "tables_per_database": {"mean": round(statistics.mean(sizes), 1), "max": max(sizes)},
        "gold_tables_per_question": dict(sorted(Counter(len(e.tables) for e in examples).items())),
        "questions_without_gold_columns": sum(not e.columns for e in examples),
    }


def write_jsonl(examples: list[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(e)) + "\n" for e in examples))


def read_jsonl(path: Path) -> list[Example]:
    return [Example(**json.loads(line)) for line in Path(path).read_text().splitlines() if line]


def main(data_dir: Path = DATA_DIR) -> dict:
    from .wide import widen

    reports = {}
    for split in SPLITS:
        examples, dropped = load_split(split, data_dir)
        write_jsonl(examples, data_dir / "eval" / f"spider_{split}.jsonl")
        reports[split] = report(examples, dropped)
    for size in WIDE_SIZES:
        wide = widen(examples, size)  # validation, the last split
        write_jsonl(wide, data_dir / "eval" / f"wide{size}_validation.jsonl")
        reports[f"wide{size}_validation"] = report(wide, Counter())
    (data_dir / "eval" / "report.json").write_text(json.dumps(reports, indent=2))
    return reports


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR), indent=2))
