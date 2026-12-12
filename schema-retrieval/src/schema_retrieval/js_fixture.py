"""Rankings for checking the JavaScript port of BM25 + join expansion in duckdb-text2sql's browser demo.

    uv run python -m schema_retrieval.js_fixture ../duckdb-text2sql/tests/fixtures/retrieve_bm25.json

Writes the wide schemas (table and column names only) and, for every 15th question of wide10_validation,
the full ranking that BM25Retriever with join expansion gives. duckdb-text2sql/web/retrieve.test.js
ranks the same questions in JavaScript and must get the same order.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .data import DATA_DIR, read_jsonl
from .expand import Expanded
from .lexical import BM25Retriever
from .schema import Schema


def fixture(set_name: str = "wide10_validation", every: int = 15, data_dir: Path = DATA_DIR) -> dict:
    examples = read_jsonl(data_dir / "eval" / f"{set_name}.jsonl")[::every]
    retriever = Expanded(BM25Retriever())
    schemas: dict[str, Schema] = {}
    cases = []
    for e in examples:
        schema = schemas.get(e.db_id) or schemas.setdefault(e.db_id, Schema.from_ddl(e.schema))
        cases.append({"schema": e.db_id, "question": e.question, "ranking": retriever.rank_tables(e.question, schema)})
    tables = {db: [{"name": t.name, "columns": [c.name for c in t.columns]} for t in s.tables.values()]
              for db, s in sorted(schemas.items())}
    return {"source": f"schema_retrieval.js_fixture, {set_name}, every {every}th question",
            "schemas": tables, "cases": cases}


def main(argv: list[str] | None = None) -> None:
    out = Path((argv or sys.argv[1:])[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture(), indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
