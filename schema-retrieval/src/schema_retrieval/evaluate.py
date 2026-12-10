"""Score a retriever on an evaluation set.

    uv run python -m schema_retrieval.evaluate --retriever random --set wide10_validation

A retriever ranks the tables (and columns) of a schema for a question; it sees only the question
and the schema. Results go to results/<retriever>_<set>.json (aggregate) and .jsonl (per question).

Reference retrievers, to check the harness and bound the results:
- gold: the labelled tables first. Scores 100% wherever k is at least the number of gold items.
- random: a seeded random order. The floor any real method has to beat.
- schema-order: tables as the schema lists them (alphabetical), which is what cutting a long
  prompt at k tables would do.

Baselines that read the question: keyword and bm25 (schema_retrieval.lexical), and small embedding
models (schema_retrieval.embed; needs `uv run --group embed`). `--joins` adds the tables the top
ones refer to through keys (schema_retrieval.expand).

Columns are ranked by the retriever too; by default a table's columns follow it in schema order.

Table metrics are also broken down by how many tables a question needs (1, 2, 3+): most questions
need one table, so the overall number can hide a retriever that fails on joins.
"""

from __future__ import annotations

import argparse
import json
import random
from functools import partial
from pathlib import Path
from typing import Protocol

from .data import DATA_DIR, Example, read_jsonl
from .embed import MODELS, EmbeddingRetriever
from .expand import Expanded
from .lexical import BM25Retriever, KeywordRetriever
from .metrics import COLUMN_KS, KS, aggregate, score
from .schema import Schema

ROOT = Path(__file__).resolve().parents[2]


class Retriever(Protocol):
    name: str

    def rank_tables(self, question: str, schema: Schema) -> list[str]: ...


def rank_columns(retriever: Retriever, question: str, schema: Schema, tables: list[str]) -> list[str]:
    """The retriever's column ranking, or each ranked table's columns in schema order."""
    if hasattr(retriever, "rank_columns"):
        return retriever.rank_columns(question, schema)
    return [f"{t.lower()}.{c.name.lower()}" for t in tables for c in schema.tables[t.lower()].columns]


class GoldRetriever:
    """Labelled tables first, then the rest; built from the examples it will be asked about."""

    name = "gold"

    def __init__(self, examples: list[Example]):
        self.gold = {(e.question, e.schema): e for e in examples}

    def _example(self, question: str, schema: Schema) -> Example:
        return self.gold[(question, schema.ddl())]

    def rank_tables(self, question, schema):
        first = self._example(question, schema).tables
        return first + [t for t in schema.table_names() if t not in first]

    def rank_columns(self, question, schema):
        first = self._example(question, schema).columns
        return first + sorted(schema.columns() - set(first))


class RandomRetriever:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def rank_tables(self, question, schema):
        tables = schema.table_names()
        self.rng.shuffle(tables)
        return tables


class SchemaOrderRetriever:
    name = "schema-order"

    def rank_tables(self, question, schema):
        return schema.table_names()


def gold_bucket(n_tables: int) -> str:
    return str(n_tables) if n_tables < 3 else "3+"


def evaluate(retriever: Retriever, examples: list[Example], ks=KS, column_ks=COLUMN_KS) -> tuple[dict, list[dict]]:
    schemas: dict[str, Schema] = {}
    rows, table_scores, column_scores = [], [], []
    for e in examples:
        schema = schemas.get(e.schema) or schemas.setdefault(e.schema, Schema.from_ddl(e.schema))
        tables = retriever.rank_tables(e.question, schema)
        t = score(tables, e.tables, len(schema), ks)
        table_scores.append(t)
        row = {"id": e.id, "tables": tables[: max(ks)], "table_scores": t}
        if e.columns:
            columns = rank_columns(retriever, e.question, schema, tables)
            c = score(columns, e.columns, len(schema.columns()), column_ks)
            column_scores.append(c)
            row |= {"columns": columns[: max(column_ks)], "column_scores": c}
        rows.append(row)
    buckets: dict[str, list[dict]] = {}
    for e, t in zip(examples, table_scores):
        buckets.setdefault(gold_bucket(len(e.tables)), []).append(t)
    summary = {"retriever": retriever.name, "questions": len(examples),
               "tables": aggregate(table_scores), "columns": aggregate(column_scores),
               "tables_by_gold_size": {b: aggregate(buckets[b]) for b in sorted(buckets)}}
    return summary, rows


RETRIEVERS = {"gold": None, "random": RandomRetriever, "schema-order": SchemaOrderRetriever,
              "keyword": KeywordRetriever, "bm25": BM25Retriever,
              **{m: partial(EmbeddingRetriever, m) for m in MODELS}}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retriever", choices=sorted(RETRIEVERS))
    ap.add_argument("--model-path", help="a fine-tuned embedding model (folder or Hub repository) instead")
    ap.add_argument("--name", help="name for the --model-path model in results (default: its folder name)")
    ap.add_argument("--joins", action="store_true", help="expand the ranking along key links (schema_retrieval.expand)")
    ap.add_argument("--set", default="wide10_validation", help="name of a file in data/eval/, without .jsonl")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args(argv)

    examples = read_jsonl(args.data_dir / "eval" / f"{args.set}.jsonl")
    if args.model_path:
        name = args.name or Path(args.model_path).name
        retriever = EmbeddingRetriever(name, path=args.model_path)
    elif args.retriever == "gold":
        retriever = GoldRetriever(examples)
    elif args.retriever:
        retriever = RETRIEVERS[args.retriever]()
    else:
        ap.error("give --retriever or --model-path")
    if args.joins:
        retriever = Expanded(retriever)
    summary, rows = evaluate(retriever, examples)
    summary["set"] = args.set
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"{retriever.name}_{args.set}"
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    stem.with_suffix(".jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
