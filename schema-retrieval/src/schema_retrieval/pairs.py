"""Training triplets for fine-tuning a table retriever, from Spider's training split.

    uv run python -m schema_retrieval.pairs            # writes data/train/triplets_wide10.jsonl

Each row is (anchor, positive, negative):

- anchor: the question, with the model's query instruction in front if it has one;
- positive: a gold table of the question, written as in schema_retrieval.embed
  ("singer: singer id, name, country, ...");
- negative: a table of the same schema that is not gold for the question.

Questions get the schema of a wide database (training databases merged in groups of 10, as for
the wide validation sets), so negatives can come from the question's own database or from another
database in the group, which is the confusion the error analysis found for the embedding models.
The negatives are hard ones: BM25's highest-ranked tables that are not gold, `negatives` per
positive. Another gold table of the same question is never a negative.

With in-batch negatives (MultipleNegativesRankingLoss), the other rows of a batch are negatives
too. A question with several gold tables appears in several rows, so training must keep rows with
the same anchor out of one batch (sentence-transformers' NO_DUPLICATES batch sampler does this).

Spider's validation databases never appear in its training split, so nothing here overlaps the
evaluation sets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import DATA_DIR, Example, read_jsonl
from .embed import MODELS, table_text
from .lexical import BM25Retriever
from .schema import Schema
from .wide import widen


def triplets(examples: list[Example], negatives: int = 3, query_prefix: str = "") -> list[dict]:
    bm25 = BM25Retriever()
    schemas: dict[str, Schema] = {}
    rows = []
    for e in examples:
        schema = schemas.get(e.schema) or schemas.setdefault(e.schema, Schema.from_ddl(e.schema))
        gold = set(e.tables)
        hard = [t for t in bm25.rank_tables(e.question, schema) if t not in gold][:negatives]
        for g in e.tables:
            for n in hard:
                rows.append({"id": e.id, "anchor": query_prefix + e.question,
                             "positive": table_text(schema, g), "negative": table_text(schema, n)})
    return rows


def main(argv: list[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="bge-small", choices=sorted(MODELS), help="for its query instruction")
    ap.add_argument("--wide", type=int, default=10, help="databases merged per schema (1 = Spider's own)")
    ap.add_argument("--negatives", type=int, default=3, help="hard negatives per positive")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args(argv)

    examples = read_jsonl(args.data_dir / "eval" / "spider_train.jsonl")
    if args.wide > 1:
        examples = widen(examples, args.wide)
    rows = triplets(examples, args.negatives, MODELS[args.model].query_prefix)
    out = args.data_dir / "train" / f"triplets_wide{args.wide}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} triplets from {len(examples)} questions -> {out}")
    return rows


if __name__ == "__main__":
    main()
