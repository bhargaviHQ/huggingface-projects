"""Error analysis: which questions each retriever misses at k, and why.

    uv run python -m schema_retrieval.errors --set wide10_validation --k 5 bm25 bge-small minilm

reads results/<retriever>_<set>.jsonl (from schema_retrieval.evaluate) and the evaluation set, and
prints a Markdown report (also written to results/errors_<set>_k<k>.md):

1. Each gold table a retriever left out of its top k gets one reason, checked in this order:
   - unmentioned: no word of the question (after the lexical tokenizer) appears in the table's
     name or its column names. Typically a link table such as `singer_in_concert`, which the SQL
     needs for a join but a person asking the question never names.
   - other database: a table from a different original database took its place in the top k.
     Only possible on the wide sets, and the cost of merging schemas.
   - same database: it lost to tables of its own database.
2. How the misses overlap: questions every retriever misses, and those only one misses.
3. The tables missed most often, and a few questions every retriever misses.

The original database of each table comes from spider_validation, which has the same question ids.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .data import DATA_DIR, Example, read_jsonl
from .lexical import tokenize
from .schema import Schema

ROOT = Path(__file__).resolve().parents[2]
REASONS = ("unmentioned", "other database", "same database")


def table_words(schema: Schema, table: str) -> set[str]:
    t = schema.tables[table]
    return set(tokenize(t.name)).union(*(tokenize(c.name) for c in t.columns))


def reason(question: str, table: str, top: list[str], schema: Schema, own_db: set[str]) -> str:
    if not set(tokenize(question)) & table_words(schema, table):
        return "unmentioned"
    if any(t not in own_db for t in top):
        return "other database"
    return "same database"


def analyse(examples: list[Example], own_dbs: dict[str, set[str]], rows: list[dict], k: int) -> dict:
    """Misses of one retriever: question ids, a reason per missed table, and the missed tables."""
    by_id = {e.id: e for e in examples}
    schemas: dict[str, Schema] = {}
    missed, reasons, tables = [], Counter(), Counter()
    for row in rows:
        if row["table_scores"][f"complete@{k}"] == 1.0:
            continue
        e = by_id[row["id"]]
        schema = schemas.get(e.schema) or schemas.setdefault(e.schema, Schema.from_ddl(e.schema))
        top = row["tables"][:k]
        missed.append(e.id)
        for t in e.tables:
            if t not in top:
                reasons[reason(e.question, t, top, schema, own_dbs[e.id])] += 1
                tables[t] += 1
    return {"missed": missed, "reasons": reasons, "tables": tables}


def report(name: str, k: int, examples: list[Example], analyses: dict[str, dict], show: int = 5) -> str:
    n = len(examples)
    out = [f"# Missed questions on `{name}` at k = {k}", "",
           "| Retriever | Questions missed | Missed gold tables | " + " | ".join(REASONS) + " |",
           "|---|---|---|" + "---|" * len(REASONS)]
    for r, a in analyses.items():
        total = sum(a["reasons"].values())
        cells = [f"{a['reasons'][x]} ({100 * a['reasons'][x] / total:.0f}%)" if total else "0" for x in REASONS]
        out.append(f"| {r} | {len(a['missed'])} of {n} | {total} | " + " | ".join(cells) + " |")

    sets = {r: set(a["missed"]) for r, a in analyses.items()}
    every = set.intersection(*sets.values()) if sets else set()
    out += ["", f"Missed by every retriever: {len(every)}."]
    for r, s in sets.items():
        others = set().union(*(v for o, v in sets.items() if o != r))
        out.append(f"Missed only by {r}: {len(s - others)}.")

    total_tables = sum((a["tables"] for a in analyses.values()), Counter())
    out += ["", "Tables missed most often (all retrievers together):", ""]
    out += [f"- `{t}`: {c}" for t, c in total_tables.most_common(10)]

    by_id = {e.id: e for e in examples}
    out += ["", "Questions every retriever misses (first few):", ""]
    for qid in sorted(every)[:show]:
        e = by_id[qid]
        out.append(f"- {e.question} Gold: {', '.join(f'`{t}`' for t in e.tables)}.")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("retrievers", nargs="+")
    ap.add_argument("--set", default="wide10_validation")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args(argv)

    examples = read_jsonl(args.data_dir / "eval" / f"{args.set}.jsonl")
    original = {e.id: e.schema for e in read_jsonl(args.data_dir / "eval" / "spider_validation.jsonl")}
    tables_of: dict[str, set[str]] = {}
    own_dbs = {e.id: tables_of.setdefault(original[e.id], set(Schema.from_ddl(original[e.id]).table_names()))
               for e in examples}
    analyses = {}
    for r in args.retrievers:
        path = args.results_dir / f"{r}_{args.set}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        analyses[r] = analyse(examples, own_dbs, rows, args.k)
    text = report(args.set, args.k, examples, analyses)
    (args.results_dir / f"errors_{args.set}_k{args.k}.md").write_text(text)
    print(text)
    return text


if __name__ == "__main__":
    main()
