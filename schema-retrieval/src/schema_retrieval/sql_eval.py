"""Text-to-SQL accuracy on wide schemas, with and without retrieval.

    python -m schema_retrieval.sql_eval --set wide10_validation --k 5 --retrievers bm25+joins minilm+joins \
        --model-path bhargavis/schema-retrieval-bge-small

The duckdb-text2sql model (run 2, the one the browser demo runs) answers every question of a wide set
several times, with a different schema in its prompt each time:

- own: the question's own Spider database, as in its training and in duckdb-text2sql's results
- full: the whole wide schema (40 tables or so for wide10)
- <retriever>@k: the k tables a retriever ranks first, taken from the wide schema; `--model-path` adds a
  fine-tuned embedding model (with join expansion) as one more retriever
- gold: only the tables the reference SQL uses; an upper bound for any retriever

The SQL always runs on the question's own database, so a query that uses a table from another
database in the group fails, which is the point. Tables are written in schema (alphabetical) order
in every condition, so the retriever's ranking does not leak into the prompt.

Building the prompt sets needs only this package. Generating SQL needs the duckdb-text2sql package and
a GPU: notebooks/kaggle_text2sql.ipynb installs both. Results go to results/sql_<set>.json (summary)
and .jsonl (per question and condition).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from .data import DATA_DIR, Example, read_jsonl
from .schema import Schema

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = "bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora@run2"


def pruned(schema: Schema, ranking: list[str], k: int) -> str:
    """The first k tables of a ranking, written in schema order."""
    keep = {t.lower() for t in ranking[:k]}
    return schema.ddl([t for t in schema.table_names() if t in keep])


def prompt_sets(wide: list[Example], own: dict[str, Example], rankings: dict[str, dict[str, list[str]]],
                k: int) -> dict[str, list[dict]]:
    """Condition name -> [{id, question, schema}], every condition over the same questions in the same order.

    `own` maps a question id to the same question on its own database; `rankings` maps a retriever name to
    its table ranking for each question id on the wide schema."""
    schemas: dict[str, Schema] = {}
    sets: dict[str, list[dict]] = {"own": [], "full": [], **{f"{r}@{k}": [] for r in rankings}, "gold": []}
    for e in wide:
        schema = schemas.get(e.schema) or schemas.setdefault(e.schema, Schema.from_ddl(e.schema))
        row = {"id": e.id, "question": e.question}
        sets["own"].append(row | {"schema": own[e.id].schema})
        sets["full"].append(row | {"schema": e.schema})
        for r, ranks in rankings.items():
            sets[f"{r}@{k}"].append(row | {"schema": pruned(schema, ranks[e.id], k)})
        sets["gold"].append(row | {"schema": pruned(schema, e.tables, len(e.tables))})
    return sets


def attach(sets: dict[str, list[dict]], rows: dict[str, dict], db_dir: Path) -> dict[str, list[dict]]:
    """Add what duckdb-text2sql's scoring needs (db, db_path, gold_sql, ordered, difficulty) from the
    Spider-DuckDB validation rows, keyed by question id."""
    def full(ex: dict) -> dict:
        r = rows[ex["id"]]
        return ex | {"db": r["db_id"], "db_path": str(db_dir / f"{r['db_id']}.duckdb"), "gold_sql": r["sql"],
                     "ordered": r["ordered"], "difficulty": "spider"}

    return {name: [full(ex) for ex in exs] for name, exs in sets.items()}


def label(records: list[dict], rankings: dict[str, dict[str, list[str]]], k: int) -> list[dict]:
    """duckdb-text2sql's evaluation records (with `set`) as records with `condition`, and for retriever
    conditions the k tables that were in the prompt."""
    out = []
    for rec in records:
        rec = dict(rec)
        rec = {"condition": rec.pop("set"), **rec}
        retriever = rec["condition"].removesuffix(f"@{k}")
        if retriever != rec["condition"] and retriever in rankings:
            rec["tables"] = rankings[retriever][rec["id"]][:k]
        out.append(rec)
    return out


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for b questions right only in one condition and c only in the other."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(records: list[dict], base: str = "full") -> dict[str, dict]:
    """Accuracy per condition, and each condition against `base` on the same questions."""
    by = {}
    for r in records:
        by.setdefault(r["condition"], {})[r["id"]] = r["correct"]
    out = {}
    for name, res in by.items():
        ref = by.get(base, {})
        gained = sum(1 for i, ok in res.items() if ok and not ref.get(i, False))
        lost = sum(1 for i, ok in res.items() if not ok and ref.get(i, False))
        out[name] = {"n": len(res), "accuracy": round(100 * sum(res.values()) / len(res), 1),
                     f"gained_vs_{base}": gained, f"lost_vs_{base}": lost, "p": round(mcnemar(gained, lost), 4)}
    return out


def by_complete(records: list[dict], wide: list[Example], k: int) -> dict[str, dict]:
    """For each retriever condition, accuracy where the k tables include every gold table and where they do not."""
    gold = {e.id: set(e.tables) for e in wide}
    out: dict[str, dict] = {}
    for r in records:
        if "tables" not in r:
            continue
        key = "complete" if gold[r["id"]] <= set(r["tables"]) else "incomplete"
        out.setdefault(r["condition"], {}).setdefault(key, []).append(r["correct"])
    return {c: {key: {"n": len(v), "accuracy": round(100 * sum(v) / len(v), 1)} for key, v in sorted(d.items())}
            for c, d in out.items()}


def rank(names: list[str], wide: list[Example], model_path: str | None = None,
         model_name: str = "bge-small-tables") -> dict[str, dict[str, list[str]]]:
    """Table rankings for each question from retrievers named as in the evaluation CLI ('bm25', 'minilm+joins'),
    plus a fine-tuned embedding model with join expansion if `model_path` is given."""
    from .embed import EmbeddingRetriever
    from .evaluate import RETRIEVERS
    from .expand import Expanded

    retrievers = {}
    for name in names:
        base, _, joins = name.partition("+")
        retriever = RETRIEVERS[base]()
        retrievers[name] = Expanded(retriever) if joins else retriever
    if model_path:
        retrievers[f"{model_name}+joins"] = Expanded(EmbeddingRetriever(model_name, path=model_path))
    out = {}
    schemas: dict[str, Schema] = {}
    for name, retriever in retrievers.items():
        out[name] = {e.id: retriever.rank_tables(e.question, schemas.get(e.schema)
                                                 or schemas.setdefault(e.schema, Schema.from_ddl(e.schema)))
                     for e in wide}
    return out


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="wide10_validation", help="a wide set in data/eval/, without .jsonl")
    ap.add_argument("--retrievers", nargs="+", default=["bm25+joins", "minilm+joins"])
    ap.add_argument("--model-path", help="a fine-tuned embedding model (folder or Hub repository) to add")
    ap.add_argument("--name", default="bge-small-tables", help="name for the --model-path model in results")
    ap.add_argument("--k", type=int, default=5, help="tables kept from each ranking")
    ap.add_argument("--adapter", default=ADAPTER, help="duckdb-text2sql LoRA adapter, repo@revision")
    ap.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args(argv)

    import duckdb
    from text2sql import sft

    wide = read_jsonl(args.data_dir / "eval" / f"{args.set}.jsonl")[: args.limit]
    own = {e.id: e for e in read_jsonl(args.data_dir / "eval" / "spider_validation.jsonl")}
    rankings = rank(args.retrievers, wide, args.model_path, args.name)
    spider = sft.spider_files()
    rows = {r[0]: {"db_id": r[1], "sql": r[2], "ordered": r[3]} for r in duckdb.sql(
        f"SELECT id, db_id, sql, ordered FROM read_parquet('{spider['validation']}')").fetchall()}
    sets = attach(prompt_sets(wide, own, rankings, args.k), rows, spider["databases"])

    cfg = sft.Config()
    model, tok = sft.load_model(cfg)
    t0 = time.time()
    res, _ = sft.evaluate_adapter(model, tok, sets, cfg, args.adapter)
    seconds = round(time.time() - t0)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"sql_{args.set}"
    # the raw predictions first, so an error below cannot lose an hour of generation
    stem.with_suffix(".raw.json").write_text(json.dumps(res))
    records = label(res["records"], rankings, args.k)
    stem.with_suffix(".jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    tokens = {name: round(sum(len(tok(sft.prompt_text(tok, ex["schema"], ex["question"]),
                                      add_special_tokens=False)["input_ids"]) for ex in exs) / len(exs))
              for name, exs in sets.items()}
    summary = {"set": args.set, "k": args.k, "adapter": args.adapter, "questions": len(wide), "seconds": seconds,
               "conditions": {name: s | {"prompt_tokens": tokens[name], "seconds": res["summary"][name]["seconds"]}
                              for name, s in compare(records).items()},
               "retrieval_complete": by_complete(records, wide, args.k)}
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
