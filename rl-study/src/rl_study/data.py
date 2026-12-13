"""The evaluation sets, as duckdb-text2sql builds them.

  spider_val  Spider-DuckDB validation v2: 895 questions, 20 databases unseen in training
  bird_hint   BIRD-DuckDB dev v1 with BIRD's evidence hint: 1,389 questions, 11 databases

Every example has id, db, db_path, schema, question, gold_sql, ordered, difficulty and, for BIRD,
evidence. Downloads go through text2sql (pinned dataset tags), so this study and the model cards
score the same questions.
"""

from __future__ import annotations

import random

SETS = ("spider_val", "bird_hint")


def load_set(name: str) -> list[dict]:
    from text2sql import bird_eval, sft

    if name == "spider_val":
        files = sft.spider_files()
        return [{"id": r["id"], "db": r["db_id"], "db_path": str(files["databases"] / f"{r['db_id']}.duckdb"),
                 "schema": r["schema"], "question": r["question"], "gold_sql": r["sql"],
                 "ordered": r["ordered"], "difficulty": "spider"}
                for r in sft._read_parquet(files["validation"])]
    if name == "bird_hint":
        files = bird_eval.bird_files()
        return bird_eval.bird_sets(sft._read_parquet(files["validation"]), files["databases"])["bird_dev_hint"]
    raise ValueError(f"unknown set {name!r}; choose from {SETS}")


def subset(examples: list[dict], n: int, seed: int = 0) -> list[dict]:
    """A fixed random subset (the same for every model with the same seed), in the original order."""
    if not n or n >= len(examples):
        return examples
    keep = set(random.Random(seed).sample(range(len(examples)), n))
    return [ex for i, ex in enumerate(examples) if i in keep]
