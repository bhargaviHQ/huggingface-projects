"""Scoring a ranking of tables (or columns) against the gold labels of one question.

- recall@k: the share of the gold tables that are in the top k.
- complete@k: 1 if all gold tables are in the top k, else 0. This is the number that matters for
  text-to-SQL: a query that needs three tables cannot be written from two of them.
- tables needed: the smallest k with complete@k = 1, i.e. how many tables the SQL model would
  have to read to see everything the question needs. Gold items missing from the ranking count as
  needing the whole schema.

Names are compared in lower case. Column metrics skip questions without gold columns (such as
`SELECT count(*) FROM t`).
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence

KS = (1, 3, 5, 10)  # cutoffs for tables
COLUMN_KS = (5, 10, 20)  # questions use more columns than tables


def _ranks(ranking: Sequence[str], gold: Sequence[str], universe: int) -> list[int]:
    pos = {}
    for i, name in enumerate(ranking):
        pos.setdefault(name.lower(), i + 1)
    return [pos.get(g.lower(), universe) for g in gold]


def recall_at(ranking: Sequence[str], gold: Sequence[str], k: int) -> float:
    top = {r.lower() for r in ranking[:k]}
    return sum(g.lower() in top for g in gold) / len(gold)


def complete_at(ranking: Sequence[str], gold: Sequence[str], k: int) -> float:
    return float(recall_at(ranking, gold, k) == 1.0)


def needed(ranking: Sequence[str], gold: Sequence[str], universe: int) -> int:
    """Smallest k with every gold item in the top k; `universe` (schema size) if one is missing."""
    return max(max(_ranks(ranking, gold, universe)), len(gold))


def score(ranking: Sequence[str], gold: Sequence[str], universe: int, ks: Sequence[int] = KS) -> dict[str, float]:
    out = {f"recall@{k}": recall_at(ranking, gold, k) for k in ks}
    out |= {f"complete@{k}": complete_at(ranking, gold, k) for k in ks}
    out["needed"] = float(needed(ranking, gold, universe))
    return out


def aggregate(scores: list[dict[str, float]]) -> dict[str, float]:
    """Mean of each metric in percent (median for 'needed'), over the questions scored."""
    if not scores:
        return {}
    out = {}
    for key in scores[0]:
        values = [s[key] for s in scores]
        out[key] = statistics.median(values) if key == "needed" else round(100 * statistics.mean(values), 1)
    out["questions"] = len(scores)
    return out
