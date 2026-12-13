"""Score k sampled answers to one question, and measure how different they are.

Each answer is scored like the GRPO reward in duckdb-text2sql (text2sql.reward): the SQL runs in the
sandbox (read-only, one SELECT, a timeout, at most len(gold) + 1 rows fetched) and is correct when
compare.results_match says it returns the gold rows. Samples repeat a lot, so each distinct query
(after normalization) runs once per question.

Diversity, per question:
  distinct_sql      distinct queries among the k answers (after normalization)
  distinct_results  distinct result sets among the answers that ran
A model that only sharpens should lose diversity first: fewer distinct queries, the same few answers.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import sqlglot
from text2sql.compare import results_match, run_query
from text2sql.reward import gold_rows

NO_SQL, EXEC_ERROR, WRONG, CORRECT = "no_sql", "exec_error", "wrong_result", "correct"


def normalize_sql(sql: str) -> str:
    """Canonical text, so answers that differ only in spacing, case or quoting count as one."""
    text = " ".join(sql.split())
    try:
        return sqlglot.parse_one(text, read="duckdb").sql(dialect="duckdb", normalize=True)
    except Exception:
        return text.lower()


def result_key(rows: list, ordered: bool) -> str:
    cells = [repr(r) for r in rows]
    if not ordered:
        cells.sort()
    return hashlib.sha1("\n".join(cells).encode()).hexdigest()[:16]


@dataclass
class Scored:
    status: str
    result: str | None  # result_key for answers that ran, else None


def score_one(db_path: str, gold_sql: str, ordered: bool, sql: str, timeout_s: float) -> Scored:
    if not sql.strip():
        return Scored(NO_SQL, None)
    gold = list(gold_rows(db_path, gold_sql))
    try:
        pred = run_query(Path(db_path), sql, timeout_s=timeout_s, threads=1, sandbox=True,
                         max_rows=len(gold) + 1)
    except Exception:
        return Scored(EXEC_ERROR, None)
    return Scored(CORRECT if results_match(gold, pred, ordered) else WRONG, result_key(pred, ordered))


def score_samples(ex: dict, sqls: list[str], timeout_s: float = 10.0) -> dict:
    """Per-question record: statuses in sample order, n_correct and the two diversity counts."""
    cache: dict[str, Scored] = {}
    scored = []
    for sql in sqls:
        key = normalize_sql(sql) if sql.strip() else ""
        if key not in cache:
            cache[key] = score_one(ex["db_path"], ex["gold_sql"], ex["ordered"], sql, timeout_s)
        scored.append(cache[key])
    return {
        "statuses": [s.status for s in scored],
        "n": len(scored),
        "n_correct": sum(s.status == CORRECT for s in scored),
        "distinct_sql": len({k for k in cache if k}),
        "distinct_results": len({s.result for s in scored if s.result is not None}),
    }
