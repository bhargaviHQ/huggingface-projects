"""Score k sampled answers to one question, and measure how different they are.

Each answer is scored like the GRPO reward in duckdb-text2sql (text2sql.reward): the SQL runs in the
sandbox (read-only, one SELECT, a timeout, at most len(gold) + 1 rows fetched) and is correct when
compare.results_match says it returns the gold rows. Samples repeat a lot, so each distinct query
(after normalization) runs once per question.

Diversity, per question:
  distinct_sql      distinct queries among the k answers (after normalization)
  distinct_results  distinct result sets among the answers that ran
A model that only sharpens should lose diversity first: fewer distinct queries, the same few answers.

Every answer also gets a kind (KINDS): why it failed, or `correct`. Errors are classified from
DuckDB's message (unknown column, unknown table, syntax, types, ...); answers that run but are wrong
are split by whether the column count, the row count or only the values differ.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import sqlglot
from text2sql.compare import UnsafeQuery, results_match, run_query
from text2sql.reward import gold_rows

from .guard import Guard, Hung

START_S = 60.0  # allowance on top of the query timeouts: starting a worker, imports, a slow disk

NO_SQL, EXEC_ERROR, WRONG, CORRECT = "no_sql", "exec_error", "wrong_result", "correct"

# (kind, pattern on the first line of the error message), first match wins
_ERROR_KINDS = (
    ("timeout", r"^INTERRUPT Error"),
    ("unknown_column", r'Referenced column "[^"]*" not found|does not have a column named'),
    ("unknown_table", r'^Catalog Error: Table with name|Referenced table "[^"]*" not found'),
    ("unknown_function", r"^Catalog Error: (Scalar|Aggregate|Table) Function with name"),
    ("group_by", r"must appear in the GROUP BY clause"),
    ("type_mismatch", r"^Conversion Error|Cannot compare values of type|Cannot mix values of type|"
                      r"No function matches the given name and argument types"),
    ("syntax", r"^Parser Error"),
)
KINDS = (CORRECT, "wrong_columns", "wrong_row_count", "wrong_values", NO_SQL, "not_select",
         *(k for k, _ in _ERROR_KINDS), "other_error")


def error_kind(exc: Exception) -> str:
    if isinstance(exc, UnsafeQuery):
        return "not_select"
    first = str(exc).splitlines()[0] if str(exc) else ""
    for kind, pattern in _ERROR_KINDS:
        if re.search(pattern, first):
            return kind
    return "other_error"


def wrong_kind(gold: list, pred: list) -> str:
    """Why rows that do not match differ. pred is capped at len(gold) + 1 rows, enough to tell."""
    if gold and pred and len(gold[0]) != len(pred[0]):
        return "wrong_columns"
    if len(gold) != len(pred):
        return "wrong_row_count"
    return "wrong_values"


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
    kind: str = CORRECT


def score_one(db_path: str, gold_sql: str, ordered: bool, sql: str, timeout_s: float) -> Scored:
    if not sql.strip():
        return Scored(NO_SQL, None, NO_SQL)
    gold = list(gold_rows(db_path, gold_sql))
    try:
        pred = run_query(Path(db_path), sql, timeout_s=timeout_s, threads=1, sandbox=True,
                         max_rows=len(gold) + 1)
    except Exception as e:
        return Scored(EXEC_ERROR, None, error_kind(e))
    if results_match(gold, pred, ordered):
        return Scored(CORRECT, result_key(pred, ordered), CORRECT)
    return Scored(WRONG, result_key(pred, ordered), wrong_kind(gold, pred))


def score_samples(ex: dict, sqls: list[str], timeout_s: float = 10.0, guard: Guard | None = None) -> dict:
    """Per-question record: statuses in sample order, n_correct and the two diversity counts. With a
    guard, an answer that hangs the parser or ignores its timeout counts as a timeout, and is printed."""

    def run(fn, *args):
        return guard.call(fn, *args, limit_s=2 * timeout_s + START_S) if guard else fn(*args)

    def hung(sql: str, e: Hung) -> Scored:
        print(f"killed while scoring {ex.get('id')}: {e}; counted as a timeout: {sql!r}", flush=True)
        return Scored(EXEC_ERROR, None, "timeout")

    cache: dict[str, Scored] = {}
    seen: dict[str, str] = {}
    scored = []
    for sql in sqls:
        if sql in seen:  # the same text again: no second parse
            scored.append(cache[seen[sql]])
            continue
        try:
            key = run(normalize_sql, sql) if sql.strip() else ""
        except Hung as e:
            key = sql.lower()
            cache[key] = hung(sql, e)
        if key not in cache:
            try:
                cache[key] = run(score_one, ex["db_path"], ex["gold_sql"], ex["ordered"], sql, timeout_s)
            except Hung as e:
                cache[key] = hung(sql, e)
        seen[sql] = key
        scored.append(cache[key])
    return {
        "statuses": [s.status for s in scored],
        "kinds": [s.kind for s in scored],
        "n": len(scored),
        "n_correct": sum(s.status == CORRECT for s in scored),
        "distinct_sql": len({k for k in cache if k}),
        "distinct_results": len({s.result for s in scored if s.result is not None}),
    }
