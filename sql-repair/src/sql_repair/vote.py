"""Execution-based self-consistency, the alternative to repair: sample several queries, run them, drop
those that fail or return nothing, and answer with the result most of them agree on.

Like the repair loop, voting uses only inference-time information. Results are compared as unordered
rows, because whether the question asks for an order is known only from the evaluation set.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable
from pathlib import Path

from text2sql.compare import _norm_row, run_query

MAX_ROWS = 10_000  # a runaway join is cut here; two cut results still compare on the rows fetched


def result_of(db_path: str | Path, sql: str, timeout_s: float = 10.0) -> Hashable | None:
    """A key equal for queries with the same rows; None if the query fails or returns no rows."""
    if not sql.strip():
        return None
    try:
        rows = run_query(Path(db_path), sql, timeout_s=timeout_s, threads=1, sandbox=True, max_rows=MAX_ROWS)
    except Exception:  # noqa: BLE001 - any failure removes the candidate
        return None
    return frozenset(Counter(_norm_row(r) for r in rows).items()) if rows else None


def pick(results: list[Hashable | None]) -> int:
    """Index of the answer: the first query with the most common result. Ties go to the result that
    appeared first; if no query returned rows, the first query is the answer."""
    counts = Counter(r for r in results if r is not None)
    if not counts:
        return 0
    return results.index(counts.most_common(1)[0][0])  # most_common keeps first-seen order on ties
