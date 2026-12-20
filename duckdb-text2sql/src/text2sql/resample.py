"""Second chances for a question whose first query failed or returned nothing: sample more queries, drop
those that fail or return no rows, and take the result most of them agree on. The Python version of
web/resample.js, kept the same so both demos answer alike. Measured in ../sql-repair.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable
from dataclasses import dataclass

from .compare import Row, _norm_row

# Sampling settings of that measurement: temperature 1 with every cut-off switched off.
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}

# Votes that count as agreement; web/resample.js has the numbers behind it.
AGREED_VOTES = 3

Result = tuple[list[str], list[Row]]  # column names and rows, as text2sql.compare.query_table returns them


@dataclass
class Winner:
    sql: str
    result: Result
    votes: int
    tried: int = 0


def result_key(rows: list[Row]) -> Hashable:
    """Equal for results with the same rows, ignoring row order, column order and tiny differences."""
    return frozenset(Counter(_norm_row(r) for r in rows).items())


def resample(generate: Callable[[int], str], run: Callable[[str], Result], n: int) -> Winner | None:
    """Up to n samples. `generate(i)` returns the i-th query and `run(sql)` its result, or raises. None if
    no query returned rows. Ties go to the result seen first. Stops early once the leader cannot be
    overtaken, so the answer is the one all n samples would give."""
    found: dict[Hashable, Winner] = {}  # in the order first seen
    for i in range(n):
        sql = generate(i)
        rows = None
        if sql.strip():
            try:
                columns, rows = run(sql)
            except Exception:  # noqa: BLE001  a failed query gets no vote
                rows = None
        if rows:
            found.setdefault(result_key(rows), Winner(sql, (columns, rows), 0)).votes += 1
        ranked = sorted(found.values(), key=lambda w: -w.votes)  # stable: ties keep first seen
        left = n - i - 1
        if ranked and (left == 0 or ranked[0].votes > (ranked[1].votes if len(ranked) > 1 else 0) + left):
            ranked[0].tried = i + 1
            return ranked[0]
    return None


def retry_note(why: str, best: Winner | None, n: int) -> str:
    """What the demo says about a retry. `why` completes "The first query ..."."""
    if best is None:
        return f"The first query {why}. {n} more tries did not return any rows either."
    reason = ("queries that agree can still be wrong, more often so on hard questions."
              if best.votes >= AGREED_VOTES
              else "with this little agreement, about a quarter of the answers were right in tests.")
    return (f"The first query {why}, so the model tried again: {best.votes} of {best.tried} new "
            f"{'query' if best.tried == 1 else 'queries'} gave this result. Check the SQL: {reason}")
