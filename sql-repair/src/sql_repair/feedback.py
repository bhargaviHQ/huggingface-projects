"""What the model is told after one of its queries runs: the feedback table in DESIGN.md.

Only inference-time information is used: whether the query runs, the database's error message, and
whether the result is empty. The gold query never reaches this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rl_study.score import error_kind
from text2sql.compare import run_query

NO_SQL, ERROR, EMPTY, ROWS = "no_sql", "error", "empty", "rows"
MAX_MESSAGE = 400  # characters; candidate lists on wide schemas can run long

NO_SQL_TEXT = "Reply with one DuckDB query in a ```sql code block."
EMPTY_TEXT = "The query returned no rows."


@dataclass(frozen=True)
class Feedback:
    status: str  # NO_SQL, ERROR, EMPTY or ROWS
    message: str = ""  # what the model is shown; empty when the query is accepted
    kind: str = ""  # rl-study error kind for ERROR (unknown_column, group_by, ...)

    @property
    def accepted(self) -> bool:
        return self.status == ROWS


def error_message(exc: Exception) -> str:
    """The error's first paragraph: the message and DuckDB's suggestion ("Candidate bindings: ...",
    "Did you mean ..."), without the "LINE 1:" excerpt of the query the model already has."""
    text = str(exc).strip().split("\n\n")[0].strip()
    return text if len(text) <= MAX_MESSAGE else text[:MAX_MESSAGE - 3].rstrip() + "..."


def run_feedback(db_path: str | Path, sql: str, timeout_s: float = 10.0) -> Feedback:
    if not sql.strip():
        return Feedback(NO_SQL, NO_SQL_TEXT)
    try:
        rows = run_query(Path(db_path), sql, timeout_s=timeout_s, threads=1, sandbox=True, max_rows=1)
    except Exception as e:  # noqa: BLE001 - every database error is feedback
        return Feedback(ERROR, error_message(e), error_kind(e))
    return Feedback(ROWS) if rows else Feedback(EMPTY, EMPTY_TEXT)
