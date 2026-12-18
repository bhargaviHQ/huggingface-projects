"""The repair loop for one question: ask, run, and while the query is not accepted, show the model the
feedback and ask again, for at most `max_rounds` repairs.

Stops early when a query is accepted (it returns rows) or when the model repeats a query it already
wrote for this question, since the same query gets the same feedback.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from rl_study.score import normalize_sql
from text2sql.prompt import extract_sql

from .client import Reply
from .feedback import Feedback, run_feedback
from .prompt import add_repair, first_messages

ACCEPTED, REPEATED, OUT_OF_ROUNDS = "accepted", "repeated", "out_of_rounds"


@dataclass(frozen=True)
class Round:
    sql: str
    feedback: Feedback
    prompt_tokens: int
    completion_tokens: int


def repair(model: Callable[[list[dict]], Reply], ex: dict, max_rounds: int = 3,
           timeout_s: float = 10.0) -> tuple[list[Round], str]:
    """(rounds, why it stopped). rounds[0] is the first try; at most max_rounds repairs follow."""
    messages = first_messages(ex["schema"], ex["question"], ex.get("evidence", ""))
    rounds: list[Round] = []
    seen: set[str] = set()
    while True:
        reply = model(messages)
        sql = extract_sql(reply.text)
        key = normalize_sql(sql)
        if rounds and key in seen:
            return rounds, REPEATED
        seen.add(key)
        fb = run_feedback(ex["db_path"], sql, timeout_s)
        rounds.append(Round(sql, fb, reply.prompt_tokens, reply.completion_tokens))
        if fb.accepted:
            return rounds, ACCEPTED
        if len(rounds) > max_rounds:
            return rounds, OUT_OF_ROUNDS
        messages = add_repair(messages, reply.text, fb)
