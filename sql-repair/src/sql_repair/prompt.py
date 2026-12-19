"""Chat messages for the first try and each repair round.

The first turn is exactly the prompt duckdb-text2sql trained and evaluates with, so round 0 is the
model's normal greedy answer. A repair round appends the model's reply and a user turn with the
feedback; the model sees its earlier queries in the conversation and is not told the right answer.

Two styles: "chat" continues the conversation; "single" starts over with one user turn holding the
schema, the question, the last query and its feedback, closer to the one-turn prompts of fine-tuning.
"""

from __future__ import annotations

from text2sql.prompt import SYSTEM, user_prompt

from .feedback import EMPTY, ERROR, NO_SQL, Feedback

STYLES = ("chat", "single")


def first_messages(schema: str, question: str, evidence: str = "") -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt(schema, question, evidence)}]


def repair_text(fb: Feedback) -> str:
    if fb.status == ERROR:
        return (f"Running that query on the database gave this error:\n{fb.message}\n\n"
                "Write a corrected DuckDB query in a ```sql code block.")
    if fb.status == EMPTY:
        return (f"{fb.message} Check the tables, joins and filter values against the schema, "
                "then write the query again in a ```sql code block.")
    if fb.status == NO_SQL:
        return fb.message
    raise ValueError(f"an accepted query gets no repair turn: {fb.status}")


def add_repair(messages: list[dict], reply: str, fb: Feedback) -> list[dict]:
    """A new list: the conversation so far, the model's reply and the feedback turn."""
    return [*messages, {"role": "assistant", "content": reply}, {"role": "user", "content": repair_text(fb)}]


def single_repair(first: list[dict], sql: str, fb: Feedback) -> list[dict]:
    """The first prompt with the last query and its feedback added to the same user turn."""
    system, user = first
    tried = f"This query was already tried:\n```sql\n{sql}\n```\n" if sql else ""
    return [system, {"role": "user", "content": f"{user['content']}\n\n{tried}{repair_text(fb)}"}]
