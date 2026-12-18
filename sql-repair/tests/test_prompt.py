import pytest
from text2sql.prompt import SYSTEM, user_prompt

from sql_repair.feedback import EMPTY, ERROR, NO_SQL, ROWS, Feedback
from sql_repair.prompt import add_repair, first_messages, repair_text


def test_first_turn_is_the_training_prompt():
    msgs = first_messages("S", "Q?", "hint")
    assert msgs == [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_prompt("S", "Q?", "hint")}]


def test_repair_text_per_status():
    assert 'Candidate bindings: "name"' in repair_text(Feedback(ERROR, 'Binder Error: ...\nCandidate bindings: "name"'))
    assert repair_text(Feedback(EMPTY, "The query returned no rows.")).startswith("The query returned no rows.")
    assert repair_text(Feedback(NO_SQL, "Reply with one query.")) == "Reply with one query."
    with pytest.raises(ValueError):
        repair_text(Feedback(ROWS))


def test_add_repair_appends_without_changing_the_input():
    msgs = first_messages("S", "Q?")
    out = add_repair(msgs, "```sql\nSELECT 1\n```", Feedback(EMPTY, "The query returned no rows."))
    assert len(msgs) == 2 and [m["role"] for m in out] == ["system", "user", "assistant", "user"]
    assert out[2]["content"] == "```sql\nSELECT 1\n```"
