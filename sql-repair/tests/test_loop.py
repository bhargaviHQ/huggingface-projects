import duckdb
import pytest

from sql_repair.client import Reply
from sql_repair.feedback import EMPTY, ERROR, ROWS
from sql_repair.loop import ACCEPTED, OUT_OF_ROUNDS, REPEATED, repair


@pytest.fixture
def ex(tmp_path):
    path = tmp_path / "t.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE singer (singer_id INT, name VARCHAR, age INT)")
        con.execute("INSERT INTO singer VALUES (1, 'Joe', 52), (2, 'Ann', 29)")
    return {"db_path": str(path), "schema": "S", "question": "Names?", "gold_sql": "SELECT name FROM singer"}


def scripted(*sqls):
    """A fake model that answers with the given queries in order and records what it was sent."""
    calls = []

    def model(messages):
        calls.append(messages)
        return Reply(f"```sql\n{sqls[len(calls) - 1]}\n```", 100 + 10 * len(messages), 8)

    return model, calls


def test_accepted_first_try_makes_one_call(ex):
    model, calls = scripted("SELECT name FROM singer")
    rounds, why = repair(model, ex)
    assert why == ACCEPTED and len(rounds) == len(calls) == 1 and rounds[0].feedback.status == ROWS


def test_error_is_shown_and_the_fix_accepted(ex):
    model, calls = scripted("SELECT nme FROM singer", "SELECT name FROM singer")
    rounds, why = repair(model, ex)
    assert why == ACCEPTED and [r.feedback.status for r in rounds] == [ERROR, ROWS]
    assert 'Candidate bindings: "name"' in calls[1][-1]["content"]
    assert calls[1][-2] == {"role": "assistant", "content": "```sql\nSELECT nme FROM singer\n```"}
    assert rounds[1].prompt_tokens > rounds[0].prompt_tokens  # the conversation grows


def test_stops_when_the_model_repeats_itself(ex):
    model, calls = scripted("SELECT name FROM singer WHERE age > 99", "select name from singer where age > 99")
    rounds, why = repair(model, ex)
    assert why == REPEATED and len(rounds) == len(calls) == 2  # the repeat is kept: its tokens were spent
    assert [r.feedback.status for r in rounds] == [EMPTY, EMPTY]


def test_single_style_puts_the_last_query_and_error_in_one_turn(ex):
    model, calls = scripted("SELECT nme FROM singer", "SELECT nam FROM singer", "SELECT name FROM singer")
    rounds, why = repair(model, ex, style="single")
    assert why == ACCEPTED and [len(c) for c in calls] == [2, 2, 2]
    last = calls[2][1]["content"]
    assert last.startswith(calls[0][1]["content"]) and "SELECT nam FROM singer" in last
    assert "SELECT nme" not in last and "Candidate bindings" in last


def test_unknown_style_is_refused(ex):
    with pytest.raises(ValueError):
        repair(scripted("SELECT 1")[0], ex, style="both")


def test_at_most_max_rounds_repairs(ex):
    model, calls = scripted("SELECT a FROM singer", "SELECT b FROM singer", "SELECT c FROM singer",
                            "SELECT d FROM singer")
    rounds, why = repair(model, ex, max_rounds=2)
    assert why == OUT_OF_ROUNDS and len(rounds) == len(calls) == 3


def test_zero_rounds_is_the_plain_greedy_answer(ex):
    model, calls = scripted("SELECT a FROM singer")
    rounds, why = repair(model, ex, max_rounds=0)
    assert why == OUT_OF_ROUNDS and len(calls) == 1
