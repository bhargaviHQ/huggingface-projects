import json

import duckdb

from sql_repair import run
from sql_repair.client import Reply


def test_main_scores_every_round_and_resumes(tmp_path, monkeypatch):
    db = tmp_path / "t.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE singer (singer_id INT, name VARCHAR, age INT)")
        con.execute("INSERT INTO singer VALUES (1, 'Joe', 52), (2, 'Ann', 29)")
    exs = [{"id": "q1", "db": "t", "db_path": str(db), "schema": "S", "question": "Names?",
            "gold_sql": "SELECT name FROM singer", "difficulty": "easy"},
           {"id": "q2", "db": "t", "db_path": str(db), "schema": "S", "question": "Over 100?",
            "gold_sql": "SELECT name FROM singer WHERE age > 100", "difficulty": "easy"}]
    answers = {"Names?": ["SELECT nme FROM singer", "SELECT name FROM singer"],
               "Over 100?": ["SELECT name FROM singer WHERE age > 100"] * 2}

    def fake_call(self, messages):
        q = messages[1]["content"].rsplit("Question: ", 1)[1]
        n = sum(m["role"] == "assistant" for m in messages)
        return Reply(f"```sql\n{answers[q][n]}\n```", 50, 5)

    monkeypatch.setattr(run, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(run, "load_examples", lambda name: exs)
    monkeypatch.setattr(run.ChatClient, "__call__", fake_call)
    out = run.main(["--set", "handwritten"])
    q1, q2 = [json.loads(line) for line in out.read_text().splitlines()]
    assert q1["stop"] == "accepted" and [r["status"] for r in q1["rounds"]] == ["exec_error", "correct"]
    assert q1["rounds"][0]["kind"] == "unknown_column" and not q1["gold_empty"]
    # an empty result that is right gets "repaired"; the model repeats itself and the loop stops
    assert q2["stop"] == "repeated" and q2["gold_empty"] and q2["rounds"][0]["status"] == "correct"

    out.write_text(out.read_text().splitlines()[0] + "\n")
    run.main(["--set", "handwritten", "--resume", str(out)])
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["q1", "q2"]
