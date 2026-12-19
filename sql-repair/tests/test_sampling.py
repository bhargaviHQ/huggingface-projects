import json

import duckdb
import pytest

from sql_repair import sampling
from sql_repair.client import Reply
from sql_repair.sampling import fallback, fallback_markdown, markdown, mcnemar, sample_question, sampler, summarize


@pytest.fixture
def ex(tmp_path):
    path = tmp_path / "t.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE singer (name VARCHAR, age INT)")
        con.execute("INSERT INTO singer VALUES ('Joe', 52), ('Ann', 29)")
    return {"id": "q", "db": "t", "db_path": str(path), "schema": "S", "question": "Names?",
            "gold_sql": "SELECT name FROM singer"}


def models(*sqls):
    return [lambda messages, q=q: Reply(f"```sql\n{q}\n```", 50, 10) for q in sqls]


def test_vote_moves_to_the_majority_as_samples_are_added(ex):
    rec = sample_question(models("SELECT nme FROM singer", "SELECT age FROM singer", "SELECT name FROM singer",
                                 "SELECT name FROM singer ORDER BY age"), ex)
    assert rec["picks"] == [0, 1, 1, 2]
    rows = summarize([{"id": "q", **rec}], greedy={"q": False})
    assert [r["voted"] for r in rows] == [0, 0, 0, 1] and [r["any_correct"] for r in rows] == [0, 0, 1, 1]
    assert (rows[3]["tokens"], rows[3]["gained"], rows[3]["lost"]) == (40.0, 1, 0)
    assert "| 4 | 1 (100.0%) | 1 (100.0%) | 40.0 | 1 / 0 | 1 |" in markdown(rows)


def test_fallback_samples_only_after_a_failed_first_try():
    def sample(status):
        return {"status": status, "completion_tokens": 10}

    wrong, right = sample("wrong_result"), sample("correct")
    records = [{"id": "ran", "samples": [right, right], "picks": [0, 0]},  # ran but wrong: kept as is
               {"id": "failed", "samples": [wrong, right], "picks": [0, 1]}]
    first = {"ran": {"feedback": "rows", "status": "wrong_result", "completion_tokens": 20},
             "failed": {"feedback": "error", "status": "exec_error", "completion_tokens": 20}}
    rows = fallback(records, first)
    assert [(r["correct"], r["tokens"], r["gained"], r["lost"]) for r in rows] == [(0, 25.0, 0, 0), (1, 30.0, 1, 0)]
    assert "| 2 | 1 (50.0%) | 30.0 | 1 / 0 |" in fallback_markdown(rows)


def test_fallback_without_token_counts_leaves_the_column_out():
    records = [{"id": "q", "samples": [{"status": "correct"}], "picks": [0]}]
    rows = fallback(records, {"q": {"feedback": "empty", "status": "wrong_result"}})
    assert rows[0]["tokens"] is None and (rows[0]["correct"], rows[0]["gained"]) == (1, 1)
    table = fallback_markdown(rows)
    assert "tokens" not in table and "| 1 | 1 (100.0%) | 1 / 0 |" in table


def test_each_sample_has_its_own_seed_and_no_truncation():
    body = sampler("http://h/v1", 5).body([])
    assert (body["seed"], body["temperature"], body["top_p"], body["top_k"], body["min_p"]) == (5, 1.0, 1.0, 0, 0.0)


def test_mcnemar():
    assert mcnemar(0, 0) == 1.0 and mcnemar(5, 5) == 1.0
    assert mcnemar(4, 0) == pytest.approx(0.125)


def test_main_writes_and_resumes(ex, tmp_path, monkeypatch):
    monkeypatch.setattr(sampling, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(sampling, "load_examples", lambda name: [ex, {**ex, "id": "r"}])
    monkeypatch.setattr(sampling, "sampler", lambda url, seed: models("SELECT name FROM singer")[0])
    out = sampling.main(["--n", "2"])
    out.write_text(out.read_text().splitlines()[0] + "\n")
    sampling.main(["--n", "2", "--resume", str(out)])
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["q", "r"]
