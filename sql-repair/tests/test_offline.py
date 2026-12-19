import json

import duckdb
import pytest

from sql_repair import offline
from sql_repair.offline import agreement, by_accident, first_rounds, gold_is_trivial, trigger_summary, vote_record

GOOD, BAD, EMPTY = "SELECT name FROM singer", "SELECT nme FROM singer", "SELECT name FROM singer WHERE age > 99"
AGE = "SELECT age FROM singer"


@pytest.fixture
def ex(tmp_path):
    path = tmp_path / "t.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE singer (name VARCHAR, age INT)")
        con.execute("INSERT INTO singer VALUES ('Joe', 52), ('Ann', 29)")
    return {"id": "q", "db": "t", "db_path": str(path), "gold_sql": GOOD, "ordered": False}


def greedy(id, sql, status, model="u/lora@run2", set="bird_dev_hint"):
    return {"model": model, "set": set, "id": id, "db": "t", "pred_sql": sql, "status": status}


def sampled(id, sqls, statuses, label="run2"):
    return {"label": label, "set": "bird_hint", "id": id, "db": "t", "sqls": sqls, "statuses": statuses}


def test_first_rounds_find_errors_and_empty_results(ex):
    rows = [greedy("a", GOOD, "correct"), greedy("b", BAD, "exec_error"), greedy("c", EMPTY, "wrong_result")]
    first = first_rounds(rows, {i: ex for i in "abc"})
    assert [first[i]["feedback"] for i in "abc"] == ["rows", "error", "empty"]
    text = trigger_summary(first)
    assert "right on 1 (33.3%)" in text and "triggers on 2 (66.7%)" in text and "those: 0" in text


def test_vote_record_counts_agreement(ex):
    rec = vote_record(sampled("q", [BAD, AGE, GOOD, GOOD + " ORDER BY age", GOOD],
                              ["exec_error", "wrong_result", "correct", "correct", "correct"]), ex, n=5)
    assert rec["picks"] == [0, 1, 1, 2, 2] and rec["agree"] == [0, 1, 1, 2, 3]
    assert agreement([rec], 5) == {"3 or more": (1, 1), "fewer than 3": (0, 0)}
    assert agreement([rec], 2) == {"3 or more": (0, 0), "fewer than 3": (0, 1)}
    assert agreement([rec], 1) == {"3 or more": (0, 0), "fewer than 3": (0, 0)}  # nothing returned rows


def test_another_dataset_version_is_refused(ex):
    with pytest.raises(ValueError, match="another version"):
        first_rounds([greedy("q", GOOD, "correct")], {"q": {**ex, "db": "other"}})


def test_by_accident_counts_lucky_answers(ex, tmp_path, monkeypatch):
    copy = tmp_path / "copy.duckdb"
    with duckdb.connect(str(copy)) as con:
        con.execute("CREATE TABLE singer (name VARCHAR, age INT)")
        con.execute("INSERT INTO singer VALUES ('Joe', 29), ('Ann', 52)")
    monkeypatch.setattr(offline, "variants_for", lambda path: [("copy", copy)])
    ex["gold_sql"] = "SELECT name FROM singer WHERE age > 40"
    lucky = "SELECT name FROM singer WHERE name = 'Joe'"
    sqls = {"lucky": lucky, "real": ex["gold_sql"], "wrong": AGE}
    statuses = {"lucky": "correct", "real": "correct", "wrong": "wrong_result"}
    rows = {i: sampled(i, [q], [statuses[i]]) for i, q in sqls.items()}
    records = [vote_record(r, ex, 1) for r in rows.values()]
    assert by_accident(records, rows, dict.fromkeys(rows, ex), 1) == {"right": 2, "robust": 1, "trivial": 0}


@pytest.mark.parametrize("gold, trivial", [(EMPTY, True), ("SELECT count(*) FROM singer WHERE age > 99", True),
                                           ("SELECT max(age) FROM singer WHERE age > 99", True),
                                           ("SELECT count(*) FROM singer", False), (GOOD, False)])
def test_gold_is_trivial(ex, gold, trivial):
    assert gold_is_trivial({**ex, "gold_sql": gold}) is trivial


@pytest.fixture
def files(ex, tmp_path, monkeypatch):
    monkeypatch.setattr(offline, "load_examples", lambda name: [{**ex, "id": i} for i in ("ran", "failed", "extra")])

    def write(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return str(path)

    preds = write("p.jsonl", [greedy("ran", AGE, "wrong_result"), greedy("failed", BAD, "exec_error"),
                              greedy("extra", GOOD, "correct"), greedy("ran", GOOD, "correct", model="base"),
                              greedy("ran", GOOD, "correct", set="bird_dev")])
    return preds, write


def test_main_retries_only_the_failed_question(files, tmp_path, capsys):
    preds, write = files
    samples = write("s.jsonl", [sampled("ran", [GOOD] * 5, ["correct"] * 5),
                                sampled("failed", [BAD] + [GOOD] * 4, ["exec_error"] + ["correct"] * 4)])
    saved = tmp_path / "out.json"
    offline.main(["--greedy", preds, "--samples", samples, "--out", str(saved)])
    out = capsys.readouterr().out
    numbers = json.loads(saved.read_text())
    assert numbers["triggers"] == {"rows": 1, "error": 1} and numbers["fallback"][4]["gained"] == 1
    assert "1 of 3 questions have no samples" in out
    assert "| 1 | 0 (0.0%) | 0 / 0 |" in out and "| 5 | 1 (50.0%) | 1 / 0 |" in out
    assert "gained 1, lost 0" in out and "3 or more samples agree: 1 of 1 right" in out


def test_main_without_samples_reports_the_trigger(files, capsys):
    offline.main(["--greedy", files[0]])
    out = capsys.readouterr().out
    assert "3 questions" in out and "triggers on 1" in out and "Samples after" not in out


def test_main_refuses_samples_of_another_model(files):
    preds, write = files
    with pytest.raises(SystemExit):
        offline.main(["--greedy", preds, "--samples", write("s.jsonl", [sampled("ran", [GOOD], ["correct"], "grpo")])])
