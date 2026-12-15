import json

import duckdb
import pytest

from rl_study.greedy import check, mcnemar_p, read_predictions, short, summary, table


def test_short_labels():
    assert short("bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora@run2") == "run2"
    assert short("bhargavis/duckdb-text2sql-qwen3.5-0.8b-grpo") == "grpo"
    assert short("grpo") == "grpo" and short("base") == "base"


def test_mcnemar_matches_the_published_tests():
    assert round(mcnemar_p(48, 27), 2) == 0.02    # Spider validation, v1.1 README
    assert round(mcnemar_p(53, 29), 3) == 0.011   # BIRD with hints
    assert mcnemar_p(0, 0) == 1.0 and mcnemar_p(5, 5) == 1.0


@pytest.fixture
def setup(tmp_path):
    db = tmp_path / "cities.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE city AS SELECT range AS id, 'c' || lpad(range::VARCHAR, 3, '0') AS name, "
                    "range * 100 AS population FROM range(200)")
    gold = "SELECT name FROM city WHERE population > 15000"
    ex = {"id": "q1", "db": "cities", "db_path": str(db), "gold_sql": gold, "ordered": False}
    examples = {"spider_val": {"q1": ex}}
    good, lucky = "SELECT name FROM city WHERE population >= 15001", "SELECT name FROM city WHERE id > 150"
    rows = [
        {"model": "run2", "set": "spider_val", "id": "q1", "db": "cities", "pred_sql": "SELECT 1", "correct": False},
        {"model": "grpo", "set": "spider_val", "id": "q1", "db": "cities", "pred_sql": lucky, "correct": True},
    ]
    return rows, examples, good, lucky, tmp_path


def test_check_marks_accidental_answers(setup):
    rows, examples, good, lucky, tmp = setup
    out = check(rows, examples, cache=tmp / "cache", log=lambda *_: None)
    assert [r["robust"] for r in out] == [None, False]
    rows[1]["pred_sql"] = good
    assert check(rows, examples, cache=tmp / "cache", log=lambda *_: None)[1]["robust"] is True


def test_check_refuses_predictions_from_another_dataset_version(setup):
    rows, examples, *_ = setup
    rows[0]["db"] = "other"
    with pytest.raises(ValueError, match="another version"):
        check(rows, examples, log=lambda *_: None)


def test_summary_counts_gains_with_and_without_the_check():
    def row(model, qid, correct, robust):
        return {"model": model, "set": "bird_dev_hint", "id": qid, "correct": correct, "robust": robust}

    checked = [row("run2", "a", False, None), row("grpo", "a", True, False),   # gained by accident
               row("run2", "b", False, None), row("grpo", "b", True, True),    # gained for real
               row("run2", "c", True, True), row("grpo", "c", False, None),    # lost
               row("run2", "d", True, True), row("grpo", "d", True, True)]
    s = summary(checked)["bird_dev_hint"]
    assert s["accuracy"]["grpo"] == {"questions": 4, "correct": 3, "robust": 2}
    assert s["pairs"]["run2:grpo"]["correct"] == {"gained": 2, "lost": 1, "p": 1.0}
    assert s["pairs"]["run2:grpo"]["robust"]["gained"] == 1
    out = table(summary(checked))
    assert "| grpo | 4 | 75.0% | 50.0% | 1 |" in out and "| run2 to grpo | 2 | 1 |" in out


def test_read_predictions_keeps_the_checked_sets(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text("\n".join(json.dumps({"model": m, "set": s, "id": "x", "db": "d", "pred_sql": "", "correct": False})
                           for m, s in (("grpo", "spider_val"), ("grpo", "synth_val"),
                                        ("bhargavis/x-lora@run2", "bird_dev"))))
    assert [(r["model"], r["set"]) for r in read_predictions([p])] == [("grpo", "spider_val"), ("run2", "bird_dev")]
