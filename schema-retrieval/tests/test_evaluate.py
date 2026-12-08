import json

import pytest

from schema_retrieval import data, evaluate
from schema_retrieval.evaluate import GoldRetriever, RandomRetriever, SchemaOrderRetriever


@pytest.fixture
def examples(concert_ddl):
    rows = [
        ("q1", "c", "Concerts per stadium?", "SELECT T2.Name, count(*) FROM concert AS T1 JOIN stadium AS T2 "
         "ON T1.Stadium_ID = T2.Stadium_ID GROUP BY T2.Name", concert_ddl),
        ("q2", "c", "How many singers?", "SELECT count(*) FROM singer", concert_ddl),
        ("q3", "c", "Singers in concerts?", "SELECT DISTINCT Singer_ID FROM singer_in_concert", concert_ddl),
    ]
    return data.label(rows)[0]


def test_gold_is_complete_once_k_covers_the_gold(examples):
    summary, rows = evaluate.evaluate(GoldRetriever(examples), examples)
    # q1 needs 2 tables, so no ranking is complete at k=1
    assert summary["tables"]["complete@1"] == pytest.approx(66.7)
    assert summary["tables"]["complete@3"] == summary["tables"]["recall@3"] == 100.0
    assert summary["columns"]["complete@5"] == 100.0
    assert summary["columns"]["questions"] == 2  # q2 has no gold columns
    assert "columns" not in rows[1]


def test_schema_order(examples):
    summary, rows = evaluate.evaluate(SchemaOrderRetriever(), examples, ks=(1, 2, 4))
    assert rows[0]["tables"] == ["concert", "singer", "singer_in_concert", "stadium"]
    # q1 needs concert+stadium (4th), q2 singer (2nd), q3 singer_in_concert (3rd)
    assert summary["tables"]["complete@2"] == pytest.approx(33.3)
    assert summary["tables"]["complete@4"] == 100.0
    assert summary["tables"]["needed"] == 3


def test_breakdown_by_gold_size(examples):
    summary, _ = evaluate.evaluate(SchemaOrderRetriever(), examples, ks=(1, 2, 4))
    by = summary["tables_by_gold_size"]
    assert set(by) == {"1", "2"}
    assert by["1"]["questions"] == 2 and by["2"]["questions"] == 1
    assert by["2"]["complete@2"] == 0.0 and by["1"]["complete@2"] == 50.0
    assert [evaluate.gold_bucket(n) for n in (1, 2, 3, 5)] == ["1", "2", "3+", "3+"]


def test_random_is_seeded(examples):
    a = evaluate.evaluate(RandomRetriever(seed=3), examples)[1]
    b = evaluate.evaluate(RandomRetriever(seed=3), examples)[1]
    assert a == b


def test_cli_writes_results(examples, tmp_path, capsys):
    data.write_jsonl(examples, tmp_path / "eval" / "tiny.jsonl")
    summary = evaluate.main(["--retriever", "gold", "--set", "tiny", "--data-dir", str(tmp_path),
                             "--out-dir", str(tmp_path / "results")])
    saved = json.loads((tmp_path / "results" / "gold_tiny.json").read_text())
    assert saved == summary and saved["set"] == "tiny"
    assert len((tmp_path / "results" / "gold_tiny.jsonl").read_text().splitlines()) == 3
