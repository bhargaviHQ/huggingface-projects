import json

from schema_retrieval import data, errors
from schema_retrieval.schema import Schema

OTHER_DDL = "CREATE TABLE country(id BIGINT, \"name\" VARCHAR);;"


def _examples(concert_ddl):
    rows = [
        ("q1", "c", "Singers in the concert called Gala?", "SELECT T1.Name FROM singer AS T1 JOIN singer_in_concert AS T2 "
         "ON T1.Singer_ID = T2.Singer_ID JOIN concert AS T3 ON T2.concert_ID = T3.concert_ID "
         "WHERE T3.concert_Name = 'Gala'", concert_ddl),
        ("q2", "c", "How many singers per country?", "SELECT Country, count(*) FROM singer GROUP BY Country", concert_ddl),
        ("q3", "c", "Capacity of stadiums?", "SELECT Capacity FROM stadium", concert_ddl),
    ]
    return data.label(rows)[0]


def test_reasons(concert_ddl):
    schema = Schema.from_ddl(concert_ddl + "\n" + OTHER_DDL)
    own = set(Schema.from_ddl(concert_ddl).table_names())
    q = "Singers in the concert called Gala?"
    # 'singer' and 'concert' are in singer_in_concert's name, so it counts as mentioned
    assert errors.reason(q, "singer_in_concert", ["singer", "concert"], schema, own) == "same database"
    assert errors.reason(q, "singer_in_concert", ["singer", "country"], schema, own) == "other database"
    assert errors.reason("Average lowest attendance?", "stadium", ["concert"], schema, own) == "same database"
    assert errors.reason("How tall is it?", "stadium", ["concert"], schema, own) == "unmentioned"


def test_cli_report(concert_ddl, tmp_path):
    ex = _examples(concert_ddl)
    data.write_jsonl(ex, tmp_path / "eval" / "spider_validation.jsonl")
    data.write_jsonl(ex, tmp_path / "eval" / "tiny.jsonl")
    out = tmp_path / "results"
    out.mkdir()
    complete = {"complete@1": 1.0}
    missed = {"complete@1": 0.0}
    # retriever a misses q1 and q2, b misses q1 only
    a = [{"id": "q1", "tables": ["singer"], "table_scores": missed},
         {"id": "q2", "tables": ["stadium"], "table_scores": missed},
         {"id": "q3", "tables": ["stadium"], "table_scores": complete}]
    b = [a[0], {"id": "q2", "tables": ["singer"], "table_scores": complete}, a[2]]
    for name, rows in (("a", a), ("b", b)):
        (out / f"{name}_tiny.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = errors.main(["a", "b", "--set", "tiny", "--k", "1", "--data-dir", str(tmp_path),
                        "--results-dir", str(out)])
    assert "| a | 2 of 3 | 3 |" in text  # q1 misses concert and singer_in_concert, q2 misses singer
    assert "| b | 1 of 3 | 2 |" in text
    assert "Missed by every retriever: 1." in text and "Missed only by a: 1." in text
    assert "Singers in the concert called Gala?" in text
    assert (out / "errors_tiny_k1.md").read_text() == text
