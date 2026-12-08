import pytest

from schema_retrieval import data
from schema_retrieval.gold import gold
from schema_retrieval.schema import Schema
from schema_retrieval.wide import group_databases, merge, widen

DBS = {
    "a": "CREATE TABLE singer(id INTEGER, name VARCHAR);;\nCREATE TABLE concert(id INTEGER);;",
    "b": "CREATE TABLE singer(singer_id INTEGER, genre VARCHAR);;",
    "c": "CREATE TABLE flight(id INTEGER, origin VARCHAR);;\nCREATE TABLE airport(code VARCHAR);;",
    "d": "CREATE TABLE pet(id INTEGER, kind VARCHAR);;",
}


@pytest.fixture
def schemas():
    return {k: Schema.from_ddl(v) for k, v in DBS.items()}


def test_groups_never_share_a_table_name(schemas):
    for seed in range(10):
        groups = group_databases(schemas, size=3, seed=seed)
        assert sorted(db for g in groups for db in g) == ["a", "b", "c", "d"]
        assert all(len(g) <= 3 for g in groups)
        assert not any({"a", "b"} <= set(g) for g in groups)
        assert group_databases(schemas, size=3, seed=seed) == groups


def test_merge(schemas):
    m = merge([schemas["a"], schemas["c"]])
    assert m.table_names() == ["airport", "concert", "flight", "singer"]
    with pytest.raises(ValueError):
        merge([schemas["a"], schemas["b"]])


def test_widen_keeps_questions_and_labels():
    rows = [("q1", "a", "Names?", "SELECT name FROM singer", DBS["a"]),
            ("q2", "c", "Origins?", "SELECT origin FROM flight", DBS["c"]),
            ("q3", "b", "Genres?", "SELECT genre FROM singer", DBS["b"]),
            ("q4", "d", "Kinds?", "SELECT kind FROM pet", DBS["d"])]
    examples, _ = data.label(rows)
    wide = widen(examples, size=3, seed=1)
    assert [(w.id, w.sql, w.tables, w.columns) for w in wide] == [(e.id, e.sql, e.tables, e.columns) for e in examples]
    by_id = {w.id: w for w in wide}
    assert by_id["q1"].db_id != by_id["q3"].db_id  # a and b collide on 'singer'
    for w in wide:
        s = Schema.from_ddl(w.schema)
        assert len(s) >= len(Schema.from_ddl(DBS[next(e.db_id for e in examples if e.id == w.id)]))
        g = gold(w.sql, s)  # the reference SQL still resolves on the merged schema, to the same labels
        assert sorted(g.tables) == w.tables and sorted(g.columns) == w.columns
