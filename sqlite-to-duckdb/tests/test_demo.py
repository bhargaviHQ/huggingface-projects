import json

import pytest

from sqlite_to_duckdb import demo


@pytest.fixture
def db(tmp_path):
    return demo.open_database(demo.example_db(tmp_path / "example.sqlite"), tmp_path)


@pytest.mark.parametrize("label, sql", demo.EXAMPLES)
def test_examples_show_what_their_label_says(db, label, sql):
    a = demo.answer(sql, db=db)
    assert not a.error and a.duckdb_sql
    expected = {"LIKE ignores case in SQLite": ("same", "like_to_ilike"),
                "Double quotes around a string": ("same", "double_quoted_string"),
                "Text column compared with a number": ("same", "number_to_text"),
                "Column neither grouped nor aggregated": ("same", "bare_group_by_column"),
                "LIMIT through tied rows": ("tie", None)}[label]
    assert a.verdict == expected[0], a.detail
    if expected[1]:
        assert expected[1] in [name for name, _ in a.rewrites]


def test_examples_convert_with_the_schema_alone():
    for _, sql in demo.EXAMPLES:
        a = demo.answer(sql, demo.EXAMPLE_SCHEMA)
        assert not a.error and a.duckdb_sql and a.verdict == ""


def test_one_database_answers_several_queries(db):
    for _ in range(2):
        a = demo.answer("SELECT name FROM singer WHERE id = 1", db=db)
        assert a.verdict == "same" and a.duckdb_rows == [("Ada",)]


@pytest.mark.parametrize("sql, schema, message", [
    ("", "", "Paste a SQLite query"),
    ("DROP TABLE singer", "", "only SELECT"),
    ("SELECT 1", "DROP TABLE singer", "CREATE TABLE"),
])
def test_errors_are_messages(sql, schema, message):
    a = demo.answer(sql, schema)
    assert message in a.error


def test_a_file_that_is_not_sqlite(tmp_path):
    bad = tmp_path / "x.db"
    bad.write_text("hello")
    with pytest.raises(demo.BadDatabase, match="not a SQLite"):
        demo.open_database(bad, tmp_path)


def test_a_query_failing_in_sqlite_still_shows_a_conversion(db):
    a = demo.answer("SELECT nope FROM singer", db=db)
    assert a.verdict == "sqlite_error" and a.duckdb_sql == "SELECT nope FROM singer"


def test_json_for_the_page(db):
    d = json.loads(demo.to_json(demo.answer(demo.EXAMPLES[0][1], db=db)))
    assert d["sqlite_columns"] == d["duckdb_columns"] == ["name"]
    assert d["verdict"] == "same" and d["rewrites"][0][0] == "like_to_ilike"
    assert sorted(d["sqlite_rows"]) == sorted(d["duckdb_rows"]) == [["Ada"], ["Bo"]]


def test_json_keeps_values_javascript_would_change():
    a = demo.Answer(sqlite_rows=[(2**60, 1.5, None, b"x", float("inf"), 7)])
    assert json.loads(demo.to_json(a))["sqlite_rows"] == [[str(2**60), 1.5, None, "b'x'", "inf", 7]]
