import pytest

from sqlite_to_duckdb import demo


@pytest.fixture
def db(tmp_path):
    return demo.example_db(tmp_path / "example.sqlite")


@pytest.mark.parametrize("label, sql", demo.EXAMPLES)
def test_examples_show_what_their_label_says(db, label, sql):
    a = demo.answer(sql, db_file=db)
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
        assert not a.error and a.verdict == "" and "Upload the SQLite database" in demo.markdown(a)


def test_the_uploaded_copy_is_removed(db, tmp_path, monkeypatch):
    made = []
    real = demo.tempfile.TemporaryDirectory

    def tracked(*args, **kwargs):
        t = real(*args, **kwargs)
        made.append(t.name)
        return t

    monkeypatch.setattr(demo.tempfile, "TemporaryDirectory", tracked)
    demo.answer("SELECT name FROM singer", db_file=db)
    assert made and not any(__import__("os").path.exists(p) for p in made)


@pytest.mark.parametrize("sql, schema, message", [
    ("", "", "Paste a SQLite query"),
    ("DROP TABLE singer", "", "only SELECT"),
    ("SELECT 1", "DROP TABLE singer", "CREATE TABLE"),
])
def test_errors_are_messages(sql, schema, message):
    a = demo.answer(sql, schema)
    assert message in a.error and demo.markdown(a).startswith("**Error:**")


def test_a_file_that_is_not_sqlite(tmp_path):
    bad = tmp_path / "x.db"
    bad.write_text("hello")
    assert "not a SQLite" in demo.answer("SELECT 1", db_file=bad).error


def test_a_query_failing_in_sqlite_still_shows_a_conversion(db):
    a = demo.answer("SELECT nope FROM singer", db_file=db)
    assert a.verdict == "sqlite_error" and a.duckdb_sql == "SELECT nope FROM singer"


def test_markdown_lists_reasons_and_the_verdict(db):
    text = demo.markdown(demo.answer(demo.EXAMPLES[0][1], db_file=db))
    assert text.startswith("**Both return the same rows.**") and "`like_to_ilike`" in text
