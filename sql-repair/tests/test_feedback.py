import duckdb
import pytest

from sql_repair.feedback import EMPTY, ERROR, MAX_MESSAGE, NO_SQL, ROWS, error_message, run_feedback


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE singer (singer_id INT, name VARCHAR, age INT)")
        con.execute("INSERT INTO singer VALUES (1, 'Joe', 52), (2, 'Ann', 29)")
    return path


def test_rows_are_accepted_without_a_message(db):
    fb = run_feedback(db, "SELECT name FROM singer")
    assert fb.status == ROWS and fb.accepted and fb.message == ""


def test_empty_result_is_flagged(db):
    fb = run_feedback(db, "SELECT name FROM singer WHERE age > 100")
    assert fb.status == EMPTY and not fb.accepted and "no rows" in fb.message


def test_missing_sql(db):
    assert run_feedback(db, "  ").status == NO_SQL


def test_unknown_column_keeps_the_candidates_and_drops_the_query_excerpt(db):
    fb = run_feedback(db, "SELECT nme FROM singer")
    assert fb.status == ERROR and fb.kind == "unknown_column"
    assert 'Candidate bindings: "name"' in fb.message
    assert "LINE 1" not in fb.message


def test_misspelled_table_keeps_the_suggestion(db):
    fb = run_feedback(db, "SELECT * FROM singers")
    assert fb.kind == "unknown_table" and 'Did you mean "singer"' in fb.message


def test_more_than_one_statement_is_refused(db):
    fb = run_feedback(db, "SELECT 1; SELECT 2")
    assert fb.status == ERROR and fb.kind == "not_select"


def test_long_messages_are_cut():
    msg = error_message(Exception("Binder Error: " + "x" * 1000))
    assert len(msg) == MAX_MESSAGE and msg.endswith("...")
