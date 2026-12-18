import duckdb
import pytest

from sql_repair.vote import pick, result_of


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE singer (name VARCHAR, age INT)")
        con.execute("INSERT INTO singer VALUES ('Joe', 52), ('Ann', 29), ('Ann', 29)")
    return path


def test_same_rows_in_another_order_agree(db):
    a = result_of(db, "SELECT name FROM singer ORDER BY name")
    assert a == result_of(db, "SELECT name FROM singer ORDER BY name DESC")
    assert a != result_of(db, "SELECT DISTINCT name FROM singer")  # duplicates count


def test_failed_and_empty_queries_have_no_result(db):
    assert result_of(db, "SELECT nme FROM singer") is None
    assert result_of(db, "SELECT name FROM singer WHERE age > 99") is None
    assert result_of(db, "") is None


def test_pick_takes_the_majority_and_ignores_failures():
    assert pick([None, "x", "y", "y", None, None]) == 2


def test_pick_ties_and_no_survivors():
    assert pick([None, "x", "y", "y", "x"]) == 1
    assert pick([None, None]) == 0
