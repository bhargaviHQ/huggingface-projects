import duckdb
import pytest

from rl_study.score import CORRECT, EXEC_ERROR, NO_SQL, WRONG, normalize_sql, score_samples


@pytest.fixture
def ex(tmp_path):
    db = tmp_path / "t.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE singer (id INT, name VARCHAR, age INT)")
        con.execute("INSERT INTO singer VALUES (1, 'Ada', 30), (2, 'Bo', 41), (3, 'Cy', 25)")
    return {"db_path": str(db), "gold_sql": "SELECT name FROM singer WHERE age > 28", "ordered": False}


def test_normalize_ignores_spacing_case_and_keyword_case():
    assert normalize_sql("select  name\nFROM singer") == normalize_sql("SELECT name FROM singer")
    assert normalize_sql("SELECT name FROM singer") != normalize_sql("SELECT id FROM singer")
    assert normalize_sql("SELEC nonsense ((") == "selec nonsense (("


def test_score_samples_statuses_counts_and_diversity(ex):
    sqls = [
        "SELECT name FROM singer WHERE age > 28",
        "select name from singer where age > 28",          # same query, other spelling
        "SELECT name FROM singer WHERE age >= 30",         # different query, same result
        "SELECT name FROM singer",                         # runs, wrong
        "SELECT nope FROM singer",                         # error
        "",                                                # no SQL found in the answer
        "DROP TABLE singer",                               # not a SELECT: refused by the sandbox
    ]
    r = score_samples(ex, sqls)
    assert r["statuses"] == [CORRECT, CORRECT, CORRECT, WRONG, EXEC_ERROR, NO_SQL, EXEC_ERROR]
    assert (r["n"], r["n_correct"]) == (7, 3)
    assert r["distinct_sql"] == 5  # the empty answer is not a query
    assert r["distinct_results"] == 2  # the right rows, and all rows


def test_order_matters_only_for_ordered_questions(ex):
    reversed_sql = "SELECT name FROM singer WHERE age > 28 ORDER BY name DESC"
    assert score_samples(ex, [reversed_sql])["n_correct"] == 1
    ordered = {**ex, "gold_sql": "SELECT name FROM singer WHERE age > 28 ORDER BY name", "ordered": True}
    assert score_samples(ordered, [reversed_sql])["n_correct"] == 0
