import duckdb
import pytest
from text2sql.longrun import Guard, Hung

from rl_study import score


@pytest.fixture
def guard():
    g = Guard()
    yield g
    g.close()


@pytest.fixture
def ex(tmp_path):
    path = tmp_path / "t.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE t (a INT)")
        con.execute("INSERT INTO t VALUES (1), (2)")
    return {"id": "q", "db_path": str(path), "gold_sql": "SELECT a FROM t", "ordered": False}


SQLS = ["SELECT a FROM t", "select a from t", "SELECT b FROM t", "", "SELECT a FROM t", "SELECT 1"]


def test_guarded_scores_are_the_same(ex, guard):
    assert score.score_samples(ex, SQLS, guard=guard) == score.score_samples(ex, SQLS)


@pytest.mark.parametrize("stuck", ["normalize_sql", "score_one"])
def test_a_hung_answer_is_a_timeout_and_the_rest_are_scored(ex, stuck, capsys):
    class Stuck:
        def call(self, fn, *args, limit_s):
            if fn.__name__ == stuck and "SELECT b FROM t" in args:
                raise Hung("still running")
            return fn(*args)

    rec = score.score_samples(ex, SQLS, guard=Stuck())
    assert rec["kinds"] == ["correct", "correct", "timeout", "no_sql", "correct", "wrong_row_count"]
    assert "killed while scoring q" in capsys.readouterr().out
