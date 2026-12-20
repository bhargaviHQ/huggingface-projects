import os
import time

import duckdb
import pytest

from rl_study import score
from rl_study.guard import Guard, Hung


@pytest.fixture
def guard():
    g = Guard()
    yield g
    g.close()


def test_returns_values_and_keeps_the_worker(guard):
    pid = guard.call(os.getpid, limit_s=60)
    assert pid != os.getpid() and guard.call(os.getpid, limit_s=60) == pid


def test_a_stuck_call_is_killed_and_the_next_one_works(guard):
    pid = guard.call(os.getpid, limit_s=60)
    start = time.monotonic()
    with pytest.raises(Hung, match="still running"):
        guard.call(time.sleep, 600, limit_s=0.5)
    assert time.monotonic() - start < 30
    assert guard.call(os.getpid, limit_s=60) != pid


def test_a_crash_counts_as_hung_and_an_error_is_raised(guard):
    with pytest.raises(Hung, match="died"):
        guard.call(os._exit, 1, limit_s=60)
    with pytest.raises(RuntimeError, match="ValueError"):
        guard.call(int, "x", limit_s=60)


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
