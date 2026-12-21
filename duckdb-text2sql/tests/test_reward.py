import duckdb
import pytest

from text2sql import reward
from text2sql.reward import CORRECT, FAILS, RUNS, execution_reward, score


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "r.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE city AS SELECT * FROM (VALUES ('Oslo', 700), ('Rome', 2800), ('Nice', 340)) "
                    "t(name, population)")
    reward.gold_rows.cache_clear()
    return str(path)


GOLD = "SELECT name FROM city WHERE population > 500 ORDER BY population DESC"


@pytest.mark.parametrize("sql, expected, status", [
    ("SELECT name FROM city WHERE population > 500 ORDER BY population DESC", CORRECT, "correct"),
    ("SELECT name FROM city WHERE population >= 700 ORDER BY population DESC", CORRECT, "correct"),
    ("SELECT name FROM city WHERE population > 500 ORDER BY population", RUNS, "wrong_result"),
    ("SELECT name FROM city", RUNS, "wrong_result"),
    ("SELECT nam FROM city", FAILS, "exec_error"),
    ("SELEC name FROM city", FAILS, "exec_error"),
    ("", FAILS, "exec_error"),
    (GOLD + "; SELECT 1", FAILS, "exec_error"),
])
def test_score(db, sql, expected, status):
    assert score(db, GOLD, True, sql) == (expected, status)


def test_extra_rows_are_wrong_even_though_fetching_stops_early(db):
    # only len(gold) + 1 rows are fetched; the result must still count as wrong, not as correct
    gold = "SELECT name FROM city WHERE population > 1000"
    assert score(db, gold, False, "SELECT name FROM city") == (RUNS, "wrong_result")


def test_execution_reward_trl_signature(db):
    completions = [
        "```sql\n" + GOLD + "\n```",
        [{"role": "assistant", "content": "SELECT name FROM city"}],
        "I cannot answer that.",
    ]
    rewards = execution_reward(completions=completions, prompts=["p"] * 3, db_path=[db] * 3,
                               gold_sql=[GOLD] * 3, ordered=[True] * 3, completion_ids=[[1]] * 3)
    assert rewards == [CORRECT, RUNS, FAILS]


def test_gold_runs_once_per_question(db):
    for _ in range(8):
        score(db, GOLD, True, "SELECT 1")
    info = reward.gold_rows.cache_info()
    assert (info.misses, info.hits) == (1, 7)


def test_execution_reward_logs_monitor_signals_from_one_scoring_pass(db):
    logged = {}
    completions = [GOLD, GOLD, "SELECT name FROM city", "SELECT nam FROM city"]
    rewards = execution_reward(completions=completions, prompts=["p1", "p1", "p2", "p2"], db_path=[db] * 4,
                               gold_sql=[GOLD] * 4, ordered=[True] * 4, log_metric=logged.__setitem__)
    assert rewards == [CORRECT, CORRECT, RUNS, FAILS]
    assert logged == {"monitor/correct": 0.5, "monitor/wrong_result": 0.25, "monitor/exec_error": 0.25,
                      "monitor/distinct_sql": (1 / 2 + 2 / 2) / 2, "monitor/fallback": 0.25}


@pytest.mark.parametrize("stuck, rewards, fallback", [("score", [1.0, 0.0], 0.0), ("is_fallback", [1.0, 0.1], 0.0),
                                                      (None, [1.0, 0.1], 0.5)])
def test_a_hung_answer_does_not_stop_training(db, monkeypatch, capsys, stuck, rewards, fallback):
    from text2sql import reward
    from text2sql.longrun import Hung

    gold, wrong = GOLD, "SELECT name FROM city"

    class Stuck:
        def call(self, fn, *args, limit_s):
            if fn.__name__ == stuck and wrong in args:
                raise Hung("still running")
            return fn(*args)

    monkeypatch.setattr(reward, "_guard", Stuck())
    logged = {}
    got = execution_reward([gold, wrong], db_path=[db] * 2, gold_sql=[gold] * 2, ordered=[False] * 2,
                           prompts=["p"] * 2, log_metric=logged.__setitem__)
    assert got == rewards and logged["monitor/fallback"] == fallback
    assert ("killed while scoring" in capsys.readouterr().out) == (stuck is not None)
