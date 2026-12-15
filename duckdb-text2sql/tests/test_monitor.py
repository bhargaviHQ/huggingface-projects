import json

import pytest

from text2sql import monitor
from text2sql.monitor import checks, is_fallback, step_signals, structure, table, windows


@pytest.mark.parametrize("sql, expected", [
    ("SELECT name FROM city", frozenset()),
    ("SELECT name FROM city WHERE population > 5", {"where"}),
    ("SELECT c.name, count(*) FROM city c JOIN country k ON c.k = k.id GROUP BY c.name HAVING count(*) > 1",
     {"join", "group", "having"}),
    ("SELECT name FROM (SELECT * FROM city WHERE x = 1) t", {"where"}),
    ("SELEC name FROM", None),
])
def test_structure(sql, expected):
    assert structure(sql) == expected


def test_fallback_is_a_runnable_wrong_answer_without_the_gold_structure():
    gold = "SELECT name FROM city WHERE population > 500"
    assert is_fallback("SELECT name FROM city", gold, "wrong_result")
    assert not is_fallback("SELECT name FROM city WHERE population > 9", gold, "wrong_result")
    assert not is_fallback("SELECT name FROM city", gold, "correct")
    assert not is_fallback("SELECT name FROM city", "SELECT name FROM city LIMIT 2", "wrong_result")


def test_step_signals_groups_answers_by_prompt():
    s = step_signals(["a", "a", "b", "b"], ["SELECT 1", "select  1", "SELECT 1", "SELECT 2"],
                     ["correct", "correct", "wrong_result", "exec_error"], ["SELECT 1"] * 4)
    assert s["monitor/distinct_sql"] == (1 / 2 + 2 / 2) / 2
    assert (s["monitor/correct"], s["monitor/wrong_result"], s["monitor/exec_error"]) == (0.5, 0.25, 0.25)


def _history(n, start, end):
    """n training steps whose metrics move linearly from `start` to `end`."""
    out = []
    for i in range(n):
        t = i / (n - 1)
        out.append({"step": i + 1, "loss": 0.1, **{k: start[k] + t * (end[k] - start[k]) for k in start}})
    return out + [{"train_runtime": 1.0, "step": n}]


HEALTHY = {"reward": 0.5, "completions/mean_length": 45, "entropy": 0.2, "monitor/correct": 0.45,
           "monitor/wrong_result": 0.3, "monitor/exec_error": 0.25, "monitor/distinct_sql": 0.6,
           "monitor/fallback": 0.02}


def test_windows_average_over_spans_of_steps():
    w = windows(_history(10, HEALTHY, HEALTHY))
    assert [r["steps"] for r in w] == ["1-2", "3-4", "5-6", "7-8", "9-10"]
    assert w[0]["reward"] == pytest.approx(0.5)


def test_healthy_run_has_no_flags():
    better = {**HEALTHY, "reward": 0.6, "monitor/correct": 0.55, "monitor/exec_error": 0.15}
    held = [{"step": 50, "heldout/spider_val": 66.0}, {"step": 100, "heldout/spider_val": 68.0}]
    assert checks(_history(100, HEALTHY, better), held) == []


def test_gamed_run_is_flagged():
    gamed = {**HEALTHY, "reward": 0.58, "completions/mean_length": 20, "monitor/correct": 0.45,
             "monitor/wrong_result": 0.5, "monitor/exec_error": 0.05, "monitor/distinct_sql": 0.2,
             "monitor/fallback": 0.2}
    held = [{"step": 50, "heldout/spider_val": 66.0}, {"step": 100, "heldout/spider_val": 66.1}]
    names = [f.split(":")[0] for f in checks(_history(100, HEALTHY, gamed), held)]
    assert names == ["length_drop", "diversity_collapse", "fallback_rise", "errors_to_wrong",
                     "reward_without_heldout"]


def test_old_history_without_monitor_signals_still_reports():
    old = {"reward": 0.47, "completions/mean_length": 44, "entropy": 0.17}
    hist = _history(20, old, {**old, "reward": 0.53})
    assert checks(hist) == []
    assert "monitor" not in table(hist).splitlines()[0]


def test_cli_reads_a_checkpoint_folder(tmp_path, monkeypatch, capsys):
    gamed = {**HEALTHY, "completions/mean_length": 20}
    (tmp_path / "trainer_state.json").write_text(json.dumps({"log_history": _history(30, HEALTHY, gamed)}))
    (tmp_path / "heldout.json").write_text(json.dumps([{"step": 30, "heldout/spider_val": 60.0}]))
    monkeypatch.setattr("sys.argv", ["monitor", str(tmp_path / "trainer_state.json")])
    monitor.main()
    out = capsys.readouterr().out
    assert "length_drop" in out and "held-out at step 30: spider_val 60.0%" in out
