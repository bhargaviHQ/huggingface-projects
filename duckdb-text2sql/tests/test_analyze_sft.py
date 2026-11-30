import json

from text2sql.analyze_sft import error_kind, load, report, style, summarize


def _pred(model, qid, sql, status, error=""):
    return {"model": model, "set": "baseline", "id": qid, "pred_sql": sql, "status": status,
            "error": error, "correct": status == "correct"}


def test_summarize_counts_transitions_and_style(tmp_path):
    rows = [
        _pred("base", "q1", "WITH x AS (SELECT 1) SELECT * FROM x", "exec_error", "Parser Error: bad"),
        _pred("fine_tuned", "q1", "SELECT T1.a FROM t AS T1", "correct"),
        _pred("base", "q2", "SELECT a, row_number() OVER (ORDER BY a) FROM t", "correct"),
        _pred("fine_tuned", "q2", "SELECT T2.b FROM t AS T1 JOIN u AS T2 ON T1.id = T2.id", "exec_error",
              'Binder Error: Table "T2" does not have a column named "b"'),
    ]
    path = tmp_path / "p.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    r = summarize(load(path), "baseline")
    assert (r["n"], r["gained"], r["lost"]) == (2, 1, 1)
    assert r["base"]["cte"] == 1 and r["base"]["window"] == 1 and r["base"]["t_alias"] == 0
    assert r["fine_tuned"]["t_alias"] == 2 and r["fine_tuned"]["t_alias_correct"] == 1
    assert r["fine_tuned"]["errors"] == {"Binder Error: unknown column": 1}
    assert "== baseline (2 questions)" in report(load(path))


def test_error_kind_and_style():
    assert error_kind('Binder Error: Referenced column "x" not found in FROM clause!') == "Binder Error: unknown column"
    assert error_kind("Binder Error: column \"a\" must appear in the GROUP BY clause") == "Binder Error: GROUP BY"
    assert error_kind("Conversion Error: Could not convert") == "Conversion Error"
    # a column that merely starts with T and a digit-free alias are not Spider aliases
    assert not style("SELECT Total FROM t AS tx")["t_alias"]
    assert style("SELECT x FROM t QUALIFY row_number() OVER () = 1")["window"]
