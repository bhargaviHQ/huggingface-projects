import json

import pytest

from text2sql import report


def rec(id_, difficulty, correct, latency=1.0, status=None):
    return {"id": id_, "difficulty": difficulty, "correct": correct, "latency_s": latency,
            "status": status or ("correct" if correct else "wrong_result")}


A = [rec("q1", "easy", True, 1.0), rec("q2", "medium", False, 2.0), rec("q3", "hard", False, 3.0),
     rec("q4", "medium", True, 4.0)]
B = [rec("q1", "easy", True, 0.5), rec("q2", "medium", True, 0.5), rec("q3", "hard", False, 0.5,
     "exec_error"), rec("q4", "medium", False, 0.5, "exec_error")]


def test_table():
    out = report.table([("base", A), ("tuned", B)]).splitlines()
    assert out[0] == "| Model | Overall | Easy (1) | Medium (2) | Hard (1) | Median latency |"
    assert out[2] == "| base | 50.0% | 100.0% | 50.0% | 0.0% | 2.5 s |"
    assert out[3] == "| tuned | 50.0% | 100.0% | 50.0% | 0.0% | 0.5 s |"


def test_runs_over_different_questions_are_refused():
    with pytest.raises(ValueError):
        report.table([("a", A), ("b", B[:3])])
    with pytest.raises(ValueError):
        report.diff(A, B[:3])


def test_diff():
    assert report.diff(A, B) == {"gained": ["q2"], "lost": ["q4"], "both": ["q1"], "neither": ["q3"]}
    text = report.diff_text(A, B, "run2", "grpo")
    assert "run2: 2 of 4 correct; grpo: 2 of 4 correct" in text
    assert "  q4 (medium, grpo: exec_error)" in text


def test_label_and_cli(tmp_path, capsys):
    p = tmp_path / "Qwen3.5-0.8B-text2sql-run2-Q8_0_20261204-175938.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in A) + "\n")
    assert report.label_for(p) == "Qwen3.5-0.8B-text2sql-run2-Q8_0"
    report.main(["table", f"run 2={p}", str(p)])
    out = capsys.readouterr().out
    assert "| run 2 | 50.0%" in out and "| Qwen3.5-0.8B-text2sql-run2-Q8_0 | 50.0%" in out


def test_table_matches_evaluate_summary(tmp_path):
    """The table's overall number is the one text2sql.evaluate.summarize reports."""
    from text2sql.evaluate import summarize

    for r in A:
        r["db"] = "x"
    assert report.table([("a", A)]).splitlines()[2].split(" | ")[1] == f"{summarize(A)['execution_accuracy']}%"
