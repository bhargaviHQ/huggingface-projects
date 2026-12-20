import json

from rl_study.report import aligned, breakdown_table, compare_table, failures_table, load, summarize


def rec(label, qid, n_correct, n=4, set_="spider_val", distinct=2):
    statuses = ["correct"] * n_correct + ["wrong_result"] * (n - n_correct)
    return {"label": label, "set": set_, "id": qid, "n": n, "n_correct": n_correct, "statuses": statuses,
            "distinct_sql": distinct, "distinct_results": 1}


def test_summarize():
    s = summarize([rec("m", "a", 4), rec("m", "b", 0), rec("m", "c", 2)])["spider_val"]
    assert s["questions"] == 3 and s["samples_per_question"] == 4
    assert list(s["pass_at_k"]) == ["1", "2", "4"]
    assert s["pass_at_k"]["1"]["mean"] == 0.5
    assert s["pass_at_k"]["4"]["mean"] == round(2 / 3, 4)
    assert (s["never_correct"], s["always_correct"]) == (1, 1)
    assert s["sample_status"]["correct"] == 0.5
    assert "sample_kind" not in s  # records without kinds


def test_summarize_kind_shares():
    r = {**rec("m", "a", 1, n=4), "kinds": ["correct", "unknown_column", "unknown_column", "syntax"]}
    assert summarize([r])["spider_val"]["sample_kind"] == {"correct": 0.25, "unknown_column": 0.5, "syntax": 0.25}


def test_load_merges_resumed_files_and_aligns_common_questions(tmp_path):
    f1, f2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    f1.write_text("".join(json.dumps(r) + "\n" for r in [rec("base", "a", 1), rec("grpo", "a", 3)]))
    f2.write_text("".join(json.dumps(r) + "\n" for r in [rec("base", "b", 0), rec("base", "a", 2)]))
    models = load([f1, f2])
    assert sorted(r["id"] for r in models["base"]) == ["a", "b"]
    assert next(r for r in models["base"] if r["id"] == "a")["n_correct"] == 2  # later file wins
    ids, _ = aligned(models, "spider_val")
    assert ids == ["a"]


def test_compare_table_shows_sharpening():
    # grpo: better at pass@1 on q1, but q2 (sometimes solved by base) is never solved any more
    base = [rec("base", "q1", 1, n=16), rec("base", "q2", 2, n=16), rec("base", "q3", 0, n=16)]
    grpo = [rec("grpo", "q1", 15, n=16), rec("grpo", "q2", 0, n=16), rec("grpo", "q3", 0, n=16)]
    table = compare_table({"base": base, "grpo": grpo}, "base")
    assert "### spider_val (3 questions)" in table
    assert "| model | pass@1 | pass@4 | pass@16 | distinct SQL |" in table
    diff_row = table.splitlines()[-1]
    assert diff_row.startswith("| grpo | +") and "| -" in diff_row  # up at pass@1, down at pass@16


def test_breakdown_table_groups_questions():
    def r(label, qid, c, difficulty):
        return {**rec(label, qid, c, n=16, set_="bird_hint"), "difficulty": difficulty, "db": "x"}
    base = [r("base", "a", 8, "simple"), r("base", "b", 0, "simple"), r("base", "c", 0, "challenging")]
    grpo = [r("grpo", "a", 16, "simple"), r("grpo", "b", 0, "simple"), r("grpo", "c", 1, "challenging")]
    table = breakdown_table({"base": base, "grpo": grpo}, "difficulty")
    assert "| difficulty | questions | base pass@1 | base pass@16 | grpo pass@1 | grpo pass@16 |" in table
    assert "| simple | 2 | 25.0% | 50.0% | 50.0% | 50.0% |" in table
    assert "| challenging | 1 | 0.0% | 0.0% | 6.2% | 100.0% |" in table
    assert breakdown_table({"base": base, "grpo": grpo}, "db") == ""  # one group: nothing to break down


def test_robust_counts_replace_n_correct_and_the_table_counts_lost_questions():
    import pytest

    from rl_study.report import robustness_table, use_robust

    recs = [{**rec("m", "a", 4, n=16), "n_correct_robust": 4},
            {**rec("m", "b", 2, n=16), "n_correct_robust": 0},
            {**rec("m", "c", 0, n=16), "n_correct_robust": 0}]
    robust = use_robust({"m": recs})
    assert [r["n_correct"] for r in robust["m"]] == [4, 0, 0]
    row = robustness_table({"m": recs}).splitlines()[-1].split()
    assert row == ["m", "spider_val", "6", "2", "33.3%", "1"]
    with pytest.raises(ValueError, match="rl_study.robust"):
        use_robust({"m": [rec("m", "a", 4, n=16)]})


def test_failures_table_shares_of_all_answers():
    def r(label, qid, difficulty, kinds):
        return {**rec(label, qid, kinds.count("correct")), "difficulty": difficulty, "kinds": kinds}
    run2 = [r("run2", "a", "simple", ["correct", "wrong_values", "syntax", "timeout"]),
            r("run2", "b", "hard", ["unknown_column"] * 3 + ["unknown_table"]),
            rec("run2", "c", 1)]  # scored before kinds existed: left out
    table = failures_table({"run2": run2}, "difficulty")
    assert "| simple | run2 | 1 | 25.0% | 25.0% | 0.0% | 25.0% | 0.0% | 25.0% |" in table
    assert "| hard | run2 | 1 | 0.0% | 0.0% | 75.0% | 0.0% | 25.0% | 0.0% |" in table
    assert "| spider_val | run2 | 2 | 12.5% |" in failures_table({"run2": run2}, "set")
    assert failures_table({"run2": run2[:1]}, "difficulty") == ""  # one group: nothing to break down
