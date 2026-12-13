import json

from rl_study.report import aligned, compare_table, load, summarize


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
