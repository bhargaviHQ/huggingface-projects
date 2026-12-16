import json
import subprocess
import sys

import pytest

from rl_study.sizes import first_nonpositive_k, parse_effect, size_effects, table


def rec(label, qid, n_correct, n=4, set_="spider_val"):
    return {"label": label, "set": set_, "id": qid, "n": n, "n_correct": n_correct,
            "statuses": [], "distinct_sql": 1, "distinct_results": 1}


def models_for(counts: dict[str, list[int]]) -> dict[str, list[dict]]:
    return {m: [rec(m, f"q{i}", c) for i, c in enumerate(cs)] for m, cs in counts.items()}


def test_parse_effect():
    assert parse_effect("2B=run2-2b:grpo-2b") == ("2B", "run2-2b", "grpo-2b")
    for bad in ("run2:grpo", "2B=run2", "=a:b", "2B=:grpo"):
        with pytest.raises(ValueError):
            parse_effect(bad)


def test_first_nonpositive_k():
    rows = [{"mean": 0.1}, {"mean": 0.02}, {"mean": 0.0}]
    assert first_nonpositive_k(rows, [1, 2, 4]) == 4
    assert first_nonpositive_k(rows[:2], [1, 2]) is None


def test_sharpening_at_one_size_and_new_skills_at_the_other():
    # small: grpo answers the solvable questions more often but solves nothing new -> gain at k=1, none at k=4
    # large: grpo also solves questions that run2 never did -> gain at every k
    m = models_for({"run2": [1, 1, 0, 0] * 5, "grpo": [4, 4, 0, 0] * 5,
                    "run2-2b": [1, 1, 0, 0] * 5, "grpo-2b": [4, 4, 4, 4] * 5})
    res = size_effects(m, [("small", "run2", "grpo"), ("large", "run2-2b", "grpo-2b")], "spider_val", n_boot=500)
    assert res["ks"] == [1, 2, 4] and res["questions"] == 20
    small, large = res["effects"]["small"], res["effects"]["large"]
    assert small["rows"][0]["mean"] == pytest.approx(0.375)
    assert small["rows"][-1]["mean"] == 0.0 and small["first_nonpositive_k"] == 4
    assert large["first_nonpositive_k"] is None
    gap = res["versus_first"]["large"]
    assert gap[-1]["mean"] == pytest.approx(0.5) and gap[-1]["low"] > 0
    text = table(res)
    assert "small: the gain is gone by k=4." in text and "large: still positive" in text
    assert "large minus small" in text


def test_only_questions_every_model_answered_count():
    m = models_for({"a": [1, 2, 3], "b": [2, 2, 3], "c": [0, 0], "d": [1, 1]})
    res = size_effects(m, [("x", "a", "b"), ("y", "c", "d")], "spider_val", n_boot=200)
    assert res["questions"] == 2
    assert size_effects(m, [("x", "a", "b")], "bird_hint") is None


def test_cli_writes_json(tmp_path):
    m = models_for({"run2": [1, 0], "grpo": [2, 0], "run2-2b": [1, 0], "grpo-2b": [3, 1]})
    f = tmp_path / "s.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for rs in m.values() for r in rs))
    out = tmp_path / "sizes.json"
    run = subprocess.run([sys.executable, "-m", "rl_study.sizes", str(f), "--effect", "0.8B=run2:grpo",
                          "--effect", "2B=run2-2b:grpo-2b", "--json", str(out)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert "2B minus 0.8B" in run.stdout
    assert json.loads(out.read_text())[0]["effects"]["2B"]["after"] == "grpo-2b"
    bad = subprocess.run([sys.executable, "-m", "rl_study.sizes", str(f), "--effect", "x=run2:nope"],
                         capture_output=True, text=True, check=False)
    assert bad.returncode != 0 and "unknown models ['nope']" in bad.stderr
