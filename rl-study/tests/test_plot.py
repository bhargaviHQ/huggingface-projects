import pytest

from rl_study.plot import curves, label_positions, ordered, style_for


def rec(label, qid, c, n=16):
    return {"label": label, "set": "spider_val", "id": qid, "n": n, "n_correct": c}


MODELS = {"grpo": [rec("grpo", "a", 16), rec("grpo", "b", 0)],
          "base": [rec("base", "a", 4), rec("base", "b", 4), rec("base", "only_base", 1)]}


def test_curves_use_common_questions_and_rise_with_k():
    c = curves(MODELS, "spider_val")
    assert c["base"]["k"] == [1, 2, 4, 8, 16] and c["base"]["questions"] == 2
    assert c["grpo"]["mean"] == [0.5] * 5  # one question always right, one never
    assert c["base"]["mean"][0] == 0.25 and c["base"]["mean"] == sorted(c["base"]["mean"])
    assert all(lo <= m <= hi for m, lo, hi in zip(c["base"]["mean"], c["base"]["low"], c["base"]["high"]))
    assert curves(MODELS, "bird_hint") == {}


def test_models_keep_their_style_and_training_order():
    assert list(ordered({"grpo": [], "x": [], "base": [], "run2": []})) == ["base", "run2", "grpo", "x"]
    assert style_for(["grpo", "x"])["grpo"] == style_for(["base", "run2", "grpo"])["grpo"]
    assert style_for(["x", "y"])["x"] != style_for(["x", "y"])["y"]


def test_label_positions_spread_ties_around_the_shared_end():
    pos = label_positions([(0.8, "run2"), (0.8, "grpo"), (0.3, "base")], gap=0.05)
    assert pos["base"] == 0.3
    assert sorted([pos["run2"], pos["grpo"]]) == pytest.approx([0.775, 0.825])


def test_plot_writes_a_figure(tmp_path):
    pytest.importorskip("matplotlib")
    from rl_study.plot import plot

    out = plot(MODELS, tmp_path / "f.png")
    assert out.stat().st_size > 10_000
