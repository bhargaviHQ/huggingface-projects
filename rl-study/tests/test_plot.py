from itertools import pairwise

import pytest

from rl_study.plot import (
    by_size,
    curves,
    label_positions,
    linestyle,
    ordered,
    style_for,
)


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


def test_a_larger_size_keeps_the_stage_color_and_is_dashed():
    labels = ["grpo-2b", "base", "grpo", "base-2b", "x"]
    assert list(ordered({m: [] for m in labels})) == ["base", "base-2b", "grpo", "grpo-2b", "x"]
    styles = style_for(labels)
    assert styles["grpo-2b"] == styles["grpo"] and styles["base-2b"] == styles["base"]
    assert (linestyle("grpo"), linestyle("grpo-2b"), linestyle("x-2b")) == ("-", "--", "-")
    groups = by_size({m: [] for m in ["grpo-2b", "base", "x-2b"]})
    assert {k: list(v) for k, v in groups.items()} == {"": ["base", "x-2b"], "-2b": ["grpo-2b"]}


def test_label_positions_spread_ties_around_the_shared_end():
    pos = label_positions([(0.8, "run2"), (0.8, "grpo"), (0.3, "base")], gap=0.05)
    assert pos["base"] == 0.3
    assert sorted([pos["run2"], pos["grpo"]]) == pytest.approx([0.775, 0.825])


def test_label_clusters_that_would_touch_are_merged():
    pos = sorted(label_positions([(0.50, "a"), (0.51, "b"), (0.53, "c"), (0.555, "d")], gap=0.02).values())
    gaps = [b - a for a, b in pairwise(pos)]
    assert min(gaps) >= 0.02 - 1e-12
    assert gaps[:2] == pytest.approx([0.02, 0.02])  # a, b and c had to merge into one cluster


def test_plot_writes_a_figure(tmp_path):
    pytest.importorskip("matplotlib")
    from rl_study.plot import plot

    out = plot(MODELS, tmp_path / "f.png")
    assert out.stat().st_size > 10_000
    two = {**MODELS, "base-2b": [{**r, "label": "base-2b"} for r in MODELS["base"]]}
    assert plot(two, tmp_path / "g.png").stat().st_size > out.stat().st_size


def test_panels_follow_the_readme_order_with_readable_titles(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import matplotlib.axes

    from rl_study.plot import plot

    titles = []
    real = matplotlib.axes.Axes.set_title
    monkeypatch.setattr(matplotlib.axes.Axes, "set_title",
                        lambda ax, label, *a, **kw: titles.append(label) or real(ax, label, *a, **kw))
    recs = [{"label": "run2", "set": s, "id": "q", "n": 4, "n_correct": 1, "db": "x", "difficulty": "d"}
            for s in ("bird_hint", "other", "spider_val")]
    plot({"run2": recs}, tmp_path / "p.png")
    assert titles == ["Spider validation (1 questions)", "BIRD dev, with hints (1 questions)", "other (1 questions)"]
