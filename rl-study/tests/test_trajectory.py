import pytest

from rl_study.trajectory import curve, question_paths, step_of, steps, table

# per question, correct samples out of 16 at run2 (step 0), step-100 and step-200
PATHS = {"new": (0, 0, 4), "lost": (3, 0, 0), "flip": (0, 2, 0), "always": (16, 16, 16), "never": (0, 0, 0)}


def _models():
    out = {}
    for j, label in enumerate(("step-200", "run2", "step-100", "grpo")):  # out of order, plus a non-step label
        col = {"step-200": 2, "run2": 0, "step-100": 1, "grpo": 0}[label]
        out[label] = [{"label": label, "set": "spider_val", "id": q, "n": 16, "n_correct": c[col]}
                      for q, c in PATHS.items()]
    return out


def test_step_of():
    assert [step_of(x) for x in ("run2", "step-300", "grpo", "step-x")] == [0, 300, None, None]
    assert step_of("lora", start="lora") == 0


def test_steps_are_in_training_order_and_skip_other_labels():
    assert steps(_models()) == {0: "run2", 100: "step-100", 200: "step-200"}


def test_curve_pass_at_1_per_step():
    c = curve(_models(), "spider_val", n_boot=200)
    assert c["steps"] == [0, 100, 200] and c["questions"] == 5
    expected = [(3 + 16) / 16 / 5, (2 + 16) / 16 / 5, (4 + 16) / 16 / 5]
    assert c[1]["mean"] == pytest.approx(expected)
    # pass@16 is the share of questions with any correct sample
    assert c[16]["mean"] == pytest.approx([2 / 5, 2 / 5, 2 / 5])


def test_question_paths():
    p = question_paths(_models(), "spider_val")
    assert p["first_solved"] == {0: 2, 100: 1, 200: 1}
    assert (p["never"], p["new_and_kept"], p["lost_by_end"], p["switched_more_than_once"]) == (1, 1, 1, 1)


def test_table_lists_steps_and_consecutive_transitions():
    out = table(_models(), "spider_val")
    assert "| 0 | " in out and "| 200 | " in out
    assert "First solved later: 1 at step 100, 1 at step 200." in out
    assert "| 0 | 100 | 1 | 1 |" in out  # flip newly solved, lost lost
    assert "| 100 | 200 | 1 | 1 |" in out  # new newly solved, flip lost


def test_plot_renders(tmp_path):
    pytest.importorskip("matplotlib")
    from rl_study.trajectory import plot

    out = plot(_models(), tmp_path / "t.png")
    assert out.stat().st_size > 10_000
