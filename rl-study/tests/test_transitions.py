import pytest

from rl_study.transitions import category, compare, fisher_p, table


@pytest.mark.parametrize("c1,n1,c2,n2,ref", [  # reference values from scipy.stats.fisher_exact
    (0, 16, 5, 16, 0.043382), (0, 16, 3, 16, 0.225806), (2, 16, 10, 16, 0.009147),
    (16, 16, 0, 16, 0.0), (8, 16, 8, 16, 1.0), (1, 16, 0, 16, 1.0), (3, 8, 7, 12, 0.649917),
])
def test_fisher_matches_scipy(c1, n1, c2, n2, ref):
    assert fisher_p(c1, n1, c2, n2) == pytest.approx(ref, abs=1e-6)


@pytest.mark.parametrize("cb,ca,expected", [
    (0, 0, "never"), (0, 3, "newly_solved"), (4, 0, "lost"), (2, 9, "sharpened"), (9, 2, "dulled"),
    (5, 5, "unchanged"),
])
def test_category(cb, ca, expected):
    assert category(cb, ca, 16, 16) == expected


def test_compare_counts_significance_and_coverage():
    def r(c):
        return {"n": 16, "n_correct": c}
    before = {"a": r(0), "b": r(0), "c": r(6), "d": r(2), "e": r(0), "f": r(8)}
    after = {"a": r(1), "b": r(9), "c": r(0), "d": r(12), "e": r(0), "f": r(8)}
    res = compare(before, after, list(before))
    assert res["counts"] == {"newly_solved": 2, "lost": 1, "sharpened": 1, "dulled": 0, "unchanged": 1,
                             "never": 1}
    assert res["significant"] == {"newly_solved": 1, "lost": 1, "sharpened": 1, "dulled": 0, "unchanged": 0,
                                  "never": 0}  # 0 -> 1 of 16 is noise; 0 -> 9 is not
    assert res["coverage"] == {"before": 3, "after": 4, "both": 2, "either": 5}
    assert res["ids"]["newly_solved"] == ["a", "b"]
    text = table(res, "run2", "grpo", "spider_val")
    assert "| newly solved | 2 | 1 |" in text and "| never | 1 |  |" in text
    assert "Solved at least once: run2 3, grpo 4, both 2, either 5." in text
