from math import comb

import numpy as np
import pytest

from rl_study.passk import bootstrap_ci, ks_for, paired_diff_ci, pass_at_k, per_question


def brute(n, c, k):
    return 1 - comb(n - c, k) / comb(n, k)


@pytest.mark.parametrize("n,c,k", [(16, 0, 1), (16, 16, 16), (4, 1, 1), (4, 1, 2), (16, 3, 4),
                                   (16, 1, 16), (16, 15, 2), (100, 7, 50)])
def test_pass_at_k_matches_the_combinatorial_formula(n, c, k):
    assert pass_at_k(n, c, k) == pytest.approx(brute(n, c, k), abs=1e-12)


def test_pass_at_1_is_the_fraction_correct():
    assert pass_at_k(16, 5, 1) == pytest.approx(5 / 16)


def test_pass_at_k_rejects_impossible_counts():
    for n, c, k in [(4, 5, 1), (4, 1, 5), (4, 1, 0), (4, -1, 1)]:
        with pytest.raises(ValueError):
            pass_at_k(n, c, k)


def test_pass_at_k_never_decreases_with_k():
    vals = [pass_at_k(16, 2, k) for k in range(1, 17)]
    assert vals == sorted(vals) and vals[-1] == 1.0


def test_ks_for():
    assert ks_for(16) == [1, 2, 4, 8, 16]
    assert ks_for(12) == [1, 2, 4, 8, 12]
    assert ks_for(1) == [1]


def test_bootstrap_ci_is_deterministic_and_contains_the_mean():
    v = per_question([16] * 200, np.random.default_rng(1).integers(0, 17, 200), 4)
    a, b = bootstrap_ci(v, n_boot=2000, seed=3), bootstrap_ci(v, n_boot=2000, seed=3)
    assert a == b
    mean, low, high = a
    assert low < mean < high and mean == pytest.approx(v.mean())


def test_constant_values_have_a_zero_width_interval():
    assert bootstrap_ci(np.ones(50), n_boot=500) == (1.0, 1.0, 1.0)


def test_paired_ci_is_tighter_than_comparing_separate_intervals():
    rng = np.random.default_rng(0)
    a = rng.random(300)
    b = np.clip(a + rng.normal(0.03, 0.02, 300), 0, 1)  # b is a, slightly better, question by question
    _, low, high = paired_diff_ci(b, a, n_boot=2000)
    assert low > 0  # the paired test sees the gain
    _, a_low, a_high = bootstrap_ci(a, n_boot=2000)
    _, b_low, _ = bootstrap_ci(b, n_boot=2000)
    assert b_low < a_high  # separate intervals overlap
    with pytest.raises(ValueError):
        paired_diff_ci(a, b[:10])
