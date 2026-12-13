"""Unbiased pass@k and bootstrap confidence intervals.

pass@k is the chance that at least one of k answers is right. Drawing n >= k samples per question
and counting c correct gives an unbiased estimate (Chen et al. 2021, "Evaluating Large Language
Models Trained on Code"):

    pass@k = 1 - C(n - c, k) / C(n, k)

computed as a product so it stays exact for large n. Averaging over questions gives the score of
a model on a set.

Confidence intervals resample questions with replacement (the questions are the random part; the
samples per question are already averaged by the estimator). Two models compared on the same
questions use a paired bootstrap: the per-question differences are resampled together, which is
much tighter than comparing two separate intervals.
"""

from __future__ import annotations

import numpy as np

DEFAULT_BOOTSTRAP = 10_000


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one question with n samples of which c are correct."""
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n} c={c} k={k}")
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def per_question(n: list[int] | np.ndarray, c: list[int] | np.ndarray, k: int) -> np.ndarray:
    return np.array([pass_at_k(int(ni), int(ci), k) for ni, ci in zip(n, c)])


def ks_for(n: int) -> list[int]:
    """1, 2, 4, ... up to n, plus n itself."""
    ks = [1]
    while ks[-1] * 2 <= n:
        ks.append(ks[-1] * 2)
    return ks if ks[-1] == n else ks + [n]


def bootstrap_ci(values: np.ndarray, n_boot: int = DEFAULT_BOOTSTRAP, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high) of the mean of per-question values, percentile bootstrap over questions."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("no questions")
    rng = np.random.default_rng(seed)
    means = np.concatenate([values[rng.integers(0, values.size, size=(min(1000, n_boot - s), values.size))]
                           .mean(axis=1) for s in range(0, n_boot, 1000)])  # chunks bound memory
    alpha = (1 - level) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return float(values.mean()), float(low), float(high)


def paired_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = DEFAULT_BOOTSTRAP, seed: int = 0,
                   level: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high) of mean(a - b) for two models scored on the same questions, in the same order."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired values need the same questions: {a.shape} vs {b.shape}")
    return bootstrap_ci(a - b, n_boot, seed, level)
