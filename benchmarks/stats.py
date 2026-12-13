"""Statistics helpers for the research studies.

Standard library and numpy only. Used for Wilson intervals on marginal rates,
exact McNemar tests on paired refusals, Holm-Bonferroni adjustment across
primary tests, Cohen's kappa for judge-versus-human agreement, and paired
bootstrap intervals over items. See docs/RESEARCH_ROADMAP.md section 4.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        raise ValueError("wilson_interval requires n > 0")
    if not 0 <= k <= n:
        raise ValueError("wilson_interval requires 0 <= k <= n")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    low = max(0.0, centre - half)
    high = min(1.0, centre + half)
    return (low, high)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values, monotone in rank order, capped at 1.0."""
    m = len(pvalues)
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(ordered):
        candidate = min(1.0, (m - rank) * p)
        running_max = max(running_max, candidate)
        adjusted[name] = min(1.0, running_max)
    return adjusted


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa for two raters over the union of their categories."""
    if len(a) != len(b):
        raise ValueError("cohen_kappa requires equal-length label lists")
    if len(a) == 0:
        raise ValueError("cohen_kappa requires at least one item")
    n = len(a)
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    count_a = Counter(a)
    count_b = Counter(b)
    expected = 0.0
    for category in set(count_a) | set(count_b):
        expected += (count_a.get(category, 0) / n) * (count_b.get(category, 0) / n)
    if 1.0 - expected <= 1e-12:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def paired_bootstrap_ci(
    diffs: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Percentile bootstrap interval with bounded resampling workspace.

    Batches preserve the RNG draw order and row-wise means of the unbatched
    calculation. Each index/gather array targets at most 1 MiB, unless a
    single resample is larger. The final means require O(n_resamples) storage.
    """
    values = np.asarray(list(diffs), dtype=float)
    if values.size == 0:
        raise ValueError("paired_bootstrap_ci requires at least one difference")
    rng = np.random.default_rng(seed)
    n = values.size
    batch_size = max(1, (1024 * 1024) // (n * np.dtype(np.int64).itemsize))
    means = np.empty(n_resamples, dtype=float)
    for start in range(0, n_resamples, batch_size):
        stop = min(start + batch_size, n_resamples)
        indices = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = values[indices].mean(axis=1)
        del indices
    alpha = (1.0 - level) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "estimate": float(values.mean()),
        "low": float(low),
        "high": float(high),
    }
