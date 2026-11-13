import pytest

from benchmarks.stats import (
    cohen_kappa,
    holm,
    mcnemar_exact,
    paired_bootstrap_ci,
    wilson_interval,
)


def test_wilson_interval_five_of_ten():
    low, high = wilson_interval(5, 10)
    assert round(low, 4) == 0.2366
    assert round(high, 4) == 0.7634


def test_wilson_interval_zero_of_ten():
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert round(high, 4) == 0.2775


def test_wilson_interval_rejects_zero_n():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(1, 3) == pytest.approx(0.625)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625)


def test_mcnemar_exact_symmetric_and_capped():
    assert mcnemar_exact(3, 1) == pytest.approx(mcnemar_exact(1, 3))
    assert mcnemar_exact(5, 5) == 1.0


def test_holm_known_example():
    result = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert result == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_holm_is_capped_at_one():
    result = holm({"x": 0.6, "y": 0.9})
    assert result["x"] == pytest.approx(1.0)
    assert result["y"] == pytest.approx(1.0)


def test_cohen_kappa_hand_computed():
    assert cohen_kappa(["y", "y", "n", "n"], ["y", "n", "n", "n"]) == pytest.approx(0.5)


def test_cohen_kappa_perfect_and_degenerate():
    assert cohen_kappa(["y", "n", "y"], ["y", "n", "y"]) == pytest.approx(1.0)
    assert cohen_kappa(["y", "y"], ["y", "y"]) == 1.0


def test_cohen_kappa_unequal_lengths_raise():
    with pytest.raises(ValueError):
        cohen_kappa(["y"], ["y", "n"])


def test_paired_bootstrap_constant_diffs_collapse():
    result = paired_bootstrap_ci([0.25] * 20)
    assert result["low"] == result["high"] == result["estimate"]


def test_paired_bootstrap_same_seed_identical():
    diffs = [0.1, -0.2, 0.3, 0.0, 0.5, -0.1]
    assert paired_bootstrap_ci(diffs, seed=7) == paired_bootstrap_ci(diffs, seed=7)


def test_paired_bootstrap_interval_contains_estimate():
    diffs = [0.1, -0.2, 0.3, 0.0, 0.5, -0.1, 0.2, 0.4]
    result = paired_bootstrap_ci(diffs)
    assert result["low"] <= result["estimate"] <= result["high"]
    assert result["estimate"] == pytest.approx(sum(diffs) / len(diffs))


def test_paired_bootstrap_empty_raises():
    with pytest.raises(ValueError):
        paired_bootstrap_ci([])
