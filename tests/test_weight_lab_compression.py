"""Compression geometry fixtures; not real-model quality measurements."""
import numpy as np
import pytest

from scripts.weight_lab_compression import full_spectrum, matrix_report, parameter_budget


@pytest.mark.parametrize("shape", [(4, 7), (7, 4), (4, 4)])
def test_gram_spectrum_matches_direct_svd(shape):
    matrix = np.random.default_rng(42).normal(size=shape)
    singular, cumulative = full_spectrum(matrix)
    expected = np.linalg.svd(matrix, compute_uv=False)
    np.testing.assert_allclose(singular, expected, atol=1e-12)
    assert cumulative[-1] == pytest.approx(1)


def test_factor_budget_is_not_dense_parameter_count():
    result = matrix_report(np.diag(np.arange(1, 17, dtype=float)))
    for budget in result["budgets"]:
        assert budget["factor_parameters"] == budget["rank"] * 32
        assert budget["actual_parameter_fraction"] <= budget["requested_parameter_fraction"]
        assert budget["relative_frobenius_error"] ** 2 == pytest.approx(1 - budget["retained_frobenius_energy"])


def test_protected_floor_can_make_target_impossible():
    inventory = [
        {"component": "backbone", "parameters": 1400},
        {"component": "embeddings", "parameters": 260},
        {"component": "audio encoder", "parameters": 110},
        {"component": "speech decoder", "parameters": 134},
        {"component": "vision encoder", "parameters": 165},
    ]
    result = parameter_budget(inventory, codec_parameters=74, target=500)
    assert result["main_backbone_budget_at_target"] < 0
    assert result["voice_only_fixed_with_codec"] == 578
    assert result["text_only_backbone_budget_at_target"] == 240


@pytest.mark.parametrize("matrix", [np.zeros((3, 3)), np.full((3, 3), float("nan")), np.ones(3)])
def test_invalid_spectra_are_rejected(matrix):
    with pytest.raises(ValueError):
        full_spectrum(matrix)
