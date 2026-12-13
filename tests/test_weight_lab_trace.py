"""Tiny tool fixtures only; these tests do not measure model behavior."""
import json

import numpy as np
import pytest

from scripts.weight_lab_trace import activation_summary, backbone_config
from scripts.weight_lab import Lab


def test_activation_rms_is_measured_per_token():
    values = np.array([[3, 4], [0, 0]], dtype=np.float32)
    result = activation_summary(values)
    assert result["token_rms"] == pytest.approx([np.sqrt(12.5), 0])
    assert result["rms"] == pytest.approx(2.5)
    assert result["channel_ids"] == [0, 1]
    assert result["channel_values"] == [[3, 4], [0, 0]]
    assert result["top_channels"][0] == {"channel": 1, "mean_abs": 2.0}


def test_paired_activations_use_identical_channel_coordinates():
    reference = np.array([[1, 2], [0, 0]], dtype=np.float32)
    candidate = np.array([[2, 4], [0, 0]], dtype=np.float32)
    result = activation_summary(candidate, reference)
    assert result["token_delta_rms"] == pytest.approx([np.sqrt(2.5), 0])
    assert result["token_cosine"] == [pytest.approx(1), None]


def test_signed_channels_are_not_thresholded_as_on_off():
    values = np.array([[-2, 0, 3]], dtype=np.float32)
    assert activation_summary(values)["channel_values"] == [[-2, 0, 3]]


def test_channel_sample_is_bounded_and_labeled_with_real_ids():
    result = activation_summary(np.ones((3, 2048), dtype=np.float32))
    assert len(result["channel_ids"]) == 48
    assert result["channel_ids"][0] == 0
    assert result["channel_ids"][-1] == 2047
    assert len(result["top_channels"]) == 12


@pytest.mark.parametrize("values", [np.array([]), np.array([1, 2]), np.array([[np.nan]]), np.array([[np.inf]])])
def test_invalid_activations_rejected(values):
    with pytest.raises(ValueError, match="Activations"):
        activation_summary(values)


def test_paired_shape_mismatch_rejected():
    with pytest.raises(ValueError, match="shapes"):
        activation_summary(np.ones((2, 4)), np.ones((2, 3)))


def test_report_is_strict_json_even_for_zero_activations():
    json.dumps(activation_summary(np.zeros((2, 4)), np.zeros((2, 4))), allow_nan=False)


def test_serialization_metadata_does_not_block_same_architecture():
    base = {"hidden_size": 2048, "layer_types": ["conv"], "norm_eps": 1e-5}
    saved = dict(base, dtype="bfloat16", _name_or_path="", return_dict=True,
                 chunk_size_feed_forward=0, is_encoder_decoder=False,
                 id2label={"0": "LABEL_0"}, output_attentions=False,
                 architectures=None, problem_type=None)
    assert backbone_config(base) == backbone_config(saved)


@pytest.mark.parametrize("key,value", [
    ("norm_eps", 1e-4),
    ("layer_types", ["full_attention"]),
    ("hidden_size", 1024),
    ("is_encoder_decoder", True),
    ("future_math_setting", 7),
])
def test_math_configuration_changes_are_not_ignored(key, value):
    base = {"hidden_size": 2048, "layer_types": ["conv"], "norm_eps": 1e-5}
    assert backbone_config(base) != backbone_config(dict(base, **{key: value}))


def test_cpu_trace_requires_explicit_consent(tmp_path):
    app = Lab(tmp_path)
    try:
        with pytest.raises(ValueError, match="Confirm CPU"):
            app.submit({"action": "trace", "base": "unused", "prompt": "Hello."})
        assert not app.jobs
    finally:
        app.executor.shutdown()


@pytest.mark.parametrize("extra", [
    {"prompt": ""},
    {"prompt": "x" * 2001},
    {"prompt": 123},
    {"max_tokens": 0},
    {"max_tokens": 97},
    {"max_tokens": True},
])
def test_bad_trace_requests_rejected_before_inference(tmp_path, extra):
    app = Lab(tmp_path)
    request = {"action": "trace", "base": "unused", "confirm_trace": True, "prompt": "Hello."}
    request.update(extra)
    try:
        with pytest.raises(ValueError):
            app.submit(request)
        assert not app.jobs
    finally:
        app.executor.shutdown()


def test_saved_trace_history_does_not_claim_weight_reports_are_activations(tmp_path):
    app = Lab(tmp_path)
    try:
        identifier = "a" * 32
        weight_id = "b" * 32
        trace = {
            "created_at": "2026-11-18T00:00:00+00:00",
            "result": {
                "schema": "turnwave.activation_trace.v1",
                "runs": [{"model": "unit-test-fixture"}],
                "tokens": [{"id": 1}],
            },
        }
        (app.output / (identifier + ".json")).write_text(json.dumps(trace), encoding="utf-8")
        (app.output / (weight_id + ".json")).write_text(json.dumps({"result": {"changed_count": 1}}), encoding="utf-8")
        history = app.trace_history()
        assert len(history) == 1
        assert history[0]["id"] == identifier
        assert history[0]["tokens"] == 1
        assert app.saved_trace(identifier) == trace
        with pytest.raises(ValueError, match="not an activation"):
            app.saved_trace(weight_id)
        with pytest.raises(ValueError, match="Invalid trace"):
            app.saved_trace("../../private")
    finally:
        app.executor.shutdown()
