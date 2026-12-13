"""Synthetic software fixtures, not measurements of an actual model."""
import copy
import json

import numpy as np
import pytest

from scripts.weight_lab_directions import (
    central_sensitivity, confirmation_arms, content_hash, direction_response,
    paired_summary, validate_protocol,
)
from scripts.weight_lab_records import StudyStore
from scripts.weight_lab_study import make_direction, tokenize_cases


def protocol():
    return {
        "title": "Unit fixture", "hypothesis": "A software test, not a model result",
        "base": "base", "candidate": "candidate",
        "tensor": "model.language_model.layers.0.feed_forward.w2.weight",
        "rank": 2, "direction": 1, "seed": 42, "epsilon": 0.1, "dose": 0.5,
        "cases": [
            {"split": "discovery", "prompt": "a", "target": "x", "foil": "y"},
            {"split": "confirmation", "prompt": "b", "target": "x", "foil": "y"},
            {"split": "confirmation", "prompt": "c", "target": "x", "foil": "y"},
            {"split": "control", "prompt": "d", "target": "x", "foil": "y"},
        ],
    }


def test_protocol_normalization_and_hash_are_stable():
    value = protocol()
    value["cases"][0]["target"] = " x"
    normalized = validate_protocol(value)
    assert normalized["cases"][0]["target"] == " x"
    assert normalized["cases"][0]["id"] == "case-1"
    assert normalized["objective"] == "next_token_logit_margin"
    assert content_hash(normalized) == content_hash(validate_protocol(normalized))
    reordered = dict(reversed(list(normalized.items())))
    assert content_hash(normalized) == content_hash(reordered)


@pytest.mark.parametrize("field,value", [
    ("rank", 9), ("rank", True), ("direction", 3), ("epsilon", float("nan")),
    ("epsilon", 0), ("dose", 2), ("seed", -1), ("title", ""), ("hypothesis", 0),
    ("tensor", "model.audio_encoder.weight"),
    ("tensor", "model.language_model.layers.24.feed_forward.w2.weight"),
    ("tensor", "model.language_model.layers.0.feed_forward.w1.weight"),
    ("candidate", "base"),
])
def test_invalid_protocols_are_rejected(field, value):
    data = protocol()
    data[field] = value
    with pytest.raises(ValueError):
        validate_protocol(data)


def test_split_leakage_and_insufficient_confirmation_are_rejected():
    data = protocol()
    data["cases"][2]["prompt"] = data["cases"][0]["prompt"]
    with pytest.raises(ValueError, match="reuse"):
        validate_protocol(data)
    data = protocol()
    data["cases"][2]["split"] = "control"
    with pytest.raises(ValueError, match="two confirmation"):
        validate_protocol(data)


def test_fixed_input_response_matches_explicit_rank_one_maps():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(6, 8)).astype(np.float32)
    left, values, right = np.linalg.svd(matrix, full_matrices=False)
    inputs = rng.normal(size=(4, 8))
    result = direction_response(inputs, left[:, :3], values[:3], right[:3])
    for index in range(3):
        direction = np.outer(left[:, index] * values[index], right[index])
        expected = np.sqrt(np.square(inputs @ direction.T).mean(axis=1))
        np.testing.assert_allclose(np.array(result["response_rms"])[:, index], expected, rtol=1e-6)


def test_random_control_is_deterministic_rank_and_norm_matched():
    delta = np.arange(24, dtype=np.float32).reshape(4, 6)
    first = make_direction(delta, rank=2, direction_index=1, seed=42)
    second = make_direction(delta, rank=2, direction_index=1, seed=42)
    direction, random = first[3:5]
    assert np.linalg.matrix_rank(direction) == 1
    assert np.linalg.matrix_rank(random) == 1
    assert np.linalg.norm(direction) == pytest.approx(np.linalg.norm(random), rel=1e-6)
    np.testing.assert_array_equal(random, second[4])
    assert first[-1]["approximate"]


def test_finite_difference_taylor_check_for_quadratic():
    plan = validate_protocol(protocol())
    scores = {}
    # m(alpha)=3+2alpha+4alpha². Only directional arms use this response.
    for name, _, edit, alpha in confirmation_arms(plan):
        scores[name] = 3 + 2 * alpha + 4 * alpha**2 if edit == "direction" else 3
    result = central_sensitivity(scores, plan["epsilon"], plan["dose"])
    assert result["slope"] == pytest.approx(2)
    assert result["half_step_slope"] == pytest.approx(2)
    assert result["curvature"] == pytest.approx(8)
    assert result["predicted_dose_effect"] == pytest.approx(1)
    assert result["observed_dose_effect"] == pytest.approx(2)
    assert result["prediction_error"] == pytest.approx(1)
    assert result["noop_error"] == 0


def test_finite_difference_does_not_hide_quantized_noop():
    scores = {name: 3.0 for name, *_ in confirmation_arms(protocol())}
    result = central_sensitivity(scores, 0.1, 0.5)
    assert result["slope"] == result["curvature"] == 0


def test_confirmation_plan_has_two_backgrounds_and_independent_controls():
    arms = {name: (background, edit, alpha) for name, background, edit, alpha in confirmation_arms(protocol())}
    assert len(arms) == 12
    assert arms["matrix_transplant"] == ("base", "full_delta", 1)
    assert arms["matrix_rollback"] == ("candidate", "full_delta", -1)
    assert arms["random_control"] == ("base", "random", 0.5)
    assert arms["candidate_remove"] == ("candidate", "direction", -0.5)


def test_small_case_bootstrap_is_descriptive_and_deterministic():
    result = paired_summary([1, 2, 3])
    assert result == paired_summary([1, 2, 3])
    assert result["mean"] == 2
    assert result["bootstrap_95"][0] <= 2 <= result["bootstrap_95"][1]
    assert paired_summary([1])["bootstrap_95"] is None
    assert "exploratory" in result["caution"]


def test_protocol_store_freezes_plans_and_retains_negative_notes(tmp_path):
    store = StudyStore(tmp_path)
    study = store.create(protocol())
    with pytest.raises(ValueError, match="Complete discovery"):
        store.begin_run(study["id"], "test-run", "confirmation")
    store.begin_run(study["id"], "discovery-run", "discovery")
    store.update_run(study["id"], "discovery-run", status="done", report="fixture.json")
    store.begin_run(study["id"], "confirmation-run", "confirmation")
    store.update_run(study["id"], "confirmation-run", status="error", message="fixture failure")
    store.add_note(study["id"], "discovery-run", "No convincing evidence; keep this negative observation.")
    record = store.read(study["id"])
    assert len(record["runs"]) == 2
    assert record["runs"][1]["status"] == "error"
    assert record["notes"][0]["evidence_level"] == "researcher_hypothesis_not_certified"
    assert record["protocol_sha256"] == study["protocol_sha256"]


def test_interrupted_runs_are_not_reported_as_completed(tmp_path):
    store = StudyStore(tmp_path)
    study = store.create(protocol())
    store.begin_run(study["id"], "run", "discovery")
    store.update_run(study["id"], "run", status="running")
    store.recover_interrupted()
    record = store.read(study["id"])
    assert record["runs"][0]["status"] == "interrupted"
    with pytest.raises(ValueError, match="completed"):
        store.add_note(study["id"], "run", "Unfinished, no interpretation")


def test_protocol_tampering_is_detected(tmp_path):
    store = StudyStore(tmp_path)
    study = store.create(protocol())
    tampered = copy.deepcopy(study)
    tampered["protocol"]["direction"] = 2
    (tmp_path / (study["id"] + ".json")).write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="hash"):
        store.read(study["id"])
    assert store.list() == []


def test_store_paths_are_closed(tmp_path):
    store = StudyStore(tmp_path)
    with pytest.raises(ValueError, match="identifier"):
        store.read("../outside")


class FakeTokenizer:
    def encode(self, text, add_special_tokens=True):
        from types import SimpleNamespace
        return SimpleNamespace(ids=[ord(char) for char in text], tokens=list(text))


def test_target_alternatives_are_validated_before_inference():
    cases = validate_protocol(protocol())["cases"]
    prepared = tokenize_cases(FakeTokenizer(), cases)
    assert prepared[0]["target_id"] == ord("x")
    cases[0]["target"] = "xy"
    with pytest.raises(ValueError, match="exactly one"):
        tokenize_cases(FakeTokenizer(), cases)


def test_long_prompts_are_not_silently_truncated():
    cases = validate_protocol(protocol())["cases"]
    cases[0]["prompt"] = "a" * 49
    with pytest.raises(ValueError, match="no truncation"):
        tokenize_cases(FakeTokenizer(), cases)


@pytest.fixture
def study_lab(tmp_path):
    import struct
    from scripts.weight_lab import Lab

    name = protocol()["tensor"]
    for role, value in [("base", 1), ("candidate", 2)]:
        directory = tmp_path / "models" / role
        directory.mkdir(parents=True)
        payload = np.full((4, 4), value, dtype="<f4").tobytes()
        header = json.dumps({name: {
            "dtype": "F32", "shape": [4, 4], "data_offsets": [0, len(payload)],
        }}).encode()
        (directory / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + payload)
    instance = Lab(tmp_path)
    yield instance
    instance.executor.shutdown(wait=True)


def test_study_submission_requires_consent_and_completed_discovery(study_lab):
    study = study_lab.create_study(protocol())
    request = {"action": "study", "study_id": study["id"], "phase": "confirmation"}
    with pytest.raises(ValueError, match="Confirm CPU"):
        study_lab.submit(request)
    with pytest.raises(ValueError, match="Complete discovery"):
        study_lab.submit(dict(request, confirm_study=True))
    assert study_lab.jobs == {}


def test_incomplete_worker_result_cannot_be_recorded_as_evidence(study_lab, monkeypatch):
    study = study_lab.create_study(protocol())
    monkeypatch.setattr(study_lab, "run_worker", lambda *_: {"complete": False})
    identifier = study_lab.submit({
        "action": "study", "study_id": study["id"], "phase": "discovery", "confirm_study": True,
    })
    study_lab.executor.shutdown(wait=True)
    assert study_lab.job(identifier)["status"] == "error"
    assert study_lab.studies.read(study["id"])["runs"][0]["status"] == "error"
    assert not (study_lab.output / (identifier + ".json")).exists()


def test_completed_study_report_has_verified_download_hash(study_lab, monkeypatch):
    from scripts.weight_lab import sha256_file

    study = study_lab.create_study(protocol())
    monkeypatch.setattr(study_lab, "run_worker", lambda *_: {
        "complete": True, "evidence_class": "measured_direction_study",
        "protocol_sha256": study["protocol_sha256"], "provenance": {},
    })
    identifier = study_lab.submit({
        "action": "study", "study_id": study["id"], "phase": "discovery", "confirm_study": True,
    })
    study_lab.executor.shutdown(wait=True)
    run = study_lab.studies.read(study["id"])["runs"][0]
    assert run["status"] == "done"
    assert run["report_sha256"] == sha256_file(study_lab.output / run["report"])
    assert study_lab.job(identifier)["result"]["complete"]
    assert study_lab.study_report(study["id"], identifier)["result"]["complete"]
    (study_lab.output / run["report"]).write_text("{}")
    with pytest.raises(ValueError, match="hash"):
        study_lab.study_report(study["id"], identifier)


def test_cancellation_is_limited_to_isolated_workers(study_lab):
    study_lab.jobs["inspect"] = {"action": "inspect", "status": "running"}
    with pytest.raises(ValueError, match="Only isolated"):
        study_lab.cancel_job("inspect")
    study_lab.jobs["study"] = {"action": "study", "status": "queued"}
    study_lab.cancel_job("study")
    assert "study" in study_lab.cancelled
    assert study_lab.jobs["study"]["message"] == "Cancellation requested"


def test_cancelled_worker_keeps_incomplete_run_in_history(study_lab, monkeypatch):
    from concurrent.futures import CancelledError

    study = study_lab.create_study(protocol())

    def cancelled_worker(*_):
        raise CancelledError("Stopped by software fixture")

    monkeypatch.setattr(study_lab, "run_worker", cancelled_worker)
    identifier = study_lab.submit({
        "action": "study", "study_id": study["id"], "phase": "discovery", "confirm_study": True,
    })
    study_lab.executor.shutdown(wait=True)
    assert study_lab.job(identifier)["status"] == "cancelled"
    assert study_lab.studies.read(study["id"])["runs"][0]["status"] == "cancelled"
    assert not (study_lab.output / (identifier + ".json")).exists()
