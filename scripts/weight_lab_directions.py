"""Small, testable mathematics and protocol rules for weight-direction studies."""
from __future__ import annotations

import hashlib
import json
import math
import re

import numpy as np

STUDY_SCHEMA = "turnwave.direction_study.v1"
RESULT_SCHEMA = "turnwave.direction_result.v1"
OUTPUT_MATRIX = re.compile(
    r"^model\.language_model\.layers\.(\d+)\."
    r"(feed_forward\.w2|self_attn\.o_proj|conv\.out_proj)\.weight$"
)


def content_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_protocol(value):
    """Return a normalized, bounded protocol; never guess scientific labels."""
    if not isinstance(value, dict):
        raise ValueError("Study protocol must be an object")
    result = {"schema": STUDY_SCHEMA}
    for key, maximum in [("title", 120), ("hypothesis", 1200), ("base", 120), ("candidate", 120), ("tensor", 240)]:
        text = value.get(key)
        if not isinstance(text, str) or not text.strip() or len(text) > maximum:
            raise ValueError(f"{key} must contain 1 to {maximum} characters")
        result[key] = text.strip()
    match = OUTPUT_MATRIX.fullmatch(result["tensor"])
    if not match or not 0 <= int(match[1]) < 24:
        raise ValueError("Choose a backbone w2, attention o_proj, or convolution out_proj matrix")
    if result["base"] == result["candidate"]:
        raise ValueError("Reference and candidate must differ")
    for key, default, low, high in [("rank", 4, 1, 8), ("direction", 1, 1, 8), ("seed", 42, 0, 2**32 - 1)]:
        number = value.get(key, default)
        if type(number) is not int or not low <= number <= high:
            raise ValueError(f"{key} must be an integer from {low} to {high}")
        result[key] = number
    if result["direction"] > result["rank"]:
        raise ValueError("Selected direction exceeds the extracted rank")
    for key, default, low, high in [("epsilon", 0.1, 0.02, 0.25), ("dose", 0.5, 0.1, 1.0)]:
        number = value.get(key, default)
        if type(number) not in (int, float) or not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f"{key} must be finite and between {low} and {high}")
        result[key] = float(number)
    cases = value.get("cases")
    if not isinstance(cases, list) or not 4 <= len(cases) <= 8:
        raise ValueError("Provide 4 to 8 cases: discovery, at least two confirmation, and control")
    result["cases"] = []
    seen = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or case.get("split") not in {"discovery", "confirmation", "control"}:
            raise ValueError(f"Case {index + 1} needs a valid split")
        entry = {"id": f"case-{index + 1}", "split": case["split"]}
        for key, maximum in [("prompt", 800), ("target", 80), ("foil", 80)]:
            text = case.get(key)
            if not isinstance(text, str) or not text.strip() or len(text) > maximum:
                raise ValueError(f"Case {index + 1}: {key} is missing or too long")
            entry[key] = text  # Leading spaces in token alternatives are meaningful.
        if entry["target"] == entry["foil"]:
            raise ValueError("Target and alternative must differ")
        if entry["prompt"] in seen:
            raise ValueError("Do not reuse prompts across study splits")
        seen.add(entry["prompt"])
        result["cases"].append(entry)
    counts = {split: sum(case["split"] == split for case in result["cases"])
              for split in ("discovery", "confirmation", "control")}
    if counts["discovery"] < 1 or counts["confirmation"] < 2 or counts["control"] < 1:
        raise ValueError("Need one discovery, two confirmation, and one control case")
    result["objective"] = "next_token_logit_margin"
    result["scope"] = "raw_text_single_token_alternatives"
    return result


def direction_response(inputs, left_vectors, singular_values, right_vectors):
    """Exact rank-1 response for the supplied factors and fixed module inputs."""
    coefficients = inputs.astype(np.float64) @ right_vectors.astype(np.float64).T
    coefficients *= singular_values
    norms = np.linalg.norm(left_vectors.astype(np.float64), axis=0)
    response_rms = np.abs(coefficients) * norms / math.sqrt(left_vectors.shape[0])
    return {
        "coefficients": coefficients.tolist(),
        "response_rms": response_rms.tolist(),
        "mean_response_rms": np.sqrt(np.square(response_rms).mean(axis=0)).tolist(),
    }


def central_sensitivity(scores, epsilon, dose):
    """Finite-difference Taylor estimate, with a half-step numerical check."""
    slope = (scores["plus_epsilon"] - scores["minus_epsilon"]) / (2 * epsilon)
    half_slope = (scores["plus_half"] - scores["minus_half"]) / epsilon
    curvature = (scores["plus_epsilon"] - 2 * scores["base"] + scores["minus_epsilon"]) / epsilon**2
    observed = scores["direction_dose"] - scores["base"]
    predicted = dose * slope
    return {
        "slope": slope,
        "half_step_slope": half_slope,
        "step_disagreement": abs(slope - half_slope),
        "curvature": curvature,
        "predicted_dose_effect": predicted,
        "observed_dose_effect": observed,
        "prediction_error": observed - predicted,
        "noop_error": scores["noop"] - scores["base"],
        "random_effect": scores["random_control"] - scores["base"],
        "transplant_effect": scores["matrix_transplant"] - scores["base"],
        "rollback_effect": scores["matrix_rollback"] - scores["candidate"],
        "candidate_direction_removal": scores["candidate_remove"] - scores["candidate"],
    }


def paired_summary(values, seed=42):
    """Descriptive mean and paired-case bootstrap interval; never declare success."""
    data = np.asarray(values, dtype=np.float64)
    if not data.size or not np.isfinite(data).all():
        raise ValueError("Summary needs finite observations")
    interval = None
    if len(data) >= 2:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, len(data), size=(2000, len(data)))
        means = data[indices].mean(axis=1)
        interval = np.quantile(means, [0.025, 0.975]).tolist()
    return {"n": len(data), "mean": float(data.mean()), "bootstrap_95": interval,
            "caution": "Small user-selected samples are exploratory; this interval is not a generalization guarantee."}


def confirmation_arms(protocol):
    epsilon, dose = protocol["epsilon"], protocol["dose"]
    return [
        ("base", "base", None, 0),
        ("noop", "base", "direction", 0),
        ("minus_epsilon", "base", "direction", -epsilon),
        ("plus_epsilon", "base", "direction", epsilon),
        ("minus_half", "base", "direction", -epsilon / 2),
        ("plus_half", "base", "direction", epsilon / 2),
        ("direction_dose", "base", "direction", dose),
        ("random_control", "base", "random", dose),
        ("candidate", "candidate", None, 0),
        ("candidate_remove", "candidate", "direction", -dose),
        ("matrix_transplant", "base", "full_delta", 1),
        ("matrix_rollback", "candidate", "full_delta", -1),
    ]
