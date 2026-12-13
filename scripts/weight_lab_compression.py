"""Read-only parameter accounting and full weight spectra; no model execution."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

from scripts.weight_lab import Checkpoint, execution_provenance, sha256_file

import numpy as np

SAMPLES = [
    "model.language_model.layers.0.feed_forward.w2.weight",
    "model.language_model.layers.12.feed_forward.w1.weight",
    "model.language_model.layers.12.feed_forward.w2.weight",
    "model.language_model.layers.12.feed_forward.w3.weight",
    "model.language_model.layers.23.feed_forward.w2.weight",
    "model.language_model.layers.0.conv.in_proj.weight",
    "model.language_model.layers.2.self_attn.o_proj.weight",
]


def parameter_budget(inventory, codec_parameters=0, target=500_000_000):
    groups = Counter()
    for row in inventory:
        groups[row["component"]] += row["parameters"]
    total = sum(groups.values())
    fixed = total - groups["backbone"]
    voice_fixed = fixed - groups["vision encoder"] - groups["vision projector"]
    return {
        "components": dict(groups),
        "main_parameters": total,
        "codec_parameters": codec_parameters,
        "complete_parameters": total + codec_parameters,
        "target_parameters": target,
        "fixed_main_without_backbone": fixed,
        "fixed_complete_without_backbone": fixed + codec_parameters,
        "voice_only_fixed_with_codec": voice_fixed + codec_parameters,
        "text_only_parameters": groups["backbone"] + groups["embeddings"],
        "text_only_backbone_budget_at_target": target - groups["embeddings"],
        "main_backbone_budget_at_target": target - fixed,
        "parameter_reduction_required": 1 - target / total,
    }


def full_spectrum(matrix):
    """Compute every singular value via the smaller FP64 uncentered Gram matrix."""
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Spectrum needs a finite two-dimensional matrix")
    gram = values @ values.T if values.shape[0] <= values.shape[1] else values.T @ values
    eigenvalues = np.linalg.eigvalsh(gram)[::-1]
    tolerance = max(float(eigenvalues[0]), 1.0) * 1e-10
    if float(eigenvalues[-1]) < -tolerance:
        raise ValueError("Gram matrix has unexpectedly negative eigenvalues")
    energy = np.maximum(eigenvalues, 0)
    total = float(np.square(values).sum())
    if total == 0:
        raise ValueError("A zero matrix has no energy spectrum")
    return np.sqrt(energy), np.cumsum(energy) / total


def matrix_report(matrix):
    singular, cumulative = full_spectrum(matrix)
    rows, columns = matrix.shape
    original = rows * columns
    budgets = []
    for fraction in (0.5, 0.25, 0.1622):
        rank = min(len(singular), max(1, math.floor(original * fraction / (rows + columns))))
        retained = float(cumulative[rank - 1])
        budgets.append({
            "requested_parameter_fraction": fraction,
            "rank": rank,
            "factor_parameters": rank * (rows + columns),
            "actual_parameter_fraction": rank * (rows + columns) / original,
            "retained_frobenius_energy": retained,
            "relative_frobenius_error": math.sqrt(max(0, 1 - retained)),
        })
    return {
        "shape": list(matrix.shape),
        "original_parameters": original,
        "singular_values": singular.tolist(),
        "ranks_for_energy": {
            str(threshold): int(np.searchsorted(cumulative, threshold) + 1)
            for threshold in (0.5, 0.9, 0.95, 0.99)
        },
        "budgets": budgets,
    }


def run(root, output):
    root, output = Path(root), Path(output)
    checkpoint = Checkpoint(root / "models/LFM3-Omni-2B-HF")
    codec = Checkpoint(checkpoint.directory / "audio_tokenizer")
    inventory = checkpoint.inventory()
    start = time.monotonic()
    report = {
        "schema": "turnwave.compression_feasibility.v1",
        "evidence_class": "weight_geometry_not_model_quality",
        "method": "All singular values from the smaller uncentered FP64 Gram matrix; no centered PCA",
        "selection": "Fixed early/middle/late MLP output matrices, middle gated-MLP inputs, and two operator projections",
        "seed": None,
        "model_sha256": sha256_file(checkpoint.path),
        "codec_sha256": sha256_file(codec.path),
        "provenance": execution_provenance(root),
        "numpy_version": np.__version__,
        "script_sha256": sha256_file(Path(__file__)),
        "budget": parameter_budget(inventory, sum(row["parameters"] for row in codec.inventory())),
        "matrices": [],
        "complete": False,
        "limitations": [
            "No inference, calibration activations, gradients, pruning, recovery training, or weight changes.",
            "Seven selected spectra do not estimate a model-wide loss or quality-retention curve.",
            "Frobenius energy is not behavioral accuracy; spectral errors are weight reconstruction errors.",
            "Factor counts assume execution as two low-rank linear maps, not reconstruction into the original dense matrix.",
            "A factorized architecture needs explicit runtime/converter support; current dense checkpoints do not shrink automatically.",
            "Protected-component parameter floors assume those components remain bit-identical under the current research gate.",
            "Quantization changes bits per weight, not parameter count. Runtime memory also includes caches and activations.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(SAMPLES):
        print(f"{index + 1}/{len(SAMPLES)}: {name}", flush=True)
        matrix_start = time.monotonic()
        result = matrix_report(checkpoint.matrix(name))
        result.update(tensor=name, tensor_sha256=checkpoint.digest(name),
                      elapsed_s=time.monotonic() - matrix_start)
        report["matrices"].append(result)
        report["elapsed_s"] = time.monotonic() - start
        output.with_suffix(".partial.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    checkpoint.assert_unchanged()
    codec.assert_unchanged()
    report["source_integrity"] = "Sources opened read-only; file signatures unchanged"
    report["complete"] = True
    report["elapsed_s"] = time.monotonic() - start
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Completed {len(SAMPLES)} spectra in {report['elapsed_s']:.1f}s; no weights changed.", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("outputs/maintenance/compression-feasibility-2026-11-18.json"))
    args = parser.parse_args()
    run(args.root, args.output)
