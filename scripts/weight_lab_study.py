"""CPU-only delta-direction studies with explicit scores and immutable protocols."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from scripts.weight_lab import Checkpoint, spectrum
from scripts.weight_lab_directions import (
    OUTPUT_MATRIX, RESULT_SCHEMA, central_sensitivity, confirmation_arms,
    content_hash, direction_response, paired_summary, validate_protocol,
)
from scripts.weight_lab_trace import (
    PREFIX, backbone_config, emit, file_hash, load_implementation, streamed_forward,
)


def tokenize_cases(tokenizer, cases):
    prepared = []
    for case in cases:
        ids = tokenizer.encode(case["prompt"]).ids
        if not 1 <= len(ids) <= 48:
            raise ValueError(f'{case["id"]}: prompt must contain 1 to 48 tokens; no truncation is applied')
        alternatives = []
        for key in ("target", "foil"):
            tokens = tokenizer.encode(case[key], add_special_tokens=False).ids
            if len(tokens) != 1:
                raise ValueError(f'{case["id"]}: {key} must tokenize to exactly one token; got {len(tokens)}')
            alternatives.append(tokens[0])
        if alternatives[0] == alternatives[1]:
            raise ValueError(f'{case["id"]}: target and alternative map to the same token')
        prepared.append(dict(case, token_ids=ids, token_pieces=tokenizer.encode(case["prompt"]).tokens,
                             target_id=alternatives[0], foil_id=alternatives[1]))
    return prepared


def output_score(torch, tensors, final, target_id, foil_id):
    """Score the tied output head in FP32, without allocating all logits at once."""
    hidden = torch.from_numpy(final[-1]).float()
    embedding = tensors.get_tensor(PREFIX + "embed_tokens.weight")
    maximum = torch.tensor(float("-inf"))
    selected = {}
    for start in range(0, embedding.shape[0], 4096):
        logits = embedding[start:start + 4096].float() @ hidden
        maximum = torch.logaddexp(maximum, torch.logsumexp(logits, dim=0))
        for token_id in (target_id, foil_id):
            if start <= token_id < start + len(logits):
                selected[token_id] = float(logits[token_id - start])
    target, foil = selected[target_id], selected[foil_id]
    if not np.isfinite([target, foil, float(maximum)]).all():
        raise ValueError("Output scoring produced non-finite values")
    return {
        "margin": target - foil,
        "target_logit": target,
        "foil_logit": foil,
        "target_logprob": target - float(maximum),
        "foil_logprob": foil - float(maximum),
    }


def make_direction(delta, rank, direction_index, seed):
    left, values, right, details = spectrum(delta, rank, seed)
    if direction_index > len(values):
        raise ValueError("Selected direction is outside the matrix rank")
    for index in range(len(values)):
        pivot = np.argmax(np.abs(left[:, index]))
        if left[pivot, index] < 0:
            left[:, index] *= -1
            right[index] *= -1
    index = direction_index - 1
    direction = np.outer(left[:, index] * values[index], right[index]).astype(np.float32)
    norm = float(np.linalg.norm(direction.astype(np.float64)))
    if norm == 0:
        raise ValueError("Selected singular direction has zero norm")
    rng = np.random.default_rng(seed)
    random_left = rng.standard_normal(delta.shape[0]).astype(np.float32)
    random_right = rng.standard_normal(delta.shape[1]).astype(np.float32)
    random_direction = np.outer(random_left, random_right)
    random_direction *= norm / float(np.linalg.norm(random_direction.astype(np.float64)))
    return left, values, right, direction, random_direction, details


def module_observer(torch, layer_index, module_name, base_weight, candidate_weight, factors,
                    measurements, edit=None, alpha=0, realized=None, replacement=None):
    """Hook one output projection; keep every other computation unchanged."""
    def prepare(index, layer):
        if index != layer_index:
            return []
        module = layer.get_submodule(module_name)
        original = module.weight.detach().float()
        if edit is not None:
            update = torch.from_numpy(edit)
            # Full matrix swaps must restore exact source values, not subtract
            # a rounded FP32 delta that can lose small reference entries.
            edited = (torch.from_numpy(replacement) if replacement is not None
                      else original + alpha * update).to(module.weight.dtype)
            if not torch.isfinite(edited).all():
                raise ValueError("Edit overflows the checkpoint storage dtype")
            actual = edited.float() - original
            if realized is not None:
                realized.update(
                    delta_l2=float(torch.linalg.vector_norm(actual.double())),
                    changed_elements=int(torch.count_nonzero(actual)),
                    dtype=str(edited.dtype),
                )
            module.weight = torch.nn.Parameter(edited, requires_grad=False)
        if measurements is None:
            return []
        normalization = layer.post_ffn_norm if module_name == "feed_forward.w2" else layer.post_operator_norm

        def capture(_module, inputs, _output):
            hidden = inputs[0].detach()
            values = hidden.float().cpu().numpy()[0]
            left, singular, right = factors
            response = direction_response(values, left, singular, right)
            base = torch.nn.functional.linear(hidden, torch.from_numpy(base_weight).to(hidden.dtype))
            candidate = torch.nn.functional.linear(hidden, torch.from_numpy(candidate_weight).to(hidden.dtype))
            before = (candidate.float() - base.float()).cpu().numpy()[0]
            after = (normalization(candidate).float() - normalization(base).float()).cpu().numpy()[0]
            measurements.update(
                response,
                input_rms=np.sqrt(np.square(values.astype(np.float64)).mean(axis=1)).tolist(),
                full_delta_pre_norm_rms=np.sqrt(np.square(before.astype(np.float64)).mean(axis=1)).tolist(),
                full_delta_post_norm_rms=np.sqrt(np.square(after.astype(np.float64)).mean(axis=1)).tolist(),
                input_shape=list(values.shape),
            )
        return [module.register_forward_hook(capture)]
    return prepare


def run_study(request, root, output_path, progress=emit):
    """Run only the requested stage; never evaluate confirmation prompts during discovery."""
    root = Path(root).resolve()
    protocol = validate_protocol(request["protocol"])
    phase = request.get("phase")
    if phase not in {"discovery", "confirmation"}:
        raise ValueError("Stage must be discovery or confirmation")
    models = {}
    signatures = {}
    for role in ("base", "candidate"):
        model_id = protocol[role]
        directory = root / "models" / model_id
        if directory.parent != root / "models" or not directory.resolve().is_relative_to((root / "models").resolve()):
            raise ValueError("Unknown local checkpoint")
        models[role] = Checkpoint(directory)
        signatures[role] = models[role].signature
    name = protocol["tensor"]
    base = models["base"].matrix(name)
    candidate = models["candidate"].matrix(name)
    if base.shape != candidate.shape or models["base"].tensors[name]["dtype"] != models["candidate"].tensors[name]["dtype"]:
        raise ValueError("Selected matrix shape or dtype differs")
    delta = candidate - base
    if not np.any(delta):
        raise ValueError("The selected matrix is identical; choose a nonzero edit")
    progress(0.01, "Extracting a deterministic approximate delta SVD")
    left, singular, right, direction, random_direction, spectrum_details = make_direction(
        delta, protocol["rank"], protocol["direction"], protocol["seed"],
    )
    configuration = {}
    for role, checkpoint in models.items():
        config = json.loads((checkpoint.directory / "config.json").read_text(encoding="utf-8"))["text_config"]
        configuration[role] = config
    if backbone_config(configuration["base"]) != backbone_config(configuration["candidate"]):
        raise ValueError("Base and candidate mathematical configurations differ")
    progress(0.03, "Loading offline CPU libraries; original weights stay read-only")
    code_dir = root / "models/LFM3-Omni-2B-HF"
    torch, implementation, transformers_version = load_implementation(code_dir)
    from safetensors import safe_open
    from tokenizers import Tokenizer

    tokenizer_path = models["base"].directory / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    # Validate all cases before any inference, but only run the stage's examples.
    cases = tokenize_cases(tokenizer, protocol["cases"])
    cases = [case for case in cases if (case["split"] == "discovery") == (phase == "discovery")]
    config = implementation.Lfm3Config(**configuration["base"])
    config._attn_implementation = "eager"
    config.use_cache = False
    if config.num_hidden_layers != 24 or not config.use_sandwich_norm:
        raise ValueError("Direction studies currently require the 24-layer sandwich-normalized LFM3")
    match = OUTPUT_MATRIX.fullmatch(name)
    layer_index, module_name = int(match[1]), match[2]
    arms = confirmation_arms(protocol) if phase == "confirmation" else [
        ("base", "base", None, 0), ("candidate", "candidate", None, 0),
    ]
    report = {
        "schema": RESULT_SCHEMA,
        "evidence_class": "measured_direction_study",
        "phase": phase,
        "protocol_sha256": content_hash(protocol),
        "protocol": protocol,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "score": "Raw-text next-token target logit minus foil logit; higher favors the declared target",
        "precision": "Native storage-dtype backbone and edited matrix, FP32 tied output-head scoring",
        "spectrum": spectrum_details,
        "direction": protocol["direction"],
        "direction_l2": float(np.linalg.norm(direction.astype(np.float64))),
        "random_l2": float(np.linalg.norm(random_direction.astype(np.float64))),
        "random_rank": 1,
        "rows": [],
        "complete": False,
        "provenance": {
            "checkpoints": {},
            "tokenizer_sha256": file_hash(tokenizer_path),
            "dataset_sha256": content_hash(protocol["cases"]),
            "config_sha256": content_hash(backbone_config(configuration["base"])),
            "torch_version": torch.__version__,
            "transformers_version": transformers_version,
            "seed": protocol["seed"],
            "implementation_sha256": {
                path: file_hash(code_dir / path)
                for path in ("modeling_lfm3.py", "configuration_lfm3.py", "lfm3_conv.py")
            },
            "worker_sha256": file_hash(Path(__file__)),
            "math_sha256": file_hash(Path(__file__).with_name("weight_lab_directions.py")),
            "trace_adapter_sha256": file_hash(Path(__file__).with_name("weight_lab_trace.py")),
            "weight_reader_sha256": file_hash(Path(__file__).with_name("weight_lab.py")),
        },
        "limitation": (
            "Exploratory single-matrix, rank-one studies on user-selected raw-text cases. "
            "Finite differences are not autograd Taylor/Fisher scores. SVD energy is not semantic importance. "
            "Directions are applied by materializing and rounding only the selected matrix in RAM. "
            "Full-matrix transplant/rollback copy the exact source matrix rather than subtracting a rounded delta. "
            "No checkpoint is exported, no audio or generation is evaluated, and no model improvement is certified."
        ),
    }
    for role, checkpoint in models.items():
        progress(0.05, f"Hashing the {role} checkpoint")
        report["provenance"]["checkpoints"][role] = {
            "model": checkpoint.directory.name,
            "model_sha256": file_hash(checkpoint.path),
            "matrix_sha256": checkpoint.digest(name),
        }
    expected = request.get("expected_provenance")
    if expected and expected != report["provenance"]:
        raise ValueError("Inputs, implementation, or environment differ from the earlier stage; create a new study")
    start = time.monotonic()
    total_forwards = len(cases) * len(arms)
    completed = 0
    edits = {"direction": direction, "random": random_direction, "full_delta": delta}
    with torch.inference_mode():
        for case in cases:
            row = {"case": case, "scores": {}, "inputs": {}, "realized_edits": {}}
            for arm, background, edit_name, alpha in arms:
                progress(0.1 + 0.85 * completed / total_forwards,
                         f'{case["id"]} ({case["split"]}): {arm}, forward {completed + 1}/{total_forwards}')
                measurements = {} if arm in {"base", "candidate"} else None
                realized = {}
                prepare = module_observer(
                    torch, layer_index, module_name, base, candidate, (left, singular, right),
                    measurements, edits.get(edit_name), alpha, realized,
                    replacement=(candidate if arm == "matrix_transplant" else base)
                    if edit_name == "full_delta" else None,
                )
                with safe_open(models[background].path, framework="pt", device="cpu") as tensors:
                    _, _, final = streamed_forward(
                        torch, implementation, config, tensors, case["token_ids"],
                        prepare_layer=prepare, record_activations=False,
                    )
                    row["scores"][arm] = output_score(torch, tensors, final, case["target_id"], case["foil_id"])
                if measurements is not None:
                    row["inputs"][background] = measurements
                if edit_name:
                    row["realized_edits"][arm] = realized
                completed += 1
            if phase == "confirmation":
                margins = {arm: score["margin"] for arm, score in row["scores"].items()}
                row["sensitivity"] = central_sensitivity(margins, protocol["epsilon"], protocol["dose"])
            report["rows"].append(row)
            report["completed_forwards"] = completed
            report["elapsed_s"] = time.monotonic() - start
            Path(str(output_path) + ".partial.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    for role, checkpoint in models.items():
        checkpoint.assert_unchanged()
        if checkpoint.signature != signatures[role]:
            raise ValueError("A source checkpoint changed during the study")
    if phase == "confirmation":
        report["summary"] = {}
        for split in ("confirmation", "control"):
            rows = [row for row in report["rows"] if row["case"]["split"] == split]
            report["summary"][split] = {
                key: paired_summary([row["sensitivity"][key] for row in rows], protocol["seed"])
                for key in rows[0]["sensitivity"]
            }
    report["complete"] = True
    report["completed_forwards"] = completed
    report["elapsed_s"] = time.monotonic() - start
    return report


def self_test(root):
    """Compare intervention paths against full-model execution on tiny BF16 weights."""
    import tempfile

    torch, implementation, _ = load_implementation(Path(root) / "models/LFM3-Omni-2B-HF")
    from safetensors import safe_open
    from safetensors.torch import save_file

    config = implementation.Lfm3Config(
        hidden_size=16, intermediate_size=32, vocab_size=64,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, layer_types=["conv", "full_attention", "sliding_attention"],
        pad_token_id=0, bos_token_id=1, eos_token_id=2, use_cache=False,
    )
    config._attn_implementation = "eager"
    model = implementation.Lfm3Model(config).eval()
    # Round stored parameters, not the implementation's nonpersistent FP32 RoPE buffers.
    for parameter in model.parameters():
        parameter.data = parameter.data.to(torch.bfloat16)
    ids = [1, 5, 9, 3]
    with torch.inference_mode(), tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.safetensors"
        save_file({PREFIX + name: value.contiguous() for name, value in model.state_dict().items()}, path)
        original_hash = file_hash(path)
        expected_base = model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0].float().numpy()
        for layer_index, module_name in [
            (0, "conv.out_proj"), (1, "self_attn.o_proj"), (2, "feed_forward.w2"),
        ]:
            module = model.layers[layer_index].get_submodule(module_name)
            base_tensor = module.weight.detach().clone()
            base = base_tensor.float().numpy()
            delta = np.random.default_rng(42).normal(0, 0.01, size=base.shape).astype(np.float32)
            candidate_tensor = (base_tensor.float() + torch.from_numpy(delta)).to(torch.bfloat16)
            candidate = candidate_tensor.float().numpy()
            delta = candidate - base
            left, singular, right, *_ = make_direction(delta, 2, 1, 42)
            measurements = {}
            realized = {}
            prepare = module_observer(
                torch, layer_index, module_name, base, candidate, (left, singular, right),
                measurements, edit=delta, alpha=1, realized=realized,
            )
            with safe_open(path, framework="pt", device="cpu") as weights:
                _, _, transplanted = streamed_forward(
                    torch, implementation, config, weights, ids,
                    prepare_layer=prepare, record_activations=False,
                )
            module.weight = torch.nn.Parameter(candidate_tensor, requires_grad=False)
            expected_candidate = model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0].float().numpy()
            np.testing.assert_allclose(transplanted, expected_candidate, atol=1e-6, rtol=1e-5)
            module.weight = torch.nn.Parameter(base_tensor, requires_grad=False)
            noop = module_observer(
                torch, layer_index, module_name, base, candidate, (left, singular, right),
                None, edit=delta, alpha=0,
            )
            with safe_open(path, framework="pt", device="cpu") as weights:
                _, _, actual_noop = streamed_forward(
                    torch, implementation, config, weights, ids,
                    prepare_layer=noop, record_activations=False,
                )
                score = output_score(torch, weights, actual_noop, 10, 11)
                direct_logits = weights.get_tensor(PREFIX + "embed_tokens.weight").float() @ torch.from_numpy(actual_noop[-1])
                assert abs(score["margin"] - float(direct_logits[10] - direct_logits[11])) < 1e-6
            np.testing.assert_array_equal(actual_noop, expected_base)
            assert measurements["input_shape"] == [len(ids), base.shape[1]]
            assert realized["changed_elements"] > 0
            assert file_hash(path) == original_hash
        # Regression: subtraction of a float32 delta can erase tiny base entries.
        # Exact swaps must copy reference values even for extreme dynamic ranges.
        base = np.full((16, 32), 1e-20, dtype=np.float32)
        candidate = np.ones_like(base)
        layer = model.layers[2]
        layer.feed_forward.w2.weight = torch.nn.Parameter(torch.from_numpy(candidate).to(torch.bfloat16))
        restore = module_observer(
            torch, 2, "feed_forward.w2", base, candidate, None, None,
            edit=candidate - base, alpha=-1, replacement=base,
        )
        restore(2, layer)
        np.testing.assert_array_equal(
            layer.feed_forward.w2.weight.detach().float().numpy(),
            torch.from_numpy(base).to(torch.bfloat16).float().numpy(),
        )
    print("PASS: BF16 output edits match full-model transplants; no-op, input hooks, tied-head scores, and source integrity verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--request", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(args.root)
        return
    if not args.request or not args.output:
        parser.error("--request and --output are required")
    request = json.loads(args.request.read_text(encoding="utf-8"))
    result = run_study(request, args.root, args.output)
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    emit(1, "Direction study stage complete; no weight files modified")


if __name__ == "__main__":
    main()
