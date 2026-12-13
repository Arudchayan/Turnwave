"""Plan or initialize a sub-500M voice student in a new research-only directory."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import uuid

from scripts.weight_lab import Checkpoint, execution_provenance, sha256_file

ROOT = Path(__file__).resolve().parents[1]
LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.*)$")
TEACHER_LAYERS = [0, 2, 5, 8, 11, 14, 17, 20, 21, 23]
SETTINGS = {"hidden_size": 1024, "intermediate_size": 1536, "head_dim": 64}


def make_plan(teacher, configuration, codec):
    """Shape accounting includes the codec and every retained parameter."""
    config = copy.deepcopy(configuration)
    original = configuration["text_config"]
    text = config["text_config"]
    text.update(SETTINGS)
    text["num_hidden_layers"] = len(TEACHER_LAYERS)
    text["layer_types"] = [original["layer_types"][index] for index in TEACHER_LAYERS]
    text["use_cache"] = False
    config["architectures"] = ["StudentLabVoiceModel"]
    config.pop("auto_map", None)
    config["student_lab"] = {"vision_enabled": False, "trained": False}
    mapping = {old: new for new, old in enumerate(TEACHER_LAYERS)}
    entries = []
    old_h, new_h = original["hidden_size"], text["hidden_size"]
    old_head, new_head = original["head_dim"], text["head_dim"]
    if (old_h, old_head, original["num_hidden_layers"]) != (2048, 128, 24):
        raise ValueError("This explicit initialization recipe requires the verified 24-layer LFM3 teacher")
    for source, value in teacher.tensors.items():
        if source.startswith(("model.vision_tower.", "model.multi_modal_projector.")):
            continue
        name, shape, selectors = source, list(value["shape"]), {}
        match = LAYER.fullmatch(source)
        if match:
            old_index, suffix = int(match[1]), match[2]
            if old_index not in mapping:
                continue
            name = f"model.language_model.layers.{mapping[old_index]}.{suffix}"
            if suffix == "conv.in_proj.weight":
                selectors[0] = [block * old_h + index for block in range(3) for index in range(new_h)]
                selectors[1] = list(range(new_h))
            elif suffix.startswith("self_attn.") and suffix.split(".")[1] in {"q_proj", "k_proj", "v_proj", "o_proj"}:
                projection = suffix.split(".")[1]
                heads = original["num_attention_heads"] if projection in {"q_proj", "o_proj"} else original["num_key_value_heads"]
                head_indices = [head * old_head + index for head in range(heads) for index in range(new_head)]
                if projection == "o_proj":
                    selectors = {0: list(range(new_h)), 1: head_indices}
                else:
                    selectors = {0: head_indices, 1: list(range(new_h))}
            elif suffix in {"self_attn.q_norm.weight", "self_attn.k_norm.weight"}:
                selectors[0] = list(range(new_head))
            else:
                for axis, size in enumerate(shape):
                    if size == old_h:
                        selectors[axis] = list(range(new_h))
                    elif size == original["intermediate_size"]:
                        selectors[axis] = list(range(text["intermediate_size"]))
        elif source.startswith("model.language_model."):
            for axis, size in enumerate(shape):
                if size == old_h:
                    selectors[axis] = list(range(new_h))
        elif source == "model.codebook_embedding.weight":
            selectors[1] = list(range(new_h))
        elif source == "model.depth_decoder.depth_linear.weight":
            selectors[1] = list(range(new_h))
        elif source.startswith("model.audio_projector.") and ".layer_norm." not in source:
            for axis, size in enumerate(shape):
                if size == old_h:
                    selectors[axis] = list(range(new_h))
        for axis, indices in selectors.items():
            shape[axis] = len(indices)
        entries.append({
            "source": source, "target": name, "shape": shape,
            "selectors": {str(axis): indices for axis, indices in selectors.items()},
            "parameters": math.prod(shape), "dtype": value["dtype"],
        })
    main = sum(entry["parameters"] for entry in entries)
    codec_count = sum(math.prod(value["shape"]) for value in codec.tensors.values())
    total = main + codec_count
    if total >= 500_000_000:
        raise ValueError(f"Architecture exceeds the complete 500M budget: {total}")
    return {
        "schema": "turnwave.student_plan.v1",
        "status": "planned_not_trained",
        "teacher_layers": TEACHER_LAYERS,
        "configuration": config,
        "main_parameters": main,
        "codec_parameters": codec_count,
        "total_parameters": total,
        "entries": entries,
        "capabilities": ["teacher_forced_text", "teacher_forced_speech_input", "teacher_forced_speech_output"],
        "initialization": "Coordinate subset, not PCA or a function-preserving transformation; grouped projection blocks and attention heads are handled explicitly.",
        "original_665_tensor_promotion_gate": "NOT PASSED: new architecture changes protected embeddings/interfaces and omits vision. Never promote under the original gate.",
    }


def initialize(root, destination, confirm=False):
    """Write a new candidate; refuse overwrites, source paths, or silent random fills."""
    if not confirm:
        raise ValueError("Initialization requires explicit confirmation of an untrained research student")
    from scripts.student_lab_model import build_model, load_native
    from safetensors import safe_open
    from safetensors.torch import save_file

    root, destination = Path(root).resolve(), Path(destination).resolve()
    allowed = (root / "outputs/student-lab").resolve()
    if not destination.is_relative_to(allowed) or destination == allowed:
        raise ValueError("Student artifacts must use a new directory inside outputs/student-lab")
    if destination.exists():
        raise ValueError("Destination already exists; student artifacts are never overwritten")
    source = root / "models/LFM3-Omni-2B-HF"
    teacher, codec = Checkpoint(source), Checkpoint(source / "audio_tokenizer")
    configuration = json.loads((source / "config.json").read_text(encoding="utf-8"))
    plan = make_plan(teacher, configuration, codec)
    torch, native = load_native(source)
    model = build_model(torch, native, plan["configuration"])
    expected = {key: list(value.shape) for key, value in model.state_dict().items()}
    planned = {entry["target"]: entry["shape"] for entry in plan["entries"]}
    if expected != planned:
        missing = sorted(expected.keys() ^ planned.keys())
        mismatched = [key for key in expected.keys() & planned.keys() if expected[key] != planned[key]]
        raise ValueError(f"Native architecture differs from the recipe: {missing}; shape mismatches: {mismatched}")
    model_hash, codec_hash = sha256_file(teacher.path), sha256_file(codec.path)
    destination.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "turnwave.student_initialization.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "building", "plan": plan,
        "teacher_model_sha256": model_hash, "teacher_codec_sha256": codec_hash,
        "provenance": execution_provenance(root),
        "script_sha256": sha256_file(Path(__file__)),
        "artifacts": {}, "complete": False,
        "limitations": [
            "Untrained coordinate-subset warm start; no quality preservation is claimed.",
            "Research-only state dictionary, not a drop-in HF AutoModel or llama.cpp/GGUF checkpoint.",
            "Vision omitted; the existing tokenizer and codec IDs are preserved.",
            "Generation, streaming, live application integration, and promotion are not implemented.",
        ],
    }
    record = destination / "initialization.json"
    try:
        state = {}
        with safe_open(str(teacher.path), framework="pt", device="cpu") as weights:
            for entry in plan["entries"]:
                value = weights.get_tensor(entry["source"])
                for axis, indices in entry["selectors"].items():
                    value = value.index_select(int(axis), torch.tensor(indices, dtype=torch.long))
                value = value.contiguous().clone()
                if not torch.isfinite(value).all():
                    raise ValueError(f"Non-finite student tensor: {entry['target']}")
                state[entry["target"]] = value
        save_file(state, str(destination / "model.safetensors"))
        del state
        (destination / "audio_tokenizer").mkdir()
        for path in (source / "audio_tokenizer").iterdir():
            if path.is_file():
                shutil.copyfile(path, destination / "audio_tokenizer" / path.name)
        for filename in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            if (source / filename).is_file():
                shutil.copyfile(source / filename, destination / filename)
        (destination / "student_config.json").write_text(json.dumps(plan["configuration"], indent=2), encoding="utf-8")
        result = Checkpoint(destination)
        result_codec = Checkpoint(destination / "audio_tokenizer")
        if sum(math.prod(value["shape"]) for value in result.tensors.values()) != plan["main_parameters"]:
            raise ValueError("Saved student count differs from the native architecture")
        if sha256_file(result_codec.path) != codec_hash:
            raise ValueError("Student codec differs from the teacher codec")
        # Retained full-sized audio/depth tensors must be identical, not merely close.
        identical = 0
        for entry in plan["entries"]:
            if not entry["selectors"]:
                if result.digest(entry["target"]) != teacher.digest(entry["source"]):
                    raise ValueError("An unchanged source tensor differs in the student")
                identical += 1
        teacher.assert_unchanged()
        codec.assert_unchanged()
        for path in sorted(destination.rglob("*")):
            if path.is_file():
                report["artifacts"][str(path.relative_to(destination)).replace("\\", "/")] = {
                    "bytes": path.stat().st_size, "sha256": sha256_file(path),
                }
        report.update(status="initialized_not_trained", complete=True, codec_checked=True,
                      codec_identical=True, unchanged_tensor_hashes_verified=identical)
    except Exception as error:
        report.update(status="failed_not_usable", error=str(error))
        raise
    finally:
        record.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "initialize"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--confirm-untrained-student", action="store_true")
    args = parser.parse_args()
    if args.action == "plan":
        source = args.root / "models/LFM3-Omni-2B-HF"
        plan = make_plan(Checkpoint(source), json.loads((source / "config.json").read_text()),
                         Checkpoint(source / "audio_tokenizer"))
        print(json.dumps({key: value for key, value in plan.items() if key != "entries"}, indent=2))
    else:
        destination = args.destination or args.root / "outputs/student-lab" / uuid.uuid4().hex
        report = initialize(args.root, destination, args.confirm_untrained_student)
        print(json.dumps({"directory": str(destination.relative_to(args.root)),
                          "status": report["status"], "parameters": report["plan"]["total_parameters"]}))


if __name__ == "__main__":
    main()
