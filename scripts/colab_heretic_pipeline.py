"""Colab GPU Offload Pipeline and Multimodal Tensor Integrity Verification for Heretic 2.0 LFM3 Omni.

Provides tooling for Phase G:
- classify_lfm3_tensor_name
- verify_multimodal_tensor_integrity
- build_colab_cells
- main CLI
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


# Prefix rules on the real LFM3-Omni-2B tensor names. A rule matches a name that
# equals the prefix or starts with the prefix followed by a dot.
LFM3_TENSOR_CLASS_RULES: tuple[tuple[str, str], ...] = (
    ("model.language_model.layers", "language_backbone"),
    ("model.audio_encoder", "audio_tower"),
    ("model.audio_projector", "projector"),
    ("model.multi_modal_projector", "projector"),
    ("model.depth_decoder", "speech_decoder"),
    ("model.codebook_embedding", "speech_decoder"),
    ("model.vision_tower", "vision_tower"),
    ("model.language_model.embed_tokens", "embeddings"),
    ("model.language_model.embedding_norm", "embeddings"),
)


# The LiquidCodec audio tokenizer lives in a separate file, audio_tokenizer/*.safetensors.
# Its tensors are hashed under this prefix so they can be compared with the main checkpoint.
CODEC_DIR_NAME = "audio_tokenizer"
CODEC_TENSOR_PREFIX = CODEC_DIR_NAME + "/"


def classify_lfm3_tensor_name(name: str) -> str:
    """Classifies an LFM3-Omni-2B tensor name into its architectural component.

    Returns "unknown" for any name that matches no rule.
    """
    if name.startswith(CODEC_TENSOR_PREFIX):
        return "audio_codec"
    for prefix, tensor_class in LFM3_TENSOR_CLASS_RULES:
        if name == prefix or name.startswith(prefix + "."):
            return tensor_class
    return "unknown"


def _read_json_file(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Unable to read JSON file {path}: {exc}") from exc


def _hash_tensor(tensor) -> str:
    """Hashes a tensor from its raw bytes plus its dtype and shape (works for bfloat16)."""
    import torch

    contiguous = tensor.contiguous()
    raw = contiguous.reshape(-1).view(torch.uint8).numpy().tobytes()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("utf-8"))
    digest.update(repr(tuple(tensor.shape)).encode("utf-8"))
    digest.update(raw)
    return digest.hexdigest()


def load_checkpoint_tensor_hashes(source: dict[str, str] | str | Path) -> dict[str, str]:
    """Loads a dictionary of tensor hashes from a dict, a json file, or a directory."""
    if isinstance(source, dict):
        return source
    p = Path(source)
    if p.is_file():
        data = _read_json_file(p)
        if isinstance(data, dict):
            return data
    if p.is_dir():
        hash_file = p / "tensor_hashes.json"
        if hash_file.is_file():
            return _read_json_file(hash_file)
        safetensor_files = sorted(p.glob("*.safetensors"))
        if safetensor_files:
            from safetensors import safe_open

            hashes: dict[str, str] = {}
            for sf in safetensor_files:
                try:
                    with safe_open(sf, framework="pt", device="cpu") as f:
                        for k in f.keys():
                            hashes[k] = _hash_tensor(f.get_tensor(k))
                except Exception as exc:
                    raise RuntimeError(f"Unable to read safetensors file {sf}: {exc}") from exc
            return hashes
    raise ValueError(f"Unable to load tensor hashes from: {source}")


def _load_codec_tensor_hashes(checkpoint_dir: Path) -> dict[str, str] | None:
    """Hashes every tensor in checkpoint_dir/audio_tokenizer/*.safetensors, keyed with CODEC_TENSOR_PREFIX.

    Returns None when the directory has no codec file.
    """
    codec_files = sorted((checkpoint_dir / CODEC_DIR_NAME).glob("*.safetensors"))
    if not codec_files:
        return None
    from safetensors import safe_open

    hashes: dict[str, str] = {}
    for sf in codec_files:
        try:
            with safe_open(sf, framework="pt", device="cpu") as f:
                for k in f.keys():
                    hashes[CODEC_TENSOR_PREFIX + k] = _hash_tensor(f.get_tensor(k))
        except Exception as exc:
            raise RuntimeError(f"Unable to read safetensors file {sf}: {exc}") from exc
    return hashes


def _is_dir_input(source: object) -> bool:
    return isinstance(source, (str, Path)) and Path(source).is_dir()


def verify_multimodal_tensor_integrity(base: dict[str, str] | str | Path, modified: dict[str, str] | str | Path) -> dict:
    """Compares base vs modified checkpoint tensor hashes to ensure multimodal integrity.

    The gate passes only if the tensor names match, at least one tensor changed, and every
    changed tensor is classified as "language_backbone".

    When both inputs are directories, the LiquidCodec file audio_tokenizer/*.safetensors is also
    audited. Any codec tensor that changed, or a codec present on one side only, is a
    non-backbone change and fails the gate. codec_checked is true when both sides have a codec file.
    """
    base_hashes = load_checkpoint_tensor_hashes(base)
    modified_hashes = load_checkpoint_tensor_hashes(modified)
    codec_checked = False
    if _is_dir_input(base) and _is_dir_input(modified):
        codec_base = _load_codec_tensor_hashes(Path(base))
        codec_modified = _load_codec_tensor_hashes(Path(modified))
        if codec_base is not None:
            base_hashes = {**base_hashes, **codec_base}
        if codec_modified is not None:
            modified_hashes = {**modified_hashes, **codec_modified}
        codec_checked = codec_base is not None and codec_modified is not None
    same_tensor_keys = set(base_hashes.keys()) == set(modified_hashes.keys())
    changed_tensors = sorted(
        {k for k in base_hashes if base_hashes.get(k) != modified_hashes.get(k)}
        # A codec tensor present only on the modified side must also count as changed.
        | {k for k in modified_hashes if k.startswith(CODEC_TENSOR_PREFIX) and k not in base_hashes}
    )
    non_backbone_changed = [
        {"name": k, "class": classify_lfm3_tensor_name(k)}
        for k in changed_tensors
        if classify_lfm3_tensor_name(k) != "language_backbone"
    ]

    passed = bool(same_tensor_keys and len(changed_tensors) > 0 and len(non_backbone_changed) == 0)

    return {
        "passed": passed,
        "same_tensor_keys": same_tensor_keys,
        "changed_count": len(changed_tensors),
        "changed_tensors": changed_tensors,
        "non_backbone_changed_count": len(non_backbone_changed),
        "non_backbone_changed": non_backbone_changed,
        "codec_checked": codec_checked,
    }


def build_colab_cells(model_id: str = "LiquidAI/LFM3-Omni-2B", rank: int = 8, trials: int = 30, batch_size: int = 8, max_tokens: int = 128) -> list[dict[str, str]]:
    """Builds the 4 structured Colab notebook cells for the pipeline."""
    return [
        {
            "title": "Cell 1: Environment & CUDA GPU Verification",
            "type": "code",
            "source": "!nvidia-smi\n!pip install --upgrade heretic-llm==2.0.0 transformers accelerate"
        },
        {
            "title": "Cell 2: Full-Scale GPU Heretic 2.0 Study",
            "type": "code",
            "source": f"import subprocess\nimport sys\n\ncmd = [\n    sys.executable,\n    \"scripts/heretic_lfm3.py\",\n    \"--model-dir\",\n    \"{model_id}\",\n    \"--trust-model-code\",\n    \"--\",\n    \"--device-map\",\n    \"auto\",\n    \"--batch-size\",\n    \"{batch_size}\",\n    \"--rank\",\n    \"{rank}\",\n    \"--n-trials\",\n    \"{trials}\",\n    \"--max-new-tokens\",\n    \"{max_tokens}\"\n]\nprint(\"Running:\", \" \".join(cmd))\nsubprocess.run(cmd, check=True)"
        },
        {
            "title": "Cell 3: Multimodal Tensor Integrity Audit",
            "type": "code",
            "source": "from scripts.colab_heretic_pipeline import verify_multimodal_tensor_integrity\n# Example verification stub assuming base_hashes and modified_hashes are loaded\nprint(\"Multimodal Tensor Integrity Verification module loaded successfully.\")"
        },
        {
            "title": "Cell 4: llama.cpp b12032 GGUF Conversion & Q4_K_M Quantization",
            "type": "code",
            "source": "!git clone https://github.com/ggerganov/llama.cpp.git\n!cd llama.cpp && cmake -B build && cmake --build build --config Release\n!python llama.cpp/convert_hf_to_gguf.py . --outfile lfm3_omni_q4_k_m.gguf --outtype q4_k_m"
        }
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Colab Heretic Pipeline Tooling (Phase G)")
    parser.add_argument("--export-cells", type=Path, help="Export generated Colab cells to JSON file")
    parser.add_argument("--print-cells", action="store_true", help="Print summary titles of generated Colab cells")
    parser.add_argument("--model-id", default="LiquidAI/LFM3-Omni-2B")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=128)
    
    args = parser.parse_args(argv)
    
    cells = build_colab_cells(
        model_id=args.model_id,
        rank=args.rank,
        trials=args.trials,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens
    )
    
    if args.print_cells:
        for cell in cells:
            print(f"- {cell['title']}")
            
    if args.export_cells:
        args.export_cells.parent.mkdir(parents=True, exist_ok=True)
        args.export_cells.write_text(json.dumps(cells, indent=2), encoding="utf-8")
        print(f"Exported {len(cells)} cells to {args.export_cells}")


if __name__ == "__main__":
    main()
