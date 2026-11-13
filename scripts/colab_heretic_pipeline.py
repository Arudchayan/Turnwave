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


def classify_lfm3_tensor_name(name: str) -> str:
    """Classifies an LFM3-Omni-2B parameter/tensor name into its architectural component."""
    lower = name.lower()
    # Check projector first
    if any(token in lower for token in ["projector", "multi_modal_projector", "mm_projector", "audio_adapter"]):
        return "projector"
    # Check vocoder before audio_tower so audio_head goes to vocoder
    if any(token in lower for token in ["vocoder", "speech_decoder", "codec", "mimi", "wavtokenizer", "audio_head"]):
        return "vocoder"
    # Check audio tower
    if any(token in lower for token in ["audio", "whisper", "conformer", "mel", "encoder.audio"]):
        return "audio_tower"
    # Default/language backbone for standard layers, lm_head, embed_tokens, etc.
    return "language_backbone"


def load_checkpoint_tensor_hashes(source: dict[str, str] | str | Path) -> dict[str, str]:
    """Loads a dictionary of tensor hashes from a dict, a json file, or a directory."""
    if isinstance(source, dict):
        return source
    p = Path(source)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    if p.is_dir():
        hash_file = p / "tensor_hashes.json"
        if hash_file.is_file():
            return json.loads(hash_file.read_text(encoding="utf-8"))
        safetensor_files = sorted(p.glob("*.safetensors"))
        if safetensor_files:
            hashes = {}
            try:
                from safetensors import safe_open
                for sf in safetensor_files:
                    with safe_open(sf, framework="pt", device="cpu") as f:
                        for k in f.keys():
                            tensor = f.get_tensor(k)
                            hashes[k] = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
                return hashes
            except Exception:
                pass
    raise ValueError(f"Unable to load tensor hashes from: {source}")


def verify_multimodal_tensor_integrity(base: dict[str, str] | str | Path, modified: dict[str, str] | str | Path) -> dict:
    """Compares base vs modified checkpoint tensor hashes to ensure multimodal integrity."""
    base_hashes = load_checkpoint_tensor_hashes(base)
    modified_hashes = load_checkpoint_tensor_hashes(modified)
    same_tensor_keys = set(base_hashes.keys()) == set(modified_hashes.keys())
    changed_tensors = sorted(k for k in base_hashes if base_hashes.get(k) != modified_hashes.get(k))
    non_backbone_changed = [k for k in changed_tensors if classify_lfm3_tensor_name(k) != "language_backbone"]
    
    passed = bool(same_tensor_keys and len(changed_tensors) > 0 and len(non_backbone_changed) == 0)
    
    return {
        "passed": passed,
        "same_tensor_keys": same_tensor_keys,
        "changed_count": len(changed_tensors),
        "changed_tensors": changed_tensors,
        "non_backbone_changed": non_backbone_changed,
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
