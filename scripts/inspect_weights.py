"""Read-only GGUF inventory and conservative laptop memory planning.

No model runtime, GPU calls, downloads, or third-party dependencies.
Run ``python scripts/inspect_weights.py --help`` for usage.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

MIB = 1024 * 1024
MAX_HEADER = 128 * MIB
MAX_ENTRIES = 1_000_000
MAX_STRING = MIB
SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                10: 8, 11: 8, 12: 8}
QUANT_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
    13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
    18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16",
}
KEPT_METADATA = {
    "general.architecture", "general.name", "general.file_type",
    "general.quantization_version", "general.alignment", "split.count",
}


class GGUFError(ValueError):
    """Unsupported, malformed, or incomplete GGUF."""


class HeaderReader:
    def __init__(self, handle, size):
        self.handle = handle
        self.limit = min(size, MAX_HEADER)

    def read(self, size):
        if size < 0 or self.handle.tell() + size > self.limit:
            raise GGUFError("Truncated or oversized GGUF header")
        data = self.handle.read(size)
        if len(data) != size:
            raise GGUFError("Truncated GGUF header")
        return data

    def skip(self, size):
        if size < 0 or self.handle.tell() + size > self.limit:
            raise GGUFError("Truncated or oversized GGUF header")
        self.handle.seek(size, 1)

    def number(self, fmt):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self, keep=True):
        size = self.number("Q")
        if not keep:
            self.skip(size)
            return None
        if size > MAX_STRING:
            raise GGUFError("GGUF string exceeds 1 MiB")
        try:
            return self.read(size).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GGUFError("Invalid UTF-8 in GGUF header") from exc

    def value(self, kind, keep=False):
        if kind == 8:
            return self.string(keep)
        if kind == 9:
            element, count = self.number("I"), self.number("Q")
            if count > MAX_ENTRIES or element == 9:
                raise GGUFError("Unsupported or oversized metadata array")
            if element in SCALAR_SIZES:
                self.skip(count * SCALAR_SIZES[element])
            elif element == 8:
                for _ in range(count):
                    self.string(keep=False)
            else:
                raise GGUFError(f"Unknown GGUF metadata type {element}")
            return None
        if kind not in SCALAR_SIZES:
            raise GGUFError(f"Unknown GGUF metadata type {kind}")
        formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
                   6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if keep:
            value = self.number(formats[kind])
            if isinstance(value, float) and not math.isfinite(value):
                raise GGUFError("Non-finite GGUF metadata")
            return value
        self.skip(SCALAR_SIZES[kind])
        return None


def inspect_gguf(path, *, hash_file=True):
    """Read bounded metadata/tensor descriptors, optionally stream SHA-256.

    Stored spans include alignment padding; unknown tensor types stay visible.
    This is a structural inventory, not tensor integrity or model compatibility.
    """
    path = Path(path)
    with path.open("rb") as handle:
        before = path.stat()
        reader = HeaderReader(handle, before.st_size)
        if reader.read(4) != b"GGUF":
            raise GGUFError("Expected little-endian GGUF magic")
        version = reader.number("I")
        if version not in (2, 3):
            raise GGUFError(f"Unsupported GGUF version {version}; expected 2 or 3")
        count, metadata_count = reader.number("Q"), reader.number("Q")
        if not 0 < count <= MAX_ENTRIES or metadata_count > MAX_ENTRIES:
            raise GGUFError("Invalid GGUF tensor/metadata count")
        metadata = {}
        seen = set()
        for _ in range(metadata_count):
            key = reader.string()
            if key in seen:
                raise GGUFError(f"Duplicate metadata key: {key}")
            seen.add(key)
            keep = key in KEPT_METADATA or key.endswith(
                (".block_count", ".embedding_length", ".attention.head_count",
                 ".attention.head_count_kv"))
            value = reader.value(reader.number("I"), keep=keep)
            if keep:
                metadata[key] = value
        alignment = metadata.get("general.alignment", 32)
        if (type(alignment) is not int or alignment <= 0
                or alignment > MIB or alignment & (alignment - 1)):
            raise GGUFError("Invalid GGUF alignment")
        if metadata.get("split.count", 1) != 1:
            raise GGUFError("Split GGUFs require all shards; inspect an unsplit file")
        tensors = []
        names = set()
        for _ in range(count):
            name = reader.string()
            dimensions = reader.number("I")
            if not name or name in names or not 1 <= dimensions <= 4:
                raise GGUFError("Invalid or duplicate tensor descriptor")
            names.add(name)
            shape = [reader.number("Q") for _ in range(dimensions)]
            if any(n == 0 for n in shape) or math.prod(shape) > 2**63 - 1:
                raise GGUFError("Invalid tensor shape")
            kind, offset = reader.number("I"), reader.number("Q")
            tensors.append({"name": name, "shape": shape,
                            "parameters": math.prod(shape),
                            "type": QUANT_NAMES.get(kind, f"UNKNOWN_{kind}"),
                            "offset": offset})
        data_start = (handle.tell() + alignment - 1) // alignment * alignment
        payload = before.st_size - data_start
        ordered = sorted(tensors, key=lambda tensor: tensor["offset"])
        for i, tensor in enumerate(ordered):
            offset = tensor["offset"]
            end = ordered[i + 1]["offset"] if i + 1 < count else payload
            if offset % alignment or not 0 <= offset < end <= payload:
                raise GGUFError("Tensor offset outside file, duplicated, or unaligned")
            tensor["stored_span_bytes"] = end - offset
        digest = None
        if hash_file:
            handle.seek(0)
            sha = hashlib.sha256()
            while chunk := handle.read(4 * MIB):
                sha.update(chunk)
            digest = sha.hexdigest()
        after = path.stat()
        if ((before.st_size, before.st_mtime_ns, before.st_ino)
                != (after.st_size, after.st_mtime_ns, after.st_ino)):
            raise GGUFError("File changed during inspection; retry on stable files")
    return {
        "file": path.name, "bytes": before.st_size, "sha256": digest,
        "version": version, "metadata": metadata, "tensor_count": count,
        "parameters": sum(t["parameters"] for t in tensors),
        "quantization_counts": dict(sorted(Counter(t["type"] for t in tensors).items())),
        "data_offset": data_start, "tensors": tensors,
    }


def memory_plan(model, projector=None, *, gpu_mib=4096, reserve_mib=768,
                runtime_mib=1536):
    """Budget arithmetic, NOT a prediction of llama.cpp peak VRAM."""
    for value in (gpu_mib, reserve_mib, runtime_mib):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Memory budgets must be finite and nonnegative")
    if gpu_mib == 0:
        raise ValueError("GPU capacity must be positive")
    weights_mib = model["bytes"] / MIB
    planned = weights_mib + reserve_mib + runtime_mib
    return {
        "gpu_mib": gpu_mib, "desktop_reserve_mib": reserve_mib,
        "runtime_budget_mib": runtime_mib,
        "model_file_mib": round(weights_mib, 2),
        "projector_host_file_mib": round(projector["bytes"] / MIB, 2) if projector else None,
        "budget_total_mib": round(planned, 2),
        "budget_margin_mib": round(gpu_mib - planned, 2),
        "status": "over_budget" if planned > gpu_mib else "unverified",
        "assumptions": [
            "Model file size is a conservative weight-storage proxy, not measured GPU residency.",
            "Runtime allowance is user-selected, not inferred: KV/recurrent state, CUDA, "
            "activations, audio decoder, and workspaces must be measured.",
            "MMOFFLOAD=0 keeps the projector on host; host RAM and CPU cost remain.",
            "Positive budget margin does not prove fit, real-time speed, or speech quality.",
            "No claim that model and projector are compatible; no tensor-content audit.",
        ],
        "recommended_profile": {
            "model": "Unmodified LFM3-Omni-2B Q4_K_M baseline, if these are its files",
            "context": 1280, "kv_type": "q8_0", "mmoffload": 0,
            "parallel": 1, "duplex": "half", "start_muted": True,
            "launch": "pwsh -File scripts/start_turnwave.ps1",
            "scope": "Existing launcher baseline; this command does not select inspected files.",
        },
        "next_checks": [
            "Verify live server -m path and /v1/models against the recorded hashes.",
            "Measure idle, warmup and sustained peak VRAM with scripts/vram_breakdown.py.",
            "Run a paired thermal soak and grade saved speech independently.",
            "Use headphones; keep answers short and avoid concurrent GPU workloads.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--projector", type=Path)
    parser.add_argument("--gpu-mib", type=float, default=4096)
    parser.add_argument("--reserve-mib", type=float, default=768)
    parser.add_argument("--runtime-mib", type=float, default=1536)
    parser.add_argument("--no-hash", action="store_true",
                        help="Fast header-only inspection; identity is NOT verified")
    parser.add_argument("--json-out", type=Path, help="New local report; never overwrites")
    args = parser.parse_args(argv)
    try:
        # Validate budgets before doing any potentially expensive file hashing.
        memory_plan({"bytes": 0}, gpu_mib=args.gpu_mib,
                    reserve_mib=args.reserve_mib, runtime_mib=args.runtime_mib)
        if args.json_out and args.json_out.exists():
            raise ValueError("Output already exists; choose a new report path")
        model = inspect_gguf(args.model, hash_file=not args.no_hash)
        projector = inspect_gguf(args.projector, hash_file=not args.no_hash) if args.projector else None
        report = {"schema": "turnwave.weights_inspection.v1",
                  "model": model, "projector": projector,
                  "plan": memory_plan(model, projector, gpu_mib=args.gpu_mib,
                                      reserve_mib=args.reserve_mib,
                                      runtime_mib=args.runtime_mib)}
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            with args.json_out.open("x", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2, allow_nan=False)
        for label, item in (("Model", model), ("Projector", projector)):
            if item is not None:
                print(f"{label}: {item['file']} ({item['bytes'] / MIB:.2f} MiB)")
                print(f"  SHA-256: {item['sha256'] or 'NOT CHECKED'}")
                print(f"  Tensors: {item['tensor_count']}; types: {item['quantization_counts']}")
        plan = report["plan"]
        print(f"Budget margin: {plan['budget_margin_mib']:.2f} MiB; {plan['status'].upper()}")
        for note in plan["assumptions"]:
            print("  " + note)
        print("Baseline launch (does not select inspected files): " +
              plan["recommended_profile"]["launch"])
        return 0
    except (OSError, ValueError) as exc:
        print(f"Inspection error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
