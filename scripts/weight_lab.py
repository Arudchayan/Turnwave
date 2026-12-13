"""Local CPU-only weight-space workbench. Run: python -m scripts.weight_lab."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import struct
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid
from concurrent.futures import CancelledError

from scripts.weight_lab_records import StudyStore

# BLAS reads its thread settings when NumPy is imported.
for _env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).with_name("weight_lab_web")
CHUNK = 1_048_576
MAX_MATRIX = 16_777_216
WIDTHS = {"BF16": 2, "F32": 4, "F16": 2}
LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.")


def execution_provenance(root):
    """Record local execution facts without persisting personal filesystem paths."""
    result = {
        "git_commit": None, "git_dirty": None,
        "hardware": {
            "device": "cpu", "processor": platform.processor(),
            "machine": platform.machine(), "os": platform.system(),
            "logical_cores": os.cpu_count(),
        },
        "system_prompt_sha256": hashlib.sha256(b"").hexdigest(),
        "server_props": None,  # Direct offline model execution, not a served endpoint.
        "server_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    try:
        result["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        result["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip())
    except (OSError, subprocess.SubprocessError):
        result["git_provenance_unavailable"] = True
    return result


def component(name):
    """Keep embeddings and every multimodal component outside the edit boundary."""
    if LAYER.match(name):
        return "backbone"
    prefixes = {
        "model.language_model": "embeddings", "model.audio_encoder": "audio encoder",
        "model.audio_projector": "audio projector", "model.multi_modal_projector": "vision projector",
        "model.depth_decoder": "speech decoder", "model.codebook_embedding": "speech decoder",
        "model.vision_tower": "vision encoder",
    }
    return next((v for k, v in prefixes.items() if name == k or name.startswith(k + ".")), "unknown")


class Checkpoint:
    """Bounded-memory safetensors reader. Never imports or executes model code."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.path = self.directory / "model.safetensors"
        with self.path.open("rb") as f:
            st = os.fstat(f.fileno())
            self.signature = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            prefix = f.read(8)
            if len(prefix) != 8:
                raise ValueError("Truncated safetensors header")
            size = struct.unpack("<Q", prefix)[0]
            if not 2 <= size <= 16 * 1024 * 1024:
                raise ValueError("Invalid safetensors header size")
            raw = f.read(size)
            if len(raw) != size:
                raise ValueError("Truncated safetensors header")
            header = json.loads(raw)
        self.start = size + 8
        self.tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        end = 0
        for value in sorted(self.tensors.values(), key=lambda v: v["data_offsets"][0]):
            a, b = value["data_offsets"]
            shape, dtype = value["shape"], value["dtype"]
            if dtype not in WIDTHS or not shape or any(type(d) is not int or d <= 0 for d in shape):
                raise ValueError("Unsupported tensor dtype or shape")
            if a != end or b - a != math.prod(shape) * WIDTHS[dtype]:
                raise ValueError("Invalid tensor offsets or payload size")
            end = b
        if not self.tensors or self.start + end != self.path.stat().st_size:
            raise ValueError("Tensor payload does not match file size")
        self.assert_unchanged()

    def assert_unchanged(self):
        st = self.path.stat()
        if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != self.signature:
            raise ValueError("Source checkpoint changed during the job; retry against a stable copy")

    def chunks(self, name):
        self.assert_unchanged()
        value = self.tensors[name]
        a, b = value["data_offsets"]
        with self.path.open("rb") as f:
            f.seek(self.start + a)
            remaining = b - a
            while remaining:
                raw = f.read(min(remaining, CHUNK * WIDTHS[value["dtype"]]))
                if not raw:
                    raise ValueError("Checkpoint changed or was truncated during inspection")
                remaining -= len(raw)
                yield raw
        self.assert_unchanged()

    def digest(self, name):
        h = hashlib.sha256()
        for raw in self.chunks(name):
            h.update(raw)
        return h.hexdigest()

    def floats(self, name):
        for raw in self.chunks(name):
            yield decode(raw, self.tensors[name]["dtype"])

    def matrix(self, name):
        shape = self.tensors[name]["shape"]
        if len(shape) != 2 or math.prod(shape) > MAX_MATRIX:
            raise ValueError("Select a 2D matrix of at most 16,777,216 elements")
        return np.concatenate(list(self.floats(name))).reshape(shape)

    def inventory(self):
        return [dict(name=k, shape=v["shape"], dtype=v["dtype"], parameters=math.prod(v["shape"]),
                     component=component(k), layer=int(LAYER.match(k)[1]) if LAYER.match(k) else None)
                for k, v in self.tensors.items()]


def decode(raw, dtype):
    if dtype == "BF16":
        return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    return np.frombuffer(raw, dtype="<f4" if dtype == "F32" else "<f2").astype(np.float32)


def encode(values, dtype):
    values = np.asarray(values, dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError("Refusing to encode non-finite weights")
    if dtype == "BF16":
        bits = values.view(np.uint32)
        out = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype("<u2")
        raw = out.tobytes()
    else:
        with np.errstate(over="ignore"):
            raw = values.astype("<f4" if dtype == "F32" else "<f2").tobytes()
    if not np.isfinite(decode(raw, dtype)).all():
        raise ValueError("Edit overflows the checkpoint's storage dtype")
    return raw


def summarize(chunks):
    count = zeros = nonfinite = 0
    total = squares = 0.0
    lo, hi = math.inf, -math.inf
    for chunk in chunks:
        count += chunk.size
        zeros += int(np.count_nonzero(chunk == 0))
        mask = np.isfinite(chunk)
        nonfinite += int(chunk.size - np.count_nonzero(mask))
        x = chunk[mask].astype(np.float64)
        if x.size:
            total += float(x.sum())
            squares += float(np.square(x).sum())
            lo, hi = min(lo, float(x.min())), max(hi, float(x.max()))
    finite = count - nonfinite
    mean = total / finite if finite else None
    return dict(parameters=count, zeros=zeros, nonfinite=nonfinite, min=lo if finite else None,
                max=hi if finite else None, mean=mean, rms=math.sqrt(squares/finite) if finite else None,
                std=math.sqrt(max(0, squares/finite - mean*mean)) if finite else None,
                l2=math.sqrt(squares), zero_fraction=zeros/count if count else 0)


def geometry(chunks):
    a2 = d2 = b2 = ab = 0.0
    changed = 0
    for a, b in chunks:
        a, b = a.astype(np.float64), b.astype(np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Non-finite source weights; do not use this checkpoint for edits")
        d = b - a
        a2 += float(np.square(a).sum())
        b2 += float(np.square(b).sum())
        d2 += float(np.square(d).sum())
        ab += float((a*b).sum())
        changed += int(np.count_nonzero(d))
    return dict(delta_l2=math.sqrt(d2), base_l2=math.sqrt(a2),
                relative_l2=math.sqrt(d2/a2) if a2 else None,
                cosine=ab/math.sqrt(a2*b2) if a2*b2 else None, changed_elements=changed)


def spectrum(matrix, rank=16, seed=42):
    """Randomized SVD, not a full spectrum or a predictor of model quality."""
    if not np.isfinite(matrix).all():
        raise ValueError("Spectral probe requires finite weights")
    if not 1 <= int(rank) <= 64:
        raise ValueError("Rank must be between 1 and 64")
    rank = min(int(rank), *matrix.shape)
    q = min(rank + 8, *matrix.shape)
    omega = np.random.default_rng(seed).standard_normal((matrix.shape[1], q)).astype(np.float32)
    basis, _ = np.linalg.qr(matrix @ omega, mode="reduced")
    other, _ = np.linalg.qr(matrix.T @ basis, mode="reduced")
    basis, _ = np.linalg.qr(matrix @ other, mode="reduced")
    u, s, vt = np.linalg.svd(basis.T @ matrix, full_matrices=False)
    u, s, vt = basis @ u[:, :rank], s[:rank], vt[:rank]
    energy = float(np.square(matrix.astype(np.float64)).sum())
    retained = np.cumsum(np.square(s.astype(np.float64))) / energy if energy else np.zeros_like(s)
    return u, s, vt, dict(singular_values=s.tolist(), cumulative_energy=retained.tolist(),
                          method="Randomized SVD, oversampling 8, one power iteration",
                          seed=seed, frobenius_energy=energy, approximate=True)


def visual(matrix):
    finite = matrix[np.isfinite(matrix)]
    if not finite.size:
        raise ValueError("No finite values to plot")
    sample = matrix.ravel()[::max(1, matrix.size//100_000)][:100_000]
    sample = sample[np.isfinite(sample)]
    counts, edges = np.histogram(sample, bins=48)
    if matrix.ndim == 2:
        rows = np.linspace(0, matrix.shape[0]-1, min(32, matrix.shape[0]), dtype=int)
        cols = np.linspace(0, matrix.shape[1]-1, min(48, matrix.shape[1]), dtype=int)
        image = matrix[np.ix_(rows, cols)]
    else:
        image = matrix.reshape(1, -1)[:, :48]
    return dict(histogram=dict(counts=counts.tolist(), edges=edges.tolist(), sample_size=len(sample)),
                heatmap=np.where(np.isfinite(image), image, 0).tolist(),
                heatmap_note="Evenly spaced row/column samples, not block averages",
                heatmap_scale=float(np.abs(finite).max()) or 1)


def compatible(base, candidate, name):
    if name not in candidate.tensors:
        raise ValueError("Candidate is missing the selected tensor")
    a, b = base.tensors[name], candidate.tensors[name]
    if a["shape"] != b["shape"] or a["dtype"] != b["dtype"]:
        raise ValueError("Tensor shape/dtype mismatch")


def inspect_tensor(base, name, candidate=None, rank=16):
    if name not in base.tensors:
        raise ValueError("Unknown tensor")
    shape = base.tensors[name]["shape"]
    if math.prod(shape) > MAX_MATRIX:
        raise ValueError("Tensor exceeds the interactive limit; use the full audit")
    a = np.concatenate(list(base.floats(name))).reshape(shape)
    x = a
    result = dict(name=name, shape=shape, component=component(name), base_stats=summarize([a]))
    if candidate:
        compatible(base, candidate, name)
        b = np.concatenate(list(candidate.floats(name))).reshape(shape)
        result.update(geometry=geometry([(a, b)]), candidate_stats=summarize([b]))
        x = b - a
    result.update(view="delta" if candidate else "weight", stats=summarize([x]), **visual(x))
    if x.ndim == 2:
        result["spectrum"] = spectrum(x, rank)[3]
    return result


def sha256_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def codec_manifest(directory):
    return {p.name: sha256_file(p) for p in sorted((Path(directory)/"audio_tokenizer").glob("*.safetensors"))}


def compare(base, candidate, progress=lambda *_: None):
    same_keys = base.tensors.keys() == candidate.tensors.keys()
    changes, mismatches = [], []
    names = sorted(base.tensors.keys() & candidate.tensors.keys())
    for i, name in enumerate(names):
        progress(i/len(names), name)
        try:
            compatible(base, candidate, name)
        except ValueError:
            mismatches.append(name)
            continue
        if base.digest(name) != candidate.digest(name):
            metric = geometry(zip(base.floats(name), candidate.floats(name)))
            changes.append(dict(name=name, component=component(name), **metric))
    a, b = codec_manifest(base.directory), codec_manifest(candidate.directory)
    changes.sort(key=lambda row: row["relative_l2"] if row["relative_l2"] is not None else math.inf, reverse=True)
    outside = [c["name"] for c in changes if c["component"] != "backbone"]
    codec_checked = bool(a and b)
    return dict(same_tensor_keys=same_keys, compared_tensors=len(names), changed_count=len(changes),
                changes=changes, mismatches=mismatches, outside_backbone=outside,
                codec_checked=codec_checked, codec_identical=bool(codec_checked and a == b),
                codec_base=a, codec_candidate=b,
                integrity_passed=bool(same_keys and changes and not mismatches and not outside and codec_checked and a == b),
                limitation="Structural integrity is not a behavior or speech-quality pass. Matching shapes do not establish shared ancestry.")


def audit(base, progress=lambda *_: None):
    rows = []
    for i, name in enumerate(base.tensors):
        progress(i/len(base.tensors), name)
        rows.append(dict(name=name, component=component(name), sha256=base.digest(name),
                         **summarize(base.floats(name))))
    codec = []
    codec_dir = base.directory/"audio_tokenizer"
    if (codec_dir/"model.safetensors").exists():
        reader = Checkpoint(codec_dir)
        for name in reader.tensors:
            codec.append(dict(name=name, **summarize(reader.floats(name))))
    return dict(tensors=rows, codec_tensors=codec, codec_hashes=codec_manifest(base.directory),
                nonfinite=sum(r["nonfinite"] for r in rows+codec),
                limitation="Numerical checks cannot establish provenance, correctness, or model quality.")


def experiment(base, candidate, name, method="scale", alpha=0.5, rank=4, seed=42):
    if not isinstance(name, str) or not LAYER.match(name) or not 0 <= int(LAYER.match(name)[1]) < 24:
        raise ValueError("Edits are restricted to language backbone layers 0..23")
    if name not in base.tensors:
        raise ValueError("Unknown tensor")
    compatible(base, candidate, name)
    alpha, rank, seed = float(alpha), int(rank), int(seed)
    if not math.isfinite(alpha) or not -2 <= alpha <= 2:
        raise ValueError("Alpha must be finite and between -2 and 2")
    if not 1 <= rank <= 64 or not 0 <= seed <= 2**32-1:
        raise ValueError("Rank must be 1..64 and seed must be a uint32")
    a, b = base.matrix(name), candidate.matrix(name)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite source weights")
    d = b-a
    original_norm = float(np.linalg.norm(d.astype(np.float64)))
    if original_norm == 0:
        raise ValueError("This tensor is identical in both checkpoints; choose a changed tensor")
    details = {}
    if method == "lowrank":
        u, s, vt, details = spectrum(d, rank, seed)
        d = (u*s) @ vt
    elif method == "random":
        d = np.random.default_rng(seed).standard_normal(d.shape).astype(np.float32)
        d *= original_norm/float(np.linalg.norm(d.astype(np.float64)))
    elif method != "scale":
        raise ValueError("Unknown experiment method")
    raw = encode(a + np.float32(alpha)*d, base.tensors[name]["dtype"])
    stored = decode(raw, base.tensors[name]["dtype"]).reshape(a.shape)
    return raw, dict(name=name, shape=list(a.shape), method=method, alpha=alpha, rank=rank, seed=seed,
                     geometry=geometry([(a, stored)]), source_delta_l2=original_norm, spectrum=details,
                     stats=summarize([stored]), **visual(stored-a), storage_dtype=base.tensors[name]["dtype"],
                     limitation="Single-tensor edit, rounded to storage dtype. Random norm is matched before rounding, not behavior. No improvement has been measured.")


def materialize(base, candidate, name, output_root, **options):
    """Create a complete independently audited copy. Never open an original writable."""
    raw, recipe = experiment(base, candidate, name, **options)
    if not recipe["geometry"]["changed_elements"]:
        raise ValueError("Edit rounds to a no-op; no candidate was written")
    if not codec_files(base.directory):
        raise ValueError("Reference codec is missing; cannot create an integrity-verified copy")
    for p in base.directory.rglob("*"):
        relative = p.relative_to(base.directory)
        if p.is_symlink() and not any(part.startswith(".") for part in relative.parts):
            raise ValueError("Symlinked checkpoint assets are unsupported; use a self-contained source copy")
    output_root = Path(output_root).resolve()
    if output_root == base.directory.resolve() or base.directory.resolve() in output_root.parents:
        raise ValueError("Output must not be inside the source checkpoint")
    required = sum(p.stat().st_size for p in base.directory.rglob("*") if p.is_file())
    if shutil.disk_usage(output_root).free < required + 512*1024**2:
        raise ValueError("Not enough free disk space for a full checkpoint copy")
    folder = output_root/("candidate-"+uuid.uuid4().hex)
    folder.mkdir()
    try:
        for p in base.directory.rglob("*"):
            relative = p.relative_to(base.directory)
            if any(part.startswith(".") for part in relative.parts) or p.is_symlink():
                continue
            if p.is_file() and p.suffix not in {".gguf", ".log", ".wav"}:
                target = folder/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
        a, _ = base.tensors[name]["data_offsets"]
        with (folder/"model.safetensors").open("r+b") as f:
            f.seek(base.start+a)
            f.write(raw)
        verification = compare(base, Checkpoint(folder))
        recipe.update(verification=verification, model_sha256=sha256_file(folder/"model.safetensors"),
                      base_tensor_sha256=base.digest(name), source_tensor_sha256=candidate.digest(name),
                      base_checkpoint=base.directory.name, source_checkpoint=candidate.directory.name,
                      created_at=datetime.now(timezone.utc).isoformat(), evaluation_status="not evaluated")
        if not verification["integrity_passed"] or verification["changed_count"] != 1:
            raise ValueError("Copied candidate failed the integrity gate")
        (folder/"weight-lab-recipe.json").write_text(json.dumps(recipe, indent=2, allow_nan=False), encoding="utf-8")
        return dict(candidate=folder.name, recipe=recipe)
    except Exception as exc:
        (folder/"FAILED.json").write_text(json.dumps(dict(error=str(exc))), encoding="utf-8")
        raise


class Lab:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.output = self.root/"outputs/weight-lab"
        self.output.mkdir(parents=True, exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="weight-lab")
        self.lock = threading.Lock()
        self.jobs = {}
        self.token = secrets.token_urlsafe(32)
        self.studies = StudyStore(self.output / "studies")
        self.studies.recover_interrupted()
        self.processes = {}
        self.cancelled = set()

    def catalog(self):
        result = []
        models = self.root/"models"
        for p in sorted(models.glob("*/model.safetensors")):
            if not p.resolve().is_relative_to(models.resolve()):
                continue
            try:
                c = Checkpoint(p.parent)
                result.append(dict(id=p.parent.name, tensors=len(c.tensors),
                                   parameters=sum(math.prod(v["shape"]) for v in c.tensors.values()),
                                   bytes=p.stat().st_size, codec=bool(codec_files(p.parent))))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                result.append(dict(id=p.parent.name, error=str(exc)))
        return result

    def checkpoint(self, model):
        if not isinstance(model, str) or model not in {x["id"] for x in self.catalog() if "error" not in x}:
            raise ValueError("Unknown local checkpoint")
        return Checkpoint(self.root/"models"/model)

    def architecture(self, model):
        checkpoint = self.checkpoint(model)
        config_path = checkpoint.directory / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        layer_types = config.get("text_config", {}).get("layer_types", [])
        inventory = checkpoint.inventory()
        layer_ids = {row["layer"] for row in inventory if row["layer"] is not None}
        layer_ids.update(range(len(layer_types)))
        layers = []
        for index in sorted(layer_ids):
            rows = [row for row in inventory if row["layer"] == index]
            layers.append({
                "index": index,
                "kind": layer_types[index] if index < len(layer_types) else "unknown",
                "tensors": len(rows),
                "parameters": sum(row["parameters"] for row in rows),
            })
        return {
            "model": model,
            "layers": layers,
            "components": sorted({row["component"] for row in inventory}),
            "has_codec": bool(codec_files(checkpoint.directory)),
            "scope": "Checkpoint structure, not activation measurements",
        }

    def trace_history(self):
        reports = []
        paths = sorted(self.output.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in paths[:500]:
            if not re.fullmatch(r"[a-f0-9]{32}", path.stem):
                continue
            if path.stat().st_size > 16 * 1024**2:
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                result = record.get("result", {})
                if result.get("schema") != "turnwave.activation_trace.v1":
                    continue
                reports.append({
                    "id": path.stem,
                    "model": result["runs"][0]["model"],
                    "paired": len(result["runs"]) == 2,
                    "tokens": len(result["tokens"]),
                    "created_at": record.get("created_at", ""),
                })
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                continue
            if len(reports) == 20:
                break
        return reports

    def saved_trace(self, identifier):
        if not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise ValueError("Invalid trace identifier")
        path = self.output / (identifier + ".json")
        if path.stat().st_size > 16 * 1024**2:
            raise ValueError("Trace report exceeds the display limit")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("result", {}).get("schema") != "turnwave.activation_trace.v1":
            raise ValueError("This report is not an activation trace")
        return record

    def run_trace(self, identifier, request, progress):
        """Run optional ML dependencies in a short-lived, CPU-only process."""
        return self.run_worker(identifier, request, progress, "scripts.weight_lab_trace", 300,
                               "measured_activations")

    def run_worker(self, identifier, request, progress, module, timeout_s, evidence_class):
        worker_python = self.root / ".venv-heretic" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not worker_python.exists():
            worker_python = Path(sys.executable)
        request_path = self.output / (identifier + ".trace-request.json")
        result_path = self.output / (identifier + ".trace-result.json")
        log_path = self.output / (identifier + ".trace.stderr.log")
        request_path.write_text(json.dumps(request), encoding="utf-8")
        command = [
            str(worker_python), "-m", module,
            "--root", str(self.root), "--request", str(request_path), "--output", str(result_path),
        ]
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        progress(0, "Starting an isolated CPU worker; no GPU or model generation")
        with log_path.open("w", encoding="utf-8") as log:
            with self.lock:
                if identifier in self.cancelled:
                    raise CancelledError("Run cancelled before CPU worker started")
                process = subprocess.Popen(
                    command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                    stderr=log, text=True, encoding="utf-8", errors="replace",
                )
                self.processes[identifier] = process
            deadline = threading.Timer(timeout_s, process.kill)
            deadline.daemon = True
            deadline.start()
            try:
                for line in process.stdout:
                    try:
                        event = json.loads(line)
                        progress(float(event["progress"]), str(event["message"]))
                    except (ValueError, KeyError, TypeError):
                        continue
                returncode = process.wait()
            finally:
                deadline.cancel()
                process.stdout.close()
                if process.poll() is None:
                    process.kill()
                    process.wait()
                with self.lock:
                    self.processes.pop(identifier, None)
        if identifier in self.cancelled:
            raise CancelledError("Run cancelled; partial files remain local and are not completed evidence")
        if returncode != 0:
            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            detail = lines[-1] if lines else f"The CPU worker exited or reached its {timeout_s // 60}-minute limit"
            raise ValueError("CPU worker failed: " + detail + ". Check the local worker log; no packages are installed automatically.")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("evidence_class") != evidence_class:
            raise ValueError("Worker evidence class does not match the requested job")
        return result

    def cancel_job(self, identifier):
        with self.lock:
            if identifier not in self.jobs:
                raise ValueError("Unknown job")
            job = self.jobs[identifier]
            if job["action"] not in {"trace", "study"}:
                raise ValueError("Only isolated CPU trace and study workers support cancellation")
            if job["status"] not in {"queued", "running"}:
                return dict(job)
            self.cancelled.add(identifier)
            process = self.processes.get(identifier)
            if process and process.poll() is None:
                process.kill()
            job["message"] = "Cancellation requested"
            return dict(job)

    def create_study(self, protocol):
        if not isinstance(protocol, dict):
            raise ValueError("Study protocol must be a JSON object")
        base = self.checkpoint(protocol.get("base"))
        candidate = self.checkpoint(protocol.get("candidate"))
        name = protocol.get("tensor")
        if name not in base.tensors:
            raise ValueError("Unknown reference tensor")
        compatible(base, candidate, name)
        shape = base.tensors[name]["shape"]
        if len(shape) != 2 or math.prod(shape) > MAX_MATRIX:
            raise ValueError("Choose a matrix within the interactive limit")
        return self.studies.create(protocol)

    def study_report(self, study_id, run_id):
        study = self.studies.read(study_id)
        run = next((run for run in study["runs"] if run["id"] == run_id and run["status"] == "done"), None)
        if run is None:
            raise ValueError("No completed study run with that identifier")
        path = self.output / (run_id + ".json")
        if sha256_file(path) != run["report_sha256"]:
            raise ValueError("Saved report hash differs; do not trust these measurements")
        return json.loads(path.read_text(encoding="utf-8"))

    def submit(self, request):
        if not isinstance(request, dict):
            raise ValueError("Request must be a JSON object")
        action = request.get("action")
        if action not in {"inspect", "compare", "audit", "preview", "export", "trace", "study"}:
            raise ValueError("Unknown job action")
        if action == "export" and request.get("confirm_copy") is not True:
            raise ValueError("Confirm the full checkpoint copy before exporting")
        if action == "trace":
            if request.get("confirm_trace") is not True:
                raise ValueError("Confirm CPU inference and local prompt storage before tracing")
            prompt = request.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
                raise ValueError("Enter 1 to 2000 characters of text")
            max_tokens = request.get("max_tokens", 64)
            if type(max_tokens) is not int or not 1 <= max_tokens <= 96:
                raise ValueError("Prompt token limit must be 1 to 96")
        study = None
        if action == "study":
            if request.get("confirm_study") is not True:
                raise ValueError("Confirm CPU inference and storage of the study cases")
            study = self.studies.read(request.get("study_id"))
            request = {
                "action": "study", "study_id": study["id"],
                "phase": request.get("phase"), "protocol": study["protocol"],
                "base": study["protocol"]["base"], "candidate": study["protocol"]["candidate"],
                "tensor": study["protocol"]["tensor"],
            }
            prior = next((run for run in study["runs"] if run["status"] == "done"), None)
            if prior:
                report_path = self.output / prior["report"]
                if sha256_file(report_path) != prior["report_sha256"]:
                    raise ValueError("Prior study report hash differs; cannot establish comparable inputs")
                previous = json.loads(report_path.read_text(encoding="utf-8"))["result"]
                request["expected_provenance"] = previous["provenance"]
        base = self.checkpoint(request.get("base"))
        candidate = self.checkpoint(request.get("candidate")) if request.get("candidate") else None
        if action in {"compare", "preview", "export"} and candidate is None:
            raise ValueError("Select a candidate checkpoint")
        if action == "trace" and request.get("trace_candidate") and candidate is None:
            raise ValueError("Select a comparison checkpoint for a paired trace")
        with self.lock:
            if any(v["status"] in {"queued", "running"} for v in self.jobs.values()):
                raise ValueError("A CPU job is already active; wait before starting another")
            identifier = uuid.uuid4().hex
            if study:
                self.studies.begin_run(study["id"], identifier, request["phase"])
            self.jobs[identifier] = dict(id=identifier, action=action, status="queued", progress=0,
                                         message="Waiting for CPU worker", request=request,
                                         created_at=datetime.now(timezone.utc).isoformat())
        self.executor.submit(self._run, identifier, request, base, candidate)
        return identifier

    def _run(self, identifier, request, base, candidate):
        def update(**fields):
            with self.lock:
                self.jobs[identifier].update(fields)

        def progress(value, name):
            update(progress=value, message=name)

        update(status="running", message="Reading tensor payloads on CPU")
        if request["action"] == "study":
            self.studies.update_run(request["study_id"], identifier, status="running")
        start = time.monotonic()
        try:
            provenance = execution_provenance(self.root)
            action, name = request["action"], request.get("tensor")
            options = dict(method=request.get("method", "scale"), alpha=request.get("alpha", .5),
                           rank=request.get("rank", 4), seed=request.get("seed", 42))
            if action == "compare":
                result = compare(base, candidate, progress)
            elif action == "audit":
                result = audit(base, progress)
            elif action == "inspect":
                result = inspect_tensor(base, name, candidate, rank=int(request.get("rank", 16)))
            elif action == "preview":
                result = experiment(base, candidate, name, **options)[1]
            elif action == "trace":
                result = self.run_trace(identifier, request, progress)
            elif action == "study":
                result = self.run_worker(identifier, request, progress, "scripts.weight_lab_study", 900,
                                         "measured_direction_study")
                if result.get("complete") is not True:
                    raise ValueError("Incomplete worker result cannot be recorded as a completed study")
            else:
                progress(.05, "Copying checkpoint, applying one tensor edit, then verifying every tensor")
                result = materialize(base, candidate, name, self.output, **options)
            base.assert_unchanged()
            if candidate:
                candidate.assert_unchanged()
            evidence_class = {"trace": "measured_activations", "study": "measured_direction_study"}.get(action, "weight_diagnostic")
            record = dict(schema="turnwave.weight_lab.v1", evidence_class=evidence_class,
                          created_at=datetime.now(timezone.utc).isoformat(),
                          request=request, result=result, execution_provenance=provenance,
                          elapsed_s=time.monotonic()-start)
            (self.output/(identifier+".json")).write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
            if action == "study":
                self.studies.update_run(request["study_id"], identifier, status="done",
                                        report=identifier + ".json",
                                        report_sha256=sha256_file(self.output / (identifier + ".json")),
                                        elapsed_s=record["elapsed_s"])
            update(status="done", progress=1, message="Complete", result=result,
                   elapsed_s=record["elapsed_s"], report=identifier+".json")
        except Exception as exc:
            status = "cancelled" if isinstance(exc, CancelledError) else "error"
            elapsed = time.monotonic() - start
            update(status=status, message=str(exc), elapsed_s=elapsed)
            if request["action"] == "study":
                self.studies.update_run(request["study_id"], identifier, status=status,
                                        message=str(exc), elapsed_s=elapsed)

    def job(self, identifier):
        with self.lock:
            if identifier not in self.jobs:
                raise ValueError("Unknown job")
            return dict(self.jobs[identifier])


def codec_files(directory):
    return list((Path(directory)/"audio_tokenizer").glob("*.safetensors"))


def handler(lab):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, status, data, content_type="application/json"):
            raw = json.dumps(data, allow_nan=False).encode() if content_type == "application/json" else data
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(raw)

        def trusted_host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if not self.trusted_host():
                return self.respond(403, dict(error="Use the printed loopback URL"))
            route = urlsplit(self.path).path
            try:
                if route == "/api/catalog":
                    return self.respond(200, dict(models=lab.catalog(), token=lab.token))
                if route.startswith("/api/inventory/"):
                    return self.respond(200, lab.checkpoint(route.rsplit("/", 1)[-1]).inventory())
                if route.startswith("/api/architecture/"):
                    return self.respond(200, lab.architecture(route.rsplit("/", 1)[-1]))
                if route == "/api/traces":
                    return self.respond(200, lab.trace_history())
                if route.startswith("/api/traces/"):
                    return self.respond(200, lab.saved_trace(route.rsplit("/", 1)[-1]))
                if route == "/api/studies":
                    return self.respond(200, lab.studies.list())
                if route.startswith("/api/studies/") and "/runs/" in route:
                    parts = route.split("/")
                    if len(parts) != 6 or parts[4] != "runs":
                        raise ValueError("Invalid study report route")
                    return self.respond(200, lab.study_report(parts[3], parts[5]))
                if route.startswith("/api/studies/"):
                    return self.respond(200, lab.studies.read(route.rsplit("/", 1)[-1]))
                if route.startswith("/api/jobs/"):
                    return self.respond(200, lab.job(route.rsplit("/", 1)[-1]))
                if route.startswith("/api/reports/"):
                    name = route.rsplit("/", 1)[-1]
                    if not re.fullmatch(r"[a-f0-9]{32}\.json", name):
                        raise ValueError("Invalid report name")
                    return self.respond(200, (lab.output/name).read_bytes(), "application/octet-stream")
                assets = {"/": ("index.html", "text/html; charset=utf-8"),
                          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                          "/activation_view.js": ("activation_view.js", "text/javascript; charset=utf-8"),
                          "/charts.js": ("charts.js", "text/javascript; charset=utf-8"),
                          "/study_view.js": ("study_view.js", "text/javascript; charset=utf-8"),
                          "/style.css": ("style.css", "text/css; charset=utf-8"),
                          "/tokens.css": ("tokens.css", "text/css; charset=utf-8"),
                          "/base.css": ("base.css", "text/css; charset=utf-8")}
                if route in assets:
                    file, mime = assets[route]
                    return self.respond(200, (WEB/file).read_bytes(), mime)
                return self.respond(404, dict(error="Not found"))
            except (ValueError, KeyError, TypeError) as exc:
                self.respond(400, dict(error=str(exc)))
            except OSError:
                self.respond(404, dict(error="File not found"))

        def do_POST(self):
            origin = self.headers.get("Origin")
            expected = f"http://127.0.0.1:{self.server.server_port}"
            if not self.trusted_host() or origin not in (None, expected) or self.headers.get("X-Lab-Token") != lab.token:
                return self.respond(403, dict(error="Untrusted request"))
            try:
                route = urlsplit(self.path).path
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 16384:
                    raise ValueError("Request must be between 1 and 16384 bytes")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("Request must be a JSON object")
                if route == "/api/studies":
                    return self.respond(201, lab.create_study(request))
                if route.startswith("/api/studies/") and route.endswith("/notes"):
                    identifier = route.split("/")[-2]
                    return self.respond(201, lab.studies.add_note(identifier, request.get("run_id"), request.get("text")))
                if route.startswith("/api/jobs/") and route.endswith("/cancel"):
                    return self.respond(200, lab.cancel_job(route.split("/")[-2]))
                if route == "/api/jobs":
                    return self.respond(202, dict(id=lab.submit(request)))
                return self.respond(404, dict(error="Not found"))
            except (ValueError, KeyError, TypeError) as exc:
                self.respond(400, dict(error=str(exc)))
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8110)
    args = parser.parse_args()
    lab = Lab()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(lab))
    print(f"Weight Lab: http://127.0.0.1:{server.server_port}/", flush=True)
    print("Originals read-only. CPU activation tracing is opt-in. No GPU or automatic promotion.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        lab.executor.shutdown(wait=True)


if __name__ == "__main__":
    main()
