"""Isolated CPU text-prefill tracer for Weight Lab; no GPU, generation or training."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

PREFIX = "model.language_model."
MAX_TOKENS = 96


def backbone_config(config):
    """Ignore serialization metadata, but retain every architectural setting."""
    metadata = {
        "_name_or_path", "dtype", "id2label", "label2id", "architectures", "problem_type",
        "output_attentions", "output_hidden_states", "return_dict",
    }
    result = {key: value for key, value in config.items() if key not in metadata}
    for key, default in {"chunk_size_feed_forward": 0, "is_encoder_decoder": False}.items():
        if result.get(key, default) == default:
            result.pop(key, None)
    return result


def activation_summary(values, reference=None):
    """Summarize real [token, channel] activations without thresholding 'on/off'."""
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Activations must be a finite nonempty token-by-channel matrix")
    rms = np.sqrt(np.square(x.astype(np.float64)).mean(axis=1))
    channels = np.linspace(0, x.shape[1]-1, min(48, x.shape[1]), dtype=int)
    means = np.abs(x).mean(axis=0)
    top = np.argsort(means)[-12:][::-1]
    result = dict(token_rms=rms.tolist(), rms=float(np.sqrt(np.square(rms).mean())),
                  channel_ids=channels.tolist(), channel_values=x[:, channels].tolist(),
                  top_channels=[dict(channel=int(i), mean_abs=float(means[i])) for i in top],
                  max_abs=float(np.abs(x).max()), hidden_size=x.shape[1])
    if reference is not None:
        a = np.asarray(reference, dtype=np.float64)
        if a.shape != x.shape or not np.isfinite(a).all():
            raise ValueError("Paired activation shapes must match")
        d = x-a
        delta_rms = np.sqrt(np.square(d).mean(axis=1))
        denom = np.sqrt(np.square(a).sum(axis=1) * np.square(x.astype(np.float64)).sum(axis=1))
        dot = (a*x).sum(axis=1)
        result.update(token_delta_rms=delta_rms.tolist(),
                      delta_rms=float(np.sqrt(np.square(delta_rms).mean())),
                      token_cosine=[float(v/d) if d else None for v, d in zip(dot, denom)])
    return result


def emit(progress, message):
    print(json.dumps(dict(progress=progress, message=message)), flush=True)


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_implementation(code_dir):
    # Offline flags are set before importing any ML packages.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    import transformers
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    torch.set_num_threads(2)
    torch.manual_seed(42)
    cls = get_class_from_dynamic_module("modeling_lfm3.Lfm3Model", str(code_dir), local_files_only=True)
    return torch, sys.modules[cls.__module__], transformers.__version__


def streamed_forward(
    torch, implementation, config, tensors, token_ids,
    reference=None, progress=lambda *_: None, prepare_layer=None, record_activations=True,
):
    """Run the shipped decoder implementation one layer at a time on CPU.

    Only embedding rows needed for the prompt are gathered. Decoder weights are
    assigned from the read-only safetensors mapping; no random weights are used.
    """
    ids = torch.tensor([token_ids], dtype=torch.long, device="cpu")
    embedding = tensors.get_tensor(PREFIX+"embed_tokens.weight")
    hidden = embedding.index_select(0, ids[0]).unsqueeze(0)
    del embedding
    positions = torch.arange(len(token_ids), device="cpu").unsqueeze(0)
    rotary = implementation.Lfm3RotaryEmbedding(config=config)
    masks = implementation.create_masks_by_layer_type(config, hidden, None, None, positions)
    position_embeddings = {kind: rotary(hidden, position_ids=positions, layer_type=kind) for kind in rotary.layer_types}
    reports, snapshots = [], []
    for index, kind in enumerate(config.layer_types):
        progress(index/len(config.layer_types), f"Text prefill: layer {index} ({kind})")
        with torch.device("meta"):
            layer = implementation.Lfm3DecoderLayer(config, index)
        prefix = PREFIX+f"layers.{index}."
        expected = set(layer.state_dict())
        actual = {name[len(prefix):] for name in tensors.keys() if name.startswith(prefix)}
        if expected != actual:
            raise ValueError(f"Layer {index} keys differ from the shipped implementation")
        layer.load_state_dict({name: tensors.get_tensor(prefix+name) for name in expected}, strict=True, assign=True)
        layer.eval()
        if any(p.device.type != "cpu" for p in layer.parameters()):
            raise ValueError("Tracer requires CPU-only parameters")
        projections = {}

        def hook(label):
            def record(_module, _inputs, output):
                value = output[0] if isinstance(output, tuple) else output
                projections[label] = np.sqrt(np.square(value.detach().float().cpu().numpy()[0].astype(np.float64)).mean(axis=1)).tolist()
            return record

        handles = [layer.feed_forward.w2.register_forward_hook(hook("ffn_output"))]
        output_projection = layer.conv.out_proj if kind == "conv" else layer.self_attn.o_proj
        handles.append(output_projection.register_forward_hook(hook("operator_output")))
        extra_handles = prepare_layer(index, layer) if prepare_layer else []
        try:
            before = hidden
            hidden = layer(hidden, attention_mask=masks[kind], position_embeddings=position_embeddings.get(kind),
                           position_ids=positions, past_key_values=None, seq_idx=None)
        finally:
            for handle in handles:
                handle.remove()
            for handle in extra_handles:
                handle.remove()
        if record_activations:
            values = hidden.detach().float().cpu().numpy()[0].copy()
            update = (hidden.float()-before.float()).detach().cpu().numpy()[0]
            summary = activation_summary(values, reference[index] if reference is not None else None)
            reports.append(dict(index=index, kind=kind, residual_update_rms=activation_summary(update)["rms"],
                                projections=projections, **summary))
            snapshots.append(values)
        del layer, before
    norm = implementation.Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
    norm.load_state_dict({"weight": tensors.get_tensor(PREFIX+"embedding_norm.weight")}, assign=True)
    final = norm(hidden).detach().float().cpu().numpy()[0].copy()
    return reports, snapshots, final


def trace(request, root, progress=emit):
    root = Path(root).resolve()
    code_dir = root/"models/LFM3-Omni-2B-HF"
    prompt = request.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
        raise ValueError("Enter 1 to 2000 characters of text")
    cap = request.get("max_tokens", 64)
    if type(cap) is not int or not 1 <= cap <= MAX_TOKENS:
        raise ValueError(f"Prompt token limit must be 1 to {MAX_TOKENS}")
    models = [request["base"]]
    if request.get("trace_candidate"):
        if not request.get("candidate"):
            raise ValueError("Choose a comparison checkpoint")
        models.append(request["candidate"])
    directories = []
    for model in models:
        directory = root/"models"/model
        if not isinstance(model, str) or directory.parent != root/"models" or not directory.resolve().is_relative_to((root/"models").resolve()):
            raise ValueError("Unknown local checkpoint")
        directories.append(directory)
    config_data = [json.loads((p/"config.json").read_text(encoding="utf-8"))["text_config"] for p in directories]
    shared_config = backbone_config(config_data[0])
    if any(backbone_config(config) != shared_config for config in config_data):
        raise ValueError("Paired tracing requires matching text-backbone configurations")
    progress(.01, "Loading offline CPU tracing libraries")
    torch, impl, transformers_version = load_implementation(code_dir)
    from safetensors import safe_open
    from tokenizers import Tokenizer

    tokenizer_path = directories[0]/"tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    encoded = tokenizer.encode(prompt)
    ids = encoded.ids
    if not ids or len(ids) > cap:
        raise ValueError(f"Prompt contains {len(ids)} tokens; limit is {cap}. Shorten it; no tokens were silently truncated.")
    config = impl.Lfm3Config(**config_data[0])
    config._attn_implementation = "eager"
    config.use_cache = False
    if config.num_hidden_layers != 24 or len(config.layer_types) != 24:
        raise ValueError("This tracer supports the 24-layer LFM3 backbone")
    runs, reference = [], None
    start = time.monotonic()
    with torch.inference_mode():
        for index, directory in enumerate(directories):
            progress(index/len(directories), f"Reading {directory.name} on CPU")
            path = directory/"model.safetensors"
            st = path.stat()
            signature = (st.st_size, st.st_mtime_ns, st.st_ino)
            model_hash = file_hash(path)
            with safe_open(path, framework="pt", device="cpu") as tensors:
                layers, snapshots, final = streamed_forward(
                    torch, impl, config, tensors, ids, reference=reference,
                    progress=lambda value, message: progress((index+value)/len(directories), message))
            st = path.stat()
            if signature != (st.st_size, st.st_mtime_ns, st.st_ino):
                raise ValueError("Checkpoint changed during tracing; retry with stable inputs")
            runs.append(dict(role="reference" if index == 0 else "candidate", model=directory.name,
                             model_sha256=model_hash, layers=layers, final_norm_rms=activation_summary(final)["rms"]))
            if index == 0:
                reference = snapshots
    return dict(schema="turnwave.activation_trace.v1", evidence_class="measured_activations",
                scope="text_prefill", device="cpu", dtype="checkpoint storage dtype",
                prompt=prompt, tokens=[dict(index=i, id=t, text=encoded.tokens[i]) for i, t in enumerate(ids)],
                input_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                backbone_config_sha256=hashlib.sha256(json.dumps(shared_config, sort_keys=True).encode()).hexdigest(),
                tokenizer_sha256=file_hash(tokenizer_path), layer_types=list(config.layer_types),
                implementation_sha256={p: file_hash(code_dir/p) for p in ("modeling_lfm3.py", "configuration_lfm3.py", "lfm3_conv.py")},
                torch_version=torch.__version__, transformers_version=transformers_version,
                runs=runs, elapsed_s=time.monotonic()-start,
                limitation="Raw text prefill only, without chat framing, generation, audio, vision, or attention matrices. Residual-stream RMS is not importance, sparsity, or causal attribution. Projection norms are measured before downstream normalization.")


def self_test(root):
    """Check the streamed path against the shipped full model on tiny real tensors."""
    import tempfile
    from safetensors.torch import save_file

    torch, impl, _ = load_implementation(Path(root)/"models/LFM3-Omni-2B-HF")
    from safetensors import safe_open

    config = impl.Lfm3Config(hidden_size=16, intermediate_size=32, vocab_size=64,
                            num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
                            head_dim=8, layer_types=["conv", "full_attention", "sliding_attention"],
                            pad_token_id=0, bos_token_id=1, eos_token_id=2, use_cache=False)
    config._attn_implementation = "eager"
    torch.manual_seed(42)
    model = impl.Lfm3Model(config).eval()
    ids = [1, 5, 9, 3]
    with torch.inference_mode(), tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"model.safetensors"
        save_file({PREFIX+k: v.contiguous() for k, v in model.state_dict().items()}, path)
        expected = model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0].float().numpy()
        with safe_open(path, framework="pt", device="cpu") as weights:
            layers, _, actual = streamed_forward(torch, impl, config, weights, ids)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
        assert len(layers) == 3
        assert all(len(row["token_rms"]) == len(ids) for row in layers)
        assert all(set(row["projections"]) == {"operator_output", "ffn_output"} for row in layers)
    print("PASS: streamed CPU forward matches shipped full model (tiny conv/full/sliding fixture).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(args.root)
        return
    if not args.request or not args.output:
        parser.error("--request and --output are required")
    result = trace(json.loads(args.request.read_text(encoding="utf-8")), args.root)
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    emit(1, "Text activation trace complete")


if __name__ == "__main__":
    main()
