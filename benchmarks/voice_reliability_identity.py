"""Capture live Turnwave server identity from inside its local Linux host."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from benchmarks.live_server import _flag, _local_processes, local_path, verify_server
from benchmarks.provenance import collect_provenance, sha256_file

MODEL_SHA256 = "9f8d30e9d4fd7a9349d586e077988229b3ca0a0e4ad730897563d1eccc9893e2"
PROJECTOR_SHA256 = "0a746c0794782a16d4456b230c2a0b5888a2d94a6677211edbed7d7a4177a39a"
MODEL_DIR = "models/LFM3-Omni-2B-GGUF"
MODEL_NAME = "LFM3-Omni-2B-Q4_K_M.gguf"
PROJECTOR_NAME = "mmproj-LFM3-Omni-2B-Q4_K_M.gguf"
RUNNER = "models/runner/llama-b12032-cuda/files/llama-b12032/llama-server"
URL = "http://127.0.0.1:8091"


def collect(url, model, projector, runner):
    model, projector, served_id = verify_server(url, model, projector)
    port = str(urlsplit(url).port or 80)
    matches = [args for args in _local_processes() if "--port" in args and _flag(args, "--port") == port]
    if len(matches) != 1 or local_path(matches[0][0]) != local_path(runner):
        raise ValueError("Could not identify the requested runner on the verified port")
    observed = collect_provenance(server_url=url, model_path=model, projector_path=projector)
    props = observed["server_props"]
    defaults = props.get("default_generation_settings") or {}
    settings = defaults.get("params", defaults)
    if (local_path(props["model_path"]) != model or settings.get("temperature") != 0
            or not props.get("build_info", "").startswith("b12032-")):
        raise ValueError("Server build, model path or temperature differs from the pinned setup")
    if (observed["model_sha256"], observed["projector_sha256"]) != (MODEL_SHA256, PROJECTOR_SHA256):
        raise ValueError("Live artifacts do not match the pinned GGUF and projector")
    return {**observed, "url": url, "served_id": served_id,
            "server_reported_seed": settings.get("seed"), "runner_path": str(local_path(runner)),
            "runner_sha256": sha256_file(local_path(runner)), "launch_argv": matches[0]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    for name in ("model", "projector", "runner", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    if os.name != "posix":
        parser.error("Collect the identity inside the Linux host running llama-server")
    record = collect(args.url, args.model, args.projector, args.runner)
    data = (json.dumps(record, indent=2) + "\n").encode()
    temporary = args.out.with_suffix(".tmp")
    with temporary.open("xb") as stream:
        stream.write(data)
    os.replace(temporary, args.out)


if __name__ == "__main__":
    main()
