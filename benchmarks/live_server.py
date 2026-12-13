"""Verify the local launcher process before attributing results to a GGUF."""

import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit

from benchmarks.provenance import _default_fetch_json, sha256_file


def _processes():
    # Read NUL-separated argv, not ps output: paths may contain spaces.
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if (proc / "comm").read_text().strip() != "llama-server":
                continue
            yield (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
        except OSError:
            continue


def _local_processes():
    if os.name != "nt":
        return list(_processes())
    # The Windows launcher runs llama.cpp inside Ubuntu. Reuse this reader
    # there without requiring a second installation of Turnwave.
    import inspect

    script = "from pathlib import Path\nimport json\n" + inspect.getsource(_processes)
    script += "\nprint(json.dumps(list(_processes())))"
    result = subprocess.run(
        ["wsl", "-d", "Ubuntu", "--exec", "python3", "-"],
        input=script.encode(), capture_output=True, check=True, timeout=15,
    )
    return json.loads(result.stdout)


def local_path(value):
    value = str(value)
    if os.name == "nt":
        value = re.sub(r"^/mnt/([a-z])/", r"\1:/", value)
    return Path(value).resolve()


def _flag(argv, *names):
    values = [argv[i + 1] for i, arg in enumerate(argv[:-1]) if arg in names]
    if len(values) != 1:
        raise ValueError(f"Expected one {names[0]} argument on the local llama-server")
    return values[0]


def verify_server(url, model_path=None, projector_path=None):
    endpoint = urlsplit(url)
    if (endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "localhost"}
            or endpoint.username or endpoint.password or endpoint.path or endpoint.query or endpoint.fragment):
        raise ValueError("Expected the local launcher URL, e.g. http://127.0.0.1:8090")
    matches = [args for args in _local_processes()
               if "--port" in args and _flag(args, "--port") == str(endpoint.port or 80)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one local llama-server on {url}")
    args = matches[0]
    model = local_path(_flag(args, "-m", "--model"))
    projector = local_path(_flag(args, "-mm", "--mmproj"))
    for requested, actual in ((model_path, model), (projector_path, projector)):
        if requested is not None and local_path(requested) != actual:
            raise ValueError(f"Requested '{requested}' but llama-server loaded '{actual}'")
        if not actual.is_file():
            raise ValueError(f"Cannot hash the live artifact: {actual}")
    ids = [row["id"] for row in _default_fetch_json(url + "/v1/models")["data"]]
    if len(ids) != 1 or ids[0] not in (model.name, model.stem, _flag(args, "-m", "--model")):
        raise ValueError(f"Server models {ids} disagree with {model.name}")
    return model, projector, ids[0]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check a local Turnwave server before reuse")
    parser.add_argument("url")
    parser.add_argument("model")
    parser.add_argument("projector")
    args = parser.parse_args()
    try:
        model, projector, served = verify_server(args.url, args.model, args.projector)
        print(f"Verified server: {served} (GGUF SHA-256: {sha256_file(model)})")
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
