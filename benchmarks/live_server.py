"""Verify the local launcher process before attributing results to a GGUF."""

import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit

from benchmarks.provenance import _WSL_UNC_ROOT, _default_fetch_json, sha256_file

_MNT_PATH = re.compile(r"^/mnt/([A-Za-z])(?:/(.*))?$")
_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")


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


def _local_path(value, *, windows):
    text = str(value)
    if not windows:
        return Path(text).resolve()
    if text.startswith(("\\\\", "//")):
        # Native UNC paths are returned verbatim: Path.resolve() could contact
        # the share. Only our own WSL share needs traversal validation.
        normalized = text.replace("/", "\\")
        if normalized.casefold().startswith(_WSL_UNC_ROOT.casefold()):
            if ".." in normalized.split("\\"):
                raise ValueError(f"Refusing '..' in WSL artifact path: {text}")
        return Path(normalized)
    if text.startswith("/"):
        if "\\" in text:
            raise ValueError(f"Refusing backslash in WSL artifact path: {text}")
        segments = [part for part in text.split("/") if part not in ("", ".")]
        if ".." in segments:
            raise ValueError(f"Refusing '..' in WSL artifact path: {text}")
        mounted = _MNT_PATH.fullmatch(text)
        if mounted:
            drive, rest = mounted.group(1), mounted.group(2) or ""
            return Path(f"{drive}:/{rest}").resolve()
        return Path(_WSL_UNC_ROOT + "".join(f"\\{part}" for part in segments))
    return Path(text).resolve()


def local_path(value):
    return _local_path(value, windows=os.name == "nt")


def _is_file(path):
    try:
        return Path(path).is_file()
    except OSError:
        return False


def _is_wsl_path(path):
    text = str(path).replace("/", "\\").casefold()
    root = _WSL_UNC_ROOT.casefold()
    return text == root or text.startswith(root + "\\")


def _staged_equivalent(requested, actual):
    """Allow a staged ext4 copy only when it is byte-identical to the request.

    Different native paths, network shares and missing artifacts are never
    treated as equivalent. The process path must be the WSL UNC mapping.
    """
    if not _is_wsl_path(actual) or str(requested).startswith(("\\\\", "//")):
        return False
    if not _is_file(requested) or not _is_file(actual):
        return False
    try:
        return sha256_file(requested) == sha256_file(actual)
    except OSError:
        return False


def _artifact_argument(value):
    if os.name == "nt":
        absolute = bool(_WINDOWS_DRIVE.match(value)) or value.startswith(("/", "\\\\"))
    else:
        absolute = value.startswith("/")
    if not absolute:
        raise ValueError(f"llama-server process uses a relative artifact path: {value}")
    return value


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
    model_arg = _artifact_argument(_flag(args, "-m", "--model"))
    projector_arg = _artifact_argument(_flag(args, "-mm", "--mmproj"))
    model = local_path(model_arg)
    projector = local_path(projector_arg)
    for requested, actual in ((model_path, model), (projector_path, projector)):
        if requested is not None:
            requested_path = local_path(requested)
            if requested_path != actual and not _staged_equivalent(requested_path, actual):
                raise ValueError(f"Requested '{requested}' but llama-server loaded '{actual}'")
        if not _is_file(actual):
            raise ValueError(f"Cannot hash the live artifact: {actual}")
    ids = [row["id"] for row in _default_fetch_json(url + "/v1/models")["data"]]
    if len(ids) != 1 or ids[0] not in (model.name, model.stem, model_arg):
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
