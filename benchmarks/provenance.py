"""Run provenance: record what a benchmark result was measured on.

Every benchmark JSON should carry the dict returned by ``collect_provenance``
(AGENTS.md section 3). All external effects (git, nvidia-smi, HTTP) are
injectable so tests never touch the network, git or the GPU.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping

REPO_ROOT = Path(__file__).resolve().parent.parent
_CHUNK_SIZE = 4 * 1024 * 1024
_HTTP_TIMEOUT_S = 10


def sha256_file(path: str | Path) -> str:
    """Return the hex SHA-256 of a file, read in 4 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_or_none(path: str | Path | None) -> str | None:
    if path is None:
        return None
    try:
        return sha256_file(path)
    except OSError:
        return None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _default_fetch_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT_S) as response:
        return json.loads(response.read().decode("utf-8"))


def _git_info(run: Callable[..., Any]) -> tuple[str | None, bool | None]:
    try:
        head = run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        if head.returncode != 0:
            return None, None
        status = run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        if status.returncode != 0:
            return None, None
    except (OSError, subprocess.SubprocessError):
        return None, None
    commit = head.stdout.strip() or None
    dirty = bool(status.stdout.strip())
    return commit, dirty


def _gpu_name(run: Callable[..., Any]) -> str | None:
    try:
        result = run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        if line.strip():
            return line.strip()
    return None


def collect_provenance(
    *,
    server_url: str | None = None,
    model_path: str | Path | None = None,
    projector_path: str | Path | None = None,
    dataset_path: str | Path | None = None,
    seed: int | None = None,
    system_prompt: str | None = None,
    run: Callable[..., Any] = subprocess.run,
    fetch_json: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Collect the provenance block for one benchmark run.

    Returns a dict with exactly these keys: git_commit, git_dirty,
    model_sha256, projector_sha256, dataset_sha256, seed, hardware,
    server_props, server_model_path, system_prompt_sha256.
    """
    git_commit, git_dirty = _git_info(run)

    server_props: Mapping[str, Any] | None = None
    if server_url is not None:
        fetch = fetch_json if fetch_json is not None else _default_fetch_json
        server_props = fetch(server_url.rstrip("/") + "/props")

    server_model_path = None
    if isinstance(server_props, Mapping) and "model_path" in server_props:
        server_model_path = server_props.get("model_path")

    if system_prompt is None:
        system_prompt_sha256 = None
    else:
        system_prompt_sha256 = _sha256_text(system_prompt)

    hardware = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "gpu": _gpu_name(run),
    }

    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "model_sha256": _sha256_or_none(model_path),
        "projector_sha256": _sha256_or_none(projector_path),
        "dataset_sha256": _sha256_or_none(dataset_path),
        "seed": seed,
        "hardware": hardware,
        "server_props": dict(server_props) if isinstance(server_props, Mapping) else server_props,
        "server_model_path": server_model_path,
        "system_prompt_sha256": system_prompt_sha256,
    }
