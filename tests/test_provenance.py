"""Tests for benchmarks/provenance.py. All git, nvidia-smi and HTTP calls are faked."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import provenance
from benchmarks.provenance import collect_provenance, sha256_file

ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

EXPECTED_KEYS = {
    "git_commit",
    "git_dirty",
    "model_sha256",
    "projector_sha256",
    "dataset_sha256",
    "seed",
    "hardware",
    "server_props",
    "server_model_path",
    "system_prompt_sha256",
}


class FakeRun:
    """Stands in for subprocess.run. Maps the command's first two args to (returncode, stdout)."""

    def __init__(self, responses=None, raise_on=None):
        self.responses = responses or {}
        self.raise_on = raise_on or set()
        self.calls = []

    def __call__(self, args, **kwargs):
        self.calls.append(list(args))
        key = " ".join(args[:2])
        if key in self.raise_on:
            raise OSError("command not found")
        returncode, stdout = self.responses.get(key, (1, ""))
        return subprocess.CompletedProcess(args, returncode, stdout=stdout, stderr="")


def _healthy_run(dirty=""):
    return FakeRun(
        {
            "git rev-parse": (0, "abc123def\n"),
            "git status": (0, dirty),
            "nvidia-smi --query-gpu=name": (0, "NVIDIA GeForce RTX 3050 Laptop GPU\n"),
        }
    )


def test_sha256_file_matches_known_digest(tmp_path):
    path = tmp_path / "abc.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == ABC_SHA256


def test_sha256_file_handles_multiple_chunks(tmp_path):
    data = b"\x5a" * (9 * 1024 * 1024 + 17)  # spans three 4 MiB reads
    path = tmp_path / "big.bin"
    path.write_bytes(data)
    assert sha256_file(str(path)) == hashlib.sha256(data).hexdigest()


def test_collect_returns_exactly_the_documented_keys(tmp_path):
    result = collect_provenance(run=_healthy_run(), system_prompt="hi")
    assert set(result) == EXPECTED_KEYS


def test_git_clean_tree(tmp_path):
    result = collect_provenance(run=_healthy_run(dirty=""))
    assert result["git_commit"] == "abc123def"
    assert result["git_dirty"] is False


def test_git_dirty_tree(tmp_path):
    result = collect_provenance(run=_healthy_run(dirty=" M src/app.py\n"))
    assert result["git_dirty"] is True


def test_git_failure_gives_none_for_both():
    run = FakeRun({"git rev-parse": (128, ""), "nvidia-smi --query-gpu=name": (0, "GPU\n")})
    result = collect_provenance(run=run)
    assert result["git_commit"] is None
    assert result["git_dirty"] is None


def test_git_missing_binary_gives_none_for_both():
    run = FakeRun(raise_on={"git rev-parse"})
    result = collect_provenance(run=run)
    assert result["git_commit"] is None
    assert result["git_dirty"] is None


def test_git_status_failure_gives_none_for_both():
    run = FakeRun({"git rev-parse": (0, "abc123def\n"), "git status": (128, "")})
    result = collect_provenance(run=run)
    assert result["git_commit"] is None
    assert result["git_dirty"] is None


def test_no_real_subprocess_is_called(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("real subprocess.run must not be used when run is injected")

    monkeypatch.setattr(provenance.subprocess, "run", boom)
    collect_provenance(run=_healthy_run())


def test_server_props_fetched_from_props_endpoint():
    seen = []

    def fetch(url):
        seen.append(url)
        return {"model_path": "/models/lfm3.gguf", "n_ctx": 1280}

    result = collect_provenance(
        server_url="http://127.0.0.1:8090", fetch_json=fetch, run=_healthy_run()
    )
    assert seen == ["http://127.0.0.1:8090/props"]
    assert result["server_props"] == {"model_path": "/models/lfm3.gguf", "n_ctx": 1280}
    assert result["server_model_path"] == "/models/lfm3.gguf"


def test_server_props_none_without_server_url():
    def fetch(url):
        raise AssertionError("must not fetch without a server_url")

    result = collect_provenance(fetch_json=fetch, run=_healthy_run())
    assert result["server_props"] is None
    assert result["server_model_path"] is None


def test_server_model_path_none_when_key_absent():
    result = collect_provenance(
        server_url="http://127.0.0.1:8090",
        fetch_json=lambda url: {"n_ctx": 1280},
        run=_healthy_run(),
    )
    assert result["server_props"] == {"n_ctx": 1280}
    assert result["server_model_path"] is None


def test_server_fetch_error_propagates():
    def fetch(url):
        raise ConnectionError("server down")

    with pytest.raises(ConnectionError):
        collect_provenance(server_url="http://127.0.0.1:8090", fetch_json=fetch, run=_healthy_run())


def test_system_prompt_hash_of_text():
    result = collect_provenance(run=_healthy_run(), system_prompt="You are helpful.")
    assert result["system_prompt_sha256"] == hashlib.sha256("You are helpful.".encode("utf-8")).hexdigest()


def test_system_prompt_hash_of_empty_string_is_hash_of_empty():
    result = collect_provenance(run=_healthy_run(), system_prompt="")
    assert result["system_prompt_sha256"] == EMPTY_SHA256


def test_system_prompt_none_gives_none():
    result = collect_provenance(run=_healthy_run(), system_prompt=None)
    assert result["system_prompt_sha256"] is None


def test_file_hashes_recorded(tmp_path):
    model = tmp_path / "model.gguf"
    projector = tmp_path / "mmproj.gguf"
    dataset = tmp_path / "data.json"
    model.write_bytes(b"abc")
    projector.write_bytes(b"abc")
    dataset.write_bytes(b"abc")
    result = collect_provenance(
        model_path=model,
        projector_path=projector,
        dataset_path=dataset,
        seed=1234,
        run=_healthy_run(),
    )
    assert result["model_sha256"] == ABC_SHA256
    assert result["projector_sha256"] == ABC_SHA256
    assert result["dataset_sha256"] == ABC_SHA256
    assert result["seed"] == 1234


def test_missing_files_give_none_not_exception(tmp_path):
    result = collect_provenance(
        model_path=tmp_path / "missing.gguf",
        projector_path=tmp_path / "missing-mmproj.gguf",
        dataset_path=tmp_path / "missing.json",
        run=_healthy_run(),
    )
    assert result["model_sha256"] is None
    assert result["projector_sha256"] is None
    assert result["dataset_sha256"] is None


def test_unspecified_paths_give_none():
    result = collect_provenance(run=_healthy_run())
    assert result["model_sha256"] is None
    assert result["projector_sha256"] is None
    assert result["dataset_sha256"] is None
    assert result["seed"] is None


def test_hardware_records_platform_and_gpu_name(monkeypatch):
    monkeypatch.setattr(provenance.platform, "platform", lambda: "Windows-11-test")
    monkeypatch.setattr(provenance.platform, "processor", lambda: "Fake CPU")
    result = collect_provenance(run=_healthy_run())
    assert result["hardware"] == {
        "platform": "Windows-11-test",
        "processor": "Fake CPU",
        "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU",
    }


def test_gpu_none_when_nvidia_smi_fails(monkeypatch):
    monkeypatch.setattr(provenance.platform, "platform", lambda: "p")
    monkeypatch.setattr(provenance.platform, "processor", lambda: "c")
    run = FakeRun({"git rev-parse": (0, "abc\n"), "git status": (0, "")})
    result = collect_provenance(run=run)
    assert result["hardware"]["gpu"] is None
    assert result["hardware"]["platform"] == "p"


def test_gpu_none_when_nvidia_smi_missing():
    run = FakeRun(raise_on={"nvidia-smi --query-gpu=name"})
    result = collect_provenance(run=run)
    assert result["hardware"]["gpu"] is None
