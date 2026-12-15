"""Path mapping and staged-artifact checks for WSL-backed llama-server verification."""

import hashlib
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from benchmarks import live_server, provenance


pytestmark = pytest.mark.skipif(os.name != "nt", reason="WSL path mapping is Windows-only")


def _fake_server(monkeypatch, model_arg, projector_arg, served_id, *, staged=True):
    argv = ["llama-server", "--port", "8090", "-m", model_arg, "-mm", projector_arg]
    monkeypatch.setattr(live_server, "_local_processes", lambda: [argv])
    monkeypatch.setattr(
        live_server, "_default_fetch_json", lambda url: {"data": [{"id": served_id}]}
    )
    if staged:
        monkeypatch.setattr(
            live_server,
            "_is_file",
            lambda path: str(path).startswith("\\\\wsl.localhost") or Path(path).is_file(),
        )
    return "http://127.0.0.1:8090"


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _fake_sha256sum(monkeypatch, stdout=b"", stderr=b"", returncode=0):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, returncode, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(provenance.subprocess, "run", run)
    return calls


def test_local_path_maps_mnt_and_ext4_wsl_paths(tmp_path):
    drive = tmp_path.drive.rstrip(":") or "c"
    expected_mount = Path(f"{drive}:/models/model.gguf").resolve()
    assert live_server.local_path(f"/mnt/{drive.lower()}/models/model.gguf") == expected_mount
    expected_unc = Path(r"\\wsl.localhost\Ubuntu\root\turnwave-cache\model.gguf")
    assert live_server.local_path("/root/turnwave-cache/model.gguf") == expected_unc


def test_local_path_preserves_native_and_unc_paths(tmp_path):
    native = tmp_path / "model.gguf"
    assert live_server.local_path(native) == native.resolve()
    share = r"\\example.invalid\share\model.gguf"
    assert live_server.local_path(share) == Path(share)


@pytest.mark.parametrize(
    "bad",
    [
        "/root/../etc/passwd",
        "/mnt/c/../secret.gguf",
        r"\\wsl.localhost\Ubuntu\root\..\Windows\System32\config",
        "/root/..\\..\\Windows",
    ],
)
def test_local_path_rejects_traversal_in_wsl_paths(bad):
    with pytest.raises(ValueError, match="Refusing"):
        live_server.local_path(bad)


def test_verify_server_accepts_staged_paths_with_matching_hashes(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    projector = tmp_path / "mmproj.gguf"
    model.write_bytes(b"model")
    projector.write_bytes(b"projector")
    url = _fake_server(
        monkeypatch,
        "/root/turnwave-cache/model.gguf",
        "/root/turnwave-cache/mmproj.gguf",
        "model.gguf",
    )
    monkeypatch.setattr(live_server, "sha256_file", lambda path: "same")
    model_result, projector_result, served = live_server.verify_server(url, model, projector)
    assert model_result == Path(r"\\wsl.localhost\Ubuntu\root\turnwave-cache\model.gguf")
    assert projector_result == Path(r"\\wsl.localhost\Ubuntu\root\turnwave-cache\mmproj.gguf")
    assert served == "model.gguf"


def test_verify_server_hashes_staged_path_inside_wsl(tmp_path, monkeypatch):
    data = b"staged model bytes"
    model = tmp_path / "model.gguf"
    model.write_bytes(data)
    url = _fake_server(
        monkeypatch,
        "/root/turnwave-cache/model.gguf",
        "/root/turnwave-cache/mmproj.gguf",
        "model.gguf",
    )
    stdout = f"{_digest(data)}  /root/turnwave-cache/model.gguf\n".encode()
    calls = _fake_sha256sum(monkeypatch, stdout)
    live_server.verify_server(url, model)
    assert calls == [
        ["wsl", "-d", "Ubuntu", "--exec", "sha256sum", "--",
         "/root/turnwave-cache/model.gguf"]
    ]


def test_sha256_file_hashes_wsl_path_with_spaces(monkeypatch):
    digest = _digest(b"payload")
    stdout = f"{digest}  /root/turnwave-cache/with space.gguf\n".encode()
    calls = _fake_sha256sum(monkeypatch, stdout)
    assert provenance.sha256_file(
        r"\\wsl.localhost\Ubuntu\root\turnwave-cache\with space.gguf"
    ) == digest
    assert calls == [
        ["wsl", "-d", "Ubuntu", "--exec", "sha256sum", "--",
         "/root/turnwave-cache/with space.gguf"]
    ]


def test_sha256_file_preserves_native_hash(tmp_path, monkeypatch):
    path = tmp_path / "abc.bin"
    path.write_bytes(b"abc")
    calls = _fake_sha256sum(monkeypatch, b"unused\n")
    assert provenance.sha256_file(path) == _digest(b"abc")
    assert calls == []


def test_sha256_file_rejects_wsl_traversal(monkeypatch):
    calls = _fake_sha256sum(monkeypatch, b"unused\n")
    with pytest.raises(OSError, match="malformed"):
        provenance.sha256_file(r"\\wsl.localhost\Ubuntu\root\..\secret")
    assert calls == []


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr"),
    [
        (0, b"", b""),
        (0, b"not-a-digest  /root/x\n", b""),
        (0, b"a" * 64 + b"\n", b""),
        (1, b"", b"sha256sum: /root/x: No such file or directory\n"),
    ],
)
def test_sha256_file_fails_closed_on_bad_wsl_output(
    monkeypatch, returncode, stdout, stderr
):
    calls = _fake_sha256sum(monkeypatch, stdout, stderr, returncode)
    with pytest.raises(OSError):
        provenance.sha256_file(r"\\wsl.localhost\Ubuntu\root\x")
    assert calls


def test_collect_provenance_hashes_wsl_artifacts(monkeypatch):
    digest = _digest(b"model")
    stdout = f"{digest}  /root/turnwave-cache/model.gguf\n".encode()
    calls = _fake_sha256sum(monkeypatch, stdout)
    result = provenance.collect_provenance(
        model_path=r"\\wsl.localhost\Ubuntu\root\turnwave-cache\model.gguf",
        run=lambda *args, **kwargs: SimpleNamespace(returncode=1),
    )
    assert result["model_sha256"] == digest
    assert calls == [
        ["wsl", "-d", "Ubuntu", "--exec", "sha256sum", "--",
         "/root/turnwave-cache/model.gguf"]
    ]


@pytest.mark.parametrize("artifact", ["model", "projector"])
def test_verify_server_rejects_staged_path_hash_mismatch(
    tmp_path, monkeypatch, artifact
):
    model = tmp_path / "model.gguf"
    projector = tmp_path / "mmproj.gguf"
    model.write_bytes(b"model")
    projector.write_bytes(b"projector")
    url = _fake_server(
        monkeypatch,
        "/root/turnwave-cache/model.gguf",
        "/root/turnwave-cache/mmproj.gguf",
        "model.gguf",
    )

    def digest(path):
        staged = "turnwave-cache" in str(path)
        if Path(str(path)).name == "model.gguf":
            return "staged-model" if staged and artifact == "model" else "model"
        return "staged-projector" if staged and artifact == "projector" else "projector"

    monkeypatch.setattr(live_server, "sha256_file", digest)
    with pytest.raises(ValueError, match="loaded"):
        live_server.verify_server(url, model, projector)


def test_verify_server_rejects_different_native_paths(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    other = tmp_path / "other.gguf"
    projector = tmp_path / "mmproj.gguf"
    model.write_bytes(b"model")
    other.write_bytes(b"other")
    projector.write_bytes(b"projector")
    url = _fake_server(monkeypatch, str(other), str(projector), other.name, staged=False)
    monkeypatch.setattr(
        live_server, "sha256_file", lambda path: pytest.fail("hashed a native mismatch")
    )
    with pytest.raises(ValueError, match="loaded"):
        live_server.verify_server(url, model, projector)


def test_verify_server_rejects_relative_artifact_paths(monkeypatch):
    argv = ["llama-server", "--port", "8090", "-m", "model.gguf", "-mm", "mmproj.gguf"]
    monkeypatch.setattr(live_server, "_local_processes", lambda: [argv])
    monkeypatch.setattr(
        live_server, "_default_fetch_json", lambda url: pytest.fail("fetched models")
    )
    with pytest.raises(ValueError, match="relative"):
        live_server.verify_server("http://127.0.0.1:8090")


def test_verify_server_rejects_traversal_in_artifact_paths(monkeypatch):
    argv = [
        "llama-server",
        "--port",
        "8090",
        "-m",
        "/root/../etc/model.gguf",
        "-mm",
        "/root/cache/mmproj.gguf",
    ]
    monkeypatch.setattr(live_server, "_local_processes", lambda: [argv])
    with pytest.raises(ValueError, match=r"\.\."):
        live_server.verify_server("http://127.0.0.1:8090")


def test_verify_server_requires_existing_requested_staged_paths(tmp_path, monkeypatch):
    projector = tmp_path / "mmproj.gguf"
    projector.write_bytes(b"projector")
    url = _fake_server(
        monkeypatch,
        "/root/cache/model.gguf",
        "/root/cache/mmproj.gguf",
        "model.gguf",
    )
    monkeypatch.setattr(
        live_server, "sha256_file", lambda path: pytest.fail("hashed a missing artifact")
    )
    with pytest.raises(ValueError, match="loaded"):
        live_server.verify_server(url, tmp_path / "missing.gguf", projector)


def test_verify_server_returns_staged_paths_and_served_id(monkeypatch):
    url = _fake_server(
        monkeypatch,
        "/root/cache/model.gguf",
        "/root/cache/mmproj.gguf",
        "/root/cache/model.gguf",
    )
    monkeypatch.setattr(
        live_server, "sha256_file", lambda path: pytest.fail("hashed without a request")
    )
    model, projector, served = live_server.verify_server(url)
    assert model == Path(r"\\wsl.localhost\Ubuntu\root\cache\model.gguf")
    assert projector == Path(r"\\wsl.localhost\Ubuntu\root\cache\mmproj.gguf")
    assert served == "/root/cache/model.gguf"
