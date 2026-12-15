"""Offline tests for the spoken-style evidence lifecycle helpers.

No model, network, GPU, or real server is used: children and owned-server
fixtures are disposable local Python processes or fakes.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import warnings
import zipfile

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "spoken_style_evidence.py"
spec = importlib.util.spec_from_file_location("spoken_style_evidence", SCRIPT)
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


def python_child(code, *args):
    return [sys.executable, "-c", code, *map(str, args)]


@pytest.fixture
def sleep_servers():
    processes = []

    def start():
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        processes.append(process)
        return process

    yield start
    for process in processes:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)


class StubbornServer:
    """Fake server whose terminate is ignored but whose kill succeeds."""

    def __init__(self):
        self.alive = True
        self.terminate_calls = 0
        self.kill_calls = 0

    def poll(self):
        return None if self.alive else -9

    def terminate(self):
        self.terminate_calls += 1

    def kill(self):
        self.kill_calls += 1
        self.alive = False

    def wait(self, timeout=None):
        if self.alive:
            raise subprocess.TimeoutExpired("stubborn-server", timeout)
        return -9


class ExitedServer:
    def __init__(self):
        self.terminate_calls = 0
        self.kill_calls = 0

    def poll(self):
        return 0

    def terminate(self):
        self.terminate_calls += 1

    def kill(self):
        self.kill_calls += 1

    def wait(self, timeout=None):
        return 0


def write_zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members:
            zf.writestr(name, data)


def manifest_for(members):
    return {
        "schema": evidence.SCHEMA,
        "exit_code": 0,
        "timed_out": False,
        "success": True,
        "files": [
            {"name": name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            for name, data in members
        ],
    }


def make_success_archive(tmp_path):
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    checkpoint = evidence_dir / "run.json"
    checkpoint.write_text('{"status": "complete"}', encoding="utf-8")
    archive = tmp_path / "archive.zip"
    status = evidence.run_with_owned_server(
        python_child("pass"),
        timeout=10,
        server=None,
        evidence_dir=evidence_dir,
        evidence_names=["run.json"],
        archive_path=archive,
    )
    return archive, status, evidence_dir, checkpoint


def rewrite_zip(source, target, replace):
    with zipfile.ZipFile(source) as src:
        members = [(info.filename, src.read(info.filename)) for info in src.infolist()]
    with zipfile.ZipFile(target, "w") as dst:
        for name, data in members:
            dst.writestr(name, replace(name, data))


def test_success_round_trip_archives_named_evidence_and_cleans_server(tmp_path, sleep_servers):
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    checkpoint = evidence_dir / "run.json"
    checkpoint.write_text('{"status": "complete"}', encoding="utf-8")
    (evidence_dir / "note.txt").write_text("note", encoding="utf-8")
    (evidence_dir / "ignored.txt").write_text("ignored", encoding="utf-8")
    (evidence_dir / "empty.txt").write_bytes(b"")
    server = sleep_servers()
    archive = tmp_path / "archive.zip"

    status = evidence.run_with_owned_server(
        python_child(
            "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('child', encoding='utf-8')",
            evidence_dir / "child.txt",
        ),
        timeout=10,
        server=server,
        evidence_dir=evidence_dir,
        evidence_names=["run.json", "child.txt", "note.txt", "empty.txt", "missing.txt"],
        archive_path=archive,
        terminate_timeout=2,
    )

    assert status["exit_code"] == 0
    assert status["timed_out"] is False
    assert status["success"] is True
    assert status["server"]["alive_before"] is True
    assert status["server"]["terminated"] is True
    assert status["server"]["killed"] is False
    assert server.poll() is not None
    assert [entry["name"] for entry in status["files"]] == ["run.json", "child.txt", "note.txt"]
    for entry in status["files"]:
        data = (evidence_dir / entry["name"]).read_bytes()
        assert entry["size"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
    assert {item["name"]: item["reason"] for item in status["skipped"]} == {
        "empty.txt": "empty", "missing.txt": "missing",
    }
    assert checkpoint.read_text(encoding="utf-8") == '{"status": "complete"}'
    assert (evidence_dir / "ignored.txt").read_text(encoding="utf-8") == "ignored"

    with zipfile.ZipFile(archive) as zf:
        assert set(zf.namelist()) == {"status.json", "run.json", "child.txt", "note.txt"}
        assert json.loads(zf.read("status.json")) == status
        assert zf.read("run.json") == checkpoint.read_bytes()

    out = tmp_path / "extracted"
    manifest = evidence.verify_and_extract_evidence(archive, out)
    assert manifest == status
    assert (out / "run.json").read_bytes() == checkpoint.read_bytes()
    assert (out / "child.txt").read_bytes() == b"child"
    assert json.loads((out / "status.json").read_text(encoding="utf-8")) == status


def test_nonzero_exit_archives_checkpoint_and_cleans_server(tmp_path, sleep_servers):
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    checkpoint = evidence_dir / "run.json"
    checkpoint.write_text('{"status": "partial"}', encoding="utf-8")
    server = sleep_servers()
    archive = tmp_path / "failure.zip"

    status = evidence.run_with_owned_server(
        python_child(
            "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('partial', encoding='utf-8');"
            " raise SystemExit(3)",
            evidence_dir / "child.txt",
        ),
        timeout=10,
        server=server,
        evidence_dir=evidence_dir,
        evidence_names=["run.json", "child.txt"],
        archive_path=archive,
        terminate_timeout=2,
    )

    assert status["exit_code"] == 3
    assert status["timed_out"] is False
    assert status["success"] is False
    assert server.poll() is not None
    assert [entry["name"] for entry in status["files"]] == ["run.json", "child.txt"]
    assert checkpoint.read_text(encoding="utf-8") == '{"status": "partial"}'

    manifest = evidence.verify_and_extract_evidence(archive, tmp_path / "extracted")
    assert manifest["exit_code"] == 3
    assert manifest["timed_out"] is False
    assert (tmp_path / "extracted" / "run.json").read_text(encoding="utf-8") == '{"status": "partial"}'


def test_timeout_kills_child_archives_checkpoint_and_cleans_server(tmp_path, sleep_servers):
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    checkpoint = evidence_dir / "run.json"
    checkpoint.write_text('{"status": "running"}', encoding="utf-8")
    server = sleep_servers()
    archive = tmp_path / "timeout.zip"

    started = time.monotonic()
    status = evidence.run_with_owned_server(
        python_child("import time; time.sleep(60)"),
        timeout=0.4,
        server=server,
        evidence_dir=evidence_dir,
        evidence_names=["run.json"],
        archive_path=archive,
        terminate_timeout=2,
    )
    elapsed = time.monotonic() - started

    assert status["timed_out"] is True
    assert status["exit_code"] is None
    assert status["success"] is False
    assert elapsed < 10
    assert server.poll() is not None
    assert [entry["name"] for entry in status["files"]] == ["run.json"]
    assert checkpoint.read_text(encoding="utf-8") == '{"status": "running"}'

    manifest = evidence.verify_and_extract_evidence(archive, tmp_path / "extracted")
    assert manifest["timed_out"] is True
    assert manifest["exit_code"] is None
    assert manifest == status


def test_server_ignoring_terminate_is_killed_and_waited(tmp_path):
    server = StubbornServer()
    archive = tmp_path / "stubborn.zip"
    status = evidence.run_with_owned_server(
        python_child("pass"),
        timeout=10,
        server=server,
        evidence_dir=tmp_path / "missing-evidence",
        evidence_names=[],
        archive_path=archive,
        terminate_timeout=0.05,
    )

    assert server.terminate_calls == 1
    assert server.kill_calls == 1
    assert server.alive is False
    assert status["server"] == {
        "alive_before": True, "terminated": True, "killed": True, "exit_code": -9,
    }
    manifest = evidence.verify_and_extract_evidence(archive, tmp_path / "extracted")
    assert manifest == status
    assert manifest["files"] == []
    assert (tmp_path / "extracted" / "status.json").exists()


def test_already_exited_server_is_not_signalled(tmp_path):
    server = ExitedServer()
    archive = tmp_path / "exited.zip"
    status = evidence.run_with_owned_server(
        python_child("pass"),
        timeout=10,
        server=server,
        evidence_dir=tmp_path / "missing-evidence",
        evidence_names=[],
        archive_path=archive,
    )

    assert server.terminate_calls == 0
    assert server.kill_calls == 0
    assert status["server"] == {
        "alive_before": False, "terminated": False, "killed": False, "exit_code": 0,
    }


def test_existing_archive_is_never_overwritten_and_child_does_not_run(tmp_path):
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    checkpoint = evidence_dir / "run.json"
    checkpoint.write_text('{"status": "complete"}', encoding="utf-8")
    archive = tmp_path / "archive.zip"
    archive.write_bytes(b"preexisting archive bytes")
    marker = tmp_path / "marker.txt"

    with pytest.raises(FileExistsError):
        evidence.run_with_owned_server(
            python_child(
                "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('ran', encoding='utf-8')",
                marker,
            ),
            timeout=10,
            server=None,
            evidence_dir=evidence_dir,
            evidence_names=["run.json"],
            archive_path=archive,
        )

    assert archive.read_bytes() == b"preexisting archive bytes"
    assert not marker.exists()
    assert checkpoint.read_text(encoding="utf-8") == '{"status": "complete"}'


@pytest.mark.parametrize(
    "names",
    [
        ["../escape.txt"],
        ["/absolute.txt"],
        ["status.json"],
        ["a.txt", "a.txt"],
        [r"a\b.txt"],
        ["a/../b.txt"],
        ["C:/escape.txt"],
    ],
)
def test_unsafe_or_duplicate_evidence_names_are_rejected(tmp_path, names):
    marker = tmp_path / "marker.txt"
    archive = tmp_path / "archive.zip"
    with pytest.raises(ValueError):
        evidence.run_with_owned_server(
            python_child(
                "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('ran', encoding='utf-8')",
                marker,
            ),
            timeout=10,
            server=None,
            evidence_dir=tmp_path,
            evidence_names=names,
            archive_path=archive,
        )
    assert not marker.exists()
    assert not archive.exists()


def test_extract_rejects_tampered_hash_before_writing(tmp_path):
    archive, _status, _evidence_dir, _checkpoint = make_success_archive(tmp_path)
    tampered = tmp_path / "tampered-hash.zip"

    def replace(name, data):
        if name == "run.json":
            return data[:-1] + b"!"
        return data

    rewrite_zip(archive, tampered, replace)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="SHA-256"):
        evidence.verify_and_extract_evidence(tampered, out)
    assert not out.exists()


def test_extract_rejects_tampered_size_before_writing(tmp_path):
    archive, _status, _evidence_dir, _checkpoint = make_success_archive(tmp_path)
    tampered = tmp_path / "tampered-size.zip"

    def replace(name, data):
        if name == "status.json":
            manifest = json.loads(data)
            manifest["files"][0]["size"] += 1
            return json.dumps(manifest).encode("utf-8")
        return data

    rewrite_zip(archive, tampered, replace)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Size mismatch"):
        evidence.verify_and_extract_evidence(tampered, out)
    assert not out.exists()


@pytest.mark.parametrize("bad_name", ["../evil.txt", "/evil.txt", r"..\evil.txt", "C:/evil.txt"])
def test_extract_rejects_traversal_names(tmp_path, bad_name):
    archive = tmp_path / "traversal.zip"
    payload = [(bad_name, b"evil")]
    manifest = manifest_for(payload)
    write_zip(
        archive,
        [("status.json", json.dumps(manifest).encode("utf-8"))] + payload,
    )
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        evidence.verify_and_extract_evidence(archive, out)
    assert not out.exists()


def test_extract_rejects_duplicate_zip_members(tmp_path):
    archive = tmp_path / "duplicate.zip"
    payload = [("a.txt", b"a")]
    manifest = manifest_for(payload)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_zip(
            archive,
            [("status.json", json.dumps(manifest).encode("utf-8")),
             ("a.txt", b"a"), ("a.txt", b"a")],
        )
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="duplicate"):
        evidence.verify_and_extract_evidence(archive, out)
    assert not out.exists()


def test_extract_rejects_duplicate_manifest_names(tmp_path):
    archive = tmp_path / "duplicate-manifest.zip"
    payload = [("a.txt", b"a")]
    manifest = manifest_for(payload)
    manifest["files"].append(dict(manifest["files"][0]))
    write_zip(
        archive,
        [("status.json", json.dumps(manifest).encode("utf-8")), ("a.txt", b"a")],
    )
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Duplicate manifest"):
        evidence.verify_and_extract_evidence(archive, out)
    assert not out.exists()


def test_extract_rejects_unexpected_and_missing_names(tmp_path):
    archive = tmp_path / "unexpected.zip"
    payload = [("a.txt", b"a")]
    manifest = manifest_for(payload)
    write_zip(
        archive,
        [("status.json", json.dumps(manifest).encode("utf-8")),
         ("a.txt", b"a"), ("extra.txt", b"extra")],
    )
    with pytest.raises(ValueError, match="unexpected"):
        evidence.verify_and_extract_evidence(archive, tmp_path / "out1")
    assert not (tmp_path / "out1").exists()

    missing = tmp_path / "missing.zip"
    manifest = manifest_for([("a.txt", b"a"), ("b.txt", b"b")])
    write_zip(
        missing,
        [("status.json", json.dumps(manifest).encode("utf-8")), ("a.txt", b"a")],
    )
    with pytest.raises(ValueError, match="missing"):
        evidence.verify_and_extract_evidence(missing, tmp_path / "out2")
    assert not (tmp_path / "out2").exists()


def test_extract_rejects_malformed_manifest(tmp_path):
    archive = tmp_path / "bad-manifest.zip"
    write_zip(archive, [("status.json", b"not json")])
    with pytest.raises(ValueError, match="Invalid"):
        evidence.verify_and_extract_evidence(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()

    no_manifest = tmp_path / "no-manifest.zip"
    write_zip(no_manifest, [("a.txt", b"a")])
    with pytest.raises(ValueError, match="no status.json"):
        evidence.verify_and_extract_evidence(no_manifest, tmp_path / "out2")
    assert not (tmp_path / "out2").exists()


def test_extract_never_overwrites_existing_output_folder(tmp_path):
    archive, _status, _evidence_dir, _checkpoint = make_success_archive(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    keep = out / "keep.txt"
    keep.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        evidence.verify_and_extract_evidence(archive, out)
    assert keep.read_text(encoding="utf-8") == "keep"
    assert sorted(path.name for path in out.iterdir()) == ["keep.txt"]
