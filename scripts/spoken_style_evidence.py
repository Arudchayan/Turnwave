"""CPU-only evidence lifecycle helpers for spoken-style pilot diagnostics.

Two small stdlib operations are provided:

* ``run_with_owned_server`` runs a child command with a timeout, cleans up an
  already-started disposable server process, and writes a ZIP archive holding
  a status/manifest JSON plus named existing nonempty evidence files.
* ``verify_and_extract_evidence`` validates that ZIP's manifest hashes and
  sizes against the member bytes before writing anything, then extracts the
  archive into a new output folder.

This module never starts a model server, allocates a runtime, or touches the
network.  Runtime allocation and deletion are out of scope.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import zipfile

SCHEMA = "turnwave.spoken_style_evidence.v1"
MANIFEST_NAME = "status.json"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _split_name(name):
    if not isinstance(name, str) or not name:
        raise ValueError("Evidence names must be non-empty strings")
    if (name.startswith("/") or name.endswith("/") or "\\" in name
            or ":" in name or "\x00" in name):
        raise ValueError(f"Unsafe evidence name: {name!r}")
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Unsafe evidence name: {name!r}")
    return parts


def _validate_evidence_names(names):
    if isinstance(names, (str, bytes)):
        raise ValueError("evidence_names must be a sequence of names, not a string")
    result = []
    seen = set()
    for name in names:
        _split_name(name)
        if name == MANIFEST_NAME:
            raise ValueError(f"{MANIFEST_NAME} is reserved for the manifest")
        if name in seen:
            raise ValueError(f"Duplicate evidence name: {name!r}")
        seen.add(name)
        result.append(name)
    return result


def _kill_child(proc):
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass
        proc.wait()


def _stop_owned_process(proc, timeout):
    info = {"alive_before": False, "terminated": False, "killed": False,
            "exit_code": None}
    if proc is None:
        return info
    returncode = proc.poll()
    if returncode is not None:
        info["exit_code"] = returncode
        return info
    info["alive_before"] = True
    try:
        proc.terminate()
        info["terminated"] = True
    except OSError:
        pass
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        returncode = None
    if returncode is None:
        returncode = proc.poll()
    if returncode is None:
        try:
            proc.kill()
            info["killed"] = True
        except OSError:
            pass
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Owned server process did not exit after kill") from exc
    info["exit_code"] = returncode
    return info


def _collect_evidence(evidence_dir, names):
    base = evidence_dir.resolve()
    archived = []
    skipped = []
    for name in names:
        parts = _split_name(name)
        candidate = evidence_dir.joinpath(*parts)
        resolved = candidate.resolve()
        if not resolved.is_relative_to(base):
            raise ValueError(f"Evidence path escapes the supplied directory: {name!r}")
        if not candidate.exists():
            skipped.append({"name": name, "reason": "missing"})
            continue
        if not candidate.is_file():
            skipped.append({"name": name, "reason": "not_a_file"})
            continue
        data = candidate.read_bytes()
        if not data:
            skipped.append({"name": name, "reason": "empty"})
            continue
        archived.append((name, hashlib.sha256(data).hexdigest(), len(data), data))
    return archived, skipped


def _write_archive(archive_path, status, archived):
    status_bytes = json.dumps(status, indent=2, ensure_ascii=False).encode("utf-8")
    # "x" reserves the path exclusively: an existing archive is never replaced.
    handle = archive_path.open("xb")
    try:
        with handle:
            with zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(MANIFEST_NAME, status_bytes)
                for name, _digest, _size, data in archived:
                    zf.writestr(name, data)
    except BaseException:
        try:
            archive_path.unlink()
        except OSError:
            pass
        raise


def run_with_owned_server(command, *, timeout, server, evidence_dir, evidence_names,
                          archive_path, terminate_timeout=5.0):
    """Run child, clean up the owned server, and archive named evidence.

    The child is stopped on timeout.  The owned server is terminated if alive,
    killed if it ignores termination, and waited for on every outcome.  Only
    the named existing nonempty files relative to evidence_dir are archived,
    alongside a status JSON with exit code, timeout flag, and each archived
    file's SHA-256 and size.  The archive path is exclusive and existing
    evidence files are read but never modified or removed.
    """
    if (not isinstance(command, (list, tuple)) or not command
            or any(not isinstance(part, str) for part in command)):
        raise ValueError("command must be a non-empty sequence of strings")
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be a positive number")
    if (isinstance(terminate_timeout, bool)
            or not isinstance(terminate_timeout, (int, float))
            or not math.isfinite(terminate_timeout) or terminate_timeout <= 0):
        raise ValueError("terminate_timeout must be a positive number")
    names = _validate_evidence_names(evidence_names)
    evidence_dir = Path(evidence_dir)
    archive_path = Path(archive_path)

    exit_code = None
    timed_out = False
    try:
        if archive_path.exists():
            raise FileExistsError(f"Archive already exists: {archive_path}")
        child = subprocess.Popen(
            list(command), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        try:
            child.wait(timeout=timeout)
            exit_code = child.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_child(child)
        except BaseException:
            _kill_child(child)
            raise
    finally:
        server_info = _stop_owned_process(server, terminate_timeout)

    archived, skipped = _collect_evidence(evidence_dir, names)
    status = {
        "schema": SCHEMA,
        "command": list(command),
        "timeout_s": timeout,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "success": bool(not timed_out and exit_code == 0),
        "files": [
            {"name": name, "sha256": digest, "size": size}
            for name, digest, size, _data in archived
        ],
        "skipped": skipped,
        "server": server_info,
    }
    _write_archive(archive_path, status, archived)
    return status


def _read_manifest(zf):
    if MANIFEST_NAME not in zf.namelist():
        raise ValueError(f"Archive has no {MANIFEST_NAME} manifest")
    try:
        raw = zf.read(MANIFEST_NAME)
        manifest = json.loads(raw.decode("utf-8"))
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid {MANIFEST_NAME} manifest: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise ValueError(f"{MANIFEST_NAME} must be an object with a files list")
    return manifest, raw


def _validate_manifest_files(manifest):
    entries = []
    names = set()
    for entry in manifest["files"]:
        if (not isinstance(entry, dict)
                or not {"name", "sha256", "size"} <= set(entry)):
            raise ValueError("Manifest file entries need name, sha256 and size")
        name = entry["name"]
        parts = _split_name(name)
        if name == MANIFEST_NAME:
            raise ValueError(f"Manifest cannot list reserved name {MANIFEST_NAME}")
        if name in names:
            raise ValueError(f"Duplicate manifest file name: {name}")
        digest = entry["sha256"]
        size = entry["size"]
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise ValueError(f"Invalid SHA-256 for manifest file {name}")
        if type(size) is not int or size < 0:
            raise ValueError(f"Invalid size for manifest file {name}")
        names.add(name)
        entries.append((name, parts, digest, size))
    for name, parts, _digest, _size in entries:
        for index in range(1, len(parts)):
            parent = "/".join(parts[:index])
            if parent in names or parent == MANIFEST_NAME:
                raise ValueError(f"Manifest name conflicts with a directory: {name}")
    return entries, names


def verify_and_extract_evidence(archive_path, output_dir):
    """Verify manifest hashes/sizes against ZIP bytes, then extract.

    All validation happens before the output folder is created.  Unsafe names
    (absolute paths, traversal, backslashes, drive colons), duplicate ZIP or
    manifest names, unexpected or missing members, and malformed manifests
    raise ValueError.  An existing output folder is never overwritten.
    """
    archive_path = Path(archive_path)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output folder already exists: {output_dir}")

    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            infos = zf.infolist()
            names = [info.filename for info in infos]
            if len(set(names)) != len(names):
                raise ValueError("Archive contains duplicate member names")
            if any(info.is_dir() for info in infos):
                raise ValueError("Archive contains directory entries")
            for name in names:
                _split_name(name)
            manifest, status_bytes = _read_manifest(zf)
            entries, manifest_names = _validate_manifest_files(manifest)

            expected = manifest_names | {MANIFEST_NAME}
            actual = set(names)
            unexpected = sorted(actual - expected)
            missing = sorted(expected - actual)
            if unexpected:
                raise ValueError(f"Archive contains unexpected names: {unexpected}")
            if missing:
                raise ValueError(f"Archive is missing manifest names: {missing}")

            payloads = {}
            for name, _parts, digest, size in entries:
                data = zf.read(name)
                if len(data) != size:
                    raise ValueError(f"Size mismatch for {name}")
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"SHA-256 mismatch for {name}")
                payloads[name] = data
    except (zipfile.BadZipFile, KeyError, RuntimeError) as exc:
        raise ValueError(f"Invalid evidence archive: {exc}") from exc

    output_dir.mkdir(parents=True, exist_ok=False)
    for name, parts, _digest, _size in entries:
        target = output_dir.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as handle:
            handle.write(payloads[name])
    with (output_dir / MANIFEST_NAME).open("xb") as handle:
        handle.write(status_bytes)
    return manifest
