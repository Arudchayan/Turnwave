"""Export a blinded review packet from a completed synthetic diagnostic screen.

This is an evidence exporter, not a grader. It validates one completed capture,
splits it into independently shuffled text and audio packets, and writes the
route/failure key to a separate path for use after verdicts are frozen.

The provenance checks reject obvious test fixtures and tampered evidence, but
they are consistency checks. They are not a cryptographic signature and cannot
prove that a capture was live.
"""

from __future__ import annotations

import argparse
import array
from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import sys

from benchmarks.voice_reliability import (
    ADAPTER_FAILURES, DATASET, ROUTES, _case_text, _encoded, _plan_hash, make_plan, sha256,
)
from benchmarks.voice_reliability_identity import MODEL_SHA256, PROJECTOR_SHA256

REVIEW_SEED = 42
ITEM_SCHEMA = "turnwave.voice_reliability_review_item.v1"
MANIFEST_SCHEMA = "turnwave.voice_reliability_review_manifest.v1"
KEY_SCHEMA = "turnwave.voice_reliability_review_key.v1"
RUN_SCHEMA = "turnwave.voice_reliability_run.v1"
EVIDENCE_SCHEMA = "turnwave.voice_reliability_manifest.v1"
AUDIO_RATE_HZ = 24000
AUDIO_CHANNELS = 1
AUDIO_BYTES_PER_SAMPLE = 4
PHASES = ("primary", "repeat")
EXPECTED_COUNTS = {"primary": 72, "repeat": 12}
KNOWN_FAILURES = frozenset(ADAPTER_FAILURES | {
    "missing_audio", "empty_text", "rejected_media_format", "interrupted",
    "evidence_write_failure",
})
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
EVIDENCE_MEMBER = re.compile(r"(?:run\.json|events/vr-[0-9]{4}\.jsonl|audio/vr-[0-9]{4}\.f32)")
TEST_KEYS = frozenset({"test_fake", "is_fake", "fake", "fixture"})
TEST_VALUES = frozenset({"test_fake", "test-fake", "fake", "fixture"})


def _absolute(path):
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _within(path, parent):
    path = os.path.normcase(os.path.abspath(os.fspath(path)))
    parent = os.path.normcase(os.path.abspath(os.fspath(parent)))
    try:
        return os.path.commonpath([path, parent]) == parent
    except ValueError:
        return False


def _is_link(path):
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        return bool(is_junction and is_junction())
    except OSError:
        return True


def _read_bytes(path, label):
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Could not read {label}: {exc}") from exc


def _decode_json(payload, label):
    try:
        return json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc


def _hash_file(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            size += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size


def _walk_members(root):
    members = []
    for directory, dirnames, filenames in os.walk(root):
        base = Path(directory)
        for name in dirnames:
            if _is_link(base / name):
                raise ValueError(
                    f"Evidence path is a link: {(base / name).relative_to(root).as_posix()}"
                )
        for name in filenames:
            path = base / name
            relative = path.relative_to(root).as_posix()
            if _is_link(path):
                raise ValueError(f"Evidence path is a link: {relative}")
            if not path.is_file():
                raise ValueError(f"Evidence path is not a regular file: {relative}")
            members.append(relative)
    return members


def _validate_manifest(run_dir, *, require_complete=True):
    manifest_path = run_dir / "manifest.json"
    if _is_link(manifest_path):
        raise ValueError("Evidence manifest is a link")
    if not manifest_path.is_file():
        raise ValueError("Evidence manifest is missing")
    manifest_bytes = _read_bytes(manifest_path, "evidence manifest")
    manifest = _decode_json(manifest_bytes, "evidence manifest")
    if not isinstance(manifest, dict) or set(manifest) != {"schema", "status", "files"}:
        raise ValueError("Unexpected evidence manifest structure")
    if manifest["schema"] != EVIDENCE_SCHEMA:
        raise ValueError("Unexpected evidence manifest schema")
    if manifest["status"] != "complete" and (require_complete or manifest["status"] != "in_progress"):
        raise ValueError("Evidence manifest is not complete")
    entries = manifest["files"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("Evidence manifest roster is empty")
    listed = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"path", "bytes", "sha256"}:
            raise ValueError("Unexpected evidence manifest member")
        name = entry["path"]
        if not isinstance(name, str) or not EVIDENCE_MEMBER.fullmatch(name):
            raise ValueError(f"Unsafe evidence path: {name!r}")
        if name in listed:
            raise ValueError(f"Duplicate evidence path: {name}")
        if type(entry["bytes"]) is not int or entry["bytes"] < 0:
            raise ValueError(f"Invalid evidence size for {name}")
        if not isinstance(entry["sha256"], str) or not SHA256_HEX.fullmatch(entry["sha256"]):
            raise ValueError(f"Invalid evidence hash for {name}")
        path = run_dir / name
        if _is_link(path) or not path.is_file():
            raise ValueError(f"Evidence roster entry is missing: {name}")
        digest, size = _hash_file(path)
        if size != entry["bytes"] or digest != entry["sha256"]:
            raise ValueError(f"Evidence file hash differs: {name}")
        listed[name] = entry
    if "run.json" not in listed:
        raise ValueError("Evidence roster is missing run.json")
    actual = set(_walk_members(run_dir))
    expected = set(listed) | {"manifest.json"}
    unlisted = actual - expected
    if unlisted:
        raise ValueError(f"Evidence contains an unlisted file: {sorted(unlisted)[0]}")
    missing = expected - actual
    if missing:
        raise ValueError(f"Evidence roster entry is missing: {sorted(missing)[0]}")
    return manifest, listed, manifest_bytes


def _frozen_screen():
    """Rebuild exactly the plan that the synthetic-screen collector writes."""
    source = make_plan(DATASET.read_bytes())
    plan = {
        **source,
        "mode": "synthetic_screen",
        "source_plan_sha256": _plan_hash(source),
        "counts": {phase: source["counts"][phase] for phase in PHASES},
        "requests": [row for row in source["requests"] if row["phase"] in PHASES],
    }
    return source, plan


def _reject_marker_keys(mapping, label):
    for key in mapping:
        if str(key).casefold() in TEST_KEYS:
            raise ValueError(f"Evidence contains a test-fake marker at {label}.{key}")


def _reject_test_markers(value, label):
    if isinstance(value, Mapping):
        _reject_marker_keys(value, label)
        for key, item in value.items():
            _reject_test_markers(item, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_test_markers(item, f"{label}[{index}]")
    elif isinstance(value, str):
        folded = value.casefold()
        if folded in TEST_VALUES or "test_fake" in folded:
            raise ValueError(f"Evidence contains a test-fake marker at {label}={value!r}")


def _flag_value(argv, *names):
    values = [argv[index + 1] for index, token in enumerate(argv[:-1]) if token in names]
    if len(values) != 1 or not values[0].strip():
        raise ValueError(f"Launch argv needs exactly one {'/'.join(names)} value")
    return values[0]


def _validate_launch_argv(argv):
    if (not isinstance(argv, list) or len(argv) < 3
            or any(not isinstance(token, str) or not token for token in argv)):
        raise ValueError("Evidence launch argv is missing or malformed")
    _flag_value(argv, "-m", "--model")
    _flag_value(argv, "-mm", "--mmproj")
    _flag_value(argv, "--port")


def _validate_provenance(provenance, plan, rows):
    if not isinstance(provenance, Mapping):
        raise ValueError("Run provenance is missing")
    _reject_test_markers(provenance, "provenance")
    if provenance.get("capture_kind") != "synthetic_diagnostic_screen":
        raise ValueError("Evidence is not a captured synthetic diagnostic screen")
    if provenance.get("input_audio_source") != "synthetic":
        raise ValueError("Evidence input audio source is not synthetic")
    if (provenance.get("model_sha256"), provenance.get("projector_sha256")) != (
        MODEL_SHA256, PROJECTOR_SHA256,
    ):
        raise ValueError("Evidence artifacts do not match the pinned GGUF and projector")
    runner_sha256 = provenance.get("runner_sha256")
    if not isinstance(runner_sha256, str) or not SHA256_HEX.fullmatch(runner_sha256):
        raise ValueError("Evidence runner SHA-256 is not a 64-hex digest")
    props = provenance.get("server_props")
    if not isinstance(props, Mapping):
        raise ValueError("Evidence server properties are missing")
    build_info = props.get("build_info")
    if not isinstance(build_info, str) or not build_info.startswith("b12032-"):
        raise ValueError("Evidence server build is not the pinned b12032 install")
    if not isinstance(props.get("model_path"), str) or not props["model_path"].strip():
        raise ValueError("Evidence server model path is missing")
    _validate_launch_argv(provenance.get("launch_argv"))
    if provenance.get("source_plan_sha256") != plan["source_plan_sha256"]:
        raise ValueError("Evidence source plan SHA-256 is missing or different")
    hashes = provenance.get("input_audio_hashes")
    recorded_cases = {
        row["case_id"] for row in plan["requests"] if ROUTES[row["route"]]["input"] == "wav"
    }
    if not isinstance(hashes, Mapping) or set(hashes) != recorded_cases:
        raise ValueError("Evidence input audio hashes do not cover the recorded-input cases")
    if any(not isinstance(value, str) or not SHA256_HEX.fullmatch(value)
           for value in hashes.values()):
        raise ValueError("Evidence input audio hash is not a 64-hex digest")
    for row in rows:
        if ROUTES[row["route"]]["input"] == "wav":
            info = row.get("input_wav")
            if not isinstance(info, Mapping):
                raise ValueError(f"{row['request_id']}: input WAV metadata is missing")
            if info.get("sha256") != hashes[row["case_id"]]:
                raise ValueError(f"{row['request_id']}: input WAV hash differs from provenance")
            if (info.get("rate_hz"), info.get("channels"), info.get("sample_width_bytes")) != (
                16000, 1, 2,
            ):
                raise ValueError(f"{row['request_id']}: input WAV is not 16 kHz mono PCM16")
            if type(info.get("frames")) is not int or info["frames"] <= 0:
                raise ValueError(f"{row['request_id']}: input WAV has no frames")
        elif row.get("input_wav") is not None:
            raise ValueError(f"{row['request_id']}: text route recorded WAV input")


def _require_finite_pcm(path):
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(1 << 20):
                if len(chunk) % AUDIO_BYTES_PER_SAMPLE:
                    raise ValueError("Decoded PCM is not whole f32le samples")
                samples = array.array("f")
                samples.frombytes(chunk)
                if sys.byteorder != "little":
                    samples.byteswap()
                if not all(math.isfinite(value) for value in samples):
                    raise ValueError("Decoded PCM contains non-finite samples")
    except OSError as exc:
        raise ValueError(f"Could not read decoded PCM: {exc}") from exc


def _validate_row_files(row, members, seen):
    request_id = row["request_id"]
    allowed = {f"events/{request_id}.jsonl", f"audio/{request_id}.f32"}
    files = row.get("files")
    if not isinstance(files, list):
        raise ValueError(f"{request_id}: evidence file list is missing")
    listed = {}
    for member in files:
        if not isinstance(member, Mapping) or set(member) != {"path", "bytes", "sha256"}:
            raise ValueError(f"{request_id}: malformed evidence file entry")
        name = member["path"]
        if name not in allowed or name in listed:
            raise ValueError(f"{request_id}: unexpected evidence file {name!r}")
        if members.get(name) != dict(member):
            raise ValueError(f"{request_id}: evidence file differs from the manifest: {name}")
        listed[name] = member
        seen.add(name)
    if (set(members) & allowed) != set(listed):
        raise ValueError(f"{request_id}: evidence files do not match the manifest roster")
    if (f"audio/{request_id}.f32" in listed) != (row.get("pcm") is not None):
        raise ValueError(f"{request_id}: decoded PCM presence disagrees with the evidence files")
    return listed


def _validate_row_pcm(run_dir, row, listed):
    request_id = row["request_id"]
    expects_audio = "audio" in ROUTES[row["route"]]["outputs"]
    pcm = row.get("pcm")
    if pcm is None:
        if expects_audio and row.get("failure") is None:
            raise ValueError(f"{request_id}: audio route has no decoded PCM or failure")
        return
    if not expects_audio:
        raise ValueError(f"{request_id}: text-only route contains decoded PCM")
    if row.get("failure") in {"missing_audio", "rejected_media_format"}:
        raise ValueError(f"{request_id}: failure contradicts decoded PCM")
    if (not isinstance(pcm, Mapping)
            or set(pcm) != {"format", "rate_hz", "channels", "samples", "sha256"}):
        raise ValueError(f"{request_id}: malformed decoded PCM metadata")
    if (pcm["format"], pcm["rate_hz"], pcm["channels"]) != (
        "f32le", AUDIO_RATE_HZ, AUDIO_CHANNELS,
    ):
        raise ValueError(f"{request_id}: decoded PCM is not 24 kHz mono f32le")
    samples = pcm["samples"]
    if type(samples) is not int or samples <= 0:
        raise ValueError(f"{request_id}: decoded PCM has no samples")
    if not isinstance(pcm["sha256"], str) or not SHA256_HEX.fullmatch(pcm["sha256"]):
        raise ValueError(f"{request_id}: invalid decoded PCM hash")
    member = listed[f"audio/{request_id}.f32"]
    if member["bytes"] != samples * AUDIO_BYTES_PER_SAMPLE or member["sha256"] != pcm["sha256"]:
        raise ValueError(f"{request_id}: decoded PCM metadata disagrees with the evidence file")
    _require_finite_pcm(run_dir / f"audio/{request_id}.f32")


def _validate_rows(run_dir, rows, plan, members):
    seen = set()
    for row, expected in zip(rows, plan["requests"], strict=True):
        if not isinstance(row, dict):
            raise ValueError("Run request row is malformed")
        for field in (
            "request_id", "phase", "route", "case_id", "category", "family", "history_mode",
        ):
            if row.get(field) != expected[field]:
                raise ValueError(
                    f"Request roster does not match the frozen plan at "
                    f"{expected['request_id']}: {field}"
                )
        route = expected["route"]
        if row.get("route_contract") != ROUTES[route]:
            raise ValueError(f"{expected['request_id']}: route contract does not match {route}")
        case = plan["cases"][expected["case_id"]]
        if row.get("reference_text") != _case_text(case):
            raise ValueError(f"{expected['request_id']}: reference text differs from the frozen case")
        failure = row.get("failure")
        if failure is not None and failure not in KNOWN_FAILURES:
            raise ValueError(f"{expected['request_id']}: unknown failure {failure!r}")
        if not isinstance(row.get("visible_text"), str):
            raise ValueError(f"{expected['request_id']}: visible text is missing")
        listed = _validate_row_files(row, members, seen)
        _validate_row_pcm(run_dir, row, listed)
    expected_files = set(members) - {"run.json"}
    if seen != expected_files:
        missing = expected_files - seen
        detail = sorted(missing)[0] if missing else "unlisted request file"
        raise ValueError(f"Request roster does not cover evidence file: {detail}")


def _validate_run(run_dir):
    manifest, members, manifest_bytes = _validate_manifest(run_dir)
    run_bytes = _read_bytes(run_dir / "run.json", "run evidence")
    run = _decode_json(run_bytes, "run.json")
    if not isinstance(run, dict):
        raise ValueError("Unexpected run evidence structure")
    _reject_marker_keys(run, "run")
    if run.get("schema") != RUN_SCHEMA:
        raise ValueError("Unexpected run evidence schema")
    if run.get("status") != "complete" or run.get("active") is not None:
        raise ValueError("Run is not complete; expected a finished synthetic screen")
    source_plan, plan = _frozen_screen()
    if run.get("dataset_sha256") != source_plan["dataset_sha256"]:
        raise ValueError("Run dataset SHA-256 does not match the frozen fixture")
    if run.get("order_seed") != source_plan["order_seed"]:
        raise ValueError("Run order seed does not match the frozen plan")
    rows = run.get("rows")
    if not isinstance(rows, list):
        raise ValueError("Run evidence has no request rows")
    if len(rows) != len(plan["requests"]):
        raise ValueError(
            f"Run roster has {len(rows)} requests; expected {len(plan['requests'])}"
        )
    counts = dict(Counter(row.get("phase") for row in rows if isinstance(row, dict)))
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Run phase counts are {counts}; expected {EXPECTED_COUNTS}")
    if run.get("plan_sha256") != _plan_hash(plan):
        raise ValueError("Run request plan does not match the frozen synthetic screen plan")
    _validate_rows(run_dir, rows, plan, members)
    _validate_provenance(run.get("provenance"), plan, rows)
    return {
        "run": run,
        "plan": plan,
        "rows": rows,
        "provenance": run["provenance"],
        "run_sha256": sha256(run_bytes),
        "run_manifest_sha256": sha256(manifest_bytes),
    }


def _case_material(plan, case_id):
    case = plan["cases"][case_id]
    return {
        "reference_words": _case_text(case),
        "fact_rubric": {
            "required_facts": dict(case["facts"]),
            "prohibited_values": dict(case.get("stale", {})),
        },
    }


def _shuffled(rows):
    order = list(rows)
    random.Random(REVIEW_SEED).shuffle(order)
    return order


def _packet_items(screen):
    """Two independent seed-42 streams; repeat requests never enter either."""
    primary = [row for row in screen["rows"] if row["phase"] == "primary"]
    text = []
    for index, row in enumerate(_shuffled(primary), 1):
        item = {
            "schema": ITEM_SCHEMA,
            "kind": "text",
            "id": f"TEXT-{index:03d}",
            **_case_material(screen["plan"], row["case_id"]),
            "visible_reply": row["visible_text"],
        }
        text.append((item["id"], row, item))
    audio = []
    for index, row in enumerate(_shuffled([row for row in primary if row["pcm"] is not None]), 1):
        item = {
            "schema": ITEM_SCHEMA,
            "kind": "audio",
            "id": f"AUDIO-{index:03d}",
            **_case_material(screen["plan"], row["case_id"]),
        }
        audio.append((item["id"], row, item))
    return text, audio


def _write_exclusive(path, data):
    stream = path.open("xb")
    try:
        with stream:
            stream.write(data)
            stream.flush()
    except OSError:
        path.unlink(missing_ok=True)
        raise


def _wav_header(samples):
    data_bytes = samples * AUDIO_BYTES_PER_SAMPLE
    fmt = struct.pack(
        "<HHIIHH", 3, AUDIO_CHANNELS, AUDIO_RATE_HZ,
        AUDIO_RATE_HZ * AUDIO_CHANNELS * AUDIO_BYTES_PER_SAMPLE,
        AUDIO_CHANNELS * AUDIO_BYTES_PER_SAMPLE, 32,
    )
    fact = struct.pack("<I", samples)
    riff_size = 4 + 8 + len(fmt) + 8 + len(fact) + 8 + data_bytes
    return (
        b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"fact" + struct.pack("<I", len(fact)) + fact
        + b"data" + struct.pack("<I", data_bytes)
    )


def _write_wav(destination, pcm_source, samples):
    _write_exclusive(destination, _wav_header(samples))
    with destination.open("ab") as stream, pcm_source.open("rb") as source:
        shutil.copyfileobj(source, stream, 1 << 20)


def _write_packets(review_dir, run_dir, text, audio):
    for text_id, _, item in text:
        _write_exclusive(review_dir / f"{text_id}.json", _encoded(item))
    for audio_id, row, item in audio:
        _write_exclusive(review_dir / f"{audio_id}.json", _encoded(item))
        _write_wav(
            review_dir / f"{audio_id}.wav",
            run_dir / f"audio/{row['request_id']}.f32",
            row["pcm"]["samples"],
        )


def _packet_roster(review_dir):
    entries = []
    for path in sorted(review_dir.rglob("*")):
        if path.is_file():
            digest, size = _hash_file(path)
            entries.append({
                "path": path.relative_to(review_dir).as_posix(),
                "bytes": size,
                "sha256": digest,
            })
    return entries


def _manifest_document(text, audio, files):
    return {
        "schema": MANIFEST_SCHEMA,
        "review_seed": REVIEW_SEED,
        "counts": {"text": len(text), "audio": len(audio)},
        "text": [{"id": text_id, "packet": f"{text_id}.json"} for text_id, _, _ in text],
        "audio": [{
            "id": audio_id, "packet": f"{audio_id}.json", "wav": f"{audio_id}.wav",
            "format": "wav", "sample_format": "f32le",
            "rate_hz": AUDIO_RATE_HZ, "channels": AUDIO_CHANNELS,
        } for audio_id, _, _ in audio],
        "files": files,
    }


def _key_document(screen, text, audio, review_manifest_bytes):
    text_ids = {row["request_id"]: text_id for text_id, row, _ in text}
    audio_ids = {row["request_id"]: audio_id for audio_id, row, _ in audio}
    requests = []
    for row in screen["rows"]:
        if row["phase"] != "primary":
            continue
        pcm = row["pcm"]
        requests.append({
            "request_id": row["request_id"],
            "phase": row["phase"],
            "case_id": row["case_id"],
            "category": row["category"],
            "family": row["family"],
            "route": row["route"],
            "history_mode": row["history_mode"],
            "failure": row["failure"],
            "text_id": text_ids[row["request_id"]],
            "audio_id": audio_ids.get(row["request_id"]),
            "audio_sha256": None if pcm is None else pcm["sha256"],
        })
    return {
        "schema": KEY_SCHEMA,
        "review_seed": REVIEW_SEED,
        "scope": "Primary requests only; repeat requests are excluded from packets and verdicts.",
        "provenance_note": (
            "Recorded provenance fields were checked against the frozen plan and pinned "
            "artifacts. This is not a cryptographic signature and cannot prove a live capture."
        ),
        "capture_kind": screen["provenance"]["capture_kind"],
        "input_audio_source": screen["provenance"]["input_audio_source"],
        "dataset_sha256": screen["run"]["dataset_sha256"],
        "plan_sha256": screen["run"]["plan_sha256"],
        "run_sha256": screen["run_sha256"],
        "run_manifest_sha256": screen["run_manifest_sha256"],
        "review_manifest_sha256": sha256(review_manifest_bytes),
        "requests": requests,
    }


def _preflight(run_dir, review_dir, key_path):
    if not run_dir.is_dir():
        raise ValueError("Run evidence directory does not exist")
    if _is_link(run_dir):
        raise ValueError("Run evidence directory is a link")
    if review_dir.exists():
        raise ValueError("Review output directory already exists; refusing to overwrite")
    if key_path.exists():
        raise ValueError("Key output already exists; refusing to overwrite")
    if key_path == review_dir or _within(key_path, review_dir):
        raise ValueError("Key must be outside the review packet directory")
    if _within(key_path, run_dir):
        raise ValueError("Key must be outside the run evidence directory")
    if review_dir == run_dir or _within(review_dir, run_dir) or _within(run_dir, review_dir):
        raise ValueError("Review directory must not overlap the run evidence directory")
    if not review_dir.parent.is_dir():
        raise ValueError("Review output parent directory does not exist")
    if not key_path.parent.is_dir():
        raise ValueError("Key output parent directory does not exist")


def export_review(run_dir, review_dir, key_path):
    """Validate one completed screen, then write packets and the sealed key."""
    run_dir = _absolute(run_dir)
    review_dir = _absolute(review_dir)
    key_path = _absolute(key_path)
    _preflight(run_dir, review_dir, key_path)
    screen = _validate_run(run_dir)
    text, audio = _packet_items(screen)
    review_dir.mkdir()
    try:
        _write_packets(review_dir, run_dir, text, audio)
        manifest_bytes = _encoded(_manifest_document(text, audio, _packet_roster(review_dir)))
        _write_exclusive(review_dir / "manifest.json", manifest_bytes)
        key_bytes = _encoded(_key_document(screen, text, audio, manifest_bytes))
        _write_exclusive(key_path, key_bytes)
    except BaseException:
        shutil.rmtree(review_dir, ignore_errors=True)
        raise
    return {"text_items": len(text), "audio_items": len(audio)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True,
                        help="Private arm key; must be outside the review directory")
    args = parser.parse_args(argv)
    try:
        summary = export_review(args.run_dir, args.review_dir, args.key)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(
        f"Exported {summary['text_items']} text and {summary['audio_items']} audio review "
        "items. Keep the key closed until verdicts are frozen; provenance checks are not "
        "a cryptographic signature."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
