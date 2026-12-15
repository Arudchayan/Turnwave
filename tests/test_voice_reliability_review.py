import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import wave

import pytest

from benchmarks import voice_reliability as contract
from benchmarks import voice_reliability_identity as identity
from benchmarks import voice_reliability_review as review


def recording():
    stream = BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x00\x10" * 400)
    return stream.getvalue()


def frozen_plans():
    source = contract.make_plan(contract.DATASET.read_bytes())
    phases = ("primary", "repeat")
    screen = {
        **source,
        "mode": "synthetic_screen",
        "source_plan_sha256": contract._plan_hash(source),
        "counts": {phase: source["counts"][phase] for phase in phases},
        "requests": [row for row in source["requests"] if row["phase"] in phases],
    }
    return source, screen


def screen_provenance(source, recordings):
    return {
        "capture_kind": "synthetic_diagnostic_screen",
        "input_audio_source": "synthetic",
        "model_sha256": identity.MODEL_SHA256,
        "projector_sha256": identity.PROJECTOR_SHA256,
        "runner_sha256": "b" * 64,
        "server_props": {
            "build_info": "b12032-test",
            "model_path": "/models/LFM3-Omni-2B-Q4_K_M.gguf",
            "default_generation_settings": {"params": {"temperature": 0, "seed": 42}},
        },
        "launch_argv": [
            "/models/runner/llama-b12032-cuda/files/llama-b12032/llama-server",
            "-m", "/models/LFM3-Omni-2B-Q4_K_M.gguf",
            "-mm", "/models/mmproj-LFM3-Omni-2B-Q4_K_M.gguf",
            "--port", "8091",
        ],
        "server_reported_seed": None,
        "input_audio_hashes": {
            case: hashlib.sha256(blob).hexdigest() for case, blob in recordings.items()
        },
        "source_plan_sha256": contract._plan_hash(source),
    }


def build_screen(directory, *, mutate_provenance=None, missing_audio=frozenset(), complete=True):
    source, plan = frozen_plans()
    recordings = {}
    for request in plan["requests"]:
        if plan["routes"][request["route"]]["input"] == "wav":
            recordings.setdefault(request["case_id"], recording())
    provenance = screen_provenance(source, recordings)
    if mutate_provenance is not None:
        mutate_provenance(provenance)
    run = contract.EvidenceRun(directory, plan, provenance=provenance)
    begin = {
        "endpoint": "ws://127.0.0.1:8091/v1/realtime",
        "template_sha256": "a" * 64,
        "generation": {"max_output_tokens": 256},
    }
    requests = plan["requests"] if complete else plan["requests"][:-1]
    for request in requests:
        route = plan["routes"][request["route"]]
        wav = recordings.get(request["case_id"]) if route["input"] == "wav" else None
        assert run.begin(input_wav=wav, **begin)
        run.event({"type": "response.done"}, arrival_ns=1)
        pcm = b""
        if "audio" in route["outputs"] and request["request_id"] not in missing_audio:
            pcm = struct.pack("<ff", 0.25, -0.25) * 8
        run.finish(
            raw_text=f"raw {request['case_id']}",
            visible_text=f"Reply for {request['case_id']}.",
            completion={"status": "completed"},
            pcm=pcm,
        )
    return Path(directory)


@pytest.fixture(scope="module")
def base_run(tmp_path_factory):
    return build_screen(tmp_path_factory.mktemp("voice-review") / "evidence")


def copy_run(source, target):
    shutil.copytree(source, Path(target))
    return Path(target)


def write_run(directory, run):
    data = contract._encoded(run)
    (directory / "run.json").write_bytes(data)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    entry = next(item for item in manifest["files"] if item["path"] == "run.json")
    entry["bytes"] = len(data)
    entry["sha256"] = hashlib.sha256(data).hexdigest()
    (directory / "manifest.json").write_bytes(contract._encoded(manifest))


def rewrite_run(directory, mutate):
    run = json.loads((directory / "run.json").read_bytes())
    mutate(run)
    write_run(directory, run)


def update_manifest_entry(directory, name, payload):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    entry = next(item for item in manifest["files"] if item["path"] == name)
    entry["bytes"] = len(payload)
    entry["sha256"] = hashlib.sha256(payload).hexdigest()
    (directory / "manifest.json").write_bytes(contract._encoded(manifest))


def run_cli(capsys, run_dir, review_dir, key):
    with pytest.raises(SystemExit) as error:
        review.main(["--run-dir", str(run_dir), "--review-dir", str(review_dir),
                     "--key", str(key)])
    assert error.value.code == 1
    return capsys.readouterr().err


def export_cli(run_dir, review_dir, key):
    assert review.main(["--run-dir", str(run_dir), "--review-dir", str(review_dir),
                        "--key", str(key)]) == 0


def wav_chunks(payload):
    assert payload[0:4] == b"RIFF" and payload[8:12] == b"WAVE"
    assert struct.unpack("<I", payload[4:8])[0] == len(payload) - 8
    chunks = {}
    offset = 12
    while offset < len(payload):
        name = payload[offset:offset + 4]
        size = struct.unpack("<I", payload[offset + 4:offset + 8])[0]
        chunks[name] = payload[offset + 8:offset + 8 + size]
        offset += 8 + size + (size % 2)
    return chunks


def test_export_is_blind_deterministic_and_keeps_the_key_outside(base_run, tmp_path):
    first, second = tmp_path / "review-one", tmp_path / "review-two"
    key_one, key_two = tmp_path / "key-one.json", tmp_path / "key-two.json"
    export_cli(base_run, first, key_one)
    export_cli(base_run, second, key_two)

    manifest = json.loads((first / "manifest.json").read_bytes())
    assert manifest["schema"] == review.MANIFEST_SCHEMA
    assert manifest["review_seed"] == 42
    assert manifest["counts"] == {"text": 72, "audio": 48}
    assert [entry["id"] for entry in manifest["text"]] == [
        f"TEXT-{index:03d}" for index in range(1, 73)
    ]
    assert [entry["id"] for entry in manifest["audio"]] == [
        f"AUDIO-{index:03d}" for index in range(1, 49)
    ]
    assert {entry["id"] for entry in manifest["text"]}.isdisjoint(
        entry["id"] for entry in manifest["audio"]
    )
    assert [(entry["path"], entry["bytes"], entry["sha256"]) for entry in manifest["files"]] == [
        (path.relative_to(first).as_posix(), len(path.read_bytes()),
         hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(first.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    ]

    allowed_text = {"schema", "kind", "id", "reference_words", "fact_rubric", "visible_reply"}
    allowed_audio = {"schema", "kind", "id", "reference_words", "fact_rubric"}
    for entry in manifest["text"]:
        item = json.loads((first / entry["packet"]).read_bytes())
        assert set(item) == allowed_text and item["kind"] == "text"
        assert item["id"] == entry["id"]
        assert set(item["fact_rubric"]) == {"required_facts", "prohibited_values"}
        assert isinstance(item["reference_words"], str) and item["reference_words"].strip()
    for entry in manifest["audio"]:
        item = json.loads((first / entry["packet"]).read_bytes())
        assert set(item) == allowed_audio and item["kind"] == "audio"
        assert item["id"] == entry["id"]
        assert "visible_reply" not in item
        assert set(item["fact_rubric"]) == {"required_facts", "prohibited_values"}
        assert (first / entry["wav"]).is_file()

    forbidden = (
        "typed_text_only", "typed_interleaved", "recorded_speech_interleaved",
        "vr-", "request_id", "failure", "raw_text", "arrival_ns", "first_audio",
        "asr", "transcript", "route",
    )
    for path in first.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, (path.name, token)

    key = json.loads(key_one.read_bytes())
    assert key["schema"] == review.KEY_SCHEMA
    assert "not a cryptographic signature" in key["provenance_note"]
    assert key["scope"].startswith("Primary requests only")
    assert len(key["requests"]) == 72
    assert all(item["phase"] == "primary" for item in key["requests"])
    assert not key_one.is_relative_to(first)
    assert not key_one.is_relative_to(base_run)
    source, plan = frozen_plans()
    repeat_ids = {row["request_id"] for row in plan["requests"] if row["phase"] == "repeat"}
    assert repeat_ids.isdisjoint(item["request_id"] for item in key["requests"])

    first_request = key["requests"][0]
    text_item = json.loads((first / f"{first_request['text_id']}.json").read_bytes())
    case = plan["cases"][first_request["case_id"]]
    assert text_item["visible_reply"] == f"Reply for {case['id']}."
    assert text_item["fact_rubric"] == {
        "required_facts": case["facts"], "prohibited_values": case.get("stale", {}),
    }

    audio_entry = manifest["audio"][0]
    chunks = wav_chunks((first / audio_entry["wav"]).read_bytes())
    assert struct.unpack("<HHIIHH", chunks[b"fmt "]) == (3, 1, 24000, 96000, 4, 32)
    assert struct.unpack("<I", chunks[b"fact"])[0] * 4 == len(chunks[b"data"])
    assert set(chunks) == {b"fmt ", b"fact", b"data"}
    keyed = next(item for item in key["requests"] if item["audio_id"] == audio_entry["id"])
    assert hashlib.sha256(chunks[b"data"]).hexdigest() == keyed["audio_sha256"]

    first_files = sorted(path.relative_to(first).as_posix()
                         for path in first.rglob("*") if path.is_file())
    second_files = sorted(path.relative_to(second).as_posix()
                          for path in second.rglob("*") if path.is_file())
    assert first_files == second_files
    for name in first_files:
        assert (first / name).read_bytes() == (second / name).read_bytes()
    assert key_one.read_bytes() == key_two.read_bytes()


@pytest.mark.parametrize("defect", ["event_bytes", "manifest_hash", "unlisted", "missing",
                                    "unsafe_path"])
def test_manifest_roster_and_hash_tampering_is_rejected(base_run, tmp_path, capsys, defect):
    evidence = copy_run(base_run, tmp_path / "evidence")
    manifest_path = evidence / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if defect == "event_bytes":
        (evidence / "events/vr-0025.jsonl").write_bytes(b'{"changed": true}\n')
    elif defect == "manifest_hash":
        manifest["files"][0]["sha256"] = "0" * 64
        manifest_path.write_bytes(contract._encoded(manifest))
    elif defect == "unlisted":
        (evidence / "events/vr-9999.jsonl").write_bytes(b"{}\n")
    elif defect == "missing":
        entry = next(item for item in manifest["files"] if item["path"].startswith("audio/"))
        (evidence / entry["path"]).unlink()
    else:
        manifest["files"][0]["path"] = "../run.json"
        manifest_path.write_bytes(contract._encoded(manifest))
    review_dir, key = tmp_path / "review", tmp_path / "key.json"
    error = run_cli(capsys, evidence, review_dir, key).casefold()
    assert "evidence" in error
    assert not review_dir.exists() and not key.exists()


def test_incomplete_run_is_rejected_without_output(tmp_path, capsys):
    evidence = build_screen(tmp_path / "evidence", complete=False)
    run = json.loads((evidence / "run.json").read_bytes())
    assert run["status"] == "in_progress"
    review_dir, key = tmp_path / "review", tmp_path / "key.json"
    error = run_cli(capsys, evidence, review_dir, key).casefold()
    assert "not complete" in error
    assert not review_dir.exists() and not key.exists()


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda run: run["provenance"].update({"fixture": "fake"}), "test-fake"),
        (lambda run: run["provenance"].update(capture_kind="unscored_local_bringup"),
         "synthetic diagnostic"),
        (lambda run: run["provenance"].update(input_audio_source="human-read-replay"),
         "audio source"),
        (lambda run: run["provenance"].update(model_sha256="0" * 64), "pinned"),
        (lambda run: run["provenance"].update(runner_sha256="runner-sha"), "runner"),
        (lambda run: run["provenance"]["server_props"].update(build_info="b19000-test"), "b12032"),
        (lambda run: run["provenance"].pop("launch_argv"), "launch argv"),
        (lambda run: run.update(dataset_sha256="0" * 64), "dataset"),
        (lambda run: run["rows"].pop(), "83"),
        (lambda run: run["rows"][0].update(request_id="vr-9999"), "roster"),
    ],
)
def test_fake_incomplete_and_unpinned_evidence_is_rejected(base_run, tmp_path, capsys,
                                                            mutate, expected):
    evidence = copy_run(base_run, tmp_path / "evidence")
    rewrite_run(evidence, mutate)
    review_dir, key = tmp_path / "review", tmp_path / "key.json"
    error = run_cli(capsys, evidence, review_dir, key).casefold()
    assert expected in error
    assert not review_dir.exists() and not key.exists()


def change_route(run):
    row = run["rows"][0]
    row["route"] = next(name for name in review.ROUTES if name != row["route"])


def change_pcm_samples(run):
    row = next(entry for entry in run["rows"] if entry["pcm"] is not None)
    row["pcm"]["samples"] = 1


@pytest.mark.parametrize("mutate", [change_route, change_pcm_samples])
def test_roster_and_pcm_metadata_mismatch_is_rejected(base_run, tmp_path, capsys, mutate):
    evidence = copy_run(base_run, tmp_path / "evidence")
    rewrite_run(evidence, mutate)
    review_dir, key = tmp_path / "review", tmp_path / "key.json"
    error = run_cli(capsys, evidence, review_dir, key).casefold()
    assert "route" in error or "pcm" in error
    assert not review_dir.exists() and not key.exists()


def test_non_finite_decoded_pcm_is_rejected(base_run, tmp_path, capsys):
    evidence = copy_run(base_run, tmp_path / "evidence")
    run = json.loads((evidence / "run.json").read_bytes())
    row = next(entry for entry in run["rows"] if entry["pcm"] is not None)
    payload = struct.pack("<f", float("nan")) * 4
    name = f"audio/{row['request_id']}.f32"
    (evidence / name).write_bytes(payload)
    row["pcm"]["samples"] = 4
    row["pcm"]["sha256"] = hashlib.sha256(payload).hexdigest()
    member = next(item for item in row["files"] if item["path"] == name)
    member["bytes"] = len(payload)
    member["sha256"] = row["pcm"]["sha256"]
    write_run(evidence, run)
    update_manifest_entry(evidence, name, payload)
    review_dir, key = tmp_path / "review", tmp_path / "key.json"
    error = run_cli(capsys, evidence, review_dir, key).casefold()
    assert "non-finite" in error
    assert not review_dir.exists() and not key.exists()


def test_missing_audio_and_repeats_are_not_review_items(tmp_path):
    source, plan = frozen_plans()
    missing = next(
        row["request_id"] for row in plan["requests"]
        if row["phase"] == "primary" and "audio" in plan["routes"][row["route"]]["outputs"]
    )
    evidence = build_screen(tmp_path / "evidence", missing_audio={missing})
    review_dir, key_path = tmp_path / "review", tmp_path / "key.json"
    export_cli(evidence, review_dir, key_path)

    manifest = json.loads((review_dir / "manifest.json").read_bytes())
    assert manifest["counts"] == {"text": 72, "audio": 47}
    key = json.loads(key_path.read_bytes())
    assert len(key["requests"]) == 72
    item = next(entry for entry in key["requests"] if entry["request_id"] == missing)
    assert item["audio_id"] is None and item["failure"] == "missing_audio"
    repeat_ids = {row["request_id"] for row in plan["requests"] if row["phase"] == "repeat"}
    assert {entry["request_id"] for entry in key["requests"]}.isdisjoint(repeat_ids)
    assert all(entry["phase"] == "primary" for entry in key["requests"])


def test_preflight_rejects_reflected_or_existing_destinations(base_run, tmp_path, capsys):
    evidence = copy_run(base_run, tmp_path / "evidence")
    existing_review = tmp_path / "existing-review"
    existing_review.mkdir()
    sentinel = existing_review / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    missing_key = tmp_path / "first-key.json"
    assert "already exists" in run_cli(capsys, evidence, existing_review, missing_key).casefold()
    assert sentinel.read_text(encoding="utf-8") == "keep" and not missing_key.exists()

    existing_key = tmp_path / "existing-key.json"
    existing_key.write_text("keep", encoding="utf-8")
    fresh_review = tmp_path / "fresh-review"
    assert "already exists" in run_cli(capsys, evidence, fresh_review, existing_key).casefold()
    assert existing_key.read_text(encoding="utf-8") == "keep" and not fresh_review.exists()

    nested_review = tmp_path / "nested-review"
    nested_key = nested_review / "key.json"
    assert "outside" in run_cli(capsys, evidence, nested_review, nested_key).casefold()
    assert not nested_review.exists()

    evidence_key = evidence / "key.json"
    assert "evidence" in run_cli(capsys, evidence, tmp_path / "third-review", evidence_key).casefold()
    assert not evidence_key.exists() and not (tmp_path / "third-review").exists()

    inside_evidence = evidence / "packet"
    assert "overlap" in run_cli(capsys, evidence, inside_evidence, tmp_path / "fourth-key.json").casefold()
    assert not inside_evidence.exists() and not (tmp_path / "fourth-key.json").exists()


def make_directory_link(source, target):
    try:
        os.symlink(source, target, target_is_directory=True)
        return True
    except (NotImplementedError, OSError):
        pass
    if os.name == "nt":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(target), str(source)],
            capture_output=True, text=True, check=False,
        )
        return result.returncode == 0
    return False


def test_symlinked_or_junctioned_evidence_is_rejected(base_run, tmp_path, capsys):
    evidence = copy_run(base_run, tmp_path / "evidence")
    events, moved = evidence / "events", tmp_path / "moved-events"
    shutil.copytree(events, moved)
    shutil.rmtree(events)
    if not make_directory_link(moved, events):
        pytest.skip("Directory links are unavailable on this platform")
    review_dir, key = tmp_path / "review", tmp_path / "key.json"
    error = run_cli(capsys, evidence, review_dir, key).casefold()
    assert "link" in error
    assert not review_dir.exists() and not key.exists()
