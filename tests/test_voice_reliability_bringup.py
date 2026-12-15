import base64
from argparse import Namespace
from io import BytesIO
import json
import struct
import time
import wave

import pytest

from benchmarks import voice_reliability as contract
from benchmarks import voice_reliability_bringup as bringup
from benchmarks import voice_reliability_identity as identity


class FakeSocket:
    def __init__(self, events):
        self.events = iter(events)
        self.sent = []
        self.closed = False

    def settimeout(self, timeout):
        assert timeout > 0

    def send(self, message):
        self.sent.append(json.loads(message))

    def recv(self):
        return json.dumps(next(self.events))

    def close(self, *, timeout):
        self.closed = True


def recording():
    raw = BytesIO()
    with wave.open(raw, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x00\x10" * 4000)
    return raw.getvalue()


@pytest.mark.parametrize("route", list(contract.ROUTES))
def test_same_realtime_protocol_across_bringup_routes(tmp_path, monkeypatch, route):
    plan = contract.make_plan(contract.DATASET.read_bytes())
    plan["requests"] = [next(item for item in plan["requests"] if item["route"] == route)]
    recorder = contract.EvidenceRun(tmp_path / "evidence", plan, provenance={})
    descriptor = plan["routes"][route]
    modalities = descriptor["outputs"]
    wav = recording() if descriptor["input"] == "wav" else None
    events = [
        {"type": "session.created"},
        {"type": "session.updated", "session": {"output_modalities": modalities}},
        {"type": "response.output_text.delta", "delta": "<think>hidden</think>Six."},
    ]
    if "audio" in modalities:
        events.append({"type": "response.output_audio.delta",
                       "delta": base64.b64encode(struct.pack("<hh", -100, 100)).decode()})
    events.append({"type": "response.done", "response": {"status": "completed"}})
    socket = FakeSocket(events)
    monkeypatch.setattr(bringup.websocket, "create_connection", lambda *args, **kwargs: socket)
    assert recorder.begin(endpoint="fake://local", template_sha256="a" * 64, generation={}, input_wav=wav)
    result = bringup.capture(recorder, "fake://local", modalities, "instructions", "input", wav, time.monotonic() + 2)
    kinds = [message["type"] for message in socket.sent]
    if wav:
        assert kinds == ["session.update", "input_audio_buffer.append", "input_audio_buffer.append",
                         "input_audio_buffer.commit", "response.create"]
        with wave.open(BytesIO(wav), "rb") as stream:
            sent_pcm = b"".join(base64.b64decode(message["audio"]) for message in socket.sent[1:-2])
            assert sent_pcm == stream.readframes(stream.getnframes())
    else:
        assert kinds == ["session.update", "conversation.item.create", "response.create"]
        assert socket.sent[1]["item"]["content"][0]["text"] == "input"
    assert socket.sent[0]["session"]["output_modalities"] == modalities
    assert socket.sent[-1]["response"]["output_modalities"] == modalities
    assert socket.closed
    assert result["failure"] is None and result["visible_text"] == "Six."
    assert result["raw_text"] == "<think>hidden</think>Six."
    if "audio" in modalities:
        assert result["pcm"]["samples"] == 2
    else:
        assert result["pcm"] is None


def test_text_mode_mismatch_stops_before_request(tmp_path, monkeypatch):
    plan = contract.make_plan(contract.DATASET.read_bytes())
    plan["requests"] = plan["requests"][:1]
    recorder = contract.EvidenceRun(tmp_path / "evidence", plan, provenance={})
    socket = FakeSocket([
        {"type": "session.created"},
        {"type": "session.updated", "session": {"output_modalities": ["text", "audio"]}},
    ])
    monkeypatch.setattr(bringup.websocket, "create_connection", lambda *args, **kwargs: socket)
    assert recorder.begin(endpoint="fake://local", template_sha256="a" * 64, generation={})
    result = bringup.capture(recorder, "fake://local", ["text"], "instructions", "input", None, time.monotonic() + 2)
    assert result["failure"] == "incomplete_response"
    assert [message["type"] for message in socket.sent] == ["session.update"]


def test_text_mode_actual_audio_is_rejected_even_after_matching_ack(tmp_path, monkeypatch):
    plan = contract.make_plan(contract.DATASET.read_bytes())
    plan["requests"] = plan["requests"][:1]
    recorder = contract.EvidenceRun(tmp_path / "evidence", plan, provenance={})
    socket = FakeSocket([
        {"type": "session.created"},
        {"type": "session.updated", "session": {"output_modalities": ["text"]}},
        {"type": "response.output_audio.delta", "delta": "AAA="},
    ])
    monkeypatch.setattr(bringup.websocket, "create_connection", lambda *args, **kwargs: socket)
    assert recorder.begin(endpoint="fake://local", template_sha256="a" * 64, generation={})
    result = bringup.capture(recorder, "fake://local", ["text"], "instructions", "input", None, time.monotonic() + 2)
    assert result["failure"] == "incomplete_response"
    assert result["pcm"] is None and socket.closed
    trace = (recorder.directory / "events/vr-0001.jsonl").read_text(encoding="utf-8")
    assert "Text-only request emitted an audio event" in trace


def test_resume_skips_completed_and_interrupted_requests(tmp_path, monkeypatch):
    source = contract.make_plan(contract.DATASET.read_bytes())
    plan = {**source, "mode": "unscored_bringup", "source_plan_sha256": contract._plan_hash(source),
            "counts": {"bring_up": 24}, "requests": [r for r in source["requests"] if r["phase"] == "bring_up"]}
    observed = dict(model_sha256="model", projector_sha256="projector", runner_sha256="runner",
                    launch_argv=["fake"], input_audio_source="synthetic", server_reported_seed=None)
    directory = tmp_path / "evidence"
    run = contract.EvidenceRun(directory, plan, provenance=observed)
    begin = dict(endpoint="fake://local", template_sha256="a" * 64, generation={})
    assert run.begin(**begin)
    run.finish(visible_text="Six.", completion={"status": "completed"})
    assert run.begin(**begin)
    run.event({"type": "response.output_text.delta", "delta": "partial"}, arrival_ns=1)
    for request in plan["requests"]:
        (tmp_path / (request["case_id"] + ".wav")).write_bytes(recording())

    attempted = []

    def capture_remaining(recorder, endpoint, modalities, instructions, text, wav, deadline):
        attempted.append(recorder.state["active"]["request_id"])
        pcm = struct.pack("<f", 0.1) if "audio" in modalities else b""
        recorder.finish(visible_text="Fake.", completion={"status": "completed"}, pcm=pcm)
        return recorder.state["rows"][-1]

    monkeypatch.setattr(bringup, "provenance", lambda args: observed)
    monkeypatch.setattr(bringup, "capture", capture_remaining)
    assert bringup.main(["--resume", "--model", "unused", "--projector", "unused", "--runner", "unused",
                         "--recordings", str(tmp_path), "--audio-source", "synthetic",
                         "--out", str(directory)]) == 0
    updated = json.loads((directory / "run.json").read_bytes())
    assert attempted == [r["request_id"] for r in plan["requests"][2:]]
    assert updated["status"] == "complete"
    assert updated["rows"][0]["failure"] is None
    assert updated["rows"][1]["failure"] == "interrupted"
    assert updated["provenance"]["resume_provenance"][0]["after_requests"] == 2


def test_linux_identity_is_checked_against_live_windows_endpoint(tmp_path, monkeypatch):
    url = "http://127.0.0.1:8091"
    model, projector, runner = [tmp_path / name for name in ("model", "projector", "llama-server")]
    props = {
        "model_path": str(model), "build_info": "b12032-test",
        "default_generation_settings": {"params": {"temperature": 0, "seed": 42}},
    }
    command = [str(runner), "-m", str(model), "-mm", str(projector), "--port", "8091"]
    record = {
        "model_sha256": identity.MODEL_SHA256, "projector_sha256": identity.PROJECTOR_SHA256,
        "server_props": props,
    }
    monkeypatch.setattr(identity, "verify_server", lambda *args: (model, projector, "served"))
    monkeypatch.setattr(identity, "_local_processes", lambda: [command])
    monkeypatch.setattr(identity, "collect_provenance", lambda **kwargs: record)
    monkeypatch.setattr(identity, "sha256_file", lambda path: "runner-sha")
    snapshot = identity.collect(url, model, projector, runner)
    assert snapshot["launch_argv"] == command and snapshot["server_reported_seed"] == 42
    path = tmp_path / "identity.json"
    path.write_text(json.dumps(snapshot))
    responses = {url + "/props": props, url + "/v1/models": {"data": [{"id": "served"}]}}
    monkeypatch.setattr(bringup, "_default_fetch_json", responses.__getitem__)
    args = Namespace(url=url, model=model, projector=projector, runner=runner,
                     server_identity=path, audio_source="synthetic")
    assert bringup.provenance(args)["runner_sha256"] == "runner-sha"
    responses[url + "/props"] = {**props, "build_info": "different"}
    with pytest.raises(ValueError, match="disagrees"):
        bringup.provenance(args)


def test_synthetic_screen_uses_only_primary_and_repeat_and_keeps_isolated_failure(tmp_path, monkeypatch):
    plan = contract.make_plan(contract.DATASET.read_bytes())
    for request in plan["requests"]:
        if request["phase"] == "primary" and request["route"] == "recorded_speech_interleaved":
            (tmp_path / (request["case_id"] + ".wav")).write_bytes(recording())
    observed = {"server_reported_seed": None}
    calls = []

    def capture(recorder, endpoint, modalities, instructions, text, wav, deadline):
        calls.append(recorder.state["active"]["request_id"])
        failure = "transport_disconnect" if len(calls) == 2 else None
        pcm = struct.pack("<f", 0.1) if "audio" in modalities and failure is None else b""
        recorder.finish(visible_text="Fake.", completion={"status": "completed"}, pcm=pcm, failure=failure)
        return recorder.state["rows"][-1]

    monkeypatch.setattr(bringup, "provenance", lambda args: observed)
    monkeypatch.setattr(bringup, "capture", capture)
    directory = tmp_path / "evidence"
    assert bringup.main(["--phase", "synthetic-screen", "--model", "unused", "--projector", "unused",
                         "--runner", "unused", "--recordings", str(tmp_path), "--audio-source",
                         "synthetic", "--out", str(directory)]) == 0
    run = json.loads((directory / "run.json").read_bytes())
    assert calls == [row["request_id"] for row in plan["requests"] if row["phase"] != "bring_up"]
    assert len(run["provenance"]["input_audio_hashes"]) == 24
    assert run["rows"][1]["failure"] == "transport_disconnect"
