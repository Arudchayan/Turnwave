"""Unscored live route checks against an already launched local Turnwave server."""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit
import wave

import websocket

from benchmarks.live_server import _flag, _local_processes, local_path
from benchmarks.provenance import _default_fetch_json, sha256_file
from benchmarks.voice_reliability import (
    DATASET, EvidenceRun, _encoded, _input_wav_info, _plan_hash, make_plan, sha256,
)
from benchmarks.voice_reliability_identity import MODEL_SHA256, PROJECTOR_SHA256
from scripts.spoken_style_pilot import STOCK_STYLE, server_provenance
from client import strip_think_tags
from realtime_client import RealtimeClient

CAP = 256


def provenance(args):
    if args.server_identity is not None:
        record = json.loads(args.server_identity.read_bytes())
        endpoint = urlsplit(args.url)
        if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1"
                or record["url"] != args.url or endpoint.path or endpoint.query or endpoint.fragment):
            raise ValueError("Identity must describe the same loopback endpoint")
        props = _default_fetch_json(args.url + "/props")
        models = _default_fetch_json(args.url + "/v1/models")
        fields = ("model_path", "build_info", "default_generation_settings")
        if ([entry["id"] for entry in models["data"]] != [record["served_id"]]
                or any(props.get(key) != record["server_props"].get(key) for key in fields)
                or local_path(record["launch_argv"][0]) != local_path(args.runner)
                or local_path(_flag(record["launch_argv"], "-m", "--model")) != local_path(args.model)
                or local_path(_flag(record["launch_argv"], "-mm", "--mmproj")) != local_path(args.projector)
                or (record["model_sha256"], record["projector_sha256"]) != (MODEL_SHA256, PROJECTOR_SHA256)):
            raise ValueError("Linux server identity disagrees with live endpoints or pinned paths")
        return {**record, "input_audio_source": args.audio_source,
                "capture_kind": "unscored_local_bringup"}

    observed = server_provenance(args.url, args.model, args.projector)
    if (observed["model_sha256"], observed["projector_sha256"]) != (MODEL_SHA256, PROJECTOR_SHA256):
        raise ValueError("Live artifacts do not match the pinned GGUF and projector")
    endpoint = urlsplit(args.url)
    commands = [items for items in _local_processes()
                if "--port" in items and _flag(items, "--port") == str(endpoint.port)]
    if len(commands) != 1:
        raise ValueError("Could not identify one launch command for the live server")
    runner = local_path(commands[0][0])
    if runner != local_path(args.runner):
        raise ValueError(f"Unexpected live runner: {runner}")
    version = subprocess.run(
        ["wsl", "-d", "Ubuntu", "--exec", "readlink", "-f", commands[0][0]],
        capture_output=True, text=True, timeout=10, check=True,
    ).stdout.strip() if observed["hardware"]["platform"].startswith("Windows") else str(runner.resolve())
    if "b12032" not in version:
        raise ValueError(f"Live runner is outside the pinned b12032 install: {version}")
    return {**observed, "runner_path": str(runner), "runner_sha256": sha256_file(runner),
            "launch_argv": commands[0], "input_audio_source": args.audio_source,
            "capture_kind": "unscored_local_bringup"}


def capture(recorder, endpoint, modalities, instructions, text, wav_bytes, deadline):
    """Share one message flow across routes; only input and output mode change."""
    started = time.monotonic_ns()
    first_audio = None
    submitted = None
    fragments, audio = [], bytearray()
    completion, failure, acknowledged = None, None, None
    socket = None

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("Bring-up request exceeded its remaining time budget")
        return seconds

    def receive():
        socket.settimeout(remaining())
        event = json.loads(socket.recv())
        recorder.event(event, arrival_ns=time.monotonic_ns() - started)
        if event.get("type") == "error":
            raise RuntimeError(RealtimeClient._error_text(event))
        return event

    def send(event):
        socket.settimeout(remaining())
        socket.send(json.dumps(event))

    try:
        socket = websocket.create_connection(endpoint, timeout=remaining())
        if receive().get("type") != "session.created":
            raise RuntimeError("Expected session.created before configuring the session")
        send({"type": "session.update", "session": {"instructions": instructions,
              "output_modalities": modalities, "max_output_tokens": CAP}})
        while True:
            event = receive()
            if event.get("type") == "session.updated":
                acknowledged = (event.get("session") or {}).get("output_modalities")
                if acknowledged is not None and set(acknowledged) != set(modalities):
                    raise RuntimeError(f"Server acknowledged different output modalities: {acknowledged}")
                break
        if wav_bytes is not None:
            with wave.open(BytesIO(wav_bytes), "rb") as wav:
                pcm = wav.readframes(wav.getnframes())
            for offset in range(0, len(pcm), 6400):
                send({"type": "input_audio_buffer.append",
                      "audio": base64.b64encode(pcm[offset:offset + 6400]).decode("ascii")})
            send({"type": "input_audio_buffer.commit"})
        else:
            send({"type": "conversation.item.create", "item": {
                "type": "message", "role": "user", "content": [{"type": "input_text", "text": text}],
            }})
        submitted = time.monotonic_ns()
        send({"type": "response.create", "response": {"output_modalities": modalities, "max_output_tokens": CAP}})
        while True:
            event = receive()
            kind = event.get("type")
            if kind == "response.output_text.delta":
                fragments.append(event.get("delta") or "")
            elif kind == "response.output_audio.delta":
                if "audio" not in modalities:
                    raise RuntimeError("Text-only request emitted an audio event")
                samples = RealtimeClient._audio(event.get("delta") or "")
                if len(samples):
                    if first_audio is None:
                        first_audio = time.monotonic_ns() - submitted
                    audio.extend(samples.astype("<f4", copy=False).tobytes())
            elif kind == "response.done":
                completion = event.get("response") or {}
                if completion.get("status") == "incomplete":
                    failure = "truncated"
                break
    except (websocket.WebSocketException, ConnectionError, TimeoutError) as exc:
        failure = "transport_disconnect"
        recorder.event({"type": "turnwave.capture_error", "error": str(exc)}, arrival_ns=time.monotonic_ns() - started)
    except (RuntimeError, ValueError) as exc:
        failure = "incomplete_response"
        recorder.event({"type": "turnwave.capture_error", "error": str(exc)}, arrival_ns=time.monotonic_ns() - started)
    finally:
        if socket is not None:
            socket.close(timeout=0.25)

    finished = time.monotonic_ns()
    recorder.event({
        "type": "turnwave.capture_summary", "acknowledged_modalities": acknowledged,
        "request_ns": finished - started, "response_ns": None if submitted is None else finished - submitted,
        "first_audio_ns": first_audio,
    }, arrival_ns=finished - started)
    raw = "".join(fragments)
    visible, _ = strip_think_tags(raw)
    recorder.finish(raw_text=raw, visible_text=visible, completion=completion,
                    pcm=bytes(audio), failure=failure)
    return recorder.state["rows"][-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8091")
    for name in ("model", "projector", "runner", "recordings", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--audio-source", choices=("synthetic", "human-read-replay"), required=True)
    parser.add_argument("--phase", choices=("bring-up", "synthetic-screen"), default="bring-up")
    parser.add_argument("--server-identity", type=Path, help="fresh host-side identity from the owned Linux launcher")
    parser.add_argument("--budget-s", type=int, default=720)
    parser.add_argument("--request-timeout-s", type=int, default=120)
    parser.add_argument("--resume", action="store_true", help="recover an interrupted attempt without replay")
    args = parser.parse_args(argv)
    if not (1 <= args.request_timeout_s <= args.budget_s <= 720):
        parser.error("Use a positive request timeout within the 12-minute run budget")
    screening = args.phase == "synthetic-screen"
    if screening and args.audio_source != "synthetic":
        parser.error("The synthetic screen uses synthetic speech on every recorded-input case")
    try:
        deadline = time.monotonic() + args.budget_s
        source_plan = make_plan(DATASET.read_bytes())
        phases = ("primary", "repeat") if screening else ("bring_up",)
        plan = {**source_plan, "mode": "synthetic_screen" if screening else "unscored_bringup",
                "source_plan_sha256": _plan_hash(source_plan),
                "counts": {phase: source_plan["counts"][phase] for phase in phases},
                "requests": [row for row in source_plan["requests"] if row["phase"] in phases]}
        audio = {row["case_id"]: (args.recordings / f"{row['case_id']}.wav").read_bytes()
                 for row in plan["requests"] if row["route"] == "recorded_speech_interleaved"}
        audio_hashes = {}
        if screening:
            for case, recording in audio.items():
                info, valid = _input_wav_info(recording)
                if not valid:
                    raise ValueError(f"{case}: invalid synthetic screen WAV")
                audio_hashes[case] = info["sha256"]
        observed = provenance(args)
        if screening:
            observed.update(capture_kind="synthetic_diagnostic_screen", input_audio_hashes=audio_hashes)
        if args.resume:
            previous = json.loads((args.out / "run.json").read_bytes())
            if previous["status"] != "in_progress" or (not screening and any(
                row["failure"] not in (None, "interrupted") for row in previous["rows"]
            )):
                raise ValueError("Can only resume a bring-up interrupted by the harness")
            original = previous["provenance"]
            keys = ("model_sha256", "projector_sha256", "runner_sha256", "launch_argv", "input_audio_source")
            if screening:
                keys += ("input_audio_hashes",)
            if any(original[key] != observed[key] for key in keys):
                raise ValueError("Cannot resume with different launch settings, artifacts or audio source")
            record = EvidenceRun.recover(args.out, plan)
            record.state["provenance"].setdefault("resume_provenance", []).append({
                "after_requests": len(record.state["rows"]), **observed,
            })
            record._checkpoint()
        else:
            record = EvidenceRun(args.out, plan, provenance={**observed, "source_plan_sha256": _plan_hash(source_plan)})
        endpoint = "ws://" + urlsplit(args.url).netloc + "/v1/realtime"
        failures = 0
        for row in reversed(record.state["rows"]):
            if row["failure"] in (None, "interrupted"):
                break
            failures += 1
        if screening and failures >= 3:
            raise ValueError("The screen already reached its three-consecutive-failure stop condition")
        for item in plan["requests"][len(record.state["rows"]):]:
            if time.monotonic() >= deadline:
                raise TimeoutError("Run budget exhausted; kept the completed checkpoints")
            route = plan["routes"][item["route"]]
            modalities = route["outputs"]
            mode = "Respond in interleaved text and audio." if "audio" in modalities else "Respond in text."
            instructions = f"{mode} {STOCK_STYLE}"
            recording = audio[item["case_id"]] if route["input"] == "wav" else None
            contract = {"endpoint": endpoint, "instructions": instructions, "output_modalities": modalities,
                        "max_output_tokens": CAP, "audio_append_chunk_bytes": 6400, "audio_commit": recording is not None}
            ok = record.begin(endpoint=endpoint, template_sha256=sha256(_encoded(contract)),
                              generation={**contract, "server_reported_seed": record.state["provenance"]["server_reported_seed"]},
                              input_wav=recording)
            if not ok:
                raise ValueError(f"{item['request_id']}: invalid bring-up WAV")
            result = capture(record, endpoint, modalities, instructions,
                             record.state["active"]["reference_text"], recording,
                             min(deadline, time.monotonic() + args.request_timeout_s))
            print(f"{item['request_id']} {item['route']}: {result['failure'] or 'ok'}", flush=True)
            failures = failures + 1 if result["failure"] else 0
            if failures >= (3 if screening else 1):
                return 1
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
