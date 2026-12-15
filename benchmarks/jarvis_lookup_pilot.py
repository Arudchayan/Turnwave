"""Replay a corrected local lookup through the Assistant's JARVIS entry points."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import time
from threading import Event
from types import SimpleNamespace
import wave
from unittest.mock import patch

import numpy as np

from benchmarks.jarvis_simulation import CORPUS, Rehearsal
from benchmarks.voice_reliability import _encoded, _input_wav_info, sha256
from benchmarks.voice_reliability_identity import MODEL_DIR, MODEL_NAME, PROJECTOR_NAME, RUNNER, URL

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from app import Assistant
from client import wav16k_bytes
from lfm3_client import LFM3Client
from synth.spoken_search_probe import CapturingPlayer, SilentFront, SilentMic

INITIAL = "Look up the uncontrolled inspection trial."
CORRECTION = "Correction. Use only the controlled inspection trial."
SOURCE = re.compile(r"\b(?:uncontrolled|controlled)\b", re.IGNORECASE)
TOOL = "read_inspection_fixture"


class FixtureVoice:
    """Offline control: recognize only the two frozen WAVs and emit test PCM."""

    instructions = ""
    text_only = True
    base = "fixture://local"

    def __init__(self, transcripts):
        self.transcripts = transcripts

    def health(self):
        return True

    def asr_text(self, wav, turn=None):
        return self.transcripts.get(sha256(wav), "")

    def chat_text(self, text, turn, first, on_text=None, collect_audio=True, **kwargs):
        raise RuntimeError("The fixture should not route to free-form model generation")

    def tts(self, text, turn, max_tokens=128, on_audio=None):
        pcm = np.full(2400, 0.05, dtype=np.float32)
        if on_audio:
            on_audio(pcm)
        turn.audio_samples += len(pcm)
        turn.finish_reason = "stop"
        turn.done.set()

    def close(self):
        pass


def read_inputs(directory):
    arrays, transcripts, metadata = [], {}, {}
    for file, words in (("initial.wav", INITIAL), ("correction.wav", CORRECTION)):
        wav = (directory / file).read_bytes()
        info, valid = _input_wav_info(wav)
        if not valid:
            raise ValueError(f"{file} must be 16 kHz mono PCM16")
        with wave.open(str(directory / file), "rb") as stream:
            pcm = stream.readframes(stream.getnframes())
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        arrays.append(audio)
        replay_hash = sha256(wav16k_bytes(audio))
        transcripts[replay_hash] = words
        metadata[file] = {"expected_words": words, **info, "assistant_input_sha256": replay_hash}
    return arrays, transcripts, metadata


def wait_done(job):
    deadline = time.monotonic() + 45
    for phase in (job.generation_closed, job.playback_closed):
        if not phase.wait(max(0, deadline - time.monotonic())):
            raise TimeoutError("Assistant job did not finish before the pilot cap")


def exercise(directory, sources, app, player, mode, recordings, *, save_audio):
    run = Rehearsal(directory, sources, scope=INITIAL)
    started, release = Event(), Event()
    arguments = []
    start = time.perf_counter()
    capture_start = None
    captured_at = None
    original_tool_answer = app.jarvis.tool_answer

    def dispatch(text, turn):
        matches = SOURCE.findall(text.lower())
        if len(matches) != 1:
            return "tool_error", {"message": "Expected one inspection trial name"}
        source = matches[0]
        arguments.append(source)
        intended = "controlled" if run.task.current["scope"] == CORRECTION else "uncontrolled"
        if source != intended:
            return "tool_error", {"message": "That source is outside the fixture's current scope"}
        ticket = run.lookup(source)
        if len(arguments) == 1:
            started.set()
            if not release.wait(15):
                run.task.fail_work(ticket, "Pilot lookup timed out")
                return "tool_error", {"message": "Pilot lookup timed out"}
        if not run.deliver(ticket, source):
            return "tool_error", {"message": "Lookup belongs to an old task revision"}
        if not run.brief([ticket]):
            return "tool_error", {"message": "Citation check failed"}
        return TOOL, run.task.current["brief"]["text"]

    def submit(index):
        if mode == "recorded_sapi":
            return app.submit_audio(recordings[index])
        return app.submit_text((INITIAL, CORRECTION)[index])

    original, replacement = None, None
    try:
        # The live app's normal capture/play queues still run; only the local tool
        # and the output device are fixtures. In the offline control, voice is too.
        with patch.object(app.jarvis.tools, "dispatch", dispatch), patch.object(
            app.jarvis, "tool_answer", side_effect=lambda tool, result: (
                result if tool == TOOL else original_tool_answer(tool, result)
            ),
        ):
            original = submit(0)
            if not started.wait(30):
                raise TimeoutError("Initial request did not start a lookup")
            if mode == "typed_stop":
                run.task.cancel()
                app.interrupt("pilot stop")
            else:
                run.task.revise(CORRECTION)
                capture_start = time.perf_counter()
                replacement = submit(1)
            release.set()
            wait_done(original)
            if replacement is not None:
                wait_done(replacement)
                captured_at = replacement.first_play_at or None
            run.reopen()
    finally:
        release.set()

    completed = run.task.current["brief"]
    samples = np.concatenate(player.samples) if player.samples else np.zeros(0, dtype=np.float32)
    old_rejected = any(event["kind"] == "lookup_returned" and not event["accepted"] for event in run.events)
    checks = {
        "exact_lookup_arguments": arguments == (["uncontrolled"] if mode == "typed_stop" else
                                                 ["uncontrolled", "controlled"]),
        "old_result_rejected": old_rejected,
        "old_reply_suppressed": not original.jarvis_answer and original.played_samples == 0,
    }
    if replacement is None:
        checks["no_brief_or_audio"] = completed is None and not len(samples)
    else:
        checks["corrected_brief_survived_reopen"] = (
            completed is not None and completed["text"] == CORPUS["controlled"]
            and {link["source_id"] for link in completed["details"]["source_links"]} == {"controlled"}
        )
        checks["corrected_speech_requested"] = (
            replacement.jarvis_tool == TOOL and replacement.jarvis_answer == CORPUS["controlled"]
        )
        checks["capture_has_pcm"] = bool(len(samples)) and not replacement.turn.error
    if save_audio and len(samples):
        (directory / "output.f32").write_bytes(samples.astype("<f4", copy=False).tobytes())

    phases = None
    if replacement is not None and replacement.turn.ttft is not None and captured_at is not None:
        tts_requested = replacement.turn.t_req
        first_pcm = tts_requested + replacement.turn.ttft
        phases = {
            "asr_seconds": replacement.asr_s,
            "submit_to_tts_request_seconds": tts_requested - capture_start,
            "tts_request_to_first_pcm_seconds": replacement.turn.ttft,
            "first_pcm_to_capture_seconds": captured_at - first_pcm,
        }
    row = run.finish(checks)
    return {
        **row, "mode": mode, "arguments": arguments,
        "initial_input_text": original.agent_input,
        "replacement_input_text": replacement.agent_input if replacement is not None else None,
        "corrected_tts_text": replacement.jarvis_answer if replacement is not None else None,
        "decoded_seconds": len(samples) / 24000,
        "request_to_first_capture_seconds": (
            max(0, captured_at - capture_start) if captured_at is not None and capture_start is not None else None
        ),
        "correction_phases": phases,
        "elapsed_seconds": time.perf_counter() - start,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="initial.wav and correction.wav (synthetic)")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--out", type=Path, help="new private output directory")
    output.add_argument("--check-inputs", action="store_true", help="validate both replay WAVs and exit")
    parser.add_argument("--identity", type=Path, help="fresh server identity; omit for stubbed ASR/TTS")
    parser.add_argument("--model-dir", default=MODEL_DIR)
    parser.add_argument("--repetitions", type=int, choices=range(1, 6), default=1,
                        help="number of matched correction pairs, alternating order")
    args = parser.parse_args(argv)
    recordings, transcripts, metadata = read_inputs(args.inputs)
    if args.check_inputs:
        print("Verified both frozen synthetic inputs")
        return 0
    observed = None
    if args.identity:
        from benchmarks.voice_reliability_bringup import provenance

        model_dir = PurePosixPath(args.model_dir)
        observed = provenance(SimpleNamespace(
            url=URL, audio_source="sapi_replay", server_identity=args.identity,
            model=str(model_dir / MODEL_NAME), projector=str(model_dir / PROJECTOR_NAME), runner=RUNNER,
        ))
        observed["dataset_sha256"] = sha256(_encoded({"inputs": metadata, "sources": CORPUS}))
    args.out.mkdir(parents=True, exist_ok=False)
    sources = {}
    for key, value in CORPUS.items():
        path = args.out / f"{key}.txt"
        path.write_bytes(value.encode())
        sources[key] = path
    rows = []
    cases = []
    for repetition in range(1, args.repetitions + 1):
        modes = ("typed", "recorded_sapi") if repetition % 2 else ("recorded_sapi", "typed")
        cases.extend((mode, repetition) for mode in modes)
    cases.append(("typed_stop", None))
    with patch.dict(os.environ, {
        "LOCALVOICE_JARVIS": "1", "LOCALVOICE_JARVIS_TOOLS": "1", "LOCALVOICE_TTS": "lfm",
        "LOCALVOICE_START_MUTED": "1", "LOCALVOICE_COVER_PHRASE": "", "LOCALVOICE_LOG_TRANSCRIPTS": "0",
    }):
        for mode, repetition in cases:
            player = CapturingPlayer()
            voice = LFM3Client(URL) if observed else FixtureVoice(transcripts)
            case_name = mode if args.repetitions == 1 or repetition is None else f"{mode}-{repetition:02d}"
            folder = args.out / case_name
            app = Assistant(mic=SilentMic(), player=player, front=SilentFront(), client=voice,
                            start_muted=True, trace_path=args.out / f"{case_name}-app.jsonl")
            try:
                app._warm_jarvis()
                if not app.jarvis_mode:
                    raise RuntimeError(app.jarvis_error or "JARVIS could not warm up")
                rows.append(exercise(folder, sources, app, player, mode, recordings, save_audio=bool(observed)))
            except (OSError, ValueError, RuntimeError) as exc:
                rows.append({"mode": mode, "passed": False, "error": str(exc)})
            finally:
                app.close()
            rows[-1]["repetition"] = repetition
            (args.out / f"{case_name}.json").write_bytes(_encoded(rows[-1]))
    report = {
        "mode": "local_lfm3" if observed else "offline_control",
        "voice": "LFM3 ASR and TTS" if observed else "stubbed ASR and test PCM",
        "lookup": "frozen fictional files", "audible_accuracy": "unassessed",
        "inputs": metadata, "server_identity": observed, "scenarios": rows,
    }
    with (args.out / "report.json").open("xb") as stream:
        stream.write(_encoded(report))
    print(json.dumps({"mode": report["mode"], "scenarios": rows}, indent=2))
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
