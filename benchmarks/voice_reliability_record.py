"""Collect private, user-controlled microphone readings for Experiment A."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import wave

import numpy as np
import sounddevice as sd

from benchmarks.voice_reliability import (
    DATASET, _case_text, _encoded, _input_wav_info, _write_atomic, make_plan,
)

RATE = 16000
MAX_SECONDS = 45
PRIVATE_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "maintenance" / "voice-reliability"


def recording_cases(plan):
    """List primary cases in the frozen order, once each and without answers."""
    ids = dict.fromkeys(row["case_id"] for row in plan["requests"] if row["phase"] == "primary")
    return {case_id: _case_text(plan["cases"][case_id]) for case_id in ids}


def encode_wav(pcm):
    output = BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)
    return output.getvalue()


def capture(device):
    """Record until explicit stop or the time cap; never open an output device."""
    frames, problems = [], []
    frames_captured = 0

    def receive(indata, incoming, _time_info, status):
        nonlocal frames_captured
        if status:
            problems.append(str(status))
        count = min(incoming, RATE * MAX_SECONDS - frames_captured)
        if count > 0:
            frames.append(bytes(indata)[:count * 2])
            frames_captured += count
        if frames_captured >= RATE * MAX_SECONDS:
            raise sd.CallbackStop

    with sd.RawInputStream(device=device, samplerate=RATE, channels=1, dtype="int16", callback=receive):
        input(f"RECORDING — read the full prompt aloud, then press Enter to stop ({MAX_SECONDS}s max).\n")
    return b"".join(frames), problems


def quality(pcm, problems):
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.int32)
    if not len(samples) or len(samples) < RATE // 2:
        return "The recording is too short."
    if problems:
        return "The audio device reported a capture error."
    if len(samples) >= RATE * MAX_SECONDS:
        return "The recording reached the time cap. Please make a complete take."
    magnitudes = np.abs(samples)
    if magnitudes.max() < 100:
        return "The recording is nearly silent. Check your microphone."
    if np.count_nonzero(magnitudes >= 32760) / len(samples) > 0.005:
        return "The recording clips. Move a little farther from the microphone."
    return None


def load_session(directory, dataset_hash, cases, device):
    path = directory / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_bytes())
        if (manifest.get("schema") != "turnwave.voice_reliability_recordings.v1"
                or manifest.get("dataset_sha256") != dataset_hash
                or manifest.get("device") != device):
            raise ValueError("That recording session uses a different fixture or microphone")
        recorded = manifest["recordings"]
        if not recorded.keys() <= cases.keys():
            raise ValueError("Recording manifest contains unknown case IDs")
        for case_id, entry in recorded.items():
            wav = directory / f"{case_id}.wav"
            info, valid = _input_wav_info(wav.read_bytes())
            if not valid or entry["sha256"] != info["sha256"]:
                raise ValueError(f"Saved recording failed verification: {case_id}")
        if {wav.stem for wav in directory.glob("*.wav")} != recorded.keys():
            raise ValueError("An unlisted recording is present; existing audio was left untouched")
        return manifest

    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Use an empty folder or resume a verified recording session")
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "turnwave.voice_reliability_recordings.v1", "audio_source": "human-read-replay",
        "dataset_sha256": dataset_hash, "device": device, "recordings": {},
    }
    _write_atomic(path, _encoded(manifest))
    return manifest


def save_take(directory, manifest, case_id, pcm):
    name = f"{case_id}.wav"
    path = directory / name
    wav = encode_wav(pcm)
    info, valid = _input_wav_info(wav)
    if not valid:
        raise ValueError(f"Recording did not produce valid PCM16 for {case_id}")
    with path.open("xb") as stream:
        stream.write(wav)
    try:
        manifest["recordings"][case_id] = {**info, "name": name}
        _write_atomic(directory / "manifest.json", _encoded(manifest))
    except BaseException:
        manifest["recordings"].pop(case_id)
        path.unlink()
        raise


def record_session(directory, device):
    plan = make_plan(DATASET.read_bytes())
    cases = recording_cases(plan)
    device_name = sd.query_devices(device, "input")["name"]
    sd.check_input_settings(device=device, samplerate=RATE, channels=1, dtype="int16")
    manifest = load_session(directory, plan["dataset_sha256"], cases, device_name)
    print(f"Microphone: {device_name}\nPrivate recordings: {directory}", flush=True)
    print("Read each prompt exactly as printed. Don't answer the question. "
          "Press Q at a prompt to pause; saved clips are kept.", flush=True)
    for index, (case_id, text) in enumerate(cases.items(), 1):
        if case_id in manifest["recordings"]:
            continue
        while True:
            print(f"\n[{index}/{len(cases)}] {case_id}\n{text}\n", flush=True)
            choice = input("Enter = start recording, Q = pause: ").strip().lower()
            if choice == "q":
                return
            if choice:
                continue
            pcm, status = capture(device)
            issue = quality(pcm, status)
            if issue:
                print(f"{issue} Nothing saved. Try again.")
                continue
            while True:
                choice = input("Enter = save, P = play, R = redo, Q = discard and pause: ").strip().lower()
                if choice == "p":
                    try:
                        sd.play(np.frombuffer(pcm, dtype="<i2"), RATE, blocking=True)
                    except sd.PortAudioError as exc:
                        print(f"Playback unavailable: {exc}")
                elif choice == "q":
                    return
                elif choice == "r":
                    break
                elif not choice:
                    save_take(directory, manifest, case_id, pcm)
                    break
            if not choice:
                break
    print(f"\nSaved and verified {len(manifest['recordings'])}/{len(cases)} recordings.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, help="PortAudio input device (default: Windows default)")
    args = parser.parse_args(argv)
    directory = args.out.resolve()
    if directory == PRIVATE_ROOT or not directory.is_relative_to(PRIVATE_ROOT):
        parser.error("Choose a private subfolder of outputs/maintenance/voice-reliability")
    try:
        record_session(directory, args.device)
    except (EOFError, KeyboardInterrupt):
        print("\nRecording paused. Previously saved clips are kept.")
    except (OSError, ValueError, KeyError, sd.PortAudioError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
