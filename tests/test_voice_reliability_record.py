from pathlib import Path
import struct

import pytest

from benchmarks import voice_reliability as voice
from benchmarks import voice_reliability_record as recorder


def test_recording_script_covers_each_primary_case_without_answers():
    plan = voice.make_plan(voice.DATASET.read_bytes())
    prompts = recorder.recording_cases(plan)
    assert len(prompts) == 24
    assert set(prompts) == {r["case_id"] for r in plan["requests"] if r["phase"] == "primary"}
    assert prompts["state-01"] == (
        "Prior facts: The workshop sign-in code is Tango Seven. The entrance is on Pine Street.\n"
        "Current request: Correction: the code is Tango Nine. What code and entrance should I use now?"
    )


@pytest.mark.parametrize("sample", [0, 32767])
def test_quality_rejects_silence_and_clipping(sample):
    assert recorder.quality(struct.pack("<h", sample) * recorder.RATE, [])


def test_interactive_recording_can_pause_and_resume_without_reopening_saved_clip(tmp_path, monkeypatch, capsys):
    plan = voice.make_plan(voice.DATASET.read_bytes())
    prompts = recorder.recording_cases(plan)
    first, second = list(prompts)[:2]
    pcm = struct.pack("<h", 2000) * recorder.RATE
    captured = []

    def capture(device):
        captured.append(device)
        return pcm, []

    monkeypatch.setattr(recorder.sd, "query_devices", lambda *args: {"name": "Fake microphone"})
    monkeypatch.setattr(recorder.sd, "check_input_settings", lambda **kwargs: None)
    monkeypatch.setattr(recorder, "capture", capture)
    first_session = iter(["", "", "q"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(first_session))
    recorder.record_session(tmp_path, 7)
    assert captured == [7]
    assert sorted(path.name for path in tmp_path.iterdir()) == [f"{first}.wav", "manifest.json"]
    manifest = recorder.load_session(tmp_path, plan["dataset_sha256"], prompts, "Fake microphone")
    info, valid = voice._input_wav_info((tmp_path / f"{first}.wav").read_bytes())
    assert valid and manifest["recordings"][first]["sha256"] == info["sha256"]
    capsys.readouterr()

    second_session = iter(["q"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(second_session))
    recorder.record_session(tmp_path, 7)
    output = capsys.readouterr().out
    assert f"[2/24] {second}" in output and f"[1/24] {first}" not in output
    assert captured == [7]


def test_changed_recording_is_not_silently_replaced(tmp_path):
    manifest = recorder.load_session(tmp_path, "fixture", {"case": "Read this"}, "Fake microphone")
    recorder.save_take(tmp_path, manifest, "case", b"\x00\x01" * 16000)
    path = Path(tmp_path) / "case.wav"
    path.write_bytes(recorder.encode_wav(b"\x00\x02" * 16000))
    with pytest.raises(ValueError, match="failed verification"):
        recorder.load_session(tmp_path, "fixture", {"case": "Read this"}, "Fake microphone")
