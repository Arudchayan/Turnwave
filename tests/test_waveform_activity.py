import numpy as np
import pytest

from benchmarks.model_suite import analyze_speech_waveform


@pytest.mark.parametrize("length", [120, 960])
def test_activity_rejects_frame_dc_but_preserves_raw_rms(length):
    samples = np.full(length, 0.1, dtype=np.float32)
    samples[480:] = -0.1
    metrics = analyze_speech_waveform(samples)
    assert metrics["voiced_activity_ratio"] == 0.0
    assert metrics["rms_dbfs"] == pytest.approx(-20.0)


@pytest.mark.parametrize("length", [120, 960])
def test_activity_detects_oscillating_pcm_with_dc_offset(length):
    samples = 0.1 + 0.02 * np.sin(2 * np.pi * 400 * np.arange(length) / 24000)
    assert analyze_speech_waveform(samples)["voiced_activity_ratio"] == 1.0
