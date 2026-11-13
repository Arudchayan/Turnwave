"""Unit tests for ReferenceEchoFilter and its integration into DuplexFrontend."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex import DuplexFrontend
from echo_filter import ReferenceEchoFilter


def test_reference_echo_filter_validation():
    with pytest.raises(ValueError, match="frame_size"):
        ReferenceEchoFilter(frame_size=0)
    with pytest.raises(ValueError, match="frame_size"):
        ReferenceEchoFilter(frame_size=-512)
    with pytest.raises(ValueError, match="min_gain"):
        ReferenceEchoFilter(min_gain=0.0)
    with pytest.raises(ValueError, match="min_gain"):
        ReferenceEchoFilter(min_gain=1.5)
    with pytest.raises(ValueError, match="smoothing"):
        ReferenceEchoFilter(smoothing=-0.1)
    with pytest.raises(ValueError, match="smoothing"):
        ReferenceEchoFilter(smoothing=1.0)
    with pytest.raises(ValueError, match="coherence_thresh"):
        ReferenceEchoFilter(coherence_thresh=-0.1)
    with pytest.raises(ValueError, match="coherence_thresh"):
        ReferenceEchoFilter(coherence_thresh=1.1)


def test_reference_echo_filter_correlated_echo():
    flt = ReferenceEchoFilter(frame_size=512)
    num_frames = 8
    frame_size = 512
    freqs = [315, 625, 1250, 2500]
    out = None
    for i in range(num_frames):
        t = (np.arange(frame_size) + i * frame_size) / 16000.0
        far = np.sum([np.sin(2 * np.pi * f * t) for f in freqs], axis=0).astype(np.float32)
        far /= np.max(np.abs(far)) * 2.0
        near = 0.8 * far.copy()
        out = flt.process(near, far)

    assert out is not None
    assert flt.last_suppression_db > 6.0
    assert flt.last_coherence > 0.7
    m = flt.metrics()
    assert m["suppression_db"] > 6.0
    assert m["coherence"] > 0.7
    assert m["frames"] == num_frames


def test_reference_echo_filter_silent_far_ref():
    flt = ReferenceEchoFilter(frame_size=512)
    t = np.arange(512) / 16000.0
    near = np.sin(2 * np.pi * 440 * t).astype(np.float32) * 0.1
    far = np.zeros(512, dtype=np.float32)

    out = flt.process(near, far)
    assert np.allclose(out, near)
    assert flt.last_suppression_db == 0.0
    assert flt.last_coherence == 0.0


def test_reference_echo_filter_double_talk():
    flt = ReferenceEchoFilter(frame_size=512)
    frame_size = 512
    num_frames = 8
    near = None
    out = None

    for i in range(num_frames):
        t = (np.arange(frame_size) + i * frame_size) / 16000.0
        far = (np.sin(2 * np.pi * 1000 * t) * 0.5).astype(np.float32)
        near_speech = (np.sin(2 * np.pi * 440 * t) * 0.4).astype(np.float32)
        near_echo = (np.sin(2 * np.pi * 1000 * t) * 0.2).astype(np.float32)
        near = near_speech + near_echo
        out = flt.process(near, far)

    assert near is not None and out is not None
    in_fft = np.abs(np.fft.rfft(near))
    out_fft = np.abs(np.fft.rfft(out))

    # 440 Hz is bin 14 (14 * 31.25 = 437.5 Hz)
    # 1000 Hz is bin 32 (32 * 31.25 = 1000.0 Hz)
    # Near-end speech bin at 440 Hz is preserved
    assert out_fft[14] >= in_fft[14] * 0.95
    # Echo bin at 1000 Hz is attenuated down proportionally to min_gain
    assert out_fft[32] <= in_fft[32] * 0.2


def test_reference_echo_filter_empty_input():
    flt = ReferenceEchoFilter(frame_size=512)
    empty = np.zeros(0, dtype=np.float32)
    assert len(flt.process(empty, empty)) == 0


def test_reference_echo_filter_reset():
    flt = ReferenceEchoFilter(frame_size=512)
    t = np.arange(512) / 16000.0
    far = (np.sin(2 * np.pi * 500 * t) * 0.5).astype(np.float32)
    flt.process(far, far)
    assert flt.frames_processed == 1

    flt.reset()
    assert flt.frames_processed == 0
    assert flt.last_coherence == 0.0
    assert flt.last_suppression_db == 0.0


def test_duplex_frontend_spectral_filter_disabled_by_default(monkeypatch):
    monkeypatch.delenv("LOCALVOICE_SPECTRAL_ECHO_FILTER", raising=False)
    front = DuplexFrontend(aec=False)
    metrics = front.echo_metrics()
    assert metrics["spectral_filter_enabled"] is False
    assert metrics["spectral_suppression_db"] == 0.0
    assert front.spectral_filter is None


def test_duplex_frontend_spectral_filter_env_enabled(monkeypatch):
    monkeypatch.setenv("LOCALVOICE_SPECTRAL_ECHO_FILTER", "1")
    front = DuplexFrontend(aec=False)
    metrics = front.echo_metrics()
    assert metrics["spectral_filter_enabled"] is True
    assert front.spectral_filter is not None


def test_duplex_frontend_spectral_filter_explicit_true():
    front = DuplexFrontend(aec=False, spectral_filter=True)
    metrics = front.echo_metrics()
    assert metrics["spectral_filter_enabled"] is True
    assert metrics["spectral_suppression_db"] >= 0.0
    assert front.spectral_filter is not None


def test_duplex_frontend_spectral_filter_processing():
    front = DuplexFrontend(aec=False, spectral_filter=True)
    # Push far-end reference and process matching near echo
    t = np.arange(512) / 16000.0
    far_frame = (np.sin(2 * np.pi * 800 * t) * 0.2).astype(np.float32)
    near_frame = far_frame.copy()

    front.push_far(far_frame)
    speaking, started, ended, clean = front.update(near_frame)

    metrics = front.echo_metrics()
    assert metrics["spectral_filter_enabled"] is True
    assert "spectral_suppression_db" in metrics


def test_duplex_frontend_spectral_filter_resets():
    front = DuplexFrontend(aec=False, spectral_filter=True)
    front.spectral_filter.last_suppression_db = 12.5
    front.spectral_filter.frames_processed = 10

    front.clear_tail()
    assert front.spectral_filter.frames_processed == 0

    front.spectral_filter.frames_processed = 5
    front.reset()
    assert front.spectral_filter.frames_processed == 0

    front.spectral_filter.frames_processed = 8
    front.reset_aec()
    assert front.spectral_filter.frames_processed == 0
