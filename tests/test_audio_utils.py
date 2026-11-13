"""Tests for audio_utils.py module."""
import pytest
import numpy as np

from audio_utils import (
    pcm16_bytes_to_f32,
    f32_to_pcm16_bytes,
    resample_linear_f32,
    decode_mono_pcm16_wav,
    encode_mono_pcm16_wav,
)


def test_roundtrip_pcm16_f32():
    original = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
    pcm_bytes = f32_to_pcm16_bytes(original)
    recovered = pcm16_bytes_to_f32(pcm_bytes)
    # Check close due to quantization
    assert np.allclose(original, recovered, atol=1e-4)


def test_odd_byte_length_rejection():
    odd_bytes = b'\x00\x01\x02'
    with pytest.raises(ValueError, match="even"):
        pcm16_bytes_to_f32(odd_bytes)


def test_resample_linear_f32():
    # Test normal resampling 24kHz <-> 16kHz
    samples = np.sin(np.linspace(0, 2 * np.pi, 2400, dtype=np.float32))
    resampled_16k = resample_linear_f32(samples, 24000, 16000)
    assert len(resampled_16k) == 1600

    back_to_24k = resample_linear_f32(resampled_16k, 16000, 24000)
    assert len(back_to_24k) == 2400

    # Test empty array edge case
    empty = np.zeros(0, dtype=np.float32)
    assert resample_linear_f32(empty, 24000, 16000).size == 0

    # Test identical rates
    same = resample_linear_f32(samples, 16000, 16000)
    np.testing.assert_array_equal(samples, same)


def test_wav_encode_decode():
    samples = np.linspace(-1.0, 1.0, 1600, dtype=np.float32)
    wav_bytes = encode_mono_pcm16_wav(samples, sample_rate=16000)

    # Decode exact rate
    pcm_out, rate_out = decode_mono_pcm16_wav(wav_bytes, target_rate=16000, require_exact_rate=True)
    assert rate_out == 16000
    recovered_samples = pcm16_bytes_to_f32(pcm_out)
    assert len(recovered_samples) == len(samples)

    # Decode with automatic resampling
    wav_bytes_24k = encode_mono_pcm16_wav(samples, sample_rate=24000)
    pcm_resamp, rate_resamp = decode_mono_pcm16_wav(wav_bytes_24k, target_rate=16000, require_exact_rate=False)
    assert rate_resamp == 16000
    expected_len = round(len(samples) * 16000 / 24000) * 2
    assert len(pcm_resamp) == expected_len

    # Exact rate enforcement failure
    with pytest.raises(ValueError, match="does not match target rate"):
        decode_mono_pcm16_wav(wav_bytes_24k, target_rate=16000, require_exact_rate=True)


def test_wav_validation_rejection():
    # Create stereo WAV (2 channels)
    samples = np.zeros(100, dtype=np.float32)
    pcm = f32_to_pcm16_bytes(samples)
    # Manual RIFF header with 2 channels
    import io, struct
    buf = io.BytesIO()
    buf.write(b'RIFF' + struct.pack('<I', 36 + len(pcm)) + b'WAVEfmt ')
    buf.write(struct.pack('<IHHIIHH', 16, 1, 2, 16000, 32000, 4, 16)) # 2 channels
    buf.write(b'data' + struct.pack('<I', len(pcm)) + pcm)
    stereo_wav = buf.getvalue()

    with pytest.raises(ValueError, match="mono audio"):
        decode_mono_pcm16_wav(stereo_wav)
