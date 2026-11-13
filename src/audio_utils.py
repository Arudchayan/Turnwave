"""Shared Audio & PCM Utility Module.

Provides robust functions for PCM16/WAV decoding, encoding, float32 normalization,
and linear resampling.
"""
import io
import struct
import numpy as np


def pcm16_bytes_to_f32(pcm_bytes: bytes) -> np.ndarray:
    """Validates even byte length, converts little-endian int16 PCM bytes (<i2)
    to np.float32 in [-1.0, 1.0], checks np.isfinite, and clips to [-1.0, 1.0].
    """
    if len(pcm_bytes) % 2 != 0:
        raise ValueError("PCM16 byte length must be even")
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(pcm_bytes, dtype='<i2').astype(np.float32) / 32768.0
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite audio samples encountered")
    return np.clip(samples, -1.0, 1.0)


def f32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    """Converts 1D float32 array in [-1.0, 1.0] to little-endian int16 PCM bytes (<i2)."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return b''
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype('<i2')
    return pcm.tobytes()


def resample_linear_f32(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linearly resamples 1D float32 audio when src_rate != dst_rate (handling empty arrays safely)."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or src_rate == dst_rate:
        return arr
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("Sample rates must be positive")
    
    target_len = round(arr.size * dst_rate / src_rate)
    if target_len == 0:
        return np.zeros(0, dtype=np.float32)
    
    positions = np.arange(target_len) * src_rate / dst_rate
    resampled = np.interp(positions, np.arange(arr.size), arr).astype(np.float32)
    return np.clip(resampled, -1.0, 1.0)


def decode_mono_pcm16_wav(wav_bytes: bytes, *, target_rate: int | None = 16000, require_exact_rate: bool = False) -> tuple[bytes, int]:
    """Reads RIFF WAVE bytes, validates mono (nchannels == 1) and 16-bit PCM (bits per sample == 16),
    optionally raises ValueError if require_exact_rate and rate != target_rate, or linearly resamples to target_rate
    when target_rate is not None and rate != target_rate, returning (pcm_bytes, output_rate).
    """
    if not wav_bytes.startswith(b'RIFF') or wav_bytes[8:12] != b'WAVE':
        raise ValueError("Invalid RIFF/WAVE header")
    
    fmt_found = False
    data_found = False
    nchannels = 0
    rate = 0
    bits_per_sample = 0
    pcm_data = b''
    
    offset = 12
    while offset < len(wav_bytes):
        if offset + 8 > len(wav_bytes):
            break
        chunk_id = wav_bytes[offset:offset+4]
        chunk_size = struct.unpack('<I', wav_bytes[offset+4:offset+8])[0]
        chunk_data_offset = offset + 8
        chunk_end = chunk_data_offset + chunk_size
        
        if chunk_id == b'fmt ':
            fmt_found = True
            if chunk_size < 16:
                raise ValueError("Invalid fmt chunk size")
            audio_format = struct.unpack('<H', wav_bytes[chunk_data_offset:chunk_data_offset+2])[0]
            nchannels = struct.unpack('<H', wav_bytes[chunk_data_offset+2:chunk_data_offset+4])[0]
            rate = struct.unpack('<I', wav_bytes[chunk_data_offset+4:chunk_data_offset+8])[0]
            bits_per_sample = struct.unpack('<H', wav_bytes[chunk_data_offset+14:chunk_data_offset+16])[0]
            if audio_format != 1:
                raise ValueError(f"Unsupported audio format: {audio_format}")
        elif chunk_id == b'data':
            data_found = True
            pcm_data = wav_bytes[chunk_data_offset:chunk_end]
            
        offset = chunk_end + (chunk_end % 2)
        
    if not fmt_found or not data_found:
        raise ValueError("Missing fmt or data chunk in WAV")
    
    if nchannels != 1:
        raise ValueError(f"Expected mono audio (1 channel), got {nchannels}")
    if bits_per_sample != 16:
        raise ValueError(f"Expected 16-bit PCM, got {bits_per_sample} bits per sample")
    
    if target_rate is not None and rate != target_rate:
        if require_exact_rate:
            raise ValueError(f"Sample rate {rate} does not match target rate {target_rate}")
        samples = pcm16_bytes_to_f32(pcm_data)
        resampled = resample_linear_f32(samples, rate, target_rate)
        return f32_to_pcm16_bytes(resampled), target_rate
    
    return pcm_data, rate


def encode_mono_pcm16_wav(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encodes 1D float32 samples into a mono 16-bit RIFF WAV byte string."""
    pcm = f32_to_pcm16_bytes(samples)
    buf = io.BytesIO()
    buf.write(b'RIFF' + struct.pack('<I', 36 + len(pcm)) + b'WAVEfmt ')
    buf.write(struct.pack('<IHHIIHH', 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
    buf.write(b'data' + struct.pack('<I', len(pcm)) + pcm)
    return buf.getvalue()
