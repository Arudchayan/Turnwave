"""Playback prebuffer preserves every source sample."""
from pathlib import Path
import sys
import threading

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audio_io import Player, _prebuffer_chunks


def test_prebuffer_starts_with_a_cushion_and_preserves_samples():
    chunks = [np.full(2400, i, dtype=np.float32) for i in range(3)]
    out = list(_prebuffer_chunks(iter(chunks), 4800))
    assert len(out) == 2
    assert len(out[0]) >= 4800
    joined = np.concatenate(out)
    assert np.array_equal(joined, np.concatenate(chunks))


def test_zero_prebuffer_is_a_pass_through():
    chunks = [np.ones(10, np.float32), np.ones(20, np.float32)]
    out = list(_prebuffer_chunks(iter(chunks), 0))
    assert [len(c) for c in out] == [10, 20]


def test_prebuffer_flushes_a_short_stream_at_the_end():
    chunks = [np.ones(100, np.float32), np.ones(100, np.float32)]
    out = list(_prebuffer_chunks(iter(chunks), 4800))
    assert len(out) == 1
    assert len(out[0]) == 200


def test_player_warmup_opens_the_stream_once(monkeypatch):
    player = Player.__new__(Player)
    player._lock = threading.Lock()
    player._stream = None
    player._stream_format = None
    player._stream_dirty = False
    player._pending_device = None
    player.native_rate = 24000
    player.native_channels = 1
    player.device = 1
    player.stats = {}
    calls = []

    def open_stream():
        calls.append(1)
        return object(), 24000, 1, 1

    monkeypatch.setattr(player, "_open_stream", open_stream)
    player.warmup()
    player.warmup()
    assert len(calls) == 1
    assert player._stream is not None
