"""Thermal capture caps and the single-generation lock, with no GPU query."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from app import Assistant
from client import Turn
from test_realtime import FakeFront, FakeMic, FakePlayer


def _app(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    monkeypatch.delenv('LOCALVOICE_JARVIS', raising=False)
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=object(), start_muted=False)
    app.mic_on = True
    app._thermal_zone_at = 0.0
    return app


def _snap(temp, clock=1000.0):
    return {'temp_c': temp, 'clock_mhz': clock,
            'vram_used_mb': 2000.0, 'vram_total_mb': 4096.0}


class _EmptyJarvis:
    history = []


def test_nominal_capture_stays_open(monkeypatch):
    app = _app(monkeypatch)
    try:
        app._last_health_snapshot = _snap(60.0)
        app.jarvis = _EmptyJarvis()
        assert app.capture_thermal_action() == 'allow'
        assert app.capture_budget_s() == 20.0
        assert app._capture_sample_cap() == 20 * 16000
        assert app._capture_allowed() is True
        assert app._burst_tokens(192) == 192
        assert app._jarvis_pipeline_safe() is True
    finally:
        app.close()


def test_warm_shortens_the_capture_and_the_burst(monkeypatch):
    app = _app(monkeypatch)
    try:
        app._last_health_snapshot = _snap(82.0)
        app.jarvis = _EmptyJarvis()
        assert app.capture_thermal_action() == 'allow'
        assert app.capture_budget_s() == 8.0
        assert app._capture_sample_cap() == 8 * 16000
        assert app._capture_allowed() is True
        assert app._burst_tokens(192) == 144
        assert app._jarvis_pipeline_safe() is False
    finally:
        app.close()


def test_hot_ignores_capture_during_playback_and_keeps_it_when_idle(monkeypatch):
    app = _app(monkeypatch)
    try:
        app._last_health_snapshot = _snap(88.0)
        app.player.playing = False
        app._active = None
        assert app.capture_thermal_action() == 'downgrade'
        assert app.capture_budget_s() == 4.0
        assert app._capture_allowed() is True
        app.player.playing = True
        app._thermal_zone_at = 0.0
        assert app._capture_allowed() is False
        events = [event for event in app.diagnostics.recent()
                  if event['event'] == 'thermal_capture']
        assert events and events[-1]['action'] == 'downgrade'
    finally:
        app.close()


def test_critical_pauses_capture_even_when_idle(monkeypatch):
    app = _app(monkeypatch)
    try:
        snap = _snap(96.0)
        app._health_cache = dict(snap)
        app._last_health_snapshot = dict(snap)
        app.player.playing = False
        app._active = None
        assert app.capture_thermal_action() == 'pause'
        assert app.capture_budget_s() == 0.0
        assert app._capture_sample_cap() == 0
        assert app._capture_allowed() is False
        state = app.state()
        assert state['capture_hold'] == 'pause'
    finally:
        app.close()


def test_second_generation_waits_and_does_not_overlap(monkeypatch):
    app = _app(monkeypatch)
    try:
        assert app._generation_lock.acquire(blocking=False) is True
        turn = Turn()
        assert app._acquire_generation(turn, timeout=0) is False
        app._release_generation()
        assert app._acquire_generation(turn, timeout=0) is True
        app._release_generation()
    finally:
        app.close()
