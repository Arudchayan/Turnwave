"""Tests for the proactive thermal governor advice in system_health."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import system_health


def test_zone_nominal_low_temperature():
    snapshot = {
        "temp_c": 65.0,
        "clock_mhz": 1200.0,
        "vram_used_mb": 2048.0,
        "vram_total_mb": 4096.0,
    }
    advice = system_health.thermal_governor_advice(snapshot)
    assert advice["zone"] == "nominal"
    assert advice["max_tokens_scale"] == 1.0
    assert advice["extra_prebuffer_ms"] == 0
    assert advice["backoff_s"] == 0.0
    assert advice["should_backoff"] is False
    assert advice["temp_c"] == 65.0
    assert advice["vram_pressure"] is False


def test_zone_nominal_boundary_below_soft_threshold():
    snapshot = {"temp_c": 79.9, "clock_mhz": 1100.0}
    advice = system_health.thermal_governor_advice(snapshot)
    assert advice["zone"] == "nominal"
    assert advice["max_tokens_scale"] == 1.0
    assert advice["extra_prebuffer_ms"] == 0
    assert advice["backoff_s"] == 0.0
    assert advice["should_backoff"] is False
    assert advice["temp_c"] == 79.9


def test_zone_warm_range():
    # Exactly at soft_c=80.0
    snapshot_at_soft = {"temp_c": 80.0, "clock_mhz": 1050.0}
    advice = system_health.thermal_governor_advice(snapshot_at_soft)
    assert advice["zone"] == "warm"
    assert advice["max_tokens_scale"] == 0.75
    assert advice["extra_prebuffer_ms"] == 100
    assert advice["backoff_s"] == 0.0
    assert advice["should_backoff"] is False
    assert advice["temp_c"] == 80.0

    # Just below backoff_c=85.0
    snapshot_near_backoff = {"temp_c": 84.9, "clock_mhz": 1000.0}
    advice = system_health.thermal_governor_advice(snapshot_near_backoff)
    assert advice["zone"] == "warm"
    assert advice["max_tokens_scale"] == 0.75
    assert advice["extra_prebuffer_ms"] == 100
    assert advice["backoff_s"] == 0.0
    assert advice["should_backoff"] is False


def test_zone_hot_range():
    # Exactly at backoff_c=85.0 with normal clocks
    snapshot_at_backoff = {"temp_c": 85.0, "clock_mhz": 950.0}
    advice = system_health.thermal_governor_advice(snapshot_at_backoff)
    assert advice["zone"] == "hot"
    assert advice["max_tokens_scale"] == 0.5
    assert advice["extra_prebuffer_ms"] == 200
    assert advice["backoff_s"] == 2.0
    assert advice["should_backoff"] is True
    assert advice["temp_c"] == 85.0

    # Just below collapse_c=95.0 with normal clocks
    snapshot_near_collapse = {"temp_c": 94.9, "clock_mhz": 800.0}
    advice = system_health.thermal_governor_advice(snapshot_near_collapse)
    assert advice["zone"] == "hot"
    assert advice["max_tokens_scale"] == 0.5
    assert advice["extra_prebuffer_ms"] == 200
    assert advice["backoff_s"] == 2.0
    assert advice["should_backoff"] is True


def test_zone_critical_by_temperature():
    # At collapse_c=95.0
    snapshot_at_collapse = {"temp_c": 95.0, "clock_mhz": 900.0}
    advice = system_health.thermal_governor_advice(snapshot_at_collapse)
    assert advice["zone"] == "critical"
    assert advice["max_tokens_scale"] == 0.5
    assert advice["extra_prebuffer_ms"] == 250
    assert advice["backoff_s"] == 3.0  # 2.0 * 1.5
    assert advice["should_backoff"] is True
    assert advice["temp_c"] == 95.0

    # Above collapse_c
    snapshot_above_collapse = {"temp_c": 99.0, "clock_mhz": 1200.0}
    advice = system_health.thermal_governor_advice(snapshot_above_collapse)
    assert advice["zone"] == "critical"
    assert advice["backoff_s"] == 3.0
    assert advice["should_backoff"] is True


def test_zone_critical_by_clock_collapse():
    # temp_c >= backoff_c (85.0) AND clock_mhz < 500
    snapshot = {"temp_c": 85.0, "clock_mhz": 480.0}
    advice = system_health.thermal_governor_advice(snapshot)
    assert advice["zone"] == "critical"
    assert advice["max_tokens_scale"] == 0.5
    assert advice["extra_prebuffer_ms"] == 250
    assert advice["backoff_s"] == 3.0
    assert advice["should_backoff"] is True

    # clock_mhz exactly at 500 boundary is not clock collapse -> hot
    snapshot_boundary = {"temp_c": 85.0, "clock_mhz": 500.0}
    advice = system_health.thermal_governor_advice(snapshot_boundary)
    assert advice["zone"] == "hot"

    # Low clock when GPU is idle/cool must NOT trigger critical (remains nominal)
    snapshot_idle = {"temp_c": 45.0, "clock_mhz": 210.0}
    advice = system_health.thermal_governor_advice(snapshot_idle)
    assert advice["zone"] == "nominal"

    # Low clock when GPU is warm (< backoff_c) must NOT trigger critical (remains warm)
    snapshot_warm_low_clock = {"temp_c": 82.0, "clock_mhz": 300.0}
    advice = system_health.thermal_governor_advice(snapshot_warm_low_clock)
    assert advice["zone"] == "warm"


def test_vram_pressure_detection_4gb():
    total_4gb = 4096.0
    # 92% of 4096 is 3768.32 MiB

    # Below 92%: e.g. 3500 MiB (85.4%)
    advice = system_health.thermal_governor_advice({
        "temp_c": 70.0,
        "vram_used_mb": 3500.0,
        "vram_total_mb": total_4gb,
    })
    assert advice["vram_pressure"] is False

    # Just below 92%: 3768 MiB (91.99%)
    advice = system_health.thermal_governor_advice({
        "temp_c": 70.0,
        "vram_used_mb": 3768.0,
        "vram_total_mb": total_4gb,
    })
    assert advice["vram_pressure"] is False

    # At or above 92%: 3769 MiB (92.016%)
    advice = system_health.thermal_governor_advice({
        "temp_c": 70.0,
        "vram_used_mb": 3769.0,
        "vram_total_mb": total_4gb,
    })
    assert advice["vram_pressure"] is True

    # Full card: 4096 MiB (100%)
    advice = system_health.thermal_governor_advice({
        "temp_c": 70.0,
        "vram_used_mb": 4096.0,
        "vram_total_mb": total_4gb,
    })
    assert advice["vram_pressure"] is True


def test_missing_and_none_telemetry_safety():
    system_health.reset_cache()

    # None snapshot when cache is empty
    advice = system_health.thermal_governor_advice(None)
    assert advice["zone"] == "nominal"
    assert advice["max_tokens_scale"] == 1.0
    assert advice["extra_prebuffer_ms"] == 0
    assert advice["backoff_s"] == 0.0
    assert advice["should_backoff"] is False
    assert advice["temp_c"] is None
    assert advice["vram_pressure"] is False

    # Empty dictionary
    advice = system_health.thermal_governor_advice({})
    assert advice["zone"] == "nominal"
    assert advice["temp_c"] is None
    assert advice["vram_pressure"] is False

    # Explicit None values in telemetry
    snapshot_none = {
        "temp_c": None,
        "clock_mhz": None,
        "vram_used_mb": None,
        "vram_total_mb": None,
    }
    advice = system_health.thermal_governor_advice(snapshot_none)
    assert advice["zone"] == "nominal"
    assert advice["temp_c"] is None
    assert advice["vram_pressure"] is False

    # Non-dict snapshot
    advice = system_health.thermal_governor_advice("invalid")
    assert advice["zone"] == "nominal"
    assert advice["temp_c"] is None
    assert advice["vram_pressure"] is False

    # Corrupt / non-numeric string values
    corrupt = {"temp_c": "N/A", "clock_mhz": "unknown", "vram_used_mb": "bad", "vram_total_mb": 0}
    advice = system_health.thermal_governor_advice(corrupt)
    assert advice["zone"] == "nominal"
    assert advice["temp_c"] is None
    assert advice["vram_pressure"] is False


def test_default_uses_cached_snapshot(monkeypatch):
    system_health.reset_cache()
    fake_snapshot = {
        "temp_c": 86.0,
        "clock_mhz": 1100.0,
        "vram_used_mb": 3800.0,
        "vram_total_mb": 4096.0,
    }
    monkeypatch.setattr(system_health, "cached", lambda: fake_snapshot)

    advice = system_health.thermal_governor_advice()
    assert advice["zone"] == "hot"
    assert advice["temp_c"] == 86.0
    assert advice["vram_pressure"] is True
    assert advice["should_backoff"] is True


def test_custom_thresholds_and_backoff():
    snapshot = {"temp_c": 75.0, "clock_mhz": 1200.0}
    # Custom soft=70, backoff=75, collapse=80, backoff_s=4.0
    advice = system_health.thermal_governor_advice(
        snapshot,
        soft_c=70.0,
        backoff_c=75.0,
        collapse_c=80.0,
        backoff_s=4.0,
    )
    assert advice["zone"] == "hot"
    assert advice["backoff_s"] == 4.0
    assert advice["should_backoff"] is True

    # Custom collapse with backoff_s=4.0 -> backoff_s = 4.0 * 1.5 = 6.0
    snapshot_crit = {"temp_c": 82.0}
    advice = system_health.thermal_governor_advice(
        snapshot_crit,
        soft_c=70.0,
        backoff_c=75.0,
        collapse_c=80.0,
        backoff_s=4.0,
    )
    assert advice["zone"] == "critical"
    assert advice["backoff_s"] == 6.0
    assert advice["should_backoff"] is True


def test_assistant_thermal_advice_delegation(monkeypatch):
    import assistant_devices

    class DummyAssistant(assistant_devices.AssistantDeviceMixin):
        def __init__(self, soft=80.0, backoff=85.0, backoff_s=2.0, snapshot=None):
            self.thermal_soft_c = soft
            self.thermal_backoff_c = backoff
            self.thermal_backoff_s = backoff_s
            self._fake_snapshot = snapshot

        def _system_health_snapshot(self):
            return self._fake_snapshot

    called = {}
    def mock_advice(snapshot, soft_c, backoff_c, backoff_s):
        called['snapshot'] = snapshot
        called['soft_c'] = soft_c
        called['backoff_c'] = backoff_c
        called['backoff_s'] = backoff_s
        return {"zone": "mock"}

    monkeypatch.setattr(system_health, "thermal_governor_advice", mock_advice)

    assistant = DummyAssistant(soft=75.0, backoff=82.0, backoff_s=3.0, snapshot={"temp_c": 78.0})
    res = assistant.thermal_advice()
    assert res == {"zone": "mock"}
    assert called['snapshot'] == {"temp_c": 78.0}
    assert called['soft_c'] == 75.0
    assert called['backoff_c'] == 82.0
    assert called['backoff_s'] == 3.0

    # Test explicit snapshot override
    res2 = assistant.thermal_advice(snapshot={"temp_c": 90.0})
    assert called['snapshot'] == {"temp_c": 90.0}


def test_playback_prebuffer_thermal_adaptation():
    from app import Assistant

    assistant = Assistant.__new__(Assistant)
    assistant._play_prebuffer_ms = 300
    assistant._play_prebuffer_max_ms = 400
    assistant._play_prebuffer_step_ms = 50
    assistant._play_underrun_streak = 0
    assistant._last_health_snapshot = None

    snap_nominal = {"zone": "nominal", "extra_prebuffer_ms": 0, "max_tokens_scale": 1.0}
    snap_warm = {"zone": "warm", "extra_prebuffer_ms": 40, "max_tokens_scale": 0.85}
    snap_hot = {"zone": "hot", "extra_prebuffer_ms": 80, "max_tokens_scale": 0.70}
    snap_critical = {"zone": "critical", "extra_prebuffer_ms": 120, "max_tokens_scale": 0.50}

    # 1. Explicit snap argument
    assert assistant._playback_prebuffer_ms(snap=snap_nominal) == 300
    assert assistant._playback_prebuffer_ms(snap=snap_warm) == 340
    assert assistant._playback_prebuffer_ms(snap=snap_hot) == 380
    # 300 + 120 = 420, capped at _play_prebuffer_max_ms (400)
    assert assistant._playback_prebuffer_ms(snap=snap_critical) == 400

    # 2. Via cached _last_health_snapshot
    assistant._last_health_snapshot = snap_nominal
    assert assistant._playback_prebuffer_ms() == 300

    assistant._last_health_snapshot = snap_warm
    assert assistant._playback_prebuffer_ms() == 340

    assistant._last_health_snapshot = snap_hot
    assert assistant._playback_prebuffer_ms() == 380

    assistant._last_health_snapshot = snap_critical
    assert assistant._playback_prebuffer_ms() == 400

    # 3. Underrun streak interaction
    assistant._play_underrun_streak = 1  # base becomes 300 + 50*1 = 350
    assert assistant._playback_prebuffer_ms(snap=snap_nominal) == 350
    assert assistant._playback_prebuffer_ms(snap=snap_warm) == 390
    assert assistant._playback_prebuffer_ms(snap=snap_hot) == 400  # 350 + 80 = 430 -> capped at 400
    assert assistant._playback_prebuffer_ms(snap=snap_critical) == 400  # capped at 400

    # 4. _health_snapshot populates _last_health_snapshot
    assistant._play_underrun_streak = 0
    assistant._health_cache = snap_warm
    snap = assistant._health_snapshot(force=False)
    assert assistant._last_health_snapshot == snap
    assert assistant._playback_prebuffer_ms() == 340


def test_thermal_max_tokens_scaling():
    from app import Assistant

    assistant = Assistant.__new__(Assistant)
    assistant._last_health_snapshot = None

    snap_nominal = {"zone": "nominal", "extra_prebuffer_ms": 0, "max_tokens_scale": 1.0}
    snap_warm = {"zone": "warm", "extra_prebuffer_ms": 40, "max_tokens_scale": 0.85}
    snap_hot = {"zone": "hot", "extra_prebuffer_ms": 80, "max_tokens_scale": 0.70}
    snap_critical = {"zone": "critical", "extra_prebuffer_ms": 120, "max_tokens_scale": 0.50}

    # 1. Explicit snap: nominal (120), warm (102), hot (84), critical (60)
    assert assistant._thermal_max_tokens(120, snap=snap_nominal) == 120
    assert assistant._thermal_max_tokens(120, snap=snap_warm) == 102
    assert assistant._thermal_max_tokens(120, snap=snap_hot) == 84
    assert assistant._thermal_max_tokens(120, snap=snap_critical) == 60

    # 2. Via cached _last_health_snapshot
    assistant._last_health_snapshot = snap_nominal
    assert assistant._thermal_max_tokens(120) == 120

    assistant._last_health_snapshot = snap_warm
    assert assistant._thermal_max_tokens(120) == 102

    assistant._last_health_snapshot = snap_hot
    assert assistant._thermal_max_tokens(120) == 84

    assistant._last_health_snapshot = snap_critical
    assert assistant._thermal_max_tokens(120) == 60

    # 3. None handling
    assert assistant._thermal_max_tokens(None) is None
    assert assistant._thermal_max_tokens(None, snap=snap_warm) is None

    # 4. Zero and negative token handling
    assert assistant._thermal_max_tokens(0) == 0
    assert assistant._thermal_max_tokens(-10) == -10
    assert assistant._thermal_max_tokens(0, snap=snap_critical) == 0

    # 5. Floor clamping at 32
    assert assistant._thermal_max_tokens(50, snap=snap_critical) == 32  # 50 * 0.5 = 25 -> 32
    assert assistant._thermal_max_tokens(40, snap=snap_critical) == 32  # 40 * 0.5 = 20 -> 32
    assert assistant._thermal_max_tokens(32, snap=snap_critical) == 32  # 32 * 0.5 = 16 -> 32

    # 6. Values below 32 returned unchanged
    assert assistant._thermal_max_tokens(20, snap=snap_critical) == 20
    assert assistant._thermal_max_tokens(15, snap=snap_warm) == 15
    assert assistant._thermal_max_tokens(1, snap=snap_hot) == 1


def test_thermal_governor_mixin_direct():
    from assistant_devices import AssistantDeviceMixin

    class TestDeviceMixinAssistant(AssistantDeviceMixin):
        def __init__(self):
            self._play_prebuffer_ms = 250
            self._play_prebuffer_max_ms = 350
            self._play_prebuffer_step_ms = 40
            self._play_underrun_streak = 0
            self._health_cache = {}

    inst = TestDeviceMixinAssistant()
    assert inst._playback_prebuffer_ms() == 250
    assert inst._thermal_max_tokens(100) == 100

    snap_warm = {"zone": "warm", "extra_prebuffer_ms": 40, "max_tokens_scale": 0.85}
    assert inst._playback_prebuffer_ms(snap=snap_warm) == 290
    assert inst._thermal_max_tokens(100, snap=snap_warm) == 85

    snap_crit = {"zone": "critical", "extra_prebuffer_ms": 120, "max_tokens_scale": 0.50}
    # 250 + 120 = 370 -> capped at 350
    assert inst._playback_prebuffer_ms(snap=snap_crit) == 350
    assert inst._thermal_max_tokens(100, snap=snap_crit) == 50

