"""Unit tests for centralized typed configuration (src/config.py)."""
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import (
    AgentConfig,
    AudioConfig,
    EotConfig,
    JarvisConfig,
    ServerConfig,
    TurnwaveConfig,
)


def test_bare_profile_defaults():
    cfg = TurnwaveConfig.from_env(environ={})
    assert cfg.profile == "bare"

    # Server defaults
    assert cfg.server.backend == "lfm3"
    assert cfg.server.transport == "http"
    assert cfg.server.server_url == "http://127.0.0.1:8080"
    assert cfg.server.realtime_url == "ws://127.0.0.1:8080/v1/realtime"
    assert cfg.server.context_size == 1280
    assert cfg.server.context_turns == 8
    assert cfg.server.mmoffload == 1
    assert cfg.server.kv_type == "q8_0"
    assert cfg.server.flash_attn == "on"
    assert cfg.server.parallel == 1
    assert cfg.server.temp == 0.7
    assert cfg.server.lfm3_variant == "standard"
    assert cfg.server.standard_model_id == "LFM3-Omni-2B-Q4_K_M.gguf"
    assert cfg.server.research_model_id == "research-q4.gguf"
    assert cfg.server.research_server_url == ""
    assert cfg.server.asr_server_url == ""
    assert cfg.server.rolling_context is False

    # Audio defaults
    assert cfg.audio.duplex_mode == "half"
    assert cfg.audio.echo_profile == "standard"
    assert cfg.audio.echo_tail_ms == 1500
    assert cfg.audio.mic_stall_ms == 6000
    assert cfg.audio.prebuffer_ms == 300
    assert cfg.audio.floor_mode == "reversible"
    assert cfg.audio.floor_backchannel_ms == 450
    assert cfg.audio.floor_confirm_ms == 500
    assert cfg.audio.min_capture_rms == 0.03
    assert cfg.audio.thermal_soft_c == 80.0
    assert cfg.audio.thermal_backoff_c == 85.0
    assert cfg.audio.thermal_backoff_s == 2.0
    assert cfg.audio.start_muted is True
    assert cfg.audio.cover_phrase is False
    assert cfg.audio.cover_after_ms == 800

    # EOT defaults
    assert cfg.eot.model == "smart-turn"
    assert cfg.eot.timeout_ms == 2000
    assert cfg.eot.first_threshold == 0.9
    assert cfg.eot.threshold == 0.7
    assert cfg.eot.first_query_ms == 1100
    assert cfg.eot.min_commit_ms == 1100

    # Jarvis defaults
    assert cfg.jarvis.enabled is False
    assert cfg.jarvis.tools_enabled is False
    assert cfg.jarvis.tts_engine == "lfm"
    assert cfg.jarvis.voice == ""
    assert cfg.jarvis.tts_lang == ""
    assert cfg.jarvis.tts_seed == ""
    assert cfg.jarvis.piper_model == "models/piper/en_GB-alan-medium.onnx"
    assert cfg.jarvis.kokoro_model == "models/kokoro/kokoro-v1.0.onnx"
    assert cfg.jarvis.kokoro_voices == "models/kokoro/voices-v1.0.bin"
    assert cfg.jarvis.kokoro_site == ""

    # Agent defaults
    assert cfg.agent.provider == ""
    assert cfg.agent.model == "kimi-k3"
    assert cfg.agent.search_provider == "ddg"
    assert cfg.agent.custom_endpoint == "http://127.0.0.1:8081/v1/chat/completions"

    # Top-level defaults
    assert cfg.log_transcripts is False


def test_product_profile_defaults():
    cfg = TurnwaveConfig.from_env(environ={}, profile="product")
    assert cfg.profile == "product"

    # Product-specific defaults
    assert cfg.server.transport == "realtime"
    assert cfg.server.mmoffload == 0
    assert cfg.server.rolling_context is True
    assert cfg.audio.thermal_soft_c == 80.0
    assert cfg.eot.first_threshold == 0.95
    assert cfg.eot.threshold == 0.90
    assert cfg.eot.first_query_ms == 1100
    assert cfg.eot.min_commit_ms == 1100
    assert cfg.jarvis.enabled is False
    assert cfg.jarvis.tools_enabled is False


def test_jarvis_profile_defaults():
    cfg = TurnwaveConfig.from_env(environ={}, profile="jarvis")
    assert cfg.profile == "jarvis"

    # Jarvis-specific defaults
    assert cfg.server.transport == "http"
    assert cfg.server.mmoffload == 0
    assert cfg.server.rolling_context is True
    assert cfg.audio.thermal_soft_c == 80.0
    assert cfg.eot.first_threshold == 0.95
    assert cfg.eot.threshold == 0.90
    assert cfg.eot.first_query_ms == 1100
    assert cfg.eot.min_commit_ms == 1100
    assert cfg.jarvis.enabled is True
    assert cfg.jarvis.tools_enabled is True


def test_profile_selection_via_env():
    # Via LOCALVOICE_PROFILE env var
    cfg_prod = TurnwaveConfig.from_env(environ={"LOCALVOICE_PROFILE": "product"})
    assert cfg_prod.profile == "product"
    assert cfg_prod.server.transport == "realtime"

    cfg_jarvis = TurnwaveConfig.from_env(environ={"LOCALVOICE_PROFILE": "JARVIS"})
    assert cfg_jarvis.profile == "jarvis"
    assert cfg_jarvis.jarvis.enabled is True

    cfg_bare = TurnwaveConfig.from_env(environ={"LOCALVOICE_PROFILE": "bare"})
    assert cfg_bare.profile == "bare"
    assert cfg_bare.server.transport == "http"

    # profile parameter takes precedence over LOCALVOICE_PROFILE env var
    cfg_override = TurnwaveConfig.from_env(
        environ={"LOCALVOICE_PROFILE": "bare"}, profile="product"
    )
    assert cfg_override.profile == "product"
    assert cfg_override.server.transport == "realtime"


def test_invalid_profile_raises():
    with pytest.raises(ValueError, match="Unknown profile"):
        TurnwaveConfig.from_env(profile="nonexistent")

    with pytest.raises(ValueError, match="Unknown profile"):
        TurnwaveConfig.from_env(environ={"LOCALVOICE_PROFILE": "invalid"})


def test_explicit_env_overrides_precedence():
    # Explicit env vars override profile defaults
    env = {
        "LOCALVOICE_TRANSPORT": "http",
        "MMOFFLOAD": "1",
        "LOCALVOICE_EOT_FIRST_THRESHOLD": "0.85",
        "LOCALVOICE_EOT_THRESHOLD": "0.75",
        "LOCALVOICE_EOT_FIRST_QUERY_MS": "950",
        "LOCALVOICE_EOT_MIN_COMMIT_MS": "1050",
        "LOCALVOICE_JARVIS": "1",
        "LOCALVOICE_JARVIS_TOOLS": "1",
    }
    cfg = TurnwaveConfig.from_env(environ=env, profile="product")
    assert cfg.profile == "product"
    assert cfg.server.transport == "http"
    assert cfg.server.mmoffload == 1
    assert cfg.eot.first_threshold == 0.85
    assert cfg.eot.threshold == 0.75
    assert cfg.eot.first_query_ms == 950
    assert cfg.eot.min_commit_ms == 1050
    assert cfg.jarvis.enabled is True
    assert cfg.jarvis.tools_enabled is True

    # Override jarvis profile to disable tools and change transport
    env_jarvis = {
        "LOCALVOICE_TRANSPORT": "realtime",
        "LOCALVOICE_JARVIS_TOOLS": "0",
    }
    cfg_j = TurnwaveConfig.from_env(environ=env_jarvis, profile="jarvis")
    assert cfg_j.server.transport == "realtime"
    assert cfg_j.jarvis.enabled is True
    assert cfg_j.jarvis.tools_enabled is False


def test_audio_config_resolution():
    # Full duplex mode default tail is 300
    cfg_full = TurnwaveConfig.from_env(environ={"LOCALVOICE_DUPLEX": "full"})
    assert cfg_full.audio.duplex_mode == "full"
    assert cfg_full.audio.echo_tail_ms == 300

    # Full duplex alias via LOCALVOICE_FULL_DUPLEX
    cfg_alias = TurnwaveConfig.from_env(environ={"LOCALVOICE_FULL_DUPLEX": "true"})
    assert cfg_alias.audio.duplex_mode == "full"
    assert cfg_alias.audio.echo_tail_ms == 300

    # Explicit tail override in half duplex
    cfg_tail = TurnwaveConfig.from_env(
        environ={"LOCALVOICE_DUPLEX": "half", "LOCALVOICE_ECHO_TAIL_MS": "600"}
    )
    assert cfg_tail.audio.echo_tail_ms == 600

    # Half duplex rejects tail of 0
    with pytest.raises(ValueError, match="positive in half-duplex"):
        TurnwaveConfig.from_env(
            environ={"LOCALVOICE_DUPLEX": "half", "LOCALVOICE_ECHO_TAIL_MS": "0"}
        )

    # Full duplex allows tail of 0
    cfg_full_zero = TurnwaveConfig.from_env(
        environ={"LOCALVOICE_DUPLEX": "full", "LOCALVOICE_ECHO_TAIL_MS": "0"}
    )
    assert cfg_full_zero.audio.echo_tail_ms == 0

    # Cover phrase resolution
    cfg_cp_text = TurnwaveConfig.from_env(
        environ={"LOCALVOICE_COVER_PHRASE": "One moment."}
    )
    assert cfg_cp_text.audio.cover_phrase is True

    cfg_cp_off = TurnwaveConfig.from_env(environ={"LOCALVOICE_COVER_PHRASE": "off"})
    assert cfg_cp_off.audio.cover_phrase is False

    # Start muted
    cfg_muted = TurnwaveConfig.from_env(environ={"LOCALVOICE_START_MUTED": "1"})
    assert cfg_muted.audio.start_muted is True


def test_safe_fallback_numeric_vars():
    # These variables fall back safely to defaults when given malformed numeric strings
    env = {
        "LOCALVOICE_MIN_CAPTURE_RMS": "not-a-number",
        "LOCALVOICE_EOT_FIRST_QUERY_MS": "invalid-int",
        "LOCALVOICE_EOT_MIN_COMMIT_MS": "invalid-int",
    }
    cfg = TurnwaveConfig.from_env(environ=env, profile="bare")
    assert cfg.audio.min_capture_rms == 0.03
    assert cfg.eot.first_query_ms == 1100
    assert cfg.eot.min_commit_ms == 1100


@pytest.mark.parametrize(
    "env_key,bad_val,match",
    [
        ("LOCALVOICE_ECHO_TAIL_MS", "invalid", "must be an integer"),
        ("LOCALVOICE_MIC_STALL_MS", "invalid", "must be a number"),
        ("LOCALVOICE_THERMAL_SOFT_C", "invalid", "must be numbers"),
        ("LOCALVOICE_THERMAL_SOFT_C", "0", "must be positive"),
        ("LOCALVOICE_THERMAL_SOFT_C", "-5.0", "must be positive"),
        ("LOCALVOICE_THERMAL_SOFT_C", "90.0", "cannot exceed"),
        ("LOCALVOICE_THERMAL_BACKOFF_C", "invalid", "must be numbers"),
        ("LOCALVOICE_THERMAL_BACKOFF_S", "invalid", "must be numbers"),
        ("LOCALVOICE_COVER_AFTER_MS", "invalid", "must be a number"),
        ("LOCALVOICE_CONTEXT_SIZE", "invalid", "must be an integer"),
        ("LOCALVOICE_CONTEXT_TURNS", "invalid", "must be an integer"),
        ("MMOFFLOAD", "invalid", "must be an integer"),
        ("LOCALVOICE_PARALLEL", "invalid", "must be an integer"),
        ("LOCALVOICE_TEMP", "invalid", "must be a number"),
        ("LOCALVOICE_EOT_TIMEOUT_MS", "invalid", "must be an integer"),
        ("LOCALVOICE_EOT_FIRST_THRESHOLD", "invalid", "must be a number"),
        ("LOCALVOICE_EOT_THRESHOLD", "invalid", "must be a number"),
        ("LOCALVOICE_EOT_FIRST_THRESHOLD", "1.5", "thresholds must be in"),
        ("LOCALVOICE_EOT_THRESHOLD", "-0.1", "thresholds must be in"),
        ("LOCALVOICE_BACKEND", "invalid_backend", "LOCALVOICE_BACKEND must be"),
        ("LOCALVOICE_TRANSPORT", "udp", "LOCALVOICE_TRANSPORT must be"),
        ("LOCALVOICE_DUPLEX", "invalid", "LOCALVOICE_DUPLEX must be"),
        ("LOCALVOICE_ECHO_PROFILE", "invalid", "LOCALVOICE_ECHO_PROFILE must be"),
        ("LOCALVOICE_TTS", "unknown_tts", "LOCALVOICE_TTS must be"),
        ("LOCALVOICE_AGENT", "unknown_agent", "LOCALVOICE_AGENT must be"),
        ("LOCALVOICE_SEARCH", "unknown_search", "Unsupported search provider"),
        ("LOCALVOICE_REALTIME", "http://not-ws", "WebSocket URL"),
    ],
)
def test_invalid_env_vars_raise_value_error(env_key, bad_val, match):
    with pytest.raises(ValueError, match=match):
        TurnwaveConfig.from_env(environ={env_key: bad_val})


def test_agent_config_resolution():
    cfg_go = TurnwaveConfig.from_env(environ={"LOCALVOICE_AGENT": "opencode-go"})
    assert cfg_go.agent.provider == "go"
    assert cfg_go.agent.model == "kimi-k3"

    cfg_zen = TurnwaveConfig.from_env(environ={"LOCALVOICE_AGENT": "opencode-zen"})
    assert cfg_zen.agent.provider == "zen"
    assert cfg_zen.agent.model == "kimi-k3"

    cfg_custom = TurnwaveConfig.from_env(environ={"LOCALVOICE_AGENT": "custom"})
    assert cfg_custom.agent.provider == "custom"
    assert cfg_custom.agent.model == "local-model"

    cfg_custom_model = TurnwaveConfig.from_env(
        environ={
            "LOCALVOICE_AGENT": "custom",
            "LOCALVOICE_AGENT_MODEL": "my-custom-model",
            "LOCALVOICE_SEARCH": "brave",
        }
    )
    assert cfg_custom_model.agent.provider == "custom"
    assert cfg_custom_model.agent.model == "my-custom-model"
    assert cfg_custom_model.agent.search_provider == "brave"


@pytest.mark.parametrize("profile_name", ["bare", "product", "jarvis"])
def test_to_env_overrides_round_trip(profile_name):
    cfg = TurnwaveConfig.from_env(environ={}, profile=profile_name)
    overrides = cfg.to_env_overrides()
    assert isinstance(overrides, dict)
    for k, v in overrides.items():
        assert isinstance(k, str)
        assert isinstance(v, str)

    # Reconstruct from the overrides mapping
    reloaded = TurnwaveConfig.from_env(environ=overrides)
    assert reloaded == cfg


def test_to_env_overrides_round_trip_with_custom_values():
    custom_env = {
        "LOCALVOICE_PROFILE": "product",
        "LOCALVOICE_BACKEND": "lfm3",
        "LOCALVOICE_TRANSPORT": "http",
        "LOCALVOICE_CONTEXT_SIZE": "1536",
        "LOCALVOICE_CONTEXT_TURNS": "12",
        "MMOFFLOAD": "0",
        "LOCALVOICE_KV_TYPE": "q4_0",
        "LOCALVOICE_FLASH_ATTN": "off",
        "LOCALVOICE_PARALLEL": "2",
        "LOCALVOICE_TEMP": "0.0",
        "LOCALVOICE_ROLLING_CONTEXT": "0",
        "LOCALVOICE_DUPLEX": "full",
        "LOCALVOICE_ECHO_PROFILE": "long",
        "LOCALVOICE_ECHO_TAIL_MS": "400",
        "LOCALVOICE_MIC_STALL_MS": "8000",
        "LOCALVOICE_PREBUFFER_MS": "500",
        "LOCALVOICE_FLOOR_MODE": "hard",
        "LOCALVOICE_FLOOR_BACKCHANNEL_MS": "350",
        "LOCALVOICE_FLOOR_CONFIRM_MS": "400",
        "LOCALVOICE_MIN_CAPTURE_RMS": "0.05",
        "LOCALVOICE_THERMAL_SOFT_C": "75.0",
        "LOCALVOICE_THERMAL_BACKOFF_C": "90.0",
        "LOCALVOICE_THERMAL_BACKOFF_S": "1.5",
        "LOCALVOICE_START_MUTED": "1",
        "LOCALVOICE_COVER_PHRASE": "1",
        "LOCALVOICE_COVER_AFTER_MS": "600",
        "LOCALVOICE_EOT_MODEL": "smart-turn",
        "LOCALVOICE_EOT_TIMEOUT_MS": "2500",
        "LOCALVOICE_EOT_FIRST_THRESHOLD": "0.92",
        "LOCALVOICE_EOT_THRESHOLD": "0.88",
        "LOCALVOICE_EOT_FIRST_QUERY_MS": "1200",
        "LOCALVOICE_EOT_MIN_COMMIT_MS": "1200",
        "LOCALVOICE_JARVIS": "1",
        "LOCALVOICE_JARVIS_TOOLS": "1",
        "LOCALVOICE_TTS": "piper",
        "LOCALVOICE_VOICE": "male",
        "LOCALVOICE_TTS_LANG": "en-gb",
        "LOCALVOICE_TTS_SEED": "42",
        "LOCALVOICE_AGENT": "opencode-go",
        "LOCALVOICE_AGENT_MODEL": "kimi-custom",
        "LOCALVOICE_SEARCH": "brave",
        "LOCALVOICE_LOG_TRANSCRIPTS": "1",
    }
    cfg = TurnwaveConfig.from_env(environ=custom_env)
    overrides = cfg.to_env_overrides()
    reloaded = TurnwaveConfig.from_env(environ=overrides)
    assert reloaded == cfg


def test_frozen_immutability():
    cfg = TurnwaveConfig.from_env(environ={})

    with pytest.raises(FrozenInstanceError):
        cfg.profile = "product"  # type: ignore

    with pytest.raises(FrozenInstanceError):
        cfg.server.transport = "realtime"  # type: ignore

    with pytest.raises(FrozenInstanceError):
        cfg.server.rolling_context = True  # type: ignore

    with pytest.raises(FrozenInstanceError):
        cfg.audio.duplex_mode = "full"  # type: ignore

    with pytest.raises(FrozenInstanceError):
        cfg.audio.thermal_soft_c = 75.0  # type: ignore

    with pytest.raises(FrozenInstanceError):
        cfg.eot.threshold = 0.5  # type: ignore

    with pytest.raises(FrozenInstanceError):
        cfg.jarvis.enabled = True  # type: ignore

    with pytest.raises(FrozenInstanceError):
        cfg.agent.model = "other"  # type: ignore


def test_rolling_context_profile_and_env_overrides():
    # Profile presets: bare -> False, product -> True, jarvis -> True
    bare_cfg = TurnwaveConfig.from_env(environ={}, profile="bare")
    assert bare_cfg.server.rolling_context is False

    prod_cfg = TurnwaveConfig.from_env(environ={}, profile="product")
    assert prod_cfg.server.rolling_context is True

    jarvis_cfg = TurnwaveConfig.from_env(environ={}, profile="jarvis")
    assert jarvis_cfg.server.rolling_context is True

    # Truthy overrides on bare profile
    for truthy in ("1", "true", "True", "yes", "YES", "on", "ON"):
        cfg = TurnwaveConfig.from_env(
            environ={"LOCALVOICE_ROLLING_CONTEXT": truthy}, profile="bare"
        )
        assert cfg.server.rolling_context is True

    # Falsy overrides on product and jarvis profiles
    for falsy in ("0", "false", "False", "no", "NO", "off", "OFF"):
        cfg_prod = TurnwaveConfig.from_env(
            environ={"LOCALVOICE_ROLLING_CONTEXT": falsy}, profile="product"
        )
        assert cfg_prod.server.rolling_context is False

        cfg_jarvis = TurnwaveConfig.from_env(
            environ={"LOCALVOICE_ROLLING_CONTEXT": falsy}, profile="jarvis"
        )
        assert cfg_jarvis.server.rolling_context is False

    # Empty or whitespace string falls back to profile default
    cfg_empty_bare = TurnwaveConfig.from_env(
        environ={"LOCALVOICE_ROLLING_CONTEXT": "   "}, profile="bare"
    )
    assert cfg_empty_bare.server.rolling_context is False

    cfg_empty_prod = TurnwaveConfig.from_env(
        environ={"LOCALVOICE_ROLLING_CONTEXT": "   "}, profile="product"
    )
    assert cfg_empty_prod.server.rolling_context is True


def test_thermal_soft_c_validation_and_overrides():
    # Default is 80.0 across all profiles
    for p in ("bare", "product", "jarvis"):
        cfg = TurnwaveConfig.from_env(environ={}, profile=p)
        assert cfg.audio.thermal_soft_c == 80.0
        assert cfg.audio.thermal_backoff_c == 85.0

    # Custom valid override
    cfg_custom = TurnwaveConfig.from_env(
        environ={"LOCALVOICE_THERMAL_SOFT_C": "75.5"}
    )
    assert cfg_custom.audio.thermal_soft_c == 75.5

    # Boundary: thermal_soft_c == thermal_backoff_c (allowed)
    cfg_equal = TurnwaveConfig.from_env(
        environ={"LOCALVOICE_THERMAL_SOFT_C": "85.0"}
    )
    assert cfg_equal.audio.thermal_soft_c == 85.0

    cfg_equal_custom = TurnwaveConfig.from_env(
        environ={
            "LOCALVOICE_THERMAL_SOFT_C": "90.0",
            "LOCALVOICE_THERMAL_BACKOFF_C": "90.0",
        }
    )
    assert cfg_equal_custom.audio.thermal_soft_c == 90.0
    assert cfg_equal_custom.audio.thermal_backoff_c == 90.0

    # Invalid: thermal_soft_c <= 0
    with pytest.raises(ValueError, match="must be positive"):
        TurnwaveConfig.from_env(environ={"LOCALVOICE_THERMAL_SOFT_C": "0"})

    with pytest.raises(ValueError, match="must be positive"):
        TurnwaveConfig.from_env(environ={"LOCALVOICE_THERMAL_SOFT_C": "-5.0"})

    # Invalid: thermal_soft_c > thermal_backoff_c
    with pytest.raises(ValueError, match="cannot exceed"):
        TurnwaveConfig.from_env(environ={"LOCALVOICE_THERMAL_SOFT_C": "85.1"})

    with pytest.raises(ValueError, match="cannot exceed"):
        TurnwaveConfig.from_env(
            environ={
                "LOCALVOICE_THERMAL_SOFT_C": "76.0",
                "LOCALVOICE_THERMAL_BACKOFF_C": "75.0",
            }
        )

    # Invalid: non-numeric string
    with pytest.raises(ValueError, match="must be numbers"):
        TurnwaveConfig.from_env(environ={"LOCALVOICE_THERMAL_SOFT_C": "abc"})


def test_to_env_overrides_includes_rolling_context_and_thermal_soft_c():
    bare_cfg = TurnwaveConfig.from_env(environ={}, profile="bare")
    bare_overrides = bare_cfg.to_env_overrides()
    assert bare_overrides["LOCALVOICE_ROLLING_CONTEXT"] == "0"
    assert bare_overrides["LOCALVOICE_THERMAL_SOFT_C"] == "80.0"

    prod_cfg = TurnwaveConfig.from_env(environ={}, profile="product")
    prod_overrides = prod_cfg.to_env_overrides()
    assert prod_overrides["LOCALVOICE_ROLLING_CONTEXT"] == "1"
    assert prod_overrides["LOCALVOICE_THERMAL_SOFT_C"] == "80.0"

    # Reload from overrides round-trip preserves rolling_context and thermal_soft_c
    reloaded_bare = TurnwaveConfig.from_env(environ=bare_overrides)
    assert reloaded_bare.server.rolling_context is False
    assert reloaded_bare.audio.thermal_soft_c == 80.0

    reloaded_prod = TurnwaveConfig.from_env(environ=prod_overrides)
    assert reloaded_prod.server.rolling_context is True
    assert reloaded_prod.audio.thermal_soft_c == 80.0


def test_assistant_profile_wiring(monkeypatch):
    from app import Assistant
    from test_realtime import FakeMic, FakePlayer, FakeClient

    # Test 1: Passing config explicitly with product profile
    cfg_prod = TurnwaveConfig.from_env({"LOCALVOICE_PROFILE": "product"})
    a1 = Assistant(mic=FakeMic(), player=FakePlayer(), client=FakeClient(), config=cfg_prod, use_eot=False)
    try:
        assert a1.config.profile == "product"
        assert a1._end_silence_ms == 1100
        assert a1._barge_confirm_ms == 260
    finally:
        a1.close()

    # Test 2: Setting LOCALVOICE_PROFILE=product via monkeypatch
    monkeypatch.setenv("LOCALVOICE_PROFILE", "product")
    a2 = Assistant(mic=FakeMic(), player=FakePlayer(), client=FakeClient(), use_eot=False)
    try:
        assert a2.config.profile == "product"
        assert a2._end_silence_ms == 1100
        assert a2._barge_confirm_ms == 260
    finally:
        a2.close()



@pytest.mark.parametrize("profile", ["bare", "product", "jarvis"])
def test_start_muted_defaults_true_for_every_profile(profile):
    cfg = TurnwaveConfig.from_env(environ={"LOCALVOICE_PROFILE": profile})
    assert cfg.audio.start_muted is True


def test_start_muted_zero_gives_false():
    cfg = TurnwaveConfig.from_env(environ={"LOCALVOICE_START_MUTED": "0"})
    assert cfg.audio.start_muted is False


def test_start_muted_env_override_serialises_as_one_by_default():
    cfg = TurnwaveConfig.from_env(environ={})
    assert cfg.to_env_overrides()["LOCALVOICE_START_MUTED"] == "1"
