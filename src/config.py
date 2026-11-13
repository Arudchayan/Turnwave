"""Centralized typed configuration for Turnwave.

Provides immutable dataclasses for server, audio, EOT, JARVIS, and agent settings,
supporting 'bare', 'product', and 'jarvis' profiles with environment variable overrides.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Mapping
from urllib.parse import urlsplit


VALID_PROFILES = ("bare", "product", "jarvis")
VALID_BACKENDS = ("lfm2", "lfm3")
VALID_TRANSPORTS = ("http", "realtime")
VALID_DUPLEX_MODES = ("half", "full")
VALID_ECHO_PROFILES = ("standard", "long")
VALID_TTS_ENGINES = ("lfm", "piper", "kokoro")
VALID_SEARCH_PROVIDERS = ("brave", "ddg", "bing", "none")


def _parse_bool(val: str | None, default: bool) -> bool:
    if val is None:
        return default
    s = val.strip().lower()
    if not s:
        return default
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return default


def _parse_cover_phrase(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    s = str(val).strip().lower()
    if s in ("", "0", "off", "false", "no", "none"):
        return False
    return True


def _parse_int(val: str | None, default: int, var_name: str | None = None) -> int:
    if val is None:
        return default
    s = str(val).strip()
    if not s:
        return default
    try:
        return int(s)
    except ValueError:
        if var_name:
            raise ValueError(f"{var_name} must be an integer") from None
        raise ValueError(f"Invalid integer value: {val!r}") from None


def _parse_int_safe(val: str | None, default: int) -> int:
    if val is None:
        return default
    try:
        return int(str(val).strip())
    except (ValueError, TypeError):
        return default


def _parse_float(val: str | None, default: float, var_name: str | None = None) -> float:
    if val is None:
        return default
    s = str(val).strip()
    if not s:
        return default
    try:
        return float(s)
    except ValueError:
        if var_name:
            raise ValueError(f"{var_name} must be a number") from None
        raise ValueError(f"Invalid float value: {val!r}") from None


def _parse_float_safe(val: str | None, default: float) -> float:
    if val is None:
        return default
    try:
        return float(str(val).strip())
    except (ValueError, TypeError):
        return default


@dataclass(frozen=True)
class ServerConfig:
    backend: str = "lfm3"
    transport: str = "http"
    server_url: str = "http://127.0.0.1:8080"
    realtime_url: str = "ws://127.0.0.1:8080/v1/realtime"
    context_size: int = 1280
    context_turns: int = 8
    mmoffload: int = 1
    kv_type: str = "q8_0"
    flash_attn: str = "on"
    parallel: int = 1
    temp: float = 0.7
    lfm3_variant: str = "standard"
    standard_model_id: str = "LFM3-Omni-2B-Q4_K_M.gguf"
    research_model_id: str = "research-q4.gguf"
    research_server_url: str = ""
    asr_server_url: str = ""
    rolling_context: bool = False
    thermal_soft_c: float = 80.0


@dataclass(frozen=True)
class AudioConfig:
    duplex_mode: str = "half"
    echo_profile: str = "standard"
    echo_tail_ms: int = 1500
    mic_stall_ms: int = 6000
    prebuffer_ms: int = 300
    floor_mode: str = "reversible"
    floor_backchannel_ms: int = 450
    floor_confirm_ms: int = 500
    barge_confirm_ms: int = 500
    min_capture_rms: float = 0.03
    thermal_soft_c: float = 80.0
    thermal_backoff_c: float = 85.0
    thermal_backoff_s: float = 2.0
    start_muted: bool = False
    cover_phrase: bool = False
    cover_after_ms: int = 800


@dataclass(frozen=True)
class EotConfig:
    model: str = "smart-turn"
    timeout_ms: int = 2000
    first_threshold: float = 0.9
    threshold: float = 0.7
    first_query_ms: int = 1100
    min_commit_ms: int = 1100
    end_silence_ms: int = 900
    hold_frames: int = 1


@dataclass(frozen=True)
class JarvisConfig:
    enabled: bool = False
    tools_enabled: bool = False
    tts_engine: str = "lfm"
    voice: str = ""
    tts_lang: str = ""
    tts_seed: str = ""
    piper_model: str = "models/piper/en_GB-alan-medium.onnx"
    kokoro_model: str = "models/kokoro/kokoro-v1.0.onnx"
    kokoro_voices: str = "models/kokoro/voices-v1.0.bin"
    kokoro_site: str = ""


@dataclass(frozen=True)
class AgentConfig:
    provider: str = ""
    model: str = "kimi-k3"
    search_provider: str = "ddg"
    custom_endpoint: str = "http://127.0.0.1:8081/v1/chat/completions"


@dataclass(frozen=True)
class TurnwaveConfig:
    profile: str = "bare"
    server: ServerConfig = field(default_factory=ServerConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    eot: EotConfig = field(default_factory=EotConfig)
    jarvis: JarvisConfig = field(default_factory=JarvisConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    log_transcripts: bool = False

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        profile: str | None = None,
    ) -> TurnwaveConfig:
        env = os.environ if environ is None else environ

        # 1. Resolve profile
        if profile is not None:
            resolved_profile = str(profile).strip().lower()
        else:
            resolved_profile = env.get("LOCALVOICE_PROFILE", "bare").strip().lower()
            if not resolved_profile:
                resolved_profile = "bare"

        if resolved_profile not in VALID_PROFILES:
            raise ValueError(
                f"Unknown profile: {resolved_profile!r}; must be one of {VALID_PROFILES}"
            )

        # Profile presets
        if resolved_profile == "bare":
            prof_transport = "http"
            prof_mmoffload = 1
            prof_rolling_context = False
            prof_barge_confirm_ms = 500
            prof_end_silence_ms = 900
            prof_hold_frames = 1
            prof_eot_first_thresh = 0.9
            prof_eot_thresh = 0.7
            prof_eot_first_query = 1100
            prof_eot_min_commit = 1100
            prof_jarvis_enabled = False
            prof_jarvis_tools = False
        elif resolved_profile == "product":
            prof_transport = "realtime"
            prof_mmoffload = 0
            prof_rolling_context = True
            prof_barge_confirm_ms = 260
            prof_end_silence_ms = 1100
            prof_hold_frames = 2
            prof_eot_first_thresh = 0.95
            prof_eot_thresh = 0.90
            prof_eot_first_query = 1100
            prof_eot_min_commit = 1100
            prof_jarvis_enabled = False
            prof_jarvis_tools = False
        else:  # jarvis
            prof_transport = "http"
            prof_mmoffload = 0
            prof_rolling_context = True
            prof_barge_confirm_ms = 260
            prof_end_silence_ms = 1100
            prof_hold_frames = 2
            prof_eot_first_thresh = 0.95
            prof_eot_thresh = 0.90
            prof_eot_first_query = 1100
            prof_eot_min_commit = 1100
            prof_jarvis_enabled = True
            prof_jarvis_tools = True

        # 2. ServerConfig resolution
        backend_raw = env.get("LOCALVOICE_BACKEND", "lfm3").strip().lower() or "lfm3"
        if backend_raw not in VALID_BACKENDS:
            raise ValueError(f"LOCALVOICE_BACKEND must be {' or '.join(VALID_BACKENDS)}")
        backend = backend_raw

        transport_raw = env.get("LOCALVOICE_TRANSPORT")
        if transport_raw is not None and transport_raw.strip():
            transport_val = transport_raw.strip().lower()
            if transport_val not in VALID_TRANSPORTS:
                raise ValueError(f"LOCALVOICE_TRANSPORT must be {' or '.join(VALID_TRANSPORTS)}")
            transport = transport_val
        else:
            transport = prof_transport

        server_url = env.get("LOCALVOICE_SERVER", "http://127.0.0.1:8080").strip() or "http://127.0.0.1:8080"
        realtime_url = env.get("LOCALVOICE_REALTIME", "ws://127.0.0.1:8080/v1/realtime").strip() or "ws://127.0.0.1:8080/v1/realtime"
        parsed_rt = urlsplit(realtime_url)
        if parsed_rt.scheme not in ("ws", "wss") or not parsed_rt.netloc or parsed_rt.username or parsed_rt.password:
            raise ValueError("LOCALVOICE_REALTIME must be a WebSocket URL without credentials")

        context_size = _parse_int(env.get("LOCALVOICE_CONTEXT_SIZE"), 1280, "LOCALVOICE_CONTEXT_SIZE")
        context_turns = max(1, _parse_int(env.get("LOCALVOICE_CONTEXT_TURNS"), 8, "LOCALVOICE_CONTEXT_TURNS"))

        mmoffload_env = env.get("MMOFFLOAD") if "MMOFFLOAD" in env else env.get("LOCALVOICE_MMOFFLOAD")
        mmoffload = _parse_int(mmoffload_env, prof_mmoffload, "MMOFFLOAD")

        kv_type = env.get("LOCALVOICE_KV_TYPE", "q8_0").strip() or "q8_0"
        flash_attn = env.get("LOCALVOICE_FLASH_ATTN", "on").strip() or "on"
        parallel = _parse_int(env.get("LOCALVOICE_PARALLEL"), 1, "LOCALVOICE_PARALLEL")
        temp = _parse_float(env.get("LOCALVOICE_TEMP"), 0.7, "LOCALVOICE_TEMP")
        lfm3_variant = env.get("LOCALVOICE_LFM3_VARIANT", "standard").strip() or "standard"
        standard_model_id = env.get("LOCALVOICE_LFM3_STANDARD_MODEL_ID", "LFM3-Omni-2B-Q4_K_M.gguf").strip() or "LFM3-Omni-2B-Q4_K_M.gguf"
        research_model_id = env.get("LOCALVOICE_LFM3_RESEARCH_MODEL_ID", "research-q4.gguf").strip() or "research-q4.gguf"
        research_server_url = env.get("LOCALVOICE_LFM3_RESEARCH_SERVER", "").strip()
        asr_server_url = env.get("LOCALVOICE_ASR_SERVER", "").strip()

        if "LOCALVOICE_ROLLING_CONTEXT" in env:
            rolling_context = _parse_bool(env.get("LOCALVOICE_ROLLING_CONTEXT"), prof_rolling_context)
        else:
            rolling_context = prof_rolling_context

        ts_c_raw = env.get("LOCALVOICE_THERMAL_SOFT_C", "80.0")
        tb_c_raw = env.get("LOCALVOICE_THERMAL_BACKOFF_C", "85")
        tb_s_raw = env.get("LOCALVOICE_THERMAL_BACKOFF_S", "2.0")
        try:
            thermal_soft_c = float(ts_c_raw)
            thermal_backoff_c = float(tb_c_raw)
            thermal_backoff_s = min(3.0, max(0.0, float(tb_s_raw)))
        except ValueError:
            raise ValueError("Thermal backoff settings must be numbers") from None

        if thermal_soft_c <= 0:
            raise ValueError(
                f"LOCALVOICE_THERMAL_SOFT_C must be positive (> 0), got {thermal_soft_c}"
            )
        if thermal_soft_c > thermal_backoff_c:
            raise ValueError(
                f"LOCALVOICE_THERMAL_SOFT_C ({thermal_soft_c}) cannot exceed "
                f"LOCALVOICE_THERMAL_BACKOFF_C ({thermal_backoff_c})"
            )

        server_cfg = ServerConfig(
            backend=backend,
            transport=transport,
            server_url=server_url,
            realtime_url=realtime_url,
            context_size=context_size,
            context_turns=context_turns,
            mmoffload=mmoffload,
            kv_type=kv_type,
            flash_attn=flash_attn,
            parallel=parallel,
            temp=temp,
            lfm3_variant=lfm3_variant,
            standard_model_id=standard_model_id,
            research_model_id=research_model_id,
            research_server_url=research_server_url,
            asr_server_url=asr_server_url,
            rolling_context=rolling_context,
            thermal_soft_c=thermal_soft_c,
        )

        # 3. AudioConfig resolution
        raw_duplex = env.get("LOCALVOICE_DUPLEX")
        if raw_duplex is None or not raw_duplex.strip():
            alias = env.get("LOCALVOICE_FULL_DUPLEX")
            if alias is not None and alias.strip():
                raw_duplex = "full" if alias.strip().lower() in ("1", "true", "yes", "on") else "half"
            else:
                raw_duplex = "half"
        else:
            raw_duplex = raw_duplex.strip().lower()

        if raw_duplex in ("half", "half-duplex", "halfduplex", "0", "off", "false", "no"):
            duplex_mode = "half"
        elif raw_duplex in ("full", "full-duplex", "fullduplex", "1", "on", "true", "yes"):
            duplex_mode = "full"
        else:
            raise ValueError("LOCALVOICE_DUPLEX must be half or full")

        echo_profile_raw = env.get("LOCALVOICE_ECHO_PROFILE", "standard").strip().lower() or "standard"
        if echo_profile_raw not in VALID_ECHO_PROFILES:
            raise ValueError("LOCALVOICE_ECHO_PROFILE must be standard or long")
        echo_profile = echo_profile_raw

        echo_tail_env = env.get("LOCALVOICE_ECHO_TAIL_MS")
        if echo_tail_env is not None and echo_tail_env.strip():
            try:
                echo_tail_ms = max(0, min(3000, int(echo_tail_env.strip())))
            except ValueError:
                raise ValueError("LOCALVOICE_ECHO_TAIL_MS must be an integer") from None
            if duplex_mode == "half" and echo_tail_ms == 0:
                raise ValueError("LOCALVOICE_ECHO_TAIL_MS must be positive in half-duplex mode")
        else:
            echo_tail_ms = 1500 if duplex_mode == "half" else 300

        mic_stall_raw = env.get("LOCALVOICE_MIC_STALL_MS")
        if mic_stall_raw is not None and mic_stall_raw.strip():
            try:
                stall_val = float(mic_stall_raw.strip())
            except ValueError:
                raise ValueError("LOCALVOICE_MIC_STALL_MS must be a number") from None
            mic_stall_ms = max(1000, int(round(stall_val)))
        else:
            mic_stall_ms = 6000

        prebuffer_ms = max(0, _parse_int(env.get("LOCALVOICE_PREBUFFER_MS"), 300, "LOCALVOICE_PREBUFFER_MS"))
        floor_mode = env.get("LOCALVOICE_FLOOR_MODE", "reversible").strip() or "reversible"
        floor_backchannel_ms = _parse_int(env.get("LOCALVOICE_FLOOR_BACKCHANNEL_MS"), 450, "LOCALVOICE_FLOOR_BACKCHANNEL_MS")
        floor_confirm_ms = _parse_int(env.get("LOCALVOICE_FLOOR_CONFIRM_MS"), 500, "LOCALVOICE_FLOOR_CONFIRM_MS")
        min_capture_rms = max(0.0, _parse_float_safe(env.get("LOCALVOICE_MIN_CAPTURE_RMS"), 0.03))
        barge_confirm_ms = _parse_int(env.get("LOCALVOICE_BARGE_CONFIRM_MS"), prof_barge_confirm_ms, "LOCALVOICE_BARGE_CONFIRM_MS")

        start_muted = _parse_bool(env.get("LOCALVOICE_START_MUTED"), False)
        cover_phrase = _parse_cover_phrase(env.get("LOCALVOICE_COVER_PHRASE"), False)

        cover_after_raw = env.get("LOCALVOICE_COVER_AFTER_MS")
        if cover_after_raw is not None and cover_after_raw.strip():
            try:
                cover_after_ms = max(100, int(round(float(cover_after_raw.strip()))))
            except ValueError:
                raise ValueError("LOCALVOICE_COVER_AFTER_MS must be a number") from None
        else:
            cover_after_ms = 800

        audio_cfg = AudioConfig(
            duplex_mode=duplex_mode,
            echo_profile=echo_profile,
            echo_tail_ms=echo_tail_ms,
            mic_stall_ms=mic_stall_ms,
            prebuffer_ms=prebuffer_ms,
            floor_mode=floor_mode,
            floor_backchannel_ms=floor_backchannel_ms,
            floor_confirm_ms=floor_confirm_ms,
            barge_confirm_ms=barge_confirm_ms,
            min_capture_rms=min_capture_rms,
            thermal_soft_c=thermal_soft_c,
            thermal_backoff_c=thermal_backoff_c,
            thermal_backoff_s=thermal_backoff_s,
            start_muted=start_muted,
            cover_phrase=cover_phrase,
            cover_after_ms=cover_after_ms,
        )

        # 4. EotConfig resolution
        eot_model = env.get("LOCALVOICE_EOT_MODEL", "smart-turn").strip() or "smart-turn"
        eot_timeout_ms = _parse_int(env.get("LOCALVOICE_EOT_TIMEOUT_MS"), 2000, "LOCALVOICE_EOT_TIMEOUT_MS")

        first_thresh = _parse_float(env.get("LOCALVOICE_EOT_FIRST_THRESHOLD"), prof_eot_first_thresh, "LOCALVOICE_EOT_FIRST_THRESHOLD")
        thresh = _parse_float(env.get("LOCALVOICE_EOT_THRESHOLD"), prof_eot_thresh, "LOCALVOICE_EOT_THRESHOLD")
        if not (0.0 <= first_thresh <= 1.0 and 0.0 <= thresh <= 1.0):
            raise ValueError("thresholds must be in [0, 1]")

        first_query_ms = _parse_int_safe(env.get("LOCALVOICE_EOT_FIRST_QUERY_MS"), prof_eot_first_query)
        min_commit_ms = _parse_int_safe(env.get("LOCALVOICE_EOT_MIN_COMMIT_MS"), prof_eot_min_commit)
        end_silence_ms = _parse_int_safe(env.get("LOCALVOICE_END_SILENCE_MS"), prof_end_silence_ms)
        hold_frames = _parse_int_safe(env.get("LOCALVOICE_EOT_HOLD"), prof_hold_frames)

        eot_cfg = EotConfig(
            model=eot_model,
            timeout_ms=eot_timeout_ms,
            first_threshold=first_thresh,
            threshold=thresh,
            first_query_ms=first_query_ms,
            min_commit_ms=min_commit_ms,
            end_silence_ms=end_silence_ms,
            hold_frames=hold_frames,
        )

        # 5. JarvisConfig resolution
        if "LOCALVOICE_JARVIS" in env:
            jarvis_enabled = _parse_bool(env.get("LOCALVOICE_JARVIS"), prof_jarvis_enabled)
        else:
            jarvis_enabled = prof_jarvis_enabled

        if "LOCALVOICE_JARVIS_TOOLS" in env:
            jarvis_tools = _parse_bool(env.get("LOCALVOICE_JARVIS_TOOLS"), prof_jarvis_tools)
        else:
            jarvis_tools = prof_jarvis_tools

        tts_engine_raw = env.get("LOCALVOICE_TTS", "lfm").strip().lower() or "lfm"
        if tts_engine_raw in ("lfm", "lfm3", "model", "lfm-voice"):
            tts_engine = "lfm"
        elif tts_engine_raw in ("piper", "kokoro"):
            tts_engine = tts_engine_raw
        else:
            raise ValueError("LOCALVOICE_TTS must be lfm, piper, or kokoro")

        voice = env.get("LOCALVOICE_VOICE", "").strip()
        tts_lang = env.get("LOCALVOICE_TTS_LANG", "").strip()
        tts_seed = env.get("LOCALVOICE_TTS_SEED", "").strip()
        piper_model = env.get("LOCALVOICE_PIPER_MODEL", "models/piper/en_GB-alan-medium.onnx").strip() or "models/piper/en_GB-alan-medium.onnx"
        kokoro_model = env.get("LOCALVOICE_KOKORO_MODEL", "models/kokoro/kokoro-v1.0.onnx").strip() or "models/kokoro/kokoro-v1.0.onnx"
        kokoro_voices = env.get("LOCALVOICE_KOKORO_VOICES", "models/kokoro/voices-v1.0.bin").strip() or "models/kokoro/voices-v1.0.bin"
        kokoro_site = (env.get("LOCALVOICE_KOKORO_SITE") or env.get("LOCALVOICE_TTS_SITE") or "").strip()

        jarvis_cfg = JarvisConfig(
            enabled=jarvis_enabled,
            tools_enabled=jarvis_tools,
            tts_engine=tts_engine,
            voice=voice,
            tts_lang=tts_lang,
            tts_seed=tts_seed,
            piper_model=piper_model,
            kokoro_model=kokoro_model,
            kokoro_voices=kokoro_voices,
            kokoro_site=kokoro_site,
        )

        # 6. AgentConfig resolution
        agent_raw = env.get("LOCALVOICE_AGENT", "").strip().lower()
        if agent_raw in ("", "none", "local"):
            provider = ""
        elif agent_raw in ("opencode", "opencode-go", "go"):
            provider = "go"
        elif agent_raw in ("opencode-zen", "zen"):
            provider = "zen"
        elif agent_raw == "custom":
            provider = "custom"
        else:
            raise ValueError("LOCALVOICE_AGENT must be opencode-go or opencode-zen")

        agent_model_raw = env.get("LOCALVOICE_AGENT_MODEL", "").strip()
        if agent_model_raw:
            agent_model = agent_model_raw
        else:
            agent_model = "local-model" if provider == "custom" else "kimi-k3"

        search_raw = env.get("LOCALVOICE_SEARCH", "").strip().lower()
        if search_raw in ("ddg", "duckduckgo"):
            search_provider = "ddg"
        elif search_raw:
            if search_raw not in VALID_SEARCH_PROVIDERS:
                raise ValueError("Unsupported search provider")
            search_provider = search_raw
        else:
            search_provider = "brave" if env.get("BRAVE_SEARCH_API_KEY") else "ddg"

        custom_endpoint = env.get("LOCALVOICE_CUSTOM_ENDPOINT", "http://127.0.0.1:8081/v1/chat/completions").strip() or "http://127.0.0.1:8081/v1/chat/completions"

        agent_cfg = AgentConfig(
            provider=provider,
            model=agent_model,
            search_provider=search_provider,
            custom_endpoint=custom_endpoint,
        )

        # 7. TurnwaveConfig level
        log_transcripts = _parse_bool(env.get("LOCALVOICE_LOG_TRANSCRIPTS"), False)

        return cls(
            profile=resolved_profile,
            server=server_cfg,
            audio=audio_cfg,
            eot=eot_cfg,
            jarvis=jarvis_cfg,
            agent=agent_cfg,
            log_transcripts=log_transcripts,
        )

    def to_env_overrides(self) -> dict[str, str]:
        return {
            "LOCALVOICE_PROFILE": self.profile,
            "LOCALVOICE_BACKEND": self.server.backend,
            "LOCALVOICE_TRANSPORT": self.server.transport,
            "LOCALVOICE_SERVER": self.server.server_url,
            "LOCALVOICE_REALTIME": self.server.realtime_url,
            "LOCALVOICE_CONTEXT_SIZE": str(self.server.context_size),
            "LOCALVOICE_CONTEXT_TURNS": str(self.server.context_turns),
            "MMOFFLOAD": str(self.server.mmoffload),
            "LOCALVOICE_KV_TYPE": self.server.kv_type,
            "LOCALVOICE_FLASH_ATTN": self.server.flash_attn,
            "LOCALVOICE_PARALLEL": str(self.server.parallel),
            "LOCALVOICE_TEMP": str(self.server.temp),
            "LOCALVOICE_LFM3_VARIANT": self.server.lfm3_variant,
            "LOCALVOICE_LFM3_STANDARD_MODEL_ID": self.server.standard_model_id,
            "LOCALVOICE_LFM3_RESEARCH_MODEL_ID": self.server.research_model_id,
            "LOCALVOICE_LFM3_RESEARCH_SERVER": self.server.research_server_url,
            "LOCALVOICE_ASR_SERVER": self.server.asr_server_url,
            "LOCALVOICE_ROLLING_CONTEXT": "1" if self.server.rolling_context else "0",
            "LOCALVOICE_DUPLEX": self.audio.duplex_mode,
            "LOCALVOICE_ECHO_PROFILE": self.audio.echo_profile,
            "LOCALVOICE_ECHO_TAIL_MS": str(self.audio.echo_tail_ms),
            "LOCALVOICE_MIC_STALL_MS": str(self.audio.mic_stall_ms),
            "LOCALVOICE_PREBUFFER_MS": str(self.audio.prebuffer_ms),
            "LOCALVOICE_FLOOR_MODE": self.audio.floor_mode,
            "LOCALVOICE_FLOOR_BACKCHANNEL_MS": str(self.audio.floor_backchannel_ms),
            "LOCALVOICE_FLOOR_CONFIRM_MS": str(self.audio.floor_confirm_ms),
            "LOCALVOICE_BARGE_CONFIRM_MS": str(self.audio.barge_confirm_ms),
            "LOCALVOICE_MIN_CAPTURE_RMS": str(self.audio.min_capture_rms),
            "LOCALVOICE_THERMAL_SOFT_C": str(self.audio.thermal_soft_c),
            "LOCALVOICE_THERMAL_BACKOFF_C": str(self.audio.thermal_backoff_c),
            "LOCALVOICE_THERMAL_BACKOFF_S": str(self.audio.thermal_backoff_s),
            "LOCALVOICE_START_MUTED": "1" if self.audio.start_muted else "0",
            "LOCALVOICE_COVER_PHRASE": "1" if self.audio.cover_phrase else "0",
            "LOCALVOICE_COVER_AFTER_MS": str(self.audio.cover_after_ms),
            "LOCALVOICE_EOT_MODEL": self.eot.model,
            "LOCALVOICE_EOT_TIMEOUT_MS": str(self.eot.timeout_ms),
            "LOCALVOICE_EOT_FIRST_THRESHOLD": str(self.eot.first_threshold),
            "LOCALVOICE_EOT_THRESHOLD": str(self.eot.threshold),
            "LOCALVOICE_EOT_FIRST_QUERY_MS": str(self.eot.first_query_ms),
            "LOCALVOICE_EOT_MIN_COMMIT_MS": str(self.eot.min_commit_ms),
            "LOCALVOICE_END_SILENCE_MS": str(self.eot.end_silence_ms),
            "LOCALVOICE_EOT_HOLD": str(self.eot.hold_frames),
            "LOCALVOICE_JARVIS": "1" if self.jarvis.enabled else "0",
            "LOCALVOICE_JARVIS_TOOLS": "1" if self.jarvis.tools_enabled else "0",
            "LOCALVOICE_TTS": self.jarvis.tts_engine,
            "LOCALVOICE_VOICE": self.jarvis.voice,
            "LOCALVOICE_TTS_LANG": self.jarvis.tts_lang,
            "LOCALVOICE_TTS_SEED": self.jarvis.tts_seed,
            "LOCALVOICE_PIPER_MODEL": self.jarvis.piper_model,
            "LOCALVOICE_KOKORO_MODEL": self.jarvis.kokoro_model,
            "LOCALVOICE_KOKORO_VOICES": self.jarvis.kokoro_voices,
            "LOCALVOICE_KOKORO_SITE": self.jarvis.kokoro_site,
            "LOCALVOICE_AGENT": self.agent.provider,
            "LOCALVOICE_AGENT_MODEL": self.agent.model,
            "LOCALVOICE_SEARCH": self.agent.search_provider,
            "LOCALVOICE_CUSTOM_ENDPOINT": self.agent.custom_endpoint,
            "LOCALVOICE_LOG_TRANSCRIPTS": "1" if self.log_transcripts else "0",
        }
