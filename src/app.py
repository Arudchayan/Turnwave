"""Turnwave: continuous listening, cancellable turns, and a local web UI."""
import collections
import inspect
import json
import logging
import math
import os
import queue
import re
import socket
import threading
import time
import wave
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from audio_io import Mic, Player, list_input_devices, audio_thread
from client import ServerClient, Turn, wav16k_bytes
from diagnostics import Diagnostics, HistoryFileHandler, source_fingerprint
from duplex import DuplexFrontend
from floor import FloorPolicy
from jarvis import JARVIS_PROMPT, JarvisRuntime, SentenceStreamer, split_sentences
from session_archive import ArchiveSealedError, sanitize_url
import system_health
from test_ui import TEST_PAGE
from ui import PAGE

from turn_job import _JarvisUnavailable, Job
from http_handler import UI_PORT, Handler
from voice_factory import (
    create_voice_clients,
    provenance_backend_url,
    voice_context_endpoint,
    configured_voice_variants,
    voice_context_endpoints,
)
from config import TurnwaveConfig
from turn_router import build_underneath_client
from assistant_archive import AssistantArchiveMixin
from assistant_devices import AssistantDeviceMixin
from assistant_jarvis import AssistantJarvisMixin
from assistant_duplex import AssistantDuplexMixin
from assistant_turn import AssistantTurnMixin
from assistant_settings import AssistantSettingsMixin
from assistant_execution import AssistantExecutionMixin

DEFAULT_END_SILENCE_MS = 900


class Assistant(
    AssistantExecutionMixin,
    AssistantArchiveMixin,
    AssistantDeviceMixin,
    AssistantJarvisMixin,
    AssistantDuplexMixin,
    AssistantTurnMixin,
    AssistantSettingsMixin,
):
    """No import-time devices or threads; dependencies can be simulated in tests."""

    def __init__(
        self,
        mic=None,
        player=None,
        front=None,
        client=None,
        asr_client=None,
        diagnostics=None,
        start_muted=False,
        pre_roll_ms=600,
        session_archive=None,
        agent=None,
        underneath=None,
        trace_path=None,
        floor_mode=None,
        eot=None,
        variant_config=None,
        config: TurnwaveConfig | None = None,
        end_silence_ms: int | None = None,
        barge_confirm_ms: int | None = None,
        use_eot: bool | None = None,
        **kwargs,
    ):
        if not 20 <= pre_roll_ms <= 2000:
            raise ValueError('Pre-roll must be between 20 and 2000 ms')
        self.pre_roll_ms = pre_roll_ms
        self._closing = False
        self.config = config if isinstance(config, TurnwaveConfig) else TurnwaveConfig.from_env()

        if end_silence_ms is not None:
            resolved_end_silence = end_silence_ms
        elif 'LOCALVOICE_END_SILENCE_MS' in os.environ:
            resolved_end_silence = int(os.environ['LOCALVOICE_END_SILENCE_MS'])
        elif 'LOCALVOICE_PROFILE' in os.environ or config is not None:
            resolved_end_silence = self.config.eot.end_silence_ms
        else:
            resolved_end_silence = DEFAULT_END_SILENCE_MS
        self._end_silence_ms = resolved_end_silence

        if barge_confirm_ms is not None:
            resolved_barge_confirm = barge_confirm_ms
        elif 'LOCALVOICE_BARGE_CONFIRM_MS' in os.environ:
            resolved_barge_confirm = int(os.environ['LOCALVOICE_BARGE_CONFIRM_MS'])
        elif 'LOCALVOICE_PROFILE' in os.environ or config is not None:
            resolved_barge_confirm = self.config.audio.barge_confirm_ms
        else:
            resolved_barge_confirm = 500
        self._barge_confirm_ms = resolved_barge_confirm

        if 'LOCALVOICE_THERMAL_SOFT_C' in os.environ:
            self.thermal_soft_c = float(os.environ['LOCALVOICE_THERMAL_SOFT_C'])
        elif 'LOCALVOICE_PROFILE' in os.environ or config is not None:
            self.thermal_soft_c = getattr(self.config.server, 'thermal_soft_c', getattr(self.config.audio, 'thermal_soft_c', 80.0))
        else:
            self.thermal_soft_c = 80.0

        if 'LOCALVOICE_EOT_HOLD' in os.environ:
            self._eot_hold_frames = int(os.environ['LOCALVOICE_EOT_HOLD'])
        elif 'LOCALVOICE_PROFILE' in os.environ or config is not None:
            self._eot_hold_frames = self.config.eot.hold_frames
        else:
            self._eot_hold_frames = 1
        # Speaker echo is the dominant failure mode of the shipped loopback
        # setup. Half duplex is the default: microphone blocks are discarded
        # while the speaker is active and for the measured acoustic tail after
        # it stops. Full duplex remains an explicit experiment.
        self.duplex_mode = self._parse_duplex_mode()
        echo_tail_env = os.getenv('LOCALVOICE_ECHO_TAIL_MS')
        self._echo_tail_override_ms = None
        if echo_tail_env is not None and echo_tail_env.strip():
            try:
                self._echo_tail_override_ms = max(0, min(3000, int(echo_tail_env)))
            except ValueError:
                raise ValueError('LOCALVOICE_ECHO_TAIL_MS must be an integer') from None
        if self.duplex_mode == 'half' and self._echo_tail_override_ms == 0:
            raise ValueError('LOCALVOICE_ECHO_TAIL_MS must be positive in half-duplex mode')
        self._half_guard_until = 0.0
        self._half_guard_active = False
        self._last_capture_at = None
        try:
            self.mic_stall_s = max(1.0, float(os.getenv('LOCALVOICE_MIC_STALL_MS', '6000')) / 1000)
        except ValueError:
            raise ValueError('LOCALVOICE_MIC_STALL_MS must be a number') from None
        self._mic_reopen_lock = threading.Lock()
        self._mic_warning = None
        self._front_warning = None
        self._cover_timers = set()
        self._cover_turns = set()
        self.log_transcripts = os.getenv('LOCALVOICE_LOG_TRANSCRIPTS', '0').strip().lower() in (
            '1', 'true', 'yes', 'on')
        self.transcript_logging_warning = (
            None if self.log_transcripts else
            'Transcript logging is off (LOCALVOICE_LOG_TRANSCRIPTS=0); '
            'measurement runs must set it to 1.')
        try:
            self.max_play_gap_ms = max(0.0, float(os.getenv('LOCALVOICE_MAX_GAP_MS', '250')))
        except ValueError:
            raise ValueError('LOCALVOICE_MAX_GAP_MS must be a number') from None
        try:
            self.max_play_gap_fail_ms = max(
                self.max_play_gap_ms,
                float(os.getenv('LOCALVOICE_MAX_GAP_FAIL_MS', '750')))
        except ValueError:
            raise ValueError('LOCALVOICE_MAX_GAP_FAIL_MS must be a number') from None
        try:
            self.first_audio_warn_s = max(
                0.5, float(os.getenv('LOCALVOICE_FIRST_AUDIO_WARN_S', '3.0')))
            self.max_first_audio_s = max(
                self.first_audio_warn_s,
                float(os.getenv('LOCALVOICE_FIRST_AUDIO_FAIL_S', '10.0')))
        except ValueError:
            raise ValueError('First-audio thresholds must be numbers') from None
        try:
            self.thermal_backoff_c = float(
                os.getenv('LOCALVOICE_THERMAL_BACKOFF_C', '85'))
            self.thermal_backoff_s = min(3.0, max(0.0, float(
                os.getenv('LOCALVOICE_THERMAL_BACKOFF_S', '2.0'))))
        except ValueError:
            raise ValueError('Thermal backoff settings must be numbers') from None
        self._duplex_calibrating_logged = False
        self.prebuffer_ms = max(0, int(os.getenv('LOCALVOICE_PREBUFFER_MS', '300')))
        # The cushion is producer aware: it starts small and only grows after
        # a measured underflow, so a healthy GPU stream does not add latency.
        self._adaptive_prebuffer_ms = self.prebuffer_ms
        self._prebuffer_grow_ms = max(50, int(os.getenv('LOCALVOICE_PREBUFFER_GROW_MS', '200')))
        self._prebuffer_max_ms = max(250, int(os.getenv('LOCALVOICE_PREBUFFER_MAX_MS', '800')))
        self._health_cache = {}
        self._health_cache_at = 0.0
        self.cover_phrase = self._parse_cover_phrase(os.getenv('LOCALVOICE_COVER_PHRASE'))
        self.cover_after_s = max(0.1, float(os.getenv('LOCALVOICE_COVER_AFTER_MS', '800')) / 1000)
        self.floor_mode = floor_mode or os.getenv('LOCALVOICE_FLOOR_MODE') or 'reversible'
        eot_env = os.getenv('LOCALVOICE_EOT_MODEL')
        if use_eot is False:
            eot_spec = 'off'
            eot_requested = False
        elif eot_env is None and self.floor_mode not in ('manual', 'deferred'):
            eot_spec = 'smart-turn'
            eot_requested = True
        else:
            eot_spec = (eot_env or '').strip()
            eot_requested = bool(eot_spec and eot_spec.lower() not in ('0', 'off', 'none', 'false'))
        policy_mode = 'hard' if self.floor_mode in ('manual', 'deferred') else self.floor_mode
        backchannel_ms = int(os.getenv('LOCALVOICE_FLOOR_BACKCHANNEL_MS', '450'))
        confirm_ms = int(os.getenv('LOCALVOICE_FLOOR_CONFIRM_MS', '500'))
        self.floor = FloorPolicy(mode=policy_mode, backchannel_max_ms=backchannel_ms,
                                 floor_confirm_ms=confirm_ms)
        self._use_floor_policy = bool(
            self.floor_mode not in ('manual', 'deferred')
            or eot is not None or eot_requested
        )
        self.pre_roll_samples = round(pre_roll_ms * 16)
        try:
            self.min_capture_rms = max(0.0, float(
                os.getenv('LOCALVOICE_MIN_CAPTURE_RMS', '0.03')))
        except ValueError:
            self.min_capture_rms = 0.03
        forced_mic = os.getenv('LOCALVOICE_MIC_INDEX', '').strip()
        if forced_mic:
            try:
                forced_mic = int(forced_mic)
            except ValueError:
                raise ValueError('LOCALVOICE_MIC_INDEX must be a non-negative integer') from None
            if forced_mic < 0:
                raise ValueError('LOCALVOICE_MIC_INDEX must be a non-negative integer')
        else:
            forced_mic = None
        self._forced_mic_index = forced_mic
        self.mic = mic if mic is not None else Mic(device=forced_mic)
        self.player = player if player is not None else Player()
        self.player.prebuffer_ms = self.prebuffer_ms
        if front is not None:
            self.front = front
            profile = getattr(front, 'echo_profile', None)
            tail_ms = getattr(front, 'echo_tail_samples', 0) / 16 or None
            if not profile and tail_ms == 300:
                profile = 'standard'
            elif not profile and tail_ms == 1500:
                profile = 'long'
            if not profile:
                env_profile = os.getenv('LOCALVOICE_ECHO_PROFILE', 'standard').strip().lower()
                profile = env_profile if env_profile in ('standard', 'long') else 'custom'
            self.echo_profile = profile
        else:
            echo_profile = os.getenv('LOCALVOICE_ECHO_PROFILE', 'standard').strip().lower()
            if echo_profile not in ('standard', 'long'):
                raise ValueError('LOCALVOICE_ECHO_PROFILE must be standard or long')
            options = {'echo_tail_ms': 1500, 'echo_history_ms': 1600} if echo_profile == 'long' else {}
            # A slightly longer default keeps more mid-sentence pauses in the
            # same turn. The user can select Quick again in the pause control.
            front_silence = self._end_silence_ms if ('LOCALVOICE_PROFILE' in os.environ or config is not None or end_silence_ms is not None or 'LOCALVOICE_END_SILENCE_MS' in os.environ) else 800
            self.front = DuplexFrontend(end_silence_ms=front_silence, **options)
            self.echo_profile = echo_profile
        front_tail = getattr(self.front, 'echo_tail_ms', None)
        if front_tail is None:
            front_tail = getattr(self.front, 'echo_tail_samples', 0) / 16
        if self._echo_tail_override_ms is not None:
            self.echo_tail_ms = self._echo_tail_override_ms
        elif self.duplex_mode == 'half':
            # Use the frontend's declared guard profile instead of duplicating
            # the 1500 ms constant in the app.
            guard_tail = getattr(self.front, 'guard_tail_ms', None)
            if callable(guard_tail):
                self.echo_tail_ms = int(guard_tail(True))
            else:
                self.echo_tail_ms = int(getattr(self.front,
                                                 'half_duplex_tail_ms', 1500))
        else:
            self.echo_tail_ms = int(front_tail or 300)
        self.eot = eot
        self.eot_error = None
        if self.eot is None and eot_requested:
            try:
                from eot import CompletionPolicy, SmartTurnScorer
                scorer = SmartTurnScorer(
                    None if eot_spec.lower() in ('1', 'smart-turn', 'auto') else eot_spec)
                timeout = int(os.getenv('LOCALVOICE_EOT_TIMEOUT_MS', '2000'))
                if 'LOCALVOICE_EOT_THRESHOLD' in os.environ:
                    threshold = float(os.environ['LOCALVOICE_EOT_THRESHOLD'])
                elif 'LOCALVOICE_PROFILE' in os.environ or config is not None:
                    threshold = self.config.eot.threshold
                else:
                    threshold = float(os.getenv('LOCALVOICE_EOT_THRESHOLD', '0.7'))

                if 'LOCALVOICE_EOT_FIRST_THRESHOLD' in os.environ:
                    first_threshold = float(os.environ['LOCALVOICE_EOT_FIRST_THRESHOLD'])
                elif 'LOCALVOICE_PROFILE' in os.environ or config is not None:
                    first_threshold = self.config.eot.first_threshold
                else:
                    first_threshold = float(os.getenv('LOCALVOICE_EOT_FIRST_THRESHOLD', '0.9'))
                self.eot = CompletionPolicy(scorer, threshold=threshold,
                                            first_threshold=first_threshold,
                                            timeout_ms=timeout)
                if hasattr(self.eot, 'hold_frames'):
                    self.eot.hold_frames = self._eot_hold_frames
            except Exception as exc:
                # A missing optional model must never prevent the app from
                # starting; fall back to the silence endpoint and surface it.
                self.eot = None
                self.eot_error = 'Smart Turn unavailable; using silence endpoint (' + type(exc).__name__ + ')'
        if self.eot is not None and hasattr(self.front, 'end_chunks'):
            self.front.end_chunks = max(1, round(getattr(self.eot, 'timeout_ms', 2000) / 32))
            # Publish the real 32 ms frame endpoint to both the frontend and
            # the completion policy so state cannot claim an unattainable cap.
            actual_end = self.front.end_chunks * 32
            if actual_end >= int(getattr(self.eot, 'min_commit_ms', 0) or 0):
                self.eot.timeout_ms = actual_end
        if client is None:
            if os.getenv('LOCALVOICE_TRANSPORT', 'http').lower() == 'realtime':
                from realtime_client import RealtimeClient
                client = RealtimeClient()
            else:
                client = ServerClient(os.getenv('LOCALVOICE_SERVER', 'http://localhost:8080'))
        self.client = client
        self.variant_config = variant_config
        self._voice_variant = None
        self._voice_model_id = None
        self._voice_variant_error = None
        if variant_config is not None:
            if asr_client is not None:
                raise ValueError('Voice variant switching requires the same local server for transcription')
            if getattr(client, 'base', '').rstrip('/') != variant_config.endpoints['standard']:
                raise ValueError('The initial voice client must use the standard variant endpoint')
            try:
                self._voice_model_id = variant_config.verify('standard')
                self._voice_variant = 'standard'
                from lfm3_variants import GuardedVoiceClient
                self.client = GuardedVoiceClient(client, variant_config, 'standard', self._voice_model_id,
                                                 self._invalidate_voice_model)
            except ValueError as exc:
                self._voice_variant_error = str(exc)
        self.asr_client = asr_client
        self.agent = agent
        self.underneath = underneath
        self._saved_agent = agent
        self._agent_history = []
        self._agent_sources = []
        self._agent_notes = []
        self._agent_search_warning = None
        self._agent_phase = None
        self._voice_params = {
            'temperature': 0.7,
            'top_k': 40,
            'top_p': 0.9,
            'min_p': 0.05,
            'repeat_penalty': 1.05,
            'voice': os.getenv('LOCALVOICE_VOICE', '').strip(),
        }
        if asr_client is not None and asr_client.base.rstrip('/') == self.client.base.rstrip('/'):
            raise ValueError('Transcription needs a separate server context')
        # An injected Diagnostics keeps its explicit redact= choice; the app
        # only chooses redaction for objects it constructs itself.
        self.diagnostics = (diagnostics if diagnostics is not None
                            else Diagnostics(redact=not self.log_transcripts))
        self._traces = collections.deque(maxlen=50)
        self.trace_path = Path(trace_path) if trace_path else None
        self._trace_handler = None
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            self._trace_handler = HistoryFileHandler(self.trace_path, maxBytes=2_000_000, backupCount=0,
                                                     encoding='utf-8',
                                                     redact=not self.log_transcripts)
            self._trace_handler.setFormatter(logging.Formatter('%(message)s'))
        self.jarvis_mode = False
        self.jarvis = None
        self.jarvis_error = None
        self._jarvis_engine = None
        self._jarvis_voice = None
        # None means "not configured here" and keeps manually constructed
        # JARVIS runtimes (tests/embedding) on the full tool path.
        self._jarvis_tools_enabled = None
        self._jarvis_ready = threading.Event()
        self._voice_ref_ready = threading.Event()
        self._init_jarvis()
        self._job_id = 0
        self._lock = threading.RLock()
        self._play_lock = threading.Lock()
        self._generation_lock = threading.Lock()
        self._stop = threading.Event()
        self._capture_reset = threading.Event()
        self._threads = []
        self._active = None
        self._pending_jobs = {}
        self._archive_pending = set()
        self._archive_faults = set()
        self._archive_fault_ops = {}
        self._archive_hard_faults = set()
        self._archive_seal_failed = False
        self._archive_retry_lock = threading.Lock()
        self.session_archive = session_archive
        self._recording_sealed = False
        self.archive_error = None
        self.duplex_warning = None
        self._duplex_verified = False
        self._epoch = 0
        self._next_id = 0
        self._messages = []
        self.transcript_revision = 0
        self.first = True
        self._local_context_recovery = os.getenv('LOCALVOICE_CONTEXT_RECOVERY', '0') == '1'
        self._local_recovery_wav = b''
        self._local_recovery_reply = ''
        self._context_turns = 0
        self._context_limit = max(1, int(os.getenv('LOCALVOICE_CONTEXT_TURNS', '8')))
        self.context_note = None
        self.mic_on = not start_muted
        self.status = 'starting'
        self.error = None
        self.warning = None
        self.heard_at = self.gen_start = self.first_audio_at = None
        self.last_speech_start_at = None
        self.last_turn_submit_at = None
        self.last_playback_end_at = None
        self.interrupted_at = None
        self.last_ttft = self.last_audio_s = self.last_turn_s = None
        self.last_play_s = None
        self.turns = 0
        self._latencies = collections.deque(maxlen=12)
        self._server_ok = False
        self._barge = None
        self._warmup = None
        self._audio_warmup = None
        self._mics = []
        self._mic_devices = []
        self._mic_identity = None
        # Injected microphones may have no PortAudio implementation at all.
        self._owns_mic_catalog = mic is None
        if self._owns_mic_catalog:
            self._set_mic_catalog(self._read_mic_catalog())
        self._asr_q = queue.Queue(maxsize=8)
        self._asr_turn = None
        self._device_requests = queue.Queue()
        self._speaker_label = 'LFM3-Omni'
        self._thinker_label = 'LFM3-Omni'
        self._thinker_note = ''
        self._apply_idle_voice_roles()

    def _spawn(self, target, *args):
        def managed():
            with audio_thread():
                target(*args)
        thread = threading.Thread(target=managed, daemon=True)
        with self._lock:
            self._threads = [t for t in self._threads if t.is_alive()]
            self._threads.append(thread)
            thread.start()
        return thread

    def start(self):
        if any(t.is_alive() for t in self._threads):
            return
        if self.jarvis_mode:
            self._spawn(self._warm_jarvis)
        self._spawn(self._health_loop)
        if self.asr_client is not None:
            self._spawn(self._asr_worker)
        self._spawn(self._startup)

    def _warm_audio_input(self):
        """Exercise the audio-input chat path without playing or transcribing it."""
        samples = int(.6 * 16000)
        t = np.arange(samples, dtype=np.float32) / 16000
        voice = (.03 * np.sin(2 * np.pi * 170 * t)
                 + .012 * np.sin(2 * np.pi * 340 * t))
        envelope = .65 + .35 * np.sin(2 * np.pi * 3 * t)
        noise = np.random.default_rng(20261029).normal(0, .002, samples).astype(np.float32)
        audio = np.clip(voice * envelope + noise, -1, 1).astype(np.float32)
        turn = Turn()
        chunks = []
        with self._lock:
            self._audio_warmup = turn
        try:
            self.client.chat_turn(wav16k_bytes(audio), turn, True,
                                  max_tokens=32, require_audio=False,
                                  on_audio=chunks.append)
        finally:
            try:
                if chunks:
                    samples = np.concatenate(chunks)
                    if samples.size and np.isfinite(samples).all():
                        path = ((self.trace_path.parent if self.trace_path is not None
                                 else Path('outputs')) / 'lfm_voice_ref.wav')
                        path.parent.mkdir(parents=True, exist_ok=True)
                        pcm = (np.clip(samples, -1, 1) * 32767).astype('<i2')
                        with wave.open(str(path), 'wb') as wav:
                            wav.setnchannels(1)
                            wav.setsampwidth(2)
                            wav.setframerate(24000)
                            wav.writeframes(pcm.tobytes())
                        os.environ['LOCALVOICE_CAPTURED_SPEAKER_REF'] = str(path)
            except Exception as exc:
                self.diagnostics.event('voice_ref_error', error=str(exc))
            self._voice_ref_ready.set()
            with self._lock:
                if self._audio_warmup is turn:
                    self._audio_warmup = None
        return turn

    def _warm_text_path(self):
        """Warm the realtime text path; only a successful reply commits it.

        A failed warmup must leave ``first`` true so the first real prompt
        initializes a fresh context instead of inheriting a broken one.
        """
        if (self.agent or not getattr(self.client, 'supports_text_warmup', False)
                or not self.client.health() or self._stop.is_set()):
            return None
        text_warm = Turn()
        try:
            with self._lock:
                self._warmup = text_warm
            self.client.chat_text('Hello', text_warm, True,
                                  max_tokens=8, require_audio=False)
            if text_warm.error is None:
                self.first = False
            else:
                self.warning = 'Text warmup failed: ' + str(text_warm.error)
            self.diagnostics.event(
                'text_warmup', ok=text_warm.error is None,
                first_audio_s=text_warm.ttft,
                first_text_s=text_warm.first_text)
        except Exception as exc:
            self.warning = 'Text warmup failed: ' + str(exc)
            self.diagnostics.event('text_warmup_error', error=str(exc))
        return text_warm

    def _release_idle_model_slot(self):
        """Free llama.cpp's only slot once no turn is using the model.

        An open realtime socket stays "processing" with 0 decoded tokens and
        blocks Jarvis ``/tts``. Duplex, barge-in, and the generation lock are
        unchanged: a live turn still holds the socket.
        """
        with self._lock:
            if self._closing or self._active is not None or self._pending_jobs:
                return False
        release = getattr(self.client, 'release_idle_slot', None)
        if not callable(release):
            return False
        try:
            return bool(release())
        except Exception as exc:
            self.diagnostics.event('idle_slot_release_error', error=str(exc))
            return False

    def _startup(self):
        try:
            self.diagnostics.event('startup', source_files_sha256=source_fingerprint(), residual_floor=getattr(self.front, 'residual_floor', None), echo_profile=self.echo_profile, echo_tail_ms=(getattr(self.front, 'echo_tail_samples', 0) / 16 or None), echo_history_ms=(getattr(self.front, 'echo_history_samples', 0) / 16 or None), half_guard_tail_ms=self.echo_tail_ms, transcript_logging=self.log_transcripts, duplex_mode=self.duplex_mode)
            if not self.log_transcripts:
                self.diagnostics.event(
                    'transcript_logging_disabled',
                    env='LOCALVOICE_LOG_TRANSCRIPTS',
                    value=os.getenv('LOCALVOICE_LOG_TRANSCRIPTS', '0'),
                    hint=self.transcript_logging_warning)
            try:
                self.front.warmup()
            except Exception as exc:
                self.diagnostics.event('front_warmup_error', error=str(exc))
                # A detector/device warmup failure must not keep the
                # microphone down. Retry once, then continue with the
                # silence endpoint rather than failing startup.
                try:
                    reset = getattr(self.front, 'reset', None)
                    if callable(reset):
                        reset()
                    self.front.warmup()
                except Exception as retry_exc:
                    self._front_warning = ('Audio frontend warmup failed: '
                                           + str(retry_exc) + '; continuing.')
                    self.diagnostics.event('front_warmup_retry_error',
                                           error=str(retry_exc))
            if hasattr(self.player, 'warmup'):
                try:
                    self.player.warmup()
                except Exception as exc:
                    self.diagnostics.event('player_warmup_error', error=str(exc))
            self._front_warning = (getattr(self.front, 'aec_error', None)
                                   or self._front_warning)
            # Warmup finishes BEFORE listening can submit chat, so it cannot
            # reset an established conversation. No delayed background TTS.
            if (self.variant_config is None or self._voice_model_id is not None) and self.client.health() and not self._stop.is_set():
                warm = Turn()
                with self._lock:
                    self._warmup = warm
                self.client.tts('OK', warm, max_tokens=64)
                # The first real audio turn pays a cold audio-input path. Warm
                # that path too, discarding the reply, while no conversation
                # exists yet. Failure here must never block the microphone.
                if not self._stop.is_set():
                    started = time.perf_counter()
                    try:
                        audio_warm = self._warm_audio_input()
                        self.diagnostics.event(
                            'audio_warmup', ok=not audio_warm.error,
                            error=audio_warm.error,
                            first_audio_s=audio_warm.ttft,
                            first_text_s=audio_warm.first_text,
                            duration_s=round(time.perf_counter() - started, 3),
                            max_tokens=8)
                    except Exception as exc:
                        self.diagnostics.event('audio_warmup_error', error=str(exc))
                        if self.warning is None:
                            self.warning = 'Audio warmup skipped: ' + str(exc)
                # Warm the text path, then drop the conversation socket.
                # llama.cpp keeps that socket as a processing task with 0
                # decoded tokens, and this machine has only one slot.
                self._warm_text_path()
            self._release_idle_model_slot()
            while not self._stop.is_set():
                try:
                    self._apply_device_requests()
                    self.mic.start()
                    self._last_capture_at = time.monotonic()
                    self._mic_warning = None
                    with self._lock:
                        self._cache_mic_identity()
                    self.error = None
                    self.status = 'listening'
                    self.diagnostics.event('mic_ready', device=self.mic.device, native_rate=getattr(self.mic, 'native_rate', None), gain=getattr(self.mic, 'gain', None), latency_s=getattr(self.mic, 'latency_s', None))
                    self._loop()
                    break
                except Exception as exc:
                    self.diagnostics.event('mic_error', error=str(exc), device=self.mic.device)
                    self.error = 'Microphone unavailable: ' + str(exc)
                    self.status = 'error'
                    self._stop.wait(1)
        except Exception as exc:
            self.error = 'Audio startup failed: ' + str(exc)
            self.status = 'error'

    def _close_player(self):
        """Release the output stream on shutdown, not just abort playback."""
        if getattr(self, '_player_closed', False):
            return
        self._player_closed = True
        player = self.player
        close = getattr(player, 'close', None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                self.diagnostics.event('player_close_error', error=str(exc))
            return
        stop = getattr(player, 'stop', None)
        if callable(stop):
            try:
                stop()
            except Exception as exc:
                self.diagnostics.event('player_close_error', error=str(exc))
        stream = getattr(player, '_stream', None)
        if stream is not None:
            try:
                stream.close()
            except Exception as exc:
                self.diagnostics.event('player_close_error', error=str(exc))
            try:
                player._stream = None
            except Exception:
                pass

    def close(self):
        if self._closing:
            return
        self._closing = True
        self._stop.set()
        with self._lock:
            warm = getattr(self, '_warmup', None)
            audio_warm = self._audio_warmup
            pending = list(self._pending_jobs.values())
            asr_turn = self._asr_turn
        self._cancel_cover_timers()
        for job in pending:
            try:
                job.turn.abort()
            except Exception:
                pass
        if asr_turn is not None:
            try:
                asr_turn.abort()
            except Exception:
                pass
        if warm is not None:
            warm.abort()
        if audio_warm is not None:
            audio_warm.abort()
        self.interrupt('shutdown')
        try:
            # Serialize with the watchdog and device-swap path so shutdown
            # cannot race them into reopening or replacing the input.
            try:
                with self._mic_reopen_lock:
                    self.mic.stop()
            except Exception as exc:
                self.diagnostics.event('mic_close_error', error=str(exc))
        finally:
            for thread in list(self._threads):
                if thread is not threading.current_thread():
                    thread.join(timeout=1)
            for voice_client in (self.client, self.asr_client):
                close_client = getattr(voice_client, 'close', None)
                if callable(close_client):
                    try:
                        close_client()
                    except Exception:
                        pass
            self._close_player()
            self.diagnostics.event('shutdown')
            self.diagnostics.close()
            with self._lock:
                if self._trace_handler:
                    self._trace_handler.close()
                    self._trace_handler = None

    def thermal_advice(self, snapshot=None):
        snap = snapshot if snapshot is not None else getattr(self, '_last_health_snapshot', None)
        if snap is not None:
            if isinstance(snap, dict) and 'gpu_temp_c' in snap and 'temp_c' not in snap:
                snap = dict(snap, temp_c=snap['gpu_temp_c'])
            return super().thermal_advice(snap)
        return super().thermal_advice()

    def interrupt(self, why='button', announce=True, arm_guard=True):
        with self._lock:
            job = self._active
            if job is not None:
                self.diagnostics.event('interrupt', turn_id=job.id, reason=why, played_s=round(job.played_samples/24000, 3))
                if (self._local_context_recovery and not self.agent and not job.test and job.wav
                        and getattr(self.client, 'supports_context_recovery', False)):
                    self._local_recovery_wav = job.wav
                    self._local_recovery_reply = job.turn.text.strip()[:600]
                self._remember_agent_input(job)
                self._remember_agent_reply(job, interrupted=True)
                job.turn.abort()
                self._active = None
                # Backend cannot truncate its KV to the played prefix.
                self.first = True
            self._agent_phase = None
            self._drop_barge()
            self._cancel_cover_timers()
            self.player.stop()
            # Player.stop() is a playback boundary even if the queue was
            # already empty; the device may still be emitting buffered audio.
            # A new user turn that pre-empts the old reply is not a boundary:
            # the caller already owns fresh microphone audio.
            if arm_guard:
                self._arm_half_guard()
            if job is not None:
                self._discard_reply_capture()
            if hasattr(self.player, 'set_gain'):
                self.player.set_gain(1.0)
            self.front.clear_playback()
            self.floor.reset()
            if self.eot is not None:
                self.eot.reset()
            if announce:
                self.interrupted_at = time.time()
            if self.status not in ('starting', 'error', 'recording'):
                self.status = 'listening'

    _interrupt = interrupt

    def reset(self):
        with self._lock:
            self.interrupt('reset', announce=False)
            clear_fn = getattr(self.client, "clear_rolling_context", None)
            if callable(clear_fn):
                clear_fn()
            self._epoch += 1
            self.first = True
            self._messages.clear()
            self._local_recovery_wav = b''
            self._local_recovery_reply = ''
            if self.jarvis is not None:
                self.jarvis.reset()
            self._agent_history.clear()
            self._agent_sources.clear()
            self._agent_notes.clear()
            self._agent_search_warning = None
            if self.agent and hasattr(self.agent, 'reset'):
                self.agent.reset()
            self.transcript_revision += 1
            self._capture_reset.set()
            self.mic.drain()
            self._context_turns = 0
            self.context_note = None
            self._arm_half_guard()
            self.heard_at = self.gen_start = self.first_audio_at = None
            self.error = None
            self.status = 'listening'

    def state(self):
        health = self._system_health_snapshot()
        system_health = health
        with self._lock:
            now = time.time()
            budget = float(np.median(self._latencies)) if self._latencies else .8
            partial = (self._active.turn.text[-1500:] if self._active is not None and
                       (not self.agent or self._active.test or self._active.agent_input) else '')
            eta = None
            if self._active is not None and self.heard_at:
                eta = 0 if self.first_audio_at else max(0, round((budget - (now - self.heard_at)) * 1000))
            phase = 'hearing' if self.status == 'recording' else self.status
            playing = bool(getattr(self.player, 'playing', False))
            if self.interrupted_at and now - self.interrupted_at < .6:
                phase = 'interrupted'
            tools = ([t['function']['name'] for t in self.agent.available_tools()]
                     if self.agent and hasattr(self.agent, 'available_tools') else [])
            latest_trace = None
            capture_age = self._capture_age_s()
            echo = self._echo_metrics()
            tts = self._tts_diagnostics()
            output_format = getattr(self.player, '_stream_format', None)
            mic_identity = self._mic_identity or {}
            if self._traces:
                last = self._traces[-1]
                at = last.get('agent_trace') or {}
                latest_trace = dict(
                    turn_id=last.get('turn_id'),
                    status=last.get('status'),
                    asr_s=last.get('asr_s'),
                    agent_s=last.get('agent_s'),
                    tts_first_audio_s=last.get('tts_first_audio_s'),
                    played_audio_s=last.get('played_audio_s'),
                    tools_used=[tc.get('tool') for tc in at.get('tool_calls', [])],
                    checks=last.get('checks'),
                )
            return dict(status=self.status, phase=phase, mic_on=self.mic_on,
                        end_silence_ms=(getattr(self.eot, 'timeout_ms', None) if self.eot is not None else (getattr(self.front, 'end_chunks', 0) * 32 or None)),                        agent_mode=bool(self.agent), agent_phase=self._agent_phase,
                        jarvis_mode=bool(self.jarvis_mode),
                        jarvis_ready=bool(self.jarvis_mode
                                          and self._jarvis_ready.is_set()),
                        jarvis_engine=self._jarvis_engine,
                        jarvis_voice=self._jarvis_voice,
                        jarvis_error=self.jarvis_error,
                        jarvis_prompt_stats=dict(getattr(self.jarvis, 'last_prompt_stats', {}) or {}),
                        jarvis_tools_enabled=bool(self._jarvis_tools_active()),
                        jarvis_tools=(['get_time', 'get_weather', 'system_status',
                                       'remember', 'recall']
                                      if self._jarvis_tools_active() else []),
                        speaker_label=self._speaker_label,
                        thinker_label=self._thinker_label,
                        thinker_note=self._thinker_note,
                        harder_answer_label=self._harder_answer_label(),
                        underneath_configured=self._underneath_ready(),
                        agent_provider=getattr(self.agent, 'label', None),
                        agent_model=getattr(self.agent, 'model', None),
                        agent_persona=getattr(self.agent, 'persona', None),
                        agent_tools=tools,
                        voice_params=dict(self._voice_params),
                        voice_variant_enabled=self.variant_config is not None,
                        voice_variant=self._voice_variant if self._voice_model_id else None,
                        voice_model_id=self._voice_model_id,
                        voice_variant_error=self._voice_variant_error,
                        search_enabled=bool(self.agent and self.agent.search_enabled),
                        search_provider=getattr(self.agent, 'search_provider', None),
                        agent_sources=[dict(source) for source in self._agent_sources],
                        agent_notes=list(self._agent_notes),
                        trace_count=len(self._traces),
                        trace_file=self.trace_path.name if self.trace_path is not None else None,
                        last_trace=latest_trace,
                        active_turn=self._active is not None,
                        pending_turns=len(self._pending_jobs),
                        playback_active=playing,
                        archive_pending=len(self._archive_pending),
                        archive_session=str(self.session_archive.folder) if self.session_archive is not None else None,
                        archive_sealed=self._archive_sealed(),
                        archive_error=self.archive_error,
                        recording_safe=not self.mic_on and self._active is None and not self._pending_jobs and not playing and not self._archive_pending and not self.archive_error,
                        mic=self.mic_name(), mic_index=self.mic_index(), mics=list(self._mics),
                        mic_devices=[dict(device) for device in self._mic_devices],
                        mic_identity=dict(self._mic_identity) if self._mic_identity is not None else None,
                        mic_host_api=mic_identity.get('host_api'),
                        mic_channel=getattr(self.mic, 'fixed_channel', None),
                        mic_gain=getattr(self.mic, 'gain', None),
                        mic_effective_gain=getattr(self.mic, 'effective_gain', None),
                        mic_capture_rate=(mic_identity.get('capture_samplerate')
                                          or getattr(self.mic, 'native_rate', None)),
                        mic_capture_channels=(mic_identity.get('capture_channels')
                                              or getattr(self.mic, 'native_ch', None)),
                        output_device=getattr(self.player, 'device', None),
                        output_device_name=getattr(self.player, 'device_name', None),
                        output_rate=(output_format[1] if isinstance(output_format, tuple)
                                     else getattr(self.player, 'native_rate', None)),
                        output_channels=(output_format[2] if isinstance(output_format, tuple)
                                         else getattr(self.player, 'native_channels', None)),
                        output_latency_s=(getattr(self.player, 'stats', {}) or {}).get('latency_s'),
                        output_stream_format=(list(output_format)
                                              if isinstance(output_format, tuple) else None),
                        output_pending_device=getattr(self.player, '_pending_device', None),
                        last_speech_start_at=self.last_speech_start_at,
                        last_turn_submit_at=self.last_turn_submit_at,
                        last_playback_end_at=self.last_playback_end_at,
                        transcript_logging=bool(self.log_transcripts),
                        transcript_logging_warning=self.transcript_logging_warning,
                        tts_metrics=tts['metrics'], last_tts_warning=tts['warning'],
                        last_tts_fallback=tts['fallback'],
                        capture_errors=getattr(self.mic, 'capture_errors', 0),
                        mic_last_callback_age_s=(round(capture_age, 2)
                                                 if capture_age is not None else None),
                        mic_stalled=bool(self.mic_on and capture_age is not None
                                         and capture_age >= self.mic_stall_s),
                        server_ok=self._server_ok, level=self.front.level,
                        transcript=[m['text'] for m in self._messages if m['text']],
                        messages=[{'id': m['id'], 'text': m['text'],
                                   'sources': [dict(source) for source in m.get('sources', [])]}
                                  for m in self._messages if m['text']],
                        transcript_revision=self.transcript_revision,
                        assistant_partial=partial, heard_at=self.heard_at,
                        gen_start=self.gen_start, first_audio_at=self.first_audio_at,
                        eta_first_audio_ms=eta, eta_budget_ms=round(budget * 1000),
                        interrupted_at=self.interrupted_at,
                        floor_state=self.floor.state, floor_mode=self.floor_mode,
                        duplex_mode=self.duplex_mode,
                        capture_hold=self.capture_thermal_action(),
                        capture_budget_s=self.capture_budget_s(),
                        duplex_guard=self._duplex_guard_snapshot(),
                        duplex_guard_remaining_ms=(
                            round(max(0.0, self._half_guard_until - time.monotonic()) * 1000, 1)
                            if self.duplex_mode == 'half' else 0.0),
                        duplex_tail_ms=self.echo_tail_ms,
                        duplex_warning=self.duplex_warning,
                        echo_metrics=echo,
                        full_duplex_reliable=(bool(echo.get('full_duplex_reliable'))
                                              if echo is not None else None),
                        context_turns=self._context_turns, context_limit=self._context_limit,
                        context_note=self.context_note,
                        echo_profile=self.echo_profile,
                        echo_tail_ms=getattr(self.front, 'echo_tail_samples', 0) / 16 or None,
                        echo_history_ms=getattr(self.front, 'echo_history_samples', 0) / 16 or None,
                        eot_enabled=self.eot is not None, eot_error=self.eot_error,
                        eot=self.eot.snapshot() if self.eot is not None else None,
                        last_ttft=self.last_ttft, last_audio_s=self.last_audio_s,
                        last_turn_s=self.last_turn_s, last_play_s=self.last_play_s, turns=self.turns,
                        error=self.error, warning='; '.join(w for w in [self.warning, self._mic_warning, self._front_warning, self.archive_error, self.eot_error, self._agent_search_warning, self.jarvis_error, self.duplex_warning, getattr(self.agent, 'configuration_error', None)] if w) or None,
                        system_health=health,
                        thermal_governor=self.thermal_advice(system_health),
                        profile=self.config.profile,
                        audio_diagnostics=dict(
                            residual_rejections=getattr(self.front, 'residual_rejections', 0),
                            input_gain=getattr(self.mic, 'effective_gain', None),
                            echo_score=getattr(self.front, 'echo_score', None),
                            erle_db=(echo.get('erle_db') if echo is not None else None),
                            far_rms=(echo.get('far_rms') if echo is not None else None),
                            near_rms=(echo.get('near_rms') if echo is not None else None),
                            clean_rms=(echo.get('clean_rms') if echo is not None else None),
                            residual_level=(echo.get('residual_level') if echo is not None else None),
                            residual_ratio=(echo.get('residual_ratio') if echo is not None else None),
                            echo_delay_ms=(echo.get('delay_ms') if echo is not None else None),
                            aec_enabled=(echo.get('aec_enabled') if echo is not None else None),
                            full_duplex_reliable=(echo.get('full_duplex_reliable') if echo is not None else None),
                            input_latency_s=getattr(self.mic, 'latency_s', None),
                            input_drops=getattr(self.mic, 'dropped_blocks', 0),
                            clipped_fraction=getattr(self.mic, 'clipped_fraction', 0),
                            pre_gain_clipped_fraction=getattr(self.mic, 'pre_gain_clipped_fraction', None),
                            post_gain_clipped_fraction=getattr(self.mic, 'post_gain_clipped_fraction', None),
                            tts=tts,
                            playback=getattr(self.player, 'stats', {})))



def main(variant_config=None):
    asr_url = os.getenv('LOCALVOICE_ASR_SERVER')
    from pathlib import Path
    log_path = Path(__file__).resolve().parents[1] / 'outputs' / 'logs' / 'app.jsonl'
    trace_path = Path(__file__).resolve().parents[1] / 'outputs' / 'logs' / 'traces.jsonl'
    archive_path = os.getenv('LOCALVOICE_RECORD_SESSION')
    archive = None
    if archive_path:
        from session_archive import SessionArchive
        archive = SessionArchive(Path(archive_path))
        archive.write_provenance(dict(
            source_files_sha256=source_fingerprint(),
            backend=provenance_backend_url(),
            scope='App source and endpoint; native build/model identity must come from the experiment protocol.'))
    agent = None
    agent_mode = os.getenv('LOCALVOICE_AGENT', '').strip().lower()
    if agent_mode in ('opencode', 'opencode-go', 'opencode-zen'):
        from agent import AgentClient
        provider = 'zen' if agent_mode == 'opencode-zen' else 'go'
        key_name = 'OPENCODE_ZEN_API_KEY' if provider == 'zen' else 'OPENCODE_GO_API_KEY'
        search_key = os.getenv('BRAVE_SEARCH_API_KEY')
        search_provider = os.getenv('LOCALVOICE_SEARCH', '').strip().lower() or ('brave' if search_key else 'ddg')
        agent = AgentClient(os.getenv(key_name), provider=provider,
                            model=os.getenv('LOCALVOICE_AGENT_MODEL', '').strip() or 'kimi-k3',
                            search_key=search_key,
                            search_provider=search_provider,
                            local_tools=True,
                            memory_path=trace_path.parent / 'agent_memory.json')
    elif agent_mode:
        raise ValueError('LOCALVOICE_AGENT must be opencode-go or opencode-zen')
    underneath = build_underneath_client(
        memory_path=trace_path.parent / 'underneath_memory.json')
    backend = os.getenv('LOCALVOICE_BACKEND', 'lfm3').strip().lower()
    transport = os.getenv('LOCALVOICE_TRANSPORT', 'http').strip().lower()
    client, asr_client = create_voice_clients(backend, transport, asr_url, agent is not None, variant_config)
    log_transcripts = os.getenv('LOCALVOICE_LOG_TRANSCRIPTS', '0').strip().lower() in (
        '1', 'true', 'yes', 'on')
    start_muted = os.getenv('LOCALVOICE_START_MUTED', '1').strip().lower() in ('1', 'true', 'yes', 'on')
    assistant = Assistant(client=client, asr_client=asr_client,
                          diagnostics=Diagnostics(log_path, redact=not log_transcripts),
                          start_muted=start_muted, session_archive=archive, agent=agent,
                          underneath=underneath, trace_path=trace_path, variant_config=variant_config)
    server = ThreadingHTTPServer(('127.0.0.1', UI_PORT), Handler)
    server.assistant = assistant
    from self_improve import SelfImprover
    server.improver = SelfImprover(Path(__file__).resolve().parents[1])
    assistant.start()
    print(f'Turnwave on http://localhost:{UI_PORT}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # Stop accepting requests before the app releases playback/devices.
        server.server_close()
        assistant.close()



if __name__ == '__main__':
    from contextlib import ExitStack
    from backend_session import backend_session
    variant_config = configured_voice_variants()
    with ExitStack() as sessions:
        for endpoint in sorted(voice_context_endpoints(variant_config)):
            sessions.enter_context(backend_session(endpoint))
        main(variant_config=variant_config)
