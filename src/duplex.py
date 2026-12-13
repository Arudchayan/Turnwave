"""Thread-safe echo cancellation and speech endpointing.

The reference is actual device-bound playback, resampled to 16 kHz. All timing
inside the detector uses audio time so offline and real-time tests agree.

The standard profile keeps a 300 ms echo tail. ``echo_tail_ms=1500`` is an
explicit long/reverberant profile; in the shipped half-duplex mode the app
gates capture while TTS is audible, so that 1500 ms tail is handled by the
app's playback guard rather than allowing EOT to run on self-echo. Use
``echo_tail_ms``/``guard_tail_ms()`` (or the class constants) instead of
reading samples directly. Full-duplex use requires ``echo_metrics()`` to report
``full_duplex_reliable``: a live AEC, enough measured ERLE frames, at least
~15 dB, and low residual energy. Raw render correlation stays the onset veto;
a speaker that is still audible at the microphone is what the canceller removes.
"""
import collections
import os
import threading
import numpy as np

try:
    from echo_filter import ReferenceEchoFilter
except ImportError:
    try:
        from .echo_filter import ReferenceEchoFilter
    except ImportError:
        from src.echo_filter import ReferenceEchoFilter

try:
    from pywebrtc_audio import AudioProcessor
except ImportError:
    AudioProcessor = None

F_AEC = 160
F_VAD = 512

# Acoustic echo tails are separate from the end-silence/EOT cap. The measured
# standard tail is 300 ms, which is the default for full-duplex AEC operation.
# The shipped half-duplex guard must also cover the device/acoustic tail while
# capture is discarded, so it uses a longer, fixed guard value.
STANDARD_ECHO_TAIL_MS = 300
HALF_DUPLEX_ECHO_TAIL_MS = 1500
MAX_ECHO_TAIL_MS = 3000

# A single high ERLE reading is not evidence that the echo path is stable.
# Full duplex requires a live AEC, a minimum number of measured VAD frames,
# and low residual energy (absolute and relative to the reference).
# FULL_DUPLEX_MAX_ECHO_SCORE is the raw-correlation onset/downgrade gate.
# It is not part of full_duplex_reliable: the raw microphone still matches
# playback when the canceller is doing its job.
FULL_DUPLEX_MIN_ERLE_DB = 15.0
FULL_DUPLEX_MIN_ERLE_SAMPLES = 12
FULL_DUPLEX_MAX_RESIDUAL_LEVEL = 0.01
FULL_DUPLEX_MAX_RESIDUAL_RATIO = 0.25
FULL_DUPLEX_MAX_ECHO_SCORE = 0.5

# The frontend endpoint and EOT cap must never run past 2000 ms. The app
# accepts the legacy 2200 ms pause preset and clamps it before calling here.
PAUSE_MIN_MS = 320
END_SILENCE_MAX_MS = 2000


class DuplexFrontend:
    standard_echo_tail_ms = STANDARD_ECHO_TAIL_MS
    half_duplex_tail_ms = HALF_DUPLEX_ECHO_TAIL_MS

    def __init__(self, stream_delay_ms=40, vad_thresh=0.5, start_chunks=3,
                 end_silence_ms=480, aec=True, holdoff_s=0.35, residual_floor=.005,
                 onset_window_chunks=None, echo_tail_ms=STANDARD_ECHO_TAIL_MS,
                 echo_history_ms=750, spectral_filter=None):
        self.vad_thresh = vad_thresh
        self.start_chunks = int(start_chunks)
        if self.start_chunks < 1:
            raise ValueError('Speech confirmation needs at least one frame')
        self.onset_window_chunks = self.start_chunks + 2 if onset_window_chunks is None else int(onset_window_chunks)
        if self.onset_window_chunks < self.start_chunks:
            raise ValueError('Confirmation window is smaller than the required evidence')
        self._onset_mask = (1 << self.onset_window_chunks) - 1
        self._onset_bits = 0
        self.end_chunks = max(1, round(end_silence_ms / 32))
        self.holdoff_s = holdoff_s
        self.residual_floor = max(0.0, float(residual_floor))
        if not 0 <= echo_tail_ms <= MAX_ECHO_TAIL_MS or not 100 <= echo_history_ms <= 3000:
            raise ValueError('Echo tail and history must be within supported bounds')
        self.echo_tail_samples = round(echo_tail_ms * 16)
        self.echo_history_samples = round(echo_history_ms * 16)
        self._lock = threading.RLock()
        self._sample_clock = 0
        self._play_t0 = -1e9
        self._far_active = False
        self._since_far = 16000
        self.aec_error = None
        self.aec = None
        self._aec_enabled = bool(aec)
        self.stream_delay_ms = max(0, min(500, int(stream_delay_ms)))
        if spectral_filter is None:
            spectral_filter = os.environ.get("LOCALVOICE_SPECTRAL_ECHO_FILTER", "").strip().lower() in ("1", "true", "yes", "on")
        self._spectral_filter_enabled = bool(spectral_filter)
        self.spectral_filter = ReferenceEchoFilter(frame_size=F_VAD) if self._spectral_filter_enabled else None
        self.residual_level = 0.0
        self.erle_db = 0.0
        self._erle_history = collections.deque(maxlen=50)
        if self._aec_enabled:
            self._create_aec()
        self._mic_buf = np.zeros(0, np.float32)
        self._far_buf = np.zeros(0, np.float32)
        self._far_history = np.zeros(0, np.float32)
        self._near_history = np.zeros(0, np.float32)
        self._clean_history = np.zeros(0, np.float32)
        self.echo_score = 0.0
        self._vad_buf = np.zeros(0, np.float32)
        self._raw_vad_buf = np.zeros(0, np.float32)
        self._far_vad_buf = np.zeros(0, np.float32)
        self.residual_rejections = 0
        self._model = None
        self.speaking = False
        self.hot = False
        self._hot = self._quiet = 0
        self.probability = 0.0
        self.level = 0.0
        self.quiet_ms = 0.0
        # Speech evidence already inside the confirmation window when the
        # onset fires. A downstream policy must count this, not only the
        # blocks that arrive after the callback.
        self.onset_speech_ms = 0.0
        self.speech_evidence_ms = 0.0

    @property
    def echo_tail_ms(self):
        """Configured acoustic echo tail in milliseconds (standard: 300)."""
        return self.echo_tail_samples / 16.0

    def guard_tail_ms(self, half_duplex=True):
        """Acoustic tail a playback/capture guard should hold.

        Full duplex uses the measured echo tail from this frontend. Half duplex
        additionally discards capture while the endpoint's device buffer drains,
        so it uses the fixed 1500 ms guard. Apps should prefer this method over
        reading ``echo_tail_samples`` directly.
        """
        return HALF_DUPLEX_ECHO_TAIL_MS if half_duplex else self.echo_tail_ms

    def _create_aec(self):
        """Create the configured AEC instance and report whether it is live."""
        self.aec = None
        if not self._aec_enabled:
            self.aec_error = None
            return False
        if AudioProcessor is None:
            self.aec_error = 'Echo cancellation unavailable; use headphones.'
            return False
        try:
            aec = AudioProcessor(sample_rate=16000, num_channels=1,
                                 echo_cancellation=True, noise_suppression=False)
            aec.stream_delay_ms = self.stream_delay_ms
        except Exception as exc:
            self.aec_error = str(exc)
            return False
        self.aec = aec
        self.aec_error = None
        return True

    def reset_aec(self, enabled=None):
        """Recreate AEC after a microphone/device or routing change.

        Old filter state and correlation history describe the previous
        endpoint, so keeping them would mix two acoustic paths. Returns True
        when a live AEC instance is installed. ``enabled`` can be used by the
        app to explicitly disable AEC on a device that cannot support it.
        """
        with self._lock:
            if enabled is not None:
                self._aec_enabled = bool(enabled)
            old, self.aec = self.aec, None
            release = getattr(old, 'close', None)
            if callable(release):
                try:
                    release()
                except Exception:
                    pass
            self._far_buf = np.zeros(0, np.float32)
            self._far_history = np.zeros(0, np.float32)
            self._near_history = np.zeros(0, np.float32)
            self._clean_history = np.zeros(0, np.float32)
            self._mic_buf = np.zeros(0, np.float32)
            self._vad_buf = np.zeros(0, np.float32)
            self._raw_vad_buf = np.zeros(0, np.float32)
            self._far_vad_buf = np.zeros(0, np.float32)
            self._far_active = False
            self._since_far = 16000
            self._play_t0 = -1e9
            self._sample_clock = 0
            self._onset_bits = 0
            self._hot = self._quiet = 0
            self.speaking = False
            self.hot = False
            self.quiet_ms = 0.0
            self.onset_speech_ms = 0.0
            self.speech_evidence_ms = 0.0
            self.echo_score = 0.0
            self.residual_rejections = 0
            self.residual_level = 0.0
            self.erle_db = 0.0
            self.probability = 0.0
            self.level = 0.0
            self.aec_error = None
            self._erle_history.clear()
            if self._model is not None:
                self._model.reset_states()
            if self.spectral_filter is not None:
                self.spectral_filter.reset()
            return self._create_aec()

    def echo_metrics(self):
        """Snapshot echo-path observability for diagnostics and gating.

        ``erle_db`` is the recent measured reduction from raw microphone echo
        to post-AEC residual while playback is active. It is not an acoustic
        guarantee: double talk and a silent far end reduce/zero it. Full-duplex
        operation therefore requires a live AEC, a minimum number of measured
        frames, and low absolute/relative residual energy. Raw render
        correlation is reported for the onset veto and is not one of those
        conditions: a cancelled speaker is still present in the microphone.
        """
        with self._lock:
            far = self._far_history[-1600:]
            near = self._near_history[-1600:]
            clean = self._clean_history[-1600:]
            def rms(values):
                return float(np.sqrt(np.mean(values ** 2))) if len(values) else 0.0
            far_rms = rms(far)
            near_rms = rms(near)
            clean_rms = rms(clean)
            erle = (float(np.mean(self._erle_history))
                    if self._erle_history else 0.0)
            erle_samples = len(self._erle_history)
            residual_ratio = clean_rms / max(far_rms, 1e-9)
            echo_score = float(self.echo_score)
            reliable = bool(
                self.aec is not None
                and self.aec_error is None
                and erle_samples >= FULL_DUPLEX_MIN_ERLE_SAMPLES
                and erle >= FULL_DUPLEX_MIN_ERLE_DB
                and far_rms > 0.0
                and clean_rms <= FULL_DUPLEX_MAX_RESIDUAL_LEVEL
                and residual_ratio <= FULL_DUPLEX_MAX_RESIDUAL_RATIO)
            return dict(
                erle_db=round(erle, 2),
                erle_samples=erle_samples,
                min_erle_samples=FULL_DUPLEX_MIN_ERLE_SAMPLES,
                echo_score=round(echo_score, 4),
                far_rms=round(far_rms, 6),
                near_rms=round(near_rms, 6),
                clean_rms=round(clean_rms, 6),
                residual_level=round(clean_rms, 6),
                residual_ratio=round(residual_ratio, 6),
                delay_ms=int(self.stream_delay_ms),
                aec=bool(self.aec is not None),
                aec_enabled=bool(self._aec_enabled),
                aec_error=self.aec_error,
                full_duplex_reliable=reliable,
                spectral_filter_enabled=bool(self._spectral_filter_enabled),
                spectral_suppression_db=round(self.spectral_filter.last_suppression_db, 2) if self.spectral_filter is not None else 0.0,
            )

    def calibrating(self):
        """True while playback is measuring ERLE and evidence is insufficient.

        Capture must stay usable before any far path exists: a voice-only
        startup would otherwise be suppressed forever, because ERLE samples
        can only accumulate while a reply is playing. Once playback starts,
        turn decisions are muted until the minimum evidence exists.
        """
        with self._lock:
            return (self.aec is not None and self._far_active
                    and len(self._erle_history) < FULL_DUPLEX_MIN_ERLE_SAMPLES)

    def warmup(self):
        with self._lock:
            self._vad_model()
            self._prob(np.zeros(512, np.float32))
            self.reset()

    def set_end_silence(self, milliseconds):
        """Change the end-of-turn wait between utterances, in 32 ms frames.

        The endpoint is capped at 2000 ms to match the completion policy.
        Callers that need the legacy 2200 ms preset must clamp it first; the
        app does that before invoking this method.
        """
        if (isinstance(milliseconds, bool)
                or not isinstance(milliseconds, int)
                or not PAUSE_MIN_MS <= milliseconds <= END_SILENCE_MAX_MS):
            raise ValueError('Pause must be between 320 and 2000 milliseconds')
        with self._lock:
            if self.speaking:
                raise RuntimeError('Finish speaking before changing the pause')
            self.end_chunks = max(1, round(milliseconds / 32))
            return self.end_chunks * 32

    def _vad_model(self):
        if self._model is None:
            from silero_vad import load_silero_vad
            self._model = load_silero_vad(onnx=True)
        return self._model

    def push_far(self, samples, rate=16000):
        """Append actual playback samples; caller specifies their sample rate."""
        audio = np.asarray(samples, dtype=np.float32).ravel()
        if not len(audio):
            return
        if rate != 16000:
            positions = np.arange(round(len(audio) * 16000 / rate)) * rate / 16000
            audio = np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)
        with self._lock:
            active = float(np.sqrt(np.mean(audio ** 2))) >= 0.005
            if active and not self._far_active:
                self._play_t0 = self._sample_clock / 16000
            self._far_active = self._far_active or active
            self._since_far = 0
            self._far_buf = np.concatenate((self._far_buf, audio))[-8000:]

    def _echo_similarity(self):
        # Before AEC has converged, the speaker can still sound like speech.
        # Match raw mic against recent render history across unknown device /
        # room delays. Averaging to 4 kHz makes this inexpensive and robust to
        # sub-frame scheduling. Double talk lowers the normalized correlation.
        if len(self._near_history) < 1600 or len(self._far_history) < 1600:
            return 0.0
        near = self._near_history[-1600:].reshape(-1, 4).mean(axis=1)
        nfar = len(self._far_history) // 4 * 4
        far = self._far_history[-nfar:].reshape(-1, 4).mean(axis=1)
        near = near - near.mean()
        near_energy = float(np.dot(near, near))
        if near_energy < 1e-8:
            return 0.0
        n = len(near)
        sums = np.concatenate(([0.0], np.cumsum(far, dtype=np.float64)))
        squares = np.concatenate(([0.0], np.cumsum(far * far, dtype=np.float64)))
        energy = squares[n:] - squares[:-n] - (sums[n:] - sums[:-n]) ** 2 / n
        dots = np.correlate(far, near, mode='valid')
        scores = np.abs(dots) / np.sqrt(np.maximum(energy * near_energy, 1e-12))
        return min(1.0, float(np.max(scores)))

    def set_delay(self, milliseconds):
        with self._lock:
            self.stream_delay_ms = max(0, min(500, int(milliseconds)))
            if self.aec is not None:
                self.aec.stream_delay_ms = self.stream_delay_ms

    def clear_playback(self):
        with self._lock:
            # Drop queued, unplayed reference, but keep AEC running with zero
            # render for the delayed acoustic tail. Bypassing immediately on
            # interrupt leaks the old reply into the user's replacement clip.
            self._far_buf = np.zeros(0, np.float32)
            if self._far_active:
                self._since_far = 0

    def clear_tail(self):
        """End the acoustic tail and invalidate stale ERLE evidence.

        Half duplex skips ``update()`` while the guard is active, so the
        normal far-path expiry never runs. After the guard, keeping
        ``_far_active`` or old ERLE samples would process the first user
        audio as if a reply were still rendering.
        """
        with self._lock:
            self._far_buf = np.zeros(0, np.float32)
            self._far_active = False
            self._since_far = self.echo_tail_samples
            self._erle_history.clear()
            self.erle_db = 0.0
            self.echo_score = 0.0
            if self.spectral_filter is not None:
                self.spectral_filter.reset()

    def reset(self):
        with self._lock:
            # Discard partial speech decisions without creating a gap in the
            # acoustic timeline. AEC keeps its state and sub-10 ms mic frame.
            self._advance_history(self._raw_vad_buf, self._far_vad_buf, self._vad_buf)
            self.speaking = False
            self.hot = False
            self._hot = self._quiet = 0
            self.quiet_ms = 0.0
            self._onset_bits = 0
            self.onset_speech_ms = 0.0
            self.speech_evidence_ms = 0.0
            self._vad_buf = np.zeros(0, np.float32)
            self._raw_vad_buf = np.zeros(0, np.float32)
            self._far_vad_buf = np.zeros(0, np.float32)
            if self.spectral_filter is not None:
                self.spectral_filter.reset()
            if self._model is not None:
                self._model.reset_states()

    def _advance_history(self, raw, far, clean):
        self._near_history = np.concatenate((self._near_history, raw))[-1600:]
        self._far_history = np.concatenate((self._far_history, far))[-self.echo_history_samples:]
        self._clean_history = np.concatenate((self._clean_history, clean))[-1600:]
        self._sample_clock += len(raw)

    def _prob(self, chunk):
        import torch
        with torch.no_grad():
            probability = self._vad_model()(torch.from_numpy(chunk[None, :]), 16000)
        return float(probability.detach().cpu().numpy().ravel()[0])

    def update(self, samples):
        with self._lock:
            return self._update(samples)

    def _update(self, samples):
        incoming = np.asarray(samples, dtype=np.float32).ravel()
        self._mic_buf = np.concatenate((self._mic_buf, incoming))
        out = []
        raw_out = []
        far_out = []
        while len(self._mic_buf) >= F_AEC:
            near, self._mic_buf = self._mic_buf[:F_AEC], self._mic_buf[F_AEC:]
            raw_out.append(near.copy())
            far = np.zeros(F_AEC, np.float32)
            count = min(F_AEC, len(self._far_buf))
            far[:count] = self._far_buf[:count]
            self._far_buf = self._far_buf[count:]
            far_out.append(far)
            if self.aec is not None and (self._far_active or np.sqrt(np.mean(far ** 2)) >= 0.005):
                try:
                    near = np.asarray(self.aec.process(near, far)).ravel().astype(np.float32)
                except Exception as exc:
                    self.aec_error = str(exc)
            out.append(near)
        clean = np.concatenate(out) if out else np.zeros(0, np.float32)
        self._since_far += len(incoming)
        if self._since_far > self.echo_tail_samples and not len(self._far_buf):
            self._far_active = False
        self._vad_buf = np.concatenate((self._vad_buf, clean))
        raw_clean = np.concatenate(raw_out) if raw_out else np.zeros(0, np.float32)
        self._raw_vad_buf = np.concatenate((self._raw_vad_buf, raw_clean))
        self._far_vad_buf = np.concatenate((self._far_vad_buf, np.concatenate(far_out) if far_out else np.zeros(0, np.float32)))
        started = ended = False
        self.speech_evidence_ms = 0.0
        if len(clean):
            self.level = float(np.sqrt(np.mean(clean ** 2)))
        while len(self._vad_buf) >= F_VAD:
            chunk, self._vad_buf = self._vad_buf[:F_VAD], self._vad_buf[F_VAD:]
            raw_chunk, self._raw_vad_buf = self._raw_vad_buf[:F_VAD], self._raw_vad_buf[F_VAD:]
            far_chunk, self._far_vad_buf = self._far_vad_buf[:F_VAD], self._far_vad_buf[F_VAD:]
            if self.spectral_filter is not None and self._far_active:
                chunk = self.spectral_filter.process(chunk, far_chunk)
            # All correlation histories end at this exact VAD boundary,
            # including zero render during gaps. Queued AEC/VAD samples must
            # not enter an earlier decision just because input blocks vary.
            self._advance_history(raw_chunk, far_chunk, chunk)
            self.echo_score = self._echo_similarity() if self._far_active else 0.0
            raw_level = float(np.sqrt(np.mean(raw_chunk ** 2)))
            clean_level = float(np.sqrt(np.mean(chunk ** 2)))
            self.residual_level = clean_level
            if self.aec is not None and self._far_active and raw_level > 1e-5:
                # Measured near-end reduction while the render path is active.
                # Without a live filter there is no ERLE measurement, only
                # raw energy; do not record 0 dB frames as AEC evidence. Keep
                # the reduction bounded so a synthetic/zeroed residual is not
                # reported as infinite ERLE.
                reduction = 20.0 * np.log10(max(raw_level, 1e-9)
                                            / max(clean_level, 1e-9))
                self._erle_history.append(max(0.0, min(80.0, float(reduction))))
                self.erle_db = float(np.mean(self._erle_history))
            self.probability = self._prob(chunk)
            hot = self.probability >= self.vad_thresh
            # H3 quiet-room recording: AEC reduced 0.028 RMS echo to 0.001,
            # yet Silero called the residual speech. Only reject an onset
            # when BOTH strong AEC suppression and tiny residual energy agree.
            # Low-volume speech without that suppression remains eligible.
            if hot and not self.speaking and self._far_active:
                clean_rms = float(np.sqrt(np.mean(chunk ** 2)))
                raw_rms = float(np.sqrt(np.mean(raw_chunk ** 2)))
                if clean_rms < self.residual_floor and clean_rms < raw_rms * .2:
                    hot = False
                    self.residual_rejections += 1
            if not self.speaking and self._far_active and self.echo_score >= .6:
                hot = False
            self.hot = bool(hot)
            # Count complete hot VAD frames after onset, not the capture
            # block length or a stale last-frame state. The onset frame is
            # already included in onset_speech_ms.
            if hot and self.speaking:
                self.speech_evidence_ms += F_VAD * 1000.0 / 16000.0
            if not self.speaking:
                # Brief echo masking need not erase genuine speech evidence.
                # The default requires three eligible frames in five (160 ms).
                self._onset_bits = ((self._onset_bits << 1) | int(hot)) & self._onset_mask
                self._hot = self._onset_bits.bit_count()
                if hot and self._hot >= self.start_chunks:
                    if self._sample_clock / 16000 - self._play_t0 >= self.holdoff_s:
                        self.speaking = True
                        started = True
                        self._quiet = 0
                        self.onset_speech_ms = self._hot * F_VAD * 1000.0 / 16000.0
            else:
                self._quiet = 0 if hot else self._quiet + 1
                if self._quiet >= self.end_chunks:
                    self.speaking = False
                    ended = True
                    self._hot = 0
                    self._onset_bits = 0
            self.quiet_ms = self._quiet * F_VAD * 1000.0 / 16000.0
        return self.speaking, started, ended, clean
