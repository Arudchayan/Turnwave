"""Device and health management for Assistant."""
import math
import os
import queue
import sys
import threading
import time

from audio_io import Mic, list_input_devices
from duplex import FULL_DUPLEX_MAX_ECHO_SCORE, FULL_DUPLEX_MIN_ERLE_DB
import system_health
from turn_job import Job


def _app():
    return sys.modules.get('app')


def _mic_cls():
    mod = _app()
    return getattr(mod, 'Mic', Mic) if mod is not None else Mic


def _list_input_devices():
    mod = _app()
    fn = getattr(mod, 'list_input_devices', list_input_devices) if mod is not None else list_input_devices
    return fn()


def _system_health():
    mod = _app()
    return getattr(mod, 'system_health', system_health) if mod is not None else system_health


def _sleep(seconds):
    mod = _app()
    if mod is not None and hasattr(mod, 'time'):
        return getattr(mod.time, 'sleep', time.sleep)(seconds)
    return time.sleep(seconds)


def _job_cls():
    mod = _app()
    return getattr(mod, 'Job', Job) if mod is not None else Job


class AssistantDeviceMixin:
    """Methods for device enumeration, duplex monitoring, and system telemetry."""

    _last_health_snapshot = None
    _play_underrun_streak = 0

    @property
    def _play_prebuffer_ms(self):
        if '_custom_play_prebuffer_ms' in self.__dict__:
            return self._custom_play_prebuffer_ms
        return getattr(self, '_adaptive_prebuffer_ms', 300)

    @_play_prebuffer_ms.setter
    def _play_prebuffer_ms(self, value):
        self._custom_play_prebuffer_ms = value

    @property
    def _play_prebuffer_max_ms(self):
        if '_custom_play_prebuffer_max_ms' in self.__dict__:
            return self._custom_play_prebuffer_max_ms
        return getattr(self, '_prebuffer_max_ms', 800)

    @_play_prebuffer_max_ms.setter
    def _play_prebuffer_max_ms(self, value):
        self._custom_play_prebuffer_max_ms = value

    @property
    def _play_prebuffer_step_ms(self):
        if '_custom_play_prebuffer_step_ms' in self.__dict__:
            return self._custom_play_prebuffer_step_ms
        return getattr(self, '_prebuffer_grow_ms', 200)

    @_play_prebuffer_step_ms.setter
    def _play_prebuffer_step_ms(self, value):
        self._custom_play_prebuffer_step_ms = value

    def _capture_age_s(self):
        last = self._last_capture_at
        return None if last is None else max(0.0, time.monotonic() - last)

    def _capture_watchdog(self):
        """Warn and reopen the input if callbacks stop arriving.

        A dead or suspended microphone otherwise looks exactly like a silent
        room forever. The age is measured from the capture queue, which is the
        same block stream the loop consumes.
        """
        if (self._closing or not self.mic_on or self.status in ('starting', 'error')):
            return False
        age = self._capture_age_s()
        if age is None or age < self.mic_stall_s:
            return False
        if not self._mic_reopen_lock.acquire(blocking=False):
            return False
        try:
            if self._closing or not self.mic_on:
                return False
            mic = self.mic
            self.diagnostics.event(
                'mic_stall', age_s=round(age, 2),
                capture_errors=getattr(mic, 'capture_errors', 0),
                dropped_blocks=getattr(mic, 'dropped_blocks', 0))
            self._mic_warning = ('Microphone delivered no audio for %.1f s; reopening it.'
                                 % age)
            self.warning = self._mic_warning
            mic.stop()
            # close() may have started while the lock was held.
            if self._closing:
                return False
            mic.start()
            self._capture_reset.set()
            with self._lock:
                self.front.reset()
            self._last_capture_at = time.monotonic()
            return True
        except Exception as exc:
            self.error = 'Microphone reopen failed: ' + str(exc)
            self.status = 'error'
            self.diagnostics.event('mic_reopen_error', error=str(exc))
            return False
        finally:
            self._mic_reopen_lock.release()

    def _tts_diagnostics(self):
        client = self.client
        return dict(
            metrics=dict(getattr(client, 'tts_metrics', {}) or {}),
            warning=getattr(client, 'last_tts_warning', None),
            fallback=getattr(client, 'last_tts_fallback', None),
            text_only=bool(getattr(client, 'text_only', False)),
            seed=os.getenv('LOCALVOICE_TTS_SEED', '').strip() or None,
        )

    def _echo_metrics(self):
        hook = getattr(self.front, 'echo_metrics', None)
        if not callable(hook):
            return None
        try:
            metrics = hook()
        except Exception as exc:
            self.diagnostics.event('echo_metrics_error', error=str(exc))
            return None
        return dict(metrics) if isinstance(metrics, dict) else None

    def _check_duplex_reliability(self, metrics=None):
        """Downgrade an explicit full-duplex run when measured ERLE is too low.

        A verified far-active period stays in full duplex. Double talk lowers
        ERLE and raises the residual, and treating that as a failed canceller
        would drop the overlap before the floor can judge it. The next silent
        far end clears the verification so a later reply is measured again.
        """
        if self.duplex_mode != 'full':
            return
        metrics = metrics if metrics is not None else self._echo_metrics()
        if not metrics:
            return
        if not float(metrics.get('far_rms') or 0):
            self._duplex_verified = False
            return
        if metrics.get('full_duplex_reliable'):
            self._duplex_verified = True
            return
        if getattr(self, '_duplex_verified', False):
            if metrics.get('aec_error') or not metrics.get('aec', True):
                self._duplex_verified = False
            else:
                return
        minimum = int(metrics.get('min_erle_samples') or 12)
        samples = metrics.get('erle_samples')
        # An explicit sample count below the minimum means the gate is still
        # warming up. A metrics dict without a count is a direct unreliable
        # report and must still downgrade.
        if samples is not None and int(samples) < minimum:
            # The first far-active frames cannot have enough ERLE history.
            # Warm up instead of downgrading before a measurement exists.
            if not getattr(self, '_duplex_warmup_logged', False):
                self._duplex_warmup_logged = True
                self.diagnostics.event(
                    'duplex_warmup', reason='insufficient_erle_samples',
                    erle_samples=samples, min_erle_samples=minimum)
            return
        erle = float(metrics.get('erle_db') or 0)
        reason = 'low_erle'
        if not metrics.get('aec'):
            reason = 'no_aec'
        elif metrics.get('aec_error'):
            reason = 'aec_error'
        elif erle < FULL_DUPLEX_MIN_ERLE_DB:
            reason = 'low_erle'
        elif float(metrics.get('residual_level') or 0) > .01:
            reason = 'residual_level'
        elif float(metrics.get('residual_ratio') or 0) > .5:
            reason = 'residual_ratio'
        elif float(metrics.get('echo_score') or 0) > FULL_DUPLEX_MAX_ECHO_SCORE:
            reason = 'echo_score'
        self.duplex_mode = 'half'
        self.duplex_warning = (
            'Full duplex could not verify echo suppression (%s, ERLE %.1f dB, '
            '%s samples); switched to half duplex.'
            % (reason, erle, samples if samples is not None else 'unknown'))
        self.diagnostics.event('duplex_downgraded', reason=reason,
                               erle_db=erle, echo=metrics)

    def _full_duplex_calibrating(self):
        if self.duplex_mode != 'full':
            return False
        checker = getattr(self.front, 'calibrating', None)
        if not callable(checker):
            return False
        try:
            return bool(checker())
        except Exception:
            return False

    def _suppress_full_duplex_calibration(self):
        """Ignore capture decisions while full duplex measures ERLE.

        ``front.update`` still runs so the AEC/echo history and ERLE samples
        accumulate; only the turn-start/floor decisions are suppressed.
        """
        if not self._full_duplex_calibrating():
            self._duplex_calibrating_logged = False
            return False
        if not self._duplex_calibrating_logged:
            self._duplex_calibrating_logged = True
            self.diagnostics.event('duplex_calibrating')
        return True

    def _health_loop(self):
        while not self._stop.is_set():
            self._refresh_system_health()
            if self._active is None:
                self._server_ok = self.client.health()
            self._capture_watchdog()
            echo = self._echo_metrics()
            self._check_duplex_reliability(echo)
            if ((self._archive_fault_ops or self._archive_seal_failed)
                    and self._active is None and not self._pending_jobs):
                self.retry_archive()
            self.diagnostics.event('health', server_ok=self._server_ok, state=self.status, mic_drops=getattr(self.mic, 'dropped_blocks', 0), capture_errors=getattr(self.mic, 'capture_errors', 0), capture_age_s=(round(self._capture_age_s(), 2) if self._capture_age_s() is not None else None), clipped_fraction=getattr(self.mic, 'clipped_fraction', 0), residual_rejections=getattr(self.front, 'residual_rejections', 0), level=round(self.front.level, 5), echo=echo)
            self._stop.wait(5)

    def _refresh_system_health(self):
        """Kick one background telemetry sample and cache the latest carry."""
        try:
            sh = _system_health()
            refresh = getattr(sh, 'refresh', None)
            if callable(refresh):
                refresh(wait=False)
            cached = None
            read_cached = getattr(sh, 'cached', None)
            if callable(read_cached):
                cached = read_cached()
            if cached is None:
                cached = sh.snapshot(cache_only=True)
        except Exception as exc:
            cached = {'available': False, 'error': str(exc)}
        self._health_cache = dict(cached) if isinstance(cached, dict) else {}
        self._health_cache_at = time.monotonic()
        snap = dict(self._health_cache)
        self._last_health_snapshot = snap
        return snap

    def _system_health_snapshot(self):
        """Return cached telemetry plus window peaks; never probe hardware."""
        result = dict(getattr(self, '_health_cache', {}))
        try:
            metrics = _system_health().metrics()
        except Exception:
            metrics = None
        if isinstance(metrics, dict):
            for key in ('sampled_at', 'age_s', 'stale', 'pending',
                        'peak', 'mean'):
                if key in metrics:
                    result[key] = metrics[key]
        self._last_health_snapshot = result
        return result

    def _health_snapshot(self, force=False):
        """Return the current system health snapshot, updating the cached snapshot."""
        if force:
            snap = self._refresh_system_health()
        else:
            snap = self._system_health_snapshot()
        self._last_health_snapshot = snap
        return snap

    def thermal_advice(self, snapshot=None):
        if isinstance(snapshot, dict) and ('extra_prebuffer_ms' in snapshot or 'max_tokens_scale' in snapshot):
            return dict(snapshot)
        sh = getattr(_app(), 'system_health', system_health)
        return sh.thermal_governor_advice(
            snapshot if snapshot is not None else self._system_health_snapshot(),
            soft_c=getattr(self, 'thermal_soft_c', 80.0),
            backoff_c=getattr(self, 'thermal_backoff_c', 85.0),
            backoff_s=getattr(self, 'thermal_backoff_s', 2.0),
        )

    def _thermal_backoff(self):
        """Pause briefly before a turn when the cached GPU temperature is high.

        This is a bounded safety valve, not a normal latency path: it only
        triggers at or above LOCALVOICE_THERMAL_BACKOFF_C (default 85 C) and
        never waits longer than three seconds.
        """
        if self.thermal_backoff_s <= 0:
            return
        health = self._system_health_snapshot()
        if not isinstance(health, dict):
            return
        advice = self.thermal_advice(health)
        temp_val = advice.get('temp_c') if isinstance(advice, dict) else None
        if temp_val is None:
            temp_val = health.get('temp_c')
        try:
            temp = float(temp_val)
        except (TypeError, ValueError):
            return
        if temp < self.thermal_backoff_c:
            return
        self.diagnostics.event('thermal_backoff', temp_c=temp,
                               wait_s=self.thermal_backoff_s)
        _sleep(self.thermal_backoff_s)

    def _playback_prebuffer_ms(self, snap: dict | None = None) -> int:
        """Producer-aware opening cushion that grows after an underflow and scales with thermal pressure."""
        streak = int(getattr(self, '_play_underrun_streak', 0))
        max_ms = int(getattr(self, '_play_prebuffer_max_ms', getattr(self, '_prebuffer_max_ms', 800)))
        step_ms = int(getattr(self, '_play_prebuffer_step_ms', getattr(self, '_prebuffer_grow_ms', 200)))

        if hasattr(self, '_custom_play_prebuffer_ms'):
            base = int(self._play_prebuffer_ms)
            if streak > 0:
                base = min(max_ms, base + step_ms * streak)
        elif hasattr(self, '_adaptive_prebuffer_ms'):
            base = max(0, int(self._adaptive_prebuffer_ms))
            if base != 0:
                if getattr(self, 'agent', None) is not None or (hasattr(self, '_jarvis_tools_active') and self._jarvis_tools_active()):
                    base = max(350, base)
                else:
                    base = max(250, base)
                base = min(max_ms, base)
                if streak > 0:
                    base = min(max_ms, base + step_ms * streak)
        else:
            base = int(getattr(self, '_play_prebuffer_ms', 300))
            if streak > 0:
                base = min(max_ms, base + step_ms * streak)

        thermal_snap = snap if snap is not None else getattr(self, '_last_health_snapshot', None)
        if isinstance(thermal_snap, dict):
            advice = self.thermal_advice(thermal_snap)
            extra = int((advice.get("extra_prebuffer_ms", 0) if isinstance(advice, dict) else 0) or 0)
            if extra > 0:
                base = min(max_ms, base + extra)

        return int(base)

    def _thermal_max_tokens(self, base_tokens: int | None, snap: dict | None = None) -> int | None:
        """Scale maximum generation tokens based on thermal advice."""
        if base_tokens is None:
            return None
        try:
            tokens = int(base_tokens)
        except (TypeError, ValueError):
            return base_tokens
        if tokens <= 0:
            return base_tokens
        if tokens < 32:
            return tokens

        thermal_snap = snap if snap is not None else getattr(self, "_last_health_snapshot", None)
        try:
            advice = self.thermal_advice(thermal_snap)
        except Exception:
            advice = {}
        if not isinstance(advice, dict):
            advice = {}

        scale = float(advice.get("max_tokens_scale", 1.0) or 1.0)
        scaled = int(round(tokens * scale))
        return max(32, min(tokens, scaled))

    def _thermal_zone(self):
        """Warm/hot/critical only after this process has a temperature sample.

        A missing sample stays nominal. Tests and a cold start must not inherit
        another process's GPU reading, and the capture loop must not query
        nvidia-smi on every audio block.
        """
        now = time.monotonic()
        snap = getattr(self, '_last_health_snapshot', None)
        temp_key = snap.get('temp_c') if isinstance(snap, dict) else None
        if (now - float(getattr(self, '_thermal_zone_at', 0.0) or 0.0) < 1.0
                and getattr(self, '_thermal_zone_key', None) == temp_key):
            cached = getattr(self, '_thermal_zone_cached', None)
            if cached in ('nominal', 'warm', 'hot', 'critical'):
                return cached
        zone = 'nominal'
        if isinstance(snap, dict) and snap.get('temp_c') is not None:
            try:
                advice = self.thermal_advice(snap)
            except Exception:
                advice = {}
            if isinstance(advice, dict):
                candidate = str(advice.get('zone') or 'nominal')
                if candidate in ('nominal', 'warm', 'hot', 'critical'):
                    zone = candidate
        self._thermal_zone_cached = zone
        self._thermal_zone_key = temp_key
        self._thermal_zone_at = now
        return zone

    def capture_budget_s(self):
        """Shorten a duplex capture when the GPU is warm or hot."""
        return {'nominal': 20.0, 'warm': 8.0, 'hot': 4.0, 'critical': 0.0}[self._thermal_zone()]

    def capture_thermal_action(self):
        """Pause capture when critical, and stop listening over playback when hot."""
        zone = self._thermal_zone()
        if zone == 'critical':
            return 'pause'
        if zone == 'hot':
            return 'downgrade'
        return 'allow'

    def _burst_tokens(self, base_tokens):
        """Cap one generation burst from a real temperature sample."""
        try:
            base = int(base_tokens)
        except (TypeError, ValueError):
            return base_tokens
        snap = getattr(self, '_last_health_snapshot', None)
        if not isinstance(snap, dict) or snap.get('temp_c') is None:
            return base
        scaled = self._thermal_max_tokens(base, snap)
        return base if scaled is None else scaled

    def _note_playback_health(self, stats):
        """Grow the cushion only after measured playback underflow."""
        try:
            underflows = int((stats or {}).get('underflows', 0) or 0)
        except (TypeError, ValueError):
            underflows = 0
        if underflows <= 0:
            return
        grown = min(self._prebuffer_max_ms,
                    self._adaptive_prebuffer_ms + self._prebuffer_grow_ms)
        if grown > self._adaptive_prebuffer_ms:
            previous = self._adaptive_prebuffer_ms
            self._adaptive_prebuffer_ms = grown
            self.diagnostics.event('prebuffer_grow',
                                   previous_ms=previous, prebuffer_ms=grown,
                                   underflows=underflows)

    def set_mic_enabled(self, enabled):
        if not isinstance(enabled, bool):
            raise ValueError('Microphone enabled must be boolean')
        with self._lock:
            if enabled:
                self._require_recording_open()
            if self.mic_on == enabled:
                return
            self.mic_on = enabled
            self._capture_reset.set()
            self.mic.drain()
            if not self.mic_on:
                candidate = self._drop_barge()
                if candidate is not None:
                    job = candidate.get('job')
                    self.diagnostics.event(
                        'barge_restore', turn_id=job.id if job is not None else None,
                        duck_level=1.0, reason='microphone disabled',
                        barge_played_s=round(candidate.get('played_s', 0), 3))
                if self.status == 'recording':
                    self.status = 'listening'

    @staticmethod
    def _read_mic_catalog():
        # Only initialization/the capture worker enumerates devices, never a
        # state poll or the real-time audio callback.
        try:
            return [dict(device) for device in _list_input_devices()]
        except Exception:
            return []

    def _set_mic_catalog(self, devices):
        self._mic_devices = [dict(device) for device in devices]
        self._mics = [(device['index'], device['full_name'][:48])
                      for device in devices
                      if isinstance(device.get('index'), int)
                      and isinstance(device.get('full_name'), str)
                      and device.get('max_input_channels', 0) > 0]

    def _cache_mic_identity(self):
        self._mic_identity = None
        try:
            identity = dict(self.mic.selected_device_identity)
            integer_fields = ('index', 'host_api_index', 'max_input_channels', 'capture_channels')
            if any(type(identity.get(key)) is not int for key in integer_fields):
                return
            if identity['index'] < 0 or identity['host_api_index'] < 0:
                return
            if not 0 < identity['capture_channels'] <= identity['max_input_channels']:
                return
            if any(not isinstance(identity.get(key), str) or not identity[key].strip()
                   for key in ('full_name', 'host_api')):
                return
            for key in ('default_samplerate', 'capture_samplerate', 'output_samplerate'):
                value = identity.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    return
            if identity.get('capture_dtype') != 'float32':
                return
            # Indices and host-api indices are process-local. A full descriptor
            # must also identify a unique endpoint without either index.
            stable = ('full_name', 'host_api', 'max_input_channels', 'default_samplerate')
            matches = [device for device in self._mic_devices
                       if all(device.get(key) == identity[key] for key in stable)]
            if (len(matches) != 1 or matches[0].get('index') != identity['index']
                    or matches[0].get('host_api_index') != identity['host_api_index']):
                return
            keys = ('index', 'full_name', 'host_api', 'host_api_index', 'max_input_channels',
                    'default_samplerate', 'capture_samplerate', 'capture_channels',
                    'capture_dtype', 'output_samplerate')
            self._mic_identity = {key: identity[key] for key in keys}
        except (AttributeError, TypeError, ValueError):
            # Older injected fakes and incomplete device queries cannot attest
            # an opened endpoint; preserve ordinary operation without guessing.
            return

    def mic_index(self):
        if self._mic_identity is not None:
            return self._mic_identity['index']
        device = getattr(self.mic, 'device', None)
        return device if type(device) is int else -1

    def mic_name(self):
        return next((name for index, name in self._mics if index == self.mic_index()), 'default microphone')

    def _apply_device_requests(self):
        # Called only by the COM-initialized capture worker. HTTP threads
        # request changes; they never create long-lived WASAPI input streams.
        while True:
            try:
                index, done, result, cancelled = self._device_requests.get_nowait()
            except queue.Empty:
                return
            if cancelled.is_set() or self._closing:
                done.set()
                continue
            replacement = None
            try:
                with self._mic_reopen_lock:
                    if cancelled.is_set() or self._closing:
                        done.set()
                        continue
                    replacement = _mic_cls()(device=index)
                    replacement.start()
                    if cancelled.is_set() or self._closing:
                        replacement.stop()
                        replacement = None
                        done.set()
                        continue
                    devices = (self._read_mic_catalog()
                               if self._owns_mic_catalog else None)
                    if cancelled.is_set() or self._closing:
                        replacement.stop()
                        replacement = None
                        done.set()
                        continue
                    old = self.mic
                    try:
                        old.stop()
                    except Exception as exc:
                        # The old stream could not be retired. Keep it as the
                        # published device and close the replacement rather
                        # than reporting a half-completed swap. Its open
                        # identity is no longer trustworthy.
                        replacement.stop()
                        replacement = None
                        with self._lock:
                            self._mic_identity = None
                        self.error = ('Could not close the old microphone: ' +
                                      str(exc))
                        result.append(False)
                        done.set()
                        continue
                    with self._lock:
                        if cancelled.is_set() or self._closing:
                            publish = False
                        else:
                            self.mic = replacement
                            replacement = None  # ownership transferred
                            if devices is not None:
                                self._set_mic_catalog(devices)
                            self._cache_mic_identity()
                            self._capture_reset.set()
                            self.error = None
                            publish = True
                if not publish:
                    if replacement is not None:
                        replacement.stop()
                    continue
                self._reset_audio_front('microphone change')
                self._last_capture_at = time.monotonic()
                if hasattr(self.player, 'refresh_device'):
                    self.player.refresh_device(mic_device=self.mic.device)
                result.append(True)
                self.diagnostics.event('mic_changed', device=index,
                                       latency_s=self.mic.latency_s)
            except Exception as exc:
                self.error = 'Could not open microphone: ' + str(exc)
                if replacement is not None:
                    try:
                        replacement.stop()
                    except Exception:
                        pass
                result.append(False)
            finally:
                done.set()

    def set_mic(self, index):
        if self._closing or self._stop.is_set():
            return False
        done, cancelled = threading.Event(), threading.Event()
        result = []
        self._device_requests.put((index, done, result, cancelled))
        if not done.wait(5):
            cancelled.set()
            self.error = 'Microphone change timed out. Try again.'
            return False
        return bool(result and result[0])

    def test_speaker(self):
        with self._lock:
            self._require_recording_open()
            self.interrupt('speaker test', announce=False)
            self._job_id += 1
            job = _job_cls()(epoch=self._epoch, test=True, id=self._job_id)
            self._pending_jobs[job.id] = job
            if self.session_archive is not None:
                self._archive_pending.add(job.id)
            job.reply_id = self._say('[speaker test]')
            self._active = job
            self.status = 'thinking'
            self.heard_at = time.time()
            self.last_turn_submit_at = self.heard_at
            self.gen_start = self.first_audio_at = None
            self._spawn(self._run_job, job)
            return job
