"""Mic capture + interruptible speaker playback (sounddevice + numpy).

Mic: 16 kHz mono float32 callback -> bounded queue (drops oldest on overflow,
so latency can't accumulate). Playback: 24 kHz mono, generation-counter
cancellation for instant barge-in stops.
"""
import os
import queue
import sys
import math
from contextlib import contextmanager
import threading
import time
from typing import NamedTuple

import numpy as np
import sounddevice as sd

MIC_RATE = 16000
PLAY_RATE = 24000
_UNSET = object()


def _device_override(name):
    """Resolve an explicit endpoint from the environment.

    Numeric values are PortAudio indices; other strings are passed through as
    device names. An empty value means "follow the system default".
    """
    value = os.getenv(name, '').strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return value


class _CaptureBlock(NamedTuple):
    generation: int
    samples: np.ndarray


class CaptureQueue(queue.Queue):
    """Array-compatible queue with an invalidation boundary for capture.

    A callback snapshots generation before processing input. Invalidation also
    fences callbacks and reads already in flight; draining waiting data alone
    cannot do that. Ordinary get()/put() still exchange sample arrays.
    """
    def __init__(self, maxsize=0):
        super().__init__(maxsize)
        self._generation = 0

    @property
    def generation(self):
        with self.mutex:
            return self._generation

    def _put(self, samples):
        super()._put(_CaptureBlock(self._generation, samples))

    def get_with_generation(self, block=True, timeout=None):
        return super().get(block, timeout)

    def get(self, block=True, timeout=None):
        return self.get_with_generation(block, timeout).samples

    def offer(self, samples, generation):
        """Nonblocking callback offer: None=invalidated, bool=oldest dropped."""
        with self.not_full:
            if generation != self._generation:
                return None
            dropped = self.maxsize > 0 and self._qsize() >= self.maxsize
            if dropped:
                self._get()
                self.unfinished_tasks -= 1
            super()._put(_CaptureBlock(generation, samples))
            self.unfinished_tasks += 1
            self.not_empty.notify()
            return dropped

    def invalidate(self):
        with self.mutex:
            self._generation += 1
            chunks = []
            while self._qsize():
                chunks.append(self._get().samples)
            self.unfinished_tasks -= len(chunks)
            if self.unfinished_tasks == 0:
                self.all_tasks_done.notify_all()
            self.not_full.notify_all()
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


@contextmanager
def audio_thread():
    """WASAPI capture needs COM on the thread opening its stream.

    PortAudio initialization on Python's main thread does not initialize
    worker threads. Keep the apartment alive until that worker closes audio.
    """
    initialized = False
    if sys.platform == 'win32':
        import ctypes
        result = ctypes.windll.ole32.CoInitializeEx(None, 0) & 0xffffffff
        initialized = result in (0, 1)
        if not initialized and result != 0x80010106:
            raise OSError('Unable to initialize audio thread COM: %08x' % result)
    try:
        yield
    finally:
        if initialized:
            ctypes.windll.ole32.CoUninitialize()


def _device_index(value):
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value) if value >= 0 else None
    return None


def _positive_rate(value):
    try:
        rate = float(value)
        return rate if not isinstance(value, (bool, np.bool_)) and math.isfinite(rate) and rate > 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _env_float(name):
    """Parse an optional finite float environment value; invalid means unset."""
    try:
        value = float(os.getenv(name, ''))
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _env_channel(name):
    """Parse an optional non-negative integer channel index."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _input_descriptor(index, info, host_name):
    """Normalize query metadata without inventing a device or host identity."""
    index = _device_index(index)
    channels = _device_index(info.get('max_input_channels'))
    name = info.get('name')
    if index is None or not channels or not isinstance(name, str) or not name.strip():
        return None
    return dict(index=index, full_name=name,
                host_api=host_name if isinstance(host_name, str) and host_name.strip() else None,
                host_api_index=_device_index(info.get('hostapi')),
                max_input_channels=channels,
                default_samplerate=_positive_rate(info.get('default_samplerate')))


def list_input_devices():
    """Full input descriptors from this process's PortAudio inventory.

    Indices are local to this inventory. Duplicate names/hosts remain separate
    rows so callers can reject ambiguous identity matches instead of guessing.
    """
    try:
        devices = sd.query_devices()
    except Exception:
        return []
    rows, hosts = [], {}
    for index, info in enumerate(devices):
        try:
            host_index = _device_index(info.get('hostapi'))
            if host_index is not None and host_index not in hosts:
                try:
                    hosts[host_index] = sd.query_hostapis(host_index).get('name')
                except Exception:
                    hosts[host_index] = None
            row = _input_descriptor(index, info, hosts.get(host_index))
            if row is not None:
                rows.append(row)
        except (AttributeError, TypeError, ValueError):
            continue
    return rows


def list_inputs():
    """Legacy [(index, name[:48])] input labels for the UI."""
    return [(row['index'], row['full_name'][:48]) for row in list_input_devices()]


def preferred_device(kind):
    """Use WASAPI for the SAME system-default endpoint, when available.

    Do not silently redirect speakers/headphones to a different device.
    Explicit user-selected indices are always respected.
    """
    try:
        default_index = int(sd.default.device[0 if kind == 'input' else 1])
        original = sd.query_devices(default_index)
        if sd.query_hostapis(original['hostapi'])['name'] == 'Windows WASAPI':
            return default_index
        prefix = original['name'].rstrip().casefold()
        channel_key = 'max_input_channels' if kind == 'input' else 'max_output_channels'
        for index, candidate in enumerate(sd.query_devices()):
            if (candidate[channel_key] > 0
                    and sd.query_hostapis(candidate['hostapi'])['name'] == 'Windows WASAPI'
                    and candidate['name'].casefold().startswith(prefix)):
                return index
        return default_index
    except Exception:
        return None


def find_paired_output_device(mic_index=None):
    """Find the best output device that pairs with the given (or default) microphone.

    If mic_index is a Bluetooth headset (e.g. 'Headset (SOUNDPEATS Air5 Pro)'),
    pairs with the corresponding 'Headphones (SOUNDPEATS Air5 Pro)' on Windows WASAPI.
    If mic_index is a laptop array (Intel/Realtek), pairs with the laptop speakers (Realtek WASAPI).
    Falls back to preferred_device('output').
    """
    if mic_index is None:
        try:
            mic_index = int(sd.default.device[0])
        except Exception:
            return preferred_device('output')
    try:
        mic_info = sd.query_devices(mic_index)
        mic_name = mic_info['name']
        mic_api = sd.query_hostapis(mic_info['hostapi'])['name']
    except Exception:
        return preferred_device('output')

    import re
    m = re.search(r'\((.*?)\)', mic_name)
    tag = m.group(1).strip() if m else ''

    best_candidate = None
    best_score = -1

    for idx, d in enumerate(sd.query_devices()):
        if int(d.get('max_output_channels', 0)) <= 0:
            continue
        try:
            api = sd.query_hostapis(d['hostapi'])['name']
        except Exception:
            api = ''
        name = d['name']
        score = 0

        if tag and tag.lower() in name.lower():
            score += 100
            if 'headphone' in name.lower() or 'headset' in name.lower():
                score += 30
            if api == 'Windows WASAPI':
                score += 20
            elif api == mic_api:
                score += 10
        elif 'intel' in mic_name.lower() or 'realtek' in mic_name.lower():
            if 'speaker' in name.lower() and ('realtek' in name.lower() or api == 'Windows WASAPI'):
                score += 80
                if api == 'Windows WASAPI':
                    score += 20

        if score > best_score:
            best_score = score
            best_candidate = idx

    if best_candidate is not None and best_score > 0:
        return best_candidate
    return preferred_device('output')


class Mic:
    """16 kHz mono capture from the system default input.

    Intel SST arrays expose dead channels on ch0, so we capture ALL native
    channels at the device rate, track per-channel energy (slow EMA), read
    the loudest channel, and resample to 16 kHz mono (linear interp).
    Bounded queue drops oldest on overflow so latency can't accumulate.
    """

    def __init__(self, rate=MIC_RATE, device=None, max_buffer_s=0.5, gain=None,
                 channel=None):
        self.rate = rate
        self.device = device if device is not None else preferred_device('input')
        env_gain = _env_float('LOCALVOICE_MIC_GAIN') if gain is None else None
        gain_explicit = gain is not None or env_gain is not None
        self.gain = (float(gain) if gain is not None
                     else env_gain if env_gain is not None else 1.0)
        self.gain = max(0.0, self.gain)
        self.fixed_channel = (int(channel) if channel is not None
                              else _env_channel('LOCALVOICE_MIC_CHANNEL'))
        if self.fixed_channel is not None and self.fixed_channel < 0:
            self.fixed_channel = None
        self.channel_error = None
        self._selected_device_identity = None
        dev = self.device
        try:
            if dev is None:
                dev = sd.default.device[0]
            info = sd.query_devices(dev)
            self.native_rate = int(info["default_samplerate"])
            self.native_ch = min(int(info["max_input_channels"]), 4)
            requested_index = _device_index(dev)
            selected_index = _device_index(info.get('index', requested_index))
            if requested_index is not None and selected_index != requested_index:
                selected_index = None
            if selected_index is not None:
                # A default or name query must open the same numeric endpoint
                # whose format we just inspected, even if defaults later move.
                self.device = selected_index
            try:
                host_name = sd.query_hostapis(info['hostapi'])['name']
            except Exception:
                if not gain_explicit:
                    raise
                host_name = None
            if not gain_explicit and host_name != "Windows WASAPI":
                self.gain = 6.0
            identity = _input_descriptor(selected_index, info, host_name)
            output_rate = _positive_rate(self.rate)
            if (identity is not None and identity['host_api'] is not None
                    and identity['host_api_index'] is not None
                    and identity['default_samplerate'] is not None
                    and self.native_rate > 0 and 0 < self.native_ch <= identity['max_input_channels']
                    and output_rate is not None):
                identity.update(capture_samplerate=self.native_rate,
                                capture_channels=self.native_ch,
                                capture_dtype='float32', output_samplerate=output_rate)
                self._selected_device_identity = identity
        except Exception:
            self.native_rate = 44100
            self.native_ch = 1
        self.blocksize = max(160, round(self.native_rate * .02))
        self.q = CaptureQueue(maxsize=max(2, round(max_buffer_s / .02)))
        self.stream = None
        self.level = 0.0
        self._ch_energy = None
        self.best_ch = 0
        self.dropped_blocks = 0
        self.capture_errors = 0
        self.pre_gain_clipped_fraction = 0.0
        self.post_gain_clipped_fraction = 0.0
        # Backwards-compatible diagnostic name: the fraction that actually
        # clipped after gain is the operationally useful measurement.
        self.clipped_fraction = 0.0
        self.latency_s = None
        self.effective_gain = self.gain

    @property
    def selected_device_identity(self):
        """Defensive snapshot of the queried capture configuration, or None.

        This metadata does not re-enumerate hardware or prove stream health.
        """
        return dict(self._selected_device_identity) if self._selected_device_identity is not None else None

    def _cb(self, indata, frames, time_info, status):
        capture_queue = self.q
        generation = capture_queue.generation if isinstance(capture_queue, CaptureQueue) else None
        if status:
            self.capture_errors += 1
        data = np.asarray(indata, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, None]
        ch = data.shape[1]
        if self.fixed_channel is not None:
            # A configured channel is an explicit routing decision. Never let
            # the per-block energy tracker silently move capture to another
            # channel (some arrays expose intermittent dead/noisy channels).
            if self.fixed_channel < ch:
                self.best_ch = self.fixed_channel
                self.channel_error = None
            else:
                self.best_ch = 0
                self.channel_error = ('LOCALVOICE_MIC_CHANNEL %d unavailable on '
                                      '%d-channel capture' % (self.fixed_channel, ch))
        else:
            e = (data ** 2).mean(axis=0) + 1e-12
            if self._ch_energy is None or len(self._ch_energy) != ch:
                self._ch_energy = e
            else:
                self._ch_energy = 0.98 * self._ch_energy + 0.02 * e
            self.best_ch = int(np.argmax(self._ch_energy))
        mono_native = data[:, self.best_ch].copy()
        # resample native -> 16k
        n_out = int(len(mono_native) * self.rate / self.native_rate)
        if n_out < 8:
            return
        idx = np.linspace(0, len(mono_native) - 1, n_out)
        mono = np.interp(idx, np.arange(len(mono_native)), mono_native).astype(np.float32)
        peak = float(np.max(np.abs(mono)))
        self.effective_gain = min(self.gain, .95 / max(peak, 1e-6))
        amplified = mono * self.effective_gain
        self.pre_gain_clipped_fraction = float(np.mean(np.abs(mono) >= .999))
        self.post_gain_clipped_fraction = float(np.mean(np.abs(amplified) >= .999))
        self.clipped_fraction = self.post_gain_clipped_fraction
        mono = np.clip(amplified, -1.0, 1.0)
        self.level = float(np.sqrt(np.mean(mono ** 2) + 1e-12))
        if generation is not None:
            dropped = capture_queue.offer(mono, generation)
            self.dropped_blocks += int(dropped is True)
            return
        try:
            self.q.put_nowait(mono)
        except queue.Full:
            self.dropped_blocks += 1
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
            self.q.put_nowait(mono)

    def start(self):
        if self.stream is not None:
            if self.stream.active:
                return
            previous, self.stream = self.stream, None
            previous.close()
        self.stream = sd.InputStream(samplerate=self.native_rate,
                                     channels=self.native_ch,
                                     dtype="float32", device=self.device,
                                     blocksize=self.blocksize, latency='low', callback=self._cb)
        try:
            self.stream.start()
            self.latency_s = float(self.stream.latency)
        except Exception as failure:
            failed, self.stream = self.stream, None
            try:
                failed.close()
            except Exception as cleanup:
                failure.add_note('Microphone cleanup also failed: ' + str(cleanup))
            raise

    def stop(self):
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.stop()
            except Exception as failure:
                try:
                    stream.close()
                except Exception as cleanup:
                    failure.add_note('Microphone cleanup also failed: ' + str(cleanup))
                raise
            else:
                stream.close()

    def drain(self):
        if isinstance(self.q, CaptureQueue):
            return self.q.invalidate()
        chunks = []
        while True:
            try:
                chunks.append(self.q.get_nowait())
            except queue.Empty:
                break
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


def _prebuffer_chunks(chunks, samples):
    """Hold a short prefix so playback starts with a cushion against gaps.

    The generator preserves every source sample and its order. A target of zero
    is a pass-through for callers that want the immediate legacy behavior.
    """
    samples = max(0, int(samples))
    if samples == 0:
        yield from chunks
        return
    buffer = []
    total = 0
    for chunk in chunks:
        if total < samples:
            buffer.append(chunk)
            total += len(chunk)
            continue
        if buffer:
            yield np.concatenate(buffer)
            buffer = []
            total = 0
        yield chunk
    if buffer:
        yield np.concatenate(buffer)


def _release_stream(stream):
    """Stop and close a stream nobody owns anymore; cleanup errors are moot."""
    if stream is None:
        return
    try:
        stream.stop()
    except Exception:
        pass
    try:
        stream.close()
    except Exception:
        pass


class Player:
    """Low-latency playback with exact sample counts and immediate abort.

    A short PortAudio buffer bounds local interruption latency. Network chunk
    boundaries never introduce padding. on_play supplies the echo reference
    before each write; on_written reports source samples after a successful
    device write. Neither callback proves that buffered samples became audible.

    Gain targets are thread-safe and applied to each 20 ms piece before the
    echo-reference callback and before device resampling, so the reference
    always matches what is actually sent to the speaker.

    A warmup stream is reused for the first playback when its device/format
    snapshot still matches, avoiding one open on the first reply. A completed
    playback then closes its stream instead of keeping it warm across turns:
    close is the only portable operation that both truncates the device's
    buffered tail and surfaces a lost/closed endpoint to the app, and keeping a
    handle open hid those failures. The same device query/format is cached so
    later turns only pay the open/close cost, not rediscovery.
    """
    def __init__(self, rate=PLAY_RATE, device=None, mic_device=None):
        self.rate = rate
        env_override = _device_override('LOCALVOICE_OUTPUT_DEVICE')
        self._fixed_device = env_override is not None
        self.device = (device if device is not None
                       else env_override if env_override is not None
                       else find_paired_output_device(mic_device))
        self.device_name = None
        self.native_rate = rate
        self.native_channels = 1
        self._configure_device(self.device)
        self.stats = {}
        self._gen = 0
        self._lock = threading.Lock()
        self._stream = None
        # Every published stream has an opaque ownership token. A playback or
        # close() may stop/close a stream only while it still owns the token;
        # detaching the token is atomic with removing the handle. This prevents
        # both paths from closing the same device handle.
        self._stream_token = None
        self._stream_format = None
        self._stream_dirty = False
        self._pending_device = None
        # True from the moment a playback reserves a format snapshot until its
        # finalizer runs. refresh_device() must not publish a different format
        # in that window, even before the first device write.
        self._write_active = False
        self.playing = False
        self._gain = 1.0
        self._gain_target = 1.0
        self._gain_step = 0.0
        self.close_error = None

    def _configure_device(self, device):
        try:
            info = sd.query_devices(device, 'output')
            self.device = device
            self.device_name = info.get('name')
            self.native_rate = int(info['default_samplerate'])
            self.native_channels = min(2, max(1, int(info['max_output_channels'])))
            return True
        except Exception:
            return False

    def _publish_stream_locked(self, stream):
        """Publish a stream handle with a fresh ownership token."""
        self._stream = stream
        self._stream_token = object()
        self._stream_format = (self.device, self.native_rate, self.native_channels)
        self._stream_dirty = False
        return self._stream_token

    def _detach_stream_locked(self, stream=None, token=None):
        """Atomically remove a stream handle if it matches the caller.

        Returns the detached handle (or None). ``token`` is the stricter
        ownership check used by playback finalizers; ``stream`` alone is for
        callers that only need to know the current handle.
        """
        current = self._stream
        if current is None or (stream is not None and current is not stream):
            return None
        if token is not None and self._stream_token is not token:
            return None
        self._stream = None
        self._stream_token = None
        self._stream_format = None
        return current

    def _apply_device_locked(self, device):
        """Change the device/format and release an incompatible stream.

        Caller holds ``_lock`` and guarantees no playback is active. The warm
        stream survives when the format is unchanged; a format change
        invalidates the handle.
        """
        before = (self.device, self.native_rate, self.native_channels)
        if not self._configure_device(device):
            return False
        after = (self.device, self.native_rate, self.native_channels)
        self._pending_device = None
        if after != before:
            stream = self._detach_stream_locked()
            self._stream_dirty = True
            _release_stream(stream)
        return True

    def _apply_pending_device_locked(self):
        if (self._pending_device is not None and not self.playing
                and not self._write_active):
            device, self._pending_device = self._pending_device, None
            return self._apply_device_locked(device)
        return False

    def refresh_device(self, mic_device=None):
        """Pick up a changed system output endpoint or paired mic endpoint without breaking playback.

        While a reply is writing, the format snapshot of that playback must not
        move under it. The request is remembered and applied before the next
        playback/warmup; otherwise the device/format is changed immediately and
        an incompatible warm stream is released.
        """
        if self._fixed_device:
            return False
        cand = find_paired_output_device(mic_device) if mic_device is not None else preferred_device('output')
        if cand is None:
            cand = preferred_device('output')
        if cand is None:
            return False
        with self._lock:
            if self.playing or self._write_active:
                # A playback has already reserved its format snapshot, even if
                # the device write has not started yet. Applying the new format
                # now would move the published format under that playback.
                self._pending_device = cand
                return False
            return self._apply_device_locked(cand)

    def warmup(self):
        """Open and start the output stream before the first reply.

        A live stream makes this a no-op. A warm stream is reused by the next
        playback when its format still matches. An aborted/stopped handle is
        dirty and is replaced so a later warmup cannot inherit a cancelled
        device buffer.
        """
        with self._lock:
            self._apply_pending_device_locked()
            stream = self._stream
            try:
                active = (stream is not None and not self._stream_dirty
                          and bool(stream.active))
            except Exception:
                active = stream is not None and not self._stream_dirty
            if active:
                return
            stream = self._detach_stream_locked()
            self._stream_dirty = True
            _release_stream(stream)
            stream, rate, channels, device = self._open_stream()
            self.device, self.native_rate, self.native_channels = device, rate, channels
            self._publish_stream_locked(stream)
            self.stats['latency_s'] = float(getattr(stream, 'latency', 0))

    def _open_stream(self, rate=None, channels=None, device=_UNSET):
        """Open a stream for an explicit format snapshot.

        Returns ``(stream, rate, channels, device)`` so the caller can keep the
        format of one playback fixed even if a fallback endpoint is selected.
        """
        rate = int(self.native_rate if rate is None else rate)
        channels = int(self.native_channels if channels is None else channels)
        selected = self.device if device is _UNSET else device
        try:
            stream = sd.OutputStream(samplerate=rate, channels=channels,
                                     dtype='float32', device=selected,
                                     blocksize=round(rate * .02), latency='low')
            stream.start()
            return stream, rate, channels, selected
        except sd.PortAudioError as primary_err:
            if self._fixed_device:
                # An explicit output choice must never silently fall back to a
                # different endpoint (for example a paired Bluetooth headset).
                raise primary_err
            candidates = []
            pref = preferred_device('output')
            if pref is not None:
                candidates.append(pref)
            try:
                default_out = int(sd.default.device[1])
                if default_out >= 0 and default_out not in candidates:
                    candidates.append(default_out)
            except Exception:
                pass
            try:
                for idx, info in enumerate(sd.query_devices()):
                    if int(info.get('max_output_channels', 0)) > 0 and idx not in candidates:
                        candidates.append(idx)
            except Exception:
                pass
            candidates.append(None)
            for cand in candidates:
                if cand == selected and cand is not None:
                    continue
                try:
                    info = sd.query_devices(cand, 'output')
                    cand_rate = int(info['default_samplerate'])
                    cand_channels = min(2, max(1, int(info['max_output_channels'])))
                except Exception:
                    cand_rate, cand_channels = rate, 1
                stream = None
                try:
                    stream = sd.OutputStream(samplerate=cand_rate, channels=cand_channels,
                                             dtype='float32', device=cand,
                                             blocksize=round(cand_rate * .02), latency='low')
                    stream.start()
                    return stream, cand_rate, cand_channels, cand
                except Exception:
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
            raise primary_err

    def set_gain(self, gain, ramp_ms=20):
        """Ramp output gain without clicks; return the clamped target."""
        gain = float(gain)
        ramp_ms = float(ramp_ms)
        if not math.isfinite(gain) or not math.isfinite(ramp_ms):
            return self._gain_target
        gain = max(0.0, min(1.0, gain))
        with self._lock:
            self._gain_target = gain
            samples = max(1, round(self.rate * max(0.0, ramp_ms) / 1000))
            if samples == 1:
                self._gain, self._gain_step = gain, 0.0
            else:
                self._gain_step = (gain - self._gain) / (samples - 1)
        return gain

    def _render_gain(self, samples):
        """Apply the gain envelope to the signal sent to playback and AEC."""
        if not len(samples):
            return samples
        with self._lock:
            gain, target, step = self._gain, self._gain_target, self._gain_step
            if gain == target:
                return samples if gain == 1.0 else samples * gain
            envelope = gain + step * np.arange(len(samples), dtype=np.float32)
            envelope = np.minimum(envelope, target) if step > 0 else np.maximum(envelope, target)
            self._gain = float(envelope[-1])
            if abs(self._gain - target) < 1e-6:
                self._gain, self._gain_step = target, 0.0
        return samples * envelope.astype(np.float32)


    def stop(self):
        with self._lock:
            self._gen += 1
            stream = self._stream
            self.playing = False
            self._write_active = False
            self._stream_dirty = True
            self._gain_target = self._gain = 1.0
            self._gain_step = 0.0
        if stream is not None:
            try:
                stream.abort()
            except AttributeError:
                # Minimal test/alternate stream objects may only implement the
                # graceful stop primitive.
                try:
                    stream.stop()
                except sd.PortAudioError:
                    pass
            except sd.PortAudioError:
                pass

    def close(self):
        """Stop and close the output stream atomically, even during playback.

        Holding ``_lock`` prevents another playback/warmup from publishing or
        replacing the handle while it is being torn down. Playback writes do
        not hold the lock, so abort/stop wakes a blocked write first.
        """
        with self._lock:
            self._gen += 1
            self.playing = False
            self._write_active = False
            stream = self._detach_stream_locked()
            self._stream_dirty = True
            self._pending_device = None
            self._gain_target = self._gain = 1.0
            self._gain_step = 0.0
            if stream is not None:
                try:
                    stream.stop()
                except Exception as exc:
                    self.close_error = str(exc)
                try:
                    stream.close()
                except Exception as exc:
                    self.close_error = str(exc)

    def play_chunks(self, chunk_iter, cancel=None, on_play=None, on_start=None,
                    on_written=None, prebuffer_ms=None):
        if cancel is not None and cancel.is_set():
            return
        if prebuffer_ms is None:
            prebuffer_ms = getattr(self, 'prebuffer_ms', 0)
        if prebuffer_ms:
            chunk_iter = _prebuffer_chunks(chunk_iter, round(self.rate * prebuffer_ms / 1000))
        with self._lock:
            self._apply_pending_device_locked()
            self._gen += 1
            generation = self._gen
            # Reserve the whole playback lifecycle, not only the period after
            # the stream handle is published. A refresh between this snapshot
            # and the first write is deferred instead of moving the format.
            self._write_active = True
            # One playback owns one format snapshot. A deferred refresh or a
            # concurrent device change cannot move these under a device write.
            rate = int(self.native_rate)
            channels = int(self.native_channels)
            device = self.device
            self._gain = 1.0
            self._gain_target = 1.0
            self._gain_step = 0.0

        stream = None
        stream_token = None
        started = False
        completed = False
        self.stats = dict(underflows=0, source_samples=0, device_samples=0, max_gap_ms=0.0, latency_s=None)
        previous_write = None
        previous_duration = 0.0
        try:
            for chunk in chunk_iter:
                audio = np.asarray(chunk, dtype=np.float32).ravel()
                for offset in range(0, len(audio), 480):
                    with self._lock:
                        obsolete = generation != self._gen
                    if obsolete or (cancel is not None and cancel.is_set()):
                        return
                    if stream is None:
                        with self._lock:
                            existing = self._stream
                            reusable = (existing is not None
                                        and self._stream_token is not None
                                        and not self._stream_dirty
                                        and self._stream_format == (device, rate, channels))
                            try:
                                reusable = reusable and bool(existing.active)
                            except Exception:
                                reusable = False
                            if reusable:
                                stream = existing
                                stream_token = self._stream_token
                                self.playing = True
                                old = None
                            else:
                                old = self._detach_stream_locked()
                                self._stream_dirty = True
                        if stream is not None:
                            self.stats['latency_s'] = float(getattr(stream, 'latency', 0))
                        else:
                            _release_stream(old)
                            candidate, cand_rate, cand_channels, cand_device = self._open_stream(
                                rate, channels, device)
                            with self._lock:
                                stale = generation != self._gen
                                if stale:
                                    displaced = None
                                else:
                                    # warmup() or another playback may have
                                    # opened a stream while this one was
                                    # opening. Detach it and take ownership of
                                    # the candidate instead of overwriting the
                                    # only handle and leaking a running device.
                                    displaced = self._detach_stream_locked()
                                    self.device = cand_device
                                    self.native_rate = cand_rate
                                    self.native_channels = cand_channels
                                    stream_token = self._publish_stream_locked(candidate)
                                    self.playing = True
                            if stale:
                                _release_stream(candidate)
                                return
                            _release_stream(displaced)
                            stream = candidate
                            rate, channels, device = cand_rate, cand_channels, cand_device
                            self.stats['latency_s'] = float(getattr(stream, 'latency', 0))
                    source = audio[offset:offset + 480]
                    piece = self._render_gain(source)

                    if not started:
                        started = True
                        if on_start is not None:
                            on_start()
                    if on_play is not None:
                        on_play(piece)
                    # Stop may occur inside the reference callback. Recheck
                    # before entering the blocking device write.
                    with self._lock:
                        obsolete = generation != self._gen
                    if obsolete or (cancel is not None and cancel.is_set()):
                        return
                    try:
                        device_audio = piece
                        if rate != self.rate and len(piece):
                            positions = np.arange(round(len(piece) * rate / self.rate)) * self.rate / rate
                            tail = np.clip(2.0 * float(piece[-1]) - float(piece[-2]), -1.0, 1.0) if len(piece) > 1 else float(piece[-1])
                            ext = np.append(piece, np.float32(tail))
                            device_audio = np.interp(positions, np.arange(len(ext)), ext).astype(np.float32)
                        if channels > 1:
                            device_audio = np.repeat(device_audio[:, None], channels, axis=1)
                        now = time.perf_counter()
                        if previous_write is not None:
                            gap = max(0, now - previous_write - previous_duration)
                            self.stats['max_gap_ms'] = max(self.stats['max_gap_ms'], round(gap * 1000, 2))
                        underflow = stream.write(device_audio)
                        if underflow and previous_write is not None:
                            self.stats['underflows'] += 1
                        previous_write = now
                        previous_duration = len(piece) / self.rate
                        self.stats['source_samples'] += len(source)
                        self.stats['device_samples'] += len(device_audio)
                        if on_written is not None:
                            on_written(source)
                    except sd.PortAudioError:
                        with self._lock:
                            interrupted = generation != self._gen
                        if interrupted or (cancel is not None and cancel.is_set()):
                            return
                        raise
            if stream is not None:
                with self._lock:
                    uninterrupted = (generation == self._gen
                                     and self._stream is stream
                                     and self._stream_token is stream_token)
                if uninterrupted:
                    stream.stop()
                    completed = True
        finally:
            try:
                if stream is not None:
                    with self._lock:
                        # Only the current token owner may close the handle.
                        # close()/stop() may already have detached and released
                        # it; in that case this finalizer must not touch it.
                        owned = (self._stream is stream
                                 and self._stream_token is stream_token)
                        if owned:
                            self._detach_stream_locked(stream, stream_token)
                    if owned and completed:
                        # A normal completion owns the close: propagate device
                        # loss instead of hiding it, and truncate the buffered
                        # tail before the next turn can reuse the endpoint.
                        stream.close()
                    elif owned:
                        _release_stream(stream)
            finally:
                # A device-close error must remain visible to the caller, but
                # cannot leave this completed playback marked active.
                with self._lock:
                    if generation == self._gen:
                        self.playing = False
                        self._write_active = False
