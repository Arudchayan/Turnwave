"""Opt-in per-turn evidence, separate from physical recording and backups.

Only finalized archives should be checkpointed. Generated audio is mono at
24 kHz; it records model output, not a claim about what reached the speaker.
The WAV header is refreshed on every chunk so interrupted files remain readable.
Raw little-endian float32 is authoritative; the WAV is a rounded PCM16 preview.
Cover-phrase audio is written to its own `cover.wav`/`cover.f32` stream so
`played_samples` can be split into cover and answer shares without conflating
generated output. Backend provenance URLs are recorded without
userinfo/passwords; other request text is preserved because the archive itself
is the explicit opt-in record.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import threading
import time
import urllib.parse

import numpy as np


_URL_KEYS = frozenset({'api_base', 'backend', 'base', 'base_url', 'endpoint',
                       'origin', 'server_url', 'url', 'ws_url'})
_SECRET_KEYS = frozenset({'access_token', 'api-key', 'api_key', 'apikey',
                          'authorization', 'password', 'secret', 'token',
                          'x-api-key'})
_SECRET_QUERY_KEYS = _SECRET_KEYS | frozenset({'key', 'sig', 'signature'})
_REQUEST_KEYS = frozenset({'audio_bytes', 'input', 'max_tokens', 'messages',
                           'modalities', 'model', 'protocol', 'response',
                           'session', 'stream', 'text', 'transport'})
_URL_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s<>\"']+")
_SEAL_FAILED_MARKER = 'sealed.json.failed'


def _encode_query(pairs):
    return '&'.join(urllib.parse.quote(str(key), safe='') + '=' +
                    urllib.parse.quote(str(value), safe='[]')
                    for key, value in pairs)


def _sanitize_url(value):
    """Remove userinfo and secret query values from a recorded URL.

    Handles URLs with or without a scheme, including provenance values such as
    ``alice:password@host:8080/path?token=...``. Non-string values pass
    through unchanged so arbitrary metadata is never coerced into text.
    """
    if not isinstance(value, str) or not value:
        return value
    if '@' not in value and '?' not in value:
        return value
    probe = value
    prefixed = False
    if '://' not in probe and '@' in probe:
        # urlsplit treats "user:pass@host/path" as a scheme; parse it as a
        # network-path reference instead and restore the original shape.
        probe = '//' + probe
        prefixed = True
    try:
        parsed = urllib.parse.urlsplit(probe)
    except ValueError:
        return value
    netloc = parsed.netloc
    userinfo_removed = '@' in netloc
    if userinfo_removed:
        netloc = netloc.rsplit('@', 1)[-1]
    pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    query_redacted = False
    cleaned = []
    for key, item in pairs:
        if str(key).lower() in _SECRET_QUERY_KEYS:
            cleaned.append((key, '[redacted]'))
            query_redacted = True
        else:
            cleaned.append((key, item))
    if not userinfo_removed and not query_redacted:
        return value
    query = _encode_query(cleaned) if query_redacted else parsed.query
    result = urllib.parse.urlunsplit(
        parsed._replace(netloc=netloc, query=query))
    if prefixed and result.startswith('//'):
        result = result[2:]
    return result


def _sanitize_request(value):
    """Strip credentials from provenance URLs and secret request fields."""
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if lowered in _SECRET_KEYS:
                cleaned[key] = '[redacted]'
            elif lowered in _URL_KEYS:
                cleaned[key] = (_sanitize_url(item) if isinstance(item, str)
                                else _sanitize_request(item))
            else:
                cleaned[key] = _sanitize_request(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_sanitize_request(item) for item in value]
    if isinstance(value, str) and '://' in value:
        # Sanitise URLs embedded in otherwise free-form provenance text too.
        return _URL_TOKEN.sub(lambda match: _sanitize_url(match.group(0)), value)
    return value


def sanitize_url(value):
    """Public URL sanitiser shared by archive and app provenance writers."""
    return _sanitize_url(value)


def sanitize_provenance(value):
    """Recursively strip URL userinfo/secrets from a provenance payload."""
    return _sanitize_request(value)


def write_provenance(folder, payload, *, exclusive=True):
    """Write a sanitised provenance record into an archive folder.

    The app's legacy writer opened ``provenance.json`` directly and recorded
    the configured backend string verbatim. This helper is the safe entry point
    for that call site and returns the sanitised value that reached disk.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sanitized = _sanitize_request(payload)
    _json_bytes(sanitized)  # Validate before touching the evidence folder.
    path = folder / 'provenance.json'
    if exclusive:
        _exclusive_json(path, sanitized)
    else:
        _atomic_json(path, sanitized)
    return sanitized


def _request_shaped(value):
    """True for backend/JARVIS request records, not arbitrary metadata."""
    return (isinstance(value, dict)
            and bool(_REQUEST_KEYS.intersection(str(key).lower() for key in value)))


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _atomic_json(path, value):
    """Replace `path` atomically, leaving no partial file on failure.

    Used for retryable state (the session seal marker, finalization records)
    and as the write half of `_exclusive_json`.
    """
    data = _json_bytes(value)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def _exclusive_json(path, value):
    """Create `path` exclusively, but publish a complete file atomically.

    The existence check preserves the old `FileExistsError` contract; the
    actual write uses `_atomic_json`, so a failed evidence write never leaves
    a half-written JSON file behind.
    """
    if path.exists():
        raise FileExistsError(str(path))
    _atomic_json(path, value)


class ArchiveSealedError(RuntimeError):
    """A finalized recording session cannot accept more activity."""


class SessionArchive:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self._lock = threading.RLock()
        self._turns = []
        self._sealed = False
        self.folder.mkdir(parents=True, exist_ok=False)
        _exclusive_json(self.folder / 'session.json', {
            'version': 1, 'opt_in_recording': True,
            'generated_audio': 'Authoritative little-endian float32 mono 24000 Hz; PCM16 WAV preview; distinct from played audio',
            'checkpoint_policy': 'Only checkpoint after all turns have finalized.',
        })

    def begin_turn(self, turn_id, wav_bytes, first, test=False):
        name = str(turn_id)
        if not name or name in {'.', '..'} or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
            raise ValueError('Turn id must contain only letters, numbers, underscore or hyphen')
        with self._lock:
            self._scrub_provenance_locked()
            if self.sealed:
                raise ArchiveSealedError('This recording is finalized. Start a new session to continue.')
            turn = TurnArchive(self.folder / ('turn-' + name), name, wav_bytes, first, test)
            self._turns.append(turn)
            return turn

    def _scrub_provenance_locked(self):
        path = self.folder / 'provenance.json'
        if not path.exists():
            return None
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        sanitized = _sanitize_request(value)
        if sanitized != value:
            _atomic_json(path, sanitized)
        return sanitized

    def scrub_provenance(self):
        """Sanitize a provenance file written by the legacy app writer.

        The app creates `provenance.json` directly after constructing the
        archive. Scrubbing on the first turn (and before sealing) means URL
        userinfo/secrets never remain on disk even if that writer is not
        updated immediately.
        """
        with self._lock:
            return self._scrub_provenance_locked()

    @property
    def sealed(self):
        with self._lock:
            # Any marker, including a failure fence or an incomplete legacy
            # marker, refuses new writers until a retry seals successfully.
            return (self._sealed or (self.folder / 'sealed.json').exists()
                    or (self.folder / _SEAL_FAILED_MARKER).exists())

    def _record_seal_failure_locked(self, exc):
        try:
            _atomic_json(self.folder / _SEAL_FAILED_MARKER, {
                'version': 1, 'archive_session': str(self.folder),
                'sealed': False, 'error': type(exc).__name__})
        except Exception:
            # If even the fence cannot be persisted, the original exception
            # remains the actionable failure.
            pass

    def _clear_seal_failure_locked(self):
        try:
            (self.folder / _SEAL_FAILED_MARKER).unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def seal(self, recover=True):
        """Close a drained session permanently, serialized against begin_turn.

        The marker is published atomically through `_exclusive_json`, so a
        transient write failure leaves no half-written marker and a later call
        can retry. A failed write still leaves a persistent failure fence so
        new writers cannot enter an ambiguous state. An existing valid marker
        is fsynced and accepted idempotently. An unparseable leftover marker
        (for example a partial file from a failed or older writer) is preserved
        as `sealed.json.invalid*` before a fresh marker is written; a valid
        marker for a different session is never overwritten.
        """
        with self._lock:
            self._scrub_provenance_locked()
            if any(not turn.status()['checkpoint_safe'] for turn in self._turns):
                raise RuntimeError('Recording still has unfinished turns')
            marker = self.folder / 'sealed.json'
            expected = {'version': 1, 'archive_session': str(self.folder), 'sealed': True}
            if marker.exists():
                try:
                    current = json.loads(marker.read_text(encoding='utf-8'))
                except (OSError, ValueError) as exc:
                    if not recover:
                        raise RuntimeError('Recording seal marker is invalid') from exc
                    destination = marker.with_name(
                        'sealed.json.invalid.' + str(time.time_ns()))
                    os.replace(marker, destination)
                else:
                    if current != expected:
                        raise RuntimeError('Recording seal marker is invalid')
                    with marker.open('r+b') as stream:
                        os.fsync(stream.fileno())
                    self._clear_seal_failure_locked()
                    self._sealed = True
                    return expected
            try:
                _exclusive_json(marker, expected)
            except Exception as exc:
                self._record_seal_failure_locked(exc)
                raise
            self._clear_seal_failure_locked()
            self._sealed = True
            return expected

    def retry_seal(self, attempts=3, retry_delay=0.05, recover=True):
        """Retry a transient seal failure and return the sealed marker.

        The app can call this from its retry endpoint, then clear
        `_archive_seal_failed` and `archive_error` when it returns successfully.
        """
        last = None
        for attempt in range(max(1, int(attempts))):
            try:
                return self.seal(recover=recover)
            except OSError as exc:
                last = exc
                if attempt + 1 < attempts:
                    time.sleep(max(0.0, float(retry_delay)))
        raise last

    def write_provenance(self, payload, *, exclusive=True):
        """Write sanitised provenance into this session folder."""
        return write_provenance(self.folder, payload, exclusive=exclusive)

    def _turn_locked(self, turn_id):
        name = str(turn_id)
        for turn in self._turns:
            if turn.turn_id == name:
                return turn
        raise LookupError('No archived turn named ' + name)

    def record_request(self, turn_id, payload, append=None):
        """Record a request for an existing turn.

        `append=None` auto-appends a second genuine backend/JARVIS request
        (for example a JARVIS tool record followed by its TTS request) while
        still rejecting accidental metadata collisions. Pass `append=True`
        explicitly to append unconditionally. Retrying this method after a
        transient OSError is safe and idempotent.
        """
        with self._lock:
            return self._turn_locked(turn_id).record_request(payload, append=append)

    def record_cover_request(self, turn_id, payload, append=None):
        """Record the cover/TTS request separately from the answer request."""
        with self._lock:
            return self._turn_locked(turn_id).record_cover_request(
                payload, append=append)

    def write_cover_audio(self, turn_id, samples):
        """Append cover-phrase audio to its own authoritative stream."""
        with self._lock:
            return self._turn_locked(turn_id).write_cover_audio(samples)

    def retry(self, turn_id, method, *args, **kwargs):
        """Retry one failed archive operation after a transient I/O error.

        The app owner should clear its `_archive_faults` entry and
        `archive_error` text when this returns successfully.
        """
        with self._lock:
            turn = self._turn_locked(turn_id)
            operation = getattr(turn, method, None)
            if not callable(operation):
                raise AttributeError('No archive operation named ' + str(method))
            return operation(*args, **kwargs)


class TurnArchive:
    def __init__(self, folder, turn_id, wav_bytes, first, test):
        self.folder = folder
        self.turn_id = str(turn_id)
        self._lock = threading.RLock()
        self._generation = None
        self._playback = None
        self._audio = None
        self._raw_audio = None
        self._samples = 0
        self._cover_audio = None
        self._cover_raw = None
        self._cover_samples = 0
        # No metadata may fail serialization after creating an otherwise empty turn.
        initial = {'turn_id': turn_id, 'first': bool(first), 'test': bool(test)}
        payload = bytes(wav_bytes)
        folder.mkdir(exist_ok=False)
        with (folder / 'input.wav').open('xb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        _exclusive_json(folder / 'turn.json', initial)
        self._save_status()

    def _record_payload(self, primary, listed, payload, append):
        sanitized = _sanitize_request(payload)
        _json_bytes(sanitized)  # Validate before touching the evidence folder.
        with self._lock:
            if self._generation is not None:
                raise RuntimeError('Generation already finalized')
            request_path = self.folder / primary
            if not request_path.exists():
                # Atomic first write: a transient failure leaves no partial
                # request file, so the app's retry can succeed cleanly.
                _atomic_json(request_path, sanitized)
                return
            current = json.loads(request_path.read_text(encoding='utf-8'))
            if current == sanitized:
                return
            if append is None:
                append = _request_shaped(current) and _request_shaped(sanitized)
            if not append:
                raise FileExistsError('A different request payload is already recorded')
            records = self._appended(listed)
            if sanitized not in records:
                records.append(sanitized)
                self._replace_json(listed, records)

    def record_request(self, payload, append=None):
        """Preserve the request payload, sanitizing credentials and userinfo.

        A turn can legitimately produce more than one request: a JARVIS tool
        record followed by its synthesized TTS request, or several TTS
        segments. The first payload remains `request.json` for compatibility;
        later request-shaped payloads append idempotently to `requests.json`.
        `append=None` auto-detects request-shaped records; `append=True`
        forces append and `append=False` keeps the strict one-record guard.
        """
        self._record_payload('request.json', 'requests.json', payload, append)

    def record_cover_request(self, payload, append=None):
        """Preserve the cover-phrase request separately from the answer."""
        self._record_payload('cover-request.json', 'cover-requests.json',
                             payload, append)

    def _appended(self, name):
        path = self.folder / name
        if not path.exists():
            return []
        value = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value, list):
            raise ValueError('Archived request list is invalid')
        return value

    def _appended_requests(self):
        return self._appended('requests.json')

    def _requests_from(self, primary, listed):
        with self._lock:
            records = []
            path = self.folder / primary
            if path.exists():
                records.append(json.loads(path.read_text(encoding='utf-8')))
            records.extend(self._appended(listed))
            return records

    def requests(self):
        """Return the primary request plus any appended requests."""
        return self._requests_from('request.json', 'requests.json')

    def cover_requests(self):
        """Return the cover-phrase request plus any appended cover requests."""
        return self._requests_from('cover-request.json', 'cover-requests.json')

    def _header(self, samples=None):
        size = (self._samples if samples is None else samples) * 2
        return (b'RIFF' + struct.pack('<I', 36 + size) + b'WAVEfmt ' +
                struct.pack('<IHHIIHH', 16, 1, 1, 24000, 48000, 2, 16) +
                b'data' + struct.pack('<I', size))

    def _write_audio(self, samples, cover):
        pcm = np.asarray(samples, dtype=np.float32)
        if pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError('Expected finite mono audio')
        raw = pcm.astype('<f4', copy=False).tobytes()
        data = np.clip(np.rint(np.clip(pcm, -1, 1) * 32768), -32768, 32767).astype('<i2').tobytes()
        with self._lock:
            if self._generation is not None:
                raise RuntimeError('Generation already finalized')
            if not len(pcm):
                return
            prefix = 'cover' if cover else 'generated'
            current = self._cover_samples if cover else self._samples
            if current + len(pcm) > (0xffffffff - 36) // 2:
                raise ValueError('Generated WAV exceeds RIFF capacity')
            audio = self._cover_audio if cover else self._audio
            raw_stream = self._cover_raw if cover else self._raw_audio
            if audio is None:
                audio = (self.folder / (prefix + '.wav')).open('xb')
                raw_stream = (self.folder / (prefix + '.f32')).open('xb')
                if cover:
                    self._cover_audio, self._cover_raw = audio, raw_stream
                else:
                    self._audio, self._raw_audio = audio, raw_stream
                audio.write(self._header(0))
            raw_stream.write(raw)
            raw_stream.flush()
            audio.seek(0, os.SEEK_END)
            audio.write(data)
            if cover:
                self._cover_samples += len(pcm)
                samples_count = self._cover_samples
            else:
                self._samples += len(pcm)
                samples_count = self._samples
            audio.seek(0)
            audio.write(self._header(samples_count))
            audio.flush()

    def write_audio(self, samples, cover=False):
        """Append model output. `cover=True` keeps cover audio separate."""
        return self._write_audio(samples, cover=bool(cover))

    def write_cover_audio(self, samples):
        """Append cover-phrase audio to `cover.wav`/`cover.f32`."""
        return self._write_audio(samples, cover=True)

    def _close_generation_streams(self):
        if self._audio is not None:
            self._audio.flush()
            os.fsync(self._audio.fileno())
            self._audio.close()
            self._audio = None
        if self._raw_audio is not None:
            self._raw_audio.flush()
            os.fsync(self._raw_audio.fileno())
            self._raw_audio.close()
            self._raw_audio = None
        if self._cover_audio is not None:
            self._cover_audio.flush()
            os.fsync(self._cover_audio.fileno())
            self._cover_audio.close()
            self._cover_audio = None
        if self._cover_raw is not None:
            self._cover_raw.flush()
            os.fsync(self._cover_raw.fileno())
            self._cover_raw.close()
            self._cover_raw = None

    def _generation_metadata(self, turn):
        def field(name, default=None):
            return turn.get(name, default) if isinstance(turn, dict) else getattr(turn, name, default)
        cancelled = field('cancel', False)
        cancelled = cancelled.is_set() if hasattr(cancelled, 'is_set') else bool(cancelled)
        metadata = {key: field(key) for key in (
            'text', 'error', 'finish_reason', 't_req', 'ttft', 'first_event',
            'queue_s', 'headers_s', 'audio_frames', 'audio_samples')}
        metadata.update(cancelled=cancelled, generated_samples=self._samples,
                        cover_samples=self._cover_samples,
                        total_generated_samples=self._samples + self._cover_samples,
                        audio_present=bool(self._samples or self._cover_samples),
                        generated_audio_format={'authoritative': 'generated.f32',
                            'dtype': '<f4', 'channels': 1, 'sample_rate': 24000,
                            'samples': self._samples, 'preview': 'generated.wav'})
        if self._cover_samples:
            metadata['cover_audio_format'] = {
                'authoritative': 'cover.f32', 'dtype': '<f4', 'channels': 1,
                'sample_rate': 24000, 'samples': self._cover_samples,
                'preview': 'cover.wav'}
        return metadata

    def _commit_json(self, name, value):
        """Commit immutable evidence atomically, accepting an identical retry."""
        path = self.folder / name
        if path.exists():
            try:
                current = json.loads(path.read_text(encoding='utf-8'))
            except ValueError as exc:
                raise FileExistsError('Archived evidence is incomplete') from exc
            if current == value:
                return
            raise FileExistsError('Archived evidence already exists')
        _atomic_json(path, value)

    def finish_generation(self, turn):
        with self._lock:
            metadata = self._generation_metadata(turn)
            _json_bytes(metadata)  # Validate before closing and committing.
            if self._generation is not None:
                # Retrying the same finalization is idempotent; a concurrent
                # retry must not write a second generation.json or fault.
                if metadata == self._generation:
                    return
                raise RuntimeError('Generation already finalized')
            self._close_generation_streams()
            self._commit_json('generation.json', metadata)
            self._generation = metadata
            self._save_manifest()
            self._save_status()

    def finish_playback(self, played_samples, cancelled, error=None,
                        cover_played_samples=None):
        with self._lock:
            if isinstance(played_samples, bool) or int(played_samples) != played_samples or played_samples < 0:
                raise ValueError('Invalid played sample count')
            played = int(played_samples)
            if cover_played_samples is None:
                # The cover phrase always plays before the answer. Infer its
                # share for older call sites that only pass a total.
                cover_played = min(played, self._cover_samples)
            else:
                if (isinstance(cover_played_samples, bool)
                        or int(cover_played_samples) != cover_played_samples
                        or cover_played_samples < 0):
                    raise ValueError('Invalid cover played sample count')
                cover_played = int(cover_played_samples)
            if cover_played > played:
                raise ValueError('Cover playback cannot exceed total playback')
            metadata = {'played_samples': played,
                        'cover_played_samples': cover_played,
                        'answer_played_samples': played - cover_played,
                        'cancelled': bool(cancelled), 'error': error}
            if self._playback is not None:
                if metadata == self._playback:
                    return
                raise RuntimeError('Playback already finalized')
            self._commit_json('playback.json', metadata)
            self._playback = metadata
            if self._generation is not None:
                self._save_manifest()
            self._save_status()

    def _accounting_locked(self):
        generated = self._samples
        cover = self._cover_samples
        total = generated + cover
        if self._playback is None:
            return {'generated_samples': generated, 'cover_samples': cover,
                    'total_generated_samples': total, 'played_samples': None,
                    'cover_played_samples': None, 'answer_played_samples': None,
                    'unplayed_samples': None, 'overplayed_samples': None,
                    'reconciled': False, 'pending': True}
        played = self._playback['played_samples']
        cover_played = self._playback.get('cover_played_samples', 0)
        answer_played = self._playback.get('answer_played_samples', played - cover_played)
        return {'generated_samples': generated, 'cover_samples': cover,
                'total_generated_samples': total, 'played_samples': played,
                'cover_played_samples': cover_played,
                'answer_played_samples': answer_played,
                'unplayed_samples': max(0, total - played),
                'overplayed_samples': max(0, played - total),
                'reconciled': played <= total,
                'pending': self._generation is None}

    def accounting(self):
        """Return generated/played sample reconciliation for this turn."""
        with self._lock:
            return self._accounting_locked()

    def status(self):
        with self._lock:
            final = self._generation is not None and self._playback is not None
            accounting = self._accounting_locked()
            return {'folder': str(self.folder), 'state': 'finalized' if final else 'incomplete',
                    'generation_finished': self._generation is not None,
                    'playback_finished': self._playback is not None,
                    'checkpoint_safe': final,
                    'generated_samples': self._samples,
                    'cover_samples': self._cover_samples,
                    'total_generated_samples': self._samples + self._cover_samples,
                    'played_samples': None if self._playback is None else self._playback['played_samples'],
                    'cover_played_samples': None if self._playback is None else self._playback.get('cover_played_samples', 0),
                    'answer_played_samples': None if self._playback is None else self._playback.get('answer_played_samples', self._playback['played_samples']),
                    'accounting': accounting,
                    'generation': self._generation, 'playback': self._playback}

    def _replace_json(self, name, value):
        # Only derived status/roster files are replaced; evidence is exclusive.
        temporary = self.folder / (name + '.tmp')
        with temporary.open('wb') as stream:
            stream.write(_json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.folder / name)

    def _save_status(self):
        self._replace_json('status.json', self.status())

    def _save_manifest(self):
        # Never hash/copy the actively written WAV. Mutable derived files excluded.
        roster = {}
        for path in sorted(self.folder.iterdir()):
            if path.name in {'manifest.json', 'status.json'} or path.suffix == '.tmp':
                continue
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            roster[path.name] = {'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}
        self._replace_json('manifest.json', {'version': 1, 'files': roster})
