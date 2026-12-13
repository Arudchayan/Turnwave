"""LFM3 client for llama-server's realtime WebSocket and streaming TTS APIs.

TTS speaker references are best effort, not a cloning guarantee. A server may
ignore the reference while still returning HTTP 200, and that cannot be
detected from the HTTP response. The client therefore sends a reference at most
once per client by default, records that the result is unverified, and offers
``LOCALVOICE_TTS_SPEAKER_REF=0`` to disable it entirely.
"""
import base64
import binascii
import collections
import io
import json
import os
from pathlib import Path
import re
import socket
import threading
import time
import urllib.error
import urllib.request
import wave

import numpy as np
import websocket

from client import Turn
from audio_utils import (
    decode_mono_pcm16_wav,
    pcm16_bytes_to_f32,
    resample_linear_f32,
)

# Imperative commands are legitimate even when the recording is long: the user
# may think for several seconds before saying "stop" or "cancel".
_IMPERATIVE_COMMANDS = frozenset({
    'stop', 'wait', 'go', 'help', 'start', 'run', 'pause', 'continue',
    'mute', 'quiet', 'cancel', 'never mind', 'nevermind',
})
# Bare affirmations are only plausible on a short clip. A five-second
# recording that transcribes as "yes" is almost always a hallucination.
_SHORT_AFFIRMATIONS = frozenset({'yes', 'no', 'ok', 'okay', 'sure'})
# Observed ASR hallucinations/filler. These are never a useful reply even
# when the model heard a few words of real speech.
_LOW_INFORMATION = frozenset({
    'yeah', 'yep', 'yup', 'sir', 'thank you', 'thanks', 'thank you sir',
    'i see', 'i see too', 'i see it', 'i see that', 'you', 'bye',
    'goodbye', 'hmm', 'um', 'uh', 'mm', 'okay thank you', 'yes sir',
    'no sir', 'oh', 'ah', 'right', 'correct', 'sure thing',
})
_SPEAKER_REF_OFF = frozenset({'0', 'false', 'no', 'off', 'disable', 'disabled'})
_JARVIS_ENGINES = frozenset({'lfm', 'piper', 'kokoro'})


class ASRError(RuntimeError):
    """ASR failure with an explicit retry/fallback contract."""

    def __init__(self, message, reason='transport', retryable=True, fallback='retry'):
        super().__init__(message)
        self.reason = reason
        self.retryable = retryable
        self.fallback = fallback


class ASRQualityError(ASRError):
    def __init__(self, message, reason='too_short'):
        super().__init__(message, reason=reason, retryable=True, fallback='retry')


class ASRTransportError(ASRError):
    def __init__(self, message):
        super().__init__(message, reason='transport', retryable=True,
                         fallback='retry')


class LFM3Client:
    supports_context_recovery = True
    supports_text_warmup = True
    supports_cover_phrase = True

    def __init__(self, base='http://127.0.0.1:8080', timeout=None,
                 rolling_context=None):
        self.base = base.rstrip('/').replace('http://localhost:', 'http://127.0.0.1:')
        # ``timeout`` is an explicit total-response cap for probes/tests. When
        # omitted, each operation uses its configurable deadline below.
        self.timeout = timeout
        if rolling_context is None:
            self.rolling_context = os.getenv(
                'LOCALVOICE_ROLLING_CONTEXT', '0').strip().lower() in (
                '1', 'true', 'yes', 'on')
        else:
            self.rolling_context = bool(rolling_context)
        self._rolling_turns = collections.deque(maxlen=4)
        self._pending_rollover_summary = ''
        self._preserve_rolling_on_first = False
        self._apply_idle_context = False
        self._pending_user_transcript = ''
        self.request_lock = threading.Lock()
        self._chat = None
        self._chat_text_only = None
        self._pending_text_only = False
        self._out_rate = 24000
        self.text_only = False
        self.instructions = 'Respond in interleaved text and audio. Answer briefly and directly.'
        self.voice_params = {
            'temperature': 0.7,
            'top_k': 40,
            'top_p': 0.9,
            'min_p': 0.05,
            'repeat_penalty': 1.05,
            'voice': os.getenv('LOCALVOICE_VOICE', '').strip(),
            'lang': os.getenv('LOCALVOICE_TTS_LANG', '').strip(),
        }
        self._custom_voice_params = False
        self._speaker_ref_unsupported = False
        self._speaker_ref_sent = False
        self._speaker_ref_warned = False
        self.last_tts_fallback = None
        self.last_tts_warning = None
        self.tts_metrics = {
            'speaker_ref_sent': 0,
            'speaker_ref_omitted': 0,
            'speaker_ref_rejected': 0,
            'speaker_ref_unverified': 0,
        }
        self.last_asr = None
        self.last_tts_lang = ''
        self.last_tts_seed = None
        # Defense in depth: the app resets every 8 direct-audio turns, but the
        # client guard keeps any other caller from driving llama.cpp past its
        # context and aborting the model server.
        try:
            self.max_context_turns = max(
                1, int(os.getenv('LOCALVOICE_CLIENT_CONTEXT_TURNS', '8')))
        except ValueError:
            self.max_context_turns = 8
        try:
            self.max_context_chars = max(
                512, int(os.getenv('LOCALVOICE_CLIENT_CONTEXT_CHARS', '3500')))
        except ValueError:
            self.max_context_chars = 3500
        self._context_turns = 0
        self._context_chars = 0

    def preserve_rolling_context_on_next_first(self) -> None:
        self._preserve_rolling_on_first = True

    def note_user_transcript(self, text: str) -> None:
        cleaned = " ".join(str(text or "").split()).strip()
        if not cleaned or not self.rolling_context:
            return
        if self._rolling_turns:
            last_entry = self._rolling_turns[-1]
            if isinstance(last_entry, str) and last_entry.startswith("- Assistant: "):
                self._rolling_turns[-1] = f"- User: {cleaned[:120]} | Assistant: {last_entry[len('- Assistant: '):]}"
                return
            if isinstance(last_entry, (tuple, list)) and len(last_entry) == 2:
                u, a = last_entry[0], last_entry[1]
                if not u and a:
                    self._rolling_turns[-1] = f"- User: {cleaned[:120]} | Assistant: {a}"
                    return
        self._pending_user_transcript = cleaned[:120]

    def _record_rolling_turn(self, user_text, assistant_text):
        u_str = (user_text or '').strip()
        if not u_str and self._pending_user_transcript:
            u_str = self._pending_user_transcript
            self._pending_user_transcript = ''
        a_str = (assistant_text or '').strip()
        if not u_str and not a_str:
            return
        if not u_str:
            self._rolling_turns.append(f"- Assistant: {a_str[:200]}")
        else:
            self._rolling_turns.append((u_str[:200], a_str[:200]))

    def rolling_context_summary(self) -> str:
        """Format recent completed turns for context rollover."""
        entries = []
        for item in self._rolling_turns:
            if isinstance(item, str):
                entries.append(item)
            else:
                user_text, assistant_text = item
                u = (user_text or '').strip()[:200]
                a = (assistant_text or '').strip()[:200]
                if u and a:
                    entries.append(f"- User: {u}\n  Assistant: {a}")
                elif a:
                    entries.append(f"- Assistant: {a}")
                elif u:
                    entries.append(f"- User: {u}")
        summary = "\n".join(entries)
        return summary[:600]

    def clear_rolling_context(self):
        self._rolling_turns.clear()
        self._pending_rollover_summary = ''
        self._preserve_rolling_on_first = False
        self._apply_idle_context = False
        self._pending_user_transcript = ''

    def release_idle_slot(self):
        """Close an idle conversation socket so the single model slot is free.

        llama.cpp keeps the open socket as a processing task with 0 decoded
        tokens, which blocks a later ``/tts``. A turn that already holds
        ``request_lock`` is left untouched.
        """
        if not self.request_lock.acquire(blocking=False):
            return False
        try:
            if self._chat is None:
                return False
            summary = self.rolling_context_summary()
            if summary:
                self._pending_rollover_summary = summary
                self._apply_idle_context = True
            self._close_chat()
            return True
        finally:
            self.request_lock.release()

    def _effective_system_prompt(self, base_prompt=None):
        base = base_prompt if base_prompt is not None else self.instructions
        if self._pending_rollover_summary and (
                self.rolling_context or self._apply_idle_context):
            summary = self._pending_rollover_summary
            self._pending_rollover_summary = ''
            self._apply_idle_context = False
            return f"{base}\n\nPrior conversation context:\n{summary}"
        return base

    @staticmethod
    def _env_seconds(name, default):
        value = os.getenv(name, '').strip()
        if not value:
            return float(default)
        try:
            seconds = float(value)
        except ValueError:
            return float(default)
        return seconds if seconds > 0 else float(default)

    def _deadline_seconds(self, env_name, default):
        """Return an explicit caller cap or the configured per-operation cap.

        The defaults are deliberately above the observed 60.6 s local model
        completion: a 60 s cap silently aborted valid replies.
        """
        if self.timeout is not None:
            return float(self.timeout)
        return self._env_seconds(env_name, default)

    def deadlines(self):
        return {
            'generation_s': self._deadline_seconds(
                'LOCALVOICE_LFM3_DEADLINE_S', 90.0),
            'asr_s': self._deadline_seconds(
                'LOCALVOICE_LFM3_ASR_DEADLINE_S', 90.0),
            'tts_s': self._deadline_seconds(
                'LOCALVOICE_LFM3_TTS_DEADLINE_S', 90.0),
            'handshake_s': self._deadline_seconds(
                'LOCALVOICE_LFM3_HANDSHAKE_DEADLINE_S', 20.0),
        }

    @staticmethod
    def _jarvis_enabled():
        return os.getenv('LOCALVOICE_JARVIS', '0').strip().lower() in (
            '1', 'true', 'yes', 'on')

    @classmethod
    def _jarvis_text_only(cls):
        engine = os.getenv('LOCALVOICE_TTS', 'lfm').strip().lower() or 'lfm'
        return cls._jarvis_enabled() and engine in _JARVIS_ENGINES

    def _request_text_only(self, collect_audio):
        """Text-only on the wire for JARVIS, audio for a direct fallback.

        App-level LFM JARVIS sets ``text_only`` explicitly. Piper and Kokoro
        JARVIS still use the model only for text, so derive text-only from the
        request shape (``collect_audio=False``) instead of leaking model audio.
        A direct LFM fallback passes ``collect_audio=True`` and therefore asks
        for audio again even if the previous connection was text-only.
        """
        if collect_audio is True:
            # A direct/fallback audio turn must not inherit a stale JARVIS
            # text-only setting; ask the server for audio again.
            return False
        if self.text_only:
            return True
        return bool(collect_audio is False and self._jarvis_text_only())

    def set_voice_params(self, **params):
        for key in ('temperature', 'top_k', 'top_p', 'min_p', 'repeat_penalty', 'voice', 'lang'):
            if key in params and params[key] is not None:
                self.voice_params[key] = params[key]
        self._custom_voice_params = True
        # A cached cover phrase was rendered with the old voice; drop it so a
        # later JARVIS turn cannot speak the previous voice.
        try:
            from jarvis import JarvisRuntime
            JarvisRuntime.invalidate_covers()
        except Exception:
            pass
        if self.request_lock.acquire(timeout=.1):
            try:
                self._close_chat()
            finally:
                self.request_lock.release()
        return dict(self.voice_params)

    def health(self):
        try:
            with urllib.request.urlopen(self.base + '/health', timeout=1) as response:
                return response.status == 200
        except (OSError, ValueError):
            return False

    def _close_chat(self):
        self._context_turns = 0
        self._context_chars = 0
        if self._chat is not None:
            try:
                self._chat.close()
            except (OSError, websocket.WebSocketException):
                pass
            finally:
                self._chat = None
                self._chat_text_only = None

    def close(self):
        if self.request_lock.acquire(timeout=.3):
            try:
                self._close_chat()
            finally:
                self.request_lock.release()

    def _receive(self, sock, turn, deadline=None):
        """Receive one event before an absolute deadline.

        A deadline covers the whole response instead of restarting after every
        event, so a server that keeps streaming deltas forever still times out.
        """
        if deadline is None:
            deadline = time.monotonic() + self._deadline_seconds(
                'LOCALVOICE_LFM3_DEADLINE_S', 90.0)
        while not turn.cancel.is_set():
            if time.monotonic() >= deadline:
                raise TimeoutError('Voice server timed out')
            try:
                event = json.loads(sock.recv())
                if event.get('type') == 'error':
                    raise RuntimeError(str((event.get('error') or {}).get('message', 'Voice server error')))
                return event
            except (websocket.WebSocketTimeoutException, TimeoutError):
                if time.monotonic() >= deadline:
                    raise TimeoutError('Voice server timed out')
        return None

    def _connect(self, turn, transcription=False, text_only=None):
        url = self.base.replace('http://', 'ws://', 1).replace('https://', 'wss://', 1) + '/v1/realtime'
        handshake_deadline = time.monotonic() + self._deadline_seconds(
            'LOCALVOICE_LFM3_HANDSHAKE_DEADLINE_S', 20.0)
        result = {}
        done = threading.Event()

        def open_socket():
            try:
                result['sock'] = websocket.create_connection(
                    url,
                    timeout=max(.05, handshake_deadline - time.monotonic()),
                    enable_multithread=True,
                    sock_opt=((socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),))
            except Exception as exc:
                result['error'] = exc
            finally:
                done.set()

        threading.Thread(target=open_socket, daemon=True,
                         name='lfm3-connect').start()
        while not done.wait(.05):
            if turn.cancel.is_set():
                def close_late():
                    # Wait for the opener to finish even past the handshake
                    # deadline so a late socket is never abandoned.
                    done.wait()
                    sock = result.get('sock')
                    if sock is not None:
                        try:
                            sock.close()
                        except Exception:
                            pass
                threading.Thread(target=close_late, daemon=True,
                                 name='lfm3-connect-cancel').start()
                return None, 24000
        if 'error' in result:
            raise result['error']
        sock = result['sock']
        turn.set_socket(sock)
        try:
            sock.settimeout(.2)
            event = self._receive(sock, turn, handshake_deadline)
            if event is None:
                sock.close()
                return None, 24000
            session = event.get('session') or {}
            audio = session.get('audio') or {}
            input_rate = ((audio.get('input') or {}).get('format') or {}).get('rate', 16000)
            output_rate = ((audio.get('output') or {}).get('format') or {}).get('rate', 24000)
            if input_rate != 16000 or not 8000 <= output_rate <= 192000:
                raise ValueError('Unsupported voice server sample rate')
            if text_only is None:
                text_only = bool(getattr(self, '_pending_text_only',
                                         self.text_only))
            instructions = self._effective_system_prompt() if not transcription else self.instructions
            settings = {'type': 'transcription'} if transcription else {
                'type': 'realtime', 'instructions': instructions,
                'output_modalities': ['text'] if text_only else ['text', 'audio']}
            if not transcription and self._custom_voice_params:
                settings['temperature'] = self.voice_params['temperature']
            sock.send(json.dumps({'type': 'session.update', 'session': settings}))
            event = self._receive(sock, turn, handshake_deadline)
            if event is None:
                sock.close()
                return None, output_rate
            if event.get('type') != 'session.updated':
                raise RuntimeError('Unexpected voice server session response')
            self._chat_text_only = bool(text_only) if not transcription else None
            return sock, output_rate
        except Exception:
            sock.close()
            raise

    @staticmethod
    def _pcm(wav_bytes):
        pcm_bytes, _ = decode_mono_pcm16_wav(wav_bytes, target_rate=16000)
        return pcm_bytes

    @staticmethod
    def _append(sock, pcm, turn):
        if turn.cancel.is_set() or not pcm:
            return
        sock.settimeout(5.0)
        try:
            for offset in range(0, len(pcm), 131072):
                if turn.cancel.is_set():
                    return
                sock.send(json.dumps({
                    'type': 'input_audio_buffer.append',
                    'audio': base64.b64encode(pcm[offset:offset + 131072]).decode('ascii'),
                }))
        finally:
            sock.settimeout(.2)

    def _acquire(self, turn):
        while not turn.cancel.is_set():
            if self.request_lock.acquire(timeout=.05):
                return True
        return False

    def chat_turn(self, wav_bytes, turn, first, max_tokens=512, on_audio=None, require_audio=True,
                  recovery_wav=None, recovery_reply='', _text_input=None, on_text=None,
                  collect_audio=True):
        context = ''
        if first and recovery_wav and not turn.cancel.is_set():
            try:
                context = self.asr_text(recovery_wav, turn=turn).strip()[:1000]
            except Exception:
                # A failed optional recovery must not prevent a new voice turn.
                turn.error = None
            finally:
                turn.text_parts.clear()
                turn.done.clear()
        if turn.cancel.is_set():
            turn.done.set()
            return
        acquired = False
        try:
            acquired = self._acquire(turn)
            if not acquired or turn.cancel.is_set():
                return
            request_text_only = self._request_text_only(collect_audio)
            self._pending_text_only = request_text_only
            prompt_chars = len(_text_input or '')
            if bool(first):
                saved_pending = self._pending_user_transcript
                if self._preserve_rolling_on_first:
                    self._preserve_rolling_on_first = False
                    if self.rolling_context:
                        self._pending_rollover_summary = self.rolling_context_summary()
                else:
                    self.clear_rolling_context()
                if saved_pending:
                    self._pending_user_transcript = saved_pending
            ceiling_hit = (
                (self._chat is not None and
                 self._context_turns >= self.max_context_turns) or
                (self._chat is not None and
                 self._context_chars + prompt_chars >
                 self.max_context_chars))
            reconnect = bool(first) or ceiling_hit
            if not first and ceiling_hit and self.rolling_context:
                self._pending_rollover_summary = self.rolling_context_summary()
            if reconnect or (self._chat is not None
                             and self._chat_text_only != request_text_only):
                self._close_chat()
            if self._chat is None:
                self._chat, self._out_rate = self._connect(turn)
                self._context_turns = 0
                self._context_chars = 0
            if self._chat is None or turn.cancel.is_set():
                return
            if context:
                draft = str(recovery_reply or '').strip()[:600]
                prior = ('Earlier the user said: ' + context +
                         '\nThe assistant reply was interrupted.')
                if draft:
                    prior += (' The assistant generated this draft, but some or all may not have been heard: ' + draft)
                prior += '\nContinue with the next user request.'
                self._chat.send(json.dumps({'type': 'conversation.item.create', 'item': {
                    'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': prior}]}}))
            if turn.request_observer:
                payload = {'protocol': 'realtime', 'reset_context': bool(first), 'max_tokens': max_tokens}
                if _text_input is None:
                    payload['wav_base64'] = base64.b64encode(wav_bytes).decode('ascii')
                else:
                    payload['text'] = _text_input
                turn.request_observer(payload)
            if turn.cancel.is_set():
                return
            turn.t_req = time.perf_counter()
            if _text_input is None:
                self._append(self._chat, self._pcm(wav_bytes), turn)
            else:
                self._chat.send(json.dumps({'type': 'conversation.item.create', 'item': {
                    'type': 'message', 'role': 'user',
                    'content': [{'type': 'input_text', 'text': _text_input}]}}))
            if turn.cancel.is_set():
                return
            self._chat.send(json.dumps({'type': 'response.create', 'response': {'max_output_tokens': max_tokens}}))
            response_deadline = time.monotonic() + self._deadline_seconds(
                'LOCALVOICE_LFM3_DEADLINE_S', 90.0)
            while not turn.cancel.is_set():
                event = self._receive(self._chat, turn, response_deadline)
                if event is None:
                    break
                kind = event.get('type')
                elapsed = time.perf_counter() - turn.t_req
                if kind == 'response.output_text.delta':
                    if turn.first_text is None:
                        turn.first_text = elapsed
                    delta = event.get('delta', '')
                    turn.text_parts.append(delta)
                    if on_text is not None:
                        on_text(delta)
                elif kind == 'response.output_audio.delta':
                    if not collect_audio:
                        # JARVIS uses the model for text and a separate local
                        # voice for speech; do not count or buffer its audio.
                        continue
                    pcm = base64.b64decode(event.get('delta', ''), validate=True)
                    samples = pcm16_bytes_to_f32(pcm)
                    if self._out_rate != 24000 and len(samples):
                        samples = resample_linear_f32(samples, self._out_rate, 24000)
                    if len(samples):
                        if turn.ttft is None:
                            turn.ttft = elapsed
                        turn.audio_frames += 1
                        turn.audio_samples += len(samples)
                        if on_audio:
                            on_audio(samples)
                elif kind == 'response.done':
                    response = event.get('response') or {}
                    status = response.get('status')
                    if status == 'incomplete':
                        # Keep partial text/audio. The caller can decide
                        # whether a length-limited fragment is speakable.
                        turn.finish_reason = 'length'
                        turn.incomplete_reason = str(
                            response.get('incomplete_details') or
                            response.get('status_details') or 'incomplete')[:300]
                        break
                    if status in ('failed', 'cancelled'):
                        detail = (response.get('status_details') or
                                  response.get('error') or status)
                        raise RuntimeError(
                            'Voice response did not complete: ' + status +
                            ' (' + str(detail)[:300] + ')')
                    turn.finish_reason = 'stop'
                    break
            if (require_audio and not self.text_only and not turn.cancel.is_set()
                    and not turn.audio_samples and turn.finish_reason != 'length'):
                raise RuntimeError('The voice server returned no audio.')
            if not turn.cancel.is_set() and turn.error is None:
                self._context_turns += 1
                self._context_chars += prompt_chars
                self._record_rolling_turn(_text_input, turn.text)
        except Exception as exc:
            if not turn.cancel.is_set():
                turn.error = str(exc)
            if acquired:
                self._close_chat()
        finally:
            if acquired:
                if turn.cancel.is_set():
                    self._close_chat()
                self.request_lock.release()
            turn.done.set()

    def chat_text(self, text, turn, first, max_tokens=512, on_audio=None, require_audio=True,
                  recovery_wav=None, recovery_reply='', on_text=None, collect_audio=True):
        return self.chat_turn(b'', turn, first, max_tokens, on_audio, require_audio,
                              recovery_wav, recovery_reply, _text_input=text,
                              on_text=on_text, collect_audio=collect_audio)

    @staticmethod
    def _wav_duration(wav_bytes):
        try:
            with wave.open(io.BytesIO(wav_bytes), 'rb') as wav:
                rate = wav.getframerate()
                frames = wav.getnframes()
            if rate <= 0:
                return 0.0
            return frames / float(rate)
        except (EOFError, OSError, wave.Error):
            return 0.0

    @staticmethod
    def _normalized_transcript(text):
        value = str(text or '').strip().casefold()
        value = value.replace('\u2019', "'").replace('\u2018', "'")
        value = re.sub(r'[^\w\s\'-]+', ' ', value, flags=re.UNICODE)
        return re.sub(r'\s+', ' ', value).strip(' \'"-')

    @staticmethod
    def _script_profile(text):
        latin = 0
        other = 0
        for char in str(text or ''):
            if not char.isalpha():
                continue
            if ord(char) < 0x0250:
                latin += 1
            else:
                other += 1
        return latin, other

    @classmethod
    def _asr_quality(cls, wav_bytes, transcript):
        """Reject empty, implausible, or hallucinated ASR output.

        Short imperatives remain valid at any duration. Bare affirmations are
        accepted only on short clips: a multi-second recording that produces
        only "yes" is a common hallucination. The gate also rejects observed
        low-information filler and tiny non-Latin fragments while leaving long
        legitimate non-English speech alone.
        """
        duration = cls._wav_duration(wav_bytes)
        text = str(transcript or '').strip()
        compact = re.sub(r'[\W_]+', '', text, flags=re.UNICODE)
        words = re.findall(r'[^\W_]+', cls._normalized_transcript(text),
                           flags=re.UNICODE)
        phrase = ' '.join(words)
        latin, other = cls._script_profile(text)
        result = {
            'ok': True,
            'asr_ok': True,
            'duration_s': round(duration, 2),
            'transcript_chars': len(compact),
            'word_count': len(words),
            'latin_letters': latin,
            'other_letters': other,
            'phrase': phrase,
            'reason': None,
        }

        def fail(reason, message):
            result.update(ok=False, asr_ok=False, reason=reason,
                          message=message)
            return result

        if not compact:
            return fail('empty', "I didn't catch that. Please say it again.")
        if duration < 1.5:
            return result
        if phrase in _IMPERATIVE_COMMANDS:
            return result
        if phrase in _SHORT_AFFIRMATIONS and duration < 4.0:
            return result
        if (other >= 2 and latin == 0 and len(compact) <= 8
                and duration >= 2.5):
            # Short non-Latin fragments are commonly hallucinated from noise;
            # a longer non-English utterance is legitimate and must pass.
            return fail('script_mismatch',
                        "I didn't catch that clearly. Please say it again.")
        if phrase in _LOW_INFORMATION:
            return fail('low_information',
                        "I didn't catch that clearly. Please say it again.")
        if duration >= 2.5 and len(words) <= 1 and (latin > 0 or other < 8):
            return fail('too_short',
                        "I didn't catch that clearly. Please say it again.")
        if duration >= 6.0 and len(words) <= 3 and (latin > 0 or other < 8):
            return fail('too_short',
                        "I didn't catch that clearly. Please say it again.")
        if duration >= 12.0 and len(words) <= 4 and (latin > 0 or other < 8):
            return fail('too_short',
                        "I didn't catch that clearly. Please say it again.")
        return result

    def asr_text(self, wav_bytes, max_tokens=128, turn=None):
        turn = turn if turn is not None else Turn()
        acquired = False
        sock = None
        failure = None
        try:
            acquired = self._acquire(turn)
            if not acquired or turn.cancel.is_set():
                return ''
            self._close_chat()
            sock, _ = self._connect(turn, transcription=True)
            if sock is None:
                return ''
            self._append(sock, self._pcm(wav_bytes), turn)
            if not turn.cancel.is_set():
                sock.send(json.dumps({'type': 'input_audio_buffer.commit', 'final': True}))
            deadline = time.monotonic() + self._deadline_seconds(
                'LOCALVOICE_LFM3_ASR_DEADLINE_S', 90.0)
            while not turn.cancel.is_set():
                event = self._receive(sock, turn, deadline)
                if event is None:
                    break
                if event.get('type') == 'conversation.item.input_audio_transcription.completed':
                    turn.text_parts.append(event.get('transcript', ''))
                    break
            text = turn.text.strip()
            quality = self._asr_quality(wav_bytes, text)
            quality['transport_ok'] = True
            self.last_asr = quality
            turn.asr_ok = bool(quality['ok'])
            if not quality['ok']:
                turn.error = quality['message']
                raise ASRQualityError(quality['message'], reason=quality['reason'])
            return text
        except ASRError:
            raise
        except Exception as exc:
            failure = exc
            if turn.cancel.is_set():
                return ''
            turn.error = str(exc)
            turn.asr_ok = False
            self.last_asr = {
                'ok': False, 'transport_ok': False, 'reason': 'transport',
                'retryable': True, 'fallback': 'retry',
                'message': 'Transcription failed: ' + str(exc)[:300],
            }
            raise ASRTransportError(str(exc)) from exc
        finally:
            if failure is not None and self.last_asr is None:
                self.last_asr = {
                    'ok': False, 'transport_ok': False, 'reason': 'transport',
                    'retryable': True, 'fallback': 'retry',
                    'message': 'Transcription failed: ' + str(failure)[:300],
                }
            if sock:
                try:
                    sock.close()
                except (OSError, websocket.WebSocketException):
                    pass
            if acquired:
                self.request_lock.release()
            turn.done.set()

    def retry_asr(self, wav_bytes, max_tokens=128, turn=None):
        """Explicit retry/fallback entry point for a failed transcription."""
        return self.asr_text(wav_bytes, max_tokens=max_tokens, turn=turn)

    def asr_result(self, wav_bytes, max_tokens=128, turn=None, retry=True):
        """Return a structured ASR result instead of raising.

        A quality or transport failure is retried exactly once through
        ``retry_asr``. If the retry also fails, the caller receives a
        clarification message and never forwards the bad transcript.
        """
        attempts = 0
        failure = None
        while attempts < (2 if retry else 1):
            attempts += 1
            try:
                text = (self.asr_text(wav_bytes, max_tokens=max_tokens, turn=turn)
                        if attempts == 1 else
                        self.retry_asr(wav_bytes, max_tokens=max_tokens,
                                       turn=turn))
                if turn is not None:
                    turn.asr_ok = True
                    turn.error = None
                return {'ok': True, 'asr_ok': True, 'text': text,
                        'reason': None, 'retryable': False, 'fallback': None,
                        'message': '', 'attempts': attempts}
            except ASRError as exc:
                failure = {'ok': False, 'asr_ok': False, 'text': '',
                           'reason': exc.reason,
                           'retryable': exc.retryable,
                           'fallback': exc.fallback,
                           'message': str(exc),
                           'attempts': attempts}
                if turn is not None:
                    turn.asr_ok = False
                if not exc.retryable:
                    break
                if attempts == 1 and retry:
                    # Retry the same WAV once; the caller still speaks a
                    # clarification when the second attempt is also unusable.
                    if turn is not None:
                        turn.text_parts.clear()
                    continue
                break
        return failure

    _MAX_SPEAKER_REF_BYTES = 8 * 1024 * 1024

    @classmethod
    def _wav_reference(cls, data):
        """Accept only a bounded, decodable mono/stereo PCM WAV reference."""
        if not data or len(data) > cls._MAX_SPEAKER_REF_BYTES:
            return None
        try:
            with wave.open(io.BytesIO(data), 'rb') as wav:
                if wav.getnchannels() not in (1, 2):
                    return None
                if wav.getsampwidth() not in (1, 2, 3, 4):
                    return None
                if wav.getframerate() < 8000:
                    return None
                if wav.getnframes() <= 0:
                    return None
        except (wave.Error, EOFError, OSError):
            return None
        return data

    @classmethod
    def _reference_bytes(cls, value):
        """Decode a bounded reference WAV path or base64 string."""
        value = str(value or '').strip()
        if not value:
            return None
        try:
            path = Path(value).expanduser().resolve() if os.path.isfile(value) else None
        except (OSError, RuntimeError):
            path = None
        if path is not None:
            try:
                if not path.is_file() or path.stat().st_size > cls._MAX_SPEAKER_REF_BYTES:
                    return None
                return cls._wav_reference(path.read_bytes())
            except OSError:
                return None
        if value.lower().startswith('data:'):
            value = value.partition(',')[2]
        candidate = re.sub(r'\s+', '', value)
        if not candidate:
            return None
        candidate = candidate.replace('-', '+').replace('_', '/')
        candidate += '=' * (-len(candidate) % 4)
        try:
            data = base64.b64decode(candidate, validate=True)
        except (binascii.Error, ValueError):
            return None
        return cls._wav_reference(data)

    def _speaker_ref_b64(self):
        """Prefer the explicit reference, then the captured realtime voice."""
        for name in ('LOCALVOICE_SPEAKER_REF', 'LOCALVOICE_CAPTURED_SPEAKER_REF'):
            data = self._reference_bytes(os.getenv(name, ''))
            if data:
                return base64.b64encode(data).decode('ascii')
        return ''

    @staticmethod
    def _speaker_ref_enabled():
        value = os.getenv('LOCALVOICE_TTS_SPEAKER_REF')
        return not (value is not None and value.strip().lower() in _SPEAKER_REF_OFF)

    @staticmethod
    def _tts_seed():
        value = os.getenv('LOCALVOICE_TTS_SEED', '').strip()
        if not value:
            return None
        try:
            seed = int(value, 10)
        except ValueError:
            return None
        return seed if 0 <= seed <= (2 ** 31 - 1) else None

    def _warn_speaker_ref_unverified(self):
        if self._speaker_ref_warned:
            return
        self._speaker_ref_warned = True
        self.tts_metrics['speaker_ref_unverified'] += 1
        self.last_tts_warning = {
            'reason': 'speaker_ref_unverified',
            'message': ('The speech server accepted the request, but HTTP cannot '
                        'confirm whether the speaker reference was applied. '
                        'This is a best-effort voice match, not voice cloning.'),
        }

    def _speaker_ref_for_request(self):
        """Return a reference at most once unless explicitly repeated.

        A 200 response gives no evidence that the server used the reference.
        Re-sending it on every sentence therefore provides no measurable
        benefit and can add latency, so the default is one attempt per client.
        Set ``LOCALVOICE_TTS_SPEAKER_REF_REPEAT=1`` to send it on every request.
        """
        if not self._speaker_ref_enabled() or self._speaker_ref_unsupported:
            self.tts_metrics['speaker_ref_omitted'] += 1
            return ''
        repeat = os.getenv('LOCALVOICE_TTS_SPEAKER_REF_REPEAT', '').strip().lower()
        if self._speaker_ref_sent and repeat not in ('1', 'true', 'yes', 'on'):
            self.tts_metrics['speaker_ref_omitted'] += 1
            return ''
        data = self._speaker_ref_b64()
        if not data:
            configured = (os.getenv('LOCALVOICE_SPEAKER_REF', '').strip()
                          or os.getenv('LOCALVOICE_CAPTURED_SPEAKER_REF',
                                       '').strip())
            if configured:
                self.tts_metrics['speaker_ref_omitted'] += 1
            return ''
        return data

    @staticmethod
    def _tts_looks_truncated(text, max_tokens, written_samples):
        """Detect gross ``n_predict`` truncation from the rendered duration.

        The HTTP API has no explicit finish reason. A long passage rendered as
        a tiny fraction of its plausible minimum duration is strong evidence
        that the codec token cap stopped synthesis, so tag it as length-limited
        instead of treating the fragment as a complete answer.
        """
        words = re.findall(r'[^\W_]+', str(text or ''), flags=re.UNICODE)
        if len(words) < 8 or max_tokens <= 0:
            return False
        # 3 words/second is a fast but plausible lower bound for speech.
        expected_s = len(words) / 3.0
        actual_s = max(0, written_samples) / 24000.0
        return expected_s >= 2.0 and actual_s < expected_s * 0.45

    def probe_tts(self, timeout=10.0):
        """Verify the /tts endpoint with a tiny request, without a Turn."""
        payload = {'input': 'Ready', 'response_format': 'pcm',
                   'stream': True, 'n_predict': 8}
        req = urllib.request.Request(
            self.base + '/tts', data=json.dumps(payload).encode(),
            headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                content_type = (response.headers.get('Content-Type', '')
                                .lower().replace(' ', ''))
                if not all(part in content_type for part in
                           ('audio/pcm', 'rate=24000', 'encoding=float',
                            'bits=32')):
                    return 'unexpected content type: ' + content_type
                if not response.read(4096):
                    return 'empty audio response'
            return None
        except Exception as exc:
            return type(exc).__name__ + ': ' + str(exc)

    def tts(self, text, turn, max_tokens=128, on_audio=None):
        acquired = False
        response = None
        written_samples = 0
        try:
            acquired = self._acquire(turn)
            if not acquired or turn.cancel.is_set():
                return
            self._close_chat()
            self.last_tts_fallback = None
            payload = {'input': text, 'response_format': 'pcm', 'stream': True, 'n_predict': max_tokens}
            voice = (self.voice_params.get('voice') or os.getenv('LOCALVOICE_VOICE', '')).strip()
            lang = (self.voice_params.get('lang') or os.getenv('LOCALVOICE_TTS_LANG', '')).strip()
            speaker_ref_b64 = self._speaker_ref_for_request()
            if speaker_ref_b64:
                self._speaker_ref_sent = True
                self.tts_metrics['speaker_ref_sent'] += 1
            if voice:
                payload['voice'] = voice
            if lang:
                payload['lang'] = lang
            seed = self._tts_seed()
            if seed is not None:
                payload['seed'] = seed
            self.last_tts_lang = lang
            self.last_tts_seed = seed
            self.tts_metrics['lang'] = lang or None
            self.tts_metrics['seed'] = seed
            if speaker_ref_b64:
                # Best-effort voice matching only. HTTP status cannot prove
                # that the server applied this reference.
                payload['speaker_ref_b64'] = speaker_ref_b64
            if self._custom_voice_params:
                payload['temperature'] = self.voice_params['temperature']
                payload['top_k'] = self.voice_params['top_k']
                payload['top_p'] = self.voice_params['top_p']
                payload['min_p'] = self.voice_params['min_p']
                payload['repeat_penalty'] = self.voice_params['repeat_penalty']
            if turn.request_observer:
                turn.request_observer(payload)
            if turn.cancel.is_set():
                return

            first_chunk_s = self._env_seconds(
                'LOCALVOICE_LFM3_TTS_FIRST_CHUNK_S', 15.0)

            def open_tts():
                req = urllib.request.Request(
                    self.base + '/tts', data=json.dumps(payload).encode(),
                    headers={'Content-Type': 'application/json'})
                # The socket timeout is per read; the total deadline below is
                # what stops a server that keeps streaming forever. Opening
                # runs on a helper thread so an interrupt can return without
                # waiting for the server to answer.
                result = {}
                done = threading.Event()

                def opener():
                    try:
                        result['response'] = urllib.request.urlopen(
                            req, timeout=max(.05, min(
                                tts_deadline - time.monotonic(),
                                first_chunk_s)))
                    except Exception as exc:
                        result['error'] = exc
                    finally:
                        done.set()

                threading.Thread(target=opener, daemon=True,
                                 name='lfm3-tts-open').start()
                while not done.wait(.05):
                    if turn.cancel.is_set():
                        def close_late():
                            # Reclaim the response whenever the late opener
                            # eventually completes, not only within 5 s.
                            done.wait()
                            late = result.get('response')
                            if late is not None:
                                try:
                                    late.close()
                                except Exception:
                                    pass
                        threading.Thread(target=close_late, daemon=True,
                                         name='lfm3-tts-cancel').start()
                        return None
                if 'error' in result:
                    raise result['error']
                return result.get('response')

            tts_deadline = time.monotonic() + self._deadline_seconds(
                'LOCALVOICE_LFM3_TTS_DEADLINE_S', 90.0)
            turn.t_req = time.perf_counter()
            try:
                response = open_tts()
                if response is None:
                    return
            except urllib.error.HTTPError as exc:
                detail = b''
                try:
                    detail = exc.read(4096)
                except Exception:
                    pass
                finally:
                    exc.close()
                text_detail = detail.decode('utf-8', 'replace').lower()
                retryable = (
                    'speaker_ref_b64' in payload
                    and exc.code in (400, 413, 415, 422, 500)
                    and (not text_detail or any(
                        token in text_detail for token in
                        ('speaker', 'voice', 'conditioning', 'reference'))))
                if not retryable or turn.cancel.is_set():
                    raise
                # This build has no voice encoder: keep the answer audible
                # with the model's default voice instead of failing it.
                payload.pop('speaker_ref_b64', None)
                self._speaker_ref_unsupported = True
                self.tts_metrics['speaker_ref_rejected'] += 1
                self.last_tts_fallback = {
                    'reason': 'speaker_ref_unsupported', 'status': exc.code}
                turn.t_req = time.perf_counter()
                response = open_tts()
                if response is None:
                    return
            if 'speaker_ref_b64' in payload:
                self._warn_speaker_ref_unverified()
            with turn._lock:
                turn._response = response
            content_type = response.headers.get('Content-Type', '').lower().replace(' ', '')
            if not all(part in content_type for part in ('audio/pcm', 'rate=24000', 'encoding=float', 'bits=32')):
                raise ValueError('Unsupported speech synthesis audio format')
            pending = b''
            read = getattr(response, 'read1', None) or response.read
            first_chunk_deadline = time.monotonic() + first_chunk_s
            while not turn.cancel.is_set():
                if time.monotonic() >= tts_deadline:
                    raise TimeoutError('Speech synthesis timed out')
                if (turn.ttft is None
                        and time.monotonic() >= first_chunk_deadline):
                    raise TimeoutError('Speech synthesis first chunk timed out')
                data = read(8192)
                if (data and turn.ttft is None
                        and time.monotonic() >= first_chunk_deadline):
                    # A trickle of bytes must not defeat the first-audio
                    # deadline; the user has still heard nothing.
                    raise TimeoutError(
                        'Speech synthesis first chunk timed out')
                if not data:
                    break
                pending += data
                count = len(pending) // 4 * 4
                if not count:
                    continue
                samples = np.frombuffer(pending[:count], dtype='<f4').copy()
                pending = pending[count:]
                if not np.isfinite(samples).all():
                    raise ValueError('Non-finite generated audio')
                samples = np.clip(samples, -1, 1)
                if turn.ttft is None:
                    turn.ttft = time.perf_counter() - turn.t_req
                turn.audio_frames += 1
                turn.audio_samples += len(samples)
                written_samples += len(samples)
                if on_audio:
                    on_audio(samples)
            if pending and not turn.cancel.is_set():
                raise ValueError('Truncated generated audio')
            if not turn.cancel.is_set():
                turn.finish_reason = 'stop'
                if self._tts_looks_truncated(text, max_tokens, written_samples):
                    turn.finish_reason = 'length'
                    turn.incomplete_reason = 'tts n_predict=%d' % max_tokens
        except Exception as exc:
            if not turn.cancel.is_set():
                turn.error = str(exc)
        finally:
            with turn._lock:
                turn._response = None
            try:
                if response is not None:
                    response.close()
            except Exception:
                pass
            finally:
                if acquired:
                    self.request_lock.release()
                turn.done.set()
