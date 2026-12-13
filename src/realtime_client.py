"""Optional client for llama.cpp's /v1/realtime WebSocket.

LFM3-Audio-2B is served by llama.cpp b11960+ and streams interleaved text and
24 kHz PCM audio over the OpenAI-compatible realtime endpoint. The existing
SSE client remains the default for the pinned LFM2.5 runner.

The client is deliberately turn-oriented: the app sends a completed user WAV,
commits it, and streams the response. A persistent socket keeps conversation
context between turns until the app releases it. llama.cpp holds that socket
as a processing task with 0 decoded tokens, so an idle UI closes it and the
next turn reconnects. `first=True` opens a fresh socket, which is how the app
expresses a context reset after an interruption.
"""
import base64
import collections
import io
import json
import os
import select
import socket
import threading
import time
import urllib.parse
import wave

import numpy as np

try:
    import websocket
except ImportError:  # Kept optional so the HTTP path has no new hard dependency.
    websocket = None

from client import CHAT_SYS, TTS_VOICE, Turn
from audio_utils import (
    f32_to_pcm16_bytes,
    pcm16_bytes_to_f32,
    resample_linear_f32,
)


class RealtimeClient:
    def __init__(self, url=None, timeout=120, max_output_tokens=512,
                 deadline=None, connect_deadline=None, rolling_context=None,
                 max_context_turns=None):
        if websocket is None:
            raise RuntimeError('Realtime transport needs websocket-client')
        self.url = url or os.getenv('LOCALVOICE_REALTIME',
                                   'ws://127.0.0.1:8080/v1/realtime')
        self.base = self.url
        self.timeout = float(timeout)
        self.deadline_s = float(deadline if deadline is not None else
                                os.getenv('LOCALVOICE_REALTIME_DEADLINE', self.timeout))
        self.connect_deadline_s = float(
            connect_deadline if connect_deadline is not None else
            os.getenv('LOCALVOICE_REALTIME_CONNECT_DEADLINE', min(self.timeout, 10.0)))
        default_max = int(os.getenv('LOCALVOICE_MAX_OUTPUT_TOKENS', max_output_tokens or 1024))
        self.max_output_tokens = default_max
        if rolling_context is None:
            self.rolling_context = os.getenv(
                'LOCALVOICE_ROLLING_CONTEXT', '0').strip().lower() in (
                '1', 'true', 'yes', 'on')
        else:
            self.rolling_context = bool(rolling_context)
        if max_context_turns is None:
            try:
                self.max_context_turns = max(
                    1, int(os.getenv('LOCALVOICE_CLIENT_CONTEXT_TURNS', '8')))
            except ValueError:
                self.max_context_turns = 8
        else:
            self.max_context_turns = max(1, int(max_context_turns))
        self._context_turns = 0
        self._rolling_turns = collections.deque(maxlen=4)
        self._preserve_rolling_on_first = False
        self._pending_user_transcript = ""
        self._idle_context = ""
        self.sample_rate = 24000
        self.output_sample_rate = 24000
        self.request_lock = threading.Lock()
        self._lock = threading.Lock()
        self._ws = None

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
            self._pending_user_transcript = ""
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
        self._preserve_rolling_on_first = False
        self._pending_user_transcript = ''

    def _effective_system_prompt(self, base_prompt=None, rollover_summary=''):
        base = base_prompt if base_prompt is not None else CHAT_SYS
        summary = rollover_summary or (self.rolling_context_summary() if self.rolling_context and self._preserve_rolling_on_first else '')
        if summary:
            return f"{base}\n\nPrior conversation context:\n{summary}"
        return base

    # -- transport -------------------------------------------------------
    def _connect(self, instructions, modalities, max_tokens, deadline_s=None):
        """Open and handshake within one total elapsed bound.

        A per-recv timeout is not enough: a server that accepts the socket but
        never sends `session.updated` would otherwise hold the request lock
        indefinitely.
        """
        limit = self.connect_deadline_s if deadline_s is None else float(deadline_s)
        started = time.perf_counter()
        ws = websocket.create_connection(
            self.url, timeout=max(.05, min(self.timeout, limit)))
        try:
            if time.perf_counter() - started >= limit:
                raise TimeoutError('Realtime handshake timed out.')
            ws.settimeout(max(.01, min(.2, limit)))
            created = self._recv_until(ws, started, limit)
            if created.get('type') == 'error':
                raise RuntimeError(self._error_text(created))
            ws.send(json.dumps({'type': 'session.update', 'session': {
                'instructions': instructions,
                'output_modalities': list(modalities),
                'max_output_tokens': int(max_tokens),
            }}))
            while True:
                event = self._recv_until(ws, started, limit)
                if event.get('type') == 'error':
                    raise RuntimeError(self._error_text(event))
                if event.get('type') == 'session.updated':
                    break
            ws.settimeout(.2)
            return ws
        except Exception:
            try:
                ws.close()
            except Exception:
                pass
            raise

    @staticmethod
    def _recv_until(ws, started, limit):
        while True:
            if time.perf_counter() - started >= limit:
                raise TimeoutError('Realtime handshake timed out.')
            try:
                return json.loads(ws.recv())
            except (websocket.WebSocketTimeoutException, socket.timeout, TimeoutError):
                continue

    @staticmethod
    def _is_socket_alive(ws):
        if ws is None or not getattr(ws, 'connected', True) or getattr(ws, 'closed', False):
            return False
        sock = getattr(ws, 'sock', None)
        if sock is None:
            return True
        try:
            r, _, _ = select.select([sock], [], [], 0)
            if r:
                peek = sock.recv(1, socket.MSG_PEEK)
                if not peek:
                    return False
        except Exception:
            return False
        return True

    def _ensure(self, first):
        with self._lock:
            rollover_summary = ''
            if first:
                self._idle_context = ''
                saved_pending = self._pending_user_transcript
                self._context_turns = 0
                if self._preserve_rolling_on_first:
                    self._preserve_rolling_on_first = False
                    if self.rolling_context:
                        rollover_summary = self.rolling_context_summary()
                else:
                    self.clear_rolling_context()
                if saved_pending:
                    self._pending_user_transcript = saved_pending
                if self._ws is not None:
                    self._close_locked()
            elif self._ws is not None and self._context_turns >= self.max_context_turns:
                if self.rolling_context:
                    rollover_summary = self.rolling_context_summary()
                self._close_locked()
                self._context_turns = 0
            elif self._ws is not None and not self._is_socket_alive(self._ws):
                if self.rolling_context:
                    rollover_summary = self.rolling_context_summary()
                self._close_locked()
            if self._ws is None:
                if not rollover_summary and self._idle_context:
                    rollover_summary = self._idle_context
                    self._idle_context = ''
                instructions = self._effective_system_prompt(rollover_summary=rollover_summary)
                self._ws = self._connect(instructions, ('text', 'audio'),
                                         self.max_output_tokens)
            return self._ws

    def _close_locked(self):
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def release_idle_slot(self):
        """Close an idle conversation socket so the single model slot is free.

        llama.cpp keeps the open socket as a processing task with 0 decoded
        tokens. A turn that already holds ``request_lock`` is left untouched.
        """
        if not self.request_lock.acquire(blocking=False):
            return False
        try:
            with self._lock:
                if self._ws is None:
                    return False
                summary = self.rolling_context_summary()
                if summary:
                    self._idle_context = summary
                self._context_turns = 0
                self._close_locked()
            return True
        finally:
            self.request_lock.release()

    def close(self):
        with self._lock:
            self._close_locked()

    def health(self):
        try:
            parsed = urllib.parse.urlparse(self.url)
            host = parsed.hostname or '127.0.0.1'
            port = parsed.port or 8080
            with socket.create_connection((host, port), timeout=1):
                return True
        except (OSError, ValueError):
            return False

    # -- events ----------------------------------------------------------
    @staticmethod
    def _error_text(event):
        error = event.get('error') or {}
        return str(error.get('message') or error or 'The realtime server reported an error.')

    def _audio(self_or_pcm, pcm_bytes=None):
        if pcm_bytes is None:
            raw = self_or_pcm
            self_obj = None
        else:
            self_obj = self_or_pcm
            raw = pcm_bytes
        if isinstance(raw, str):
            pcm = base64.b64decode(raw, validate=True)
        elif isinstance(raw, (bytes, bytearray)):
            try:
                pcm = base64.b64decode(raw, validate=True)
            except Exception:
                pcm = bytes(raw)
        else:
            pcm = bytes(raw)
        audio = pcm16_bytes_to_f32(pcm)
        out_rate = getattr(self_obj, 'output_sample_rate', 24000)
        dst_rate = getattr(self_obj, 'sample_rate', 24000)
        if out_rate != dst_rate:
            audio = resample_linear_f32(audio, out_rate, dst_rate)
        return audio

    def _send(self, ws, payload):
        ws.send(json.dumps(payload))

    def _stream(self, ws, turn, on_audio=None):
        if not turn.t_req:
            turn.t_req = time.perf_counter()
        deadline = turn.t_req + self.deadline_s
        while not turn.cancel.is_set():
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                # Set the observable field before raising so a direct caller
                # that catches the exception still sees the failed turn.
                turn.error = 'The realtime response timed out.'
                raise TimeoutError(turn.error)
            try:
                ws.settimeout(max(.01, min(.2, remaining)))
            except Exception:
                pass
            try:
                raw = ws.recv()
            except (websocket.WebSocketTimeoutException, socket.timeout, TimeoutError):
                continue
            except Exception as exc:
                if turn.cancel.is_set():
                    return
                raise
            elapsed = time.perf_counter() - turn.t_req
            if turn.first_event is None:
                turn.first_event = elapsed
            event = json.loads(raw)
            kind = event.get('type')
            if kind == 'error':
                raise RuntimeError(self._error_text(event))
            if kind == 'response.created':
                turn.headers_s = elapsed
                continue
            if kind == 'response.output_text.delta':
                delta = event.get('delta') or ''
                if delta:
                    turn.text_parts.append(delta)
                    if turn.degenerate:
                        raise RuntimeError('The reply became repetitive. Please try again.')
                continue
            if kind == 'response.output_audio.delta':
                audio = self._audio(event.get('delta') or '')
                if turn.ttft is None:
                    turn.ttft = elapsed
                turn.audio_frames += 1
                turn.audio_samples += len(audio)
                if on_audio is not None and len(audio):
                    on_audio(audio)
                continue
            if kind == 'response.done':
                response = event.get('response') or {}
                status = response.get('status')
                if status == 'incomplete':
                    turn.finish_reason = 'length'
                elif status in {'failed', 'cancelled'}:
                    if status == 'cancelled' and turn.cancel.is_set():
                        return
                    raise RuntimeError(self._response_error(response, status))
                else:
                    turn.finish_reason = 'stop'
                return
        # Cancellation observed while waiting. Ask the server to stop if the
        # socket is still usable; the next turn reconnects with first=True.
        try:
            self._send(ws, {'type': 'response.cancel'})
        except Exception:
            pass

    @staticmethod
    def _response_error(response, status):
        details = response.get('status_details')
        if not isinstance(details, dict):
            details = {}
        error = details.get('error') or response.get('error') or {}
        if isinstance(error, dict):
            message = error.get('message')
        else:
            message = error
        return str(message or ('The realtime response was cancelled.'
                               if status == 'cancelled' else
                               'The realtime response failed.'))


    def _audio_input(self, wav_bytes):
        try:
            with wave.open(io.BytesIO(wav_bytes)) as wav:
                channels = wav.getnchannels()
                width = wav.getsampwidth()
                rate = wav.getframerate()
                if width != 2:
                    raise ValueError('expected 16-bit PCM WAV')
                raw = wav.readframes(wav.getnframes())
        except (wave.Error, EOFError) as exc:
            raise ValueError(f"Invalid RIFF/WAVE header: {exc}") from exc

        samples = pcm16_bytes_to_f32(raw)
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        if rate != 16000:
            samples = resample_linear_f32(samples, rate, 16000)
        return f32_to_pcm16_bytes(samples)

    def chat_turn(self, wav_bytes, turn, first, max_tokens=None,
                  on_audio=None, require_audio=True, _attempt=1, _text_input=None):
        failed = False
        with self.request_lock:
            ws = None
            try:
                if turn.cancel.is_set():
                    return
                # Decode inside the guarded region: an invalid/truncated WAV
                # must still set turn.error and turn.done for the app.
                pcm = self._audio_input(wav_bytes) if _text_input is None else None
                if turn.request_observer is not None:
                    payload = dict(transport='realtime', url=self.url,
                                   max_tokens=int(max_tokens or self.max_output_tokens))
                    if _text_input is None:
                        payload['audio_bytes'] = len(wav_bytes)
                    else:
                        payload['text'] = _text_input
                    turn.request_observer(payload)
                turn.t_req = time.perf_counter()
                ws = self._ensure(first)
                if turn.cancel.is_set():
                    return
                if _text_input is None:
                    for offset in range(0, len(pcm), 6400):
                        if turn.cancel.is_set():
                            return
                        chunk = pcm[offset:offset + 6400]
                        self._send(ws, {'type': 'input_audio_buffer.append',
                                        'audio': base64.b64encode(chunk).decode()})
                else:
                    self._send(ws, {'type': 'conversation.item.create', 'item': {
                        'type': 'message', 'role': 'user',
                        'content': [{'type': 'input_text', 'text': _text_input}]}})
                if turn.cancel.is_set():
                    return
                if _text_input is None:
                    self._send(ws, {'type': 'input_audio_buffer.commit'})
                self._send(ws, {'type': 'response.create', 'response': {
                    'output_modalities': ['text', 'audio'],
                    'max_output_tokens': int(max_tokens or self.max_output_tokens)}})
                self._stream(ws, turn, on_audio=on_audio)
                if (require_audio and not turn.cancel.is_set() and not turn.error
                        and not turn.audio_samples):
                    turn.error = ('The reply reached its length limit before producing audio.'
                                  if turn.truncated else
                                  'The server returned no audio. Please try again.')
                if not failed and not turn.cancel.is_set() and not turn.error:
                    self._context_turns += 1
                    self._record_rolling_turn(_text_input, turn.text)
            except Exception as exc:
                failed = True
                if not turn.cancel.is_set():
                    is_conn_error = isinstance(exc, (
                        ConnectionResetError,
                        ConnectionAbortedError,
                        BrokenPipeError,
                    )) or (websocket is not None and isinstance(exc, (
                        websocket.WebSocketConnectionClosedException,
                        websocket.WebSocketBadStatusException,
                    ))) or (isinstance(exc, OSError) and (
                        getattr(exc, 'winerror', None) in (10053, 10054, 10038) or
                        getattr(exc, 'errno', None) in (10053, 10054, 10038)
                    ))
                    if is_conn_error and not first and _attempt == 1:
                        self.close()
                        turn.text_parts.clear()
                        turn.audio_frames = 0
                        turn.audio_samples = 0
                        turn.first_event = None
                        turn.headers_s = None
                        turn.ttft = None
                        turn.error = None
                        return self.chat_turn(wav_bytes, turn, first=True, max_tokens=max_tokens,
                                              on_audio=on_audio, require_audio=require_audio,
                                              _attempt=2, _text_input=_text_input)
                if not turn.cancel.is_set() and not turn.error:
                    turn.error = str(exc) or type(exc).__name__
            finally:
                # A transport error leaves the socket state unknown. Drop it
                # so the next turn reconnects rather than reusing a silent or
                # half-consumed stream. Intentional cancellation does the same
                # because a partial server response remains in context.
                if failed or turn.cancel.is_set():
                    self.close()
                turn.done.set()

    def chat_text(self, text, turn, first, max_tokens=None, on_audio=None, require_audio=True):
        return self.chat_turn(b'', turn, first, max_tokens, on_audio, require_audio,
                              _text_input=text)

    def tts(self, text, turn, max_tokens=128, on_audio=None):
        """One-shot speech synthesis; does not touch the conversation socket."""
        ws = None
        try:
            turn.t_req = time.perf_counter()
            ws = self._connect(TTS_VOICE, ('audio',), max_tokens)
            self._send(ws, {'type': 'conversation.item.create', 'item': {
                'type': 'message', 'role': 'user',
                'content': [{'type': 'input_text', 'text': text}]}})
            self._send(ws, {'type': 'response.create', 'response': {
                'output_modalities': ['audio'],
                'max_output_tokens': int(max_tokens)}})
            self._stream(ws, turn, on_audio=on_audio)
        except Exception as exc:
            if not turn.cancel.is_set() and not turn.error:
                turn.error = str(exc) or type(exc).__name__
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass
            turn.done.set()
