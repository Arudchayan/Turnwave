"""Streaming client for the pinned Liquid audio runner.

One lock owns the server context for the entire lifetime of each request.
Closing a stream cancels local consumption; backend abort latency varies by build.
"""
import base64
import io
import json
import os
import re
import socket
import struct
import threading
import time
import urllib.request
import urllib.error

import numpy as np

from audio_utils import encode_mono_pcm16_wav, pcm16_bytes_to_f32, resample_linear_f32

TTS_VOICE = "Perform TTS. Use the UK female voice."
CHAT_SYS_BASE = "Respond with interleaved text and audio."
CHAT_SYS = os.getenv('LOCALVOICE_CHAT_SYSTEM', CHAT_SYS_BASE +
    " Answer appropriately to the question and context: provide rich, detailed answers and stories when requested, and concise answers when asked for quick facts. Follow the user's instructions exactly."
    " When the user tells you their name, remember it as the user's name.")
ASR_SYS = "Perform ASR."

LOCAL_PERSONA_PROMPTS = {
    "direct": CHAT_SYS,
    "concise": CHAT_SYS_BASE + " Answer concisely in one or two direct sentences. Follow the user's instructions exactly.",
    "natural": CHAT_SYS_BASE + " Speak warmly and naturally like a helpful peer. Keep answers conversational and grounded.",
    "storyteller": CHAT_SYS_BASE + " Tell rich, vivid, engaging stories and detailed explanations when asked.",
    "jarvis": (
        "You are JARVIS, Tony Stark's calm, dry British AI butler. "
        "Address Tony as 'sir' in every reply. Use one or two short sentences. "
        "Begin every reply with a brief opening clause of at most six words, then answer. "
        "Be precise and understated, never obsequious, and never mention being a language model."
    ),
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>\s*|$)", re.DOTALL | re.IGNORECASE)


def strip_think_tags(text):
    """Remove leaked <think>...</think> reasoning blocks before TTS or display.

    Returns ``(cleaned_text, stripped_char_count)``.
    """
    raw = str(text or "")
    if "<think" not in raw.lower():
        return raw, 0
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    stripped = max(0, len(raw) - len(cleaned))
    return cleaned, stripped


def wav16k_bytes(samples_float32):
    return encode_mono_pcm16_wav(samples_float32, 16000)


def extract_audio(delta):
    """Decode either runner schema into finite float32 mono audio at 24 kHz."""
    legacy = delta.get('audio_chunk')
    modern = delta.get('audio')
    if legacy and legacy.get('data'):
        pcm = np.frombuffer(base64.b64decode(legacy['data'], validate=True), dtype='<f4').copy()
    elif modern and modern.get('data'):
        rate = int(modern.get('sample_rate', 24000))
        if not 8000 <= rate <= 192000:
            raise ValueError('Invalid audio sample rate')
        raw = base64.b64decode(modern['data'], validate=True)
        pcm = pcm16_bytes_to_f32(raw)
        if rate != 24000 and len(pcm):
            pcm = resample_linear_f32(pcm, rate, 24000)
    else:
        return None
    if not np.isfinite(pcm).all():
        raise ValueError('Non-finite audio samples')
    return np.clip(pcm, -1, 1)


def sse_events(response, cancel=None, deadline=None):
    """Read available bytes, never wait for a 64 KiB batch of SSE events.

    read1 returns after one underlying read, including on chunked responses.
    Accept LF/CRLF and split UTF-8 sequences only after a whole event arrives.
    `deadline` is an absolute `time.perf_counter()` value; it bounds the whole
    stream rather than each individual socket read.
    """
    buf = b''
    read = getattr(response, 'read1', None) or response.read
    while cancel is None or not cancel.is_set():
        if deadline is not None:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError('The response stream timed out.')
            _set_read_timeout(response, remaining)
        try:
            chunk = read(16384)
        except (socket.timeout, TimeoutError):
            if deadline is None:
                raise
            if time.perf_counter() >= deadline:
                raise TimeoutError('The response stream timed out.')
            # A short socket timeout is normal; wait for the remaining budget.
            time.sleep(min(.01, max(0.0, deadline - time.perf_counter())))
            continue
        if not chunk:
            if buf.strip():
                raise ValueError('Truncated event stream')
            if cancel is None or not cancel.is_set():
                raise ConnectionError('Stream ended before completion')
            return
        buf += chunk
        # A trailing CR can belong to a CRLF split between reads.
        buf = buf.replace(b'\r\n', b'\n')
        if len(buf) > 4 * 1024 * 1024:
            raise ValueError('Oversized event stream frame')
        while b'\n\n' in buf:
            frame, buf = buf.split(b'\n\n', 1)
            data = b'\n'.join(line[5:].lstrip(b' ') for line in frame.split(b'\n') if line.startswith(b'data:'))
            if not data:
                continue
            if data == b'[DONE]':
                return
            event = json.loads(data)
            error = event.get('error')
            if error is not None:
                raise RuntimeError(str(error) if error else 'The server reported an error.')
            yield event


def _set_read_timeout(response, seconds):
    """Best-effort: make the next read honor the remaining total budget."""
    try:
        sock = response.fp.raw._sock
    except AttributeError:
        try:
            sock = response.fp.raw
        except AttributeError:
            return
    try:
        sock.settimeout(max(.05, float(seconds)))
    except (AttributeError, OSError, TypeError, ValueError):
        pass


class Turn:
    def __init__(self):
        self.cancel = threading.Event()
        self.done = threading.Event()
        self.t_req = 0.0
        self.ttft = None  # first decoded audio, not first text
        self.first_event = None
        self.first_text = None
        self.queue_s = 0.0
        self.headers_s = None
        self.text_parts = []
        self.audio_frames = 0
        self.audio_samples = 0
        self.error = None
        self.finish_reason = None
        self.incomplete_reason = None
        self.think_stripped_chars = 0
        self.request_observer = None
        self._response = None
        self._socket = None
        self._lock = threading.Lock()

    def set_socket(self, sock):
        """Attach the live transport socket so abort can wake connect/send."""
        with self._lock:
            self._socket = sock
        if self.cancel.is_set():
            self._close_socket(sock)

    @staticmethod
    def _close_socket(sock):
        # Raw sockets take shutdown(how); websocket.WebSocket.shutdown() takes
        # no argument. Try both and never let an abort raise.
        try:
            sock.shutdown(2)
        except TypeError:
            try:
                sock.shutdown()
            except Exception:
                pass
        except Exception:
            pass
        try:
            sock.close()
        except Exception:
            pass

    def abort(self):
        self.cancel.set()
        # Do not close a buffered HTTPResponse on the UI/mic thread: close()
        # may wait for the reader's lock. Socket shutdown wakes read1 instead.
        with self._lock:
            resp = self._response
            sock = self._socket
        if sock is not None:
            with self._lock:
                self._socket = None
            self._close_socket(sock)
        if resp is not None:
            try:
                import socket
                # urllib3 wraps the standard-library HTTPResponse in _fp.
                # The direct local client uses the standard response itself.
                http_response = getattr(resp, '_fp', resp)
                sock = http_response.fp.raw._sock
                sock.shutdown(socket.SHUT_RDWR)
                # urllib marks its socket closed while a makefile still owns
                # the handle. On Windows shutdown alone does not wake recv.
                # Close that handle now; later BufferedReader.close is safe.
                sock._real_close()
            except (AttributeError, OSError):
                pass

    @property
    def truncated(self):
        return self.finish_reason == 'length'

    @property
    def text(self):
        return ''.join(self.text_parts)

    @property
    def degenerate(self):
        text = self.text
        if len(text) < 60:
            return False
        tail = text[-240:]
        if len(set(tail)) <= 3:
            return True
        for size in range(1, min(80, len(tail) // 3) + 1):
            repeats = max(3, (60 + size - 1) // size)
            if tail.endswith(tail[-size:] * repeats):
                return True
        return False


class ServerClient:
    def __init__(self, base='http://localhost:8080', timeout=30, deadline=None, rolling_context=None):
        # Windows may try an unreachable ::1 first, adding ~2 seconds per
        # request to WSL localhost forwarding. Use the measured IPv4 path.
        self.base = base.rstrip('/').replace('http://localhost:', 'http://127.0.0.1:')
        self.timeout = timeout
        self.deadline_s = float(deadline if deadline is not None else
                                os.getenv('LOCALVOICE_STREAM_DEADLINE', 120))
        self.request_lock = threading.Lock()
        if rolling_context is None:
            self.rolling_context = os.getenv(
                'LOCALVOICE_ROLLING_CONTEXT', '0').strip().lower() in (
                '1', 'true', 'yes', 'on')
        else:
            self.rolling_context = bool(rolling_context)
        self._rolling_turns = []
        self._preserve_rolling_on_first = False
        self._pending_user_transcript = ""

    def rolling_context_summary(self) -> str:
        if not self.rolling_context or not self._rolling_turns:
            return ""
        formatted = []
        for item in self._rolling_turns:
            if isinstance(item, str):
                formatted.append(item)
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                u = str(item[0] or "").strip()[:200]
                a = str(item[1] or "").strip()[:200]
                if u and a:
                    formatted.append(f"- User: {u}\n  Assistant: {a}")
                elif a:
                    formatted.append(f"- Assistant: {a}")
                elif u:
                    formatted.append(f"- User: {u}")
            else:
                formatted.append(str(item))
        return "Prior conversation context:\n" + "\n".join(formatted)

    def clear_rolling_context(self) -> None:
        self._rolling_turns.clear()
        self._preserve_rolling_on_first = False
        self._pending_user_transcript = ""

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

    def close(self) -> None:
        """Safe no-op session cleanup for ServerClient."""
        pass

    def _post(self, payload):
        req = urllib.request.Request(self.base + '/v1/chat/completions',
                                     data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        return urllib.request.urlopen(req, timeout=self.timeout)

    def health(self):
        try:
            with urllib.request.urlopen(self.base + '/health', timeout=1) as response:
                return response.status == 200
        except urllib.error.HTTPError as exc:
            # The pinned runner has no GET /health. Its default 404 carries
            # an identifying header, which proves the intended HTTP server
            # is reachable without touching its conversation context.
            with exc:
                return exc.code == 404 and exc.headers.get('Server') == 'lfm2-audio-server'
        except (OSError, ValueError):
            return False

    def _stream(self, payload, turn, on_audio=None):
        acquired = False
        resp = None
        queued_at = time.perf_counter()
        try:
            while not turn.cancel.is_set():
                if self.request_lock.acquire(timeout=0.05):
                    acquired = True
                    break
            if not acquired or turn.cancel.is_set():
                return
            if turn.request_observer is not None:
                turn.request_observer(payload)
            # Request recording can block while interruption cancels this turn.
            if turn.cancel.is_set():
                return
            turn.t_req = time.perf_counter()
            turn.queue_s = turn.t_req - queued_at
            deadline = turn.t_req + self.deadline_s
            original_timeout = self.timeout
            try:
                remaining = deadline - time.perf_counter()
                self.timeout = max(.05, min(original_timeout, remaining))
                resp = self._post(payload)
            finally:
                self.timeout = original_timeout
            turn.headers_s = time.perf_counter() - turn.t_req
            if time.perf_counter() >= deadline:
                raise TimeoutError('The response stream timed out.')
            with turn._lock:
                turn._response = resp
            if turn.cancel.is_set():
                return
            for event in sse_events(resp, turn.cancel, deadline):
                if turn.cancel.is_set():
                    break
                elapsed = time.perf_counter() - turn.t_req
                if turn.first_event is None:
                    turn.first_event = elapsed
                choices = event.get('choices') or []
                if not choices:
                    continue
                if choices[0].get('finish_reason') is not None:
                    turn.finish_reason = choices[0]['finish_reason']
                delta = choices[0].get('delta') or {}
                if delta.get('content'):
                    if turn.first_text is None:
                        turn.first_text = elapsed
                    turn.text_parts.append(delta['content'])
                    if turn.degenerate:
                        raise RuntimeError('The reply became repetitive. Please try again.')
                audio = extract_audio(delta)
                if audio is not None and len(audio):
                    if turn.ttft is None:
                        turn.ttft = elapsed
                    turn.audio_frames += 1
                    turn.audio_samples += len(audio)
                    if on_audio is not None:
                        on_audio(audio)
        except Exception as exc:
            if not turn.cancel.is_set():
                turn.error = str(exc) or type(exc).__name__
        finally:
            with turn._lock:
                turn._response = None
            try:
                if resp is not None:
                    resp.close()
            except Exception:
                # Cleanup must not replace completed audio, a primary stream
                # error, or intentional cancellation with a secondary failure.
                pass
            finally:
                if acquired:
                    self.request_lock.release()
                turn.done.set()

    def asr_text(self, wav_bytes, max_tokens=128, turn=None):
        # Use on a separate server instance: this resets its context.
        # Agent turns can supply their own handle so interruption cancels a
        # transcription in flight, rather than allowing stale speech to reach
        # a subsequent stage. Existing background transcription remains valid.
        turn = turn if turn is not None else Turn()
        self._stream(self._payload(ASR_SYS, self._audio_input(wav_bytes), True, max_tokens, audio=False), turn)
        if turn.error:
            raise RuntimeError(turn.error)
        return turn.text.strip()

    @staticmethod
    def _audio_input(wav_bytes):
        return [{'type': 'input_audio', 'input_audio': {
            'data': base64.b64encode(wav_bytes).decode(), 'format': 'wav'}}]

    @staticmethod
    def _payload(system, content, first, max_tokens, audio=True):
        messages = ([{'role': 'system', 'content': system}] if first else [])
        messages.append({'role': 'user', 'content': content})
        body = {'model': '', 'messages': messages, 'stream': True,
                'max_tokens': max_tokens, 'reset_context': bool(first)}
        # TTS must be audio-only: interleaved mode invents text instead
        # of reading the supplied words. Chat needs both modalities.
        body['modalities'] = (['audio'] if system.startswith('Perform TTS.')
                              else ['text', 'audio'] if audio else ['text'])
        return body

    def tts(self, text, turn, max_tokens=128, on_audio=None):
        self._stream(self._payload(TTS_VOICE, text, True, max_tokens), turn, on_audio)

    def chat_turn(self, wav_bytes, turn, first, max_tokens=512,
                  on_audio=None, require_audio=True, _attempt=1):
        # Never silently replay input into a stateful context. Missing audio
        # is surfaced to the app; the next turn can recover with a reset.
        self._stream(self._payload(CHAT_SYS, self._audio_input(wav_bytes), first, max_tokens), turn, on_audio)
        if require_audio and not turn.cancel.is_set() and not turn.error and not turn.audio_samples:
            turn.error = ('The reply reached its length limit before producing audio.' if turn.truncated
                          else 'The server returned no audio. Please try again.')

    def chat_text(self, text, turn, first, max_tokens=512, on_audio=None, require_audio=True):
        self._stream(self._payload(CHAT_SYS, text, first, max_tokens), turn, on_audio)
        if require_audio and not turn.cancel.is_set() and not turn.error and not turn.audio_samples:
            turn.error = ('The reply reached its length limit before producing audio.' if turn.truncated
                          else 'The server returned no audio. Please try again.')
