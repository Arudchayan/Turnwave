"""An idle UI must not leave llama.cpp's only slot on a 0-token task.

The fake server models one slot: a realtime socket that has finished its
reply stays "processing" with 0 decoded tokens until the socket closes, and
``/tts`` waits while any socket holds the slot.
"""
import base64
import json
import pathlib
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import websocket

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from app import Assistant
from client import Turn
from lfm3_client import LFM3Client
from realtime_client import RealtimeClient
from test_realtime import FakeFront, FakeMic, FakePlayer, wait_for


REPLY = 'The bench is clear.'
UNDERNEATH = 'The reactor log is on the bench.'


class OneSlot:
    def __init__(self):
        self._lock = threading.Lock()
        self._sessions = {}
        self._next = 0
        self.saw_idle_reservation = False

    def open(self):
        with self._lock:
            self._next += 1
            self._sessions[self._next] = {'n_decoded': 0}
            return self._next

    def add_tokens(self, sid, count):
        with self._lock:
            row = self._sessions.get(sid)
            if row is not None:
                row['n_decoded'] += count

    def reserve_idle(self, sid):
        """Finished reply, socket still open: processing, 0 decoded tokens."""
        with self._lock:
            row = self._sessions.get(sid)
            if row is None:
                return
            row['n_decoded'] = 0
            self.saw_idle_reservation = True

    def close(self, sid):
        with self._lock:
            self._sessions.pop(sid, None)

    def busy(self):
        with self._lock:
            return bool(self._sessions)

    def zero_token_tasks(self):
        with self._lock:
            return [
                {'id': sid, 'state': 'processing', 'n_decoded': 0}
                for sid, row in self._sessions.items()
                if row['n_decoded'] == 0
            ]

    def wait_free(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                if not self._sessions:
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)


class SlotSocket:
    def __init__(self, server, sid):
        self.server = server
        self.sid = sid
        self.incoming = queue.Queue()
        self.closed = False
        self._timeout = 1.0
        self.incoming.put({
            'type': 'session.created',
            'session': {'audio': {
                'input': {'format': {'rate': 16000}},
                'output': {'format': {'rate': 24000}},
            }},
        })

    def settimeout(self, value):
        try:
            self._timeout = 1.0 if value is None else max(0.01, float(value))
        except (TypeError, ValueError):
            self._timeout = 1.0

    def recv(self):
        if self.closed:
            raise websocket.WebSocketConnectionClosedException('closed')
        try:
            item = self.incoming.get(timeout=self._timeout)
        except queue.Empty:
            raise websocket.WebSocketTimeoutException('timed out')
        if item is None:
            raise websocket.WebSocketConnectionClosedException('closed')
        return json.dumps(item)

    def send(self, message):
        event = json.loads(message)
        kind = event.get('type')
        if kind == 'session.update':
            session = event.get('session') or {}
            with self.server._lock:
                self.server.instructions.append(session.get('instructions') or '')
            self.incoming.put({'type': 'session.updated'})
            return
        if kind != 'response.create':
            return
        self.server.response_started.set()
        self.server.slot.add_tokens(self.sid, 1)
        if not self.server.allow_response.wait(3):
            self.incoming.put({'type': 'error', 'error': {'message': 'held too long'}})
            return
        self.incoming.put({'type': 'response.output_text.delta', 'delta': REPLY})
        pcm = np.full(2400, 1000, dtype='<i2').tobytes()
        self.incoming.put({
            'type': 'response.output_audio.delta',
            'delta': base64.b64encode(pcm).decode('ascii'),
        })
        self.incoming.put({'type': 'response.done', 'response': {'status': 'completed'}})
        self.server.slot.reserve_idle(self.sid)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.server.slot.close(self.sid)
        self.incoming.put(None)


class SlotServer:
    def __init__(self):
        self.slot = OneSlot()
        self.allow_response = threading.Event()
        self.allow_response.set()
        self.response_started = threading.Event()
        self.instructions = []
        self.tts_inputs = []
        self.tts_waits = []
        self.connects = 0
        self._lock = threading.Lock()
        handler = self._handler()
        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        self.httpd.slot_server = self
        self.port = self.httpd.server_address[1]
        self.base = 'http://127.0.0.1:%d' % self.port
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def connect(self, *args, **kwargs):
        sid = self.slot.open()
        with self._lock:
            self.connects += 1
        return SlotSocket(self, sid)

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.split('?')[0] != '/health':
                    self.send_error(404)
                    return
                body = b'ok'
                self.send_response(200)
                self.send_header('Content-Type', 'text/plain')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get('Content-Length') or 0)
                raw = self.rfile.read(length) if length else b''
                if self.path.split('?')[0] != '/tts':
                    self.send_error(404)
                    return
                try:
                    payload = json.loads(raw.decode('utf-8'))
                except (UnicodeError, json.JSONDecodeError):
                    self.send_error(400)
                    return
                started = time.monotonic()
                free = server.slot.wait_free(2.0)
                server.tts_waits.append(time.monotonic() - started)
                server.tts_inputs.append(payload.get('input'))
                if not free:
                    self.send_error(503)
                    return
                body = np.full(2400, 0.25, np.float32).tobytes()
                self.send_response(200)
                self.send_header(
                    'Content-Type',
                    'audio/pcm; rate=24000; encoding=float; bits=32')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *args):
                return

        return Handler

    def stop(self):
        self.allow_response.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(2)


def _quiet_env(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    monkeypatch.setenv('LOCALVOICE_FLOOR_MODE', 'deferred')
    for name in (
            'LOCALVOICE_EOT_MODEL', 'LOCALVOICE_JARVIS', 'LOCALVOICE_AGENT',
            'LOCALVOICE_COVER_PHRASE', 'LOCALVOICE_SPEAKER_REF',
            'LOCALVOICE_CAPTURED_SPEAKER_REF', 'LOCALVOICE_PROFILE',
            'LOCALVOICE_TTS_SPEAKER_REF'):
        monkeypatch.delenv(name, raising=False)


def _patch_sockets(monkeypatch, server):
    monkeypatch.setattr(
        'realtime_client.websocket.create_connection', server.connect)
    monkeypatch.setattr(
        'lfm3_client.websocket.create_connection', server.connect)


def _assistant(server, client):
    app = Assistant(
        mic=FakeMic(), player=FakePlayer(), front=FakeFront(), client=client,
        start_muted=True, floor_mode='deferred')
    app.thermal_backoff_s = 0
    app._loop = lambda: None
    return app


def _speak(base, text):
    speaker = LFM3Client(base, timeout=1.0)
    turn = Turn()
    started = time.monotonic()
    try:
        speaker.tts(text, turn)
    finally:
        speaker.close()
    return turn, time.monotonic() - started


def _assert_tts_unblocked(server, base):
    before = len(server.tts_inputs)
    turn, elapsed = _speak(base, UNDERNEATH)
    assert turn.error is None, turn.error
    assert turn.audio_samples == 2400
    assert elapsed < 0.8
    assert server.tts_inputs[before:] == [UNDERNEATH]
    assert server.tts_waits[before] < 0.3


def test_idle_realtime_ui_releases_the_zero_token_slot(monkeypatch):
    _quiet_env(monkeypatch)
    server = SlotServer()
    app = None
    try:
        _patch_sockets(monkeypatch, server)
        client = RealtimeClient(
            'ws://127.0.0.1:%d/v1/realtime' % server.port,
            timeout=8, deadline=8, connect_deadline=3)
        app = _assistant(server, client)
        app._startup()
        assert app.status == 'listening'
        assert app.duplex_mode == 'full'
        assert app._generation_lock.acquire(blocking=False) is True
        app._generation_lock.release()
        assert any(event['event'] == 'audio_warmup' and event['ok']
                   for event in app.diagnostics.recent())
        assert server.connects >= 2
        assert server.slot.saw_idle_reservation is True
        assert client._ws is None
        assert server.slot.zero_token_tasks() == []
        assert server.slot.busy() is False
        _assert_tts_unblocked(server, server.base)

        first = app.submit_text('Where is the reactor log?')
        wait_for(lambda: first.playback_closed.is_set() and app._active is None
                 and not server.slot.busy())
        assert client._ws is None
        assert server.slot.zero_token_tasks() == []
        second = app.submit_text('And the bench?')
        wait_for(lambda: second.playback_closed.is_set() and app._active is None
                 and not server.slot.busy())
        assert REPLY in server.instructions[-1]
        assert client._ws is None
        assert server.slot.zero_token_tasks() == []
        _assert_tts_unblocked(server, server.base)
    finally:
        server.allow_response.set()
        if app is not None:
            app.close()
        server.stop()


def test_idle_lfm3_ui_releases_the_slot_for_jarvis_tts(monkeypatch):
    _quiet_env(monkeypatch)
    server = SlotServer()
    app = None
    try:
        _patch_sockets(monkeypatch, server)
        client = LFM3Client(server.base, timeout=8)
        app = _assistant(server, client)
        app._startup()
        assert app.status == 'listening'
        assert app.duplex_mode == 'full'
        assert any(event['event'] == 'text_warmup' and event['ok']
                   for event in app.diagnostics.recent())
        assert server.connects >= 2
        assert client._chat is None
        assert server.slot.zero_token_tasks() == []
        _assert_tts_unblocked(server, server.base)
        job = app.submit_text('Where is the reactor log?')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None
                 and not server.slot.busy())
        assert REPLY in server.instructions[-1]
        assert client._chat is None
        assert server.slot.zero_token_tasks() == []
        _assert_tts_unblocked(server, server.base)
    finally:
        server.allow_response.set()
        if app is not None:
            app.close()
        server.stop()


def test_inflight_reply_keeps_the_slot_and_the_generation_lock(monkeypatch):
    _quiet_env(monkeypatch)
    server = SlotServer()
    app = None
    try:
        _patch_sockets(monkeypatch, server)
        client = RealtimeClient(
            'ws://127.0.0.1:%d/v1/realtime' % server.port,
            timeout=8, deadline=8, connect_deadline=3)
        app = _assistant(server, client)
        app._startup()
        assert server.slot.zero_token_tasks() == []
        server.response_started.clear()
        server.allow_response.clear()
        job = app.submit_text('Keep this reply on the slot.')
        wait_for(server.response_started.is_set)
        assert app._release_idle_model_slot() is False
        assert client.release_idle_slot() is False
        assert server.slot.busy() is True
        assert app._generation_lock.acquire(blocking=False) is False
        server.allow_response.set()
        wait_for(lambda: job.playback_closed.is_set() and app._active is None
                 and not server.slot.busy())
        assert app.duplex_mode == 'full'
        assert server.slot.zero_token_tasks() == []
        assert app._generation_lock.acquire(blocking=False) is True
        app._generation_lock.release()
        _assert_tts_unblocked(server, server.base)
    finally:
        server.allow_response.set()
        if app is not None:
            app.close()
        server.stop()
