"""A real localhost socket is the custom underneath model for one search turn.

The assistant, router, and AgentClient are the ones the app uses. Only LFM3
speech synthesis is recorded: this machine cannot speak without the GPU
server, and this test does not open a microphone.
"""
import json
import pathlib
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from app import Assistant
from test_jarvis_underneath import VoiceClient, _finish
from test_realtime import FakeFront, FakeMic, FakePlayer
from turn_router import build_underneath_client


PROMPT = 'Search the web for the reactor log'
REPLY = 'The reactor log is on the bench.'


class _Capture:
    bodies = []
    paths = []


class _UnderneathHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, format, *args):
        return

    def do_POST(self):
        length = int(self.headers.get('Content-Length') or 0)
        raw = self.rfile.read(length)
        _Capture.bodies.append(raw)
        _Capture.paths.append(self.path)
        payload = json.dumps({
            'choices': [{
                'finish_reason': 'stop',
                'message': {'role': 'assistant', 'content': REPLY},
            }],
        }).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def test_search_turn_reaches_a_real_underneath_socket_and_lfm_speaks_it(monkeypatch, tmp_path):
    _Capture.bodies = []
    _Capture.paths = []
    server = ThreadingHTTPServer(('127.0.0.1', 0), _UnderneathHandler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    endpoint = 'http://127.0.0.1:%d/v1/chat/completions' % server.server_port
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    monkeypatch.setenv('LOCALVOICE_JARVIS', '1')
    monkeypatch.setenv('LOCALVOICE_JARVIS_TOOLS', '1')
    monkeypatch.setenv('LOCALVOICE_TTS', 'lfm')
    monkeypatch.delenv('LOCALVOICE_COVER_PHRASE', raising=False)
    monkeypatch.delenv('LOCALVOICE_LOG_TRANSCRIPTS', raising=False)
    underneath = build_underneath_client({
        'LOCALVOICE_UNDERNEATH': 'custom',
        'LOCALVOICE_CUSTOM_ENDPOINT': endpoint,
        'LOCALVOICE_SEARCH': 'none',
        'LOCALVOICE_AGENT_MODEL': 'socket-thinker',
    }, memory_path=tmp_path / 'jarvis_memory.json')
    client = VoiceClient()
    assistant = Assistant(
        mic=FakeMic(), player=FakePlayer(), front=FakeFront(), client=client,
        start_muted=True, underneath=underneath,
        trace_path=tmp_path / 'trace.jsonl')
    assistant._warm_jarvis()
    try:
        assert underneath.custom_endpoint == endpoint
        assert underneath.configuration_error is None
        job = assistant.submit_text(PROMPT)
        _finish(assistant, job)
        assert _Capture.paths == ['/v1/chat/completions']
        assert len(_Capture.bodies) == 1
        request = json.loads(_Capture.bodies[0].decode('utf-8'))
        user_messages = [
            message.get('content') for message in request['messages']
            if isinstance(message, dict) and message.get('role') == 'user'
        ]
        assert PROMPT in user_messages
        assert client.chat_calls == []
        assert client.tts_calls == [REPLY]
        assert job.jarvis_kind == 'underneath'
        assert job.jarvis_answer == REPLY
    finally:
        assistant.close()
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
