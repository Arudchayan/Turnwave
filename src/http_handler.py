"""HTTP request handler for the local Turnwave web UI."""
import os
import json
import socket
import time
from http.server import BaseHTTPRequestHandler

from ui import PAGE
from test_ui import TEST_PAGE
from session_archive import ArchiveSealedError

UI_PORT = int(os.getenv("LOCALVOICE_UI_PORT", "8100"))


class Handler(BaseHTTPRequestHandler):
    def _reject_body(self, body, status, length):
        """Send the error before a bounded, graceful request-body drain.

        Closing a Windows socket with unread request data can replace the
        response with a reset. Half-close output first; never wait unboundedly
        for a client to finish an oversized or incomplete request.
        """
        self.close_connection = True
        self._send(body, status)
        self.wfile.flush()
        try:
            self.connection.shutdown(socket.SHUT_WR)
            deadline = time.monotonic() + .1
            remaining = min(max(length, 0), 65536)
            while remaining and time.monotonic() < deadline:
                self.connection.settimeout(max(.001, deadline - time.monotonic()))
                data = self.rfile.read1(min(4096, remaining))
                if not data:
                    break
                remaining -= len(data)
        except OSError:
            pass

    def _send(self, body, status=200, ctype='application/json'):
        data = body if isinstance(body, bytes) else body.encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', ctype + '; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Security-Policy', "frame-ancestors 'none'")
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # The browser navigated or closed while polling; not an app error.
            return

    def _local(self):
        host = self.headers.get('Host', '')
        allowed = {f'localhost:{self.server.server_port}', f'127.0.0.1:{self.server.server_port}'}
        origin = self.headers.get('Origin')
        return host in allowed and (not origin or origin in {'http://' + h for h in allowed})

    def do_GET(self):
        if not self._local():
            return self._send('{"error":"Forbidden origin"}', 403)
        if getattr(self.server.assistant, '_closing', False):
            return self._send('{"error":"Shutting down"}', 503)
        if self.path == '/api/state':
            self._send(json.dumps(self.server.assistant.state()))
        elif self.path == '/api/improve':
            self._send(json.dumps(self.server.improver.state()))
        elif self.path == '/api/diagnostics':
            self._send(json.dumps(self.server.assistant.diagnostics.recent(100)))
        elif self.path == '/api/traces':
            self._send(json.dumps(self.server.assistant.traces(20)))
        elif self.path == '/':
            self._send(PAGE, ctype='text/html')
        elif self.path == '/testing':
            self._send(TEST_PAGE, ctype='text/html')
        else:
            self._send('{"error":"Not found"}', 404)

    def do_POST(self):
        if not self._local():
            return self._send('{"error":"Forbidden origin"}', 403)
        if getattr(self.server.assistant, '_closing', False):
            return self._send('{"error":"Shutting down"}', 503)
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 <= length <= 4096:
                return self._reject_body('{"error":"Request too large"}', 413, length)
            raw = self.rfile.read(length)
            assistant = self.server.assistant
            if self.path == '/api/archive/seal':
                desired = json.loads(raw)
                if not isinstance(desired, dict) or set(desired) != {'expected_session'}:
                    raise ValueError('Expected recording session identity')
                try:
                    result = assistant.seal_archive(desired['expected_session'])
                except (RuntimeError, OSError) as exc:
                    self._send(json.dumps({'error': str(exc)}), 409)
                    return
                self._send(json.dumps(result))
                return
            elif self.path == '/api/improve':
                desired = json.loads(raw or b'{}')
                if not isinstance(desired, dict) or set(desired) != {'task', 'model'}:
                    raise ValueError('Expected development task and model')
                trace = assistant.state().get('last_trace')
                try:
                    result = self.server.improver.start(desired['task'], desired['model'], trace)
                except ValueError as exc:
                    self._send(json.dumps({'error': str(exc)}), 400)
                    return
                self._send(json.dumps(result))
                return
            elif self.path == '/api/mic':
                if raw.strip():
                    desired = json.loads(raw)
                    if not isinstance(desired, dict):
                        raise ValueError('Expected microphone settings')
                    assistant.set_mic_enabled(desired['enabled'])
                else:
                    assistant.toggle_mic()
            elif self.path == '/api/interrupt':
                assistant.interrupt()
            elif self.path == '/api/pause':
                desired = json.loads(raw or b'{}')
                if not isinstance(desired, dict) or set(desired) != {'milliseconds'}:
                    raise ValueError('Expected pause setting')
                try:
                    actual = assistant.set_end_silence(desired['milliseconds'])
                except RuntimeError as exc:
                    self._send(json.dumps({'error': str(exc)}), 409)
                    return
                self._send(json.dumps({'ok': True, 'milliseconds': actual}))
                return
            elif self.path == '/api/voice-variant':
                desired = json.loads(raw or b'{}')
                if not isinstance(desired, dict) or set(desired) != {'variant'}:
                    raise ValueError('Expected voice variant')
                try:
                    result = assistant.set_voice_variant(desired['variant'])
                except ValueError as exc:
                    self._send(json.dumps({'error': str(exc)}), 400)
                    return
                self._send(json.dumps(result))
                return
            elif self.path == '/api/agent':
                desired = json.loads(raw or b'{}')
                if not isinstance(desired, dict) or 'mode' not in desired or not set(desired) <= {'mode', 'model'}:
                    raise ValueError('Expected agent mode settings')
                result = assistant.set_agent_mode(desired['mode'], desired.get('model'))
                self._send(json.dumps(result))
                return
            elif self.path == '/api/search-provider':
                desired = json.loads(raw or b'{}')
                if not isinstance(desired, dict) or set(desired) != {'provider'}:
                    raise ValueError('Expected a search provider')
                result = assistant.set_search_provider(desired['provider'])
                self._send(json.dumps(result))
                return
            elif self.path == '/api/persona':
                desired = json.loads(raw or b'{}')
                if not isinstance(desired, dict) or set(desired) != {'persona'}:
                    raise ValueError('Expected persona setting')
                result = assistant.set_persona(desired['persona'])
                self._send(json.dumps(result))
                return
            elif self.path == '/api/voice':
                desired = json.loads(raw or b'{}')
                if isinstance(desired, dict) and 'lang' in desired:
                    self._send(json.dumps({
                        'error': 'Voice language is not configurable; the local voice server uses its configured language.'}), 400)
                    return
                result = assistant.set_voice_params(desired)
                self._send(json.dumps(result))
                return
            elif self.path == '/api/memory/clear':
                desired = json.loads(raw or b'{}')
                if not isinstance(desired, dict) or desired:
                    raise ValueError('Expected an empty memory-clear request')
                result = assistant.clear_memory()
                self._send(json.dumps(result))
                return
            elif self.path == '/api/prompt':
                desired = json.loads(raw or b'{}')
                if not isinstance(desired, dict) or set(desired) != {'text'}:
                    raise ValueError('Expected prompt text')
                job = assistant.submit_text(desired['text'])
                self._send(json.dumps(dict(ok=True, turn_id=job.id)))
                return
            elif self.path == '/api/reset':
                assistant.reset()
            elif self.path == '/api/micdev':
                index = int(json.loads(raw or b'{}')['index'])
                valid_indices = [i for i, _ in assistant._mics]
                if index not in valid_indices:
                    if hasattr(assistant, '_read_mic_catalog') and hasattr(assistant, '_set_mic_catalog'):
                        fresh = assistant._read_mic_catalog()
                        if fresh:
                            assistant._set_mic_catalog(fresh)
                            valid_indices = [i for i, _ in assistant._mics]
                if index not in valid_indices:
                    raise ValueError('Unknown microphone')
                if not assistant.set_mic(index):
                    return self._send('{"error":"Microphone unavailable"}', 409)
            elif self.path == '/api/test':
                job = assistant.test_speaker()
                self._send(json.dumps(dict(ok=True, turn_id=job.id)))
                return
            else:
                return self._send('{"error":"Not found"}', 404)
            self._send('{"ok":true}')
        except (ArchiveSealedError, RuntimeError) as exc:
            self._send(json.dumps({'error': str(exc)}), 409)
        except (ValueError, KeyError):
            self._send('{"error":"Invalid request"}', 400)

    def log_message(self, *args):
        pass
