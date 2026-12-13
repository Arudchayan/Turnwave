"""Regression tests for streaming, interruption, context, and audio continuity."""
import base64
import json
import pathlib
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from app import Assistant, Handler, Job
from audio_io import CaptureQueue, Player
from client import ServerClient, Turn, extract_audio, sse_events, wav16k_bytes
from duplex import DuplexFrontend


def wait_for(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.005)
    assert predicate(), 'Timed out waiting for condition'


def audio_event(text='hello'):
    return {'choices': [{'delta': {'content': text, 'audio': {
        'data': base64.b64encode(np.ones(1440, dtype='<i2').tobytes()).decode(),
        'sample_rate': 24000}}}]}


@pytest.fixture
def streaming_server():
    release = threading.Event()
    first = threading.Event()
    active = [0, 0]
    lock = threading.Lock()
    class StreamHandler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(self, *args): pass
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            with lock:
                active[0] += 1
                active[1] = max(active)
            try:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                data = ('data: ' + json.dumps(audio_event()) + '\n\n').encode()
                self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n')
                self.wfile.flush()
                first.set()
                release.wait(2)
                data = b'data: [DONE]\n\n'
                self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n0\r\n\r\n')
                self.wfile.flush()
            except (OSError, ValueError):
                pass
            finally:
                with lock: active[0] -= 1
    server = ThreadingHTTPServer(('127.0.0.1', 0), StreamHandler)
    worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
    yield ServerClient(f'http://127.0.0.1:{server.server_port}', timeout=2), release, first, active
    release.set(); server.shutdown(); server.server_close(); worker.join(1)


def test_first_audio_arrives_before_stream_end(streaming_server):
    client, release, first, _ = streaming_server
    turn = Turn(); heard = threading.Event()
    request = threading.Thread(target=client.chat_turn, args=(b'wav', turn, True),
                               kwargs={'on_audio': lambda a: heard.set()})
    request.start()
    assert first.wait(1)
    assert heard.wait(.3), 'First SSE frame was buffered until stream completion'
    assert request.is_alive()
    release.set(); request.join(1)
    assert turn.done.is_set() and turn.error is None


def test_native_text_prompt_uses_chat_request(monkeypatch):
    client = ServerClient()
    captured = []
    def stream(payload, turn, on_audio):
        captured.append(payload)
        turn.text_parts.append('Four.')
        turn.audio_samples = 2
        turn.done.set()
    monkeypatch.setattr(client, '_stream', stream)
    turn = Turn()
    client.chat_text('What is two plus two?', turn, first=True)
    assert captured[0]['messages'][-1]['content'] == 'What is two plus two?'
    assert captured[0]['modalities'] == ['text', 'audio']
    assert captured[0]['reset_context'] is True and turn.text == 'Four.'


def test_abort_wakes_a_blocked_network_read(streaming_server):
    client, release, _, _ = streaming_server
    turn = Turn(); heard = threading.Event()
    request = threading.Thread(target=client.chat_turn, args=(b'wav', turn, True),
                               kwargs={'on_audio': lambda a: heard.set()})
    request.start(); assert heard.wait(1)
    start = time.monotonic(); turn.abort()
    request.join(.5)
    assert not request.is_alive()
    assert time.monotonic() - start < .5
    assert turn.error is None
    release.set()


def test_transcription_accepts_turn_for_interruption(streaming_server):
    client, release, first, _ = streaming_server
    turn = Turn()
    worker = threading.Thread(target=client.asr_text, args=(b'wav',), kwargs={'turn': turn})
    worker.start()
    assert first.wait(1)
    turn.abort()
    worker.join(.5)
    assert not worker.is_alive()
    assert turn.cancel.is_set() and turn.done.is_set()
    assert turn.error is None
    release.set()


def test_requests_are_serialized(streaming_server):
    client, release, first, active = streaming_server
    a, b = Turn(), Turn()
    threads = [threading.Thread(target=client.tts, args=('OK', t)) for t in (a, b)]
    for thread in threads: thread.start()
    assert first.wait(1)
    time.sleep(.05)
    assert active[0] == 1
    release.set()
    for thread in threads: thread.join(1)
    assert active[1] == 1
    assert a.done.is_set() and b.done.is_set()


def test_parser_handles_fragmented_crlf_and_utf8():
    payload = ('data: ' + json.dumps({'text': 'héllo'}, ensure_ascii=False) + '\r\n\r\ndata: [DONE]\r\n\r\n').encode()
    pieces = iter(bytes([b]) for b in payload)
    response = SimpleNamespace(read1=lambda n: next(pieces, b''))
    assert list(sse_events(response)) == [{'text': 'héllo'}]


def test_invalid_audio_is_an_error_not_a_hang():
    c = ServerClient()
    data = b'data: {"choices":[{"delta":{"audio":{"data":"bad"}}}]}\n\n'
    pieces = iter([data, b''])
    c._post = lambda p: SimpleNamespace(read1=lambda n: next(pieces, b''), close=lambda: None)
    turn = Turn(); c.chat_turn(b'wav', turn, True)
    assert turn.error and turn.done.is_set()


def test_audio_decoders_and_wav_roundtrip():
    import io, wave
    modern = extract_audio(audio_event()['choices'][0]['delta'])
    assert len(modern) == 1440
    raw = np.array([.1, -.2], dtype='<f4')
    legacy = extract_audio({'audio_chunk': {'data': base64.b64encode(raw).decode()}})
    np.testing.assert_allclose(legacy, raw)
    with wave.open(io.BytesIO(wav16k_bytes(raw))) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getnframes()) == (16000, 1, 2)


def test_playback_preserves_samples_and_releases_device(monkeypatch):
    written, closed = [], []
    class Output:
        def __init__(self, **kwargs): pass
        def start(self): pass
        def write(self, a): written.append(a.copy())
        def stop(self): pass
        def close(self): closed.append(True)
    monkeypatch.setattr('audio_io.sd.OutputStream', Output)
    chunks = [np.arange(1440, dtype=np.float32) / 1440 for _ in range(10)]
    references = []
    player = Player()
    player.native_rate = 24000
    player.native_channels = 1
    player.play_chunks(iter(chunks), on_play=lambda a: references.append(a.copy()))
    np.testing.assert_array_equal(np.concatenate(written), np.concatenate(chunks))
    np.testing.assert_array_equal(np.concatenate(references), np.concatenate(chunks))
    assert closed == [True]


def test_playback_gain_ducks_and_restores_without_click(monkeypatch):
    writes, refs = [], []
    class Output:
        def __init__(self, **kwargs): pass
        def start(self): pass
        def write(self, a): writes.append(a.copy()); return False
        def stop(self): pass
        def close(self): pass
    monkeypatch.setattr('audio_io.sd.OutputStream', Output)
    player = Player()
    player.native_rate = 24000
    player.native_channels = 1
    chunks = [np.ones(480, np.float32) for _ in range(4)]
    def on_play(piece):
        refs.append(piece.copy())
        if len(refs) == 1:
            player.set_gain(.2)
        elif len(refs) == 2:
            player.set_gain(5)  # Clamped to 1.0; effective on the next piece.
    player.set_gain(.2)  # A new playback must still start at full gain.
    player.play_chunks(iter(chunks), on_play=on_play)
    device = np.concatenate(writes)
    np.testing.assert_array_equal(np.concatenate(refs), device)
    assert np.all(device[:480] == 1)
    fade_down = device[480:960]
    assert fade_down[0] == 1 and .19 < fade_down[-1] < .21
    fade_up = device[960:1440]
    assert .19 < fade_up[0] < .21 and fade_up[-1] > .99
    assert np.all(device[1440:] == 1)
    player.set_gain(.4)
    player.stop()
    assert player._gain_target == 1.0
    assert player.set_gain(-1) == 0.0 and player.set_gain(9) == 1.0


def test_playback_exception_releases_device(monkeypatch):
    closed = []
    class Output:
        def __init__(self, **kwargs): pass
        def start(self): pass
        def write(self, a): raise RuntimeError('device disconnected')
        def close(self): closed.append(True)
    monkeypatch.setattr('audio_io.sd.OutputStream', Output)
    with pytest.raises(RuntimeError): Player().play_chunks([np.ones(1440)])
    assert closed == [True]


def test_close_and_playback_finalizer_close_a_stream_once(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    streams = []

    class Output:
        def __init__(self, **kwargs):
            self.stop_calls = self.abort_calls = self.close_calls = 0
            streams.append(self)

        def start(self):
            pass

        def write(self, audio):
            entered.set()
            assert release.wait(2)
            return False

        def stop(self):
            self.stop_calls += 1

        def abort(self):
            self.abort_calls += 1

        def close(self):
            self.close_calls += 1

    monkeypatch.setattr('audio_io.sd.OutputStream', Output)
    player = Player(device=1)
    worker = threading.Thread(target=lambda: player.play_chunks([np.ones(480, np.float32)]))
    worker.start()
    try:
        assert entered.wait(2)
        player.close()
        release.set()
        worker.join(2)
        assert not worker.is_alive()
        stream, = streams
        assert stream.close_calls == 1, 'close() and the finalizer must not both close'
        assert stream.stop_calls == 1
        assert player._stream is None and not player.playing
    finally:
        release.set()
        worker.join(2)
        player.close()


def test_refresh_device_during_playback_open_keeps_the_reserved_format(monkeypatch):
    formats = {1: (24000, 1), 2: (48000, 2)}
    streams, seen, players = [], [], []

    class Output:
        latency = .04

        def __init__(self, **kwargs):
            if not seen:
                player = players[0]
                seen.append((player.refresh_device(), player.native_rate,
                             player.native_channels))
            self.rate = kwargs['samplerate']
            self.channels = kwargs['channels']
            self.device = kwargs['device']
            self.started = self.stopped = self.closed = False
            streams.append(self)

        @property
        def active(self):
            return self.started and not self.stopped and not self.closed

        def start(self):
            self.started = True

        def write(self, audio):
            return False

        def stop(self):
            self.stopped = True

        def abort(self):
            self.stopped = True

        def close(self):
            self.closed = True

    def query(device, kind=None):
        rate, channels = formats[device]
        return {'default_samplerate': rate, 'max_output_channels': channels}

    monkeypatch.setattr('audio_io.sd.query_devices', query)
    monkeypatch.setattr('audio_io.sd.OutputStream', Output)
    monkeypatch.setattr('audio_io.preferred_device', lambda kind: 2)

    player = Player(device=1)
    players.append(player)
    player.play_chunks([np.ones(480, np.float32)])

    assert seen == [(False, 24000, 1)], 'refresh must defer while a playback owns its format'
    assert player._pending_device == 2
    first, = streams
    assert (first.rate, first.channels, first.device) == (24000, 1, 1)
    assert first.closed
    player.warmup()
    assert (player.native_rate, player.native_channels) == (48000, 2)
    assert player._pending_device is None
    assert (streams[1].rate, streams[1].channels, streams[1].device) == (48000, 2, 2)
    player.close()


class FakeMic:
    device = 1
    def __init__(self): self.q = queue.Queue()
    def start(self): pass
    def stop(self): pass
    def drain(self):
        while not self.q.empty(): self.q.get_nowait()


class FakeFront:
    level = .1
    aec_error = None
    def __init__(self): self.calls = 0; self.speaking = False; self.references = []
    def warmup(self): pass
    def reset(self): self.speaking = False
    def clear_playback(self): pass
    def push_far(self, audio, rate=16000): self.references.append((len(audio), rate))
    def update(self, audio):
        self.calls += 1
        hot = bool(np.max(audio) > .05)
        started, ended = hot and not self.speaking, not hot and self.speaking
        self.speaking = hot
        return hot, started, ended, audio


class FakePlayer:
    def __init__(self): self.playing = False; self.stops = 0; self.gains = []; self.gain = 1.0
    def set_gain(self, level):
        self.gain = max(0.0, min(1.0, float(level)))
        self.gains.append(self.gain)
        return self.gain
    def stop(self): self.stops += 1; self.playing = False; self.gain = 1.0
    def play_chunks(self, chunks, cancel=None, on_start=None, on_play=None, on_written=None):
        started = False
        try:
            for audio in chunks:
                if cancel.is_set(): break
                if not started:
                    started = True; self.playing = True; on_start()
                on_play(audio)
                if on_written is not None:on_written(audio)
                time.sleep(.005)
        finally: self.playing = False


class FakeClient:
    base = 'http://chat'
    def __init__(self, fail=False): self.calls = []; self.fail = fail
    def health(self): return False
    def chat_turn(self, wav, turn, first, on_audio=None, max_tokens=512, require_audio=True):
        self.calls.append(first)
        if self.fail: raise RuntimeError('simulated disconnect')
        for _ in range(40):
            if turn.cancel.wait(.01): break
            turn.text_parts.append('hello ')
            turn.audio_samples += 1440
            turn.ttft = .01
            on_audio(np.ones(1440, np.float32) * .1)
        turn.done.set()
    def tts(self, text, turn, max_tokens=128, on_audio=None):
        self.chat_turn(b'', turn, True, on_audio)


def test_local_typed_turn_gets_an_answer_and_preserves_context():
    class TextClient(FakeClient):
        def __init__(self):
            super().__init__()
            self.text_calls = []
        def chat_text(self, text, turn, first, on_audio=None):
            self.text_calls.append((text, first))
            turn.text_parts.append('Four.' if first else 'Still four.')
            turn.audio_samples = 480
            on_audio(np.ones(480, np.float32) * .1)
            turn.done.set()
        def tts(self, *args, **kwargs):
            raise AssertionError('Typed questions must not be echoed with TTS')
    client = TextClient()
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(), client=client)
    try:
        first = app.submit_text('What is two plus two?')
        wait_for(lambda: first.playback_closed.is_set() and app._active is None)
        second = app.submit_text('And now?')
        wait_for(lambda: second.playback_closed.is_set() and app._active is None)
        assert client.text_calls == [('What is two plus two?', True), ('And now?', False)]
        assert 'assistant: Four.' in app.state()['transcript']
        assert 'assistant: Still four.' in app.state()['transcript']
    finally:
        app.close()


def test_local_typed_turn_reports_unsupported_backend_without_repeating_prompt():
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(), client=FakeClient())
    try:
        job = app.submit_text('What is two plus two?')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert job.turn.error == 'This voice backend does not support typed conversation.'
        assert job.played_samples == 0
        assert 'assistant: What is two plus two?' not in app.state()['transcript']
    finally:
        app.close()


def make_assistant(**kwargs):
    return Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                     client=FakeClient(), floor_mode='deferred', **kwargs)


@pytest.fixture
def assistant():
    a = make_assistant()
    yield a
    a.close()


@pytest.fixture
def assistant_full(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    a = make_assistant()
    yield a
    a.close()


def test_long_echo_profile_is_opt_in_and_rejects_unknown_values(monkeypatch):
    options = []
    def make_front(**kwargs):
        options.append(kwargs)
        return FakeFront()
    monkeypatch.setattr('app.DuplexFrontend', make_front)
    monkeypatch.delenv('LOCALVOICE_ECHO_PROFILE', raising=False)
    a = Assistant(mic=FakeMic(), player=FakePlayer(), client=FakeClient())
    a.close()
    monkeypatch.setenv('LOCALVOICE_ECHO_PROFILE', 'long')
    a = Assistant(mic=FakeMic(), player=FakePlayer(), client=FakeClient())
    a.close()
    assert options == [{'end_silence_ms': 800},
                       {'end_silence_ms': 800, 'echo_tail_ms': 1500, 'echo_history_ms': 1600}]
    monkeypatch.setenv('LOCALVOICE_ECHO_PROFILE', 'invalid')
    with pytest.raises(ValueError, match='LOCALVOICE_ECHO_PROFILE'):
        Assistant(mic=FakeMic(), player=FakePlayer(), client=FakeClient())


class WarmClient(FakeClient):
    def __init__(self, fail_audio=False, order=None):
        super().__init__()
        self.fail_audio = fail_audio
        self.order = order if order is not None else []
        self.warm = []
    def health(self): return True
    def tts(self, text, turn, max_tokens=128, on_audio=None):
        self.order.append('tts')
        turn.done.set()
    def chat_turn(self, wav, turn, first, on_audio=None, max_tokens=512, require_audio=True):
        self.order.append('audio_warmup')
        self.warm.append(dict(size=len(wav), first=first, max_tokens=max_tokens,
                              require_audio=require_audio))
        if self.fail_audio:
            raise RuntimeError('simulated warmup failure')
        turn.done.set()


class WarmMic(FakeMic):
    def __init__(self, order):
        super().__init__()
        self.order = order
    def start(self): self.order.append('mic')


def startup_assistant(client):
    order = client.order
    a = Assistant(mic=WarmMic(order), player=FakePlayer(), front=FakeFront(),
                  client=client, start_muted=True)
    a._loop = lambda: None
    return a, order


def test_startup_warms_audio_input_before_mic_starts():
    client = WarmClient()
    a, order = startup_assistant(client)
    try:
        a._startup()
        assert order == ['tts', 'audio_warmup', 'mic']
        assert len(client.warm) == 1
        warm = client.warm[0]
        assert warm['first'] is True
        assert warm['max_tokens'] == 32 and warm['require_audio'] is False
        assert .5 <= (warm['size'] - 44) / 32000 <= .8
        assert a.status == 'listening' and a._messages == []
        assert any(e['event'] == 'audio_warmup' and e['ok'] for e in a.diagnostics.recent())
    finally:
        a.close()


def test_startup_audio_warmup_failure_does_not_block_microphone():
    client = WarmClient(fail_audio=True)
    a, order = startup_assistant(client)
    try:
        a._startup()
        assert order == ['tts', 'audio_warmup', 'mic']
        assert a.status == 'listening' and a.error is None
        assert 'Audio warmup skipped' in (a.warning or '')
        assert any(e['event'] == 'audio_warmup_error' for e in a.diagnostics.recent())
    finally:
        a.close()


@pytest.mark.parametrize('end_reply', ['complete', 'button', 'error'])
def test_manual_mode_discards_overlapping_capture_and_resumes(monkeypatch, end_reply):
    monkeypatch.delenv('LOCALVOICE_FLOOR_MODE', raising=False)
    monkeypatch.delenv('LOCALVOICE_EOT_MODEL', raising=False)
    # This exercises the capture-generation fence, not the shipped half-duplex
    # speaker guard, which intentionally discards capture while TTS is audible.
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')

    class QueuedMic(FakeMic):
        def __init__(self):
            self.q = CaptureQueue()
        def drain(self):
            return self.q.invalidate()

    class ControlledClient(FakeClient):
        def __init__(self):
            super().__init__()
            self.allow_audio = threading.Event()
            self.release = threading.Event()
        def chat_turn(self, wav, turn, first, on_audio=None):
            self.calls.append(first)
            if not self.allow_audio.wait(2):
                raise RuntimeError('test did not release audio')
            turn.text_parts.append('hello')
            turn.audio_samples += 1440
            on_audio(np.full(1440, .1, np.float32))
            if len(self.calls) == 1:
                while not self.release.wait(.01) and not turn.cancel.is_set():
                    pass
                if end_reply == 'error':
                    raise RuntimeError('simulated disconnect')

    mic, client, front = QueuedMic(), ControlledClient(), FakeFront()
    app = Assistant(mic=mic, player=FakePlayer(), front=front, client=client,
                    floor_mode='manual')
    try:
        assert app.state()['floor_mode'] == 'manual'
        app._spawn(app._loop)
        speech = np.full(3200, .1, np.float32)
        silence = np.zeros(3200, np.float32)
        first = app.submit_audio(speech)
        wait_for(lambda: len(client.calls) == 1)
        assert app.status == 'thinking'
        mic.q.put(speech)
        mic.q.put(silence)
        wait_for(mic.q.empty)
        assert front.calls == 0

        client.allow_audio.set()
        wait_for(lambda: app.player.playing)
        overlap_generation = mic.q.generation
        mic.q.put(speech)
        mic.q.put(silence)
        wait_for(mic.q.empty)
        assert front.calls == 0
        assert not first.turn.cancel.is_set()
        assert app.player.playing
        assert len(client.calls) == 1

        if end_reply == 'button':
            app.interrupt()
            assert first.turn.cancel.is_set()
            assert not app.player.playing
        else:
            client.release.set()
        wait_for(lambda: first.playback_closed.is_set() and app._active is None)
        assert mic.q.generation != overlap_generation
        mic.q.offer(speech, overlap_generation)
        assert mic.q.empty(), 'A delayed overlap callback must remain obsolete'
        if end_reply == 'error':
            assert 'simulated disconnect' in app.error
        else:
            assert app.error is None

        mic.q.put(speech)
        mic.q.put(silence)
        wait_for(lambda: len(client.calls) == 2)
        assert sum(event['event'] == 'turn_submit'
                   for event in app.diagnostics.recent()) == 2
    finally:
        client.allow_audio.set()
        client.release.set()
        app.close()


def test_mic_processes_barge_in_during_app_playback(assistant_full):
    # Barge-in requires the explicit full-duplex opt-in; the default half-duplex
    # guard discards microphone blocks while the reply is audible.
    a = assistant_full
    a._spawn(a._loop)
    job = a.submit_audio(np.ones(8000, np.float32) * .1)
    wait_for(lambda: a.status == 'speaking')
    a.mic.q.put(np.ones(3200, np.float32) * .1)
    wait_for(lambda: a.status == 'recording')
    assert not job.turn.cancel.is_set(), 'Onset alone must only duck the reply'
    assert a.player.gain == .2
    assert any(e['event'] == 'barge_candidate' for e in a.diagnostics.recent())
    a.mic.q.put(np.zeros(3200, np.float32))
    wait_for(lambda: len(a.client.calls) == 2)
    assert job.turn.cancel.is_set()
    assert a.player.gain == 1.0
    assert a.client.calls == [True, True]
    assert any(e['event'] == 'barge_confirm' for e in a.diagnostics.recent())
    end = next(e for e in a.diagnostics.recent() if e['event'] == 'speech_end')
    assert end['pre_roll_ms'] == 600 and 'end_silence_ms' in end


def test_interrupted_local_question_is_carried_into_next_turn_and_reset_clears_it(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_CONTEXT_RECOVERY', '1')
    class RecoveryClient(FakeClient):
        supports_context_recovery = True
        def __init__(self):
            super().__init__()
            self.recoveries = []
        def chat_turn(self, wav, turn, first, on_audio=None, max_tokens=512,
                      require_audio=True, recovery_wav=None, recovery_reply=''):
            self.recoveries.append(recovery_wav)
            super().chat_turn(wav, turn, first, on_audio, max_tokens, require_audio)
    client = RecoveryClient()
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(), client=client)
    try:
        first = app.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: app.status == 'speaking')
        second = app.submit_audio(np.ones(8000, np.float32) * .2)
        wait_for(lambda: len(client.recoveries) >= 2)
        assert client.recoveries[:2] == [None, first.wav]
        assert second.first and first.turn.cancel.is_set()
        app.reset()
        assert app._local_recovery_wav == b''
    finally:
        app.close()


def test_short_blip_during_playback_restores_gain_without_cancelling(assistant_full):
    a = assistant_full
    a._spawn(a._loop)
    job = a.submit_audio(np.ones(8000, np.float32) * .1)
    wait_for(lambda: a.status == 'speaking')
    a.mic.q.put(np.ones(1600, np.float32) * .1)
    wait_for(lambda: a.player.gain == .2)
    assert a.status == 'recording' and not job.turn.cancel.is_set()
    a.mic.q.put(np.zeros(320, np.float32))
    wait_for(lambda: a.player.gain == 1.0)
    wait_for(lambda: a.status == 'speaking')
    assert a._active is job
    assert not job.turn.cancel.is_set()
    assert len(a.client.calls) == 1
    assert any(e['event'] == 'barge_restore' and e.get('reason') == 'short utterance'
               for e in a.diagnostics.recent())


def test_valid_barge_ducks_then_confirms_and_starts_a_new_turn(assistant_full):
    a = assistant_full
    a._spawn(a._loop)
    job = a.submit_audio(np.ones(8000, np.float32) * .1)
    wait_for(lambda: a.status == 'speaking')
    a.mic.q.put(np.ones(3200, np.float32) * .1)
    wait_for(lambda: a.player.gain == .2)
    assert not job.turn.cancel.is_set()
    assert not any(e['event'] == 'barge_confirm' for e in a.diagnostics.recent())
    a.mic.q.put(np.zeros(3200, np.float32))
    wait_for(lambda: len(a.client.calls) == 2)
    assert job.turn.cancel.is_set() and a._active is not job
    assert a.client.calls == [True, True]
    events = [e['event'] for e in a.diagnostics.recent()]
    assert events.index('barge_candidate') < events.index('barge_confirm')
    assert a.player.gain == 1.0


def test_request_failure_restores_listening(assistant):
    a = assistant; a.client.fail = True
    a.submit_audio(np.ones(8000, np.float32) * .1)
    wait_for(lambda: a._active is None)
    assert a.status == 'listening'
    assert 'simulated disconnect' in a.error
    assert a.first is True


def test_failed_partial_reply_remains_labelled_after_recovery(assistant):
    a = assistant
    def partial(wav, turn, first, on_audio=None):
        turn.text_parts.append('Here is the beginning')
        raise RuntimeError('simulated stream failure')
    a.client.chat_turn = partial
    a.submit_audio(np.ones(8000, np.float32)*.1)
    wait_for(lambda: a._active is None)
    assert a.state()['transcript'][-1].endswith(' [reply incomplete]')
    assert a.error == 'simulated stream failure'
    a.client = FakeClient()
    a.submit_audio(np.ones(8000, np.float32)*.1)
    wait_for(lambda: a._active is None)
    assert a.error is None
    assert any(line.endswith(' [reply incomplete]') for line in a.state()['transcript'])


def test_followup_preserves_context_without_background_asr(assistant):
    a = assistant
    for _ in range(2):
        a.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: a._active is None)
    assert a.client.calls == [True, False]


def test_reset_prevents_stale_reply_or_context_writes(assistant):
    a = assistant
    job = a.submit_audio(np.ones(8000, np.float32) * .1)
    wait_for(lambda: a.status == 'speaking')
    a.reset()
    wait_for(lambda: not a.player.playing)
    time.sleep(.03)
    assert job.turn.cancel.is_set()
    assert a.first is True and a.state()['transcript'] == []
    assert a.status == 'listening'


def test_transcript_ids_and_revisions_survive_retention(assistant):
    a = assistant
    for i in range(40): a._say(str(i))
    user_id = a._say('user: placeholder')
    a._say('assistant: reply')
    before = a.transcript_revision
    assert a._replace(user_id, 'user: actual words')
    state = a.state()
    assert state['transcript'][-2:] == ['user: actual words', 'assistant: reply']
    assert state['transcript_revision'] > before
    for i in range(40): a._say(str(i))
    assert not a._replace(user_id, 'user: stale')


def test_same_server_transcription_is_rejected():
    with pytest.raises(ValueError):
        Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(), client=FakeClient(), asr_client=FakeClient())


def test_frontend_resamples_actual_playback():
    front = DuplexFrontend(aec=False)
    front.push_far(np.ones(24000, np.float32), rate=24000)
    # Bounded to 0.5 s at the CORRECT rate, then consumed consistently.
    assert len(front._far_buf) == 8000
    front._prob = lambda chunk: 0
    front.update(np.zeros(1600, np.float32))
    assert len(front._far_buf) == 6400


def test_holdoff_uses_audio_time_not_test_execution_speed():
    front = DuplexFrontend(aec=False, holdoff_s=.35)
    front._prob = lambda chunk: 1
    starts = 0
    for _ in range(32):
        front.push_far(np.ones(512, np.float32) * .1)
        starts += int(front.update(np.ones(512, np.float32) * .1)[1])
    assert starts == 1, 'Offline echo tests must not pass merely by executing quickly'


def test_mute_discards_partial_utterance(assistant):
    a = assistant; a._spawn(a._loop)
    a.mic.q.put(np.ones(3200, np.float32) * .1)
    wait_for(lambda: a.status == 'recording')
    a.toggle_mic(); a.mic.q.put(np.zeros(512, np.float32))
    wait_for(lambda: not a._capture_reset.is_set())
    a.toggle_mic(); a.mic.q.put(np.zeros(3200, np.float32))
    time.sleep(.05)
    assert not a.client.calls and a.status == 'listening'


def test_longer_preroll_retains_opening_speech_without_delaying_submission():
    class DelayedFront(FakeFront):
        def update(self,audio):
            self.calls+=1
            return 30<=self.calls<34,self.calls==30,self.calls==34,audio
    class Recorder(Assistant):
        def __init__(self,**kwargs):super().__init__(**kwargs);self.captured=[]
        def submit_audio(self,audio):self.captured.append((self.front.calls,audio.copy()))
    results=[]
    for milliseconds in [250,500]:
        app=Recorder(mic=FakeMic(),player=FakePlayer(),front=DelayedFront(),client=FakeClient(),pre_roll_ms=milliseconds)
        try:
            app._spawn(app._loop)
            for index in range(1,36):app.mic.q.put(np.full(320,.2 if index==6 else .1,np.float32))
            wait_for(lambda:len(app.captured)==1)
            results.append(app.captured[0])
        finally:app.close()
    assert results[0][0]==results[1][0]==34
    assert not np.any(results[0][1]==np.float32(.2))
    assert np.count_nonzero(results[1][1]==np.float32(.2))==320


def test_oversized_control_requests_receive_complete_error_responses(assistant):
    import urllib.request
    import urllib.error
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.assistant=assistant
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    try:
        for size in [4097,65537]*10:
            request=urllib.request.Request(f'http://127.0.0.1:{server.server_port}/api/mic',data=b'x'*size)
            with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(request,timeout=2)
            assert error.value.code==413
            assert json.load(error.value)==dict(error='Request too large')
        assert assistant.mic_on
    finally:server.shutdown();server.server_close();worker.join(1)

def test_interrupt_before_any_audio_returns_promptly(assistant):
    a = assistant
    def delayed(wav, turn, first, on_audio=None):
        turn.cancel.wait(2)
    a.client.chat_turn = delayed
    job = a.submit_audio(np.ones(8000, np.float32) * .1)
    wait_for(lambda: a.gen_start is not None)
    start = time.monotonic()
    a.interrupt()
    assert time.monotonic() - start < .1
    wait_for(job.produced.is_set, timeout=.3)
    assert a.status == 'listening'


def test_cancel_under_audio_backpressure(assistant):
    a = assistant
    def fast(wav, turn, first, on_audio=None):
        for _ in range(512):
            if turn.cancel.is_set(): return
            on_audio(np.ones(1440, np.float32))
    a.client.chat_turn = fast
    class StalledPlayer:
        def stop(self): pass
        def play_chunks(self, chunks, cancel, on_start, on_play, on_written=None): cancel.wait(2)
    a.player = StalledPlayer()
    job = a.submit_audio(np.ones(8000, np.float32) * .1)
    wait_for(lambda: job.chunks.full())
    a.interrupt()
    wait_for(job.produced.is_set, timeout=.3)
    assert a.first


@pytest.mark.parametrize('prefix_samples', [0, 1440])
def test_final_audio_arriving_at_empty_queue_timeout_is_played(assistant, prefix_samples):
    """Force producer completion between the consumer's Empty and done check."""
    a = assistant
    empty_observed = threading.Event()
    job = Job(id=1, epoch=a._epoch)

    class CompletionBoundaryQueue(queue.Queue):
        boundary_forced = False

        def get(self, block=True, timeout=None):
            if not self.boundary_forced and self.empty():
                self.boundary_forced = True
                # A timed get has just found no audio. The producer runs
                # before the consumer handles Empty, a legal scheduling order.
                empty_observed.set()
                assert job.produced.wait(1), 'Producer did not finish'
                raise queue.Empty
            return super().get(block, timeout)

    final_audio = np.linspace(-.2, .2, 2003, dtype=np.float32)
    prefix = np.full(prefix_samples, .1, dtype=np.float32)
    expected = np.concatenate([prefix, final_audio])

    def final_reply(wav, turn, first, on_audio=None):
        assert empty_observed.wait(1), 'Consumer did not reach empty queue'
        turn.audio_samples = len(expected)
        turn.text_parts.append('complete reply')
        on_audio(final_audio)
        turn.done.set()

    job.chunks = CompletionBoundaryQueue(maxsize=128)
    if prefix_samples:
        job.chunks.put(prefix)
    a.client.chat_turn = final_reply
    played = []
    a.front.push_far = lambda audio, rate=16000: played.append(audio.copy())
    a._active = job
    a._run_job(job)
    assert job.chunks.boundary_forced
    assert job.played_samples == len(expected)
    np.testing.assert_array_equal(np.concatenate(played), expected)
    assert job.chunks.empty()
    assert a._active is None and a.status == 'listening'


@pytest.mark.parametrize('fault', [
    'eof_after_audio', 'invalid_audio_after_audio',
    'server_error_after_audio', 'no_audio',
])
def test_application_recovers_from_real_client_stream_fault(fault, tmp_path):
    requests, responses, jobs, played = [], [], [], []

    def frame(event):
        return ('data: ' + json.dumps(event) + '\n\n').encode()

    healthy = (frame(audio_event('Recovered.')) +
               frame({'choices': [{'delta': {}, 'finish_reason': 'stop'}]}) +
               b'data: [DONE]\n\n')
    broken = {
        'eof_after_audio': frame(audio_event('Partial.')),
        'invalid_audio_after_audio': frame(audio_event('Partial.')) + frame(
            {'choices': [{'delta': {'audio': {'data': 'bad'}}}]}),
        'server_error_after_audio': frame(audio_event('Partial.')) + frame(
            {'error': 'Injected generation failure'}),
        'no_audio': frame({'choices': [{'delta': {'content': 'Text only.'},
                                       'finish_reason': 'stop'}]}) + b'data: [DONE]\n\n',
    }[fault]

    class FaultHandler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            body = broken if len(requests) == 1 else healthy
            responses.append(body)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

    server = ThreadingHTTPServer(('127.0.0.1', 0), FaultHandler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    a = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                  client=ServerClient(f'http://127.0.0.1:{server.server_port}', timeout=1))
    a.front.push_far = lambda audio, rate=16000: played.append(audio.copy())
    try:
        for index in range(3):
            job = a.submit_audio(np.full(8000, .1, np.float32))
            jobs.append(job)
            wait_for(lambda: a._active is None)
            assert a.status == 'listening'
            if index == 0:
                assert job.turn.error and a.error and a.first
                assert job.played_samples == (0 if fault == 'no_audio' else 1440)
            else:
                assert not job.turn.error and not a.error and not a.first
                assert job.turn.finish_reason == 'stop'
                assert job.played_samples == job.turn.audio_samples == 1440
        assert [body['reset_context'] for body in requests] == [True, True, False]
        count = 2880 if fault == 'no_audio' else 4320
        assert sum(map(len, played)) == count
        np.testing.assert_array_equal(np.concatenate(played),
                                      np.full(count, 1 / 32768, np.float32))
    finally:
        a.close()
        server.shutdown()
        server.server_close()
        worker.join(1)
        tmp_path.mkdir(parents=True, exist_ok=True)
        (tmp_path/'requests.json').write_text(json.dumps(requests, indent=2))
        for index, body in enumerate(responses):
            (tmp_path/f'response-{index}.sse').write_bytes(body)
        np.save(tmp_path/'played.npy', np.concatenate(played) if played else np.zeros(0))
        (tmp_path/'outcomes.json').write_text(json.dumps([
            dict(error=j.turn.error, generated_samples=j.turn.audio_samples,
                 played_samples=j.played_samples, first=j.first,
                 finish_reason=j.turn.finish_reason) for j in jobs], indent=2))
        (tmp_path/'diagnostics.json').write_text(json.dumps(a.diagnostics.recent(200), indent=2))


def test_tts_and_chat_use_distinct_modalities():
    from client import TTS_VOICE, CHAT_SYS, ASR_SYS
    client = ServerClient()
    assert client._payload(TTS_VOICE, 'hello', True, 64)['modalities'] == ['audio']
    assert client._payload(CHAT_SYS, [], True, 512)['modalities'] == ['text', 'audio']
    assert client._payload(CHAT_SYS, [], True, 8)['max_tokens'] == 8
    assert client._payload(ASR_SYS, [], True, 64, audio=False)['modalities'] == ['text']
    assert ServerClient('http://localhost:8080').base == 'http://127.0.0.1:8080'


def test_http_controls_and_origin_checks(assistant):
    import urllib.request, urllib.error
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.assistant = assistant
    worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        with urllib.request.urlopen(base + '/api/state') as response:
            state = json.load(response)
        assert 'transcript_revision' in state
        req = urllib.request.Request(base + '/api/mic', data=b'', method='POST')
        with urllib.request.urlopen(req) as response: assert response.status == 200
        assert not assistant.mic_on
        req = urllib.request.Request(base + '/api/reset', data=b'', headers={'Origin': 'https://evil.invalid'})
        with pytest.raises(urllib.error.HTTPError) as error: urllib.request.urlopen(req)
        assert error.value.code == 403
        req = urllib.request.Request(base + '/api/mic', data=b'x' * 4097)
        with pytest.raises(urllib.error.HTTPError) as error: urllib.request.urlopen(req)
        assert error.value.code == 413
        with pytest.raises(urllib.error.HTTPError) as error: urllib.request.urlopen(base + '/missing')
        assert error.value.code == 404
    finally:
        server.shutdown(); server.server_close(); worker.join(1)

def test_repetition_detector_does_not_reject_normal_long_answers():
    turn = Turn()
    turn.text_parts = ['The moon influences ocean tides. Its gravity attracts water, and the changing relative positions of Earth and the moon produce tidal cycles. Coastal geography changes their timing and height.']
    assert not turn.degenerate
    turn.text_parts = ['The following is a remote? ' * 8]
    assert turn.degenerate
    turn.text_parts = ['\u00a0' * 80]
    assert turn.degenerate

def test_native_rate_stereo_playback_keeps_duration_and_reference(monkeypatch):
    writes, refs = [], []
    class Output:
        latency = .04
        def __init__(self, **kwargs):
            assert kwargs['samplerate'] == 48000 and kwargs['channels'] == 2
        def start(self): pass
        def write(self, a): writes.append(a.copy()); return False
        def stop(self): pass
        def close(self): pass
    monkeypatch.setattr('audio_io.sd.OutputStream', Output)
    player = Player()
    player.native_rate = 48000; player.native_channels = 2
    source = np.linspace(-.5, .5, 1440, dtype=np.float32)
    player.play_chunks([source], on_play=lambda a:refs.append(a.copy()))
    device = np.concatenate(writes)
    assert device.shape == (2880, 2)
    np.testing.assert_array_equal(device[::2, 0], source)
    np.testing.assert_array_equal(device[:, 0], device[:, 1])
    np.testing.assert_array_equal(np.concatenate(refs), source)
    assert player.stats['latency_s'] == .04


def test_wasapi_selection_preserves_the_default_endpoint(monkeypatch):
    from audio_io import preferred_device
    devices = [dict(name='Monitor HDMI', hostapi=0, max_output_channels=2),
               dict(name='Laptop Speakers', hostapi=1, max_output_channels=2),
               dict(name='Monitor HDMI extended', hostapi=1, max_output_channels=2)]
    monkeypatch.setattr('audio_io.sd.default.device', [0, 0])
    monkeypatch.setattr('audio_io.sd.query_devices', lambda i=None: devices if i is None else devices[i])
    monkeypatch.setattr('audio_io.sd.query_hostapis', lambda i: {'name':['MME','Windows WASAPI'][i]})
    assert preferred_device('output') == 2


def test_diagnostics_are_bounded_and_do_not_store_audio(tmp_path):
    from diagnostics import Diagnostics
    path = tmp_path / 'events.jsonl'
    diag = Diagnostics(path)
    for i in range(250): diag.event('turn_submit', turn_id=i, input_s=.5)
    assert len(diag.recent(1000)) == 200
    assert diag.recent(1)[0]['turn_id'] == 249
    diag.close()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 250
    assert all(set(row) == {'ts','pid','event','turn_id','input_s'} for row in records)


def test_capture_gain_preserves_loud_speech_without_flattening(monkeypatch):
    from audio_io import Mic
    monkeypatch.setattr('audio_io.sd.query_devices', lambda *args: dict(default_samplerate=16000, max_input_channels=1, hostapi=0))
    monkeypatch.setattr('audio_io.sd.query_hostapis', lambda *args: {'name': 'Windows WASAPI'})
    mic = Mic(device=0)
    assert mic.gain == 1.0
    source = np.linspace(-.8, .8, 320, dtype=np.float32)
    mic._cb(source[:, None], 320, None, False)
    np.testing.assert_allclose(mic.q.get(), source, atol=1e-6)
    boosted = Mic(device=0, gain=6)
    boosted._cb(source[:, None], 320, None, False)
    result = boosted.q.get()
    assert np.max(abs(result)) <= .951
    np.testing.assert_allclose(result, source * (.95/.8), atol=1e-6)
    assert boosted.clipped_fraction == 0


def test_mic_fixed_channel_and_gain_environment_are_honoured(monkeypatch):
    from audio_io import Mic
    monkeypatch.setenv('LOCALVOICE_MIC_CHANNEL', '2')
    monkeypatch.setenv('LOCALVOICE_MIC_GAIN', '2')
    monkeypatch.setattr('audio_io.sd.query_devices',
                        lambda *args: dict(default_samplerate=16000,
                                           max_input_channels=4, hostapi=0))
    monkeypatch.setattr('audio_io.sd.query_hostapis', lambda *args: {'name': 'Windows WASAPI'})
    mic = Mic(device=0)
    assert mic.fixed_channel == 2 and mic.gain == 2.0

    data = np.zeros((320, 4), np.float32)
    data[:, 2] = .1
    data[:, 3] = .2
    mic._cb(data, 320, None, False)
    captured = mic.q.get()
    assert mic.best_ch == 2
    np.testing.assert_allclose(captured, np.full(320, .2, np.float32), atol=1e-6)
    assert mic.post_gain_clipped_fraction == 0

    # A louder neighbouring channel must not silently steal capture.
    data[:, 3] = .9
    mic._cb(data, 320, None, False)
    np.testing.assert_allclose(mic.q.get(), np.full(320, .2, np.float32), atol=1e-6)
    assert mic.best_ch == 2 and mic.channel_error is None

    monkeypatch.setenv('LOCALVOICE_MIC_CHANNEL', '9')
    fallback = Mic(device=0)
    fallback._cb(data, 320, None, False)
    assert fallback.best_ch == 0
    assert 'unavailable' in fallback.channel_error


def test_duplex_reset_aec_recreates_the_filter_and_reports_metrics(monkeypatch):
    class AEC:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.closed = False
            self.stream_delay_ms = None
            AEC.instances.append(self)

        def process(self, near, far):
            return near * .5

        def close(self):
            self.closed = True

    monkeypatch.setattr('duplex.AudioProcessor', AEC)
    front = DuplexFrontend(holdoff_s=0, stream_delay_ms=40)
    front._prob = lambda chunk: 0.0
    old = front.aec
    assert old is AEC.instances[0] and old.stream_delay_ms == 40
    for _ in range(8):
        front.push_far(np.ones(512, np.float32) * .1)
        front.update(np.ones(512, np.float32) * .1)
    metrics = front.echo_metrics()
    assert metrics['aec'] and metrics['aec_enabled']
    assert metrics['delay_ms'] == 40
    assert metrics['far_rms'] == pytest.approx(.1, abs=1e-5)
    assert metrics['clean_rms'] == pytest.approx(.05, abs=1e-5)
    assert metrics['residual_level'] == pytest.approx(metrics['clean_rms'])
    assert metrics['erle_db'] == pytest.approx(6.02, abs=.1)
    assert metrics['echo_score'] >= 0
    assert metrics['full_duplex_reliable'] is False

    front.set_delay(120)
    assert front.echo_metrics()['delay_ms'] == 120
    assert front.reset_aec() is True
    assert old.closed and front.aec is not old
    assert front.aec.stream_delay_ms == 120
    reset_metrics = front.echo_metrics()
    assert reset_metrics['erle_db'] == 0 and reset_metrics['far_rms'] == 0
    assert reset_metrics['aec'] is True


def test_duplex_without_aec_reports_unavailable_metrics():
    front = DuplexFrontend(aec=False)
    metrics = front.echo_metrics()
    assert metrics['aec'] is False
    assert metrics['erle_db'] == 0
    assert metrics['erle_samples'] == 0
    assert metrics['full_duplex_reliable'] is False
    assert front.reset_aec() is False


def test_frontend_exposes_standard_and_half_duplex_guard_tails():
    from duplex import HALF_DUPLEX_ECHO_TAIL_MS, STANDARD_ECHO_TAIL_MS

    front = DuplexFrontend(aec=False)
    assert STANDARD_ECHO_TAIL_MS == 300
    assert front.echo_tail_ms == 300
    assert front.echo_tail_samples == 300 * 16
    assert HALF_DUPLEX_ECHO_TAIL_MS == 1500
    assert front.half_duplex_tail_ms == 1500
    assert front.guard_tail_ms() == 1500
    assert front.guard_tail_ms(half_duplex=False) == 300
    long = DuplexFrontend(aec=False, echo_tail_ms=1500, echo_history_ms=1600)
    assert long.echo_tail_ms == 1500
    assert long.guard_tail_ms() == 1500
    assert long.guard_tail_ms(half_duplex=False) == 1500


def test_pause_endpoint_is_capped_at_the_completion_limit():
    from duplex import END_SILENCE_MAX_MS

    assert END_SILENCE_MAX_MS == 2000
    front = DuplexFrontend(aec=False)
    assert front.set_end_silence(2000) == 1984
    assert front.end_chunks * 32 <= 2000
    with pytest.raises(ValueError):
        front.set_end_silence(2001)
    with pytest.raises(ValueError):
        front.set_end_silence(2201)


def feed_echo_frames(front, frames, far=.1, raw=.01):
    for _ in range(frames):
        front.push_far(np.full(512, far, np.float32))
        front.update(np.full(512, raw, np.float32))


def measured_front(monkeypatch, *, ratio=.02, far=.1, raw=.01, frames=12):
    class AEC:
        def __init__(self, **kwargs):
            self.stream_delay_ms = None

        def process(self, near, far):
            return near * ratio

        def close(self):
            pass

    monkeypatch.setattr('duplex.AudioProcessor', AEC)
    front = DuplexFrontend(holdoff_s=0)
    front._prob = lambda chunk: 0.0
    feed_echo_frames(front, frames, far=far, raw=raw)
    return front


def test_full_duplex_reliable_requires_live_aec():
    front = DuplexFrontend(aec=False, holdoff_s=0)
    front._prob = lambda chunk: 0.0
    feed_echo_frames(front, 16)
    metrics = front.echo_metrics()
    assert metrics['aec'] is False
    assert metrics['erle_samples'] == 0
    assert metrics['full_duplex_reliable'] is False


def test_full_duplex_reliable_requires_enough_measured_erle_samples(monkeypatch):
    front = measured_front(monkeypatch, frames=8)
    metrics = front.echo_metrics()
    assert 0 < metrics['erle_samples'] < metrics['min_erle_samples']
    assert metrics['erle_db'] >= 30
    assert metrics['residual_level'] <= .01
    assert metrics['full_duplex_reliable'] is False

    feed_echo_frames(front, 16)
    metrics = front.echo_metrics()
    assert metrics['erle_samples'] >= metrics['min_erle_samples']
    assert metrics['full_duplex_reliable'] is True


def test_full_duplex_reliable_rejects_high_residual_level(monkeypatch):
    front = measured_front(monkeypatch, ratio=.02, far=.1, raw=1.0, frames=16)
    metrics = front.echo_metrics()
    assert metrics['erle_db'] >= 30
    assert metrics['residual_level'] > .01
    assert metrics['full_duplex_reliable'] is False


def test_full_duplex_reliable_rejects_high_residual_ratio(monkeypatch):
    front = measured_front(monkeypatch, ratio=.06, far=.01, raw=.1, frames=16)
    metrics = front.echo_metrics()
    assert metrics['erle_db'] >= 15
    assert metrics['residual_level'] <= .01
    assert metrics['residual_ratio'] > .25
    assert metrics['full_duplex_reliable'] is False


def test_full_duplex_reliable_allows_raw_correlation_after_cancellation(monkeypatch):
    # The raw microphone matching the render is the onset veto. It must not
    # mark a measured canceller unreliable: that is the path a barge-in uses.
    far = np.random.default_rng(0).normal(0, .05, 512).astype(np.float32)

    class AEC:
        def __init__(self, **kwargs):
            self.stream_delay_ms = None

        def process(self, near, render):
            return near * .02

        def close(self):
            pass

    monkeypatch.setattr('duplex.AudioProcessor', AEC)
    front = DuplexFrontend(holdoff_s=0)
    front._prob = lambda chunk: 0.0
    for _ in range(16):
        block = far.copy()
        front.push_far(block)
        front.update(block)
    metrics = front.echo_metrics()
    assert metrics['echo_score'] > .5
    assert metrics['erle_db'] >= 15
    assert metrics['residual_level'] <= .01
    assert metrics['residual_ratio'] <= .25
    assert metrics['full_duplex_reliable'] is True


def test_full_duplex_reliable_accepts_measured_suppression(monkeypatch):
    front = measured_front(monkeypatch, ratio=.02, far=.1, raw=.01, frames=16)
    metrics = front.echo_metrics()
    assert metrics['aec'] and metrics['aec_error'] is None
    assert metrics['erle_samples'] >= metrics['min_erle_samples']
    assert metrics['erle_db'] >= 30
    assert metrics['residual_level'] <= .01
    assert metrics['residual_ratio'] <= .25
    assert metrics['echo_score'] <= .5
    assert metrics['full_duplex_reliable'] is True


def test_aec_reset_clears_failure_and_stale_reliability_samples(monkeypatch):
    class AEC:
        fail = False
        instances = []

        def __init__(self, **kwargs):
            self.stream_delay_ms = None
            self.closed = False
            AEC.instances.append(self)

        def process(self, near, far):
            if AEC.fail:
                raise RuntimeError('filter fault')
            return near * .02

        def close(self):
            self.closed = True

    monkeypatch.setattr('duplex.AudioProcessor', AEC)
    front = DuplexFrontend(holdoff_s=0)
    front._prob = lambda chunk: 0.0
    feed_echo_frames(front, 16)
    assert front.echo_metrics()['full_duplex_reliable'] is True

    AEC.fail = True
    front.push_far(np.full(512, .1, np.float32))
    front.update(np.full(512, .01, np.float32))
    failed = front.echo_metrics()
    assert failed['aec_error']
    assert failed['full_duplex_reliable'] is False

    AEC.fail = False
    old = front.aec
    assert front.reset_aec() is True
    assert old.closed and front.aec is not old
    reset = front.echo_metrics()
    assert reset['aec_error'] is None
    assert reset['erle_samples'] == 0
    assert reset['erle_db'] == 0
    assert reset['residual_level'] == 0
    assert reset['echo_score'] == 0
    assert reset['full_duplex_reliable'] is False

    feed_echo_frames(front, 16)
    assert front.echo_metrics()['full_duplex_reliable'] is True


def test_echo_cancellation_continues_through_cancelled_playback_tail():
    from duplex import DuplexFrontend
    class AEC:
        def __init__(self): self.frames = []
        def process(self, near, far):
            self.frames.append(far.copy())
            return near * 0
    front = DuplexFrontend(aec=False)
    front.aec = AEC()
    front._prob = lambda chunk: 0.0
    front.push_far(np.ones(320, np.float32) * .1)
    front.update(np.ones(320, np.float32) * .05)
    front.clear_playback()
    count = len(front.aec.frames)
    _, started, _, clean = front.update(np.ones(320, np.float32) * .05)
    assert len(front.aec.frames) > count
    assert all(not np.any(frame) for frame in front.aec.frames[count:])
    assert not started and not np.any(clean)
    for _ in range(16): front.update(np.zeros(320, np.float32))
    assert not front._far_active


def test_extended_echo_tail_rejects_delayed_render_without_suppressing_unrelated_speech():
    from duplex import DuplexFrontend
    rng = np.random.default_rng(4242)
    render = np.zeros(32000, np.float32)
    render[3200:19200] = rng.normal(0, .06, 16000).astype(np.float32)
    delayed = np.zeros_like(render)
    delayed[8000:] = render[:-8000]
    unrelated = np.zeros_like(render)
    unrelated[24000:30000] = rng.normal(0, .06, 6000).astype(np.float32)

    def onsets(mic, extended):
        opts = {'echo_tail_ms': 1500, 'echo_history_ms': 1600} if extended else {}
        front = DuplexFrontend(aec=False, holdoff_s=0, **opts)
        front._prob = lambda x: .9 if np.sqrt(np.mean(x ** 2)) > .01 else 0.
        starts = []
        for offset in range(0, len(render), 320):
            if 3200 <= offset < 19200:
                front.push_far(render[offset:offset + 320])
            _, started, _, _ = front.update(mic[offset:offset + 320])
            if started:
                starts.append(offset)
        return starts

    assert onsets(delayed, False), 'The default tail must expose this delayed echo control'
    assert not onsets(delayed, True)
    assert onsets(unrelated, True), 'The longer history must still admit unrelated speech'

def test_full_duplex_calibration_does_not_block_a_voice_only_start():
    # ERLE can only be measured while a reply is playing. Before any far path
    # exists, capture must stay usable or a voice-only startup is deadlocked.
    front = DuplexFrontend(aec=False)
    front.aec = object()
    assert front.calibrating() is False
    front.push_far(np.ones(320, np.float32) * .1)
    assert front.calibrating() is True
    front.clear_tail()
    assert front.calibrating() is False


def test_clear_tail_discards_far_and_erle_evidence():
    front = DuplexFrontend(aec=False)
    front.aec = object()
    front.push_far(np.ones(320, np.float32) * .1)
    front._erle_history.append(12.0)
    front.erle_db = 12.0
    front.echo_score = .9
    front.clear_tail()
    assert front._far_active is False
    assert list(front._erle_history) == []
    assert front.erle_db == 0.0 and front.echo_score == 0.0


def test_quiet_echo_residual_does_not_interrupt_but_quiet_user_speech_can():
    class ResidualAEC:
        def __init__(self,ratio):self.ratio=ratio
        def process(self,near,far):return near*self.ratio
    def run(raw_level,ratio):
        front=DuplexFrontend(aec=False,holdoff_s=0)
        front.aec=ResidualAEC(ratio);front._prob=lambda samples:.9
        started=False
        for _ in range(5):
            front.push_far(np.ones(512,np.float32)*.1)
            _,onset,_,_=front.update(np.ones(512,np.float32)*raw_level)
            started|=onset
        return started,front.residual_rejections
    assert run(.028,.04)[0] is False
    assert run(.028,.04)[1]>0
    assert run(.002,1)[0] is True
    assert run(.05,.5)[0] is True


def test_correlation_reference_uses_consumed_audio_and_keeps_render_gaps():
    front = DuplexFrontend(aec=False)
    front._prob = lambda samples: 0.0
    render = np.linspace(-.2, .2, 640, dtype=np.float32)
    front.push_far(render)
    assert len(front._far_history) == 0
    front.update(np.zeros(320, np.float32))
    assert len(front._far_history) == 0
    np.testing.assert_array_equal(front._far_vad_buf, render[:320])
    front.clear_playback()
    front.update(np.zeros(320, np.float32))
    np.testing.assert_array_equal(front._far_history, np.concatenate((render[:320], np.zeros(192))))
    # A subsequent chunk follows the silent interval, not the aborted queue.
    front.push_far(render[:320])
    front.update(np.zeros(320, np.float32))
    front.update(np.zeros(320, np.float32))
    np.testing.assert_array_equal(front._far_history, np.concatenate((render[:320], np.zeros(320), render[:320], np.zeros(64))))


def test_echo_correlation_is_aligned_and_invariant_to_input_block_sizes():
    rng=np.random.default_rng(20261020)
    raw=rng.normal(0,.05,16000).astype(np.float32)
    far=rng.normal(0,.05,16000).astype(np.float32)
    traces=[]
    for frame in [160,320,512,1024]:
        front=DuplexFrontend(aec=False);trace=[]
        def probability(chunk):
            end=front._sample_clock
            expected=DuplexFrontend._echo_similarity(SimpleNamespace(_near_history=raw[:end][-1600:],_far_history=far[:end][-12000:]))
            np.testing.assert_array_equal(front._near_history,raw[:end][-1600:])
            np.testing.assert_array_equal(front._far_history,far[:end][-12000:])
            np.testing.assert_array_equal(front._clean_history,raw[:end][-1600:])
            assert abs(front.echo_score-expected)<1e-7
            trace.append(front.echo_score)
            return 0.
        front._prob=probability
        for offset in range(0,len(raw),frame):
            front.push_far(far[offset:offset+frame]);front.update(raw[offset:offset+frame])
        traces.append(trace)
    for trace in traces[1:]:np.testing.assert_array_equal(trace,traces[0])


def test_frontend_reset_preserves_continuous_aec_and_flushes_partial_decision():
    front=DuplexFrontend(aec=False);front._prob=lambda chunk:0.
    raw=np.linspace(-.1,.1,1700,dtype=np.float32);far=raw[::-1].copy()
    front.push_far(far[:700]);_,_,_,first=front.update(raw[:700])
    assert len(first)==640 and front._sample_clock==512
    front._onset_bits=0b11000
    front.reset()
    assert front._onset_bits==0
    assert front._sample_clock==640 and len(front._mic_buf)==60
    np.testing.assert_array_equal(front._near_history,raw[:640])
    np.testing.assert_array_equal(front._far_history,far[:640])
    front.push_far(far[700:]);_,_,_,second=front.update(raw[700:])
    np.testing.assert_array_equal(np.concatenate((first,second)),raw[:1600])
    np.testing.assert_array_equal(front._far_history,far[:1152])


def onset_sequence(probabilities,**kwargs):
    front=DuplexFrontend(aec=False,**kwargs);values=iter(probabilities);front._prob=lambda chunk:next(values,0.)
    samples=((len(probabilities)*512+319)//320)*320;starts=[]
    for _ in range(samples//320):
        front.push_far(np.full(320,.1,np.float32))
        if front.update(np.full(320,.1,np.float32))[1]:starts.append(front._sample_clock)
    return starts


@pytest.mark.parametrize('window,expected',[(5,[2560]),(3,[])])
def test_confirmation_can_bridge_brief_masking_without_reducing_evidence(window,expected):
    assert onset_sequence([.9,.9,.1,.1,.9],holdoff_s=0,onset_window_chunks=window)==expected


def test_isolated_pairs_and_currently_vetoed_frames_cannot_confirm_speech():
    assert onset_sequence([.9,.9,.1,.1,.1,.9,.9],holdoff_s=0)==[]
    # Three earlier frames precede holdoff; a later cold frame cannot reuse
    # their evidence to trigger an interruption as holdoff expires.
    assert onset_sequence([.9,.9,.9,.1,.1],holdoff_s=.128)==[]


def test_future_queued_speech_cannot_veto_present_microphone_speech():
    rng = np.random.default_rng(20261016)
    near = rng.normal(0, .05, 1600).astype(np.float32)
    present_render = rng.normal(0, .05, 1600).astype(np.float32)
    front = DuplexFrontend(aec=False, holdoff_s=0)
    front._prob = lambda samples: .99
    # A queued future repetition of the near-end signal must not match now.
    front.push_far(np.concatenate((present_render, near)))
    _, started, _, _ = front.update(near)
    assert started
    assert front.echo_score < .6


@pytest.mark.parametrize('reason', ['stop', 'length'])
def test_stream_preserves_completion_reason_and_generated_audio(monkeypatch, reason):
    import io
    events = [audio_event('Hello'), {'choices': [{'delta': {}, 'finish_reason': reason}]}]
    encoded = ''.join('data: '+json.dumps(event)+'\n\n' for event in events) + 'data: [DONE]\n\n'
    client = ServerClient()
    monkeypatch.setattr(client, '_post', lambda payload: io.BytesIO(encoded.encode()))
    turn = Turn(); chunks = []
    client._stream({}, turn, on_audio=chunks.append)
    assert turn.error is None and turn.done.is_set()
    assert turn.finish_reason == reason and turn.truncated == (reason == 'length')
    assert turn.first_text is not None and turn.first_event is not None
    assert turn.text == 'Hello' and len(np.concatenate(chunks)) == 1440


def test_length_limited_reply_is_labelled_and_followup_preserves_context(assistant):
    a = assistant
    original = a.client.chat_turn
    def limited(wav, turn, first, on_audio=None):
        original(wav, turn, first, on_audio)
        turn.finish_reason = 'length'
    a.client.chat_turn = limited
    for _ in range(2):
        a.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: a._active is None)
    assert a.client.calls == [True, False]
    assert a.state()['transcript'][-1].endswith(' [reply reached length limit]')
    assert a.error is None
    assert any(event.get('finish_reason') == 'length' for event in a.diagnostics.recent())


def test_stop_during_echo_callback_prevents_late_device_write(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    writes = []
    aborted = []
    class Output:
        def __init__(self, **kwargs): pass
        def start(self): pass
        def write(self, audio): writes.append(audio.copy()); return False
        def abort(self): aborted.append(True)
        def stop(self): pass
        def close(self): pass
    monkeypatch.setattr('audio_io.sd.OutputStream', Output)
    player = Player()
    player.native_rate = 24000
    player.native_channels = 1
    def reference(audio):
        entered.set()
        assert release.wait(2)
    thread = threading.Thread(target=lambda: player.play_chunks([np.ones(480, np.float32)], on_play=reference))
    thread.start()
    try:
        assert entered.wait(2)
        player.stop()
        release.set()
        thread.join(2)
        assert not thread.is_alive()
        assert aborted == [True] and writes == []
    finally:
        release.set()
        thread.join(2)
