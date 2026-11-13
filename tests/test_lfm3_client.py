import base64
import io
import json
import pathlib
import sys
import time
import urllib.error
import wave

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from client import Turn, wav16k_bytes
from lfm3_client import (ASRError, ASRQualityError, ASRTransportError,
                         LFM3Client)


def wav_ref_bytes():
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b'\x00\x00' * 160)
    return buffer.getvalue()


WAV_REF = wav_ref_bytes()


def test_assistant_closes_both_voice_clients():
    from app import Assistant
    from test_realtime import FakeMic, FakePlayer, FakeFront
    closed = []
    client = LFM3Client('http://127.0.0.1:8080')
    client.close = lambda: closed.append('conversation')
    transcriber = LFM3Client('http://127.0.0.1:8081')
    transcriber.close = lambda: closed.append('transcription')
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=client, asr_client=transcriber)
    app.close()
    assert closed == ['conversation', 'transcription']


class Socket:
    def __init__(self, events):
        self.events = iter(events)
        self.sent = []
        self.closed = False
    def recv(self): return json.dumps(next(self.events))
    def send(self, message): self.sent.append(json.loads(message))
    def settimeout(self, timeout): pass
    def close(self): self.closed = True


class InfiniteSocket(Socket):
    def __init__(self, events, delay=0.0):
        super().__init__(events)
        self.delay = delay
    def recv(self):
        if self.delay:
            time.sleep(self.delay)
        try:
            return json.dumps(next(self.events))
        except StopIteration:
            return json.dumps({'type': 'response.output_text.delta', 'delta': 'more'})


class FailingSocket(Socket):
    def recv(self):
        raise OSError('transcription socket died')


def initial_events():
    return [{'type': 'session.created', 'session': {'audio': {'input': {'format': {'rate': 16000}},
             'output': {'format': {'rate': 24000}}}}}, {'type': 'session.updated'}]


def test_realtime_chat_streams_and_reuses_context(monkeypatch):
    pcm = np.array([500, -500], dtype='<i2').tobytes()
    output = [{'type': 'response.output_text.delta', 'delta': 'Hello'},
              {'type': 'response.output_audio.delta', 'delta': base64.b64encode(pcm).decode()},
              {'type': 'response.done', 'response': {'status': 'completed'}}]
    sock = Socket(initial_events() + output + output)
    connections = []
    monkeypatch.setattr('lfm3_client.websocket.create_connection', lambda *a, **k: connections.append(sock) or sock)
    client = LFM3Client()
    wav = wav16k_bytes(np.ones(4000, np.float32) * .1)
    chunks = []
    for first in (True, False):
        turn = Turn()
        client.chat_turn(wav, turn, first, on_audio=chunks.append)
        assert turn.done.is_set() and turn.error is None and turn.text == 'Hello'
        assert turn.audio_samples == 2
    assert len(connections) == 1
    assert sum(message['type'] == 'response.create' for message in sock.sent) == 2
    assert np.concatenate(chunks).shape == (4,)
    client.close()
    assert sock.closed


def test_client_reconnects_before_the_server_context_overflows(monkeypatch):
    pcm = np.array([500, -500], dtype='<i2').tobytes()
    output = [{'type': 'response.output_text.delta', 'delta': 'Hello'},
              {'type': 'response.output_audio.delta',
               'delta': base64.b64encode(pcm).decode()},
              {'type': 'response.done', 'response': {'status': 'completed'}}]
    connections = []
    socks = [Socket(initial_events() + output + output) for _ in range(3)]

    def connect(*args, **kwargs):
        sock = socks[len(connections)]
        connections.append(sock)
        return sock

    monkeypatch.setattr('lfm3_client.websocket.create_connection', connect)
    client = LFM3Client()
    client.max_context_turns = 2
    wav = wav16k_bytes(np.ones(4000, np.float32) * .1)
    for index in range(5):
        turn = Turn()
        client.chat_turn(wav, turn, index == 0,
                         on_audio=lambda audio: None)
        assert turn.error is None and turn.text == 'Hello'
    # First turn, then a reconnect before turn 3 and before turn 5.
    assert len(connections) == 3
    assert all(sock.sent for sock in connections[:2])
    client.close()


def test_client_reconnects_before_the_prompt_budget_overflows(monkeypatch):
    pcm = np.array([500, -500], dtype='<i2').tobytes()
    output = [{'type': 'response.output_text.delta', 'delta': 'Hello'},
              {'type': 'response.output_audio.delta',
               'delta': base64.b64encode(pcm).decode()},
              {'type': 'response.done', 'response': {'status': 'completed'}}]
    connections = []
    socks = [Socket(initial_events() + output + output) for _ in range(3)]

    def connect(*args, **kwargs):
        sock = socks[len(connections)]
        connections.append(sock)
        return sock

    monkeypatch.setattr('lfm3_client.websocket.create_connection', connect)
    client = LFM3Client()
    client.max_context_turns = 99
    client.max_context_chars = 100
    client.chat_text('x' * 80, Turn(), True, collect_audio=False)
    client.chat_text('y' * 80, Turn(), False, collect_audio=False)
    # The second prompt would put the accumulated context over 100 chars.
    assert len(connections) == 2
    client.close()


def test_text_stream_callback_can_suppress_model_audio(monkeypatch):
    pcm = np.array([500, -500], dtype='<i2').tobytes()
    sock = Socket(initial_events() + [
        {'type': 'response.output_text.delta', 'delta': 'At once, '},
        {'type': 'response.output_text.delta', 'delta': 'sir.'},
        {'type': 'response.output_audio.delta', 'delta': base64.b64encode(pcm).decode()},
        {'type': 'response.done', 'response': {'status': 'completed'}}])
    monkeypatch.setattr('lfm3_client.websocket.create_connection', lambda *a, **k: sock)
    client = LFM3Client()
    turn, seen = Turn(), []
    client.chat_text('Status?', turn, first=True, on_text=seen.append,
                     collect_audio=False, require_audio=False)
    assert seen == ['At once, ', 'sir.']
    assert turn.text == 'At once, sir.'
    assert turn.audio_samples == 0 and turn.ttft is None
    assert turn.error is None and turn.done.is_set()


def test_text_only_sets_the_wire_output_modality(monkeypatch):
    sock = Socket(initial_events() + [
        {'type': 'response.output_text.delta', 'delta': 'Text only.'},
        {'type': 'response.done', 'response': {'status': 'completed'}}])
    monkeypatch.setattr('lfm3_client.websocket.create_connection', lambda *a, **k: sock)
    client = LFM3Client()
    client.text_only = True
    turn = Turn()
    client.chat_text('Status?', turn, first=True, collect_audio=False,
                     require_audio=False)
    update = next(item for item in sock.sent if item['type'] == 'session.update')
    assert update['session']['output_modalities'] == ['text']
    assert turn.error is None and turn.text == 'Text only.'


def test_response_deadline_covers_the_whole_stream(monkeypatch):
    sock = InfiniteSocket(initial_events(), delay=.002)
    monkeypatch.setattr('lfm3_client.websocket.create_connection', lambda *a, **k: sock)
    client = LFM3Client(timeout=.05)
    turn = Turn()
    client.chat_text('Status?', turn, first=True, collect_audio=False,
                     require_audio=False)
    assert 'timed out' in turn.error.lower()
    assert turn.done.is_set()


def test_incomplete_response_keeps_partial_text_and_audio():
    pcm = np.array([500, -500], dtype='<i2').tobytes()

    class Client(LFM3Client):
        def _connect(self, turn, transcription=False):
            return Socket([
                {'type': 'response.output_text.delta', 'delta': 'Partial answer'},
                {'type': 'response.output_audio.delta',
                 'delta': base64.b64encode(pcm).decode()},
                {'type': 'response.done', 'response': {
                    'status': 'incomplete',
                    'incomplete_details': 'max_output_tokens'}},
            ]), 24000

    turn, chunks = Turn(), []
    Client().chat_text('Status?', turn, first=True, on_audio=chunks.append)
    assert turn.error is None
    assert turn.finish_reason == 'length'
    assert turn.text == 'Partial answer'
    assert turn.audio_samples == 2 and len(chunks) == 1
    assert 'max_output_tokens' in turn.incomplete_reason


def test_failed_and_cancelled_responses_are_errors():
    for status in ('failed', 'cancelled'):
        class Client(LFM3Client):
            def _connect(self, turn, transcription=False):
                return Socket(initial_events() + [
                    {'type': 'response.output_text.delta', 'delta': 'Draft'},
                    {'type': 'response.done', 'response': {
                        'status': status, 'status_details': 'server detail'}},
                ]), 24000

        turn = Turn()
        Client().chat_text('Status?', turn, first=True, collect_audio=False,
                           require_audio=False)
        assert status in turn.error
        assert 'server detail' in turn.error
        assert turn.done.is_set()


def test_text_prompt_uses_conversation_not_speech_synthesis(monkeypatch):
    pcm = np.array([500, -500], dtype='<i2').tobytes()
    sock = Socket(initial_events() + [
        {'type': 'response.output_text.delta', 'delta': 'Four.'},
        {'type': 'response.output_audio.delta', 'delta': base64.b64encode(pcm).decode()},
        {'type': 'response.done', 'response': {'status': 'completed'}}])
    monkeypatch.setattr('lfm3_client.websocket.create_connection', lambda *a, **k: sock)
    client = LFM3Client()
    turn, requests = Turn(), []
    turn.request_observer = requests.append
    client.chat_text('What is two plus two?', turn, first=True)
    sent = next(x for x in sock.sent if x['type'] == 'conversation.item.create')
    assert sent['item']['content'][0]['text'] == 'What is two plus two?'
    assert requests[0]['text'] == 'What is two plus two?'
    assert turn.text == 'Four.' and turn.audio_samples == 2 and turn.error is None


def test_typed_and_spoken_turns_share_the_lfm3_conversation(monkeypatch):
    pcm = base64.b64encode(np.array([500], dtype='<i2').tobytes()).decode()
    output = [{'type': 'response.output_text.delta', 'delta': 'Answer.'},
              {'type': 'response.output_audio.delta', 'delta': pcm},
              {'type': 'response.done', 'response': {'status': 'completed'}}]
    sock = Socket(initial_events() + output + output)
    connections = []
    monkeypatch.setattr('lfm3_client.websocket.create_connection',
                        lambda *a, **k: connections.append(sock) or sock)
    client = LFM3Client()
    typed, spoken = Turn(), Turn()
    client.chat_text('Remember my name.', typed, first=True)
    client.chat_turn(wav16k_bytes(np.ones(800, np.float32)), spoken, first=False)
    assert len(connections) == 1
    assert typed.error is None and spoken.error is None
    assert [event['type'] for event in sock.sent].count('response.create') == 2
    assert any(event['type'] == 'conversation.item.create' for event in sock.sent)
    assert any(event['type'] == 'input_audio_buffer.append' for event in sock.sent)


def test_transcription_uses_separate_session(monkeypatch):
    sock = Socket(initial_events() + [{'type': 'conversation.item.input_audio_transcription.completed',
                                      'transcript': 'Hello there'}])
    monkeypatch.setattr('lfm3_client.websocket.create_connection', lambda *a, **k: sock)
    turn = Turn()
    text = LFM3Client().asr_text(wav16k_bytes(np.ones(800, np.float32)), turn=turn)
    assert text == 'Hello there' and turn.done.is_set() and sock.closed
    assert sock.sent[0]['session']['type'] == 'transcription'
    assert sock.sent[-1] == {'type': 'input_audio_buffer.commit', 'final': True}


def test_interrupted_question_is_transcribed_and_supplied_as_context(monkeypatch):
    pcm = np.array([500, -500], dtype='<i2').tobytes()
    sock = Socket(initial_events() + [
        {'type': 'response.output_text.delta', 'delta': 'Try a warm bath.'},
        {'type': 'response.output_audio.delta', 'delta': base64.b64encode(pcm).decode()},
        {'type': 'response.done', 'response': {'status': 'completed'}}])
    monkeypatch.setattr('lfm3_client.websocket.create_connection', lambda *a, **k: sock)
    client = LFM3Client()
    def transcribe(wav, turn):
        assert wav == b'previous audio'
        turn.text_parts.append('Give me ways to relax.')
        turn.done.set()
        return turn.text
    monkeypatch.setattr(client, 'asr_text', transcribe)
    turn = Turn()
    client.chat_turn(wav16k_bytes(np.ones(800, np.float32)), turn, True,
                     recovery_wav=b'previous audio', recovery_reply='Try going for a walk.')
    context = next(x for x in sock.sent if x['type'] == 'conversation.item.create')
    assert 'Give me ways to relax.' in context['item']['content'][0]['text']
    assert 'may not have been heard' in context['item']['content'][0]['text']
    assert 'Try going for a walk.' in context['item']['content'][0]['text']
    assert turn.text == 'Try a warm bath.' and turn.error is None and turn.done.is_set()


def test_failed_context_transcription_falls_back_to_fresh_turn(monkeypatch):
    pcm = np.array([500], dtype='<i2').tobytes()
    sock = Socket(initial_events() + [
        {'type': 'response.output_audio.delta', 'delta': base64.b64encode(pcm).decode()},
        {'type': 'response.done', 'response': {'status': 'completed'}}])
    monkeypatch.setattr('lfm3_client.websocket.create_connection', lambda *a, **k: sock)
    client = LFM3Client()
    def fail(wav, turn):
        turn.error = 'transcription unavailable'
        raise RuntimeError(turn.error)
    monkeypatch.setattr(client, 'asr_text', fail)
    turn = Turn()
    client.chat_turn(wav16k_bytes(np.ones(800, np.float32)), turn, True, recovery_wav=b'old')
    assert turn.error is None and turn.audio_samples == 1 and turn.done.is_set()
    assert not any(x['type'] == 'conversation.item.create' for x in sock.sent)


def test_cancellation_during_recovery_never_starts_a_new_reply(monkeypatch):
    client = LFM3Client()
    def cancel(wav, turn):
        turn.abort()
        turn.done.set()
        return ''
    monkeypatch.setattr(client, 'asr_text', cancel)
    monkeypatch.setattr('lfm3_client.websocket.create_connection',
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError('unexpected connection')))
    turn = Turn()
    client.chat_turn(wav16k_bytes(np.ones(800, np.float32)), turn, True, recovery_wav=b'old')
    assert turn.cancel.is_set() and turn.done.is_set() and turn.error is None


def test_tts_handles_split_pcm_frames(monkeypatch):
    data = np.array([.25, -.5, .75], dtype='<f4').tobytes()
    class Response:
        headers = {'Content-Type': 'audio/pcm;rate=24000;encoding=float;bits=32'}
        def __init__(self): self.parts = iter([data[:3], data[3:7], data[7:], b''])
        def read1(self, n): return next(self.parts)
        def close(self): pass
    monkeypatch.setattr('lfm3_client.urllib.request.urlopen', lambda *a, **k: Response())
    turn = Turn(); chunks = []
    LFM3Client().tts('Hello', turn, on_audio=chunks.append)
    assert turn.error is None and turn.done.is_set()
    np.testing.assert_array_equal(np.concatenate(chunks), [.25, -.5, .75])


def test_cancelled_turn_does_not_connect(monkeypatch):
    monkeypatch.setattr('lfm3_client.websocket.create_connection', lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    turn = Turn(); turn.abort()
    LFM3Client().chat_turn(wav16k_bytes(np.ones(8)), turn, True)
    assert turn.done.is_set() and turn.error is None


def test_tts_rejects_wrong_format_and_releases_lock(monkeypatch):
    class Response:
        headers = {'Content-Type': 'audio/wav'}
        def close(self): pass
    monkeypatch.setattr('lfm3_client.urllib.request.urlopen', lambda *a, **k: Response())
    client = LFM3Client(); turn = Turn()
    client.tts('Hello', turn)
    assert turn.done.is_set() and 'format' in turn.error
    assert client.request_lock.acquire(blocking=False)
    client.request_lock.release()


def test_tts_close_failure_does_not_mask_result_or_leak_lock(monkeypatch):
    class Response:
        headers = {'Content-Type': 'audio/pcm;rate=24000;encoding=float;bits=32'}
        def __init__(self): self.data = iter([np.array([.1], '<f4').tobytes(), b''])
        def read1(self, n): return next(self.data)
        def close(self): raise OSError('close failed')
    monkeypatch.setattr('lfm3_client.urllib.request.urlopen', lambda *a, **k: Response())
    client = LFM3Client(); turn = Turn()
    client.tts('Hello', turn)
    assert turn.done.is_set() and turn.error is None and turn.audio_samples == 1
    assert client.request_lock.acquire(blocking=False)
    client.request_lock.release()


def test_set_voice_params_passes_sampling_and_voice_to_tts(monkeypatch):
    captured = {}
    class Response:
        headers = {'Content-Type': 'audio/pcm;rate=24000;encoding=float;bits=32'}
        def __init__(self): self.data = iter([np.array([.1], '<f4').tobytes(), b''])
        def read1(self, n): return next(self.data)
        def close(self): pass
    def fake_urlopen(req, timeout=None):
        captured['payload'] = json.loads(req.data.decode('utf-8'))
        return Response()
    monkeypatch.setattr('lfm3_client.urllib.request.urlopen', fake_urlopen)
    client = LFM3Client()
    client.set_voice_params(temperature=0.55, top_k=30, top_p=0.88, min_p=0.06,
                            repeat_penalty=1.08, voice='jarvis', lang='en-gb')
    turn = Turn()
    client.tts('Hello', turn)
    assert turn.error is None
    assert captured['payload']['temperature'] == 0.55
    assert captured['payload']['top_k'] == 30
    assert captured['payload']['top_p'] == 0.88
    assert captured['payload']['min_p'] == 0.06
    assert captured['payload']['repeat_penalty'] == 1.08
    assert captured['payload']['voice'] == 'jarvis'
    assert captured['payload']['lang'] == 'en-gb'


def test_tts_sends_optional_fixed_seed(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_TTS_SEED', '20261029')
    payloads = capture_tts_requests(monkeypatch, [PcmResponse()])
    client = LFM3Client()
    client.tts('Hello', Turn())
    assert payloads[0]['seed'] == 20261029
    monkeypatch.setenv('LOCALVOICE_TTS_SEED', 'not-a-number')
    later = capture_tts_requests(monkeypatch, [PcmResponse()])
    client.tts('Again', Turn())
    assert 'seed' not in later[0]


def test_tts_sends_a_speaker_ref_once_and_warns_that_it_is_unverified(
        monkeypatch, tmp_path):
    reference = tmp_path / 'reference.wav'
    reference.write_bytes(WAV_REF)
    monkeypatch.setenv('LOCALVOICE_SPEAKER_REF', str(reference))
    monkeypatch.delenv('LOCALVOICE_CAPTURED_SPEAKER_REF', raising=False)
    monkeypatch.delenv('LOCALVOICE_TTS_SPEAKER_REF_REPEAT', raising=False)
    payloads = capture_tts_requests(monkeypatch, [PcmResponse(), PcmResponse()])
    client = LFM3Client()
    client.tts('Hello', Turn())
    client.tts('Again', Turn())
    assert 'speaker_ref_b64' in payloads[0]
    assert 'speaker_ref_b64' not in payloads[1]
    assert client.tts_metrics['speaker_ref_sent'] == 1
    assert client.tts_metrics['speaker_ref_omitted'] == 1
    assert client.tts_metrics['speaker_ref_unverified'] == 1
    assert client.last_tts_warning['reason'] == 'speaker_ref_unverified'
    assert 'not voice cloning' in client.last_tts_warning['message']


def test_tts_speaker_ref_can_be_disabled(monkeypatch, tmp_path):
    reference = tmp_path / 'reference.wav'
    reference.write_bytes(WAV_REF)
    monkeypatch.setenv('LOCALVOICE_SPEAKER_REF', str(reference))
    monkeypatch.setenv('LOCALVOICE_TTS_SPEAKER_REF', '0')
    payloads = capture_tts_requests(monkeypatch, [PcmResponse()])
    client = LFM3Client()
    client.tts('Hello', Turn())
    assert 'speaker_ref_b64' not in payloads[0]
    assert client.last_tts_warning is None
    assert client.tts_metrics['speaker_ref_omitted'] == 1


class PcmResponse:
    headers = {'Content-Type': 'audio/pcm;rate=24000;encoding=float;bits=32'}

    def __init__(self, samples=(.1,)):
        self.data = iter([np.asarray(samples, dtype='<f4').tobytes(), b''])

    def read1(self, n):
        return next(self.data)

    def close(self):
        pass


def capture_tts_requests(monkeypatch, responses):
    payloads = []

    def fake_urlopen(req, timeout=None):
        payloads.append(json.loads(req.data.decode('utf-8')))
        result = responses.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr('lfm3_client.urllib.request.urlopen', fake_urlopen)
    return payloads


class ProbeResponse:
    def __init__(self, data=b'\x00' * 16,
                 content_type='audio/pcm;rate=24000;encoding=float;bits=32'):
        self.headers = {'Content-Type': content_type}
        self.data = data

    def read(self, size):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_probe_tts_validates_content_type_and_body(monkeypatch):
    monkeypatch.setattr('lfm3_client.urllib.request.urlopen',
                        lambda *args, **kwargs: ProbeResponse())
    assert LFM3Client().probe_tts() is None
    monkeypatch.setattr('lfm3_client.urllib.request.urlopen',
                        lambda *args, **kwargs: ProbeResponse(data=b''))
    assert 'empty audio' in LFM3Client().probe_tts()
    monkeypatch.setattr(
        'lfm3_client.urllib.request.urlopen',
        lambda *args, **kwargs: ProbeResponse(content_type='text/html'))
    assert 'unexpected content type' in LFM3Client().probe_tts()


def test_tts_first_chunk_timeout_is_bounded(monkeypatch):
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured['timeout'] = timeout
        return PcmResponse()

    monkeypatch.setattr('lfm3_client.urllib.request.urlopen', fake_urlopen)
    monkeypatch.setenv('LOCALVOICE_LFM3_TTS_FIRST_CHUNK_S', '3')
    LFM3Client().tts('Hello', Turn())
    assert captured['timeout'] is not None
    assert captured['timeout'] <= 3.1


def test_tts_enforces_an_absolute_first_chunk_deadline(monkeypatch):
    class TrickleResponse(PcmResponse):
        def __init__(self):
            super().__init__()
            self.first = True

        def read1(self, n):
            if self.first:
                self.first = False
                time.sleep(.2)
                return np.asarray([.1], dtype='<f4').tobytes()
            return b''

    monkeypatch.setattr(
        'lfm3_client.urllib.request.urlopen',
        lambda *args, **kwargs: TrickleResponse())
    monkeypatch.setenv('LOCALVOICE_LFM3_TTS_FIRST_CHUNK_S', '0.1')
    turn = Turn()
    LFM3Client().tts('Hello', turn)
    assert turn.error and 'first chunk timed out' in turn.error


def test_tts_omits_a_non_wav_speaker_ref(monkeypatch, tmp_path):
    reference = tmp_path / 'reference.wav'
    reference.write_bytes(b'not a wav file')
    monkeypatch.setenv('LOCALVOICE_SPEAKER_REF', str(reference))
    monkeypatch.delenv('LOCALVOICE_CAPTURED_SPEAKER_REF', raising=False)
    payloads = capture_tts_requests(monkeypatch, [PcmResponse()])
    client = LFM3Client()
    client.tts('Hello', Turn())
    assert 'speaker_ref_b64' not in payloads[0]
    assert client.tts_metrics['speaker_ref_omitted'] == 1


def test_tts_omits_an_oversized_speaker_ref(monkeypatch, tmp_path):
    reference = tmp_path / 'reference.wav'
    reference.write_bytes(b'RIFF' + b'\0' * (8 * 1024 * 1024))
    monkeypatch.setenv('LOCALVOICE_SPEAKER_REF', str(reference))
    monkeypatch.delenv('LOCALVOICE_CAPTURED_SPEAKER_REF', raising=False)
    payloads = capture_tts_requests(monkeypatch, [PcmResponse()])
    client = LFM3Client()
    client.tts('Hello', Turn())
    assert 'speaker_ref_b64' not in payloads[0]
    assert client.tts_metrics['speaker_ref_omitted'] == 1


def test_tts_prefers_explicit_speaker_ref_file_over_captured(monkeypatch, tmp_path):
    explicit = tmp_path / 'explicit.wav'
    captured = tmp_path / 'captured.wav'
    explicit.write_bytes(WAV_REF)
    captured.write_bytes(WAV_REF)
    monkeypatch.setenv('LOCALVOICE_SPEAKER_REF', str(explicit))
    monkeypatch.setenv('LOCALVOICE_CAPTURED_SPEAKER_REF', str(captured))
    payloads = capture_tts_requests(monkeypatch, [PcmResponse()])
    turn = Turn()
    LFM3Client().tts('Hello', turn)
    assert turn.error is None
    assert payloads[0]['speaker_ref_b64'] == base64.b64encode(
        explicit.read_bytes()).decode()


def test_tts_normalizes_an_explicit_base64_speaker_ref(monkeypatch, tmp_path):
    raw = WAV_REF
    encoded = base64.b64encode(raw).decode()
    wrapped = encoded[:8] + '\n' + encoded[8:]
    monkeypatch.setenv('LOCALVOICE_SPEAKER_REF', '  ' + wrapped + '  ')
    captured = tmp_path / 'captured.wav'
    captured.write_bytes(WAV_REF)
    monkeypatch.setenv('LOCALVOICE_CAPTURED_SPEAKER_REF', str(captured))
    payloads = capture_tts_requests(monkeypatch, [PcmResponse()])
    turn = Turn()
    LFM3Client().tts('Hello', turn)
    assert turn.error is None
    assert payloads[0]['speaker_ref_b64'] == encoded


def test_tts_uses_captured_speaker_ref_when_explicit_is_unusable(monkeypatch, tmp_path):
    captured = tmp_path / 'captured.wav'
    captured.write_bytes(WAV_REF)
    monkeypatch.setenv('LOCALVOICE_SPEAKER_REF', str(tmp_path / 'missing.wav'))
    monkeypatch.setenv('LOCALVOICE_CAPTURED_SPEAKER_REF', str(captured))
    payloads = capture_tts_requests(monkeypatch, [PcmResponse()])
    turn = Turn()
    LFM3Client().tts('Hello', turn)
    assert turn.error is None
    assert payloads[0]['speaker_ref_b64'] == base64.b64encode(
        captured.read_bytes()).decode()


def test_tts_omits_an_unusable_speaker_ref(monkeypatch, tmp_path):
    monkeypatch.setenv('LOCALVOICE_SPEAKER_REF', str(tmp_path / 'missing.wav'))
    monkeypatch.setenv('LOCALVOICE_CAPTURED_SPEAKER_REF', 'not base64!')
    payloads = capture_tts_requests(monkeypatch, [PcmResponse()])
    turn = Turn()
    LFM3Client().tts('Hello', turn)
    assert turn.error is None
    assert 'speaker_ref_b64' not in payloads[0]


def test_tts_retries_without_a_rejected_speaker_ref(monkeypatch, tmp_path):
    reference = tmp_path / 'reference.wav'
    reference.write_bytes(WAV_REF)
    monkeypatch.setenv('LOCALVOICE_SPEAKER_REF', str(reference))
    monkeypatch.delenv('LOCALVOICE_CAPTURED_SPEAKER_REF', raising=False)
    rejection = urllib.error.HTTPError(
        'http://127.0.0.1:8080/tts', 400, 'Bad Request', {},
        io.BytesIO(b'the model has no voice conditioning, '
                   b'the speaker file is ignored'))
    payloads = capture_tts_requests(monkeypatch, [rejection, PcmResponse()])
    client = LFM3Client()
    turn = Turn()
    client.tts('Hello', turn)
    assert turn.error is None and turn.audio_samples == 1
    assert 'speaker_ref_b64' in payloads[0]
    assert 'speaker_ref_b64' not in payloads[1]
    assert client.last_tts_fallback == {
        'reason': 'speaker_ref_unsupported', 'status': 400}

    later = capture_tts_requests(monkeypatch, [PcmResponse()])
    client.tts('Again', Turn())
    assert 'speaker_ref_b64' not in later[0]


def test_tts_does_not_retry_an_unrelated_bad_request(monkeypatch, tmp_path):
    reference = tmp_path / 'reference.wav'
    reference.write_bytes(WAV_REF)
    monkeypatch.setenv('LOCALVOICE_SPEAKER_REF', str(reference))
    monkeypatch.delenv('LOCALVOICE_CAPTURED_SPEAKER_REF', raising=False)
    rejection = urllib.error.HTTPError(
        'http://127.0.0.1:8080/tts', 400, 'Bad Request', {},
        io.BytesIO(b'"input" must be a non-empty string'))
    payloads = capture_tts_requests(monkeypatch, [rejection])
    turn = Turn()
    LFM3Client().tts('Hello', turn)
    assert turn.error and 'HTTP Error 400' in turn.error
    assert len(payloads) == 1


def test_tts_reads_the_captured_reference_at_call_time(monkeypatch, tmp_path):
    client = LFM3Client()
    captured = tmp_path / 'captured.wav'
    captured.write_bytes(WAV_REF)
    monkeypatch.delenv('LOCALVOICE_SPEAKER_REF', raising=False)
    monkeypatch.setenv('LOCALVOICE_CAPTURED_SPEAKER_REF', str(captured))
    payloads = capture_tts_requests(monkeypatch, [PcmResponse()])
    turn = Turn()
    client.tts('Hello', turn)
    assert turn.error is None
    assert payloads[0]['speaker_ref_b64'] == base64.b64encode(
        captured.read_bytes()).decode()


def test_long_audio_with_empty_transcript_returns_a_clear_retry_error(monkeypatch):
    sock = Socket(initial_events() + [{
        'type': 'conversation.item.input_audio_transcription.completed',
        'transcript': ''}])
    monkeypatch.setattr('lfm3_client.websocket.create_connection',
                        lambda *a, **k: sock)
    turn = Turn()
    with pytest.raises(ASRQualityError) as error:
        LFM3Client().asr_text(
            wav16k_bytes(np.zeros(3 * 16000, np.float32)), turn=turn)
    assert 'didn\'t catch that' in str(error.value)
    assert error.value.retryable and error.value.fallback == 'retry'
    assert 'didn\'t catch that' in turn.error
    assert LFM3Client().last_asr is None  # instance-scoped, not global


def test_long_audio_with_too_short_transcript_is_rejected(monkeypatch):
    sock = Socket(initial_events() + [{
        'type': 'conversation.item.input_audio_transcription.completed',
        'transcript': 'mm'}])
    monkeypatch.setattr('lfm3_client.websocket.create_connection',
                        lambda *a, **k: sock)
    client = LFM3Client()
    with pytest.raises(ASRQualityError):
        client.asr_text(wav16k_bytes(np.zeros(3 * 16000, np.float32)),
                        turn=Turn())
    assert client.last_asr['reason'] in ('too_short', 'low_information')
    assert client.last_asr['transport_ok'] is True


def test_a_legitimate_short_command_in_long_audio_is_kept(monkeypatch):
    sock = Socket(initial_events() + [{
        'type': 'conversation.item.input_audio_transcription.completed',
        'transcript': 'stop'}])
    monkeypatch.setattr('lfm3_client.websocket.create_connection',
                        lambda *a, **k: sock)
    client = LFM3Client()
    assert client.asr_text(
        wav16k_bytes(np.zeros(3 * 16000, np.float32)), turn=Turn()) == 'stop'
    assert client.last_asr['ok'] is True


def test_asr_transport_failure_exposes_a_retry_path(monkeypatch):
    sock = FailingSocket(initial_events())
    monkeypatch.setattr('lfm3_client.websocket.create_connection',
                        lambda *a, **k: sock)
    client = LFM3Client()
    turn = Turn()
    with pytest.raises(ASRTransportError) as error:
        client.asr_text(wav16k_bytes(np.zeros(1600, np.float32)), turn=turn)
    assert isinstance(error.value, ASRError)
    assert error.value.retryable and error.value.fallback == 'retry'
    assert client.last_asr['transport_ok'] is False
    assert 'Transcription failed' in client.last_asr['message']
    assert turn.done.is_set()


def test_asr_result_returns_a_structured_retry_result(monkeypatch):
    sock = Socket(initial_events() + [{
        'type': 'conversation.item.input_audio_transcription.completed',
        'transcript': ''}])
    monkeypatch.setattr('lfm3_client.websocket.create_connection',
                        lambda *a, **k: sock)
    result = LFM3Client().asr_result(
        wav16k_bytes(np.zeros(3 * 16000, np.float32)), retry=False)
    assert result['ok'] is False
    assert result['reason'] == 'empty'
    assert result['retryable'] is True and result['fallback'] == 'retry'
    assert "didn't catch that" in result['message']

# --- Loop 3: ASR quality fixtures ---

def _seconds_wav(seconds):
    return wav16k_bytes(np.zeros(int(seconds * 16000), np.float32))


@pytest.mark.parametrize('transcript,seconds', [
    ('Yeah.', 3.2),
    ('Thank you.', 3.2),
    ('Yes.', 4.4),
    ('I see too.', 3.2),
    ('Sir.', 3.2),
    ('イオアク', 3.2),
])
def test_observed_asr_hallucinations_are_rejected(transcript, seconds):
    result = LFM3Client._asr_quality(_seconds_wav(seconds), transcript)
    assert result['ok'] is False
    assert result['asr_ok'] is False
    assert result['reason'] in ('low_information', 'too_short', 'script_mismatch')


@pytest.mark.parametrize('transcript,seconds', [
    ('stop', 6.0),
    ('cancel', 8.0),
    ('yes', 2.0),
    ('no', 2.4),
    ('okay', 2.0),
])
def test_legitimate_short_commands_survive_the_gate(transcript, seconds):
    result = LFM3Client._asr_quality(_seconds_wav(seconds), transcript)
    assert result['ok'] is True and result['asr_ok'] is True


def test_asr_result_retries_once_then_returns_a_clarification(monkeypatch):
    client = LFM3Client()
    calls = []

    def fail(wav, max_tokens=128, turn=None):
        calls.append('attempt')
        raise ASRQualityError("I didn't catch that clearly.")

    def retry(wav, max_tokens=128, turn=None):
        calls.append('retry')
        raise ASRQualityError("I didn't catch that clearly.")

    monkeypatch.setattr(client, 'asr_text', fail)
    monkeypatch.setattr(client, 'retry_asr', retry)
    result = client.asr_result(b'wav')
    assert calls == ['attempt', 'retry']
    assert result['ok'] is False and result['asr_ok'] is False
    assert result['attempts'] == 2
    assert "didn't catch that" in result['message']


def test_asr_result_keeps_a_successful_retry(monkeypatch):
    client = LFM3Client()
    calls = []

    def fail(wav, max_tokens=128, turn=None):
        calls.append('attempt')
        raise ASRQualityError("I didn't catch that clearly.")

    def retry(wav, max_tokens=128, turn=None):
        calls.append('retry')
        return 'stop'

    monkeypatch.setattr(client, 'asr_text', fail)
    monkeypatch.setattr(client, 'retry_asr', retry)
    result = client.asr_result(b'wav')
    assert result['ok'] is True and result['asr_ok'] is True
    assert result['text'] == 'stop' and result['attempts'] == 2


# --- Loop 3: deadlines ---

def test_default_deadlines_exceed_the_observed_sixty_second_completion(monkeypatch):
    for name in ('LOCALVOICE_LFM3_DEADLINE_S', 'LOCALVOICE_LFM3_ASR_DEADLINE_S',
                 'LOCALVOICE_LFM3_TTS_DEADLINE_S',
                 'LOCALVOICE_LFM3_HANDSHAKE_DEADLINE_S'):
        monkeypatch.delenv(name, raising=False)
    deadlines = LFM3Client().deadlines()
    assert deadlines['generation_s'] > 60.6
    assert deadlines['asr_s'] > 60.6
    assert deadlines['tts_s'] > 60.6
    assert deadlines['handshake_s'] > 0


def test_deadlines_are_configurable(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_LFM3_DEADLINE_S', '75')
    monkeypatch.setenv('LOCALVOICE_LFM3_ASR_DEADLINE_S', '70')
    monkeypatch.setenv('LOCALVOICE_LFM3_TTS_DEADLINE_S', '80')
    monkeypatch.setenv('LOCALVOICE_LFM3_HANDSHAKE_DEADLINE_S', '10')
    assert LFM3Client().deadlines() == {
        'generation_s': 75.0, 'asr_s': 70.0,
        'tts_s': 80.0, 'handshake_s': 10.0}


def test_a_slow_sixty_point_six_second_completion_is_not_aborted(monkeypatch):
    clock = {'t': 1000.0}
    monkeypatch.setattr('lfm3_client.time.monotonic', lambda: clock['t'])
    monkeypatch.setattr('lfm3_client.time.perf_counter', lambda: clock['t'])
    output = [{'type': 'response.output_text.delta', 'delta': str(index)}
              for index in range(5)]
    output.append({'type': 'response.done',
                   'response': {'status': 'completed'}})

    class SlowSocket(Socket):
        def recv(self):
            clock['t'] += 10.1  # six generation events = 60.6 s
            return super().recv()

    sock = SlowSocket(initial_events() + output)
    monkeypatch.setattr('lfm3_client.websocket.create_connection',
                        lambda *a, **k: sock)
    monkeypatch.setenv('LOCALVOICE_LFM3_DEADLINE_S', '60.7')
    turn = Turn()
    LFM3Client().chat_text('slow', turn, first=True, collect_audio=False,
                           require_audio=False)
    assert turn.error is None
    assert turn.finish_reason == 'stop'
    assert turn.text == '01234'


def test_continuous_tts_stream_hits_the_total_read_deadline(monkeypatch):
    class EndlessResponse:
        headers = {'Content-Type': 'audio/pcm;rate=24000;encoding=float;bits=32'}
        def read1(self, size):
            return np.array([.1], dtype='<f4').tobytes()
        def close(self):
            pass

    monkeypatch.setattr('lfm3_client.urllib.request.urlopen',
                        lambda *a, **k: EndlessResponse())
    monkeypatch.setenv('LOCALVOICE_LFM3_TTS_DEADLINE_S', '0.05')
    turn = Turn()
    LFM3Client().tts('Hello', turn)
    assert turn.done.is_set()
    assert 'timed out' in (turn.error or '').lower()


def test_slow_handshake_hits_the_handshake_deadline(monkeypatch):
    class SlowSocket(Socket):
        def recv(self):
            time.sleep(.05)
            return json.dumps(next(self.events))

    sock = SlowSocket(initial_events())
    monkeypatch.setattr('lfm3_client.websocket.create_connection',
                        lambda *a, **k: sock)
    monkeypatch.setenv('LOCALVOICE_LFM3_HANDSHAKE_DEADLINE_S', '0.03')
    turn = Turn()
    client = LFM3Client()
    client.chat_text('hello', turn, first=True, collect_audio=False,
                     require_audio=False)
    assert 'timed out' in (turn.error or '').lower()


# --- Loop 3: text-only for every JARVIS engine ---

@pytest.mark.parametrize('engine', ['lfm', 'piper', 'kokoro'])
def test_all_jarvis_engines_request_text_only_on_the_wire(monkeypatch, engine):
    monkeypatch.setenv('LOCALVOICE_JARVIS', '1')
    monkeypatch.setenv('LOCALVOICE_TTS', engine)
    sock = Socket(initial_events() + [
        {'type': 'response.output_text.delta', 'delta': 'Text only.'},
        {'type': 'response.done', 'response': {'status': 'completed'}}])
    monkeypatch.setattr('lfm3_client.websocket.create_connection',
                        lambda *a, **k: sock)
    client = LFM3Client()
    assert client.text_only is False
    turn = Turn()
    client.chat_text('Status?', turn, first=True, collect_audio=False,
                     require_audio=False)
    update = next(item for item in sock.sent if item['type'] == 'session.update')
    assert update['session']['output_modalities'] == ['text']
    assert turn.error is None and turn.text == 'Text only.'


def test_direct_fallback_reconnects_with_audio_after_text_only(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_JARVIS', '1')
    monkeypatch.setenv('LOCALVOICE_TTS', 'piper')
    pcm = np.array([500, -500], dtype='<i2').tobytes()
    text_sock = Socket(initial_events() + [
        {'type': 'response.output_text.delta', 'delta': 'Text.'},
        {'type': 'response.done', 'response': {'status': 'completed'}}])
    audio_sock = Socket(initial_events() + [
        {'type': 'response.output_text.delta', 'delta': 'Voice.'},
        {'type': 'response.output_audio.delta',
         'delta': base64.b64encode(pcm).decode()},
        {'type': 'response.done', 'response': {'status': 'completed'}}])
    socks = iter([text_sock, audio_sock])
    monkeypatch.setattr('lfm3_client.websocket.create_connection',
                        lambda *a, **k: next(socks))
    client = LFM3Client()
    assert client.chat_text('typed', Turn(), first=True, collect_audio=False,
                            require_audio=False) is None
    turn = Turn()
    client.chat_turn(wav16k_bytes(np.ones(800, np.float32)), turn, first=False,
                     collect_audio=True)
    assert turn.error is None and turn.audio_samples == 2
    assert text_sock.closed
    update = next(item for item in audio_sock.sent
                  if item['type'] == 'session.update')
    assert update['session']['output_modalities'] == ['text', 'audio']


def test_tts_flags_gross_n_predict_truncation(monkeypatch):
    long_text = ' '.join(['word'] * 40)
    response = PcmResponse(samples=[.1] * 100)
    capture_tts_requests(monkeypatch, [response])
    turn = Turn()
    LFM3Client().tts(long_text, turn, max_tokens=8)
    assert turn.error is None
    assert turn.finish_reason == 'length'
    assert 'n_predict=8' in turn.incomplete_reason

    capture_tts_requests(monkeypatch, [PcmResponse(samples=[.1] * 192000)])
    normal = Turn()
    LFM3Client().tts(long_text, normal, max_tokens=256)
    assert normal.finish_reason == 'stop'


def test_tts_metrics_surface_lang_and_seed(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_TTS_LANG', 'en-gb')
    monkeypatch.setenv('LOCALVOICE_TTS_SEED', '7')
    capture_tts_requests(monkeypatch, [PcmResponse()])
    client = LFM3Client()
    turn = Turn()
    client.tts('Hello', turn)
    assert client.tts_metrics['lang'] == 'en-gb'
    assert client.tts_metrics['seed'] == 7
    assert client.last_tts_lang == 'en-gb' and client.last_tts_seed == 7

def test_a_long_non_latin_utterance_is_not_treated_as_gibberish():
    result = LFM3Client._asr_quality(
        _seconds_wav(3.2), 'これは長い日本語の文章です')
    assert result['ok'] is True and result['asr_ok'] is True

def test_explicit_text_only_is_reset_for_a_direct_audio_fallback(monkeypatch):
    pcm = np.array([500, -500], dtype='<i2').tobytes()
    text_sock = Socket(initial_events() + [
        {'type': 'response.output_text.delta', 'delta': 'Text.'},
        {'type': 'response.done', 'response': {'status': 'completed'}}])
    audio_sock = Socket(initial_events() + [
        {'type': 'response.output_audio.delta',
         'delta': base64.b64encode(pcm).decode()},
        {'type': 'response.done', 'response': {'status': 'completed'}}])
    socks = iter([text_sock, audio_sock])
    monkeypatch.setattr('lfm3_client.websocket.create_connection',
                        lambda *a, **k: next(socks))
    client = LFM3Client()
    client.text_only = True
    client.chat_text('typed', Turn(), first=True, collect_audio=False,
                     require_audio=False)
    turn = Turn()
    client.chat_turn(wav16k_bytes(np.ones(800, np.float32)), turn, first=False,
                     collect_audio=True)
    update = next(item for item in audio_sock.sent
                  if item['type'] == 'session.update')
    assert update['session']['output_modalities'] == ['text', 'audio']
    assert turn.error is None and turn.audio_samples == 2
