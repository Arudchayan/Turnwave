"""LFM3 speaks. A missing or failed underneath model is only a fixed notice."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from agent import AgentError
from app import Assistant
from test_app_smoke import DispatchTools, OneVoiceClient
from test_realtime import FakeFront, FakeMic, FakePlayer, wait_for
from turn_router import (
    UNDERNEATH_FAILURE_NOTICE,
    UNDERNEATH_NOTICE,
    build_underneath_client,
    needs_underneath,
)


def test_keyword_gate_leaves_ordinary_speech_on_the_voice():
    assert needs_underneath('search the web for the reactor log')
    assert needs_underneath('write a function that parses the log')
    assert needs_underneath('what time is it in the workshop') is False
    assert needs_underneath('tell me about the reactor') is False
    assert UNDERNEATH_NOTICE == 'No underneath model is configured.'
    assert 'will not invent' in UNDERNEATH_FAILURE_NOTICE.lower()
    assert 'myself' not in UNDERNEATH_NOTICE.lower()
    assert 'myself' not in UNDERNEATH_FAILURE_NOTICE.lower()


def test_unset_underneath_builds_nothing():
    assert build_underneath_client({}) is None
    client = build_underneath_client({'LOCALVOICE_UNDERNEATH': 'opencode-go'})
    assert client is not None
    assert client.configuration_error
    assert 'OPENCODE_GO_API_KEY' in client.configuration_error


def _jarvis(monkeypatch, tmp_path, client, underneath=None):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    monkeypatch.setenv('LOCALVOICE_JARVIS', '1')
    monkeypatch.setenv('LOCALVOICE_JARVIS_TOOLS', '1')
    monkeypatch.setenv('LOCALVOICE_TTS', 'lfm')
    monkeypatch.delenv('LOCALVOICE_UNDERNEATH', raising=False)
    monkeypatch.delenv('LOCALVOICE_LOG_TRANSCRIPTS', raising=False)
    monkeypatch.delenv('LOCALVOICE_COVER_PHRASE', raising=False)
    app = Assistant(
        mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
        client=client, start_muted=True, underneath=underneath,
        trace_path=tmp_path / 'trace.jsonl')
    app._warm_jarvis()
    app.jarvis.tools = DispatchTools()
    return app


def test_missing_underneath_is_spoken_and_not_invented(monkeypatch, tmp_path):
    client = OneVoiceClient(answer='The workshop is quiet, sir.')
    app = _jarvis(monkeypatch, tmp_path, client)
    try:
        job = app.submit_text('Please search the web for the reactor log.')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert client.chat_calls == []
        spoken = ' '.join(client.tts_calls)
        assert spoken == UNDERNEATH_NOTICE
        assert 'workshop' not in spoken
        assert job.turn.error is None
        state = app.state()
        assert state['speaker_label'] == 'LFM3-Omni'
        assert state['thinker_label'] == 'not connected'
        assert state['underneath_configured'] is False
    finally:
        app.close()


def test_ordinary_jarvis_reply_still_uses_lfm3(monkeypatch, tmp_path):
    client = OneVoiceClient(answer='The workshop is quiet, sir.')
    app = _jarvis(monkeypatch, tmp_path, client)
    try:
        job = app.submit_text('Tell me about the reactor.')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert client.chat_calls
        assert client.tts_calls
        assert 'underneath' not in ' '.join(client.tts_calls).lower()
        assert job.turn.error is None
    finally:
        app.close()


class _Brain:
    label = 'Custom Endpoint'
    model = 'local-model'
    configuration_error = None
    last_trace = None

    def __init__(self, answer='The bench log is current, sir.', error=None):
        self.answer = answer
        self.error = error
        self.calls = []

    def respond(self, text, history, turn, on_search=None):
        self.calls.append(text)
        if self.error is not None:
            raise AgentError(self.error)
        return (self.answer, [])


def test_configured_underneath_thinks_and_lfm3_speaks(monkeypatch, tmp_path):
    brain = _Brain()
    client = OneVoiceClient(answer='Invented web result, sir.')
    app = _jarvis(monkeypatch, tmp_path, client, underneath=brain)
    try:
        job = app.submit_text('Please search the web for the reactor log.')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert brain.calls == ['Please search the web for the reactor log.']
        assert client.chat_calls == []
        assert client.tts_calls == ['The bench log is current, sir.']
        state = app.state()
        assert state['speaker_label'] == 'LFM3-Omni'
        assert 'local-model' in state['thinker_label']
        assert job.turn.error is None
    finally:
        app.close()


def test_failed_underneath_is_a_notice_not_an_invented_answer(monkeypatch, tmp_path):
    brain = _Brain(error='the endpoint refused the connection')
    client = OneVoiceClient(answer='The workshop is quiet, sir.')
    app = _jarvis(monkeypatch, tmp_path, client, underneath=brain)
    try:
        job = app.submit_text('Please search the web for the reactor log.')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert client.chat_calls == []
        spoken = ' '.join(client.tts_calls)
        assert spoken == (
            'The underneath model did not answer '
            '(the endpoint refused the connection), so I will not invent one.')
        assert 'workshop' not in spoken
        assert job.turn.error is None
        state = app.state()
        assert state['speaker_label'] == 'LFM3-Omni'
        assert state['thinker_label'] == 'not connected'
    finally:
        app.close()
