"""JARVIS keeps LFM3 as the voice and only borrows a fake underneath thinker."""
import pathlib
import sys
from threading import Event

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from agent import AgentError
from app import Assistant
from test_realtime import FakeFront, FakeMic, FakePlayer, wait_for
from turn_router import UNDERNEATH_NOTICE


class VoiceClient:
    """LFM stand-in: text generation and /tts, never a second speaker."""

    base = 'http://jarvis'
    supports_context_recovery = True
    supports_text_warmup = True
    supports_cover_phrase = True
    instructions = ''

    def __init__(self, answer='At once, sir. The workshop is quiet.'):
        self.answer = answer
        self.text_only = False
        self.chat_calls = []
        self.tts_calls = []

    def health(self):
        return True

    def asr_text(self, wav, turn=None):
        return 'unused'

    def chat_text(self, text, turn, first, max_tokens=512, on_audio=None,
                  require_audio=True, recovery_wav=None, recovery_reply='',
                  on_text=None, collect_audio=True):
        self.chat_calls.append(text)
        for word in self.answer.split(' '):
            piece = word + ' '
            turn.text_parts.append(piece)
            if on_text is not None:
                on_text(piece)
        turn.first_text = .01
        turn.finish_reason = 'stop'
        turn.done.set()

    def tts(self, text, turn, max_tokens=128, on_audio=None):
        self.tts_calls.append(text)
        turn.ttft = .01
        turn.audio_samples += 2400
        turn.finish_reason = 'stop'
        if on_audio is not None:
            on_audio(np.full(2400, .05, np.float32))
        turn.done.set()

    def close(self):
        return None


class Underneath:
    def __init__(self, answer='The reactor is stable, sir.', error=None,
                 configuration_error=None):
        self.answer = answer
        self.error = error
        self.configuration_error = configuration_error
        self.label = 'Custom Endpoint'
        self.model = 'local-model'
        self.supports_input_modality = True
        self.calls = []
        self.last_trace = {'tool_calls': [{'tool': 'web_search'}]}

    def respond(self, text, history, turn, on_search=None, input_modality=None):
        self.calls.append({
            'text': text,
            'modality': input_modality,
            'history': list(history),
        })
        if self.error is not None:
            raise self.error
        return self.answer, [{'title': 'Reactor log', 'url': 'https://example.test/reactor'}]


def _assistant(monkeypatch, tmp_path, underneath=None):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    monkeypatch.setenv('LOCALVOICE_JARVIS', '1')
    monkeypatch.setenv('LOCALVOICE_JARVIS_TOOLS', '1')
    monkeypatch.setenv('LOCALVOICE_TTS', 'lfm')
    monkeypatch.delenv('LOCALVOICE_COVER_PHRASE', raising=False)
    monkeypatch.delenv('LOCALVOICE_LOG_TRANSCRIPTS', raising=False)
    client = VoiceClient()
    assistant = Assistant(
        mic=FakeMic(), player=FakePlayer(), front=FakeFront(), client=client,
        start_muted=True, underneath=underneath,
        trace_path=tmp_path / 'trace.jsonl')
    assistant._warm_jarvis()
    return assistant, client


def _finish(assistant, job):
    wait_for(lambda: job.playback_closed.is_set() and assistant._active is None)


def test_local_tool_stays_on_lfm_and_does_not_call_underneath(monkeypatch, tmp_path):
    thinker = Underneath()
    assistant, client = _assistant(monkeypatch, tmp_path, thinker)
    try:
        assert assistant.jarvis_mode is True
        job = assistant.submit_text('What time is it?')
        _finish(assistant, job)
        assert thinker.calls == []
        assert client.chat_calls == []
        spoken = ' '.join(client.tts_calls)
        assert 'It is' in spoken and 'sir' in spoken
        state = assistant.state()
        assert state['speaker_label'] == 'LFM3-Omni'
        assert state['thinker_label'] == 'Local tools'
        assert state['duplex_mode'] == 'full'
    finally:
        assistant.close()


@pytest.mark.parametrize('input_mode', ['typed', 'stubbed_asr'])
def test_matched_time_request_resolves_exact_timezone(monkeypatch, tmp_path, input_mode):
    thinker = Underneath()
    assistant, client = _assistant(monkeypatch, tmp_path, thinker)
    question = 'What time is it in Tokyo right now?'
    lookups = []

    def get_time(timezone):
        lookups.append(timezone)
        return {'time': '4:43 PM', 'weekday': 'Sunday'}

    monkeypatch.setattr(assistant.jarvis.tools.toolbox, 'get_time', get_time)
    monkeypatch.setattr(client, 'asr_text', lambda wav, turn: question if wav else '')
    try:
        if input_mode == 'typed':
            job = assistant.submit_text(question)
        else:
            job = assistant.submit_audio(np.full(8000, 0.1, dtype=np.float32))
        _finish(assistant, job)
        assert lookups == ['Asia/Tokyo']
        assert job.jarvis_tool == 'get_time'
        assert len(client.tts_calls) == 1 and '4:43' in client.tts_calls[0]
        assert client.chat_calls == [] and thinker.calls == []
    finally:
        assistant.close()


@pytest.mark.parametrize('replace', [False, True], ids=['cancel', 'replace'])
def test_late_tool_return_is_not_voiced_after_stop_or_replacement(monkeypatch, tmp_path, replace):
    assistant, client = _assistant(monkeypatch, tmp_path, Underneath())
    started, release = Event(), Event()
    locations = []

    def weather(location, turn):
        locations.append(location)
        if location == 'london':
            started.set()
            if not release.wait(5):
                raise TimeoutError('The test did not release the delayed lookup')
        return ({'location': location.title(), 'temperature_c': 23}, [])

    monkeypatch.setattr(assistant.jarvis.tools.toolbox, 'get_weather', weather)
    try:
        original = assistant.submit_text("What's the weather in London?")
        assert started.wait(5)
        if replace:
            replacement = assistant.submit_text("What's the weather in Paris?")
        else:
            assistant.interrupt()
        assert original.turn.cancel.is_set()
        release.set()
        assert original.generation_closed.wait(5)
        if replace:
            _finish(assistant, replacement)
            assert locations == ['london', 'paris']
            assert replacement.jarvis_tool == 'get_weather'
            assert len(client.tts_calls) == 1 and 'Paris' in client.tts_calls[0]
        else:
            _finish(assistant, original)
            assert locations == ['london'] and client.tts_calls == []
        assert not original.jarvis_answer
    finally:
        release.set()
        assistant.close()


@pytest.mark.parametrize(('question', 'tool', 'notice'), [
    ('When is my next meeting?', 'calendar_unavailable', "don't have access"),
    ("What's the weather in London?", 'tool_error', 'request failed'),
])
def test_tool_unavailable_or_timeout_yields_no_invented_result(monkeypatch, tmp_path, question, tool, notice):
    thinker = Underneath()
    assistant, client = _assistant(monkeypatch, tmp_path, thinker)

    def timed_out(location, turn):
        raise TimeoutError(location)

    monkeypatch.setattr(assistant.jarvis.tools.toolbox, 'get_weather', timed_out)
    try:
        job = assistant.submit_text(question)
        _finish(assistant, job)
        assert job.jarvis_tool == tool
        assert len(client.tts_calls) == 1 and notice in client.tts_calls[0]
        assert client.chat_calls == [] and thinker.calls == []
    finally:
        assistant.close()


def test_ordinary_question_is_answered_by_lfm_alone(monkeypatch, tmp_path):
    thinker = Underneath()
    assistant, client = _assistant(monkeypatch, tmp_path, thinker)
    try:
        job = assistant.submit_text('How are you, sir?')
        _finish(assistant, job)
        assert thinker.calls == []
        assert not job.jarvis_tool
        assert client.chat_calls
        spoken = ' '.join(client.tts_calls)
        assert 'workshop' in spoken
        assert 'underneath' not in spoken.lower()
        state = assistant.state()
        assert state['speaker_label'] == 'LFM3-Omni'
        assert state['thinker_label'] == 'LFM3-Omni'
    finally:
        assistant.close()


def test_search_uses_underneath_text_and_lfm_speaks_it(monkeypatch, tmp_path):
    thinker = Underneath()
    assistant, client = _assistant(monkeypatch, tmp_path, thinker)
    try:
        job = assistant.submit_text('Search the web for the reactor status.')
        _finish(assistant, job)
        assert [call['text'] for call in thinker.calls] == [
            'Search the web for the reactor status.']
        assert thinker.calls[0]['modality'] == 'text'
        assert client.chat_calls == []
        assert client.tts_calls == ['The reactor is stable, sir.']
        state = assistant.state()
        assert state['speaker_label'] == 'LFM3-Omni'
        assert state['thinker_label'] == 'Custom Endpoint (local-model)'
        assert state['underneath_configured'] is True
        assert 'The reactor is stable, sir.' in state['transcript'][-1]
        assert job.jarvis_kind == 'underneath'
    finally:
        assistant.close()


def test_unconfigured_underneath_is_spoken_plainly_by_lfm(monkeypatch, tmp_path):
    thinker = Underneath(
        configuration_error='Set OPENCODE_ZEN_API_KEY to use cloud conversation.')
    assistant, client = _assistant(monkeypatch, tmp_path, thinker)
    try:
        job = assistant.submit_text('Search the web for the reactor status.')
        _finish(assistant, job)
        assert thinker.calls == []
        assert client.chat_calls == []
        spoken = ' '.join(client.tts_calls)
        assert spoken == UNDERNEATH_NOTICE
        assert 'OPENCODE' not in spoken
        assert 'myself' not in spoken.lower()
        assert 'workshop' not in spoken
        state = assistant.state()
        assert state['speaker_label'] == 'LFM3-Omni'
        assert state['thinker_label'] == 'not connected'
        assert state['thinker_note'] == UNDERNEATH_NOTICE
        assert state['underneath_configured'] is False
        assert state['harder_answer_label'] == 'not configured'
    finally:
        assistant.close()


def test_missing_underneath_does_not_pretend_an_api_ran(monkeypatch, tmp_path):
    assistant, client = _assistant(monkeypatch, tmp_path, None)
    try:
        job = assistant.submit_text('Write a function that adds two numbers.')
        _finish(assistant, job)
        assert client.chat_calls == []
        spoken = ' '.join(client.tts_calls)
        assert spoken == UNDERNEATH_NOTICE
        assert 'workshop' not in spoken
        state = assistant.state()
        assert state['thinker_note'] == UNDERNEATH_NOTICE
        assert state['thinker_label'] == 'not connected'
    finally:
        assistant.close()


def test_failed_underneath_call_is_not_spoken_as_its_answer(monkeypatch, tmp_path):
    thinker = Underneath(error=AgentError('Custom Endpoint returned HTTP 500.'))
    assistant, client = _assistant(monkeypatch, tmp_path, thinker)
    try:
        job = assistant.submit_text('Look this up for me.')
        _finish(assistant, job)
        assert len(thinker.calls) == 1
        assert client.chat_calls == []
        spoken = ' '.join(client.tts_calls)
        assert spoken.startswith('The underneath model did not answer')
        assert 'HTTP 500' in spoken
        assert 'will not invent' in spoken
        assert 'The reactor is stable' not in spoken
        assert 'workshop' not in spoken
        assert 'JARVIS' not in spoken
        events = [event for event in assistant.diagnostics.recent(40)
                  if event['event'] == 'underneath_failed']
        assert events
    finally:
        assistant.close()
