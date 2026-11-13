"""Offline smoke and app-level regression tests without devices or a backend."""
import pathlib
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from synth.app_smoke import PacedSpeaker, assess_interruption
from app import Assistant, Job
from client import Turn
from jarvis import JarvisRuntime
from test_realtime import FakeClient, FakeFront, FakeMic, FakePlayer, wait_for


def test_paced_speaker_reports_written_samples_and_applies_gain():
    player = PacedSpeaker()
    cancel = threading.Event()
    references, written, started = [], [], []
    def on_start():
        started.append(True)
        player.set_gain(.2)
    player.play_chunks([np.ones(480, np.float32)], cancel, on_start,
                       references.append, written.append)
    assert started == [True]
    np.testing.assert_array_equal(written[0], references[0])
    np.testing.assert_allclose(written[0], .2)
    assert not player.playing


def test_screen_rejects_a_split_or_missing_interruption():
    report = dict(barge_duck_from_onset_s=.15, barge_cancel_after_fixture_s=.5,
                  premature_cancel_s=0, user_turns=2, expected_words_missing=[])
    assert assess_interruption(report)
    for change in [dict(user_turns=3), dict(premature_cancel_s=.2),
                   dict(expected_words_missing=['wait']), dict(barge_duck_from_onset_s=.6)]:
        assert not assess_interruption({**report, **change})


class WarmClient(FakeClient):
    supports_text_warmup = True

    def __init__(self, error=None):
        super().__init__()
        self.warm_error = error

    def health(self):
        return True

    def chat_text(self, text, turn, first, max_tokens=512, on_audio=None,
                  require_audio=True):
        turn.error = self.warm_error
        turn.finish_reason = 'stop'
        turn.done.set()


def test_text_warmup_failure_does_not_commit_the_first_turn(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    assistant = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                          client=WarmClient('warmup refused'), start_muted=True)
    try:
        result = assistant._warm_text_path()
        assert result is not None and result.error == 'warmup refused'
        assert assistant.first is True
        assert 'Text warmup failed' in assistant.warning
        events = [event for event in assistant.diagnostics.recent()
                  if event['event'] == 'text_warmup']
        assert events and events[-1]['ok'] is False
    finally:
        assistant.close()


def test_text_warmup_success_commits_the_first_turn(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    assistant = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                          client=WarmClient(), start_muted=True)
    try:
        assistant._warm_text_path()
        assert assistant.first is False
        assert assistant.warning is None
    finally:
        assistant.close()


class OneVoiceClient:
    base = 'http://jarvis'
    supports_context_recovery = True
    supports_text_warmup = True
    supports_cover_phrase = True
    instructions = ''

    def __init__(self, transcript='What time is it?',
                 answer='At once, sir. The workshop is quiet.'):
        self.transcript = transcript
        self.answer = answer
        self.text_only = False
        self.asr_calls = []
        self.chat_calls = []
        self.tts_calls = []
        self.model_audio = False

    def health(self):
        return True

    def asr_text(self, wav, turn=None):
        self.asr_calls.append(len(wav))
        if turn is not None:
            turn.text_parts.append(self.transcript)
            turn.done.set()
        return self.transcript

    def chat_text(self, text, turn, first, max_tokens=512, on_audio=None,
                  require_audio=True, recovery_wav=None, recovery_reply='',
                  on_text=None, collect_audio=True):
        self.chat_calls.append((text, collect_audio, on_audio is not None))
        for word in self.answer.split(' '):
            piece = word + ' '
            turn.text_parts.append(piece)
            if on_text is not None:
                on_text(piece)
        if on_audio is not None:
            self.model_audio = True
            on_audio(np.full(2400, .05, np.float32))
        turn.first_text = .01
        turn.finish_reason = 'stop'
        turn.done.set()

    def tts(self, text, turn, max_tokens=128, on_audio=None):
        self.tts_calls.append(text)
        turn.t_req = 0.0
        turn.ttft = .01
        turn.audio_samples += 2400
        turn.finish_reason = 'stop'
        if on_audio is not None:
            on_audio(np.full(2400, .05, np.float32))
        turn.done.set()


class DispatchTools:
    def __init__(self, reply=None):
        self.reply = reply
        self.calls = []

    def dispatch(self, text):
        self.calls.append(text)
        return self.reply if self.reply is not None else (None, None)


def test_jarvis_lfm_is_text_only_and_every_answer_uses_tts(monkeypatch, tmp_path):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    monkeypatch.setenv('LOCALVOICE_JARVIS', '1')
    monkeypatch.setenv('LOCALVOICE_JARVIS_TOOLS', '1')
    monkeypatch.setenv('LOCALVOICE_TTS', 'lfm')
    monkeypatch.delenv('LOCALVOICE_LOG_TRANSCRIPTS', raising=False)
    monkeypatch.delenv('LOCALVOICE_COVER_PHRASE', raising=False)
    client = OneVoiceClient()
    assistant = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                          client=client, start_muted=True,
                          trace_path=tmp_path / 'trace.jsonl')
    try:
        assistant._warm_jarvis()
        assert assistant.jarvis_mode is True and assistant.jarvis_error is None
        assert client.text_only is True
        assistant.jarvis.tools = DispatchTools()
        job = assistant.submit_text('Give me a status report.')
        wait_for(lambda: job.playback_closed.is_set() and assistant._active is None)
        assert len(client.chat_calls) == 1
        _, collect_audio, sent_model_audio = client.chat_calls[0]
        assert collect_audio is False and sent_model_audio is False
        assert client.model_audio is False
        assert client.tts_calls == ['At once, sir.', 'The workshop is quiet.']
        assert job.turn.audio_samples == 4800 and job.played_samples > 0
        assert job.turn.error is None
        assert 'assistant: At once, sir. The workshop is quiet.' in assistant.state()['transcript']
        # Tool answers use the same /tts voice and never the model audio.
        assistant.jarvis.tools = DispatchTools(('get_time', {
            'time': '4:43 PM', 'weekday': 'Sunday', 'date': '2026-11-08'}))
        tool_job = assistant.submit_text('What time is it?')
        wait_for(lambda: tool_job.playback_closed.is_set() and assistant._active is None)
        assert len(client.chat_calls) == 1
        assert client.tts_calls[-1] == 'It is 4:43 PM on Sunday, the 8th of November, sir.'
        # ASR telemetry carries character counts only by default.
        asr_events = [event for event in assistant.diagnostics.recent(100)
                      if event['event'] == 'jarvis_asr']
        assert asr_events and 'text' not in asr_events[-1]
        assert asr_events[-1]['text_chars'] > 0
    finally:
        assistant.close()


def test_jarvis_rejects_a_client_without_asr_and_streamed_text(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_JARVIS', '1')
    monkeypatch.setenv('LOCALVOICE_JARVIS_TOOLS', '1')
    monkeypatch.setenv('LOCALVOICE_TTS', 'lfm')
    assistant = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                          client=FakeClient(), start_muted=True)
    try:
        assert assistant.jarvis_mode is False
        assert assistant.jarvis_error and 'JARVIS' in assistant.jarvis_error
        state = assistant.state()
        assert state['jarvis_ready'] is False
        assert state['jarvis_tools_enabled'] is False
        assert state['jarvis_tools'] == []
    finally:
        assistant.close()


def test_trace_redacts_transcripts_and_expert_notes_by_default(monkeypatch):
    monkeypatch.delenv('LOCALVOICE_LOG_TRANSCRIPTS', raising=False)
    assistant = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                          client=FakeClient())
    try:
        assistant.agent = SimpleNamespace()
        job = Job(id=5)
        job.agent_input = 'private request'
        job.turn.text_parts.append('private reply')
        job.sources = [{'title': 'private source', 'url': 'https://example.test'}]
        job.agent_trace = {'expert_notes': ['private note'],
                           'tool_calls': [{'tool': 'get_time'}]}
        record = assistant._record_trace(job, {})
        assert record['user_text'] is None
        assert record['reply_text'] is None
        assert record['sources'] == []
        assert 'expert_notes' not in record['agent_trace']
        # The in-memory API payload is redacted as well, even for an older
        # record that was appended without going through _record_trace.
        with assistant._lock:
            assistant._traces.append(dict(record, user_text='leaked',
                                          reply_text='leaked',
                                          sources=[{'url': 'https://example.test'}],
                                          agent_trace={'expert_notes': ['leaked']}))
        public = assistant.traces()[-1]
        assert public['user_text'] is None and public['reply_text'] is None
        assert public['sources'] == []
        assert 'expert_notes' not in public['agent_trace']
    finally:
        assistant.close()

    monkeypatch.setenv('LOCALVOICE_LOG_TRANSCRIPTS', '1')
    assistant = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                          client=FakeClient())
    try:
        assistant.agent = SimpleNamespace()
        job = Job(id=6)
        job.agent_input = 'private request'
        job.turn.text_parts.append('private reply')
        job.sources = [{'title': 'private source', 'url': 'https://example.test'}]
        job.agent_trace = {'expert_notes': ['private note']}
        record = assistant._record_trace(job, {})
        assert record['user_text'] == 'private request'
        assert record['reply_text'] == 'private reply'
        assert record['sources'] == [{'title': 'private source', 'url': 'https://example.test'}]
        assert record['agent_trace']['expert_notes'] == ['private note']
    finally:
        assistant.close()


def test_model_truncation_cannot_pass_turn_checks():
    from client import Turn
    from app import Job
    assistant = Assistant(mic=FakeMic(), player=FakePlayer(),
                          front=FakeFront(), client=FakeClient())
    try:
        job = Job(turn=Turn(), id=1)
        job.turn.asr_ok = True
        job.turn.text_parts = ['a partial answer']
        job.turn.audio_samples = 480
        job.played_samples = 480
        job.turn.finish_reason = 'length'
        checks = assistant._turn_checks(
            job, {'underflows': 0, 'max_gap_ms': 0},
            {'tool_calls_succeeded': True})
        assert checks['reply_not_truncated'] is False
        assert checks['all_passed'] is False
    finally:
        assistant.close()


def test_first_audio_check_uses_playback_time_not_ttft():
    import time
    from client import Turn
    from app import Job
    assistant = Assistant(mic=FakeMic(), player=FakePlayer(),
                          front=FakeFront(), client=FakeClient())
    try:
        job = Job(turn=Turn(), id=1)
        job.turn.asr_ok = True
        job.turn.text_parts = ['hello']
        job.turn.audio_samples = 480
        job.played_samples = 480
        job.turn.ttft = .05
        job.t0 = time.perf_counter() - 11
        job.first_play_at = time.perf_counter()
        checks = assistant._turn_checks(
            job, {'underflows': 0, 'max_gap_ms': 0},
            {'tool_calls_succeeded': True})
        assert checks['first_audio_s'] >= 10
        assert checks['first_audio_ok'] is False
    finally:
        assistant.close()


def test_high_gpu_temperature_triggers_bounded_backoff(monkeypatch):
    sleeps = []
    monkeypatch.setattr('app.time.sleep', lambda seconds: sleeps.append(seconds))
    assistant = Assistant(mic=FakeMic(), player=FakePlayer(),
                          front=FakeFront(), client=FakeClient())
    try:
        monkeypatch.setattr(assistant, '_system_health_snapshot',
                            lambda: {'temp_c': 90})
        assistant._thermal_backoff()
        assert sleeps == [assistant.thermal_backoff_s]
        sleeps.clear()
        monkeypatch.setattr(assistant, '_system_health_snapshot',
                            lambda: {'temp_c': 70})
        assistant._thermal_backoff()
        assert sleeps == []
    finally:
        assistant.close()


def test_full_duplex_downgrades_when_measured_erle_is_low(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')

    class EchoFront(FakeFront):
        def __init__(self, metrics):
            super().__init__()
            self.metrics = metrics

        def echo_metrics(self):
            return dict(self.metrics)

    low = dict(erle_db=6.2, echo_score=.4, far_rms=.02, near_rms=.03,
               clean_rms=.015, residual_level=.015, residual_ratio=.75,
               delay_ms=40, aec=True, aec_enabled=True,
               full_duplex_reliable=False)
    assistant = Assistant(mic=FakeMic(), player=FakePlayer(), front=EchoFront(low),
                          client=FakeClient())
    try:
        assert assistant.duplex_mode == 'full'
        assistant._check_duplex_reliability()
        assert assistant.duplex_mode == 'half'
        assert 'ERLE' in assistant.duplex_warning
        assert 'low_erle' in assistant.duplex_warning
        state = assistant.state()
        assert state['duplex_mode'] == 'half'
        assert state['echo_metrics']['erle_db'] == 6.2
        assert state['full_duplex_reliable'] is False
        diagnostics = state['audio_diagnostics']
        assert diagnostics['erle_db'] == 6.2
        assert diagnostics['far_rms'] == .02
        assert diagnostics['near_rms'] == .03
        assert diagnostics['clean_rms'] == .015
        assert diagnostics['residual_level'] == .015
        assert diagnostics['echo_delay_ms'] == 40
        assert 'ERLE' in state['warning']
        events = [event for event in assistant.diagnostics.recent()
                  if event['event'] == 'duplex_downgraded']
        assert events and events[-1]['erle_db'] == 6.2
    finally:
        assistant.close()


def test_reliable_echo_metrics_keep_full_duplex(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')

    class EchoFront(FakeFront):
        def echo_metrics(self):
            return dict(erle_db=22.0, far_rms=.02, full_duplex_reliable=True)

    assistant = Assistant(mic=FakeMic(), player=FakePlayer(), front=EchoFront(),
                          client=FakeClient())
    try:
        assistant._check_duplex_reliability()
        assert assistant.duplex_mode == 'full'
        assert assistant.duplex_warning is None
        assert assistant.state()['full_duplex_reliable'] is True
    finally:
        assistant.close()


def test_archive_retry_clears_a_recovered_fault():
    class FakeTurnArchive:
        def __init__(self, fail):
            self.fail = fail

        def record_request(self, payload):
            if self.fail:
                raise OSError('transient disk failure')
            return None

    class FakeArchive:
        folder = pathlib.Path('unused')

        def __init__(self):
            self.retries = []
            self.fail_retry = True

        def retry(self, turn_id, method, *args, **kwargs):
            self.retries.append((turn_id, method))
            if self.fail_retry:
                raise OSError('transient disk failure')
            return None

    archive = FakeArchive()
    assistant = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                          client=FakeClient(), session_archive=archive)
    try:
        job = Job(id=42)
        job.archive = FakeTurnArchive(fail=True)
        assistant._archive_call(job, 'record_request', {'text': 'hello'})
        assert archive.retries == [(42, 'record_request')]
        assert 42 in assistant._archive_faults
        assert 'transient disk failure' in assistant.archive_error
        archive.fail_retry = False
        result = assistant.retry_archive()
        assert result['ok'] is True
        assert result['retried'] == 1
        assert 42 not in assistant._archive_faults
        assert assistant.archive_error is None
    finally:
        assistant.close()


class SequencedJarvisClient(OneVoiceClient):
    def __init__(self, answers):
        super().__init__(answer=answers[0])
        self.answers = list(answers)
        self.prompts = []

    def chat_text(self, text, turn, first, max_tokens=512, on_audio=None,
                  require_audio=True, recovery_wav=None, recovery_reply='',
                  on_text=None, collect_audio=True):
        self.prompts.append(text)
        self.chat_calls.append((text, collect_audio, on_audio is not None))
        answer = self.answers.pop(0)
        self.answer = answer
        for word in answer.split(' '):
            piece = word + ' '
            turn.text_parts.append(piece)
            if on_text is not None:
                on_text(piece)
        turn.first_text = .01
        turn.finish_reason = 'stop'
        turn.done.set()


def _jarvis_app(monkeypatch, tmp_path, client):
    monkeypatch.setenv('LOCALVOICE_JARVIS', '1')
    monkeypatch.setenv('LOCALVOICE_JARVIS_TOOLS', '1')
    monkeypatch.setenv('LOCALVOICE_TTS', 'lfm')
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    monkeypatch.delenv('LOCALVOICE_LOG_TRANSCRIPTS', raising=False)
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=client, start_muted=True,
                    trace_path=tmp_path / 'trace.jsonl')
    app._warm_jarvis()
    return app


class StreamingJarvisClient(OneVoiceClient):
    """Emit two sentences, blocking between them, to prove TTS pipelining."""

    def __init__(self):
        super().__init__(answer='At once, sir. The workshop is quiet.')
        self.release = threading.Event()
        self.first_sent = threading.Event()
        self.generation_done = threading.Event()

    def chat_text(self, text, turn, first, max_tokens=512, on_audio=None,
                  require_audio=True, recovery_wav=None, recovery_reply='',
                  on_text=None, collect_audio=True):
        self.chat_calls.append((text, collect_audio, on_audio is not None))
        turn.text_parts.append('At once, sir. ')
        if on_text is not None:
            on_text('At once, sir. ')
        self.first_sent.set()
        assert self.release.wait(2), 'test did not release the second sentence'
        turn.text_parts.append('The workshop is quiet.')
        if on_text is not None:
            on_text('The workshop is quiet.')
        turn.first_text = .01
        turn.finish_reason = 'stop'
        turn.done.set()
        self.generation_done.set()


def test_jarvis_pipelined_tts_starts_before_text_generation_finishes(monkeypatch, tmp_path):
    client = StreamingJarvisClient()
    app = _jarvis_app(monkeypatch, tmp_path, client)
    try:
        app.jarvis.tools = DispatchTools()
        job = app.submit_text('Give me a status report.')
        wait_for(lambda: client.first_sent.is_set())
        # The first complete sentence must reach playback while chat_text is
        # still blocked on the second sentence.
        wait_for(lambda: job.played_samples > 0)
        assert client.generation_done.is_set() is False
        client.release.set()
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert client.tts_calls == ['At once, sir.', 'The workshop is quiet.']
        assert job.turn.error is None
        assert job.played_samples > 0
        assert any(event['event'] == 'jarvis_text'
                   and event.get('pipelined') is True
                   for event in app.diagnostics.recent())
    finally:
        client.release.set()
        app.close()


def test_jarvis_duplicate_draft_is_never_voiced(monkeypatch, tmp_path):
    duplicate = 'The reactor is stable and quiet, sir.'
    fresh = 'The workshop is quiet, sir.'
    client = SequencedJarvisClient([duplicate, fresh])
    app = _jarvis_app(monkeypatch, tmp_path, client)
    try:
        app.jarvis.tools = DispatchTools()
        app.jarvis.record('Earlier question.', duplicate)
        job = app.submit_text('Tell me about the reactor.')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert client.tts_calls == [fresh]
        assert all('reactor is stable' not in text for text in client.tts_calls)
        assert job.turn.error is None
        assert any(event['event'] == 'jarvis_text'
                   and event.get('pipelined') is False
                   for event in app.diagnostics.recent())
    finally:
        app.close()


def test_jarvis_duplicate_draft_retries_once_with_a_fresh_prompt(monkeypatch, tmp_path):
    client = SequencedJarvisClient([
        'The reactor is stable and quiet, sir.',
        'The workshop is quiet, sir.',
    ])
    app = _jarvis_app(monkeypatch, tmp_path, client)
    try:
        app.jarvis.tools = DispatchTools()
        app.jarvis.record('Earlier question.', 'The reactor is stable and quiet, sir.')
        job = app.submit_text('Tell me about the reactor.')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert len(client.prompts) == 2
        assert 'repeated an earlier answer' in client.prompts[1]
        assert client.tts_calls[0] == 'The workshop is quiet, sir.'
        assert job.turn.error is None
        assert any(event['event'] == 'jarvis_duplicate'
                   for event in app.diagnostics.recent())
        entry = app.jarvis.history[-1]
        assert entry['heard'] is True and entry['interrupted'] is False
        assert entry['content'] == 'The workshop is quiet, sir.'
    finally:
        app.close()


def test_jarvis_history_records_unheard_interruption(monkeypatch, tmp_path):
    app = _jarvis_app(monkeypatch, tmp_path, OneVoiceClient())
    try:
        app.jarvis = JarvisRuntime(voice=None, tools=DispatchTools())
        job = Job(id=7)
        job.jarvis_armed = True
        job.jarvis_user = 'Explain the reactor.'
        job.jarvis_answer = 'A long answer that was never heard.'
        job.jarvis_kind = 'model'
        job.epoch = app._epoch
        job.played_samples = 0
        turn = Turn()
        turn.cancel.set()
        with app._lock:
            app._record_jarvis_history(job, turn)
        entry = app.jarvis.history[-1]
        assert entry['interrupted'] is True
        assert entry['heard'] is False
        assert entry['content'] == ''
        assert 'interrupted before it was heard' in app.jarvis.build_prompt('Next.')
        # A partially heard draft is tagged but preserved in history.
        job2 = Job(id=8)
        job2.jarvis_armed = True
        job2.jarvis_user = 'Explain the reactor.'
        job2.jarvis_answer = 'A partially heard answer.'
        job2.jarvis_kind = 'model'
        job2.epoch = app._epoch
        job2.played_samples = 2400
        turn2 = Turn()
        turn2.cancel.set()
        with app._lock:
            app._record_jarvis_history(job2, turn2)
        entry = app.jarvis.history[-1]
        assert entry['interrupted'] is True and entry['heard'] is True
        assert entry['content'] == 'A partially heard answer.'
        assert 'May not have been fully heard' in app.jarvis.build_prompt('Next.')
    finally:
        app.close()


class QualityFailureClient(OneVoiceClient):
    def asr_result(self, wav, max_tokens=128, turn=None):
        return {'ok': False, 'text': '', 'reason': 'too_short',
                'retryable': True, 'fallback': 'retry',
                'message': 'Speech was too short to transcribe.'}


def test_jarvis_asr_quality_failure_speaks_clarification_not_gibberish(monkeypatch, tmp_path):
    client = QualityFailureClient()
    app = _jarvis_app(monkeypatch, tmp_path, client)
    try:
        tools = DispatchTools()
        app.jarvis.tools = tools
        job = app.submit_audio(np.full(8000, .1, np.float32))
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert tools.calls == []
        assert client.chat_calls == []
        assert client.tts_calls and 'catch that' in client.tts_calls[0]
        assert job.turn.error is None
        assert 'catch that' in app.state()['transcript'][-1]
        events = [event for event in app.diagnostics.recent()
                  if event['event'] == 'jarvis_asr_failed']
        assert events and events[-1]['reason'] == 'too_short'
    finally:
        app.close()


def test_jarvis_length_limited_history_is_tagged_truncated(monkeypatch, tmp_path):
    app = _jarvis_app(monkeypatch, tmp_path, OneVoiceClient())
    try:
        job = Job(id=9)
        job.jarvis_armed = True
        job.jarvis_user = 'Summarise the reactor.'
        job.jarvis_answer = 'The reactor is stable but'
        job.jarvis_kind = 'model'
        job.epoch = app._epoch
        job.played_samples = 2400
        turn = Turn()
        turn.finish_reason = 'length'
        with app._lock:
            app._record_jarvis_history(job, turn)
        entry = app.jarvis.history[-1]
        assert entry['truncated'] is True
        assert entry['interrupted'] is False
        assert 'length limit' in app.jarvis.build_prompt('Next.')
    finally:
        app.close()


def test_jarvis_tool_tts_truncation_marks_the_turn_and_check(monkeypatch, tmp_path):
    class TruncatingClient(OneVoiceClient):
        def tts(self, text, turn, max_tokens=128, on_audio=None):
            super().tts(text, turn, max_tokens=max_tokens, on_audio=on_audio)
            turn.finish_reason = 'length'

    client = TruncatingClient()
    app = _jarvis_app(monkeypatch, tmp_path, client)
    try:
        app.jarvis.tools = DispatchTools(('get_time', {
            'time': '4:43 PM', 'weekday': 'Sunday', 'date': '2026-11-08'}))
        job = app.submit_text('What time is it?')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert job.turn.finish_reason == 'length'
        assert job.turn.truncated is True
        assert job.turn.error and 'length limit' in job.turn.error
        checks = app.traces()[-1]['checks']
        assert checks['error_free'] is False
        assert checks['all_passed'] is False
        assert app.jarvis.history[-1]['truncated'] is True
    finally:
        app.close()


def test_state_exposes_harness_identity_and_preflight_timestamps(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    monkeypatch.delenv('LOCALVOICE_LOG_TRANSCRIPTS', raising=False)
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=FakeClient(), start_muted=True)
    try:
        state = app.state()
        for key in ('output_device', 'output_rate', 'output_channels',
                    'output_latency_s', 'output_stream_format',
                    'mic_host_api', 'mic_channel', 'mic_gain',
                    'mic_effective_gain', 'mic_capture_rate',
                    'mic_capture_channels', 'last_speech_start_at',
                    'last_turn_submit_at', 'last_playback_end_at',
                    'transcript_logging', 'transcript_logging_warning',
                    'tts_metrics', 'last_tts_warning'):
            assert key in state
        assert state['transcript_logging'] is False
        assert 'LOCALVOICE_LOG_TRANSCRIPTS' in state['transcript_logging_warning']
        job = app.submit_audio(np.full(8000, .1, np.float32))
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        state = app.state()
        assert state['last_turn_submit_at'] is not None
        assert state['last_playback_end_at'] is not None
    finally:
        app.close()
    monkeypatch.setenv('LOCALVOICE_LOG_TRANSCRIPTS', '1')
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=FakeClient(), start_muted=True)
    try:
        state = app.state()
        assert state['transcript_logging'] is True
        assert state['transcript_logging_warning'] is None
    finally:
        app.close()


def test_transcript_trace_honors_log_transcripts_on_disk(monkeypatch, tmp_path):
    from types import SimpleNamespace
    monkeypatch.delenv('LOCALVOICE_LOG_TRANSCRIPTS', raising=False)
    first_path = tmp_path / 'redacted.jsonl'
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=FakeClient(), trace_path=first_path)
    try:
        app.agent = SimpleNamespace()
        job = Job(id=1)
        job.agent_input = 'private request'
        job.turn.text_parts.append('private reply')
        app._record_trace(job, {})
    finally:
        app.close()
    text = first_path.read_text(encoding='utf-8')
    assert 'private request' not in text and 'private reply' not in text
    assert '[redacted]' in text

    monkeypatch.setenv('LOCALVOICE_LOG_TRANSCRIPTS', '1')
    second_path = tmp_path / 'logged.jsonl'
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=FakeClient(), trace_path=second_path)
    try:
        app.agent = SimpleNamespace()
        job = Job(id=2)
        job.agent_input = 'private request'
        job.turn.text_parts.append('private reply')
        app._record_trace(job, {})
        assert app.diagnostics.redact is False
    finally:
        app.close()
    text = second_path.read_text(encoding='utf-8')
    assert 'private request' in text and 'private reply' in text
    assert '[redacted]' not in text


def test_jarvis_init_failure_restores_direct_audio_client(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_JARVIS', '1')
    monkeypatch.setenv('LOCALVOICE_JARVIS_TOOLS', '1')
    monkeypatch.setenv('LOCALVOICE_TTS', 'lfm')

    class BrokenJarvis:
        def __init__(self, *args, **kwargs):
            raise RuntimeError('local tools unavailable')

    monkeypatch.setattr('app.JarvisRuntime', BrokenJarvis)
    client = OneVoiceClient()
    client.instructions = 'default instructions'
    client.text_only = False
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=client, start_muted=True)
    try:
        assert app.jarvis_mode is False
        assert app.jarvis_error and 'local tools unavailable' in app.jarvis_error
        assert client.text_only is False
        assert client.instructions == 'default instructions'
        assert app.state()['jarvis_tools_enabled'] is False
    finally:
        app.close()


def test_jarvis_without_tools_flag_keeps_direct_audio(monkeypatch):
    from jarvis import JARVIS_PROMPT
    monkeypatch.setenv('LOCALVOICE_JARVIS', '1')
    monkeypatch.delenv('LOCALVOICE_JARVIS_TOOLS', raising=False)
    client = OneVoiceClient()
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=client, start_muted=True)
    try:
        assert app.jarvis_mode is False
        assert app.state()['jarvis_tools_enabled'] is False
        assert app.state()['jarvis_tools'] == []
        assert client.text_only is False
        assert client.instructions == JARVIS_PROMPT
    finally:
        app.close()


def test_speaker_test_uses_the_selected_piper_or_kokoro_voice(monkeypatch):
    from jarvis import JarvisRuntime

    class Voice:
        def __init__(self):
            self.texts = []

        def synth(self, text, cancel=None):
            self.texts.append(text)
            return np.full(2400, .05, np.float32)

    class CountingClient(FakeClient):
        def __init__(self):
            super().__init__()
            self.tts_texts = []

        def tts(self, text, turn, max_tokens=128, on_audio=None):
            self.tts_texts.append(text)
            return super().tts(text, turn, max_tokens, on_audio)

    voice, client = Voice(), CountingClient()
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=client, start_muted=True)
    try:
        app.jarvis = JarvisRuntime(voice=voice, tools=DispatchTools())
        app.jarvis_mode = True
        app._jarvis_tools_enabled = True
        app._jarvis_engine = 'piper'
        job = app.test_speaker()
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert voice.texts == ['Speaker check. One, two, three.']
        assert client.tts_texts == []
        assert job.played_samples > 0
        assert job.turn.error is None
    finally:
        app.close()


def test_provenance_backend_url_strips_credentials(monkeypatch):
    from app import provenance_backend_url
    monkeypatch.setenv('LOCALVOICE_SERVER',
                       'http://alice:secret@127.0.0.1:8080/v1?token=leak')
    value = provenance_backend_url()
    assert 'alice' not in value and 'secret' not in value
    assert 'token=leak' not in value


def test_voice_language_is_rejected_explicitly():
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=FakeClient(), start_muted=True)
    try:
        with pytest.raises(ValueError, match='language'):
            app.set_voice_params({'lang': 'en'})
    finally:
        app.close()


def test_frontend_warmup_failure_does_not_block_microphone(monkeypatch):
    class BrokenFront(FakeFront):
        def __init__(self):
            super().__init__()
            self.warmup_calls = 0

        def warmup(self):
            self.warmup_calls += 1
            raise RuntimeError('vad model missing')

    class CountingMic(FakeMic):
        def __init__(self):
            super().__init__()
            self.starts = 0

        def start(self):
            self.starts += 1

    front, mic = BrokenFront(), CountingMic()
    app = Assistant(mic=mic, player=FakePlayer(), front=front,
                    client=FakeClient(), start_muted=True)
    try:
        app.start()
        wait_for(lambda: app.status == 'listening')
        assert front.warmup_calls >= 2
        assert mic.starts == 1
        assert 'warmup' in (app.state()['warning'] or '').lower()
    finally:
        app.close()


def test_jarvis_readiness_wait_honors_cancel():
    import time
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=FakeClient(), start_muted=True)
    try:
        app._jarvis_ready.clear()
        turn = Turn()
        turn.cancel.set()
        started = time.monotonic()
        app._speak_jarvis_answer('A long-awaited answer.', turn,
                                 lambda audio: None)
        assert time.monotonic() - started < 1
        assert turn.done.is_set()
    finally:
        app.close()


def test_reset_does_not_erase_memory_but_clear_memory_does():
    calls = []

    class MemoryAgent:
        def clear_memory(self):
            calls.append(True)
            return {'saved': True, 'cleared': 2, 'total_saved': 0}

    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                    client=FakeClient(), agent=MemoryAgent())
    try:
        app.reset()
        assert calls == []
        result = app.clear_memory()
        assert result['ok'] is True and len(calls) == 1
    finally:
        app.close()
