"""JARVIS conversation tests: tools, history, streamed text, and local voice."""
import pathlib
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_realtime import FakeFront, FakeMic, FakePlayer
from app import Assistant
from jarvis import JarvisRuntime, SentenceStreamer, split_sentences


def wait_for(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.005)
    assert predicate(), 'Timed out waiting for condition'


class FakeVoice:
    def __init__(self, samples=2400):
        self.samples = samples
        self.spoken = []
        self.warmed = False
        self.last_synth_s = .01
        self.last_audio_s = samples / 24000

    def available(self):
        return True

    def warmup(self):
        self.warmed = True
        return True

    def synth(self, text, cancel=None):
        self.spoken.append(text)
        self.last_audio_s = self.samples / 24000
        return np.full(self.samples, .05, dtype=np.float32)


class FakeTools:
    def __init__(self, reply=None):
        self.reply = reply
        self.calls = []

    def dispatch(self, text):
        self.calls.append(text)
        return self.reply if self.reply is not None else (None, None)


class SlowTools(FakeTools):
    def dispatch(self, text):
        time.sleep(1.0)
        return self.reply


class FakeJarvisClient:
    base = 'http://jarvis'
    supports_context_recovery = True
    supports_text_warmup = True
    supports_cover_phrase = True
    instructions = ''

    def __init__(self, transcript='', answer='At once, sir.'):
        self.transcript = transcript
        self.answer = answer
        self.asr_calls = []
        self.chat_calls = []
        self.chat_max_tokens = []
        self.tts_calls = []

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
        self.chat_calls.append((text, first, collect_audio))
        self.chat_max_tokens.append(max_tokens)
        for delta in self.answer.split(' '):
            piece = delta + ' '
            turn.text_parts.append(piece)
            if on_text is not None:
                on_text(piece)
        turn.first_text = .01
        turn.finish_reason = 'stop'
        turn.done.set()

    def tts(self, *args, **kwargs):
        self.tts_calls.append(args)
        raise AssertionError('JARVIS turns must not use the LFM3 voice')


class FakeLfmJarvisClient(FakeJarvisClient):
    """Fake realtime client that returns model audio instead of raising TTS."""

    def __init__(self, transcript='', answer='At once, sir.'):
        super().__init__(transcript=transcript, answer=answer)
        self.tts_calls = []

    def chat_text(self, text, turn, first, max_tokens=512, on_audio=None,
                  require_audio=True, recovery_wav=None, recovery_reply='',
                  on_text=None, collect_audio=True):
        self.chat_calls.append((text, first, collect_audio))
        self.chat_max_tokens.append(max_tokens)
        turn.t_req = time.perf_counter()
        for delta in self.answer.split(' '):
            piece = delta + ' '
            turn.text_parts.append(piece)
            if on_text is not None:
                on_text(piece)
        turn.first_text = .01
        turn.finish_reason = 'stop'
        turn.done.set()

    def tts(self, text, turn, max_tokens=128, on_audio=None):
        self.tts_calls.append(text)
        turn.t_req = time.perf_counter()
        turn.ttft = .02
        turn.audio_samples += 2400
        turn.finish_reason = 'stop'
        if on_audio is not None:
            on_audio(np.full(2400, .05, dtype=np.float32))
        turn.done.set()


class RecordingPlayer(FakePlayer):
    def __init__(self):
        super().__init__()
        self.played = []

    def play_chunks(self, chunks, cancel=None, on_start=None, on_play=None,
                    on_written=None):
        def record(audio):
            self.played.append(np.asarray(audio).copy())
            if on_play is not None:
                on_play(audio)
        super().play_chunks(chunks, cancel=cancel, on_start=on_start,
                            on_play=record, on_written=on_written)


def make_app(monkeypatch, client, tools, voice, player=None, engine='piper'):
    monkeypatch.delenv('LOCALVOICE_JARVIS', raising=False)
    app = Assistant(mic=FakeMic(), player=player or FakePlayer(),
                    front=FakeFront(), client=client, start_muted=True,
                    floor_mode='deferred')
    app.jarvis = JarvisRuntime(voice=voice, tools=tools)
    app.jarvis_mode = True
    app._jarvis_engine = engine
    app._jarvis_voice = 'LFM3' if engine == 'lfm' else 'TestVoice'
    app._jarvis_ready.set()
    return app


def test_tool_answers_are_deterministic_butler_phrasing():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    assert jarvis.tool_answer('get_time', {
        'time': '4:43 PM', 'weekday': 'Sunday',
        'date': '2026-11-08'}) == 'It is 4:43 PM on Sunday, the 8th of November, sir.'
    assert jarvis.tool_answer('system_status', {
        'gpu_temp_c': 72, 'vram_used_mb': 3354, 'vram_total_mb': 4096,
        'disk_free_gb': 297.7}) == (
            'Sir, the GPU is at 72 degrees, using 3354 of 4096 megabytes of '
            'VRAM, with 297.7 gigabytes of disk free.')
    assert jarvis.tool_answer('get_weather', ({
        'location': 'London', 'temperature_c': 12,
        'condition': 'Partly cloudy', 'today_high_c': 15,
        'today_low_c': 8}, [])) == (
            'In London, it is 12 degrees with partly cloudy. Today ranges '
            'from 8 to 15 degrees, sir.')
    assert 'noted' in jarvis.tool_answer('remember', {
        'saved': True, 'entry': {'fact': 'the reactor is stable'}}).lower()
    assert 'reactor is stable' in jarvis.tool_answer('recall', {
        'matches': [{'fact': 'the reactor is stable'}]})


def test_sentence_streamer_emits_a_short_opening_clause():
    stream = SentenceStreamer()
    assert stream.feed('Good evening, sir. The workshop') == ['Good evening, sir.']
    assert stream.feed(' is quiet, and the Mark 42 is on the bench.') == [
        'The workshop is quiet, and the Mark 42 is on the bench.']
    assert stream.flush() == []


def test_history_is_bounded_and_appears_in_the_prompt():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools(), max_history=5)
    for index in range(8):
        jarvis.record('tony %d' % index, 'jarvis %d' % index)
    prompt = jarvis.build_prompt('next question')
    assert 'tony 2' not in prompt
    assert 'tony 3' in prompt and 'jarvis 7' in prompt
    assert prompt.endswith('Tony: next question\nJARVIS:')


def test_prompt_budget_drops_old_history_and_keeps_the_question_last():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools(), max_history=5,
                           max_prompt_tokens=1280, max_prompt_chars=5120)
    for index in range(5):
        fact = ('turn %d ' % index) + ('detail ' * 60)
        jarvis.record('question %d %s' % (index, fact), 'answer %d %s' % (index, fact))
    prompt = jarvis.build_prompt('What is the final question?')
    stats = jarvis.last_prompt_stats
    assert stats['estimated_tokens'] <= 1280
    assert stats['chars'] <= 5120
    assert stats['history_omitted'] > 0
    assert prompt.endswith('Tony: What is the final question?\nJARVIS:')
    assert 'question 4' in prompt
    assert 'question 0' not in prompt


def test_duplicate_detection_flags_a_stale_tool_answer_for_a_new_question():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    answer = jarvis.tool_answer('get_time', {
        'time': '4:43 PM', 'weekday': 'Sunday', 'date': '2026-11-08'})
    jarvis.record('What time is it?', answer)
    assert jarvis.is_duplicate_answer(answer, question='Tell me a joke.')
    assert not jarvis.is_duplicate_answer(answer, question='What time is it?')


def test_retry_prompt_stays_within_the_prompt_budget():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools(), max_history=5,
                           max_prompt_tokens=512, max_prompt_chars=900)
    for index in range(5):
        jarvis.record('question %d' % index,
                      'answer %d %s' % (index, 'detail ' * 24))
    prompt = jarvis.retry_prompt('A different question?', 'a repeated answer')
    assert len(prompt) <= 900
    assert jarvis.last_prompt_stats['within_budget'] is True
    assert jarvis.last_prompt_stats['estimated_tokens'] <= 512


def test_duplicate_answer_detection_builds_a_retry_prompt():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    jarvis.record('Tell me about the reactor.', 'The reactor is stable and quiet, sir.')
    jarvis.build_prompt('Tell me about the workshop.')
    assert jarvis.is_duplicate_answer(
        'The reactor is stable and quiet, sir!')
    assert not jarvis.is_duplicate_answer('The workshop is quiet, sir.')
    retry = jarvis.retry_prompt('Tell me about the reactor.',
                               'The reactor is stable and quiet, sir.')
    assert 'repeated an earlier answer' in retry
    assert 'different' in retry
    assert retry.endswith('JARVIS:')
    assert 'Tony: Tell me about the reactor.' in retry


def test_unheard_interrupted_answer_is_not_replayed_as_normal_history():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    jarvis.record('Explain the reactor.', 'A very long draft that nobody heard.',
                  interrupted=True, heard=False)
    prompt = jarvis.build_prompt('Next question.')
    assert 'A very long draft that nobody heard' not in prompt
    assert 'interrupted before it was heard' in prompt

    jarvis.record('Explain the workshop.', 'A partially heard draft.',
                  interrupted=True, heard=True)
    prompt = jarvis.build_prompt('Another question.')
    assert 'A partially heard draft' in prompt
    assert 'May not have been fully heard' in prompt


def test_tool_answers_stay_out_of_the_prompt_but_remain_tagged_in_history():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    time_answer = jarvis.tool_answer('get_time', {
        'time': '4:43 PM', 'weekday': 'Sunday', 'date': '2026-11-08'})
    jarvis.record('What time is it?', time_answer)
    status_answer = jarvis.tool_answer('system_status', {
        'gpu_temp_c': 72, 'vram_used_mb': 3354, 'vram_total_mb': 4096,
        'disk_free_gb': 297.7})
    jarvis.record('Status?', status_answer)
    jarvis.record('Tell me about the workshop.', 'The workshop is quiet, sir.')
    prompt = jarvis.build_prompt('What next?')
    assert '[tool:get_time]' not in prompt
    assert 'It is 4:43 PM' in prompt
    assert 'GPU is at 72 degrees' not in prompt
    assert 'The workshop is quiet' in prompt
    assert jarvis.last_prompt_stats['volatile_tool_answers_excluded'] == 1
    assert [entry['kind'] for entry in jarvis.history
            if entry['role'] == 'assistant'] == ['tool', 'tool', 'model']


def test_sanitizer_strips_copied_tool_and_turn_markers():
    assert JarvisRuntime.sanitize_answer(
        '[tool:get_time] It is 4:43 PM, sir.') == 'It is 4:43 PM, sir.'
    assert JarvisRuntime.sanitize_answer(
        'Sir, 25 times 4 is 100. Tony, we have discussed the workshop.'
    ) == 'Sir, 25 times 4 is 100.'
    assert JarvisRuntime.sanitize_answer(
        'Tony: What day is the meeting?') == 'What day is the meeting?'
    assert JarvisRuntime.sanitize_answer(
        'The workshop is quiet, sir.') == 'The workshop is quiet, sir.'


def test_spoken_answers_honor_requested_metrics_and_clear_memory():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    assert jarvis.tool_answer('system_status', {
        'gpu_temp_c': 72, 'disk_free_gb': 297.7, 'ram_percent': 61,
        'ram_used_gb': 9.8, 'ram_total_gb': 16.0,
        'requested_metric': 'disk'}) == (
            'Sir, 297.7 gigabytes of disk free.')
    assert jarvis.tool_answer('system_status', {
        'ram_percent': 61, 'ram_used_gb': 9.8, 'ram_total_gb': 16.0,
        'requested_metric': 'ram'}) == (
            'Sir, RAM usage is 61 percent (9.8 of 16.0 gigabytes).')
    assert jarvis.tool_answer('system_status', {
        'cpu_percent': 24, 'requested_metric': 'cpu'}) == (
            'Sir, CPU usage is 24 percent.')
    assert jarvis.tool_answer('recall', {
        'matches': [], 'total_saved': 3}) == (
            "I couldn't find a saved memory matching that, sir.")
    assert jarvis.tool_answer('remember', {
        'saved': False, 'error': 'Memory file could not be written'}) == (
            "I'm afraid I couldn't store that, sir.")
    assert jarvis.tool_answer('clear_memory', {
        'saved': True, 'cleared': 2}) == (
            "I've cleared 2 saved memories, sir.")
    assert 'cleared' in jarvis.tool_answer('clear_memory', {
        'saved': True, 'cleared': 0}).lower()


def test_spoken_time_includes_a_known_place_and_refuses_unknown_places():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    assert jarvis.tool_answer('get_time', {
        'time': '4:43 PM', 'weekday': 'Sunday', 'date': '2026-11-08',
        'location': 'Tokyo'}) == (
            'It is 4:43 PM in Tokyo on Sunday, the 8th of November, sir.')
    assert jarvis.tool_answer('get_time', {
        'error': 'unknown_timezone', 'location': 'Atlantis'}) == (
            "I'm afraid I don't know the time zone for Atlantis, sir.")
    assert jarvis.tool_answer('tool_error', {
        'error': 'unknown_timezone', 'location': 'Atlantis'}) == (
            "I'm afraid I don't know the time zone for Atlantis, sir.")


def test_spoken_weather_mentions_rain_and_an_umbrella():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    answer = jarvis.tool_answer('get_weather', ({
        'location': 'London', 'temperature_c': 12,
        'condition': 'Moderate rain', 'today_high_c': 15,
        'today_low_c': 8, 'precipitation_mm': 2.4}, []))
    assert 'moderate rain' in answer
    assert 'umbrella' in answer


def test_typed_tool_turn_uses_local_voice_without_the_model(monkeypatch):
    client = FakeJarvisClient()
    tools = FakeTools(('get_time', {
        'time': '4:43 PM', 'weekday': 'Sunday', 'date': '2026-11-08'}))
    voice = FakeVoice()
    app = make_app(monkeypatch, client, tools, voice)
    try:
        job = app.submit_text('What time is it?')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert client.chat_calls == [] and client.tts_calls == []
        assert tools.calls == ['What time is it?']
        assert voice.spoken == [
            'It is 4:43 PM on Sunday, the 8th of November, sir.']
        assert job.played_samples > 0 and job.turn.error is None
        assert any('assistant: It is 4:43 PM on Sunday' in line
                   for line in app.state()['transcript'])
        assert any(e['event'] == 'jarvis_tool'
                   for e in app.diagnostics.recent())
    finally:
        app.close()


def test_typed_tool_turn_speaks_the_requested_metric_and_clear_result(monkeypatch):
    voice = FakeVoice()
    app = make_app(monkeypatch, FakeJarvisClient(),
                   FakeTools(('system_status', {
                       'gpu_temp_c': 72, 'disk_free_gb': 297.7,
                       'ram_percent': 61, 'requested_metric': 'disk'})),
                   voice)
    try:
        job = app.submit_text('How much disk space is free?')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert voice.spoken == ['Sir, 297.7 gigabytes of disk free.']
        assert job.turn.error is None
    finally:
        app.close()

    app = make_app(monkeypatch, FakeJarvisClient(),
                   FakeTools(('clear_memory', {
                       'saved': True, 'cleared': 2, 'total_saved': 0})),
                   FakeVoice())
    try:
        job = app.submit_text('Forget everything you know about me.')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert app.jarvis.voice.spoken == ["I've cleared 2 saved memories, sir."]
        assert job.turn.error is None
    finally:
        app.close()


def test_typed_model_turn_streams_text_into_the_local_voice(monkeypatch):
    client = FakeJarvisClient(answer='At once, sir. The workshop is quiet.')
    tools = FakeTools()
    voice = FakeVoice()
    app = make_app(monkeypatch, client, tools, voice)
    try:
        job = app.submit_text('Give me a status report.')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert len(client.chat_calls) == 1
        prompt, first, collect_audio = client.chat_calls[0]
        assert 'Give me a status report.' in prompt and first is True
        assert collect_audio is False
        assert voice.spoken == ['At once, sir.', 'The workshop is quiet.']
        assert job.turn.error is None and job.played_samples > 0
        assert 'assistant: At once, sir. The workshop is quiet.' in app.state()['transcript']
        assert app.state()['jarvis_mode'] is True
        assert 'get_time' in app.state()['jarvis_tools']
    finally:
        app.close()


def test_voice_tool_turn_transcribes_before_dispatch(monkeypatch):
    client = FakeJarvisClient(transcript='What time is it?')
    tools = FakeTools(('get_time', {
        'time': '4:43 PM', 'weekday': 'Sunday', 'date': '2026-11-08'}))
    voice = FakeVoice()
    app = make_app(monkeypatch, client, tools, voice)
    try:
        job = app.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert len(client.asr_calls) == 1
        assert client.chat_calls == []
        assert tools.calls == ['What time is it?']
        assert 'user: What time is it?' in app.state()['transcript']
        assert job.turn.error is None and job.played_samples > 0
    finally:
        app.close()


def test_slow_tool_queues_the_cover_phrase_before_the_answer(monkeypatch):
    client = FakeJarvisClient()
    tools = SlowTools(('get_time', {
        'time': '4:43 PM', 'weekday': 'Sunday', 'date': '2026-11-08'}))
    voice = FakeVoice()
    player = RecordingPlayer()
    app = make_app(monkeypatch, client, tools, voice, player=player)
    cover = np.full(800, .02, dtype=np.float32)
    app.jarvis.cover_audio = cover
    try:
        job = app.submit_text('What time is it?')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert player.played, 'The JARVIS turn produced no audio'
        np.testing.assert_array_equal(player.played[0], cover)
        assert job.turn.error is None and job.played_samples > len(cover)
    finally:
        app.close()


def test_lfm_voice_tool_turn_uses_the_model_tts(monkeypatch):
    client = FakeLfmJarvisClient()
    tools = FakeTools(('get_time', {
        'time': '4:43 PM', 'weekday': 'Sunday', 'date': '2026-11-08'}))
    app = make_app(monkeypatch, client, tools, None, engine='lfm')
    try:
        job = app.submit_text('What time is it?')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert client.chat_calls == []
        assert client.tts_calls == [
            'It is 4:43 PM on Sunday, the 8th of November, sir.']
        assert job.turn.error is None and job.played_samples > 0
        assert app.state()['jarvis_engine'] == 'lfm'
        assert app.state()['jarvis_voice'] == 'LFM3'
    finally:
        app.close()


def test_lfm_voice_model_turn_streams_text_then_uses_model_tts(monkeypatch):
    client = FakeLfmJarvisClient(
        answer='At once, sir. The workshop is quiet.')
    app = make_app(monkeypatch, client, FakeTools(), None, engine='lfm')
    try:
        job = app.submit_text('Give me a status report.')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert len(client.chat_calls) == 1
        prompt, first, collect_audio = client.chat_calls[0]
        assert 'Give me a status report.' in prompt and first is True
        assert collect_audio is False
        assert client.tts_calls == ['At once, sir.', 'The workshop is quiet.']
        assert job.turn.error is None and job.played_samples > 0
        assert 'assistant: At once, sir. The workshop is quiet.' in app.state()['transcript']
    finally:
        app.close()


class FailingVoice(FakeVoice):
    def synth(self, text, cancel=None):
        raise RuntimeError('synthesis boom')


class ManySentenceClient(FakeJarvisClient):
    def __init__(self):
        super().__init__(answer=' '.join('Sentence %d.' % i for i in range(30)))


class BlockingTools(FakeTools):
    def __init__(self, reply):
        super().__init__(reply)
        self.started = threading.Event()

    def dispatch(self, text):
        self.started.set()
        time.sleep(.6)
        return self.reply


class SlowTextClient(FakeJarvisClient):
    def chat_text(self, text, turn, first, max_tokens=512, on_audio=None,
                  require_audio=True, recovery_wav=None, recovery_reply='',
                  on_text=None, collect_audio=True):
        self.chat_calls.append((text, first, collect_audio))
        self.chat_max_tokens.append(max_tokens)
        for index in range(200):
            if turn.cancel.is_set():
                return
            if on_text is not None:
                on_text('Sentence %d. ' % index)
            time.sleep(.01)
        turn.done.set()


class WaitingVoice(FakeVoice):
    def synth(self, text, cancel=None):
        time.sleep(.2)
        return super().synth(text, cancel)


class FailingWarmupVoice(FakeVoice):
    def warmup(self):
        return False


def test_tts_worker_failure_does_not_deadlock(monkeypatch):
    app = make_app(monkeypatch, ManySentenceClient(), FakeTools(),
                   FailingVoice(), engine='piper')
    try:
        job = app.submit_text('status report')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None,
                 timeout=4)
        assert job.turn.error
        assert not app._pending_jobs
    finally:
        app.close()


def test_cancel_does_not_wait_for_the_ninety_second_join(monkeypatch):
    app = make_app(monkeypatch, SlowTextClient(), FakeTools(), WaitingVoice(),
                   engine='piper')
    try:
        job = app.submit_text('talk to me')
        wait_for(lambda: app._active is job)
        started = time.monotonic()
        app.interrupt()
        wait_for(lambda: app._active is None and not app._pending_jobs,
                 timeout=3)
        assert time.monotonic() - started < 2
    finally:
        app.close()


def test_reset_during_slow_tool_does_not_restore_history(monkeypatch):
    tools = BlockingTools(('get_time', {
        'time': '4:43 PM', 'weekday': 'Sunday', 'date': '2026-11-08'}))
    app = make_app(monkeypatch, FakeJarvisClient(), tools, FakeVoice(),
                   engine='piper')
    try:
        app.submit_text('What time is it?')
        assert tools.started.wait(2)
        app.reset()
        wait_for(lambda: app._active is None and not app._pending_jobs,
                 timeout=3)
        assert app.jarvis.history == []
    finally:
        app.close()


def test_jarvis_warmup_failure_falls_back(monkeypatch):
    app = make_app(monkeypatch, FakeJarvisClient(), FakeTools(),
                   FailingWarmupVoice(), engine='piper')
    try:
        app._warm_jarvis()
        assert app.jarvis_mode is False
        assert app.jarvis_error
    finally:
        app.close()


def test_piper_text_turn_uses_192_token_cap(monkeypatch):
    client = FakeJarvisClient()
    app = make_app(monkeypatch, client, FakeTools(), FakeVoice(),
                   engine='piper')
    try:
        job = app.submit_text('hello')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert client.chat_max_tokens[-1] == 192
    finally:
        app.close()

# --- Loop 3: prompt budget, duplicate policy, truncation, cover/speaker ---

def test_default_prompt_budget_reserves_output_and_stays_near_one_thousand():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    assert 900 <= jarvis.max_prompt_tokens <= 1000
    jarvis.record('question', 'answer')
    jarvis.build_prompt('next')
    stats = jarvis.last_prompt_stats
    assert stats['output_reserve'] == 192
    assert stats['instruction_tokens'] > 0
    assert stats['context_tokens'] == 1280
    assert stats['within_budget'] is True
    assert stats['estimated_tokens'] <= jarvis.max_prompt_tokens


def test_prompt_budget_is_conservative_for_numbers_and_non_latin_text():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    for index in range(4):
        jarvis.record(
            '問題 %d の詳細 %s' % (index, '1234567890' * 40),
            '回答 %d は %s です' % (index, '9876543210' * 40))
    prompt = jarvis.build_prompt('最後の質問は何ですか?')
    stats = jarvis.last_prompt_stats
    assert stats['estimated_tokens'] <= jarvis.max_prompt_tokens
    assert stats['within_budget'] is True
    assert prompt.endswith('Tony: 最後の質問は何ですか?\nJARVIS:')
    assert stats['history_omitted'] > 0


def test_repeated_answer_to_the_same_question_is_not_stale():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    jarvis.record('What is the reactor status?',
                  'The reactor is stable and quiet, sir.')
    assert not jarvis.is_duplicate_answer(
        'The reactor is stable and quiet, sir.')
    jarvis.build_prompt('What is the reactor status?')
    assert not jarvis.is_duplicate_answer(
        'The reactor is stable and quiet, sir.')
    jarvis.build_prompt('Describe the workshop.')
    assert jarvis.is_duplicate_answer(
        'The reactor is stable and quiet, sir.')


def test_app_repeated_question_does_not_trigger_a_duplicate_retry(monkeypatch):
    client = FakeJarvisClient(answer='At once, sir. The reactor is stable.')
    app = make_app(monkeypatch, client, FakeTools(), FakeVoice())
    try:
        first = app.submit_text('Is the reactor stable?')
        wait_for(lambda: first.playback_closed.is_set() and app._active is None)
        second = app.submit_text('Is the reactor stable?')
        wait_for(lambda: second.playback_closed.is_set() and app._active is None)
        assert len(client.chat_calls) == 2
        assert not any(event['event'] == 'jarvis_duplicate'
                       for event in app.diagnostics.recent())
        assert app.jarvis.history[-1]['question'] == 'is the reactor stable'
    finally:
        app.close()


def test_length_limited_reply_is_tagged_in_jarvis_history():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    jarvis.record('Tell me everything.', 'The reactor is stable and the',
                  truncated=True)
    entry = jarvis.history[-1]
    assert entry['truncated'] is True and entry['kind'] == 'model'
    assert jarvis.last_turn_checks['reply_truncated'] is True
    prompt = jarvis.build_prompt('Continue.')
    assert 'length limit' in prompt
    assert 'The reactor is stable and the' in prompt

    jarvis.record('Again.', 'A draft [reply reached length limit]')
    assert jarvis.history[-1]['truncated'] is True


def test_status_answer_speaks_only_requested_facets():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    answer = jarvis.tool_answer('system_status', {
        'gpu_temp_c': 72, 'gpu_util_percent': 41,
        'vram_used_mb': 3354, 'vram_total_mb': 4096,
        'ram_used_gb': 9.8, 'ram_total_gb': 16.0, 'ram_free_gb': 6.2,
        'ram_percent': 61, 'cpu_percent': 24, 'cpu_temp_c': 55,
        'disk_free_gb': 297.7, 'disk_total_gb': 500.0,
        'disk_used_gb': 202.3, 'disk_percent': 40,
        'requested_metric': 'all',
        'requested_facets': ['gpu_temp', 'ram_free'],
    })
    assert answer == ('Sir, the GPU is at 72 degrees, 6.2 gigabytes of RAM free, '
                      'VRAM usage is 3354 of 4096 megabytes.')
    assert 'CPU' not in answer and 'disk' not in answer.lower()


def test_multiple_timezones_and_clear_confirmation_are_spoken_safely():
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    assert jarvis.tool_answer('tool_error', {
        'error': 'multiple_timezones'}) == (
            'I can only check one place at a time, sir.')
    assert 'sure' in jarvis.tool_answer('clear_memory', {
        'saved': True, 'cleared': 0, 'confirmation_required': True}).lower()
    assert 'untouched' in jarvis.tool_answer('clear_memory', {
        'saved': True, 'cleared': 0, 'cancelled': True}).lower()
    assert 'forgotten 1' in jarvis.tool_answer('forget_memory', {
        'saved': True, 'removed': 1}).lower()


def test_voice_change_drops_the_cached_cover_and_speaker_check_uses_it():
    old_voice = FakeVoice()
    jarvis = JarvisRuntime(voice=old_voice, tools=FakeTools())
    jarvis.cover_audio = np.ones(800, dtype=np.float32)
    new_voice = FakeVoice()
    jarvis.set_voice(new_voice)
    assert jarvis.cover_audio is None
    audio = jarvis.speaker_check()
    assert len(audio) == new_voice.samples
    assert new_voice.spoken == ['Speaker check. One, two, three.']
    assert old_voice.spoken == []

def test_jarvis_asr_failure_speaks_a_clarification_instead_of_answering(monkeypatch):
    class FailingAsrClient(FakeJarvisClient):
        def asr_result(self, wav, turn=None, retry=True):
            attempts = 2 if retry else 1
            turn.asr_ok = False
            return {'ok': False, 'asr_ok': False, 'text': '',
                    'reason': 'low_information', 'retryable': True,
                    'fallback': 'retry', 'attempts': attempts,
                    'message': "I didn't catch that clearly."}

    client = FailingAsrClient()
    voice = FakeVoice()
    app = make_app(monkeypatch, client, FakeTools(), voice)
    try:
        job = app.submit_audio(np.ones(96000, np.float32) * .1)
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert client.chat_calls == []
        assert voice.spoken and 'did not quite catch' in voice.spoken[0]
        assert job.turn.error is None
        assert app.jarvis.history == []
    finally:
        app.close()

def test_app_labels_a_length_limited_jarvis_reply(monkeypatch):
    class TruncatedClient(FakeJarvisClient):
        def chat_text(self, text, turn, first, max_tokens=512, on_audio=None,
                      require_audio=True, recovery_wav=None, recovery_reply='',
                      on_text=None, collect_audio=True):
            self.chat_calls.append((text, first, collect_audio))
            turn.text_parts.append('The workshop is quiet and the reactor is')
            turn.finish_reason = 'length'
            turn.done.set()

    client = TruncatedClient()
    app = make_app(monkeypatch, client, FakeTools(), FakeVoice())
    try:
        job = app.submit_text('Give me a long status report.')
        wait_for(lambda: job.playback_closed.is_set() and app._active is None)
        assert job.turn.truncated is True
        assert app.state()['transcript'][-1].endswith(
            '[reply reached length limit]')
    finally:
        app.close()

def test_voice_parameter_change_clears_any_cached_cover_phrase():
    from lfm3_client import LFM3Client
    jarvis = JarvisRuntime(voice=FakeVoice(), tools=FakeTools())
    jarvis.cover_audio = np.ones(400, dtype=np.float32)
    client = LFM3Client()
    client.set_voice_params(voice='jarvis-new')
    assert jarvis.cover_audio is None
