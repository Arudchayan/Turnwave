"""Application wiring for the reversible floor policy."""
from pathlib import Path
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from app import Assistant
from test_realtime import FakeClient, FakeMic, FakePlayer, wait_for


@pytest.fixture(autouse=True)
def full_duplex_for_floor_tests(monkeypatch):
    # These tests exercise the reversible barge-in policy, which only applies
    # while the microphone is live. The shipped default is half duplex and is
    # covered explicitly below.
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    monkeypatch.delenv('LOCALVOICE_COVER_PHRASE', raising=False)


class ScriptedFront:
    """Return a fixed sequence of VAD outcomes, one per audio block."""

    level = .1
    aec_error = None
    probability = .9
    echo_score = 0.0

    def __init__(self, events):
        self.events = list(events)
        self.calls = 0
        self.speaking = False
        self.hot = False
        self.quiet_ms = 0
        self.references = []
        self.calibrating_value = False

    def warmup(self):
        pass

    def calibrating(self):
        return self.calibrating_value

    def reset(self):
        self.speaking = False

    def clear_playback(self):
        pass

    def push_far(self, audio, rate=16000):
        self.references.append((len(audio), rate))

    def update(self, audio):
        event = self.events[min(self.calls, len(self.events) - 1)]
        speaking, started, ended = event[:3]
        self.hot = event[3] if len(event) > 3 else speaking
        self.quiet_ms = event[4] if len(event) > 4 else 0
        self.calls += 1
        self.speaking = speaking
        return speaking, started, ended, np.asarray(audio, dtype=np.float32)


class GainPlayer(FakePlayer):
    def __init__(self):
        super().__init__()
        self.gains = []

    def set_gain(self, gain, ramp_ms=30):
        self.gains.append((round(float(gain), 3), ramp_ms))


class LongClient:
    base = 'http://chat'

    def __init__(self):
        self.calls = []

    def health(self):
        return False

    def chat_turn(self, wav, turn, first, on_audio=None):
        self.calls.append((first, len(wav)))
        for _ in range(200):
            if turn.cancel.wait(.01):
                break
            turn.audio_samples += 1440
            turn.ttft = .01
            on_audio(np.ones(1440, np.float32) * .1)
        turn.done.set()


class SlowStartClient:
    base = 'http://chat'

    def __init__(self):
        self.calls = 0
        self.release = threading.Event()

    def health(self):
        return False

    def chat_turn(self, wav, turn, first, on_audio=None):
        self.calls += 1
        self.release.wait(1.0)
        turn.done.set()


def make_assistant(front, player, client):
    assistant = Assistant(mic=FakeMic(), player=player, front=front,
                          client=client, floor_mode='reversible')
    assistant._spawn(assistant._loop)
    return assistant


def test_quiet_onset_rejection_recovers_for_a_louder_continuation():
    front = ScriptedFront([(True, True, False, True, 0),
                           (True, True, False, True, 0),
                           (True, False, False, False, 0),
                           (False, False, True, False, 600)])
    player, client = GainPlayer(), LongClient()
    assistant = make_assistant(front, player, client)
    try:
        # Below the 0.03 onset floor: rejected, but the frontend is reset so a
        # slightly louder continuation can still start a real turn.
        assistant.mic.q.put(np.ones(3200, np.float32) * .01)
        wait_for(lambda: front.calls >= 1)
        assert client.calls == []
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        assistant.mic.q.put(np.zeros(3200, np.float32))
        wait_for(lambda: len(client.calls) == 1)
    finally:
        assistant.close()


def test_low_level_pre_playback_noise_does_not_cancel_the_pending_reply():
    front = ScriptedFront([(True, True, False), (True, False, False)])
    player, client = GainPlayer(), SlowStartClient()
    assistant = make_assistant(front, player, client)
    try:
        job = assistant.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: assistant._active is job)
        for _ in range(12):
            assistant.mic.q.put(np.ones(3200, np.float32) * .01)
        wait_for(lambda: front.calls >= 2)
        wait_for(lambda: client.calls == 1)
        assert not job.turn.cancel.is_set()
        assert assistant.floor.state == 'idle'
        assert client.calls == 1
    finally:
        client.release.set()
        assistant.close()


def test_app_defaults_to_reversible_floor_and_smart_turn():
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(),
                          front=ScriptedFront([(False, False, False)]),
                          client=LongClient())
    try:
        assert assistant.floor_mode == 'reversible'
        assert assistant.floor.backchannel_max_ms == 450
        assert assistant.floor.floor_confirm_ms == 500
        assert 250 <= assistant.prebuffer_ms <= 350
        assert assistant.eot is not None
        assert assistant.eot.timeout_ms == 2000
    finally:
        assistant.close()


def test_half_duplex_is_the_default_and_full_is_an_explicit_alias(monkeypatch):
    monkeypatch.delenv('LOCALVOICE_DUPLEX', raising=False)
    monkeypatch.delenv('LOCALVOICE_FULL_DUPLEX', raising=False)
    half = Assistant(mic=FakeMic(), player=GainPlayer(),
                     front=ScriptedFront([(False, False, False)]),
                     client=LongClient())
    try:
        assert half.state()['duplex_mode'] == 'half'
        assert half.state()['duplex_guard'] is False
    finally:
        half.close()
    monkeypatch.setenv('LOCALVOICE_FULL_DUPLEX', '1')
    full = Assistant(mic=FakeMic(), player=GainPlayer(),
                     front=ScriptedFront([(False, False, False)]),
                     client=LongClient())
    try:
        assert full.state()['duplex_mode'] == 'full'
    finally:
        full.close()


def test_invalid_eot_model_falls_back_to_silence(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_EOT_MODEL', 'Z:/missing-smart-turn.onnx')
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(),
                          front=ScriptedFront([(False, False, False)]),
                          client=LongClient())
    try:
        assert assistant.eot is None
        assert 'Smart Turn unavailable' in assistant.eot_error
    finally:
        assistant.close()


def test_context_budget_resets_before_overflow():
    from app import Job
    from client import Turn
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(),
                          front=ScriptedFront([(False, False, False)]),
                          client=LongClient())
    try:
        assistant._context_limit = 3
        job = Job()
        assert [assistant._next_context_first(Turn(), job) for _ in range(3)] == [False, False, True]
        assert assistant._context_turns == 0
        assert 'Memory refreshed after 3 turns' in assistant.context_note

        errored = Turn()
        errored.error = 'boom'
        assert assistant._next_context_first(errored, job) is True

        cancelled = Turn()
        cancelled.cancel.set()
        assert assistant._next_context_first(cancelled, job) is True

        job.test = True
        assert assistant._next_context_first(Turn(), job) is True
    finally:
        assistant.close()


def test_prebuffer_starts_short_grows_only_on_underflow_and_uses_cached_health(monkeypatch):
    calls = []
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(),
                          front=ScriptedFront([(False, False, False)]),
                          client=LongClient())
    try:
        assert 250 <= assistant._playback_prebuffer_ms() <= 350
        # Playback and state polls never probe hardware synchronously.
        monkeypatch.setattr('app.system_health.refresh',
                            lambda **kwargs: calls.append(True))
        monkeypatch.setattr('app.system_health.cached',
                            lambda: {'available': True, 'sampled_at': 1.0})
        monkeypatch.setattr('app.system_health.metrics',
                            lambda: {'sampled_at': 1.0,
                                     'peak': {'temp_c': 80.0}})
        for _ in range(5):
            assistant._playback_prebuffer_ms()
            assistant.state()
        assert calls == []
        assistant._note_playback_health({'underflows': 1})
        grown = assistant._playback_prebuffer_ms()
        assert grown > 300
        # A clean playback keeps the cushion (grow only on underflow).
        assistant._note_playback_health({'underflows': 0})
        assert assistant._playback_prebuffer_ms() == grown
        # Explicit background refresh is the only place that starts a sampler.
        assistant._refresh_system_health()
        assert calls == [True]
        health = assistant.state()['system_health']
        assert health['sampled_at'] == 1.0
        assert health['peak']['temp_c'] == 80.0
        assert calls == [True]
    finally:
        assistant.close()


def test_cover_phrase_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv('LOCALVOICE_COVER_PHRASE', raising=False)
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(),
                          front=ScriptedFront([(False, False, False)]),
                          client=LongClient())
    try:
        assert assistant.cover_phrase == ''
    finally:
        assistant.close()


def test_cover_phrase_uses_the_job_queue_and_never_the_player(monkeypatch):
    from app import Job
    from client import Turn

    monkeypatch.setenv('LOCALVOICE_COVER_PHRASE', 'One moment.')

    class CoverClient(LongClient):
        supports_cover_phrase = True

        def tts(self, text, turn, max_tokens=128, on_audio=None):
            if on_audio:
                on_audio(np.full(2400, .05, np.float32))

    class CountingPlayer(GainPlayer):
        def __init__(self):
            super().__init__()
            self.play_calls = 0

        def play_chunks(self, chunks, **kwargs):
            self.play_calls += 1
            return super().play_chunks(chunks, **kwargs)

    player = CountingPlayer()
    assistant = Assistant(mic=FakeMic(), player=player,
                          front=ScriptedFront([(False, False, False)]),
                          client=CoverClient(), floor_mode='manual')
    try:
        job = Job()
        assistant._active = job
        assistant._speak_cover(job, Turn())
        assert player.play_calls == 0, 'cover started its own player generation'
        queued = []
        while not job.chunks.empty():
            queued.append(job.chunks.get_nowait())
        assert np.array_equal(np.concatenate(queued), np.full(2400, .05, np.float32))
        assert job.cover_queued.is_set()
    finally:
        assistant.close()


class _CoverAgent:
    supports_input_modality = False
    search_enabled = False
    search_provider = None
    label = 'test'
    model = 'test'
    last_trace = {'tool_calls': [], 'checks': {'tool_calls_succeeded': True}}

    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls = []

    def respond(self, text, history, turn, on_search=None):
        self.calls.append(text)
        if self.delay:
            import time
            time.sleep(self.delay)
        return 'The workshop is quiet.', []


class _CoverClient(FakeClient):
    supports_cover_phrase = True

    def __init__(self):
        super().__init__()
        self.tts_calls = []

    def tts(self, text, turn, max_tokens=128, on_audio=None):
        self.tts_calls.append(text)
        if text.strip() == 'One moment.':
            audio = np.full(2400, .05, np.float32)
        else:
            audio = np.full(1440, .07, np.float32)
        turn.tts_calls = getattr(turn, 'tts_calls', 0) + 1
        turn.audio_samples += len(audio)
        turn.ttft = .01
        turn.finish_reason = 'stop'
        if on_audio is not None:
            on_audio(audio)
        turn.done.set()


def test_fast_turn_cancels_and_forgets_the_cover_timer(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_COVER_PHRASE', 'One moment.')
    monkeypatch.setenv('LOCALVOICE_COVER_AFTER_MS', '800')
    agent = _CoverAgent(delay=0)
    client = _CoverClient()
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(),
                          front=ScriptedFront([(False, False, False)]),
                          client=client, agent=agent, floor_mode='deferred')
    try:
        job = assistant.submit_text('Give me a status report.')
        wait_for(lambda: job.playback_closed.is_set() and assistant._active is None)
        assert assistant._cover_timers == set()
        assert not job.cover_queued.is_set()
        assert job.cover_samples == 0
        assert job.turn.error is None
    finally:
        assistant.close()


def test_fired_cover_timer_is_removed_and_cover_plus_answer_share_one_stream(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_COVER_PHRASE', 'One moment.')
    monkeypatch.setenv('LOCALVOICE_COVER_AFTER_MS', '10')
    agent = _CoverAgent(delay=.2)
    client = _CoverClient()
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(),
                          front=ScriptedFront([(False, False, False)]),
                          client=client, agent=agent, floor_mode='deferred')
    try:
        job = assistant.submit_text('Give me a status report.')
        wait_for(lambda: job.playback_closed.is_set() and assistant._active is None)
        assert assistant._cover_timers == set()
        assert job.cover_queued.is_set()
        assert job.cover_samples == 2400
        assert job.turn.audio_samples == 1440
        assert job.played_samples >= 2400 + 1440
        assert client.tts_calls[0] == 'One moment.'
        starts = [event for event in assistant.diagnostics.recent(200)
                  if event['event'] == 'playback_start']
        assert starts and starts[-1]['prebuffer_ms'] in (250, 300, 350, 500)
        assert 'queue_fill_ms' in starts[-1] and 'stream_open_ms' in starts[-1]
    finally:
        assistant.close()


def test_reversible_backchannel_resumes_without_cancelling():
    # 200 ms onset, then silence. A short vocalisation must not take the floor.
    front = ScriptedFront([(True, True, False), (False, False, True)])
    player, client = GainPlayer(), LongClient()
    assistant = make_assistant(front, player, client)
    try:
        job = assistant.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: player.playing)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(lambda: front.calls >= 1)
        assistant.mic.q.put(np.zeros(3200, np.float32))
        wait_for(lambda: front.calls >= 2)
        wait_for(lambda: player.gains and player.gains[-1][0] == 1.0)
        assert not job.turn.cancel.is_set()
        assert len(client.calls) == 1
        assert (.25, 30) in player.gains
        assert assistant.floor.state == 'idle'
    finally:
        assistant.close()


def test_reversible_sustained_barge_in_commits_and_submits():
    # 200 ms onset, 600 ms continuation (800 ms total), then silence. The app's
    # default backchannel window is 450 ms, so this is clearly a floor take.
    front = ScriptedFront([(True, True, False), (True, False, False),
                           (True, False, False), (True, False, False),
                           (False, False, True)])
    player, client = GainPlayer(), LongClient()
    assistant = make_assistant(front, player, client)
    try:
        job = assistant.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: player.playing)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(lambda: front.calls >= 1)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(job.turn.cancel.is_set)
        assistant.mic.q.put(np.zeros(3200, np.float32))
        wait_for(lambda: len(client.calls) == 2)
        assert client.calls[1][0] is True
        assert assistant.floor.state == 'idle'
    finally:
        assistant.close()


def test_eot_commit_does_not_cancel_a_short_reversible_overlap():
    # Two 200 ms blocks stay under the 450 ms backchannel window. An early
    # completion commit must resume the reply instead of submitting the overlap.
    front = ScriptedFront([(True, True, False, True, 0),
                           (True, False, False, True, 0),
                           (False, False, False, False, 400)])
    player, client = GainPlayer(), LongClient()
    eot = FakeEOT()
    assistant = Assistant(mic=FakeMic(), player=player, front=front,
                          client=client, floor_mode='reversible', eot=eot)
    assistant._spawn(assistant._loop)
    try:
        job = assistant.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: player.playing)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(lambda: front.calls >= 1)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        assistant.mic.q.put(np.zeros(3200, np.float32))
        wait_for(lambda: eot.calls >= 1)
        wait_for(lambda: player.gains and player.gains[-1][0] == 1.0)
        assert not job.turn.cancel.is_set()
        assert len(client.calls) == 1
        assert assistant.floor.state == 'idle'
    finally:
        assistant.close()


def test_reversible_default_window_preserves_a_400ms_backchannel():
    # 400 ms is longer than the old 250 ms cutoff but below the shipped 450 ms
    # window. It must resume playback instead of cancelling the reply.
    front = ScriptedFront([(True, True, False), (True, False, False),
                           (False, False, True)])
    player, client = GainPlayer(), LongClient()
    assistant = make_assistant(front, player, client)
    try:
        job = assistant.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: player.playing)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(lambda: front.calls >= 1)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        assistant.mic.q.put(np.zeros(3200, np.float32))
        wait_for(lambda: player.gains and player.gains[-1][0] == 1.0)
        assert not job.turn.cancel.is_set()
        assert len(client.calls) == 1
        assert assistant.floor.state == 'idle'
    finally:
        assistant.close()


class FakeEOT:
    timeout_ms = 2000
    last_score = .9

    def __init__(self):
        self.calls = 0

    def reset(self):
        pass

    def update(self, audio, silence_ms, speaking=False):
        self.calls += 1
        return 'commit' if silence_ms >= 300 else None

    def snapshot(self):
        return dict(calls=self.calls)


def test_eot_scorer_failure_uses_the_1120ms_first_query_floor():
    class RaisingEOT(FakeEOT):
        def update(self, *args, **kwargs):
            raise RuntimeError('scorer fault')

    front = ScriptedFront([(True, True, False, True, 0),
                           (True, False, False, False, 300)])
    front.end_chunks = 63
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(), front=front,
                          client=LongClient(), floor_mode='hard',
                          eot=RaisingEOT())
    assistant._spawn(assistant._loop)
    try:
        assistant.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: assistant.player.playing)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(lambda: front.calls >= 1)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(lambda: assistant.eot is None)
        assert front.end_chunks * 32 == 1120
        assert 'End-of-turn detection failed' in assistant.eot_error
    finally:
        assistant.close()


def test_full_duplex_ignores_capture_until_erle_is_calibrated():
    class QuickClient:
        base = 'http://chat'

        def __init__(self):
            self.calls = []

        def health(self):
            return False

        def chat_turn(self, wav, turn, first, on_audio=None):
            self.calls.append((first, len(wav)))
            turn.done.set()

    front = ScriptedFront([(True, True, False), (True, True, False),
                           (False, False, True)])
    front.calibrating_value = True
    client = QuickClient()
    assistant = make_assistant(front, GainPlayer(), client)
    try:
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(lambda: front.calls >= 1)
        assert client.calls == []
        front.calibrating_value = False
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(lambda: len(client.calls) == 1)
    finally:
        assistant.close()


def test_full_duplex_warms_up_before_judging_erle():
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(),
                          front=ScriptedFront([(False, False, False)]),
                          client=LongClient())
    assistant.duplex_mode = 'full'
    try:
        warming = {'far_rms': .01, 'full_duplex_reliable': False,
                   'erle_samples': 3, 'min_erle_samples': 12,
                   'erle_db': 2.0}
        assistant._check_duplex_reliability(warming)
        assert assistant.duplex_mode == 'full'
        measured = {'far_rms': .01, 'full_duplex_reliable': False,
                    'erle_samples': 12, 'min_erle_samples': 12,
                    'erle_db': 8.0, 'aec': True, 'aec_error': None,
                    'residual_level': .001, 'residual_ratio': .1,
                    'echo_score': .1}
        assistant._check_duplex_reliability(measured)
        assert assistant.duplex_mode == 'half'
        assert 'low_erle' in assistant.duplex_warning
    finally:
        assistant.close()


def test_eot_commit_releases_a_turn_before_the_silence_endpoint():
    # Speech confirms an onset, then 300 ms of silence. The fake completion
    # policy commits before the frontend's own endpoint would fire.
    front = ScriptedFront([(True, True, False, True, 0),
                           (True, False, False, False, 300)])
    player, client = GainPlayer(), LongClient()
    eot = FakeEOT()
    assistant = Assistant(mic=FakeMic(), player=player, front=front,
                          client=client, floor_mode='hard', eot=eot)
    assistant._spawn(assistant._loop)
    try:
        assistant.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: player.playing)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(lambda: front.calls >= 1)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(lambda: len(client.calls) == 2)
        assert eot.calls >= 1
        assert assistant.eot is eot
    finally:
        assistant.close()


def test_hard_mode_preserves_immediate_cancellation():
    front = ScriptedFront([(True, True, False), (False, False, True)])
    player, client = GainPlayer(), LongClient()
    assistant = Assistant(mic=FakeMic(), player=player, front=front,
                          client=client, floor_mode='hard')
    assistant._spawn(assistant._loop)
    try:
        job = assistant.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: player.playing)
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(job.turn.cancel.is_set)
        assert assistant.floor.state == 'idle'
        assert (.25, 30) not in player.gains
    finally:
        assistant.close()


def test_half_duplex_discards_playback_and_acoustic_tail(monkeypatch):
    import time

    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'half')
    front = ScriptedFront([(True, True, False), (False, False, True)])
    player, client = GainPlayer(), LongClient()
    assistant = make_assistant(front, player, client)
    try:
        assert assistant.state()['duplex_mode'] == 'half'
        assistant.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: player.playing)
        # Self-echo while the speaker is active is discarded before detection.
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        time.sleep(.1)
        assert front.calls == 0
        assert len(client.calls) == 1
        assistant.interrupt('test')
        # The acoustic tail after playback is also discarded.
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        time.sleep(.1)
        assert front.calls == 0
        assert len(client.calls) == 1
        # Once the tail expires, real speech is accepted normally.
        assistant._half_guard_until = 0.0
        wait_for(lambda: assistant.mic.q.empty())
        assistant.mic.q.put(np.ones(3200, np.float32) * .1)
        wait_for(lambda: front.calls >= 1)
        assistant.mic.q.put(np.zeros(3200, np.float32))
        wait_for(lambda: len(client.calls) == 2)
        # The second reply's normal end rearmed the guard; expire it explicitly.
        assistant._half_guard_until = 0.0
        assert assistant.state()['duplex_guard'] is False
    finally:
        assistant.close()


def test_half_duplex_default_tail_is_1500_and_rejects_zero(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'half')
    monkeypatch.delenv('LOCALVOICE_ECHO_TAIL_MS', raising=False)
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(),
                          front=ScriptedFront([(False, False, False)]),
                          client=LongClient())
    try:
        assert assistant.echo_tail_ms == 1500
        state = assistant.state()
        assert state['duplex_tail_ms'] == 1500
        assert state['duplex_guard'] is False
    finally:
        assistant.close()
    monkeypatch.setenv('LOCALVOICE_ECHO_TAIL_MS', '0')
    with pytest.raises(ValueError, match='half-duplex'):
        Assistant(mic=FakeMic(), player=GainPlayer(),
                  front=ScriptedFront([(False, False, False)]),
                  client=LongClient())


def test_half_guard_is_a_stored_playback_contract(monkeypatch):
    import time
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'half')
    monkeypatch.delenv('LOCALVOICE_ECHO_TAIL_MS', raising=False)
    player, client = GainPlayer(), FakeClient()
    assistant = Assistant(mic=FakeMic(), player=player,
                          front=ScriptedFront([(True, True, False)]),
                          client=client, floor_mode='deferred')
    try:
        job = assistant.submit_audio(np.full(8000, .1, np.float32))
        wait_for(lambda: player.playing)
        armed_at_start = assistant._half_guard_until
        assert armed_at_start - time.monotonic() > 1.0
        assert assistant.state()['duplex_guard'] is True
        wait_for(lambda: job.playback_closed.is_set() and assistant._active is None)
        # Normal end re-arms from the end of audible playback.
        assert assistant._half_guard_until >= armed_at_start
        assert assistant.state()['duplex_guard'] is True
        before_interrupt = assistant._half_guard_until
        assistant.interrupt('test')
        assert assistant._half_guard_until >= before_interrupt
        # Reset is a playback boundary and must not shorten the tail.
        assistant._half_guard_until = 0.0
        assistant.reset()
        assert assistant.state()['duplex_guard'] is True
        # A microphone/device change must not clear the stored deadline.
        deadline = assistant._half_guard_until
        assistant._reset_audio_front('test device change')
        assert assistant._half_guard_until == deadline
    finally:
        assistant.close()


def test_half_guard_drains_capture_on_entry_and_exit(monkeypatch):
    import time
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'half')
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(),
                          front=ScriptedFront([(False, False, False)]),
                          client=LongClient())
    try:
        assistant._capture_reset.clear()
        assistant.mic.q.put(np.ones(320, np.float32))
        assistant._arm_half_guard(100)
        assert assistant.mic.q.empty()
        assert assistant._capture_reset.is_set()
        assistant._capture_reset.clear()
        assistant._half_guard_until = time.monotonic() - .1
        assistant._half_guard_active = True
        assistant.mic.q.put(np.ones(320, np.float32))
        assert assistant._half_duplex_active() is False
        assert assistant.mic.q.empty()
        assert assistant._capture_reset.is_set()
    finally:
        assistant.close()


def test_submit_audio_checks_the_half_guard(monkeypatch):
    import time
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'half')
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(),
                          front=ScriptedFront([(False, False, False)]),
                          client=LongClient())
    try:
        assistant._half_guard_until = time.monotonic() + 1
        assistant._half_guard_active = True
        assert assistant.submit_audio(np.full(3200, .1, np.float32),
                                      capture=True) is None
        assert assistant._active is None
        assert assistant.client.calls == []
        assert any(event['event'] == 'submit_discarded'
                   for event in assistant.diagnostics.recent())
    finally:
        assistant.close()


def test_verified_full_duplex_survives_double_talk_then_rechecks():
    class EchoFront(ScriptedFront):
        def __init__(self):
            super().__init__([(False, False, False)])
            self.metrics = {}

        def echo_metrics(self):
            return dict(self.metrics)

    front = EchoFront()
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(), front=front,
                          client=LongClient(), floor_mode='reversible')
    try:
        front.metrics = dict(erle_db=22.0, erle_samples=16, far_rms=.02,
                             residual_level=.001, residual_ratio=.05,
                             echo_score=.9, aec=True, aec_error=None,
                             full_duplex_reliable=True)
        assistant._check_duplex_reliability()
        assert assistant.duplex_mode == 'full'
        assert assistant._duplex_verified is True
        # User speech lowers ERLE and raises the residual. The verified
        # playback has to stay full duplex so the floor can still judge it.
        front.metrics = dict(erle_db=12.0, erle_samples=20, far_rms=.02,
                             residual_level=.04, residual_ratio=.8,
                             echo_score=.3, aec=True, aec_error=None,
                             full_duplex_reliable=False)
        assistant._check_duplex_reliability()
        assert assistant.duplex_mode == 'full'
        front.metrics = dict(erle_db=12.0, far_rms=0.0, full_duplex_reliable=False,
                             aec=True, aec_error=None)
        assistant._check_duplex_reliability()
        assert assistant.duplex_mode == 'full'
        assert assistant._duplex_verified is False
        front.metrics = dict(erle_db=6.2, erle_samples=16, far_rms=.02,
                             residual_level=.02, residual_ratio=.6,
                             echo_score=.4, aec=True, aec_error=None,
                             full_duplex_reliable=False)
        assistant._check_duplex_reliability()
        assert assistant.duplex_mode == 'half'
        assert 'low_erle' in assistant.duplex_warning
    finally:
        assistant.close()


def test_full_duplex_downgrades_before_capture_on_strict_erle_failure():
    class EchoFront(ScriptedFront):
        def echo_metrics(self):
            return dict(erle_db=20.0, erle_samples=20, far_rms=.02,
                        clean_rms=.02, residual_ratio=.5, echo_score=.7,
                        full_duplex_reliable=False)

    front = EchoFront([(False, False, False)])
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(), front=front,
                          client=LongClient(), floor_mode='deferred')
    try:
        assert assistant.duplex_mode == 'full'
        assistant._spawn(assistant._loop)
        assistant.mic.q.put(np.zeros(3200, np.float32))
        wait_for(lambda: assistant.duplex_mode == 'half')
        assert assistant.state()['duplex_mode'] == 'half'
        assert assistant.duplex_warning and 'ERLE' in assistant.duplex_warning
    finally:
        assistant.close()


def test_short_non_audible_sound_is_discarded_not_submitted():
    class WaitingClient:
        base = 'http://chat'

        def __init__(self):
            self.calls = []

        def health(self):
            return False

        def chat_turn(self, wav, turn, first, on_audio=None):
            self.calls.append(first)
            turn.cancel.wait(5)
            turn.done.set()

    front = ScriptedFront([(True, True, False), (False, False, True)])
    player, client = GainPlayer(), WaitingClient()
    assistant = make_assistant(front, player, client)
    try:
        job = assistant.submit_audio(np.ones(8000, np.float32) * .1)
        wait_for(lambda: assistant._active is job)
        # The reply is still thinking, so there is nothing to duck. A cough
        # shorter than the backchannel window must resume silently.
        assistant.mic.q.put(np.ones(3200, np.float32) * .05)
        wait_for(lambda: front.calls >= 1)
        assistant.mic.q.put(np.zeros(3200, np.float32))
        wait_for(lambda: front.calls >= 2)
        wait_for(lambda: assistant.floor.state == 'idle')
        assert len(client.calls) == 1
        assert not job.turn.cancel.is_set()
        assert assistant._active is job
    finally:
        assistant.close()


class _EvidenceFront(ScriptedFront):
    """Scripted front that also exposes post-onset speech evidence."""

    def __init__(self, events):
        super().__init__(events)
        self.onset_speech_ms = 0.0
        self.speech_evidence_ms = 0.0

    def update(self, audio):
        index = min(self.calls, len(self.events) - 1)
        event = self.events[index]
        result = super().update(audio)
        self.onset_speech_ms = event[5] if len(event) > 5 else 0.0
        self.speech_evidence_ms = event[6] if len(event) > 6 else 0.0
        return result


class _CommitEOT:
    first_query_ms = 1100
    min_commit_ms = 1100
    timeout_ms = 2000
    last_score = 0.9

    def reset(self):
        pass

    def due(self, silence_ms):
        return silence_ms >= 300

    def update(self, audio, silence_ms, speaking=False):
        return 'commit' if silence_ms >= 300 else None

    def snapshot(self):
        return dict(timeout_ms=self.timeout_ms)


def test_post_onset_evidence_discards_a_short_cough_with_pre_roll():
    from app import Job
    from client import Turn

    class WaitingClient:
        base = 'http://chat'

        def __init__(self):
            self.calls = []

        def health(self):
            return False

        def chat_turn(self, wav, turn, first, on_audio=None):
            self.calls.append(first)
            turn.cancel.wait(5)
            turn.done.set()

    # 250 ms of pre-roll, a 300 ms cough, then an EOT commit. The total clip
    # exceeds the 500 ms confirmation window, but post-onset evidence is 400 ms.
    events = [(False, False, False, False, 0)] * 13
    events.append((True, True, False, True, 0, 100.0, 20.0))
    events.append((True, False, False, True, 0, 0.0, 20.0))
    events.extend([(True, False, False, True, 0, 0.0, 20.0)] * 13)
    events.append((False, False, False, False, 300.0, 0.0, 0.0))
    front = _EvidenceFront(events)
    client = WaitingClient()
    assistant = Assistant(mic=FakeMic(), player=GainPlayer(), front=front,
                          client=client, floor_mode='reversible',
                          eot=_CommitEOT())
    assistant._spawn(assistant._loop)
    try:
        job = assistant.submit_audio(np.full(8000, .1, np.float32))
        wait_for(lambda: assistant._active is job)
        for index in range(len(events)):
            assistant.mic.q.put(np.full(320, .05 if index > 13 else 0.0,
                                        np.float32))
            wait_for(lambda index=index: front.calls >= index + 1)
        wait_for(lambda: assistant.floor.state == 'idle')
        assert client.calls == [True]
        assert assistant._active is job
        assert not job.turn.cancel.is_set()
    finally:
        assistant.close()


def test_cover_failure_cannot_suppress_the_cloud_answer(monkeypatch):
    import time

    monkeypatch.setenv('LOCALVOICE_COVER_PHRASE', 'One moment.')
    monkeypatch.setenv('LOCALVOICE_COVER_AFTER_MS', '10')

    class CoverFailClient(FakeClient):
        supports_cover_phrase = True

        def tts(self, text, turn, max_tokens=128, on_audio=None):
            if text.strip() == 'One moment.':
                raise OSError('cover voice unavailable')
            turn.audio_samples += 1440
            turn.ttft = .01
            on_audio(np.full(1440, .05, np.float32))
            turn.finish_reason = 'stop'
            turn.done.set()

    class SlowAgent:
        supports_input_modality = False
        search_enabled = False
        search_provider = None
        label = 'test'
        model = 'test'
        last_trace = {'tool_calls': [], 'checks': {'tool_calls_succeeded': True}}

        def respond(self, text, history, turn, on_search=None):
            time.sleep(.15)
            return 'The workshop is quiet.', []

    player = GainPlayer()
    assistant = Assistant(mic=FakeMic(), player=player,
                          front=ScriptedFront([(False, False, False)]),
                          client=CoverFailClient(), agent=SlowAgent(),
                          floor_mode='deferred')
    try:
        job = assistant.submit_text('Give me a status report.')
        wait_for(lambda: job.playback_closed.is_set() and assistant._active is None)
        assert job.turn.error is None
        assert job.played_samples > 0
        assert not assistant._pending_jobs
        assert assistant.state()['transcript'][-1].endswith('The workshop is quiet.')
        assert any(event['event'] == 'cover_error'
                   for event in assistant.diagnostics.recent())
    finally:
        assistant.close()


def test_stale_floor_action_cannot_touch_a_new_turn():
    from app import Job
    from floor import FloorAction

    player = GainPlayer()
    assistant = Assistant(mic=FakeMic(), player=player,
                          front=ScriptedFront([(False, False, False)]),
                          client=LongClient(), floor_mode='reversible')
    try:
        old, new = Job(id=1), Job(id=2)
        assistant._active = new
        applied = assistant._apply_floor(
            FloorAction(state='floor', duck=True, cancel=True), old, new.epoch)
        assert applied is False
        assert not new.turn.cancel.is_set()
        assert player.gains == []
        assert assistant._active is new
        # A stale epoch is rejected even when the object is still active.
        assert assistant._apply_floor(
            FloorAction(state='floor', cancel=True), new, new.epoch + 1) is False
        assert not new.turn.cancel.is_set()
    finally:
        assistant.close()
