"""The pause control changes turn boundaries without interrupting live speech."""
import pathlib
import sys
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from duplex import DuplexFrontend
from eot import CompletionPolicy
from app import Assistant, Handler
from test_realtime import FakeMic, FakePlayer, FakeClient, wait_for


def frontend():
    front = DuplexFrontend(aec=False, holdoff_s=0)
    # Deterministic voice probabilities isolate endpoint timing from the VAD model.
    front._prob = lambda chunk: float(np.mean(np.abs(chunk)) > .02)
    return front


def boundaries(pause_ms):
    front = frontend()
    front.set_end_silence(pause_ms)
    audio = np.concatenate([np.full(16000, .1, np.float32),
                            np.zeros(10400, np.float32),
                            np.full(11200, .1, np.float32),
                            np.zeros(24000, np.float32)])
    events = []
    for offset in range(0, len(audio), 160):
        _, started, ended, _ = front.update(audio[offset:offset + 160])
        if started or ended:
            events.append(('start' if started else 'end', offset / 16000))
    return events


def test_longer_pause_preserves_a_650ms_gap_but_delays_endpoint():
    quick = boundaries(480)
    patient = boundaries(800)
    assert [kind for kind, _ in quick] == ['start', 'end', 'start', 'end']
    assert [kind for kind, _ in patient] == ['start', 'end']
    assert patient[-1][1] > quick[-1][1] + .25


def test_default_echo_tail_is_the_measured_300ms_not_the_long_profile():
    # The measured room tail is 300 ms. The 1.5 s profile remains an explicit
    # opt-in experiment; it must not become the default or delay turn onset.
    front = DuplexFrontend(aec=False)
    assert front.echo_tail_samples == 300 * 16
    assert front.echo_history_samples == 750 * 16
    long = DuplexFrontend(aec=False, echo_tail_ms=1500, echo_history_ms=1600)
    assert long.echo_tail_samples == 1500 * 16
    assert long.echo_history_samples == 1600 * 16


def test_eot_cap_can_span_the_echo_tail_without_changing_it():
    front = frontend()
    assert front.set_end_silence(2000) == 1984
    assert front.echo_tail_samples == 300 * 16
    assert front.end_chunks * 32 >= 600


def test_app_starts_balanced_and_still_accepts_explicit_quick(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_EOT_MODEL', 'off')
    app = Assistant(mic=FakeMic(), player=FakePlayer(), client=FakeClient())
    try:
        assert app.state()['end_silence_ms'] == 800
        assert app.set_end_silence(480) == 480
        assert app.state()['end_silence_ms'] == 480
    finally:
        app.close()


def test_app_defaults_to_smart_turn_endpoint(monkeypatch):
    monkeypatch.delenv('LOCALVOICE_EOT_MODEL', raising=False)
    monkeypatch.delenv('LOCALVOICE_EOT_FIRST_QUERY_MS', raising=False)
    monkeypatch.delenv('LOCALVOICE_EOT_MIN_COMMIT_MS', raising=False)
    app = Assistant(mic=FakeMic(), player=FakePlayer(), client=FakeClient())
    try:
        state = app.state()
        assert state['eot_enabled'] is True
        assert state['end_silence_ms'] == 1984
        assert state['context_limit'] == 8
        # The app receives the safe schedule without passing new constructor
        # arguments: past the 300 ms echo tail and the 560-980 ms pause band.
        assert state['eot']['first_query_ms'] == 1100
        assert state['eot']['min_commit_ms'] == 1100
    finally:
        app.close()


@pytest.mark.parametrize('value', [True, None, 0, 319, 2201, 800.0, '800'])
def test_invalid_pause_is_rejected(value):
    with pytest.raises(ValueError):
        frontend().set_end_silence(value)


def test_pause_cannot_change_in_middle_of_speech():
    front = frontend()
    for _ in range(20):
        front.update(np.full(160, .1, np.float32))
    assert front.speaking
    with pytest.raises(RuntimeError, match='Finish speaking'):
        front.set_end_silence(800)
    assert front.end_chunks * 32 == 480


def test_pause_api_updates_state_and_rejects_changes_during_capture():
    class FixedEOT:
        first_query_ms = 1100
        min_commit_ms = 1100
        timeout_ms = 2000
        last_score = None

        def reset(self):
            pass

        def snapshot(self):
            return dict(first_query_ms=self.first_query_ms,
                        min_commit_ms=self.min_commit_ms,
                        timeout_ms=self.timeout_ms)

    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=frontend(),
                    client=FakeClient(), eot=FixedEOT())
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.assistant = app
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f'http://127.0.0.1:{server.server_port}'
    def post(value):
        request = urllib.request.Request(base + '/api/pause', data=json.dumps(value).encode(),
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request) as response:
            return json.load(response)
    try:
        # 800 ms is below the EOT first-query/commit floor, so the effective
        # completion cap is clamped to the next 32 ms frontend frame (1120).
        assert post({'milliseconds': 800}) == {'ok': True, 'milliseconds': 1120}
        assert app.state()['end_silence_ms'] == 1120
        assert app.eot.timeout_ms == 1120
        app.status = 'recording'
        with pytest.raises(urllib.error.HTTPError) as error:
            post({'milliseconds': 1120})
        assert error.value.code == 409
        assert app.state()['end_silence_ms'] == 1120
        with pytest.raises(urllib.error.HTTPError) as error:
            post({'milliseconds': True})
        # Capture state is checked first; the setting remains unchanged.
        assert error.value.code == 409
        app.status = 'listening'
        with pytest.raises(urllib.error.HTTPError) as error:
            post({'milliseconds': True})
        assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        worker.join(1)
        app.close()


def test_eot_cap_is_never_below_its_first_query_or_commit_floor():
    class FixedEOT:
        first_query_ms = 1100
        min_commit_ms = 1200
        timeout_ms = 2000

        def reset(self):
            pass

        def snapshot(self):
            return dict(first_query_ms=self.first_query_ms,
                        min_commit_ms=self.min_commit_ms,
                        timeout_ms=self.timeout_ms)

    pause = frontend()
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=pause,
                    client=FakeClient(), eot=FixedEOT())
    try:
        assert app.set_end_silence(320) == 1216
        assert app.eot.timeout_ms == 1216
        assert pause.end_chunks * 32 == 1216
        assert app.set_end_silence(1500) == 1504
        assert app.eot.timeout_ms == 1504
        assert pause.end_chunks * 32 == 1504
        # 2200 is outside the effective [floor, 2000] pause contract.
        assert app.set_end_silence(2200) == 1984
        assert app.eot.timeout_ms == 1984
        assert pause.end_chunks * 32 == 1984
        assert app.state()['end_silence_ms'] == 1984
        # The UI's 2000 default snaps to the same 32 ms frame endpoint.
        assert app.set_end_silence(2000) == 1984
        assert app.eot.timeout_ms == 1984
        assert pause.end_chunks * 32 == 1984
    finally:
        app.close()


class _QuietFront:
    """Onset once, then a controllable silence clock; never endpoints itself."""

    level = .1
    aec_error = None
    probability = .9
    echo_score = 0.0

    def __init__(self):
        self.calls = 0
        self.hot = False
        self.speaking = False
        self.quiet_ms = 0.0
        self.onset_speech_ms = 0.0
        self.speech_evidence_ms = 0.0

    def warmup(self):
        pass

    def reset(self):
        self.hot = False
        self.speaking = False
        self.quiet_ms = 0.0

    def clear_playback(self):
        pass

    def set_end_silence(self, milliseconds):
        self.end_chunks = max(1, round(milliseconds / 32))
        return self.end_chunks * 32

    def push_far(self, audio, rate=16000):
        pass

    def update(self, audio):
        self.calls += 1
        block = np.asarray(audio, dtype=np.float32)
        if self.calls == 1:
            self.speaking = True
            self.hot = True
            self.onset_speech_ms = 100.0
            self.speech_evidence_ms = 20.0
            return True, True, False, block
        self.hot = False
        self.speaking = True
        self.speech_evidence_ms = 0.0
        self.quiet_ms += 10.0
        return True, False, False, block


class _CountingClient:
    base = 'http://chat'

    def __init__(self):
        self.calls = []

    def health(self):
        return False

    def chat_turn(self, wav, turn, first, on_audio=None):
        self.calls.append(first)
        turn.cancel.wait(5)
        turn.done.set()


class _CountingScorer:
    def score(self, audio):
        return 1.0


@pytest.mark.parametrize('pause_ms', [320, 800, 1099])
def test_real_completion_policy_clamps_short_pauses_to_the_1100ms_floor(monkeypatch, pause_ms):
    """The app-loop must not submit before the real EOT commit floor."""
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'full')
    monkeypatch.delenv('LOCALVOICE_ECHO_TAIL_MS', raising=False)
    front = _QuietFront()
    client = _CountingClient()
    policy = CompletionPolicy(_CountingScorer(), timeout_ms=2000)
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=front,
                    client=client, floor_mode='reversible', eot=policy)
    app._spawn(app._loop)
    try:
        # Every request below the first-query/min-commit floor is clamped to
        # the same effective frame endpoint used by the frontend.
        assert app.set_end_silence(pause_ms) == 1120
        assert policy.timeout_ms == 1120
        app.mic.q.put(np.full(160, .3, np.float32))
        wait_for(lambda: front.calls >= 1)
        for _ in range(109):
            app.mic.q.put(np.zeros(160, np.float32))
        wait_for(lambda: front.quiet_ms >= 1090)
        assert client.calls == []
        assert app._active is None
        app.mic.q.put(np.zeros(160, np.float32))
        wait_for(lambda: len(client.calls) == 1)
    finally:
        app.close()


def test_security_headers_are_present_on_app_responses():
    app = Assistant(mic=FakeMic(), player=FakePlayer(), front=frontend(),
                    client=FakeClient())
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.assistant = app
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{server.server_port}/api/state') as response:
            assert response.headers['Content-Security-Policy'] == "frame-ancestors 'none'"
            assert response.headers['X-Frame-Options'] == 'DENY'
            assert response.headers['X-Content-Type-Options'] == 'nosniff'
            assert response.headers['Referrer-Policy'] == 'no-referrer'
    finally:
        server.shutdown()
        server.server_close()
        worker.join(1)
        app.close()
