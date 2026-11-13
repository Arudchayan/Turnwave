"""Reversible floor decisions and the playback gain envelope they rely on."""
from pathlib import Path
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import audio_io
from audio_io import Player
from duplex import DuplexFrontend
from floor import (BACKCHANNEL, CANDIDATE, FLOOR, HARD, IDLE, REVERSIBLE,
                   FloorPolicy)


def frames(policy, count, *, t0=0.0, step=.02, speaking=True, ended=False,
           assistant_active=True, audible=True, block_s=.02):
    """Feed ``count`` blocks after an explicit onset and return the actions."""
    actions = [policy.update(t0, speaking=True, started=True,
                             assistant_active=assistant_active,
                             audible=audible, block_s=block_s)]
    now = t0
    for _ in range(count - 1):
        now += step
        actions.append(policy.update(now, speaking=speaking, ended=False,
                                     assistant_active=assistant_active,
                                     audible=audible, block_s=block_s))
    if ended:
        now += step
        actions.append(policy.update(now, speaking=False, ended=True,
                                     assistant_active=assistant_active,
                                     audible=audible, block_s=0.0))
    return actions


def test_floor_policy_defaults_match_the_shipped_windows():
    policy = FloorPolicy(mode=REVERSIBLE)
    assert policy.backchannel_max_ms == 450
    assert policy.floor_confirm_ms == 500
    snapshot = policy.snapshot()
    assert snapshot['backchannel_max_ms'] == 450
    assert snapshot['floor_confirm_ms'] == 500


def test_hard_mode_cancels_immediately_on_onset():
    policy = FloorPolicy(mode=HARD)
    action = policy.update(0.0, speaking=True, started=True,
                           assistant_active=True, audible=True)
    assert action.cancel and not action.duck
    assert action.state == FLOOR


def test_reversible_ducks_and_preserves_a_short_backchannel():
    policy = FloorPolicy(mode=REVERSIBLE, backchannel_max_ms=250,
                         floor_confirm_ms=300)
    actions = frames(policy, 10, ended=True)  # 200 ms, then silence
    assert actions[0].duck and not actions[0].cancel
    assert actions[0].state == CANDIDATE
    assert actions[-1].resume and not actions[-1].cancel
    assert actions[-1].state == BACKCHANNEL
    assert policy.state == IDLE


def test_reversible_commits_sustained_speech_before_endpoint():
    policy = FloorPolicy(mode=REVERSIBLE, backchannel_max_ms=250,
                         floor_confirm_ms=300)
    actions = frames(policy, 16)  # 320 ms of continuous speech
    assert any(action.cancel for action in actions)
    committed = next(action for action in actions if action.cancel)
    assert committed.reason == 'sustained-speech'
    assert committed.speech_ms >= 300
    assert policy.state == FLOOR


def test_reversible_commits_a_short_command_at_endpoint():
    policy = FloorPolicy(mode=REVERSIBLE, backchannel_max_ms=250,
                         floor_confirm_ms=300)
    actions = frames(policy, 13, ended=True)  # 260 ms, then silence
    assert not any(action.cancel for action in actions[:-1])
    assert actions[-1].cancel
    assert actions[-1].reason == 'ended-speech'


def test_reversible_does_not_cancel_on_onset_when_assistant_is_not_audible():
    # Regression: residual echo or a cough before the reply is audible used to
    # cancel on the first VAD onset with speech_ms=0. There is no playback to
    # duck, so the safe action is to capture and wait for evidence.
    policy = FloorPolicy(mode=REVERSIBLE)
    action = policy.update(0.0, speaking=True, started=True,
                           assistant_active=True, audible=False)
    assert not action.cancel and not action.duck
    assert action.state == CANDIDATE
    assert action.reason == 'not-audible'
    assert action.speech_ms == 0


def test_zero_evidence_non_audible_onset_resumes_without_cancelling():
    policy = FloorPolicy(mode=REVERSIBLE)
    onset = policy.update(0.0, speaking=True, started=True,
                          assistant_active=True, audible=False, block_s=0.0)
    assert not onset.cancel and not onset.duck
    assert onset.state == CANDIDATE and onset.speech_ms == 0
    ended = policy.update(0.05, speaking=False, ended=True,
                          assistant_active=True, audible=False, block_s=0.0)
    assert ended.resume and not ended.cancel and not ended.promote
    assert ended.state == BACKCHANNEL
    assert policy.state == IDLE


def test_reversible_short_sound_without_audible_reply_is_not_a_cancel():
    policy = FloorPolicy(mode=REVERSIBLE, backchannel_max_ms=250,
                         floor_confirm_ms=300)
    actions = frames(policy, 10, ended=True, audible=False)  # 200 ms
    assert not any(action.cancel for action in actions[:-1])
    assert actions[-1].resume and not actions[-1].cancel
    assert actions[-1].state == BACKCHANNEL


def test_reversible_sustained_sound_without_audible_reply_still_takes_floor():
    policy = FloorPolicy(mode=REVERSIBLE, backchannel_max_ms=250,
                         floor_confirm_ms=300)
    actions = frames(policy, 16, audible=False)  # 320 ms
    committed = next(action for action in actions if action.cancel)
    assert committed.reason == 'sustained-speech'
    assert committed.speech_ms >= 300
    assert policy.state == FLOOR


def intermittent_bursts(policy, *, speech_ms, gap_ms, cycles, step=.02, t0=0.0):
    """Feed repeated short hot bursts separated by quiet gaps."""
    actions = []
    now = t0
    speech_blocks = max(1, round(speech_ms / 1000 / step))
    gap_blocks = max(1, round(gap_ms / 1000 / step))
    for cycle in range(cycles):
        for index in range(speech_blocks):
            actions.append(policy.update(
                now, speaking=True, started=(cycle == 0 and index == 0),
                block_s=step))
            now += step
        for _ in range(gap_blocks):
            actions.append(policy.update(now, speaking=False, block_s=step))
            now += step
    return actions


def test_intermittent_echo_never_accumulates_into_a_floor_take():
    # Regression: 100 ms of hot echo every 300 ms used to add up past the
    # confirmation threshold over more than a second of an audible reply.
    policy = FloorPolicy(mode=REVERSIBLE)
    actions = intermittent_bursts(policy, speech_ms=100, gap_ms=200, cycles=8)
    assert not any(action.cancel for action in actions)
    assert policy.snapshot()['speech_ms'] <= 100
    assert policy.state == CANDIDATE


def test_short_bursts_below_the_density_window_do_not_commit():
    # Gaps just under the reset threshold still cannot borrow evidence from
    # beyond the bounded rolling window.
    policy = FloorPolicy(mode=REVERSIBLE)
    actions = intermittent_bursts(policy, speech_ms=100, gap_ms=100, cycles=10)
    assert not any(action.cancel for action in actions)


def test_zero_evidence_gap_expires_a_previous_speech_episode():
    # Regression: quiet blocks used to return before the gap check, so a
    # completed 320 ms episode stayed visible across two seconds of silence and
    # the eventual endpoint could cancel the reply as "ended-speech".
    policy = FloorPolicy(mode=REVERSIBLE, backchannel_max_ms=250,
                         floor_confirm_ms=500)
    policy.update(0.0, speaking=True, started=True, audible=False)
    now = 0.0
    for _ in range(15):  # 320 ms total evidence, below the 500 ms floor
        now += .02
        action = policy.update(now, speaking=True, evidence_ms=20)
        assert not action.cancel
    assert policy.snapshot()['speech_ms'] == pytest.approx(320)

    for _ in range(100):  # 2 s of zero-evidence blocks
        now += .02
        action = policy.update(now, speaking=False, evidence_ms=0)
        assert not action.cancel
    assert policy.snapshot()['speech_ms'] == 0

    ended = policy.update(now + .02, speaking=False, ended=True, evidence_ms=0)
    assert ended.resume and not ended.cancel
    assert ended.state == BACKCHANNEL
    assert ended.speech_ms == 0
    assert policy.state == IDLE


def test_real_continuous_stop_commits_inside_the_bounded_window():
    policy = FloorPolicy(mode=REVERSIBLE)
    actions = frames(policy, 40)  # 800 ms of uninterrupted speech
    committed = next(action for action in actions if action.cancel)
    assert committed.reason == 'sustained-speech'
    assert 500 <= committed.speech_ms <= 540
    assert policy.state == FLOOR


def test_assistant_finishing_promotes_sustained_speech_without_cancelling():
    # 400 ms is past the 250 ms backchannel cutoff but still below the 500 ms
    # floor confirmation, so the reply ends before the policy commits.
    policy = FloorPolicy(mode=REVERSIBLE, backchannel_max_ms=250,
                         floor_confirm_ms=500)
    actions = frames(policy, 21)  # 420 ms of continuous speech
    assert not any(action.cancel for action in actions)
    promoted = policy.update(1.0, speaking=True, assistant_active=False,
                             audible=False)
    assert promoted.promote and not promoted.cancel
    assert promoted.speech_ms >= 250
    assert policy.state == IDLE


def test_default_window_preserves_a_350ms_backchannel():
    policy = FloorPolicy(mode=REVERSIBLE)
    actions = frames(policy, 17)
    assert actions[0].duck
    assert not any(action.cancel for action in actions)
    resumed = policy.update(1.0, speaking=True, assistant_active=False,
                            audible=False)
    assert resumed.resume and not resumed.cancel and not resumed.promote
    assert resumed.speech_ms == pytest.approx(340)


def test_assistant_finishing_preserves_a_350ms_backchannel():
    # Regression: a 350 ms "mm-hmm" at the end of a reply is still under the
    # shipped 450 ms window. It must resume playback, never become a new turn.
    policy = FloorPolicy(mode=REVERSIBLE, backchannel_max_ms=450,
                         floor_confirm_ms=500)
    actions = frames(policy, 17)  # 340 ms, the measured 350 ms candidate
    assert actions[0].duck
    assert not any(action.cancel for action in actions)
    resumed = policy.update(1.0, speaking=True, assistant_active=False,
                            audible=False)
    assert resumed.resume and not resumed.cancel and not resumed.promote
    assert resumed.state == BACKCHANNEL
    assert policy.state == IDLE


def test_reset_discards_candidate_state():
    policy = FloorPolicy(mode=REVERSIBLE)
    policy.update(0.0, speaking=True, started=True,
                  assistant_active=True, audible=True)
    policy.reset()
    assert policy.state == IDLE
    assert policy.snapshot()['speech_ms'] == 0


def test_frontend_reports_speech_inside_the_confirmation_window():
    front = DuplexFrontend(aec=False, holdoff_s=0)
    front._prob = lambda chunk: 1.0
    started = False
    for _ in range(4):
        _, started, _, _ = front.update(np.ones(512, np.float32) * .1)
    assert started
    assert 96 <= front.onset_speech_ms <= 160


def test_real_frontend_and_policy_preserve_a_short_onset():
    front = DuplexFrontend(aec=False, holdoff_s=0)
    probability = [1.0]
    front._prob = lambda chunk: probability[0]
    policy = FloorPolicy(mode=REVERSIBLE)
    actions = []
    now = 0.0
    started = False
    for _ in range(6):  # four blocks confirm onset, two continue it
        speaking, started, ended, clean = front.update(np.ones(512, np.float32) * .1)
        now += len(clean) / 16000
        actions.append(policy.update(now, speaking=front.hot, started=started,
                                     ended=ended, block_s=len(clean) / 16000,
                                     onset_ms=getattr(front, 'onset_speech_ms', None),
                                     assistant_active=True, audible=True))
    probability[0] = 0.0
    for _ in range(20):
        speaking, started, ended, clean = front.update(np.zeros(512, np.float32))
        now += len(clean) / 16000
        actions.append(policy.update(now, speaking=front.hot, started=started,
                                     ended=ended, block_s=len(clean) / 16000,
                                     assistant_active=True, audible=True))
        if ended:
            break
    assert actions[0].duck or any(action.duck for action in actions)
    assert not any(action.cancel for action in actions)
    assert any(action.resume for action in actions)
    assert policy.state == IDLE


def test_invalid_policy_parameters_are_rejected():
    with pytest.raises(ValueError):
        FloorPolicy(mode='sometimes')
    with pytest.raises(ValueError):
        FloorPolicy(mode=REVERSIBLE, backchannel_max_ms=400,
                    floor_confirm_ms=300)
    with pytest.raises(ValueError):
        FloorPolicy(mode=REVERSIBLE, floor_confirm_ms=0)


def bare_player(rate=24000):
    player = Player.__new__(Player)
    player.rate = rate
    player.native_rate = rate
    player.native_channels = 1
    player._lock = threading.Lock()
    player._gain = 1.0
    player._gain_target = 1.0
    player._gain_step = 0.0
    return player


def test_gain_ramp_reaches_the_requested_level_without_a_step():
    player = bare_player()
    player.set_gain(.25, ramp_ms=20)  # 480 samples at 24 kHz
    rendered = player._render_gain(np.ones(480, np.float32))
    assert rendered[0] > .99
    assert rendered[-1] == pytest.approx(.25, abs=1e-6)
    assert player._render_gain(np.ones(480, np.float32))[-1] == pytest.approx(.25)


def test_gain_is_clamped_and_can_be_restored():
    player = bare_player()
    player.set_gain(2.0, ramp_ms=0)
    assert player._render_gain(np.ones(1, np.float32))[0] == pytest.approx(1.0)
    player.set_gain(-1.0, ramp_ms=0)
    assert player._render_gain(np.ones(1, np.float32))[0] == pytest.approx(0.0)
    player.set_gain(1.0, ramp_ms=0)
    assert player._render_gain(np.ones(1, np.float32))[0] == pytest.approx(1.0)


def test_playback_duck_is_applied_to_device_and_echo_reference(monkeypatch):
    written, references = [], []

    class Output:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def write(self, audio):
            written.append(audio.copy())

        def stop(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr('audio_io.sd.OutputStream', Output)
    player = Player()
    player.native_rate = 24000
    player.native_channels = 1

    def chunks():
        yield np.ones(480, np.float32)
        player.set_gain(.25, ramp_ms=20)
        yield np.ones(480, np.float32)

    player.play_chunks(chunks(), on_play=lambda audio: references.append(audio.copy()))
    assert written[0][0] == pytest.approx(1.0)
    assert written[1][-1] == pytest.approx(.25, abs=1e-6)
    np.testing.assert_allclose(np.concatenate(references), np.concatenate(written))


def fake_outputs(monkeypatch, streams, on_start=None):
    """Install a fake output stream that records its lifecycle."""
    class Output:
        latency = .04

        def __init__(self, **kwargs):
            self.started = self.stopped = self.aborted = self.closed = False
            self.writes = []
            streams.append(self)

        @property
        def active(self):
            return self.started and not (self.stopped or self.aborted or self.closed)

        def start(self):
            self.started = True
            if on_start is not None:
                on_start(self)

        def write(self, audio):
            self.writes.append(audio.copy())
            return False

        def stop(self):
            self.stopped = True

        def abort(self):
            self.aborted = True

        def close(self):
            self.closed = True

    monkeypatch.setattr('audio_io.sd.query_devices',
                        lambda *args: {'default_samplerate': 24000,
                                       'max_output_channels': 1})
    monkeypatch.setattr('audio_io.sd.OutputStream', Output)


def test_warmup_stream_is_reused_for_the_first_playback(monkeypatch):
    streams = []
    fake_outputs(monkeypatch, streams)
    player = Player(device=1)
    player.warmup()
    warm, = streams
    assert player._stream is warm

    player.play_chunks([np.ones(480, np.float32)])

    assert len(streams) == 1, 'an unchanged warm stream must be reused'
    assert warm.writes and warm.stopped and warm.closed
    assert player._stream is None and not player.playing
    player.close()  # idempotent after the playback already closed it.


def test_warmup_during_playback_open_is_not_leaked(monkeypatch):
    # warmup() runs on the startup thread while play_chunks() may already be
    # opening its device stream. Whichever stream loses must still be closed.
    streams, player_ref, warming = [], [], []

    def start(output):
        if not warming:
            warming.append(True)
            player_ref[0].warmup()

    fake_outputs(monkeypatch, streams, on_start=start)
    player = Player(device=1)
    player_ref.append(player)

    player.play_chunks([np.ones(480, np.float32)])

    playback, warm = streams
    assert warm.stopped and warm.closed
    assert playback.stopped and playback.closed
    assert player._stream is None and not player.playing


def test_warmup_after_stop_replaces_the_aborted_idle_stream(monkeypatch):
    streams = []
    fake_outputs(monkeypatch, streams)
    player = Player(device=1)
    player.warmup()
    warm, = streams

    player.stop()
    assert warm.aborted and not warm.closed

    player.warmup()
    assert warm.closed, 'the aborted handle must be released before reopening'
    assert len(streams) == 2 and player._stream is streams[1]


def test_close_is_thread_safe_and_idempotent_after_playback(monkeypatch):
    streams = []
    fake_outputs(monkeypatch, streams)
    player = Player(device=1)
    player.warmup()
    warm, = streams
    player.play_chunks([np.ones(480, np.float32)])
    player.close()
    player.close()
    assert warm.stopped and warm.closed
    assert player._stream is None and not player.playing
    assert player._gen >= 3


def test_refresh_device_defers_a_format_change_until_playback_finishes(monkeypatch):
    streams, release, reached = [], threading.Event(), threading.Event()
    formats = {1: (24000, 1), 2: (48000, 2)}

    class Output:
        latency = .04

        def __init__(self, **kwargs):
            self.rate = kwargs['samplerate']
            self.channels = kwargs['channels']
            self.device = kwargs['device']
            self.started = self.stopped = self.closed = False
            self.writes = []
            streams.append(self)

        @property
        def active(self):
            return self.started and not self.stopped and not self.closed

        def start(self):
            self.started = True

        def write(self, audio):
            self.writes.append(audio.copy())
            reached.set()
            assert release.wait(2)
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
    assert (player.native_rate, player.native_channels) == (24000, 1)
    worker = threading.Thread(target=lambda: player.play_chunks(
        [np.ones(480, np.float32), np.ones(480, np.float32)]))
    worker.start()
    try:
        assert reached.wait(2)
        assert player.playing
        assert player.refresh_device() is False, 'format change must be deferred'
        assert (player.native_rate, player.native_channels) == (24000, 1)
        first, = streams
        assert (first.rate, first.channels, first.device) == (24000, 1, 1)
        release.set()
        worker.join(2)
        assert not worker.is_alive()
        assert player._pending_device == 2
        assert (player.native_rate, player.native_channels) == (24000, 1)
        # The next playback/warmup applies the deferred endpoint before it
        # takes its own format snapshot.
        player.warmup()
        assert (player.native_rate, player.native_channels) == (48000, 2)
        assert first.closed
        assert len(streams) == 2
        assert (streams[1].rate, streams[1].channels, streams[1].device) == (48000, 2, 2)
        assert player._pending_device is None
    finally:
        release.set()
        worker.join(2)
        player.close()


def test_close_waits_for_a_blocked_device_write_without_deadlock(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    streams = []

    class Output:
        def __init__(self, **kwargs):
            self.stopped = self.closed = False
            streams.append(self)

        def start(self):
            pass

        def write(self, audio):
            entered.set()
            assert release.wait(2)
            return False

        def stop(self):
            self.stopped = True

        def abort(self):
            self.stopped = True

        def close(self):
            self.closed = True

    monkeypatch.setattr('audio_io.sd.OutputStream', Output)
    player = Player(device=1)
    worker = threading.Thread(target=lambda: player.play_chunks([np.ones(480, np.float32)]))
    worker.start()
    try:
        assert entered.wait(2)
        closer = threading.Thread(target=player.close)
        closer.start()
        closer.join(1)
        assert not closer.is_alive(), 'close must not deadlock on a writing playback'
        release.set()
        worker.join(2)
        assert not worker.is_alive()
        assert streams[0].stopped and streams[0].closed
        assert player._stream is None and not player.playing
    finally:
        release.set()
        worker.join(2)


@pytest.mark.parametrize('hot_frames, expected_reason', [
    (6, 'backchannel'), (7, 'backchannel'), (8, 'ended-speech'),
    (9, 'ended-speech'), (10, 'sustained-speech'),
])
@pytest.mark.parametrize('block_samples', [160, 320, 480, 640, 960])
def test_frame_evidence_is_independent_of_capture_block_size(hot_frames, expected_reason, block_samples):
    # The real frontend consumes 32 ms VAD frames, while capture delivers
    # blocks of another size. Use deterministic classifications to isolate
    # counting; these shapes are not labelled natural speech.
    front = DuplexFrontend(aec=False, holdoff_s=0)
    front._prob = lambda chunk: float(np.mean(chunk) > .5)
    # Explicit short windows isolate frame counting from the shipped 450/500
    # defaults, which would classify every case here as a backchannel.
    policy = FloorPolicy(mode=REVERSIBLE, backchannel_max_ms=250,
                         floor_confirm_ms=300)
    samples = np.concatenate((np.ones(512 * hot_frames, dtype=np.float32),
                              np.zeros(16000, dtype=np.float32)))
    for offset in range(0, len(samples), block_samples):
        _, started, ended, clean = front.update(samples[offset:offset + block_samples])
        action = policy.update(offset / 16000, speaking=front.hot, started=started,
                               ended=ended, onset_ms=front.onset_speech_ms,
                               evidence_ms=front.speech_evidence_ms,
                               block_s=len(clean) / 16000)
        if action.cancel or action.resume:
            break
    assert action.reason == expected_reason
    assert action.speech_ms == pytest.approx(hot_frames * 32)


def test_confirmation_inside_a_large_capture_block_commits_immediately():
    front = DuplexFrontend(aec=False, holdoff_s=0)
    front._prob = lambda chunk: 1.0
    policy = FloorPolicy(mode=REVERSIBLE, backchannel_max_ms=250,
                         floor_confirm_ms=300)
    _, started, ended, clean = front.update(np.ones(5120, dtype=np.float32))
    action = policy.update(0, speaking=front.hot, started=started, ended=ended,
                           onset_ms=front.onset_speech_ms,
                           evidence_ms=front.speech_evidence_ms,
                           block_s=len(clean) / 16000)
    assert action.cancel and action.reason == 'sustained-speech'
    assert action.speech_ms == pytest.approx(320)
