"""Reversible floor control for speech during assistant playback.

The original app treats any confirmed speech onset as a floor take: it aborts
the reply, stops playback and resets the conversation. That is safe but it also
cancels on backchannels, coughs and residual echo. This policy separates the
cheap, reversible action (duck playback) from the expensive, irreversible one
(cancel the turn).

It is deliberately not a turn-completion detector. A mid-turn pause can still
commit a turn; that needs the separate end-of-turn work. The measured claim
here is narrower: a short vocalisation can be observed without destroying the
reply, while sustained speech still takes the floor.
"""
from collections import deque
from dataclasses import dataclass

IDLE = 'idle'
CANDIDATE = 'candidate'
FLOOR = 'floor'
BACKCHANNEL = 'backchannel'

HARD = 'hard'
REVERSIBLE = 'reversible'
MODES = (HARD, REVERSIBLE)

# Shipped defaults. The app already passes these values explicitly from its
# environment; keeping the module defaults identical means a bare
# FloorPolicy() tunes the same 450 ms backchannel / 500 ms confirmation
# behaviour instead of the older 250/300 test values.
DEFAULT_BACKCHANNEL_MS = 450.0
DEFAULT_FLOOR_CONFIRM_MS = 500.0
# A quiet gap longer than this ends the contiguous speech episode. Echo from
# intermittent playback must not accumulate into a floor take across a long
# reply. The rolling window bounds the rest: confirmation requires the
# requested evidence inside a single bounded interval, not over the whole turn.
DEFAULT_SPEECH_GAP_MS = 150.0
DEFAULT_EVIDENCE_WINDOW_MS = 750.0


@dataclass(frozen=True)
class FloorAction:
    """One policy decision. The app applies only the fields that are set."""

    state: str = IDLE
    duck: bool = False
    resume: bool = False
    cancel: bool = False
    promote: bool = False
    speech_ms: float = 0.0
    wall_ms: float = 0.0
    reason: str = ''


class FloorPolicy:
    """Decide whether observed speech during playback is a backchannel or a turn.

    ``hard`` preserves the original immediate cancellation. ``reversible``
    ducks on onset, then waits for either enough speech to commit or a short
    ending to classify as a backchannel. The policy only acts while an
    assistant turn is active; ordinary user turns are left to the app.
    """

    def __init__(self, mode=HARD, backchannel_max_ms=DEFAULT_BACKCHANNEL_MS,
                 floor_confirm_ms=DEFAULT_FLOOR_CONFIRM_MS, duck_gain=.25,
                 speech_gap_ms=DEFAULT_SPEECH_GAP_MS,
                 evidence_window_ms=None):
        if mode not in MODES:
            raise ValueError('Unknown floor mode: ' + str(mode))
        backchannel_max_ms = float(backchannel_max_ms)
        floor_confirm_ms = float(floor_confirm_ms)
        speech_gap_ms = float(speech_gap_ms)
        if backchannel_max_ms < 0:
            raise ValueError('backchannel_max_ms must be non-negative')
        if floor_confirm_ms <= 0:
            raise ValueError('floor_confirm_ms must be positive')
        if floor_confirm_ms < backchannel_max_ms:
            raise ValueError('floor confirmation must not precede backchannel cutoff')
        if speech_gap_ms <= 0:
            raise ValueError('speech_gap_ms must be positive')
        if evidence_window_ms is None:
            # Leave room for the confirmation duration plus a short pause so a
            # custom, longer confirmation window can still accumulate.
            evidence_window_ms = max(DEFAULT_EVIDENCE_WINDOW_MS,
                                     floor_confirm_ms + 250.0)
        evidence_window_ms = float(evidence_window_ms)
        if evidence_window_ms < floor_confirm_ms:
            raise ValueError('evidence window must contain the confirmation duration')
        self.mode = mode
        self.backchannel_max_ms = backchannel_max_ms
        self.floor_confirm_ms = floor_confirm_ms
        self.speech_gap_ms = speech_gap_ms
        self.evidence_window_ms = evidence_window_ms
        self.duck_gain = max(0.0, min(1.0, float(duck_gain)))
        self.reset()

    def reset(self):
        self.state = IDLE
        self._t0 = None
        self._last = None
        self._events = deque()
        self._speech_s = 0.0
        self._recent_speech_s = 0.0
        self._recent_speech_at = None
        self.reason = ''

    def _begin(self, now, cancel, reason, speech_s=0.0, duck=True):
        self._t0 = self._last = float(now)
        # Count speech evidence already inside the confirmation window. The
        # callback fires after several hot frames, not at the first sample.
        self._events.clear()
        self._speech_s = 0.0
        self._recent_speech_s = 0.0
        self._recent_speech_at = None
        self._add_evidence(now, speech_s)
        self.reason = reason
        if cancel:
            self.state = FLOOR
            return FloorAction(state=FLOOR, cancel=True,
                               speech_ms=self._speech_ms(), reason=reason)
        self.state = CANDIDATE
        return FloorAction(state=CANDIDATE, duck=duck, reason=reason)

    def _remember_expired_episode(self):
        """Keep a bounded memory of the episode an endpoint decision closes.

        The live deque is cleared after ``speech_gap_ms`` of quiet so it cannot
        accumulate. A frontend endpoint arrives after its own end-silence
        window, though, and still needs to know how much speech preceded it.
        The memory is only readable inside ``evidence_window_ms`` of the last
        speech frame; beyond that it is stale and discarded.
        """
        if self._events and self._speech_s > 0:
            self._recent_speech_s = float(self._speech_s)
            self._recent_speech_at = float(self._events[-1][0])

    def _endpoint_speech_ms(self, now):
        """Speech evidence for an endpoint, bounded to the recent window."""
        if self._speech_s > 0:
            return self._speech_ms()
        if (self._recent_speech_at is not None
                and (float(now) - self._recent_speech_at) * 1000.0
                <= self.evidence_window_ms):
            return max(0.0, self._recent_speech_s * 1000.0)
        return 0.0

    def _clear_recent_episode(self):
        self._recent_speech_s = 0.0
        self._recent_speech_at = None

    def _add_evidence(self, now, duration_s):
        """Append speech evidence, ending the episode after a quiet gap.

        ``_speech_s`` used to be a plain cumulative counter, so 100 ms of echo
        every few hundred milliseconds could eventually cross the confirmation
        threshold even though no contiguous utterance existed. Evidence now
        lives in a bounded deque: a gap longer than ``speech_gap_ms`` clears the
        episode, and events older than ``evidence_window_ms`` are dropped.
        A zero-evidence block still advances the episode clock: otherwise a
        silent gap would leave stale speech from before the gap visible to a
        later ``ended`` decision.
        """
        duration_s = max(0.0, float(duration_s))
        now = float(now)
        if (self._events
                and (now - self._events[-1][0]) * 1000.0 > self.speech_gap_ms):
            self._remember_expired_episode()
            self._events.clear()
            self._speech_s = 0.0
        if duration_s <= 0:
            return
        cutoff = now - self.evidence_window_ms / 1000.0
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()
        self._events.append((now, duration_s))
        self._speech_s = sum(duration for _, duration in self._events)

    def _elapsed_ms(self, now):
        return max(0.0, (float(now) - self._t0) * 1000.0)

    def _speech_ms(self):
        return max(0.0, self._speech_s * 1000.0)

    def update(self, now, speaking, started=False, ended=False, rms=0.0,
               assistant_active=True, audible=True, block_s=0.02, onset_ms=None,
               evidence_ms=None):
        """Consume one audio block and return the action to apply.

        ``now`` is a monotonic clock in seconds. ``ended`` is the frontend's
        silence endpoint, not a model judgement. ``audible`` is False while the
        assistant is still thinking or has already stopped, where ducking has
        no meaning and the safe action is the original cancellation.
        """
        now = float(now)
        speaking = bool(speaking)

        if not assistant_active:
            if self.state == CANDIDATE:
                # The reply ended while the user was still making a sound.
                # A short vocalisation is a backchannel, not a command; only
                # sustained speech is promoted into an ordinary user turn.
                speech_ms = self._endpoint_speech_ms(now)
                wall_ms = self._elapsed_ms(now)
                self.state = IDLE
                self._clear_recent_episode()
                if speech_ms < self.backchannel_max_ms:
                    self.reason = 'backchannel'
                    return FloorAction(state=BACKCHANNEL, resume=True,
                                       speech_ms=speech_ms, wall_ms=wall_ms,
                                       reason='backchannel')
                return FloorAction(state=IDLE, promote=True,
                                   speech_ms=speech_ms, wall_ms=wall_ms,
                                   reason='assistant-ended')
            self.state = IDLE
            self._clear_recent_episode()
            return FloorAction(state=IDLE)

        if started and self.state in (IDLE, BACKCHANNEL):
            initial = block_s if onset_ms is None else max(0.0, float(onset_ms)) / 1000.0
            if evidence_ms is not None:
                initial += max(0.0, float(evidence_ms)) / 1000.0
            if initial <= 0 and speaking:
                initial = block_s
            if self.mode == HARD:
                return self._begin(now, True, 'hard', initial)
            if not audible:
                # There is no playback to duck, so this is not a barge-in yet.
                # Do not cancel on the first VAD onset: residual echo, a breath
                # or a cough before playback starts must not destroy the reply.
                # Capture normally and let the app submit a real user turn; a
                # sustained vocalisation can still take the floor below.
                return self._begin(now, False, 'not-audible', initial, duck=False)
            if evidence_ms is not None and initial * 1000 >= self.floor_confirm_ms:
                self._begin(now, True, 'sustained-speech', initial)
                return FloorAction(state=FLOOR, cancel=True, reason=self.reason,
                                   speech_ms=self._speech_ms())
            return self._begin(now, False, 'duck', initial)

        if self.state != CANDIDATE:
            return FloorAction(state=self.state)

        if evidence_ms is not None:
            evidence_s = max(0.0, float(evidence_ms)) / 1000.0
            self._add_evidence(now, evidence_s)
            speaking = evidence_s > 0
        else:
            # Feed quiet blocks through the same expiry path so callers that
            # count whole blocks, rather than frontend speech evidence, cannot
            # keep a stale episode alive across a long silence.
            self._add_evidence(now, max(0.0, float(block_s)) if speaking else 0.0)
        self._last = now
        wall_ms = self._elapsed_ms(now)
        speech_ms = self._speech_ms()

        if speaking and speech_ms >= self.floor_confirm_ms:
            self.state = FLOOR
            self.reason = 'sustained-speech'
            return FloorAction(state=FLOOR, cancel=True, speech_ms=speech_ms,
                               wall_ms=wall_ms, reason=self.reason)

        if ended:
            # The endpoint may arrive after the 150 ms continuity gap has
            # cleared the live deque. Use only the bounded recent-episode
            # memory, never speech from a long-expired episode.
            speech_ms = self._endpoint_speech_ms(now)
            self._clear_recent_episode()
            if speech_ms < self.backchannel_max_ms:
                self.state = IDLE
                self.reason = 'backchannel'
                return FloorAction(state=BACKCHANNEL, resume=True,
                                   speech_ms=speech_ms, wall_ms=wall_ms,
                                   reason=self.reason)
            self.state = FLOOR
            self.reason = 'ended-speech'
            return FloorAction(state=FLOOR, cancel=True, speech_ms=speech_ms,
                               wall_ms=wall_ms, reason=self.reason)

        return FloorAction(state=CANDIDATE, speech_ms=speech_ms,
                           wall_ms=wall_ms, reason=self.reason)

    def snapshot(self):
        return dict(mode=self.mode, state=self.state,
                    speech_ms=round(self._speech_ms(), 1),
                    wall_ms=round(self._elapsed_ms(self._last), 1) if self._last is not None else 0.0,
                    backchannel_max_ms=self.backchannel_max_ms,
                    floor_confirm_ms=self.floor_confirm_ms,
                    speech_gap_ms=self.speech_gap_ms,
                    evidence_window_ms=self.evidence_window_ms,
                    reason=self.reason)
