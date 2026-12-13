"""Duplex audio processing and continuous listening loop for Assistant."""
import collections
import os
import queue
import sys
import threading
import time

import numpy as np

from audio_io import Mic, Player, audio_thread
from client import Turn, wav16k_bytes
from duplex import DuplexFrontend
from floor import FloorPolicy
from turn_job import Job


def _app():
    return sys.modules.get('app')


def _mic_cls():
    mod = _app()
    return getattr(mod, 'Mic', Mic) if mod is not None else Mic


def _player_cls():
    mod = _app()
    return getattr(mod, 'Player', Player) if mod is not None else Player


def _audio_thread():
    mod = _app()
    return getattr(mod, 'audio_thread', audio_thread) if mod is not None else audio_thread


def _wav16k_bytes(audio):
    mod = _app()
    fn = getattr(mod, 'wav16k_bytes', wav16k_bytes) if mod is not None else wav16k_bytes
    return fn(audio)


def _duplex_frontend_cls():
    mod = _app()
    return getattr(mod, 'DuplexFrontend', DuplexFrontend) if mod is not None else DuplexFrontend


def _floor_policy_cls():
    mod = _app()
    return getattr(mod, 'FloorPolicy', FloorPolicy) if mod is not None else FloorPolicy


def _turn_cls():
    mod = _app()
    return getattr(mod, 'Turn', Turn) if mod is not None else Turn


def _job_cls():
    mod = _app()
    return getattr(mod, 'Job', Job) if mod is not None else Job


def _sleep(seconds):
    mod = _app()
    if mod is not None and hasattr(mod, 'time'):
        return getattr(mod.time, 'sleep', time.sleep)(seconds)
    return time.sleep(seconds)


class AssistantDuplexMixin:
    """Methods for duplex audio listening, AEC/VAD gating, and floor policy."""

    @staticmethod
    def _parse_duplex_mode():
        raw = os.getenv('LOCALVOICE_DUPLEX', '').strip().lower()
        if not raw:
            alias = os.getenv('LOCALVOICE_FULL_DUPLEX', '').strip().lower()
            raw = 'full' if alias in ('1', 'true', 'yes', 'on') else 'half'
        if raw in ('half', 'half-duplex', 'halfduplex', '0', 'off', 'false', 'no'):
            return 'half'
        if raw in ('full', 'full-duplex', 'fullduplex', '1', 'on', 'true', 'yes'):
            return 'full'
        raise ValueError('LOCALVOICE_DUPLEX must be half or full')

    def _asr_worker(self):
        while not self._stop.is_set():
            try:
                message_id, wav = self._asr_q.get(timeout=.1)
            except queue.Empty:
                continue
            turn = _turn_cls()()
            with self._lock:
                if self._closing or self._stop.is_set():
                    return
                self._asr_turn = turn
            try:
                raw_text = self.asr_client.asr_text(wav, turn=turn)
                text = " ".join(str(raw_text or "").split()).strip()
                drop_fn = getattr(self, "_turn_drop", None) or getattr(self, "_turn_Drop", None)
                is_dropped = drop_fn(turn) if callable(drop_fn) else False
                if text and not self._stop.is_set() and not is_dropped:
                    note_fn = getattr(self.client, "note_user_transcript", None)
                    if callable(note_fn):
                        note_fn(text)
                    self._replace(message_id, 'user: ' + text)
            except Exception as exc:
                if not turn.cancel.is_set():
                    self.warning = 'Transcription unavailable: ' + str(exc)
            finally:
                with self._lock:
                    if self._asr_turn is turn:
                        self._asr_turn = None

    def _discard_half_capture(self, reason):
        """Invalidate queued/in-flight blocks at a guard boundary."""
        try:
            self.mic.drain()
        except Exception as exc:
            self.diagnostics.event('half_guard_drain_error', reason=reason,
                                   error=str(exc))
        self._capture_reset.set()

    def _arm_half_guard(self, tail_ms=None):
        """Store the half-duplex deadline at a real playback boundary."""
        if self.duplex_mode != 'half':
            return
        tail = self.echo_tail_ms if tail_ms is None else max(0, int(tail_ms))
        now = time.monotonic()
        self._half_guard_until = max(self._half_guard_until,
                                     now + tail / 1000.0)
        entered = not self._half_guard_active
        self._half_guard_active = True
        if entered:
            self._discard_half_capture('guard entry')

    def _half_duplex_active(self):
        """Return the stored speaker guard state.

        The deadline is armed by playback start/end, stop, interrupt and
        reset. Polling can extend it while the device is definitely writing,
        but it is not the authority that creates a guard.
        """
        if self.duplex_mode != 'half':
            return False
        now = time.monotonic()
        if bool(getattr(self.player, 'playing', False)):
            self._half_guard_until = max(self._half_guard_until,
                                         now + self.echo_tail_ms / 1000)
            if not self._half_guard_active:
                self._half_guard_active = True
                self._discard_half_capture('guard entry')
            return True
        active = now < self._half_guard_until
        if not active and self._half_guard_active:
            self._half_guard_active = False
            # Tail audio must never leak into the next user capture.
            self._discard_half_capture('guard exit')
            clear_tail = getattr(self.front, 'clear_tail', None)
            if callable(clear_tail):
                try:
                    clear_tail()
                except Exception as exc:
                    self.diagnostics.event('duplex_tail_clear_error',
                                           error=str(exc))
        return active

    def _duplex_guard_snapshot(self):
        if self.duplex_mode != 'half':
            return False
        return bool(bool(getattr(self.player, 'playing', False))
                    or time.monotonic() < self._half_guard_until)

    def _reset_duplex_state(self):
        """Discard every partial capture decision at a speaker boundary."""
        with self._lock:
            if self._barge is not None:
                candidate = self._drop_barge()
                job = candidate.get('job')
                self.diagnostics.event(
                    'barge_restore',
                    turn_id=job.id if job is not None else None,
                    duck_level=1.0, reason='half-duplex guard',
                    barge_played_s=round(candidate.get('played_s', 0), 3))
            self.front.reset()
            self.floor.reset()
            if self.eot is not None:
                self.eot.reset()
            if self.status == 'recording':
                self.status = 'speaking' if self._active is not None else 'listening'

    def _reset_audio_front(self, reason='device'):
        """Reset AEC/VAD state after the input endpoint changes."""
        hook = getattr(self.front, 'reset_aec', None)
        if not callable(hook):
            hook = getattr(self.front, 'reset_for_device', None)
        try:
            if callable(hook):
                hook()
            else:
                self.front.reset()
        except Exception as exc:
            self.diagnostics.event('front_reset_error', reason=reason, error=str(exc))
        self.floor.reset()
        if self.eot is not None:
            self.eot.reset()
        # A microphone/device change must not shorten the speaker tail. Only
        # an actual elapsed deadline or a new playback boundary changes it.
        self._capture_reset.set()
        self.diagnostics.event('front_reset', reason=reason)

    def _apply_floor(self, action, job=None, epoch=None):
        """Apply a floor decision atomically against the turn that earned it."""
        with self._lock:
            active = self._active
            if job is not None and active is not job:
                return False
            if epoch is not None and epoch != self._epoch:
                return False
            if action.cancel and active is None:
                return False
            if action.duck and active is None:
                return False
            target = active if job is None else job
            turn_id = target.id if target is not None else None
            if action.duck:
                if hasattr(self.player, 'set_gain'):
                    self.player.set_gain(self.floor.duck_gain, 30)
                self.diagnostics.event('floor_duck', turn_id=turn_id, state=action.state,
                                       reason=action.reason,
                                       speech_ms=round(action.speech_ms, 1))
            if action.resume:
                if hasattr(self.player, 'set_gain'):
                    self.player.set_gain(1.0, 100)
                self.diagnostics.event('floor_resume', turn_id=turn_id, state=action.state,
                                       reason=action.reason,
                                       speech_ms=round(action.speech_ms, 1))
            if action.cancel:
                self.diagnostics.event('floor_commit', turn_id=turn_id, state=action.state,
                                       reason=action.reason,
                                       speech_ms=round(action.speech_ms, 1),
                                       wall_ms=round(action.wall_ms, 1))
                self.interrupt('barge-in')
            if action.promote:
                self.diagnostics.event('floor_promote', turn_id=turn_id, state=action.state,
                                       reason=action.reason)
            return True

    def _capture_sample_cap(self):
        """20 s while cool, shorter while warm or hot, none while capture is paused."""
        budget = getattr(self, 'capture_budget_s', None)
        seconds = 20.0
        if callable(budget):
            try:
                seconds = float(budget())
            except (TypeError, ValueError):
                seconds = 20.0
        if seconds <= 0:
            return 0
        return int(seconds * 16000)

    def _note_thermal_capture(self, action):
        if getattr(self, '_thermal_capture_action', None) == action:
            return
        self._thermal_capture_action = action
        if action == 'allow':
            return
        event = getattr(getattr(self, 'diagnostics', None), 'event', None)
        if callable(event):
            zone = self._thermal_zone() if hasattr(self, '_thermal_zone') else None
            event('thermal_capture', action=action, zone=zone)

    def _capture_allowed(self):
        action = 'allow'
        thermal = getattr(self, 'capture_thermal_action', None)
        if callable(thermal):
            try:
                action = thermal()
            except Exception:
                action = 'allow'
        if action not in ('allow', 'downgrade', 'pause'):
            action = 'allow'
        self._note_thermal_capture(action)
        if action == 'pause':
            return False
        busy = bool(getattr(self.player, 'playing', False) or self._active is not None)
        if action == 'downgrade' and busy:
            return False
        return (self.mic_on and not self._capture_reset.is_set()
                and not self._half_duplex_active()
                and (self.floor_mode != 'manual' or self._active is None))

    def _discard_reply_capture(self):
        if self.floor_mode == 'manual':
            # Invalidate queued blocks and callbacks that started before the
            # reply ended. The capture loop resets its VAD on the next block.
            self._capture_reset.set()
            self.mic.drain()

    def _loop(self):
        if self._use_floor_policy:
            return self._loop_floor()
        return self._loop_legacy()

    def _loop_legacy(self):
        pre = collections.deque()
        rec = []
        rec_samples = 0
        recording = False
        half_guard = False
        while not self._stop.is_set():
            if self.duplex_mode == 'full':
                self._check_duplex_reliability()
            self._apply_device_requests()
            capture_queue = self.mic.q
            read = getattr(capture_queue, 'get_with_generation', None)
            try:
                if read is None:
                    generation, block = None, capture_queue.get(timeout=.05)
                else:
                    generation, block = read(timeout=.05)
            except queue.Empty:
                continue
            with self._lock:
                # Reset/mute may happen after dequeue, or while a callback is
                # still preparing this block. Keep the first genuinely fresh
                # block even when reset happened during a blocking read.
                if (capture_queue is not self.mic.q
                        or generation is not None and generation != capture_queue.generation):
                    continue
                self._last_capture_at = time.monotonic()
                guard = self._half_duplex_active()
                if guard != half_guard:
                    self._reset_duplex_state()
                    pre.clear()
                    rec = []
                    rec_samples = 0
                    recording = False
                    half_guard = guard
                if guard:
                    continue
                if self._capture_reset.is_set():
                    self._capture_reset.clear()
                    pre.clear()
                    rec = []
                    rec_samples = 0
                    recording = False
                    self.front.reset()
                    if self.status == 'recording':
                        self.status = ('speaking' if self.first_audio_at else 'thinking') if self._active else 'listening'
                    candidate = self._drop_barge()
                    if candidate is not None:
                        job = candidate.get('job')
                        self.diagnostics.event(
                            'barge_restore', turn_id=job.id if job is not None else None,
                            duck_level=1.0, reason='capture reset',
                            barge_played_s=round(candidate.get('played_s', 0), 3))
                if not self._capture_allowed():
                    continue
            try:
                speaking, started, ended, clean = self.front.update(block)
                self._front_warning = getattr(self.front, 'aec_error', None)
            except Exception as exc:
                with self._lock:
                    # Reset/mute can invalidate this block while detection is
                    # running, just as they can invalidate a detected onset.
                    if not self._capture_allowed():
                        continue
                    self.error = 'Speech detection failed: ' + str(exc)
                    self.status = 'error'
                self._stop.wait(.1)
                continue
            if self._suppress_full_duplex_calibration():
                speaking = started = ended = False
            if not len(clean):
                continue
            if not recording:
                pre.append(clean)
                # Retain speech before confirmation without delaying onset.
                while len(pre) > 1 and sum(map(len, pre)) > self.pre_roll_samples:
                    pre.popleft()
                if started:
                    with self._lock:
                        if not self._capture_allowed():
                            continue
                        self.last_speech_start_at = time.time()
                        self.diagnostics.event('speech_start', state=self.status, raw_rms=round(float(np.sqrt(np.mean(block ** 2))), 5), clean_rms=round(float(np.sqrt(np.mean(clean ** 2))), 5), vad_probability=getattr(self.front, 'probability', None), echo_score=getattr(self.front, 'echo_score', None))
                        job = self._active
                        if job is not None:
                            playing = bool(getattr(self.player, 'playing', False))
                            # Wait for the submit gate before cancelling an in-flight turn.
                            # A cough, breath, or echo false positive must not destroy a reply
                            # whether it is already speaking or still thinking.
                            self._barge = dict(job=job, at=time.time(),
                                               played_s=job.played_samples / 24000)
                            duck = .2 if (playing or job.played_samples > 0) else 1.0
                            if duck < 1.0:
                                self.player.set_gain(duck)
                            self.diagnostics.event(
                                'barge_candidate', turn_id=job.id,
                                duck_level=duck,
                                barge_played_s=round(job.played_samples / 24000, 3))
                        recording = True
                        rec = list(pre)
                        rec_samples = sum(map(len, rec))
                        self.status = 'recording'
            else:
                rec.append(clean)
                rec_samples += len(clean)
            if recording and (ended or rec_samples >= self._capture_sample_cap()):
                audio = np.concatenate(rec)
                self.diagnostics.event('speech_end', seconds=round(len(audio) / 16000, 3), rms=round(float(np.sqrt(np.mean(audio ** 2))), 5), capped=not ended, end_silence_ms=getattr(self.front, 'end_chunks', 0) * 32, pre_roll_ms=self.pre_roll_ms)
                recording = False
                rec = []
                rec_samples = 0
                pre.clear()
                self.front.reset()
                if len(audio) >= 3200 and float(np.sqrt(np.mean(audio ** 2))) >= .006:
                    # Mute/reset may arrive while the frontend processes this
                    # block. Do not submit a stale automatic turn after mute.
                    with self._lock:
                        if self._capture_allowed():
                            self._confirm_barge()
                            self._submit_capture_audio(audio)
                        else:
                            # Mute/reset during endpointing: discard the stale
                            # turn and make sure playback is not left ducked.
                            self._drop_barge()
                else:
                    with self._lock:
                        candidate = self._drop_barge()
                        if candidate is not None:
                            job = candidate.get('job')
                            self.diagnostics.event(
                                'barge_restore', turn_id=job.id if job is not None else None,
                                duck_level=1.0, reason='short utterance',
                                barge_played_s=round(candidate.get('played_s', 0), 3))
                            self.status = (('speaking' if getattr(self.player, 'playing', False) or self.first_audio_at else 'thinking')
                                           if job is self._active else 'listening')
                        elif self._capture_allowed():
                            self.status = 'listening'

    def _loop_floor(self):
        pre = collections.deque()
        rec = []
        rec_samples = 0
        recording = False
        candidate = False
        candidate_reason = ''
        half_guard = False
        while not self._stop.is_set():
            if self.duplex_mode == 'full':
                self._check_duplex_reliability()
            self._apply_device_requests()
            capture_queue = self.mic.q
            read = getattr(capture_queue, 'get_with_generation', None)
            try:
                if read is None:
                    generation, block = None, capture_queue.get(timeout=.05)
                else:
                    generation, block = read(timeout=.05)
            except queue.Empty:
                continue
            with self._lock:
                # Reset/mute may happen after dequeue, or while a callback is
                # still preparing this block. Keep the first genuinely fresh
                # block even when reset happened during a blocking read.
                if (capture_queue is not self.mic.q
                        or generation is not None and generation != capture_queue.generation):
                    continue
                self._last_capture_at = time.monotonic()
                guard = self._half_duplex_active()
                if guard != half_guard:
                    self._reset_duplex_state()
                    pre.clear()
                    rec = []
                    rec_samples = 0
                    recording = False
                    candidate = False
                    candidate_reason = ''
                    half_guard = guard
                if guard:
                    continue
                if self._capture_reset.is_set():
                    self._capture_reset.clear()
                    pre.clear()
                    rec = []
                    rec_samples = 0
                    recording = False
                    candidate = False
                    self.front.reset()
                    self.floor.reset()
                    if self.eot is not None:
                        self.eot.reset()
                    if self.status == 'recording':
                        self.status = ('speaking' if self.first_audio_at else 'thinking') if self._active else 'listening'
                if not self._capture_allowed():
                    continue
            try:
                speaking, started, ended, clean = self.front.update(block)
                self._front_warning = getattr(self.front, 'aec_error', None)
            except Exception as exc:
                with self._lock:
                    # Reset/mute can invalidate this block while detection is
                    # running, just as they can invalidate a detected onset.
                    if not self._capture_allowed():
                        continue
                    self.error = 'Speech detection failed: ' + str(exc)
                    self.status = 'error'
                self._stop.wait(.1)
                continue
            if self._suppress_full_duplex_calibration():
                speaking = started = ended = False
            if not len(clean):
                continue
            with self._lock:
                # Mute/reset may arrive while the frontend is processing this
                # block. Do not let a stale onset duck, cancel or submit.
                if not self._capture_allowed():
                    continue
            rms = float(np.sqrt(np.mean(clean ** 2)))
            if not recording and started and rms < self.min_capture_rms:
                # A room tail or electronic noise below the speech floor is
                # not a user turn. This applies before and after playback so
                # low-level residue cannot create a phantom clarification.
                now = time.monotonic()
                if now - getattr(self, '_last_low_level_event', 0.0) > 5.0:
                    self._last_low_level_event = now
                    self.diagnostics.event(
                        'speech_rejected', reason='low_level',
                        rms=round(rms, 4), floor=self.min_capture_rms)
                # The frontend already reported an onset. Clear both the
                # segment and the floor state so a slightly louder
                # continuation is a fresh onset, not a continuation of a
                # rejected turn.
                try:
                    self.front.reset()
                except Exception:
                    pass
                try:
                    self.floor.reset()
                except Exception:
                    pass
                pre.clear()
                continue
            eot_commit = False
            if self.eot is not None and recording:
                if getattr(self.front, 'hot', False):
                    self.eot.reset()
                elif not ended:
                    quiet_ms = getattr(self.front, 'quiet_ms', 0)
                    decision = None
                    try:
                        due = getattr(self.eot, 'due', None)
                        if due is None or due(quiet_ms):
                            decision = self.eot.update(
                                np.concatenate(rec) if rec else clean, quiet_ms)
                    except Exception as exc:
                        self.eot_error = 'End-of-turn detection failed: ' + str(exc)
                        self.eot = None
                        if hasattr(self.front, 'end_chunks'):
                            # Keep the documented first-query floor after a
                            # scorer fault; 480 ms would cut normal pauses.
                            self.front.end_chunks = max(
                                1, round(1.12 * 1000 / 32))
                        decision = None
                    if decision == 'commit':
                        eot_commit = True
            # `speaking` is the frontend's segment state and stays true through
            # the silence endpoint. The policy needs this block's speech
            # evidence, not the segment state, or trailing silence would count
            # as speech and turn every backchannel into a floor take.
            policy_speaking = bool(getattr(self.front, 'hot', speaking))
            with self._lock:
                active_job = self._active
                active_epoch = self._epoch
            action = self.floor.update(
                now=time.perf_counter(), speaking=policy_speaking, started=started,
                # A completion commit is an early endpoint. The floor's
                # backchannel cutoff has to see it, or a short overlap is
                # submitted and cancels the reply.
                ended=bool(ended or eot_commit), rms=rms,
                assistant_active=active_job is not None,
                audible=bool(getattr(self.player, 'playing', False)),
                block_s=len(clean) / 16000,
                onset_ms=getattr(self.front, 'onset_speech_ms', None),
                evidence_ms=getattr(self.front, 'speech_evidence_ms', None))
            if not recording:
                pre.append(clean)
                # Retain speech before confirmation without delaying onset.
                while len(pre) > 1 and sum(map(len, pre)) > self.pre_roll_samples:
                    pre.popleft()
                if started:
                    with self._lock:
                        if not self._capture_allowed():
                            continue
                        applied = self._apply_floor(action, active_job, active_epoch)
                        if not applied:
                            # Reset or a newer turn invalidated this decision.
                            self.front.reset()
                            self.floor.reset()
                            continue
                        self.last_speech_start_at = time.time()
                        self.diagnostics.event('speech_start', state=self.status, raw_rms=round(float(np.sqrt(np.mean(block ** 2))), 5), clean_rms=round(rms, 5), vad_probability=getattr(self.front, 'probability', None), echo_score=getattr(self.front, 'echo_score', None))
                        recording = True
                        rec = list(pre)
                        rec_samples = sum(map(len, rec))
                        candidate = bool(active_job is not None
                                         and (action.duck or action.cancel
                                              or action.reason == 'not-audible'))
                        candidate_reason = action.reason if candidate else ''
                        if action.cancel:
                            self.status = 'recording'
                        elif candidate:
                            # The reply is still audible but ducked. Keep the
                            # candidate private until the policy commits or
                            # classifies it as a backchannel.
                            self.status = 'speaking'
                        else:
                            self.status = 'recording'
            else:
                rec.append(clean)
                rec_samples += len(clean)
                with self._lock:
                    if not self._capture_allowed():
                        continue
                applied = self._apply_floor(action, active_job, active_epoch)
                if not applied:
                    recording = False
                    candidate = False
                    candidate_reason = ''
                    rec = []
                    rec_samples = 0
                    pre.clear()
                    self.front.reset()
                    self.floor.reset()
                    continue
                if candidate and action.resume:
                    # Short vocalisation: discard the candidate and let the
                    # existing reply continue. No context reset, no submit.
                    recording = False
                    candidate = False
                    candidate_reason = ''
                    rec = []
                    rec_samples = 0
                    pre.clear()
                    with self._lock:
                        self.status = ('speaking' if self._active is not None
                                       else 'listening')
                    continue
                if candidate and action.cancel:
                    candidate = False
                    candidate_reason = ''
                    self.status = 'recording'
                elif candidate and action.promote:
                    candidate = False
                    candidate_reason = ''
                    self.status = 'recording'
            if recording and (ended or eot_commit or rec_samples >= self._capture_sample_cap()):
                audio = np.concatenate(rec)
                self.diagnostics.event('speech_end', seconds=round(len(audio) / 16000, 3), rms=round(float(np.sqrt(np.mean(audio ** 2))), 5), capped=not ended, eot_commit=eot_commit, eot_score=getattr(self.eot, 'last_score', None) if self.eot is not None else None)
                recording = False
                discard_candidate = (candidate and candidate_reason == 'not-audible'
                                     and not action.cancel
                                     and float(getattr(action, 'speech_ms', 0) or 0)
                                     < self.floor.floor_confirm_ms)
                candidate = False
                candidate_reason = ''
                rec = []
                rec_samples = 0
                pre.clear()
                self.front.reset()
                self.floor.reset()
                if self.eot is not None:
                    self.eot.reset()
                if discard_candidate:
                    # A short cough or backchannel heard while the assistant
                    # is not audible must not become a user turn.
                    with self._lock:
                        self._drop_barge()
                        if self._capture_allowed():
                            self.status = ('speaking' if self._active is not None
                                           else 'listening')
                elif len(audio) >= 3200 and float(np.sqrt(np.mean(audio ** 2))) >= .006:
                    # Mute/reset may arrive while the frontend processes this
                    # block. Do not submit a stale automatic turn after mute.
                    with self._lock:
                        if self._capture_allowed():
                            self._submit_capture_audio(audio)
                else:
                    with self._lock:
                        if self._capture_allowed():
                            self.status = 'listening'

    def _submit_capture_audio(self, audio):
        """Mark an app-loop submission for the half-duplex guard check."""
        self._capture_submission = True
        try:
            return self.submit_audio(audio)
        finally:
            self._capture_submission = False

    def _drop_barge(self):
        """Restore full playback gain and forget the candidate. Caller holds lock."""
        candidate = self._barge
        self._barge = None
        if candidate is not None:
            self.player.set_gain(1.0)
        return candidate

    def _confirm_barge(self):
        """Announce a confirmed candidate before submit cancels the old reply."""
        candidate = self._barge
        self._barge = None
        if candidate is None:
            return
        job = candidate.get('job')
        if job is self._active:
            self.diagnostics.event(
                'barge_confirm', turn_id=job.id, duck_level=.2,
                barge_played_s=round(candidate.get('played_s', 0), 3))
