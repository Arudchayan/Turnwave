"""Turn execution, speech submission, and playback loop for Assistant."""
import queue
import sys
import time

import numpy as np

from client import Turn, wav16k_bytes
from turn_job import Job, _JarvisUnavailable


def _app():
    return sys.modules.get('app')


def _wav16k_bytes(audio):
    mod = _app()
    fn = getattr(mod, 'wav16k_bytes', wav16k_bytes) if mod is not None else wav16k_bytes
    return fn(audio)


def _turn_cls():
    mod = _app()
    return getattr(mod, 'Turn', Turn) if mod is not None else Turn


def _job_cls():
    mod = _app()
    return getattr(mod, 'Job', Job) if mod is not None else Job


def _jarvis_unavailable_cls():
    mod = _app()
    return getattr(mod, '_JarvisUnavailable', _JarvisUnavailable) if mod is not None else _JarvisUnavailable


def _time():
    mod = _app()
    return getattr(mod, 'time', time) if mod is not None else time


def _np():
    mod = _app()
    return getattr(mod, 'np', np) if mod is not None else np


class AssistantExecutionMixin:
    """Methods for turn execution, audio/text submission, and the playback loop."""

    def _acquire_generation(self, turn, timeout=20.0):
        """Wait until the previous model call has finished.

        Playback can release its lock before a cancelled generation returns.
        The next turn must not start a second full generation on the same GPU.
        """
        lock = getattr(self, '_generation_lock', None)
        if lock is None:
            return True
        clock = _time()
        deadline = clock.monotonic() + float(timeout)
        while not turn.cancel.is_set():
            if lock.acquire(blocking=False):
                return True
            if clock.monotonic() >= deadline:
                return False
            clock.sleep(0.05)
        return False

    def _release_generation(self):
        lock = getattr(self, '_generation_lock', None)
        if lock is None:
            return
        try:
            lock.release()
        except RuntimeError:
            return

    def _say(self, text):
        with self._lock:
            self._next_id += 1
            self._messages.append({'id': self._next_id, 'text': text})
            self._messages = self._messages[-40:]
            self.transcript_revision += 1
            return self._next_id

    def _replace(self, message_id, text):
        with self._lock:
            for message in self._messages:
                if message['id'] == message_id:
                    message['text'] = text
                    self.transcript_revision += 1
                    return True
            return False

    def submit_audio(self, audio, capture=False):
        wav = _wav16k_bytes(audio)
        with self._lock:
            # The capture loop marks its own submissions. A direct API caller
            # is an explicit (possibly scripted) turn, but a capture-path
            # submission during the guard would be speaker echo.
            capture = bool(capture or getattr(self, '_capture_submission', False))
            if capture and self._half_duplex_active():
                self.diagnostics.event(
                    'submit_discarded', reason='half-duplex guard',
                    capture=True, input_s=round(len(audio) / 16000, 3))
                return None
            self._require_recording_open()
            self.interrupt('new turn', announce=False, arm_guard=False)
            self.error = None
            self._job_id += 1
            recovery = self._local_recovery_wav if not self.agent and self.first else b''
            recovery_reply = self._local_recovery_reply if recovery else ''
            self._local_recovery_wav = b''
            self._local_recovery_reply = ''
            job_cls = _job_cls()
            job = job_cls(epoch=self._epoch, first=self.first, wav=wav, recovery_wav=recovery,
                          recovery_reply=recovery_reply, id=self._job_id)
            if self.agent:
                self._agent_sources = []
                self._agent_notes = []
                self._agent_search_warning = None
            self._pending_jobs[job.id] = job
            if self.session_archive is not None:
                self._archive_pending.add(job.id)
            self.diagnostics.event('turn_submit', turn_id=job.id, first=job.first, input_s=round(len(audio)/16000, 3))
            job.user_id = self._say('user: [%.1fs voice]' % (len(audio) / 16000))
            job.reply_id = self._say('')
            self._active = job
            self.status = 'thinking'
            self.heard_at = _time().time()
            self.last_turn_submit_at = self.heard_at
            self.gen_start = self.first_audio_at = None
            self._spawn(self._run_job, job)
            return job

    def submit_text(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            raise ValueError('Prompt text must be 1 to 2000 characters')
        clean_text = text.strip()
        with self._lock:
            self._require_recording_open()
            self.interrupt('text prompt', announce=False, arm_guard=False)
            self.error = None
            self._job_id += 1
            recovery = self._local_recovery_wav if not self.agent and self.first else b''
            recovery_reply = self._local_recovery_reply if recovery else ''
            self._local_recovery_wav = b''
            self._local_recovery_reply = ''
            job_cls = _job_cls()
            job = job_cls(epoch=self._epoch, first=self.first, wav=b'', id=self._job_id,
                          agent_input=clean_text, recovery_wav=recovery, recovery_reply=recovery_reply)
            if self.agent:
                self._agent_sources = []
                self._agent_notes = []
                self._agent_search_warning = None
            self._pending_jobs[job.id] = job
            if self.session_archive is not None:
                self._archive_pending.add(job.id)
            self.diagnostics.event('turn_submit', turn_id=job.id, first=job.first, input_s=0.0, text_prompt=True)
            job.user_id = self._say('user: ' + clean_text)
            job.reply_id = self._say('')
            self._active = job
            self.status = 'thinking'
            self.heard_at = _time().time()
            self.last_turn_submit_at = self.heard_at
            self.gen_start = self.first_audio_at = None
            self._spawn(self._run_job, job)
            return job

    def _run_job(self, job):
        turn = job.turn
        if self.session_archive is not None:
            try:
                job.archive = self.session_archive.begin_turn(job.id, job.wav, job.first, test=job.test)
            except Exception as exc:
                self._archive_faults.add(job.id)
                self.archive_error = 'Recording could not be started: ' + str(exc)
                self.diagnostics.event('archive_error', turn_id=job.id, error=str(exc))
        turn.request_observer = None if self.agent and not job.test else lambda payload: self._archive_call(job, 'record_request', payload)
        def produce():
            held = False
            try:
                held = self._acquire_generation(turn)
                if not held:
                    if not turn.cancel.is_set():
                        turn.error = (
                            'The voice model is still busy. '
                            'I will not start a second reply on top of playback.')
                    return
                self._thermal_backoff()
                if self.variant_config is not None:
                    with self._lock:
                        variant, expected_id = self._voice_variant, self._voice_model_id
                    if variant is None or expected_id is None:
                        raise RuntimeError('Select and verify a local voice model before starting a turn.')
                    try:
                        actual_id = self.variant_config.verify(variant)
                        if actual_id != expected_id:
                            raise ValueError('The voice server reported a different model identifier')
                    except ValueError as exc:
                        with self._lock:
                            self._voice_model_id = None
                            self._voice_variant_error = str(exc)
                        raise RuntimeError('Voice model verification failed: ' + str(exc)) from exc
                    if turn.cancel.is_set():
                        return
                with self._lock:
                    if self._active is job:
                        self.gen_start = _time().time()
                def receive(audio):
                    self._archive_call(job, 'write_audio', audio)
                    # Backpressure instead of dropping speech. Cancellation
                    # wakes the producer even when the queue is full.
                    for offset in range(0, len(audio), 1440):
                        while not turn.cancel.is_set():
                            try:
                                job.chunks.put(audio[offset:offset + 1440], timeout=.05)
                                break
                            except queue.Full:
                                continue
                if job.test:
                    if (self._jarvis_tools_active()
                            and self._jarvis_engine in ('piper', 'kokoro')):
                        with self._lock:
                            if self._active is job:
                                self._agent_phase = 'voicing'
                        audio = _np().asarray(
                            self.jarvis.speaker_check(cancel=turn.cancel),
                            dtype=_np().float32).ravel()
                        if turn.cancel.is_set():
                            return
                        if len(audio):
                            if turn.ttft is None:
                                turn.ttft = 0.0
                            turn.audio_samples += len(audio)
                            receive(audio)
                            if not turn.cancel.is_set():
                                turn.finish_reason = 'stop'
                            turn.done.set()
                        else:
                            raise RuntimeError('Speech synthesis returned no audio.')
                    else:
                        self.client.tts('Speaker check. One, two, three.', turn, on_audio=receive)
                elif self.agent:
                    self._set_voice_roles(
                        self._agent_thinker_label(),
                        'LFM3 speaks. This model thinks.')
                    if job.agent_input:
                        text = job.agent_input
                        job.asr_s = 0.0
                    else:
                        with self._lock:
                            if self._active is job:
                                self._agent_phase = 'transcribing'
                        # ASR and TTS are serialized on the same local context.
                        # Both reset it, while cloud history is maintained separately.
                        asr_t0 = _time().perf_counter()
                        asr_result = getattr(self.client, 'asr_result', None)
                        try:
                            if callable(asr_result):
                                result = asr_result(job.wav, turn=turn)
                                text = (result.get('text') or '').strip()
                                turn.asr_ok = bool(result.get('asr_ok',
                                                              result.get('ok')))
                                if not result.get('ok') or not text:
                                    turn.text_parts.clear()
                                    if turn.cancel.is_set():
                                        return
                                    self._speak_agent_asr_failure(
                                        job, turn, receive,
                                        reason=str(result.get('reason') or 'quality'),
                                        message=str(result.get('message') or ''))
                                    return
                            else:
                                text = self.client.asr_text(job.wav, turn=turn)
                                turn.asr_ok = True
                        except Exception as exc:
                            job.asr_s = round(_time().perf_counter() - asr_t0, 3)
                            turn.asr_ok = False
                            turn.text_parts.clear()
                            if turn.cancel.is_set():
                                return
                            self._speak_agent_asr_failure(
                                job, turn, receive,
                                reason=getattr(exc, 'reason', 'transport'),
                                message=str(exc))
                            return
                        else:
                            job.asr_s = round(_time().perf_counter() - asr_t0, 3)
                            # ASR uses the turn for cancellation, but its partial
                            # text must never appear as an assistant reply.
                            turn.text_parts.clear()
                    if not isinstance(text, str) or not text.strip():
                        if self._speak_agent_asr_failure(
                                job, turn, receive, reason='too_short'):
                            return
                        raise RuntimeError('No speech was transcribed. Please try again.')
                    with self._lock:
                        if turn.cancel.is_set() or self._active is not job:
                            return
                        text = text.strip()
                        job.agent_input = text
                        history = list(self._agent_history)
                        self._replace(job.user_id, 'user: ' + text)
                        self._agent_phase = 'thinking'
                    self.diagnostics.event('agent_asr', turn_id=job.id, duration_s=job.asr_s,
                                           text_chars=len(text.strip()), empty=not bool(text.strip()))
                    turn.done.clear()
                    turn.first_event = turn.first_text = turn.ttft = None
                    turn.finish_reason = None
                    def searching(active):
                        with self._lock:
                            if self._active is job:
                                self._agent_phase = 'searching' if active else 'thinking'
                    agent_t0 = _time().perf_counter()
                    cover_timer = None
                    cover_turn = None
                    if self.cover_phrase and getattr(self.client, 'supports_cover_phrase', False):
                        turn_cls = _turn_cls()
                        cover_turn = turn_cls()
                        cover_timer = self._start_cover_timer(
                            self.cover_after_s, self._speak_cover, job, cover_turn)
                    try:
                        if getattr(self.agent, 'supports_input_modality', False):
                            result = self.agent.respond(text, history, turn, on_search=searching,
                                                        input_modality='voice' if job.wav else 'text')
                        else:
                            result = self.agent.respond(text, history, turn, on_search=searching)
                    finally:
                        job.agent_s = round(_time().perf_counter() - agent_t0, 3)
                        self._stop_cover_timer(cover_timer)
                        if cover_turn is not None:
                            cover_turn.cancel.set()
                        job.agent_trace = getattr(self.agent, 'last_trace', None)
                        with self._lock:
                            if self._active is job:
                                trace = job.agent_trace or {}
                                self._agent_search_warning = '; '.join(
                                    warning for warning in (trace.get('search_warning'), trace.get('response_warning'))
                                    if warning) or None
                    if result is None or turn.cancel.is_set():
                        return
                    answer, job.sources = result
                    job.sources = self._safe_agent_sources(job.sources)
                    notes = list((job.agent_trace or {}).get('expert_notes') or [])
                    tools_called = [tc.get('tool') for tc in (job.agent_trace or {}).get('tool_calls', [])]
                    self.diagnostics.event('agent_turn', turn_id=job.id, duration_s=job.agent_s,
                                           provider=getattr(self.agent, 'label', None),
                                           model=getattr(self.agent, 'model', None),
                                           tools_called=tools_called,
                                           sources_count=len(job.sources),
                                           reply_chars=len(answer))
                    with self._lock:
                        if self._active is job:
                            self._agent_phase = 'voicing'
                            if job.sources:
                                self._agent_sources = list(job.sources)
                            if notes:
                                self._agent_notes = notes
                    turn.text_parts.append(answer)
                    turn.request_observer = lambda payload: self._archive_call(job, 'record_request', payload)
                    self._wait_cover(job)
                    self._speak_answer(answer, turn, receive)
                    if not turn.error and not turn.cancel.is_set() and not turn.audio_samples:
                        turn.error = 'Speech synthesis returned no audio.'
                    elif not turn.error and not turn.cancel.is_set() and turn.truncated:
                        turn.error = 'Speech synthesis reached its length limit; the spoken reply may be incomplete.'
                elif self._jarvis_tools_active():
                    try:
                        self._run_jarvis(job, turn, receive)
                    except _jarvis_unavailable_cls() as exc:
                        # Warmup failed (or was never usable) after the turn
                        # chose the JARVIS route. Fall back to the normal LFM
                        # path instead of turning the reply into an error.
                        self.diagnostics.event('jarvis_fallback', turn_id=job.id,
                                               error=str(exc))
                        self._run_local_turn(job, turn, receive)
                else:
                    self._run_local_turn(job, turn, receive)
            except Exception as exc:
                if not turn.cancel.is_set():
                    turn.error = str(exc)
            finally:
                if held:
                    self._release_generation()
                self.diagnostics.event('generation_end', turn_id=job.id, cancelled=turn.cancel.is_set(), error=turn.error, finish_reason=turn.finish_reason, text_chars=len(turn.text), audio_s=round(turn.audio_samples/24000, 3), first_audio_s=turn.ttft, first_text_s=turn.first_text, first_event_s=turn.first_event, request_queue_s=turn.queue_s, headers_s=turn.headers_s)
                self._archive_call(job, 'finish_generation', turn)
                self._close_job_half(job, generation=True)
                job.produced.set()
                self._release_idle_model_slot()
        def chunks():
            while not turn.cancel.is_set():
                try:
                    yield job.chunks.get(timeout=.02)
                except queue.Empty:
                    if job.produced.is_set():
                        # The producer may have queued its last audio after
                        # get() timed out but before setting produced. Once
                        # produced is set no further chunks can arrive, so
                        # drain that boundary chunk before declaring EOF.
                        try:
                            final_audio = job.chunks.get_nowait()
                        except queue.Empty:
                            return
                        yield final_audio
        def on_start():
            with self._lock:
                if self._active is job:
                    self.first_audio_at = _time().time()
                    job.first_play_at = _time().perf_counter()
                    job.stream_open_ms = round(
                        max(0.0, job.first_play_at - job.play_t0) * 1000, 2)
                    self.last_play_s = round(job.first_play_at-job.t0, 3)
                    # Playback start is the authority for the half-duplex
                    # guard: the deadline is stored, not inferred by polling.
                    self._arm_half_guard()
                    self.diagnostics.event(
                        'playback_start', turn_id=job.id,
                        submit_to_play_s=round(job.first_play_at-job.t0, 3),
                        output_latency_s=getattr(self.player, 'stats', {}).get('latency_s'),
                        prebuffer_ms=job.prebuffer_ms,
                        queue_fill_ms=job.queue_fill_ms,
                        stream_open_ms=job.stream_open_ms,
                        half_guard_tail_ms=self.echo_tail_ms)
                    input_latency = getattr(self.mic, 'latency_s', None)
                    output_latency = getattr(self.player, 'stats', {}).get('latency_s')
                    if input_latency is not None and output_latency is not None and hasattr(self.front, 'set_delay'):
                        self.front.set_delay(round((input_latency + output_latency) * 1000))
                    self._server_ok = True
                    self.status = 'speaking'
        def on_play(audio):
            # Serialize reference delivery with interrupt/reset clearing.
            # A callback that began before cancellation must not queue a
            # stale reference after the new turn has cleared playback.
            with self._lock:
                if self._active is job and not turn.cancel.is_set():
                    self.front.push_far(audio, rate=24000)
        def on_written(audio):
            # The blocking write may finish while cancellation arrives. Count
            # accepted samples even then; exclude writes that raised an error.
            with self._lock:
                job.played_samples += len(audio)
                if turn.cancel.is_set():
                    # A successful device write can return after interrupt()
                    # observed zero samples. The playback lock still keeps
                    # the next turn behind this callback. Preserve the draft
                    # as possibly unheard, provided the epoch is still valid.
                    self._remember_agent_reply(job, interrupted=True)
        with self._play_lock:
            if turn.cancel.is_set():
                self._archive_call(job, 'finish_generation', turn)
                self._archive_call(job, 'finish_playback', 0, True, error=turn.error)
                self._close_job_half(job, generation=True)
                self._close_job_half(job)
                job.produced.set()
                turn.done.set()
                self.last_playback_end_at = _time().time()
                with self._lock:
                    self._record_jarvis_history(job, turn)
                if job.epoch == self._epoch:
                    self._replace(job.reply_id, 'assistant: [interrupted]')
                self._release_idle_model_slot()
                return
            request = None
            play_t0 = _time().perf_counter()
            job.play_t0 = play_t0
            previous_prebuffer = getattr(self.player, 'prebuffer_ms', 0)
            try:
                request = self._spawn(produce)
                prebuffer_ms = self._playback_prebuffer_ms()
                job.prebuffer_ms = prebuffer_ms
                def timed_chunks():
                    first = True
                    for piece in chunks():
                        if first:
                            job.queue_fill_ms = round(
                                max(0.0, _time().perf_counter() - play_t0) * 1000, 2)
                            first = False
                        yield piece
                # Only cover-capable producers need the app-side cushion: a
                # cover queued after playback starts must flush immediately.
                # Other paths keep the player's normal streaming prebuffer so
                # a short first chunk cannot stall behind an unfilled cushion.
                cover_stream = bool(self.cover_phrase
                                    and (self.agent is not None
                                         or self._jarvis_tools_active()))
                if cover_stream:
                    self.player.prebuffer_ms = 0
                    audio_chunks = self._prebuffered_chunks(
                        timed_chunks(), round(24000 * prebuffer_ms / 1000),
                        flush=job.cover_queued)
                else:
                    self.player.prebuffer_ms = prebuffer_ms
                    audio_chunks = timed_chunks()
                self.player.play_chunks(audio_chunks, cancel=turn.cancel,
                                        on_start=on_start, on_play=on_play,
                                        on_written=on_written)
            except Exception as exc:
                turn.error = 'Playback failed: ' + str(exc)
                turn.abort()
            finally:
                self.player.prebuffer_ms = previous_prebuffer
                # No blocking join needed for audio to stop; the client lock
                # keeps the next request behind the closing response.
                if request is not None:
                    request.join(timeout=.2)
                elif not job.produced.is_set():
                    # The producer thread could not start, so nothing will
                    # close the generation half. Close both halves here.
                    self._archive_call(job, 'finish_generation', turn)
                    self._archive_call(job, 'finish_playback', 0, True,
                                       error=turn.error)
                    self._close_job_half(job, generation=True)
                    self._close_job_half(job)
                    job.produced.set()
                    turn.done.set()
                pb_stats = getattr(self.player, 'stats', {}) or {}
                self._note_playback_health(pb_stats)
                echo = self._echo_metrics()
                job.echo_metrics = echo
                self._check_duplex_reliability(echo)
                self.last_playback_end_at = _time().time()
                if job.played_samples > 0:
                    # Any audible output is a guard boundary, even when the
                    # stream fails partway: the device may still emit a tail.
                    self._arm_half_guard()
                elif turn.error is not None:
                    # Nothing reached the device, so there is no acoustic tail.
                    self._half_guard_until = 0.0
                    self._half_guard_active = False
                self.diagnostics.event('playback_end', turn_id=job.id, cancelled=turn.cancel.is_set(), error=turn.error, played_s=round(job.played_samples/24000, 3), duration_s=round(_time().perf_counter()-job.t0, 3), playback=pb_stats, echo=echo, tts=self._tts_diagnostics(), prebuffer_ms=job.prebuffer_ms, queue_fill_ms=job.queue_fill_ms, stream_open_ms=job.stream_open_ms, cover_samples=job.cover_samples, half_guard_tail_ms=self.echo_tail_ms)
                self._archive_call(job, 'finish_playback', job.played_samples, turn.cancel.is_set(), error=turn.error, cover_played_samples=min(job.cover_samples, job.played_samples))
                self._close_job_half(job)
                with self._lock:
                    if self.agent and not job.test and self._active is job and turn.error:
                        self._remember_agent_input(job)
                    if (self.agent and not job.test and job.epoch == self._epoch
                            and job.played_samples > 0 and not turn.error):
                        self._remember_agent_reply(job, interrupted=turn.cancel.is_set())
                    self._record_jarvis_history(job, turn)
                    if job.epoch == self._epoch:
                        text = (turn.text.strip() if not self.agent or job.test
                                or job.agent_input or job.clarification else '')
                        # A playback failure also aborts generation. That
                        # transport cancellation is not a user interruption.
                        suffix = ((' [reply incomplete]' if text else '') if turn.error else
                                  ' [interrupted]' if turn.cancel.is_set() else
                                  ' [reply reached length limit]' if turn.truncated else
                                  '')
                        self._replace(job.reply_id, 'assistant: ' + (text or turn.error or ('[speaker check complete]' if job.test and job.played_samples else '[voice reply]' if job.played_samples else '[no reply]')) + suffix)
                        if text and job.sources:
                            self._attach_sources(job.reply_id, job.sources)
                    if self._active is job:
                        self._agent_phase = None
                        if self._barge is not None and self._barge.get('job') is job:
                            candidate = self._drop_barge()
                            self.diagnostics.event(
                                'barge_restore', turn_id=job.id, duck_level=1.0,
                                reason='playback ended',
                                barge_played_s=round(candidate.get('played_s', 0), 3))
                        self._discard_reply_capture()
                        self._active = None
                        self.first = self._next_context_first(turn, job)
                        self.error = turn.error
                        self.last_ttft = round(turn.ttft, 3) if turn.ttft is not None else None
                        self.last_audio_s = round(job.played_samples / 24000, 2)
                        self.last_turn_s = round(_time().perf_counter() - job.t0, 2)
                        self.turns += int(not job.test)
                        if self.first_audio_at and self.heard_at:
                            self._latencies.append(self.first_audio_at - self.heard_at)
                        if self.status != 'recording':
                            self.status = 'listening'
                        self.front.clear_playback()
                self._release_idle_model_slot()
                pb_stats = getattr(self.player, 'stats', {}) or {}
                agent_checks = (job.agent_trace or {}).get('checks') or {}
                checks = self._turn_checks(job, pb_stats, agent_checks)
                self.diagnostics.event('turn_checks', turn_id=job.id,
                                       all_passed=checks['all_passed'],
                                       checks=checks, echo=job.echo_metrics)
                self._record_trace(job, checks)
                if self.asr_client is not None and job.wav and not self.agent:
                    try:
                        self._asr_q.put_nowait((job.user_id, job.wav))
                    except queue.Full:
                        pass
