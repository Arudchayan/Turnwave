"""Turn lifecycle, cover speech, and conversation context management for Assistant."""
import inspect
import os
import queue
import re
import sys
import threading
import time
from urllib.parse import urlsplit

import numpy as np

from client import Turn
from turn_job import Job


def _app():
    return sys.modules.get('app')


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


class AssistantTurnMixin:
    """Methods for turn scheduling, cover phrases, context tracking, and response synthesis."""

    @staticmethod
    def _parse_cover_phrase(value):
        if value is None:
            return ''
        phrase = str(value).strip()
        lowered = phrase.lower()
        if lowered in ('', '0', 'off', 'false', 'no', 'none'):
            return ''
        if lowered in ('1', 'on', 'true', 'yes'):
            return 'One moment.'
        return phrase

    def _start_cover_timer(self, delay, target, *args):
        with self._lock:
            if self._closing or self._stop.is_set():
                return None

            def run():
                try:
                    target(*args)
                finally:
                    with self._lock:
                        self._cover_timers.discard(timer)

            timer = threading.Timer(delay, run)
            timer.daemon = True
            self._cover_timers.add(timer)
            timer.start()
            return timer

    def _stop_cover_timer(self, timer):
        """Cancel a timer and forget it even when it never fires."""
        if timer is None:
            return
        timer.cancel()
        with self._lock:
            self._cover_timers.discard(timer)

    @staticmethod
    def _wait_cover(job, timeout=.5):
        """Let a cover already being queued finish before answer audio."""
        if job.cover_started.is_set():
            job.cover_done.wait(timeout)

    def _cancel_cover_timers(self):
        with self._lock:
            timers = list(self._cover_timers)
            self._cover_timers.clear()
            turns = list(self._cover_turns)
            self._cover_turns.clear()
        for timer in timers:
            timer.cancel()
        for turn in turns:
            try:
                turn.abort()
            except Exception:
                pass

    @staticmethod
    def _prebuffered_chunks(chunks, samples, flush=None):
        """Buffer only the opening audio, with an immediate-flush escape hatch.

        `audio_io._prebuffer_chunks` releases its opening cushion only after
        the *next* chunk arrives. A short JARVIS cover phrase can therefore sit
        silently behind the full prebuffer while a tool call is still running.
        This variant flushes as soon as the cushion is filled or `flush` is
        set, while preserving the same "buffer the prefix, then stream" shape.
        """
        samples = max(0, int(samples))
        if samples == 0:
            yield from chunks
            return
        buffer = []
        total = 0
        primed = False
        for chunk in chunks:
            if primed:
                yield chunk
                continue
            buffer.append(chunk)
            total += len(chunk)
            if total >= samples or (flush is not None and flush.is_set()):
                yield np.concatenate(buffer)
                buffer = []
                total = 0
                primed = True
        if buffer:
            yield np.concatenate(buffer)

    def _speak_cover(self, job, cover_turn):
        """Queue a short cover phrase into the turn's own playback stream.

        Never starts a second player: that bumps the player generation and
        silently discards the real answer. The chunks go through the same
        generator as the answer, so playback owns ordering and the far
        reference. Any failure here is contained and cannot suppress the
        answer.
        """
        if not self.cover_phrase:
            return
        with self._lock:
            if (self._closing or self._active is not job
                    or job.epoch != self._epoch or job.turn.cancel.is_set()
                    or job.turn.audio_samples):
                return
            job.cover_started.set()
            self._cover_turns.add(cover_turn)
        try:
            chunks = []
            try:
                self.client.tts(self.cover_phrase, cover_turn, max_tokens=64,
                                on_audio=chunks.append)
            except Exception as exc:
                self.diagnostics.event('cover_error', turn_id=job.id, error=str(exc))
                return
            if not chunks or cover_turn.cancel.is_set():
                return
            try:
                audio_chunks = [np.asarray(chunk, dtype=np.float32).ravel()
                                for chunk in chunks]
            except Exception:
                return
            with self._lock:
                if (self._closing or self._active is not job
                        or job.epoch != self._epoch or job.turn.cancel.is_set()
                        or job.turn.audio_samples):
                    return
                # Wake the app-side prebuffer before the first cover chunk is
                # queued. The playback branch that consumes cover_queued must
                # be the same branch that sees the cover audio.
                job.cover_queued.set()
            for chunk in audio_chunks:
                for offset in range(0, len(chunk), 1440):
                    piece = chunk[offset:offset + 1440]
                    while not self._stop.is_set():
                        with self._lock:
                            if (self._closing or self._active is not job
                                    or job.epoch != self._epoch
                                    or cover_turn.cancel.is_set()
                                    or job.turn.cancel.is_set()
                                    or job.turn.audio_samples):
                                return
                        try:
                            job.chunks.put(piece, timeout=.05)
                            break
                        except queue.Full:
                            continue
                    with self._lock:
                        job.cover_samples += len(piece)
                    if callable(getattr(job.archive, 'write_cover_audio', None)):
                        self._archive_call(job, 'write_cover_audio', piece)
        finally:
            with self._lock:
                self._cover_turns.discard(cover_turn)
            job.cover_done.set()

    def _next_context_first(self, turn, job):
        """Reset the local websocket context before the server can overflow.

        llama.cpp b12032 aborts a realtime slot when its conversation exceeds
        n_ctx. The model itself stays loaded; only the conversation context is
        reopened. Errors and interruptions already require a fresh context.
        """
        if turn.error or turn.cancel.is_set() or job.test:
            self._context_turns = 0
            return True
        self._context_turns += 1
        if self._context_limit and self._context_turns >= self._context_limit:
            self._context_turns = 0
            self.context_note = ('Memory refreshed after %d turns to keep the '
                                 'voice model stable.' % self._context_limit)
            preserve_fn = getattr(self.client, "preserve_rolling_context_on_next_first", None)
            if callable(preserve_fn):
                preserve_fn()
            return True
        return False

    @staticmethod
    def _safe_agent_sources(sources):
        safe = []
        for source in sources:
            if not isinstance(source, dict):
                continue
            url = source.get('url')
            if not isinstance(url, str) or len(url) > 2048:
                continue
            try:
                parsed = urlsplit(url)
                if (parsed.scheme not in ('http', 'https') or not parsed.hostname or
                        parsed.username is not None or parsed.password is not None):
                    continue
            except ValueError:
                continue
            safe.append({'title': str(source.get('title') or '')[:300], 'url': url})
        return safe

    def _attach_sources(self, message_id, sources):
        """Attach validated sources to their matching reply."""
        safe = self._safe_agent_sources(sources)
        with self._lock:
            for message in self._messages:
                if message['id'] == message_id:
                    message['sources'] = safe
                    self.transcript_revision += 1
                    return True
            return False

    def _remember_agent_input(self, job):
        """Keep a recognized request once, even if its reply is interrupted.

        Caller holds _lock. An unfinished reply is intentionally not recorded
        as though it had been heard.
        """
        if self.agent and job.epoch == self._epoch and job.agent_input and not job.agent_input_saved:
            self._agent_history.append({'role': 'user', 'content': job.agent_input})
            job.agent_input_saved = True
            self._agent_history = self._agent_history[-20:]
            while self._agent_history and self._agent_history[0]['role'] != 'user':
                self._agent_history.pop(0)

    def _remember_agent_reply(self, job, interrupted=False):
        """Keep generated text, marking playback interrupted when applicable."""
        if (self.agent and not job.test and job.epoch == self._epoch
                and job.played_samples > 0 and not job.agent_reply_saved):
            text = job.turn.text.strip()
            if text:
                self._remember_agent_input(job)
                suffix = ' [interrupted]' if interrupted and not text.endswith('[interrupted]') else ''
                self._agent_history.append({'role': 'assistant', 'content': text + suffix})
                job.agent_reply_saved = True
                self._agent_history = self._agent_history[-20:]
                while self._agent_history and self._agent_history[0]['role'] != 'user':
                    self._agent_history.pop(0)
                if job.sources and self._active is job:
                    self._agent_sources = list(job.sources)

    def _speak_answer(self, answer, turn, receive):
        """Synthesize short answers in one call; pipeline multi-sentence answers for fast first audio."""
        text = answer.strip()
        burst = getattr(self, '_burst_tokens', None)
        tokens = burst(512) if callable(burst) else 512
        if len(text) <= 110:
            self.client.tts(text, turn, max_tokens=tokens, on_audio=receive)
            return
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])(?<!\b[A-Za-z]\.)\s+', text) if s.strip()]
        if len(sentences) <= 1:
            self.client.tts(text, turn, max_tokens=tokens, on_audio=receive)
            return
        segments = []
        current = ''
        for sent in sentences:
            limit = 120 if not segments else 220
            min_len = 25 if not segments else 80
            if not current:
                current = sent
            elif len(current) < min_len or len(current) + 1 + len(sent) <= limit:
                current += ' ' + sent
            else:
                segments.append(current)
                current = sent
        if current:
            segments.append(current)
        if len(segments) <= 1:
            self.client.tts(text, turn, max_tokens=tokens, on_audio=receive)
            return
        first_ttft = None
        for idx, segment in enumerate(segments):
            if turn.cancel.is_set() or turn.error:
                break
            if idx > 0:
                turn.done.clear()
                turn.finish_reason = None
                turn.request_observer = None
            self.client.tts(segment, turn, max_tokens=tokens, on_audio=receive)
            if first_ttft is None and turn.ttft is not None:
                first_ttft = turn.ttft
        if first_ttft is not None:
            turn.ttft = first_ttft

    @staticmethod
    def _accepts_kwarg(fn, name):
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return False
        for param in sig.parameters.values():
            if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
                return True
        return False

    @staticmethod
    def _client_default_max_tokens(client):
        """The client's real default token budget (never a hard-coded guess)."""
        for attr in ('max_output_tokens', 'max_new_tokens'):
            value = getattr(client, attr, None)
            if value:
                return int(value)
        chat_turn = getattr(client, 'chat_turn', None)
        if callable(chat_turn):
            try:
                param = inspect.signature(chat_turn).parameters.get('max_tokens')
            except (TypeError, ValueError):
                param = None
            if (param is not None and isinstance(param.default, int)
                    and not isinstance(param.default, bool)):
                return int(param.default)
        return 512

    def _apply_thermal_token_cap(self, turn):
        if not hasattr(self, '_thermal_max_tokens'):
            return getattr(turn, 'max_tokens', None)
        base = getattr(turn, 'max_tokens', None)
        if base is not None:
            turn.max_tokens = self._thermal_max_tokens(base)
            return turn.max_tokens
        if getattr(self, '_last_health_snapshot', None) is None:
            return None
        try:
            advice = self.thermal_advice() if hasattr(self, 'thermal_advice') else {}
        except Exception:
            advice = {}
        if (advice.get('zone') in ('warm', 'hot', 'critical')
                and float(advice.get('max_tokens_scale', 1.0) or 1.0) < 1.0):
            client_cap = self._client_default_max_tokens(self.client)
            turn.max_tokens = self._thermal_max_tokens(int(client_cap))
        return getattr(turn, 'max_tokens', None)

    def _run_local_turn(self, job, turn, receive):
        """Normal LFM turn: direct audio input/output, no ASR or tool route."""
        self._set_voice_roles('LFM3-Omni', 'LFM3 hears and answers.')
        capped_tokens = self._apply_thermal_token_cap(turn)
        if job.agent_input and not job.wav:
            chat_text = getattr(self.client, 'chat_text', None)
            if not callable(chat_text):
                raise RuntimeError('This voice backend does not support typed conversation.')
            kwargs = {'on_audio': receive}
            if capped_tokens is not None and self._accepts_kwarg(chat_text, 'max_tokens'):
                kwargs['max_tokens'] = int(capped_tokens)
            if job.recovery_wav and getattr(self.client, 'supports_context_recovery', False):
                kwargs['recovery_wav'] = job.recovery_wav
                kwargs['recovery_reply'] = job.recovery_reply
            chat_text(job.agent_input, turn, job.first, **kwargs)
            return

        kwargs = {'on_audio': receive}
        if capped_tokens is not None and self._accepts_kwarg(self.client.chat_turn, 'max_tokens'):
            kwargs['max_tokens'] = int(capped_tokens)
        if job.recovery_wav and getattr(self.client, 'supports_context_recovery', False):
            kwargs['recovery_wav'] = job.recovery_wav
            kwargs['recovery_reply'] = job.recovery_reply
        self.client.chat_turn(job.wav, turn, job.first, **kwargs)

    def _speak_agent_asr_failure(self, job, turn, receive, reason='transport',
                                 message=''):
        """Speak a clarification when cloud transcription fails.

        An ASR outage is not a conversation error and must not leave the user
        with a silent turn. The clarification uses the same local TTS voice as
        a normal answer.
        """
        retryable = reason not in ('blocked', 'unsupported')
        clarification = ('Sorry, I did not quite catch that. Please say it again.'
                         if retryable else
                         'I am afraid I cannot transcribe speech right now.')
        self.diagnostics.event('agent_asr_failed', turn_id=job.id,
                               reason=reason, retryable=retryable,
                               message=str(message)[:300])
        try:
            with self._lock:
                if (self._closing or turn.cancel.is_set()
                        or self._active is not job or job.epoch != self._epoch):
                    return False
                turn.error = None
                turn.asr_ok = False
                turn.text_parts.clear()
                turn.text_parts.append(clarification)
                job.clarification = True
                turn.t_req = time.perf_counter()
                self._agent_phase = 'voicing'
            self._speak_answer(clarification, turn, receive)
            if not turn.cancel.is_set() and not turn.audio_samples:
                turn.error = 'Speech synthesis returned no audio.'
        except Exception as exc:
            if not turn.cancel.is_set():
                turn.error = 'Speech synthesis failed: ' + str(exc)
        return True

    def _turn_asr_ok(self, job):
        """Could the model actually understand this turn's speech?"""
        if job.test:
            return True
        recorded = getattr(job.turn, 'asr_ok', None)
        if recorded is not None:
            return bool(recorded)
        if job.clarification:
            return False
        if job.agent_input and not job.wav:
            # Typed prompt: no ASR was required.
            return True
        if not self.agent:
            # Direct audio model path has no separate ASR stage.
            return True
        last = getattr(self.client, 'last_asr', None)
        if isinstance(last, dict) and 'ok' in last:
            return bool(last.get('asr_ok', last.get('ok')))
        return bool(job.agent_input.strip())

    def _turn_checks(self, job, playback=None, agent_checks=None):
        """Semantic evidence for one finished turn.

        Cover audio and partially written replies are not success: both the
        synthesized answer and at least one device-written sample are required.
        """
        playback = playback or {}
        agent_checks = agent_checks or {}
        try:
            max_gap = float(playback.get('max_gap_ms', 0) or 0)
        except (TypeError, ValueError):
            max_gap = 0.0
        underflows = int(playback.get('underflows', 0) or 0)
        gap_warning = bool(max_gap > self.max_play_gap_ms)
        # User-perceived first audio is submission -> first device playback.
        # ``turn.ttft`` starts inside the generation/TTS request and misses
        # ASR, tool and queue time, so use the job/playback timestamps first.
        ttft = job.turn.ttft
        if job.first_play_at and job.t0:
            first_audio_s = round(job.first_play_at - job.t0, 3)
        elif ttft is not None:
            first_audio_s = round(float(ttft), 3)
        else:
            first_audio_s = None
        first_audio_ok = bool(job.test or first_audio_s is None
                              or first_audio_s <= self.max_first_audio_s)
        semantic_checks = dict(
            asr_ok=self._turn_asr_ok(job),
            tools_ok=bool(agent_checks.get('tool_calls_succeeded', True)),
            reply_non_empty=bool(job.turn.text.strip() or job.test),
            reply_not_truncated=not bool(job.turn.truncated),
            tts_audio_ok=bool(job.turn.audio_samples > 0 and job.played_samples > 0),
            playback_clean=bool(underflows == 0
                                and max_gap <= self.max_play_gap_fail_ms),
            first_audio_ok=first_audio_ok,
            error_free=job.turn.error is None,
        )
        checks = dict(semantic_checks)
        checks['first_audio_s'] = first_audio_s
        checks['first_audio_warning'] = bool(
            first_audio_s is not None and first_audio_s > self.first_audio_warn_s)
        # A 250-750 ms gap is a thermal scheduling warning, not a semantic
        # failure: the measured 87 C p95/max are 339/524 ms. A cancelled turn
        # remains visible and is still never "all passed".
        checks['playback_warning'] = bool(underflows > 0 or gap_warning)
        checks['max_gap_ms'] = max_gap
        cancelled = job.turn.cancel.is_set()
        # Cancellation is transport state, not semantic evidence. Keep it
        # visible but never let it turn an interrupted turn into a pass.
        checks['cancelled'] = cancelled
        checks['all_passed'] = bool(not cancelled and all(semantic_checks.values()))
        return checks
