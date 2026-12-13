"""JARVIS mode integration and synthesis for Assistant."""
import inspect
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from agent import AgentError
from client import Turn
from jarvis import JARVIS_PROMPT, JarvisRuntime, SentenceStreamer, split_sentences
from turn_job import _JarvisUnavailable
from turn_router import failure_notice, needs_underneath, underneath_notice


def _app():
    return sys.modules.get('app')


def _jarvis_runtime_cls():
    mod = _app()
    return getattr(mod, 'JarvisRuntime', JarvisRuntime) if mod is not None else JarvisRuntime


def _jarvis_unavailable_cls():
    mod = _app()
    return getattr(mod, '_JarvisUnavailable', _JarvisUnavailable) if mod is not None else _JarvisUnavailable


def _sentence_streamer_cls():
    mod = _app()
    return getattr(mod, 'SentenceStreamer', SentenceStreamer) if mod is not None else SentenceStreamer


def _split_sentences(text):
    mod = _app()
    fn = getattr(mod, 'split_sentences', split_sentences) if mod is not None else split_sentences
    return fn(text)


def _jarvis_prompt():
    mod = _app()
    return getattr(mod, 'JARVIS_PROMPT', JARVIS_PROMPT) if mod is not None else JARVIS_PROMPT


class AssistantJarvisMixin:
    """Methods for JARVIS voice persona, tools, and pipelined synthesis."""

    def _jarvis_client_capabilities(self):
        """Check the transport can serve ASR plus streamed text for JARVIS.

        Realtime transports only speak model audio, so advertising a ready
        JARVIS tool path for them fails later on the first utterance. Reject
        the route up front with an actionable error instead.
        """
        asr = getattr(self.client, 'asr_text', None)
        if not callable(asr):
            return False, 'JARVIS needs a client with asr_text() for voice input.'
        chat = getattr(self.client, 'chat_text', None)
        if not callable(chat):
            return False, 'JARVIS needs a client with chat_text() for text answers.'
        try:
            params = inspect.signature(chat).parameters
        except (TypeError, ValueError):
            params = {}
        accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD
                             for p in params.values())
        missing = [name for name in ('on_text', 'collect_audio')
                   if name not in params and not accepts_kwargs]
        if missing:
            return False, ('JARVIS needs streamed text support in chat_text(); '
                           'missing ' + ', '.join(missing) + '.')
        return True, ''

    def _rollback_jarvis_client(self):
        """Restore direct-audio client state after a failed JARVIS startup."""
        original_text_only = getattr(self, '_jarvis_text_only_original', None)
        if original_text_only is not None and hasattr(self.client, 'text_only'):
            try:
                self.client.text_only = bool(original_text_only)
            except Exception:
                pass
        original_instructions = getattr(self, '_jarvis_instructions_original', None)
        if original_instructions is not None and hasattr(self.client, 'instructions'):
            try:
                self.client.instructions = original_instructions
            except Exception:
                pass

    def _init_jarvis(self):
        enabled = os.getenv('LOCALVOICE_JARVIS', '0').strip().lower()
        if enabled not in ('1', 'true', 'yes', 'on'):
            return
        tools_flag = os.getenv('LOCALVOICE_JARVIS_TOOLS', '0').strip().lower()
        tools_enabled = tools_flag in ('1', 'true', 'yes', 'on')
        self._jarvis_text_only_original = getattr(self.client, 'text_only', None)
        self._jarvis_instructions_original = getattr(self.client, 'instructions', None)
        if not tools_enabled:
            # Documented contract: LOCALVOICE_JARVIS=1 alone keeps the direct
            # audio path. Only the explicit tools flag starts ASR/tool routing.
            self._jarvis_tools_enabled = False
            self._jarvis_engine = None
            self._jarvis_voice = None
            if hasattr(self.client, 'instructions'):
                self.client.instructions = _jarvis_prompt()
            self.diagnostics.event('jarvis_persona_only', tools=False)
            return
        engine = (os.getenv('LOCALVOICE_TTS', 'lfm').strip().lower() or 'lfm')
        engine_key = 'lfm' if engine in ('lfm', 'lfm3', 'model', 'lfm-voice') else engine
        site = os.getenv('LOCALVOICE_KOKORO_SITE', '').strip()
        root = Path(__file__).resolve().parents[1]
        try:
            capable, reason = self._jarvis_client_capabilities()
            if not capable:
                raise RuntimeError(reason)
            if engine_key == 'lfm':
                # JARVIS is one voice: the model only produces text, and every
                # answer (tool or free-form) is spoken through /tts. Model audio
                # stays on the direct path when LOCALVOICE_JARVIS=0.
                voice = None
                label = 'LFM3'
                if hasattr(self.client, 'text_only'):
                    self.client.text_only = True
            elif engine == 'kokoro':
                from kokoro_tts import KokoroTTS
                model = Path(os.getenv(
                    'LOCALVOICE_KOKORO_MODEL',
                    str(root / 'models' / 'kokoro' / 'kokoro-v1.0.onnx')))
                voices = Path(os.getenv(
                    'LOCALVOICE_KOKORO_VOICES',
                    str(root / 'models' / 'kokoro' / 'voices-v1.0.bin')))
                voice = KokoroTTS(model, voices, site_packages=site)
                label = 'Kokoro ' + voice.voice
            elif engine == 'piper':
                from piper_tts import PiperTTS
                model = Path(os.getenv(
                    'LOCALVOICE_PIPER_MODEL',
                    str(root / 'models' / 'piper' / 'en_GB-alan-medium.onnx')))
                voice = PiperTTS(model, site_packages=site)
                label = 'Piper Alan'
            else:
                raise ValueError('LOCALVOICE_TTS must be lfm, piper, or kokoro')
            if voice is not None and not voice.available():
                raise FileNotFoundError(getattr(voice, 'model_path', model))
            from local_tools import LocalTools
            memory_path = (self.trace_path.parent / 'jarvis_memory.json'
                           if self.trace_path is not None
                           else root / 'outputs' / 'jarvis_memory.json')
            memory_path.parent.mkdir(parents=True, exist_ok=True)
            self.jarvis = _jarvis_runtime_cls()(voice=voice,
                                                tools=LocalTools(memory_path=memory_path))
            self.jarvis_mode = True
            self._jarvis_engine = engine_key
            self._jarvis_voice = label
            self._jarvis_tools_enabled = True
            if hasattr(self.client, 'instructions'):
                self.client.instructions = _jarvis_prompt()
            self.diagnostics.event('jarvis_mode', engine=engine_key, voice=label,
                                   tools=True, memory=str(memory_path))
        except Exception as exc:
            self.jarvis = None
            self.jarvis_mode = False
            self._jarvis_tools_enabled = False
            self._rollback_jarvis_client()
            self.jarvis_error = 'JARVIS mode unavailable: ' + str(exc)
            self.diagnostics.event('jarvis_init_error', error=str(exc))

    def _warm_jarvis(self):
        try:
            started = time.perf_counter()
            if self._closing or self._stop.is_set():
                return
            if self.jarvis is None:
                ok = False
                self.jarvis_error = self.jarvis_error or 'JARVIS mode is unavailable.'
            elif self._jarvis_engine == 'lfm':
                # Verify the same /tts endpoint used for every answer, even
                # when the cover phrase is disabled. Otherwise a dead voice
                # server can still report jarvis_ready=True.
                ok = True
                self.jarvis.cover_audio = None
                probe = getattr(self.client, 'probe_tts', None)
                if callable(probe) and not self._closing:
                    probe_turn = Turn()
                    with self._lock:
                        if self._closing or self._stop.is_set():
                            return
                        self._warmup_probe_turn = probe_turn
                    try:
                        try:
                            error = probe(turn=probe_turn)
                        except TypeError as exc:
                            if "unexpected keyword argument 'turn'" not in str(exc):
                                raise
                            error = probe()
                    finally:
                        with self._lock:
                            if self._warmup_probe_turn is probe_turn:
                                self._warmup_probe_turn = None
                    if self._closing:
                        return
                    if error:
                        ok = False
                        self.jarvis_error = (
                            'JARVIS speech synthesis failed: ' + str(error))
                if self.cover_phrase and not self._closing:
                    cover_turn = Turn()
                    with self._lock:
                        if self._closing or self._stop.is_set():
                            return
                        self._cover_turns.add(cover_turn)
                    try:
                        chunks = []
                        self.client.tts(self.cover_phrase, cover_turn,
                                        max_tokens=64, on_audio=chunks.append)
                        if cover_turn.error:
                            raise RuntimeError(cover_turn.error)
                        cover_audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
                        if cover_audio.size and not self._closing:
                            self.jarvis.cover_audio = cover_audio
                    except Exception as exc:
                        # A cover failure must never take the answer voice down.
                        self.diagnostics.event('jarvis_cover_error', error=str(exc))
                    finally:
                        with self._lock:
                            self._cover_turns.discard(cover_turn)
            else:
                ok = bool(self.jarvis and self.jarvis.voice.warmup())
                if ok and self.cover_phrase:
                    try:
                        self.jarvis.cover_audio = self.jarvis.voice.synth(
                            self.cover_phrase)
                    except Exception as exc:
                        self.diagnostics.event('jarvis_cover_error', error=str(exc))
            voice = self.jarvis.voice if self.jarvis is not None else None
            self.diagnostics.event(
                'jarvis_warmup', ok=ok, engine=self._jarvis_engine,
                voice=self._jarvis_voice,
                duration_s=round(time.perf_counter() - started, 3),
                synth_s=getattr(voice, 'last_synth_s', None),
                audio_s=getattr(voice, 'last_audio_s', None))
            if not ok:
                self.jarvis_error = self.jarvis_error or 'JARVIS voice warmup failed.'
                # A failed tool voice must fall back to the normal direct path
                # instead of leaving a half-initialized JARVIS runtime behind.
                self.jarvis_mode = False
                self._jarvis_tools_enabled = False
                self.jarvis = None
                self._rollback_jarvis_client()
        except Exception as exc:
            self.jarvis_error = 'JARVIS voice warmup failed: ' + str(exc)
            self.jarvis_mode = False
            self._jarvis_tools_enabled = False
            self.jarvis = None
            self._rollback_jarvis_client()
            self.diagnostics.event('jarvis_warmup_error', error=str(exc))
        finally:
            self._jarvis_ready.set()

    def _wait_jarvis_ready(self, turn=None, timeout=60):
        """Wait for voice warmup while honoring turn cancellation."""
        deadline = time.monotonic() + max(0, timeout)
        while not self._jarvis_ready.wait(.05):
            if turn is not None and turn.cancel.is_set():
                return False
            if time.monotonic() >= deadline:
                return False
        return True

    def _jarvis_tools_active(self):
        """True only when the full ASR/tool/voice route is actually usable."""
        return bool(self.jarvis_mode and self._jarvis_tools_enabled is not False
                    and self.jarvis is not None)

    def _current_speaker_label(self):
        """The component that produces the spoken reply."""
        if self._jarvis_tools_active() and self._jarvis_engine not in (None, 'lfm'):
            return self._jarvis_voice or 'LFM3-Omni'
        return 'LFM3-Omni'

    def _set_voice_roles(self, thinker, note):
        """Record who speaks and who thinks for the UI."""
        with self._lock:
            self._speaker_label = self._current_speaker_label()
            self._thinker_label = thinker
            self._thinker_note = note

    def _agent_thinker_label(self):
        client = self.agent
        label = getattr(client, 'label', None) or 'Agent'
        model = getattr(client, 'model', None)
        if model:
            return '%s (%s)' % (label, model)
        return label

    def _underneath_thinker_label(self):
        client = getattr(self, 'underneath', None)
        label = getattr(client, 'label', None) or 'Underneath model'
        model = getattr(client, 'model', None)
        if model:
            return '%s (%s)' % (label, model)
        return label

    def _underneath_ready(self):
        client = getattr(self, 'underneath', None)
        if client is None or not callable(getattr(client, 'respond', None)):
            return False
        if getattr(client, 'configuration_error', None):
            return False
        return True

    def _harder_answer_label(self):
        if not self._jarvis_tools_active():
            if self._underneath_ready():
                return 'needs -Jarvis'
            return 'not configured'
        if self._underneath_ready():
            return self._underneath_thinker_label()
        return 'not configured'

    def _apply_idle_voice_roles(self):
        """Idle labels: LFM3 speaks; a configured underneath is only for harder turns."""
        if self.agent is not None:
            self._set_voice_roles(
                self._agent_thinker_label(),
                'LFM3 speaks. This model thinks for every turn.')
            return
        if self._underneath_ready() and self._jarvis_tools_active():
            self._set_voice_roles(
                'LFM3-Omni',
                'LFM3 speaks ordinary turns. '
                + self._underneath_thinker_label()
                + ' thinks when a turn needs search or a harder answer.')
            return
        if self._underneath_ready():
            self._set_voice_roles(
                'LFM3-Omni',
                'LFM3 speaks and answers on the direct-audio path. '
                'Search and harder answers use the underneath model only with -Jarvis.')
            return
        self._set_voice_roles(
            'LFM3-Omni',
            'No underneath model is configured for search or harder answers.')

    def _jarvis_history_messages(self):
        history = []
        runtime = self.jarvis
        if runtime is None:
            return history
        for entry in list(getattr(runtime, 'history', []) or [])[-8:]:
            if not isinstance(entry, dict):
                continue
            role = entry.get('role')
            content = str(entry.get('content') or '').strip()
            if role in ('user', 'assistant') and content:
                history.append({'role': role, 'content': content})
        return history

    def _voice_jarvis_answer(self, answer, job, turn, receive, text, kind):
        """Speak one finished answer on the JARVIS voice. LFM3 uses /tts."""
        if self.jarvis is not None:
            answer = self.jarvis.sanitize_answer(answer)
        answer = ' '.join(str(answer or '').split()).strip()
        if not answer:
            raise RuntimeError('Speech synthesis returned no text.')
        with self._lock:
            if (self._active is not job or turn.cancel.is_set()
                    or job.epoch != self._epoch):
                return False
            self._agent_phase = 'voicing'
            turn.text_parts.append(answer)
            turn.t_req = time.perf_counter()
        job.jarvis_armed = True
        job.jarvis_user = text
        job.jarvis_answer = answer
        job.jarvis_kind = kind
        job.jarvis_tool = ''
        self._wait_cover(job)
        if self._jarvis_engine == 'lfm':
            burst = getattr(self, '_burst_tokens', None)
            tokens = burst(256) if callable(burst) else 256
            self.client.tts(answer, turn, max_tokens=tokens, on_audio=receive)
            if turn.error:
                raise RuntimeError(turn.error)
            if not turn.audio_samples and not turn.cancel.is_set():
                raise RuntimeError('Speech synthesis returned no audio.')
            if turn.truncated and not turn.cancel.is_set():
                turn.error = ('Speech synthesis reached its length limit; '
                              'the spoken reply may be incomplete.')
            elif not turn.cancel.is_set():
                turn.finish_reason = 'stop'
            turn.done.set()
        else:
            self._speak_jarvis_answer(answer, turn, receive, job)
            if turn.error:
                raise RuntimeError(turn.error)
        return True

    def _route_jarvis_underneath(self, job, turn, receive, text):
        """Dispatch search or harder turns. Return a notice, 'spoken', or 'cancel'.

        None means the turn stays on the local LFM3 answer path.
        A string notice is the whole spoken reply. LFM3 says that sentence
        and is not prompted to answer the search or the harder question.
        """
        if not needs_underneath(text):
            return None
        client = getattr(self, 'underneath', None)
        if not self._underneath_ready():
            notice = underneath_notice(client)
            self._set_voice_roles('not connected', notice)
            self.diagnostics.event(
                'underneath_unconfigured', turn_id=job.id, text_chars=len(text))
            return notice
        self._set_voice_roles(
            self._underneath_thinker_label(),
            'This model thinks. LFM3 speaks the reply.')
        history = self._jarvis_history_messages()
        modality = 'text' if (job.agent_input and not job.wav) else 'voice'

        def searching(active):
            with self._lock:
                if self._active is job:
                    self._agent_phase = 'searching' if active else 'thinking'

        cover_timer = None
        cover_audio = self.jarvis.cover_audio if self.jarvis is not None else None
        if cover_audio is not None and len(cover_audio):
            cover_timer = self._start_cover_timer(
                self.cover_after_s, self._speak_jarvis_cover, job, receive)
        started = time.perf_counter()
        try:
            with self._lock:
                if (self._active is not job or turn.cancel.is_set()
                        or job.epoch != self._epoch):
                    return 'cancel'
                self._agent_phase = 'thinking'
            if getattr(client, 'supports_input_modality', False):
                result = client.respond(
                    text, history, turn, on_search=searching,
                    input_modality=modality)
            else:
                result = client.respond(text, history, turn, on_search=searching)
        except AgentError as exc:
            if turn.cancel.is_set():
                return 'cancel'
            self.diagnostics.event(
                'underneath_failed', turn_id=job.id, error=str(exc)[:300])
            notice = failure_notice(exc)
            self._set_voice_roles('not connected', notice)
            return notice
        except Exception as exc:
            if turn.cancel.is_set():
                return 'cancel'
            self.diagnostics.event(
                'underneath_failed', turn_id=job.id,
                error=type(exc).__name__ + ': ' + str(exc)[:240])
            notice = failure_notice(exc)
            self._set_voice_roles('not connected', notice)
            return notice
        finally:
            job.agent_s += round(time.perf_counter() - started, 3)
            self._stop_cover_timer(cover_timer)
        if result is None or turn.cancel.is_set():
            return 'cancel'
        if not isinstance(result, tuple) or len(result) != 2:
            notice = failure_notice(AgentError('the underneath model returned an unexpected reply'))
            self._set_voice_roles('not connected', notice)
            return notice
        answer, sources = result
        answer = ' '.join(str(answer or '').split()).strip()
        if not answer:
            notice = failure_notice(AgentError('the underneath model returned an empty reply'))
            self._set_voice_roles('not connected', notice)
            return notice
        job.sources = self._safe_agent_sources(sources or [])
        job.agent_trace = getattr(client, 'last_trace', None)
        self.diagnostics.event(
            'jarvis_underneath', turn_id=job.id,
            provider=getattr(client, 'label', None),
            model=getattr(client, 'model', None),
            answer_chars=len(answer))
        if turn.request_observer:
            turn.request_observer({
                'protocol': 'underneath',
                'provider': getattr(client, 'label', None),
                'model': getattr(client, 'model', None),
                'text': text[:500],
            })
        self._voice_jarvis_answer(answer, job, turn, receive, text, 'underneath')
        return 'spoken'

    def _record_jarvis_history(self, job, turn):
        """Record final JARVIS history with heard/interrupted metadata.

        Caller holds ``_lock``. Recording at playback end is what makes the
        ``heard`` flag truthful instead of assuming generation equals playback.
        """
        if not job.jarvis_armed or self.jarvis is None:
            return
        if job.epoch != self._epoch:
            return
        interrupted = bool(turn.cancel.is_set() or turn.error
                           or job.played_samples <= 0)
        heard = job.played_samples > 0
        self.jarvis.record(job.jarvis_user, job.jarvis_answer,
                           kind=job.jarvis_kind or None,
                           tool=job.jarvis_tool or None,
                           interrupted=interrupted, heard=heard,
                           truncated=bool(turn.truncated))
        job.jarvis_armed = False

    def _speak_jarvis_cover(self, job, receive):
        """Queue the cached cover phrase into the turn's own playback stream."""
        with self._lock:
            if (self._closing or self._active is not job or job.turn.cancel.is_set()
                    or job.epoch != self._epoch or job.turn.audio_samples):
                return
            audio = self.jarvis.cover_audio if self.jarvis is not None else None
            if audio is None or not len(audio):
                return
            job.cover_started.set()
            # Wake the app-side prebuffer immediately. The cover stays in the
            # same playback generation; it must not start a second player.
            job.cover_queued.set()
            job.cover_samples += len(audio)
        if callable(getattr(job.archive, 'write_cover_audio', None)):
            self._archive_call(job, 'write_cover_audio', audio)
        try:
            for offset in range(0, len(audio), 1440):
                piece = audio[offset:offset + 1440]
                while not self._stop.is_set():
                    with self._lock:
                        if (self._closing or self._active is not job
                                or job.epoch != self._epoch
                                or job.turn.cancel.is_set()
                                or job.turn.audio_samples):
                            return
                    try:
                        job.chunks.put(piece, timeout=.05)
                        break
                    except queue.Full:
                        continue
        finally:
            job.cover_done.set()

    def _speak_jarvis_answer(self, answer, turn, receive, job=None):
        if not self._wait_jarvis_ready(turn):
            if turn.cancel.is_set():
                turn.done.set()
                return
            raise RuntimeError('JARVIS voice is still warming up.')
        if self.jarvis is None or self.jarvis.voice is None:
            raise RuntimeError(self.jarvis_error or 'JARVIS mode is unavailable.')
        if turn.cancel.is_set():
            turn.done.set()
            return
        if job is not None:
            with self._lock:
                if self._active is not job or job.epoch != self._epoch:
                    return
        if not turn.t_req:
            turn.t_req = time.perf_counter()
        segments = _split_sentences(answer)
        if not segments:
            raise RuntimeError('There is nothing to speak.')
        for segment in segments:
            if turn.cancel.is_set():
                break
            if job is not None:
                with self._lock:
                    if self._active is not job or job.epoch != self._epoch:
                        return
            audio = self.jarvis.voice.synth(segment, cancel=turn.cancel)
            if turn.cancel.is_set():
                break
            if turn.error:
                raise RuntimeError(turn.error)
            if not len(audio):
                continue
            if job is not None:
                with self._lock:
                    if self._active is not job or job.epoch != self._epoch:
                        return
            if turn.ttft is None:
                turn.ttft = time.perf_counter() - turn.t_req
            turn.audio_samples += len(audio)
            receive(audio)
        if not turn.audio_samples and not turn.cancel.is_set():
            raise RuntimeError('Speech synthesis returned no audio.')
        if not turn.cancel.is_set():
            turn.finish_reason = 'stop'
        turn.done.set()

    def _jarvis_synth(self, segment, turn, on_chunk=None):
        """Speak one segment with the selected JARVIS voice.

        LFM JARVIS uses the exact same /tts endpoint as tool answers, so the
        model's realtime audio can never mix with the configured voice. PCM
        chunks are forwarded as they arrive so first sound does not wait for
        the complete sentence.
        """
        if self._jarvis_engine == 'lfm':
            tts_turn = Turn()
            tts_turn.cancel = turn.cancel
            callback = on_chunk if on_chunk is not None else (lambda audio: None)
            burst = getattr(self, '_burst_tokens', None)
            tokens = burst(256) if callable(burst) else 256
            self.client.tts(segment, tts_turn, max_tokens=tokens,
                            on_audio=callback)
            if tts_turn.error:
                raise RuntimeError(tts_turn.error)
            return None
        voice = self.jarvis.voice if self.jarvis is not None else None
        if voice is None:
            raise RuntimeError(self.jarvis_error or 'JARVIS mode is unavailable.')
        audio = voice.synth(segment, cancel=turn.cancel)
        if on_chunk is not None and len(audio):
            on_chunk(audio)
        return audio

    def _jarvis_tts_worker(self, segments, turn, receive, job, failed, finished):
        stale = False

        def emit(audio):
            nonlocal stale
            if stale or turn.cancel.is_set() or not len(audio):
                return
            with self._lock:
                if self._active is not job or job.epoch != self._epoch:
                    stale = True
                    return
                self._agent_phase = 'voicing'
            if turn.ttft is None:
                turn.ttft = max(0.0, time.perf_counter() -
                                (turn.t_req or time.perf_counter()))
            turn.audio_samples += len(audio)
            receive(audio)

        try:
            while not turn.cancel.is_set():
                try:
                    segment = segments.get(timeout=.2)
                except queue.Empty:
                    continue
                if segment is None:
                    break
                self._jarvis_synth(segment, turn, on_chunk=emit)
                if stale:
                    break
        except Exception as exc:
            if not turn.cancel.is_set():
                turn.error = 'Speech synthesis failed: ' + str(exc)
            failed.set()
        finally:
            finished.set()
            if not turn.cancel.is_set() and turn.error is None:
                turn.finish_reason = turn.finish_reason or 'stop'
            turn.done.set()

    def _jarvis_transcribe(self, job, turn, receive):
        """Return transcribed text, or None after speaking a clarification."""
        from local_tools import correct_transcript
        asr_result = getattr(self.client, 'asr_result', None)
        if callable(asr_result):
            result = asr_result(job.wav, turn=turn)
            turn.text_parts.clear()
            text = (result.get('text') or '').strip() if result.get('ok') else ''
            if not result.get('ok') or not text:
                return self._jarvis_asr_failure(
                    job, turn, receive, result if not result.get('ok') else {
                        'ok': False, 'reason': 'too_short', 'retryable': True,
                        'fallback': 'retry',
                        'message': 'No speech was transcribed.'})
            return correct_transcript(text)
        try:
            text = self.client.asr_text(job.wav, turn=turn)
        except Exception as exc:
            turn.text_parts.clear()
            if turn.cancel.is_set():
                return None
            result = {
                'ok': False,
                'reason': getattr(exc, 'reason', 'transport'),
                'retryable': bool(getattr(exc, 'retryable', True)),
                'fallback': getattr(exc, 'fallback', 'retry'),
                'message': str(exc),
            }
            return self._jarvis_asr_failure(job, turn, receive, result)
        finally:
            turn.text_parts.clear()
        text = (text or '').strip()
        if not text:
            return self._jarvis_asr_failure(job, turn, receive, {
                'ok': False, 'reason': 'too_short', 'retryable': True,
                'fallback': 'retry', 'message': 'No speech was transcribed.'})
        return correct_transcript(text)

    def _jarvis_asr_failure(self, job, turn, receive, result):
        """Speak a deterministic clarification instead of feeding junk onward."""
        reason = str(result.get('reason') or 'transport')
        retryable = bool(result.get('retryable', True))
        message = str(result.get('message') or '').strip()
        self.diagnostics.event('jarvis_asr_failed', turn_id=job.id,
                               reason=reason, retryable=retryable,
                               fallback=result.get('fallback'),
                               message=message[:300])
        clarification = ('Sorry, I did not quite catch that, sir. Please say it again.'
                         if retryable or reason in ('too_short', 'quality')
                         else 'I am afraid I cannot transcribe speech right now, sir.')
        try:
            with self._lock:
                if (self._closing or turn.cancel.is_set()
                        or self._active is not job or job.epoch != self._epoch):
                    return None
                turn.error = None
                turn.asr_ok = False
                turn.text_parts.append(clarification)
                turn.t_req = time.perf_counter()
                self._agent_phase = 'voicing'
            self._speak_jarvis_segments(clarification, turn, job, receive)
            self.diagnostics.event('jarvis_clarification', turn_id=job.id,
                                   reason=reason, answer_chars=len(clarification))
        except Exception as exc:
            if not turn.cancel.is_set():
                turn.error = 'Speech synthesis failed: ' + str(exc)
        return None

    def _speak_jarvis_segments(self, answer, turn, job=None, receive=None):
        """Synthesize a short deterministic answer through the JARVIS voice."""
        segments = _split_sentences(answer)
        if not segments:
            raise RuntimeError('There is nothing to speak.')
        if receive is None:
            raise RuntimeError('No playback receiver for the JARVIS answer.')
        stale = False

        def emit(audio):
            nonlocal stale
            if stale or turn.cancel.is_set() or not len(audio):
                return
            if job is not None:
                with self._lock:
                    if self._active is not job or job.epoch != self._epoch:
                        stale = True
                        return
            if turn.ttft is None:
                turn.ttft = max(0.0, time.perf_counter() -
                                (turn.t_req or time.perf_counter()))
            turn.audio_samples += len(audio)
            receive(audio)

        for segment in segments:
            if turn.cancel.is_set():
                break
            if job is not None:
                with self._lock:
                    if self._active is not job or job.epoch != self._epoch:
                        return
            self._jarvis_synth(segment, turn, on_chunk=emit)
            if stale or turn.cancel.is_set():
                break
        if not turn.cancel.is_set():
            turn.finish_reason = 'stop'
        turn.done.set()

    def _run_jarvis(self, job, turn, receive):
        if self.jarvis is None or not self.jarvis_mode:
            raise _jarvis_unavailable_cls()(self.jarvis_error or 'JARVIS mode is unavailable.')
        if not self._wait_jarvis_ready(turn):
            if turn.cancel.is_set():
                return
            # A timed-out JARVIS warmup falls back to the direct path; restore
            # text_only/instructions so a text-only client cannot suppress a
            # missing-audio error on the fallback turn.
            self._rollback_jarvis_client()
            raise _jarvis_unavailable_cls()('JARVIS voice is still warming up.')
        if self.jarvis is None or not self.jarvis_mode:
            raise _jarvis_unavailable_cls()(self.jarvis_error or 'JARVIS mode is unavailable.')
        if job.agent_input and not job.wav:
            text = job.agent_input.strip()
            job.asr_s = 0.0
        else:
            asr_t0 = time.perf_counter()
            try:
                text = self._jarvis_transcribe(job, turn, receive)
            finally:
                job.asr_s = round(time.perf_counter() - asr_t0, 3)
            if turn.cancel.is_set() or text is None:
                return
            text = text.strip()
            if not text:
                return
            if getattr(turn, 'asr_ok', None) is None:
                turn.asr_ok = True
        with self._lock:
            if (turn.cancel.is_set() or self._active is not job
                    or job.epoch != self._epoch):
                return
            job.agent_input = text
            self._replace(job.user_id, 'user: ' + text)
            self._agent_phase = 'thinking'
            # ASR/typed setup may have completed the transport turn. The
            # answer generation starts a fresh phase on the same Turn.
            turn.done.clear()
            turn.first_event = turn.first_text = turn.ttft = None
            turn.finish_reason = None
            turn.error = None
        asr_fields = dict(turn_id=job.id, duration_s=job.asr_s,
                          text_chars=len(text))
        if self.log_transcripts:
            asr_fields['text'] = text[:300]
        self.diagnostics.event('jarvis_asr', **asr_fields)
        cover_timer = None
        cover_audio = self.jarvis.cover_audio
        if (cover_audio is not None and len(cover_audio)):
            cover_timer = self._start_cover_timer(
                self.cover_after_s, self._speak_jarvis_cover, job, receive)
        try:
            dispatch = self.jarvis.tools.dispatch
            try:
                name, result = dispatch(text, turn=turn)
            except TypeError as exc:
                # Keep third-party/test toolboxes with the older dispatch(text)
                # signature working; only swallow the unexpected-keyword case.
                if "unexpected keyword argument 'turn'" not in str(exc):
                    raise
                name, result = dispatch(text)
        finally:
            self._stop_cover_timer(cover_timer)
        with self._lock:
            if (self._active is not job or turn.cancel.is_set()
                    or job.epoch != self._epoch):
                return
        if name is not None:
            with self._lock:
                if (self._active is not job or turn.cancel.is_set()
                        or job.epoch != self._epoch):
                    return
            self._set_voice_roles(
                'Local tools',
                'A deterministic tool answered. LFM3 speaks.')
            answer = self.jarvis.tool_answer(name, result)
            sources = (result[1] if (name == 'get_weather'
                                     and isinstance(result, (tuple, list))
                                     and len(result) > 1) else [])
            job.sources = self._safe_agent_sources(sources)
            self._wait_cover(job)
            job.jarvis_armed = True
            job.jarvis_user = text
            job.jarvis_answer = answer
            job.jarvis_kind = 'tool'
            job.jarvis_tool = name
            job.agent_trace = {
                'tool_calls': [{'tool': name}],
                'checks': {'tool_calls_succeeded': name != 'tool_error'},
            }
            self.diagnostics.event('jarvis_tool', turn_id=job.id, tool=name,
                                   ok=name != 'tool_error',
                                   answer_chars=len(answer))
            turn.text_parts.append(answer)
            turn.t_req = time.perf_counter()
            if turn.request_observer:
                turn.request_observer({'protocol': 'jarvis-tool', 'tool': name,
                                       'text': text[:500]})
            if self._jarvis_engine == 'lfm':
                with self._lock:
                    if (self._active is not job or turn.cancel.is_set()
                            or job.epoch != self._epoch):
                        return
                    self._agent_phase = 'voicing'
                burst = getattr(self, '_burst_tokens', None)
                tokens = burst(256) if callable(burst) else 256
                self.client.tts(answer, turn, max_tokens=tokens, on_audio=receive)
                if turn.error:
                    raise RuntimeError(turn.error)
                if not turn.audio_samples and not turn.cancel.is_set():
                    raise RuntimeError('Speech synthesis returned no audio.')
                if turn.truncated and not turn.cancel.is_set():
                    turn.error = ('Speech synthesis reached its length limit; '
                                  'the spoken reply may be incomplete.')
                elif not turn.cancel.is_set():
                    turn.finish_reason = 'stop'
                turn.done.set()
            else:
                self._speak_jarvis_answer(answer, turn, receive, job)
                if turn.error:
                    raise RuntimeError(turn.error)
            return
        route = self._route_jarvis_underneath(job, turn, receive, text)
        if route in ('spoken', 'cancel'):
            return
        if isinstance(route, str) and route.strip():
            # The notice is the whole reply. Prompting JARVIS here would ask
            # the voice model to invent a search result or a harder answer.
            notice = route.strip()
            self._set_voice_roles('not connected', notice)
            self._voice_jarvis_answer(notice, job, turn, receive, text, 'notice')
            return
        self._set_voice_roles('LFM3-Omni', 'LFM3 speaks and answers.')
        with self._lock:
            prompt = self.jarvis.build_prompt(text)
            stats = dict(getattr(self.jarvis, 'last_prompt_stats', {}) or {})
        job.jarvis_prompt_stats = stats
        self.diagnostics.event('jarvis_prompt', turn_id=job.id,
                               within_budget=stats.get('within_budget'),
                               estimated_tokens=stats.get('estimated_tokens'),
                               chars=stats.get('chars'),
                               history_included=stats.get('history_included'),
                               history_omitted=stats.get('history_omitted'),
                               question_truncated=stats.get('question_truncated'))

        def generate_answer(prompt_text, on_text=None):
            started = time.perf_counter()
            try:
                burst = getattr(self, '_burst_tokens', None)
                tokens = burst(192) if callable(burst) else 192
                self.client.chat_text(prompt_text, turn, True, max_tokens=tokens,
                                      on_audio=None, require_audio=False,
                                      on_text=on_text, collect_audio=False)
            finally:
                job.agent_s += round(time.perf_counter() - started, 3)
            if turn.cancel.is_set():
                return ''
            if turn.error:
                raise RuntimeError(turn.error)
            raw = turn.text.strip()
            answer = self.jarvis.sanitize_answer(raw)
            if answer != raw:
                # The transcript and history must use the same cleaned text
                # that is returned for speech.
                turn.text_parts = [answer]
            return answer

        streamer = _sentence_streamer_cls()()
        segments = queue.Queue(maxsize=8)
        failed = threading.Event()
        finished = threading.Event()

        def enqueue(segment):
            while not turn.cancel.is_set() and not failed.is_set():
                try:
                    segments.put(segment, timeout=.05)
                    return True
                except queue.Full:
                    continue
            return False

        def stop_pipeline_worker(worker):
            if worker is not None:
                enqueue(None)
                worker.join(timeout=.5)

        pipeline_safe = self._jarvis_pipeline_safe()
        worker = None
        duplicate_retry = False
        fed_parts = []
        if pipeline_safe:
            # Start the one-voice TTS worker before text generation. Complete
            # sentences are spoken while the rest of the answer is generated.
            worker = self._spawn(self._jarvis_tts_worker, segments, turn,
                                 receive, job, failed, finished)

            def feed_delta(delta):
                if failed.is_set() or turn.cancel.is_set():
                    return
                if isinstance(delta, str):
                    fed_parts.append(delta)
                for segment in streamer.feed(delta):
                    segment = self.jarvis.sanitize_answer(segment)
                    if segment and not enqueue(segment):
                        break

            try:
                answer = generate_answer(prompt, on_text=feed_delta)
            except Exception:
                # Generation failed after some audio may already be queued.
                # Bound the worker wait and preserve the generation error.
                turn.abort()
                stop_pipeline_worker(worker)
                raise
            if turn.cancel.is_set():
                stop_pipeline_worker(worker)
                return
            if not answer:
                # Some streaming clients deliver text only through on_text.
                answer = ''.join(part for part in fed_parts
                                 if isinstance(part, str)).strip()
                if answer and not turn.text.strip():
                    turn.text_parts.append(answer)
            if not answer:
                turn.abort()
                stop_pipeline_worker(worker)
                raise RuntimeError('The local model returned no text.')
            if self.jarvis.is_duplicate_answer(answer):
                # Defensive: pipeline_safe excludes every duplicate candidate.
                # Stop before any further sentence is voiced if history changed.
                self.diagnostics.event('jarvis_duplicate_pipeline_guard',
                                       turn_id=job.id,
                                       answer_chars=len(answer))
                turn.abort()
                stop_pipeline_worker(worker)
                raise RuntimeError('The local model repeated an earlier answer.')
            for segment in streamer.flush():
                segment = self.jarvis.sanitize_answer(segment)
                if segment and not enqueue(segment):
                    break
            fed_text = ''.join(fed_parts)
            fed_norm = ' '.join(fed_text.split())
            answer_norm = ' '.join(answer.split())
            if not fed_parts:
                # Some transports accept on_text but never invoke it. Nothing
                # has been voiced yet, so speak the assembled answer normally.
                self.diagnostics.event('jarvis_pipeline_no_deltas',
                                       turn_id=job.id)
                for segment in streamer.feed(answer) + streamer.flush():
                    segment = self.jarvis.sanitize_answer(segment)
                    if segment and not enqueue(segment):
                        break
            elif fed_norm != answer_norm and answer_norm.startswith(fed_norm):
                # Recover a missing suffix without replaying voiced text.
                remainder = answer_norm[len(fed_norm):].lstrip()
                for segment in streamer.feed(remainder) + streamer.flush():
                    segment = self.jarvis.sanitize_answer(segment)
                    if segment and not enqueue(segment):
                        break
            elif fed_norm != answer_norm:
                self.diagnostics.event('jarvis_pipeline_text_mismatch',
                                       turn_id=job.id,
                                       fed_chars=len(fed_text),
                                       answer_chars=len(answer))
            enqueue(None)
        else:
            answer = generate_answer(prompt)
            if turn.cancel.is_set():
                return
            if not answer:
                raise RuntimeError('The local model returned no text.')
            if self.jarvis.is_duplicate_answer(answer):
                duplicate = answer
                duplicate_retry = True
                self.diagnostics.event('jarvis_duplicate', turn_id=job.id,
                                       answer_chars=len(duplicate))
                with self._lock:
                    if (self._active is not job or turn.cancel.is_set()
                            or job.epoch != self._epoch):
                        return
                    turn.text_parts.clear()
                    turn.first_event = turn.first_text = turn.ttft = None
                    turn.done.clear()
                    turn.finish_reason = None
                    turn.error = None
                retry_answer = generate_answer(
                    self.jarvis.retry_prompt(text, duplicate))
                if turn.cancel.is_set():
                    return
                if not retry_answer:
                    raise RuntimeError('The local model returned no text.')
                if self.jarvis.is_duplicate_answer(retry_answer):
                    self.diagnostics.event('jarvis_duplicate_retry_failed',
                                           turn_id=job.id)
                    answer = "I'm afraid I don't have a fresh answer to that, sir."
                    turn.text_parts.clear()
                    turn.text_parts.append(answer)
                else:
                    answer = retry_answer

        job.jarvis_armed = True
        job.jarvis_user = text
        job.jarvis_answer = answer
        job.jarvis_kind = 'model'
        job.jarvis_tool = ''
        self._wait_cover(job)
        if worker is None:
            worker = self._spawn(self._jarvis_tts_worker, segments, turn, receive,
                                 job, failed, finished)
            for segment in streamer.feed(answer) + streamer.flush():
                if not enqueue(segment):
                    break
            enqueue(None)
        # Never block generation closure for the full synthesis budget. An
        # interruption must release _pending_jobs/settings promptly, while a
        # healthy worker still gets the same total time to finish.
        deadline = time.monotonic() + 90
        while (worker.is_alive() and not turn.cancel.is_set()
               and time.monotonic() < deadline):
            worker.join(timeout=.1)
        if turn.cancel.is_set():
            # A synth already in progress may ignore cancel briefly; bound the
            # wait so playback/generation still close promptly.
            worker.join(timeout=.5)
            return
        if worker.is_alive():
            turn.error = 'Speech synthesis did not finish.'
            turn.abort()
        if turn.error:
            raise RuntimeError(turn.error)
        if failed.is_set() and not turn.audio_samples:
            raise RuntimeError('Speech synthesis failed.')
        if not turn.audio_samples:
            raise RuntimeError('Speech synthesis returned no audio.')
        self.diagnostics.event('jarvis_text', turn_id=job.id,
                               first_text_s=turn.first_text,
                               answer_chars=len(answer),
                               duplicate_retry=duplicate_retry,
                               pipelined=pipeline_safe,
                               generation_s=job.agent_s)

    def _jarvis_pipeline_safe(self):
        """True when no prior heard model answer could make a draft a duplicate.

        The duplicate guard compares the final answer with earlier heard,
        non-tool assistant answers. With none in history, streaming TTS cannot
        voice a duplicate; once such an answer exists we keep the non-pipelined
        generate-check-then-speak path.
        """
        if self.jarvis is None:
            return False
        zone = self._thermal_zone() if hasattr(self, '_thermal_zone') else 'nominal'
        if zone in ('warm', 'hot', 'critical'):
            # Text generation and /tts are both full GPU passes. Do not run
            # the second one while the first is still producing audio.
            return False
        for entry in list(getattr(self.jarvis, 'history', []) or []):
            if (entry.get('role') == 'assistant'
                    and entry.get('kind') != 'tool'
                    and entry.get('heard', True)
                    and entry.get('content')):
                return False
        return True
