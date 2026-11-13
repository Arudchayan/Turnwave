"""Archive and session trace management for Assistant."""
import json
import logging
import sys
import time
from pathlib import Path

from session_archive import ArchiveSealedError


def _app():
    return sys.modules.get('app')


class AssistantArchiveMixin:
    """Methods for session archiving, tracing, and sealing."""

    def _public_trace(self, record):
        """Redact text-bearing trace fields unless transcript logging is on."""
        if self.log_transcripts or not isinstance(record, dict):
            return record
        public = dict(record)
        public['user_text'] = None
        public['reply_text'] = None
        public['sources'] = []
        agent_trace = public.get('agent_trace')
        if isinstance(agent_trace, dict):
            agent_trace = dict(agent_trace)
            agent_trace.pop('expert_notes', None)
            public['agent_trace'] = agent_trace
        return public

    def traces(self, limit=20):
        with self._lock:
            records = list(self._traces)[-limit:]
        return [self._public_trace(record) for record in records]

    def _record_trace(self, job, checks):
        agent_trace = job.agent_trace
        if not self.log_transcripts and isinstance(agent_trace, dict):
            agent_trace = dict(agent_trace)
            agent_trace.pop('expert_notes', None)
        record = dict(
            ts=round(time.time(), 3),
            turn_id=job.id,
            epoch=job.epoch,
            test=job.test,
            agent_mode=bool(self.agent and not job.test),
            status=('cancelled' if job.turn.cancel.is_set() else 'error' if job.turn.error else 'ok'),
            error=job.turn.error,
            user_text=(job.agent_input if self.log_transcripts and self.agent and not job.test else None),
            reply_text=(job.turn.text.strip() or None) if self.log_transcripts else None,
            asr_s=job.asr_s if self.agent and not job.test else None,
            agent_s=job.agent_s if self.agent and not job.test else None,
            agent_trace=agent_trace,
            voice_variant=self._voice_variant if self._voice_model_id else None,
            reported_voice_model_id=self._voice_model_id,
            sources=list(job.sources) if self.log_transcripts else [],
            tts_first_audio_s=round(job.turn.ttft, 3) if job.turn.ttft is not None else None,
            generated_audio_s=round(job.turn.audio_samples / 24000, 3),
            played_audio_s=round(job.played_samples / 24000, 3),
            cover_audio_s=round(job.cover_samples / 24000, 3),
            jarvis_prompt_stats=job.jarvis_prompt_stats,
            prebuffer_ms=job.prebuffer_ms,
            queue_fill_ms=job.queue_fill_ms,
            stream_open_ms=job.stream_open_ms,
            total_turn_s=round(time.perf_counter() - job.t0, 3),
            checks=checks,
            echo_metrics=job.echo_metrics,
            tts=self._tts_diagnostics(),
        )
        with self._lock:
            self._traces.append(record)
            if self._trace_handler:
                message = json.dumps(record, ensure_ascii=False, allow_nan=False)
                self._trace_handler.handle(logging.LogRecord('localvoice.trace', logging.INFO, '', 0, message, (), None))
        return record

    @staticmethod
    def _archive_method_done(job, method):
        if method == 'finish_generation':
            return job.archive_generation_done
        if method == 'finish_playback':
            return job.archive_playback_done
        return False

    @staticmethod
    def _mark_archive_method_done(job, method):
        if method == 'finish_generation':
            job.archive_generation_done = True
        elif method == 'finish_playback':
            job.archive_playback_done = True

    def _clear_archive_fault(self, turn_id):
        with self._lock:
            if turn_id in self._archive_hard_faults:
                return
            self._archive_faults.discard(turn_id)
            self._archive_fault_ops.pop(turn_id, None)
            job = self._pending_jobs.get(turn_id)
            if job is None or (job.generation_closed.is_set()
                               and job.playback_closed.is_set()):
                self._archive_pending.discard(turn_id)
            if not self._archive_faults and not self._archive_seal_failed:
                self.archive_error = None

    def _archive_failure(self, job, method, args, kwargs, exc, retried=False):
        with self._lock:
            self._archive_faults.add(job.id)
            if self._archive_retryable(method):
                self._archive_fault_ops[job.id] = (method, args, kwargs)
            else:
                self._archive_fault_ops.pop(job.id, None)
                self._archive_hard_faults.add(job.id)
            if not self._archive_seal_failed:
                self.archive_error = 'Recording could not be saved: ' + str(exc)
        self.diagnostics.event('archive_error', turn_id=job.id, method=method,
                               retried=retried, error=str(exc))

    def retry_archive(self):
        """Retry deferred archive operations and a failed seal, serialized."""
        with self._archive_retry_lock:
            if self._closing:
                return {'ok': not self._archive_faults,
                        'retried': 0, 'failed': 0,
                        'archive_error': self.archive_error}
            seal_retried = False
            seal_failed = False
            if self._archive_seal_failed and self.session_archive is not None:
                retry_seal = getattr(self.session_archive, 'retry_seal', None)
                if callable(retry_seal):
                    seal_retried = True
                    try:
                        retry_seal()
                    except Exception as exc:
                        seal_failed = True
                        with self._lock:
                            self._archive_seal_failed = True
                            self.archive_error = ('Recording could not be sealed: '
                                                  + str(exc))
                        self.diagnostics.event('archive_seal_retry_error',
                                               error=str(exc))
                    else:
                        with self._lock:
                            self._archive_seal_failed = False
                            self._recording_sealed = True
                            if not self._archive_faults:
                                self.archive_error = None
                        self.diagnostics.event('archive_seal_retry_ok')
            with self._lock:
                operations = list(self._archive_fault_ops.items())
            retry = getattr(self.session_archive, 'retry', None)
            if not operations:
                ok = (not self._archive_faults and not seal_failed
                      and not self._archive_seal_failed)
                return {'ok': ok, 'retried': 0, 'failed': 0,
                        'seal_retried': seal_retried,
                        'archive_error': self.archive_error}
            if not callable(retry):
                return {'ok': False, 'retried': 0, 'failed': len(operations),
                        'seal_retried': seal_retried,
                        'archive_error': self.archive_error}
            retried = failed = 0
            for turn_id, (method, args, kwargs) in operations:
                try:
                    retry(turn_id, method, *args, **kwargs)
                except Exception as exc:
                    failed += 1
                    with self._lock:
                        self._archive_faults.add(turn_id)
                        if not self._archive_seal_failed:
                            self.archive_error = 'Recording could not be saved: ' + str(exc)
                    self.diagnostics.event('archive_retry_error', turn_id=turn_id,
                                           method=method, error=str(exc))
                else:
                    retried += 1
                    self._clear_archive_fault(turn_id)
                    self.diagnostics.event('archive_retry_ok', turn_id=turn_id,
                                           method=method)
            return {'ok': (failed == 0 and not self._archive_faults
                           and not self._archive_seal_failed),
                    'retried': retried, 'failed': failed,
                    'seal_retried': seal_retried,
                    'archive_error': self.archive_error}

    @staticmethod
    def _archive_retryable(method):
        # Audio append is not idempotent after a partial write; retrying it
        # could duplicate samples. Request/finalization metadata is safe.
        return method in ('record_request', 'finish_generation', 'finish_playback')

    def _archive_call(self, job, method, *args, **kwargs):
        if job.archive is None:
            return
        if self._archive_method_done(job, method):
            # The cancelled-before-playback path can reach finish_generation
            # twice. Treat archive finalization as idempotent instead of
            # permanently faulting a healthy turn.
            return
        try:
            result = getattr(job.archive, method)(*args, **kwargs)
        except Exception as exc:
            retry = getattr(self.session_archive, 'retry', None)
            if self._archive_retryable(method) and callable(retry):
                try:
                    result = retry(job.id, method, *args, **kwargs)
                except Exception as retry_exc:
                    self._archive_failure(job, method, args, kwargs,
                                          retry_exc, retried=True)
                    return None
                self._mark_archive_method_done(job, method)
                self._clear_archive_fault(job.id)
                self.diagnostics.event('archive_retry_ok', turn_id=job.id,
                                       method=method)
                return result
            self._archive_failure(job, method, args, kwargs, exc)
            return None
        self._mark_archive_method_done(job, method)
        return result

    def _close_job_half(self, job, generation=False):
        with self._lock:
            (job.generation_closed if generation else job.playback_closed).set()
            if job.generation_closed.is_set() and job.playback_closed.is_set():
                self._pending_jobs.pop(job.id, None)
                if job.id not in self._archive_faults:
                    self._archive_pending.discard(job.id)

    def _archive_sealed(self):
        return self._recording_sealed or bool(getattr(self.session_archive, 'sealed', False))

    def _require_recording_open(self):
        if self._closing:
            raise RuntimeError('The voice app is shutting down.')
        if self._archive_sealed():
            raise ArchiveSealedError('This recording is finalized. Start a new session to continue.')

    def seal_archive(self, expected_session):
        """Atomically fence new activity after verifying the exact drained session."""
        if self._archive_fault_ops or self._archive_seal_failed:
            # A transient failure may have cleared since the turn ended. Give
            # the archive one explicit retry before refusing to seal.
            self.retry_archive()
        if expected_session is not None:
            if (not isinstance(expected_session, str) or not expected_session
                    or len(expected_session) > 4096 or '\x00' in expected_session
                    or not Path(expected_session).is_absolute()):
                raise ValueError('Expected session must be an absolute local path or null')
            expected = Path(expected_session).resolve()
        else:
            expected = None
        with self._lock:
            actual = self.session_archive.folder.resolve() if self.session_archive is not None else None
            if actual != expected:
                raise ValueError('Recording session identity differs')
            if (self.mic_on or self._active is not None or self._pending_jobs
                    or bool(getattr(self.player, 'playing', False)) or self._archive_pending
                    or self.archive_error or self.status not in {'listening', 'error'}):
                raise RuntimeError('Turn off the microphone and wait for the reply to finish.')
            if self.session_archive is not None:
                try:
                    self.session_archive.seal()
                except Exception as exc:
                    self._archive_seal_failed = True
                    self.archive_error = 'Recording could not be sealed: ' + str(exc)
                    raise
            self._archive_seal_failed = False
            self.archive_error = None if not self._archive_faults else self.archive_error
            self._recording_sealed = True
            return {'ok': True, 'archive_session': str(actual) if actual is not None else None,
                    'archive_sealed': True}
