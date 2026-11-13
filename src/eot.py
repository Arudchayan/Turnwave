"""End-of-turn scoring and a bounded re-query policy.

Smart Turn v3.2 is an 8M-parameter Whisper-Tiny classifier that scores the last
8 seconds of user audio. The app enables it as the completion sidecar on the
reversible LFM3 path; the class and policy stay small enough to unit-test
without a model, which keeps the integration honest.

Echo/timing alignment
---------------------
The standard echo profile keeps a 300 ms acoustic tail, which the default
1100 ms first query clears. The opt-in ``long`` profile extends the frontend
tail to 1500 ms for reverberant rooms/device buffers. In the shipped
half-duplex mode the app gates microphone capture while TTS is audible, so the
long tail is handled by that guard rather than by EOT: EOT still queries at
1100 ms and caps a turn at 2000 ms. Do not rely on these timings for
full-duplex operation unless the frontend reports at least ~15 dB measured
ERLE (see ``DuplexFrontend.echo_metrics``); below that threshold residual echo
can look like a near-end completion.
"""
import os

import numpy as np

# An early 300 ms first query sits inside the measured echo tail and inside the
# VAD-expanded sentence pauses of long prompts: the classifier scores the end
# of a sentence as complete even when the speaker has not finished. The public
# pause evaluation leaves 171/464 mid-turn pauses exposed at a 600 ms floor and
# only 62/464 at 1100 ms, with no false cut-offs in the measured 560-980 ms
# band. Waiting 1100 ms also clears the standard 300 ms echo tail. Both values
# are env overridable so the app can tune them without changing this module.
DEFAULT_FIRST_QUERY_MS = 1100
DEFAULT_MIN_COMMIT_MS = 1100
DEFAULT_TIMEOUT_MS = 2000
MAX_TIMEOUT_MS = 2000


def _env_int(name, default):
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return int(default)


class SmartTurnScorer:
    """Lazy ONNX scorer; imports heavy dependencies only when constructed."""

    def __init__(self, model_path=None, session=None, feature_extractor=None):
        if session is not None and feature_extractor is not None:
            self.session = session
            self.features = feature_extractor
            self.model_path = model_path
            return
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import WhisperFeatureExtractor
        if model_path is None:
            model_path = hf_hub_download('pipecat-ai/smart-turn-v3',
                                         'smart-turn-v3.2-cpu.onnx')
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=options)
        self.features = WhisperFeatureExtractor(chunk_length=8)
        self.model_path = model_path

    def score(self, audio, sample_rate=16000):
        audio = np.asarray(audio, dtype=np.float32).ravel()
        if sample_rate != 16000:
            positions = np.arange(round(len(audio) * 16000 / sample_rate)) * sample_rate / 16000
            audio = np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)
        limit = 8 * 16000
        if len(audio) > limit:
            audio = audio[-limit:]
        elif len(audio) < limit:
            audio = np.pad(audio, (limit - len(audio), 0), mode='constant')
        inputs = self.features(
            audio, sampling_rate=16000, return_tensors='np',
            padding='max_length', max_length=limit, truncation=True,
            do_normalize=True)
        features = inputs.input_features.squeeze(0).astype(np.float32)[None]
        output = self.session.run(None, {'input_features': features})[0]
        return float(output[0][0])


class CompletionPolicy:
    """Re-query a completion scorer while silence lasts, then time out.

    ``update`` is driven by the app's audio clock. It returns ``None`` while
    there is nothing to decide, ``'hold'`` to keep waiting, or ``'commit'`` to
    release the turn. A scorer is queried at most once per ``step_ms`` so a
    20 ms capture loop does not run a model on every block.

    ``first_query_ms`` and ``min_commit_ms`` are deliberately separate. The
    first score is useful evidence, but a confident score early in a pause is
    not sufficient: TTS sentence pauses and VAD hangover regularly leave
    560-980 ms of quiet inside a continuing utterance, and Smart Turn scores
    those sentence endings as complete (0.9-0.99). The default first query is
    therefore 1100 ms, past the measured 300 ms echo tail and that pause band,
    and no score can commit before ``min_commit_ms``. Committing only after that floor lets the
    policy re-query and lets resumed speech reset the wait. ``min_commit_ms``
    defaults to ``first_query_ms`` so explicit legacy schedules keep their
    timing; callers that want an earlier query as evidence can still set a
    later commit floor.

    ``timeout_ms`` defaults to 2000 ms and is capped at ``MAX_TIMEOUT_MS``
    (2000 ms) for constructor values and later assignments. Historically the
    constructor default was 1000 ms, which made the bare
    ``CompletionPolicy(scorer)`` raise because the default first query is
    1100 ms. Environment overrides are capped before validation so a stale
    deployment value cannot install a cap beyond the shipped 2000 ms.
    """

    def __init__(self, scorer, threshold=.7, first_threshold=.9,
                 first_query_ms=None, step_ms=200, timeout_ms=None,
                 min_commit_ms=None):
        if not 0 <= threshold <= 1 or not 0 <= first_threshold <= 1:
            raise ValueError('thresholds must be in [0, 1]')
        explicit_query = first_query_ms is not None
        if first_query_ms is None:
            # Environment overrides are capped before validation: deployment
            # values beyond the shipped 2000 ms cap cannot extend a turn.
            first_query_ms = min(MAX_TIMEOUT_MS,
                                 _env_int('LOCALVOICE_EOT_FIRST_QUERY_MS',
                                          DEFAULT_FIRST_QUERY_MS))
        if timeout_ms is None:
            timeout_ms = DEFAULT_TIMEOUT_MS
        elif (isinstance(timeout_ms, bool)
              or not isinstance(timeout_ms, (int, float))):
            raise ValueError('invalid completion timing')
        timeout_ms = int(timeout_ms)
        if min_commit_ms is None:
            # An explicitly supplied schedule keeps its original meaning: the
            # first query is the commit gate. Default and app-style callers get
            # the separate, later commit floor. The environment override still
            # applies to both so deployment can tune a legacy schedule too.
            fallback = first_query_ms if explicit_query else DEFAULT_MIN_COMMIT_MS
            min_commit_ms = min(
                MAX_TIMEOUT_MS,
                _env_int('LOCALVOICE_EOT_MIN_COMMIT_MS', fallback))
        if (first_query_ms < 0 or step_ms <= 0
                or timeout_ms < first_query_ms
                or not first_query_ms <= min_commit_ms <= timeout_ms):
            raise ValueError('invalid completion timing')
        self.scorer = scorer
        # The first query is deliberately stricter: a mid-turn pause is most
        # likely to look complete near its beginning. Later queries may use the
        # lower threshold because the silence itself is now evidence.
        self.threshold = float(threshold)
        self.first_threshold = float(first_threshold)
        self.first_query_ms = min(int(first_query_ms), MAX_TIMEOUT_MS)
        self.step_ms = int(step_ms)
        self.min_commit_ms = min(int(min_commit_ms), MAX_TIMEOUT_MS)
        self.timeout_ms = int(timeout_ms)
        self.reset()

    @property
    def timeout_ms(self):
        return self._timeout_ms

    @timeout_ms.setter
    def timeout_ms(self, value):
        """Set the completion cap; values above MAX_TIMEOUT_MS are clamped."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError('invalid completion timing')
        value = int(value)
        floor = int(getattr(self, 'min_commit_ms', 0) or 0)
        if value < floor:
            raise ValueError('completion cap cannot precede the commit floor')
        self._timeout_ms = min(value, MAX_TIMEOUT_MS)

    def reset(self):
        self._last_query_ms = None
        self.last_score = None
        self.last_query_ms = None
        self.queries = 0

    def _commit_gate_due(self, silence_ms):
        """True when a query is needed to complete the minimum commit wait."""
        return (silence_ms >= self.min_commit_ms
                and (self._last_query_ms is None
                     or self._last_query_ms < self.min_commit_ms))

    def due(self, silence_ms):
        """True when the policy would query at this silence duration."""
        silence_ms = max(0, int(silence_ms))
        if silence_ms < self.first_query_ms:
            return False
        if self._last_query_ms is None:
            return True
        return (silence_ms - self._last_query_ms >= self.step_ms
                or self._commit_gate_due(silence_ms))

    def update(self, audio, silence_ms, speaking=False):
        if speaking:
            self.reset()
            return None
        silence_ms = max(0, int(silence_ms))
        if silence_ms < self.first_query_ms:
            return None
        if (self._last_query_ms is not None
                and silence_ms - self._last_query_ms < self.step_ms
                and not self._commit_gate_due(silence_ms)):
            return 'hold'
        self._last_query_ms = silence_ms
        self.last_query_ms = silence_ms
        self.last_score = float(self.scorer.score(audio))
        limit = self.first_threshold if self.queries == 0 else self.threshold
        self.queries += 1
        if self.last_score >= limit and silence_ms >= self.min_commit_ms:
            return 'commit'
        if silence_ms >= self.timeout_ms:
            return 'commit'
        return 'hold'

    def snapshot(self):
        return dict(threshold=self.threshold,
                    first_threshold=self.first_threshold,
                    first_query_ms=self.first_query_ms,
                    min_commit_ms=self.min_commit_ms,
                    last_score=self.last_score,
                    last_query_ms=self.last_query_ms, queries=self.queries,
                    timeout_ms=self.timeout_ms)
