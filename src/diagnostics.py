"""Bounded in-memory diagnostics with lossless, rotating disk history.

No microphone audio is stored by this component. Transcript-like fields
(`text`, `transcript`, `reply`, `query`, `prompt`, expert notes and similar)
are redacted before they reach the in-memory ring or disk history by default;
callers that explicitly need text for a diagnostic experiment can construct
`Diagnostics(..., redact=False)` or `HistoryFileHandler(..., redact=False)`.

Rotation preserves every prior file under a unique name. This component never
deletes history automatically; `prune_history()` / `HistoryFileHandler.prune()`
are opt-in retention helpers for callers that own a bounded log directory.
"""
import collections
import glob
import json
import hashlib
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import threading
import time
import uuid


_SENSITIVE_KEYS = frozenset({
    'answer', 'asr', 'asr_text', 'command', 'content', 'expert',
    'expert_notes', 'expert_text', 'messages', 'notes', 'output_text',
    'prompt', 'query', 'reply', 'reply_text', 'response_text', 'search',
    'search_query', 'search_text', 'source_text', 'speech', 'spoken',
    'text', 'transcript', 'transcripts', 'transcription', 'utterance',
    'user', 'user_text',
})
_SENSITIVE_SUFFIXES = ('_notes', '_prompt', '_query', '_reply', '_text',
                       '_transcript')


def _sensitive(key):
    key = str(key).lower()
    return key in _SENSITIVE_KEYS or key.endswith(_SENSITIVE_SUFFIXES)


def transcript_logging_enabled(default=False):
    """Read the explicit measurement opt-in for on-disk transcript text."""
    value = os.getenv('LOCALVOICE_LOG_TRANSCRIPTS')
    if value is None:
        return bool(default)
    return value.strip().lower() in ('1', 'true', 'yes', 'on')


def redact_fields(value):
    """Recursively replace transcript-like fields with a stable marker."""
    if isinstance(value, dict):
        return {key: ('[redacted]' if _sensitive(key) else redact_fields(item))
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_fields(item) for item in value]
    return value


def source_fingerprint():
    """Record source hashes at startup so later edits cannot blur provenance."""
    folder=Path(__file__).resolve().parent
    return {path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(folder.glob('*.py'))}


class HistoryFileHandler(RotatingFileHandler):
    """Rotate into unique history files; automatic rotation never prunes.

    `redact=True` (the default) parses JSON log records and removes
    transcript-like fields. Direct callers that write pre-serialized trace
    JSON receive the same redaction without changing their call sites.
    `prune()` is an explicit opt-in retention helper, never automatic.
    """

    def __init__(self, filename, *args, redact=True, **kwargs):
        # The handler keeps redaction on unless the caller explicitly opts
        # out; Diagnostics resolves LOCALVOICE_LOG_TRANSCRIPTS and passes it.
        self.redact = bool(redact)
        super().__init__(filename, *args, **kwargs)

    def emit(self, record):
        if self.redact:
            record = self._redacted_record(record)
        super().emit(record)

    @staticmethod
    def _redacted_record(record):
        try:
            value = json.loads(record.getMessage())
        except (TypeError, ValueError):
            return record
        if not isinstance(value, (dict, list)):
            return record
        message = json.dumps(redact_fields(value), ensure_ascii=True,
                             allow_nan=False)
        clone = logging.LogRecord(record.name, record.levelno, record.pathname,
                                  record.lineno, message, (), record.exc_info)
        clone.created = record.created
        clone.msecs = record.msecs
        clone.relativeCreated = record.relativeCreated
        return clone

    def doRollover(self):
        if self.stream:
            self.stream.close()
            self.stream = None
        path = Path(self.baseFilename)
        if path.exists():
            destination = path.with_name(path.name + '.' + str(time.time_ns()) + '.' + uuid.uuid4().hex[:8])
            path.rename(destination)
        if not self.delay:
            self.stream = self._open()

    def prune(self, keep=20, max_age_s=None):
        """Opt-in retention for this handler's rotated files only."""
        return prune_history(Path(self.baseFilename).parent,
                             prefix=Path(self.baseFilename).name,
                             keep=keep, max_age_s=max_age_s)


def prune_history(folder, *, prefix=None, keep=20, max_age_s=None):
    """Delete the oldest rotated files while retaining the newest `keep`.

    Only files whose names start with `prefix` are considered, so unrelated
    experiments in the same folder are never touched. The active base file is
    always retained. Returns the deleted paths.
    """
    folder = Path(folder)
    if not folder.is_dir():
        return []
    keep = max(0, int(keep))
    pattern = (glob.escape(str(prefix)) + '.*') if prefix else '*'
    candidates = []
    for path in folder.glob(pattern):
        if not path.is_file() or path.is_symlink():
            continue
        if prefix and path.name == str(prefix):
            continue
        try:
            candidates.append((path.stat().st_mtime, path))
        except OSError:
            continue
    candidates.sort(key=lambda item: item[0], reverse=True)
    removed = []
    now = time.time()
    for index, (modified, path) in enumerate(candidates):
        expired = max_age_s is not None and now - modified > float(max_age_s)
        if index < keep and not expired:
            continue
        try:
            path.unlink()
            removed.append(path)
        except OSError:
            continue
    return removed


class Diagnostics:
    def __init__(self, path=None, redact=None):
        self._events = collections.deque(maxlen=200)
        self._lock = threading.Lock()
        self._handler = None
        # `redact=None` honors LOCALVOICE_LOG_TRANSCRIPTS (the documented
        # measurement opt-in); an explicit True/False is never overridden.
        self.redact = (not transcript_logging_enabled(False)
                       if redact is None else bool(redact))
        if path:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._handler = HistoryFileHandler(path, maxBytes=2_000_000,
                                               backupCount=0, encoding='utf-8',
                                               redact=self.redact)
            self._handler.setFormatter(logging.Formatter('%(message)s'))

    def event(self, event, **fields):
        record = dict(ts=round(time.time(), 3), pid=os.getpid(), event=event, **fields)
        if self.redact:
            record = redact_fields(record)
        with self._lock:
            self._events.append(record)
            if self._handler:
                message = json.dumps(record, ensure_ascii=True, allow_nan=False)
                self._handler.handle(logging.LogRecord('localvoice', logging.INFO, '', 0, message, (), None))
        return record

    def recent(self, limit=40):
        with self._lock:
            return list(self._events)[-limit:]

    def prune(self, keep=20, max_age_s=None):
        """Opt-in retention for this instance's rotated history files."""
        with self._lock:
            if self._handler is None:
                return []
            return self._handler.prune(keep=keep, max_age_s=max_age_s)

    def close(self):
        with self._lock:
            if self._handler:
                self._handler.close()
                self._handler = None
