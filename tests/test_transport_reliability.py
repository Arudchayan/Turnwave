"""Focused reliability/privacy regressions for transport and diagnostics."""
import json
import logging
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from client import ServerClient, Turn
from diagnostics import (Diagnostics, HistoryFileHandler, prune_history,
                         redact_fields)


class SilentResponse:
    """A response whose socket never delivers a byte before the deadline."""

    def __init__(self):
        self.close_calls = 0

    def read1(self, size):
        raise TimeoutError('simulated silent socket')

    def close(self):
        self.close_calls += 1


class ChattyResponse:
    """A response that keeps delivering valid events and never finishes."""

    def __init__(self):
        self.close_calls = 0

    def read1(self, size):
        return b'data: {"choices":[{"delta":{}}]}\n\n'

    def close(self):
        self.close_calls += 1


def test_server_stream_total_deadline_sets_error_and_releases_lock():
    client = ServerClient(deadline=.05)
    response = SilentResponse()
    client._post = lambda payload: response
    turn = Turn()
    client.chat_turn(b'wav', turn, True)
    assert 'timed out' in turn.error.lower()
    assert turn.done.is_set() and turn._response is None
    assert response.close_calls == 1
    assert client.request_lock.acquire(blocking=False)
    client.request_lock.release()


def test_server_total_deadline_expires_while_events_continue():
    client = ServerClient(deadline=.05)
    response = ChattyResponse()
    client._post = lambda payload: response
    turn = Turn()
    client.chat_turn(b'wav', turn, True)
    assert 'timed out' in turn.error.lower()
    assert turn.done.is_set() and response.close_calls == 1



def test_diagnostics_redacts_transcript_fields_by_default(tmp_path):
    path = tmp_path / 'events.jsonl'
    diag = Diagnostics(path)
    returned = diag.event('jarvis_asr', text='secret words',
                          transcript={'raw': 'secret transcript'},
                          reply='secret reply', input_s=.5,
                          nested={'search_query': 'secret search'})
    diag.close()
    assert returned['text'] == '[redacted]'
    assert returned['transcript'] == '[redacted]'
    assert returned['reply'] == '[redacted]'
    assert returned['input_s'] == .5
    assert returned['nested']['search_query'] == '[redacted]'
    raw = path.read_text(encoding='utf-8')
    assert 'secret words' not in raw
    assert 'secret transcript' not in raw
    assert 'secret reply' not in raw
    assert 'secret search' not in raw


def test_diagnostics_can_explicitly_disable_redaction(tmp_path):
    path = tmp_path / 'events.jsonl'
    diag = Diagnostics(path, redact=False)
    diag.event('manual_experiment', text='kept for this run')
    diag.close()
    assert 'kept for this run' in path.read_text(encoding='utf-8')


def test_diagnostics_honors_the_measurement_env_opt_in_on_disk(tmp_path,
                                                               monkeypatch):
    monkeypatch.setenv('LOCALVOICE_LOG_TRANSCRIPTS', '1')
    path = tmp_path / 'events.jsonl'
    diag = Diagnostics(path)  # app.py builds this without passing redact=
    record = diag.event('jarvis_asr', text='measured transcript',
                        reply='measured reply', input_s=.5)
    diag.close()
    assert record['text'] == 'measured transcript'
    saved = path.read_text(encoding='utf-8')
    assert 'measured transcript' in saved and 'measured reply' in saved


def test_diagnostics_explicit_redaction_overrides_the_env_opt_in(tmp_path,
                                                                 monkeypatch):
    monkeypatch.setenv('LOCALVOICE_LOG_TRANSCRIPTS', '1')
    path = tmp_path / 'events.jsonl'
    diag = Diagnostics(path, redact=True)
    diag.event('manual_experiment', text='must stay private')
    diag.close()
    saved = path.read_text(encoding='utf-8')
    assert 'must stay private' not in saved
    assert '[redacted]' in saved


def test_history_handler_redacts_pre_serialized_trace_records(tmp_path):
    path = tmp_path / 'traces.jsonl'
    handler = HistoryFileHandler(path, maxBytes=2_000_000, backupCount=0,
                                 encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(message)s'))
    message = json.dumps({'user_text': 'secret question',
                          'reply_text': 'secret answer', 'ok': 1})
    handler.handle(logging.LogRecord('localvoice.trace', logging.INFO,
                                     '', 0, message, (), None))
    handler.close()
    saved = json.loads(path.read_text(encoding='utf-8'))
    assert saved == {'user_text': '[redacted]', 'reply_text': '[redacted]',
                     'ok': 1}


def test_redact_fields_matches_suffixes_and_nested_values():
    value = {'source_text': 'x', 'answer_notes': 'y', 'text_chars': 3,
             'error': 'safe', 'items': [{'transcript': 'z'}]}
    assert redact_fields(value) == {
        'source_text': '[redacted]', 'answer_notes': '[redacted]',
        'text_chars': 3, 'error': 'safe',
        'items': [{'transcript': '[redacted]'}]}


def test_prune_history_only_touches_matching_rotated_files(tmp_path):
    for index in range(5):
        path = tmp_path / ('app.jsonl.%d.dead' % index)
        path.write_text(str(index), encoding='utf-8')
        os.utime(path, (1000 + index, 1000 + index))
    unrelated = tmp_path / 'other.log'
    unrelated.write_text('keep', encoding='utf-8')
    removed = prune_history(tmp_path, prefix='app.jsonl', keep=2)
    assert len(removed) == 3
    assert sorted(path.name for path in tmp_path.glob('app.jsonl.*')) == [
        'app.jsonl.3.dead', 'app.jsonl.4.dead']
    assert unrelated.exists()


def test_prune_history_age_limit_keeps_recent_files(tmp_path):
    old = tmp_path / 'app.jsonl.old'
    old.write_text('old', encoding='utf-8')
    os.utime(old, (1000, 1000))
    recent = tmp_path / 'app.jsonl.recent'
    recent.write_text('recent', encoding='utf-8')
    removed = prune_history(tmp_path, prefix='app.jsonl', keep=10,
                            max_age_s=60)
    assert removed == [old]
    assert recent.exists()
