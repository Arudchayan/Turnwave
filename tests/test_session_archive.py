import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import wave
from types import SimpleNamespace

import numpy as np
import pytest

import src.session_archive as session_archive
from src.session_archive import SessionArchive, sanitize_url


def result(**kwargs):
    fields = dict(text='A clear reply.', error=None, finish_reason='stop',
                  cancel=threading.Event(), audio_samples=4, ttft=0.25)
    fields.update(kwargs)
    return SimpleNamespace(**fields)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def test_exact_inputs_exclusive_paths_and_requests(tmp_path):
    session = SessionArchive(tmp_path / 'recorded')
    original = b'RIFF exact input bytes including unknown chunks\x00\xff'
    turn = session.begin_turn(7, original, first=True)
    payload = {'messages': [{'content': 'Café\nexact', 'role': 'user'}],
               'nested': {'max_tokens': 512, 'extra': None}}
    turn.record_request(payload)
    assert (turn.folder / 'input.wav').read_bytes() == original
    assert load(turn.folder / 'request.json') == payload
    with pytest.raises(FileExistsError):
        turn.record_request({'changed': True})
    with pytest.raises(FileExistsError):
        session.begin_turn(7, b'different', False)
    with pytest.raises(FileExistsError):
        SessionArchive(session.folder)
    with pytest.raises(ValueError):
        session.begin_turn('../escape', b'', False)
    assert not (tmp_path / 'escape').exists()
    assert load(turn.folder / 'request.json') == payload


@pytest.mark.parametrize('playback_first', [False, True])
def test_readable_incremental_audio_finalization_and_hashes(tmp_path, playback_first):
    turn = SessionArchive(tmp_path / 'recorded').begin_turn('one', b'', False)
    all_samples = np.array([-2, -1, -.25, 0, .25, 1, 2], dtype=np.float32)
    consumed = 0
    for chunk in [all_samples[:2], all_samples[2:3], all_samples[3:]]:
        turn.write_audio(chunk)
        consumed += len(chunk)
        # Reader can open it while generation remains active.
        with wave.open(str(turn.folder / 'generated.wav'), 'rb') as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (24000, 1, 2)
            assert wav.getnframes() == consumed
            actual = np.frombuffer(wav.readframes(consumed), dtype='<i2')
        expected = np.clip(np.rint(np.clip(all_samples[:consumed], -1, 1) * 32768), -32768, 32767).astype('<i2')
        np.testing.assert_array_equal(actual, expected)
        assert (turn.folder / 'generated.f32').read_bytes() == all_samples[:consumed].astype('<f4').tobytes()
    assert not (turn.folder / 'manifest.json').exists()
    assert not turn.status()['checkpoint_safe']
    if playback_first:
        turn.finish_playback(3, True)
        assert not turn.status()['checkpoint_safe']
        turn.finish_generation(result(audio_samples=7))
    else:
        turn.finish_generation(result(audio_samples=7))
        assert not turn.status()['checkpoint_safe']
        turn.finish_playback(3, True)
    status = load(turn.folder / 'status.json')
    assert status['state'] == 'finalized'
    assert status['checkpoint_safe']
    assert status['generated_samples'] == 7
    assert status['played_samples'] == 3
    assert status['playback']['cancelled']
    roster = load(turn.folder / 'manifest.json')['files']
    assert set(roster) == {'input.wav', 'turn.json', 'generated.wav', 'generated.f32', 'generation.json', 'playback.json'}
    for name, entry in roster.items():
        data = (turn.folder / name).read_bytes()
        assert entry == {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    with pytest.raises(RuntimeError):
        turn.write_audio(np.ones(1))
    with pytest.raises(RuntimeError):
        turn.finish_generation(result())
    with pytest.raises(RuntimeError):
        turn.finish_playback(7, False)
    assert not (turn.folder / 'READY').exists()


def test_cancelled_partial_generation_and_playback_error_preserved(tmp_path):
    turn = SessionArchive(tmp_path / 'recorded').begin_turn('partial', b'input', True)
    turn.write_audio(np.array([0.1, -0.2], dtype=np.float32))
    cancelled = threading.Event()
    cancelled.set()
    turn.finish_generation(result(text='Partial', cancel=cancelled, error='transport failed'))
    turn.finish_playback(1, True, error='speaker disconnected')
    status = turn.status()
    assert status['generation']['text'] == 'Partial'
    assert status['generation']['cancelled']
    assert status['generation']['error'] == 'transport failed'
    assert status['playback']['error'] == 'speaker disconnected'
    assert status['checkpoint_safe']  # Finished failed evidence, not a successful reply.


def test_empty_test_turn_missing_audio_is_explicit(tmp_path):
    turn = SessionArchive(tmp_path / 'recorded').begin_turn('test', b'', False, test=True)
    turn.write_audio(np.array([], dtype=np.float32))
    turn.finish_generation(result(text='', error='no audio', audio_samples=0))
    turn.finish_playback(0, False)
    assert load(turn.folder / 'turn.json')['test']
    assert not (turn.folder / 'generated.wav').exists()
    assert not turn.status()['generation']['audio_present']
    assert turn.status()['generation']['error'] == 'no audio'


def test_invalid_audio_cannot_damage_existing_partial(tmp_path):
    turn = SessionArchive(tmp_path / 'recorded').begin_turn('one', b'', True)
    turn.write_audio(np.array([0.2], dtype=np.float32))
    original = (turn.folder / 'generated.wav').read_bytes()
    for bad in [np.array([np.nan]), np.array([[0.5]])]:
        with pytest.raises(ValueError):
            turn.write_audio(bad)
    assert (turn.folder / 'generated.wav').read_bytes() == original
    with pytest.raises(ValueError):
        turn.finish_playback(-1, False)
    assert not (turn.folder / 'playback.json').exists()
    turn.finish_generation(result())
    turn.finish_playback(1, False)


def test_process_exit_preserves_readable_partial_without_claiming_final(tmp_path):
    folder = tmp_path / 'crashed'
    script = '''
import os, sys
import numpy as np
from src.session_archive import SessionArchive
turn = SessionArchive(sys.argv[1]).begin_turn('partial', b'original', True)
turn.write_audio(np.array([0.25, -0.25, 0.5], dtype=np.float32))
os._exit(17)
'''
    run = subprocess.run([sys.executable, '-c', script, str(folder)],
                         cwd=Path(__file__).resolve().parents[1], capture_output=True)
    assert run.returncode == 17, run.stderr.decode(errors='replace')
    turn_folder = folder / 'turn-partial'
    with wave.open(str(turn_folder / 'generated.wav'), 'rb') as wav:
        assert wav.getnframes() == 3
        assert len(wav.readframes(3)) == 6
    assert not load(turn_folder / 'status.json')['checkpoint_safe']
    assert not (turn_folder / 'generation.json').exists()
    assert not (turn_folder / 'manifest.json').exists()
    np.testing.assert_array_equal(np.fromfile(turn_folder / 'generated.f32', dtype='<f4'),
                                  np.array([0.25, -0.25, 0.5], dtype=np.float32))


def test_native_pcm16_roundtrip_and_exact_float_stream(tmp_path):
    turn = SessionArchive(tmp_path / 'recorded').begin_turn('one', b'', True)
    native = np.array([-32768, -1, 0, 1, 32767], dtype='<i2')
    decoded = native.astype(np.float32) / 32768
    arbitrary = np.array([0.1234567, -0.9876543, 1.0001], dtype=np.float32)
    turn.write_audio(decoded[:2])
    turn.write_audio(decoded[2:])
    turn.write_audio(arbitrary)
    assert (turn.folder / 'generated.f32').read_bytes() == decoded.astype('<f4').tobytes() + arbitrary.astype('<f4').tobytes()
    with wave.open(str(turn.folder / 'generated.wav'), 'rb') as wav:
        np.testing.assert_array_equal(np.frombuffer(wav.readframes(5), dtype='<i2'), native)
    turn.finish_generation(result(audio_samples=8))
    turn.finish_playback(8, False)
    fmt = load(turn.folder / 'generation.json')['generated_audio_format']
    assert fmt == {'authoritative': 'generated.f32', 'dtype': '<f4', 'channels': 1,
                   'sample_rate': 24000, 'samples': 8, 'preview': 'generated.wav'}


def test_cover_request_audio_and_playback_accounting_reconciles(tmp_path):
    session = SessionArchive(tmp_path / 'recorded')
    turn = session.begin_turn('cover', b'input', False)
    cover_request = {'model': '', 'text': 'One moment.',
                     'stream': True, 'modalities': ['audio']}
    answer_request = {'model': '', 'messages': [{'role': 'user', 'content': 'Hi'}],
                      'stream': True}
    session.record_cover_request('cover', cover_request)
    session.record_request('cover', answer_request)
    session.write_cover_audio('cover', np.ones(2400, np.float32) * .1)
    turn.write_audio(np.ones(4800, np.float32) * .2)
    turn.finish_generation(result(audio_samples=4800))
    turn.finish_playback(6000, False)
    status = load(turn.folder / 'status.json')
    assert turn.cover_requests() == [cover_request]
    assert turn.requests() == [answer_request]
    assert status['generated_samples'] == 4800
    assert status['cover_samples'] == 2400
    assert status['total_generated_samples'] == 7200
    assert status['played_samples'] == 6000
    assert status['cover_played_samples'] == 2400
    assert status['answer_played_samples'] == 3600
    assert status['accounting']['reconciled']
    assert status['accounting']['overplayed_samples'] == 0
    with wave.open(str(turn.folder / 'cover.wav'), 'rb') as reader:
        assert reader.getnframes() == 2400 and reader.getframerate() == 24000
    assert (turn.folder / 'cover.f32').stat().st_size == 2400 * 4
    roster = load(turn.folder / 'manifest.json')['files']
    assert {'cover.wav', 'cover.f32', 'cover-request.json'} <= set(roster)
    # The explicit share is accepted too and is idempotent on retry.
    assert turn.finish_playback(6000, False, cover_played_samples=2400) is None
    assert load(turn.folder / 'playback.json')['answer_played_samples'] == 3600


def test_cover_audio_bypassing_the_archive_is_reported_not_hidden(tmp_path):
    session = SessionArchive(tmp_path / 'recorded')
    turn = session.begin_turn('unarchived-cover', b'', False)
    turn.write_audio(np.ones(1000, np.float32) * .1)
    turn.finish_generation(result(audio_samples=1000))
    turn.finish_playback(1500, False)
    status = load(turn.folder / 'status.json')
    assert status['played_samples'] == 1500
    assert status['generated_samples'] == 1000
    assert status['accounting']['overplayed_samples'] == 500
    assert status['accounting']['reconciled'] is False


def test_seal_retries_after_a_transient_marker_failure(tmp_path, monkeypatch):
    session = SessionArchive(tmp_path / 'recorded')
    turn = session.begin_turn('one', b'', False)
    turn.finish_generation(result(audio_samples=0))
    turn.finish_playback(0, False)
    original = session_archive._atomic_json
    calls = []

    def flaky(path, value):
        if path.name == 'sealed.json' and not calls:
            calls.append(path)
            # Simulate an older writer dying after creating a partial file.
            (path.parent / 'sealed.json.tmp').write_text('{"partial":',
                                                         encoding='utf-8')
            raise OSError('transient disk failure')
        return original(path, value)

    monkeypatch.setattr(session_archive, '_atomic_json', flaky)
    with pytest.raises(OSError, match='transient'):
        session.seal()
    # A failed seal persists a fence even though no final marker was written.
    assert session.sealed
    assert not (session.folder / 'sealed.json').exists()
    assert (session.folder / 'sealed.json.failed').exists()
    assert session.seal()['sealed'] is True
    assert session.sealed
    assert not (session.folder / 'sealed.json.failed').exists()


def test_retry_seal_recovers_an_unparseable_leftover_marker(tmp_path):
    session = SessionArchive(tmp_path / 'recorded')
    turn = session.begin_turn('one', b'', False)
    turn.finish_generation(result(audio_samples=0))
    turn.finish_playback(0, False)
    (session.folder / 'sealed.json').write_text('{', encoding='utf-8')
    assert session.retry_seal(attempts=1, retry_delay=0)['sealed'] is True
    assert list(session.folder.glob('sealed.json.invalid.*'))
    assert session.sealed


def test_concurrent_seal_calls_are_serialized(tmp_path):
    session = SessionArchive(tmp_path / 'recorded')
    turn = session.begin_turn('one', b'', False)
    turn.finish_generation(result(audio_samples=0))
    turn.finish_playback(0, False)
    barrier = threading.Barrier(2)
    results, errors = [], []

    def seal():
        barrier.wait()
        try:
            results.append(session.seal())
        except Exception as exc:  # pragma: no cover - assertion below reports it
            errors.append(exc)

    threads = [threading.Thread(target=seal) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2)
    assert not errors
    assert len(results) == 2 and all(result['sealed'] for result in results)


def test_generation_and_playback_retry_after_transient_commit_failures(
        tmp_path, monkeypatch):
    session = SessionArchive(tmp_path / 'recorded')
    turn = session.begin_turn('retry', b'', False)
    turn.write_audio(np.ones(2400, np.float32) * .1)
    original = session_archive._atomic_json
    failures = {'generation.json': 1, 'playback.json': 1}

    def flaky(path, value):
        if failures.get(path.name, 0):
            failures[path.name] -= 1
            (path.parent / (path.name + '.tmp')).write_text('{"partial":',
                                                            encoding='utf-8')
            raise OSError('transient disk failure')
        return original(path, value)

    monkeypatch.setattr(session_archive, '_atomic_json', flaky)
    result_value = result(audio_samples=2400)
    with pytest.raises(OSError, match='transient'):
        turn.finish_generation(result_value)
    assert not (turn.folder / 'generation.json').exists()
    assert turn.finish_generation(result_value) is None
    with pytest.raises(OSError, match='transient'):
        turn.finish_playback(2400, False)
    assert not (turn.folder / 'playback.json').exists()
    assert turn.finish_playback(2400, False) is None
    assert turn.status()['checkpoint_safe']


def test_concurrent_archive_finalization_retries_do_not_double_write(tmp_path):
    session = SessionArchive(tmp_path / 'recorded')
    turn = session.begin_turn('concurrent', b'', False)
    turn.write_audio(np.ones(2400, np.float32) * .1)
    errors, results = [], []

    def run(method, *args):
        barrier.wait()
        try:
            results.append(session.retry('concurrent', method, *args))
        except Exception as exc:  # pragma: no cover - assertion below reports it
            errors.append(exc)

    barrier = threading.Barrier(2)
    threads = [threading.Thread(target=run,
                                args=('finish_generation', result(audio_samples=2400)))
               for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2)
    assert not errors and results == [None, None]
    assert len(turn.requests()) == 0
    assert load(turn.folder / 'generation.json')['generated_samples'] == 2400

    barrier = threading.Barrier(2)
    threads = [threading.Thread(target=run, args=('finish_playback', 2400, False))
               for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2)
    assert not errors and results == [None, None, None, None]
    status = load(turn.folder / 'status.json')
    assert status['checkpoint_safe'] and status['played_samples'] == 2400


def test_provenance_helpers_strip_userinfo_and_query_secrets(tmp_path):
    session = SessionArchive(tmp_path / 'recorded')
    saved = session.write_provenance({
        'backend': 'http://alice:s3cret@127.0.0.1:8080/v1?api_key=topsecret&safe=1',
        'agent': {'url': 'wss://bob:hunter2@example.test/ws?token=abc'},
        'note': 'see https://user:pass@example.test/path',
        'headers': {'Authorization': 'Bearer super-secret'},
    })
    disk = load(session.folder / 'provenance.json')
    assert disk == saved
    raw = json.dumps(disk)
    for secret in ('alice', 's3cret', 'topsecret', 'bob', 'hunter2',
                   'user:pass@', 'super-secret', 'token=abc'):
        assert secret not in raw
    assert disk['backend'].startswith('http://127.0.0.1:8080/v1?')
    assert disk['agent']['url'] == 'wss://example.test/ws?token=[redacted]'
    assert disk['note'] == 'see https://example.test/path'
    assert disk['headers']['Authorization'] == '[redacted]'
    assert sanitize_url('alice:pw@host:8080/path') == 'host:8080/path'


def test_legacy_app_provenance_is_scrubbed_before_recording(tmp_path):
    folder = tmp_path / 'recorded'
    session = SessionArchive(folder)
    # Simulate app.main()'s legacy writer: it opens provenance.json directly
    # and records LOCALVOICE_SERVER verbatim.
    (folder / 'provenance.json').write_text(json.dumps({
        'backend': 'http://alice:s3cret@127.0.0.1:8080/v1',
        'scope': 'legacy writer',
    }), encoding='utf-8')
    session.begin_turn('one', b'', False)
    saved = load(folder / 'provenance.json')
    assert saved['backend'] == 'http://127.0.0.1:8080/v1'
    assert saved['scope'] == 'legacy writer'
    raw = (folder / 'provenance.json').read_text(encoding='utf-8')
    assert 'alice' not in raw and 's3cret' not in raw
