"""Contracts for the private-free ASR screen's metrics and ownership guard."""
import hashlib
import importlib.util
import random
from pathlib import Path
import sys

import huggingface_hub
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('lfm3_realtime_asr_bench', ROOT / 'scripts' / 'lfm3_realtime_asr_bench.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_score_normalizes_case_and_punctuation_without_returning_text():
    row = bench.score('Hello, world!', 'hello there world')
    assert row == {'words': 2, 'edits': 1, 'empty': False}
    assert bench.score('hello', '') == {'words': 1, 'edits': 1, 'empty': True}


def test_summary_preserves_failed_cases_and_reference_denominator():
    result = bench.summary([{'words': 2, 'edits': 1, 'empty': False},
                            {'words': 3, 'edits': 0, 'empty': False},
                            {'error': 'TimeoutError'}])
    assert result == {'clips': 3, 'completed': 2, 'errors': 1, 'reference_words': 5,
                      'word_edits': 1, 'corpus_wer': .2, 'sentences_with_errors': 1,
                      'empty': 0}


def test_existing_evidence_is_never_overwritten(tmp_path):
    path = tmp_path / 'evidence.json'
    path.write_text('keep')
    try:
        bench.run('http://127.0.0.1:18122', tmp_path / 'model', '/model', path, 1)
    except FileExistsError:
        pass
    else:
        assert False, 'must refuse to overwrite evidence'
    assert path.read_text() == 'keep'


def test_select_positions_is_reproducible_sorted_and_in_range():
    first = bench.select_positions(100, 10, 7)
    assert first == bench.select_positions(100, 10, 7)
    assert first == sorted(first)
    assert first == sorted(random.Random(7).sample(range(100), 10))
    assert len(set(first)) == 10
    assert all(0 <= position < 100 for position in first)


def test_sample_larger_than_file_raises():
    with pytest.raises(ValueError):
        bench.select_positions(5, 6, 1)


def test_hash_mismatch_raises_naming_both_hashes(tmp_path, monkeypatch):
    path = tmp_path / 'clean.parquet'
    path.write_bytes(b'not the pinned file')
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', lambda *args, **kwargs: str(path))
    with pytest.raises(RuntimeError) as err:
        bench.load_test_clean(500, 1113)
    message = str(err.value)
    assert bench.TEST_CLEAN_SHA256 in message
    assert hashlib.sha256(b'not the pinned file').hexdigest() in message


def test_load_test_clean_verifies_then_selects_rows(tmp_path, monkeypatch):
    path = tmp_path / 'clean.parquet'
    path.write_bytes(b'fixture bytes')
    digest = hashlib.sha256(b'fixture bytes').hexdigest()
    monkeypatch.setattr(bench, 'TEST_CLEAN_SHA256', digest)
    calls = {}

    def fake_download(repo_id, filename, repo_type=None, revision=None):
        calls.update(repo_id=repo_id, filename=filename, repo_type=repo_type, revision=revision)
        return str(path)

    frame = pd.DataFrame({'id': [f'utt-{i}' for i in range(30)], 'text': ['x'] * 30})
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', fake_download)
    monkeypatch.setattr(pd, 'read_parquet', lambda location: frame)

    selected, meta = bench.load_test_clean(5, 3)

    assert list(selected['id']) == [f'utt-{i}' for i in bench.select_positions(30, 5, 3)]
    assert calls == {'repo_id': 'openslr/librispeech_asr', 'filename': 'clean/test/0000.parquet',
                     'repo_type': 'dataset', 'revision': bench.TEST_CLEAN_REVISION}
    assert meta == {'dataset': 'openslr/librispeech_asr', 'revision': bench.TEST_CLEAN_REVISION,
                    'dataset_file': 'clean/test/0000.parquet', 'dataset_sha256': digest,
                    'sample': 5, 'sample_seed': 3}


def test_bootstrap_corpus_wer_identical_rows_collapse_to_estimate():
    rows = [{'words': 4, 'edits': 1, 'empty': False}] * 5
    result = bench.bootstrap_corpus_wer(rows)
    assert result['low'] == result['high'] == result['estimate'] == 0.25


def test_bootstrap_corpus_wer_two_rows_estimate_is_summed_ratio_and_ignores_errors():
    rows = [{'words': 2, 'edits': 1, 'empty': False},
            {'words': 4, 'edits': 0, 'empty': False},
            {'error': 'TimeoutError'}]
    result = bench.bootstrap_corpus_wer(rows)
    assert result['estimate'] == pytest.approx(1 / 6)
    assert result['low'] <= result['estimate'] <= result['high']
    assert bench.bootstrap_corpus_wer(rows) == result


def test_summary_with_ci_is_none_without_completed_rows():
    assert bench.summary_with_ci([{'error': 'TimeoutError'}])['corpus_wer_ci95'] is None


def test_dataset_options_default_to_dummy_and_accept_test_clean():
    base = ['--url', 'http://127.0.0.1:8090', '--model', 'm.gguf',
            '--server-model-path', '/m.gguf', '--out', 'o.json']
    args = bench.build_parser().parse_args(base)
    assert (args.dataset, args.limit, args.sample, args.sample_seed) == ('dummy', 20, 500, 1113)
    args = bench.build_parser().parse_args(base + ['--dataset', 'test-clean', '--sample', '600'])
    assert (args.dataset, args.sample) == ('test-clean', 600)
