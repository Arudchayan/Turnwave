import importlib.util
import json
import sys
from pathlib import Path

import pytest

from benchmarks.stats import wilson_interval

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'speech_out_agreement.py'
spec = importlib.util.spec_from_file_location('speech_out_agreement', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _fake(transcripts):
    """Fake transcriber keyed by WAV file name."""
    return lambda wav: transcripts[Path(wav).name]


def _items(tmp_path, pairs):
    """pairs: list of (text, transcript). Creates a WAV file for each pair."""
    items, transcripts = [], {}
    for index, (text, transcript) in enumerate(pairs):
        name = f'clip{index}.wav'
        (tmp_path / name).write_bytes(b'RIFF')
        items.append({'id': f'item{index}', 'text': text, 'wav': tmp_path / name})
        transcripts[name] = transcript
    return items, transcripts


def test_identical_text_gives_zero_wer(tmp_path):
    items, transcripts = _items(tmp_path, [('the cat sat down', 'The cat sat down.')])
    report = module.evaluate(items, _fake(transcripts))
    assert report['rows'][0]['wer'] == 0.0
    assert report['corpus_wer'] == 0.0
    assert report['disagreements'] == 0


def test_one_substituted_word_in_four_gives_quarter_wer(tmp_path):
    items, transcripts = _items(tmp_path, [('one two three four', 'one two three five')])
    report = module.evaluate(items, _fake(transcripts))
    assert report['rows'][0]['wer'] == pytest.approx(0.25)
    assert report['rows'][0]['edits'] == 1
    assert report['rows'][0]['words'] == 4


def test_missing_wav_is_error_row_and_excluded_from_rates(tmp_path):
    items, transcripts = _items(tmp_path, [('one two', 'one two'), ('three four', 'three four')])
    items.append({'id': 'gone', 'text': 'five six', 'wav': tmp_path / 'missing.wav'})
    report = module.evaluate(items, _fake(transcripts))
    error_row = report['rows'][2]
    assert error_row['id'] == 'gone'
    assert 'missing WAV file' in error_row['error']
    assert report['errors'] == 1
    assert report['n'] == 2
    assert report['reference_words'] == 4
    assert report['corpus_wer'] == 0.0


def test_disagreement_rate_and_intervals_on_small_fixture(tmp_path):
    # WERs: 0.0, 0.25, 0.5, 0.0 with threshold 0.2 -> 2 disagreements of 4.
    pairs = [
        ('a b c d', 'a b c d'),
        ('a b c d', 'a b c x'),
        ('a b', 'a x'),
        ('p q r s', 'p q r s'),
    ]
    items, transcripts = _items(tmp_path, pairs)
    report = module.evaluate(items, _fake(transcripts), disagree_wer=0.2)
    assert report['n'] == 4
    assert report['disagreements'] == 2
    assert report['disagreement_rate'] == pytest.approx(0.5)
    low, high = report['disagreement_wilson_95']
    assert (low, high) == pytest.approx(wilson_interval(2, 4))
    assert low == pytest.approx(0.1501, abs=1e-3)
    assert high == pytest.approx(0.8499, abs=1e-3)
    # total edits 2 over 14 reference words
    assert report['word_edits'] == 2
    assert report['reference_words'] == 14
    assert report['corpus_wer'] == pytest.approx(2 / 14)
    assert report['mean_item_wer'] == pytest.approx((0.0 + 0.25 + 0.5 + 0.0) / 4)
    boot = report['mean_item_wer_bootstrap_95']
    assert boot['low'] <= report['mean_item_wer'] <= boot['high']


def test_bootstrap_is_reproducible(tmp_path):
    pairs = [('a b c d', 'a b c d'), ('a b c d', 'a x c d'), ('e f', 'e f')]
    items, transcripts = _items(tmp_path, pairs)
    first = module.evaluate(items, _fake(transcripts))
    second = module.evaluate(items, _fake(transcripts))
    assert first['mean_item_wer_bootstrap_95'] == second['mean_item_wer_bootstrap_95']


def test_manifest_paths_are_relative_to_manifest(tmp_path):
    clips = tmp_path / 'clips'
    clips.mkdir()
    (clips / 'one.wav').write_bytes(b'RIFF')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps([{'id': 'x', 'text': 'hello there', 'wav': 'clips/one.wav'}]),
                        encoding='utf-8')
    items = module.load_manifest(manifest)
    assert items[0]['wav'] == (clips / 'one.wav').resolve()
    assert items[0]['id'] == 'x'


def test_manifest_must_be_a_list(tmp_path):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'id': 'x'}), encoding='utf-8')
    with pytest.raises(ValueError):
        module.load_manifest(manifest)


def test_faster_whisper_is_not_imported_at_module_level():
    assert 'faster_whisper' not in sys.modules
