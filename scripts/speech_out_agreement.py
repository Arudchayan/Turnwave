"""Measure whether a model's spoken reply says what its text reply says.

For each item in a manifest of {id, text, wav} the script transcribes the WAV
with a local Whisper model and compares the transcript with the model's own
text reply (the reference) using normalized word error rate (WER).

The default transcriber loads faster-whisper lazily, on CPU, int8, from a local
directory only (local_files_only=True). Nothing is downloaded. Tests inject a
fake transcriber, so faster-whisper is never imported by the test suite.

The disagreement threshold is a parameter. The real value is set in the
pre-registration, not here.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from benchmarks.stats import paired_bootstrap_ci, wilson_interval
from synth.text_metrics import edit_distance, normalize_text

try:
    from lfm3_realtime_asr_bench import score as _reference_score
except ImportError:
    _reference_score = None


def _score(reference, hypothesis):
    """Return {'words', 'edits'} using the ASR bench's score if importable."""
    if _reference_score is not None:
        result = _reference_score(reference, hypothesis)
        return {'words': result['words'], 'edits': result['edits']}
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    return {'words': len(ref), 'edits': edit_distance(ref, hyp)}


def _wer(counts):
    """Normalized WER. An empty reference scores 0.0 for an empty hypothesis, else 1.0."""
    if counts['words'] == 0:
        return 0.0 if counts['edits'] == 0 else 1.0
    return counts['edits'] / counts['words']


def make_faster_whisper_transcriber(model_dir):
    """Build a CPU int8 faster-whisper transcriber from a local model directory."""
    from faster_whisper import WhisperModel  # imported only when this is called

    model = WhisperModel(str(model_dir), device='cpu', compute_type='int8', local_files_only=True)

    def transcribe(wav_path):
        segments, _ = model.transcribe(str(wav_path), language='en', beam_size=5,
                                       condition_on_previous_text=False, vad_filter=False)
        return ' '.join(segment.text.strip() for segment in segments)

    return transcribe


def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)
    items = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not isinstance(items, list):
        raise ValueError('Manifest must be a JSON list of {id, text, wav} objects')
    base = manifest_path.parent
    loaded = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not {'id', 'text', 'wav'} <= set(item):
            raise ValueError(f'Manifest item {index} must have id, text and wav')
        loaded.append({'id': str(item['id']), 'text': str(item['text']),
                       'wav': (base / item['wav']).resolve()})
    return loaded


def evaluate(items, transcribe, disagree_wer=0.2):
    """Score each item and return the report dictionary (no file I/O)."""
    rows = []
    for item in items:
        wav = Path(item['wav'])
        if not wav.is_file():
            rows.append({'id': item['id'], 'wav': str(wav), 'error': f'missing WAV file: {wav}'})
            continue
        transcript = transcribe(wav)
        counts = _score(item['text'], transcript)
        wer = _wer(counts)
        rows.append({'id': item['id'], 'wav': str(wav), 'text': item['text'],
                     'transcript': transcript, 'words': counts['words'],
                     'edits': counts['edits'], 'wer': wer,
                     'disagree': wer > disagree_wer})

    ok = [row for row in rows if 'error' not in row]
    n = len(ok)
    errors = len(rows) - n
    total_words = sum(row['words'] for row in ok)
    total_edits = sum(row['edits'] for row in ok)
    disagreements = sum(row['disagree'] for row in ok)

    report = {
        'n': n,
        'errors': errors,
        'disagree_wer_threshold': disagree_wer,
        'reference_words': total_words,
        'word_edits': total_edits,
        'corpus_wer': total_edits / total_words if total_words else None,
        'disagreements': disagreements,
        'disagreement_rate': None,
        'disagreement_wilson_95': None,
        'mean_item_wer': None,
        'mean_item_wer_bootstrap_95': None,
        'rows': rows,
    }
    if n:
        low, high = wilson_interval(disagreements, n)
        report['disagreement_rate'] = disagreements / n
        report['disagreement_wilson_95'] = [low, high]
        wers = [row['wer'] for row in ok]
        boot = paired_bootstrap_ci(wers, n_resamples=2000, seed=0, level=0.95)
        report['mean_item_wer'] = boot['estimate']
        report['mean_item_wer_bootstrap_95'] = {'low': boot['low'], 'high': boot['high']}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--whisper-model', required=True, type=Path,
                        help='local faster-whisper model directory (never downloaded)')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--disagree-wer', type=float, default=0.2,
                        help='provisional; the real threshold is set in pre-registration')
    args = parser.parse_args(argv)

    items = load_manifest(args.manifest)
    transcribe = make_faster_whisper_transcriber(args.whisper_model)
    report = evaluate(items, transcribe, disagree_wer=args.disagree_wer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'rows'}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
