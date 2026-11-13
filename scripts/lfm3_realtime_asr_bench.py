"""Measure the app's realtime ASR on a small, pinned public speech fixture.

Use a *dedicated* local server, never an app's active conversation endpoint.
This reports numerical errors and timings, not references or transcriptions.
It is a clean read-speech screen, not an evaluation of a particular person's voice.

Datasets: 'dummy' (the 20-clip validation fixture, --limit 1-20) or 'test-clean'
(a seeded sample of LibriSpeech test-clean, --sample N, default 500).
"""
import argparse
import io
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from backend_session import backend_session
from compare_lfm_variants import file_sha256, validate_server
from lfm3_client import LFM3Client
from synth.text_metrics import edit_distance, normalize_text

DATASET = 'hf-internal-testing/librispeech_asr_dummy'
REVISION = '5be91486e11a2d616f4ec5db8d3fd248585ac07a'
DATA_FILE = 'clean/validation-00000-of-00001.parquet'

TEST_CLEAN_DATASET = 'openslr/librispeech_asr'
TEST_CLEAN_REVISION = '71cacbfb7e2354c4226d01e70d77d5fca3d04ba1'
TEST_CLEAN_FILE = 'clean/test/0000.parquet'
TEST_CLEAN_SHA256 = '7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0'
DEFAULT_SAMPLE = 500
DEFAULT_SAMPLE_SEED = 1113


def score(reference, hypothesis):
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    return {'words': len(ref), 'edits': edit_distance(ref, hyp), 'empty': not bool(hyp)}


def summary(rows):
    ok = [row for row in rows if 'error' not in row]
    words = sum(row['words'] for row in ok)
    return {'clips': len(rows), 'completed': len(ok), 'errors': len(rows)-len(ok),
            'reference_words': words, 'word_edits': sum(row['edits'] for row in ok),
            'corpus_wer': sum(row['edits'] for row in ok) / words if words else None,
            'sentences_with_errors': sum(row['edits'] > 0 for row in ok),
            'empty': sum(row['empty'] for row in ok)}


def bootstrap_corpus_wer(rows, n_resamples=2000, seed=0):
    """Percentile bootstrap of corpus WER: resample completed rows with replacement.

    Each resample recomputes summed edits over summed reference words. Resamples
    whose words sum to zero are skipped because their WER is undefined.
    """
    ok = [row for row in rows if 'error' not in row]
    if not ok:
        raise ValueError('bootstrap_corpus_wer requires at least one completed row')
    total_words = sum(row['words'] for row in ok)
    if total_words == 0:
        raise ValueError('bootstrap_corpus_wer requires at least one reference word')
    estimate = sum(row['edits'] for row in ok) / total_words
    rng = random.Random(seed)
    n = len(ok)
    ratios = []
    for _ in range(n_resamples):
        picks = [ok[rng.randrange(n)] for _ in range(n)]
        words = sum(row['words'] for row in picks)
        if words:
            ratios.append(sum(row['edits'] for row in picks) / words)
    if not ratios:
        raise ValueError('bootstrap_corpus_wer produced no defined resamples')
    ratios.sort()
    last = len(ratios) - 1
    return {'estimate': estimate, 'low': ratios[round(0.025 * last)],
            'high': ratios[round(0.975 * last)]}


def summary_with_ci(rows):
    result = summary(rows)
    has_words = result['reference_words'] > 0
    result['corpus_wer_ci95'] = bootstrap_corpus_wer(rows) if has_words else None
    return result


def select_positions(n_rows, sample, sample_seed):
    if not 1 <= sample <= n_rows:
        raise ValueError(f'--sample must be between 1 and {n_rows}; got {sample}')
    return sorted(random.Random(sample_seed).sample(range(n_rows), sample))


def verify_pinned_file(path):
    digest = file_sha256(path)
    if digest != TEST_CLEAN_SHA256:
        raise RuntimeError(f'test-clean SHA-256 mismatch: pinned {TEST_CLEAN_SHA256}, downloaded {digest}')
    return digest


def load_test_clean(sample, sample_seed):
    from huggingface_hub import hf_hub_download
    import pandas as pd
    path = hf_hub_download(TEST_CLEAN_DATASET, TEST_CLEAN_FILE, repo_type='dataset',
                           revision=TEST_CLEAN_REVISION)
    digest = verify_pinned_file(path)
    full = pd.read_parquet(path)
    positions = select_positions(len(full), sample, sample_seed)
    frame = full.iloc[positions]
    meta = dict(dataset=TEST_CLEAN_DATASET, revision=TEST_CLEAN_REVISION,
                dataset_file=TEST_CLEAN_FILE, dataset_sha256=digest,
                sample=sample, sample_seed=sample_seed)
    return frame, meta


def run(url, model, model_path, out, limit, dataset='dummy', sample=DEFAULT_SAMPLE,
        sample_seed=DEFAULT_SAMPLE_SEED):
    if out.exists():
        raise FileExistsError('Choose a new evidence file; existing evidence is never overwritten')
    from huggingface_hub import hf_hub_download
    import pandas as pd
    import soundfile as sf
    from lfm3_asr_bench import wav16k
    if dataset == 'dummy':
        if not 1 <= limit <= 20:
            raise ValueError('The pinned screen contains 1 to 20 clips')
        path = hf_hub_download(DATASET, DATA_FILE, repo_type='dataset', revision=REVISION)
        frame = pd.read_parquet(path).head(limit)
        if len(frame) != limit:
            raise ValueError('The pinned fixture did not contain the requested number of clips')
        meta = dict(dataset=DATASET, revision=REVISION, dataset_file=DATA_FILE,
                    dataset_sha256=None, sample=None, sample_seed=None)
    elif dataset == 'test-clean':
        frame, meta = load_test_clean(sample, sample_seed)
    else:
        raise ValueError(f'Unknown dataset {dataset!r}')
    ids = [str(value) for value in frame['id']]
    before = file_sha256(model)
    with backend_session(url):
        validate_server(url, model_path)
        report = dict(**meta, ids=ids, model_sha256=before, server_model_path=model_path, rows=[],
                      completed=False,
                      scope='Pinned clean read speech; this does not measure a particular microphone or person.')
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('x', encoding='utf8') as stream:
            json.dump(report, stream, indent=2)
        client = LFM3Client(url, timeout=180)
        try:
            for _, row in frame.iterrows():
                item = {'id': row['id']}
                started = time.monotonic()
                try:
                    audio, rate = sf.read(io.BytesIO(row['audio']['bytes']), dtype='float32')
                    result = client.asr_text(wav16k(audio, rate))
                    item.update(score(row['text'], result))
                    item['seconds'] = round(time.monotonic() - started, 2)
                except Exception as exc:
                    item['error'] = type(exc).__name__
                report['rows'].append(item)
                report['summary'] = summary_with_ci(report['rows'])
                out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
                print(f"{len(report['rows'])}/{len(frame)}", flush=True)
        finally:
            client.close()
        validate_server(url, model_path)
        if file_sha256(model) != before:
            raise RuntimeError('Model file changed during evaluation')
        report['completed'] = True
        out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
        return report['summary']


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--model', required=True, type=Path, help='Local filesystem path to hash')
    parser.add_argument('--server-model-path', required=True, help='Exact model path reported by /props')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--limit', type=int, default=20, help='dummy dataset only: 1 to 20 clips')
    parser.add_argument('--dataset', choices=['dummy', 'test-clean'], default='dummy')
    parser.add_argument('--sample', type=int, default=DEFAULT_SAMPLE, help='test-clean only')
    parser.add_argument('--sample-seed', type=int, default=DEFAULT_SAMPLE_SEED, help='test-clean only')
    return parser


def main():
    args = build_parser().parse_args()
    print(json.dumps(run(args.url, args.model, args.server_model_path, args.out, args.limit,
                         dataset=args.dataset, sample=args.sample, sample_seed=args.sample_seed),
                     indent=2))


if __name__ == '__main__':
    main()
