"""Capture a model's text and spoken replies for scripts/speech_out_agreement.py.

Usage:
    python scripts/capture_replies.py --url http://127.0.0.1:8090 \
        --prompts prompts.json --out-dir outputs/maintenance/replies_base \
        --model-path MODEL.gguf --projector-path MMPROJ.gguf

Use a dedicated server, never the one the app uses. For each prompt, in order,
one fresh Turn is sent as text (first=True). Reply audio (24 kHz mono) is saved
as <out-dir>/<id>.wav and the reply text goes into <out-dir>/manifest.json, the
exact input format of speech_out_agreement.py. <out-dir>/capture.json (provenance,
max_tokens, per-prompt timings and errors) is rewritten after every prompt.
Items with an error or no audio are left out of manifest.json.

The prompt file is a JSON list of {"id": str, "text": str}. Ids must match
[a-z0-9_-]{1,64} and be unique. The out dir must not exist yet.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from benchmarks.provenance import collect_provenance  # noqa: E402

SAMPLE_RATE = 24000
_ID_RE = re.compile(r'[a-z0-9_-]{1,64}')


def validate_prompts(items: Any) -> list[dict[str, str]]:
    """Return checked {id, text} dicts; raise ValueError on any bad item."""
    if not isinstance(items, list):
        raise ValueError('Prompts must be a JSON list of {id, text} objects')
    seen: set[str] = set()
    checked: list[dict[str, str]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not {'id', 'text'} <= set(item):
            raise ValueError(f'Prompt item {index} must have id and text')
        prompt_id = item['id']
        if not isinstance(prompt_id, str) or not _ID_RE.fullmatch(prompt_id):
            raise ValueError(f'Prompt item {index} has an invalid id: {prompt_id!r}')
        if prompt_id in seen:
            raise ValueError(f'Duplicate prompt id: {prompt_id}')
        if not isinstance(item['text'], str):
            raise ValueError(f'Prompt {prompt_id} text must be a string')
        seen.add(prompt_id)
        checked.append({'id': prompt_id, 'text': item['text']})
    return checked


def load_prompts(path: str | Path) -> list[dict[str, str]]:
    return validate_prompts(json.loads(Path(path).read_text(encoding='utf-8')))


def reply_audio(chunks: list[Any]) -> np.ndarray:
    """Join float audio chunks from the client into one float32 array."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate([np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in chunks])


def write_wav(path: Path, samples: np.ndarray) -> None:
    """Write 24 kHz mono 16-bit PCM WAV, clipping samples to [-1, 1] first."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype('<i2')
    with wave.open(str(path), 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def run_capture(prompts: Any, out_dir: str | Path, *, max_tokens: int,
                provenance_fn: Callable[[], dict[str, Any]],
                client_factory: Callable[[], Any],
                turn_factory: Callable[[], Any]) -> list[dict[str, str]]:
    """Capture every prompt's reply; return the manifest entries written.

    Prompts are validated and the out dir is checked before anything is created,
    and before the client or provenance is built.
    """
    checked = validate_prompts(prompts)
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f'Output folder already exists: {out_dir}')
    out_dir.mkdir(parents=True)
    provenance = provenance_fn()
    capture_path = out_dir / 'capture.json'
    rows: list[dict[str, Any]] = []
    manifest: list[dict[str, str]] = []

    def write_capture() -> None:
        _write_json(capture_path, {'provenance': provenance, 'max_tokens': max_tokens,
                                   'prompts': rows})

    write_capture()
    client = client_factory()
    try:
        for prompt in checked:
            turn = turn_factory()
            chunks: list[Any] = []
            client.chat_text(prompt['text'], turn, first=True, max_tokens=max_tokens,
                             on_audio=chunks.append, require_audio=True)
            audio = reply_audio(chunks)
            rows.append({
                'id': prompt['id'],
                'ttft_s': turn.ttft,
                'audio_s': len(audio) / SAMPLE_RATE,
                'finish_reason': turn.finish_reason,
                'error': turn.error,
            })
            if not turn.error and len(audio):
                wav_name = f"{prompt['id']}.wav"
                write_wav(out_dir / wav_name, audio)
                manifest.append({'id': prompt['id'], 'text': turn.text, 'wav': wav_name})
            write_capture()
    finally:
        client.close()
    _write_json(out_dir / 'manifest.json', manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--url', required=True, help='dedicated LFM3 server, e.g. http://127.0.0.1:8091')
    parser.add_argument('--prompts', required=True, type=Path,
                        help='JSON list of {id, text}')
    parser.add_argument('--out-dir', required=True, type=Path, help='must not exist yet')
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--model-path', type=Path, default=None)
    parser.add_argument('--projector-path', type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from client import Turn
    from lfm3_client import LFM3Client

    prompts = load_prompts(args.prompts)
    client = LFM3Client(base=args.url)  # constructing it opens no connection

    def provenance():
        # Hash the instructions attribute directly: _effective_system_prompt()
        # would consume a pending rollover summary.
        record = collect_provenance(
            server_url=args.url, model_path=args.model_path,
            projector_path=args.projector_path, dataset_path=args.prompts,
            system_prompt=client.instructions)
        record['system_prompt_source'] = 'LFM3Client.instructions'
        return record

    manifest = run_capture(
        prompts, args.out_dir, max_tokens=args.max_tokens,
        provenance_fn=provenance,
        client_factory=lambda: client,
        turn_factory=Turn,
    )
    print(json.dumps({'prompts': len(prompts), 'captured': len(manifest),
                      'out_dir': str(args.out_dir)}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
