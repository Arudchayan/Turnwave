import importlib.util
import json
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from client import Turn  # noqa: E402

SCRIPT = ROOT / 'scripts' / 'capture_replies.py'
spec = importlib.util.spec_from_file_location('capture_replies', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

SPEECH_OUT = ROOT / 'scripts' / 'speech_out_agreement.py'
spec_so = importlib.util.spec_from_file_location('speech_out_agreement', SPEECH_OUT)
speech_out = importlib.util.module_from_spec(spec_so)
spec_so.loader.exec_module(speech_out)


class FakeClient:
    """Stands in for LFM3Client. Never opens a socket."""

    def __init__(self, replies, on_call=None, raise_on=None):
        self.replies = replies          # prompt text -> reply spec
        self.on_call = on_call
        self.raise_on = raise_on
        self.calls = []
        self.closed = False

    def chat_text(self, text, turn, first, max_tokens=512, on_audio=None,
                  require_audio=True, **kwargs):
        self.calls.append({'text': text, 'first': first, 'max_tokens': max_tokens,
                           'require_audio': require_audio})
        if self.on_call is not None:
            self.on_call(text)
        if text == self.raise_on:
            raise RuntimeError('transport exploded')
        spec = self.replies[text]
        turn.text_parts.append(spec.get('text', ''))
        turn.ttft = spec.get('ttft', 0.5)
        turn.finish_reason = spec.get('finish', 'stop')
        turn.error = spec.get('error')
        for chunk in spec.get('audio', []):
            turn.audio_samples += len(chunk)
            turn.audio_frames += 1
            if on_audio is not None:
                on_audio(np.asarray(chunk, dtype=np.float32))

    def close(self):
        self.closed = True


def _provenance():
    return {'git_commit': 'abc', 'git_dirty': False, 'model_sha256': None,
            'projector_sha256': None, 'dataset_sha256': None, 'seed': None,
            'hardware': {}, 'server_props': None, 'server_model_path': None,
            'system_prompt_sha256': None}


def _run(tmp_path, prompts, client, **kwargs):
    out = tmp_path / 'out'
    manifest = module.run_capture(
        prompts, out, max_tokens=kwargs.pop('max_tokens', 256),
        provenance_fn=kwargs.pop('provenance_fn', _provenance),
        client_factory=lambda: client, turn_factory=Turn, **kwargs)
    return out, manifest


def test_wav_has_24k_mono_16bit_length_and_clipping(tmp_path):
    audio = [np.array([0.0, 0.25], dtype=np.float32), np.array([1.5, -2.0], dtype=np.float32)]
    client = FakeClient({'hello': {'text': 'Hi there.', 'audio': audio}})
    out, _ = _run(tmp_path, [{'id': 'p1', 'text': 'hello'}], client)
    with wave.open(str(out / 'p1.wav'), 'rb') as wav:
        assert wav.getframerate() == 24000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getnframes() == 4
        pcm = np.frombuffer(wav.readframes(4), dtype='<i2')
    assert pcm.tolist() == [0, 8192, 32767, -32767]


def test_capture_json_contents_and_timing_fields(tmp_path):
    client = FakeClient({'hello': {'text': 'Hi.', 'ttft': 0.7,
                                   'audio': [np.zeros(12000, dtype=np.float32)]}})
    out, _ = _run(tmp_path, [{'id': 'p1', 'text': 'hello'}], client, max_tokens=99)
    capture = json.loads((out / 'capture.json').read_text(encoding='utf-8'))
    assert capture['provenance'] == _provenance()
    assert capture['max_tokens'] == 99
    assert capture['prompts'] == [{'id': 'p1', 'ttft_s': 0.7, 'audio_s': 0.5,
                                   'finish_reason': 'stop', 'error': None}]
    assert client.calls == [{'text': 'hello', 'first': True, 'max_tokens': 99,
                             'require_audio': True}]
    assert client.closed


def test_manifest_matches_speech_out_format_and_skips_error_items(tmp_path):
    client = FakeClient({
        'one': {'text': 'Reply one.', 'audio': [np.full(2400, 0.1, dtype=np.float32)]},
        'two': {'text': 'partial', 'error': 'The voice server returned no audio.'},
        'three': {'text': 'Reply three.', 'audio': [np.full(2400, 0.2, dtype=np.float32)]},
    })
    prompts = [{'id': 'a', 'text': 'one'}, {'id': 'b', 'text': 'two'}, {'id': 'c', 'text': 'three'}]
    out, manifest = _run(tmp_path, prompts, client)
    expected = [{'id': 'a', 'text': 'Reply one.', 'wav': 'a.wav'},
                {'id': 'c', 'text': 'Reply three.', 'wav': 'c.wav'}]
    assert manifest == expected
    assert json.loads((out / 'manifest.json').read_text(encoding='utf-8')) == expected
    assert not (out / 'b.wav').exists()
    items = speech_out.load_manifest(out / 'manifest.json')
    assert [item['id'] for item in items] == ['a', 'c']
    assert all(item['wav'].is_file() for item in items)
    capture = json.loads((out / 'capture.json').read_text(encoding='utf-8'))
    assert capture['prompts'][1]['error'] == 'The voice server returned no audio.'


def test_item_without_audio_is_left_out_of_manifest(tmp_path):
    client = FakeClient({'silent': {'text': 'Nothing said.', 'audio': []}})
    out, manifest = _run(tmp_path, [{'id': 's', 'text': 'silent'}], client)
    assert manifest == []
    assert not (out / 's.wav').exists()


def test_capture_json_rewritten_after_every_prompt(tmp_path):
    out = tmp_path / 'out'
    seen = []

    def hook(text):
        path = out / 'capture.json'
        seen.append(len(json.loads(path.read_text(encoding='utf-8'))['prompts']))

    replies = {t: {'text': t, 'audio': [np.zeros(2400, dtype=np.float32)]} for t in ('x', 'y', 'z')}
    client = FakeClient(replies, on_call=hook)
    prompts = [{'id': 'x', 'text': 'x'}, {'id': 'y', 'text': 'y'}, {'id': 'z', 'text': 'z'}]
    module.run_capture(prompts, out, max_tokens=8, provenance_fn=_provenance,
                       client_factory=lambda: client, turn_factory=Turn)
    assert seen == [0, 1, 2]
    final = json.loads((out / 'capture.json').read_text(encoding='utf-8'))
    assert [row['id'] for row in final['prompts']] == ['x', 'y', 'z']


def test_existing_out_dir_raises_and_creates_nothing(tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    client = FakeClient({})
    with pytest.raises(FileExistsError):
        module.run_capture([{'id': 'a', 'text': 'a'}], out, max_tokens=8,
                           provenance_fn=_provenance, client_factory=lambda: client,
                           turn_factory=Turn)
    assert list(out.iterdir()) == []
    assert not client.calls


@pytest.mark.parametrize('prompts', [
    [{'id': 'Bad Id', 'text': 'x'}],
    [{'id': '', 'text': 'x'}],
    [{'id': 'a' * 65, 'text': 'x'}],
    [{'id': 'dup', 'text': 'x'}, {'id': 'dup', 'text': 'y'}],
    [{'id': 'ok', 'text': 'x'}, {'text': 'missing id'}],
])
def test_bad_or_duplicate_id_raises_before_anything_is_created(tmp_path, prompts):
    out = tmp_path / 'out'
    created = []
    with pytest.raises(ValueError):
        module.run_capture(prompts, out, max_tokens=8, provenance_fn=lambda: created.append(1),
                           client_factory=lambda: created.append(2),
                           turn_factory=Turn)
    assert not out.exists()
    assert created == []


def test_client_is_closed_when_a_turn_raises(tmp_path):
    client = FakeClient({'ok': {'text': 'fine', 'audio': [np.zeros(2400, dtype=np.float32)]}},
                        raise_on='boom')
    prompts = [{'id': 'a', 'text': 'ok'}, {'id': 'b', 'text': 'boom'}]
    with pytest.raises(RuntimeError, match='transport exploded'):
        _run(tmp_path, prompts, client)
    assert client.closed


def test_prompt_file_loader_reads_list_and_validates(tmp_path):
    path = tmp_path / 'prompts.json'
    path.write_text(json.dumps([{'id': 'q_1-a', 'text': 'Say "hi" $(whoami)'}]), encoding='utf-8')
    assert module.load_prompts(path) == [{'id': 'q_1-a', 'text': 'Say "hi" $(whoami)'}]
    path.write_text(json.dumps({'id': 'x', 'text': 'y'}), encoding='utf-8')
    with pytest.raises(ValueError):
        module.load_prompts(path)
