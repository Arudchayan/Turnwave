import importlib.util
import json
import wave
from pathlib import Path

import pytest

from benchmarks.provenance import sha256_file

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'make_prompt_fixtures.py'
spec = importlib.util.spec_from_file_location('make_prompt_fixtures', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def write_wav(path, seconds=0.5, rate=16000, channels=1):
    """Write a silent 16-bit WAV. Sample width is always 2 bytes."""
    frames = int(seconds * rate)
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b'\x00\x00' * frames * channels)


class FakeRenderer:
    """Records each call and writes a valid WAV (or a bad one, if asked)."""

    def __init__(self, **wav_kwargs):
        self.calls = []
        self.wav_kwargs = wav_kwargs

    def __call__(self, text, voice, rate, path):
        self.calls.append({'text': text, 'voice': voice, 'rate': rate, 'name': Path(path).name})
        write_wav(path, **self.wav_kwargs)


PROMPTS = [('greet', 'Hello there.'), ('what-time', 'What time is it?')]
VOICES = ['Microsoft David Desktop', 'Microsoft Zira']


def test_manifest_order_ids_paths_and_hashes(tmp_path):
    out = tmp_path / 'fixtures'
    renderer = FakeRenderer()
    manifest = module.make_fixtures(PROMPTS, VOICES, out, rate=2, renderer=renderer)

    expected_ids = [
        'greet__microsoft-david-desktop', 'greet__microsoft-zira',
        'what-time__microsoft-david-desktop', 'what-time__microsoft-zira',
    ]
    assert [item['id'] for item in manifest] == expected_ids
    assert [c['name'] for c in renderer.calls] == [
        'greet__microsoft-david-desktop.wav', 'greet__microsoft-zira.wav',
        'what-time__microsoft-david-desktop.wav', 'what-time__microsoft-zira.wav',
    ]
    assert all(c['rate'] == 2 for c in renderer.calls)

    on_disk = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    assert on_disk == manifest
    for item in manifest:
        assert item['wav'] == f"{item['id']}.wav"  # relative, next to the manifest
        assert sorted(item) == ['duration_s', 'id', 'sha256', 'text', 'voice', 'wav']
        assert item['sha256'] == sha256_file(out / item['wav'])
        assert item['duration_s'] == 0.5
    assert manifest[0]['text'] == 'Hello there.'
    assert manifest[0]['voice'] == 'Microsoft David Desktop'


def test_manifest_loads_with_soak_loader(tmp_path):
    out = tmp_path / 'fixtures'
    module.make_fixtures(PROMPTS, VOICES, out, renderer=FakeRenderer())
    soak_spec = importlib.util.spec_from_file_location(
        'realtime_thermal_soak', SCRIPT.parent / 'realtime_thermal_soak.py')
    soak = importlib.util.module_from_spec(soak_spec)
    soak_spec.loader.exec_module(soak)
    clips = soak.load_manifest(out / 'manifest.json')
    assert [Path(c['wav']).exists() for c in clips] == [True] * 4


@pytest.mark.parametrize('bad_id', ['Bad Id', 'UPPER', '', 'x' * 65, 'a/b'])
def test_bad_id_raises_before_any_render(tmp_path, bad_id):
    renderer = FakeRenderer()
    with pytest.raises(ValueError, match='invalid prompt id'):
        module.make_fixtures([('ok', 'a'), (bad_id, 'b')], VOICES, tmp_path / 'fixtures',
                             renderer=renderer)
    assert renderer.calls == []
    assert not (tmp_path / 'fixtures').exists()


def test_duplicate_id_raises_before_any_render(tmp_path):
    renderer = FakeRenderer()
    with pytest.raises(ValueError, match='duplicate prompt id'):
        module.make_fixtures([('same', 'a'), ('same', 'b')], VOICES, tmp_path / 'fixtures',
                             renderer=renderer)
    assert renderer.calls == []
    assert not (tmp_path / 'fixtures').exists()


def test_duplicate_wav_name_raises_before_any_render(tmp_path):
    renderer = FakeRenderer()
    # 'Microsoft David' and 'microsoft-david' slug to the same file name.
    with pytest.raises(ValueError, match='same WAV file name'):
        module.make_fixtures(PROMPTS, ['Microsoft David', 'microsoft-david'],
                             tmp_path / 'fixtures', renderer=renderer)
    assert renderer.calls == []


def test_existing_out_dir_raises(tmp_path):
    out = tmp_path / 'fixtures'
    out.mkdir()
    renderer = FakeRenderer()
    with pytest.raises(FileExistsError):
        module.make_fixtures(PROMPTS, VOICES, out, renderer=renderer)
    assert renderer.calls == []


def test_wrong_format_wav_raises_naming_file(tmp_path):
    with pytest.raises(ValueError, match=r'greet__microsoft-zira\.wav: expected 16000 Hz'):
        module.make_fixtures([('greet', 'Hi')], ['Microsoft Zira'], tmp_path / 'fixtures',
                             renderer=FakeRenderer(rate=8000))


def test_stereo_wav_raises(tmp_path):
    with pytest.raises(ValueError, match='mono'):
        module.make_fixtures([('greet', 'Hi')], ['Microsoft Zira'], tmp_path / 'fixtures',
                             renderer=FakeRenderer(channels=2))


def test_too_short_wav_raises_naming_file(tmp_path):
    with pytest.raises(ValueError, match=r'greet__microsoft-zira\.wav: 0\.100 s'):
        module.make_fixtures([('greet', 'Hi')], ['Microsoft Zira'], tmp_path / 'fixtures',
                             renderer=FakeRenderer(seconds=0.1))


def test_prompt_text_reaches_renderer_unchanged(tmp_path):
    text = 'He said "hi" then $(Remove-Item C:\\data) and it\'s `n done; \'quoted\''
    renderer = FakeRenderer()
    manifest = module.make_fixtures([('tricky', text)], ['Microsoft Zira'],
                                    tmp_path / 'fixtures', renderer=renderer)
    assert renderer.calls[0]['text'] == text
    assert manifest[0]['text'] == text


def test_default_renderer_keeps_text_out_of_command_line(monkeypatch, tmp_path):
    text = 'quote " and $(calc) and ; rm -rf'
    seen = {}

    def fake_run(args, env, **kwargs):
        seen['args'] = list(args)
        job = json.loads(Path(env[module.JOB_ENV_VAR]).read_text(encoding='utf-8'))
        seen['job'] = job

        class Done:
            returncode = 0
            stderr = ''
        return Done()

    monkeypatch.setattr(module.subprocess, 'run', fake_run)
    module.sapi_render(text, 'Microsoft Zira', 0, tmp_path / 'x.wav')
    assert not any(text in arg for arg in seen['args'])
    assert seen['job'] == {'text': text, 'voice': 'Microsoft Zira', 'rate': 0,
                           'path': str(tmp_path / 'x.wav')}
