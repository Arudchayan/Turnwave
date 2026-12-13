"""Publication guard contracts without using real credentials or recordings."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


spec = importlib.util.spec_from_file_location(
    'publication', Path(__file__).resolve().parents[1] / 'scripts/check_publication.py')
publication = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publication)


def test_private_files_are_rejected_even_when_tracked():
    for name in ['outputs/result.json', 'data/example.json', 'AGENTS.md',
                 '.env', '.env.local', 'recording.wav', 'docs/AGENT_HANDOFF.md',
                 'checkpoints/model.bin', 'somewhere/Logs/diagnostic.json',
                 'transcripts/session.txt', 'saved/transcript.json', 'saved/transcript-1.csv', 'traces/run.txt',
                 'saved/recordings/session.json', 'diagnostics.jsonl',
                 '.playwright-mcp/page-snapshot.yml']:
        assert publication.inspect_file(name, b'private fixture')


def test_forced_private_files_are_rejected_from_the_index(tmp_path):
    # Use disposable fake data only; forced adds must not bypass the index guard.
    subprocess.run(['git', 'init', '-q'], cwd=tmp_path, check=True)
    ignore = Path(__file__).resolve().parents[1] / '.gitignore'
    (tmp_path / '.gitignore').write_bytes(ignore.read_bytes())
    names = ['checkpoints/model.bin', 'elsewhere/session.jsonl',
             'transcripts/session.txt', 'saved/transcript.json',
             '.playwright-mcp/page-snapshot.yml']
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fake private fixture', encoding='utf-8')
        subprocess.run(['git', 'check-ignore', '-q', name], cwd=tmp_path, check=True)
    subprocess.run(['git', 'add', '-f', '--', *names], cwd=tmp_path, check=True)
    result = subprocess.run([sys.executable, str(Path(publication.__file__).resolve())],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1
    assert all(name in result.stdout for name in names)
    assert 'fake private fixture' not in result.stdout


def test_provider_pattern_flags_without_echoing_value():
    fixture = ('gh' + 'p_' + 'A' * 36).encode()
    reasons = publication.inspect_file('config.py', fixture)
    assert any('provider credential' in reason for reason in reasons)
    assert all(fixture.decode() not in reason for reason in reasons)


@pytest.mark.parametrize('name', ['report.json', 'study.ipynb'])
@pytest.mark.parametrize('root', ['Users', 'Repos'])
def test_escaped_personal_paths_are_rejected_without_echoing(name, root):
    path = '\\'.join(['Z:', root, 'Synthetic Fixture', 'example.txt'])
    data = json.dumps({'cells': [{'metadata': {'source': path}}]}).encode()
    reasons = publication.inspect_file(name, data)
    assert any('personal absolute path' in reason for reason in reasons)
    assert all('Synthetic Fixture' not in reason for reason in reasons)


def test_json_path_scan_allows_relative_paths_and_preserves_raw_checks():
    assert not publication.inspect_file('report.json', json.dumps({'path': r'docs\example'}).encode())
    raw = '/'.join(['Z:', 'Users', 'Synthetic', 'example.txt']).encode()
    assert 'personal absolute path at line 1' in publication.inspect_file('report.json', raw)


def test_public_source_and_docs_pass():
    for name in ['src/app.py', 'README.md', '.env.example', 'docs/PRIVACY.md',
                 'docs/CONVERSATION.md', 'docs/RESULTS.md', 'docs/EVALUATION.md',
                 'docs/THIRD_PARTY.md', 'research/README.md',
                 'research/examples/README.md']:
        assert not publication.inspect_file(name, b'Public example with no credentials.')


def test_unapproved_research_audio_remains_blocked_by_default():
    reasons = publication.inspect_file('research/examples/pass-reply.wav', b'not a wave')
    assert any('private/generated file' in reason for reason in reasons)
    assert any('lacks matching manifest approval' in reason for reason in reasons)


@pytest.mark.parametrize('value,valid', [('/srv/test-user\n', True), ('relative', False), ('/srv/a\n/srv/b', False)])
def test_wsl_home_validates_without_contacting_a_real_runtime(monkeypatch, value, valid):
    import sys
    from types import SimpleNamespace
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from synth import native_abort_probe
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=value)

    monkeypatch.setattr(native_abort_probe.subprocess, 'run', run)
    if valid:
        assert native_abort_probe.wsl_home() == value.strip()
    else:
        with pytest.raises(ValueError):
            native_abort_probe.wsl_home()
    assert calls == [['wsl.exe', '-e', 'printenv', 'HOME']]
