"""Check the Windows launcher's artifact selection without starting a server."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'src/server_lfm3_windows.ps1'
START_SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/start_turnwave.ps1'


@pytest.fixture
def powershell():
    executable = shutil.which('pwsh') or shutil.which('powershell')
    if executable is None:
        pytest.skip('PowerShell is not installed')
    return executable


def test_start_launcher_derives_paths_and_pins_the_4gb_config():
    text = START_SCRIPT.read_text(encoding='utf-8')
    assert '$PSScriptRoot' in text
    assert '/mnt/e/Repos' not in text
    assert '$(ConvertTo-WslPath $repo)/scripts/start_lfm3_product.sh' in text
    assert "$env:MMOFFLOAD = '0'" in text
    assert "$env:LOCALVOICE_LLAMA_POLL = '0'" in text
    assert "$env:LOCALVOICE_CONTEXT_SIZE = [string]$ContextSize" in text
    assert "'LOCALVOICE_CONTEXT_SIZE', 'MMOFFLOAD'" in text
    assert "'LOCALVOICE_LFM3_VARIANT', 'LOCALVOICE_LFM3_MODEL_DIR'" in text


def test_start_launcher_keeps_jarvis_tools_opt_in_and_piper_explicit():
    text = START_SCRIPT.read_text(encoding='utf-8')
    assert "$env:LOCALVOICE_JARVIS_TOOLS = '1'" in text
    assert "$env:LOCALVOICE_TTS = if ($JarvisVoice) { 'piper' } else { 'lfm' }" in text
    assert "$env:LOCALVOICE_TTS = 'kokoro'" not in text
    assert "$env:LOCALVOICE_DUPLEX = 'full'" in text
    assert "$env:LOCALVOICE_DUPLEX = 'half'" in text
    assert 'LOCALVOICE_UNDERNEATH' in text
    assert 'Remove-Item Env:LOCALVOICE_AGENT' in text
    assert 'Remove-Item Env:LOCALVOICE_UNDERNEATH' not in text


def test_start_launcher_honors_an_existing_tts_site():
    text = START_SCRIPT.read_text(encoding='utf-8')
    assert 'if (-not $env:LOCALVOICE_TTS_SITE) {' in text
    assert "$env:LOCALVOICE_TTS_SITE = \"$repo\\.venv-kokoro\\Lib\\site-packages\"" in text


def test_start_launcher_has_valid_powershell_syntax(powershell):
    path = str(START_SCRIPT).replace("'", "''")
    command = (
        "$tokens = $null; $errors = $null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{path}', "
        "[ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors.Count) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }"
    )
    result = subprocess.run([powershell, '-NoProfile', '-NonInteractive', '-Command', command],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


def test_start_launcher_reuses_the_explicit_ubuntu_artifact_pair(powershell, tmp_path, monkeypatch):
    script = tmp_path / "scripts" / START_SCRIPT.name
    script.parent.mkdir()
    shutil.copyfile(START_SCRIPT, script)
    capture = tmp_path / "verification.json"
    cache = "/opt/turnwave model-cache/omni"
    monkeypatch.setenv("LOCALVOICE_LFM3_MODEL_DIR", cache + "/")
    monkeypatch.setenv("TURNWAVE_VERIFY_CAPTURE", str(capture))
    path = str(script).replace("'", "''")
    command = f"""
function Invoke-WebRequest {{ [pscustomobject]@{{StatusCode=200}} }}
function nvidia-smi {{}}
function python {{
    if ($args[1] -eq 'benchmarks.live_server') {{
        ConvertTo-Json -InputObject $args[3..4] | Set-Content $env:TURNWAVE_VERIFY_CAPTURE
    }}
    $global:LASTEXITCODE = 0
}}
& '{path}' -NoServer
"""
    result = subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-Command", command],
                            capture_output=True, text=True, timeout=15, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(capture.read_text(encoding="utf-8-sig")) == [
        f"{cache}/LFM3-Omni-2B-Q4_K_M.gguf",
        f"{cache}/mmproj-LFM3-Omni-2B-Q4_K_M.gguf",
    ]


def test_custom_research_model_requires_explicit_projector(powershell, tmp_path):
    model = tmp_path / 'model.gguf'
    model.touch()
    result = subprocess.run([powershell, '-NoProfile', '-NonInteractive', '-File', str(SCRIPT),
                             '-Variant', 'research', '-Model', str(model)],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode != 0
    assert 'Specify -Projector explicitly' in result.stderr


def test_research_variant_requires_explicit_model(powershell):
    result = subprocess.run([powershell, '-NoProfile', '-NonInteractive', '-File', str(SCRIPT),
                             '-Variant', 'research'], capture_output=True, text=True, timeout=15)
    assert result.returncode != 0
    assert 'Specify -Model explicitly' in result.stderr


def test_missing_runner_fails_before_starting(powershell, tmp_path):
    missing = tmp_path / 'missing.exe'
    result = subprocess.run([powershell, '-NoProfile', '-NonInteractive', '-File', str(SCRIPT),
                             '-Runner', str(missing)], capture_output=True, text=True, timeout=15)
    assert result.returncode != 0
    assert 'Missing LFM3 artifact' in result.stderr


@pytest.mark.skipif(__import__('sys').platform != 'win32', reason='Windows batch runner fixture')
def test_explicit_research_artifacts_reach_runner(powershell, tmp_path, monkeypatch):
    runner = tmp_path / 'fake-runner.cmd'
    runner.write_text('@echo off\r\necho %* > "%TURNWAVE_CAPTURE%"\r\n', encoding='ascii')
    model = tmp_path / 'research.gguf'
    projector = tmp_path / 'projector.gguf'
    model.touch()
    projector.touch()
    capture = tmp_path / 'args.txt'
    monkeypatch.setenv('TURNWAVE_CAPTURE', str(capture))
    result = subprocess.run([powershell, '-NoProfile', '-NonInteractive', '-File', str(SCRIPT),
                             '-Variant', 'research', '-Runner', str(runner), '-Model', str(model),
                             '-Projector', str(projector), '-Port', '19081'],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    args = capture.read_text(encoding='utf-8')
    assert str(model) in args and str(projector) in args
    assert '--port 19081' in args
