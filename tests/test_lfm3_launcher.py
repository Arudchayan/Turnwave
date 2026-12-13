"""Exercise variant selection without loading a model or occupying a GPU."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SERVER_SCRIPT = ROOT / 'src/server_lfm3_wsl.sh'
PRODUCT_SCRIPT = ROOT / 'scripts/start_lfm3_product.sh'


def _bash():
    if os.name == 'nt':
        path = Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'Git/bin/bash.exe'
        return str(path) if path.exists() else None
    return shutil.which('bash')


def _posix(path):
    value = str(path).replace('\\', '/')
    return '/' + value[0].lower() + value[2:] if len(value) > 1 and value[1] == ':' else value


def _fake_inputs(tmp_path):
    bash = _bash()
    if not bash:
        pytest.skip('bash is required to exercise the WSL launcher')
    runner = tmp_path / 'runner'
    runner.mkdir()
    executable = runner / 'llama-server'
    executable.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n', encoding='utf-8')
    executable.chmod(0o755)
    models = tmp_path / 'standard'
    models.mkdir()
    for name in ('LFM3-Omni-2B-Q4_K_M.gguf', 'mmproj-LFM3-Omni-2B-Q4_K_M.gguf'):
        (models / name).touch()
    env = os.environ.copy()
    for key in ('LOCALVOICE_LFM3_VARIANT', 'LOCALVOICE_LFM3_RESEARCH_MODEL',
                'LOCALVOICE_LFM3_RESEARCH_PROJECTOR'):
        env.pop(key, None)
    env.update(LOCALVOICE_LFM3_RUNNER=_posix(runner), LOCALVOICE_LFM3_MODEL_DIR=_posix(models))
    return bash, env


def _run_bash(script, bash, env, **updates):
    return subprocess.run([bash, _posix(script)], env={**env, **updates},
                          capture_output=True, text=True, timeout=15)


@pytest.fixture
def launcher(tmp_path):
    bash, env = _fake_inputs(tmp_path)

    def run(**updates):
        return _run_bash(SERVER_SCRIPT, bash, env, **updates)
    return run, tmp_path


@pytest.fixture
def product_launcher(tmp_path):
    bash, env = _fake_inputs(tmp_path)

    def run(**updates):
        return _run_bash(PRODUCT_SCRIPT, bash, env, **updates)
    return run


def test_standard_variant_is_default(launcher):
    run, _ = launcher
    result = run()
    assert result.returncode == 0, result.stderr
    assert 'LFM3-Omni-2B-Q4_K_M.gguf' in result.stdout
    assert 'mmproj-LFM3-Omni-2B-Q4_K_M.gguf' in result.stdout


def test_research_variant_requires_both_artifacts_and_selects_them(launcher):
    run, root = launcher
    missing = run(LOCALVOICE_LFM3_VARIANT='research')
    assert missing.returncode != 0
    assert 'LOCALVOICE_LFM3_RESEARCH_MODEL' in missing.stderr
    model, projector = root / 'research.gguf', root / 'projector.gguf'
    model.touch()
    projector.touch()
    result = run(LOCALVOICE_LFM3_VARIANT='research', LOCALVOICE_LFM3_RESEARCH_MODEL=_posix(model),
                 LOCALVOICE_LFM3_RESEARCH_PROJECTOR=_posix(projector))
    assert result.returncode == 0, result.stderr
    assert _posix(model) in result.stdout
    assert _posix(projector) in result.stdout


def test_unknown_variant_fails_closed(launcher):
    run, _ = launcher
    result = run(LOCALVOICE_LFM3_VARIANT='unknown')
    assert result.returncode != 0
    assert 'Unknown LFM3 variant' in result.stderr


def test_server_honors_the_mmoffload_kill_switch(launcher):
    run, _ = launcher
    default = run()
    assert default.returncode == 0, default.stderr
    assert '--no-mmproj-offload' not in default.stdout
    disabled = run(MMOFFLOAD='0')
    assert disabled.returncode == 0, disabled.stderr
    assert '--no-mmproj-offload' in disabled.stdout


def test_product_launcher_derives_its_root_and_applies_the_4gb_config(product_launcher):
    result = product_launcher()
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    assert '--no-mmproj-offload' in args
    assert args[args.index('--ctx-size') + 1] == '1280'
    assert args[args.index('--poll') + 1] == '0'
    assert '-np' in args and args[args.index('-np') + 1] == '1'
    assert args[args.index('--flash-attn') + 1] == 'on'


def test_product_launcher_keeps_1536_an_explicit_choice(product_launcher):
    result = product_launcher(LOCALVOICE_CONTEXT_SIZE='1536')
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    assert args[args.index('--ctx-size') + 1] == '1536'


def test_shell_launchers_do_not_hardcode_the_checkout_path():
    text = PRODUCT_SCRIPT.read_text(encoding='utf-8')
    assert 'BASH_SOURCE' in text
    assert 'cd "$ROOT"' in text
    assert '/mnt/e/Repos' not in text
    assert 'export MMOFFLOAD=0' in text
    assert 'LOCALVOICE_CONTEXT_SIZE:-${CTX:-1280}' in text
