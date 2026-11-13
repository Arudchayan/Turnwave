import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'vram_breakdown.py'
spec = importlib.util.spec_from_file_location('vram_breakdown', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_parse_single_gpu_line_with_whitespace():
    assert module.parse_memory_used('  3821 \n') == 3821


def test_parse_takes_first_gpu_of_multi_gpu_output():
    assert module.parse_memory_used('4096\n8192\n') == 4096


def test_parse_rejects_bad_line():
    with pytest.raises(ValueError):
        module.parse_memory_used('[N/A]\n')


def test_parse_rejects_empty_output():
    with pytest.raises(ValueError):
        module.parse_memory_used('\n  \n')


def test_run_steps_records_deltas_in_order():
    events = []
    samples = iter([100, 300, 250, 250])

    def sample():
        value = next(samples)
        events.append(('sample', value))
        return value

    def make_start(name):
        def start():
            events.append(('start', name))

        return start

    steps = [{'name': name, 'start': make_start(name)} for name in ['server', 'app', 'warmup']]
    rows = module.run_steps(steps, sample, sleep_s=0)

    assert rows == [
        {'name': 'server', 'memory_used_mib': 300, 'delta_mib': 200},
        {'name': 'app', 'memory_used_mib': 250, 'delta_mib': -50},
        {'name': 'warmup', 'memory_used_mib': 250, 'delta_mib': 0},
    ]
    assert events == [
        ('sample', 100),
        ('start', 'server'), ('sample', 300),
        ('start', 'app'), ('sample', 250),
        ('start', 'warmup'), ('sample', 250),
    ]


def test_load_step_file_requires_name_and_command(tmp_path):
    good = tmp_path / 'good.json'
    good.write_text('[{"name": "a", "command": "echo a"}]', encoding='utf-8')
    assert module.load_step_file(good) == [{'name': 'a', 'command': 'echo a'}]

    bad = tmp_path / 'bad.json'
    bad.write_text('[{"name": "a"}]', encoding='utf-8')
    with pytest.raises(ValueError):
        module.load_step_file(bad)
