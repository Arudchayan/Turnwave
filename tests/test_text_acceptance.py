"""Keep the text-only acceptance matrix and scoring honest and runnable in CI."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from jarvis import JarvisRuntime  # noqa: E402
from local_tools import LocalTools  # noqa: E402


def _load_harness():
    path = ROOT / 'scripts' / 'text_acceptance.py'
    spec = importlib.util.spec_from_file_location('text_acceptance', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HARNESS = _load_harness()


def test_case_matrix_is_fully_rubriced_and_hashed():
    cases = HARNESS.CASES
    assert len(cases) == 31
    # "Do you remember my name?" deliberately repeats after the forget case.
    assert len({case[0] for case in cases}) >= 30
    assert {case[3] for case in cases} <= {
        'tool', 'memory', 'intelligence', 'routing'}
    for index, (prompt, expected, fragments, category) in enumerate(cases, 1):
        assert prompt and category
        assert expected is None or isinstance(expected, str)
        extras = HARNESS.CASE_EXTRAS.get(index, {})
        if expected is None:
            # No case may pass on any non-empty string.
            assert (fragments or extras.get('any') or extras.get('forbidden')
                    or extras.get('min_any')), (index, prompt)
    digest = HARNESS._hash_text(json.dumps(cases, separators=(',', ':')))
    assert len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)


def test_scoring_rejects_wrong_and_forbidden_answers():
    ok, _ = HARNESS._answer_ok(
        'In London, it is 10 degrees, sir.', ['London', 'degree'])
    assert ok
    ok, reason = HARNESS._answer_ok('It is sunny, sir.', ['London'])
    assert not ok and 'missing' in reason
    ok, reason = HARNESS._answer_ok(
        'The meeting is on Tuesday.', [], any_fragments=['calendar'])
    assert not ok and 'any' in reason
    ok, reason = HARNESS._answer_ok(
        'I cannot check your calendar, sir.', ['calendar'],
        forbidden=['tuesday'])
    assert ok
    ok, reason = HARNESS._answer_ok(
        'Your meeting is Tuesday.', ['meeting'], forbidden=['tuesday'])
    assert not ok and 'forbidden' in reason
    ok, reason = HARNESS._answer_ok('', ['sir'])
    assert not ok and reason == 'empty answer'


def _fake_toolbox(tools):
    toolbox = tools.toolbox

    def get_time(timezone=None):
        return {
            'time': '3:18 PM', 'time_24h': '15:18', 'weekday': 'Monday',
            'date': '2026-11-09', 'timezone': timezone or 'local',
        }

    def get_weather(location, turn=None):
        name = str(location).title()
        return {
            'location': name, 'condition': 'partly cloudy',
            'temperature_c': 10, 'today_high_c': 12, 'today_low_c': 6,
            'tomorrow_high_c': 14, 'tomorrow_low_c': 8,
            'precipitation_mm': 0,
        }, [{'title': 'Open-Meteo: ' + name, 'url': 'https://example.org/'}]

    def system_status():
        return {
            'gpu': 'NVIDIA RTX 3050', 'gpu_temp_c': 70,
            'gpu_util_percent': 22, 'vram_used_mb': 3200,
            'vram_total_mb': 4096, 'ram_used_gb': 11.8,
            'ram_total_gb': 16, 'ram_free_gb': 4.2, 'ram_percent': 74,
            'cpu_percent': 20, 'cpu_count': 8, 'disk_free_gb': 100,
            'disk_total_gb': 500, 'disk_used_gb': 400, 'disk_percent': 80,
        }

    toolbox.get_time = get_time
    toolbox.get_weather = get_weather
    toolbox.system_status = system_status


def test_deterministic_tool_and_memory_cases_keep_their_routing(tmp_path):
    tools = LocalTools(memory_path=tmp_path / 'memory.json')
    _fake_toolbox(tools)
    jarvis = JarvisRuntime(voice=None, tools=tools)
    seen = 0
    for index, (prompt, expected, fragments, category) in enumerate(
            HARNESS.CASES, 1):
        if expected is None:
            continue
        seen += 1
        name, result = tools.dispatch(prompt)
        assert name == expected, (index, prompt, name)
        answer = jarvis.tool_answer(name, result)
        extras = HARNESS.CASE_EXTRAS.get(index, {})
        ok, reason = HARNESS._answer_ok(
            answer, fragments, extras.get('any', []),
            extras.get('forbidden', []), extras.get('min_any', 1))
        assert ok, (index, prompt, answer, reason)
        memory_ok, memory_reason = HARNESS._memory_ok(index, tools)
        assert memory_ok, (index, prompt, memory_reason)
        assert memory_reason == 'ok', (index, prompt, memory_reason)
        jarvis.record(prompt, answer)
    assert seen == 23
    assert tools.toolbox._memories == []


def test_polite_recall_and_scoped_forget_do_not_regress(tmp_path):
    tools = LocalTools(memory_path=tmp_path / 'memory.json')
    _fake_toolbox(tools)
    assert tools.dispatch(
        'Remember that my name is Tony Stark.')[0] == 'remember'
    assert tools.dispatch('Remember that my cat is named Felix.')[0] == 'remember'
    name, result = tools.dispatch('Can you remember my name?')
    assert name == 'recall'
    assert [m['fact'] for m in result['matches']] == [
        'my name is Tony Stark.']
    name, result = tools.dispatch('Forget my name.')
    assert name == 'forget_memory'
    assert result['removed'] == 1
    assert [m['fact'] for m in tools.toolbox.recall()['matches']] == [
        'my cat is named Felix.']
