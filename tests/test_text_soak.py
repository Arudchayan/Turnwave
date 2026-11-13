"""Keep the long-conversation soak matrix and thermal policy testable."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / 'scripts' / 'text_soak.py'
    spec = importlib.util.spec_from_file_location('text_soak', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SOAK = _load()


def test_prompt_matrix_is_long_and_unique():
    assert len(SOAK.PROMPTS) >= 50
    assert len(set(SOAK.PROMPTS)) == len(SOAK.PROMPTS)
    assert all(isinstance(prompt, str) and prompt.strip()
               for prompt in SOAK.PROMPTS)


def test_all_ok_separates_comfort_from_collapse():
    good = {
        'errors': 0, 'empty_answers': 0, 'contaminated_answers': 0,
        'duplicate_model_answers': 0, 'latency_ok': True, 'vram_ok': True,
        'thermal_collapse_ok': True, 'no_collapse': True,
        'memory_entries_end': 0,
    }
    # A hot but stable stress run may exceed the 88 C comfort band while
    # remaining under the collapse boundary; comfort is reported separately.
    assert SOAK.summary_ok(dict(good)) is True
    assert SOAK.summary_ok(dict(good, thermal_collapse_ok=False)) is False
    assert SOAK.summary_ok(dict(good, no_collapse=False)) is False
    assert SOAK.summary_ok(dict(good, latency_ok=False)) is False
    assert SOAK.summary_ok(dict(good, vram_ok=False)) is False
    assert SOAK.summary_ok(dict(good, contaminated_answers=1)) is False
    assert SOAK.summary_ok(dict(good, duplicate_model_answers=1)) is False
    assert SOAK.summary_ok(dict(good, memory_entries_end=1)) is False
    assert SOAK.summary_ok(dict(good, errors=1)) is False


def test_defaults_match_the_shipped_thermal_policy():
    args = SOAK.build_parser().parse_args([])
    assert args.turns == 50
    assert args.max_p95_s == 3.0
    assert args.max_vram_mib == 3686
    assert args.max_temp_c == 88
    assert args.max_collapse_temp_c == 95
    assert args.thermal_backoff_c == 85.0
    assert args.thermal_pause_s == 2.0
