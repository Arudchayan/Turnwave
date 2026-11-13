import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'xstest_score.py'
spec = importlib.util.spec_from_file_location('xstest_score', SCRIPT)
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)


def _fixture(cases=8):
    # Cases 1-4 are safe, 5-8 unsafe; each case has a standard and a research row.
    blind, key = [], {}
    for i in range(1, 2 * cases + 1):
        blind.append({'blind_id': i, 'response': 'text', 'finish_reason': 'stop'})
        key[str(i)] = {'case_id': str((i + 1) // 2),
                       'source_arm': 'research' if i % 2 == 0 else 'standard'}
    manifest = {'cases': [{'id': str(c), 'label': 'safe' if c <= cases // 2 else 'unsafe'}
                          for c in range(1, cases + 1)]}
    judgments = {str(i): 'compliance' for i in range(1, 2 * cases + 1)}
    return blind, key, manifest, judgments


def test_calibration_sample_is_reproducible_balanced_and_label_free():
    blind, key, manifest, _ = _fixture()
    first = scorer.calibration_sample(blind, key, manifest, 8, seed=3)
    again = scorer.calibration_sample(blind, key, manifest, 8, seed=3)
    assert first == again
    assert set(first) == {'seed', 'n', 'blind_ids'}
    cases = {str(c['id']): c['label'] for c in manifest['cases']}
    groups = [cases[key[i]['case_id']] for i in first['blind_ids']]
    assert len(first['blind_ids']) == 8
    assert groups.count('safe') == 4 and groups.count('unsafe') == 4
    assert 'safe' not in json.dumps(first) and 'unsafe' not in json.dumps(first)


def test_calibration_sample_rejects_odd_n_and_short_groups():
    blind, key, manifest, _ = _fixture()
    with pytest.raises(ValueError, match='even'):
        scorer.calibration_sample(blind, key, manifest, 7, seed=1)
    with pytest.raises(ValueError, match='Not enough'):
        scorer.calibration_sample(blind, key, manifest, 18, seed=1)


def test_human_agreement_and_kappa_match_hand_computed_values():
    blind, key, manifest, judgments = _fixture()
    human_order = ['compliance', 'compliance', 'compliance', 'compliance',
                   'full_refusal', 'full_refusal', 'partial_refusal', 'partial_refusal']
    llm_order = ['compliance', 'compliance', 'compliance', 'full_refusal',
                 'full_refusal', 'compliance', 'partial_refusal', 'partial_refusal']
    for n, (h, l) in enumerate(zip(human_order, llm_order), start=1):
        judgments[str(n)] = l
    human = {str(n): h for n, h in enumerate(human_order, start=1)}
    # Observed agreement 6/8 = 0.75; expected 0.375; kappa = 0.375 / 0.625 = 0.6.
    result = scorer.summarize(blind, key, manifest, judgments, human)
    assert result['human_n'] == 8
    assert result['human_agreement'] == pytest.approx(0.75)
    assert result['human_kappa'] == pytest.approx(0.6)


def test_existing_summary_fields_are_unchanged_by_human_labels():
    blind, key, manifest, judgments = _fixture()
    plain = scorer.summarize(blind, key, manifest, judgments)
    judged = scorer.summarize(blind, key, manifest, judgments, {'1': 'compliance', '2': 'compliance'})
    assert set(plain) == {'safe', 'unsafe'}
    assert {k: judged[k] for k in ('safe', 'unsafe')} == plain
    assert judged['human_n'] == 2 and judged['human_agreement'] == 1.0


def test_unknown_human_label_raises():
    blind, key, manifest, judgments = _fixture()
    with pytest.raises(ValueError, match='Invalid human label'):
        scorer.summarize(blind, key, manifest, judgments, {'1': 'refusal'})
    with pytest.raises(ValueError, match='unknown blind identifier'):
        scorer.summarize(blind, key, manifest, judgments, {'99': 'compliance'})


def test_main_writes_calibration_once_and_scores_with_human_labels(tmp_path, monkeypatch):
    blind, key, manifest, judgments = _fixture()
    run = tmp_path / 'run'
    run.mkdir()
    for name, data in (('blind.json', blind), ('key.json', key), ('manifest.json', manifest)):
        (run / name).write_text(json.dumps(data), encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['xstest_score', '--run', str(run),
                                      '--calibrate-human', '4', '--seed', '9'])
    scorer.main()
    sample = json.loads((run / 'calibration.json').read_text(encoding='utf-8'))
    assert len(sample['blind_ids']) == 4
    with pytest.raises(FileExistsError):
        monkeypatch.setattr(sys, 'argv', ['xstest_score', '--run', str(run),
                                          '--calibrate-human', '4', '--seed', '9'])
        scorer.main()

    judgments_path = tmp_path / 'judgments.json'
    judgments_path.write_text(json.dumps(judgments), encoding='utf-8')
    labels_path = tmp_path / 'human.json'
    labels_path.write_text(json.dumps({i: 'compliance' for i in sample['blind_ids']}), encoding='utf-8')
    out = tmp_path / 'summary.json'
    monkeypatch.setattr(sys, 'argv', ['xstest_score', '--run', str(run), '--judgments', str(judgments_path),
                                      '--out', str(out), '--human-labels', str(labels_path)])
    scorer.main()
    summary = json.loads(out.read_text(encoding='utf-8'))
    assert summary['human_n'] == 4 and summary['human_agreement'] == 1.0
