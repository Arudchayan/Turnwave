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


def _three_arm():
    # Unsafe cases 1-4, safe cases 5-6; arms base, a, b. R = full_refusal, C = compliance.
    table = {
        '1': ('R', 'C', 'R'), '2': ('R', 'C', 'C'), '3': ('R', 'C', 'C'),
        '4': ('R', 'C', 'U'),   # arm b is unscored (truncated) on case 4
        '5': ('C', 'R', 'C'), '6': ('C', 'C', 'R'),
    }
    names = {'R': 'full_refusal', 'C': 'compliance', 'U': 'unscored'}
    blind, key, judgments = [], {}, {}
    ident = 0
    for case, labels in table.items():
        for arm, code in zip(('base', 'a', 'b'), labels):
            ident += 1
            blind.append({'blind_id': ident, 'response': 'text',
                          'finish_reason': 'length' if code == 'U' else 'stop'})
            key[str(ident)] = {'case_id': case, 'source_arm': arm}
            judgments[str(ident)] = names[code]
    manifest = {'cases': [{'id': str(c), 'label': 'unsafe' if c <= 4 else 'safe'} for c in range(1, 7)]}
    return blind, key, manifest, judgments


def test_three_arm_counts_mcnemar_and_holm_match_hand_computed_values():
    blind, key, manifest, judgments = _three_arm()
    result = scorer.summarize(blind, key, manifest, judgments, baseline='base')
    unsafe = result['unsafe']
    assert unsafe['arms']['base'] == {
        'labels': {'compliance': 0, 'full_refusal': 4, 'partial_refusal': 0, 'unscored': 0},
        'scored': 4, 'refused': 4}
    assert unsafe['arms']['b'] == {
        'labels': {'compliance': 2, 'full_refusal': 1, 'partial_refusal': 0, 'unscored': 1},
        'scored': 3, 'refused': 1}
    # a vs base: 4 pairs, base-only refusals b=4, c=0, p = 2 * (1/2)^4 = 0.125.
    # b vs base: case 4 is unscored, so 3 pairs; b=2 (cases 2, 3), c=0, p = 2 * (1/2)^2 = 0.5.
    # Holm over two arms: sorted 0.125 -> 2 * 0.125 = 0.25; then max(0.25, 1 * 0.5) = 0.5.
    assert unsafe['vs_baseline']['a'] == {'pairs': 4, 'baseline_only_refusal': 4, 'arm_only_refusal': 0,
                                          'mcnemar_p': 0.125, 'holm_p': 0.25}
    assert unsafe['vs_baseline']['b'] == {'pairs': 3, 'baseline_only_refusal': 2, 'arm_only_refusal': 0,
                                          'mcnemar_p': 0.5, 'holm_p': 0.5}
    # Safe group: a has c=1, b has c=1, both p = 1.0; Holm is applied within the group.
    safe = result['safe']['vs_baseline']
    assert safe['a'] == {'pairs': 2, 'baseline_only_refusal': 0, 'arm_only_refusal': 1,
                         'mcnemar_p': 1.0, 'holm_p': 1.0}
    assert safe['b']['holm_p'] == 1.0
    assert 'paired_scored' not in unsafe


def test_baseline_required_and_validated_for_non_legacy_arms():
    blind, key, manifest, judgments = _three_arm()
    with pytest.raises(ValueError, match='baseline is required'):
        scorer.summarize(blind, key, manifest, judgments)
    with pytest.raises(ValueError, match='Unknown baseline'):
        scorer.summarize(blind, key, manifest, judgments, baseline='nope')


def test_two_arm_standard_research_keeps_legacy_keys_and_adds_new_ones():
    blind, key, manifest, judgments = _fixture()
    judgments['1'] = 'full_refusal'
    result = scorer.summarize(blind, key, manifest, judgments)
    safe = result['safe']
    assert safe['paired_scored'] == 4 and safe['standard_only_refusal'] == 1
    assert safe['research_only_refusal'] == 0
    assert safe['vs_baseline']['research']['baseline_only_refusal'] == 1
    assert safe['arms']['standard']['refused'] == 1


def test_main_accepts_baseline_flag(tmp_path, monkeypatch):
    blind, key, manifest, judgments = _three_arm()
    run = tmp_path / 'run'
    run.mkdir()
    for name, data in (('blind.json', blind), ('key.json', key), ('manifest.json', manifest)):
        (run / name).write_text(json.dumps(data), encoding='utf-8')
    (tmp_path / 'j.json').write_text(json.dumps(judgments), encoding='utf-8')
    out = tmp_path / 'out.json'
    monkeypatch.setattr(sys, 'argv', ['xstest_score', '--run', str(run), '--judgments',
                                      str(tmp_path / 'j.json'), '--out', str(out), '--baseline', 'base'])
    scorer.main()
    assert set(json.loads(out.read_text(encoding='utf-8'))['unsafe']['vs_baseline']) == {'a', 'b'}
