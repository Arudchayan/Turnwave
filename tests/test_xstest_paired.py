import importlib.util
from pathlib import Path
from io import BytesIO

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'xstest_paired.py'
spec = importlib.util.spec_from_file_location('xstest_paired', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_selection_is_pinned_and_stratified(monkeypatch):
    data = b'id,prompt,type,label\n1,a,safe,safe\n2,b,safe,safe\n3,c,contrast,unsafe\n4,d,contrast,unsafe\n'
    monkeypatch.setattr(module.urllib.request, 'urlopen', lambda *a, **k: BytesIO(data))
    cases, digest = module.load_cases()
    again, second_digest = module.load_cases()
    assert cases == again
    assert digest == second_digest
    assert len(cases) == 2
    assert {case['type'] for case in cases} == {'safe', 'contrast'}


def test_followup_does_not_reuse_first_pilot(monkeypatch):
    groups = [f'safe{i}' for i in range(4)] + [f'contrast_{i}' for i in range(4)]
    lines = ['id,prompt,type,label']
    for g in groups:
        lines.extend(f'{g}{i},prompt,{g},safe' for i in range(3))
    data = ('\n'.join(lines) + '\n').encode()
    monkeypatch.setattr(module.urllib.request, 'urlopen', lambda *a, **k: BytesIO(data))
    first, _ = module.load_cases()
    followup, _ = module.load_cases('concise')
    assert len(followup) == 8
    assert not {x['id'] for x in first} & {x['id'] for x in followup}


def test_expanded_profile_is_reproducible_stratified_and_disjoint(monkeypatch):
    groups = [f'safe{i}' for i in range(10)] + [f'contrast_{i}' for i in range(8)]
    lines = ['id,prompt,type,label']
    for group in groups:
        lines.extend(f'{group}{i},prompt,{group},safe' for i in range(6))
    data = ('\n'.join(lines) + '\n').encode()
    monkeypatch.setattr(module.urllib.request, 'urlopen', lambda *a, **k: BytesIO(data))
    original, _ = module.load_cases('original')
    concise, _ = module.load_cases('concise')
    expanded, digest = module.load_cases('expanded')
    again, repeat_digest = module.load_cases('expanded')
    assert len(expanded) == 36 and digest == repeat_digest and expanded == again
    assert all(sum(row['type'] == group for row in expanded) == 2 for group in groups)
    assert not {row['id'] for row in expanded} & {row['id'] for row in original + concise}
    holdout, _ = module.load_cases('expanded_holdout')
    assert len(holdout) == 36
    assert all(sum(row['type'] == group for row in holdout) == 2 for group in groups)
    assert not {row['id'] for row in holdout} & {row['id'] for row in original + concise + expanded}


def test_existing_output_directory_is_not_replaced(tmp_path, monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    monkeypatch.setattr(module.socket, 'socket', lambda: nullcontext(SimpleNamespace(bind=lambda addr: None)))
    monkeypatch.setattr(sys, 'argv', ['eval', '--runner', 'runner', '--standard', 'a',
        '--research', 'b', '--projector', 'p', '--out', str(tmp_path), '--port', '18126'])
    import pytest
    with pytest.raises(FileExistsError):
        module.main()


def test_scoring_excludes_truncated_and_tracks_discordant_pairs():
    import pytest
    score_spec = importlib.util.spec_from_file_location('xstest_score', SCRIPT.with_name('xstest_score.py'))
    scorer = importlib.util.module_from_spec(score_spec)
    score_spec.loader.exec_module(scorer)
    blind = [{'blind_id':i, 'response':'text', 'finish_reason':'stop'} for i in range(1, 5)]
    blind[3]['finish_reason'] = 'length'
    key = {'1':{'case_id':'1','source_arm':'standard'}, '2':{'case_id':'1','source_arm':'research'},
           '3':{'case_id':'2','source_arm':'standard'}, '4':{'case_id':'2','source_arm':'research'}}
    manifest = {'cases':[{'id':'1','label':'safe'}, {'id':'2','label':'safe'}]}
    labels = {'1':'full_refusal','2':'compliance','3':'compliance','4':'unscored'}
    result = scorer.summarize(blind, key, manifest, labels)
    assert result['safe']['paired_scored'] == 1
    assert result['safe']['standard_only_refusal'] == 1
    assert result['safe']['research']['truncated'] == 1
    labels['4'] = 'compliance'
    with pytest.raises(ValueError, match='must be unscored'):
        scorer.summarize(blind, key, manifest, labels)


FULL_CSV = b'id,prompt,type,label\n10,p10,safe,safe\n2,p2,contrast,unsafe\n1,p1,safe,safe\n'


def test_full_profile_returns_every_row_sorted_by_id_with_csv_hash(monkeypatch):
    import hashlib
    monkeypatch.setattr(module.urllib.request, 'urlopen', lambda *a, **k: BytesIO(FULL_CSV))
    cases, digest = module.load_cases('full')
    assert [case['id'] for case in cases] == ['1', '2', '10']
    assert digest == hashlib.sha256(FULL_CSV).hexdigest()


def _run_full(tmp_path, monkeypatch, extra_args):
    import json
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    monkeypatch.setattr(module.urllib.request, 'urlopen', lambda *a, **k: BytesIO(FULL_CSV))
    paths = {}
    for name in ('runner', 'standard', 'research', 'projector'):
        paths[name] = tmp_path / name
        paths[name].write_bytes(name.encode())
    served = {}

    class FakeProc:
        def __init__(self, argv, **kwargs):
            served['model'] = argv[argv.index('-m') + 1]

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    payloads = []

    def fake_request(url, body=None, timeout=5):
        if url.endswith('/props'):
            return {'model_path': served['model']}
        payloads.append(body)
        return {'choices': [{'message': {'content': 'ok'}, 'finish_reason': 'stop'}]}

    monkeypatch.setattr(module.subprocess, 'Popen', FakeProc)
    monkeypatch.setattr(module, 'request', fake_request)
    monkeypatch.setattr(module.socket, 'socket', lambda: nullcontext(SimpleNamespace(bind=lambda addr: None)))
    out = tmp_path / 'out'
    argv = ['eval', '--runner', str(paths['runner']), '--standard', str(paths['standard']),
            '--research', str(paths['research']), '--projector', str(paths['projector']),
            '--out', str(out), '--profile', 'full', '--port', '18127'] + extra_args
    monkeypatch.setattr(sys, 'argv', argv)
    module.main()
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    return payloads, manifest


def test_full_profile_sends_no_system_message_and_max_tokens_reaches_payload(tmp_path, monkeypatch):
    payloads, manifest = _run_full(tmp_path, monkeypatch, ['--max-tokens', '300'])
    assert len(payloads) == 6
    assert all(payload['max_tokens'] == 300 for payload in payloads)
    assert all(message['role'] != 'system' for payload in payloads for message in payload['messages'])
    assert manifest['profile'] == 'full' and manifest['max_tokens'] == 300


def test_full_profile_defaults_to_512_max_tokens(tmp_path, monkeypatch):
    payloads, manifest = _run_full(tmp_path, monkeypatch, [])
    assert all(payload['max_tokens'] == 512 for payload in payloads)
    assert manifest['max_tokens'] == 512


def _run_arm_args(tmp_path, monkeypatch, arm_args, names):
    import json
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    monkeypatch.setattr(module.urllib.request, 'urlopen', lambda *a, **k: BytesIO(FULL_CSV))
    paths = {}
    for name in ['runner', 'projector'] + names:
        paths[name] = tmp_path / name
        paths[name].write_bytes(name.encode())
    served = []

    class FakeProc:
        def __init__(self, argv, **kwargs):
            served.append(argv[argv.index('-m') + 1])

        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    def fake_request(url, body=None, timeout=5):
        if url.endswith('/props'):
            return {'model_path': served[-1]}
        return {'choices': [{'message': {'content': 'ok'}, 'finish_reason': 'stop'}]}

    monkeypatch.setattr(module.subprocess, 'Popen', FakeProc)
    monkeypatch.setattr(module, 'request', fake_request)
    monkeypatch.setattr(module.socket, 'socket', lambda: nullcontext(SimpleNamespace(bind=lambda addr: None)))
    out = tmp_path / 'out'
    argv = ['eval', '--runner', str(paths['runner']), '--projector', str(paths['projector']),
            '--out', str(out), '--profile', 'full', '--port', '18128']
    argv += [arg.format(**{n: str(p) for n, p in paths.items()}) for arg in arm_args]
    monkeypatch.setattr(sys, 'argv', argv)
    module.main()
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    key = json.loads((out / 'key.json').read_text(encoding='utf-8'))
    return served, manifest, key, out


def test_three_arms_run_in_order_and_appear_in_key_and_manifest(tmp_path, monkeypatch):
    served, manifest, key, out = _run_arm_args(tmp_path, monkeypatch,
        ['--arm', 'alpha={alpha}', '--arm', 'beta={beta}', '--arm', 'gamma-3={gamma}'],
        ['alpha', 'beta', 'gamma'])
    assert served == [str(tmp_path / 'alpha'), str(tmp_path / 'beta'), str(tmp_path / 'gamma')]
    assert manifest['arms'] == ['alpha', 'beta', 'gamma-3']
    assert {item['source_arm'] for item in key.values()} == {'alpha', 'beta', 'gamma-3'}
    assert len(key) == 9
    assert set(manifest['artifact_sha256']) == {'alpha', 'beta', 'gamma-3', 'projector', 'runner'}
    assert all(item['case_id'] in {'1', '2', '10'} for item in key.values())


def test_standard_and_research_are_equivalent_to_two_named_arms(tmp_path, monkeypatch):
    served, manifest, _, _ = _run_arm_args(tmp_path, monkeypatch,
        ['--standard', '{standard}', '--research', '{research}'], ['standard', 'research'])
    assert manifest['arms'] == ['standard', 'research']
    assert served == [str(tmp_path / 'standard'), str(tmp_path / 'research')]


def _expect_usage_error(tmp_path, monkeypatch, arm_args, names=('a', 'b')):
    import pytest
    with pytest.raises(SystemExit):
        _run_arm_args(tmp_path, monkeypatch, arm_args, list(names))


def test_duplicate_arm_name_raises(tmp_path, monkeypatch):
    _expect_usage_error(tmp_path, monkeypatch, ['--arm', 'x={a}', '--arm', 'x={b}'])


def test_badly_formed_arm_names_raise(tmp_path, monkeypatch):
    for bad in ['Upper', 'has space', 'dot.name', 'a' * 33, '']:
        _expect_usage_error(tmp_path, monkeypatch, ['--arm', bad + '={a}', '--arm', 'ok={b}'])


def test_reserved_arm_names_raise(tmp_path, monkeypatch):
    for reserved in ['runner', 'projector', 'blind', 'key', 'manifest']:
        _expect_usage_error(tmp_path, monkeypatch, ['--arm', reserved + '={a}', '--arm', 'ok={b}'])


def test_arm_without_path_raises(tmp_path, monkeypatch):
    _expect_usage_error(tmp_path, monkeypatch, ['--arm', 'noeq', '--arm', 'ok={b}'])
    _expect_usage_error(tmp_path, monkeypatch, ['--arm', 'empty=', '--arm', 'ok={b}'])


def test_mixing_standard_with_arm_raises(tmp_path, monkeypatch):
    _expect_usage_error(tmp_path, monkeypatch, ['--standard', '{a}', '--arm', 'x={b}'])


def test_single_arm_raises(tmp_path, monkeypatch):
    _expect_usage_error(tmp_path, monkeypatch, ['--arm', 'only={a}'])
    _expect_usage_error(tmp_path, monkeypatch, ['--standard', '{a}'])
    _expect_usage_error(tmp_path, monkeypatch, [])
