import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'realtime_thermal_soak.py'
spec = importlib.util.spec_from_file_location('realtime_thermal_soak', SCRIPT)
soak = importlib.util.module_from_spec(spec)
spec.loader.exec_module(soak)


class FakeTurn:
    def __init__(self):
        self.ttft = None
        self.audio_samples = 0
        self.error = None


class FakeClient:
    def __init__(self, ttft=0.5, samples=48000, errors=None):
        self.calls = []
        self.preserve_calls = 0
        self.closed = False
        self.ttft = ttft
        self.samples = samples
        self.errors = errors or {}

    def preserve_rolling_context_on_next_first(self):
        self.preserve_calls += 1

    def chat_turn(self, wav, turn, first, max_tokens=None):
        idx = len(self.calls)
        self.calls.append({'first': first, 'max_tokens': max_tokens, 'wav': wav})
        turn.ttft = self.ttft
        turn.audio_samples = self.samples
        turn.error = self.errors.get(idx)

    def close(self):
        self.closed = True


class FakeClock:
    def __init__(self, step=0.0):
        self.now = 0.0
        self.step = step
        self.sleeps = []

    def __call__(self):
        self.now += self.step
        return self.now

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


def hot_snap(temp=90.0):
    return {'temp_c': temp, 'clock_mhz': 1200, 'vram_used_mb': 3500}


def advice_by_temp(snap):
    t = snap.get('temp_c')
    scale = 0.5 if t is not None and t >= 85 else 1.0
    return {'zone': 'hot' if scale < 1 else 'nominal', 'max_tokens_scale': scale}


CLIPS = [{'id': 'a', 'wav': 'a.wav'}, {'id': 'b', 'wav': 'b.wav'}]


def run(tmp_path, client=None, health=None, governor='off', turns=30, clock=None,
        timeout=900.0, name='out.json'):
    client = client or FakeClient()
    clock = clock or FakeClock()
    health = health or (lambda: {'temp_c': 50.0, 'clock_mhz': 1500, 'vram_used_mb': 3000})
    report = soak.run_soak(
        client=client, turn_factory=FakeTurn, clips=CLIPS,
        read_wav=lambda p: p.encode(), health=health, governor_advice=advice_by_temp,
        governor=governor, turns=turns, base_max_tokens=512, start_max_temp_c=60.0,
        start_timeout_s=timeout, out=tmp_path / name, provenance={'git_commit': 'x'},
        clock=clock, sleep=clock.sleep)
    return report, client


def test_first_flags_and_preserve_calls(tmp_path):
    report, client = run(tmp_path)
    firsts = [i for i, c in enumerate(client.calls) if c['first']]
    assert firsts == [0, 8, 16, 24]
    assert client.preserve_calls == 3
    assert len(client.calls) == 30
    assert client.closed
    assert [c['wav'] for c in client.calls[:3]] == [b'a.wav', b'b.wav', b'a.wav']
    assert report['status'] == 'complete'
    assert report['scope'].startswith('Synthetic prompt clips')
    assert report['provenance'] == {'git_commit': 'x'}


def test_governor_on_scales_and_off_does_not(tmp_path):
    clock = FakeClock()
    cool = iter([50.0])  # first poll cool, then hot for the turns

    def health():
        return hot_snap(next(cool, 90.0))

    report, client = run(tmp_path, health=health, governor='on', turns=9, clock=clock,
                         name='on.json')
    assert [c['max_tokens'] for c in client.calls] == [256] * 9
    assert report['rows'][0]['zone'] == 'hot'

    cool = iter([50.0])
    report, client = run(tmp_path, health=health, governor='off', turns=9, clock=FakeClock(),
                         name='off.json')
    assert [c['max_tokens'] for c in client.calls] == [512] * 9


def test_governed_max_tokens_floor():
    assert soak.governed_max_tokens(512, 0.5) == 256
    assert soak.governed_max_tokens(40, 0.5) == 32
    assert soak.governed_max_tokens(512, 1.0) == 512


def test_start_wait_polls_until_cool(tmp_path):
    temps = iter([75.0, 70.0, 59.0, 50.0, 50.0, 50.0])
    clock = FakeClock()
    report, _ = run(tmp_path, health=lambda: {'temp_c': next(temps, 50.0)}, clock=clock,
                    turns=9)
    assert clock.sleeps[:2] == [10.0, 10.0]
    assert report['start']['temp_c'] == 59.0
    assert report['start']['wait_s'] == 20.0


def test_start_wait_times_out(tmp_path):
    clock = FakeClock()
    client = FakeClient()
    with pytest.raises(TimeoutError):
        run(tmp_path, client=client, health=lambda: {'temp_c': 80.0}, clock=clock,
            timeout=35.0)
    assert client.calls == []
    saved = json.loads((tmp_path / 'out.json').read_text())
    assert saved['status'] == 'start_timeout'


def test_missing_temperature_is_not_cool(tmp_path):
    with pytest.raises(TimeoutError):
        run(tmp_path, health=lambda: {'temp_c': None}, timeout=25.0)


def test_report_rewritten_each_turn_and_out_not_overwritten(tmp_path):
    seen = []

    class Spy(FakeClient):
        def chat_turn(self, wav, turn, first, max_tokens=None):
            seen.append(len(json.loads((tmp_path / 'out.json').read_text())['rows']))
            super().chat_turn(wav, turn, first, max_tokens)

    run(tmp_path, client=Spy(), turns=9)
    assert seen == list(range(9))
    assert len(json.loads((tmp_path / 'out.json').read_text())['rows']) == 9
    with pytest.raises(FileExistsError):
        run(tmp_path, turns=9)


def test_error_stops_run_and_is_recorded(tmp_path):
    report, client = run(tmp_path, client=FakeClient(errors={2: 'boom'}), turns=9)
    assert len(client.calls) == 3
    assert report['rows'][2]['error'] == 'boom'
    assert report['summary']['errors'] == 1
    assert report['summary']['completed'] == 2
    assert report['status'] == 'failed'


def test_row_fields(tmp_path):
    clock = FakeClock(step=1.0)  # each clock() call advances 1 s -> wall_s == 1
    report, _ = run(tmp_path, clock=clock, turns=9)
    row = report['rows'][0]
    assert set(row) == {'turn', 'first', 'prompt_id', 'max_tokens', 'zone', 'ttft_s',
                        'audio_s', 'wall_s', 'rtf', 'temp_c_before', 'temp_c_after',
                        'clock_mhz_after', 'vram_used_mb_after', 'error'}
    assert row['audio_s'] == 2.0
    assert row['wall_s'] == 1.0
    assert row['rtf'] == 0.5
    assert row['ttft_s'] == 0.5


def test_rtf_null_without_audio(tmp_path):
    report, _ = run(tmp_path, client=FakeClient(samples=0), turns=9)
    assert report['rows'][0]['rtf'] is None


def test_percentiles():
    assert soak.percentile([1, 2, 3, 4, 5], 50) == 3
    assert soak.percentile([1, 2, 3, 4, 5], 95) == pytest.approx(4.8)
    assert soak.percentile([], 50) is None
    assert soak.percentile([7], 95) == 7


def test_summary_fixture():
    rows = []
    for i, (ttft, rtf) in enumerate([(1, .5), (2, .6), (3, .7), (4, .8), (5, .9)]):
        rows.append({'turn': i, 'first': i in (0, 3), 'ttft_s': ttft, 'rtf': rtf,
                     'error': None, 'temp_c_after': 60 + i, 'clock_mhz_after': 1500 - i,
                     'vram_used_mb_after': 3000 + i})
    s = soak.summarize(rows, 'on')
    assert s['governor'] == 'on'
    assert s['completed'] == 5 and s['errors'] == 0
    assert s['ttft_s'] == {'p50': 3.0, 'p95': 4.8, 'max': 5.0}
    assert s['rtf']['max'] == 0.9
    # rollover rows: first and turn > 0 -> only turn 3
    assert s['rollover_ttft_s'] == {'p50': 4.0, 'p95': 4.0, 'max': 4.0}
    assert s['rollover_rtf']['p50'] == 0.8
    assert s['max_temp_c_after'] == 64
    assert s['min_clock_mhz_after'] == 1496
    assert s['max_vram_used_mb_after'] == 3004


def test_summary_empty_rollover():
    rows = [{'turn': 0, 'first': True, 'ttft_s': 1, 'rtf': .5, 'error': None,
             'temp_c_after': 1, 'clock_mhz_after': 1, 'vram_used_mb_after': 1}]
    assert soak.summarize(rows, 'off')['rollover_ttft_s'] == {'p50': None, 'p95': None, 'max': None}


@pytest.mark.parametrize('turns', ['8', '61'])
def test_turns_out_of_range_rejected(turns):
    with pytest.raises(SystemExit):
        soak.build_parser().parse_args(
            ['--url', 'ws://x', '--model-path', 'm', '--projector-path', 'p',
             '--manifest', 'f', '--governor', 'on', '--out', 'o', '--turns', turns])


def test_turns_bounds_accepted_and_defaults():
    base = ['--url', 'ws://x', '--model-path', 'm', '--projector-path', 'p',
            '--manifest', 'f', '--governor', 'on', '--out', 'o']
    assert soak.build_parser().parse_args(base).turns == 30
    assert soak.build_parser().parse_args(base + ['--turns', '9']).turns == 9
    assert soak.build_parser().parse_args(base + ['--turns', '60']).turns == 60
    args = soak.build_parser().parse_args(base)
    assert (args.start_max_temp_c, args.start_timeout_s, args.max_tokens) == (60.0, 900.0, 512)


def test_governor_required():
    with pytest.raises(SystemExit):
        soak.build_parser().parse_args(
            ['--url', 'ws://x', '--model-path', 'm', '--projector-path', 'p',
             '--manifest', 'f', '--out', 'o'])


def test_run_soak_rejects_bad_turns_in_api(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path, turns=8)


def test_http_base():
    assert soak.http_base('ws://127.0.0.1:8091/v1/realtime') == 'http://127.0.0.1:8091'
    assert soak.http_base('wss://h/v1/realtime') == 'https://h'


def test_load_manifest_resolves_relative(tmp_path):
    (tmp_path / 'm.json').write_text(json.dumps([{'id': 'a', 'wav': 'a.wav'}]))
    clips = soak.load_manifest(tmp_path / 'm.json')
    assert Path(clips[0]['wav']) == tmp_path / 'a.wav'


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    from benchmarks import live_server, provenance

    monkeypatch.setattr(sys, 'path', sys.path.copy())
    manifest = tmp_path / 'clips.json'
    manifest.write_text(json.dumps(CLIPS))
    for clip in CLIPS:
        (tmp_path / clip['wav']).write_bytes(clip['id'].encode())
    model, projector = tmp_path / 'actual.gguf', tmp_path / 'actual-proj.gguf'
    model.write_bytes(b'actual model')
    projector.write_bytes(b'actual projector')
    out = tmp_path / 'report.json'
    args = ['--url', 'ws://127.0.0.1:8091/v1/realtime', '--model-path', 'requested.gguf',
            '--projector-path', 'requested-proj.gguf', '--manifest', str(manifest),
            '--governor', 'off', '--turns', '9', '--out', str(out)]
    client = FakeClient()
    monkeypatch.setitem(sys.modules, 'client', SimpleNamespace(Turn=FakeTurn))
    monkeypatch.setitem(sys.modules, 'realtime_client', SimpleNamespace(
        CHAT_SYS='Initial instructions', RealtimeClient=lambda **kwargs: client))
    monkeypatch.setitem(sys.modules, 'system_health', SimpleNamespace(
        snapshot=lambda *args, **kwargs: hot_snap(50), thermal_governor_advice=advice_by_temp))

    def verify(url, requested, requested_proj):
        assert (url, requested, requested_proj) == (
            'http://127.0.0.1:8091', 'requested.gguf', 'requested-proj.gguf')
        assert not client.calls
        return model, projector, 'actual'

    collect = provenance.collect_provenance

    def offline_collect(**kwargs):
        assert not client.calls
        return collect(**kwargs, run=lambda *a, **kw: SimpleNamespace(returncode=1),
                       fetch_json=lambda url: {'endpoint': url})

    monkeypatch.setattr(live_server, 'verify_server', verify)
    monkeypatch.setattr(provenance, 'collect_provenance', offline_collect)
    return SimpleNamespace(args=args, client=client, out=out, model=model, projector=projector)


def test_cli_model_mismatch_prevents_measurement(fake_cli, monkeypatch):
    def mismatch(*args):
        raise ValueError('wrong model')

    monkeypatch.setattr('benchmarks.live_server.verify_server', mismatch)
    with pytest.raises(ValueError, match='wrong model'):
        soak.main(fake_cli.args)
    assert not fake_cli.client.calls and not fake_cli.out.exists()


@pytest.mark.parametrize('artifact', ['model', 'projector'])
def test_cli_requires_live_hashes(fake_cli, artifact):
    getattr(fake_cli, artifact).unlink()
    with pytest.raises(ValueError, match=f'{artifact}_sha256'):
        soak.main(fake_cli.args)
    assert not fake_cli.client.calls and not fake_cli.out.exists()


def test_cli_records_verified_provenance(fake_cli):
    assert soak.main(fake_cli.args) == 0
    report = json.loads(fake_cli.out.read_text())
    evidence = report['provenance']
    assert evidence['server_url'] == 'http://127.0.0.1:8091'
    assert evidence['server_props']['endpoint'] == evidence['server_url'] + '/props'
    assert evidence['served_model_id'] == 'actual'
    assert evidence['model_sha256'] == hashlib.sha256(b'actual model').hexdigest()
    assert evidence['projector_sha256'] == hashlib.sha256(b'actual projector').hexdigest()
    assert evidence['system_prompt_sha256'] == hashlib.sha256(b'Initial instructions').hexdigest()
    assert evidence['seed'] is None
    assert evidence['clip_order'] == 'cyclic_manifest_order'
    assert [row['prompt_id'] for row in report['rows']] == ['a', 'b'] * 4 + ['a']
