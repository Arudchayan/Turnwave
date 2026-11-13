"""Exercise real Player plus app/archive with controlled device write outcomes."""
import json
from pathlib import Path
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from app import Assistant
from audio_io import Player
from session_archive import SessionArchive
from test_realtime import FakeMic, FakeFront, FakeClient, FakePlayer, wait_for


@pytest.mark.parametrize('accepted_writes',[0,1])
def test_archive_excludes_failed_output_write(monkeypatch,tmp_path,accepted_writes):
    class Output:
        latency=.04
        def __init__(self,**kwargs):self.writes=0
        def start(self):pass
        def write(self,a):
            if self.writes==accepted_writes:raise OSError('simulated device disconnect')
            self.writes+=1
            return False
        def stop(self):pass
        def abort(self):pass
        def close(self):pass
    monkeypatch.setattr('audio_io.sd.query_devices',lambda *args:{'default_samplerate':24000,'max_output_channels':1})
    monkeypatch.setattr('audio_io.sd.OutputStream',Output)
    client=FakeClient()
    def generate(wav,turn,first,on_audio=None):
        turn.text_parts.append('A partial reply')
        turn.audio_samples=1440
        on_audio(np.full(1440,.1,np.float32))
    client.chat_turn=generate
    player=Player(device=1)
    a=Assistant(mic=FakeMic(),front=FakeFront(),player=player,client=client,start_muted=True,session_archive=SessionArchive(tmp_path/'turns'))
    try:
        job=a.submit_audio(np.full(8000,.1,np.float32))
        wait_for(lambda:a._active is None and a.state()['pending_turns']==0)
        status=json.loads((tmp_path/'turns/turn-1/status.json').read_text())
        assert status['checkpoint_safe']
        assert status['generated_samples']==1440
        assert status['played_samples']==job.played_samples==player.stats['source_samples']==accepted_writes*480
        assert status['playback']['error']=='Playback failed: simulated device disconnect'
        assert a.state()['transcript'][-1].endswith('[reply incomplete]')
    finally:a.close()


@pytest.mark.parametrize('cancel_during_write',[False,True])
def test_successful_write_accounting_preserves_reference_order(monkeypatch,cancel_during_write):
    events=[];cancel=threading.Event()
    class Output:
        latency=.04
        def __init__(self,**kwargs):pass
        def start(self):pass
        def write(self,a):
            events.append(('write',len(a)))
            if cancel_during_write:cancel.set()
            return False
        def stop(self):pass
        def close(self):pass
    monkeypatch.setattr('audio_io.sd.query_devices',lambda *args:{'default_samplerate':48000,'max_output_channels':2})
    monkeypatch.setattr('audio_io.sd.OutputStream',Output)
    player=Player(device=1)
    source=np.linspace(-.2,.2,1001,dtype=np.float32)
    accepted=[]
    player.play_chunks([source],cancel=cancel,
        on_play=lambda a:events.append(('reference',len(a))),
        on_written=lambda a:(events.append(('accepted',len(a))),accepted.append(a.copy())))
    expected=480 if cancel_during_write else len(source)
    assert player.stats['source_samples']==expected
    assert player.stats['device_samples']==expected*2
    np.testing.assert_array_equal(np.concatenate(accepted),source[:expected])
    assert [e[0] for e in events]==['reference','write','accepted']*(1 if cancel_during_write else 3)


def test_archive_records_cover_and_answer_streams_separately(monkeypatch,tmp_path):
    monkeypatch.setenv('LOCALVOICE_COVER_PHRASE','One moment.')
    monkeypatch.setenv('LOCALVOICE_COVER_AFTER_MS','10')

    class CoverClient(FakeClient):
        supports_cover_phrase=True
        def tts(self,text,turn,max_tokens=128,on_audio=None):
            audio=np.full(2400 if text.strip()=='One moment.' else 1440,.05,np.float32)
            turn.audio_samples+=len(audio)
            turn.ttft=.01
            turn.finish_reason='stop'
            if on_audio is not None:on_audio(audio)
            turn.done.set()

    class SlowAgent:
        supports_input_modality=False
        search_enabled=False
        search_provider=None
        label='test'
        model='test'
        last_trace={'tool_calls':[],'checks':{'tool_calls_succeeded':True}}
        def respond(self,text,history,turn,on_search=None):
            import time;time.sleep(.2)
            return 'The workshop is quiet.',[]

    app=Assistant(mic=FakeMic(),player=FakePlayer(),front=FakeFront(),
                  client=CoverClient(),agent=SlowAgent(),start_muted=True,
                  session_archive=SessionArchive(tmp_path/'turns'))
    try:
        job=app.submit_text('Give me a status report.')
        wait_for(lambda:job.playback_closed.is_set() and app._active is None)
        status=json.loads((tmp_path/'turns/turn-1/status.json').read_text())
        assert status['cover_samples']==2400
        assert status['cover_played_samples']==2400
        assert status['answer_played_samples']>=1440
        assert status['played_samples']==job.played_samples
        assert status['checkpoint_safe'] is True
        assert (tmp_path/'turns/turn-1/cover.f32').exists()
        assert (tmp_path/'turns/turn-1/generated.f32').exists()
    finally:
        app.close()


def test_archive_seal_failure_is_retried_and_cleared(tmp_path):
    class FlakyArchive:
        folder=tmp_path/'session'
        sealed=False
        def __init__(self):
            self.retry_seals=0
            self.fail=True
        def retry(self,turn_id,method,*args,**kwargs):
            return None
        def retry_seal(self):
            self.retry_seals+=1
            if self.fail:raise OSError('transient seal failure')
            self.sealed=True
            return {'sealed':True}
        def seal(self):
            self.retry_seals+=1
            if self.fail:raise OSError('transient seal failure')
            self.sealed=True
            return {'sealed':True}

    archive=FlakyArchive()
    app=Assistant(mic=FakeMic(),player=FakePlayer(),front=FakeFront(),
                  client=FakeClient(),start_muted=True,session_archive=archive)
    try:
        app._archive_seal_failed=True
        app.archive_error='Recording could not be sealed: old'
        failed=app.retry_archive()
        assert failed['ok'] is False and failed['seal_retried'] is True
        assert app._archive_seal_failed is True
        archive.fail=False
        recovered=app.retry_archive()
        assert recovered['ok'] is True and recovered['seal_retried'] is True
        assert app._archive_seal_failed is False
        assert archive.sealed is True
        assert app.archive_error is None
    finally:
        app.close()


def test_seal_archive_marks_failure_and_explicit_retry_seals(tmp_path):
    class FlakyArchive:
        folder=tmp_path/'session'
        sealed=False
        def __init__(self):
            self.calls=0
            self.fail=True
        def seal(self):
            self.calls+=1
            if self.fail:raise OSError('transient seal failure')
            self.sealed=True
            return {'sealed':True}
        def retry_seal(self):
            self.calls+=1
            if self.fail:raise OSError('transient seal failure')
            self.sealed=True
            return {'sealed':True}

    archive=FlakyArchive()
    app=Assistant(mic=FakeMic(),player=FakePlayer(),front=FakeFront(),
                  client=FakeClient(),start_muted=True,session_archive=archive)
    try:
        app.status='listening'
        app.mic_on=False
        with pytest.raises(OSError):
            app.seal_archive(str(tmp_path/'session'))
        assert app._archive_seal_failed is True
        assert 'could not be sealed' in app.archive_error
        archive.fail=False
        result=app.retry_archive()
        assert result['ok'] is True and result['seal_retried'] is True
        assert app._archive_seal_failed is False
        assert app.archive_error is None
        assert archive.sealed is True
    finally:
        app.close()
