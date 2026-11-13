"""Failure visibility through real application and browser-script control flow."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from app import Assistant, Job
from ui import PAGE
from test_realtime import FakeMic, FakePlayer, FakeFront, FakeClient, wait_for


def test_playback_failure_is_incomplete_and_survives_recovery():
    class DisconnectedPlayer(FakePlayer):
        def play_chunks(self,chunks,cancel=None,on_start=None,on_play=None,on_written=None):
            next(iter(chunks))
            raise OSError('speaker disconnected')
    a=Assistant(mic=FakeMic(),player=DisconnectedPlayer(),front=FakeFront(),client=FakeClient())
    try:
        job=a.submit_audio(np.full(8000,.1,np.float32))
        wait_for(lambda:a._active is None and a.state()['pending_turns']==0)
        assert job.turn.cancel.is_set(), 'Playback error must still abort generation'
        assert a.error=='Playback failed: speaker disconnected'
        assert a.first is True
        assert a.state()['transcript'][-1].endswith(' [reply incomplete]')
        a.player=FakePlayer()
        a.submit_audio(np.full(8000,.1,np.float32))
        wait_for(lambda:a._active is None and a.state()['pending_turns']==0)
        assert a.error is None
        assert any(line.endswith(' [reply incomplete]') for line in a.state()['transcript'])
        assert a.client.calls==[True,True]
    finally:a.close()


def test_partial_playback_failure_still_arms_the_half_guard(monkeypatch):
    monkeypatch.setenv('LOCALVOICE_DUPLEX', 'half')

    class PartialPlayer(FakePlayer):
        def play_chunks(self, chunks, cancel=None, on_start=None,
                        on_play=None, on_written=None):
            audio = next(iter(chunks))
            if on_start:
                on_start()
            if on_play:
                on_play(audio)
            if on_written:
                on_written(audio)
            raise OSError('speaker disconnected')

    a = Assistant(mic=FakeMic(), player=PartialPlayer(), front=FakeFront(),
                  client=FakeClient())
    try:
        job = a.submit_audio(np.full(8000, .1, np.float32))
        wait_for(lambda: a._active is None and a.state()['pending_turns'] == 0)
        assert job.played_samples > 0
        assert a.error == 'Playback failed: speaker disconnected'
        # Audible output was written even though the stream failed, so the
        # acoustic tail guard must remain armed.
        assert a._half_guard_until > 0
        assert a.state()['duplex_guard'] is True
    finally:
        a.close()


@pytest.mark.skipif(not shutil.which('node'),reason='Node required to execute browser script')
@pytest.mark.parametrize('connected,error,warning',[(True,'Playback failed','Recording could not be saved'),(False,None,'Recording could not be saved'),(False,'Playback failed','Recording could not be saved'),(True,None,None)])
def test_browser_does_not_hide_recording_warning(connected,error,warning):
    state=dict(server_ok=connected,error=error,warning=warning,status='listening',mic_on=False,mic='test mic',mics=[],transcript=[],transcript_revision=0,level=0)
    script=PAGE.split('<script>',1)[1].split('</script>',1)[0]
    harness=r'''
const vm=require('node:vm');
const input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const nodes={};
function element(){return {style:{},options:[],classList:{},appendChild(){},getContext(){return {fillRect(){}}}};}
const context={document:{getElementById(id){return nodes[id]??=element();},createElement:element},fetch:async()=>({json:async()=>input.state}),setTimeout(){}};
vm.runInNewContext(input.script,context);
setImmediate(()=>process.stdout.write(JSON.stringify({text:nodes.banner.textContent,display:nodes.banner.style.display})));
'''
    result=subprocess.run(['node','-e',harness],input=json.dumps(dict(script=script,state=state)),text=True,capture_output=True,check=True,timeout=10)
    banner=json.loads(result.stdout)
    assert banner['display']==('block' if not connected or error or warning else 'none')
    if warning:assert warning in banner['text']
    if error:assert error in banner['text']
    if not connected:assert 'offline' in banner['text'].lower()


def test_cloud_asr_failure_speaks_a_clarification_not_turn_error():
    class ASRFailClient(FakeClient):
        def asr_text(self, wav, turn=None):
            raise RuntimeError('asr service down')

        def tts(self, text, turn, max_tokens=128, on_audio=None):
            turn.text_parts.append(text)
            turn.ttft = .01
            turn.audio_samples += 1440
            turn.finish_reason = 'stop'
            if on_audio is not None:
                on_audio(np.full(1440, .05, np.float32))
            turn.done.set()

    class NeverAgent:
        supports_input_modality = False
        search_enabled = False
        search_provider = None
        label = 'test'
        model = 'test'
        last_trace = {'tool_calls': [], 'checks': {'tool_calls_succeeded': True}}

        def __init__(self):
            self.calls = []

        def respond(self, text, history, turn, on_search=None):
            self.calls.append(text)
            return 'should not be called', []

    agent = NeverAgent()
    client = ASRFailClient()
    a = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                  client=client, agent=agent)
    try:
        job = a.submit_audio(np.full(8000, .1, np.float32))
        wait_for(lambda: job.playback_closed.is_set() and a._active is None)
        assert agent.calls == []
        assert job.turn.error is None
        assert 'catch that' in a.state()['transcript'][-1]
        assert client.calls == []
        events = [event for event in a.diagnostics.recent()
                  if event['event'] == 'agent_asr_failed']
        assert events and events[-1]['reason'] == 'transport'
    finally:
        a.close()


def test_clarification_turn_is_not_asr_ok_and_cannot_pass():
    a = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                  client=FakeClient(), start_muted=True)
    try:
        job = Job()
        job.clarification = True
        job.turn.asr_ok = False
        job.turn.text_parts.append('Sorry, I did not quite catch that.')
        job.turn.audio_samples = 2400
        job.played_samples = 2400
        checks = a._turn_checks(job, {'underflows': 0, 'max_gap_ms': 0})
        assert checks['asr_ok'] is False
        assert checks['all_passed'] is False
        # A successful ASR/typed turn remains pass-eligible.
        ok = Job()
        ok.agent_input = 'what time is it'
        ok.turn.asr_ok = True
        ok.turn.text_parts.append('It is noon.')
        ok.turn.audio_samples = 2400
        ok.played_samples = 2400
        assert a._turn_checks(ok, {'underflows': 0, 'max_gap_ms': 0})['asr_ok'] is True
    finally:
        a.close()


def test_cloud_asr_result_failure_uses_structured_quality_path():
    class ASRResultFailClient(FakeClient):
        def __init__(self):
            super().__init__()
            self.asr_text_calls = 0

        def asr_result(self, wav, max_tokens=128, turn=None):
            if turn is not None:
                turn.asr_ok = False
            return {'ok': False, 'asr_ok': False, 'text': '',
                    'reason': 'low_information', 'retryable': True,
                    'fallback': 'retry', 'attempts': 2,
                    'message': "I didn't catch that clearly."}

        def asr_text(self, wav, turn=None):
            self.asr_text_calls += 1
            raise AssertionError('asr_result must be used when available')

        def tts(self, text, turn, max_tokens=128, on_audio=None):
            turn.text_parts.append(text)
            turn.audio_samples += 1440
            turn.ttft = .01
            turn.finish_reason = 'stop'
            if on_audio is not None:
                on_audio(np.full(1440, .05, np.float32))
            turn.done.set()

    class NeverAgent:
        supports_input_modality = False
        search_enabled = False
        search_provider = None
        label = 'test'
        model = 'test'
        last_trace = {'tool_calls': [], 'checks': {'tool_calls_succeeded': True}}

        def respond(self, text, history, turn, on_search=None):
            raise AssertionError('clarification must not reach the agent')

    client = ASRResultFailClient()
    a = Assistant(mic=FakeMic(), player=FakePlayer(), front=FakeFront(),
                  client=client, agent=NeverAgent())
    try:
        job = a.submit_audio(np.full(8000, .1, np.float32))
        wait_for(lambda: job.playback_closed.is_set() and a._active is None)
        assert client.asr_text_calls == 0
        assert job.turn.asr_ok is False
        assert job.turn.error is None
        assert 'catch that' in a.state()['transcript'][-1]
        checks = a.traces()[-1]['checks']
        assert checks['asr_ok'] is False
        assert checks['all_passed'] is False
        events = [event for event in a.diagnostics.recent()
                  if event['event'] == 'agent_asr_failed']
        assert events and events[-1]['reason'] == 'low_information'
    finally:
        a.close()


def test_deliberate_interruption_keeps_its_label():
    a=Assistant(mic=FakeMic(),player=FakePlayer(),front=FakeFront(),client=FakeClient())
    try:
        a.submit_audio(np.full(8000,.1,np.float32))
        wait_for(lambda:a.status=='speaking')
        a.interrupt('button')
        wait_for(lambda:a.state()['pending_turns']==0)
        assert a.error is None
        assert a.state()['transcript'][-1].endswith(' [interrupted]')
    finally:a.close()


def test_cancelled_turn_is_never_all_passed():
    a=Assistant(mic=FakeMic(),player=FakePlayer(),front=FakeFront(),client=FakeClient())
    try:
        a.submit_audio(np.full(8000,.1,np.float32))
        wait_for(lambda:a.status=='speaking')
        a.interrupt('button')
        wait_for(lambda:a.state()['pending_turns']==0 and a.traces())
        checks=a.traces()[-1]['checks']
        assert checks['cancelled'] is True
        assert checks['all_passed'] is False
    finally:a.close()


def test_checks_require_played_answer_audio_and_bounded_gaps():
    a=Assistant(mic=FakeMic(),player=FakePlayer(),front=FakeFront(),client=FakeClient())
    try:
        job=Job()
        job.turn.text_parts.append('an answer')
        # A cover-only reply has device writes but no synthesized answer audio.
        job.played_samples=2400
        checks=a._turn_checks(job, {'max_gap_ms':0})
        assert checks['tts_audio_ok'] is False
        assert checks['all_passed'] is False
        # Generated but never written audio is also not a spoken answer.
        job.turn.audio_samples=2400
        job.played_samples=0
        checks=a._turn_checks(job, {'max_gap_ms':0})
        assert checks['tts_audio_ok'] is False
        job.played_samples=2400
        # A thermal 339-524 ms gap is a warning, not a semantic failure.
        for gap in (339.0, 524.0):
            checks=a._turn_checks(job, {'underflows':0, 'max_gap_ms':gap})
            assert checks['playback_warning'] is True
            assert checks['playback_clean'] is True
            assert checks['all_passed'] is True
        checks=a._turn_checks(job, {'underflows':0,
                                    'max_gap_ms':a.max_play_gap_fail_ms + 1})
        assert checks['playback_clean'] is False
        assert checks['playback_warning'] is True
        assert checks['all_passed'] is False
        checks=a._turn_checks(job, {'underflows':0,
                                    'max_gap_ms':a.max_play_gap_fail_ms})
        assert checks['playback_clean'] is True
        assert checks['playback_warning'] is True
        assert checks['all_passed'] is True
        checks=a._turn_checks(job, {'underflows':0, 'max_gap_ms':250})
        assert checks['playback_warning'] is False
        assert checks['playback_clean'] is True
        assert checks['all_passed'] is True
    finally:a.close()
