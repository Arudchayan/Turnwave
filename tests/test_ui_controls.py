"""Actual browser-script controls with delayed and failed server responses."""
import json
import re
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ui import PAGE

HARNESS=r'''
const vm=require('node:vm');
const input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const nodes={},requests=[],timers=[];
const state={status:'listening',phase:'listening',mic_on:false,mic:'test',server_ok:true,mics:[],mic_index:1,transcript:[],transcript_revision:0,level:0,warning:'Recording warning',end_silence_ms:1800};
function element(){const e={style:{},children:[],disabled:false,attrs:{},focus(){context.document.activeElement=e;},setAttribute(k,v){this.attrs[k]=String(v);},getAttribute(k){return this.attrs[k]??null;},removeAttribute(k){delete this.attrs[k];},scrollIntoView(){},set innerHTML(value){this.children=[];},appendChild(c){c.parentNode=this;this.children.push(c);},remove(){const p=this.parentNode;if(p){const i=p.children.indexOf(this);if(i>=0)p.children.splice(i,1);}},getContext(){return {fillRect(){}}}};
 Object.defineProperty(e,'options',{get(){return e.children;}});return e;}
let release,releaseState,stateRequests=0,improveResponse='idle';
const context={AbortController,URL,clearTimeout(id){if(timers[id])timers[id].cleared=true;},setTimeout(fn,ms){timers.push({fn,ms});return timers.length-1;},document:{activeElement:null,getElementById(id){if(!nodes[id]){nodes[id]=element();nodes[id].id=id;}return nodes[id];},createElement:element},fetch:async(path,options={})=>{
 if(path==='/api/improve'){if(options.method==='POST')requests.push({path,body:JSON.parse(options.body)});return {ok:true,json:async()=>({status:options.method==='POST'?'preparing':improveResponse,message:'same'})};}
 if(path==='/api/state'){
  stateRequests++;
  if(input.scenario==='stale_poll'&&stateRequests>1)return new Promise(resolve=>{releaseState=()=>resolve({ok:true,json:async()=>state});});
  if(input.scenario==='state_timeout'&&stateRequests===1)return new Promise((resolve,reject)=>{options.signal?.addEventListener('abort',()=>reject(Object.assign(Error('aborted'),{name:'AbortError'})));});
  return {ok:true,json:async()=>state};
 }
 requests.push({path,body:options.body?JSON.parse(options.body):null});
 if(input.scenario==='search_failure'&&path==='/api/search-provider')return {ok:false,status:400,json:async()=>({error:'Brave search requires an API key'})};
 if(input.scenario==='retry'&&requests.length===1)return {ok:false,status:409,json:async()=>({error:'First attempt failed'})};
 if(input.scenario==='retry'||input.scenario==='successive'||input.scenario==='pause'||input.scenario==='pause_default'||input.scenario==='prompt'||input.scenario==='agent_persona_notes'||input.scenario==='voice_tuning'||input.scenario==='voice_variant'||input.scenario==='search_selection')return {ok:true,status:200,json:async()=>({ok:true})};
 if(path==='/api/interrupt')return {ok:true,status:200,json:async()=>({ok:true})};
 if(input.scenario==='http_error')return {ok:false,status:409,json:async()=>({error:'Microphone unavailable'})};
 if(input.scenario==='network_error')throw Error('connection lost');
 if(input.scenario==='timeout')return new Promise((resolve,reject)=>{options.signal?.addEventListener('abort',()=>reject(Object.assign(Error('aborted'),{name:'AbortError'})));});
 return new Promise(resolve=>{release=()=>resolve({ok:true,status:200,json:async()=>({ok:true})});});
}};
(async()=>{
 vm.runInNewContext(input.script,context);
 await new Promise(setImmediate);
 if(input.scenario==='pause'){
  await nodes.pausesel.onchange({target:{value:'1800'}});
  process.stdout.write(JSON.stringify({requests,value:nodes.pausesel.value}));
 }else if(input.scenario==='pause_fallback'){
  Object.assign(state,{end_silence_ms:800});
  await context.tick();
  const fallback={value:nodes.pausesel.value,disabled:nodes.pausesel.disabled,
   options:nodes.pausesel.children.map(o=>o.textContent),help:nodes['pause-help'].textContent};
  Object.assign(state,{end_silence_ms:2500});
  await context.tick();
  const serverValue={value:nodes.pausesel.value,disabled:nodes.pausesel.disabled,
   options:nodes.pausesel.children.map(o=>o.textContent),help:nodes['pause-help'].textContent};
  Object.assign(state,{end_silence_ms:1800});
  await context.tick();
  process.stdout.write(JSON.stringify({fallback,serverValue,normal:{value:nodes.pausesel.value,
   disabled:nodes.pausesel.disabled,help:nodes['pause-help'].textContent}}));
 }else if(input.scenario==='pause_default'){
  Object.assign(state,{end_silence_ms:2000});
  await context.tick();
  const initial={value:nodes.pausesel.value,disabled:nodes.pausesel.disabled,
   help:nodes['pause-help'].textContent,state:nodes.pausesel.attrs&&nodes.pausesel.attrs['data-pause-state']};
  await nodes.pausesel.onchange({target:{value:'2000'}});
  process.stdout.write(JSON.stringify({initial,value:nodes.pausesel.value,requests,
   disabled:nodes.pausesel.disabled}));
 }else if(input.scenario==='pause_quantized'){
  const rows=[];
  for(const ms of [1504,1792,1984,2208,2000]){
   Object.assign(state,{end_silence_ms:ms});
   await context.tick();
   rows.push({ms,value:nodes.pausesel.value,disabled:nodes.pausesel.disabled,
    title:nodes.pausesel.attrs&&nodes.pausesel.attrs.title,
    help:nodes['pause-help'].textContent});
  }
  process.stdout.write(JSON.stringify({rows}));
 }else if(input.scenario==='pause_unknown'){
  Object.assign(state,{end_silence_ms:1800});
  await context.tick();
  const known={value:nodes.pausesel.value,disabled:nodes.pausesel.disabled};
  Object.assign(state,{end_silence_ms:null});
  await context.tick();
  const unknown={value:nodes.pausesel.value,disabled:nodes.pausesel.disabled,
   help:nodes['pause-help'].textContent,
   state:nodes.pausesel.attrs&&nodes.pausesel.attrs['data-pause-state']};
  Object.assign(state,{end_silence_ms:2000});
  await context.tick();
  const recovered={value:nodes.pausesel.value,disabled:nodes.pausesel.disabled,
   state:nodes.pausesel.attrs&&nodes.pausesel.attrs['data-pause-state']};
  process.stdout.write(JSON.stringify({known,unknown,recovered}));
 }else if(input.scenario==='prompt'){
  const inp=context.document.getElementById('promptin');
  inp.value='   Explain quantum computing   ';
  await nodes.promptform.onsubmit({preventDefault(){}});
  process.stdout.write(JSON.stringify({requests,inputAfter:inp.value}));
 }else if(input.scenario==='agent_persona_notes'){
  await context.tick();
  const personaDisabledInitially=nodes.personasel.disabled;
  await nodes.agentsel.onchange({target:{value:'opencode-go:kimi-k3'}});
  Object.assign(state,{
   agent_mode:true,agent_provider:'OpenCode Go',agent_model:'kimi-k3',agent_persona:'jarvis',
   agent_notes:[{model:'kimi-k3',task:'Architecture',analysis:'FlashAttention-2 SRAM tiling'}]
  });
  await context.tick();
  const personaDisabledAfter=nodes.personasel.disabled;
  const personaVal=nodes.personasel.value;
  await nodes.personasel.onchange({target:{value:'concise'}});
  const notesHdr=nodes.notes.children[0]?.textContent;
  const cardHdr=nodes.notes.children[1]?.children[0]?.textContent;
  const cardBody=nodes.notes.children[1]?.children[1]?.textContent;
  process.stdout.write(JSON.stringify({
   requests,personaDisabledInitially,personaDisabledAfter,personaVal,
   finalPersona:nodes.personasel.value,notes:{notesHdr,cardHdr,cardBody}
  }));
 }else if(input.scenario==='search_failure'){
  Object.assign(state,{agent_mode:true,agent_provider:'OpenCode Zen',agent_model:'kimi-k3',search_provider:'ddg'});
  await context.tick();
  await nodes.searchsel.onchange({target:{value:'brave'}});
  process.stdout.write(JSON.stringify({value:nodes.searchsel.value,banner:nodes.banner.textContent}));
 }else if(input.scenario==='search_selection'){
  Object.assign(state,{agent_mode:true,agent_provider:'OpenCode Zen',agent_model:'kimi-k3',search_provider:'ddg'});
  await context.tick();
  await nodes.searchsel.onchange({target:{value:'bing'}});
  await nodes.agentsel.onchange({target:{value:'opencode-zen:kimi-k3'}});
  process.stdout.write(JSON.stringify({requests,searchValue:nodes.searchsel.value,disabled:nodes.searchsel.disabled}));
 }else if(input.scenario==='voice_variant'){
  Object.assign(state,{voice_variant_enabled:true,voice_variant:'standard',voice_model_id:'/models/standard.gguf',active_turn:false,pending_turns:0});
  await context.tick();
  const initiallyDisabled=nodes.voicevariant.disabled;
  await nodes.voicevariant.onchange({target:{value:'research'}});
  state.active_turn=true;
  await context.tick();
  process.stdout.write(JSON.stringify({requests,initiallyDisabled,busyDisabled:nodes.voicevariant.disabled}));
 }else if(input.scenario==='voice_tuning'){
  await nodes.vpreset.onchange({target:{value:'crisp'}});
  nodes.v_temp.value='0.65';
  nodes.v_voice.value='alloy';
  await nodes.vapplybtn.onclick();
  process.stdout.write(JSON.stringify({requests,status:nodes.vstatus.textContent}));
 }else if(input.scenario==='agent_privacy'){
  Object.assign(state,{agent_mode:true,agent_provider:'OpenCode Go',agent_model:'beam-free',search_enabled:true,search_provider:'ddg',agent_phase:'searching',agent_sources:[{title:'Valid Source',url:'https://example.org/item'},{title:'Bad',url:'javascript:alert(1)'}],audio_diagnostics:{input_gain:1,input_drops:0,echo_score:0.12,residual_rejections:2,playback:{underflows:0,max_gap_ms:4.5}}});
  await context.tick();
  const links=nodes.sources.children.slice(1).map(row=>({href:row.children[0].href,text:row.children[0].textContent}));
  const beamMode=nodes.mode.textContent;
  Object.assign(state,{agent_model:'iceman-contributor-free'});
  await context.tick();
  const icemanMode=nodes.mode.textContent;
  Object.assign(state,{agent_mode:false});
  await context.tick();
  process.stdout.write(JSON.stringify({mode:beamMode,icemanMode,localMode:nodes.mode.textContent,links,diag:nodes.diag.textContent}));
 }else if(input.scenario==='developer'){
  context.document.getElementById('improve-task').value='Fix the empty answer';
  context.document.getElementById('improve-model').value='opencode/deepseek-v4.1-flash-free';
  await nodes['improve-btn'].onclick();
  process.stdout.write(JSON.stringify({requests,status:nodes['improve-status'].textContent}));
 }else if(input.scenario==='activity'){
  Object.assign(state,{agent_mode:true,active_turn:true,agent_phase:'searching'});
  await context.tick();
  const search={label:nodes['activity-text'].textContent,visible:nodes.activity.className};
  state.agent_phase='thinking';await context.tick();
  const thinking={label:nodes['activity-text'].textContent,visible:nodes.activity.className};
  state.active_turn=false;await context.tick();
  process.stdout.write(JSON.stringify({search,thinking,after:nodes.activity.className}));
 }else if(input.scenario==='roles'){
  Object.assign(state,{speaker_label:'LFM3-Omni',thinker_label:'LFM3-Omni',
   thinker_note:'No underneath model is configured. I cannot search or answer that harder question.',
   harder_answer_label:'not configured',agent_mode:false,jarvis_mode:true,
   jarvis_voice:'LFM3',jarvis_ready:true});
  await context.tick();
  const local={chip:nodes.chip_roles.textContent,title:nodes.chip_roles.attrs&&nodes.chip_roles.attrs.title,
   mode:nodes.mode.textContent};
  Object.assign(state,{agent_mode:true,agent_provider:'OpenCode Zen',agent_model:'kimi-k3',
   speaker_label:'LFM3-Omni',thinker_label:'OpenCode Zen (kimi-k3)',thinker_note:'LFM3 speaks. This model thinks.'});
  await context.tick();
  process.stdout.write(JSON.stringify({local,cloud:{chip:nodes.chip_roles.textContent,
   mode:nodes.mode.textContent}}));
 }else if(input.scenario==='duplex'){
  Object.assign(state,{duplex_mode:'half',duplex_guard:true,duplex_tail_ms:1500,echo_tail_ms:1500});
  await context.tick();
  const chip=context.document.getElementById('chip_duplex');
  const note=context.document.getElementById('duplex-note');
  const half={chip:chip.textContent,title:chip.attrs&&chip.attrs.title,
   note:note.textContent,mode:note.attrs&&note.attrs['data-mode']};
  Object.assign(state,{duplex_mode:'full',duplex_guard:false});
  await context.tick();
  const full={chip:chip.textContent,title:chip.attrs&&chip.attrs.title,
   note:note.textContent,mode:note.attrs&&note.attrs['data-mode']};
  process.stdout.write(JSON.stringify({half,full}));
 }else if(input.scenario==='first_message'){
  Object.assign(state,{transcript_revision:1,transcript:['user: Hello there'],
   messages:[{id:1,text:'user: Hello there',sources:[]}]});
  await context.tick();
  process.stdout.write(JSON.stringify({
   announcement:String((context.document.getElementById('announcer')||{}).textContent||''),
   logDisplay:context.document.getElementById('log').style.display,
   emptyHidden:context.document.getElementById('emptystate').hidden}));
 }else if(input.scenario==='improve_cache'){
  improveResponse='editing';
  const node=context.document.getElementById('improve-status');let writes=0,value='';
  Object.defineProperty(node,'textContent',{configurable:true,
   get(){return value;},set(next){writes++;value=String(next);}});
  await context.pollImprover();
  await context.pollImprover();
  process.stdout.write(JSON.stringify({writes,status:value}));
 }else if(input.scenario==='state_timeout'){
  const timer=timers.find(t=>t.ms===4000&&!t.cleared);
  if(timer)timer.fn();
  await new Promise(setImmediate);await new Promise(setImmediate);
  process.stdout.write(JSON.stringify({timed:!!timer,label:nodes.srvlbl.textContent,
   retry:timers.some(t=>t.ms===300&&!t.cleared)}));
 }else if(input.scenario==='historical_sources'){
  Object.assign(state,{agent_mode:true,agent_sources:[{title:'Duplicate',url:'https://duplicate.example/'}],
   transcript_revision:1,messages:[
    {text:'user: First question',sources:[]},
    {text:'assistant: First answer',sources:[{title:'<b>First</b>',url:'https://example.org/first'},
     {title:'Unsafe',url:'javascript:alert(1)'},{title:'Credential',url:'https://user@example.org/'}]}]});
  await context.tick();
  const first=nodes.log.children[1].children[0].children.slice(1).map(a=>({href:a.href,text:a.textContent}));
  state.messages.push({text:'user: Second question',sources:[]},{text:'assistant: Second answer',
   sources:[{title:'Second',url:'https://example.org/second'}]});
  state.transcript_revision=2;
  await context.tick();
  const replies=nodes.log.children.filter(c=>c.className==='msg a').map(c=>({text:c.textContent,
   links:c.children[0].children.slice(1).map(a=>({href:a.href,text:a.textContent}))}));
  process.stdout.write(JSON.stringify({first,replies,globalSources:nodes.sources.children.length}));
 }else if(input.scenario==='pending_transcript'){
  Object.assign(state,{transcript_revision:1,messages:[
   {id:1,text:'user: [0.6s voice]',sources:[]},
   {id:2,text:'assistant: [no reply] [interrupted]',sources:[]},
   {id:3,text:'user: Hello',sources:[]},
   {id:4,text:'assistant: Hi there [interrupted]',sources:[]}]});
  await context.tick();
  const rows=nodes.log.children.map(c=>({className:c.className,text:c.textContent,
   label:c.attrs&&c.attrs['aria-label'],role:c.attrs&&c.attrs.role,
   children:c.children.map(x=>x.textContent)}));
  process.stdout.write(JSON.stringify({rows}));
 }else if(input.scenario==='muted'){
  Object.assign(state,{status:'listening',phase:'listening',mic_on:false,mic:'Microphone A',
   mics:[[1,'Microphone A'],[2,'Microphone A']],mic_index:1});
  await context.tick();
  process.stdout.write(JSON.stringify({status:nodes.st.textContent,className:nodes.st.className,
   badge:nodes.mutedbadge.style.display,device:nodes.devicelbl.textContent,
   deviceTitle:nodes.devicelbl.attrs&&nodes.devicelbl.attrs.title,
   micPressed:nodes.micbtn.attrs&&nodes.micbtn.attrs['aria-pressed'],
   options:nodes.micsel.children.map(o=>({value:o.value,text:o.textContent,label:o.label}))}));
 }else if(input.scenario==='truncated_mics'){
  const name='M'.repeat(48);
  Object.assign(state,{status:'listening',phase:'listening',mic_on:true,mic:name,
   mics:[[4,name],[9,name]],mic_index:4});
  await context.tick();
  process.stdout.write(JSON.stringify({options:nodes.micsel.children.map(o=>o.textContent)}));
 }else if(input.scenario==='stages'){
  Object.assign(state,{status:'recording',phase:'hearing',heard_at:null,gen_start:null,
   first_audio_at:null,mic_on:true});
  await context.tick();
  const hearing={heard:!!(nodes.st_heard.attrs&&nodes.st_heard.attrs['aria-current']),
   under:!!(nodes.st_under.attrs&&nodes.st_under.attrs['aria-current']),
   voice:!!(nodes.st_voice.attrs&&nodes.st_voice.attrs['aria-current']),
   heardClass:nodes.st_heard.className,underClass:nodes.st_under.className};
  Object.assign(state,{status:'thinking',phase:'thinking'});
  await context.tick();
  process.stdout.write(JSON.stringify({hearing,thinking:{
   heard:!!(nodes.st_heard.attrs&&nodes.st_heard.attrs['aria-current']),
   under:!!(nodes.st_under.attrs&&nodes.st_under.attrs['aria-current']),
   heardClass:nodes.st_heard.className,underClass:nodes.st_under.className}}));
 }else if(input.scenario==='stages_voicing'){
  Object.assign(state,{status:'thinking',phase:'thinking',heard_at:4,gen_start:5,
   first_audio_at:null,mic_on:true,active_turn:true});
  await context.tick();
  const voicing={voice:!!(nodes.st_voice.attrs&&nodes.st_voice.attrs['aria-current']),
   voiceClass:nodes.st_voice.className,voiceText:nodes.st_voice.textContent,
   under:nodes.st_under.className,heard:nodes.st_heard.className};
  Object.assign(state,{status:'speaking',phase:'speaking',first_audio_at:6});
  await context.tick();
  const started={voice:!!(nodes.st_voice.attrs&&nodes.st_voice.attrs['aria-current']),
   voiceClass:nodes.st_voice.className,voiceText:nodes.st_voice.textContent};
  Object.assign(state,{status:'thinking',phase:'thinking',gen_start:null,first_audio_at:null});
  await context.tick();
  const noGeneration={voice:!!(nodes.st_voice.attrs&&nodes.st_voice.attrs['aria-current']),
   voiceClass:nodes.st_voice.className,voiceText:nodes.st_voice.textContent};
  Object.assign(state,{status:'speaking',phase:'speaking',gen_start:null,first_audio_at:null});
  await context.tick();
  const phaseOnly={voice:!!(nodes.st_voice.attrs&&nodes.st_voice.attrs['aria-current']),
   voiceClass:nodes.st_voice.className,voiceText:nodes.st_voice.textContent};
  Object.assign(state,{status:'listening',phase:'listening',gen_start:5,first_audio_at:null,
   active_turn:false});
  await context.tick();
  const idleStale={voice:!!(nodes.st_voice.attrs&&nodes.st_voice.attrs['aria-current']),
   voiceClass:nodes.st_voice.className,voiceText:nodes.st_voice.textContent};
  process.stdout.write(JSON.stringify({voicing,started,noGeneration,phaseOnly,idleStale}));
 }else if(input.scenario==='incremental'){
  Object.assign(state,{transcript_revision:1,messages:[
   {id:11,text:'user: One',sources:[]},{id:12,text:'assistant: Two',sources:[]}]});
  await context.tick();
  const first=nodes.log.children[0];
  state.messages.push({id:13,text:'user: Three',sources:[]});state.transcript_revision=2;
  await context.tick();
  process.stdout.write(JSON.stringify({same:first===nodes.log.children[0],
   len:nodes.log.children.length,texts:nodes.log.children.map(c=>c.textContent)}));
 }else if(input.scenario==='settings_expand'){
  context.openSettings();
  process.stdout.write(JSON.stringify({open:nodes.settings.open,
   expanded:nodes.settingsbtn.attrs&&nodes.settingsbtn.attrs['aria-expanded'],
   active:context.document.activeElement&&context.document.activeElement.id}));
 }else if(input.scenario==='settings_toggle'){
  context.openSettings();
  const opened={open:nodes.settings.open,
   expanded:nodes.settingsbtn.attrs&&nodes.settingsbtn.attrs['aria-expanded'],
   active:context.document.activeElement&&context.document.activeElement.id};
  context.openSettings();
  const closed={open:nodes.settings.open,
   expanded:nodes.settingsbtn.attrs&&nodes.settingsbtn.attrs['aria-expanded'],
   active:context.document.activeElement&&context.document.activeElement.id};
  process.stdout.write(JSON.stringify({opened,closed}));
 }else if(input.scenario==='stale_poll'){
  const first=nodes.micbtn.onclick();await new Promise(setImmediate);
  const poll=context.tick();await new Promise(setImmediate);
  release();await first;releaseState();await poll;
  const next=nodes.micbtn.onclick();await new Promise(setImmediate);release();await next;
  process.stdout.write(JSON.stringify({requests}));
 }else if(input.scenario==='retry'||input.scenario==='successive'){
  await nodes.micbtn.onclick();
  const firstBanner=nodes.banner.textContent;
  await nodes.micbtn.onclick();
  process.stdout.write(JSON.stringify({requests,firstBanner,banner:nodes.banner.textContent,disabled:nodes.micbtn.disabled}));
 }else if(input.scenario==='duplicates'){
  const first=nodes.micbtn.onclick();const second=nodes.micbtn.onclick();
  await new Promise(setImmediate);
  const disabled=nodes.micbtn.disabled;
  await nodes.intbtn.onclick();
  if(release)release();
  await Promise.all([first,second]);
  process.stdout.write(JSON.stringify({requests,disabled,enabledAfter:!nodes.micbtn.disabled}));
 }else if(input.scenario==='timeout'){
  const pending=nodes.micbtn.onclick();await new Promise(setImmediate);
  const timer=timers.find(x=>x.ms>=5000&&!x.cleared);
  if(timer)timer.fn();
  await new Promise(setImmediate);
  if(timer)await pending;
  process.stdout.write(JSON.stringify({timed:!!timer,disabled:nodes.micbtn.disabled,banner:nodes.banner.textContent}));
 }else{
  let escaped=null;try{await nodes.micbtn.onclick();}catch(e){escaped=e.message;}
  await context.tick();
  process.stdout.write(JSON.stringify({requests,escaped,banner:nodes.banner.textContent,disabled:nodes.micbtn.disabled}));
 }
})().catch(e=>{process.stderr.write(e.stack);process.exitCode=1});
'''


def run_browser(scenario):
    script=PAGE.split('<script>',1)[1].split('</script>',1)[0]
    result=subprocess.run(['node','-e',HARNESS],input=json.dumps({'script':script,'scenario':scenario}),text=True,encoding='utf-8',capture_output=True,timeout=10,check=True)
    return json.loads(result.stdout)


pytestmark=pytest.mark.skipif(not shutil.which('node'),reason='Node required for actual UI script')


@pytest.mark.parametrize('scenario,message',[('http_error','Microphone unavailable'),('network_error','connection lost')])
def test_action_failure_stays_visible_alongside_recording_warning(scenario,message):
    result=run_browser(scenario)
    assert result['escaped'] is None
    assert message in result['banner']
    assert 'Recording warning' in result['banner']
    assert not result['disabled']


def test_duplicate_mic_click_is_idempotent_and_does_not_block_interrupt():
    result=run_browser('duplicates')
    requests=[r for r in result['requests'] if r['path']=='/api/mic']
    assert len(requests)==1
    assert requests[0]['body']=={'enabled':True}
    assert result['disabled'] and result['enabledAfter']
    assert any(r['path']=='/api/interrupt' for r in result['requests'])


def test_unresponsive_action_times_out_and_releases_control():
    result=run_browser('timeout')
    assert result['timed'] and not result['disabled']
    assert 'timed out' in result['banner'].lower()


def test_successive_mic_intents_use_desired_state_before_next_poll():
    result=run_browser('successive')
    assert [r['body'] for r in result['requests']]==[{'enabled':True},{'enabled':False}]
    assert not result['disabled']


def test_successful_retry_clears_action_error_but_retains_recording_warning():
    result=run_browser('retry')
    assert 'First attempt failed' in result['firstBanner']
    assert 'First attempt failed' not in result['banner']
    assert 'Recording warning' in result['banner']
    assert [r['body'] for r in result['requests']]==[{'enabled':True},{'enabled':True}]


def test_delayed_poll_started_during_action_cannot_reverse_next_mic_intent():
    result=run_browser('stale_poll')
    assert [r['body'] for r in result['requests']]==[{'enabled':True},{'enabled':False}]


def test_pause_selection_sends_requested_duration():
    result=run_browser('pause')
    assert result['requests']==[{'path':'/api/pause','body':{'milliseconds':1800}}]
    assert str(result['value'])=='1800'


def test_agent_mode_sources_and_diagnostics_render_safely():
    result=run_browser('agent_privacy')
    assert 'OpenCode Go (beam-free)' in result['mode']
    assert '30-day data retention' in result['mode']
    assert 'uses prompts and responses to improve this model' in result['icemanMode']
    assert 'improve this model' not in result['localMode']
    assert 'enabled (ddg)' in result['mode'] and 'searching' in result['mode']
    assert result['links']==[{'href':'https://example.org/item','text':'Valid Source'}]
    assert 'underflows 0' in result['diag'] and 'residual rejections 2' in result['diag']


def test_model_choices_disclose_provider_data_terms_before_selection():
    assert 'Go Beam Free (30-day retention)' in PAGE
    assert 'Go Iceman Free (data used to improve model)' in PAGE
    assert 'https://opencode.ai/v2/docs/console/go/#privacy' in PAGE


def test_each_answer_retains_its_own_safe_source_links():
    result = run_browser('historical_sources')
    assert result['first'] == [{'href': 'https://example.org/first', 'text': '<b>First</b>'}]
    assert result['replies'] == [
        {'text': 'First answer', 'links': [{'href': 'https://example.org/first', 'text': '<b>First</b>'}]},
        {'text': 'Second answer', 'links': [{'href': 'https://example.org/second', 'text': 'Second'}]},
    ]
    assert result['globalSources'] == 0


def test_prompt_submission_trims_text_dispatches_api_and_clears_input():
    result=run_browser('prompt')
    assert result['requests']==[{'path':'/api/prompt','body':{'text':'Explain quantum computing'}}]
    assert result['inputAfter']==''


def test_agent_mode_controls_persona_dropdown_and_renders_notes():
    result=run_browser('agent_persona_notes')
    assert result['personaDisabledInitially'] is True
    assert result['personaDisabledAfter'] is False
    assert result['personaVal']=='jarvis'
    assert result['finalPersona']=='concise'
    assert result['requests']==[
        {'path':'/api/agent','body':{'mode':'opencode-go','model':'kimi-k3'}},
        {'path':'/api/persona','body':{'persona':'concise'}}
    ]
    assert result['notes']['notesHdr']=='Expert Deep-Dive Brief'
    assert result['notes']['cardHdr']=='kimi-k3 · Architecture'
    assert 'FlashAttention-2 SRAM tiling' in result['notes']['cardBody']


def test_search_and_zen_controls_dispatch_the_selected_values():
    result = run_browser('search_selection')
    assert result['requests'] == [
        {'path': '/api/search-provider', 'body': {'provider': 'bing'}},
        {'path': '/api/agent', 'body': {'mode': 'opencode-zen', 'model': 'kimi-k3'}},
    ]
    assert result['searchValue'] == 'bing'
    assert result['disabled'] is False


def test_search_selection_error_preserves_previous_provider():
    result = run_browser('search_failure')
    assert result['value'] == 'ddg'
    assert 'requires an API key' in result['banner']


def test_voice_variant_selector_dispatches_and_disables_when_busy():
    result=run_browser('voice_variant')
    assert {'path':'/api/voice-variant','body':{'variant':'research'}} in result['requests']
    assert not result['initiallyDisabled'] and result['busyDisabled']


def test_voice_tuning_preset_and_manual_apply_dispatch_api():
    result=run_browser('voice_tuning')
    assert len(result['requests'])==2
    assert result['requests'][0]=={
        'path':'/api/voice',
        'body':{'temperature':0.45,'top_k':25,'top_p':0.85,'min_p':0.08,'repeat_penalty':1.08,'voice':''}
    }
    assert result['requests'][1]=={
        'path':'/api/voice',
        'body':{'temperature':0.65,'top_k':25,'top_p':0.85,'min_p':0.08,'repeat_penalty':1.08,'voice':'alloy'}
    }
    assert 'temp 0.65' in result['status'] and 'voice=alloy' in result['status']




def test_reply_sources_render_with_safe_links():
    code = PAGE.split('function bubble(t,sourceItems=[])', 1)[1].split('async function tick()', 1)[0]
    script = 'function bubble(t,sourceItems=[])' + code
    harness = r'''
const vm=require('node:vm'), fs=require('node:fs');
const source=fs.readFileSync(0,'utf8');
function element(){return {children:[],appendChild(x){this.children.push(x);}};}
const ctx={URL,document:{createElement:element}};
vm.runInNewContext(source,ctx);
const bubble=ctx.bubble('assistant: Answer',[
 {title:'Official',url:'https://example.org/article'},
 {title:'Bad',url:'javascript:alert(1)'},
 {title:'Credentials',url:'https://user:pass@example.org/'}]);
const area=bubble.children[0];
process.stdout.write(JSON.stringify({text:bubble.textContent,heading:area.children[0].textContent,
 links:area.children.slice(1)}));
'''
    result=subprocess.run(['node','-e',harness],input=script,text=True,capture_output=True,timeout=10,check=True)
    data=json.loads(result.stdout)
    assert data['text']=='Answer' and data['heading']=='Sources'
    assert len(data['links'])==1 and data['links'][0]['href']=='https://example.org/article'
    assert data['links'][0]['rel']=='noopener noreferrer'


def test_agent_activity_tracks_search_thinking_and_completion():
    result = run_browser('activity')
    assert result['search']['visible'] == 'visible'
    assert 'Searching' in result['search']['label']
    assert result['thinking']['visible'] == 'visible'
    assert 'Thinking' in result['thinking']['label']
    assert result['after'] == ''


def test_speaker_and_thinker_are_labeled_apart():
    result = run_browser('roles')
    local, cloud = result['local'], result['cloud']
    assert local['chip'] == 'Speaks: LFM3-Omni · Thinks: LFM3-Omni · Harder answers: not configured'
    assert 'No underneath model is configured' in local['title']
    assert 'Speaks: LFM3-Omni' in local['mode']
    assert 'Harder answers: not configured' in local['mode']
    assert cloud['chip'] == 'Speaks: LFM3-Omni · Thinks: OpenCode Zen (kimi-k3)'
    assert 'Speaks: LFM3-Omni' in cloud['mode']
    assert 'Thinks: OpenCode Zen (kimi-k3)' in cloud['mode']
    assert 'Harder answers' not in cloud['chip']
    assert '<span class=chip id=chip_roles>Speaks: LFM3 · Thinks: LFM3</span>' in PAGE


def test_duplex_status_and_visible_note_explain_speaker_safety():
    result = run_browser('duplex')
    half, full = result['half'], result['full']
    assert half['chip'] == 'speaker-safe · guard'
    assert 'Barge-in needs full duplex and headphones' in half['title']
    assert 'microphone is ignored while the speaker is talking' in half['note']
    assert '1.5 s after it stops' in half['note']
    assert 'Barge-in requires full duplex and headphones' in half['note']
    assert 'guard is active now' in half['note']
    assert half['mode'] == 'half'
    assert full['chip'] == 'full duplex'
    assert 'Headphones are recommended for reliable barge-in' in full['note']
    assert full['mode'] == 'full'


def test_first_message_is_announced_once_by_the_log_and_reveals_it():
    result = run_browser('first_message')
    assert result['announcement'] == ''
    assert result['logDisplay'] != 'none'
    assert result['emptyHidden'] is True


def test_improve_status_is_written_only_when_its_text_changes():
    result = run_browser('improve_cache')
    assert result['writes'] == 1
    assert 'OpenCode is developing the change…' in result['status']


def test_state_fetch_timeout_is_visible_and_reschedules_polling():
    result = run_browser('state_timeout')
    assert result['timed'] is True
    assert 'timed out' in result['label'].lower()
    assert result['retry'] is True


def test_secondary_status_regions_and_reflow_guards_are_declared():
    assert '<span id=vstatus role=status aria-live=polite>' in PAGE
    assert '<div id=notes role=status aria-live=polite aria-atomic=true>' in PAGE
    assert '<div id=sources role=status aria-live=polite aria-atomic=true>' in PAGE
    assert '<div id=announcer class=sr-only role=status aria-live=polite aria-atomic=true>' in PAGE
    assert '<span class=chip id=chip_duplex>duplex loading</span>' in PAGE
    assert '<p id=duplex-note class=duplex-note>' in PAGE
    assert 'id=duplex-note class=duplex-note role=status' not in PAGE
    pause_label = PAGE.split('#pause-control label{', 1)[1].split('}', 1)[0]
    assert 'font-family:"Segoe UI",sans-serif' in pause_label
    assert 'font-size:.84rem' in pause_label and 'line-height:1.4' in pause_label
    assert 'repeat(2,minmax(0,1fr))' in PAGE
    assert '.settings-section select,.settings-section textarea,.settings-section input{width:100%;min-width:0;max-width:100%}' in PAGE
    assert 'word-break:break-word' in PAGE.split('.msg-sources a{', 1)[1].split('}', 1)[0]


def test_developer_control_submits_selected_model_and_task():
    result = run_browser('developer')
    assert result['requests'] == [{'path': '/api/improve', 'body': {
        'task': 'Fix the empty answer', 'model': 'opencode/deepseek-v4.1-flash-free'}}]
    assert 'worktree' in result['status']


def test_mobile_order_composer_and_accessible_controls_are_present():
    conversation = PAGE.index('aria-label="Conversation"')
    voice = PAGE.index('aria-label="Voice controls and status"')
    assert conversation < voice
    assert 'grid-template-areas:"conversation" "voice"' in PAGE
    assert 'position:sticky;bottom:0' in PAGE
    assert 'position:fixed;left:0;right:0;bottom:0;z-index:20' in PAGE
    assert 'Desktop keeps an in-panel sticky composer; the viewport-fixed composer is mobile-only' in PAGE
    assert 'id=composer-help class=sr-only' in PAGE
    assert 'aria-describedby=composer-help' in PAGE
    assert 'viewport-fit=cover' in PAGE
    assert 'safe-area-inset-bottom' in PAGE
    assert 'safe-area-inset-right' in PAGE
    assert 'safe-area-inset-left' in PAGE
    assert '@media(min-width:821px){.conv-panel{min-height:620px}' in PAGE
    assert '\n.conv-panel{min-height:620px}' not in PAGE
    assert '<canvas id=wave width=700 height=64 aria-hidden=true>' in PAGE
    assert 'font-size:16px' in PAGE
    assert 'min-height:44px' in PAGE
    assert 'id=settingsbtn2' not in PAGE
    assert 'settings &amp; voice tuning' not in PAGE


def test_empty_state_is_real_text_and_status_is_a_live_region():
    assert 'No turns yet. Press the mic to speak' in PAGE
    assert '#log:empty::before' not in PAGE
    assert '<span id=st role=status aria-live=polite>' in PAGE
    assert 'id=micbtn disabled aria-pressed=false' in PAGE
    assert 'id=emptystate' in PAGE


def test_settings_summary_and_reduced_motion_scroll_are_wired():
    assert 'id=settings-summary' in PAGE
    assert 'aria-controls=settings aria-expanded=false' in PAGE
    assert "behavior:prefersReducedMotion()?'auto':'smooth'" in PAGE
    assert "matchMedia('(prefers-reduced-motion: reduce)')" in PAGE
    assert "target.focus({preventScroll:true})" in PAGE


def test_visible_labels_are_the_accessible_names_for_model_and_persona():
    assert 'aria-label="Processing &amp; reasoning model"' in PAGE
    assert 'aria-label="Voice persona &amp; intermediary style"' in PAGE
    assert 'aria-label="Processing mode and model"' not in PAGE
    assert 'aria-label="Voice persona">' not in PAGE
    assert '<label class=ctrl-lbl for=agentsel>Processing &amp; reasoning model</label>' in PAGE
    assert '<label class=ctrl-lbl for=personasel>Voice persona &amp; intermediary style</label>' in PAGE
    assert '<select id=agentsel aria-label="Processing &amp; reasoning model">' in PAGE
    assert '<select id=personasel aria-label="Voice persona &amp; intermediary style">' in PAGE


def _luminance(rgb):
    values = []
    for value in rgb[:3]:
        channel = value / 255
        values.append(channel / 12.92 if channel <= 0.04045
                      else ((channel + 0.055) / 1.055) ** 2.4)
    return 0.2126 * values[0] + 0.7152 * values[1] + 0.0722 * values[2]


def _contrast(first, second):
    high, low = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _hex_rgb(value):
    value = value.lstrip('#')
    return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))


def _css_color(name):
    match = re.search(r'--' + re.escape(name) + r':(#[0-9a-fA-F]{6})', PAGE)
    assert match, name
    return _hex_rgb(match.group(1))


def test_control_borders_and_eta_label_meet_contrast_ratios():
    line = _css_color('line-strong')
    backgrounds = [_css_color(name) for name in ('bg', 'bg-elev', 'card', 'inset')]
    assert min(_contrast(line, background) for background in backgrounds) >= 3.0
    eta_rule = PAGE.split('#etalbl{', 1)[1].split('}', 1)[0]
    assert 'background:var(--card)' in eta_rule
    assert _contrast(_css_color('txt'), _css_color('card')) >= 4.5
    assert 'border:1px solid var(--line-strong)' in PAGE.split('.ghostbtn{', 1)[1].split('}', 1)[0]
    inset = _css_color('inset')
    assert _contrast(_hex_rgb('#a46d22'), inset) >= 3.0
    assert _contrast(_hex_rgb('#3d7b5b'), inset) >= 3.0


def test_long_diagnostics_and_source_links_can_wrap():
    diag_rule = PAGE.split('#diag{', 1)[1].split('}', 1)[0]
    assert 'overflow-wrap:anywhere' in diag_rule
    assert 'overflow:auto' in diag_rule
    source_rule = PAGE.split('#sources a{', 1)[1].split('}', 1)[0]
    message_rule = PAGE.split('.msg-sources a{', 1)[1].split('}', 1)[0]
    assert 'max-width:100%' in source_rule and 'max-width:100%' in message_rule
    assert 'min-width:44px' in source_rule and 'min-width:0' in message_rule


HEADLESS_STATE = {
    'status': 'listening', 'phase': 'listening', 'mic_on': True,
    'mic': 'Test microphone', 'mics': [[1, 'Test microphone']], 'mic_index': 1,
    'server_ok': True, 'transcript': [], 'transcript_revision': 7,
    'messages': [{
        'id': 1, 'text': 'assistant: A concise answer.',
        'sources': [{
            'title': 'Source ' + 'x' * 140,
            'url': 'https://example.org/' + 'y' * 140,
        }],
    }],
    'agent_sources': [{'title': 'Global source', 'url': 'https://example.org/global'}],
    'active_turn': True,
    'level': 0, 'warning': 'Recording warning', 'end_silence_ms': 2000,
    'context_turns': 1, 'context_limit': 8,
    'context_note': 'One of eight context turns is in use.',
    'assistant_partial': 'A partial reply that is still arriving.',
    'eta_first_audio_ms': 1400, 'eta_budget_ms': 3000,
    'last_ttft': 0.4, 'last_audio_s': 1.2, 'last_turn_s': 2.4, 'turns': 2,
    'floor_mode': 'reversible', 'voice_variant_enabled': False,
    'agent_mode': False, 'jarvis_mode': False, 'eot_enabled': True,
    'voice_params': {'temperature': 0.7, 'top_k': 40, 'top_p': 0.9,
                     'min_p': 0.05, 'repeat_penalty': 1.05, 'voice': ''},
    'audio_diagnostics': {
        'input_gain': 1, 'input_drops': 0, 'echo_score': 0.1,
        'residual_rejections': 0,
        'playback': {'underflows': 0, 'max_gap_ms': 4},
    },
    'last_trace': {'turn_id': 4, 'status': 'ok', 'tools_used': ['search'],
                   'checks': {'all_passed': True}},
    'trace_file': 'C:\\Users\\Example\\AppData\\Local\\Temp\\turnwave\\traces\\' + 'z' * 160 + '.json',
    'system_health': {'available': True, 'vram_used_mb': 3520,
                      'vram_total_mb': 4096, 'temp_c': 78, 'clock_mhz': 1080},
}

_INIT_SCRIPT = (
    'window.__state=' + json.dumps(HEADLESS_STATE) + ';\n'
    'window.fetch=async path=>{\n'
    "  const url=String(path);\n"
    "  if(url.includes('/api/state'))return {ok:true,json:async()=>window.__state};\n"
    "  if(url.includes('/api/improve'))return {ok:true,json:async()=>({status:'idle'})};\n"
    "  return {ok:true,json:async()=>({ok:true})};\n"
    '};\n'
)


@contextmanager
def headless_page(width, height=700):
    playwright = pytest.importorskip('playwright.sync_api')
    with playwright.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(headless=True)
        except Exception as error:  # noqa: BLE001 - a missing browser must skip, not fail
            pytest.skip(f'Headless Chromium unavailable: {error}')
        try:
            context = browser.new_context(
                viewport={'width': width, 'height': height},
                reduced_motion='reduce',
            )
            page = context.new_page()

            def serve(route):
                if route.request.url.rstrip('/') == 'http://turnwave.test':
                    route.fulfill(
                        status=200, content_type='text/html; charset=utf-8', body=PAGE
                    )
                else:
                    route.fulfill(status=404, content_type='text/plain', body='not found')

            page.route('http://turnwave.test/**', serve)
            page.add_init_script(_INIT_SCRIPT)
            page.goto('http://turnwave.test/')
            page.wait_for_function(
                "document.getElementById('st') && "
                "document.getElementById('st').textContent !== 'starting…'",
                timeout=5000,
            )
            yield page
        finally:
            browser.close()


def _rect(page, selector):
    return page.evaluate(
        """selector => {
          const node = document.querySelector(selector);
          if (!node) return null;
          const r = node.getBoundingClientRect();
          return {top: r.top, bottom: r.bottom, left: r.left, right: r.right,
                  width: r.width, height: r.height};
        }""",
        selector,
    )


def test_headless_live_regions_only_mutate_when_text_changes():
    with headless_page(390) as page:
        page.evaluate(
            """() => {
              window.__mutations = {banner: 0, contextnote: 0, draft: 0, st: 0,
                improve: 0, vstatus: 0, notes: 0, sources: 0};
              for (const id of Object.keys(window.__mutations)) {
                const target = id === 'improve'
                  ? document.getElementById('improve-status')
                  : document.getElementById(id);
                new MutationObserver(records => {
                  window.__mutations[id] += records.length;
                }).observe(target, {
                  childList: true, characterData: true, subtree: true, attributes: true,
                });
              }
            }"""
        )
        page.wait_for_timeout(1200)
        stable = page.evaluate('window.__mutations')
        assert stable == {'banner': 0, 'contextnote': 0, 'draft': 0, 'st': 0,
                         'improve': 0, 'vstatus': 0, 'notes': 0, 'sources': 0}

        page.evaluate("window.__state.warning='A changed recording warning'")
        page.wait_for_timeout(700)
        changed = page.evaluate('window.__mutations')
        assert changed['banner'] > 0
        assert changed['contextnote'] == 0
        assert changed['draft'] == 0
        assert changed['st'] == 0
        assert changed['improve'] == 0
        assert changed['vstatus'] == 0
        assert changed['notes'] == 0
        assert changed['sources'] == 0

        page.evaluate("document.querySelector('#sources a').focus()")
        page.wait_for_timeout(700)
        assert page.evaluate(
            "document.activeElement === document.querySelector('#sources a')"
        ) is True


@pytest.mark.parametrize('width', [320, 390])
def test_headless_pause_matches_default_quantized_and_unknown_server_values(width):
    with headless_page(width) as page:
        initial = page.evaluate(
            """() => { const node = document.getElementById('pausesel');
              return {value: node.value, disabled: node.disabled,
                      state: node.getAttribute('data-pause-state')}; }"""
        )
        assert initial == {'value': '2000', 'disabled': False, 'state': 'preset'}

        page.evaluate('window.__state.end_silence_ms=1504')
        page.wait_for_timeout(500)
        assert page.evaluate("document.getElementById('pausesel').value") == '1500'
        assert page.evaluate("document.getElementById('pausesel').disabled") is False

        page.evaluate('window.__state.end_silence_ms=1984')
        page.wait_for_timeout(500)
        assert page.evaluate("document.getElementById('pausesel').value") == '2000'
        assert page.evaluate("document.getElementById('pausesel').disabled") is False

        page.evaluate('window.__state.end_silence_ms=null')
        page.wait_for_timeout(500)
        unknown = page.evaluate(
            """() => { const node = document.getElementById('pausesel');
              return {value: node.value, disabled: node.disabled,
                      state: node.getAttribute('data-pause-state'),
                      help: document.getElementById('pause-help').textContent}; }"""
        )
        assert unknown['value'] == '' and unknown['disabled'] is True
        assert unknown['state'] == 'unknown'
        assert 'unknown' in unknown['help'].lower()


def test_headless_first_message_is_announced_once_by_the_log_region():
    with headless_page(390) as page:
        page.evaluate(
            "window.__state.messages=[];window.__state.transcript=[];"
            "window.__state.transcript_revision=0"
        )
        page.wait_for_timeout(500)
        page.evaluate(
            "window.__state.messages=[{id:1,text:'user: Hello there',sources:[]}];"
            "window.__state.transcript=['user: Hello there'];"
            "window.__state.transcript_revision=1"
        )
        page.wait_for_timeout(500)
        # The visible transcript is already a live log region; announcing the
        # same first message through #announcer reads it twice.
        assert page.text_content('#announcer') == ''
        assert 'Hello there' in (page.text_content('#log') or '')
        assert page.evaluate(
            "document.getElementById('emptystate').hidden"
        ) is True


@pytest.mark.parametrize('width', [320, 390])
def test_headless_200_percent_text_reflows_without_horizontal_overflow(width):
    with headless_page(width) as page:
        page.evaluate("document.documentElement.style.fontSize='32px'")
        page.wait_for_timeout(150)
        assert page.evaluate(
            'document.documentElement.scrollWidth <= innerWidth + 1'
        ) is True
        prompt = _rect(page, '#promptform')
        assert prompt['left'] >= -0.5
        assert prompt['right'] <= width + 0.5
        assert abs(prompt['bottom'] - 700) <= 1

        page.evaluate("document.getElementById('settings').open=true")
        page.wait_for_timeout(150)
        assert page.evaluate(
            'document.documentElement.scrollWidth <= innerWidth + 1'
        ) is True
        pause = _rect(page, '#pausesel')
        assert pause is not None and pause['width'] > 0
        assert pause['right'] <= width + 0.5


@pytest.mark.parametrize('width', [320, 390])
def test_headless_sticky_composer_and_settings_keyboard(width):
    with headless_page(width) as page:
        page.evaluate(
            "document.querySelector('.voice-panel').scrollIntoView({block:'start'})"
        )
        page.wait_for_timeout(100)
        voice = page.evaluate(
            """() => {
              const r = document.getElementById('promptform').getBoundingClientRect();
              return {top: r.top, bottom: r.bottom, left: r.left, right: r.right,
                      height: r.height, innerWidth, innerHeight};
            }"""
        )
        assert abs(voice['bottom'] - voice['innerHeight']) <= 1
        assert voice['left'] >= -0.5 and voice['right'] <= voice['innerWidth'] + 0.5
        assert voice['top'] < voice['innerHeight'] and voice['height'] >= 44
        assert page.evaluate(
            'document.documentElement.scrollWidth <= innerWidth + 1'
        ) is True

        page.focus('#settingsbtn')
        page.keyboard.press('Enter')
        page.wait_for_timeout(200)
        assert page.evaluate("document.getElementById('settings').open") is True
        assert page.get_attribute('#settingsbtn', 'aria-expanded') == 'true'
        assert page.evaluate('document.activeElement.id') == 'settings-summary'

        page.evaluate("document.getElementById('settings').scrollIntoView({block:'start'})")
        page.wait_for_timeout(100)
        settings = page.evaluate(
            """() => {
              const r = document.getElementById('promptform').getBoundingClientRect();
              return {top: r.top, bottom: r.bottom, innerHeight};
            }"""
        )
        assert abs(settings['bottom'] - settings['innerHeight']) <= 1
        assert page.evaluate(
            'document.documentElement.scrollWidth <= innerWidth + 1'
        ) is True

        page.keyboard.press('Tab')
        assert page.evaluate(
            "document.getElementById('settings').contains(document.activeElement)"
        ) is True
        assert page.evaluate('document.activeElement.id') == 'agentsel'

        page.focus('#settingsbtn')
        page.keyboard.press('Enter')
        page.wait_for_timeout(100)
        assert page.evaluate("document.getElementById('settings').open") is False
        assert page.get_attribute('#settingsbtn', 'aria-expanded') == 'false'
        assert page.evaluate('document.activeElement.id') == 'settingsbtn'

        padding = page.evaluate(
            "parseFloat(getComputedStyle(document.querySelector('main')).paddingBottom)"
        )
        assert padding >= voice['height']

        page.evaluate('window.scrollTo(0, document.documentElement.scrollHeight)')
        page.wait_for_timeout(100)
        footer = page.evaluate(
            """() => {
              const f = document.querySelector('footer').getBoundingClientRect();
              const p = document.getElementById('promptform').getBoundingClientRect();
              return {footerBottom: f.bottom, promptTop: p.top};
            }"""
        )
        assert footer['footerBottom'] <= footer['promptTop'] + 1


def test_headless_contrast_source_width_diagnostics_and_names():
    with headless_page(390) as page:
        eta = page.evaluate(
            """() => {
              const s = getComputedStyle(document.getElementById('etalbl'));
              return {color: s.color, background: s.backgroundColor};
            }"""
        )
        rgba = [tuple(int(part) for part in re.findall(r'\d+', value)[:3])
                for value in (eta['color'], eta['background'])]
        assert eta['background'].startswith('rgb(')
        assert _contrast(*rgba) >= 4.5

        border = page.evaluate(
            """() => {
              const s = getComputedStyle(document.getElementById('micbtn'));
              return {border: s.borderTopColor, background: s.backgroundColor};
            }"""
        )
        colors = [tuple(int(part) for part in re.findall(r'\d+', value)[:3])
                  for value in (border['border'], border['background'])]
        assert _contrast(*colors) >= 3.0

        link = _rect(page, '.msg-sources a')
        log = _rect(page, '#log')
        assert link is not None and log is not None
        assert link['right'] <= log['right'] + 1
        global_link = _rect(page, '#sources a')
        sources = _rect(page, '#sources')
        assert global_link is not None and sources is not None
        assert global_link['right'] <= sources['right'] + 1

        page.evaluate(
            "document.getElementById('settings').open=true;"
            "document.getElementById('metrics').open=true;"
        )
        page.wait_for_timeout(100)
        diag = page.evaluate(
            """() => {
              const d = document.getElementById('diag');
              return {scrollWidth: d.scrollWidth, clientWidth: d.clientWidth};
            }"""
        )
        assert diag['scrollWidth'] <= diag['clientWidth'] + 1
        assert diag['clientWidth'] > 0

        names = page.evaluate(
            """() => {
              const info = id => {
                const node = document.getElementById(id);
                return {aria: node.getAttribute('aria-label'),
                        labels: [...node.labels].map(label => label.textContent.trim())};
              };
              return {agent: info('agentsel'), persona: info('personasel')};
            }"""
        )
        assert names['agent']['aria'] == 'Processing & reasoning model'
        assert names['persona']['aria'] == 'Voice persona & intermediary style'
        assert any('Processing' in label and 'reasoning model' in label
                   for label in names['agent']['labels'])
        assert any('Voice persona' in label and 'intermediary style' in label
                   for label in names['persona']['labels'])




def test_transcript_annotations_are_meta_rows_not_normal_chat():
    result = run_browser('pending_transcript')
    rows = result['rows']
    assert rows[0]['className'] == 'msg s meta'
    assert rows[0]['text'] == 'Voice input · 0.6 s'
    assert rows[1]['className'] == 'msg s meta'
    assert rows[1]['text'] == 'No spoken reply · Interrupted'
    assert rows[2] == {'className': 'msg u', 'text': 'Hello', 'label': 'You said: Hello',
                       'role': 'article', 'children': []}
    assert rows[3]['className'] == 'msg a'
    assert rows[3]['text'] == 'Hi there'
    assert rows[3]['label'] == 'Turnwave said: Hi there'
    assert rows[3]['role'] == 'article'
    assert rows[3]['children'] == ['Interrupted']


def test_muted_microphone_status_and_duplicate_device_labels():
    result = run_browser('muted')
    assert result['status'] == 'Microphone muted'
    assert result['className'] == 'muted'
    assert result['badge'] == 'none'
    assert result['micPressed'] == 'true'
    assert result['device'] == 'Microphone A · device 1'
    assert result['deviceTitle'] == 'Microphone A (system device 1)'
    assert [option['text'] for option in result['options']] == ['Microphone A', 'Microphone A']
    assert [option['label'] for option in result['options']] == [
        'Microphone A · device 1', 'Microphone A · device 2']


def test_truncated_duplicate_microphone_names_include_a_device_index():
    result = run_browser('truncated_mics')
    assert result['options'] == ['M' * 48 + ' · device 4', 'M' * 48 + ' · device 9']


def test_active_stage_is_exposed_with_aria_current():
    result = run_browser('stages')
    assert result['hearing']['heard'] is True
    assert result['hearing']['under'] is False and result['hearing']['voice'] is False
    assert result['hearing']['heardClass'] == 'active'
    assert result['thinking']['under'] is True
    assert result['thinking']['heard'] is False
    assert result['thinking']['underClass'] == 'active'


def test_transcript_updates_keep_existing_nodes_for_the_live_region():
    result = run_browser('incremental')
    assert result['same'] is True
    assert result['len'] == 3
    assert result['texts'] == ['One', 'Two', 'Three']


def test_open_settings_updates_aria_expanded():
    result = run_browser('settings_expand')
    assert result['open'] is True
    assert result['expanded'] == 'true'
    assert result['active'] == 'settings-summary'


def test_settings_button_is_a_true_keyboard_toggle_and_focuses_the_panel():
    result = run_browser('settings_toggle')
    assert result['opened']['open'] is True
    assert result['opened']['expanded'] == 'true'
    assert result['opened']['active'] == 'settings-summary'
    assert result['closed']['open'] is False
    assert result['closed']['expanded'] == 'false'
    assert result['closed']['active'] == 'settingsbtn'


def test_voicing_stage_tracks_generation_not_the_server_phase_label():
    result = run_browser('stages_voicing')
    assert result['voicing']['under'] == 'done' and result['voicing']['heard'] == 'done'
    assert result['voicing']['voice'] is True
    assert result['voicing']['voiceClass'] == 'active'
    assert result['voicing']['voiceText'] == 'voicing'
    assert result['started']['voice'] is False
    assert result['started']['voiceClass'] == 'done'
    assert result['started']['voiceText'] == '✓ voicing'
    assert result['noGeneration']['voice'] is False
    assert result['noGeneration']['voiceClass'] == ''
    assert result['noGeneration']['voiceText'] == 'voicing'
    assert result['phaseOnly']['voice'] is False
    assert result['phaseOnly']['voiceClass'] == ''
    assert result['idleStale']['voice'] is False
    assert result['idleStale']['voiceClass'] == ''
    assert result['idleStale']['voiceText'] == 'voicing'


def test_pause_options_include_the_server_default_and_endpoint_floor():
    assert '<option value=1500>Quick - 1.5 s cap</option>' in PAGE
    assert '<option value=1800>Balanced - 1.8 s cap</option>' in PAGE
    assert '<option value=2000 selected>Default - 2.0 s cap</option>' in PAGE
    assert '<option value=2200>' not in PAGE
    assert '<option value=1000>' not in PAGE
    assert 'const PAUSE_CAPS=[1500,1800,2000]' in PAGE


def test_pause_default_is_selected_enabled_and_dispatches_the_server_value():
    result = run_browser('pause_default')
    assert result['initial'] == {
        'value': '2000', 'disabled': False, 'state': 'preset',
        'help': ('Smart Turn commits early when you sound finished; '
                 'this cap is the longest it will wait.'),
    }
    assert result['requests'] == [
        {'path': '/api/pause', 'body': {'milliseconds': 2000}}]
    assert str(result['value']) == '2000' and result['disabled'] is False


def test_pause_quantized_no_eot_values_select_the_nearest_preset():
    result = run_browser('pause_quantized')
    expected = {1504: '1500', 1792: '1800', 1984: '2000', 2000: '2000'}
    for row in result['rows']:
        if row['ms'] == 2208:
            # 2.2 s is no longer a selectable preset; an out-of-range server
            # value is shown as a disabled fallback rather than snapping.
            assert row['value'] == 'fallback' and row['disabled'] is True, row
            assert 'not one of the selectable options' in row['help'], row
            continue
        assert row['value'] == expected[row['ms']], row
        assert row['disabled'] is False, row
        assert str(row['ms']) in row['title'], row
        if str(row['ms']) != row['value']:
            assert 'nearest preset' in row['title'], row
        assert 'Smart Turn commits early' in row['help']


def test_null_pause_clears_selection_disables_and_never_reuses_stale_value():
    result = run_browser('pause_unknown')
    assert result['known'] == {'value': '1800', 'disabled': False}
    assert result['unknown']['value'] == ''
    assert result['unknown']['disabled'] is True
    assert result['unknown']['state'] == 'unknown'
    assert 'unknown' in result['unknown']['help'].lower()
    assert result['recovered'] == {
        'value': '2000', 'disabled': False, 'state': 'preset'}


def test_server_fallback_pause_value_is_shown_and_disabled_instead_of_stale():
    result = run_browser('pause_fallback')
    fallback = result['fallback']
    assert fallback['value'] == 'fallback'
    assert fallback['disabled'] is True
    assert any('0.8 s' in option for option in fallback['options'])
    assert not any('Patient - 2.0 s' in option for option in fallback['options'])
    assert '0.8 s' in fallback['help'] and 'Smart Turn' in fallback['help']
    assert result['serverValue']['value'] == 'fallback'
    assert result['serverValue']['disabled'] is True
    assert any('Server value - 2.5 s cap' in option
               for option in result['serverValue']['options'])
    assert 'not one of the selectable options' in result['serverValue']['help']
    assert result['normal']['value'] == '1800'
    assert result['normal']['disabled'] is False
    assert 'Smart Turn commits early' in result['normal']['help']
