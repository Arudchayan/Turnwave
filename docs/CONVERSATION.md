# Conversation-first defaults

Turnwave is wired for the hardware it actually has: one local
**LFM3-Omni-2B** model on the 4 GB RTX 3050 Laptop, no cloud and no rented GPU.
The browser UI is conversation-first; model, microphone, endpointing, voice, and
diagnostics live in a collapsed **Settings** drawer.

## Goal

A private, local-first JARVIS on this laptop. LFM3-Omni-2B is the only learned
model; in `-Jarvis` mode deterministic tools answer time, weather, hardware
status and memory; speech stays on-device (LFM3 by default, optional
Piper/Kokoro); and every reported number separates transport completion from
semantic understanding.

## Start

Install the app and Smart Turn runtime once:

```powershell
python -m pip install -r requirements-eot.txt
```

The first Smart Turn use downloads its model from Hugging Face. Then launch:

```powershell
pwsh -File scripts/start_turnwave.ps1
```

The launcher starts the LFM3 server on `127.0.0.1:8090` if it is not already
healthy, keeps it hot, and opens the app at <http://127.0.0.1:8100/>. Windows
Hyper-V can reserve ports 8000 and 8080. The default is the fast direct-audio
path with the JARVIS persona, LFM3's own
voice, the reversible floor, Smart Turn with a 1100 ms first-query and commit
floor and a 2.0 s cap, a 1280-token 4 GB context, `MMOFFLOAD=0` for the
multimodal projector, and an 8-turn context window. `-ContextSize 1536` opts
into the validated direct-audio context; 1024 is debug-only and must not be
used for product runs. `-Jarvis` enables the deterministic tool/ASR runtime
with the LFM3 voice and sets `LOCALVOICE_JARVIS_TOOLS=1`; `-JarvisVoice`
selects Piper Alan on the CPU. The launcher pins LFM or Piper and does not
select Kokoro. Use `-NoServer` to attach to an already-running server.

Stop the app with Ctrl+C. The model server stays hot, so the next launch reuses
it. If you change server-side settings (model, context size, sampling or the
launcher itself), stop the WSL server first and rerun the launcher. App-side
settings can be changed by restarting only `src/app.py`.

## Shipped defaults

| Setting | Value | Why |
|---|---|---|
| Backend | `lfm3` | The 2B model; LFM2.5-Audio is legacy |
| JARVIS | direct-audio persona by default; `-Jarvis` for tools/ASR | The default path keeps LFM3 direct audio; `-Jarvis` adds transcription, rolling history and deterministic tools |
| Voice | LFM3's own | `-JarvisVoice` = Piper Alan; the launcher does not select Kokoro (see [README](../README.md#optional-cpu-voices-piper-and-kokoro)) |
| Duplex | Launcher requests full duplex | The app downgrades to half duplex when measured echo cancellation is weak. `-HalfDuplex` keeps the microphone ignored during playback. Without the launcher, the app default remains half duplex |
| Barge-in | Reversible floor while full duplex holds | Sustained speech ducks, then cancels, the reply. Weak echo cancellation drops back to the stop control |
| Interruption policy | `reversible` | When capture is enabled, duck first; cancel only on sustained speech |
| Backchannel window | 450 ms | Preserves "mm-hmm" up to the measured acknowledgement range |
| Floor confirmation | 500 ms | Sustained speech takes the floor; short sounds resume playback |
| End-of-turn | Smart Turn v3.2 | 1100 ms first query, 200 ms re-query, no commit before 1100 ms, default 2000 ms cap; launcher thresholds 0.95/0.90 |
| Pause cap | 2000 ms default | Selectable preset; it changes the EOT timeout and frontend wait together |
| Context | 1280 tokens | 4 GB default/fallback; 1536 is the validated direct-audio setting and must be selected explicitly; 1024 is debug-only |
| Projector offload | `MMOFFLOAD=0` | Keeps the multimodal projector in host memory for the intended 4 GB profile; an `MMOFFLOAD=0` VRAM run has not been measured |
| Context window | 8 turns | Reopens the websocket before llama.cpp can overflow |
| Prebuffer | 300 ms adaptive base (250–350 ms by path) | Grows by 200 ms after a measured underflow, capped at 800 ms; the launcher no longer pins 800 ms |
| Sampling | `temp 0`, top-k 40, top-p 0.9, min-p 0.05, repeat 1.05 | Product launchers pin greedy decoding for shorter replies; `src/server_lfm3_wsl.sh` alone defaults to 0.7 |
| KV cache | `q8_0` | Near-lossless and ~half the f16 footprint |
| FlashAttention | on | Required for the quantized-KV CUDA path |
| Parallel slots | 1 | No single-user benefit from more; saves VRAM |
| Tool cover phrase | Off by default; `LOCALVOICE_COVER_PHRASE="One moment."` plays after 800 ms | Optional dead-air cover while a cloud/tool turn is still working |

## Recent code fixes

- The default backend is LFM3, not LFM2.5. The one-command launcher defaults to
  direct audio with the JARVIS persona and sets `LOCALVOICE_BACKEND=lfm3`,
  `LOCALVOICE_TEMP=0`, the reversible floor, Smart Turn and the 8-turn context
  guard. `-Jarvis` switches to the tool/ASR runtime with `LOCALVOICE_JARVIS=1`
  and `LOCALVOICE_JARVIS_TOOLS=1`.
- When capture is enabled, the floor no longer promotes a short sound that is
  still active when a reply ends. A sub-450 ms vocalisation resumes playback as
  a backchannel; sustained speech still commits after 500 ms.
- Smart Turn is enabled by default on the reversible LFM3 path with a 2.0 s cap.
  The first query now waits 1100 ms, and no score can commit before 1100 ms, so
  the measured 560-980 ms sentence-pause band and the 300 ms echo tail cannot
  release the turn immediately. The launcher recommends first 0.95 / later 0.90
  thresholds, but the timing floor, not the threshold alone, is what prevents
  sentence-pause splits. A missing model falls back to the 800 ms silence
  endpoint with a visible warning instead of blocking startup.
- The app reopens the websocket context after every 8 successful turns, and
  after every error or interruption, before llama.cpp b12032 can overflow.
- The product context policy is 1280 as the 4 GB default, 1536 as the validated
  direct-audio setting selected explicitly, and 1024 as debug-only. The smaller
  context did not reduce VRAM: the measured peaks were 3685 MiB (1536, 40-turn
  direct soak), 3732 MiB (1536, 20-turn app soak), 3731 MiB (1280) and 3759 MiB
  (1024). Those runs did not use `MMOFFLOAD=0`; no measured run has, so the
  3.6 GB total ceiling is expected but not demonstrated. Closing the UI browser
  and background GPU apps remains the practical way to lower total VRAM.
- Playback starts from a 300 ms adaptive prebuffer (250–350 ms by path) without
  dropping samples and grows by 200 ms only after a measured underflow, capped
  at 800 ms. The output stream is warmed before the first reply.
- JARVIS uses deterministic local tools (`get_time`, `get_weather`,
  `system_status`, `remember`/`recall`), a rolling five-turn history, a 192-token
  text cap, optional Piper/Kokoro CPU TTS and streaming sentence synthesis.
  The first free-form answer can synthesize while text is still generating;
  later answers wait for the duplicate check. The optional cover phrase and text
  path are warmed at startup.
- `LFM3Client` supports streaming text callbacks, optional model-audio
  suppression, configurable instructions, and `speaker_ref_b64` from a local
  file or the captured realtime reference.
- GPU telemetry (VRAM, temperature, power, clock, utilization) is cached and
  shown in the UI; browser polling does not run `nvidia-smi` per request.

## Measured on this laptop

**Warm realtime client (3 turns, benign spoken question):** first audio
**0.20 s**, first text **0.13 s**, 6.7 s of speech, 2.5 s wall.

**Real app turn through the browser path (explicit 1536 direct-audio context):** first model
audio **0.34 s**, first audible sound **0.43 s**, 2.48 s of speech, **33 ms
maximum playback gap**, zero underflows, correct transcript. An earlier 2048
run measured 0.85 s first sound and 24 ms maximum gap.

**40-turn client soak with the 8-turn context guard:** **40/40 turns completed
at the transport level**, no transport/turn exception, first-audio p50
**0.254 s**, p95 **0.332 s**, wall p50 2.03 s, p95 2.99 s, 89–90 °C, clock
1.17-1.53 GHz. VRAM peaked at **3685 MiB** total, including the desktop; the
model/server share is about 2.2 GB. This run uses the validated 1536-token
direct-audio context, not the 1280 default. This is a completion count, not a
semantic audit of every reply.

**20-turn app soak (1536 context, saved as `outputs/loopback/run.json`):** all
20 turns advanced without a transport error, but this was **not a 20/20 semantic
pass**. The two 350 ms backchannel probes (turns 5 and 15) produced "I didn't
hear you" instead of answering, and turn 20 recorded a floor commit after
playback began.
Context reset at turns 8 and 16 as intended. The same file shows VRAM peak
**3732 MB** total, temperature peak **87 °C**, playback gap p50 **28 ms** / p95
**349 ms** / max **524 ms**, and first sound p50 **0.69 s** / p95 **2.36 s** / max
**3.91 s**. The earlier "20/20, 3.77 GB, 83 °C, 1.6 s first sound" summary does
not match the saved run and should not be cited.

**Tests:** `python -m pytest tests -q` → **1070 passed** in the local
environment.

## UI evidence

- `outputs/turnwave-final-turn-1536.png` — 1536-token direct-audio run: first sound
  0.43 s, memory 1/8, VRAM 3.5/4.0 GB, successful turn.
- `outputs/turnwave-live-final-2.png` — live empty state with the compact voice
  panel and collapsed settings.
- `outputs/ui-final-settings.png` — settings drawer with model, microphone,
  pause cap, voice tuning, diagnostics, and development controls.

The health chips report model, endpointing mode, first sound, context window,
VRAM, and temperature. Temperature turns amber at 85 °C; the chip title explains
that closing other GPU apps or improving cooling is the next step.

## Stability guards

- The model server is started once and kept hot; turns reuse it.
- Context is reopened every 8 turns, before llama.cpp b12032's realtime slot can
  exceed `n_ctx` and abort.
- Interruptions and errors already reopen the context; the same path is used.
- Playback holds a 300 ms adaptive prebuffer (250–350 ms by path, growing to
  800 ms only after an underflow) so a slow first audio chunk does not create an
  immediate underflow.
- When `LOCALVOICE_COVER_PHRASE` is enabled and a cloud/tool turn runs longer
  than 800 ms, the local voice model speaks a short “One moment.” cover phrase.
  The answer takes over playback when it is ready; the phrase is generated and
  played locally, so it does not add a cloud round trip.
- The UI reports a missing server, a missing Smart Turn model, and any playback
  failure instead of failing silently.

## Known limits

- The 4 GB 3050 is thermally limited. At 83-90 °C the GPU can settle near
  0.6-1.3 GHz; a 2B model generating 12-codebook audio may not keep up with
  real time. First sound can exceed 1.6 s (the saved 20-turn run reached 3.91 s)
  and mid-reply gaps can appear. While warm or hot the app shortens generation
  bursts and duplex captures, and it will not start a second full generation
  on top of playback. A hot GPU ignores new speech during a reply; a critical
  GPU pauses listening until it cools. The resident llama-server uses
  `--poll 0` so an idle slot sleeps instead of pinning a core. A cooling pad,
  clean fan, or closing other GPU apps is the highest-leverage fix.
- Smart Turn is a separate model download. If it is unavailable, the app falls
  back to the silence endpoint and shows a warning.
- The one-command launcher requests full duplex. The existing echo gate
  downgrades that run to half duplex when measured cancellation is weak, and
  the model does not natively listen and speak at the same time. `-HalfDuplex`
  keeps the microphone ignored during playback. The reversible floor and EOT
  sidecar shape turn-taking when capture is enabled; they are not a measured
  guarantee that barge-in sounds smooth on this laptop.
- No human MOS or independent speech-quality evaluation yet. The numbers above
  are local measurements, not a product guarantee.


## Current JARVIS voice and Stark simulation

The JARVIS runtime keeps **LFM3 as the on-device voice**. Voice input is
transcribed for tool routing. Ordinary replies still go to LFM3. The launcher sets `LOCALVOICE_JARVIS=1` and
`LOCALVOICE_JARVIS_TOOLS=1`; without the launcher, the LFM voice needs both,
because `LOCALVOICE_JARVIS=1` alone does not run ASR or tools. In this mode LFM3
is **text-only**: the transcript is generated locally and both tool answers and
free-form answers are spoken through the local `/tts` endpoint, so they share
one voice. `-JarvisVoice` replaces it with Piper Alan on the CPU. The one-command
launcher does not select Kokoro George; launch `python src/app.py` directly with
`LOCALVOICE_JARVIS=1 LOCALVOICE_JARVIS_TOOLS=1 LOCALVOICE_TTS=kokoro` and the
optional Kokoro assets if you want that voice. The deterministic router answers
time, weather, hardware status and remember/recall. This LFM3 build reports
`the model has no voice conditioning, the speaker file is ignored`, so the
captured reference cannot pin the `/tts` voice; it uses the model's default TTS
voice, which differs from the direct-audio realtime voice.

LFM3-Omni is the voice on every local path: it hears the microphone and it
speaks the reply. In `-Jarvis`, deterministic tools still answer time, weather,
hardware status, and memory, and LFM3 speaks those answers. A turn that asks
for web search or a harder answer is sent to the underneath model when
`LOCALVOICE_UNDERNEATH` is `opencode-go`, `opencode-zen`, or `custom` (custom
uses `LOCALVOICE_CUSTOM_ENDPOINT`, default
`http://127.0.0.1:8081/v1/chat/completions`). That model returns text; LFM3
speaks it. If the underneath model is not configured, or it does not answer,
LFM3 speaks only a fixed notice and is not prompted to answer that search or
harder question. It does not pretend
an underneath API ran. The interface chip reads `Speaks:` and `Thinks:` so the voice and the thinker stay distinct.
The launcher still clears `LOCALVOICE_AGENT`, so a parent shell cannot replace
the LFM3 voice with a cloud conversation. Pass `-Underneath opencode-go`,
`-Underneath opencode-zen`, or `-Underneath custom` to name the thinker, and
`-HalfDuplex` to skip the full-duplex request.

```powershell
pwsh -File scripts/start_turnwave.ps1 -Jarvis
pwsh -File scripts/start_turnwave.ps1 -Jarvis -Underneath custom
pwsh -File scripts/start_turnwave.ps1 -HalfDuplex
```

`outputs/loopback/generate_stark_prompts.py` synthesizes Tony's lines with
Kokoro `am_michael`; `outputs/loopback/run_stark_loopback.py` plays them through
the speakers into the app microphone. LFM answers in its own voice.

The first 1280-token Stark run (20 intended prompts) completed at the transport
level with **0 app errors**, playback write-gap p95 **45 ms**, **2 playback
underflows** in the app event log (the older `stark_summary.json` reports 0
because it samples the post-turn state), VRAM peak **3731 MB**, and temperature
peak **82 C**. The zero-error counter is transport-only: it means no turn or
socket exception, not that a prompt was heard, understood, or answered. The
45 ms figure is a playback write gap, not inter-turn silence.

The intended-prompt audit found roughly **16/20 prompts understood**, **7 tool
invocations with only 3 completed**, **37 submissions**, **18 cancellations**,
and the 2 underflows above. The earlier 9/20-understood and 3/10-expected-tool
figures were a stale-row artifact: the analyzer read the last transcript pair
from `/api/state`, which could repeat the previous turn, instead of binding each
intended prompt to its own submission. The two 350 ms backchannels ducked but no
resume event was recorded. The 1 s inter-turn gap sat inside the 1.5 s echo
tail, so long prompts lost their first words.

The 1024-token rerun (normalized Stark audio, a 3 s settle and a 2.5 s echo gap)
stopped at turn **19/20** and wrote **no summary**; `stark_loud_run.json` and
`stark_loud_summary.json` are absent. Only
`outputs/loopback/stark_loud_run.log` records the 19 attempts. VRAM peaked at
**3759 MB** at row 6 and temperature at **85 C** at row 11, not at the stop,
and it produced no measured VRAM win over 1280 (about 2 MiB). Its first-sound
distribution is selective: across the 19 logged rows, p50 **5.14 s**, p95
**10.17 s**, max **21.85 s**. The 1024 configuration is debug-only, never a
product default; this run did not use `MMOFFLOAD=0`, so it does not demonstrate
a 3.6 GB ceiling. Do not cite it as a pass.
