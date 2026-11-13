# Architecture

Turnwave runs LFM3-Omni-2B behind a loopback application. The default local path consumes audio and generates the assistant audio directly; the JARVIS mode adds transcription-based tool routing, a rolling text history, and optional CPU TTS (Piper/Kokoro) while keeping LFM3 as the only learned model. The shipped default is half-duplex: capture is discarded while playback is active and for the echo tail. Full duplex is an explicit experiment that is downgraded when measured echo cancellation is weak, and the model itself is not natively full-duplex. The application adds capture, interruption, cancellation and recovery.

```mermaid
flowchart LR
    Mic[Selected microphone] --> IO["Channel selection and resampling<br/>16 kHz mono"]
    IO --> Queue[Bounded capture queue]
    Queue --> Front["Echo processing and Silero VAD<br/>Audio-clock endpointing"]
    Front --> App["App capture coordinator<br/>Pre-roll, cap and generation fences"]
    App --> Client[WAV request / streaming client]
    Client --> Runner["WSL llama.cpp server<br/>LFM3-Omni-2B"]
    Runner --> Client
    Client --> Player["Serialized player<br/>24 kHz generated audio"]
    Player --> Speakers[Output device]
    Player -->|early render reference| Front
    UI[Loopback browser UI] <--> App
    App -. opt-in exact requests and outputs .-> Archive[Private session archive]
    Player -. successful-write accounting .-> Archive
```

## Capture and turn ownership

`audio_io.Mic` selects a channel and resamples before the bounded `CaptureQueue`.
`duplex.DuplexFrontend` combines echo-reference processing, voice activity detection
and silence endpointing. `app.py` owns the 600 ms pre-roll, 20-second
capture cap and cancellable request lifecycle. Queue bounds limit stale audio;
generation fences prevent callbacks from a retired capture entering a new turn.

In the default half-duplex mode, capture blocks are discarded while playback is
active and for the echo tail; use the interface stop control, or explicitly
enable full duplex, to interrupt by voice. When capture is enabled, speaking
during a reply can cancel it and begin a replacement turn. The native runner
cannot truncate conversation state to the exact audio already heard, so
interruption recovery resets model context. This sacrifices earlier memory.
An OS-backed exclusive backend lease prevents app and benchmark processes from
sharing one stateful conversation, including when the app is muted.

## Reversible floor (default)

When capture is enabled, the default barge-in path ducks playback and defers
cancellation until speech is submitted. In the shipped half-duplex mode this
path is inactive during playback because the microphone blocks are discarded.
`LOCALVOICE_FLOOR_MODE=hard` selects immediate cancellation on a confirmed onset. `LOCALVOICE_FLOOR_MODE=reversible` (the default) separates the
reversible action from the irreversible one. An onset first **ducks** playback
(`Player.set_gain`, a short ramp applied to both the device signal and the echo
reference). While ducked, the app keeps the candidate audio private. Sustained
speech or a sufficiently long endpoint commits the floor and cancels the reply;
a short vocalisation is classified as a backchannel and playback resumes without
a context reset. The shipped app uses a 450 ms backchannel window and a 500 ms
floor confirmation. `src/floor.py` owns the decision and `src/app.py` applies it.
This does not solve mid-turn pauses; that is the separate end-of-turn problem
described below.

The offline replay `src/synth/floor_replay.py` drives the same policy with
authored barge-in shapes and writes a hard-versus-reversible comparison. It
opens no microphone, model or network connection.

## JARVIS runtime (`-Jarvis` mode)

The default launcher runs the fast direct-audio path with the JARVIS persona.
`-Jarvis` or `-JarvisVoice` enables the tool/ASR runtime and sets
`LOCALVOICE_JARVIS_TOOLS=1`. Without the launcher, set `LOCALVOICE_JARVIS=1` and
`LOCALVOICE_JARVIS_TOOLS=1`; `LOCALVOICE_JARVIS=1` alone keeps the LFM3
direct-audio voice and does not run ASR or tools. The app
transcribes each captured turn, routes deterministic local tools (`get_time`,
`get_weather`, `system_status`, `remember`/`recall`) before text generation, and
sends the transcript plus a rolling five-turn history to LFM3. LFM3 remains the
only learned model. Piper and Kokoro are optional CPU speech synthesizers, not
additional conversational models. With the LFM3 voice, LFM3 runs text-only and
every answer, tool or free-form, is spoken through the local `/tts` endpoint so
there is one answer voice. With Piper or Kokoro, LFM3 generates text and the CPU
voice speaks it. The 2B text path is capped at 192 tokens. The first free-form
answer is sentence-pipelined so playback can start on the first complete
sentence; later free-form answers use the duplicate-safe full-text path, while
`/tts` PCM chunks still stream as they arrive. Tool answers remain the fastest
path because their text is deterministic.

The cover phrase is off by default; `LOCALVOICE_COVER_PHRASE` enables it, with an
800 ms default delay. This b12032 `/tts` build logs
`the model has no voice conditioning, the speaker file is ignored`. The app may
capture a short reference from the realtime voice and send it as
`speaker_ref_b64`, but the server does not apply it. The `/tts` voice therefore
uses the model default and can differ from the realtime voice; in JARVIS mode it
is consistently applied to both tool and free-form answers. Every `/tts`
request has a 15 s absolute first-PCM deadline measured from request start
(`LOCALVOICE_LFM3_TTS_FIRST_CHUNK_S`) in addition to the 90 s total deadline, so
a slow header phase cannot add a second first-chunk allowance.

## Streaming and playback

`client.py` sends WAV requests and decodes streaming text/audio events. Model text
and generated speech remain separate evidence. `audio_io.Player` sends an early
render reference to echo processing, then counts source samples after successful
device writes. Neither a generated WAV nor an accepted device write proves audibility.

The completion-race regression forces this ordering:

```mermaid
sequenceDiagram
    participant C as Playback consumer
    participant Q as Audio queue
    participant P as Stream producer
    C->>Q: Read finds queue empty
    P->>Q: Enqueue final audio block
    P->>C: Signal producer done
    Note over C,Q: Old path could stop here and lose final audio
    C->>Q: Fixed path rechecks and drains pending audio
    Q-->>C: Final block, exactly once
```

The forced fake-device test changed playback from 0/2,003 generated samples to
2,003/2,003, with a separate 3,443-sample control. It establishes the scheduling
fix, not the cause of every historical cutoff. See [results](RESULTS.md).

## End-of-turn sidecar (default on the LFM3 path)

`LOCALVOICE_EOT_MODEL=smart-turn` loads Smart Turn v3.2. On the reversible LFM3
path it is enabled by default; the frontend's silence endpoint is extended to
`LOCALVOICE_EOT_TIMEOUT_MS` (default 2000 ms). The app waits
`LOCALVOICE_EOT_FIRST_QUERY_MS` (default 1100 ms) before the first query,
re-queries every 200 ms, and will not commit before
`LOCALVOICE_EOT_MIN_COMMIT_MS` (default 1100 ms) of silence. The launcher
recommends `LOCALVOICE_EOT_FIRST_THRESHOLD=0.95` and
`LOCALVOICE_EOT_THRESHOLD=0.90`; the bare app defaults remain 0.9/0.7 when it is
started without the launcher. A confident score after the commit floor releases
the turn; an uncertain score keeps it open until speech resumes or the cap
releases it. The 1100 ms floor covers the measured 300 ms echo tail and the
560-980 ms sentence-pause band: 464 mid-turn pauses left 171 exposed at 600 ms
but only 62 at 1100 ms. The timing floor, not the threshold alone, is what
prevents sentence-pause splits. The pause selector in Settings changes the cap
and the EOT timeout together.
If Smart Turn is unavailable at startup, the app falls back to the 800 ms
silence endpoint and shows a warning instead of failing. If the scorer raises
mid-run, the app drops EOT and uses the 1120 ms first-query floor so a scorer
fault cannot cut a pause short. See [evaluation](EVALUATION.md) for the
public-pause diagnostic and its limits.

The app reopens the websocket context after eight successful turns, and
`LFM3Client` enforces the same eight-turn ceiling independently (configurable
with `LOCALVOICE_CLIENT_CONTEXT_TURNS`). This is a safety requirement for this
llama.cpp build: a conversation that exceeds the 1280-token context can abort
the native server instead of returning an error.

## Transports

The default one-command path is LFM3 direct audio over
`realtime_client.RealtimeClient` and llama.cpp's OpenAI-compatible
`/v1/realtime` WebSocket, with the JARVIS persona in the session instructions.
It streams interleaved text and 24 kHz PCM, keeps one socket between turns, and
opens a fresh socket when the interruption/reset policy requires it.

`-Jarvis` switches to the HTTP `LFM3Client` path: transcription and tool routing
use the realtime endpoint, all answer speech (and the optional cover phrase) uses
streaming PCM from `/tts`, and the text model shares the same LFM3 server. The legacy LFM2.5 path decodes
server-sent events from the pinned Liquid runner.

`LOCALVOICE_TRANSPORT=realtime` can also be selected without the launcher; it
was originally validated with the separate LFM3-Audio-2B model. The client
appends user audio as PCM16 chunks, commits them, and streams interleaved text
and 24 kHz PCM. The client sends `response.cancel` when a turn is interrupted.
Controlled GPU latency, long-session context growth and real-device behavior
remain open. The LFM2.5 SSE path and its pinned runner are unchanged.

## Context budget and playback cushion

llama.cpp b12032 aborts a realtime slot when its conversation exceeds `n_ctx`.
The app therefore reopens the websocket context after
`LOCALVOICE_CONTEXT_TURNS` successful turns (default 8) and after every error or
interruption. The model server stays loaded; only the conversation state is
reopened. The UI shows the current window as `memory N/8` and surfaces a
`context_note` when the memory is refreshed.

The product context policy is **1280 tokens by default** as the 4 GB fallback,
**1536 tokens for validated direct audio** selected explicitly with
`-ContextSize 1536`, and **1024 tokens debug-only, never a product default**.
The smaller context did not establish a VRAM win: measured total peaks were
3685 MiB (1536, 40-turn direct soak), 3732 MiB (1536, 20-turn app soak),
3731 MiB (1280) and 3759 MiB (1024, stopped at 19/20). The 1024 run saved only
about 2 MiB versus 1280. The product launchers pin `MMOFFLOAD=0` so the
multimodal projector stays in host memory, but no measured app-level run has
used that setting yet. A 3.6 GB total ceiling is expected, not demonstrated;
closing the UI browser and background GPU apps remains the practical way to
lower total VRAM, not shrinking the context.

Playback starts from a 300 ms adaptive prebuffer. The JARVIS tools/agent path
uses a 350 ms cushion; other paths start at 250 ms. It grows by 200 ms after a
measured underflow, up to 800 ms. No GPU-load or clock condition gates that
growth. The prebuffer holds a prefix and then yields every source sample in
order, so it adds latency but does not drop audio. The player opens the output
stream during warmup and reports underflows and the maximum write gap in
diagnostics.

At or above `LOCALVOICE_THERMAL_BACKOFF_C` (default 85 C), a turn waits up to
`LOCALVOICE_THERMAL_BACKOFF_S` (default 2 s) before starting so the GPU can
cool; the event is logged as `thermal_backoff`. This is a bounded safety valve,
not a normal latency path. The 88 C comfort band is reported separately from
the 95 C / sustained-clock collapse boundary in the text soak.

Full duplex still runs `front.update()` so the AEC/ERLE history accumulates,
but turn-start and floor decisions are suppressed during playback until the
minimum ERLE sample count is measured. Before any playback there is no ERLE to
measure, so capture stays usable and a voice-only first turn is not ignored.
The event is logged as `duplex_calibrating`.

## UI, privacy and research boundaries

`ui.py` serves controls through `app.py` on loopback. Pending controls retain user
intent across stale polls; failures remain visible. Device indices come from the
app's own PortAudio catalog. Cached identity is reported only when it is complete
and uniquely matches; polling does not query audio hardware. GPU telemetry
(`nvidia-smi` VRAM, temperature, power, clock and utilization) is cached by
`system_health.py` and exposed through `/api/state`; the browser does not spawn
`nvidia-smi` on every poll.

Normal diagnostics are distinct from opt-in `session_archive.py` audio archives.
Archives can retain exact requests, generated samples and cancellation/playback
metadata. They stay private. See [data handling](PRIVACY.md).

Optional transcription requires a separate model context. Moonshine/Namo semantic
endpoint studies and the selective opening-buffer candidate are research paths,
not the default shipped pipeline. The six-case opening comparison did not justify
adoption. No cloud API is part of the default inference path.

## Modular Codebase Layout

The codebase is organized into clean domain modules and profiles:
- `pyproject.toml` and `src/config.py` define `TurnwaveConfig` profiles (`bare`, `product`, `jarvis`).
- `src/app.py` acts as the `Assistant` orchestrator, delegating domain logic to mixins: `src/assistant_archive.py`, `src/assistant_devices.py`, `src/assistant_jarvis.py`, `src/assistant_duplex.py`, and `src/assistant_turn.py`.
- Execution and server primitives reside in `src/turn_job.py` (`Job`), `src/http_handler.py` (`Handler`), `src/voice_factory.py`, and `src/audio_utils.py`.
- Web UI assets `src/web/index.html` and `src/web/testing.html` are served via `src/ui.py` and `src/test_ui.py`.
- Benchmarks are structured under `benchmarks/runner.py` (`python -m benchmarks`) and `benchmarks/probes/`.
- Advanced runtime features include rolling context summaries (`LOCALVOICE_ROLLING_CONTEXT=1`) across the 8-turn ceiling and proactive thermal governance via `thermal_governor_advice`.
