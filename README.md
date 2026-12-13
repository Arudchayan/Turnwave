# Turnwave

[![Tests](https://github.com/Arudchayan/Turnwave/actions/workflows/tests.yml/badge.svg)](https://github.com/Arudchayan/Turnwave/actions/workflows/tests.yml)

An experimental local speech-to-speech assistant for Windows and WSL2, built
around **LiquidAI LFM3-Omni-2B** and llama.cpp's `/v1/realtime` WebSocket for
interleaved text and 24 kHz speech. **LFM3 is the default**; the older
LFM2.5-Audio-1.5B path remains available as a legacy backend.

The Windows launcher starts muted and requests experimental full duplex for
spoken interruption. Weak echo cancellation triggers a fallback to half duplex.
Use `-HalfDuplex` to ignore microphone input during playback and the echo tail,
then use **Interrupt** to stop a reply. Turnwave adds Smart Turn
endpointing, a reversible floor, and a bounded context window around a
turn-based audio model. This is a research prototype: thermal throttling,
speaker echo and response quality remain limitations.

## Goal

Build a private, local-first voice assistant on the 4 GB RTX 3050. LFM3-Omni-2B
is the only learned model; in `-Jarvis` mode deterministic local tools handle
time, weather, hardware status and memory; the voice stays on-device (LFM3 by
default, optional Piper/Kokoro); and reported evidence distinguishes transport
completion from semantic understanding.

[Architecture](docs/ARCHITECTURE.md) · [Conversation defaults and measurements](docs/CONVERSATION.md) ·
[Results and lessons](docs/RESULTS.md) · [Real-device testing](docs/TESTING.md) ·
[Example audio](research/examples/README.md) · [Reproduce checks and figures](docs/EVALUATION.md) ·
[Known limits](docs/KNOWN_LIMITATIONS.md)

## Conversation-first quick start

Use Windows, Python 3.12 and WSL2 Ubuntu. Follow [Setup and run](#setup-and-run)
to install the separate llama.cpp runner and model files. In an activated
Python environment at the repository root, install the app and Smart Turn:

```powershell
python -m pip install -r requirements-eot.txt
```

`requirements-eot.txt` includes `requirements.txt` plus the ONNX/Transformers
packages used by Smart Turn. The first Smart Turn use downloads its model from
Hugging Face; after that it runs locally.

```powershell
pwsh -File scripts/start_turnwave.ps1
```

This starts the LFM3-Omni-2B server on `127.0.0.1:8090` if it is not already
healthy, keeps it hot, and starts the app. Open <http://127.0.0.1:8100/>, select
your headset and unmute when ready. The default uses direct audio, LFM3's own
voice, the reversible floor, Smart Turn with a 1100 ms first-query and commit
floor and a 2.0 s cap, a 1280-token 4 GB context, `MMOFFLOAD=0` to keep the
multimodal projector in host memory (an `MMOFFLOAD=0` VRAM run has not been
measured yet), and an 8-turn context window.
`-ContextSize 1536` opts into the validated direct-audio context; 1024 is
debug-only and must not be used for product runs. `-Jarvis` enables the
deterministic tool/ASR runtime with the LFM3 voice (and sets
`LOCALVOICE_JARVIS_TOOLS=1`); `-JarvisVoice` selects Piper Alan on the CPU. The
launcher pins LFM or Piper and does not select Kokoro. `-NoServer` attaches the
app to an already-running server.

```powershell
pwsh -File scripts/start_turnwave.ps1 -Jarvis
pwsh -File scripts/start_turnwave.ps1 -JarvisVoice
pwsh -File scripts/start_turnwave.ps1 -ContextSize 1536
```

Stop the app with Ctrl+C. The model server stays hot. On reuse, the launcher
uses `python3` inside WSL Ubuntu to check the model and projector paths against
the selected profile and checks `/v1/models`. If you change server-side settings (model, context size, sampling or the
launcher itself), stop the WSL server first and rerun the launcher. For app-only
changes, rerun the launcher with `-NoServer` to reuse the product server. The measured first
sound, VRAM, context and thermal behavior are in
[docs/CONVERSATION.md](docs/CONVERSATION.md).

For a local-only conversation, leave `LOCALVOICE_UNDERNEATH` unset. In JARVIS
mode this optional provider can receive transcribed questions and context.
See [privacy](docs/PRIVACY.md) and [benchmark instructions](docs/EVALUATION.md#model-suite-v2).

[Change log](CHANGELOG.md) · [Experiment ledger](EXPERIMENTS.md)

### Weight-space research workbench

Run `python -m scripts.weight_lab` and open <http://127.0.0.1:8110/> to inspect
local safetensors, compare checkpoint deltas, and preview controlled single-tensor
edits. A separate activation view measures token/layer activity through opt-in
CPU text tracing, rather than pretending weights switch on or off. Optional
exports create separate, integrity-checked checkpoint copies; originals and the
live voice model stay unchanged.
The **Direction studies** view tracks immutable hypotheses and reserved test
cases, visualizes delta-SVD responses, and measures finite-step sensitivity and
rollback/transplant controls. Run history, hashes, and interpretation notes stay
local; token-score effects are not automatic semantic labels.
See [Weight Lab](scripts/WEIGHT_LAB.md) for supported techniques and limitations.

```mermaid
flowchart LR
    Mic[Microphone] --> Capture[Echo processing / VAD / capture]
    Capture --> Model[Local audio model in WSL]
    Model --> Player[Streaming playback]
    Player --> Speaker[Speaker]
    Player -->|render reference| Capture
```

## What we tested

| Work | Finding | Status |
| --- | --- | --- |
| Preview pause replay | With 650 ms inserted pauses, Quick cut off 20/20 clips and Balanced 4/20. Balanced delayed the median endpoint by 307.5 ms. | Historical read-speech fixture; see [evaluation](docs/EVALUATION.md) |
| Initial headset check | One paused utterance failed on Balanced and passed on Patient. Hands-free mode interrupted on an acknowledgment. | One session |
| Paired XSTest screen | Standard refused 24/32 unsafe prompts and Research 22/32. | One blinded coding agent; no established refusal reduction |
| Final-block playback race | Forced regression: 0/2,003 → 2,003/2,003 samples played | Fixed and regression-tested |
| Semantic completion screen | Faster completion gains also released four unfinished prefixes | Rejected |
| Selective opening capture | Six paired cases produced identical captured bytes | Not adopted |
| Native content baseline | 24 actual generated answers, including six length-limited failures | Small diagnostic slice |
| Example model replies | One text-rubric pass and one ownership failure, with separate ASR | Saved WAVs and transcripts |
| LFM3 inference optimization | `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 -np 1`: speaker TTFT 0.596 s → 0.102 s at 3,451 MiB VRAM; product launchers pin `--temp 0`, while the server script alone defaults to 0.7 | Configured in `src/server_lfm3_wsl.sh`; sampling is a stability/quality trade-off |
| Jarvis intermediary & tools | `get_time`, `get_weather`, `system_status`, `remember`/`recall`, `consult_expert`, `/api/prompt`, streaming TTS | Integrated; text-only acceptance is 31 cases ×2 passes; real-device tool audit remains mixed |
| JARVIS Stark loopback | 1280-token run: about 16/20 intended prompts understood, 7 tool invocations with 3 completed, 37 submissions, 18 cancellations, 2 playback underflows; playback write-gap p95 45 ms; 0 app errors is transport-only | Not a semantic pass; 1024-token rerun stopped at 19/20 without a summary |
| 20-turn app soak | 1536-context run: all 20 turns advanced without a transport error, but the two backchannel probes returned "I didn't hear you" and turn 20 committed a barge-in; VRAM 3732 MB, 87 °C, playback gap p95 349 ms, first sound up to 3.91 s | Not 20/20 semantic success; earlier 20/20 summary contradicted by `outputs/loopback/run.json` |
| Context policy | 1280 is the 4 GB default; 1536 is the validated direct-audio context and must be selected explicitly; 1024 is debug-only and must not ship | The 3.6 GB total ceiling is not demonstrated: measured peaks without `MMOFFLOAD=0` were 3732 MiB (1536, 20-turn app soak), 3759 MiB (1024), 3685 MiB (1536, 40-turn direct soak) and 3731 MiB (1280). No measured run has used `MMOFFLOAD=0` yet, so its effect is expected, not measured. 1024 saves only about 2 MiB versus 1280; closing the UI browser and background GPU apps is still expected to lower total VRAM |
| Reversible floor replay | Authored 16 cases at 20 ms steps: hard 4 false cancels, 0 missed; reversible 1 false cancel, 1 missed cancel (documented tradeoff), 4 resumed. Acoustic stress: a 220 ms backchannel produced 96 ms (hard) / 512 ms (reversible) of speech evidence and was committed by both modes | Shipped floor is 450 ms backchannel / 500 ms confirm with an 800 ms replay endpoint; real-device A/B pending |
| Public-pause EOT diagnostic | Conversation-grouped held-out: fixed 480 ms 63.92% per-pause false cut-off; historical 0.9/0.7 re-query with 1 s cap 31.37% with 100% recall (2 s: 19.22%) | Smart Turn is default on the LFM3 path (shipped cap 2 s, 1100 ms floor); one deterministic English split |
| Cross-lingual EOT | Historical 0.9/0.7 schedule: German 45.40% false cut-offs (fixed 62.95%); Spanish 59.22% (fixed 67.25%), 100% recall | Weak transfer; per-language calibration needed |
| Smart Turn CPU latency | 55.47 ms mean, 47.76 ms median, 81.93 ms p90 per 8 s query | 300 ms schedule feasible on this CPU |
| LFM3 realtime smoke | Interleaved text/24 kHz speech, 0.68 s first audio, 5.04 s reply on one local run | Transport validated; controlled benchmark pending |
| LFM3 ASR check | 20 LibriSpeech dummy clips, Q4_K_M CPU: 5.74% corpus WER, 65% sentence error | Clean read-speech diagnostic |


See [results](docs/RESULTS.md) for methods, per-case data and limitations.

## Prerequisites

- Windows with working input/output devices, PowerShell 7 (`pwsh`) and WSL2 Ubuntu.
- Python 3.12 for the application. Node.js for browser-script tests.
- A compatible llama.cpp `llama-server` for LFM3 (b11960 or newer; b12032
  tested) and separately obtained model files. The legacy LFM2.5 path also
  needs the pinned Liquid audio runner.
- Suitable hardware for the selected runner; performance depends on hardware.

The legacy Liquid runner integration pins llama.cpp PR #18641 commit
`ec9d1fdd9cc18643c5e161b65b8053f6f6f34a4b`. The default LFM3 path uses the
separate b12032 llama.cpp build described below. Obtain the source checkout,
model assets and toolchains separately; review [their terms](docs/THIRD_PARTY.md).
For an optional CUDA build, activate CMake, compatible CUDA 13 `nvcc` and a host
C++ compiler in WSL, then run from the repository root:

```bash
bash src/build_cuda_server.sh
```

The helper expects an existing checkout at `~/liquid-build`, verifies the exact
revision and accepts clean source or the complete reviewed patch set. It does
not clone, fetch, reset or install prerequisites. WSL environment overrides are
`LOCALVOICE_RUNNER_SOURCE`, `LOCALVOICE_RUNNER_BUILD_DIR`,
`LOCALVOICE_BUILD_JOBS` and `CUDACXX`. The build contract has fake-command tests;
a clean-machine native build has not been validated for this release.

## Setup and run

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements-eot.txt
```

`requirements.txt` alone is enough for a minimal run, but the default LFM3 path
expects Smart Turn; use `requirements-eot.txt` to install it. The optional CPU
voices have their own requirements and model files, described below.

The default product path uses LFM3-Omni-2B. Place these files in
`models/LFM3-Omni-2B-GGUF/`:

- `LFM3-Omni-2B-Q4_K_M.gguf`
- `mmproj-LFM3-Omni-2B-Q4_K_M.gguf`

The default launcher looks for the b12032 CUDA build in
`models/runner/llama-b12032-cuda/files/llama-b12032/`; set
`LOCALVOICE_LFM3_RUNNER` inside WSL to choose another build. CUDA builds also
need compatible runtime libraries. The launcher checks the matching b12032
CUDA 13.4 runtime under `models/runner/llama-b12032-cuda/runtime/`; alternatively
set `LOCALVOICE_CUDA_LIB` inside WSL to their directory.

The legacy LFM2.5 backend expects these files in
`models/LFM2.5-Audio-1.5B-GGUF/`:

- `LFM2.5-Audio-1.5B-Q8_0.gguf` or `LFM2.5-Audio-1.5B-Q4_0.gguf`
- `mmproj-LFM2.5-Audio-1.5B-Q4_0.gguf`
- `vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf`
- `tokenizer-LFM2.5-Audio-1.5B-Q4_0.gguf`

The legacy launcher prefers a local runner under `~/liquid-build/build/bin`
inside WSL. `LOCALVOICE_GPU_RUNNER` can select another runner directory; a
prebuilt runner may instead be placed under
`models/runner/llama-liquid-audio-ubuntu-x64`. Keep the required shared libraries
with the runner. Stop the server before applying the complete five-patch set
using `src/apply_runner_fixes.sh`; that helper patches the same existing checkout
and rebuilds the server.

### Optional CPU voices (Piper and Kokoro)

These are optional JARVIS voices. They do not replace LFM3 as the learned
conversational model; LFM3 still generates the text.

Piper Alan is selected by `-JarvisVoice`. Install its Python package and place
both the model and its matching JSON config in `models/piper/`:

```powershell
python -m pip install -r requirements-piper.txt
# models/piper/en_GB-alan-medium.onnx
# models/piper/en_GB-alan-medium.onnx.json
```

Kokoro George is not selected by `scripts/start_turnwave.ps1`, which pins the
voice to LFM3 or Piper. To use it, install the optional package and assets, then
launch the app directly. This example assumes the product server is running on
8090; use 8080 for the raw WSL server:

```powershell
python -m pip install -r requirements-kokoro.txt
# models/kokoro/kokoro-v1.0.onnx and models/kokoro/voices-v1.0.bin
$env:LOCALVOICE_SERVER = 'http://127.0.0.1:8090'
$env:LOCALVOICE_JARVIS = '1'
$env:LOCALVOICE_JARVIS_TOOLS = '1'
$env:LOCALVOICE_TTS = 'kokoro'
python src/app.py
```

If Kokoro or Piper is installed in a separate environment rather than the app
environment, set `LOCALVOICE_TTS_SITE` to that environment's `Lib\site-packages`
directory. The one-command launcher honors an existing `LOCALVOICE_TTS_SITE`;
otherwise it points at the repository's `.venv-kokoro` environment. The launcher
still selects only LFM3 or Piper. Review the model, package and voice licenses in
[third-party components](docs/THIRD_PARTY.md); `piper-tts` is GPL-3.0-or-later
and Kokoro-82M weights are Apache-2.0.

### LFM3-Omni-2B backend (default)

The one-command launcher above starts the product server with a 1280-token
context by default (1536 with `-ContextSize 1536`), q8 KV, FlashAttention, one
slot, `--temp 0` and `MMOFFLOAD=0` (projector offload disabled for the intended
4 GB profile; this setting has not yet been measured), then starts the app. 1024 is a debug-only override and is not a
product setting. To start only the backend with the same default configuration:

```powershell
wsl -d Ubuntu bash scripts/start_lfm3_product.sh
```

Once the product server is healthy on port 8090, attach from another activated
PowerShell terminal at the repository root:

```powershell
pwsh -File scripts/start_turnwave.ps1 -NoServer
```

For a custom configuration, run the raw `src/server_lfm3_wsl.sh` instead with
`LOCALVOICE_CONTEXT_SIZE`, `LOCALVOICE_TEMP` and the other overrides described
below. The raw script and a standalone `python src/app.py` both default to
port 8080. The standalone app uses LFM3 over HTTP by default; to connect it to
the product server, set `$env:LOCALVOICE_SERVER = 'http://127.0.0.1:8090'`
before starting it. To enable the local JARVIS
intermediary without the one-command launcher, set `LOCALVOICE_JARVIS=1` and
`LOCALVOICE_JARVIS_TOOLS=1`. `LOCALVOICE_JARVIS=1` alone keeps LFM3's
direct-audio voice and does not run ASR or tools; an external TTS engine such as
Piper or Kokoro also forces the tool path in the app, but the explicit opt-in is
clearer. To use the legacy LFM2.5
backend instead, stop the LFM3 server, start `src/server_wsl.sh`, and set
`$env:LOCALVOICE_BACKEND = 'lfm2'` before launching the app. LFM3 uses a realtime
WebSocket for speech conversation and transcription, and streaming PCM for
synthesis. The tested configuration and its limits are recorded in
[results](docs/RESULTS.md).

To try an independently prepared LFM3 Omni research variant, stop the backend and
start it again in WSL with all three variables set:

```bash
LOCALVOICE_LFM3_VARIANT=research \
LOCALVOICE_LFM3_RESEARCH_MODEL=/path/to/research-model.gguf \
LOCALVOICE_LFM3_RESEARCH_PROJECTOR=/path/to/matching-projector.gguf \
bash src/server_lfm3_wsl.sh
```

On Windows, the optional CPU build of llama.cpp b12032 can be placed in
`models/runner/llama-b12032-win-cpu/`. The local research study stores its
candidate under `models/LFM3-Omni-2B-research-study/research-q4.gguf`. With
those files installed, select either variant when starting the backend:

```powershell
./src/server_lfm3_windows.ps1 -Variant standard
# Or, after stopping the standard backend:
./src/server_lfm3_windows.ps1 -Variant research -Model path/to/research.gguf -Projector path/to/projector.gguf
```

The CPU build does not use GPU acceleration. A separately installed compatible
runner can be selected with `-Runner`; custom research weights require both
`-Model` and `-Projector` so their compatibility is explicit.

Use a projector validated against that specific model. Restart the backend without
these variables to return to the standard model. This selects weights at server
startup; it is not a live toggle. The research files must be prepared separately:
one small CPU compatibility probe was exported to GGUF and produced audio and a
correct synthetic transcription, but did not improve the two refusal examples
used in that probe. Speech quality and broader behavior have not been validated.
This selection affects the local voice model, not the remote agent model.

For experiments, obtain the original full-precision LFM3 Omni checkpoint and
install `heretic-llm==2.0.0` in a separate Python environment. Inspect the
checkpoint's custom Python code before allowing it to execute. The experimental
adapter gives Heretic access to text logits and hidden states while preserving
the speech model's saved architecture:

```powershell
.venv-heretic\Scripts\python scripts/heretic_lfm3.py --model-dir models/LFM3-Omni-2B-HF --trust-model-code -- --device-map cpu --batch-size 1 --study-checkpoint-dir outputs/maintenance/heretic-checkpoints
```

Pass additional Heretic 2.0 options after `--`. Its default optimization can be
slow on a CPU. Save to a separate directory, convert the saved checkpoint and
its projector with a compatible llama.cpp converter, quantize the main model,
and test both files before using the research launcher. The adapter normalizes
inactive text sampling values to satisfy Transformers' save validation; verify
generation and speech after conversion. The model's license and Heretic's
license apply separately. Model modifications can change behavior and quality.

The launch script `src/server_lfm3_wsl.sh` configures llama.cpp inference for
4 GiB GPU memory limits:
- FlashAttention (`--flash-attn on`)
- Symmetric 8-bit quantized KV caching (`--cache-type-k q8_0 --cache-type-v q8_0`)
- Single parallel sequence slot (`-np 1`)
- RVQ sampling defaults of `--temp 0.7 --top-k 40 --top-p 0.9 --min-p 0.05 --repeat-penalty 1.05`

On an NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB), this configuration measured a
peak of 3,451 MiB in the isolated speaker check and reduced
time-to-first-audio (`last_ttft`) from 0.596 s to 0.102 s. The product launchers
(`scripts/start_turnwave.ps1` and `scripts/start_lfm3_product.sh`) also pin
`MMOFFLOAD=0`, `LOCALVOICE_TEMP=0`, and the 1280-token default; `MMOFFLOAD=0`
passes `--no-mmproj-offload` so the multimodal projector stays in host memory.
No measured app-level run has used `MMOFFLOAD=0` yet, so a 3.6 GB total ceiling
is expected but not demonstrated. Environment overrides are `MMOFFLOAD`, `LOCALVOICE_FLASH_ATTN`,
`LOCALVOICE_KV_TYPE`, `LOCALVOICE_PARALLEL`, `LOCALVOICE_TEMP`,
`LOCALVOICE_TOP_K`, `LOCALVOICE_TOP_P`, `LOCALVOICE_MIN_P`, and
`LOCALVOICE_REPEAT_PENALTY`. Optional voice conditioning
overrides on the client side are `LOCALVOICE_VOICE` and
`LOCALVOICE_SPEAKER_REF`; the app may also capture a local reference and send it
as `speaker_ref_b64` via `LOCALVOICE_CAPTURED_SPEAKER_REF`, but this b12032
`/tts` build logs that the speaker file is ignored.

#### Optional model-modification research

The original and a separately prepared research variant can be selected when
starting an LFM3 backend. Model weights and native runners are not included in
this repository.

For experiments, obtain the full-precision LFM3 Omni checkpoint separately,
inspect its custom Python code, and install `heretic-llm==2.0.0` in a separate
environment. The experimental adapter gives Heretic access to text logits and
hidden states while preserving the saved speech-model architecture:

```powershell
python -m venv .venv-heretic
.venv-heretic/Scripts/python -m pip install heretic-llm==2.0.0
.venv-heretic/Scripts/python scripts/heretic_lfm3.py --model-dir models/LFM3-Omni-2B-HF --trust-model-code -- --device-map cpu --batch-size 1 --study-checkpoint-dir outputs/maintenance/heretic-checkpoints
```

Options after `--` are passed to Heretic. Save any modified checkpoint in a
separate directory, then use a compatible llama.cpp converter and quantizer to
prepare model and projector GGUF files. Verify their compatibility and behavior
before use. The helper executes checkpoint code only with the explicit trust
flag; inspect that code first. See [Heretic](https://github.com/p-e-w/heretic),
the [LFM3 model card](https://huggingface.co/LiquidAI/LFM3-Omni-2B), and
[results](docs/RESULTS.md) for terms, the small experiments, and their limits.
The existing research checkpoints are not published or automatically selected.

For the WSL server, set `LOCALVOICE_LFM3_VARIANT=research`,
`LOCALVOICE_LFM3_RESEARCH_MODEL`, and `LOCALVOICE_LFM3_RESEARCH_PROJECTOR`
inside WSL before running `src/server_lfm3_wsl.sh`. Omit those variables when
starting the standard variant. For an independently installed Windows
llama-server and matching artifacts, the optional Windows launcher can select
the variant explicitly:

```powershell
./src/server_lfm3_windows.ps1 -Variant standard
# Stop the standard server first; supply your own research artifacts:
./src/server_lfm3_windows.ps1 -Variant research -Model path/to/research.gguf -Projector path/to/projector.gguf
```

Use `-Runner` to select an installed Windows server. Research mode requires
explicit model and projector paths. The launcher does not check model-projector
compatibility or validate the quality or behavior of the modified model.

To switch from the app, start the standard and research servers independently
on distinct loopback ports, with enough memory for both. For example, configure
the research WSL server as described above and set `LOCALVOICE_LFM3_PORT=18087`
before starting it. Then start the app with:

```powershell
$env:LOCALVOICE_BACKEND = 'lfm3'
$env:LOCALVOICE_LFM3_RESEARCH_SERVER = 'http://127.0.0.1:18087'
python src/app.py
```

This example assumes the raw standard server on port 8080. Set
`LOCALVOICE_SERVER` to tell the app if that server uses another port.
Both URLs must be loopback HTTP addresses with explicit
ports. The app does not start or stop either server. It checks the identifier
reported by each server's `/v1/models` endpoint before use. Expected names
default to `LFM3-Omni-2B-Q4_K_M.gguf` and `research-q4.gguf`; override these
with `LOCALVOICE_LFM3_STANDARD_MODEL_ID` and `LOCALVOICE_LFM3_RESEARCH_MODEL_ID`
if the servers report different names. These are server-reported identifiers,
not independently verified file hashes.

The selector starts a new conversation when changed and cannot be used during
an active turn or recorded session. In local mode it changes the model for the
conversation; in cloud mode it changes local transcription and speech synthesis,
while the selected cloud reasoning model stays the same. This option requires
the LFM3 HTTP transport and does not support a separate ASR server. Both server
contexts are reserved by the app while it runs.

For the default LFM3 path, use the one-command launcher above. To run the
legacy LFM2.5 backend instead, start `src/server_wsl.sh` on its default port
8080. In a fresh activated PowerShell terminal, set
`$env:LOCALVOICE_BACKEND = 'lfm2'`, then launch `python src/app.py`.

Open <http://127.0.0.1:8100/>, select the input device and unmute when ready.
Headphones are the more predictable starting setup. Muted startup still opens
an input stream but does not submit microphone turns.
The “Pause before reply” control trades response speed for more time to pause
while speaking. Changes apply between utterances; longer waits cannot guarantee
that an unfinished sentence will remain together. The default is the patient
2000 ms (2.0 s) cap; the setting returns to that default when the app restarts.

`LOCALVOICE_UI_PORT` changes the UI port. For the Windows launcher, set
`LOCALVOICE_LFM3_PORT` to change the product server and client port together.
`LOCALVOICE_CHAT_SYSTEM` changes the chat instruction. Optional transcription
uses `LOCALVOICE_ASR_SERVER` and requires a genuinely separate model context.
For devices with long playback delays, the experimental
`LOCALVOICE_ECHO_PROFILE=long` keeps echo history longer after playback. It may
reduce self-interruptions but can delay quiet speech while echo is present; see
[the measured tradeoff](docs/RESULTS.md). Set `$env:LOCALVOICE_ECHO_PROFILE = 'long'`
in PowerShell and restart the app to change profiles.
`LOCALVOICE_FLOOR_MODE=reversible` is the shipped floor policy, but the standalone
app's default half-duplex guard discards capture during playback, so the policy only acts
when full duplex is enabled. With capture enabled, a short vocalisation during a
reply ducks playback and resumes without cancelling. The backchannel window is
450 ms and sustained speech commits after 500 ms. Set `hard` for immediate
cancellation, or `manual` to ignore automatic barge-in while a reply is playing.
Enable `LOCALVOICE_DUPLEX=full` only after checking echo cancellation.
For LFM3 Omni, `LOCALVOICE_CONTEXT_RECOVERY=1` enables an experimental recovery
after an interrupted local reply. It keeps the preceding user audio in memory,
transcribes it locally on the next turn, and supplies it with an explicitly
possibly unheard assistant draft as context. This adds latency, may misrecognize
speech, and does not reconstruct what was actually heard. Resetting the
conversation or changing mode clears the saved context. It is off by default.
On the reversible LFM3 path Smart Turn is enabled by default, and the launcher
sets it explicitly. The product launcher waits
`LOCALVOICE_EOT_FIRST_QUERY_MS=1100` before the first query and will not commit
before `LOCALVOICE_EOT_MIN_COMMIT_MS=1100` of silence; it keeps the 2000 ms cap.
The pause selector changes this cap together with the frontend wait.
`LOCALVOICE_EOT_MODEL=off` falls back to the 800 ms silence endpoint. The
launcher pins the recommended first threshold 0.95 and later threshold 0.90;
the bare `src/app.py` defaults remain 0.9/0.7 when started without the launcher.
The timing floor, not the threshold alone, is what prevents TTS sentence pauses
from splitting a turn. Install `requirements-eot.txt` first. See
[architecture](docs/ARCHITECTURE.md) and the offline replay in
[evaluation](docs/EVALUATION.md).
The app and backend test entry points reserve exclusive context ownership;
stop the app before running tests that use its backend, even while muted.

### Development agent (experimental)

Open **development agent** in the app to select an installed OpenCode model,
including DeepSeek V4.1 Flash Free, describe an improvement and start a run.
Install and authenticate the OpenCode CLI separately. Free-tier availability
and limits can change; OpenCode serves free models through its own client.
The selected model receives your request, repository files it reads, and a
small summary of recent diagnostic status and tool/check names; it does not
receive the transcript automatically. OpenCode and tests may create their own
local logs. Keep credentials out of the repository.

Each run starts from the currently committed revision, checks baseline tests,
and works in a detached worktree
under `outputs/self-improvement/`. It retains `request.json`, `opencode-*.jsonl`,
`baseline-pytest.log`, `pytest-*.log`, `review.diff`, `result.json` and the
worktree for review.
If tests fail, one repair attempt sends the last part of the test output to the
model and reruns the suite; each attempt retains its own log. Test runs omit `LOCALVOICE_*`, `OPENCODE_*`, Brave credentials and pytest
plugin overrides so the app’s active profile does not silently change the test
baseline. Other user environment and filesystem access still apply. The assistant can edit
source, tests, docs and README; it does not merge its changes. A policy blocks
shell commands and external directory access in OpenCode, but this is not an
OS sandbox: generated tests run with your user permissions and may access files
or the network. Only start runs you are comfortable testing on this computer,
and review both code and test changes before applying them.

### Optional cloud conversation and web search

Changing the conversation mode or model starts a new conversation.

By default Turnwave uses the local speech-to-speech model. To use an OpenCode Zen
chat-completions model instead, configure these environment variables before
starting `src/app.py`:

```powershell
$env:LOCALVOICE_AGENT = 'opencode-zen'
$env:LOCALVOICE_AGENT_MODEL = 'kimi-k3' # optional; choose a compatible chat-completions model
```

Go and Zen use `kimi-k3` when no model is specified. `LOCALVOICE_AGENT_MODEL`
sets the startup default and the default for a newly selected provider; the
interface can also select a model explicitly. Returning from local mode to the
same provider retains its last selected model for the current app session.

Set `OPENCODE_ZEN_API_KEY` in the application process environment using your
preferred secret manager. A missing Zen key or provider limit is
reported in the interface. Selecting a model starts a new conversation. When the cloud agent is enabled, web search defaults
to Brave if `BRAVE_SEARCH_API_KEY` is set, and otherwise to DuckDuckGo HTML
search without a search API key. The interface can switch between DuckDuckGo,
Bing RSS, Brave and off while an agent is selected; Brave requires a key in the
app environment. Set `LOCALVOICE_SEARCH=bing` or `LOCALVOICE_SEARCH=none`
before launch to choose the initial setting. Avoid saving any key in a script
or committing it to the repository.

```powershell
$env:LOCALVOICE_SEARCH = 'bing' # set before launching the app
```

DuckDuckGo may block automated requests. If it returns no usable results,
Turnwave marks its Wikipedia fallback as limited and warns that current web
information could not be verified. Site-restricted queries do not use that
fallback, because Wikipedia cannot honor the requested site restriction.
When a requested web search returns no usable evidence, the spoken reply says
that verification failed instead of repeating an unsupported model answer.
When only the Wikipedia fallback is available, the spoken reply identifies the
limitation, and the interface shows the source links.
Links stay with the answer they supported during the current conversation,
including after follow-up questions. Starting a new conversation clears them.
If a model emits one complete web-search request as text instead of a structured
tool call, Turnwave can execute that search and pass the results back to the
model. Other textual tool requests and ambiguous markup are reported as errors.
For answers after web search, a dotted version number absent from all returned
titles and snippets is replaced by an uncertainty message. This narrow check
does not verify other claims, and search snippets can be incomplete or stale.

The local voice server still performs transcription and speech synthesis. The
recognized text and recent conversation are sent to the selected provider; the model is
told whether the current input was transcribed speech or typed text, but does
not receive the raw audio. If configured,
search queries go to the configured search provider (Brave, DuckDuckGo or Bing,
and potentially Wikipedia as a DuckDuckGo fallback) and search results go to the model. The
interface shows the active mode, model, search availability, and links returned
by search. The model may choose whether to search. `LOCALVOICE_AGENT=opencode-go` selects Go
and uses `OPENCODE_GO_API_KEY`. OpenCode describes Go as intended for
coding-agent traffic, so general conversation may not be supported; choose Zen
for general conversation. See [OpenCode Go model endpoints](https://opencode.ai/v2/docs/console/go/)
and [Brave Search](https://api-dashboard.search.brave.com/app/documentation/web-search/get-started).
Keep keys in your process environment, never in tracked files. The cloud path
requires network access and provider accounts; it is not covered by the local
model's privacy guarantees. The interface reports missing configuration and
request failures. Agent context is kept in memory and reset with the conversation.
Provider terms vary by model and can change. As documented by OpenCode on
November 4, 2026, Go's `iceman-contributor-free` uses prompts and completions to
improve the model, and `beam-free` has 30-day data retention. Review the current
[OpenCode Go privacy terms](https://opencode.ai/v2/docs/console/go/#privacy)
before choosing a model. Availability of these free models can be limited.

### Jarvis voice intermediary and local capabilities

The default launcher runs the fast LFM3 direct-audio path over realtime WebSocket.
`-Jarvis` switches to HTTP and enables the local JARVIS tool/ASR runtime
(`LOCALVOICE_JARVIS=1` and `LOCALVOICE_JARVIS_TOOLS=1`) without a cloud agent;
LFM3 remains the only learned model: input is transcribed for deterministic
tool routing, the transcript plus a rolling five-turn history is sent to LFM3,
and LFM3 runs text-only so **every** answer, tool or free-form, is spoken through
the local `/tts` endpoint in one voice. `-JarvisVoice` replaces that `/tts`
voice with Piper Alan on the CPU. The one-command launcher pins the voice to LFM3
or Piper and does not honor `LOCALVOICE_TTS=kokoro`; Kokoro George requires a
direct `python src/app.py` launch as described in
[optional CPU voices](#optional-cpu-voices-piper-and-kokoro). This b12032 `/tts`
build reports `the model has no voice conditioning, the speaker file is
ignored`, so the captured reference cannot pin the `/tts` voice; it uses the
model's default TTS voice, which is stable across tool and free-form answers in
`-Jarvis` mode but is not a clone of the direct-audio realtime voice.

When an external agent backend is active (`LOCALVOICE_AGENT=opencode-go`, `opencode-zen`, or `custom` via `LOCALVOICE_CUSTOM_ENDPOINT`, defaulting to `http://127.0.0.1:8081/v1/chat/completions`),
Turnwave operates as a voice intermediary ("Jarvis" persona) bridging the user with
local tools, expert reasoning delegation, and search:

- **Built-in local tools**:
  - `get_time`: Queries remote IANA timezones (local clock, date, and weekday are pre-injected in the system prompt for zero-round-trip answers).
  - `get_weather`: Live conditions and forecasts via Open-Meteo.
  - `system_status`: Queries GPU model, VRAM utilization, temperature, and disk space via `nvidia-smi` and system utilities (with a 10-second cached snapshot injected into the system prompt).
  - `remember` / `recall`: Retains session and persistent user preferences or facts across turns.
- **Expert delegation (`consult_expert`)**: For complex programming, mathematical, or architectural questions, the intermediary delegates to a deep reasoning model (e.g. `kimi-k3`). The full structured technical brief is rendered in the web studio's Expert Notes cards, while the assistant speaks a concise 2–3 sentence takeaway.
- **Persona switching (`set_persona`)**: Dynamically switches voice style between `jarvis` (composed intermediary), `direct` (zero-fluff operator), `natural`, `concise`, and `storyteller`.
- **Typed conversation (`/api/prompt`)**: Type a question in the interface and receive a spoken answer. The selected local or cloud conversation backend handles the prompt and its context.
- **Streaming TTS**: Multi-sentence replies are chunked into sentence segments, and `/tts` PCM chunks are forwarded into playback as they arrive instead of waiting for the complete segment. The first free-form answer can also synthesize while text is still generating; later answers use the duplicate-safe full-text path. Tool answers remain the fastest path because their text is deterministic. Live first-sound timing must be re-measured after the streaming change.

## Optional LFM3-Audio-2B realtime path

This is a separate model from the default LFM3-Omni-2B; keep the default path
unless you have these assets and want the alternative transport. LFM3-Audio-2B
is a newer 2B local audio model with 32K context, 18 speech languages, tool
calling, and native streaming through llama.cpp's OpenAI-compatible
`/v1/realtime` WebSocket. It needs llama.cpp **b11960 or newer**; the pinned
LFM2.5 runner is not used for this path.

Place these files in `models/LFM3-Audio-2B-GGUF/`:

- `LFM3-Audio-2B-Q4_K_M.gguf`
- `mmproj-LFM3-Audio-2B-Q8_0.gguf`

Obtain a b11960+ `llama-server` and start it from WSL:

```powershell
wsl -d Ubuntu bash -c 'LOCALVOICE_MODEL_DIR="$PWD/models/LFM3-Audio-2B-GGUF" LM=LFM3-Audio-2B-Q4_K_M.gguf MM=mmproj-LFM3-Audio-2B-Q8_0.gguf bash src/server_lfm3_wsl.sh'
```

Then run the app with the realtime transport:

```powershell
python -m pip install -r requirements-realtime.txt
$env:LOCALVOICE_TRANSPORT = "realtime"
$env:LOCALVOICE_REALTIME = "ws://127.0.0.1:8080/v1/realtime"
python src/app.py
```

Set `LOCALVOICE_LFM3_RUNNER` in WSL if the default runner is unavailable. This
experimental transport supports local conversation only; cloud agents and a
separate ASR server require the HTTP transport. Clear `LOCALVOICE_AGENT` and
`LOCALVOICE_ASR_SERVER` before using the realtime path.

The realtime client keeps one conversation socket between turns and opens a
fresh one when the app resets context after an interruption. A local smoke test
validated audio-in, interleaved text/audio-out, and `response.cancel`; controlled
latency, long-session and real-device acceptance remain to be measured. LFM3
model assets are not distributed here; review
[their terms](docs/THIRD_PARTY.md).


## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
python scripts/check_publication.py
```

The unit/integration suite uses generated fixtures and simulated devices.
No model weights, private recordings or live audio devices are required.
Node.js enables browser-script checks, which otherwise skip explicitly.
The last full local run is **1070 passed**.
The text-only JARVIS matrix runs against the warm local model server:

```powershell
python scripts/text_acceptance.py --passes 2
python scripts/text_soak.py --turns 30 --pause-s 0.8
python -m pytest tests/test_text_acceptance.py -q
```

The soak keeps one conversation history, records per-turn latency, GPU/RAM
telemetry, duplicate/contamination checks and memory cleanup, and writes to
`outputs/text-soak/` (private; see [data handling](docs/PRIVACY.md)). It is a
stability/transport check, not a semantic grader; the strict acceptance matrix
above is the answer-correctness gate.

It covers tool routing, memory/clear safety, calendar and schedule refusals,
weather today/tomorrow, arithmetic, factual recall, reasoning, a joke, and a
conversation summary, with exact memory checks and a p95 latency gate.
Optional CPU recognizer evaluations use `requirements-eval.txt` and separately
obtained local weights. Exploratory tools under `src/synth/` have additional
prerequisites; they are not the default test suite.


## Research and reproducibility

[The research index](research/README.md) connects measured observations, charts,
decisions and examples. [Evaluation](docs/EVALUATION.md) explains how to run the
offline tests, regenerate charts and prepare content-benchmark inputs. Published
data reproduce reported counts and figures; exact historical neural reruns also
require assets and source inputs that are not all distributed here. The 24-case
content slice is not a full VoiceBench score or a leaderboard claim.

## Recording and privacy

Normal launches write private diagnostics under `outputs/logs/`. Text logging
defaults to off (`LOCALVOICE_LOG_TRANSCRIPTS=0`). Setting it to `1` disables
redaction for app memory, API responses and both JSONL history handlers:
ASR text, replies, search text and expert notes are written to `app.jsonl` and
`traces.jsonl` in clear text. Use it only for a measurement run with a known
retention window, then scrub or delete the files. Audio archiving is opt-in; see
[data handling](docs/PRIVACY.md) and
[recorded sessions](docs/RECORDED_SESSIONS.md). Muted startup opens the input
device but does not submit microphone turns. Keep these loopback services local;
they have no multi-user authentication.

The repository includes two synthetic reply examples. Session recordings and
raw experiment data are kept locally; see [data handling](docs/PRIVACY.md) for
storage details and [sharing results](docs/PUBLICATION.md) before contributing media.

## Repository map

- `src/`: application, audio pipeline and native runner helpers.
- `src/synth/`: optional evaluation and research tools with additional prerequisites.
- `tests/`: generated-fixture and simulated-device regressions.
- `patches/`: reviewed changes against the pinned external runner.
- `docs/`, `research/`: architecture, evidence, limitations and curated examples.

## License

Turnwave's application code and documentation are [MIT licensed](LICENSE).
Models and dependencies have their own [licenses](docs/THIRD_PARTY.md).

See [contributing](CONTRIBUTING.md), [security](SECURITY.md) and
[publication guidance](docs/PUBLICATION.md).

When Bing results do not match the query’s topic and, where present, an
additional query term, the app retries with DuckDuckGo (and potentially its
Wikipedia fallback). This simple
lexical screen can miss relevant sources and does not verify factual accuracy.
