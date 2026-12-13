# Turnwave

[![Tests](https://github.com/Arudchayan/Turnwave/actions/workflows/tests.yml/badge.svg)](https://github.com/Arudchayan/Turnwave/actions/workflows/tests.yml)

Turnwave is a local voice assistant for Windows and WSL2. Speak into a
microphone and [LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B)
streams a spoken reply. The default setup runs on your computer without a
cloud account.

Windows handles the microphone, playback and browser controls. A `llama.cpp`
server in Ubuntu generates speech. Turnwave uses Smart Turn to decide when
you’ve finished speaking and can pause a reply when you interrupt.

The project is experimental. Development targets a laptop RTX 3050 with
4 GB of VRAM. Speaker echo can trigger false interruptions, and sustained
GPU load can delay replies. Start with a headset.

[Architecture](docs/ARCHITECTURE.md) · [Configuration](docs/CONFIGURATION.md) ·
[Privacy](docs/PRIVACY.md) · [Known limitations](docs/KNOWN_LIMITATIONS.md)

## Quick start: Standard LFM3

You’ll need Windows, PowerShell 7, Python 3.12, WSL2 with Ubuntu and Python 3,
and an NVIDIA GPU with CUDA support in WSL. Run the PowerShell commands from
the repository root on a local Windows drive.

### 1. Install the application

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-eot.txt
```

Smart Turn downloads its model from Hugging Face on first use and runs
locally after that.

### 2. Install the model and server

Download both files from [LiquidAI’s GGUF repository](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/tree/main)
and place them together:

```text
models/LFM3-Omni-2B-GGUF/
  LFM3-Omni-2B-Q4_K_M.gguf
  mmproj-LFM3-Omni-2B-Q4_K_M.gguf
```

From [llama.cpp b12032](https://github.com/ggml-org/llama.cpp/releases/tag/b12032),
download the [Ubuntu x64 server](https://github.com/ggml-org/llama.cpp/releases/download/b12032/llama-b12032-bin-ubuntu-cuda-13.4-x64.tar.gz)
and [CUDA 13.4 runtime](https://github.com/ggml-org/llama.cpp/releases/download/b12032/cudart-llama-b12032-bin-ubuntu-cuda-13.4-x64.tar.gz).
Extract them in WSL so the paths match this layout:

```text
models/runner/llama-b12032-cuda/
  files/llama-b12032/llama-server
  runtime/cudart-llama-b12032-bin-ubuntu-cuda-13.4-x64/
```

Keep the server’s shared libraries with the executable. For an existing
installation, set `LOCALVOICE_LFM3_RUNNER` and `LOCALVOICE_CUDA_LIB` in WSL
to the directories containing the server and CUDA libraries.

### 3. Start a conversation

```powershell
pwsh -File scripts/start_turnwave.ps1
```

Open [127.0.0.1:8100](http://127.0.0.1:8100/), select your audio devices
and press the microphone button to speak. The app starts muted. The voice
server listens on `127.0.0.1:8090`.

Press **Ctrl+C** in PowerShell to stop the app. The model stays loaded
for the next session. Stop the WSL server as well to free GPU memory or
before changing models or context size.

## Conversation controls

The launcher requests full duplex so you can speak during a reply. If echo
cancellation is weak, Turnwave switches to half duplex. In that mode, use
**Interrupt** to stop playback before speaking.

To start in half duplex, for example when using speakers:

```powershell
pwsh -File scripts/start_turnwave.ps1 -HalfDuplex
```

Other options for `scripts/start_turnwave.ps1`:

| Option | Use |
| --- | --- |
| `-NoServer` | Connect to an existing Turnwave server. |
| `-Jarvis` | Transcribe requests and route them to tools for time, weather, system status and memory. |
| `-JarvisVoice` | Use the same tools with the Piper Alan voice on CPU. Requires [Piper setup](docs/CONFIGURATION.md#optional-cpu-voices). |
| `-ContextSize 1536` | Increase the default 1,280-token context when GPU memory permits. |

See [Conversation settings](docs/CONVERSATION.md) for pause timing, echo
control and memory use. The [configuration guide](docs/CONFIGURATION.md)
covers other voices, servers and optional providers.

## Privacy

Muted startup opens the input device but blocks voice turns. Recording and
transcript logging are opt-in. The default voice path processes speech locally.
Weather and web searches send requests to external services. If you configure
`LOCALVOICE_UNDERNEATH`, JARVIS can send transcribed questions and saved
facts to that provider.

[Data handling and deletion](docs/PRIVACY.md) describes what each mode stores
and sends. See [Recorded sessions](docs/RECORDED_SESSIONS.md) before saving audio.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/check_publication.py --worktree
python scripts/verify_research.py
```

The automated tests use simulated audio devices. Install Node.js to include
the browser checks. For microphone, playback and interruption tests, follow
the [headset procedure](docs/TESTING.md).

## Research

The [experiment ledger](EXPERIMENTS.md) records what changed and why.
[Results](docs/RESULTS.md) and [evaluation methods](docs/EVALUATION.md)
distinguish completed requests from correct answers. The [audio examples](research/examples/README.md)
come from the earlier LFM2.5 backend.

[Weight Lab](scripts/WEIGHT_LAB.md) is a separate tool for inspecting local
checkpoints and comparing weight changes.

## License

Turnwave’s code and documentation are available under the [MIT license](LICENSE).
Models, voices and dependencies have [separate terms](docs/THIRD_PARTY.md).

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) ·
[Publication guidelines](docs/PUBLICATION.md) · [Changelog](CHANGELOG.md)
