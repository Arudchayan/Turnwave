# Optional Turnwave configuration

Run commands from the repository root. Use a fresh PowerShell terminal with
the app environment activated for each recipe. Run Bash commands in WSL Ubuntu.
When a server runs in the foreground, start the app in a second terminal.
Obtain runners and model files separately. See [third-party licenses](THIRD_PARTY.md)
and [privacy and data handling](PRIVACY.md).

## Optional CPU voices

Piper and Kokoro synthesize JARVIS replies on the CPU. LFM3 still generates text.
For local tools and transcription with LFM3's own voice, use
`pwsh -File scripts/start_turnwave.ps1 -Jarvis`.

**Piper Alan:** put `en_GB-alan-medium.onnx` and `en_GB-alan-medium.onnx.json`
in `models/piper/`, then run:

```powershell
python -m pip install -r requirements-piper.txt
pwsh -File scripts/start_turnwave.ps1 -JarvisVoice
```

**Kokoro George:** put `kokoro-v1.0.onnx` and `voices-v1.0.bin` in `models/kokoro/`.
The launcher selects only LFM3 or Piper. Start the app directly against a
running product server:

```powershell
python -m pip install -r requirements-kokoro.txt
$env:LOCALVOICE_SERVER = 'http://127.0.0.1:8090'
$env:LOCALVOICE_JARVIS = '1'
$env:LOCALVOICE_JARVIS_TOOLS = '1'
$env:LOCALVOICE_TTS = 'kokoro'
python src/app.py
```

If you installed either voice in another Python environment, set
`LOCALVOICE_TTS_SITE` to its `Lib\site-packages` directory before launch.

## Custom LFM3 server

The product server (`wsl -d Ubuntu bash scripts/start_lfm3_product.sh`) uses
port 8090. The raw WSL script and standalone HTTP app default to 8080.
Set `LOCALVOICE_LFM3_PORT` in WSL and match it in the app's `LOCALVOICE_SERVER`.
`LOCALVOICE_UI_PORT` sets the browser port independently (default 8100).

In WSL, set `LOCALVOICE_LFM3_RUNNER` to the directory containing `llama-server`
and `LOCALVOICE_CUDA_LIB` to the CUDA runtime directory if using another build.
For example, to keep the projector in host memory and use greedy decoding:

```bash
LOCALVOICE_LFM3_PORT=18080 LOCALVOICE_CONTEXT_SIZE=1280 \
MMOFFLOAD=0 LOCALVOICE_TEMP=0 bash src/server_lfm3_wsl.sh
```

```powershell
$env:LOCALVOICE_SERVER = 'http://127.0.0.1:18080'
python src/app.py
```

Set `LOCALVOICE_FLASH_ATTN`, `LOCALVOICE_KV_TYPE` and `LOCALVOICE_PARALLEL`
in WSL to change attention, cache precision and slot count. The raw script
sets `--top-k 40`, `--top-p 0.9`, `--min-p 0.05` and `--repeat-penalty 1.05`.
Restart the server after changing these settings.

### Load standard model files from Ubuntu storage

If Ubuntu already has byte-identical copies of the standard GGUF and its
projector, set `LOCALVOICE_LFM3_MODEL_DIR` to their absolute Ubuntu directory
before launching from PowerShell. Verify both SHA-256 hashes against the
repository model files first. For example, if the copies are under
`turnwave-cache` in your Ubuntu home:

```powershell
$env:LOCALVOICE_LFM3_MODEL_DIR = (wsl -d Ubuntu --exec sh -c 'printf "%s" "$HOME/turnwave-cache/LFM3-Omni-2B-GGUF"').Trim()
pwsh -File scripts/start_turnwave.ps1
```

Restart the local voice server to apply a directory change. Unset the
variable before the restart to load the standard files from the Windows
checkout. On reuse, the launcher verifies the live model and projector
against the selected paths.

## Research GGUF selection

Stop the standard server before reusing its port. Supply a model and a
projector validated for that model. To load them in WSL:

```bash
LOCALVOICE_LFM3_VARIANT=research \
LOCALVOICE_LFM3_RESEARCH_MODEL=/path/to/research-q4.gguf \
LOCALVOICE_LFM3_RESEARCH_PROJECTOR=/path/to/projector.gguf \
bash src/server_lfm3_wsl.sh
```

Restart without those variables to restore the standard model. For Windows CPU
inference, place llama.cpp b12032 in `models/runner/llama-b12032-win-cpu/`
or specify `-Runner`. Run one command at a time:

```powershell
./src/server_lfm3_windows.ps1 -Variant standard
./src/server_lfm3_windows.ps1 -Variant research -Model path/to/research-q4.gguf -Projector path/to/projector.gguf
```

To switch models in the UI, run both servers independently. Keep the standard
server on 8080 and add `LOCALVOICE_LFM3_PORT=18087` to the research command.
Both models must fit in memory at once. Start the app with:

```powershell
$env:LOCALVOICE_BACKEND = 'lfm3'
$env:LOCALVOICE_TRANSPORT = 'http'
$env:LOCALVOICE_SERVER = 'http://127.0.0.1:8080'
$env:LOCALVOICE_LFM3_RESEARCH_SERVER = 'http://127.0.0.1:18087'
python src/app.py
```

Leave `LOCALVOICE_ASR_SERVER` unset. If `/v1/models` reports names other than
`LFM3-Omni-2B-Q4_K_M.gguf` and `research-q4.gguf`, set
`LOCALVOICE_LFM3_STANDARD_MODEL_ID` and `LOCALVOICE_LFM3_RESEARCH_MODEL_ID`
to match. The app checks names, not file hashes. Switching starts a new
conversation and requires an idle turn with recording stopped.

## LFM3-Audio-2B realtime

Use llama.cpp b11960 or newer. Put the two files named below in
`models/LFM3-Audio-2B-GGUF/`, then start the server in WSL:

```bash
LOCALVOICE_MODEL_DIR="$PWD/models/LFM3-Audio-2B-GGUF" \
LM=LFM3-Audio-2B-Q4_K_M.gguf MM=mmproj-LFM3-Audio-2B-Q8_0.gguf \
bash src/server_lfm3_wsl.sh
```

Realtime requires local conversation. Leave `LOCALVOICE_AGENT` and
`LOCALVOICE_ASR_SERVER` unset.

```powershell
python -m pip install -r requirements-realtime.txt
$env:LOCALVOICE_TRANSPORT = 'realtime'
$env:LOCALVOICE_REALTIME = 'ws://127.0.0.1:8080/v1/realtime'
python src/app.py
```

## Legacy LFM2.5 Audio

In `models/LFM2.5-Audio-1.5B-GGUF/`, place `LFM2.5-Audio-1.5B-Q8_0.gguf`
or `LFM2.5-Audio-1.5B-Q4_0.gguf` alongside `mmproj-LFM2.5-Audio-1.5B-Q4_0.gguf`,
`vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf` and `tokenizer-LFM2.5-Audio-1.5B-Q4_0.gguf`.

The legacy runner uses llama.cpp revision `ec9d1fdd9cc18643c5e161b65b8053f6f6f34a4b`.
With that checkout at `~/liquid-build`, CMake, CUDA 13 `nvcc` and a host C++
compiler in WSL, run `bash src/build_cuda_server.sh`. To use an existing build,
set `LOCALVOICE_GPU_RUNNER` to its binary directory. Free port 8080 and run
`bash src/server_wsl.sh`. In PowerShell:

```powershell
$env:LOCALVOICE_BACKEND = 'lfm2'
python src/app.py
```

## Cloud conversation and search

Start the app directly because the Windows launcher clears `LOCALVOICE_AGENT`.
Supply `OPENCODE_ZEN_API_KEY` through a secret manager. With the local product
server running, select a compatible chat model and search provider:

```powershell
$env:LOCALVOICE_SERVER = 'http://127.0.0.1:8090'
$env:LOCALVOICE_AGENT = 'opencode-zen'
$env:LOCALVOICE_AGENT_MODEL = 'kimi-k3'
$env:LOCALVOICE_SEARCH = 'bing'
python src/app.py
```

For Go, use `opencode-go` and `OPENCODE_GO_API_KEY`. Search defaults to Brave
with `BRAVE_SEARCH_API_KEY` and DuckDuckGo otherwise. Set `LOCALVOICE_SEARCH`
to `none` to disable search. The provider receives text and recent context;
audio stays local. Search providers receive queries. See [privacy](PRIVACY.md).

## Development agent

Install and authenticate the OpenCode CLI separately. Open **Development agent**,
select a model, describe the change and start a run. The model receives the
request, files it reads and a diagnostic summary. A repair attempt also sends
the end of the failing test log.

Runs start from the committed revision in a detached worktree. Generated tests
run with your user permissions and can access files and the network. Inspect
`review.diff`, `result.json` and the test logs under `outputs/self-improvement/`
before applying changes. The app does not merge them.
