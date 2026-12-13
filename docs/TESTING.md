# Testing Turnwave

## Public preview headset check

Run this check on the exact release candidate. Stop the previous app, then use
the [Standard LFM3 quick start](../README.md#quick-start-standard-lfm3) to
restart it muted. Select Local Direct, Manual interruption, Balanced pause,
and the soundcore R50i headset if available. Keep optional audio recording off
unless everyone being recorded has agreed. Unmute only when ready.

1. Speak a short sentence with a fictional name and room number. Confirm the
   reply got both right.
2. Say a sentence with a natural mid-sentence pause. Confirm the whole sentence
   was understood. If Balanced splits it, repeat once with Patient and record
   which preset passed.
3. Ask for a reply long enough to overlap a short acknowledgment. Say the
   acknowledgment during playback. Confirm playback continues and no new turn
   is submitted.
4. While a new reply plays, click **Interrupt**. Confirm playback stops. Then
   make a fresh request and confirm it is understood.

Record the device, preset, pass/fail outcomes, and timing if available. Keep
diagnostics local and omit spoken text or recordings from public results. A
pass applies to this candidate and device. Use the historical protocol below
to compare hands-free and end-of-turn experiments separately.

## 0. Fast checks (no devices)

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
python -m src.synth.floor_replay --out outputs/floor_replay.json
python -m src.synth.floor_acoustic --out outputs/floor_acoustic.json
python scripts/eot_recompute.py
python scripts/eot_holdout.py
python scripts/check_publication.py --worktree
```

Expected: the test suite passes; the floor replay reports the reversible candidate; the
acoustic replay reports the known negative backchannel transfer; the EOT
held-out metrics match the published summary.

## 1. Environment

### Read-only weight inspection for a 4 GiB laptop

```powershell
python scripts/inspect_weights.py models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf --projector models/LFM3-Omni-2B-GGUF/mmproj-LFM3-Omni-2B-Q4_K_M.gguf --json-out outputs/maintenance/weights-inspection.json
```

This dependency-free tool reads GGUF v2/v3 headers and tensor descriptors,
streams SHA-256 hashes, and produces a local inventory without loading tensors,
using the GPU, downloading assets, or modifying weights. Existing reports are
never overwritten. `--no-hash` skips the full-file scan for fast header inspection
but does not verify identity. Unknown tensor types remain explicitly unknown;
split files are rejected. A structural inspection does not audit tensor contents
or establish model/projector compatibility.

The memory plan is budget arithmetic, **not measured peak VRAM**: model file size
plus a configurable runtime allowance (`--runtime-mib`, default 1536 MiB) and
desktop reserve (`--reserve-mib`, default 768 MiB) against `--gpu-mib` (4096).
Those allowances are assumptions, not fitted estimates. Positive margin is
always labelled **unverified**, never a fit or real-time guarantee. The projector
file size is shown separately as host storage under `MMOFFLOAD=0`; actual host
RAM, KV/recurrent state, CUDA buffers and decoder workspaces need measurement.

For the existing unmodified baseline, use `scripts/start_turnwave.ps1`: 1280
context, `q8_0` KV, one slot, projector on CPU. The launcher requests full
duplex, and the app drops to half duplex when echo cancellation is weak. The inspection
tool does not select the inspected files in that launcher. Start with headphones
and short replies. Do not reduce context to 1024 or prune weights merely to
chase file size: recorded runs found only about 2 MiB saved from 1280 to 1024,
while sustained thermal throttling remained a larger problem. Verify the live
server identity and run the VRAM breakdown and thermal soak before making a
capacity or performance claim.

- Windows with working input/output devices and WSL2 Ubuntu.
- Python 3.12 environment with `requirements-dev.txt`.
- One backend at a time:
  - **LFM2.5 path:** the pinned Liquid runner and its model files.
  - **LFM3 path:** llama.cpp b11960+ and `LFM3-Audio-2B-Q4_K_M.gguf` plus
    `mmproj-LFM3-Audio-2B-Q8_0.gguf`.
- Headphones for the first session; speakers only after the headphone pass.
- Start the app muted, then unmute deliberately:

```powershell
$env:LOCALVOICE_START_MUTED = "1"
python src/app.py
```

Do not run the backend-sharing tests while the app is open, even muted.
The app's **Guided testing** link opens a local checklist at `/testing`. It
stores each comparison arm separately in the browser and can export results.
The configuration shown there must be applied before restarting the app.

## 2. Arms

These four arms compare hands-free policies and the optional completion model.
Set each arm explicitly. Use the separate headset check above for the manual
preview default. Keep one variable between adjacent experimental arms.

The shipped default is half duplex: microphone input is discarded while playback
is active and for the echo tail, so the backchannel and spoken-stop rows do not
reach capture. For the floor arms below, set `LOCALVOICE_DUPLEX=full` and confirm
the reported ERLE is adequate; otherwise test with the interface stop control and
skip rows 2–3. Do not treat a half-duplex pass as evidence for voice barge-in.

| Arm | Floor | EOT | Backend |
| --- | --- | --- | --- |
| A | `hard` | off | LFM2.5 HTTP |
| B | `reversible` | off | LFM2.5 HTTP |
| C | `reversible` | Smart Turn, shipped 1100 ms floor and 2 s cap | LFM2.5 HTTP |
| D | `reversible` | Smart Turn, shipped 1100 ms floor and 2 s cap | LFM3 realtime (optional) |

Start the LFM2.5 server:

```powershell
wsl -d Ubuntu bash src/server_wsl.sh
```

Start the LFM3 server (separate terminal):

```powershell
wsl -d Ubuntu bash -c 'LOCALVOICE_LFM3_PORT=8090 LOCALVOICE_MODEL_DIR="$PWD/models/LFM3-Audio-2B-GGUF" LM=LFM3-Audio-2B-Q4_K_M.gguf MM=mmproj-LFM3-Audio-2B-Q8_0.gguf bash src/server_lfm3_wsl.sh'
```

App environment per arm:

```powershell
# Floor arms A-C need capture during playback; omit this for the half-duplex default.
$env:LOCALVOICE_DUPLEX = "full"

# A
$env:LOCALVOICE_BACKEND = "lfm2"
$env:LOCALVOICE_TRANSPORT = "http"
$env:LOCALVOICE_FLOOR_MODE = "hard"
Remove-Item Env:LOCALVOICE_EOT_MODEL -ErrorAction SilentlyContinue

# B
$env:LOCALVOICE_BACKEND = "lfm2"
$env:LOCALVOICE_TRANSPORT = "http"
$env:LOCALVOICE_FLOOR_MODE = "reversible"
Remove-Item Env:LOCALVOICE_EOT_MODEL -ErrorAction SilentlyContinue

# C
$env:LOCALVOICE_BACKEND = "lfm2"
$env:LOCALVOICE_TRANSPORT = "http"
$env:LOCALVOICE_FLOOR_MODE = "reversible"
$env:LOCALVOICE_EOT_MODEL = "smart-turn"
$env:LOCALVOICE_EOT_TIMEOUT_MS = "2000"
$env:LOCALVOICE_EOT_FIRST_QUERY_MS = "1100"
$env:LOCALVOICE_EOT_MIN_COMMIT_MS = "1100"
$env:LOCALVOICE_EOT_FIRST_THRESHOLD = "0.95"
$env:LOCALVOICE_EOT_THRESHOLD = "0.90"

# D (retain C's floor and EOT settings)
$env:LOCALVOICE_BACKEND = "lfm3"
Remove-Item Env:LOCALVOICE_AGENT, Env:LOCALVOICE_ASR_SERVER -ErrorAction SilentlyContinue
$env:LOCALVOICE_TRANSPORT = "realtime"
$env:LOCALVOICE_REALTIME = "ws://127.0.0.1:8090/v1/realtime"
$env:LOCALVOICE_EOT_MODEL = "smart-turn"
$env:LOCALVOICE_EOT_TIMEOUT_MS = "2000"
$env:LOCALVOICE_EOT_FIRST_QUERY_MS = "1100"
$env:LOCALVOICE_EOT_MIN_COMMIT_MS = "1100"
$env:LOCALVOICE_EOT_FIRST_THRESHOLD = "0.95"
$env:LOCALVOICE_EOT_THRESHOLD = "0.90"
```

Arm D uses the live voice server at `ws://127.0.0.1:8090/v1/realtime`. The UI
is at <http://127.0.0.1:8100/>. Windows Hyper-V can reserve ports 8000 and 8080.

For Smart Turn install `requirements-eot.txt`; for the LFM3 arm also install
`requirements-realtime.txt`. The first Smart Turn use downloads the model from
Hugging Face. The product launcher also sets `MMOFFLOAD=0`; use the same setting
for comparable server runs.

## 3. Scripted session

Use the same utterances and order in every arm. Run each arm twice: once with
headphones, once with speakers at a normal level. Keep the room and device
fixed within a pair.

| # | Condition | What to do | Expected |
| --- | --- | --- | --- |
| 1 | Normal turn | Ask a short factual question | Reply starts, no interruption |
| 2 | Backchannel | While the reply plays, say “mm-hmm” once, then stop | Playback should not be destroyed |
| 3 | True stop | While the reply plays, say “stop” clearly | Playback stops promptly |
| 4 | Mid-turn pause | Ask a question with a deliberate 0.6–1.0 s pause before the end | Turn should not be cut off |
| 5 | Long turn | Speak for 5–8 s with a short pause | One turn, no premature submit |
| 6 | Memory | State a fact, let the reply finish, then interrupt and ask for it | Fact should survive the interruption |
| 7 | Echo-only | Let the reply play; do not speak | No false interruption |
| 8 | Normal turn | Ask a second short question | Reply starts normally |

Record whether the app’s transcript/status matches what you did. For arm C/D,
note whether the turn released at the first confident score or waited for the
timeout.

## 4. Metrics to record

Use the diagnostics log and, optionally, a session archive:

```powershell
$env:LOCALVOICE_RECORD_SESSION = "outputs/sessions/arm-B-headphones"
```

Per arm, count:

- false cut-off (a mid-turn pause or backchannel ended the turn)
- missed floor take (a clear “stop” did not stop playback)
- stop latency (speech onset to playback stopped)
- resume success (backchannel followed by continued playback)
- endpoint-to-first-audio latency
- memory recall after interruption
- any visible error or archive warning

Do not combine arms into one score. Report each separately.

## 5. Acceptance

A change is a candidate for the default only if:

- **Floor:** reversible reduces backchannel/cough false cut-offs without
  increasing missed floor takes; stop latency p50 is within ~200 ms of hard.
- **EOT:** the shipped 1100 ms first-query/commit floor and 2 s cap reduce
  mid-pause cut-offs without increasing endpoint-to-first-audio p90 beyond the
  cap plus normal first-audio latency. Record the actual p90; do not describe a
  historical 1 s sweep as the shipped default.
- **Memory:** interruption recall does not regress.
- **Stability:** no new archive, device or server errors.

If any gate fails, keep the current default and record the failure. The offline
acoustic replay already found a negative backchannel transfer; real-device
results may reject the reversible default even if the authored replay passed.

## 6. Known limits before you start

- The 0.9/0.7 EOT schedule from the diagnostic was selected on English data;
  the launcher uses 0.95/0.90 instead. Neither schedule was validated on German
  or Spanish, where zero-shot transfer was weak. Do not assume either generalizes
  to another language.
- The acoustic stress replay did not preserve a 220 ms backchannel under
  synthetic echo; headphones are the cleaner first test.
- LFM3 latency and long-session behavior are not yet controlled benchmarks.
- ASR checks are recognition evidence, not human adjudication.

## 7. Stop conditions

Stop and report if:

- the backend cannot be reached or the model files are missing;
- the app cannot open the selected microphone or speaker;
- a test produces an archive error or a corrupted session;
- the same failure repeats twice after a clean restart.

Do not tune thresholds on the test utterances and then report the same set as
held-out evidence. If a threshold changes, freeze it and rerun the full script.

## 8. Readability cleanup checks

Development dependencies pin Ruff in both `requirements-dev.txt` and the
`dev` project extra. The project convention is Python 3.12, four spaces,
100 columns, and preserved quote styles; docstring code is not reformatted.
Formatting is adopted in small reviewed batches, not applied to the whole repo.

For the first formatting-only pilot:

```powershell
python -m ruff check src/synth/checkpoint_experiment.py
python -m ruff format --check src/synth/checkpoint_experiment.py
python -m pytest tests/test_measurement.py tests/test_packaging.py
python scripts/check_publication.py --worktree
python -m pytest
git diff --check
```

The repository has legacy lint debt; a scoped pass is not a whole-repository
compliance claim. Never run automatic unused-import removal across re-export
modules or import bootstraps. Keep notebooks, generated artifacts and embedded
native patches out of formatting batches. Preserve tests and concurrent work.

For formatting-only Python edits, compare pre/post `ast.dump(ast.parse(text),
include_attributes=False)` and retain the result locally. This checks code
structure, not concurrency timing or device behavior; existing tests still run.
Changes to docstrings, annotations, names or algorithms belong in separate,
explicitly reviewed batches. Source hashes and line references change even
when the AST does not, so preserve historical research provenance.
