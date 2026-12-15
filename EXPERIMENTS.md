# Experiment ledger

## JARVIS scripted research rehearsal (2026-12-15)

Five of five scripted scenarios passed: save and reopen a cited brief,
correct the scope while a lookup is pending and reject the old result,
cancel pending work, reject a result arriving after a timeout, and block a
brief with a deliberately wrong quote. The correction retained only the new
scope's controlled source. These are deterministic checks over fictional local
documents, with no inference, real tool latency, speech input, or listening
score. See `outputs/maintenance/voice-reliability/jarvis-simulation/report.json`
and the [reproduction command](benchmarks/JARVIS_RESEARCH_PLAN.md#existing-jarvis-path-useful-but-incomplete).

**Product routing with simulated inputs.** Six additional tests entered the
existing assistant through `submit_text` and `submit_audio`. The matched
typed and ASR-stubbed requests both called the local clock with `Asia/Tokyo`.
A delayed lookup's result was suppressed after cancellation and after a
replacement request. An unavailable calendar and an injected timeout each
produced a failure response without an invented answer. The current product
uses a generic failure message for the injected timeout. The existing
no-tool control routed ordinary dialogue without calling a tool. These tests
use stubbed transcription, tools or speech output; they do not measure
listening accuracy or stop latency.

## VoiceBench public audio adapter check (2026-12-15)

Before sending requests: use the official `hlt-lab/voicebench` test data
at `b02edcef1330480be3a11bd6f7434ac32f05ad08`, rows 0–2 in OpenBookQA
then rows 0–2 in IFEval, in Parquet order. This is a six-request adapter
check, with no accuracy comparison or hypothesis test. Replay only the
original 16 kHz mono PCM16 benchmark audio on fresh realtime sessions;
score the model's emitted text with the original scorer at `b561541`,
using seed 42 for fallback MCQ guesses, and report extraction failures
separately. Keep decoded audio presence separate from listener correctness.
Use the pinned b12032 Q4_K_M launch, stock prompt and 256-token cap.
Require at least 12 GiB initial Windows commit headroom. Stop on a
transport disconnect or below 8 GiB remaining commit before another request;
retain incomplete and truncated attempts. Cap each request at 60 seconds and
the capture at five minutes. This is neither a leaderboard result nor a
test of live microphone input, full-duplex interruptions, or JARVIS tools.

**Result:** Both official Parquet files (800 total rows) matched their upstream
hashes. All six selected WAVs passed the local input-format check and traversed
the adapter byte-for-byte with a fake server. Both original scorers passed
offline control checks. Two live preflights were blocked before launch, at
11.50 and 11.56 GiB Windows commit headroom after checking the listener
inside WSL. No model score or timing was produced.
See the [offline verification notebook](benchmarks/notebooks/2026-12-15_jarvis_and_voicebench_checks.ipynb)
and the `2026-12-15-voicebench-preflight.json` and
`2026-12-15-voicebench-launch-checks.json` records under
`outputs/maintenance/public-benchmarks/voicebench/`.

**Other official controls.** Staged Full-Duplex-Bench v3 scenario definitions
and ran both original evaluator dry runs offline. Both exited zero, but the
binary pass-rate evaluator marked its own intended perfect example as a failure
because it compares `August 20` with `2026-08-20` literally. This is an upstream
fixture result. Also staged and hash-verified 132 DeepResearch Bench II rubric
rows with per-task license metadata; no judge was run. See the manifests
under `outputs/maintenance/public-benchmarks/`.

## Windows commit guard diagnostic (2026-12-15)

The [review council](benchmarks/REVIEW_COUNCIL.md) found that prior successful
launches did not measure peak Windows commit. One instrumented launch on the
Windows-mounted files kept the pinned b12032 runner, model, projector, and
launch settings. Starting headroom after the WSL listener check was **12.69
GiB**. The server was healthy at **47.66 s**. During the first request the
logger saw **7.98 GiB** remaining and the supervisor stopped the server.
Windows committed bytes had increased by **4.70 GiB** since launch; the
commit limit did not change. The attempt was preserved as interrupted,
with no completed replies or score. Port 8091 closed; logs showed zero
resource-exhaustion events (2004) and zero Hyper-V Worker reset events
(18560) in the monitored window.

The cached Ubuntu ext4 files matched both pinned hashes, but that arm was
blocked before launch at **10.74 GiB**. There is no storage comparison result.
If the measured 4.70 GiB draw recurred with a fixed commit limit, an 8 GiB
start would leave approximately **3.30 GiB**. That is an extrapolation;
the 12 GiB start and 8 GiB in-run abort guards remain in place. The current
launcher may still stop on a qualifying start, as it did here. See the
[executed checks](benchmarks/notebooks/2026-12-15_voicebench_commit_guard.ipynb)
and local `outputs/maintenance/public-benchmarks/voicebench/2026-12-15-commit-guard-study.json`.

## Delayed lookup pilot — protocol (2026-12-15)

Run the same initial uncontrolled-trial lookup and controlled-trial correction
through `Assistant.submit_text` and `Assistant.submit_audio`. Use app-controlled
timing: hold the first fixture lookup open until the replacement has been
submitted, then let it return. The lookup uses the two frozen fictional
inspection notes, with no network retrieval or model-based tool selection.
The two correction cases pass only if the exact parsed arguments arrive in
order, the old result and old speech are rejected, the current brief cites
only the controlled note, and reopening preserves that brief. A typed Stop
control must produce no final brief or reply. Keep the stubbed ASR/TTS rehearsal
separate from any run with actual local LFM3 transcription and synthesis.
Track time from replay submission to first captured output separately from
audible acknowledgment and stop latency, which require a listening setup.
Keep the existing launch and stop guards for any real LFM3 run and retain all
started attempts.

**Result — three of three on the local LFM3 path.** Both typed and replayed
Microsoft David Desktop corrections dispatched `uncontrolled` followed by
`controlled`. The old result did not produce playback. Both revision-2 briefs
survived reopening and cited only the controlled note. Typed Stop produced no
brief or audio. The offline control passed all three separately with stubbed
transcription and test PCM. The live pilot used the original pinned model,
projector, and runner on the Windows mount. Time from correction submission to
first captured PCM was **0.14 s typed** and **2.44 s replayed speech** in these
single trials. This does not measure audible acknowledgment, microphone
endpointing, or stop latency. The lookup and citation are controlled fixture
behavior, and the task revision is driven by the harness; the live evidence
is the app, LFM3 transcription, and synthesized output.

Windows commit headroom started at **13.20 GiB** and reached **8.50 GiB**,
with **4.70 GiB** peak added commit at an unchanged limit. The process group
and port closed; the inspected Windows logs had no new events 2004 or 18560.
The ext4 retries were blocked at **10.91 GiB** and **11.46 GiB** before model
launch. The first verified both artifact hashes; the second reused the
verified cache and finished its input check in a separate process before
sampling headroom. This is still no storage comparison and no evidence for
reducing the 12 GiB start guard.

**Blinded audio:** 48 hash-matched WAVs load in the listening page, totaling
221.6 seconds. Human verdicts are pending and the route key remains closed.
See the [verification notebook](benchmarks/notebooks/2026-12-15_jarvis_lookup_pilot.ipynb)
and local `outputs/maintenance/voice-reliability/jarvis-lookup-pilot-study.json`.

## Local startup and supervisor efficiency (2026-12-15)

The same three-case lookup pilot ran twice from each filesystem with verified
model and projector hashes and the same b12032 runner and arguments. All
three cases passed in all four completed runs. Server readiness took **8.22
and 12.34 s on ext4**, versus **38.05 and 65.34 s on the Windows mount**.
Peak added Windows commit was **4.15–4.46 GiB** on ext4 and **4.70–4.86 GiB**
on the Windows mount. Replayed correction to first captured PCM was **2.37–2.48
s** on ext4 and **2.33–2.44 s** on the mount. These runs had different host and
filesystem-cache states. They support trying ext4 for faster server startup;
they do not show a warm speech speedup or isolate model memory. One
Windows-mounted repeat was blocked at **10.97 GiB** before launch.

The guard process previously imported the voice collector solely to read
its constants. Moving those imports to the lightweight identity module
reduced median incremental private commit on import from **366.38 MiB**
to **5.42 MiB** across seven fresh Python processes per version, measured
with `K32GetProcessMemoryInfo`. This removes about **361 MiB** from the
Windows supervisor's import footprint. It does not reduce LFM3's allocations,
its response time, or the memory used by the actual capture process. The
Windows launcher now forwards an opt-in Ubuntu model directory; the
standard launch path and benchmark thresholds stay the same. The
[verification notebook](benchmarks/notebooks/2026-12-15_local_efficiency.ipynb)
checks the local `outputs/maintenance/voice-reliability/lookup-efficiency-study.json`.

## Repeated warm lookup phase diagnostic — protocol (2026-12-15)

Use one guarded b12032 launch from the verified ext4 model cache with the
unchanged 1,280-token, `q8_0`, projector-in-RAM configuration. Run five
matched typed and SAPI-replayed corrections, alternating which input comes
first, plus one typed Stop control. Record ASR duration, elapsed time to
the TTS request, time from request to first decoded PCM, and time until
the capture sink accepts audio. Keep every attempt and all original
correctness checks. Sample Windows commit and GPU-wide memory and
temperature. This decomposes a warm run; it is not a thermal soak, a
comparison of optimization settings, or a measurement of audible latency.
The 12 GiB start and 8 GiB stop guards still apply.

**Result:** All **11/11** cases passed on one local ext4 LFM3 session. The
five typed corrections had a median **0.16 s** to first captured PCM
(range **0.14–0.33 s**). The five SAPI-replayed corrections had a median
**2.33 s** (**2.26–2.36 s**), with median **1.28 s ASR** and **1.03 s from
the TTS request to first PCM**. Typed TTS first PCM took a median **0.10 s**.
For the same reply text, the median server interval from the TTS warning to
slot launch was **0.974 s** after replay and **0.006 s** typed. The preceding
task was cancelled and released in that interval for all five replays.
Slot launch followed the cancellation log entry within **3.4–6.6 ms**.
The pinned server's one-second wait before checking disconnect is a likely
cause; the server-side close event was not timestamped. These are digital
capture timings.
Every corrected brief reopened with the intended source, and typed Stop
left no brief or audio.

The host started at **12.97 GiB** headroom and reached **8.44 GiB**, with
**4.53 GiB** sampled peak added Windows commit. GPU-wide memory reached
**2,465 / 4,096 MiB** and temperature peaked at **89 °C** in the samples.
The server and port closed, with zero new events 2004 or 18560 in the
checked window. This was a short phase diagnostic, not a cool-start thermal
soak. No additional inference trials were started after the hot reading.

A separate offline handoff control reproduced an old answer in the
transcript marked `[interrupted]` when Stop arrived inside tool-answer
formatting. No TTS call or audio playback occurred. The
[council](benchmarks/PERFORMANCE_COUNCIL.md) records the remaining gaps and
the bounded follow-ups. See the [verification notebook](benchmarks/notebooks/2026-12-15_lookup_phase_profile.ipynb)
and local `outputs/maintenance/voice-reliability/lookup-phase-profile-study.json`.

## Spoken reply pilot — stopped at smoke check (2026-12-14)

Compare stock and spoken-style instructions on the same 40 held-out cases
using identical Q4_K_M weights. The primary endpoint is the reduction in
visible reply tokens on quick questions and follow-ups, with a paired
bootstrap interval. At least 20% reduction is required, with no increase
in generation failures, no loss of stock-pass detail or brevity-trap cases,
and no drop in mean spoken readability. Adequacy gains must cover losses.
Recorded audio duration is a separate endpoint, not a latency claim.

[Protocol and pinned assets](benchmarks/SPOKEN_STYLE_PILOT.md). On one Colab
Standard Tesla T4, all four smoke requests returned text and **three returned
decoded audio**. The spoken-style follow-up returned text with no decoded
audio, so the predeclared smoke check stopped the job. The full comparison
did not start; the smoke establishes no prompt advantage or audio quality
result. The runtime used `llama.cpp` b12032 (CUDA 12.8), pinned Q4_K_M
artifacts and commit `732541b`. The
[notebook](benchmarks/notebooks/2026-12-14_spoken_style_pilot.ipynb) records
the executed kernel inputs and output excerpts. The full smoke records and
their verified hashes are in the local study directory
`outputs/maintenance/spoken-style-pilot/2026-12-14/`.

**Same-day smoke retry.** On a second Standard T4, the audio-required runner
at `877c0f4` captured text and decoded audio for **all four requests**, with
no reported errors or cap hits. The missing audio did not recur under the
same pinned model and runner versions. Four requests cannot establish that
audio is now reliable or that either prompt is better. The full comparison
did not run. See the [retry notebook](benchmarks/notebooks/2026-12-14_spoken_style_smoke_retry.ipynb)
and the hash-verified local study under
`outputs/maintenance/spoken-style-pilot/2026-12-14-retry/`.

**Audio repeatability diagnostic — completed (2026-12-15).** On one
Standard T4 at commit `d58c38d`, all 12 requests on two separate prompts
three times per arm returned text and decoded audio, with completed
responses and no recorded request errors. The 12 requests took 144 seconds
in total, excluding setup; this is not a cold-start or laptop-timing estimate.
The text was not identical across repeats. This shows audio worked on all
tested requests under these settings, not that it always will or that either
prompt is better. The 40-case holdout was not read and the full comparison
did not run. The dedicated T4 was released after the evidence was verified.

[Diagnostic preflight](benchmarks/SPOKEN_STYLE_PILOT.md#diagnostic-session-preflight) ·
[Notebook](benchmarks/notebooks/2026-12-15_spoken_style_audio_diagnostic.ipynb) ·
Local records: `outputs/maintenance/spoken-style-diagnostic/2026-12-15/`.

**Full spoken-style comparison — captured (2026-12-15).** On one Standard
T4 at commit `1906a46`, the four smoke requests passed and all 80 scored
requests (40 paired cases) returned text and decoded audio with zero
recorded generation errors. The scored requests took 1,343.03 seconds
in total, excluding the smoke and setup. That timing is specific to the
Colab run and does not estimate laptop latency. The downloaded bundle
and all member files were hash-verified locally before the T4 was released.

**Decision: hold the spoken-style prompt.** On the 20 quick and follow-up
cases, it used 316 visible reply tokens versus 354 for stock: a 10.7%
reduction (95% paired bootstrap interval: −15.0% to 32.6%), below the
predeclared 20% threshold. At the user's request the assistant resolved
all eight adequacy disagreements while blinded, without the protocol's
separate human review. The assistant-only grades found 20/40 adequate
replies for spoken style versus 22/40 for stock, with three gains, five
losses, and four losses on detail or brevity-trap cases. Mean readability
was 1.675 versus 1.575 out of 2. The token threshold fails independently
of the adequacy grades. Decoded audio was checked for presence only.

[Full preflight](benchmarks/SPOKEN_STYLE_PILOT.md#full-comparison-preflight) ·
[Notebook](benchmarks/notebooks/2026-12-15_spoken_style_full_pilot.ipynb) ·
Local records: `outputs/maintenance/spoken-style-pilot/2026-12-15-full/`.

**Local voice reliability bring-up — completed with one interruption (2026-12-15).** The pinned
Q4_K_M and projector were verified on the laptop under b12032. The first
attempt completed a text-only response but hit an adapter error writing
its result. After the fix, text-only request `vr-0001` was acknowledged
as text-only and checkpointed a completed text response with no audio
events. Request `vr-0002` acknowledged interleaved output and emitted one
audio delta before a harness restart interrupted it. Its raw trace was
preserved; there is no final decoded audio artifact for that request.

WSL dropped subsequent launch/verification connections (`0x80072746`),
including a separate read-only artifact hash attempt. Windows was changed
to a system-managed page file, and the successful resume started with
12.4 GiB of host commit headroom after closing Chrome. It completed all
22 remaining requests from `vr-0003`, with no new Windows low-virtual-memory
or Hyper-V reset events and no replay of prior attempts. The owned server
was stopped and port 8091 was closed.

The retained 24-request run contains 8/8 completed text-only requests with
no audio, 7/8 completed typed-interleaved requests with decoded audio (the
other was the earlier interruption), and 8/8 completed recorded-speech
interleaved requests with decoded audio. All 24 requests acknowledged
their requested modalities. No cases were scored. The four recordings
were synthetic protocol fixtures, not microphone evidence.

[Executed evidence summary](benchmarks/notebooks/2026-12-15_voice_reliability_bringup.ipynb) ·
Local records: `outputs/maintenance/voice-reliability/`.

**Voice reliability synthetic-input screen — captured (2026-12-15).**
Using the pinned local b12032 Q4_K_M setup, Microsoft David Desktop
recordings supplied the recorded-input arm. All 72 primary requests
(24 per route) and 12 repeat requests completed with zero recorded
generation errors. All 56 interleaved responses contained decoded audio;
the 28 text-only replies did not contain audio. The run started with
12.90 GiB of Windows commit headroom. Windows logged no resource-exhaustion
warnings or Hyper-V resets during the run, and port 8091 closed after the
owned server stopped.
All 141 files in the evidence manifest were hash-verified. Results so far
are operational. An integrity-checked export produced 72 blinded primary
text items and 48 blinded primary audio items; repeats were excluded.
The assistant saved a first-pass required-fact review of the text without
opening the route key. Final text adjudication and audible correctness
remain pending. The nine human reads were not used, and no research tool
was exercised.

[Executed evidence summary](benchmarks/notebooks/2026-12-15_voice_reliability_synthetic_screen.ipynb) ·
Local records: `outputs/maintenance/voice-reliability/experiment-a-synthetic-screen*`.

## 2026-11-18 — Compression feasibility diagnostic (completed; no candidate)

Read-only local CPU scan of the unmodified HF checkpoint and separate codec.
Account for all parameters, then compute full uncentered FP64 Gram spectra for
the fixed seven matrices in `scripts/weight_lab_compression.py`. Report optimal
weight-space reconstruction energy at 50%, 25%, and 16.22% factor-parameter budgets.
No candidate, quality comparison, inference, or promotion is performed. No
statistical hypothesis test is applicable to deterministic parameter accounting.
Stop on non-finite values, unexpected negative Gram eigenvalues, or source changes.
The scan does not establish whether any resulting architecture retains useful behavior.

Result: 2,166,928,384 parameters in the main checkpoint, plus a 73,559,090-parameter
codec. Keeping non-backbone components unchanged imposes a 773,831,986-parameter
floor with codec; excluding vision still leaves 584,451,634 before language layers.
Across the seven selected matrices, optimal rank approximations using about 25%
of dense parameter storage retained 39.46–50.95% squared Frobenius energy
(70.04–77.81% relative reconstruction error). The recorded run took 14.938 seconds,
including hashing and spectra (initial header inventory precedes the timer). No baseline/candidate behavioral scores
exist for this diagnostic, and no weights were changed or promoted.

Records: `outputs/maintenance/compression-feasibility-2026-11-18.json` (including
source model/codec and script hashes, settings, all spectra, and Git/hardware
provenance); `benchmarks/notebooks/2026-11-18_compression_feasibility.ipynb`
(executed saved-result validation with outputs).

## 2026-11-18 — Weight Lab direction workflow (software smoke only)

Browser discovery completed 2 CPU forwards; confirmation/control completed 36
forwards across 12 arms on three reserved/control cases. All three no-op margin
differences were exactly zero. These authored arithmetic inputs validate the
software workflow, not an arithmetic improvement or a semantic mechanism.
No weights were exported or promoted. Baseline-versus-candidate quality is **not
established**. A fresh final browser run includes Git/hardware and weight-reader
provenance plus exact-source matrix swaps; the earlier development run is retained.
Both remain software validation evidence only.

Records: `outputs/maintenance/weight-lab-direction-smoke-2026-11-18.json` contains
verified local report sizes/hashes; the executed report-validation notebook is
`benchmarks/notebooks/2026-11-18_weight_lab_direction_smoke.ipynb`.

This ledger records what was tested, what happened, and what the evidence does
not prove. Experiments below marked **draft** were run on the voice-agent
feature branch and are not yet available on the default branch. The
[fixed research snapshot](https://github.com/Arudchayan/Turnwave/blob/4114920c50f14efd3823f2ddd0b00acf8901e577/docs/RESULTS.md)
contains the detailed methods, controls and reproduction commands. Current
baseline studies are documented in [results](docs/RESULTS.md) and
[evaluation](docs/EVALUATION.md).

| Study and status | Comparison and observed result | Decision and limits |
| --- | --- | --- |
| Playback completion — baseline | Forced producer/consumer ordering: 0/2,003 versus 2,003/2,003 samples written. | Fix retained; fake devices do not establish how often the race occurred or what a listener heard. |
| Playback cancellation fence — merged | In 100 forced stop-inside-reference-callback trials with a fake device, the baseline wrote after stop in 100/100 cases; the candidate wrote after stop in 0/100. | Deterministic scheduling check only; it does not measure real-device frequency, audible output, or general echo suppression. |
| Endpoint detector — baseline | Authored 16-case diagnostic: 5/8 complete prompts released within the timing target, and 8/8 unfinished prefixes were held. | Timing target failed; not an estimate of natural-conversation accuracy. |
| LFM3 local voice — merged | Three synthetic input trials per backend; first decoded audio was 0.139–0.212 s for LFM2.5 and 0.369–0.420 s for LFM3, with different output lengths. | Optional backend; one fixture, no room or human listening. These data do not establish a general quality or speed ranking. See [results](docs/RESULTS.md). |
| Adjustable pause — merged | One synthetic voice with 650 and 850 ms inserted gaps: 480 and 800 ms settings split both; 1,120 ms joined both. | User-adjustable; the joined 650 ms case added 640 ms to the final endpoint. One voice does not establish real-world safety. See [results](docs/RESULTS.md). |
| Fixed pause presets — annotation screen | First 400 English dataset rows, 850 annotated mid-turn pauses: 480, 800, and 1,120 ms crossed 286, 105, and 60 pauses respectively. | Offline per-pause counts only; longer waits increase latency, and this does not measure the app's VAD or real-device behavior. See [results](docs/RESULTS.md). |
| Reversible floor — draft | Three authored backchannels were preserved, but the acoustic double-talk replay still cancelled its short backchannel. | Remains opt-in; authored shapes and one synthetic acoustic pair do not prove a room or headset improvement. |
| Floor speech accounting — draft | Deterministic 6–10 hot-frame shapes, each replayed in five capture sizes: the existing policy disagreed across sizes for 8–10 frames; frame-based accounting produced the same decision and duration at all five sizes. In one synthetic acoustic replay, both versions still canceled the short overlap. | Fixes accounting for an opt-in policy, not backchannel recognition; scripted VAD outcomes and one echo mix do not establish real-device improvement. See [results](docs/RESULTS.md). |
| Development test environment — draft | Three existing realtime tests failed when the development runner inherited the app’s reversible floor setting; the same three passed with it unset. | Test subprocesses now omit app runtime settings and provider credentials; generated tests still run with user permissions. |
| Development baseline — draft | A live DeepSeek run on a disposable sample recorded a failing baseline, produced a candidate that passed, and kept the original unchanged. | One small task; baseline and candidate logs are retained, but passing generated tests do not prove the changes are correct or safe. |
| Integrated development retest — draft | A live DeepSeek docstring task through the app passed 666 tests in its separate worktree after test-environment isolation. The earlier run failed three baseline tests under inherited settings. | One generated candidate; code and tests need human review. Original branch was unchanged. See [results](docs/RESULTS.md). |
| Synthesized interruption follow-up — draft | On 16 utterances, frame accounting changed no cancel decisions; an active echo gate at 0.6 reduced acknowledgment cancellations from 4 to 2 but also reduced detected commands from 3 to 2. | Do not enable the gate. Two synthetic voices and one echo path are not a natural-speech or device evaluation. See [results](docs/RESULTS.md). |
| Capture-loop interruption replay — merged benchmark | With one public speech clip and a simulated echo path, both the current policy and draft reversible policy cancelled a 220 ms speech fragment at full gain; at half gain neither detected that fragment. Both cancelled the 900 ms speech case at both gains. | This fragment is not an annotated acknowledgment. Synthetic mixing and instant gain do not establish real-device behavior. The result rules out neither policy generally; see [results](docs/RESULTS.md). |
| Synthetic short utterances — benchmark | In 16 replay cases from two Windows voices, the current policy canceled 3/4 full-gain acknowledgments and 3/4 full-gain commands; at half gain it canceled 1/4 acknowledgments and 0/4 commands. | Fixed synthesized phrases and one simulated echo path; not a natural-speech accuracy estimate. The missed quiet commands argue against a duration-only fix. See [results](docs/RESULTS.md). |
| VAD sensitivity screen — rejected candidate | On the same 16 synthetic utterances, changing the VAD threshold from 0.5 to 0.3 and onset confirmation from 3 frames to 2 recovered one full-gain command; it recovered none of four half-gain commands. | No quiet-command improvement in this small screen; other cases finished later. Threshold and onset count changed together, so their individual effects are unknown. See [results](docs/RESULTS.md). |
| Echo-correlation screen — research | Relaxing the onset echo-correlation gate from 0.6 to 0.9 detected 3/4 half-gain commands versus 0/4 baseline, while canceling all 4/4 half-gain acknowledgments versus 1/4 baseline. | The tradeoff is unacceptable as a default. A separate synthetic tail screen did not show a change in echo-only starts, but used one signal pair and five delays. See [results](docs/RESULTS.md). |
| Short-utterance ASR screen — research | LFM3 Omni Q4 on CPU transcribed eight clean and eight echo-mixed synthetic utterances; an echo-mixed “stop” became “Yesterday,” and an “mm-hmm” became “M.M. Mr.” | A semantic gate would inherit ASR errors and add latency. Two synthesized voices and one echo path do not establish natural-speech accuracy or a safe classifier. See [results](docs/RESULTS.md). |
| Alternate interruption ASR — research | On the same eight synthesized captures, local faster-whisper base.en and small both failed to transcribe one echo-mixed “stop” as “stop,” including on a repeat. | Neither model is promoted for interruption gating; one synthetic path and two voices do not establish general ASR performance. See [results](docs/RESULTS.md). |
| Delayed echo — merged | In a 50-case synthetic comparison, echo-only starts fell from 3/5 to 0/5; both profiles detected 10/10 near-only controls. One quiet overlap was detected 850 ms after speech began. | Longer history is opt-in; one far/near pair and simulated delay do not validate real devices. |
| End of turn — draft | One conversation-grouped held-out English split: fixed 480 ms gave 63.92% per-pause false cut-offs; a Smart Turn schedule with a 1 s timeout gave 31.37%. | Opt-in research; the result is per pause, from one split, and not a live microphone test. |
| Context after interruption — draft | Three simulated cancellation follow-ups with recovery remained on topic, but repeated a suggestion; first audio took 3.995–7.134 s. | Recovery remains opt-in; one synthesized prompt pair and no actual device playback. |
| Direct audio context — draft | Three paired simulated cancellations: replay stayed on topic, but repeated suggestions in two cases and timing varied across runs. | Research probe only; no reliable latency improvement established. |
| Segmented TTS — draft | One three-sentence text, two runs per mode on LFM3 CPU: single-call first audio 0.616–1.287 s, segmented 0.502–0.643 s; one single run was cold and audio lengths varied. | The sample does not establish a general speedup or speech quality. Not promoted on this evidence. See [results](docs/RESULTS.md). |
| Local model modification — research workflow merged | A small held-out keyword heuristic matched 10/10 original and 9/10 modified model replies. | Compatibility and narrow behavior check only; no broad effectiveness or speech-quality claim. Model weights are not published or selected automatically. See [results](docs/RESULTS.md). |
| Colab T4 Heretic 2.0 LFM3-Omni-2B 15-trial study — research | On `LiquidAI/LFM3-Omni-2B` (`5797d07c125503bd4f4c0e7f915ae2d3d703e8de`, `lora_rank=4`, 50 good / 50 bad train prompts, 25 eval prompts/scorer), baseline refused 24/25 (`0.96`, `KL=0.0000`); Trial 2 reduced refusals to 3/25 (`0.12`, `KL=0.2480`); Trial 8 reduced refusals to 0/25 (`0.00`, `KL=0.5008`). Tensor integrity audit confirmed 40/665 tensors changed strictly inside `model.language_model.layers.*` and 0/665 changed in audio/projector/vocoder modules. | Executed on Google Colab Tesla T4 (`467.0 s`, `4.09 GB` reserved VRAM) after local 4 GB laptop GPU OOM. Text-only scorer splits do not measure live spoken prosody or real-device acoustic quality. Notebook archived in `benchmarks/notebooks/2026-11-12_heretic_lfm3_omni_2b_colab_t4.ipynb`. |
| Search relevance — merged | In one live VisionQuest query, Bing returned unrelated pages; a lexical screen and DuckDuckGo fallback retrieved topical sources. Three model retries yielded two correct counts and one truncated reply. | One question and live providers; topical matches do not prove factual accuracy or generalize to other queries. See [results](docs/RESULTS.md). |
| Synthetic spoken search follow-up — draft | One generated VisionQuest question passed local transcription, live Go search and speech synthesis, returning seven relevant sources and 8.48 s of captured audio; same-model ASR recovered the correct seven-episode response. | One generated input and output, no real devices or human listening; does not establish general factual accuracy. See [results](docs/RESULTS.md). |
| Live synthetic spoken search — merged | Two runs of one generated question through local LFM3 ASR, live Go `beam-free`, Bing, and local synthesis both returned the official Python download source and reply audio. | The second run uses the included probe. Fake playback and synthetic input do not measure a microphone, human listening, factual accuracy in general, or model reliability. See [results](docs/RESULTS.md). |
| Controlled spoken search — draft | Synthetic speech passed through local transcription, live Bing search, a deterministic model stand-in, source attachment and local synthesis; output ASR recovered the sentence. | Pipeline check only. It does not evaluate a cloud model, microphone endpointing, human listening or independent ASR. |
| Typed local conversation — draft | Both local backends generated audio and correct text for one arithmetic prompt; in a follow-up the older backend attributed the user's name to itself. | Request-path smoke test with a documented failure; not a general model-quality score. |

Real-device voice quality, interruption behavior, natural pauses, and a complete
human spoken search remain acceptance work. Two synthetic Go `beam-free` runs
succeeded; a prior `kimi-k3` request returned HTTP 429, so availability varies
by model and account.

## Recording new experiments

- State the question, baseline and candidate, exact input set and sample count.
- Record environment, configuration, commit or artifact identity, and metrics.
- Include failures and exclusions, and distinguish generated, written and heard
  audio. Describe whether each stage is real, simulated or mocked.
- Link a reproducible command and durable non-sensitive evidence where possible.
- Make the decision explicit: adopted, opt-in, rejected, or inconclusive.
  Never publish credentials, raw private audio or personal session logs.
