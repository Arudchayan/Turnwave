# Experiment ledger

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
