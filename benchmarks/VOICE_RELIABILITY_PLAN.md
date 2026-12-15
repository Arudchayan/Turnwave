# Turnwave voice reliability research plan

**Decision: keep the stock prompt and start with a local failure-attribution
study.** The intervention to beat is simple: preserve the correct facts,
updates, quantities and constraints all the way to the listener. Only then
optimize how quickly or elegantly Turnwave says them.

## 1. What the pilot actually tells us

- The spoken-style prompt cut visible tokens on quick and follow-up cases from
  354 to 316 (10.7%; paired 95% interval −15.0% to 32.6%), below the
  preregistered 20% gate. All 80 scored responses contained decoded audio.
- In assistant-only blinded grading, stock passed 22/40, spoken style
  passed 20/40, and both missed 15 of the same 40 cases. Arithmetic, changed
  facts and constraints are worth investigating. The shared misses are not
  proof of a common mechanism.
- The pilot replayed earlier turns inside a labelled user message. It did
  not compare genuine session history with flattened history, verify facts
  heard in the audio, or estimate live microphone or laptop performance.

The 40 original cases are retired from intervention development. Counts above
come from the [experiment ledger](../EXPERIMENTS.md) and the local score.

## 2. Experiment A: local failure attribution

**Fixture.** Freeze four unscored bring-up cases, then 24 new diagnostic cases:
six each for exact arithmetic/units, state revisions, multi-part constraints,
and straightforward controls. Split each category into three two-case
families. Change one quantity, entity or condition and require the answer to
change; for controls, change an irrelevant detail and require it to stay the
same. Use no prior pilot cases or paraphrases. Store a reference
transcript, expected facts, prohibited contradictions, and deterministic
answer normalization where possible. Preserve case and pair IDs. For audio
input, start with clean private human recordings of the same wording, prepared
before the run; synthetic or direct file replay is admissible only as a
clearly labelled harness or controlled-input condition. Keep recordings and
raw traces local. Natural microphone, noise and interruption are separate tests.
[CheckList](https://aclanthology.org/2020.acl-main.442/) motivates this
capability-by-perturbation design. These authored cases diagnose selected
behaviors rather than estimating aggregate real-world accuracy.

**Collecting the human recordings.** On the Windows host, open the local recorder:

```powershell
python -m benchmarks.voice_reliability_record `
  --out outputs/maintenance/voice-reliability/experiment-a-human-reads
```

The window shows the 24 primary prompts without answer keys. Read the
displayed words as written, including any prior facts, and do not answer the
question. Start and stop each take explicitly; play it back, redo it, or
save it after checking the wording. `Q` pauses and keeps earlier saves.
Rerun the same command with the same microphone to resume. The recorder
saves only accepted 16 kHz mono PCM16 clips to the ignored local folder and
records their hashes. A check with one speaker's recorded reads does not
establish robustness to different speakers or live microphones.

**Three routes on one pinned baseline.**

1. **Typed → text only:** supply the exact reference text and collect text.
   This is a language-path control, not a full-precision model oracle. If
   the endpoint or template must change, label the contrast a route
   comparison and log those changes.
2. **Typed → interleaved:** supply the same typed text and capture emitted
   text, decoded PCM, and completion events.
3. **Recorded speech → interleaved:** supply the exact same wording as audio
   through the same realtime route. Score its emitted text and decoded PCM
   separately. This can implicate the input route when the typed arm passes,
   but cannot by itself distinguish segmentation, encoder and projector.

If an input effect appears, add **recorded speech → text only** on a
preregistered follow-up subset, but only if the pinned stack can genuinely
support it without changing the relevant template or checkpoint. This fourth
cell tests whether the speech-input effect survives with interleaving
disabled. An unsupported cell stays unsupported. A true four-cell design can
estimate an input × output-mode interaction; the three-route screen cannot.

**What the code already supports.** The [pilot runner](../scripts/spoken_style_pilot.py#L133)
gives a live-verified typed-interleaved path. The same
[`RealtimeClient`](../src/realtime_client.py#L405) serializes a recorded WAV
to 16 kHz mono PCM with a separate buffer commit; the wire path is tested,
but the pilot did not use it. `RealtimeClient` always asks for interleaved
output. [`LFM3Client.text_only`](../src/lfm3_client.py#L417) is a tested
**WebSocket** option on a different client, not proof that the pinned server
offers equivalent HTTP text chat or that only output mode differs between the
clients. Prefer one research adapter with common message framing and record
the server's effective modes. If forced to use different clients or an HTTP
control, report the contrast as a bundled route change.

Use a fresh session per independent case. For the first sweep, keep the
history representation fixed across matched arms wherever the APIs permit
it. Compare role-delimited history versus a labelled block separately on
state-revision cases only, if both can carry the same words, order and
assistant context. An unverified role or context replay path is an engineering
question, not a valid causal comparison. A persistent socket supports
server-side dialogue as generated, but the repo has no verified API for
injecting exact prior assistant messages into this local LFM3 route.

**Design and stopping.** Run four bring-up cases across three routes,
twice (24 requests, zero scored), then 24 cases × three routes (72 scored
requests) plus a second pass on four cases selected before seeing any results
(12 repeat requests for stability only). Use seed 42 for the blocked order;
balance all six route orders within each six-case category. This is distinct
from the actual server seed. Make one route and one case the atomic checkpoint.
Do a separate cold-start measurement. Check durations and VRAM after bring-up,
and commit the local run cap before scoring; reserve a separate session for
thermal soak. Abort bring-up on bad provenance, invalid capture, client/server
failure, or evidence-write failure. During scored work, retain isolated
generation and missing-audio failures as failures and preserve partial output
at the cap or on three consecutive generation failures. Invalid instrumentation
stops the session immediately. Never replace a failure with a retry.

**Compute budget.** Everything in Experiment A is on the laptop, with one
server and no concurrent inference. Estimate the 84 scored/repeat requests
from the per-route warm bring-up timings: 28 requests per route, plus launch,
cooldown and evidence-writing time. Use the measured warm maximum per route
as the scheduling input rather than the Colab mean. The old laptop capture
took 1,427 seconds for 20 requests under load; treating that rate as a
stress scenario gives about 100 minutes for 84 requests, before overhead.
It is not a forecast for this route mix. If needed, pre-partition into
balanced blocks of whole cases with launch/session IDs; do not shard by arm.

**Record separately.**

- Required facts and contradictions in emitted text; pass only if the full
  answer is present and correct.
- Required facts in independently transcribed decoded audio. A blind listener
  checks fact-bearing disagreements and missing or ambiguous phrases. ASR can
  propose transcripts; it cannot decide whether digits or negations matched.
- Operational failures, PCM presence, time to first audio, generation wall
  time, real-time factor, and hardware state. Each has its own denominator.
  Missing audio fails the listener-facing endpoint; first-audio latency,
  audio quality and real-time factor stay unmeasured for that output.
  Retain its request wall time. Measure first audio from the committed
  turn to the first decoded frame in the harness; measure first audible
  playback separately using loopback or external capture in a later study.
  [`Player` write telemetry](../src/audio_io.py#L512) does not establish
  audibility. A short recording, truncated answer, and short decode time are
  different observations.
- Live `-m` plus `/v1/models` and `/props`; artifact, projector, prompts and
  fixture hashes; actual server seed, order seed, generation cap, templates,
  hardware/load and thermal settings, and Git revision/dirty state. Record
  per-stream sampling settings when exposed; distinguish unavailable values
  from proved greedy speech decoding.

Publish paired case counts and exact examples, including negative results.
Separate deterministic scoring from blinded review; adjudicate ambiguities
before revealing route labels. Report paired uncertainty by resampling
case families (keep minimal pairs and repeated trials together); repeats
estimate instability, never inflate sample size. Treat the small diagnostic
as directional evidence; a null does not establish equivalence.
[Koehn's paired bootstrap](https://aclanthology.org/W04-3250/) supplies the
paired-resampling precedent; the resampling unit here is the case family,
not the individual turn or sentence.

**Voice evidence behind the design.** The
[LFM3-Omni model card](https://huggingface.co/LiquidAI/LFM3-Omni-2B)
describes distinct output modes and text/audio sampling in its reference
stack; it does not establish which options the pinned GGUF server honors.
[VoiceBench](https://arxiv.org/abs/2410.17196) motivates checking speech
inputs against written controls, but evaluates text replies and relies heavily
on synthetic speech. [TELEVAL](https://arxiv.org/abs/2507.18061) motivates
checking both outputs; its Mandarin evaluation and ASR-based consistency
score do not validate English audio or isolated digits and negations.
[SLUE Phase-2](https://arxiv.org/abs/2212.10525) motivates clean-transcript
controls in cascaded spoken QA. None locates Turnwave's failures.
[Lost in Multi-Turn Conversation](https://arxiv.org/abs/2505.06120) motivates
repeats and a history-format control; its text-only results do not show that
flattening Turnwave's context is harmful.

Use a short error codebook: **wrong value/unit**, **stale state**,
**missing required fact**, **contradiction**, **capture/completion failure**,
and **unclear audible realization**. Multiple labels can apply, but a
reply counts once in case-level accuracy. Keep correct-but-verbose answers
adequate. Classify where the defect appears only after labels are locked:
text may contain a different error than audio, and both can be wrong.

## 3. Route the findings to one intervention

- **Both typed routes miss the same fact:** test a pure reference calculator
  or explicit state in an offline harness. If an oracle fact rescues the
  answer, the ceiling is useful; then measure real extraction and routing
  separately. If the model still contradicts the oracle fact, test a
  deterministic rendering baseline before blaming routing.
- **Typed realtime passes; recorded speech fails:** verify input frames and
  turn boundaries. Compare aligned reference transcript replay and a local
  ASR→text control on the identical recording. If clean transcript replay
  does not rescue it, the input route alone is not a sufficient explanation.
- **Emitted text is right; audible facts differ or disappear:** verify PCM
  and the listener verdict first. Compare against speaking the same correct
  text through a local TTS control, measuring latency and interruptions
  separately. This can identify a delivery bottleneck without claiming an
  exact failure inside the joint decoder.
- **The latest revision is lost:** run an oracle-state ablation versus the
  equivalent text history. A stale-value regression or no oracle benefit
  kills this branch. If the oracle helps, compare rule-based and learned
  extraction before discussing training.
- **Results depend on run order or repeat:** measure session reset, server
  seed and thermal drift first. Do not nominate an intervention until the
  effect exceeds repeat noise and passes a second local session. Report
  within-case verdict flips separately for fresh sessions and fresh server
  processes. If four repeated cases are inconclusive, expand only a
  prespecified subset; no repeated call becomes a new independent case.

## 4. The ambitious bet: a compact predictive state

Treat turn state as a testable intermediate representation: current entities,
values and units, explicit revisions, required constraints, and unknowns.
Predict the next state from the previous state plus the user's turn; score
the resulting state before generation. The test is intervention: change one
fact or correction, require only the dependent state and answer to change,
and check that unrelated facts survive. Use a gold-state baseline, a
deterministic updater first, and a frozen-backbone learned updater only if
the deterministic baseline runs out of coverage.

The spoken model remains the verbalizer in one comparison. In another,
render exact tool facts directly and send them to local TTS. Measure factual
retention, how often the system routes ordinary speech unnecessarily, and
time to an intelligible answer. If a supplied gold state cannot improve
answers reliably, stop before building a state extractor or training a
larger representation. If the small updater works, compare it to simply
providing the latest correctly formatted turns at the same context budget.
This is a narrow state-transition hypothesis, not evidence for a general
world model or a reason to replace the speech model.

For the state experiment, add an **intentionally stale-state** negative
control. Supply the old value, then a clear correction in the latest turn.
A system that parrots the snapshot can look good with gold state and still
fail live conversations. Compare gold state, stale state, matched history
and no extra state on development cases only. Score update validity,
preservation of unrelated fields, and final audible facts independently.

**Smallest prototypes if the relevant branch survives:**

- **Arithmetic:** feed oracle-parsed operands to a fixed-schema decimal
  calculator, then compare a real extractor to the oracle. Compare tool and
  no-tool with the same transcript and output path; do not credit the
  calculator for gains from switching to ASR → text → TTS. Score the routing
  decision, exact arguments (including units), exact result, and what was
  spoken. Keep non-arithmetic cases to expose false triggers. [PAL](https://arxiv.org/abs/2211.10435)
  supports separating decomposition from computation in text; it does not
  validate spoken routing. [BFCL Audio](https://proceedings.mlr.press/v306/mao26b.html)
  motivates separate argument scoring under disfluency and homophones.
- **Corrections and retention:** version state by turn and explicitly
  invalidate dependent values when inputs change. Cap the initial gold-state
  block at 128 tokens, compare against an equal-budget recap, and keep the
  existing 1,280-token context and eight-turn rollover. Run a small
  follow-up across natural and forced resets only after same-window cases
  isolate the effect. Log the first bad transition even if the final answer
  recovers. [AudioAgentBench](https://arxiv.org/abs/2612.04598) motivates
  turn-level tracing; its hosted-agent results do not validate a local ledger.
  [MemoChat](https://arxiv.org/abs/2308.08239) makes structured memory a
  reasonable comparison, but does not show that this model should learn it.
- **Constraints:** check only constraints with a trustworthy verifier.
  Compare register only, verifier-gated single retry, and a matched
  unconditional retry, including non-trigger controls and latency from the
  original turn. If a buffered retry misses the voice budget, drop it.
  [IFBench](https://proceedings.neurips.cc/paper_files/paper/2025/hash/46499a0622ecf568b72d17b61e45dbd5-Abstract-Datasets_and_Benchmarks_Track.html)
  motivates holding out constraint families and combinations, not just using
  novel wording for familiar rules.

## 5. Confirm a single winner before tuning

Use a **new, locked 48-case holdout** (12 per category) after selecting one
candidate on development data; untouched wording, quantities, speakers where
practical, and event templates. Lock the manifest and access before candidate
development; check near duplicates across splits. This addresses leakage
into local development, not the unknowable contents of pretraining (see
[Sainz et al. on evaluation contamination](https://aclanthology.org/2023.findings-emnlp.722/)).
Compare baseline and candidate in paired,
counterbalanced requests. Before opening that holdout, register exact caps
after measuring laptop noise; starting gates are:

- **Primary:** at least eight net additional listener-correct cases out of
  48, with a paired 95% interval excluding zero. Count missing audio as
  incorrect; report wins, losses, and per-category counts. Eight cases is a
  practical minimum, not a guarantee of statistical power. For example,
  under an exact two-sided paired sign test on independent cases, 10 wins
  versus two losses gives p≈0.039; 12 versus four gives p≈0.077 despite
  identical net gain. Register the interval method, resampling unit and
  sensitivity analysis before running. Template families reduce effective
  sample size.
- **Guardrails:** no more missing-audio/transport failures than baseline, at
  most one net loss across each of the straightforward-control and
  detail/constraint categories, and no confirmed wrong-unit or stale-value
  regression on designated critical cases. Mean blinded readability cannot
  fall. Use independent listeners for disputed spoken facts.
- **Laptop budget:** no OOM, matched warmed power/device conditions,
  and p95 time to first audio within both +15% and +200 ms of baseline.
  Use repeated sessions or label p95 exploratory if samples are insufficient;
  publish first-audio latency and playback underruns separately. Require a
  follow-up warm soak and a real microphone pass before changing defaults.

If gains are smaller or uncertain, hold and report the negative result.
Expand with a newly locked set only when needed, without reselecting the
winner against the old holdout. Consider a small supervised LoRA only if
attribution points to a repeatable backbone limitation, the cheaper controls
fail, and the repository's Phase 2/4 decision gates permit it. Train on
separately authored state/answer examples and compare base, best no-training
alternative and adapter with matched serving. To attribute a gain to the
targeted data, compare against an approved generic-dialogue adapter with
matched rank, examples, seed and compute; if that control cannot be run,
limit the claim to the tested comparison. Require the repository's
multimodal tensor and codec audit, matched quantization and fresh holdout.
There is no remote-training approval bundled with this plan.

Once a candidate passes correctness and voice reliability, optimize
**time to first correct, intelligible answer** and **spoken duration** on
adequate cases, alongside complete-case accuracy. Cap hits, retries,
clarification turns and fallback rates stay visible. An assistant that
answers quickly but needs a correction has not necessarily saved user time.

## 6. Order of work

1. **Offline contract:** verify the three route contracts, fixtures,
   checkpointing, deterministic answer rubric, and explicit audio event
   capture using fixtures and fakes. Use a fake missing-audio completion,
   disconnect, rejected media format, and corrected fact to prove the
   harness distinguishes failure types. Specify the evidence-only file set and
   exact acceptance command before implementation.
2. **Local bring-up:** pin the live model and measure the small launch,
   audio and cleanup pilot. Establish realistic run and thermal budgets.
3. **Local diagnostic:** execute Experiment A, record the JSON, executed
   notebook and ledger evidence, then nominate one intervention.
4. **Confirm:** preregister the selected intervention and gates before the
   fresh holdout. Test only in the research harness while `src/` is frozen.
   The [research roadmap](../docs/RESEARCH_ROADMAP.md) still controls the
   existing Phase 0 exit, Phase 2 comparisons and Phase 4 decisions.

### First task card: VR-00 — freeze the offline contract

- **Tier:** orchestrator. **Goal:** prove that the fixture, route semantics,
  scorer and evidence formats are testable without weights or live inference.
- **Read first:** this plan, the [prompt pilot](SPOKEN_STYLE_PILOT.md), and its
  runner and evidence helper. **May modify in implementation:** proposed
  `benchmarks/voice_reliability.py`,
  `benchmarks/datasets/turnwave_voice_reliability_dev_v1.json`, and
  `tests/test_voice_reliability.py`.
- **Specification:** dry run validates the four unscored and 24 development
  cases, IDs, minimal-pair families, three route contracts and request order.
  Fake stage results exercise a correct value, wrong unit, overwritten fact,
  text-only success, valid interleaved completion with missing audio,
  rejected WAV, transport disconnect, and interrupted run recovered from a
  checkpoint. Reject unsupported role replay instead of silently changing the
  history mode. Freeze the input hash before any live runs.
- **Evidence contract:** an atomic `run.json` checkpoint per request, ordered
  timestamped `events/<request_id>.jsonl`, optional decoded
  `audio/<request_id>.f32` with declared sample format/rate, and a
  `manifest.json` listing bytes and SHA-256 for each member. Keep raw and
  normalized reply text distinct. Raw event evidence and audio are private.
  Record known failure categories and never retry a scored request. Use
  existing provenance and live-server validators; add the missing launch and
  hardware fields in the harness rather than editing `src/`.
- **Acceptance:** `python -m pytest -q tests/test_voice_reliability.py`
  passes offline; `python -m benchmarks.voice_reliability --dry-run`
  reports 24 bring-up, 72 primary, and 12 repeat requests with balanced
  order and no network; the publication check passes.
- **Status:** offline contract implemented. The frozen fixture SHA-256 is
  `88e904cd3d89548c1021ecf79440528eaa606347a854de3a30acac95657301fd`;
  the planned request document SHA-256 (excluding its own hash field) is
  `2cbbeb52e832cc76d0bfccc1b756918366bc5f1ead8c6353d38a88b1a9cd4369`.
  The offline recorder accepts declared 16 kHz, mono PCM16 recordings and
  stores decoded output as 24 kHz mono float32. It scores independently
  labelled required facts, not free-form semantic adequacy. The dry-run JSON
  contains the expected answers; do not send it to the model or the blinded
  listener.
- **Before local bring-up:** wire and verify the pinned live routes, including
  actual output mode, common framing where supported, and route-specific
  provenance. Prepare the private recordings, set a wall-time cap, and
  record the exact launch and capture commands. The offline contract remains
  separate from the live entry point below.

### Local wiring check

Use the server-only product launcher on a free loopback port (8091 for this
check) with the standard Q4_K_M. From the repository root in Ubuntu WSL:

```bash
LOCALVOICE_LFM3_PORT=8091 LOCALVOICE_LFM3_VARIANT=standard \
  timeout --kill-after=5s 900s bash scripts/start_lfm3_product.sh
```

On the Windows host, the same check uses one fresh realtime connection per
request. Supply `bring-01.wav` through `bring-04.wav` in the recordings
folder, preserving the fixture wording in 16 kHz mono PCM16. The local
protocol check may use synthesized fixtures labelled `synthetic`; that
route does not stand in for the scored human-recorded or live-mic arms.

```powershell
python -m benchmarks.voice_reliability_bringup `
  --model models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf `
  --projector models/LFM3-Omni-2B-GGUF/mmproj-LFM3-Omni-2B-Q4_K_M.gguf `
  --runner models/runner/llama-b12032-cuda/files/llama-b12032/llama-server `
  --recordings $recordings --audio-source synthetic --out $evidence
```

If nested WSL invocations are unreliable, collect a fresh identity
from inside Ubuntu once the server is healthy, using
`python3 -m benchmarks.voice_reliability_identity` with the same URL,
model, projector and runner arguments and `--out` on a mounted drive.
Pass that file to the Windows collector with `--server-identity`.
The collector still checks the live loopback `/props` and `/v1/models`
against that snapshot before sending the first request.

Allow up to three minutes for cold launch, then up to 12 minutes for
provenance and the 24 unscored requests, with at most two minutes per
request. Stop on the first failed route, retain the checkpoints, and stop
the owned server. If the harness itself is interrupted, `--resume` with the
same evidence directory verifies live artifacts and launch settings, then
skips both finished requests and the interrupted attempt. It does not resume
a failed route or turn an interrupted request into a pass. Acknowledged
modalities and actually observed audio are separate
measurements: an acknowledged mismatch fails immediately, and the text-only
route also fails if it receives audio. No `src/` changes or remote compute
are needed.

### Synthetic diagnostic screen

Before judging any replies, run the same 72 primary and 12 repeat requests
using one fixed Windows SAPI voice (Microsoft David Desktop) as the
speech-input condition. The two typed routes use the identical reference
words, including labelled prior facts in applicable cases. Each input WAV is
validated and hashed before inference. Retain isolated failures, with a stop
after three consecutive request failures or the 12-minute collector cap.
The launch is separate and requires the same pinned product settings and
at least 12 GiB of starting Windows commit headroom. The collector uses
`--phase synthetic-screen --audio-source synthetic`; put its output in a
new private directory. Grade independently reviewed emitted text and
audible content separately, and keep repeats out of the primary arm counts.

Nine private human reads were saved before the synthetic screen: six
arithmetic and three state cases. Keep them separate for a paired
human-versus-synthetic check on matching cases. Flag the 0.62-second
`arith-01` read as incomplete before outcome review. Check wording on the
remaining takes before using them, with an additional audibility check on
`state-02` because little of its waveform exceeded the same simple
amplitude screen. The screen does not establish which words were spoken.
This convenience subset is not balanced
across categories and does not replace the microphone or speaker-robustness
study.

**Before unblinding:** give text and audio reviewers different shuffled IDs.
The text packet contains only visible replies and their fact rubrics. The
audio packet contains only decoded speech and its rubric, with no emitted
text, route label, timing, or ASR transcript. Freeze verdicts before opening
the key. Judge normalized slot values and contradictions separately.
Unclear audio is not correct; an ASR transcript, if available, is a screen,
not an audible verdict. Report listener correctness over all planned voice
requests (missing audio fails this endpoint), conditional audible accuracy
over successfully decoded and reviewed replies, and the count of unreviewed
replies separately. An unassessed reply remains unassessed. Never count
the repeats or test fakes as independent primary evidence.

Export the private packets only after the complete capture verifies:

```powershell
$root = 'outputs/maintenance/voice-reliability'
python -m benchmarks.voice_reliability_review `
  --run-dir "$root/experiment-a-synthetic-screen" `
  --review-dir "$root/experiment-a-review" `
  --key "$root/experiment-a-review-key.json"
```

Open only the packet for your review type. The separate key contains
route identities and must stay unopened until verdicts are frozen.

For audio-only review, make a standalone listening page. It verifies the
original manifest and copies only the blind audio and its rubric to a new
private directory:

```powershell
python -m benchmarks.voice_reliability_listen `
  --packet "$root/experiment-a-review" --out "$root/experiment-a-listening"
```

Open `index.html`, save each clip's judgments, and download the final
verdicts after the last clip. Keep the downloaded file private.

If automated transcription is added, run it **after** stopping inference
and on CPU. The repository's documented
[`faster-whisper-small` int8 path](../docs/EVALUATION.md#voice-recognition-investigation)
is the control; its clean human-speech benchmark does not validate decoded
Turnwave speech. Verify the local weights and the runtime dependency pin
before calling the control reproduced. A genuinely different model-family
challenger is [Parakeet TDT v2 int8 through sherpa-onnx](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo/parakeet-tdt-0.6b-v2.html).
The [model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) reports
results on other hardware; CPU use and critical-fact error here remain
unmeasured. [whisper.cpp](https://github.com/ggml-org/whisper.cpp) is an
engine comparison within Whisper rather than independent model agreement.
Start with a small blind listening calibration, then compare transcribers
on identical audio with a frozen normalization for digits, units and
negations. Select by adjudicated critical-fact error, RAM and CPU cost,
not corpus WER alone. Until a transcription tool is locally verified,
the blind listener packet is sufficient and no audible score is inferred.

Planning adds no measurements and does not authorize a local launch,
product changes, training or remote compute.
