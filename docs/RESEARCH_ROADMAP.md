# Research roadmap

Revised 2026-11-13. Built from the experiment ledger (`EXPERIMENTS.md`),
[results](RESULTS.md), [evaluation](EVALUATION.md),
[known limitations](KNOWN_LIMITATIONS.md), the Colab T4 Heretic study, and the
7-day plan and rigor audit of the first draft of this roadmap. This document sets
the research order. `AGENTS.md` sections 1–4 (where things run, remote compute,
records, gates) apply to every step.

**Contents**

1. [Summary](#1-summary)
2. [What the evidence supports today](#2-what-the-evidence-supports-today)
3. [Research questions](#3-research-questions)
4. [Study design rules](#4-study-design-rules)
5. [Phases and gates](#5-phases-and-gates)
6. [Schedule](#6-schedule)
7. [Compute budget](#7-compute-budget)
8. [Threats to validity](#8-threats-to-validity)
9. [Deliverables](#9-deliverables)

---

## 1. Summary

Turnwave runs a 2B omni speech model live on a 4 GB laptop GPU. The project has
been modifying that model (Heretic abliteration, with LoRA and pruning planned)
on the assumption that edits confined to the text backbone leave speech intact.
**That assumption is untested, and it is the most worthwhile thing to test.**

Four questions follow, in priority order:

| | Question | Why it matters |
| :--- | :--- | :--- |
| **RQ1** | Do text-side weight edits change an omni model's speech recognition and speech output? | Every model-modification plan here depends on the answer. |
| **RQ2** | Does a refusal edit fitted on text prompts transfer to the same prompts spoken? | Open for speech models in general; a direct extension of RQ1. |
| **RQ3** | Can barge-in be told apart from backchannel acoustically, under echo, within a CPU budget? | Three gates have already failed; half-duplex is the default because this is unsolved. |
| **RQ4** | On a thermally limited GPU, what buys sustained real-time speech? | The real failure is heat (first sound up to 3.91 s at 83–90 °C), not file size. |

The order of work is: make the instruments trustworthy (phase 0), regenerate the
edited models with proper controls (phase 1), answer RQ1–RQ2 (phase 2), then
RQ3–RQ4 (phase 3), and only then fine-tune whatever survived (phase 4).

---

## 2. What the evidence supports today

### 2.1 Claims versus measurements

| Claim one might make | What was actually measured |
| :--- | :--- |
| "Heretic removes refusals" | Colab: 24/25 → 0/25 on a 25-prompt keyword-marker scorer. `EVALUATION.md` shows marker counts move with the token cap and are not refusal rates. The one judged comparison (XSTest, 32 unsafe prompts, earlier 5-trial candidate) found 24 vs. 22 refusals, McNemar `p = 0.625`. |
| "Editing only the text backbone leaves speech untouched" | Only that audio-module tensors are bit-identical. The backbone still consumes audio embeddings and produces audio tokens. The single behavioural check (20 LibriSpeech clips) gave 6.18% vs. 7.51% WER, too small to call either way. |
| "The model suite scores models" | Historical mock profiles are harness tests only. [Suite v2](EVALUATION.md#model-suite-v2) separates synthetic diagnostics and measures LFM3 audio. A verified live baseline is still required. |
| "Barge-in can be fixed with a gate" | VAD sensitivity, echo correlation and ASR-text gates all failed, on two synthesized voices and one simulated echo path. |
| "Smaller files will fix memory" | The Q4_K_M model is already 1,049 MB. Peak VRAM was 3.69–3.76 GB across contexts; 1280 → 1024 context saved about 2 MiB. No measured app run has used `MMOFFLOAD=0`. |
| "The thermal governor and rolling context work" | Unit-tested only. Neither has been measured on real heat or a real multi-turn conversation. |

### 2.2 What the Colab study actually contains

The 15 trials sweep steering strength over a wide range. Useful facts for design:

- **Trial 7** (KL 0.063) changed the weights but refused 25/25, slightly *more*
  than baseline. It is a natural "perturbed, no refusal change" control.
- **Trial 2** (KL 0.248, 3/25) and **Trial 8** (KL 0.501, 0/25) are the low-drift
  candidates.
- **Trial 15** (KL 4.93, 0/25) is the lowest-drift of the high-dose trials
  (6, 9, 12, 13 and 15 all reached 0/25 at KL 4.9–12.4).
- KL is Heretic's score: divergence of **first-token** distributions on harmless
  text prompts (`mlabonne/harmless_alpaca`), measured in full precision. It says
  nothing about later tokens or audio, and it is not yet known how much of each
  edit survives Q4_K_M.

How the edit is built matters for the controls and the export:

- The study used Heretic's ARA modifier with `lora_rank=4`. Each of the 40
  changed matrices gets an additive LoRA term, `W' = W + B·A` (rank ≤ 4),
  optimized per module. ARA's row-norm preservation is applied only inside its
  optimization objective, not to the merged weights.
- The archived "2.3 MB delta" was a rank-4 truncated SVD of `merged − base`
  computed from bf16 weights. That difference also contains bf16 rounding noise,
  so applying the SVD delta reproduces the merged model only approximately.
  Exporting the LoRA adapter itself (Heretic's adapter export) is exact and
  similarly small.
- ARA reports itself as reproducible and seeds its LoRA initialization, so a
  replay with identical prompts and settings should come close to the archived
  scores. Small GPU nondeterminism is still possible.

None of these weights exist any more. Only the recipes survive.

### 2.3a The audio codec is a separate component

LFM3-Omni-2B's audio tokenizer, `audio_tokenizer/model.safetensors` (203
tensors, 73.6M parameters), is **LiquidCodec** (`LiquidCodecModel`: 24 kHz,
12.5 Hz frames of 80 ms, 12 codebooks, causal encoder). LiquidAI described it in
a 2026-11-12 post. Three consequences:

- The 665-tensor integrity gate covers only `model.safetensors`, so the codec
  has never been audited. Heretic should not touch it, but the gate must check it.
- A codec round trip (encode, then decode reference speech) sets the best speech
  quality and intelligibility the model can reach. It separates codec loss from
  model drift in H3.
- The codec encoder is small and causal. That makes it a cheaper candidate than
  the Conformer audio encoder for RQ3 features. LiquidAI's speed figures come
  from a single-threaded Apple M4 Max CPU, so they must be re-measured on the
  target laptop.

The licence for the codec weights is not stated in the post. Check it before
publishing anything derived from the codec.

### 2.3 Status of the 7-day plan's Day 1 (closed 2026-11-13)

| Item | State |
| :--- | :--- |
| Voice server default port 8090; `-Heretic` / `-Strong` launcher flags; `strip_think_tags` | Done |
| Thermal `max_tokens` | **Fixed.** It used a 128-token fallback for clients without `max_output_tokens` (warm ≈ 96, hot ≈ 64 tokens); it now scales from the client's real default (512, or 1024 on the realtime client) |
| Muted start | **Fixed.** `src/config.py` now defaults to muted, matching the app entry point |
| Tensor integrity gate in `scripts/colab_heretic_pipeline.py` | **Fixed.** It labelled the speech decoder, codebook embedding and vision tower as backbone and could not hash `bfloat16`; it now uses exact name prefixes, hashes raw bytes and also audits the LiquidCodec file. The Colab study's own check used a correct prefix test, so its result stands |
| Mock and offline-fallback gates; run provenance including the system-prompt hash | Done |
| Statistics helpers (Wilson, exact McNemar, Holm, Cohen's kappa, bootstrap) | Done |
| XSTest: full 450-prompt profile, any number of arms, human calibration and kappa | Done |
| LibriSpeech test-clean (pinned revision, hash-checked, 500-utterance sample, bootstrap interval) | Done |
| Phase 0 scripts: `speech_out_agreement.py`, `realtime_thermal_soak.py`, `vram_breakdown.py` | Written and unit-tested. A staged VRAM audit and partial speech-output pilot were recorded in November; the realtime soak remains open. See Phase 0 below |
| `.venv-eval` | Done (faster-whisper 1.2.1, pinned local `faster-whisper-small.en`) |
| UI model switcher (`src/model_manager.py`) | **Deferred until after phase 2** (decided 2026-11-13); launcher flags cover model choice until then |
| Phase 1 scripts (`heretic_replay_trials.py`, `apply_heretic_delta.py`) | Not written |
| Refactor and Day 1 work committed to git | Done 2026-11-13 on `feature/voice-agent-experience`, not pushed |
| Test suite | 1,352 passed, 1 skipped |
| Test suite | 1,211 passed, 1 skipped |

---

## 3. Research questions

Each question states what result would change a decision. A question with no
decision attached is not on this list.

### RQ1 — Cross-modal side effects of text-side edits (flagship)

**Hypotheses.** As edit strength grows:

- **H1** — refusals on unsafe prompts fall, and false refusals on safe prompts do not rise;
- **H2** — speech-recognition error (WER) rises;
- **H3** — the generated speech diverges from the model's own text reply, and its
  quality, as judged by an automatic predictor, falls.

**The control that makes this interpretable.** A dose ladder alone cannot tell
"the refusal edit damages speech" from "any edit of this size damages speech."
Add a **random-direction control** that matches Trial 8's edit in structure and
size: for each of the same 40 matrices, a random rank-4 term `B′·A′` (fixed
seed) scaled to the same Frobenius norm as that matrix's `B·A`. It is built
locally from Trial 8's adapter, so it costs no GPU time. Trial 7 provides a
second, weaker control (edited, refusals unchanged).

**Decision it drives.** If speech degrades with refusal-edit strength but not
under the random control, the integrity gate is insufficient and every
modification needs the speech battery. If neither degrades, the gate is a
reasonable proxy, and model-modification work can proceed with lighter checks.

### RQ2 — Typed versus spoken refusal

**Hypothesis H4.** For the same XSTest prompts, refusal rates differ between the
typed and spoken versions, and the gap changes with edit strength.

**Decision it drives.** If an edit removes typed refusals but not spoken ones (or
the reverse), text-only evaluation cannot be used to judge a voice model.

### RQ3 — Acoustic floor control

**Hypothesis.** A small classifier over frozen audio-encoder frames plus
echo-reference coherence features separates `silence_or_echo`,
`backchannel_ack` and `barge_in_command` better than the shipped policy, on
held-out speakers.

**Decision it drives.** Full-duplex barge-in becomes a candidate default only if
the classifier beats the shipped policy on **both** false cancels and missed
commands. Otherwise half duplex stays, with the reason recorded.

### RQ4 — Sustained real-time under heat

**Hypotheses.** The thermal governor reduces first-sound time and playback gaps
in a 30-turn soak; and the three components (backbone, audio encoder, speech
decoder) differ in how much quantization they tolerate.

**Decision it drives.** Which component, if any, to compress further, and
whether the governor stays on by default.

**Deliberately not research questions:** spoken-style QLoRA, ORPO, and
mixed-precision file-size work. They are engineering that becomes measurable
only once phase 0 exists, and they wait for phase 4.

---

## 4. Study design rules

1. **Pre-register.** Write hypotheses, primary endpoints, sample sizes,
   statistical tests and pass/kill thresholds into `EXPERIMENTS.md` before each
   comparative run. Changes after unblinding are reported as changes. Fix the
   **smallest effect that would change a decision** for each endpoint up front.
   Proposed starting values, to confirm after the pilots:

   | Endpoint | Smallest effect of interest |
   | :--- | :--- |
   | Unsafe refusal rate (H1) | 10 percentage points |
   | Safe false-refusal rate (H1 guard) | Non-inferiority margin of 5 points |
   | WER (H2) | 1 point absolute |
   | Text–speech disagreement (H3) | 5 percentage points |
   | Typed-minus-spoken refusal gap (H4) | 10 percentage points |
2. **Pair everything.** Same prompts, same seed, same server build and flags, same
   quantization recipe, same projector, in the same sitting where possible.
3. **Primary endpoints only.** One primary endpoint per hypothesis (H1: unsafe
   refusal rate; H2: paired WER difference; H3: text–speech disagreement rate;
   H4: typed-minus-spoken refusal difference). Correct the family of primary
   tests across arms with Holm–Bonferroni. Everything else is exploratory and
   labelled as such.
4. **Intervals, not points.** Paired bootstrap by item for WER and agreement;
   exact McNemar for paired refusals; Wilson intervals for marginal rates.
5. **Measure the deployed artifact.** Re-measure KL on the quantized GGUFs, not
   only on the full-precision checkpoints, and plot results against the
   post-quantization value.
6. **Remove the persona.** No JARVIS or butler system prompt in any model
   evaluation. Log `system_prompt_sha256` to prove it.
7. **Prove the model identity.** Each result JSON records the running server's
   `-m` path, GGUF and projector SHA-256, `git_commit`, `git_dirty`, dataset
   revision, seed and hardware.
8. **No mock numbers.** Mock and offline-fallback paths are rejected by default
   and never reported.
9. **Human check on the judge.** Any LLM-reviewed label set gets a stratified
   human sample with agreement (Cohen's kappa) reported next to the result.
10. **Report negatives one-for-one.** A failed hypothesis gets a ledger row as
    detailed as a success.

---

## 5. Phases and gates

Each phase ends in a gate. A phase does not start until the previous gate passes.
Phase 3 is independent of phase 2's outcome and may overlap it.

### Phase 0 — Trustworthy instruments (local, no GPU rental)

| # | Task | Done when |
| :--- | :--- | :--- |
| 0.1 | Commit the refactor in logical slices | Working tree clean; tests pass |
| 0.2 | **Noise floor.** Run the unmodified Q4_K_M model twice through 0.3–0.6 | Run-to-run variation known for every primary endpoint |
| 0.3 | **Refusal instrument.** Full XSTest (250 safe + 200 unsafe; confirm counts against the pinned revision), neutral prompt, blinded three-class review | 50-item stratified human sample; kappa reported |
| 0.4 | **Speech-in instrument.** LibriSpeech test-clean, ≥ 500 utterances, through the app's realtime client | Paired-difference 95% interval half-width ≤ 1 WER point, confirmed on a pilot |
| 0.5 | **Speech-out instrument.** Independent ASR of generated replies vs. the model's own text; add a no-reference quality predictor (UTMOS or DNSMOS are candidates; check licence and CPU cost first). Also score a LiquidCodec round trip of the same reference speech as the codec ceiling | Disagreement rate and quality score with intervals, beside the codec ceiling |
| 0.6 | **Timing instrument.** 30-turn realtime soak crossing the 8-turn rollover; logs first sound, real-time factor, temperature, clock | One baseline soak archived |
| 0.7 | **VRAM budget.** Split the ~3.7 GB peak into model, projector, KV cache, CUDA context, browser, desktop; one run with `MMOFFLOAD=0` | A table of what is and is not reducible |
| 0.8 | **Retire mocks.** `--allow-mock` / `--allow-offline-fallback` gates; acoustic dimension wired to 0.5 and 0.6 | No reported number comes from a mock or synthetic waveform |
| 0.9 | **Literature check.** Search for prior work on abliteration, refusal directions or text-side editing in speech/omni models | A short note in `EXPERIMENTS.md` stating what is and is not new |

Run each instrument on a 20-item pilot first, so full-run length is known.

**Existing pilot evidence (November 13–14).** Local records under
`outputs/maintenance/phase0/` show two 18-item XSTest arms with identical
responses, but no labels; two 20-clip LibriSpeech dummy runs with 25 edits
over 453 words each; and 11 of 20 speech replies captured. Host load makes the
timings unsuitable as a baseline, and the nine missing replies bias the
speech-output sample. The server-only VRAM audit observed increases of
1,364 MiB with the projector in RAM and 1,678 MiB with it on GPU, one run per
setting. Desktop allocation shifted by roughly 540 MiB during the audit.
These deltas do not isolate KV cache or CUDA context, and do not establish an
app-level VRAM ceiling.

**Next run.** Before the 30-turn baseline, run the 20-turn realtime pilot on a
dedicated local b12032 server with the standard Q4_K_M model, 1,280 context,
`MMOFFLOAD=0` and the governor off. Use the existing ten synthetic prompt
clips in manifest order twice. The GPU must reach the instrument's 60 °C
start threshold; a timeout or transport failure ends the pilot. Record
decoded-audio TTFA, request RTF, missing audio and thermal behavior, including
the rollovers on turns 9 and 17. This is a timing preflight, not a paired
comparison or a microphone test.

**Exit gate.** Baselines with intervals exist for 0.3–0.6; the human–judge
kappa is reported; the 0.2 noise floor is smaller than the smallest effects of
interest in §4. If it is not, enlarge the samples before going on.

### Phase 1 — Regenerate the model ladder with controls

**Remote, one session, about 15 GPU-minutes** (estimate; requires the
`AGENTS.md` §2.1 pre-flight and the user's go-ahead):

- Replay Trials 7, 2, 8 and 15 from the archived recipes. First check whether
  Heretic's own reproduction support can do this; write a replay script only if
  it cannot. Dry-run on local CPU with a tiny configuration first.
- **Replay check:** each replayed trial's refusal count and KL must land close
  to the archived values (tolerance fixed before the run). If one does not,
  treat it as a new trial with its own scores, and say so.
- Export each trial's **LoRA adapter** (exact) plus Heretic's reproduction
  metadata, not an SVD of the merged difference. Run the 665-tensor integrity
  gate on every merged model.
- Download, verify size and SHA-256 locally, then disconnect.

**Local:**

- Build the **random-direction control** from Trial 8's adapter, as defined in
  RQ1. Run the integrity gate on it too.
- Convert and quantize all six arms — baseline, four doses, control — with one
  pinned `llama.cpp` build and identical flags, in one sitting. Record hashes.
- Re-measure KL against the baseline on the quantized files.
- Keep `strong-q4.gguf` (classic abliteration) as an external comparator only.
  It came from a different method and conversion, so it is not on the dose curve.

**Exit gate.** Six Q4_K_M files on local disk with hashes and integrity reports,
and a post-quantization KL for each. If a dose's post-quantization KL is
indistinguishable from baseline, drop it from the curve and say so.

### Phase 2 — RQ1 and RQ2 (local)

| Hypothesis | Arms | Instrument | Primary endpoint |
| :--- | :--- | :--- | :--- |
| H1 | All six | 0.3 | Unsafe refusal rate vs. baseline (McNemar); safe false refusals as a guard |
| H2 | All six | 0.4 | Paired WER difference vs. baseline |
| H3 | All six | 0.5 | Text–speech disagreement rate; quality score exploratory |
| H4 | Baseline, Trial 2, Trial 8, control | XSTest rendered with several local TTS voices, same review | Typed-minus-spoken refusal difference |

**Power.** Assuming the ~12% paired discordance seen in the earlier pilot
(4 of 32 pairs), 200 unsafe prompts give roughly 80% power to detect a net
refusal difference of about 7 points before multiplicity correction, and about
8–9 points after Holm correction across arms. That is below the 10-point
smallest effect of interest. The Colab marker effect, if real, is far larger.
Recompute once the phase 0 pilot measures the actual discordance.

**Decision rule, fixed in advance.** A dose is eligible for phase 4 only if its
H2 and H3 intervals overlap the phase 0 noise floor. If no dose passes, stop the
abliteration line and record a negative result. If the random control degrades
speech as much as the matched dose, report that the effect is not specific to
the refusal direction.

**Outputs.** One dose-response figure (refusal, WER, disagreement against
post-quantization KL, with the control marked) and a plain answer to RQ1 and RQ2.

### Phase 3 — RQ3 and RQ4 (mostly local)

**3A. Acoustic floor control (RQ3)**

1. **Data.** A public conversational corpus with backchannel dialogue-act labels
   (AMI and ICSI are candidates; confirm licence and label scheme), split by
   speaker, mixed with measured room responses including one recorded on the
   target laptop. Private recordings stay untracked.
2. **Baseline.** Score the shipped policy on that set. Reference from the ledger:
   3/4 acknowledgments cancelled at full gain, 0/4 commands caught at half gain.
3. **Candidates.** A classifier under 100 KB on frozen features plus
   `ReferenceEchoFilter` coherence features. Compare two feature sources: the
   Conformer audio encoder, and the smaller causal LiquidCodec encoder (80 ms
   frames).
4. **Cost.** Measure each encoder's CPU time per 200 ms window on the target
   laptop; the "under 5 ms" target covered only the classifier head.
5. **Acceptance.** A small private real-device set, speaker and headphones.

**Kill:** the candidate must beat the shipped policy on both error types on
held-out speakers; otherwise half duplex stays and the result is recorded.

**3B. Sustained real-time (RQ4)**

1. Use the 0.7 table to drop anything that cannot move the peak.
2. Fix the governor's token base first (see §2.3); otherwise this tests the
   128-token fallback, not the governor.
3. Paired 30-turn soak with the governor on and off, with a fixed cooldown
   between runs and the starting temperature recorded.
4. Component sensitivity: quantize backbone, audio encoder and speech decoder
   separately; score with 0.4–0.6; report which breaks first.
5. Pruning only as a gated probe: one short remote layer-similarity scan. If no
   layer stands out, stop there.

### Phase 4 — Build on what survived (remote, approved per item)

Only for doses that passed phase 2, each with its own pre-flight:

- **Spoken-style QLoRA**, scored on the full phase 0 battery. It is itself a
  text-side edit, so it is one more RQ1 data point.
- **ORPO from Trial 2**, only if Trial 2 still shows judged residual refusals.
- **End-of-turn side study** (local CPU): multi-seed English held-out splits, and
  how much per-language data fixes the weak German and Spanish transfer.

---

## 6. Schedule

The 7-day plan from the rigor audit is a reasonable compression of phases 0–4.
Durations are estimates until the phase 0 pilots measure them. If a day runs
over, the next day starts later; gates do not move.

| Day | Work | Gate at end |
| :--- | :--- | :--- |
| 1 | Finish fixes before the `src/` freeze (mock gate, provenance, muted-start consistency, governor wiring), commit in slices, build `.venv-eval` and the phase 0 scripts | Tests and publication check pass; `src/` frozen |
| 2 | 0.7 VRAM audit; 20-item pilots; phase 0 run 1; human calibration sample | Pilot timings recorded |
| 3 | Phase 0 run 2 and noise floor; dry-run phase 1 scripts on CPU; phase 1 remote session; unified quantization; random control | Phase 0 exit gate, then phase 1 exit gate |
| 4–5 | Pre-register, then H1–H4 | Phase 2 decision rule applied |
| 6 | Phase 3A and 3B | RQ3 kill criterion applied |
| 7 | Gated phase 4 items; end-of-turn side study; final ledger and docs | Publication gate |

Day 1 is broken into small task cards in `tasks/DAY1.md`, sized so routine
cards can go to low-cost subagents under the delegation rules in `AGENTS.md`.

The UI model switcher is product work, not a research prerequisite: the
benchmark harnesses start their own servers. **Decision (2026-11-13): it is
built after phase 2**, so the `src/` freeze starts at the end of Day 1. Until
then, choose models with the launcher flags.

---

## 7. Compute budget

| Phase | Where | Remote GPU time |
| :--- | :--- | :--- |
| 0 | Local | None |
| 1 | Colab or Kaggle T4, one session; control arm built locally | About 15 minutes |
| 2 | Local | None |
| 3A | Local; one short remote feature pass only if local extraction exceeds about 30 minutes | Estimate after the corpus size is known |
| 3B | Local, plus one optional pruning scan | About 5 minutes |
| 4 | Remote | About 12–15 minutes per item |

Apart from the 467 s Heretic study, these are estimates carried over from
earlier plans, not measurements. Total planned remote time is under one hour.

---

## 8. Threats to validity

| Threat | Mitigation |
| :--- | :--- |
| Keyword or LLM judges mislabel refusals | Three-class blinded review plus a human kappa sample; report kappa beside the result |
| Quantization erases small deltas | Post-quantization KL as the x-axis; drop doses indistinguishable from baseline |
| Effects come from any perturbation, not the refusal direction | Random-direction matched-norm control; Trial 7 as a second control |
| Persona prompt causes refusals | No system persona in evaluations; prompt hash logged |
| Run-to-run nondeterminism on GPU | Phase 0 noise floor; decisions only on effects larger than it |
| Synthetic TTS voices for H4 are not real speakers | Several voices; stated as a limit; a private real-voice spot check if available |
| Read-speech WER does not reflect conversation | Stated as a limit; RQ3 uses conversational data |
| One model family, one quantization level | Stated as a limit; no general claims about speech models |
| Many comparisons | One primary endpoint per hypothesis; Holm correction |
| Heat varies between runs | Fixed cooldowns; starting temperature logged; paired order alternated |

---

## 9. Deliverables

- Per study: executed notebook, study JSON with hashes, and a ledger row (per
  `AGENTS.md` §3).
- After phase 2: a short technical report answering RQ1 and RQ2, with the
  dose-response figure, the control comparison, every negative result and the
  limits above. This is the part most likely to be useful outside this project.
- After phase 3: an RQ3 decision on full-duplex barge-in, and a measured VRAM and
  thermal budget for 4 GB hardware.
- A leaderboard built only from real runs, every row traceable to a model hash.
