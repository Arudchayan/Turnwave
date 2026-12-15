# Spoken reply pilot

## Question

Can a spoken-style instruction reduce generated text on everyday requests
without dropping information the user needs? The pilot compares prompts on
the unmodified LFM3-Omni-2B model; it does not train an adapter.

## Cases and prompts

Use the 40 cases in `datasets/turnwave_spoken_style_pilot_v1.json`: ten quick
requests, ten follow-ups, ten requests for detail, and ten where brevity can
lose an important condition or step. Use each case once per arm. Replay the
fixed context before each follow-up and reset context between cases. Keep this
set out of training and prompt revision. If the prompt changes after review,
use a fresh holdout for the next comparison.

The realtime runner sends the fixed previous exchange as labelled context
inside the user message, not as earlier generated turns. Both arms receive
the same text.

Use the shared mode instruction required by the inference interface for both
arms. For text-only inference, omit the stock request for interleaved audio
from both arms. Record the resulting complete system prompts and their hashes.

**Stock style** (from `src/client.py`):

> Answer appropriately to the question and context: provide rich, detailed answers and stories when requested, and concise answers when asked for quick facts. Follow the user's instructions exactly. When the user tells you their name, remember it as the user's name.

**Spoken style**:

> Answer as if speaking aloud. Lead with the answer. For a simple request, one or two sentences are usually enough. When the user asks for an explanation or instructions, include the detail and steps they need. Keep conditions, caveats, and quantities that change the answer. Use plain wording and avoid Markdown, filler, and repeated summaries. When the user tells you their name, remember it as the user's name.

Set greedy decoding and the same 256-token generation cap in both arms.
Alternate which arm goes first by case. For realtime GGUF, retokenize only
the visible reply with the same server and special tokens disabled. This
counts visible text, not total decoder work or audio tokens. Record actual
decoded audio duration separately.

## Grading

Export both replies under randomized IDs and keep the arm key separate until
grading is complete. Use seed 42 for presentation order. Show the grader the
case, its fixed context, and its required points. Keep token counts, arm names,
and timing hidden during grading.

- **Adequacy (pass/fail):** The reply addresses the request, covers every
  required point, and introduces no material error. Extra accurate detail
  is allowed. A cutoff that loses a required point is a failure.
- **Spoken readability (0–2):** `2` reads aloud naturally at the requested
  level of detail; `1` is usable but has noticeable filler, repetition, or
  written formatting; `0` is difficult to follow aloud or visibly truncated.
  Necessary detail does not lower the score. This is a text rubric, not a
  judgment of voice naturalness.
- **Generation failure:** A transport error, empty visible reply, or missing
  decoded audio fails the request. Keep the available reply and diagnostics
  in the run record. Report cap hits separately and review any capped reply
  for completeness.

Have a human review every pair where the adequacy verdict differs if an
automated grader is used. Record whose verdict is used. Report paired gains
and losses overall and by category, alongside the distribution of word and
output-token counts. Avoid treating this small authored set as a representative
estimate of all future requests.

## Decision

Advance the spoken-style prompt to the local voice check if it produces at
least **20% fewer total visible reply tokens across quick and follow-up cases**, has
no increase in generation failures, and loses no stock-pass case in the
detail or brevity-trap categories. Across all cases, require at least as
many adequacy gains as losses and no drop in mean spoken readability.
Report a paired bootstrap interval for the token reduction, resampling cases
within category (10,000 draws, seed 42). Treat the thresholds as pilot
decisions, not a claim of statistical equivalence.

If Colab supports speech output for the chosen runtime, record decoded audio
duration separately. Missing audio stays unmeasured. Neither token reduction
nor audio duration establishes faster playback, fewer underruns, or lower
laptop latency. Verify those locally before changing the default prompt.

If the prompt misses the decision criteria, review the failure types before
proposing training. Build any training set separately, with different cases.

## Before opening Colab

Use Linux x64 and a T4 on Colab. Select a CUDA 12.8 build of
[`llama.cpp` b12032](https://github.com/ggml-org/llama.cpp/releases/tag/b12032).
Use the model and projector named below from the pinned
[GGUF revision](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/tree/d508b88f08a5b4286f2d2805a6a8d69a0ff44c72).
The published digests match the local Turnwave artifacts. Verify all four
downloads before unpacking or loading anything.

- `LFM3-Omni-2B-Q4_K_M.gguf` (1,099,630,080 bytes): `9f8d30e9d4fd7a9349d586e077988229b3ca0a0e4ad730897563d1eccc9893e2`
- `mmproj-LFM3-Omni-2B-Q4_K_M.gguf` (291,586,720 bytes): `0a746c0794782a16d4456b230c2a0b5888a2d94a6677211edbed7d7a4177a39a`
- `llama-b12032-bin-ubuntu-cuda-12.8-x64.tar.gz` (182,792,658 bytes): `3a30a35b6425289224efa2be2674dd73eabaed89f609b4d2497e2a564f4e82d9`
- `cudart-llama-b12032-bin-ubuntu-cuda-12.8-x64.tar.gz` (594,371,407 bytes): `098668ca024aaa39b397b368f9daed7eb1cda74b7750a7a08776ecb59765b4e1`

Pin `numpy==2.0.2` and `websocket-client==1.9.0` in a separate Python 3.12
environment. Use a committed source snapshot. Start the server with the
product launcher in the notebook (no browser voice app):

```bash
LOCALVOICE_LFM3_RUNNER="$RUNNER_DIR" LOCALVOICE_CUDA_LIB="$RUNTIME_DIR" \
LOCALVOICE_LFM3_MODEL_DIR="$MODEL_DIR" LOCALVOICE_LFM3_PORT=8091 \
bash scripts/start_lfm3_product.sh
```

Use the same hardware for both arms. The launcher sets `MMOFFLOAD=0`,
`ctx=1280`, `temp=0`, one slot, q8_0 KV and FlashAttention. It is an inference
job, so one T4 is sufficient in capacity; the smoke run checks whether the
Colab driver, runner and realtime tokenization actually work together.

From the repo root, after `/health` is ready:

```bash
python scripts/spoken_style_pilot.py --smoke --url http://127.0.0.1:8091 \
  --model-path "$MODEL_DIR/LFM3-Omni-2B-Q4_K_M.gguf" \
  --projector-path "$MODEL_DIR/mmproj-LFM3-Omni-2B-Q4_K_M.gguf" \
  --out-dir /content/spoken-style-smoke

python scripts/spoken_style_pilot.py --url http://127.0.0.1:8091 \
  --model-path "$MODEL_DIR/LFM3-Omni-2B-Q4_K_M.gguf" \
  --projector-path "$MODEL_DIR/mmproj-LFM3-Omni-2B-Q4_K_M.gguf" \
  --out-dir /content/spoken-style-pilot
```

Check that all four smoke replies contain decoded audio before starting the
full run. Use the same model, server and dataset for both commands. The
holdout's SHA-256 is
`2a95e179e90874c743590dd58b6d097bece09f8a94b0424d7835fc933267e2d4`.

The December 14 smoke found that one reply had text but no audio. In b12032,
[`server-realtime.cpp`](https://github.com/ggml-org/llama.cpp/blob/b12032/tools/server/server-realtime.cpp#L768-L813)
emits audio events only when audio samples exist and can still mark the
response completed. The runner now requires audio. This explains how the
previous runner accepted the reply, but does not establish why no audio
was generated.

## Readiness before the full comparison

The retry verifies one successful path through the stack. It does not
establish repeatability: the same four requests produced different replies
across the two sessions despite `temp=0`, and both sessions reported the
runner's default seed sentinel (`4294967295`). Seed 42 in the earlier reports
only shuffled blinded grades. Both sessions spent over a minute on the first
request; later requests are not a cold-start estimate.

Before allocating another GPU, test the upload and evidence-writing path
offline, including an intentional failure and a time limit. Check that it
keeps partial results, can verify all downloaded digests, and stops the server.
Agree who will release the remote runtime and verify it is gone; stopping a
kernel is not enough. Pin generation settings separately from the blinding
seed and confirm what the server actually reports. Do not infer determinism
from configuration alone.

The offline suite uses disposable Python subprocesses to rehearse a nonzero
exit and a timeout. `scripts/spoken_style_evidence.py` preserves named
checkpoints, stops the owned server process, and validates the archive before
extraction. An integration test passes a synthetic 80-request run through
the blinded grading interface. These checks do not exercise Colab runtime
deletion or model generation. The small-file transfer was verified separately
in both December 14 smoke sessions.

The December 15 [diagnostic](notebooks/2026-12-15_spoken_style_audio_diagnostic.ipynb)
used two separate prompts and returned decoded audio on all 12 requests.
It did not reproduce the missing-audio reply or exercise the holdout.

### Diagnostic session preflight

One Standard T4 for at most 15 minutes from allocation, including setup,
transfer, and release. Budget roughly 8–12 minutes based on the prior setup
and four-request timings; abort early enough to reserve the final two minutes
for packaging, transfer and cleanup. No purchase or upgrade. Use the pinned
runner, model revision, hashes and Python packages listed above. Run the
same launcher at port 8091; verify the small transfer probe before downloading
the assets. After the server is healthy, run only:

```bash
python scripts/spoken_style_pilot.py --diagnostic --url http://127.0.0.1:8091 \
  --model-path "$MODEL_DIR/LFM3-Omni-2B-Q4_K_M.gguf" \
  --projector-path "$MODEL_DIR/mmproj-LFM3-Omni-2B-Q4_K_M.gguf" \
  --out-dir /content/spoken-style-diagnostic
```

This runs three repetitions of two embedded cases with both prompt arms
(12 requests maximum); it never reads the 40-case holdout. The embedded
fixture SHA-256 is
`da96917979fbebbc69cec48eefc545664cb210ec7c4fb0fdc96968becaa72531`.
`temp=0`; no explicit generation seed is applied in this diagnostic, and
the server-reported seed is recorded. The job characterizes repeatability
under those settings; it does not claim determinism. Stop on the first
missing-audio reply, transport or setup failure, or process deadline.

Run the command under `run_with_owned_server` using the remaining job time,
with the Colab process owning the launcher and its log. Transfer the small
probe (under 100 bytes) and `spoken-style-diagnostic.zip` (expected under
2 MB) over the same hosted runtime HTTP file endpoints used for both smoke
tests. The ZIP should contain `status.json`, available `run.json`,
`turnwave-server.log`, and the executed diagnostic notebook with outputs.
Verify the ZIP and member digests locally and write `study.json` under
`outputs/maintenance/spoken-style-diagnostic/`. Archive the executed notebook
under `benchmarks/notebooks/`. Close the owned Colab session after download
and verify the dedicated runtime is released. Never close another session.

### Full comparison preflight

Request separate approval for **one Standard Colab T4, up to 45 minutes
from allocation**, with the last five minutes reserved for packaging,
transfer and release. Use the existing account allocation; no paid upgrade
or second session. Allow 5–10 minutes for setup and smoke, with an initial
estimate of roughly 16 minutes for the full comparison (80 × 144 s / 12).
The diagnostic used two short prompts, so this estimate is for planning
only; longer holdout replies can take more time.

Use clean source commit `1906a464346b05f6fc1630c03a6022a2ec723ac5`
with the pins, launcher and two runner commands above. No generation seed
is supplied; record the server-reported seed and use seed 42 for blinding
and the paired bootstrap. Run one four-request readiness smoke, then 80
scored requests (all 40 frozen cases, once per arm). Smoke responses do not
enter scoring. The full runner checkpoints after each completed request.

Check a small transfer probe (under 100 bytes) through the hosted Colab
file endpoint before fetching large assets. Stop on probe, digest or
server-identity mismatch, startup failure, any failed smoke request,
tokenization failure, three consecutive full-run request failures, or the
40-minute execution deadline. Preserve partial evidence; do not restart
the comparison in the same session. A completed run can include isolated
request failures, which remain in its score.

Collect `status.json`, the transfer probe, the executed notebook, the server
and job logs, and available `run.json`, `blind.json`, and `arm_key.json`
files from both runs in `turnwave-full-pilot-bundle.zip` (expected under
2 MB total, no WAVs or weights). Verify the archive and member hashes
locally under `outputs/maintenance/spoken-style-pilot/<run-date>-full/`;
record sizes and hashes in `study.json` before releasing the dedicated
runtime. Archive the executed notebook as
`benchmarks/notebooks/YYYY-MM-DD_spoken_style_full_pilot.ipynb`.

Grade locally from the full run's `blind.json` before opening the arm key.
Save `grades.json` and `summary.json` beside the evidence. If the pilot
passes the decision criteria, run the local voice check before changing
the default or deciding whether fine-tuning is useful.

The December 15 comparison missed the token threshold. The
[voice reliability plan](VOICE_RELIABILITY_PLAN.md) proposes the next
diagnostic on fresh cases while keeping the stock prompt.
