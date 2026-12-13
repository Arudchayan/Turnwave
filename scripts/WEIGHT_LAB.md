# Weight Lab

A standalone, local browser workbench for inspecting **real safetensors values**
and designing isolated single-tensor weight-space experiments. Static weight
inspection uses NumPy and does not run inference. The separate **Activation
traces** view runs opt-in CPU text inference. Neither path modifies Turnwave's
voice runtime or original weights.

## Start

From the repository root:

```powershell
python -m scripts.weight_lab
```

Open <http://127.0.0.1:8110/>. Use `--port 8111` if the port is occupied.
Stop with Ctrl+C; an in-flight CPU job finishes before shutdown.

The tool discovers `models/*/model.safetensors`. GGUF is intentionally not an
editable source: quantized bytes are not interchangeable with float weights.
Current support is a **single-file**, dense BF16/F16/F32 checkpoint with positive
tensor dimensions. Sharded and other dtypes are rejected, not guessed.

## Workflow

1. Select the unmodified HF checkpoint as reference and a local derivative as
   comparison. Compare all tensors to find where the changes concentrate.
2. Inspect a matrix: exact full-tensor summary statistics, a sampled heatmap and
   histogram, and approximate leading singular values. Select a changed row from
   the comparison table to investigate its delta.
3. Preview an experiment: task-vector scaling, randomized-SVD truncation of the
   **delta**, or a seeded Gaussian matched-norm control. Only one backbone matrix
   is edited per recipe; alpha can be negative for task-vector subtraction.
4. Optionally confirm **Create verified copy**. A complete checkpoint copy is
   written to a new `outputs/weight-lab/candidate-<id>/` directory, rounded to its
   original storage dtype, and independently compared against the reference.
   Existing candidates and original weights are never overwritten.
5. Evaluate separately. A copied HF checkpoint is **not** a served GGUF. Follow
   the repository's quantization, provenance, pre-registration, integrity, and
   evaluation gates before testing or promoting it. Nothing switches the live
   voice model automatically.

Full audits and comparisons stream the payload on CPU. Interactive probes are
limited to 16,777,216 elements; spectral rank is limited to 64. One worker job
runs at a time. Avoid overlapping this with latency/thermal benchmarks.
Direction studies expose a stop button for their isolated CPU worker; closing
the tab alone does not stop an active job.
Reloading the page reconnects to the active job while the server remains up.
JSON reports persist under `outputs/weight-lab/`; the in-memory job list does
not survive a server restart.

## Read the visual lenses correctly

- **Weight geometry** shows fixed parameters and checkpoint differences. The
  clickable layer map uses the checkpoint's real convolution / full-attention /
  sliding-attention configuration. After a comparison, its color represents
  layer delta L2, not activation or importance.
- **Activation traces** shows measured residual-stream RMS by layer and prompt
  token, signed samples of hidden channels, and signals leaving the operator
  and feed-forward output projections. Before a trace, the map says **not
  measured**; it never fabricates firing neurons.
- Reference and candidate activation maps share one absolute color scale.
  Paired difference RMS measures `candidate - reference` at matching token
  positions. It is not an attention map, attribution score, or percent of
  activated weights.
- Click a layer, choose a token, or select a heatmap cell. Arrow keys work on
  the activity map; the selectors expose the same information without a mouse.
  Canvas labels retain their readable CSS-pixel size across window sizes.

## CPU activation tracing

1. Open **Activation traces**, enter a short text prompt, and choose whether to
   trace the comparison checkpoint too.
2. Confirm CPU inference and local prompt storage, then run the trace. Nothing
   runs merely by opening this view.
3. Explore token/layer activity and the original checkpoint hashes. Completed
   traces remain in **Saved traces**, including after a server restart.

The worker uses `.venv-heretic` when present, otherwise the launching Python.
It needs compatible PyTorch, Transformers, safetensors, and tokenizers, plus the
shipped local LFM3 Python implementation in `models/LFM3-Omni-2B-HF/`. These are
optional research dependencies: the tool does **not** install or download them.
Tracing imports that local model implementation; only the static reader avoids
executing model code.

The worker runs on CPU with two PyTorch threads, in offline mode, with a
five-minute deadline. It streams one decoder layer at a time rather than loading
all multimodal weights. Prompt length is bounded to 96 tokens (64 by default);
over-limit input is rejected rather than silently truncated. Paired runs use
the same reference-tokenizer IDs and require identical backbone configurations.
Serialization-only fields such as saved dtype labels and classifier label maps
are ignored when comparing configurations; mathematical settings are retained.

Activation tracing coverage is **raw text prefill only**: no chat template, generated
answer, audio input/output, vision activations, attention matrices, or causal
interventions. The maps show residual-stream representations, not per-weight
contributions. Projection-output norms are recorded before subsequent
normalization and are not directly interchangeable with residual-stream norms.
Higher RMS is not necessarily more useful or important.

## Tracked direction studies

Open **Direction studies** with an aligned reference and derivative selected.
This is a forward-only, CPU workflow, separate from static previews and traces.

1. Declare a hypothesis, one output matrix, SVD rank (1–8), a preselected direction,
   seed, local step, and test dose. Provide 4–8 distinct prompts: at least one
   discovery, two confirmation, and one control. The score is **next-token target
   logit minus alternative logit**; both alternatives must encode to one token.
   Prompts must contain 1–48 tokens and are never silently truncated.
2. Register the immutable local protocol. Registration saves the plan, not an
   inference result. It is not a public scientific pre-registration. A changed
   plan requires a new study; reserved prompts cannot be substituted afterward.
3. Consent to discovery. It runs only discovery prompts on both backgrounds and
   measures each extracted singular direction on actual module inputs. It also
   compares full-delta local effects before/after branch RMSNorm.
4. Separately consent to confirmation/control. Twelve arms per case measure base,
   no-op, ±epsilon, ±epsilon/2, selected-direction dose, a rank-one norm-matched
   random control, candidate, candidate-direction removal, whole-matrix transplant
   into base, and whole-matrix rollback in candidate.
5. Inspect observed dose curves versus the central-difference linear prediction,
   half-step disagreement, curvature estimate, no-op errors, rounded edit norms,
   per-case scores, and separate confirmation/control summaries. Append an
   interpretation note, including counterevidence. Notes are hypotheses, never
   certified semantic labels.

Studies persist as plain JSON under `outputs/weight-lab/studies/`; full run reports,
partial checkpoints, requests, and worker logs live in `outputs/weight-lab/`.
Run history retains failures, cancellations, and reruns. Server restarts mark
unfinished runs interrupted, not completed. Checkpoint, tokenizer, implementation,
protocol, and case hashes prevent silently mixing stages from different inputs.
Original model files are never changed or exported by a study. Only the selected
matrix is materialized and rounded in RAM; all other matrices retain their original
values. A run has a 15-minute deadline and a stop control.

Finite differences are **not autograd Taylor/Fisher scores**. BF16 rounding can
erase small perturbations; step disagreement and realized edit norms must be
examined. Random controls match rank/norm before rounding, not necessarily after.
Bootstrap intervals over tiny, user-selected case sets are descriptive only.
Candidate/base interventions operate in different backgrounds and do not establish
a unique semantic location or natural mechanism. Single-token raw-text margins say
nothing directly about generated answers, broad reasoning, refusals, or speech.
This version does not implement activation-aware covariance SVD, Fisher, automatic
semantic classification, multi-matrix interaction studies, or model promotion.
The design uses delta SVD as a discovery tool, informed by
[WEIGHTWATCH](https://arxiv.org/abs/2508.00161); it is **not** a reproduction of
that paper's after-layer residual-cosine monitoring or activation interventions.
[SVD-LLM](https://arxiv.org/abs/2403.07378) motivates a possible later
input-whitened reconstruction path, not the current delta-SVD implementation.

Readable responsibilities:

- `weight_lab_directions.py`: protocol validation and small mathematical functions.
- `weight_lab_records.py`: immutable plans, run history, and interpretation notes.
- `weight_lab_study.py`: isolated model execution, hooks, scoring, and provenance.
- `weight_lab_web/study_view.js`: protocol editor, ledger, and visual evidence.

Check storage-dtype interventions against the full shipped model on tiny weights:

```powershell
.venv-heretic/Scripts/python.exe -m scripts.weight_lab_study --self-test
python -m pytest tests/test_weight_lab_directions.py
```

Prompts, token pieces, activation summaries, hashes, and diagnostics are saved
locally under the gitignored `outputs/weight-lab/`. Do not use sensitive prompts
unless you want them retained there. Original checkpoints are opened read-only.
Closing the browser does not stop a running worker.

Implementation stays separate and readable:

- `scripts/weight_lab.py`: local server, weight tools, and job scheduling.
- `scripts/weight_lab_trace.py`: the isolated CPU tracer.
- `scripts/weight_lab_web/app.js`: workbench controls and layer map.
- `scripts/weight_lab_web/activation_view.js`: activation-view interactions.
- `scripts/weight_lab_web/charts.js`: shared, responsive canvas drawing.

Validate the streamed adapter against the shipped full model on a tiny fixture:

```powershell
.venv-heretic/Scripts/python.exe -m scripts.weight_lab_trace --self-test
```

## Guardrails and interpretation

- Only `model.language_model.layers.0..23.*` matrices are editable. Embeddings,
  audio/vision encoders, projectors, speech decoder and codec are protected.
- Copy export hashes **every main tensor** against the reference and checks the
  complete separate codec file(s). A missing codec fails the export gate.
- Preview applies actual BF16 round-to-nearest-even (or F16/F32 storage rounding),
  so a tiny edit that disappears in storage is visible as a no-op.
- Random controls match the source delta's Frobenius norm **before** rounding;
  post-rounding norm is reported. They are not matched-rank controls.
- Randomized SVD uses oversampling 8 and one power iteration. Captured energy is
  relative to the exact matrix Frobenius energy, not just the displayed values.
- A small relative norm, high cosine, concentrated spectrum, or finite weights
  **does not predict improved reasoning, speech, safety, or latency**.
- Shape compatibility does not establish shared ancestry or aligned neurons.
  Only merge derivatives you know share the same base coordinates.
- Full copies consume approximately 4.5 GB each for the current model. The UI
  never creates one merely by inspecting or previewing.
- The server binds only to IPv4 loopback, rejects unexpected Host/Origin, and
  requires a per-launch token for jobs. No uploads or external asset requests.
  Do not expose this research server to a network.

## Research context

### Compression feasibility

`python -m scripts.weight_lab_compression` performs read-only parameter accounting
and full spectra for seven fixed base-model matrices, writing
`outputs/maintenance/compression-feasibility-2026-11-18.json` by default.
It computes the smaller uncentered FP64 Gram matrix, not centered PCA or an
activation-calibrated compression method. Factor budgets count `rank * (rows + columns)`;
writing the product back into a dense tensor would not reduce parameter count.
The scan does not export a candidate or measure behavioral quality. Its protected
component floors apply only while those components remain unchanged; creating a
new compact student architecture changes that premise and needs separate validation.

Inspired by the understanding / representation / generation framing in
[Awesome Weight Space Learning](https://github.com/Zehong-Wang/Awesome-Weight-Space-Learning).
This is a practical **weight-understanding and delta-editing** workbench, not a
reimplementation of every listed method. Re-Basin/permutation matching,
hypernetworks, weight generation and learned quality predictors are out of scope.
Those require architecture-aware symmetries and/or a training corpus, and cannot
be inferred safely from a few derivatives of this checkpoint.

Tests use tiny synthetic checkpoints strictly as tool fixtures, not model results:

```powershell
python -m pytest tests/test_weight_lab.py
```
