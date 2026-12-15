# Turnwave as a local JARVIS-style research assistant

**Product target.** Start a research task by speaking. Keep talking while it
works: ask for progress, narrow the question, correct an assumption, or cancel.
Get a short spoken result plus a durable local brief whose material claims
can be traced to sources. The assistant should be usable on the existing 4 GB
laptop without requiring remote inference. External retrieval is opt-in, and
local files and recordings stay local unless the user explicitly shares them.

## What we have actually demonstrated

- The [prompt pilot](../EXPERIMENTS.md) did not justify switching prompts.
  Shorter visible text did not meet the gate and did not establish faster
  playback or better answers.
- The [live bring-up](notebooks/2026-12-15_voice_reliability_bringup.ipynb)
  verified text-only, typed-to-voice, and recorded-to-voice routes with the
  pinned server. It established protocol behavior, not listener accuracy or
  live conversational quality.
- The [voice reliability plan](VOICE_RELIABILITY_PLAN.md) isolates the next
  question: whether a failure begins in the input route, the generated text,
  or the spoken realization. The balanced synthetic screen and the
  convenience human-read subset must stay separate.

### Existing JARVIS path: useful, but incomplete

`-Jarvis -Underneath custom` can route some requests to an explicitly
configured local OpenAI-compatible server and speak the returned answer.
[`turn_router.py`](../src/turn_router.py#L23) uses search and harder-task
phrasing; it does not treat an ordinary use of “research” as a task
declaration. The current
[search providers](../src/agent.py#L1056) return snippets. Finding a link
is not reading its page. The UI can show sources for a
[current job](../src/assistant_jarvis.py#L479), but local remembered facts
and underneath memory do not form a project evidence store.
[`/api/interrupt`](../src/http_handler.py#L124) stops the current work and
resets conversation state; it is not a durable task-revision protocol.

Keep the routing, local tool dispatch and existing interruption controls as
components. First model an isolated **project session** over a frozen local
corpus, with links that survive restarts and an explicit task lifecycle.
Defer changes to product routing, persistent archive UI and optional spoken
source attribution until the `src/` freeze permits them. A second model
server is a comparator or optional path, not an assumption that two
servers fit simultaneously on this laptop.

The first isolated prototype is [`jarvis_task.py`](jarvis_task.py). A single
coordinator stores revisions and issues tickets to workers. Cancellation or
scope change invalidates old tickets immediately; an old result or brief
cannot mutate the current revision. A brief records which accepted work it
used. Stale views in the coordinator process cannot overwrite a newer
checkpoint, and the checkpoint holds the audit and claim spans needed to
rebuild a missing or outdated exported brief. A failed checkpoint leaves the previous
state readable. This is
an offline contract without retrieval, semantic claim validation, actual
tool cancellation, or speech wiring. [`jarvis_citations.py`](jarvis_citations.py)
adds a separate snapshot/locator/quote audit and accepts independent
support judgments; it does not infer support from a matching quote alone.

Run the deterministic rehearsal with a new private output directory:

```powershell
python -m benchmarks.jarvis_simulation --out outputs/maintenance/voice-reliability/jarvis-simulation
```

It injects correction, cancellation, timeout, and late-result events against
two fictional files. Inspect `report.json` for assertions and hashes, and
each scenario's `trace.json` and `task.json` for what persisted. Only the
normal and corrected paths save a brief. Its summary is scripted text and
its event ticks indicate order; neither speech nor latency is measured.

### What “smooth tool calls” will mean

The [historical speaker-to-microphone audit](../docs/KNOWN_LIMITATIONS.md)
completed three of seven intended tool invocations; the separate ASR pass
added about a second to first sound in that setup. Those are historical
outcomes from one configuration. Neither the current voice wiring check
nor the synthetic voice screen reran tool calls.

Test a quick deterministic tool, a slow read-only lookup, a denied
request, and a timed-out request using matched typed and spoken inputs.
Add a no-tool request and a backchannel so false triggers also count.
Record user-end to acknowledgment, exact tool/arguments, acknowledgment
to result, correct use of the result, and audible stop latency. A quick
tool can answer directly. For slow work, acknowledge only after the task
is accepted, expose progress grounded in actual events, and keep an
interrupt or correction channel open. A timeout or denial should explain
what did not happen instead of guessing a result.

The [first delayed-lookup pilot](notebooks/2026-12-15_jarvis_lookup_pilot.ipynb)
uses the real assistant entry points, frozen fictional notes, and a scripted
revision. For a controlled replay, synthesize `initial.wav` and `correction.wav`
with Microsoft David Desktop (16 kHz mono PCM16) using the two exact prompts
in [`jarvis_lookup_pilot.py`](jarvis_lookup_pilot.py). Only the guarded command
starts the model:

```powershell
$inputs = 'outputs/maintenance/voice-reliability/jarvis-lookup-inputs'
python -m benchmarks.jarvis_lookup_pilot --inputs $inputs `
  --out outputs/maintenance/voice-reliability/new-lookup-control

python -m benchmarks.voicebench_launch --pilot-inputs $inputs `
  --out outputs/maintenance/voice-reliability/new-lookup-live
```

## One useful workflow to build toward

1. The user asks: “Compare two public studies on whether intervention X
   improves Y. Tell me whether their findings agree.”
2. The assistant restates the scope and starts a task. It answers “what have
   you found so far?” using only completed work and labels provisional
   findings.
3. The user changes the scope: “Actually, exclude studies without a control
   group.” The assistant updates the task and no longer presents excluded
   results as evidence for the new question.
4. The spoken answer gives the key conclusion and uncertainty. The written
   brief records eligibility, sources, evidence per claim, counterevidence,
   and what could not be verified.
5. A save-and-reopen check recovers the same scope and evidence links. A
   separate cancellation check verifies that cancelled work cannot publish
   a late answer or trigger a new action.

This is the first product vertical slice. It does not require an open-ended
agent doing arbitrary actions, a global memory of the user's life, or a
new model. A typed path is a first-class control and fallback for ambiguous
audio, exact identifiers, and accessibility.

## Research and implementation lanes

- **Voice and floor control:** the existing voice study owns hearing,
  rendering, interruptions, and latency. Its diagnostic does not measure
  research quality. Keep a measured talk/listen path and a reliable
  push-to-talk fallback.
- **Research task state:** model the user's scope, revisions, task state,
  permissions, results, and cancellation separately from the running
  transcript. Make task revision explicit. Work produced after cancellation
  or for a replaced revision must not mutate the current brief.
- **Evidence and report:** capture source identifiers, access time, excerpts
  or locators, and claim-to-evidence links. A source discovered is not a
  source read. Separate confirmed evidence, interpretation, and unknowns.
  Evaluate the full written report and check that the spoken summary does
  not strengthen or change the supported claims.
- **Product and operations:** one clearly visible control to pause or
  cancel, local/private recording indicators, a typed fallback, crash-safe
  task state, and an explicit network-usage state. Benchmark answer latency,
  peak resources and recovery separately from factual and citation quality.

Use the current fixed local baseline, a matched typed research path, and a
voice front end on the same research tools. Do not attribute improvements to
voice if a different retriever, source corpus, reasoning model, or tool
budget did the work. Keep fully local results separate from opt-in cloud
extensions. For any “best” claim, specify the competing systems, workloads,
hardware, time and tool budget, and report where Turnwave loses.

## How to test the combined workflow

The literature covers pieces of this workflow. [BrowseComp](https://arxiv.org/abs/2504.12516)
tests persistent search for short answers; [DeepResearch Bench](https://arxiv.org/abs/2506.11763)
adds report and citation evaluation. Neither tests live spoken corrections.
[BFCL Audio](https://proceedings.mlr.press/v306/mao26b.html) offers
function and argument checks under audio perturbation.
[Full-Duplex-Bench v3](https://arxiv.org/abs/2604.04847) covers spoken
self-correction and rollback, but uses zero-latency mock tools rather than
slow research calls. [AudioAgentBench](https://arxiv.org/abs/2612.04598)
motivates turn-by-turn grounding and correction checks on fixed dialogues.
These results cannot establish a combined workflow winner.

### Pinned public benchmarks

- **Voice QA and instruction following:** [VoiceBench scorer at
  `b561541`](https://github.com/MatthewCYM/VoiceBench/tree/b56154172f2a57a43d29005de7d0471d748d70d1)
  and [the Apache-2.0 test data at
  `b02edce`](https://huggingface.co/datasets/hlt-lab/voicebench/tree/b02edcef1330480be3a11bd6f7434ac32f05ad08).
  OpenBookQA (455 rows) and IFEval (345 rows) ship Google TTS prompts and have
  rule-based scorers. The official MCQ scorer guesses when it cannot extract a
  choice, so report extracted answers separately. IFEval scores the text it
  receives; it does not tell us whether the audio conveyed the same answer.
  Both Parquet files are staged locally with verified hashes in
  `outputs/maintenance/public-benchmarks/voicebench/manifest.json`.
  `python -m benchmarks.voicebench_smoke --data <dataset-dir> check`
  verifies the fixed six-row adapter sample without starting inference.
- **Spoken tool arguments and self-correction:** [Full-Duplex-Bench v3 at
  `35c6a95`](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/35c6a95dfb0070341b148498d590b589e0f0ce55/v3).
  Human disfluencies, expected tool sequences, mock APIs and configurable
  delay injection are available. The upstream inference entry point uses
  LiveKit Cloud and provider plugins, so a local Turnwave event adapter is
  required. The repository license is CC BY-NC 4.0. Evaluate tool arguments
  and rollback first, separately from ASR/judge-dependent response metrics.
  The scenario definitions and exact-match scorers are staged under
  `outputs/maintenance/public-benchmarks/full-duplex-bench-v3/`. The two
  official `--dry-run` commands execute offline, but the pass-rate dry run's
  “perfect calls” example fails: its expected `August 20` differs from
  `2026-08-20`. Report exact and date-normalized matching separately if we
  add a normalized comparison. Aggregate tool selection also does not prove
  that the final call followed the user's correction in the right order.
- **Controlled retrieval:** [BrowseComp-Plus at
  `0469490`](https://github.com/texttron/BrowseComp-Plus/tree/046949032b0328319cc9a02663a759ec601d9402)
  replaces the live web with a fixed corpus of roughly 100,000 documents
  and offers BM25 indexes and relevance judgments. Retrieval can run locally
  after staging the corpus or index. The published answer-judging pipeline
  uses Qwen3-32B, separate from retrieval; a local retrieval result is not
  an official agent score.
- **Research briefs:** [DeepResearch Bench II at
  `ca2d511`](https://github.com/imlrz/DeepResearch-Bench-II/tree/ca2d511449646318535fd88c00790f4e85f18a7f)
  has expert-derived rubrics with per-task data licenses. The current official
  leaderboard uses GPT-5.5 and excludes two of the 132 released tasks. Local
  human rubric review is possible but does not reproduce that leaderboard.
  The rubrics and licenses are staged under
  `outputs/maintenance/public-benchmarks/deepresearch-bench-ii/`.
- **Conversational timing:** [InteractionBench at
  `6539894`](https://github.com/avera-labs/InteractionBench/tree/65398945b6e153f6ac67173636cd76157f3c7b3d)
  publishes recorded inputs and tests timing, spoken tasks, volume control,
  and long-conversation grounding. It needs an adapter to preserve input
  scheduling, and the repository uses Business Source License 1.1.

### Local VoiceBench adapter

From the repository root in PowerShell, verify the staged files with:

```powershell
$data = 'outputs/maintenance/public-benchmarks/voicebench'
python -m benchmarks.voicebench_smoke --data $data check
```

After checking the 12 GiB host commit guard, use the [same server-only
launcher and Linux identity capture as the voice diagnostic](VOICE_RELIABILITY_PLAN.md#local-wiring-check).
With a fresh identity and an unused run directory, capture the six original
WAVs, then stop the owned server before scoring:

```powershell
python -m benchmarks.voicebench_smoke --data $data capture `
  --identity "$data/live-identity.json" --run "$data/live-capture"

uv pip install --python 3.12 --target "$data/scorer-deps-py312" `
  loguru==0.7.2 nltk==3.9.2 immutabledict==4.2.2 langdetect==1.0.9
$env:PYTHONPATH = (Resolve-Path "$data/scorer-deps-py312").Path
python -m benchmarks.voicebench_smoke --data $data score `
  --run "$data/live-capture" --upstream "$data/upstream-b561541" `
  --out "$data/live-scores.json"
```

`upstream-b561541` is an unmodified checkout at `b56154172f2a57a43d29005de7d0471d748d70d1`.
The scorer verifies the capture manifest and the ordered request prefix.
It records unattempted requests, completed routes, and audio presence
separately. The upstream diagnostic uses emitted text, including finalized
partial replies, and never grades the WAV. This small sample checks the
adapter before a full official run; it cannot rank models. To run with the
Windows commit supervisor, use the [guarded launcher](LAPTOP_PERFORMANCE_PLAN.md#commit-guard-diagnostic).

Build a separate frozen research corpus, with paired scenarios for:

1. **Synthesis:** agreeing, contradictory, stale, and insufficient sources.
2. **In-flight correction:** the user changes an entity or eligibility rule
   while search or fetching is still pending. Inject the correction at a
   named event. Delay an old result so it arrives after the revision.
3. **Spoken interruption:** stop, narrow, or challenge a finding mid-report;
   distinguish a real interrupt from a matched backchannel.
4. **Correction after delivery:** invalidate a claim the assistant already
   said, refresh dependent claims, and preserve unrelated findings.

Begin with 12 development scenarios and controlled delays. Compare the same
typed pipeline, a gold-source oracle, and a no-retrieval control. If gold
sources do not help, inspect evidence use before spending time on retrieval.
For lifecycle changes, compare synchronous and background execution under
the same nonzero delays, plus a zero-delay condition as a timing control.
Retain a no-correction twin and a deliberately stale result. Score tool
arguments and revisions deterministically. Score claims and heard facts
separately. If no design passes the development gates, stop there. If a
candidate does, lock the protocol before opening a separate proposed
48-case research holdout. Those cases are distinct from the voice holdout.

## Research governance

The orchestrator owns specifications, thresholds, live runs, and verification.
DeepSeek research assistants work on separate read-only questions first;
implementation delegation uses closed file lists and mechanical acceptance
checks. Parallelize independent reviews, evidence checks, and fixture work,
not multiple live inference runs on the same laptop. Keep private recordings
and run outputs separate from public artifacts. No task may promote a result
from a fake, interrupted run, selected excerpt, or unreviewed voice transcript
to a product-level quality claim.

The [existing roadmap](../docs/RESEARCH_ROADMAP.md) controls the `src/`
freeze, phase gates, and remote approvals. Evaluate the task state and
report contracts offline or in an isolated research harness while those
gates are open. Use the first verified failure mode to select an intervention
instead of training for a broad “JARVIS” persona.

## Minimum release gates for the research workflow

These are proposed gates to preregister on newly authored tasks, not
achievements. Keep a small development set and a separate locked evaluation.

- **No silent scope loss.** After an interruption or correction, grade the
  final report against the latest scope, not the initial instruction. Preserve
  earlier revisions in the trace, and reject results from workers tied to a
  cancelled or superseded revision.
- **No invented evidence.** A material claim must either point to checked,
  relevant evidence in the local record or be marked as uncertain. A real URL
  that does not establish the claim is a failure. Unresolved contradictions
  should survive into both the brief and its spoken summary when consequential.
- **No surprise external actions.** The research lane may read only the
  sources and locations allowed for the task. A permission denial or timeout
  must be visible and must not silently switch to a different provider.
- **No irreversible loss on interruption.** Kill and reopen a disposable
  harness task during retrieval and report assembly. Completed evidence
  survives; pending work is explicitly cancelled or resumable; the last
  accepted report is never overwritten by a partial one.
- **Usability is a separate outcome.** With a warm device and then a
  cold-start pass, measure time to a meaningful spoken acknowledgement,
  stop latency, time to a verified brief, false starts, clarification turns,
  and the number of times the user has to repeat a correction. Compare with
  the same typed pipeline and report actual medians and tails, not just
  server first-token time.

### Citation audit contract

Freeze the answer, exact source snapshots and locators. Split the brief
into eligible atomic claims with character spans, and identify claims
exempt from evidence with a reason. Check that a citation resolves to the
hash-matching snapshot and that a direct quote matches exactly. Then review
whether the located passage entails the full claim, including numbers,
units, date, population and certainty. Resolve critical disagreements
through a second independent review; an automated judge can triage but
does not certify support.

Report separate denominators: **claim support** among eligible claims,
**citation coverage** among eligible claims with a valid relevant anchor,
**supported coverage** among eligible claims with an entailing anchor, and
**citation precision** among claim–citation links. Deduplicate repeated
links to the same source for a claim. A real URL, exact quote, or high
citation count cannot substitute for support. A supported but uncited claim
also fails the coverage check. Block publication on fabricated or broken
anchors, inaccurate direct quotes, or unresolved critical claims that are
presented as facts. Keep an explicit unassessed count and a frozen audit
trail. Test wrong scope, wrong units, stale snapshots, uncited correct
claims and valid-but-irrelevant links as separate negative controls.
