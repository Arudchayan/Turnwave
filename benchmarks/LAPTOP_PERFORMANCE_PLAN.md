# Turnwave on the 4 GiB laptop: performance and comparison plan

**Target:** an offline research assistant that gets the answer right,
starts speaking promptly, stops when asked, and stays reliable on the
RTX 3050 through a long session. A fast server event alone is not the user
experience. This plan complements the [research workflow](JARVIS_RESEARCH_PLAN.md)
and [voice attribution study](VOICE_RELIABILITY_PLAN.md).

## Start from measured constraints

- The machine has 4,096 MiB of dedicated VRAM. Product baseline:
  pinned LFM3-Omni-2B Q4_K_M with its matching projector, llama.cpp b12032,
  1,280 context, one slot, `q8_0` KV, and projector in host RAM.
- The [existing VRAM audit](../docs/RESEARCH_ROADMAP.md#phase-0--trustworthy-instruments-local-no-gpu-rental)
  saw server-only deltas of 1,364 MiB with the projector in RAM and
  1,678 MiB with it on GPU, one run each. Desktop allocation shifted by
  about 540 MiB. These measurements do not isolate audio, CUDA or KV costs
  or establish a system peak.
- The three local realtime routes were verified in a protocol bring-up.
  The earlier Hyper-V resets coincided with near-exhausted Windows commit.
  The resumed bring-up succeeded after enabling the system-managed page
  file and freeing memory. A synthetic run still needs the preregistered
  12 GiB starting commit margin; that margin is an operating rule for this
  experiment, not a minimum requirement for every device.
- A recent idle snapshot reported 75 °C. Do not compare that run's timing
  to a cool run or describe it as sustained performance. The repository
  already has a 60 °C starting ceiling for its matched thermal pilot.

## First complete the instruments

1. **Host and device telemetry:** record starting Windows commit used/limit,
   minimum margin under load, physical RAM available, and VM reset/resource
   warning events. Use one lightweight sampler, not per-request subprocess
   polling. Collect GPU temperature, clocks, utilization and memory at a
   fixed interval. Lock the timestamps to the launcher, warmup and requests
   and confirm the sample log is nonempty before calling it a measurement.
   Treat GPU-wide VRAM as GPU-wide; do not label it model memory.
   [`laptop_telemetry.py`](laptop_telemetry.py) uses Windows
   `GetPerformanceInfo` directly and flushes each sample to a new CSV:

   ```powershell
   python -m benchmarks.laptop_telemetry --out $commitCsv --seconds 900 --interval 1
   ```

   Start it just before model load. Use separate GPU telemetry and mark the
   time range that overlaps the owned inference job.
2. **Voice timing:** use
   [`realtime_thermal_soak.py`](../scripts/realtime_thermal_soak.py) for
   decoded-first-audio and sustained realtime factor. Collect app
   first-playback and underrun accounting separately. Real acoustic
   onset and audible cutoff require output loopback or external capture.
3. **Quality checks:** use the same prompt, context, cap and case order
   for before/after comparisons. Preserve decoded audio and grade required
   facts, including changed quantities and negation. Shorter, missing, or
   unintelligible replies do not qualify as latency wins.
4. **Run-to-run noise:** rerun the same warmed baseline before tuning. Treat
   small differences inside measured variation as inconclusive.

### Commit guard diagnostic

Run one unchanged b12032 server launch on port 8091 with the existing
**12 GiB** post-WSL-probe start guard, followed by the six previously selected
VoiceBench inputs if the server and host stay healthy. This isolates the
memory budget question before considering a lower launch threshold. Sample
Windows committed bytes, commit limit, and physical available bytes at 250 ms
from before the Ubuntu listener check through shutdown. Tag idle, startup,
identity hashing, capture, and shutdown. Use the largest committed-byte
increase above the immediate prelaunch sample, not the change in headroom if
Windows grows the pagefile. Estimate an 8 GiB start only by subtracting that
draw with a fixed limit; it remains an estimate, not a tested launch.

If sampled remaining commit falls below 8 GiB or sampling fails, the
supervisor requests shutdown of the owned process group and checks the port,
including during startup and in-flight requests. A WSL control failure can
prevent confirmation; the launcher retains an independent timeout.
Limit startup to three minutes, identity collection to one minute, capture to
five minutes, and each request to one minute. Stop on transport failure; keep
partial artifacts. Check Windows resource and Hyper-V events across the run.
One clean baseline can size a later threshold trial but cannot establish a new
default. Do not create memory pressure artificially or change system settings.

If an existing Ubuntu ext4 copy matches both pinned GGUF hashes, run one
additional diagnostic with only the model directory changed. Keep the same
12 GiB start and 8 GiB abort guards and the same planned VoiceBench rows. Check
the cached files before the run; record that the pre-hash may warm the copy.
Compare sampled post-WSL commit draw and completion status, and do not treat
a stopped first arm or uncontrolled cache state as a comparative timing result.

Run the guarded probe from the Windows checkout:

```powershell
python -m benchmarks.voicebench_launch `
  --data outputs/maintenance/public-benchmarks/voicebench `
  --out outputs/maintenance/public-benchmarks/voicebench/new-commit-check
```

An optional `--model-dir` takes the absolute Ubuntu path to the existing
hash-matched cache. The Windows-mounted run started at 12.69 GiB and stopped
at 7.98 GiB during its first request. The cached ext4 files matched the pins,
but the ext4 run was blocked at 10.74 GiB before launch. The current evidence
does not support lowering the guard. See the [executed verification](notebooks/2026-12-15_voicebench_commit_guard.ipynb).

### Storage feasibility using the lookup pilot

After the VoiceBench preflights, try the shorter three-case lookup pilot from
the existing, hash-verified Ubuntu ext4 cache. Repeat the same pilot from the
Windows mount if the post-probe guard permits, serially. Keep the runner,
weights, inputs, prompt, context, and 12 GiB start / 8 GiB stop thresholds
fixed. Compare `/health` startup, peak added Windows commit, completed cases,
and per-case time to first captured PCM. Preserve blocked or interrupted
attempts. The filesystem cache state and background memory use are not
controlled. The working hypothesis is at least
15% faster startup without higher commit or fewer completed cases, but a
single pair cannot establish a product-default change or an audible latency
gain. Do not change model placement, cache, or microbatch in these probes.

Two later runs from each filesystem completed the pilot. Ext4 server
readiness was 8–12 s; the Windows mount took 38–65 s. First captured audio
after a replayed correction stayed in the same range. Filesystem cache
state and background load differed, so loading from Ubuntu storage is an
[opt-in path](../docs/CONFIGURATION.md#load-standard-model-files-from-ubuntu-storage).
The [recorded runs](notebooks/2026-12-15_local_efficiency.ipynb) also measure
the lighter Windows supervisor separately from inference.

## First controlled comparisons

- **Launch/storage:** compare the repository model files on the Windows
  mount against byte-identical copies inside WSL. Use the same real
  launcher and effective settings. Separate first launch with a warm
  filesystem cache from a true cold run; do not flush system caches or
  restart the OS for this comparison. Record host commit and VRAM as well
  as startup time. Before both arms, verify the live paths and file hashes.
- **Host vs. GPU placement:** make the existing projector-in-RAM baseline
  the default. Test other placement only on a controlled, same-artifact
  run with sufficient VRAM and host margin. Stop on OOM, silent CPU/shared
  fallback, audio failure or thermal limit. Do not conflate a GPU residency
  change with a model-quality change.
- **Warm speech session:** first repeat the 20-turn pilot, then the 30-turn
  soak across context rollovers. Record fixed power mode, audio device,
  room conditions where relevant and ambient start temperature. Report
  early and late turns separately. Change only one runtime parameter at a
  time; do not tune the production paths during the evidence freeze.
- **Alternative local stack:** compare direct voice with a local
  ASR → text → TTS cascade on the same typed/recorded content and tools.
  Keep the cascade as a real usability baseline. Report all stages, not
  just GPU model time. Candidate front ends must demonstrate the matching
  serving interface, quantization, license, end-to-end recall, and actual
  fit before appearing in a same-device comparison.

If a change only speeds loading, ship it as a loading improvement. If it
only helps cold first audio, say so. To advance a latency or memory change,
require a repeatable gain beyond baseline noise, no new missing audio or
OOM, and no worse heard correctness on the planned gate. Publish the
temperature/power profile and the exact package versions. Keep hosted
results as reference points rather than same-device comparisons.

## Execution order

Finish the frozen 24-case synthetic diagnostic when the host passes its
launch guard. Grade output text separately from decoded speech and keep the
private human reads as a later check on transfer. The thermal pilot and
the research workflow's offline state/evidence drills can advance as
independent work, but the laptop runs one inference job at a time.
After baseline noise and guardrails are known, choose the smallest
intervention with the largest expected user benefit. New kernels,
mixed quantization, or heavier training each need their own matched test
and remain proposals until measured.

### Runtime knobs to isolate after the baseline

The [b12032 server reference](https://github.com/ggml-org/llama.cpp/blob/b12032/tools/server/README.md)
documents the options below. Capture effective batch, microbatch, context,
layers offloaded and buffer sizes from boot logs. Default fit can change
unset settings. Description of the flag is not evidence of a gain here.

1. **Storage first.** [Microsoft WSL filesystem guidance](https://learn.microsoft.com/en-us/windows/wsl/filesystems)
   recommends the Linux filesystem for Linux workloads. Use existing
   byte-identical ext4 assets if verified. Compare process-load and
   first-turn times separately. Proposed practical gate: at least 15%
   faster launch with no steady-state or memory regression.
2. **Compute buffer second.** Pilot a smaller physical microbatch
   (`--ubatch-size 256`) against effective stock. Aim for at least
   100 MiB of device headroom without worse heard output or more
   than a 10% first-audio slowdown. Inspect audio as well as prompt speed.
   Use a research wrapper with flags, not product-default changes.
3. **Host cache only if telemetry implicates it.** Test `--cache-ram 512`
   if logs show a substantial prompt cache or host-commit growth during
   rollover. Check cache hits and first-audio tails; a cap that trades
   away responsiveness is not automatically a win.
4. **Projector placement only after headroom is proven.** Test the whole
   offload together against the matching baseline. Do not assume a flag
   moves the speech encoder without its other projector components.
   Include a long warm run before retaining a latency win.

Keep context at 1,280 for the first pass: the recorded context sweep
did not show a useful saving from reducing it to 1,024. Use the realtime
harness for speech and ordinary `llama-bench` only for text-only
kernel isolation. `/metrics` requires `--metrics`; `/slots` and
server timings are supporting telemetry rather than audible output
metrics. Use [NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/index.html)
for device-level memory, clocks and thermals, with loudness, audibility
and completion assessed independently.

The [shared multimodal buffer change](https://github.com/ggml-org/llama.cpp/pull/31945)
and [shared audio FFT change](https://github.com/ggml-org/llama.cpp/pull/32815)
landed after b12032. An alternate build containing them is a separate
candidate: keep the same artifacts and client, verify runtime identity,
and rerun speech and correctness gates. A faster whole build does not
isolate which patch helped. Do not update the pinned research build in place.

## Current comparison candidates (December 2026)

- **Known local baseline:** the pinned
  [LFM3-Omni-2B GGUF](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF)
  already completed our 4 GiB device bring-up. The archived
  [llama.cpp realtime PR](https://github.com/ggml-org/llama.cpp/pull/31269)
  lists its own smaller smoke matrix; use the local evidence for our
  Q4_K_M path and record the exact build. Do not infer peak use from GGUF
  file sizes.
- **Most informative product comparator:** the local cascade. It is a
  systems comparison, not an architecture-only ablation. Match intent,
  sources, speech-input wording and output rubric, and record each stage
  and its resources.
- **Native CPU control:** the installed Windows `llama-server.exe`
  reports b12032/dde879bc4 and ships `mtmd.dll`. Only `--version` and
  the file inventory were checked. It is a plausible WSL-isolation
  control for a later bounded test; its voice route, peak host commit,
  and reply speed have not been measured here.
- **Small model alternatives:** first establish whether an audio-only
  sibling of LFM3 exposes the required realtime input/output interface
  under an auditable build. Compare as a model/package choice, not as a
  pure vision-removal experiment. If a sharper question is quantization
  damage, pilot a higher precision backbone with the **same projector**;
  its smaller-than-4 GiB files do not guarantee enough runtime headroom.
  Test output-projector choices in a different comparison because
  projector quantization can affect the audio path.
- **Published external reference points:** the
  [AmphionLive 1.7B card](https://huggingface.co/AmphionLive/AmphionLive-1.0-1.7B)
  reports 15.2 GiB for its evaluated setup; the
  [Sophon 4B Flash card](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash)
  reports roughly 21 GB. These are author measurements on other hardware,
  far above our 4 GiB budget in those configurations. A small Thinker
  parameter count does not include every speech model or runtime buffer.
- **Comparison protocol:** pin
  [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench)
  version and scorer, label sampled subsets, and keep floor-control and
  voiced understanding separate. Do not rank systems by combining
  paper-reported scores from different versions, scorer windows or
  deployments. Turnwave's product floor control can be compared at the
  system level even though its underlying direct model is turn-based.
