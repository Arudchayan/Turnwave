# Turnwave performance council

**Decision:** Keep ext4 as the preferred opt-in on this laptop, and keep the
lightweight benchmark supervisor. Startup is substantially better in the recorded
runs. Warm speech, thermal behavior, and the lowest workable commit margin
still have open questions. There is no reason to add a second model now.

Six independent reviewers covered storage, speech timing, Windows commit,
GPU settings, experiment validity, and unattended reliability. They read the
source and recorded notebooks; the orchestrator separately ran the live phase
diagnostic, checked its archives, reproduced a transcript race, and verified
the launcher fixes.

## Where the time and memory go

The Windows launcher starts one product server under Ubuntu WSL. Loading the
GGUF and projector determines how soon `/health` returns. Once ready, direct
voice and JARVIS use distinct paths: on a JARVIS tool turn, prerecorded PCM
goes through LFM3 transcription, the assistant dispatches the tool, and the
same LFM3 server synthesizes the resulting text. The capture sink measures
digital PCM, before either a playback device or a listener.

1. **Storage reviewer.** In two runs per path, ext4 reached server readiness
   in **8.22–12.34 s**, versus **38.05–65.34 s** on the Windows mount. The
   hashes and effective launch arguments match; host load and filesystem
   cache state do not. This is a server-readiness result, not UI startup or
   warm reply latency. The standard reuse path now verifies the selected
   Ubuntu model and projector directory, including paths with spaces.
   [Recorded runs](notebooks/2026-12-15_local_efficiency.ipynb) ·
   [Launcher configuration](../docs/CONFIGURATION.md#load-standard-model-files-from-ubuntu-storage)
2. **Speech reviewer.** Five replayed corrections had a median **2.33 s**
   to first captured PCM; five typed corrections had a median **0.16 s**.
   The replayed median included **1.28 s of ASR** and **1.03 s from the TTS
   request to first PCM**. The typed TTS phase was **0.10 s**. For the same
   reply text, the server log shows **0.974 s median** from its TTS request
   warning to slot launch after replay, versus **0.006 s** typed. In all
   five replay cases, the preceding task was cancelled and released in
   that interval. After the cancellation log entry, TTS got the slot in
   **3.4–6.6 ms**. The pinned realtime reader waits up to one second
   before rechecking whether the WebSocket is open when it has no result
   to read. That fits the observed delay; a timestamped server-side close
   event is needed to confirm the cause. The capture sink itself added
   under 1 ms in every correction.
   [Warm phase diagnostic](notebooks/2026-12-15_lookup_phase_profile.ipynb) ·
   [Pinned realtime reader](https://github.com/ggml-org/llama.cpp/blob/dde879bc4f954b809892fd0d660515f42536394a/tools/server/server-realtime.cpp#L831-L880) ·
   [Pinned result wait](https://github.com/ggml-org/llama.cpp/blob/dde879bc4f954b809892fd0d660515f42536394a/tools/server/server-queue.cpp#L549-L558)
3. **Windows memory reviewer.** The 361 MiB saving belongs to the benchmark
   supervisor at import. The latest live probe still added **4.53 GiB** of
   system-wide Windows commit, bottoming at **8.44 GiB** from **12.97 GiB**.
   An 8 GiB start leaves no budget for a further increase before crossing
   the current 8 GiB stop floor. Keep the 12 GiB benchmark start guard;
   neither it nor any single sample establishes a minimum safe threshold.
   [Guard evidence](notebooks/2026-12-15_voicebench_commit_guard.ipynb)
4. **GPU reviewer.** This short probe sampled **2,465 / 4,096 MiB** used
   GPU-wide, but reached **89 °C**, above Turnwave's hot backoff boundary.
   Peak memory is not isolated to LFM3. The thermal result makes a cool
   stock baseline more important than testing more flags today. A smaller
   microbatch is a plausible memory tradeoff if the measured effective stock
   value exceeds 256; it could slow prefill and has not been tested here.
   The archived command did not set it explicitly, and the boot log did
   not expose the effective value.
   [Runtime plan](LAPTOP_PERFORMANCE_PLAN.md#runtime-knobs-to-isolate-after-the-baseline) ·
   [Thermal thresholds](../src/system_health.py)
5. **Replication reviewer.** Do not use four completed launches alone to
   estimate launch reliability. Keep the blocked and interrupted attempts.
   Separate readiness from identity hashing, capture, and actual audible
   playback. Neither the live VoiceBench adapter nor a matched thermal trial
   has completed in these records. The present synthetic recitation is
   useful for phase timing and tool routing, not a listener accuracy score.
6. **Reliability reviewer.** The benchmark guard now checks Windows IPv4
   and IPv6 listener tables as well as the Ubuntu port, preserves a primary
   failure if cleanup also fails, and refuses to treat an unreadable group
   as closed. In a separate offline forced ordering, pressing Stop during
   tool-answer formatting published the old answer marked `[interrupted]`
   with zero TTS calls and zero played samples. The repeated live probe
   covers the earlier, held-lookup boundary; it does not contradict this
   later handoff result. Fresh health-only attach and timeout ownership in
   the interactive launcher remain separate reliability work.
   [Benchmark guard](voicebench_launch.py) · [Tool handoff](../src/assistant_jarvis.py)

## Next experiments, in order

1. **Isolate the slot release after ASR.** Use one instrumented warm session
   with identical output text and fixed TTS settings. Compare TTS after ASR
   with TTS alone. On the client, tag WebSocket readiness, final commit,
   transcript completion, close start/end, TTS headers, and first PCM. On
   the server, correlate task identities with final transcript, disconnect,
   cancellation, release, and subsequent TTS launch. If the disconnect
   wait is confirmed, compare the pinned build against a separate runner
   that wakes the result reader on disconnect. Accept the change only
   when it advances slot release without dropping the final transcript,
   issuing duplicate requests, or breaking Stop. Keep the pinned runner
   as the rollback. A
   20 ms RMS scan at −45 dBFS found roughly 0.65 s of removable edge padding
   in each pilot input if 150 ms margins are retained. An offline detector
   is not a speech-quality gate: test trimmed versus original WAVs in the
   benchmark first, including exact tool arguments, retries, negation, and
   natural speech before changing capture behavior. Keep the untrimmed path
   if the gain is inside warm-run variation or a correct argument is lost.
2. **Get a cool stock baseline before tuning the GPU.** Start the existing
   stock 20-turn preflight only at its 60 °C gate; sample GPU and Windows
   commit through cleanup. Prespecify an in-run thermal stop threshold before
   a long probe and preserve the user-visible error and partial evidence.
   If the stock microbatch is above 256, test `--ubatch-size 256` alone
   after recording the effective buffers. Require ≥100 MiB extra device
   headroom, ≤10% first-audio slowdown beyond stock variation, and no
   correctness or audio regression. Revert by using the unmodified launcher.
3. **Keep ext4 opt-in until the full launch path is replicated.** Alternate
   Windows mount and ext4 launch order and prepare the caches the same way.
   Log server readiness, UI readiness, first captured PCM, commit and all
   blocked attempts independently. Use the plan's ≥15% startup target
   without higher peak commit or fewer completions. Fix and exercise the
   old-reply publication boundary before calling the spoken workflow
   reliable; the product `src/` freeze prevents a runtime change in this
   review. Leave normal startup unchanged if the gain does not replicate.
