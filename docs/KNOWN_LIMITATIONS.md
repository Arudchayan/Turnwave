# Known limitations

This is a research prototype, not a claim of universally reliable conversation.

- A natural pause can end a turn too early. The shipped LFM3 path waits 1100 ms
  for the first Smart Turn query, re-queries every 200 ms, will not commit before
  1100 ms, and caps the wait at 2.0 s; a confident score after that floor
  releases the turn sooner. The launcher recommends first 0.95 / later 0.90
  thresholds; the timing floor, not the threshold alone, is what prevents
  sentence-pause splits. The pause selector changes the cap. This is better than
  fixed silence but not a guarantee that a pause was understood. The reversible
  floor is the default: it preserves short backchannels up to 450 ms and commits
  sustained speech after 500 ms.
- The 4 GB RTX 3050 is thermally limited. Under sustained load it can settle
  near 600 MHz at 83-90 °C. The 2B model may then generate audio slower than
  real time: first sound can exceed 1.6 s (the saved 20-turn run reached 3.91 s)
  and mid-reply gaps can appear. A cooling pad, clean fan or closing other GPU
  apps is the practical fix; the UI's temperature chip warns at 85 °C.
- The local realtime conversation is bounded to an 8-turn context window. The
  app reopens the websocket before llama.cpp can overflow, so the model stays
  loaded but older turns leave the model's context. The transcript remains in
  the UI. A text summary across resets is not implemented yet. The 40-turn
  client soak is a transport/turn-completion count, not a semantic audit.
- Context policy: 1280 is the 4 GB default/fallback, 1536 is the validated
  direct-audio setting and must be selected explicitly, and 1024 is debug-only.
  The smaller context did not meet or establish a 3.6 GB total ceiling: peaks
  without `MMOFFLOAD=0` were 3685 MiB (1536, 40-turn direct soak), 3732 MiB
  (1536, 20-turn app soak), 3731 MiB (1280) and 3759 MiB (1024). No measured
  app-level run has used `MMOFFLOAD=0`, so the ceiling is expected, not
  demonstrated. Reducing context saves only about 2 MiB from 1280 to 1024;
  closing the UI browser and background GPU apps remains the practical way to
  lower total VRAM.
- Playback starts from a 300 ms adaptive prebuffer (250-350 ms by path, growing
  to 800 ms after an underflow). It reduces underflows but
  cannot make a thermally throttled model generate faster than real time.
- Speaker echo, quiet speech, room acoustics and device routing affect genuine
  and false interruption detection. Headphones are more predictable.
- With `-HalfDuplex` or automatic fallback, microphone input is discarded while
  playback is active and for the echo tail, so spoken barge-in is unavailable
  during a reply. The launcher requests experimental full duplex for a measured
  echo-cancellation setup. During playback, capture decisions are suppressed
  only while `front.update()` is still collecting the minimum ERLE evidence;
  before any playback the microphone remains usable so a voice-only first turn
  is accepted. It is downgraded when ERLE is below 15 dB.
- At or above `LOCALVOICE_THERMAL_BACKOFF_C` (default 85 C), a turn waits up to
  `LOCALVOICE_THERMAL_BACKOFF_S` (default 2 s) before starting and logs
  `thermal_backoff`. This is a safety valve for sustained load; normal turns do
  not pause. The soak reports `thermal_comfort_ok` against the 88 C warning
  band and `thermal_collapse_ok` against the real failure boundary: 95 C, or a
  sustained clock/latency collapse. A continuous max-length stress may exceed
  the comfort band; the normal 30-turn conversation stayed at 88 C.
- llama.cpp b12032 can abort the native server when a realtime conversation no
  longer fits in the configured context. The app and `LFM3Client` both reopen
  the context after eight successful turns; do not remove those guards or run a
  longer context without re-testing this build.
- The Smart Turn sidecar is enabled by default on the reversible LFM3 path, but
  it was evaluated on public English pauses, not this app's microphone or room.
  The 2 s timeout is a measured trade-off, not a guarantee that a pause was
  understood; a missing model falls back to the 800 ms silence endpoint, and a
  mid-run scorer failure uses the 1120 ms first-query floor.
- The optional LFM3-Audio-2B realtime path has only a single local smoke test.
  Controlled latency, long-session context growth and real-device behavior are
  unverified. Reconnecting after an interruption resets the realtime
  conversation context.
- A clean output queue does not guarantee intelligible speech. Generated text
  can disagree with generated audio, and correct content is a separate question.
- Exact instructions, attribution and conversation memory can fail. Interruptions
  reset the local audio model context for recovery; in cloud-agent mode,
  recognized requests are retained. If playback started, the generated draft
  is retained with an explicit warning to the model that it may not have been
  heard in full. Actual heard words are not known, and the model may still
  mishandle that uncertainty.
- Cloud conversation and web search depend on external network reachability,
  provider quotas and search-result quality. OpenCode Go is described by the
  provider as intended for coding-agent traffic and enforces account usage
  limits; DuckDuckGo HTML search is a keyless fallback that can be rate-limited
  or challenged by upstream bot filters.
- First-audio timings exclude endpointing unless explicitly measured otherwise.
- Offline content benchmarks must grade generated speech separately from the
  model's text. Independent recognition can also be wrong, particularly on short
  or unclear clips; preserve disagreements for listening review. A completed-WAV
  content test bypasses microphone endpointing, echo and interruption behavior.
- Windows/WSL and the external native runner/toolchain are the intended setup.
  Hardware support and dependency installation need validation on each machine.
- Model weights and native binaries are not distributed here. Research scripts
  may require prior local artifacts that are intentionally not published.
- Local hash-verified copies protect against some accidental loss, not loss of
  both storage locations. Device-write success is not proof of acoustic playback.

- The 1280-token Stark run peaked at 3731 MB total VRAM and 82 C. The
  1024-token rerun stopped at turn 19/20 with no summary; VRAM peaked at 3759 MB
  at row 6 and temperature at 85 C at row 11, not at the stop. No measured run
  has used `MMOFFLOAD=0`, so the 3.6 GB ceiling is not demonstrated. The 1024
  run produced no measured VRAM win over 1280 (about 2 MiB), and is debug-only,
  never a product default. Its first-sound distribution
  across the
  19 logged rows is selective: p50 5.14 s, p95 10.17 s, max 21.85 s. Only
  `outputs/loopback/stark_loud_run.log` records those attempts. The UI browser
  and desktop are part of the total `nvidia-smi` figure; the server/process
  share is smaller.
- The 1280 Stark run was not a semantic pass despite 0 app errors. The intended
  prompt audit found roughly 16/20 prompts understood, 7 tool invocations with
  only 3 completed, 37 submissions, 18 cancellations and 2 playback underflows
  in the app event log. Its 45 ms gap figure is a playback write gap, not
  inter-turn silence.
  The earlier 9/20-understood and 3/10-expected-tool counts were a stale-row
  artifact: the analyzer read the last transcript pair from `/api/state`, which
  could repeat the previous turn. The 0-error counter means no transport/turn
  exception, not successful understanding.
- A saved 20-turn, 1536-context app-soak run (`outputs/loopback/run.json`)
  advanced all 20 turns without a transport error, but it was not 20/20
  successful. Turns 5 and 15 returned "I didn't hear you" after the 350 ms
  backchannel probes, and turn 20 recorded a floor commit. The same file shows
  3732 MB VRAM, 87 C, playback gap p95 349 ms (max 524 ms) and first sound up
  to 3.91 s. Do not cite the earlier "20/20, 3.77 GB, 83 C" summary.
- JARVIS voice input adds a separate ASR pass for tool routing. It adds roughly
  a second to first sound and can truncate long prompts when the next synthetic
  snippet starts inside the playback echo tail. The 1024-token rerun used
  normalized prompts and a 2.5 s inter-turn gap but stopped at 19/20 with no
  summary; the app's normal LFM audio path (`LOCALVOICE_JARVIS=0`) remains the
  faster, direct-audio option.
- In JARVIS mode LFM3 is text-only and both tool and free-form answers go
  through LFM `/tts`, so they share one voice. This LFM3 build reports
  `the model has no voice conditioning, the speaker file is ignored`, so the
  captured `speaker_ref_b64` and `LOCALVOICE_CAPTURED_SPEAKER_REF` cannot pin
  that voice. It uses the model's default TTS voice and can differ from the
  direct-audio realtime voice.
- The 2B model can ramble. The JARVIS text path caps generation at 192 tokens;
  earlier 512-token runs produced 18-90 s replies. The cap is a brevity/stability
  trade-off, not a quality guarantee.

Automated tests check application behavior using simulated faults and generated
fixtures. Real-device acceptance remains necessary. Private recordings, personal
session notes and historical transcripts are excluded from publication.
