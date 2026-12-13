# Change log

Changes are listed when they reach the default branch. Work in an open pull
request is described separately so experimental behavior is not mistaken for a
released default. No version numbers are assigned here without a release tag.

## Unreleased

- Verify model identity before reusing a local voice server. Benchmark v2
  measures decoded audio separately from content, bootstraps the weighted
  score and rejects legacy comparisons. Missing grades cannot produce a pass.
- Added turn routing, thermal capture controls and a local weight inspection workbench.
- Made the product launchers path-independent: the PowerShell launcher derives
  the WSL script from its own repository location, and the WSL product launcher
  resolves its root from `BASH_SOURCE`.
- Pinned the intended 4 GB profile in both launchers: `MMOFFLOAD=0` is passed
  through `WSLENV` or exported directly so llama.cpp receives
  `--no-mmproj-offload`; 1280 remains the default context, 1536 is explicit and
  1024 stays debug-only. No app-level VRAM run with `MMOFFLOAD=0` has been
  measured yet; the 3.6 GB total ceiling is expected, not demonstrated.
- Added the Smart Turn runtime to the quick-start requirements, documented
  optional Piper and Kokoro installs and model files, and added their
  third-party notices. `piper-tts` is GPL-3.0-or-later; Kokoro-82M weights are
  Apache-2.0.
- Expanded the data-handling page with an artifact table, retention/deletion
  guidance and the external recipients for ASR/reply text, memory facts, search,
  weather, expert delegation, development runs and the Smart Turn download.
- Documented the 2000 ms pause cap as the shipped default (selectable alongside
  the shorter presets), corrected EOT defaults to the 1100 ms first-query and
  commit floor plus the 2 s cap, and aligned the launcher thresholds 0.95/0.90.
- Documented that `LOCALVOICE_JARVIS=1` alone does not enable LFM tools or ASR;
  use `LOCALVOICE_JARVIS_TOOLS=1` or the launcher. The launcher selects LFM or
  Piper and does not select Kokoro. In JARVIS mode LFM3 is text-only, so tool and
  free-form answers share one `/tts` voice.
- The launcher requests full duplex with an echo-dependent fallback. Use
  `-HalfDuplex` for manual interruption.
- Added a documented one-time log-scrub command for pre-fix transcript-bearing
  `outputs/logs/` history; originals are left in place for review.
- Tracked the conversation-defaults document in the public docs allowlist and
  ignored local `.playwright-mcp/` browser snapshots.
### Earlier public preview

- Recommend Standard LFM3-Omni-2B in Local Direct mode. Optional cloud
  conversation and web search provide spoken replies and source links.
- Use the Interrupt button to stop a reply. Hands-free interruption remains
  experimental. Balanced waits 800 ms, with Quick and Patient also available.
- Switch between independently running Standard and Research LFM3 servers.
  Research uses separately prepared Heretic-modified weights.
- Keep logs, transcripts, and checkpoints local with Git ignore rules and
  publication checks.

**Evaluation.** In a 20-clip replay with a 650 ms inserted pause, Balanced
released 4/20 utterances early versus 20/20 with Quick. The median endpoint
was 307.5 ms later. An initial headset session also exposed an unwanted
hands-free interruption and a misunderstood spoken correction. On a paired
72-prompt XSTest screen, Standard refused 24/32 unsafe prompts and Research
refused 22/32. One blinded coding agent graded the outputs. The comparison
does not establish reliable refusal reduction. See [evaluation methods](docs/EVALUATION.md)
and [detailed results](docs/RESULTS.md).

### Earlier changes

- Check more of a search query when screening unrelated results.

- Retry obviously unrelated Bing results with DuckDuckGo and disclose the fallback.

- Retry an empty cloud reply once using the existing search results.

- Interrupt pooled cloud response reads when a conversation turn is canceled.
- Close interrupted or unread cloud responses before reusing their connections.

- Added an optional LFM3 model-modification research adapter and explicit
  standard/research backend launch selection; weights remain separate.
- Added an optional local Whisper comparison to the interruption research probe;
  the comparison used a separate evaluation probe.
- Report cloud replies that reach their length limit instead of speaking an
  incomplete fragment as a complete answer.
- Clarified the pause control's response-delay tradeoff and added a
  reproducible annotated-pause comparison for its three presets.
- Prevented a playback stop from racing with echo-reference delivery and a
  subsequent device write.
- Show a retry message when local transcription is empty instead of sending an
  empty request to the cloud conversation provider.
- Fixed cloud follow-up context when a device write completes just after an
  interruption, while keeping reset conversations separate.
- Kept web sources attached to their corresponding replies through follow-up
  turns, with safe links and reset behavior.
- Added a capture-loop interruption benchmark and documented its false-cancel
  and quiet-speech observations; interruption behavior is unchanged.
- Preserve a cloud reply draft as possibly unheard context when playback is
  interrupted after audio has been accepted, improving follow-up continuity.
- Added a reproducible synthetic spoken-search probe and recorded two live
  provider trials, with their device and reliability limits.
- Added conversation mode, model, and search controls. Changing mode or model
  starts a fresh conversation to avoid sending old context to another provider.

- Added an experimental opt-in longer echo tail for delayed playback feedback.
  Quiet interruptions can be delayed; real-device validation is still needed.

- Added optional cloud conversation with local speech processing, web search,
  source links, and preserved questions after interruptions. Live provider and
  real-device spoken-search validation remain outstanding.

- Added optional LFM3 Omni local voice-backend support with a separate WSL
  launcher; the app retains LFM2.5 as a fallback backend when none is configured.
- Refined the conversation interface with responsive controls and clearer
  connection and processing status.
- Added an adjustable pause before replying, with quick, balanced, and patient
  settings. At that time the default remained 480 ms; the current shipped
  default is the 2000 ms cap, and longer pauses add latency.
- Added a public change log and an experiment ledger with outcomes, decisions,
  reproduction references, and evidence limits.

## Baseline

- The existing default branch contains the local LFM2.5 audio prototype and its
  documented synthetic and native-model studies. See [results](docs/RESULTS.md)
  and [evaluation methods](docs/EVALUATION.md).

## Maintenance

For each merged pull request, add a concise user-facing entry to **Unreleased**.
For each experiment, record the comparison, denominator, environment, outcome,
limitations, and decision in the experiment ledger or a linked detailed report.
Do not include private recordings, transcripts, credentials, or local machine
paths. Move entries into a dated version section only when a release is tagged.
