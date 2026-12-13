# Data handling

Turnwave is local-first, but it is not offline-only. The default conversation
path keeps audio and inference on this machine. Optional cloud conversation,
search, expert delegation, development runs and the first Smart Turn download
send data to external services, as described below. This page lists the local
artifacts the app and launcher can create and what leaves the machine.

## Local artifacts

Paths are relative to the repository root. Most runtime state is under
`outputs/`, which is ignored by Git. JSONL diagnostics redact transcript-like
fields on disk by default. Setting `LOCALVOICE_LOG_TRANSCRIPTS=1` deliberately
writes ASR text and replies to both JSONL files, so enable it only for a run
whose disk output you are prepared to handle. Memory files, session archives
and native server logs can contain sensitive text in either mode.

| Artifact | Created | Contents | Sensitivity |
| --- | --- | --- | --- |
| `outputs/logs/app.jsonl` and rotated `app.jsonl.<timestamp>.<id>` files | Normal app launch | Timings, device and state changes, errors, tool names and event counts. Transcript-like fields (ASR text, replies, search queries/results, expert notes) are redacted on disk by the history handler unless `LOCALVOICE_LOG_TRANSCRIPTS=1`; that flag writes the text to this file. | Private. Errors and device names can still be identifying. Opt-in and older pre-fix files may contain free text; see [scrub pre-fix logs](#scrub-pre-fix-logs). |
| `outputs/logs/traces.jsonl` and rotated history | Normal app launch | One structural record per finished turn: status, timings, tool calls, cancellation, playback checks. Text-bearing fields are omitted when text logging is off. With `LOCALVOICE_LOG_TRANSCRIPTS=1`, request and reply text is written to this file too. | Private. The opt-in flag writes transcript text to disk. Older pre-fix files may also contain text. |
| `outputs/logs/jarvis_memory.json` | `-Jarvis`/`-JarvisVoice`, or `LOCALVOICE_JARVIS=1` | Up to 50 remembered facts or preferences. Facts are available through the local `recall` tool; they are not automatically inserted into every JARVIS prompt. Companion files may contain merged facts, and cloud-agent mode can load them. | Private. Facts persist across restarts until you clear memory or delete the files. |
| `outputs/logs/agent_memory.json` | Cloud-agent mode | Up to 50 remembered facts or preferences. The newest facts are included in the system prompt sent to OpenCode or a custom endpoint. The app may mirror JARVIS facts into this file. | Private. Facts are disclosed to the selected cloud provider and persist until edited, cleared or deleted. |
| `outputs/logs/underneath_memory.json` | When the underneath provider's `remember` tool saves a fact | Up to 50 facts or preferences, separate from JARVIS and cloud-agent memory. | Private. Facts persist across restarts and provider changes. |
| `outputs/logs/lfm_voice_ref.wav` | Startup audio warmup when the local model returns audio | A short generated model-voice reference captured from a synthetic warmup request, not microphone input. It may be sent as `speaker_ref_b64`; this b12032 `/tts` build reports that the speaker file is ignored. An explicit `LOCALVOICE_SPEAKER_REF` may point at another local WAV; paths are size-capped and must decode as WAV. Set `LOCALVOICE_TTS_SPEAKER_REF=0` to disable sending a reference. | Generated audio; treat as a voice sample. Enabled session archives keep `speaker_ref_b64` verbatim. |
| `outputs/text-acceptance*/` | User-started `scripts/text_acceptance.py` | Prompts, model and tool answers, per-case scores, memory fixture, server properties and source hashes. The script never opens a microphone, speaker or TTS endpoint. | Private. Answers contain the test prompts and model output; delete after review. |
| `outputs/text-soak*/` | User-started `scripts/text_soak.py` | Long-conversation prompts, answers, per-turn latency/tool/memory rows, GPU samples and source hashes. No audio device or TTS endpoint is opened. | Private. Answers contain the test prompts and model output; delete after review. |
| `outputs/turnwave-server.log`, `outputs/turnwave-server.err` | `scripts/start_turnwave.ps1` when it starts WSL | Native server stdout/stderr: startup details, request metadata, model messages, generated text and errors, depending on the runner. | Private. Native logs can contain conversation text even when app text logging is off. |
| `outputs/sessions/<name>/` or another `LOCALVOICE_RECORD_SESSION` directory | Only when session recording is explicitly enabled | Per-turn `input.wav`, request fields (URLs and secret-like fields sanitized; `speaker_ref_b64` preserved), `requests.json`/cover request files, `generated.f32`/`generated.wav`, `cover.f32`/`cover.wav`, `generation.json`, `playback.json`, status and hashes; session provenance. | Highly sensitive: microphone audio, generated speech, cover speech, request text, synthesized voice reference and transcript-like text. Record only with participants' knowledge. |
| `outputs/self-improvement/<run-id>/` | User-started development run | `request.json`, OpenCode JSONL logs, baseline and candidate pytest logs, review diffs, `result.json` and a detached Git worktree. | Private. Contains the user request, repository content read by the model, prompts, completions and test output. |
| Browser `localStorage` | Guided-testing page | Per-arm test results and the selected arm, stored in the browser profile for that origin. | Local browser data. Clear site data to remove it; it is not uploaded automatically. |
| `.playwright-mcp/` | Development browser automation | Optional screenshots, snapshots, traces and downloaded page data. | Development-only and ignored by Git; snapshots can contain page text or transcript content. Delete when no longer needed. |

`outputs/` is ignored by Git as a whole. Do not force-add runtime data. The
repository's publication guard rejects known private paths even if they are
forced into the index, but it is a heuristic, not a content sanitizer.

## What leaves the machine

### Default local path

Microphone audio and synthesized speech stay on the loopback voice server. The
app does not send conversation content to a cloud model unless a cloud agent is
selected. Installing models and dependencies, and the first use of Smart Turn,
contact external services. Smart Turn uses `huggingface_hub` to download
`pipecat-ai/smart-turn-v3` (`smart-turn-v3.2-cpu.onnx`) and its feature
configuration, then runs locally with ONNX Runtime.

### Cloud conversation and search

The Windows launcher clears `LOCALVOICE_AGENT` but preserves
`LOCALVOICE_UNDERNEATH`. In JARVIS tools mode, configuring `opencode-go`,
`opencode-zen` or `custom` there lets a keyword-based router send search
and harder questions to that provider. The same text and search disclosures
below apply. On routed turns, the system prompt includes up to eight of the
newest facts from `underneath_memory.json`. Switching underneath providers
can therefore share previously saved facts with the new provider. Leave
`LOCALVOICE_UNDERNEATH` unset to disable this route.

When `LOCALVOICE_AGENT=opencode-go`, `opencode-zen` or `custom` is active, the
recognized request text and recent conversation are sent to that provider. The
prompt can also include:

- the current modality (spoken/transcribed or typed), recent local time and a
  cached local hardware snapshot;
- up to eight saved memory facts from `agent_memory.json`;
- results from local tools such as time, weather or system status;
- search queries and returned snippets, titles and links;
- expert-delegation briefs, and the expert model's returned notes.

The raw microphone audio is not sent to the cloud conversation model. It is sent
to the configured voice server for transcription, and reply text is sent there
for synthesis. If that voice server is remote rather than loopback, audio and
synthesis requests leave the machine in either mode.

Search requests can go to Brave (when a key is configured), DuckDuckGo HTML,
Bing RSS, or Wikipedia as a DuckDuckGo fallback. Local weather and geocoding
requests go to Open-Meteo. A custom `LOCALVOICE_CUSTOM_ENDPOINT` receives the
same conversation content as the built-in providers. Each service has its own
retention, logging and privacy terms. `LOCALVOICE_AGENT` is off by default.

### Development runs

The development agent sends the user's request, a small allowlisted summary of
diagnostic metadata and the repository files the selected model chooses to read
to the OpenCode provider. Prompts, completions, test logs, diffs and the
worktree remain under `outputs/self-improvement/`. The transcript is not sent
automatically. These runs are user-started and are not an OS sandbox; generated
tests run with your user permissions and may access files or the network.

API keys are read from the application process environment. The app does not
deliver them to the browser or intentionally write them to diagnostics, but
native logs and error messages can include request data.

## Text logging and redaction

The app's default is `LOCALVOICE_LOG_TRANSCRIPTS=0`. New `app.jsonl` and
`traces.jsonl` records omit user/reply/source fields and redact transcript-like
keys while keeping timing, status, counts and tool names. Setting
`LOCALVOICE_LOG_TRANSCRIPTS=1` disables redaction for both the in-memory ring,
the app API responses and both JSONL history handlers: ASR text, replies,
search text and expert notes are written to disk in clear text. Use the flag
only for a measurement run with a known retention window, and scrub or delete
the resulting files afterwards. Explicit `Diagnostics(redact=...)` choices made
by an embedding application are respected.

Session archives are separate and always contain the data listed above when
recording is enabled.

Redaction is not a guarantee that every free-text field is gone. Error strings,
device names, source URLs and native server logs can still contain identifying
or conversation-related data. Treat the whole `outputs/` tree as private.

## Scrub pre-fix logs

Logs written before the redaction fix, and any log written with
`LOCALVOICE_LOG_TRANSCRIPTS=1`, can contain ASR text, replies, search text and
expert notes. This one-time migration writes scrubbed copies under
`outputs/logs-scrubbed/`; it does not modify or delete the originals. Stop the
app before running it, review the copies, then delete originals manually if
they are no longer needed. The migration skips memory JSON files, rotated
memory backups and session archives; review or delete those separately.

```powershell
@'
import json
from pathlib import Path

SENSITIVE = {
    "answer", "asr", "asr_text", "command", "content", "expert", "expert_notes",
    "expert_text", "messages", "notes", "output_text", "prompt", "query",
    "reply", "reply_text", "response_text", "search", "search_query",
    "search_text", "source", "sources", "source_text", "speech", "spoken",
    "text", "transcript", "transcripts", "transcription", "utterance",
    "user", "user_text",
}
SUFFIXES = ("_notes", "_prompt", "_query", "_reply", "_text", "_transcript")


def scrub(value):
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            lowered = str(key).lower()
            cleaned[key] = ("[redacted]" if lowered in SENSITIVE
                            or lowered.endswith(SUFFIXES) else scrub(item))
        return cleaned
    if isinstance(value, list):
        return [scrub(item) for item in value]
    return value


source = Path("outputs/logs")
target = Path("outputs/logs-scrubbed")
target.mkdir(parents=True, exist_ok=True)
for path in sorted(source.glob("*.jsonl*")):
    destination = target / path.name
    records = changed = unparsed = 0
    with path.open(encoding="utf-8") as incoming, destination.open(
            "w", encoding="utf-8") as outgoing:
        for line in incoming:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                outgoing.write(line)
                unparsed += 1
                continue
            cleaned = scrub(record)
            outgoing.write(json.dumps(cleaned, ensure_ascii=True) + "\n")
            records += 1
            changed += cleaned != record
    print(f"{path} -> {destination}: {records} records, "
          f"{changed} changed, {unparsed} unparsed lines")
'@ | python -
```

The command handles `app.jsonl`, `traces.jsonl` and their rotated history. It
skips memory JSON files and session archives because those are not line-oriented
logs; review or delete them separately.

## Retention and deletion

There is no automatic retention or deletion policy. `app.jsonl` and
`traces.jsonl` rotate at about 2 MB into timestamped files and keep the older
files. Memory files persist until changed. Session archives and development
runs persist until you remove them. The scrub command above leaves originals in
place and writes copies under `outputs/logs-scrubbed/`; delete either set
manually after review.

To delete local app data:

1. Stop the app and any WSL voice server you started.
2. Remove the specific log, memory, archive or development-run files, or the
   whole `outputs/` tree if you do not need any of it. This includes any
   `outputs/logs-scrubbed/` copies. To erase underneath memory, delete
   `outputs/logs/underneath_memory.json`. Disabling the route or deleting
   `jarvis_memory.json` and `agent_memory.json` leaves this file intact.
3. Clear the site's browser storage if you used the guided-testing page.
4. Remove `.playwright-mcp/` if development browser snapshots are no longer
   needed.

Deleting a file does not remove copies from backups, filesystem snapshots, cloud
provider logs, or Git history. Archived sessions and exported evidence may
already have been copied elsewhere. Keep each recording in its own directory and
review it before sharing.

## Shared examples

The repository contains two generated replies to fictional synthetic prompts,
alongside numerical summaries and figures. No participant recordings, original
synthetic input WAVs, benchmark audio or raw session requests are included.
The [publication guide](PUBLICATION.md) describes content review and asset
checks.
