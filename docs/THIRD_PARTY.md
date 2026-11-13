# Third-party components

Turnwave's application code and documentation use the [MIT license](../LICENSE).
Models, native runners and dependencies retain their own licenses. The
llama.cpp notice for source included in the patches is preserved in
[third-party notices](../THIRD_PARTY_NOTICES.md).

| Component | Role | Source / terms to review |
| --- | --- | --- |
| Heretic | Optional model-modification research tool | [Upstream project and license](https://github.com/p-e-w/heretic) |
| OpenCode | Optional cloud conversation, search-assisted answers and development runs | [OpenCode](https://opencode.ai/), [Go privacy terms](https://opencode.ai/v2/docs/console/go/#privacy) |
| Open-Meteo | Weather and place geocoding for the local weather tool | [Open-Meteo](https://open-meteo.com/), [terms](https://open-meteo.com/en/terms) |
| Brave Search | Optional search provider when a key is configured | [Search API](https://api-dashboard.search.brave.com/app/documentation/web-search/get-started), [terms](https://brave.com/terms-of-service/) |
| DuckDuckGo HTML / Bing RSS | Keyless search fallbacks | [DuckDuckGo](https://duckduckgo.com/), [Bing](https://www.bing.com/) terms |
| Wikipedia / Wikimedia | Search fallback when a web search returns no usable results | [Wikimedia](https://www.wikimedia.org/), [API terms](https://www.mediawiki.org/wiki/API:Etiquette) |
| Piper TTS and voices | Optional CPU JARVIS voice (`-JarvisVoice`) | [piper-tts](https://pypi.org/project/piper-tts/) and [Piper](https://github.com/OHF-Voice/piper1-gpl) are GPL-3.0-or-later; voice models carry their own terms |
| Kokoro-82M and kokoro-onnx | Optional CPU JARVIS voice for direct app launches | [Kokoro-82M weights and voices](https://huggingface.co/hexgrad/Kokoro-82M) are Apache-2.0; [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) is MIT; [onnx](https://github.com/onnx/onnx) is Apache-2.0 |
| Hugging Face Hub / Transformers | Smart Turn model download and feature extraction | [Hugging Face Hub](https://huggingface.co/docs/huggingface_hub), [Transformers](https://github.com/huggingface/transformers) |
| LiquidAI LFM2.5-Audio-1.5B | Legacy direct audio input/output model | [Model card](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B), [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B/blob/main/LICENSE) |
| LiquidAI LFM3-Omni-2B | Default local audio model | [Model card](https://huggingface.co/LiquidAI/LFM3-Omni-2B), [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/blob/main/LICENSE) |
| LiquidAI LFM3-Audio-2B | Optional realtime audio model | [Model card](https://huggingface.co/LiquidAI/LFM3-Audio-2B), [license](https://huggingface.co/LiquidAI/LFM3-Audio-2B/blob/main/LICENSE) |
| llama.cpp Liquid audio integration | Legacy LFM2.5 native GGUF runner; local derived patches | [PR 18641](https://github.com/ggml-org/llama.cpp/pull/18641), [upstream license at pinned source](https://github.com/ggml-org/llama.cpp/blob/ec9d1fdd9cc18643c5e161b65b8053f6f6f34a4b/LICENSE) |
| llama.cpp b12032 or newer | Default LFM3 realtime and speech runner; also the optional LFM3-Audio-2B transport | [Upstream](https://github.com/ggml-org/llama.cpp), [license](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) |
| livekit/eot-bench-data | Public English conversational pauses for the EOT diagnostic | [Dataset](https://huggingface.co/datasets/livekit/eot-bench-data), CC BY 4.0 |
| Smart Turn v3.2 | End-of-turn ONNX classifier, default on the LFM3 path | [Model](https://huggingface.co/pipecat-ai/smart-turn-v3), BSD-2-Clause |
| pywebrtc-audio | Echo processing wrapper | [Project](https://pypi.org/project/pywebrtc-audio/) and installed distribution notices |
| Silero VAD | Voice activity detection | [Upstream](https://github.com/snakers4/silero-vad) |
| ONNX Runtime | CPU inference runtime | [Upstream](https://github.com/microsoft/onnxruntime) |
| sounddevice / PortAudio, NumPy | Device I/O and arrays | [sounddevice](https://python-sounddevice.readthedocs.io/), [PortAudio](https://www.portaudio.com/), [NumPy](https://numpy.org/) |
| websocket-client | Local LFM3 realtime transport | [Project and license](https://github.com/websocket-client/websocket-client) |

Models, native binaries, voice weights and vendored dependency distributions are
not included. Obtain them separately and retain applicable notices.
`requirements-piper.txt` installs `piper-tts`, which is GPL-3.0-or-later;
`requirements-kokoro.txt` installs MIT/Apache-2.0 packages, while the Kokoro-82M
weights and `voices-v1.0.bin` are Apache-2.0. Piper and Kokoro voice assets can
carry voice-specific terms in addition to the code license; review both before
redistributing audio. The native source pin is
`ec9d1fdd9cc18643c5e161b65b8053f6f6f34a4b`; model asset hashes used by the
illustrative replies are recorded in [examples.json](../research/examples/examples.json).

## Research evidence

The two response WAVs are genuine generated output from neutral, authored
fictional scenarios, included for research documentation with model attribution.
They contain no human recording. Microsoft SAPI-rendered input WAVs are not
included. Uses of model-generated audio are subject to the model's terms.

The EOT diagnostic used the English validation split of
[`livekit/eot-bench-data`](https://huggingface.co/datasets/livekit/eot-bench-data)
(CC BY 4.0) and Smart Turn v3.2 (BSD-2-Clause). Only aggregate counts, scores
and source hashes are published; the dataset audio is not redistributed.

The capture comparison used two LibriSpeech utterances from the Hugging Face
`hf-internal-testing/librispeech_asr_dummy` fixture at revision
`5be91486e11a2d616f4ec5db8d3fd248585ac07a`. The source lineage is
[LibriSpeech / OpenSLR 12](https://www.openslr.org/12), which states CC BY 4.0;
the fixture card itself does not declare a license. Only numerical observations
and source identifiers are published here, not those human-read recordings.

The adapted content slice used [VoiceBench](https://github.com/MatthewCYM/VoiceBench)
inputs at revision `b02edcef1330480be3a11bd6f7434ac32f05ad08`, with IFEval and
OpenBookQA scoring concepts. Source dataset prompts and audio are not redistributed.
This is not an official full benchmark submission. Semantic detector studies used
[Namo](https://huggingface.co/videosdk-live/Namo-Turn-Detector-v1-English) and
[Turn-1-mini](https://huggingface.co/p99lab/turn-1-mini); output transcription used
[faster-whisper base.en](https://huggingface.co/Systran/faster-whisper-base.en).
Frozen revisions are in the public evidence JSON. Review each upstream's terms
before obtaining assets or rerunning studies.
