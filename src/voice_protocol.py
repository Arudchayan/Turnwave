"""Runtime protocol and verification helpers for voice backends."""
from typing import Any, Protocol, runtime_checkable

CORE_VOICE_BACKEND_METHODS = (
    "chat_turn",
    "tts",
    "close",
    "rolling_context_summary",
    "clear_rolling_context",
    "preserve_rolling_context_on_next_first",
    "note_user_transcript",
)

REQUIRED_VOICE_BACKEND_METHODS = CORE_VOICE_BACKEND_METHODS


@runtime_checkable
class VoiceBackend(Protocol):
    """Formal runtime protocol contract for Turnwave voice backends.

    All voice clients implement the core conversational lifecycle: streaming
    chat turns, synthesis (TTS), clean shutdown, and rolling context state.
    Full-duplex HTTP clients (LFM3Client, ServerClient) also provide standalone
    ASR (asr_text), while conversational WebSocket transports (RealtimeClient)
    process audio end-to-end.
    """

    def chat_turn(self, wav_bytes: bytes, turn: Any, first: bool = False, on_audio: Any = None, **kwargs: Any) -> str: ...

    def asr_text(self, wav_bytes: bytes, turn: Any = None) -> str: ...

    def tts(self, text: str, turn: Any, on_audio: Any = None) -> str: ...

    def close(self) -> None: ...

    def rolling_context_summary(self) -> str: ...

    def clear_rolling_context(self) -> None: ...

    def preserve_rolling_context_on_next_first(self) -> None: ...

    def note_user_transcript(self, text: str) -> None: ...

    @classmethod
    def __subclasshook__(cls, other: type) -> bool:
        """Structural check allowing both full backends and realtime audio-only backends."""
        return all(callable(getattr(other, m, None)) for m in CORE_VOICE_BACKEND_METHODS)


def verify_voice_backend(client: object) -> bool:
    """Verify that an object satisfies the VoiceBackend runtime protocol.

    Checks isinstance(client, VoiceBackend) and verifies each required method
    is callable. Raises a descriptive TypeError on failure.
    """
    if not isinstance(client, VoiceBackend):
        missing = [
            m for m in CORE_VOICE_BACKEND_METHODS
            if not callable(getattr(client, m, None))
        ]
        if missing:
            raise TypeError(
                f"Object of type '{type(client).__name__}' does not satisfy VoiceBackend: "
                f"missing or non-callable method(s): {', '.join(missing)}"
            )
        raise TypeError(
            f"Object of type '{type(client).__name__}' does not satisfy VoiceBackend protocol"
        )
    for method_name in CORE_VOICE_BACKEND_METHODS:
        attr = getattr(client, method_name, None)
        if not callable(attr):
            raise TypeError(
                f"Object of type '{type(client).__name__}' has non-callable attribute '{method_name}'"
            )
    return True
