"""Tests for VoiceBackend runtime protocol and client compliance."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from client import ServerClient
from lfm3_client import LFM3Client
from realtime_client import RealtimeClient
from voice_protocol import REQUIRED_VOICE_BACKEND_METHODS, VoiceBackend, verify_voice_backend


def test_lfm3_client_conforms_to_voice_backend():
    client = LFM3Client()
    assert isinstance(client, VoiceBackend)
    assert verify_voice_backend(client) is True


def test_realtime_client_conforms_to_voice_backend():
    client = RealtimeClient()
    assert isinstance(client, VoiceBackend)
    assert verify_voice_backend(client) is True


def test_server_client_conforms_to_voice_backend():
    client = ServerClient()
    assert isinstance(client, VoiceBackend)
    assert verify_voice_backend(client) is True


def test_object_raises_type_error():
    with pytest.raises(TypeError) as excinfo:
        verify_voice_backend(object())
    assert "does not satisfy VoiceBackend" in str(excinfo.value)


def test_incomplete_client_raises_type_error():
    class IncompleteClient:
        def chat_turn(self, wav_bytes, turn, first=False, on_audio=None, **kwargs):
            return ""

    incomplete = IncompleteClient()
    assert not isinstance(incomplete, VoiceBackend)
    with pytest.raises(TypeError) as excinfo:
        verify_voice_backend(incomplete)
    assert "missing or non-callable method" in str(excinfo.value)


def test_non_callable_attribute_raises_type_error():
    class DummyClient:
        chat_turn = None
        tts = lambda self, t, trn, on_a=None: ""
        close = lambda self: None
        rolling_context_summary = lambda self: ""
        clear_rolling_context = lambda self: None
        preserve_rolling_context_on_next_first = lambda self: None
        note_user_transcript = lambda self, t: None

    dummy = DummyClient()
    with pytest.raises(TypeError) as excinfo:
        verify_voice_backend(dummy)
    assert "does not satisfy VoiceBackend" in str(excinfo.value)


def test_server_client_rolling_context_defaults():
    client = ServerClient(rolling_context=False)
    assert client.rolling_context is False
    assert client._rolling_turns == []
    assert client._preserve_rolling_on_first is False
    assert client._pending_user_transcript == ""
    assert client.rolling_context_summary() == ""


def test_server_client_rolling_context_summary_when_active():
    client = ServerClient(rolling_context=True)
    assert client.rolling_context_summary() == ""

    client._rolling_turns.append("- User: Hello")
    client._rolling_turns.append("- Assistant: Hi there!")
    summary = client.rolling_context_summary()
    assert summary == "Prior conversation context:\n- User: Hello\n- Assistant: Hi there!"


def test_server_client_clear_and_preserve_rolling_context():
    client = ServerClient(rolling_context=True)
    client._rolling_turns.append("- User: Ping")
    client.preserve_rolling_context_on_next_first()
    assert client._preserve_rolling_on_first is True

    client.note_user_transcript("Spoken query")
    assert client._pending_user_transcript == "Spoken query"

    client.clear_rolling_context()
    assert client._rolling_turns == []
    assert client._preserve_rolling_on_first is False
    assert client._pending_user_transcript == ""


def test_server_client_note_user_transcript():
    client = ServerClient(rolling_context=True)
    client.note_user_transcript("Spoken query before turn")
    assert client._pending_user_transcript == "Spoken query before turn"

    client._rolling_turns.append("- Assistant: Answer")
    client.note_user_transcript("Spoken query after turn")
    assert "- User: Spoken query after turn | Assistant: Answer" in client._rolling_turns[-1]


def test_server_client_close_is_noop():
    client = ServerClient()
    client.close()  # should not raise any exceptions
