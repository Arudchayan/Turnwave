import pytest
import turnwave
import turnwave.core
import turnwave.audio
import turnwave.backends
import turnwave.backends.legacy
import turnwave.plugins
import turnwave.server

def test_imports_and_version():
    assert turnwave.__version__ == "0.2.0"
    assert turnwave.TurnwaveConfig is not None
    assert turnwave.core.Job is not None
    assert turnwave.core.Turn is not None
    assert turnwave.core.FloorStateMachine is not None
    assert turnwave.core.CompletionPolicy is not None
    assert turnwave.core.EndOfTurnDetector is not None
    assert turnwave.core.Assistant is not None
    assert turnwave.audio.Mic is not None
    assert turnwave.audio.Player is not None
    assert turnwave.backends.LFM3Client is not None
    assert turnwave.backends.RealtimeClient is not None
    assert turnwave.server.Handler is not None
    assert turnwave.server.UI_PORT is not None

def test_plugins():
    assert turnwave.plugins.AVAILABLE_PLUGINS == ("agent", "self_improve", "jarvis", "session_archive")
    for plugin_name in turnwave.plugins.AVAILABLE_PLUGINS:
        mod = turnwave.plugins.load_plugin(plugin_name)
        assert mod is not None
    
    with pytest.raises(ValueError):
        turnwave.plugins.load_plugin("invalid")

def test_legacy_backend():
    assert turnwave.backends.legacy.LEGACY_BACKEND_ID == "lfm25-audio-1.5b"
    assert turnwave.backends.legacy.LEGACY_DEPRECATED is True
    assert turnwave.backends.legacy.ServerClient is not None
