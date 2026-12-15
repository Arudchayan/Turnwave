from pathlib import PurePosixPath
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks import voicebench_launch as launcher


def measurement():
    probe = Mock()
    probe.sample.return_value = SimpleNamespace(headroom_bytes=launcher.START)
    return probe


def test_probe_refuses_a_windows_only_listener(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "listener", lambda *_: False)
    monkeypatch.setattr(launcher, "host_listening", lambda: True)
    start = Mock(side_effect=AssertionError("An existing listener owns the port"))
    monkeypatch.setattr(launcher.subprocess, "Popen", start)
    record = {}
    with pytest.raises(RuntimeError, match="already has a listener"):
        launcher.run([], tmp_path, PurePosixPath(launcher.MODEL_DIR), measurement(), record)
    assert "launcher" not in record
    start.assert_not_called()


def test_probe_preserves_runtime_and_cleanup_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "listener", lambda *_: False)
    monkeypatch.setattr(launcher, "host_listening", lambda: False)
    monkeypatch.setattr(launcher, "healthy", lambda: True)
    monkeypatch.setattr(launcher.subprocess, "Popen", Mock())
    monkeypatch.setattr(launcher, "stop_owned", Mock(side_effect=subprocess.TimeoutExpired("WSL", 5)))
    probe = measurement()
    probe.child.side_effect = RuntimeError("Headroom dipped during identity collection")
    record = {}
    with pytest.raises(RuntimeError, match="Headroom dipped during identity collection"):
        launcher.run([], tmp_path, PurePosixPath(launcher.MODEL_DIR), probe, record)
    assert "WSL" in record["cleanup_failure"]
