import sys
import tomllib
from pathlib import Path

def test_pyproject_parses():
    pyproject_path = Path(__file__).parent.parent / "pyproject.toml"
    assert pyproject_path.exists(), "pyproject.toml not found"
    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)
    
    project = data.get("project", {})
    assert project.get("name") == "turnwave"
    assert project.get("version") == "0.2.0"
    assert project.get("requires-python") == ">=3.12"
    assert project.get("readme") == "README.md"
    assert project.get("license") == {"file": "LICENSE"}

    # Core dependencies matching requirements.txt
    core_deps = project.get("dependencies", [])
    expected_core = [
        "sounddevice>=0.4.6",
        "numpy>=1.26",
        "pywebrtc-audio>=0.2.0",
        "silero-vad>=6.2.0",
        "onnxruntime>=1.20",
        "websocket-client>=1.8,<2",
    ]
    for dep in expected_core:
        assert dep in core_deps, f"Missing core dependency: {dep}"

    # Optional dependency groups
    opt_deps = project.get("optional-dependencies", {})
    expected_groups = [
        "eot",
        "realtime",
        "piper",
        "kokoro",
        "recording",
        "eval",
        "docs",
        "dev",
    ]
    for group in expected_groups:
        assert group in opt_deps, f"Missing optional dependency group: {group}"

    # Verify specific dependencies in groups
    assert "pandas>=2.2" in opt_deps["eot"]
    assert "websocket-client>=1.9" in opt_deps["realtime"]
    assert "piper-tts>=1.8,<2" in opt_deps["piper"]
    assert "kokoro-onnx>=0.6,<1" in opt_deps["kokoro"]
    assert any("PyAudioWPatch" in d for d in opt_deps["recording"])
    assert "faster-whisper==1.2.1" in opt_deps["eval"]
    assert "matplotlib==3.10.0" in opt_deps["docs"]
    assert "pytest>=8.3,<9" in opt_deps["dev"]
