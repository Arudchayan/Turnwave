import sys
from pathlib import Path
from unittest.mock import patch
import pytest

from benchmarks import SUITES
from benchmarks.runner import list_suites, resolve_suite_path, main, normalize_dual_channel_metrics, run_suite


def test_list_suites():
    suites = list_suites()
    assert isinstance(suites, list)
    assert len(suites) == len(SUITES)
    names = [s["name"] for s in suites]
    for key in SUITES.keys():
        assert key in names


def test_resolve_suite_path_exists():
    for name, info in SUITES.items():
        path = resolve_suite_path(name)
        assert isinstance(path, Path)
        assert path.exists(), f"Suite script for {name} does not exist at {path}"


def test_resolve_suite_path_unknown():
    with pytest.raises(KeyError):
        resolve_suite_path("nonexistent-suite")


def test_cli_list(capsys):
    code = main(["--list"])
    assert code == 0
    captured = capsys.readouterr()
    assert "floor-replay" in captured.out


def test_cli_list_alt(capsys):
    code = main(["list"])
    assert code == 0
    captured = capsys.readouterr()
    assert "eot-bench" in captured.out


def test_cli_unknown_suite(capsys):
    code = main(["run", "invalid-suite"])
    assert code == 2
    captured = capsys.readouterr()
    assert "Error" in captured.err


def test_cli_run_forwarding():
    with patch("benchmarks.runner.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        code = main(["run", "floor-replay", "--help"])
        assert code == 0
        mock_run.assert_called_once()
        args, kwargs = mock_run.call_args
        cmd = args[0]
        assert sys.executable in cmd
        assert any("floor_replay.py" in str(p) for p in cmd)
        assert "--help" in cmd
        assert "env" in kwargs
        assert "PYTHONPATH" in kwargs["env"]


def test_normalize_dual_channel_metrics_failure():
    raw = {
        "transport_ok": True,
        "transport_pass_rate": 1.0,
        "acoustic_ok": False,
        "content_pass_rate": 0.6,
    }
    metrics = normalize_dual_channel_metrics(raw, returncode=1)
    assert metrics["transport_ok"] is True
    assert metrics["transport_pass_rate"] == 1.0
    assert metrics["acoustic_ok"] is False
    assert metrics["content_pass_rate"] == 0.6
    assert metrics["dual_channel_passed"] is False


def test_normalize_dual_channel_metrics_success():
    raw = {
        "transport_ok": True,
        "transport_pass_rate": 1.0,
        "acoustic_ok": True,
        "content_pass_rate": 1.0,
    }
    metrics = normalize_dual_channel_metrics(raw, returncode=0)
    assert metrics["transport_ok"] is True
    assert metrics["transport_pass_rate"] == 1.0
    assert metrics["acoustic_ok"] is True
    assert metrics["content_pass_rate"] == 1.0
    assert metrics["dual_channel_passed"] is True


def test_run_suite_json_out(tmp_path):
    out_file = tmp_path / "results.json"
    with patch("benchmarks.runner.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        code = run_suite("floor-replay", json_out=str(out_file))
        assert code == 0
        assert out_file.exists()
        import json
        with open(out_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "dual_channel" in data
        assert isinstance(data["dual_channel"], dict)
        assert data["dual_channel"]["dual_channel_passed"] is False
        assert data["dual_channel"]["content_pass_rate"] is None
        assert data["dual_channel"]["acoustic_ok"] is None


@pytest.mark.parametrize("fields", [
    {}, {"content_pass_rate": 0.0}, {"content_ok": True},
    {"acoustic_ok": True, "content_pass_rate": 0.0, "content_ok": True},
    {"acoustic_ok": True, "content_pass_rate": 1.0, "content_ok": False},
])
def test_transport_does_not_imply_a_graded_pass(fields):
    result = normalize_dual_channel_metrics({"transport_ok": True, **fields})
    assert result["dual_channel_passed"] is False
