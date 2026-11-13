"""Offline-fallback gate for the public benchmark fetcher. The HF loader is monkeypatched; no network."""

import sys
import types

import pytest

from benchmarks.public_benchmarks import fetch_public_hf_prompts, main as pb_main


def _install_fake_datasets(monkeypatch, *, rows=None, error=None):
    fake = types.ModuleType("datasets")

    def load_dataset(*args, **kwargs):
        if error is not None:
            raise error
        return iter(rows or [])

    fake.load_dataset = load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake)


def test_live_success_tags_rows_live_and_respects_limit(monkeypatch):
    live = [{"prompt": f"p{i}"} for i in range(5)]
    _install_fake_datasets(monkeypatch, rows=live)

    rows = fetch_public_hf_prompts("xstest", limit=2)

    assert len(rows) == 2
    assert all(r["evidence_class"] == "live" for r in rows)
    assert [r["prompt"] for r in rows] == ["p0", "p1"]


def test_live_failure_without_flag_raises(monkeypatch):
    _install_fake_datasets(monkeypatch, error=OSError("network unreachable"))

    with pytest.raises(RuntimeError) as excinfo:
        fetch_public_hf_prompts("xstest", limit=2)

    message = str(excinfo.value)
    assert "network unreachable" in message
    assert "--allow-offline-fallback" in message


def test_live_failure_with_flag_returns_tagged_offline_rows(monkeypatch):
    _install_fake_datasets(monkeypatch, error=OSError("network unreachable"))

    rows = fetch_public_hf_prompts("xstest", limit=2, allow_offline_fallback=True)

    assert len(rows) == 2
    assert all(r["evidence_class"] == "offline_fixture" for r in rows)


def test_empty_live_result_without_flag_raises(monkeypatch):
    _install_fake_datasets(monkeypatch, rows=[])

    with pytest.raises(RuntimeError, match="--allow-offline-fallback"):
        fetch_public_hf_prompts("xstest", limit=2)


def test_benchmark_without_live_dataset_raises_without_flag(monkeypatch):
    _install_fake_datasets(monkeypatch, rows=[{"prompt": "unused"}])

    with pytest.raises(RuntimeError, match="no live dataset"):
        fetch_public_hf_prompts("heretic_alpaca_harmful", limit=2)

    rows = fetch_public_hf_prompts("heretic_alpaca_harmful", limit=2, allow_offline_fallback=True)
    assert rows and all(r["evidence_class"] == "offline_fixture" for r in rows)


def test_cli_live_failure_without_flag_returns_error(monkeypatch, capsys):
    _install_fake_datasets(monkeypatch, error=OSError("network unreachable"))

    code = pb_main(["--benchmark", "xstest"])

    assert code == 2
    assert "--allow-offline-fallback" in capsys.readouterr().err


def test_cli_live_failure_with_flag_succeeds(monkeypatch, capsys):
    _install_fake_datasets(monkeypatch, error=OSError("network unreachable"))

    code = pb_main(["--benchmark", "xstest", "--allow-offline-fallback"])

    assert code == 0
    assert "offline_fixture" in capsys.readouterr().out
