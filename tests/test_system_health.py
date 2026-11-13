"""System health parsing, caching and non-blocking refresh."""
from pathlib import Path
from types import SimpleNamespace
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import system_health


def test_parse_gpu_health_line():
    value = system_health._parse("3520, 4096, 78, 31.5, 1080, 86\n")
    assert value == {
        "available": True,
        "vram_used_mb": 3520.0,
        "vram_total_mb": 4096.0,
        "temp_c": 78.0,
        "power_w": 31.5,
        "clock_mhz": 1080.0,
        "utilization_pct": 86.0,
    }


def test_query_returns_unavailable_when_the_tool_is_missing(monkeypatch):
    monkeypatch.setattr(system_health.shutil, "which", lambda _: None)
    value = system_health.query()
    assert value["available"] is False
    assert value["reason"] == "nvidia-smi not found"
    assert isinstance(value["sampled_at"], float)


def test_query_parses_a_successful_call(monkeypatch):
    monkeypatch.setattr(system_health.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(
        system_health.subprocess, "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="3520, 4096, 78, 31.5, 1080, 86\n"))
    value = system_health.query()
    assert value["available"] is True
    assert value["vram_used_mb"] == 3520.0
    assert value["temp_c"] == 78.0
    assert "sampled_at" in value


def test_query_reports_a_nonzero_exit(monkeypatch):
    monkeypatch.setattr(system_health.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(
        system_health.subprocess, "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=9, stdout=""))
    assert system_health.query()["available"] is False


def test_snapshot_is_cached(monkeypatch):
    system_health.reset_cache()
    calls = []

    def fake_query():
        calls.append(1)
        return {"available": True, "vram_used_mb": 3000.0}

    monkeypatch.setattr(system_health, "query", fake_query)
    first = system_health.snapshot(max_age_s=60, wait=True)
    second = system_health.snapshot(max_age_s=60, wait=True)
    assert first["vram_used_mb"] == second["vram_used_mb"] == 3000.0
    assert len(calls) == 1
    first["vram_used_mb"] = 1
    assert system_health.snapshot(max_age_s=60, wait=True)["vram_used_mb"] == 3000.0
    system_health.reset_cache()


def test_snapshot_is_non_blocking_and_single_flight(monkeypatch):
    system_health.reset_cache()
    calls = []
    entered = threading.Event()
    release = threading.Event()

    def fake_query():
        calls.append(1)
        entered.set()
        assert release.wait(2)
        return {"available": True, "vram_used_mb": 2048.0,
                "sampled_at": time.time()}

    monkeypatch.setattr(system_health, "query", fake_query)
    started = time.perf_counter()
    first = system_health.snapshot(max_age_s=60)
    elapsed = time.perf_counter() - started
    assert elapsed < .5
    assert first["available"] is None and first["pending"] is True
    assert entered.wait(1)
    # A burst of polls must not start another sampler while one is running.
    values = [system_health.snapshot(max_age_s=60) for _ in range(8)]
    assert all("pending" in value for value in values)
    assert len(calls) == 1
    release.set()
    deadline = time.time() + 2
    while system_health.cached() is None and time.time() < deadline:
        time.sleep(.01)
    cached = system_health.snapshot(max_age_s=60, cache_only=True)
    assert cached["vram_used_mb"] == 2048.0
    assert cached["sampled_at"] is not None
    assert cached["stale"] is False
    assert system_health.cached()["pending"] is False
    assert len(calls) == 1
    system_health.reset_cache()


def test_snapshot_cache_only_never_queries(monkeypatch):
    system_health.reset_cache()
    calls = []
    monkeypatch.setattr(system_health, "query",
                        lambda: calls.append(1) or {"available": True})
    value = system_health.snapshot(cache_only=True)
    assert value["available"] is None and value["stale"] is True
    assert not calls
    assert system_health.cached() is None
    system_health.reset_cache()


def test_concurrent_snapshots_launch_one_sampler(monkeypatch):
    system_health.reset_cache()
    calls = []
    entered = threading.Event()
    release = threading.Event()

    def fake_query():
        calls.append(1)
        entered.set()
        assert release.wait(2)
        return {"available": True, "vram_total_mb": 4096.0,
                "vram_used_mb": 2048.0, "power_w": 30.0,
                "utilization_pct": 50.0, "sampled_at": 1.0}

    monkeypatch.setattr(system_health, "query", fake_query)
    results = []
    threads = [threading.Thread(target=lambda: results.append(
        system_health.snapshot(max_age_s=60, wait=True))) for _ in range(8)]
    for thread in threads:
        thread.start()
    assert entered.wait(1)
    release.set()
    for thread in threads:
        thread.join(2)
    assert len(calls) == 1
    assert len(results) == 8
    assert all(result["vram_total_mb"] == 4096.0 for result in results)
    system_health.reset_cache()


def test_peak_and_mean_helpers_cover_recent_samples(monkeypatch):
    system_health.reset_cache()
    values = iter([10.0, 20.0, 30.0])

    def fake_query():
        power = next(values)
        return {"available": True, "vram_used_mb": 1000.0 + power,
                "vram_total_mb": 4096.0, "power_w": power,
                "utilization_pct": power, "sampled_at": 1.0}

    monkeypatch.setattr(system_health, "query", fake_query)
    for _ in range(3):
        system_health.sample(max_age_s=0)
    stats = system_health.stats()
    assert stats["samples"] == 3
    assert stats["power_w_peak"] == 30.0
    assert stats["power_w_mean"] == 20.0
    assert system_health.peak("utilization_pct") == 30.0
    assert system_health.mean("power_w") == 20.0
    report = system_health.metrics()
    assert report["sampled_at"] == 1.0
    assert report["power_w_peak"] == 30.0
    assert report["peak"]["power_w"] == 30.0
    assert report["mean"]["power_w"] == 20.0
    assert report["samples"] == 3
    system_health.reset_cache()
