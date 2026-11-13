"""Cached local GPU health for the Turnwave UI.

The browser polls `/api/state` several times per second. Querying
`nvidia-smi` on every poll would add avoidable process churn, so this module
keeps a short-lived cache. `snapshot()` is cache-only by default: it returns
the last sample immediately and starts at most one daemon sampler when the
cache is stale. `snapshot(wait=True)` / `sample()` are the explicit blocking
forms for startup and diagnostics. `refresh()` is the non-blocking refresh
API, and `cached()` never starts a process at all. It never touches the model
or the network.

The values are telemetry, not guarantees: `nvidia-smi` reports device-level
numbers and a laptop may share the GPU with the desktop compositor.
"""
import collections
import math
import shutil
import subprocess
import threading
import time

_QUERY = ("memory.used,memory.total,temperature.gpu,power.draw,"
          "clocks.sm,utilization.gpu")
_CACHE = {"at": 0.0, "value": None, "generation": 0}
_COND = threading.Condition(threading.RLock())
_REFRESHING = False
_HISTORY = collections.deque(maxlen=240)
_FIELDS = ("vram_used_mb", "vram_total_mb", "temp_c", "power_w",
           "clock_mhz", "utilization_pct")


def _parse(text):
    """Parse one line of `nvidia-smi --format=csv,noheader,nounits`."""
    line = next((row for row in str(text or "").splitlines() if row.strip()), "")
    if not line:
        raise ValueError("nvidia-smi returned no data")
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 6:
        raise ValueError("nvidia-smi returned an unexpected field count")

    def number(index):
        try:
            return float(parts[index])
        except (TypeError, ValueError):
            return None

    return {
        "available": True,
        "vram_used_mb": number(0),
        "vram_total_mb": number(1),
        "temp_c": number(2),
        "power_w": number(3),
        "clock_mhz": number(4),
        "utilization_pct": number(5),
    }


def query():
    """Run one bounded query and return a JSON-safe health dictionary."""
    sampled = time.time()
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "reason": "nvidia-smi not found",
                "sampled_at": sampled}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(
            [executable, "--query-gpu=" + _QUERY,
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2,
            creationflags=flags, check=False,
        )
        if result.returncode != 0:
            return {"available": False,
                    "reason": "nvidia-smi exited with " + str(result.returncode),
                    "sampled_at": sampled}
        value = _parse(result.stdout)
        value["sampled_at"] = sampled
        return value
    except Exception as exc:  # pragma: no cover - platform-specific failures
        return {"available": False, "reason": type(exc).__name__,
                "sampled_at": sampled}


def _remember(value):
    if not value.get("available"):
        return
    sample = {field: value.get(field) for field in _FIELDS}
    if any(isinstance(item, (int, float)) and math.isfinite(item)
           for item in sample.values()):
        _HISTORY.append(sample)


def _fresh_locked(max_age_s):
    value = _CACHE["value"]
    return value is not None and (time.time() - _CACHE["at"] < float(max_age_s))


def _envelope_locked(max_age_s, pending=False):
    value = _CACHE["value"]
    age = None if value is None else max(0.0, time.time() - _CACHE["at"])
    result = dict(value) if isinstance(value, dict) else {"available": None}
    result.setdefault("sampled_at", None)
    result["age_s"] = None if age is None else round(age, 3)
    result["stale"] = bool(age is None or age >= float(max_age_s) or pending)
    result["pending"] = bool(pending or _REFRESHING)
    return result


def _run_refresh(generation):
    global _REFRESHING
    sampled = time.time()
    try:
        value = query()
        if "sampled_at" not in value:
            value["sampled_at"] = sampled
    except Exception as exc:  # query() is already defensive; keep the thread alive
        value = {"available": False, "reason": type(exc).__name__,
                 "sampled_at": sampled}
    try:
        with _COND:
            if generation == _CACHE["generation"]:
                _CACHE["value"] = value
                _CACHE["at"] = time.time()
                _remember(value)
    finally:
        with _COND:
            _REFRESHING = False
            _COND.notify_all()


def refresh(max_age_s=3.0, wait=False):
    """Refresh at most one sampler and return the current telemetry envelope.

    `wait=False` (the default) never blocks on `nvidia-smi`: it returns the
    cached sample immediately and starts one daemon sampler when the cache is
    stale. Concurrent callers share that sampler. `wait=True` waits for the
    in-flight sampler (or runs one synchronously) and is intended for tests,
    startup warmup and explicit diagnostics, never the playback path.
    """
    global _REFRESHING
    while True:
        with _COND:
            if _fresh_locked(max_age_s):
                return _envelope_locked(max_age_s)
            if _REFRESHING:
                if not wait:
                    return _envelope_locked(max_age_s, pending=True)
                _COND.wait(timeout=.05)
                continue
            _REFRESHING = True
            generation = _CACHE["generation"]
        if not wait:
            threading.Thread(target=_run_refresh, args=(generation,),
                             name="system-health-sampler", daemon=True).start()
            with _COND:
                return _envelope_locked(max_age_s, pending=True)
        _run_refresh(generation)
        with _COND:
            return _envelope_locked(max_age_s)


def cached(max_age_s=None):
    """Return the last sample without ever starting `nvidia-smi`.

    Returns `None` when nothing has been sampled yet. The result includes
    `sampled_at`, `age_s`, `stale` and `pending`.
    """
    with _COND:
        if _CACHE["value"] is None:
            return None
        if max_age_s is None:
            age = max(0.0, time.time() - _CACHE["at"])
            result = dict(_CACHE["value"])
            result.setdefault("sampled_at", None)
            result["age_s"] = round(age, 3)
            result["stale"] = age >= 3.0
            result["pending"] = bool(_REFRESHING)
            return result
        return _envelope_locked(max_age_s)


def snapshot(max_age_s=3.0, *, wait=False, cache_only=False):
    """Return telemetry, by default from cache and without blocking.

    `snapshot(wait=True)` preserves the old synchronous single-flight behavior.
    `snapshot(cache_only=True)` never starts a sampler at all. The result
    carries `sampled_at`, `age_s`, `stale` and `pending` alongside the GPU
    fields, so stale UI telemetry is visible rather than silently mixed with
    live samples.
    """
    if cache_only:
        value = cached(max_age_s)
        if value is not None:
            return value
        return {"available": None, "sampled_at": None, "age_s": None,
                "stale": True, "pending": bool(_REFRESHING)}
    return refresh(max_age_s, wait=wait)


def sample(max_age_s=3.0):
    """Run or wait for one sample; a clear blocking entry point for callers."""
    return refresh(max_age_s, wait=True)


def history(limit=None):
    """Return recent samples, oldest first. Values are copies."""
    with _COND:
        samples = list(_HISTORY)
    if limit is not None:
        samples = samples[-max(0, int(limit)):]
    return [dict(sample) for sample in samples]


def stats(window=None):
    """Peak and mean helpers for the recent in-memory telemetry window."""
    samples = history(window)
    result = {"samples": len(samples)}
    for field in _FIELDS:
        values = [sample[field] for sample in samples
                  if isinstance(sample.get(field), (int, float))
                  and math.isfinite(sample[field])]
        if not values:
            result[field + "_peak"] = None
            result[field + "_mean"] = None
            continue
        result[field + "_peak"] = max(values)
        result[field + "_mean"] = round(sum(values) / len(values), 3)
    return result


def metrics(window=None):
    """Combine the cached sample (with `sampled_at`) and window peak/mean."""
    stats_value = stats(window)
    with _COND:
        value = _CACHE["value"]
        if isinstance(value, dict):
            result = dict(value)
            age = max(0.0, time.time() - _CACHE["at"])
            result["age_s"] = round(age, 3)
            result["stale"] = age >= 3.0
        else:
            result = {"available": None, "sampled_at": None,
                      "age_s": None, "stale": True}
        result["pending"] = bool(_REFRESHING)
    result["sampled_at"] = result.get("sampled_at")
    result.update(stats_value)
    result["peak"] = {field: stats_value[field + "_peak"] for field in _FIELDS}
    result["mean"] = {field: stats_value[field + "_mean"] for field in _FIELDS}
    return result


def peak(field, window=None):
    """Return the maximum of one telemetry field (or None)."""
    return stats(window).get(str(field) + "_peak")


def mean(field, window=None):
    """Return the mean of one telemetry field (or None)."""
    return stats(window).get(str(field) + "_mean")


def reset_cache(clear_history=True):
    """Clear the cache; used by tests and after a backend restart."""
    with _COND:
        _CACHE["generation"] += 1
        _CACHE["value"] = None
        _CACHE["at"] = 0.0
        if clear_history:
            _HISTORY.clear()


def thermal_governor_advice(
    snapshot=None,
    *,
    soft_c=80.0,
    backoff_c=85.0,
    collapse_c=95.0,
    backoff_s=2.0,
) -> dict:
    """Classify GPU thermal state and return proactive governor advice.

    Zones:
    - nominal: temp_c is None or temp_c < soft_c (and no clock collapse)
    - warm: soft_c <= temp_c < backoff_c
    - hot: backoff_c <= temp_c < collapse_c (without clock collapse)
    - critical: temp_c >= collapse_c or (temp_c >= backoff_c and clock_mhz < 500)
    """
    if snapshot is None:
        snapshot = cached()

    if isinstance(snapshot, dict):
        raw_temp = snapshot.get("temp_c")
        raw_clock = snapshot.get("clock_mhz")
        raw_vram_used = snapshot.get("vram_used_mb")
        raw_vram_total = snapshot.get("vram_total_mb")
    else:
        raw_temp = raw_clock = raw_vram_used = raw_vram_total = None

    temp_c = None
    if raw_temp is not None:
        try:
            temp_c = float(raw_temp)
        except (TypeError, ValueError):
            temp_c = None

    clock_mhz = None
    if raw_clock is not None:
        try:
            clock_mhz = float(raw_clock)
        except (TypeError, ValueError):
            clock_mhz = None

    vram_used_mb = None
    if raw_vram_used is not None:
        try:
            vram_used_mb = float(raw_vram_used)
        except (TypeError, ValueError):
            vram_used_mb = None

    vram_total_mb = None
    if raw_vram_total is not None:
        try:
            vram_total_mb = float(raw_vram_total)
        except (TypeError, ValueError):
            vram_total_mb = None

    vram_pressure = False
    if vram_used_mb is not None and vram_total_mb is not None and vram_total_mb > 0:
        vram_pressure = bool((vram_used_mb / vram_total_mb) >= 0.92)

    soft_c = float(soft_c)
    backoff_c = float(backoff_c)
    collapse_c = float(collapse_c)
    backoff_s = float(backoff_s)

    is_critical = False
    if temp_c is not None:
        if temp_c >= collapse_c:
            is_critical = True
        elif temp_c >= backoff_c and clock_mhz is not None and clock_mhz < 500:
            is_critical = True

    if is_critical:
        zone = "critical"
        max_tokens_scale = 0.5
        extra_prebuffer_ms = 250
        eff_backoff_s = backoff_s * 1.5
        should_backoff = True
    elif temp_c is not None and temp_c >= backoff_c:
        zone = "hot"
        max_tokens_scale = 0.5
        extra_prebuffer_ms = 200
        eff_backoff_s = backoff_s
        should_backoff = True
    elif temp_c is not None and temp_c >= soft_c:
        zone = "warm"
        max_tokens_scale = 0.75
        extra_prebuffer_ms = 100
        eff_backoff_s = 0.0
        should_backoff = False
    else:
        zone = "nominal"
        max_tokens_scale = 1.0
        extra_prebuffer_ms = 0
        eff_backoff_s = 0.0
        should_backoff = False

    return {
        "zone": zone,
        "max_tokens_scale": max_tokens_scale,
        "extra_prebuffer_ms": extra_prebuffer_ms,
        "backoff_s": eff_backoff_s,
        "should_backoff": should_backoff,
        "temp_c": temp_c,
        "vram_pressure": vram_pressure,
    }
