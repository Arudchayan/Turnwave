"""Fixed multi-turn realtime thermal soak (research roadmap phase 0.6).

Usage:
    python scripts/realtime_thermal_soak.py --url ws://127.0.0.1:8091/v1/realtime \
        --model-path MODEL.gguf --projector-path MMPROJ.gguf --manifest clips.json \
        --governor off --out outputs/maintenance/soak_off.json

Use a dedicated realtime server, never the one the app uses. The manifest is a
JSON list of {"id": str, "wav": path} prompt clips, cycled in order (relative
wav paths resolve against the manifest folder). The report is rewritten after
every turn so a crash keeps the evidence. Governor "on" scales max_tokens with
system_health.thermal_governor_advice, as the app does; "off" never does.

Percentiles use linear interpolation between closest ranks (numpy default).
The run stops at the first turn that reports an error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]

SCOPE = ("Synthetic prompt clips through a dedicated realtime server; "
         "no microphone, playback or room acoustics.")
SCHEMA = "turnwave.realtime_thermal_soak.v1"
SAMPLE_RATE = 24000
ROLLOVER_EVERY = 8
POLL_INTERVAL_S = 10.0
MIN_TURNS = 9
MAX_TURNS = 60


def http_base(url: str) -> str:
    """Map a ws(s):// realtime URL to the http(s):// server root for /props."""
    parts = urlsplit(url)
    scheme = {"ws": "http", "wss": "https"}.get(parts.scheme, parts.scheme)
    return urlunsplit((scheme, parts.netloc, "", "", ""))


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (q in 0..100); None for no values."""
    data = sorted(values)
    if not data:
        return None
    if len(data) == 1:
        return float(data[0])
    pos = (len(data) - 1) * q / 100.0
    low = int(pos)
    high = min(low + 1, len(data) - 1)
    return float(data[low] + (data[high] - data[low]) * (pos - low))


def _stats(values: list[float | None]) -> dict[str, float | None]:
    nums = [float(v) for v in values if v is not None]

    def r(x):
        return None if x is None else round(x, 4)

    return {"p50": r(percentile(nums, 50)), "p95": r(percentile(nums, 95)),
            "max": r(max(nums) if nums else None)}


def _column(rows: list[dict], key: str) -> list[float]:
    return [r[key] for r in rows if r.get(key) is not None]


def summarize(rows: list[dict], governor: str) -> dict[str, Any]:
    rollover = [r for r in rows if r["first"] and r["turn"] > 0]
    errors = sum(1 for r in rows if r["error"])
    return {
        "governor": governor,
        "completed": len(rows) - errors,
        "errors": errors,
        "ttft_s": _stats([r["ttft_s"] for r in rows]),
        "rtf": _stats([r["rtf"] for r in rows]),
        "rollover_ttft_s": _stats([r["ttft_s"] for r in rollover]),
        "rollover_rtf": _stats([r["rtf"] for r in rollover]),
        "max_temp_c_after": max(_column(rows, "temp_c_after"), default=None),
        "min_clock_mhz_after": min(_column(rows, "clock_mhz_after"), default=None),
        "max_vram_used_mb_after": max(_column(rows, "vram_used_mb_after"), default=None),
    }


def governed_max_tokens(base: int, scale: float) -> int:
    return max(32, min(base, round(base * scale)))


def _write_report(path: Path, report: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def wait_until_cool(health: Callable[[], dict], limit_c: float, timeout_s: float,
                    clock: Callable[[], float], sleep: Callable[[float], None],
                    poll_s: float = POLL_INTERVAL_S) -> tuple[float, float]:
    """Poll until temp_c <= limit_c. Returns (start_temp_c, waited_s).

    A snapshot without a temperature counts as not cool (it cannot be verified).
    Raises TimeoutError after timeout_s.
    """
    t0 = clock()
    while True:
        snap = health() or {}
        temp = snap.get("temp_c")
        waited = clock() - t0
        if temp is not None and temp <= limit_c:
            return float(temp), waited
        if waited >= timeout_s:
            raise TimeoutError(
                f"GPU did not cool to {limit_c} C within {timeout_s} s (last temp_c={temp})")
        sleep(poll_s)


def run_soak(*, client, turn_factory: Callable[[], Any], clips: list[dict],
             read_wav: Callable[[str], bytes], health: Callable[[], dict],
             governor_advice: Callable[[dict], dict], governor: str, turns: int,
             base_max_tokens: int, start_max_temp_c: float, start_timeout_s: float,
             out: Path, provenance: dict | None = None, config: dict | None = None,
             clock: Callable[[], float] = time.perf_counter,
             sleep: Callable[[float], None] = time.sleep) -> dict:
    if governor not in ("on", "off"):
        raise ValueError("governor must be 'on' or 'off'")
    if not MIN_TURNS <= turns <= MAX_TURNS:
        raise ValueError(f"turns must be {MIN_TURNS}-{MAX_TURNS}")
    if not clips:
        raise ValueError("manifest has no clips")
    out = Path(out)
    with open(out, "x", encoding="utf-8"):  # exclusive: never overwrite
        pass

    report: dict[str, Any] = {
        "schema": SCHEMA, "status": "waiting_for_cool_start", "governor": governor,
        "config": dict(config or {}, turns=turns, max_tokens=base_max_tokens,
                       start_max_temp_c=start_max_temp_c,
                       start_timeout_s=start_timeout_s),
        "provenance": provenance, "scope": SCOPE, "start": None, "rows": [],
        "summary": None,
    }
    _write_report(out, report)
    try:
        start_temp, waited = wait_until_cool(
            health, start_max_temp_c, start_timeout_s, clock, sleep)
    except TimeoutError as exc:
        report["status"] = "start_timeout"
        report["error"] = str(exc)
        _write_report(out, report)
        raise
    report["start"] = {"temp_c": start_temp, "wait_s": round(waited, 3)}
    report["status"] = "running"
    _write_report(out, report)

    rows = report["rows"]
    try:
        for i in range(turns):
            first = i % ROLLOVER_EVERY == 0
            if first and i > 0:
                client.preserve_rolling_context_on_next_first()
            clip = clips[i % len(clips)]
            wav = read_wav(clip["wav"])
            before = health() or {}
            advice = governor_advice(before) or {}
            if governor == "on":
                max_tokens = governed_max_tokens(
                    base_max_tokens, float(advice.get("max_tokens_scale", 1.0) or 1.0))
            else:
                max_tokens = base_max_tokens
            turn = turn_factory()
            t0 = clock()
            error = None
            try:
                client.chat_turn(wav, turn, first, max_tokens=max_tokens)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
            wall = clock() - t0
            error = error or turn.error
            after = health() or {}
            samples = int(turn.audio_samples or 0)
            audio_s = samples / SAMPLE_RATE
            rows.append({
                "turn": i, "first": first, "prompt_id": clip.get("id"),
                "max_tokens": max_tokens, "zone": advice.get("zone"),
                "ttft_s": turn.ttft, "audio_s": audio_s, "wall_s": wall,
                "rtf": (wall / audio_s) if audio_s > 0 else None,
                "temp_c_before": before.get("temp_c"),
                "temp_c_after": after.get("temp_c"),
                "clock_mhz_after": after.get("clock_mhz"),
                "vram_used_mb_after": after.get("vram_used_mb"),
                "error": error,
            })
            report["summary"] = summarize(rows, governor)
            _write_report(out, report)
            if error:
                break
        report["status"] = "failed" if any(r["error"] for r in rows) else "complete"
    except BaseException:
        report["status"] = "crashed"
        report["summary"] = summarize(rows, governor)
        _write_report(out, report)
        raise
    finally:
        try:
            client.close()
        except Exception:
            pass
    report["summary"] = summarize(rows, governor)
    _write_report(out, report)
    return report


def _turns_arg(text: str) -> int:
    value = int(text)
    if not MIN_TURNS <= value <= MAX_TURNS:
        raise argparse.ArgumentTypeError(f"--turns must be {MIN_TURNS}-{MAX_TURNS}")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="dedicated realtime server (ws://...), never the app's")
    p.add_argument("--model-path", required=True)
    p.add_argument("--projector-path", required=True)
    p.add_argument("--manifest", required=True, help="JSON list of {id, wav}")
    p.add_argument("--turns", type=_turns_arg, default=30)
    p.add_argument("--governor", choices=("on", "off"), required=True)
    p.add_argument("--start-max-temp-c", type=float, default=60.0)
    p.add_argument("--start-timeout-s", type=float, default=900.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--out", required=True, help="created exclusively; never overwritten")
    return p


def load_manifest(path: str | Path) -> list[dict]:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("manifest must be a non-empty JSON list")
    clips = []
    for item in data:
        if not isinstance(item, dict) or "id" not in item or "wav" not in item:
            raise ValueError("each manifest entry needs 'id' and 'wav'")
        wav = Path(item["wav"])
        if not wav.is_absolute():
            wav = path.parent / wav
        clips.append({"id": item["id"], "wav": str(wav)})
    return clips


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    import system_health
    from benchmarks.live_server import verify_server
    from benchmarks.provenance import collect_provenance
    from client import Turn
    from realtime_client import CHAT_SYS, RealtimeClient

    clips = load_manifest(args.manifest)
    server_url = http_base(args.url)
    model, projector, served_id = verify_server(server_url, args.model_path, args.projector_path)
    # Hash the initial session instructions, before any rollover context is added.
    provenance = collect_provenance(
        server_url=server_url, model_path=model, projector_path=projector,
        dataset_path=args.manifest, seed=None, system_prompt=CHAT_SYS)
    for key in ("model_sha256", "projector_sha256", "dataset_sha256", "system_prompt_sha256"):
        if not provenance.get(key):
            raise ValueError(f"Missing {key}; cannot attribute realtime soak")
    provenance.update(server_url=server_url, served_model_id=served_id,
                      system_prompt_source="realtime_client.CHAT_SYS",
                      clip_order="cyclic_manifest_order", seed_reason="No sampling seed set by soak")
    client = RealtimeClient(url=args.url, max_output_tokens=args.max_tokens)
    report = run_soak(
        client=client, turn_factory=Turn, clips=clips,
        read_wav=lambda p: Path(p).read_bytes(),
        health=lambda: system_health.snapshot(0, wait=True),
        governor_advice=system_health.thermal_governor_advice,
        governor=args.governor, turns=args.turns, base_max_tokens=args.max_tokens,
        start_max_temp_c=args.start_max_temp_c, start_timeout_s=args.start_timeout_s,
        out=Path(args.out), provenance=provenance,
        config={"url": args.url, "manifest": str(args.manifest)})
    print(json.dumps(report["summary"], indent=2))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
