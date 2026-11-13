"""Render text prompts to 16 kHz mono WAV files with installed Windows SAPI voices.

Output is a folder of ``<prompt id>__<voice slug>.wav`` files plus a
``manifest.json`` in the format read by ``scripts/realtime_thermal_soak.py
--manifest``: a list of ``{id, wav, text, voice, duration_s, sha256}`` with
``wav`` relative to the manifest folder.

The default renderer runs one ``powershell`` call per file with
``System.Speech``. The text and paths travel in a temporary JSON job file that
the fixed PowerShell script reads through an environment variable, so prompt
text is never spliced into a command line. Tests inject a fake renderer and
never start PowerShell.

Usage:
    python scripts/make_prompt_fixtures.py --prompts prompts.json --voices "Microsoft David Desktop" --out-dir fixtures/run1
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.provenance import sha256_file  # noqa: E402

ID_PATTERN = re.compile(r"^[a-z0-9_-]{1,64}$")
SAMPLE_RATE = 16000
MIN_SECONDS = 0.3
RATE_RANGE = (-10, 10)
JOB_ENV_VAR = "TURNWAVE_SAPI_JOB"
POWERSHELL_TIMEOUT_S = 120

# Fixed script. Everything variable comes from the job file named in the env var.
_SAPI_SCRIPT = """
$ErrorActionPreference = 'Stop'
$job = Get-Content -Raw -Encoding UTF8 -LiteralPath $env:TURNWAVE_SAPI_JOB | ConvertFrom-Json
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $synth.SelectVoice([string]$job.voice)
    $synth.Rate = [int]$job.rate
    $format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
    $synth.SetOutputToWaveFile([string]$job.path, $format)
    $synth.Speak([string]$job.text)
    $synth.SetOutputToNull()
} finally {
    $synth.Dispose()
}
"""

Renderer = Callable[[str, str, int, Path], None]


def voice_slug(voice: str) -> str:
    """Lowercase, with every non-alphanumeric character replaced by '-'."""
    return re.sub(r"[^a-z0-9]", "-", voice.lower())


def validate_prompts(items: object) -> list[tuple[str, str]]:
    """Check the prompt list and return (id, text) pairs in order."""
    if not isinstance(items, list) or not items:
        raise ValueError("prompts must be a non-empty JSON list of {id, text}")
    seen: set[str] = set()
    pairs: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict) or "id" not in item or "text" not in item:
            raise ValueError("each prompt needs 'id' and 'text'")
        pid, text = item["id"], item["text"]
        if not isinstance(pid, str) or not ID_PATTERN.match(pid):
            raise ValueError(f"invalid prompt id {pid!r}: must match {ID_PATTERN.pattern}")
        if pid in seen:
            raise ValueError(f"duplicate prompt id {pid!r}")
        if not isinstance(text, str):
            raise ValueError(f"prompt {pid!r}: 'text' must be a string")
        seen.add(pid)
        pairs.append((pid, text))
    return pairs


def sapi_render(text: str, voice: str, rate: int, path: Path) -> None:
    """Render one prompt to a 16 kHz mono 16-bit WAV with a SAPI voice."""
    script_b64 = base64.b64encode(_SAPI_SCRIPT.encode("utf-16-le")).decode("ascii")
    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp) / "job.json"
        job.write_text(
            json.dumps({"text": text, "voice": voice, "rate": rate, "path": str(path)},
                       ensure_ascii=False),
            encoding="utf-8",
        )
        env = {**os.environ, JOB_ENV_VAR: str(job)}
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", script_b64],
            env=env, capture_output=True, text=True, timeout=POWERSHELL_TIMEOUT_S,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"SAPI render failed for {path.name}: {proc.stderr.strip()}")


def check_wav(path: Path) -> float:
    """Return the duration in seconds, or raise naming the file if it is unusable."""
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate()
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            frames = handle.getnframes()
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"{path.name}: not a readable WAV file ({exc})") from exc
    if (rate, channels, width) != (SAMPLE_RATE, 1, 2):
        raise ValueError(
            f"{path.name}: expected 16000 Hz mono 16-bit, got {rate} Hz, "
            f"{channels} channel(s), {width * 8}-bit")
    duration = frames / rate
    if duration < MIN_SECONDS:
        raise ValueError(f"{path.name}: {duration:.3f} s of audio, need at least {MIN_SECONDS} s")
    return round(duration, 3)


def make_fixtures(prompts: list[tuple[str, str]], voices: list[str], out_dir: Path,
                  rate: int = 0, renderer: Renderer = sapi_render) -> list[dict]:
    """Render every prompt with every voice and write manifest.json. Returns the manifest."""
    prompts = validate_prompts([{"id": pid, "text": text} for pid, text in prompts])
    if not voices or any(not isinstance(v, str) or not v.strip() for v in voices):
        raise ValueError("voices must be one or more non-empty SAPI voice names")
    if not RATE_RANGE[0] <= rate <= RATE_RANGE[1]:
        raise ValueError(f"rate must be between {RATE_RANGE[0]} and {RATE_RANGE[1]}")
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"out-dir already exists: {out_dir}")

    jobs = []
    for pid, text in prompts:
        for voice in voices:
            slug = voice_slug(voice)
            if not slug:
                raise ValueError(f"voice {voice!r} has no usable characters")
            jobs.append({"id": f"{pid}__{slug}", "name": f"{pid}__{slug}.wav",
                         "text": text, "voice": voice})
    names = [job["name"] for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("two prompt/voice pairs map to the same WAV file name")

    out_dir.mkdir(parents=True)
    for job in jobs:
        renderer(job["text"], job["voice"], rate, out_dir / job["name"])

    manifest = []
    for job in jobs:
        path = out_dir / job["name"]
        duration = check_wav(path)
        manifest.append({"id": job["id"], "wav": job["name"], "text": job["text"],
                         "voice": job["voice"], "duration_s": duration,
                         "sha256": sha256_file(path)})
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", required=True, help="path to a JSON list of {id, text}")
    p.add_argument("--voices", required=True, nargs="+", help="installed SAPI voice names")
    p.add_argument("--out-dir", required=True, help="new folder to create (must not exist)")
    p.add_argument("--rate", type=int, default=0, help="SAPI speaking rate, -10..10 (default 0)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    prompts = validate_prompts(raw)
    manifest = make_fixtures(prompts, args.voices, Path(args.out_dir), rate=args.rate)
    print(f"wrote {len(manifest)} WAV files and {Path(args.out_dir) / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
