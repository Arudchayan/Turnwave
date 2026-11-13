"""Record GPU memory after each step of bringing the stack up (AGENTS.md 4.2, Phase 0.7).

Usage:
    python scripts/vram_breakdown.py --steps steps.json --out-dir outputs/maintenance/vram

The steps file is a JSON list of {"name": str, "command": str}. Each command must
return on its own (launch long-running servers detached, e.g. with Start-Process).
Before the first step, one baseline sample is taken; after each step the script
waits --sleep-s seconds and samples nvidia-smi. delta_mib is the change from the
previous reading (for the first step, from the baseline).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Callable

NVIDIA_SMI_QUERY = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]


def parse_memory_used(text: str) -> int:
    """Return memory.used in MiB from the first GPU line of nvidia-smi output."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("nvidia-smi output has no GPU lines")
    first = lines[0]
    try:
        return int(first)
    except ValueError as exc:
        raise ValueError(f"cannot parse memory.used from nvidia-smi line: {first!r}") from exc


def sample_nvidia_smi() -> int:
    """Query the live GPU. Only the CLI calls this; tests inject a fake sample."""
    result = subprocess.run(NVIDIA_SMI_QUERY, capture_output=True, text=True, check=True)
    return parse_memory_used(result.stdout)


def run_steps(
    steps: list[dict],
    sample: Callable[[], int],
    sleep_s: float = 5,
) -> list[dict]:
    """Run each step's start() callable, wait sleep_s, then record sample().

    Returns rows of {name, memory_used_mib, delta_mib}.
    """
    rows: list[dict] = []
    previous = sample()
    for step in steps:
        step["start"]()
        if sleep_s:
            time.sleep(sleep_s)
        used = sample()
        rows.append({"name": step["name"], "memory_used_mib": used, "delta_mib": used - previous})
        previous = used
    return rows


def load_step_file(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of steps")
    steps = []
    for index, item in enumerate(data):
        if not isinstance(item, dict) or "name" not in item or "command" not in item:
            raise ValueError(f"{path}: step {index} needs 'name' and 'command'")
        steps.append({"name": str(item["name"]), "command": str(item["command"])})
    return steps


def to_markdown(rows: list[dict], sleep_s: float) -> str:
    lines = [
        "# VRAM breakdown",
        "",
        f"Sampled with `{' '.join(NVIDIA_SMI_QUERY)}`, {sleep_s} s after each step.",
        "",
        "| Step | memory.used (MiB) | delta (MiB) |",
        "| :--- | ---: | ---: |",
    ]
    for row in rows:
        lines.append(f"| {row['name']} | {row['memory_used_mib']} | {row['delta_mib']:+d} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=Path, required=True, help="JSON list of {name, command}")
    parser.add_argument("--out-dir", type=Path, required=True, help="writes vram_breakdown.json and .md here")
    parser.add_argument("--sleep-s", type=float, default=5, help="seconds to wait after each step")
    args = parser.parse_args(argv)

    specs = load_step_file(args.steps)

    def make_start(command: str) -> Callable[[], None]:
        def start() -> None:
            subprocess.run(command, shell=True, check=True)

        return start

    steps = [{"name": spec["name"], "start": make_start(spec["command"])} for spec in specs]
    rows = run_steps(steps, sample_nvidia_smi, sleep_s=args.sleep_s)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "vram_breakdown.json").write_text(
        json.dumps({"sleep_s": args.sleep_s, "steps": rows}, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "vram_breakdown.md").write_text(to_markdown(rows, args.sleep_s), encoding="utf-8")
    for row in rows:
        print(f"{row['name']}: {row['memory_used_mib']} MiB ({row['delta_mib']:+d})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
