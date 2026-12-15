"""Lightweight Windows commit-memory logger for the laptop performance plan.

Samples Windows commit used/limit and physical available memory through
``GetPerformanceInfo`` and appends one row per sample to a new CSV file. This
is the host-memory instrument from ``benchmarks/LAPTOP_PERFORMANCE_PLAN.md``;
GPU telemetry is a separate sampler. This module runs no subprocesses, polls
no active process, and imports on any platform (the Windows read only works
on Windows).

Usage:
    python -m benchmarks.laptop_telemetry --out commit.csv --seconds 60 --interval 1

Tests inject ``sample``, ``monotonic``, ``sleep`` and ``utcnow`` so they never
touch the OS clock, real sleeps or Windows performance counters.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

MIN_SECONDS = 1.0
MAX_SECONDS = 3600.0
MIN_INTERVAL_S = 0.25
MAX_INTERVAL_S = 60.0

CSV_HEADER = (
    "timestamp_utc",
    "elapsed_s",
    "committed_bytes",
    "limit_bytes",
    "available_bytes",
    "headroom_bytes",
)


class _PerformanceInformation(ctypes.Structure):
    """Documented PERFORMANCE_INFORMATION layout from psapi.h.

    ``DWORD`` is 32-bit; ``SIZE_T`` is pointer-sized. ``cb`` must hold the
    structure size before the call.
    """

    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_uint32),
        ("ProcessCount", ctypes.c_uint32),
        ("ThreadCount", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class MemorySnapshot:
    """One host-memory reading in bytes."""

    committed_bytes: int
    limit_bytes: int
    available_bytes: int

    @property
    def headroom_bytes(self) -> int:
        """Commit limit minus committed; negative means the system is over the limit."""
        return self.limit_bytes - self.committed_bytes


def _new_performance_information() -> _PerformanceInformation:
    info = _PerformanceInformation()
    info.cb = ctypes.sizeof(_PerformanceInformation)
    return info


def snapshot_from_counts(
    *,
    commit_total: int,
    commit_limit: int,
    physical_available: int,
    page_size: int,
) -> MemorySnapshot:
    """Convert page counts returned by GetPerformanceInfo into bytes."""
    if not isinstance(page_size, int) or page_size <= 0:
        raise ValueError(f"page_size must be a positive integer, got {page_size!r}")
    for name, value in (
        ("commit_total", commit_total),
        ("commit_limit", commit_limit),
        ("physical_available", physical_available),
    ):
        if not isinstance(value, int):
            raise TypeError(f"{name} must be an integer page count, got {type(value).__name__}")
        if value < 0:
            raise ValueError(f"{name} must not be negative, got {value}")
    return MemorySnapshot(
        committed_bytes=commit_total * page_size,
        limit_bytes=commit_limit * page_size,
        available_bytes=physical_available * page_size,
    )


def read_windows_memory() -> MemorySnapshot:
    """Read live host memory with GetPerformanceInfo (Windows only)."""
    if os.name != "nt":
        raise OSError("GetPerformanceInfo is only available on Windows")
    psapi = ctypes.WinDLL("psapi.dll", use_last_error=True)
    get_performance_info = psapi.GetPerformanceInfo
    get_performance_info.argtypes = [ctypes.POINTER(_PerformanceInformation), ctypes.c_uint32]
    get_performance_info.restype = ctypes.c_int

    info = _new_performance_information()
    if not get_performance_info(ctypes.byref(info), info.cb):
        error = ctypes.get_last_error()
        detail = ctypes.FormatError(error).strip() if error else "unknown error"
        raise OSError(f"GetPerformanceInfo failed: {detail}")
    return snapshot_from_counts(
        commit_total=info.CommitTotal,
        commit_limit=info.CommitLimit,
        physical_available=info.PhysicalAvailable,
        page_size=info.PageSize,
    )


def _finite_float(name: str, value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def validate_seconds(seconds: float) -> float:
    """Return the run duration, or raise ValueError outside [1, 3600] seconds."""
    value = _finite_float("seconds", seconds)
    if not MIN_SECONDS <= value <= MAX_SECONDS:
        raise ValueError(
            f"seconds must be between {MIN_SECONDS:g} and {MAX_SECONDS:g}, got {value:g}"
        )
    return value


def validate_interval(interval: float) -> float:
    """Return the sample interval, or raise ValueError outside [0.25, 60] seconds."""
    value = _finite_float("interval", interval)
    if not MIN_INTERVAL_S <= value <= MAX_INTERVAL_S:
        raise ValueError(
            f"interval must be between {MIN_INTERVAL_S:g} and {MAX_INTERVAL_S:g}, got {value:g}"
        )
    return value


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _format_utc(moment: datetime) -> str:
    if moment.tzinfo is None:
        raise ValueError("timestamp requires a timezone-aware datetime")
    return moment.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def run_logger(
    out_path: str | Path,
    seconds: float,
    interval: float,
    *,
    sample: Callable[[], MemorySnapshot] = read_windows_memory,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    utcnow: Callable[[], datetime] = _utcnow,
) -> int:
    """Log samples for at most ``seconds`` and return the number written.

    The output file is opened exclusively, so an existing path raises
    FileExistsError. The first sample is written and flushed before the first
    sleep. Ctrl+C stops the loop; every emitted row is already flushed.
    """
    seconds = validate_seconds(seconds)
    interval = validate_interval(interval)
    path = Path(out_path)
    sample_count = 0

    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_HEADER)
        handle.flush()
        started = monotonic()

        def emit() -> None:
            nonlocal sample_count
            snapshot = sample()
            elapsed = monotonic() - started
            writer.writerow(
                (
                    _format_utc(utcnow()),
                    f"{elapsed:.6f}",
                    snapshot.committed_bytes,
                    snapshot.limit_bytes,
                    snapshot.available_bytes,
                    snapshot.headroom_bytes,
                )
            )
            handle.flush()
            sample_count += 1

        try:
            emit()
            while True:
                remaining = seconds - (monotonic() - started)
                if remaining <= 0:
                    break
                sleep(min(interval, remaining))
                emit()
        except KeyboardInterrupt:
            pass

    return sample_count


def _seconds_arg(text: str) -> float:
    try:
        return validate_seconds(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _interval_arg(text: str) -> float:
    try:
        return validate_interval(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.laptop_telemetry",
        description="Log Windows commit memory to a new CSV file (no GPU sampling).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new CSV path; existing files are never overwritten",
    )
    parser.add_argument(
        "--seconds",
        type=_seconds_arg,
        default=60.0,
        help=f"total run length in seconds ({MIN_SECONDS:g}-{MAX_SECONDS:g}, default 60)",
    )
    parser.add_argument(
        "--interval",
        type=_interval_arg,
        default=1.0,
        help=f"seconds between samples ({MIN_INTERVAL_S:g}-{MAX_INTERVAL_S:g}, default 1)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        count = run_logger(args.out, args.seconds, args.interval)
    except FileExistsError:
        print(f"error: refusing to overwrite existing output: {args.out}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"logged {count} sample(s) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
