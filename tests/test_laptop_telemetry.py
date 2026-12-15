import csv
import ctypes
import math
from datetime import datetime, timezone
import subprocess
import sys

import pytest

from benchmarks import laptop_telemetry as telemetry

UTC = timezone.utc
FIXED_UTC = datetime(2026, 12, 15, 12, 0, 0, 123000, tzinfo=UTC)


def test_commit_supervisor_import_does_not_load_voice_or_array_libraries():
    script = (
        "import sys; import benchmarks.voicebench_launch; "
        "assert not {'numpy', 'pyarrow', 'torch', 'benchmarks.voicebench_smoke'}.intersection(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=15)


def make_snapshot(committed=8_000_000_000, limit=12_000_000_000, available=3_000_000_000):
    return telemetry.MemorySnapshot(
        committed_bytes=committed,
        limit_bytes=limit,
        available_bytes=available,
    )


class FakeClock:
    """Monotonic clock that advances exactly by requested sleeps."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def must_not_run(*_args, **_kwargs):
    raise AssertionError("this callable must not run")


def test_snapshot_converts_page_counts_to_positive_bytes():
    snapshot = telemetry.snapshot_from_counts(
        commit_total=1_000_000,
        commit_limit=2_000_000,
        physical_available=500_000,
        page_size=4096,
    )

    assert snapshot.committed_bytes == 1_000_000 * 4096
    assert snapshot.limit_bytes == 2_000_000 * 4096
    assert snapshot.available_bytes == 500_000 * 4096
    assert snapshot.committed_bytes > 0
    assert snapshot.limit_bytes > 0
    assert snapshot.available_bytes > 0


def test_snapshot_headroom_is_exactly_limit_minus_committed():
    snapshot = make_snapshot(committed=7_000_000_000, limit=9_000_000_000)

    assert snapshot.headroom_bytes == 2_000_000_000
    assert snapshot.headroom_bytes == snapshot.limit_bytes - snapshot.committed_bytes


def test_snapshot_headroom_can_be_negative_when_over_commit_limit():
    snapshot = make_snapshot(committed=13_000_000_000, limit=12_000_000_000)

    assert snapshot.headroom_bytes == -1_000_000_000


@pytest.mark.parametrize("page_size", [0, -1, -4096])
def test_snapshot_rejects_nonpositive_page_size(page_size):
    with pytest.raises(ValueError, match="page_size"):
        telemetry.snapshot_from_counts(
            commit_total=1,
            commit_limit=1,
            physical_available=1,
            page_size=page_size,
        )


@pytest.mark.parametrize("field", ["commit_total", "commit_limit", "physical_available"])
def test_snapshot_rejects_negative_page_counts(field):
    kwargs = {
        "commit_total": 1,
        "commit_limit": 1,
        "physical_available": 1,
        "page_size": 4096,
    }
    kwargs[field] = -1

    with pytest.raises(ValueError, match=field):
        telemetry.snapshot_from_counts(**kwargs)


def test_performance_information_layout_matches_documented_fields():
    expected_fields = [
        "cb",
        "CommitTotal",
        "CommitLimit",
        "CommitPeak",
        "PhysicalTotal",
        "PhysicalAvailable",
        "SystemCache",
        "KernelTotal",
        "KernelPaged",
        "KernelNonpaged",
        "PageSize",
        "HandleCount",
        "ProcessCount",
        "ThreadCount",
    ]
    assert [name for name, _type in telemetry._PerformanceInformation._fields_] == expected_fields

    expected_size = 104 if ctypes.sizeof(ctypes.c_void_p) == 8 else 56
    assert ctypes.sizeof(telemetry._PerformanceInformation) == expected_size

    info = telemetry._new_performance_information()
    assert info.cb == expected_size


@pytest.mark.parametrize(
    "value",
    [0, -1, 0.5, -3600, 3600.001, 10_000, math.nan, math.inf, -math.inf],
)
def test_validate_seconds_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="seconds"):
        telemetry.validate_seconds(value)


@pytest.mark.parametrize("value", [1, 1.5, 60, 3600])
def test_validate_seconds_accepts_inclusive_bounds(value):
    assert telemetry.validate_seconds(value) == float(value)


@pytest.mark.parametrize(
    "value",
    [0, -0.25, 0.249, 0.25 - 1e-9, 60.001, 120, math.nan, math.inf, -math.inf],
)
def test_validate_interval_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="interval"):
        telemetry.validate_interval(value)


@pytest.mark.parametrize("value", [0.25, 0.5, 1, 60])
def test_validate_interval_accepts_inclusive_bounds(value):
    assert telemetry.validate_interval(value) == float(value)


def test_run_logger_writes_initial_sample_before_first_sleep(tmp_path):
    clock = FakeClock()
    out = tmp_path / "commit.csv"
    snapshots = iter([make_snapshot(), make_snapshot(committed=9_000_000_000)])
    rows_seen_at_sleep = []

    def sleep(seconds):
        rows_seen_at_sleep.append(read_rows(out))
        clock.sleep(seconds)

    count = telemetry.run_logger(
        out,
        1.0,
        1.0,
        sample=lambda: next(snapshots),
        monotonic=clock.monotonic,
        sleep=sleep,
        utcnow=lambda: FIXED_UTC,
    )

    assert count == 2
    assert len(rows_seen_at_sleep) == 1
    assert len(rows_seen_at_sleep[0]) == 1
    first = rows_seen_at_sleep[0][0]
    assert first["timestamp_utc"] == "2026-12-15T12:00:00.123Z"
    assert first["elapsed_s"] == "0.000000"
    assert list(first.keys()) == list(telemetry.CSV_HEADER)


def test_run_logger_elapsed_is_monotonic_and_bounded(tmp_path):
    clock = FakeClock()
    out = tmp_path / "commit.csv"
    snapshots = iter([make_snapshot() for _ in range(5)])

    count = telemetry.run_logger(
        out,
        2.0,
        0.5,
        sample=lambda: next(snapshots),
        monotonic=clock.monotonic,
        sleep=clock.sleep,
        utcnow=lambda: FIXED_UTC,
    )

    rows = read_rows(out)
    elapsed = [float(row["elapsed_s"]) for row in rows]
    assert count == 5
    assert elapsed == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert all(0.0 <= value <= 2.0 for value in elapsed)
    assert clock.sleeps == [0.5, 0.5, 0.5, 0.5]


def test_run_logger_never_sleeps_past_bounded_duration(tmp_path):
    clock = FakeClock()
    out = tmp_path / "commit.csv"
    snapshots = iter([make_snapshot(), make_snapshot()])

    count = telemetry.run_logger(
        out,
        1.0,
        10.0,
        sample=lambda: next(snapshots),
        monotonic=clock.monotonic,
        sleep=clock.sleep,
        utcnow=lambda: FIXED_UTC,
    )

    rows = read_rows(out)
    assert count == 2
    assert clock.sleeps == [1.0]
    assert float(rows[-1]["elapsed_s"]) <= 1.0


def test_run_logger_emits_exact_byte_columns_and_headroom(tmp_path):
    clock = FakeClock()
    out = tmp_path / "commit.csv"
    snapshot = make_snapshot(
        committed=7_000_000_000,
        limit=9_000_000_000,
        available=2_000_000_000,
    )
    snapshots = iter([snapshot, snapshot])

    telemetry.run_logger(
        out,
        1.0,
        1.0,
        sample=lambda: next(snapshots),
        monotonic=clock.monotonic,
        sleep=clock.sleep,
        utcnow=lambda: FIXED_UTC,
    )

    row = read_rows(out)[0]
    assert row["committed_bytes"] == "7000000000"
    assert row["limit_bytes"] == "9000000000"
    assert row["available_bytes"] == "2000000000"
    assert int(row["headroom_bytes"]) == 9_000_000_000 - 7_000_000_000
    assert int(row["headroom_bytes"]) == snapshot.headroom_bytes


def test_run_logger_stops_on_ctrl_c_with_flushed_data(tmp_path):
    clock = FakeClock()
    out = tmp_path / "commit.csv"

    def interrupted_sleep(_seconds):
        raise KeyboardInterrupt

    count = telemetry.run_logger(
        out,
        10.0,
        1.0,
        sample=lambda: make_snapshot(),
        monotonic=clock.monotonic,
        sleep=interrupted_sleep,
        utcnow=lambda: FIXED_UTC,
    )

    rows = read_rows(out)
    assert count == 1
    assert len(rows) == 1
    assert rows[0]["committed_bytes"] == "8000000000"
    assert rows[0]["headroom_bytes"] == "4000000000"


def test_run_logger_refuses_to_overwrite_existing_output(tmp_path):
    out = tmp_path / "commit.csv"
    out.write_text("sentinel\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        telemetry.run_logger(
            out,
            1.0,
            1.0,
            sample=must_not_run,
            monotonic=must_not_run,
            sleep=must_not_run,
            utcnow=must_not_run,
        )

    assert out.read_text(encoding="utf-8") == "sentinel\n"


@pytest.mark.parametrize(
    "seconds, interval",
    [(0, 1.0), (-1, 1.0), (math.nan, 1.0), (1.0, 0), (1.0, 0.1), (1.0, math.inf)],
)
def test_run_logger_validates_timing_before_creating_output(tmp_path, seconds, interval):
    out = tmp_path / "commit.csv"

    with pytest.raises(ValueError):
        telemetry.run_logger(
            out,
            seconds,
            interval,
            sample=must_not_run,
            monotonic=must_not_run,
            sleep=must_not_run,
            utcnow=must_not_run,
        )

    assert not out.exists()


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--seconds", "0"],
        ["--seconds", "-1"],
        ["--seconds", "nan"],
        ["--seconds", "inf"],
        ["--seconds", "0.5"],
        ["--seconds", "3601"],
        ["--interval", "0"],
        ["--interval", "-1"],
        ["--interval", "nan"],
        ["--interval", "0.1"],
        ["--interval", "61"],
    ],
)
def test_main_rejects_invalid_timing(tmp_path, capsys, bad_args):
    out = tmp_path / "commit.csv"

    with pytest.raises(SystemExit) as excinfo:
        telemetry.main(["--out", str(out), *bad_args])

    assert excinfo.value.code == 2
    assert not out.exists()
    assert "error" in capsys.readouterr().err.lower()


def test_main_refuses_existing_output_without_sampling(tmp_path, capsys):
    out = tmp_path / "commit.csv"
    out.write_text("keep me\n", encoding="utf-8")

    assert telemetry.main(["--out", str(out), "--seconds", "1", "--interval", "1"]) == 2

    assert out.read_text(encoding="utf-8") == "keep me\n"
    assert "refusing" in capsys.readouterr().err.lower()
