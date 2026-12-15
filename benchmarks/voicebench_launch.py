"""Measure Windows commit during one guarded WSL VoiceBench smoke launch."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

from benchmarks.laptop_telemetry import read_windows_memory
from benchmarks.voicebench_smoke import GIB, MODEL_DIR, MODEL_NAME, PROJECTOR_NAME, RUNNER, URL, load_sample

WSL = ["wsl.exe", "-d", "Ubuntu", "--exec"]
START = 12 * GIB
ABORT = 8 * GIB
INTERVAL = 0.25


def listener(measurement, phase):
    command = [*WSL, "ss", "-H", "-ltn", "sport", "=", ":8091"]
    deadline = time.monotonic() + 15
    with subprocess.Popen(command, stdout=subprocess.PIPE) as probe:
        try:
            while probe.poll() is None:
                measurement.sample(phase)
                if time.monotonic() >= deadline:
                    raise TimeoutError("WSL listener check timed out")
                time.sleep(INTERVAL)
            if probe.returncode:
                raise subprocess.CalledProcessError(probe.returncode, command)
            return bool(probe.stdout.read().strip())
        finally:
            if probe.poll() is None:
                probe.kill()


def healthy():
    try:
        with urlopen(URL + "/health", timeout=0.2) as reply:
            return reply.status == 200
    except (OSError, URLError):
        return False


def signal_owned(pid_file, token, signal):
    if not pid_file.is_file():
        return None
    group = int(pid_file.read_text().strip())
    ownership_check = """import os
from pathlib import Path
from signal import Signals
import sys

group = int(sys.argv[1])
marker = b'TURNWAVE_PROBE_OWNER=' + sys.argv[2].encode()
for proc in Path('/proc').glob('[0-9]*'):
    try:
        if os.getpgid(int(proc.name)) == group and marker in (proc / 'environ').read_bytes().split(b'\\0'):
            break
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
else:
    sys.exit(3)
if sys.argv[3] != 'check':
    try:
        os.killpg(group, Signals['SIG' + sys.argv[3]])
    except ProcessLookupError:
        sys.exit(3)
"""
    result = subprocess.run(
        [*WSL, "python3", "-c", ownership_check, str(group), token, signal],
        capture_output=True, timeout=5,
    )
    return result.returncode


def stop_owned(server, pid_file, token, measurement, record):
    record["port_closed"] = False
    record["owned_group_closed"] = False
    try:
        try:
            record["term_exit"] = signal_owned(pid_file, token, "TERM")
            server.wait(timeout=8)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if signal_owned(pid_file, token, "check") == 0:
            record["kill_exit"] = signal_owned(pid_file, token, "KILL")
        if server.poll() is None:
            server.wait(timeout=8)
        record["owned_group_closed"] = signal_owned(pid_file, token, "check") == 3
    finally:
        try:
            record["port_closed"] = not listener(measurement, "shutdown") and not healthy()
        finally:
            measurement.sample("shutdown")


class Measurement:
    def __init__(self, stream):
        self.stream = stream
        self.writer = csv.writer(stream, lineterminator="\n")
        self.writer.writerow(("utc", "elapsed_s", "phase", "committed_bytes", "limit_bytes",
                              "available_bytes", "headroom_bytes"))
        self.started = time.monotonic()

    def sample(self, phase, *, enforce=False):
        memory = read_windows_memory()
        self.writer.writerow((datetime.now(timezone.utc).isoformat(), round(time.monotonic() - self.started, 3),
                              phase, memory.committed_bytes, memory.limit_bytes,
                              memory.available_bytes, memory.headroom_bytes))
        self.stream.flush()
        if enforce and memory.headroom_bytes < ABORT:
            raise RuntimeError(f"Commit headroom fell below 8 GiB during {phase}")
        return memory

    def child(self, command, phase, budget):
        deadline = time.monotonic() + budget
        child = subprocess.Popen(command)
        try:
            while child.poll() is None:
                self.sample(phase, enforce=True)
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{phase} exceeded {budget} seconds")
                time.sleep(INTERVAL)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, command)
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)


def run(data, output, model_dir, measurement, record):
    measurement.sample("before_listener_probe")
    occupied = listener(measurement, "listener_probe")
    idle = measurement.sample("before_launch")
    record["initial_headroom_bytes"] = idle.headroom_bytes
    if occupied or healthy():
        raise RuntimeError("Port 8091 already has a listener")
    if idle.headroom_bytes < START:
        raise RuntimeError(f"Start requires 12 GiB; observed {idle.headroom_bytes / GIB:.2f} GiB")
    pid_file = output / "owned.pid"
    token = uuid4().hex
    model_override = f"LOCALVOICE_LFM3_MODEL_DIR={shlex.quote(str(model_dir))} " if model_dir.is_absolute() else ""
    launch = (
        f"echo $$ > {shlex.quote(pid_file.as_posix())}; "
        "exec env LOCALVOICE_LFM3_PORT=8091 LOCALVOICE_LFM3_VARIANT=standard "
        f"TURNWAVE_PROBE_OWNER={token} {model_override}"
        "LOCALVOICE_CONTEXT_SIZE=1280 timeout --kill-after=5s 540s bash scripts/start_lfm3_product.sh"
    )
    record["launcher"] = [*WSL, "bash", "-c", launch]
    spawned = time.monotonic()
    with (output / "server.log").open("xb") as log:
        server = subprocess.Popen(record["launcher"], stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                measurement.sample("startup", enforce=True)
                if healthy():
                    break
                if server.poll() is not None or time.monotonic() - spawned > 180:
                    raise RuntimeError("Server exited or exceeded startup budget; see server.log")
                time.sleep(INTERVAL)
            record["ready_seconds"] = round(time.monotonic() - spawned, 3)
            identity = output / "server-identity.json"
            measurement.child([
                *WSL, "python3", "-m", "benchmarks.voice_reliability_identity", "--url", URL,
                "--model", str(model_dir / MODEL_NAME), "--projector", str(model_dir / PROJECTOR_NAME),
                "--runner", RUNNER, "--out", identity.as_posix(),
            ], "identity", 60)
            measurement.child([
                sys.executable, "-m", "benchmarks.voicebench_smoke", "--data", str(data),
                "capture", "--identity", str(identity), "--run", str(output / "capture"), "--model-dir", str(model_dir),
            ], "capture", 315)
        finally:
            stop_owned(server, pid_file, token, measurement, record)
        if not record["port_closed"] or not record["owned_group_closed"]:
            raise RuntimeError("Could not confirm closure of the owned WSL process group and port 8091")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new relative path in the Windows checkout")
    parser.add_argument("--model-dir", type=PurePosixPath, default=PurePosixPath(MODEL_DIR),
                        help="Ubuntu model directory; omit for the Windows-mounted repository copy")
    args = parser.parse_args(argv)
    if sys.platform != "win32" or args.out.is_absolute() or ".." in args.out.parts:
        parser.error("Run from the Windows checkout with a relative output path")
    if str(args.model_dir) != MODEL_DIR and not args.model_dir.is_absolute():
        parser.error("An overridden model directory must be an absolute Ubuntu path")
    load_sample(args.data)
    args.out.mkdir(parents=True, exist_ok=False)
    record = {"start_required_bytes": START, "in_run_abort_below_bytes": ABORT}
    try:
        with (args.out / "commit.csv").open("x", encoding="utf-8", newline="") as stream:
            run(args.data, args.out, args.model_dir, Measurement(stream), record)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        record["failure"] = str(exc)
    with (args.out / "launch.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps(record, indent=2))
    return 1 if "failure" in record else 0


if __name__ == "__main__":
    raise SystemExit(main())
