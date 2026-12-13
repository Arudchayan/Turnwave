"""
Unified Benchmark CLI Runner.
"""

import sys
import subprocess
from pathlib import Path
from typing import List, Optional

from benchmarks import SUITES

def normalize_dual_channel_metrics(raw_report: dict | None = None, *, returncode: int = 0) -> dict:
    """
    Normalize dual-channel evaluation metrics separating transport completion
    from acoustic & semantic success.
    """
    if raw_report is None:
        raw_report = {}

    if "transport_ok" in raw_report:
        transport_ok = bool(raw_report["transport_ok"])
    elif "completed" in raw_report:
        transport_ok = bool(raw_report["completed"])
    else:
        transport_ok = bool(returncode == 0)

    if "transport_pass_rate" in raw_report:
        transport_pass_rate = float(raw_report["transport_pass_rate"])
    elif "completion_rate" in raw_report:
        transport_pass_rate = float(raw_report["completion_rate"])
    else:
        transport_pass_rate = 1.0 if transport_ok else 0.0

    # A successful process exit does not grade the response.
    acoustic_ok = raw_report.get("acoustic_ok")
    content_pass_rate = raw_report.get("content_pass_rate", raw_report.get("pass_rate"))
    if content_pass_rate is not None:
        content_pass_rate = float(content_pass_rate)
        if not 0 <= content_pass_rate <= 1:
            raise ValueError("Content pass rate must be between zero and one")
    content_ok = raw_report.get("content_ok", raw_report.get("all_passed"))
    if content_ok is None:
        content_ok = content_pass_rate == 1.0
    dual_channel_passed = (
        returncode == 0 and transport_ok and acoustic_ok is True
        and content_ok is True and content_pass_rate != 0
    )

    return {
        "transport_ok": bool(transport_ok),
        "transport_pass_rate": round(float(transport_pass_rate), 4),
        "acoustic_ok": acoustic_ok,
        "content_pass_rate": None if content_pass_rate is None else round(content_pass_rate, 4),
        "dual_channel_passed": dual_channel_passed,
    }

def run_suite(suite_name: str, extra_args: Optional[List[str]] = None, json_out: Optional[str] = None) -> int:
    """Run a specific benchmark suite, optionally outputting json envelope."""
    if extra_args is None:
        extra_args = []

    if suite_name not in SUITES:
        print(f"Error: Unknown suite '{suite_name}'.", file=sys.stderr)
        return 2

    try:
        script_path = resolve_suite_path(suite_name)
    except Exception as e:
        print(f"Error resolving suite path: {e}", file=sys.stderr)
        return 2

    if not script_path.exists():
        print(f"Error: Script path {script_path} does not exist.", file=sys.stderr)
        return 2

    repo_root = Path(__file__).resolve().parent.parent
    src_path = repo_root / "src"

    env = dict(sys.modules.get("os", subprocess.os).environ)
    pythonpath = str(src_path)
    if "PYTHONPATH" in env and env["PYTHONPATH"]:
        pythonpath = f"{pythonpath}{subprocess.os.pathsep}{env['PYTHONPATH']}"
    env["PYTHONPATH"] = pythonpath

    cmd = [sys.executable, str(script_path), *extra_args]
    res = subprocess.run(cmd, env=env)
    returncode = res.returncode

    if json_out:
        import json
        envelope = {
            "suite": suite_name,
            "returncode": returncode,
            "dual_channel": normalize_dual_channel_metrics(returncode=returncode),
        }
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(envelope, f, indent=2)

    return returncode

def list_suites() -> List[dict[str, str]]:
    """Return a list of available benchmark suites."""
    result = []
    for name, info in SUITES.items():
        result.append({
            "name": name,
            "path": info["path"],
            "description": info["description"]
        })
    return result

def resolve_suite_path(name: str) -> Path:
    """Resolve the script path for a given suite name."""
    if name not in SUITES:
        raise KeyError(f"Unknown suite: {name}")

    # repo root is parent of benchmarks directory
    repo_root = Path(__file__).resolve().parent.parent
    script_rel_path = SUITES[name]["path"]
    script_path = repo_root / script_rel_path
    return script_path

def main(argv: Optional[List[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    if not argv or argv[0] in ("--list", "list"):
        print("Available benchmark suites:")
        for suite in list_suites():
            print(f"  {suite['name']} - {suite['description']} ({suite['path']})")
        return 0

    if argv[0] == "compare":
        from benchmarks.compare import main as compare_main
        return compare_main(argv[1:])

    if argv[0] == "run":
        if len(argv) < 2:
            print("Error: Missing suite name to run.", file=sys.stderr)
            return 2

        suite_name = argv[1]
        extra_args = argv[2:]

        if suite_name not in SUITES:
            print(f"Error: Unknown suite '{suite_name}'.", file=sys.stderr)
            return 2

        try:
            script_path = resolve_suite_path(suite_name)
        except Exception as e:
            print(f"Error resolving suite path: {e}", file=sys.stderr)
            return 2

        if not script_path.exists():
            print(f"Error: Script path {script_path} does not exist.", file=sys.stderr)
            return 2

        repo_root = Path(__file__).resolve().parent.parent
        src_path = repo_root / "src"

        env = dict(sys.modules.get("os", subprocess.os).environ)
        pythonpath = str(src_path)
        if "PYTHONPATH" in env and env["PYTHONPATH"]:
            pythonpath = f"{pythonpath}{subprocess.os.pathsep}{env['PYTHONPATH']}"
        env["PYTHONPATH"] = pythonpath

        # Detect optional --json-out argument
        json_out_path = None
        for i, a in enumerate(extra_args):
            if a == "--json-out" and i + 1 < len(extra_args):
                json_out_path = extra_args[i + 1]
                break
            elif a.startswith("--json-out="):
                json_out_path = a.split("=", 1)[1]
                break

        cmd = [sys.executable, str(script_path), *extra_args]
        res = subprocess.run(cmd, env=env)
        returncode = res.returncode

        if json_out_path and not Path(json_out_path).exists():
            import json
            envelope = {
                "suite": suite_name,
                "returncode": returncode,
                "dual_channel": normalize_dual_channel_metrics(returncode=returncode),
            }
            out_p = Path(json_out_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(envelope, f, indent=2)

        return returncode

    print(f"Error: Unknown command '{argv[0]}'. Use --list or run <suite>.", file=sys.stderr)
    return 2

if __name__ == "__main__":
    sys.exit(main())
