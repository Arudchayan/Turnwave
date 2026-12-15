"""Replay a fixed six-row VoiceBench sample through Turnwave and score its text."""

import argparse
import importlib
import json
from pathlib import Path, PurePosixPath
import random
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

from benchmarks.laptop_telemetry import read_windows_memory
from benchmarks.provenance import sha256_file
from benchmarks.voice_reliability import EvidenceRun, _encoded, _input_wav_info, _plan_hash, sha256
from benchmarks.voice_reliability_bringup import CAP, capture, provenance
from benchmarks.voice_reliability_identity import MODEL_SHA256, PROJECTOR_SHA256
from benchmarks.voice_reliability_review import _validate_manifest
from scripts.spoken_style_pilot import STOCK_STYLE

DATA_REVISION = "b02edcef1330480be3a11bd6f7434ac32f05ad08"
SCORER_REVISION = "b56154172f2a57a43d29005de7d0471d748d70d1"
DATA = {
    "openbookqa": (455, "c503dacb3113afca7420e2bee8376dbef923a53764166ba7bbed928937f52579"),
    "ifeval": (345, "7a3ab534dd78a214262e109e7c610a6de2601ba9c89e767536bc84cca492663f"),
}
ROUTE = "recorded-interleaved"
MODALITIES = ["text", "audio"]
URL = "http://127.0.0.1:8091"
ENDPOINT = "ws://127.0.0.1:8091/v1/realtime"
SEED = 42
GIB = 1024 ** 3
MODEL_DIR = "models/LFM3-Omni-2B-GGUF"
MODEL_NAME = "LFM3-Omni-2B-Q4_K_M.gguf"
PROJECTOR_NAME = "mmproj-LFM3-Omni-2B-Q4_K_M.gguf"
RUNNER = "models/runner/llama-b12032-cuda/files/llama-b12032/llama-server"


def load_sample(root):
    import pyarrow.parquet as parquet

    cases, audio, requests = {}, [], []
    for subset, (total, digest) in DATA.items():
        path = root / subset / "test-00000-of-00001.parquet"
        if sha256_file(path) != digest:
            raise ValueError(f"{subset} does not match the pinned Parquet hash")
        dataset = parquet.ParquetFile(path)
        if dataset.metadata.num_rows != total:
            raise ValueError(f"Unexpected row count: {subset}")
        for index, row in enumerate(next(dataset.iter_batches(batch_size=3)).to_pylist()):
            case_id = f"{subset}-{index}"
            wav = row.pop("audio")["bytes"]
            info, valid = _input_wav_info(wav)
            if not valid:
                raise ValueError(f"Invalid benchmark audio: {case_id}")
            cases[case_id] = {**row, "input_audio": info}
            audio.append(wav)
            requests.append({
                "request_id": f"vr-{len(requests) + 1:04d}", "case_id": case_id,
                "route": ROUTE, "history_mode": "fresh_session",
            })
    plan = {
        "dataset_revision": DATA_REVISION,
        "dataset_sha256": sha256(_encoded({key: digest for key, (_, digest) in DATA.items()})),
        "order_seed": None,
        "routes": {ROUTE: {"input": "wav", "outputs": MODALITIES}},
        "cases": cases,
        "requests": requests,
    }
    return plan, audio


def capture_sample(args, plan, audio):
    model_dir = PurePosixPath(args.model_dir)
    identity = provenance(SimpleNamespace(
        url=URL, audio_source="voicebench_google_tts", server_identity=args.identity,
        model=str(model_dir / MODEL_NAME),
        projector=str(model_dir / PROJECTOR_NAME),
        runner=RUNNER,
    ))
    instructions = f"Respond in interleaved text and audio. {STOCK_STYLE}"
    settings = {"max_output_tokens": CAP, "output_modalities": MODALITIES,
                "audio_append_chunk_bytes": 6400, "audio_commit": True}
    prompt_hash = sha256(instructions.encode())
    recorder = EvidenceRun(args.run, plan, provenance={
        **identity, **settings, "capture_kind": "public_dataset_adapter_smoke",
        "seed": identity["server_reported_seed"], "system_prompt_sha256": prompt_hash,
    })
    deadline = time.monotonic() + 300
    for wav in audio:
        if time.monotonic() >= deadline or read_windows_memory().headroom_bytes < 8 * GIB:
            raise RuntimeError("Stopped before next request: capture limit or host commit guard")
        if not recorder.begin(endpoint=ENDPOINT, template_sha256=prompt_hash,
                              generation=settings, input_wav=wav):
            raise RuntimeError("Recorder rejected verified audio")
        result = capture(recorder, ENDPOINT, MODALITIES, instructions, None, wav,
                         min(deadline, time.monotonic() + 60))
        print(f"{result['case_id']}: {result['failure'] or 'completed'}; "
              f"decoded audio: {result['pcm'] is not None}", flush=True)
        if result["failure"] == "transport_disconnect":
            raise RuntimeError("Stopped after transport disconnect; attempt preserved")


def load_scorers(upstream):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(upstream), *args], encoding="utf-8",
        ).strip()

    if git("rev-parse", "HEAD") != SCORER_REVISION or git(
        "status", "--porcelain", "--untracked-files=all", "--", "src/evaluator",
    ):
        raise ValueError("Expected unmodified VoiceBench scorer at the pinned commit")
    # Load only the original text scorers, avoiding unrelated evaluator dependencies.
    package = ModuleType("turnwave_upstream_voicebench")
    package.__path__ = [str(upstream.resolve() / "src" / "evaluator")]
    sys.modules[package.__name__] = package
    mcq = importlib.import_module(f"{package.__name__}.mcq")
    ifeval = importlib.import_module(f"{package.__name__}.ifeval")
    return mcq.MCQEvaluator(), ifeval.IFEvaluator()


def score_sample(run, plan, upstream):
    manifest, members, manifest_bytes = _validate_manifest(run, require_complete=False)
    run_bytes = (run / "run.json").read_bytes()
    if sha256(run_bytes) != members["run.json"]["sha256"]:
        raise ValueError("Capture checkpoint changed during verification")
    state = json.loads(run_bytes)
    observed = state.get("provenance", {})
    if (observed.get("capture_kind") != "public_dataset_adapter_smoke"
            or observed.get("input_audio_source") != "voicebench_google_tts"
            or observed.get("model_sha256") != MODEL_SHA256
            or observed.get("projector_sha256") != PROJECTOR_SHA256
            or not (observed.get("server_props", {}).get("build_info") or "").startswith("b12032-")
            or state["plan_sha256"] != _plan_hash(plan) or not state["rows"]):
        raise ValueError("Expected live recorded attempts from the fixed VoiceBench sample")
    if state["active"] is not None:
        raise ValueError("Seal the interrupted request before scoring")
    requests = plan["requests"]
    rows = state["rows"]
    complete = len(rows) == len(requests)
    if (len(rows) > len(requests) or state["status"] != manifest["status"]
            or complete != (state["status"] == "complete")):
        raise ValueError("Capture status does not agree with the planned roster")
    expected_members = {"run.json"}
    for row, request in zip(rows, requests):
        if (any(row.get(key) != value for key, value in request.items())
                or row.get("input_wav") != plan["cases"][request["case_id"]]["input_audio"]):
            raise ValueError("Capture is not a verified prefix of the planned requests")
        for member in row["files"]:
            path = member["path"]
            if members.get(path) != member or path in expected_members:
                raise ValueError(f"Capture row lists an invalid member: {path}")
            expected_members.add(path)
    if expected_members != set(members):
        raise ValueError("Capture contains a manifest member with no request")

    scorers = dict(zip(DATA, load_scorers(upstream), strict=True))
    groups = {subset: [] for subset in DATA}
    for row in rows:
        case_id = row["case_id"]
        groups[case_id.rsplit("-", 1)[0]].append({
            **plan["cases"][case_id], "response": row.get("visible_text", ""),
            "failure": row.get("failure"), "decoded_audio": row.get("pcm") is not None,
        })
    metrics = {}
    for subset, results in groups.items():
        text_count = sum(bool(row["response"].strip()) for row in results)
        summary = {
            "rows_planned": sum(item["case_id"].startswith(f"{subset}-") for item in requests),
            "rows_finalized": len(results), "rows_with_text": text_count,
            "routes_completed": sum(row["failure"] is None for row in results),
            "decoded_audio": sum(row["decoded_audio"] for row in results),
        }
        metrics[subset] = summary
        if not text_count:
            continue
        scorer = scorers[subset]
        random.seed(SEED)
        summary["upstream_text_diagnostic"] = scorer.evaluate(results)
        if subset == "openbookqa":
            choices = [scorer.extract_answer(row["response"]) for row in results]
            summary["unparsed"] = choices.count(None)
            summary["complete_and_correct_without_guessing"] = sum(
                row["failure"] is None and answer == row["reference"]
                for answer, row in zip(choices, results, strict=True)
            )
    return {
        "scope": "adapter smoke; emitted text only, including partial responses",
        "dataset_revision": DATA_REVISION, "scorer_revision": SCORER_REVISION,
        "scorer_seed": SEED, "plan_sha256": state["plan_sha256"],
        "capture_manifest_sha256": sha256(manifest_bytes),
        "requests_planned": len(requests), "requests_finalized": len(rows),
        "unattempted_cases": [request["case_id"] for request in requests[len(rows):]],
        "unassessed_audio": sum(row.get("pcm") is not None for row in rows),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    action = parser.add_subparsers(dest="action", required=True)
    action.add_parser("check")
    record = action.add_parser("capture")
    record.add_argument("--identity", type=Path, required=True)
    record.add_argument("--run", type=Path, required=True)
    record.add_argument("--model-dir", default=MODEL_DIR, help="Linux path to the pinned model and projector")
    score = action.add_parser("score")
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--upstream", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        plan, audio = load_sample(args.data)
        if args.action == "capture":
            capture_sample(args, plan, audio)
        elif args.action == "score":
            result = score_sample(args.run, plan, args.upstream)
            with args.out.open("xb") as stream:
                stream.write(_encoded(result))
            print(json.dumps(result, indent=2))
        else:
            print(f"Verified the official datasets and {len(audio)} fixed input WAVs")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
