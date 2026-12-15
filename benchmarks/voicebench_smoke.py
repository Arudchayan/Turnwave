"""Replay a fixed six-row VoiceBench sample through Turnwave and score its text."""

import argparse
import importlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

from benchmarks.laptop_telemetry import read_windows_memory
from benchmarks.provenance import sha256_file
from benchmarks.voice_reliability import EvidenceRun, _encoded, _input_wav_info, _plan_hash, sha256
from benchmarks.voice_reliability_bringup import CAP, capture, provenance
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
    identity = provenance(SimpleNamespace(
        url=URL, audio_source="voicebench_google_tts", server_identity=args.identity,
        model=Path("models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf"),
        projector=Path("models/LFM3-Omni-2B-GGUF/mmproj-LFM3-Omni-2B-Q4_K_M.gguf"),
        runner=Path("models/runner/llama-b12032-cuda/files/llama-b12032/llama-server"),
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
    manifest = json.loads((run / "manifest.json").read_bytes())
    for member in manifest["files"]:
        path = run / member["path"]
        if path.stat().st_size != member["bytes"] or sha256_file(path) != member["sha256"]:
            raise ValueError(f"Capture evidence differs: {member['path']}")
    state = json.loads((run / "run.json").read_bytes())
    provenance = state.get("provenance", {})
    if (provenance.get("capture_kind") != "public_dataset_adapter_smoke"
            or provenance.get("input_audio_source") != "voicebench_google_tts"
            or state["plan_sha256"] != _plan_hash(plan) or not state["rows"]):
        raise ValueError("Expected live recorded attempts from the fixed VoiceBench sample")
    scorers = dict(zip(DATA, load_scorers(upstream), strict=True))
    groups = {subset: [] for subset in DATA}
    for row in state["rows"]:
        case_id = row["case_id"]
        groups[case_id.rsplit("-", 1)[0]].append({
            **plan["cases"][case_id], "response": row.get("visible_text", ""),
        })
    metrics = {}
    for subset, rows in groups.items():
        if not rows:
            continue
        scorer = scorers[subset]
        random.seed(SEED)
        summary = {"rows": len(rows), "upstream_metrics": scorer.evaluate(rows)}
        if subset == "openbookqa":
            choices = [scorer.extract_answer(row["response"]) for row in rows]
            summary["unparsed"] = choices.count(None)
            summary["correct_without_guessing"] = sum(
                answer == row["reference"] for answer, row in zip(choices, rows, strict=True)
            )
        metrics[subset] = summary
    return {
        "scope": "adapter smoke; emitted text only, including partial responses",
        "dataset_revision": DATA_REVISION, "scorer_revision": SCORER_REVISION,
        "scorer_seed": SEED, "requests_planned": len(plan["requests"]),
        "requests_attempted": len(state["rows"]),
        "completed_routes": sum(row.get("failure") is None for row in state["rows"]),
        "decoded_audio": sum(row.get("pcm") is not None for row in state["rows"]),
        "unassessed_audio": sum(row.get("pcm") is not None for row in state["rows"]),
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
