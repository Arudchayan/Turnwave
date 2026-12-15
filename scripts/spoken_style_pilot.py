"""Run the paired spoken-style pilot against a dedicated local realtime server."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmarks.live_server import local_path, verify_server  # noqa: E402
from benchmarks.provenance import collect_provenance  # noqa: E402

DEFAULT_DATASET = ROOT / "benchmarks/datasets/turnwave_spoken_style_pilot_v1.json"
DEFAULT_URL = "http://127.0.0.1:8091"
CATEGORIES = ("quick", "follow_up", "detail", "brevity_trap")
ARMS = ("stock", "spoken")
MAX_TOKENS = 256
BLIND_SEED = 42
MODE_INSTRUCTION = "Respond with interleaved text and audio."
STOCK_STYLE = (
    "Answer appropriately to the question and context: provide rich, detailed answers "
    "and stories when requested, and concise answers when asked for quick facts. "
    "Follow the user's instructions exactly. When the user tells you their name, "
    "remember it as the user's name."
)
SPOKEN_STYLE = (
    "Answer as if speaking aloud. Lead with the answer. For a simple request, one or "
    "two sentences are usually enough. When the user asks for an explanation or "
    "instructions, include the detail and steps they need. Keep conditions, caveats, "
    "and quantities that change the answer. Use plain wording and avoid Markdown, "
    "filler, and repeated summaries. When the user tells you their name, remember "
    "it as the user's name."
)
SYSTEM_PROMPTS = {
    "stock": f"{MODE_INSTRUCTION} {STOCK_STYLE}",
    "spoken": f"{MODE_INSTRUCTION} {SPOKEN_STYLE}",
}
DIAGNOSTIC_CASES = (
    {"id": "diag-quick", "category": "quick", "context": [],
     "prompt": "Say the total aloud: four blue beads plus three green beads."},
    {"id": "diag-follow-up", "category": "follow_up", "context": [
        {"role": "user", "content": "The craft table opens at two in Room C."},
        {"role": "assistant", "content": "Two o'clock, Room C."},
    ], "prompt": "Repeat the room and time aloud."},
)


def _nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def validate_dataset(dataset):
    items = dataset.get("items") if isinstance(dataset, dict) else None
    if not isinstance(items, list) or len(items) != 40:
        raise ValueError("Dataset must have exactly 40 items")

    ids, prompts = set(), set()
    counts = Counter()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each item must be an object")
        case_id, prompt = item.get("id"), item.get("prompt")
        if not _nonblank(case_id) or not _nonblank(prompt):
            raise ValueError("Each case needs a nonblank id and prompt")
        if case_id in ids or prompt.strip() in prompts:
            raise ValueError(f"{case_id}: duplicate case id or prompt")
        ids.add(case_id)
        prompts.add(prompt.strip())
        category = item.get("category")
        if category not in CATEGORIES:
            raise ValueError(f"{case_id}: invalid category")
        counts[category] += 1
        points = item.get("required_points")
        if not isinstance(points, list) or not points or not all(map(_nonblank, points)):
            raise ValueError(f"{case_id}: required_points must contain nonblank strings")
        context = item.get("context")
        roles = ("user", "assistant") if category == "follow_up" else ()
        if (not isinstance(context, list) or len(context) != len(roles)
                or any(not isinstance(line, dict) or line.get("role") != role
                       or not _nonblank(line.get("content")) for line, role in zip(context, roles))):
            raise ValueError(f"{case_id}: expected context roles {list(roles)}")
    if counts != dict.fromkeys(CATEGORIES, 10):
        raise ValueError("Dataset must have 10 items in each category")
    return items


def user_input(case):
    if not case["context"]:
        return case["prompt"]
    prior = "\n".join(f"{line['role'].title()}: {line['content']}" for line in case["context"])
    return f"Prior exchange (for context)\n{prior}\n\nCurrent request:\n{case['prompt']}"


def request_order(cases, smoke):
    if smoke:
        cases = [next(case for case in cases if case["category"] == category)
                 for category in ("quick", "follow_up")]
    return [(case, arm) for index, case in enumerate(cases)
            for arm in (ARMS if index % 2 == 0 else ARMS[::-1])]


def server_provenance(url, model_path, projector_path):
    model, projector, served_id = verify_server(url, model_path, projector_path)
    record = collect_provenance(server_url=url, model_path=model,
                                projector_path=projector)
    reported_model = record["server_model_path"]
    if not _nonblank(reported_model) or local_path(reported_model) != model:
        raise ValueError("/props model_path disagrees with the verified llama-server model")
    props = record["server_props"]
    defaults = props.get("default_generation_settings")
    params = defaults.get("params", defaults) if isinstance(defaults, dict) else None
    temperature = params.get("temperature") if isinstance(params, dict) else None
    if type(temperature) not in (int, float) or temperature != 0:
        raise ValueError("/props must confirm greedy server defaults (start with --temp 0)")
    for field in ("git_commit", "git_dirty", "model_sha256", "projector_sha256"):
        if record[field] is None:
            raise ValueError(f"Could not verify {field}")
    return dict(record, model_path=str(model), projector_path=str(projector),
                served_id=served_id, server_reported_seed=params.get("seed"),
                blind_seed=BLIND_SEED)


def realtime_request(url, instructions, text):
    from client import Turn, strip_think_tags
    from realtime_client import RealtimeClient

    events = Counter()
    completion = {}

    class TracedSocket:
        def __init__(self, socket):
            self.socket = socket

        def __getattr__(self, name):
            return getattr(self.socket, name)

        def recv(self):
            raw = self.socket.recv()
            try:
                event = json.loads(raw)
                kind = event.get("type")
                if isinstance(kind, str):
                    events[kind] += 1
                if kind == "response.done":
                    response = event.get("response") or {}
                    completion.update(status=response.get("status"), usage=response.get("usage"))
            except (AttributeError, TypeError, ValueError):
                pass  # The client still validates and handles the original message.
            return raw

    class PilotClient(RealtimeClient):
        def _effective_system_prompt(self, base_prompt=None, rollover_summary=""):
            return instructions

        def _stream(self, ws, turn, on_audio=None):
            return super()._stream(TracedSocket(ws), turn, on_audio)

    ws_url = "ws://" + url.removeprefix("http://") + "/v1/realtime"
    client = PilotClient(url=ws_url, max_output_tokens=MAX_TOKENS, rolling_context=False)
    client.max_output_tokens = MAX_TOKENS  # Override the product's environment cap.
    turn = Turn()
    started = time.perf_counter()
    try:
        client.chat_text(text, turn, first=True, max_tokens=MAX_TOKENS)
        elapsed = time.perf_counter() - started
    finally:
        client.close()
    reply, _ = strip_think_tags(turn.text)
    return {
        "reply": reply,
        "elapsed_s": elapsed,
        "audio_s": turn.audio_samples / client.sample_rate if turn.audio_samples else None,
        "audio_samples": turn.audio_samples,
        "events": dict(events),
        "completion": completion,
        "truncated": turn.truncated,
        "error": turn.error or (None if reply.strip() else "Empty visible reply"),
    }


def tokenize_reply(url, reply):
    request = Request(url + "/tokenize",
                      data=json.dumps({"content": reply, "add_special": False}).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=10) as response:
        payload = json.load(response)
    tokens = payload.get("tokens") if isinstance(payload, dict) else None
    if (not isinstance(tokens, list) or not tokens
            or any(type(token) is not int or token < 0 for token in tokens)):
        raise ValueError("/tokenize did not return valid token IDs for the visible reply")
    return len(tokens)


def _write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def blind_outputs(order, rows):
    entries = list(zip(order, rows, strict=True))
    random.Random(BLIND_SEED).shuffle(entries)
    responses, key = [], {}
    for index, ((case, arm), row) in enumerate(entries, start=1):
        blind_id = f"reply-{index:03d}"
        response = {field: case[field] for field in ("category", "context", "prompt",
                                                      "required_points")}
        # A partial response from a failed request is retained only in the run log.
        reply = "" if row["error"] else row["reply"]
        responses.append(dict(response, blind_id=blind_id, case_id=case["id"], reply=reply))
        key[blind_id] = {"case_id": case["id"], "arm": arm}
    return {"seed": BLIND_SEED, "responses": responses}, key


def run_pilot(args, order, plan):
    args.out_dir.mkdir(parents=True, exist_ok=False)
    run_path = args.out_dir / "run.json"
    blind_path = args.out_dir / "blind.json"
    key_path = args.out_dir / "arm_key.json"
    rows = []
    report = dict(plan, status="running", rows=rows, provenance=None)
    _write_json(run_path, report)
    streak = 0
    try:
        provenance = server_provenance(args.url, args.model_path, args.projector_path)
        report["provenance"] = dict(provenance, dataset_sha256=plan["dataset_sha256"],
                                    system_prompt_sha256=plan["system_prompt_sha256"])
        _write_json(run_path, report)
        for case, arm in order:
            row = dict(case_id=case["id"], category=case["category"], arm=arm, reply_tokens=None)
            row.update(realtime_request(args.url, SYSTEM_PROMPTS[arm], user_input(case)))
            rows.append(row)
            if not row["error"]:
                try:
                    row["reply_tokens"] = tokenize_reply(args.url, row["reply"])
                except (ValueError, OSError) as exc:
                    row["error"] = f"Tokenization failed: {exc}"
                    raise ValueError(f"{case['id']}/{arm}: {row['error']}") from exc
            _write_json(run_path, report)
            streak = streak + 1 if row["error"] else 0
            if row["error"] and (plan["mode"] != "full" or streak >= 3):
                raise ValueError(f"Stopping after {case['id']}/{arm}: {row['error']}")
        report["status"] = "complete"
        _write_json(run_path, report)
        if plan["mode"] != "diagnostic":
            blind, key = blind_outputs(order, rows)
            _write_json(blind_path, blind)
            _write_json(key_path, key)
    except BaseException as exc:
        blind_path.unlink(missing_ok=True)
        key_path.unlink(missing_ok=True)
        report.update(status="partial", error=str(exc) or type(exc).__name__)
        _write_json(run_path, report)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out-dir", type=Path, help="new directory for the run artifacts")
    parser.add_argument("--url", default=DEFAULT_URL, help="dedicated llama-server HTTP root")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--projector-path", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="print the plan without running it")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="check two holdout pairs")
    modes.add_argument("--diagnostic", action="store_true", help="repeat two separate prompts three times")
    args = parser.parse_args(argv)
    args.url = args.url.rstrip("/")
    if not args.dry_run and not all((args.out_dir, args.model_path, args.projector_path)):
        parser.error("--out-dir, --model-path and --projector-path are required for a live run")
    try:
        if args.diagnostic:
            dataset_bytes = json.dumps(DIAGNOSTIC_CASES, sort_keys=True).encode("utf-8")
            order = request_order(DIAGNOSTIC_CASES * 3, False)
            # Swap which prompt goes first in the middle repetition so each
            # prompt sees both arm orders.
            order[4:8] = request_order(DIAGNOSTIC_CASES[::-1], False)
        else:
            dataset_bytes = args.dataset.read_bytes()
            cases = validate_dataset(json.loads(dataset_bytes))
            order = request_order(cases, args.smoke)
        plan = {
            "schema": "turnwave.spoken_style_pilot_run.v1",
            "mode": "diagnostic" if args.diagnostic else ("smoke" if args.smoke else "full"),
            "url": args.url,
            "dataset": "embedded diagnostic prompts" if args.diagnostic else str(args.dataset),
            "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "model_path": str(args.model_path) if args.model_path else None,
            "projector_path": str(args.projector_path) if args.projector_path else None,
            "out_dir": str(args.out_dir) if args.out_dir else None,
            "blind_seed": BLIND_SEED,
            "temperature": 0,
            "max_output_tokens": MAX_TOKENS,
            "reply_token_metric": "server /tokenize on visible reply text, add_special=false",
            "system_prompts": SYSTEM_PROMPTS,
            "system_prompt_sha256": {
                arm: hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                for arm, prompt in SYSTEM_PROMPTS.items()
            },
            "request_count": len(order),
            "request_order": [{"case_id": case["id"], "arm": arm} for case, arm in order],
        }
        if args.dry_run:
            print(json.dumps(plan, indent=2))
        else:
            run_pilot(args, order, plan)
            print(f"{plan['mode']} run complete: {len(order)} requests, {args.out_dir / 'run.json'}")
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
