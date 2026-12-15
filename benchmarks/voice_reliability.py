"""Offline request plan and evidence contract for the voice reliability study."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import hashlib
from io import BytesIO
from itertools import permutations
import json
from pathlib import Path
import random
import re
import unicodedata
import wave

DATASET = Path(__file__).parent / "datasets/turnwave_voice_reliability_dev_v1.json"
CATEGORIES = ("arithmetic", "state", "constraint", "control")
ROUTES = {
    "typed_text_only": {"input": "text", "outputs": ["text"]},
    "typed_interleaved": {"input": "text", "outputs": ["text", "audio"]},
    "recorded_speech_interleaved": {"input": "wav", "outputs": ["text", "audio"]},
}
ORDER_SEED = 42
ADAPTER_FAILURES = {"transport_disconnect", "incomplete_response", "truncated"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def normalize(value):
    """Normalize a labelled fact value, not an unstructured model reply."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def score_facts(case, observed):
    """Score required slots. This is not a semantic grader for additional claims."""
    if observed is None:
        return None
    if not isinstance(observed, Mapping):
        raise ValueError("Fact observations must map slot names to lists of values")
    verdicts = {}
    for key, expected in case["facts"].items():
        candidates = observed.get(key, ())
        if (not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes))
                or any(not isinstance(value, str) or not normalize(value) for value in candidates)):
            raise ValueError(f"{key}: expected a sequence of nonblank labelled values")
        values = {normalize(value) for value in candidates}
        expected = normalize(expected)
        stale = normalize(case.get("stale", {}).get(key, ""))
        if not values:
            verdict = "missing"
        elif len(values) > 1:
            verdict = "contradiction"
        elif expected in values:
            verdict = "correct"
        else:
            verdict = "stale" if stale in values else "wrong"
        verdicts[key] = verdict
    return {"adequate": all(value == "correct" for value in verdicts.values()), "facts": verdicts}


def _valid_facts(facts):
    return isinstance(facts, dict) and all(
        isinstance(key, str) and key.strip() and isinstance(value, str) and normalize(value)
        for key, value in facts.items()
    )


def _case_text(case):
    if "prior" in case:
        return f"Prior facts: {case['prior']}\nCurrent request: {case['prompt']}"
    return case["prompt"]


def make_plan(dataset_bytes):
    data = json.loads(dataset_bytes)
    if data.get("schema") != "turnwave.voice_reliability_dev.v1":
        raise ValueError("Unexpected fixture schema")
    bring_up = data["bring_up"]
    families = data["families"]
    if len(bring_up) != 4 or Counter(f["category"] for f in families) != dict.fromkeys(CATEGORIES, 3):
        raise ValueError("Expected four bring-up cases and three families per category")

    cases = bring_up + [case for family in families for case in family["cases"]]
    ids = {case["id"] for case in cases}
    if len(ids) != len(cases) or len({family["id"] for family in families}) != len(families):
        raise ValueError("Case and family IDs must be unique")
    if len({_case_text(case) for case in cases}) != len(cases):
        raise ValueError("Case prompts must be distinct")
    for case in cases:
        facts, stale = case["facts"], case.get("stale", {})
        if not case["id"].strip() or not case["prompt"].strip() or ("prior" in case and not case["prior"].strip()):
            raise ValueError("Case IDs, prompts and prior facts must not be blank")
        if not facts or not _valid_facts(facts) or not _valid_facts(stale):
            raise ValueError(f"{case['id']}: invalid required or stale facts")
        if any(key not in facts or normalize(value) == normalize(facts[key]) for key, value in stale.items()):
            raise ValueError(f"{case['id']}: stale value must differ from the required fact")
    for family in families:
        if len(family["cases"]) != 2:
            raise ValueError(f"{family['id']}: expected two cases")
        first, second = [case["facts"] for case in family["cases"]]
        changed = {key for key in first if normalize(first[key]) != normalize(second.get(key, ""))}
        expected = set() if family["category"] == "control" else {family["changed_fact"]}
        if (first.keys() != second.keys() or changed != expected
                or (family["category"] == "control" and family["changed_fact"] is not None)):
            raise ValueError(f"{family['id']}: invalid minimal-pair change")

    rng = random.Random(ORDER_SEED)
    orders = list(permutations(ROUTES))
    requests = []

    def schedule(phase, case, order, *, category=None, family=None):
        for route in order:
            requests.append({
                "request_id": f"vr-{len(requests) + 1:04d}",
                "phase": phase, "route": route, "case_id": case["id"],
                "category": category, "family": family,
                "history_mode": "labelled_user_block" if "prior" in case else "fresh_session",
            })

    for repeat in range(2):
        for index, case in enumerate(bring_up):
            schedule("bring_up", case, orders[(index + repeat * 3) % len(orders)])
    repeats = []
    for category in CATEGORIES:
        group = [(family["id"], case) for family in families if family["category"] == category
                 for case in family["cases"]]
        rng.shuffle(group)
        balanced = orders.copy()
        rng.shuffle(balanced)
        for (family, case), order in zip(group, balanced, strict=True):
            schedule("primary", case, order, category=category, family=family)
        family, case = rng.choice(group)
        repeats.append((category, family, case, balanced[group.index((family, case))][::-1]))
    for category, family, case, order in repeats:
        schedule("repeat", case, order, category=category, family=family)
    return {
        "schema": "turnwave.voice_reliability_plan.v1", "mode": "offline_contract",
        "dataset_sha256": sha256(dataset_bytes), "order_seed": ORDER_SEED,
        "routes": ROUTES, "counts": dict(Counter(request["phase"] for request in requests)),
        "requests": requests, "cases": {case["id"]: case for case in cases},
    }


def _input_wav_info(wav_bytes):
    info = {"sha256": sha256(wav_bytes), "bytes": len(wav_bytes)}
    try:
        with wave.open(BytesIO(wav_bytes), "rb") as source:
            rate, channels, width, frames = (
                source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getnframes()
            )
            # Bound the read by bytes actually supplied, even when a header overclaims.
            complete = len(source.readframes(min(frames, len(wav_bytes)))) == frames * channels * width
    except (EOFError, wave.Error):
        return info, False
    info.update(rate_hz=rate, channels=channels, sample_width_bytes=width, frames=frames,
                duration_s=frames / rate)
    return info, bool(complete and frames and (rate, channels, width) == (16000, 1, 2))


def _encoded(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"


def _plan_hash(plan):
    return sha256(_encoded({key: value for key, value in plan.items() if key != "plan_sha256"}))


def _write_atomic(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


class EvidenceWriteError(OSError):
    """The writer must stop; explicit recovery can preserve the partial request."""

    failure = "evidence_write_failure"


class EvidenceRun:
    """Single-writer local recorder. Recover only after the previous writer stops."""

    def __init__(self, directory, plan, *, provenance):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "events").mkdir()
        (self.directory / "audio").mkdir()
        self.plan = plan
        self._write_failed = False
        self.state = {
            "schema": "turnwave.voice_reliability_run.v1", "status": "in_progress",
            "plan_sha256": _plan_hash(plan), "dataset_sha256": plan["dataset_sha256"],
            "order_seed": plan["order_seed"], "provenance": provenance, "active": None, "rows": [],
        }
        self._checkpoint()

    def _member(self, name):
        payload = (self.directory / name).read_bytes()
        return {"path": name, "bytes": len(payload), "sha256": sha256(payload)}

    def _require_writer(self):
        if self._write_failed:
            raise EvidenceWriteError("Recorder stopped after an evidence write failure")

    def _checkpoint(self):
        try:
            _write_atomic(self.directory / "run.json", _encoded(self.state))
            files = [self._member("run.json")]
            files.extend(member for row in self.state["rows"] for member in row["files"])
            _write_atomic(self.directory / "manifest.json", _encoded({
                "schema": "turnwave.voice_reliability_manifest.v1",
                "status": self.state["status"], "files": files,
            }))
        except OSError as exc:
            self._write_failed = True
            raise EvidenceWriteError(f"Could not write study checkpoint: {exc}") from exc

    @staticmethod
    def _name(request_id, artifact):
        if not re.fullmatch(r"vr-[0-9]{4}", request_id):
            raise ValueError(f"Invalid request ID: {request_id!r}")
        return f"events/{request_id}.jsonl" if artifact == "events" else f"audio/{request_id}.f32"

    def begin(self, *, endpoint, template_sha256, generation, input_wav=None):
        """Start the next planned attempt; return False if its input was rejected."""
        self._require_writer()
        count = len(self.state["rows"])
        if self.state["active"] is not None or count >= len(self.plan["requests"]):
            raise ValueError("No new request can be started")
        request = self.plan["requests"][count]
        if request["history_mode"] not in {"fresh_session", "labelled_user_block"}:
            raise ValueError("Unsupported history replay")
        if not endpoint.strip() or not re.fullmatch(r"[0-9a-f]{64}", template_sha256):
            raise ValueError("Endpoint and template SHA-256 are required")
        route = self.plan["routes"][request["route"]]
        if route["input"] == "text" and input_wav is not None:
            raise ValueError("Typed route cannot receive WAV data")
        wav_info, valid = None, route["input"] == "text"
        if route["input"] == "wav" and input_wav is not None:
            wav_info, valid = _input_wav_info(input_wav)
        self.state["active"] = {
            **request, "route_contract": route, "endpoint": endpoint,
            "template_sha256": template_sha256, "generation": generation,
            "reference_text": _case_text(self.plan["cases"][request["case_id"]]), "input_wav": wav_info,
        }
        self._last_event_ns = -1
        self._checkpoint()
        if not valid:
            self._close({"failure": "rejected_media_format"})
        return valid

    def event(self, event, *, arrival_ns):
        """Append a raw event with nondecreasing time relative to request start."""
        self._require_writer()
        if self.state["active"] is None:
            raise ValueError("No active request")
        if type(arrival_ns) is not int or arrival_ns < 0 or arrival_ns < self._last_event_ns:
            raise ValueError("Arrival times must be nonnegative and nondecreasing")
        path = self.directory / self._name(self.state["active"]["request_id"], "events")
        record = json.dumps({"arrival_ns": arrival_ns, "event": event}, ensure_ascii=False, allow_nan=False)
        try:
            with path.open("ab") as stream:
                stream.write(record.encode("utf-8") + b"\n")
        except OSError as exc:
            self._write_failed = True
            raise EvidenceWriteError(f"Could not append event: {exc}") from exc
        self._last_event_ns = arrival_ns

    def finish(self, *, raw_text="", visible_text="", completion=None, pcm=b"",
               failure=None, emitted_facts=None, audio_facts=None):
        """Close the active attempt; PCM is mono 24 kHz little-endian float32."""
        self._require_writer()
        active = self.state["active"]
        if active is None:
            raise ValueError("No active request")
        expects_audio = "audio" in active["route_contract"]["outputs"]
        if (failure is not None and failure not in ADAPTER_FAILURES
                or len(pcm) % 4 or (pcm and not expects_audio) or (audio_facts is not None and not pcm)):
            raise ValueError("Invalid failure, PCM, or audio verdict for the route")
        if failure is None:
            if (completion or {}).get("status") != "completed":
                failure = "incomplete_response"
            elif expects_audio and not pcm:
                failure = "missing_audio"
            elif not visible_text.strip():
                failure = "empty_text"
        case = self.plan["cases"][active["case_id"]]
        verdicts = {
            "emitted": score_facts(case, emitted_facts),
            "audio": score_facts(case, audio_facts),
        }
        if pcm:
            try:
                _write_atomic(self.directory / self._name(active["request_id"], "audio"), pcm)
            except OSError as exc:
                self._write_failed = True
                raise EvidenceWriteError(f"Could not write decoded PCM: {exc}") from exc
        self._close({
            "raw_text": raw_text, "visible_text": visible_text, "completion": completion,
            "failure": failure, "verdicts": verdicts,
        })

    def _close(self, result):
        active = self.state["active"]
        event_name = self._name(active["request_id"], "events")
        pcm_name = self._name(active["request_id"], "audio")
        try:
            files = [self._member(name) for name in (event_name, pcm_name) if (self.directory / name).is_file()]
        except OSError as exc:
            self._write_failed = True
            raise EvidenceWriteError(f"Could not hash request evidence: {exc}") from exc
        audio = next((member for member in files if member["path"] == pcm_name), None)
        pcm = None if audio is None else {
            "format": "f32le", "rate_hz": 24000, "channels": 1,
            "samples": audio["bytes"] // 4, "sha256": audio["sha256"],
        }
        self.state["rows"].append({**active, **result, "pcm": pcm, "files": files})
        self.state["active"] = None
        if len(self.state["rows"]) == len(self.plan["requests"]):
            self.state["status"] = "complete"
        self._checkpoint()

    @classmethod
    def recover(cls, directory, plan, *, failure="interrupted"):
        """Verify committed files and seal an interrupted attempt without replay."""
        if failure not in {"interrupted", EvidenceWriteError.failure}:
            raise ValueError("Recovery requires an interruption or known evidence write failure")
        run = cls.__new__(cls)
        run.directory = Path(directory)
        run.plan = plan
        run._write_failed = False
        run.state = json.loads((run.directory / "run.json").read_bytes())
        if run.state["plan_sha256"] != _plan_hash(plan):
            raise ValueError("Recovery plan differs from the checkpoint")
        expected = {"run.json", "manifest.json"}
        for row in run.state["rows"]:
            names = {run._name(row["request_id"], kind) for kind in ("events", "audio")}
            for member in row["files"]:
                name = member["path"]
                if name not in names or run._member(name) != member:
                    raise ValueError(f"Recorded evidence does not match: {name}")
                expected.add(name)
        active = run.state["active"]
        if active:
            expected.update(run._name(active["request_id"], kind) for kind in ("events", "audio"))
        interrupted_temps = {"run.json.tmp", "manifest.json.tmp"}
        if active:
            interrupted_temps.add(run._name(active["request_id"], "audio") + ".tmp")
        abandoned_temps = []
        for path in run.directory.rglob("*"):
            if path.is_file():
                name = path.relative_to(run.directory).as_posix()
                if name in interrupted_temps:
                    abandoned_temps.append(path)
                elif name not in expected:
                    raise ValueError(f"Unlisted evidence file: {name}")
        for path in abandoned_temps:
            path.unlink()
        if active:
            run._close({"failure": failure})
        else:
            run._checkpoint()
        return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--dry-run", action="store_true", required=True)
    args = parser.parse_args(argv)
    try:
        plan = make_plan(args.dataset.read_bytes())
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    plan["plan_sha256"] = _plan_hash(plan)
    print(json.dumps(plan, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
