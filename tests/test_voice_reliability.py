import hashlib
from collections import Counter
from copy import deepcopy
from io import BytesIO
from itertools import permutations
import json
import struct
import wave

import pytest

from benchmarks import voice_reliability as voice


@pytest.fixture
def plan():
    return voice.make_plan(voice.DATASET.read_bytes())


def test_dry_run_validates_frozen_fixture_and_balances_each_category(plan, capsys):
    assert voice.main(["--dry-run"]) == 0
    dry_run = json.loads(capsys.readouterr().out)
    assert dry_run == {**plan, "plan_sha256": voice._plan_hash(plan)}
    assert plan["counts"] == {"bring_up": 24, "primary": 72, "repeat": 12}
    assert len(plan["cases"]) == 28
    assert len({request["request_id"] for request in plan["requests"]}) == 108
    for category in voice.CATEGORIES:
        requests = [r for r in plan["requests"] if r["category"] == category and r["phase"] == "primary"]
        orders = [tuple(r["route"] for r in requests[i:i + 3]) for i in range(0, len(requests), 3)]
        assert set(orders) == set(permutations(voice.ROUTES))
        for index in range(0, len(requests), 3):
            assert len({request["case_id"] for request in requests[index:index + 3]}) == 1
    assert Counter(r["category"] for r in plan["requests"] if r["phase"] == "repeat") == {
        category: 3 for category in voice.CATEGORIES
    }
    pilot = voice.DATASET.with_name("turnwave_spoken_style_pilot_v1.json")
    assert {case["prompt"] for case in plan["cases"].values()}.isdisjoint(
        row["prompt"] for row in json.loads(pilot.read_bytes())["items"]
    )


@pytest.mark.parametrize("defect", ["duplicate_case", "duplicate_family", "unbalanced", "changed_control", "bad_stale"])
def test_invalid_fixture_is_rejected(defect):
    data = json.loads(voice.DATASET.read_bytes())
    first = data["families"][0]
    if defect == "duplicate_case":
        first["cases"][1]["id"] = first["cases"][0]["id"]
    elif defect == "duplicate_family":
        data["families"][1]["id"] = first["id"]
    elif defect == "unbalanced":
        data["families"].pop()
    elif defect == "changed_control":
        data["families"][-1]["cases"][1]["facts"]["artist"] = "Jo"
    else:
        row = data["families"][3]["cases"][0]
        row["stale"]["code"] = row["facts"]["code"]
    with pytest.raises(ValueError):
        voice.make_plan(json.dumps(data).encode())


def test_fact_rubric_keeps_missing_wrong_stale_and_contradiction_distinct(plan):
    case = plan["cases"]["state-01"]
    assert voice.score_facts(case, None) is None
    assert voice.score_facts(case, {"code": [" tango  NINE "], "entrance": ["Pine Street"]}) == {
        "adequate": True, "facts": {"code": "correct", "entrance": "correct"},
    }
    assert voice.score_facts(case, {"code": ["Tango Seven"]}) == {
        "adequate": False, "facts": {"code": "stale", "entrance": "missing"},
    }
    assert voice.score_facts(case, {"code": ["Tango Seven", "Tango Nine"]})["facts"]["code"] == "contradiction"
    assert voice.score_facts(plan["cases"]["arith-01"], {"rise": ["7 °F"]})["facts"]["rise"] == "wrong"
    with pytest.raises(ValueError, match="nonblank labelled values"):
        voice.score_facts(case, {"code": "Tango Nine"})


def read_json(path):
    return json.loads(path.read_bytes())


def make_run(tmp_path, plan, count):
    plan["requests"] = plan["requests"][:count]
    return voice.EvidenceRun(tmp_path / "evidence", plan, provenance={"fixture": "fake"})


def begin(run, **kwargs):
    return run.begin(endpoint="fake://test", template_sha256="a" * 64,
                     generation={"seed": None, "max_output_tokens": 256}, **kwargs)


def wav_bytes(rate=16000):
    stream = BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x00\x10" * 12)
    return stream.getvalue()


def assert_manifest(run):
    manifest = read_json(run.directory / "manifest.json")
    assert {entry["path"] for entry in manifest["files"]} == {
        path.relative_to(run.directory).as_posix() for path in run.directory.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    for entry in manifest["files"]:
        payload = (run.directory / entry["path"]).read_bytes()
        assert entry == {"path": entry["path"], "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def test_routes_record_audio_and_independent_fact_evidence(tmp_path, plan):
    run = make_run(tmp_path, plan, 3)
    done = {"status": "completed", "usage": {"output_tokens": 7}}
    assert begin(run)
    run.event({"type": "response.done"}, arrival_ns=100)
    run.finish(raw_text="<raw>Six", visible_text="Six", completion=done, emitted_facts={"sides": ["6"]})
    assert begin(run)
    run.event({"type": "response.output_text.delta", "delta": "Six"}, arrival_ns=100)
    run.event({"type": "response.done"}, arrival_ns=250)
    run.finish(visible_text="Six", completion=done)
    recorded = wav_bytes()
    assert begin(run, input_wav=recorded)
    pcm = struct.pack("<ff", 0.1, -0.1)
    run.event({"type": "response.output_audio.delta"}, arrival_ns=500)
    with pytest.raises(ValueError, match="nondecreasing"):
        run.event({"type": "response.done"}, arrival_ns=400)
    run.event({"type": "response.done"}, arrival_ns=600)
    run.finish(raw_text="<raw>Six", visible_text="Six", completion=done, pcm=pcm,
               emitted_facts={"sides": ["6"]}, audio_facts={"sides": ["7"]})
    result = read_json(run.directory / "run.json")
    text, missing, recorded_row = result["rows"]
    assert result["status"] == "complete"
    assert text["failure"] is None and text["pcm"] is None and text["raw_text"] != text["visible_text"]
    assert missing["failure"] == "missing_audio" and missing["verdicts"]["audio"] is None
    assert recorded_row["input_wav"]["sha256"] == hashlib.sha256(recorded).hexdigest()
    assert recorded_row["pcm"]["samples"] == 2
    assert recorded_row["pcm"]["sha256"] == hashlib.sha256(pcm).hexdigest()
    assert recorded_row["verdicts"]["emitted"]["adequate"] is True
    assert recorded_row["verdicts"]["audio"]["adequate"] is False
    assert recorded_row["completion"] == done
    lines = (run.directory / "events/vr-0003.jsonl").read_bytes().splitlines()
    assert [json.loads(line)["arrival_ns"] for line in lines] == [500, 600]
    assert_manifest(run)
    with pytest.raises(ValueError, match="No new request"):
        begin(run)


@pytest.mark.parametrize("bad_wav", [b"not WAV", wav_bytes(8000), wav_bytes()[:-1], None])
def test_disconnect_and_media_rejection_are_checkpointed_once(tmp_path, plan, bad_wav):
    run = make_run(tmp_path, plan, 3)
    assert begin(run)
    run.finish(failure="transport_disconnect")
    assert begin(run)
    run.finish(failure="truncated", visible_text="partial")
    assert not begin(run, input_wav=bad_wav)
    result = read_json(run.directory / "run.json")
    assert [row["failure"] for row in result["rows"]] == [
        "transport_disconnect", "truncated", "rejected_media_format",
    ]
    assert result["active"] is None
    assert_manifest(run)


def test_no_silent_history_fallback(tmp_path, plan):
    plan["requests"][0]["history_mode"] = "role_delimited"
    run = make_run(tmp_path, plan, 1)
    with pytest.raises(ValueError, match="Unsupported history"):
        begin(run)
    assert read_json(run.directory / "run.json")["active"] is None


def test_interruption_preserves_partial_event_without_replay(tmp_path, plan):
    run = make_run(tmp_path, plan, 2)
    assert begin(run)
    run.event({"type": "response.output_text.delta", "delta": "S"}, arrival_ns=1)
    recovered = voice.EvidenceRun.recover(run.directory, plan)
    assert recovered.state["rows"][0]["failure"] == "interrupted"
    assert recovered.state["active"] is None
    assert_manifest(recovered)
    assert begin(recovered)
    assert recovered.state["active"]["request_id"] == "vr-0002"
    recovered.finish(failure="transport_disconnect")
    assert_manifest(recovered)


def test_write_failure_stops_recorder_and_retains_last_checkpoint(tmp_path, plan, monkeypatch):
    run = make_run(tmp_path, plan, 1)
    assert begin(run)
    run.event({"type": "response.output_text.delta", "delta": "S"}, arrival_ns=1)
    with monkeypatch.context() as mocked:
        def fail_write(path, data):
            raise OSError("disk is unavailable")

        mocked.setattr(voice, "_write_atomic", fail_write)
        with pytest.raises(voice.EvidenceWriteError) as error:
            run.finish(failure="transport_disconnect")
        assert error.value.failure == "evidence_write_failure"
        with pytest.raises(voice.EvidenceWriteError, match="stopped"):
            begin(run)
    recovered = voice.EvidenceRun.recover(run.directory, plan, failure=error.value.failure)
    assert recovered.state["rows"][0]["failure"] == "evidence_write_failure"
    assert_manifest(recovered)


def test_recovery_rejects_changed_plan_unlisted_files_and_tampering(tmp_path, plan):
    run = make_run(tmp_path, plan, 1)
    assert begin(run)
    run.event({"type": "response.done"}, arrival_ns=1)
    run.finish(visible_text="Six", completion={"status": "completed"})
    different = deepcopy(plan)
    different["order_seed"] += 1
    with pytest.raises(ValueError, match="Recovery plan differs"):
        voice.EvidenceRun.recover(run.directory, different)
    unknown = run.directory / "unlisted.txt"
    unknown.write_text("unlisted", encoding="utf-8")
    with pytest.raises(ValueError, match="Unlisted"):
        voice.EvidenceRun.recover(run.directory, plan)
    unknown.unlink()
    (run.directory / "events/vr-0001.jsonl").write_bytes(b"other bytes")
    with pytest.raises(ValueError, match="does not match"):
        voice.EvidenceRun.recover(run.directory, plan)


def test_recovery_repairs_manifest_lag_without_reclassifying_completed_attempt(tmp_path, plan, monkeypatch):
    run = make_run(tmp_path, plan, 1)
    assert begin(run)
    run.event({"type": "response.done"}, arrival_ns=1)
    write = voice._write_atomic

    def fail_manifest(path, data):
        if path.name == "manifest.json":
            raise OSError("manifest cannot be replaced")
        write(path, data)

    with monkeypatch.context() as mocked:
        mocked.setattr(voice, "_write_atomic", fail_manifest)
        with pytest.raises(voice.EvidenceWriteError):
            run.finish(visible_text="Six", completion={"status": "completed"})
    recovered = voice.EvidenceRun.recover(run.directory, plan)
    assert len(recovered.state["rows"]) == 1
    assert recovered.state["rows"][0]["failure"] is None
    assert_manifest(recovered)
