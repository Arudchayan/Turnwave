import io
import json

import pytest

from scripts import spoken_style_pilot as pilot


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_dry_runs_are_offline(tmp_path, monkeypatch, capsys):
    def unexpected(*args):
        pytest.fail("dry run entered the live path")

    monkeypatch.setattr(pilot, "run_pilot", unexpected)
    out = tmp_path / "not-created"
    assert pilot.main(["--dry-run", "--out-dir", str(out)]) == 0
    full = json.loads(capsys.readouterr().out)
    assert full["mode"] == "full"
    assert full["request_count"] == 80
    assert full["temperature"] == 0
    assert full["max_output_tokens"] == 256
    assert [row["arm"] for row in full["request_order"][:8]] == [
        "stock", "spoken", "spoken", "stock", "stock", "spoken", "spoken", "stock",
    ]
    assert pilot.main(["--dry-run", "--smoke", "--out-dir", str(out)]) == 0
    smoke = json.loads(capsys.readouterr().out)
    assert smoke["mode"] == "smoke"
    assert [row["case_id"] for row in smoke["request_order"]] == [
        "quick-01", "quick-01", "follow-up-01", "follow-up-01",
    ]
    assert not out.exists()


@pytest.mark.parametrize(("field", "value", "message"), [
    ("id", "quick-02", "duplicate"),
    ("category", "detail", "10 items"),
    ("context", [{"role": "user", "content": "Unexpected"}], "context roles"),
    ("required_points", [""], "required_points"),
])
def test_invalid_dataset(field, value, message):
    data = read_json(pilot.DEFAULT_DATASET)
    data["items"][0][field] = value
    with pytest.raises(ValueError, match=message):
        pilot.validate_dataset(data)


def test_diagnostic_is_separate_and_counterbalanced(tmp_path, capsys):
    assert pilot.main(["--diagnostic", "--dry-run", "--dataset", str(tmp_path / "absent")]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "diagnostic"
    assert plan["request_count"] == 12
    for case_id in ("diag-quick", "diag-follow-up"):
        arms = [r["arm"] for r in plan["request_order"] if r["case_id"] == case_id]
        assert len(arms) == 6
        assert set(arms[::2]) == {"stock", "spoken"}


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    out = tmp_path / "pilot"
    args = ["--out-dir", str(out), "--model-path", "test.gguf",
            "--projector-path", "test-mmproj.gguf"]
    calls = []

    def fake_request(url, instructions, text):
        calls.append((instructions, text))
        checkpoint = read_json(out / "run.json")
        assert len(checkpoint["rows"]) == len(calls) - 1
        assert checkpoint["status"] == "running"
        return dict(reply=f"Reply {len(calls)}", audio_s=0.1, elapsed_s=0.2,
                    truncated=len(calls) == 1, error=None)

    monkeypatch.setattr(pilot, "server_provenance", lambda *args: {"model_sha256": "fake hash"})
    monkeypatch.setattr(pilot, "realtime_request", fake_request)
    monkeypatch.setattr(pilot, "tokenize_reply", lambda url, reply: 7)
    return out, args, calls


def test_full_checkpoint_and_blind_artifacts(fake_run):
    out, args, calls = fake_run
    assert pilot.main(args) == 0
    run = read_json(out / "run.json")
    assert run["status"] == "complete"
    assert run["mode"] == "full"
    assert run["provenance"]["dataset_sha256"] == run["dataset_sha256"]
    assert run["provenance"]["system_prompt_sha256"] == run["system_prompt_sha256"]
    assert len(run["rows"]) == len(calls) == 80
    assert run["rows"][0]["reply_tokens"] == 7
    assert run["rows"][0]["truncated"] is True
    assert calls[20][1] == calls[21][1]
    assert calls[20][1].startswith("Prior exchange (for context)\nUser: ")
    assert "\nAssistant: " in calls[20][1]
    assert "\n\nCurrent request:\n" in calls[20][1]
    assert calls[20][0] == pilot.SYSTEM_PROMPTS["stock"]
    assert calls[21][0] == pilot.SYSTEM_PROMPTS["spoken"]

    blind = read_json(out / "blind.json")
    key = read_json(out / "arm_key.json")
    assert blind["seed"] == 42
    by_case_arm = {(row["case_id"], row["arm"]): row for row in run["rows"]}
    assert [entry["reply"] for entry in blind["responses"]] != [row["reply"] for row in run["rows"]]
    for entry in blind["responses"]:
        assert set(entry) == {
            "blind_id", "case_id", "category", "context", "prompt", "required_points", "reply",
        }
        identity = key[entry["blind_id"]]
        assert set(identity) == {"case_id", "arm"}
        assert entry["reply"] == by_case_arm[identity["case_id"], identity["arm"]]["reply"]
    assert len(key) == 80
    with pytest.raises(SystemExit) as exc:
        pilot.main(args)
    assert exc.value.code == 1
    assert read_json(out / "run.json") == run


def test_diagnostic_stops_without_grading_bundle(fake_run, monkeypatch):
    out, args, calls = fake_run
    request = pilot.realtime_request

    def intermittent(*argv):
        row = request(*argv)
        if len(calls) == 2:
            row.update(error="No audio", audio_s=None)
        return row

    monkeypatch.setattr(pilot, "realtime_request", intermittent)
    with pytest.raises(SystemExit) as exc:
        pilot.main(args + ["--diagnostic"])
    assert exc.value.code == 1
    run = read_json(out / "run.json")
    assert run["mode"] == "diagnostic"
    assert run["status"] == "partial"
    assert len(run["rows"]) == 2
    assert not (out / "blind.json").exists()


def test_blinded_grades_round_trip_from_runner_to_scorer(fake_run, monkeypatch, tmp_path):
    from scripts import score_spoken_style_pilot as scorer

    out, args, calls = fake_run

    def tokenize(url, reply):
        instructions, _ = calls[-1]
        return 10 if instructions == pilot.SYSTEM_PROMPTS["stock"] else 8

    monkeypatch.setattr(pilot, "tokenize_reply", tokenize)
    assert pilot.main(args) == 0
    blind = read_json(out / "blind.json")
    grades_path = tmp_path / "grades.json"
    grades_path.write_text(json.dumps({
        entry["blind_id"]: {"adequate": True, "readability": 2}
        for entry in blind["responses"]
    }), encoding="utf-8")
    summary_path = tmp_path / "summary.json"
    assert scorer.main([
        "--run", str(out / "run.json"), "--key", str(out / "arm_key.json"),
        "--grades", str(grades_path), "--out", str(summary_path),
    ]) == 0
    summary = read_json(summary_path)
    assert summary["advance"] is True
    assert summary["token_reduction"] == pytest.approx(0.2)


@pytest.mark.parametrize(("smoke", "failures", "expected"), [
    (True, {1}, 1),
    (False, {1, 2, 4, 5, 6}, 6),
    (False, {1}, 80),
])
def test_realtime_error_cutoff(fake_run, monkeypatch, smoke, failures, expected):
    out, args, calls = fake_run
    fake_request = pilot.realtime_request

    def intermittent(*args):
        row = fake_request(*args)
        if len(calls) in failures:
            row["error"] = "Broken stream"
        return row

    monkeypatch.setattr(pilot, "realtime_request", intermittent)
    if smoke:
        args.append("--smoke")
    if expected == 80:
        assert pilot.main(args) == 0
        assert all(entry["reply"] != "Reply 1"
                   for entry in read_json(out / "blind.json")["responses"])
    else:
        with pytest.raises(SystemExit) as exc:
            pilot.main(args)
        assert exc.value.code == 1
        assert not (out / "blind.json").exists()
        assert not (out / "arm_key.json").exists()
    run = read_json(out / "run.json")
    assert run["status"] == ("complete" if expected == 80 else "partial")
    assert len(run["rows"]) == expected
    assert run["rows"][0]["error"] == "Broken stream"
    assert run["rows"][0]["reply_tokens"] is None


def test_tokenizer_failure_retains_the_request(fake_run, monkeypatch):
    out, args, _ = fake_run

    def malformed(request, *, timeout):
        assert request.full_url == pilot.DEFAULT_URL + "/tokenize"
        assert request.method == "POST"
        assert json.loads(request.data) == {"content": "Reply 1", "add_special": False}
        return io.BytesIO(b'{"tokens":[true]}')

    monkeypatch.setattr(pilot, "tokenize_reply", tokenize_reply)
    monkeypatch.setattr(pilot, "urlopen", malformed)
    with pytest.raises(SystemExit) as exc:
        pilot.main(args)
    assert exc.value.code == 1
    run = read_json(out / "run.json")
    assert run["status"] == "partial"
    assert len(run["rows"]) == 1
    assert run["rows"][0]["reply_tokens"] is None
    assert "Tokenization failed" in run["rows"][0]["error"]
    assert not (out / "blind.json").exists()


tokenize_reply = pilot.tokenize_reply


@pytest.mark.parametrize(("mismatch", "temperature"), [(False, 0), (True, 0), (False, 0.7)])
def test_server_provenance(tmp_path, monkeypatch, mismatch, temperature):
    model, projector = tmp_path / "model.gguf", tmp_path / "projector.gguf"
    record = {
        "server_model_path": str(tmp_path / "other.gguf" if mismatch else model),
        "server_props": {"default_generation_settings": {
            "params": {"temperature": temperature, "seed": 4294967295}}},
        "git_commit": "fake commit", "git_dirty": False,
        "model_sha256": "fake model hash", "projector_sha256": "fake projector hash",
    }

    def verified(url, requested_model, requested_projector):
        assert url == pilot.DEFAULT_URL
        assert (requested_model, requested_projector) == (model, projector)
        return model, projector, model.name

    monkeypatch.setattr(pilot, "verify_server", verified)
    def collect(**kwargs):
        assert kwargs.get("seed") is None
        return record

    monkeypatch.setattr(pilot, "collect_provenance", collect)
    if mismatch or temperature:
        with pytest.raises(ValueError, match="disagrees" if mismatch else "greedy"):
            pilot.server_provenance(pilot.DEFAULT_URL, model, projector)
    else:
        provenance = pilot.server_provenance(pilot.DEFAULT_URL, model, projector)
        assert provenance["served_id"] == model.name
        assert provenance["server_reported_seed"] == 4294967295
        assert provenance["blind_seed"] == 42


@pytest.mark.parametrize("has_audio", [True, False])
def test_smoke_uses_fresh_realtime_connections(fake_run, monkeypatch, has_audio):
    import realtime_client

    out, args, _ = fake_run
    sockets = []

    class Socket:
        def __init__(self):
            self.closed = False
            self.sent = []
            events = [
                {"type": "session.created"},
                {"type": "session.updated"},
                {"type": "response.output_text.delta", "delta": "<think>hidden</think>Visible."},
            ]
            if has_audio:
                events.append({"type": "response.output_audio.delta", "delta": "AAAAAA=="})
            events.append({"type": "response.done", "response": {
                "status": "incomplete" if has_audio else "completed",
                "usage": {"output_tokens": 7},
            }})
            self.events = iter(events)

        def settimeout(self, timeout):
            pass

        def send(self, payload):
            self.sent.append(json.loads(payload))

        def recv(self):
            return json.dumps(next(self.events))

        def close(self):
            self.closed = True

    def connect(url, *, timeout):
        assert url == "ws://127.0.0.1:8091/v1/realtime"
        assert all(socket.closed for socket in sockets)
        socket = Socket()
        sockets.append(socket)
        return socket

    monkeypatch.setenv("LOCALVOICE_MAX_OUTPUT_TOKENS", "123")
    monkeypatch.setattr(realtime_client.websocket, "create_connection", connect)
    monkeypatch.setattr(pilot, "realtime_request", realtime_request)
    if not has_audio:
        with pytest.raises(SystemExit) as exc:
            pilot.main(args + ["--smoke"])
        assert exc.value.code == 1
        run = read_json(out / "run.json")
        assert run["status"] == "partial"
        assert len(sockets) == len(run["rows"]) == 1
        assert sockets[0].closed
        row = run["rows"][0]
        assert row["reply"] == "Visible."
        assert row["audio_s"] is None
        assert row["audio_samples"] == 0
        assert row["events"].get("response.output_audio.delta", 0) == 0
        assert row["completion"] == {"status": "completed", "usage": {"output_tokens": 7}}
        assert row["reply_tokens"] is None
        assert "no audio" in row["error"]
        assert not (out / "blind.json").exists()
        assert not (out / "arm_key.json").exists()
        return
    assert pilot.main(args + ["--smoke"]) == 0
    run = read_json(out / "run.json")
    assert run["mode"] == "smoke"
    assert len(sockets) == 4
    for socket, row in zip(sockets, run["rows"], strict=True):
        assert socket.closed
        session, item, response = socket.sent
        assert session["session"]["instructions"] == pilot.SYSTEM_PROMPTS[row["arm"]]
        assert session["session"]["max_output_tokens"] == 256
        assert response["response"]["max_output_tokens"] == 256
        assert item["item"]["role"] == "user"
        assert row["reply"] == "Visible."
        assert row["truncated"] is True
        assert row["audio_s"] == pytest.approx(2 / 24000)
        assert row["events"]["response.output_audio.delta"] == 1
        assert row["elapsed_s"] >= 0


realtime_request = pilot.realtime_request
