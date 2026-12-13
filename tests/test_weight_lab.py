import json
from http.server import ThreadingHTTPServer
import struct
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from scripts import weight_lab as lab

NAME = "model.language_model.layers.0.self_attn.out_proj.weight"
PROTECTED = "model.audio_encoder.weight"


def write_weights(folder, tensors, dtype="F32"):
    folder.mkdir(parents=True, exist_ok=True)
    header, payload, offset = {}, [], 0
    for name, values in tensors.items():
        values = np.asarray(values, dtype=np.float32)
        raw = lab.encode(values, dtype)
        header[name] = dict(shape=list(values.shape), dtype=dtype, data_offsets=[offset, offset+len(raw)])
        payload.append(raw)
        offset += len(raw)
    raw_header = json.dumps(header).encode()
    (folder/"model.safetensors").write_bytes(struct.pack("<Q", len(raw_header))+raw_header+b"".join(payload))


@pytest.fixture
def pair(tmp_path):
    a = np.arange(16, dtype=np.float32).reshape(4, 4)/10
    d = np.outer(np.array([.1, .2, .3, .4]), np.array([1, 2, 3, 4])).astype(np.float32)
    for name, weights in [("base", a), ("candidate", a+d)]:
        folder = tmp_path/"models"/name
        write_weights(folder, {NAME: weights, PROTECTED: np.ones((2, 2))})
        write_weights(folder/"audio_tokenizer", {"encoder.weight": np.ones((2, 2))})
        (folder/"config.json").write_text('{"model_type":"test"}')
    return lab.Checkpoint(tmp_path/"models/base"), lab.Checkpoint(tmp_path/"models/candidate")


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_storage_roundtrip(dtype):
    a = np.array([0, -0., 1, -2, .125], dtype=np.float32)
    np.testing.assert_array_equal(lab.decode(lab.encode(a, dtype), dtype), a)


def test_bfloat_rounding_ties_to_even():
    a = np.array([0x3F808000, 0x3F818000], dtype=np.uint32).view(np.float32)
    assert np.frombuffer(lab.encode(a, "BF16"), dtype="<u2").tolist() == [0x3F80, 0x3F82]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_reject_nonfinite_edits(value):
    with pytest.raises(ValueError, match="non-finite"):
        lab.encode(np.array([value]), "BF16")


def test_reject_storage_overflow():
    with pytest.raises(ValueError, match="overflows"):
        lab.encode(np.array([1e20]), "F16")


def test_inventory_and_full_payload_read(pair):
    a, _ = pair
    assert len(a.inventory()) == 2
    assert a.inventory()[0]["layer"] == 0
    assert a.inventory()[1]["component"] == "audio encoder"
    assert a.matrix(NAME).shape == (4, 4)
    assert len(a.digest(NAME)) == 64


def test_header_validation(tmp_path):
    write_weights(tmp_path, {NAME: np.ones((2, 2))})
    p = tmp_path/"model.safetensors"
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError, match="file size"):
        lab.Checkpoint(tmp_path)


def test_source_changes_are_detected(pair):
    a, _ = pair
    a.path.write_bytes(a.path.read_bytes()+b"x")
    with pytest.raises(ValueError, match="changed during"):
        a.digest(NAME)


def test_scan_nonfinite_and_zero():
    result = lab.summarize([np.array([0., 2., np.nan, np.inf])])
    assert result["nonfinite"] == 2
    assert result["zeros"] == 1
    assert result["mean"] == 1
    json.dumps(result, allow_nan=False)


def test_full_compare_including_codec(pair):
    a, b = pair
    result = lab.compare(a, b)
    assert result["integrity_passed"]
    assert result["changed_count"] == 1
    assert result["codec_identical"]
    assert result["changes"][0]["relative_l2"] > 0


def test_codec_change_fails_gate(pair):
    a, b = pair
    write_weights(b.directory/"audio_tokenizer", {"encoder.weight": np.zeros((2, 2))})
    assert not lab.compare(a, b)["integrity_passed"]


def test_missing_codec_never_passes(pair):
    a, b = pair
    (b.directory/"audio_tokenizer/model.safetensors").unlink()
    result = lab.compare(a, b)
    assert not result["codec_checked"]
    assert not result["integrity_passed"]


def test_protected_change_fails_gate(pair):
    a, b = pair
    write_weights(b.directory, {NAME: b.matrix(NAME), PROTECTED: np.zeros((2, 2))})
    result = lab.compare(a, lab.Checkpoint(b.directory))
    assert result["outside_backbone"] == [PROTECTED]
    assert not result["integrity_passed"]


def test_audit_scans_codec_and_main(pair):
    result = lab.audit(pair[0])
    assert len(result["tensors"]) == 2
    assert len(result["codec_tensors"]) == 1
    assert result["nonfinite"] == 0


def test_spectral_reconstruction_of_rank_one():
    a = np.outer(np.arange(1, 6), np.arange(1, 8)).astype(np.float32)
    u, s, vt, info = lab.spectrum(a, rank=1)
    np.testing.assert_allclose((u*s)@vt, a, atol=1e-5)
    assert info["cumulative_energy"][0] == pytest.approx(1, abs=1e-6)


def test_inspect_delta_is_measured(pair):
    a, b = pair
    result = lab.inspect_tensor(a, NAME, b)
    assert result["view"] == "delta"
    assert result["histogram"]["sample_size"] == 16
    assert len(result["heatmap"]) == 4
    assert result["geometry"]["changed_elements"] == 16


@pytest.mark.parametrize("method", ["scale", "lowrank", "random"])
def test_preview_deterministic_and_nonwriting(pair, method):
    a, b = pair
    before = a.path.read_bytes()
    raw1, info = lab.experiment(a, b, NAME, method=method, alpha=.5, rank=1)
    raw2, _ = lab.experiment(a, b, NAME, method=method, alpha=.5, rank=1)
    assert raw1 == raw2
    assert info["shape"] == [4, 4]
    assert info["geometry"]["changed_elements"] > 0
    assert a.path.read_bytes() == before


def test_task_vector_endpoints(pair):
    a, b = pair
    raw, _ = lab.experiment(a, b, NAME, alpha=0)
    np.testing.assert_array_equal(lab.decode(raw, "F32").reshape(4, 4), a.matrix(NAME))
    raw, _ = lab.experiment(a, b, NAME, alpha=1)
    np.testing.assert_allclose(lab.decode(raw, "F32").reshape(4, 4), b.matrix(NAME), atol=1e-6)


def test_random_control_matches_source_norm_before_rounding(pair):
    _, result = lab.experiment(*pair, NAME, method="random", alpha=1)
    assert result["geometry"]["delta_l2"] == pytest.approx(result["source_delta_l2"], rel=1e-6)


@pytest.mark.parametrize("options", [{"alpha": float("nan")}, {"alpha": 3}, {"rank": 0}, {"seed": -1}, {"method": "unknown"}])
def test_bad_experiment_options(pair, options):
    with pytest.raises(ValueError):
        lab.experiment(*pair, NAME, **options)


def test_protected_weights_cannot_be_edited(pair):
    with pytest.raises(ValueError, match="restricted"):
        lab.experiment(*pair, PROTECTED)


def test_full_copy_preserves_original_and_protected_weights(pair, tmp_path):
    a, b = pair
    output = tmp_path/"exports"
    output.mkdir()
    before = a.path.read_bytes()
    result = lab.materialize(a, b, NAME, output, alpha=.5)
    folder = output/result["candidate"]
    assert (folder/"config.json").read_bytes() == (a.directory/"config.json").read_bytes()
    assert a.path.read_bytes() == before
    assert lab.Checkpoint(folder).digest(PROTECTED) == a.digest(PROTECTED)
    assert result["recipe"]["verification"]["integrity_passed"]
    assert result["recipe"]["evaluation_status"] == "not evaluated"
    assert (folder/"weight-lab-recipe.json").exists()


def test_zero_delta_does_not_create_copy(pair, tmp_path):
    output = tmp_path/"exports"
    output.mkdir()
    with pytest.raises(ValueError, match="no-op"):
        lab.materialize(*pair, NAME, output, alpha=0)
    assert not list(output.iterdir())


def test_missing_codec_fails_before_writing_copy(pair, tmp_path):
    a, b = pair
    (a.directory/"audio_tokenizer/model.safetensors").unlink()
    output = tmp_path/"exports"
    output.mkdir()
    with pytest.raises(ValueError, match="codec is missing"):
        lab.materialize(a, b, NAME, output)
    assert not list(output.iterdir())


def test_output_cannot_be_source(pair):
    with pytest.raises(ValueError, match="source checkpoint"):
        lab.materialize(*pair, NAME, pair[0].directory)


@pytest.fixture
def server(pair, tmp_path):
    app = lab.Lab(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), lab.handler(app))
    worker = threading.Thread(target=httpd.serve_forever, daemon=True)
    worker.start()
    yield app, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()
    app.executor.shutdown(wait=True)
    worker.join()


def test_http_inventory_and_static_assets(server):
    _, url = server
    with urlopen(url+"/api/inventory/base") as r:
        assert len(json.load(r)) == 2
    for asset in ["/", "/app.js", "/activation_view.js", "/charts.js", "/style.css", "/tokens.css", "/base.css"]:
        with urlopen(url+asset) as r:
            assert r.status == 200
            assert "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]


def test_architecture_uses_config_not_invented_activity(server):
    app, url = server
    config = {"text_config": {"layer_types": ["conv", "full_attention", "sliding_attention"]}}
    (app.root/"models/base/config.json").write_text(json.dumps(config))
    with urlopen(url+"/api/architecture/base") as response:
        architecture = json.load(response)
    assert [layer["kind"] for layer in architecture["layers"]] == config["text_config"]["layer_types"]
    assert "activity" not in architecture["layers"][0]
    assert architecture["has_codec"]


def test_unpaired_trace_can_be_scheduled_without_a_candidate(server, monkeypatch):
    app, _ = server
    result = {"schema": "turnwave.activation_trace.v1", "evidence_class": "measured_activations"}
    monkeypatch.setattr(app, "run_trace", lambda *args: result)
    identifier = app.submit({
        "action": "trace", "base": "base", "prompt": "unit fixture",
        "confirm_trace": True, "trace_candidate": False,
    })
    app.executor.submit(lambda: None).result(timeout=10)
    job = app.job(identifier)
    assert job["status"] == "done"
    assert job["result"] == result


def test_paired_trace_requires_a_comparison_checkpoint(server):
    app, _ = server
    with pytest.raises(ValueError, match="comparison checkpoint"):
        app.submit({
            "action": "trace", "base": "base", "prompt": "unit fixture",
            "confirm_trace": True, "trace_candidate": True,
        })


def test_http_rejects_untrusted_host_and_csrf(server):
    app, url = server
    for headers in [{"Host": "attacker.invalid"}, {"Origin": "https://attacker.invalid", "X-Lab-Token": app.token}, {}]:
        req = Request(url+"/api/jobs", data=b'{}', headers=headers)
        with pytest.raises(HTTPError) as exc:
            urlopen(req)
        assert exc.value.code == 403


def test_unknown_model_path_and_unconfirmed_copy_rejected(server):
    app, _ = server
    with pytest.raises(ValueError, match="Unknown local"):
        app.checkpoint("../base")
    with pytest.raises(ValueError, match="Confirm"):
        app.submit(dict(action="export", base="base", candidate="candidate", tensor=NAME))


def test_http_job_completes_and_report_downloads(server):
    app, url = server
    req = Request(url+"/api/jobs", data=json.dumps(dict(action="inspect", base="base", tensor=NAME)).encode(),
                  headers={"X-Lab-Token": app.token, "Content-Type": "application/json"})
    with urlopen(req) as r:
        identifier = json.load(r)["id"]
    # Synchronize with the worker without polling or timing assumptions.
    app.executor.submit(lambda: None).result(timeout=10)
    with urlopen(url+"/api/jobs/"+identifier) as r:
        job = json.load(r)
    assert job["status"] == "done"
    with urlopen(url+"/api/reports/"+job["report"]) as r:
        report = json.load(r)
    assert report["evidence_class"] == "weight_diagnostic"
    assert report["result"]["name"] == NAME
