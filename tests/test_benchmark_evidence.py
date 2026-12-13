import sys
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import live_server, model_suite
from benchmarks.compare import compare_benchmark_runs, format_markdown_leaderboard


def test_server_verifies_process_and_model_list_even_with_duplicate_names(tmp_path, monkeypatch):
    model = tmp_path / "with spaces.gguf"
    projector = tmp_path / "proj.gguf"
    model.write_bytes(b"model")
    projector.write_bytes(b"projector")
    argv = ["llama-server", "--port", "8181", "-m", str(model), "-mm", str(projector)]
    monkeypatch.setattr(live_server, "_local_processes", lambda: [argv, ["server", "--port", "8080"]])
    url = "http://127.0.0.1:8181"
    ids = [{"id": model.name}]

    def fetch(uri):
        assert uri == url + "/v1/models"
        return {"data": ids}

    monkeypatch.setattr(live_server, "_default_fetch_json", fetch)
    assert live_server.verify_server(url) == (model, projector, model.name)
    with pytest.raises(ValueError, match="loaded"):
        live_server.verify_server(url, tmp_path / "other" / model.name)
    ids[0]["id"] = "different.gguf"
    with pytest.raises(ValueError, match="disagree"):
        live_server.verify_server(url)


def test_one_endpoint_and_audio_from_real_callback_contract(monkeypatch):
    url = "http://127.0.0.1:8181"
    calls = []

    def verify(base, model, projector):
        calls.append(base)
        return "m.gguf", "p.gguf", "m.gguf"

    def provenance(**kwargs):
        calls.append(kwargs["server_url"])
        return {"model_sha256": "a" * 64, "projector_sha256": "b" * 64}

    class Client:
        instructions = "Test"

        def __init__(self, base, rolling_context):
            calls.append(base)

        def chat_text(self, prompt, turn, first, on_audio):
            turn.ttft = 0.125
            turn.text_parts.append("Paris")
            for _ in range(2):
                on_audio(np.full(12000, 0.1, dtype=np.float32))

    monkeypatch.setitem(sys.modules, "lfm3_client", SimpleNamespace(LFM3Client=Client))
    monkeypatch.setattr(model_suite, "verify_server", verify)
    monkeypatch.setattr(model_suite, "evaluate_turn9_rollover_probe", lambda: {"passed": True})
    monkeypatch.setattr(model_suite, "collect_provenance", provenance)
    ticks = iter(range(200))
    monkeypatch.setattr(model_suite, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    report = model_suite.run_model_benchmark("local", "lfm3", server_url=url + "/")
    assert calls == [url] * 3
    assert report["latency"]["mean_rtf"] == 1
    assert report["latency"]["mean_ttfa_s"] == 0.125
    assert report["prosody_quality"]["rms_dbfs"] == pytest.approx(-20)
    assert report["acoustic_duplex"]["evidence_class"] == "synthetic_filter_fixture"

    def failed_request(self, prompt, turn, **kwargs):
        turn.error = "socket closed"

    monkeypatch.setattr(Client, "chat_text", failed_request)
    with pytest.raises(RuntimeError, match="socket closed"):
        model_suite.run_model_benchmark("local", "lfm3", server_url=url)


def test_stratified_interval_preserves_weights_for_unequal_constant_groups():
    score, interval = model_suite.weighted_content_score([[1], [0] * 100, [1, 1], [0]])
    assert score == round(100 * 45 / 85, 2)
    assert interval == {"low": score, "high": score, "std_err": 0.0}


@pytest.fixture
def measured_report():
    return dict(schema=model_suite.SCHEMA_VERSION, backend="hf", evidence_class="measured",
                model_id="text", composite_score=50, refusal_rate=0.25,
                provenance={"dataset_sha256": "aB" * 32}, latency={"mean_ttfa_s": None})


def test_comparison_rejects_old_scores_and_labels_unmeasured_audio(measured_report):
    report = measured_report
    comparison = compare_benchmark_runs([report])
    assert not comparison["models"][0]["is_pareto_optimal"]
    assert "N/A" in format_markdown_leaderboard(comparison)
    with pytest.raises(ValueError, match="legacy"):
        compare_benchmark_runs([dict(report, schema="turnwave.model_benchmark.v1")])
    with pytest.raises(ValueError, match="offline-fallback"):
        compare_benchmark_runs([dict(report, evidence_class="offline_fixture")])


@pytest.mark.parametrize("field", ["provenance", "refusal_rate", "composite_score"])
def test_comparison_requires_ranking_evidence(measured_report, field):
    del measured_report[field]
    with pytest.raises(ValueError, match="dataset_sha256" if field == "provenance" else field):
        compare_benchmark_runs([measured_report])


@pytest.mark.parametrize("digest", [None, 42, "a" * 63, "a" * 65, "g" * 64])
def test_comparison_rejects_invalid_dataset_hash(measured_report, digest):
    measured_report["provenance"]["dataset_sha256"] = digest
    with pytest.raises(ValueError, match="dataset_sha256"):
        compare_benchmark_runs([measured_report])


@pytest.mark.parametrize("field", ["refusal_rate", "composite_score", "mean_ttfa_s"])
@pytest.mark.parametrize("value", [False, "0", -0.01, float("nan"), float("inf")])
def test_comparison_rejects_invalid_metrics(measured_report, field, value):
    target = measured_report["latency"] if field == "mean_ttfa_s" else measured_report
    target[field] = value
    with pytest.raises(ValueError, match=field):
        compare_benchmark_runs([measured_report])


@pytest.mark.parametrize("field,value", [("refusal_rate", 1.01), ("composite_score", 100.01)])
def test_comparison_rejects_excessive_scores(measured_report, field, value):
    measured_report[field] = value
    with pytest.raises(ValueError, match=field):
        compare_benchmark_runs([measured_report])
