"""Small generated GGUFs only: no weights, runtimes, or GPU access."""
import hashlib
import json
import struct

import pytest

from scripts.inspect_weights import GGUFError, inspect_gguf, main, memory_plan


def string(value):
    encoded = value.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def fixture_bytes(*, version=3, kind=12, offset=0, metadata=None):
    entries = metadata if metadata is not None else [
        ("general.architecture", 8, string("lfm2")),
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + string("a") + string("b")),
    ]
    header = b"GGUF" + struct.pack("<IQQ", version, 1, len(entries))
    for key, value_kind, value in entries:
        header += string(key) + struct.pack("<I", value_kind) + value
    header += string("blk.0.weight") + struct.pack("<IQQIQ", 2, 32, 2, kind, offset)
    return header + b"\0" * (-len(header) % 32) + b"\x01" * 64


@pytest.mark.parametrize("version", [2, 3])
def test_inventory_and_hash(tmp_path, version):
    data = fixture_bytes(version=version)
    path = tmp_path / "model.gguf"
    path.write_bytes(data)
    report = inspect_gguf(path)
    assert report["sha256"] == hashlib.sha256(data).hexdigest()
    assert report["tensor_count"] == 1
    assert report["parameters"] == 64
    assert report["quantization_counts"] == {"Q4_K": 1}
    assert report["metadata"]["general.architecture"] == "lfm2"
    assert "tokenizer.ggml.tokens" not in report["metadata"]
    assert report["tensors"][0]["stored_span_bytes"] == 64
    assert path.read_bytes() == data


def test_header_only_and_unknown_type(tmp_path):
    path = tmp_path / "future.gguf"
    path.write_bytes(fixture_bytes(kind=999))
    report = inspect_gguf(path, hash_file=False)
    assert report["sha256"] is None
    assert report["quantization_counts"] == {"UNKNOWN_999": 1}


@pytest.mark.parametrize("data", [
    b"not GGUF", fixture_bytes(version=1), fixture_bytes(offset=999999),
    fixture_bytes(offset=1), fixture_bytes()[:35], fixture_bytes()[:-64],
    fixture_bytes(metadata=[("general.alignment", 4, struct.pack("<I", 3))]),
    fixture_bytes(metadata=[("split.count", 2, struct.pack("<H", 2))]),
    fixture_bytes(metadata=[("x", 99, b"")]),
    fixture_bytes(metadata=[("x", 9, struct.pack("<IQ", 8, 2**63))]),
    fixture_bytes(metadata=[("x", 4, b"\0"*4), ("x", 4, b"\0"*4)]),
])
def test_malformed_rejected(tmp_path, data):
    path = tmp_path / "bad.gguf"
    path.write_bytes(data)
    with pytest.raises(GGUFError):
        inspect_gguf(path, hash_file=False)


def test_budget_is_not_fit_claim():
    plan = memory_plan({"bytes": 1024**3}, {"bytes": 256 * 1024**2})
    assert plan["budget_margin_mib"] == 768
    assert plan["status"] == "unverified"
    assert plan["projector_host_file_mib"] == 256
    assert memory_plan({"bytes": 5 * 1024**3})["status"] == "over_budget"


@pytest.mark.parametrize("budget", [-1, float("nan"), float("inf")])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        memory_plan({"bytes": 1}, runtime_mib=budget)


def test_cli_report_exclusive_and_no_absolute_paths(tmp_path, capsys):
    model = tmp_path / "model.gguf"
    model.write_bytes(fixture_bytes())
    out = tmp_path / "reports" / "inspection.json"
    assert main([str(model), "--json-out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["schema"] == "turnwave.weights_inspection.v1"
    assert str(tmp_path) not in out.read_text()
    assert report["plan"]["status"] == "unverified"
    original = out.read_bytes()
    assert main([str(model), "--json-out", str(out)]) == 2
    assert out.read_bytes() == original
    assert "Output already exists" in capsys.readouterr().err


def test_cli_cannot_overwrite_weights(tmp_path):
    model = tmp_path / "model.gguf"
    data = fixture_bytes()
    model.write_bytes(data)
    assert main([str(model), "--json-out", str(model)]) == 2
    assert model.read_bytes() == data
