"""Tests for Colab Heretic Pipeline (Phase G)."""

import json
from pathlib import Path
import pytest
import torch
from safetensors.torch import save_file

from scripts.colab_heretic_pipeline import (
    classify_lfm3_tensor_name,
    load_checkpoint_tensor_hashes,
    verify_multimodal_tensor_integrity,
    build_colab_cells,
    main,
)


def test_classify_lfm3_tensor_name():
    # One name from each prefix rule
    assert classify_lfm3_tensor_name("model.language_model.layers.0.self_attn.q_proj.weight") == "language_backbone"
    assert classify_lfm3_tensor_name("model.audio_encoder.layers.0.self_attn.k_proj.weight") == "audio_tower"
    assert classify_lfm3_tensor_name("model.audio_projector.weight") == "projector"
    assert classify_lfm3_tensor_name("model.multi_modal_projector.linear_1.weight") == "projector"
    assert classify_lfm3_tensor_name("model.depth_decoder.layers.0.weight") == "speech_decoder"
    assert classify_lfm3_tensor_name("model.codebook_embedding.weight") == "speech_decoder"
    assert classify_lfm3_tensor_name("model.vision_tower.encoder.weight") == "vision_tower"
    assert classify_lfm3_tensor_name("model.language_model.embed_tokens.weight") == "embeddings"
    assert classify_lfm3_tensor_name("model.language_model.embedding_norm.weight") == "embeddings"

    # Anything else is unknown, including the old substring-era names
    assert classify_lfm3_tensor_name("model.layers.0.self_attn.q_proj.weight") == "unknown"
    assert classify_lfm3_tensor_name("lm_head.weight") == "unknown"
    assert classify_lfm3_tensor_name("model.language_model.embed_tokens_extra.weight") == "unknown"


def test_verify_multimodal_tensor_integrity_pass():
    base_hashes = {
        "model.language_model.layers.0.mlp.down_proj.weight": "hash1",
        "model.audio_encoder.layer.weight": "hash_audio",
        "model.multi_modal_projector.weight": "hash_proj",
        "model.depth_decoder.weight": "hash_voc",
    }
    modified_hashes = {
        "model.language_model.layers.0.mlp.down_proj.weight": "hash1_modified",
        "model.audio_encoder.layer.weight": "hash_audio",
        "model.multi_modal_projector.weight": "hash_proj",
        "model.depth_decoder.weight": "hash_voc",
    }
    result = verify_multimodal_tensor_integrity(base_hashes, modified_hashes)
    assert result["passed"] is True
    assert result["same_tensor_keys"] is True
    assert result["changed_count"] == 1
    assert result["non_backbone_changed"] == []
    assert result["non_backbone_changed_count"] == 0


def test_verify_multimodal_tensor_integrity_fail_audio_changed():
    base_hashes = {
        "model.language_model.layers.0.mlp.down_proj.weight": "hash1",
        "model.audio_encoder.layer.weight": "hash_audio",
    }
    modified_hashes = {
        "model.language_model.layers.0.mlp.down_proj.weight": "hash1_modified",
        "model.audio_encoder.layer.weight": "hash_audio_modified",
    }
    result = verify_multimodal_tensor_integrity(base_hashes, modified_hashes)
    assert result["passed"] is False
    assert len(result["non_backbone_changed"]) > 0
    assert result["non_backbone_changed"] == [{"name": "model.audio_encoder.layer.weight", "class": "audio_tower"}]


@pytest.mark.parametrize(
    "name",
    [
        "model.depth_decoder.layers.0.weight",
        "model.vision_tower.encoder.weight",
        "model.language_model.embed_tokens.weight",
    ],
)
def test_verify_fails_when_non_backbone_tensor_changes(name):
    base_hashes = {"model.language_model.layers.0.weight": "a", name: "b"}
    modified_hashes = {"model.language_model.layers.0.weight": "a2", name: "b2"}
    result = verify_multimodal_tensor_integrity(base_hashes, modified_hashes)
    assert result["passed"] is False
    assert [entry["name"] for entry in result["non_backbone_changed"]] == [name]


def test_verify_bfloat16_safetensors_pass(tmp_path):
    base_dir = tmp_path / "base"
    mod_dir = tmp_path / "modified"
    base_dir.mkdir()
    mod_dir.mkdir()
    base_tensors = {
        "model.language_model.layers.0.mlp.down_proj.weight": torch.ones(4, 4, dtype=torch.bfloat16),
        "model.audio_encoder.layers.0.weight": torch.full((3,), 0.5, dtype=torch.bfloat16),
    }
    mod_tensors = {
        "model.language_model.layers.0.mlp.down_proj.weight": torch.full((4, 4), 2.0, dtype=torch.bfloat16),
        "model.audio_encoder.layers.0.weight": torch.full((3,), 0.5, dtype=torch.bfloat16),
    }
    save_file(base_tensors, str(base_dir / "model.safetensors"))
    save_file(mod_tensors, str(mod_dir / "model.safetensors"))

    result = verify_multimodal_tensor_integrity(base_dir, mod_dir)
    assert result["passed"] is True
    assert result["changed_count"] == 1
    assert result["non_backbone_changed"] == []


def test_load_hashes_unreadable_file_names_the_file(tmp_path):
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "broken.safetensors").write_bytes(b"not a safetensors file")
    with pytest.raises(RuntimeError, match="broken.safetensors"):
        load_checkpoint_tensor_hashes(bad_dir)


def test_verify_multimodal_tensor_integrity_fail_keys_mismatch():
    base_hashes = {"model.layer.weight": "hash1"}
    modified_hashes = {"model.layer.weight": "hash1", "extra.weight": "hash2"}
    result = verify_multimodal_tensor_integrity(base_hashes, modified_hashes)
    assert result["passed"] is False
    assert result["same_tensor_keys"] is False


def test_verify_multimodal_tensor_integrity_fail_zero_changed():
    base_hashes = {"model.layer.weight": "hash1"}
    modified_hashes = {"model.layer.weight": "hash1"}
    result = verify_multimodal_tensor_integrity(base_hashes, modified_hashes)
    assert result["passed"] is False
    assert result["changed_count"] == 0


def test_build_colab_cells():
    cells = build_colab_cells(model_id="LiquidAI/LFM3-Omni-2B", rank=16, trials=15, batch_size=4, max_tokens=64)
    assert len(cells) == 4
    assert cells[0]["type"] == "code"
    assert "rank=16" in cells[1]["source"] or "16" in cells[1]["source"]


def test_main_export(tmp_path):
    out_json = tmp_path / "cells.json"
    main(["--export-cells", str(out_json), "--print-cells"])
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data) == 4


def _write_codec_checkpoint(root: Path, layer_value: float, codec_value: float | None) -> Path:
    """Writes a tiny bfloat16 checkpoint dir, with an optional audio_tokenizer codec file."""
    root.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "model.language_model.layers.0.mlp.down_proj.weight": torch.full((4, 4), layer_value, dtype=torch.bfloat16),
            "model.audio_encoder.layers.0.weight": torch.full((3,), 0.5, dtype=torch.bfloat16),
        },
        str(root / "model.safetensors"),
    )
    if codec_value is not None:
        codec_dir = root / "audio_tokenizer"
        codec_dir.mkdir()
        save_file(
            {"decoder.layers.0.weight": torch.full((2, 2), codec_value, dtype=torch.bfloat16)},
            str(codec_dir / "model.safetensors"),
        )
    return root


def test_classify_audio_codec_tensor_name():
    assert classify_lfm3_tensor_name("audio_tokenizer/decoder.layers.0.weight") == "audio_codec"


def test_verify_codec_identical_with_changed_layer_passes(tmp_path):
    base_dir = _write_codec_checkpoint(tmp_path / "base", 1.0, 0.25)
    mod_dir = _write_codec_checkpoint(tmp_path / "modified", 2.0, 0.25)

    result = verify_multimodal_tensor_integrity(base_dir, mod_dir)
    assert result["passed"] is True
    assert result["codec_checked"] is True
    assert result["changed_count"] == 1
    assert result["non_backbone_changed"] == []


def test_verify_changed_codec_tensor_fails(tmp_path):
    base_dir = _write_codec_checkpoint(tmp_path / "base", 1.0, 0.25)
    mod_dir = _write_codec_checkpoint(tmp_path / "modified", 1.0, 0.75)

    result = verify_multimodal_tensor_integrity(base_dir, mod_dir)
    assert result["passed"] is False
    assert result["codec_checked"] is True
    assert result["non_backbone_changed"] == [
        {"name": "audio_tokenizer/decoder.layers.0.weight", "class": "audio_codec"}
    ]


def test_verify_codec_on_one_side_only_fails(tmp_path):
    base_dir = _write_codec_checkpoint(tmp_path / "base", 1.0, None)
    mod_dir = _write_codec_checkpoint(tmp_path / "modified", 2.0, 0.25)

    result = verify_multimodal_tensor_integrity(base_dir, mod_dir)
    assert result["passed"] is False
    assert result["codec_checked"] is False
    assert result["non_backbone_changed"] == [
        {"name": "audio_tokenizer/decoder.layers.0.weight", "class": "audio_codec"}
    ]


def test_verify_dict_input_reports_codec_not_checked():
    result = verify_multimodal_tensor_integrity(
        {"model.language_model.layers.0.weight": "a"},
        {"model.language_model.layers.0.weight": "b"},
    )
    assert result["passed"] is True
    assert result["codec_checked"] is False
