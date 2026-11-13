"""Tests for Colab Heretic Pipeline (Phase G)."""

import json
from pathlib import Path
import pytest

from scripts.colab_heretic_pipeline import (
    classify_lfm3_tensor_name,
    verify_multimodal_tensor_integrity,
    build_colab_cells,
    main,
)


def test_classify_lfm3_tensor_name():
    # Language backbone
    assert classify_lfm3_tensor_name("model.layers.0.self_attn.q_proj.weight") == "language_backbone"
    assert classify_lfm3_tensor_name("language_model.model.embed_tokens.weight") == "language_backbone"
    assert classify_lfm3_tensor_name("lm_head.weight") == "language_backbone"

    # Audio tower
    assert classify_lfm3_tensor_name("audio_tower.encoder.layers.0.self_attn.k_proj.weight") == "audio_tower"
    assert classify_lfm3_tensor_name("model.whisper.encoder.conv1.weight") == "audio_tower"
    assert classify_lfm3_tensor_name("conformer.block.0.feed_forward.weight") == "audio_tower"

    # Projector
    assert classify_lfm3_tensor_name("multi_modal_projector.linear_1.weight") == "projector"
    assert classify_lfm3_tensor_name("audio_adapter.proj.weight") == "projector"
    assert classify_lfm3_tensor_name("mm_projector.weight") == "projector"

    # Vocoder
    assert classify_lfm3_tensor_name("vocoder.decoder.model.layers.0.weight") == "vocoder"
    assert classify_lfm3_tensor_name("speech_decoder.conv.weight") == "vocoder"
    assert classify_lfm3_tensor_name("audio_head.weight") == "vocoder"


def test_verify_multimodal_tensor_integrity_pass():
    base_hashes = {
        "model.layers.0.mlp.down_proj.weight": "hash1",
        "audio_tower.encoder.layer.weight": "hash_audio",
        "multi_modal_projector.weight": "hash_proj",
        "vocoder.weight": "hash_voc",
    }
    modified_hashes = {
        "model.layers.0.mlp.down_proj.weight": "hash1_modified",
        "audio_tower.encoder.layer.weight": "hash_audio",
        "multi_modal_projector.weight": "hash_proj",
        "vocoder.weight": "hash_voc",
    }
    result = verify_multimodal_tensor_integrity(base_hashes, modified_hashes)
    assert result["passed"] is True
    assert result["same_tensor_keys"] is True
    assert result["changed_count"] == 1
    assert result["non_backbone_changed"] == []


def test_verify_multimodal_tensor_integrity_fail_audio_changed():
    base_hashes = {
        "model.layers.0.mlp.down_proj.weight": "hash1",
        "audio_tower.encoder.layer.weight": "hash_audio",
    }
    modified_hashes = {
        "model.layers.0.mlp.down_proj.weight": "hash1_modified",
        "audio_tower.encoder.layer.weight": "hash_audio_modified",
    }
    result = verify_multimodal_tensor_integrity(base_hashes, modified_hashes)
    assert result["passed"] is False
    assert len(result["non_backbone_changed"]) > 0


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
