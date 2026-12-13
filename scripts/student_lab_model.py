"""Research-only voice model assembled from the checkpoint's native modules.

No vision tower, download, server integration, or automatic model promotion.
The text head shares the input embedding parameter rather than storing a copy.
"""
from __future__ import annotations

import os
from pathlib import Path


def load_native(code_directory):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    import sys
    import torch

    cls = get_class_from_dynamic_module(
        "modeling_lfm3_omni.Lfm3OmniModel", str(Path(code_directory)), local_files_only=True,
    )
    return torch, sys.modules[cls.__module__]


def build_model(torch, native, configuration, device="meta"):
    """Keep the audio encoder/depth model, but explicitly omit vision."""
    config = native.Lfm3OmniConfig(**configuration)
    config.text_config._attn_implementation = "eager"
    config.text_config.use_cache = False
    config.depth_config._attn_implementation = "eager"
    config.depth_config.use_cache = False

    class VoiceStudent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.model = torch.nn.Module()
            self.model.language_model = native.Lfm3Model(config.text_config)
            self.model.audio_encoder = native.Lfm3OmniEncoder(config.audio_encoder_config)
            self.model.audio_projector = native.Lfm3OmniProjector(config)
            self.model.codebook_embedding = torch.nn.Embedding(
                config.num_codebooks * config.codebook_size, config.text_config.hidden_size,
            )
            self.model.depth_decoder = native.Lfm3OmniDepthDecoder(config)

        def forward(self, input_ids, audio_features=None, audio_out_codes=None):
            if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 2:
                raise ValueError("Research batches must contain one sequence with at least two tokens")
            hidden = self.model.language_model.embed_tokens(input_ids)
            input_slots = input_ids == config.audio_token_id
            output_slots = input_ids == config.audio_out_token_id
            if audio_features is not None:
                if audio_features.ndim != 3 or audio_features.shape[:2] != (1, config.audio_encoder_config.num_mel_bins):
                    raise ValueError("Audio features must have shape [1, mel bins, frames]")
                features = audio_features.to(self.model.audio_encoder.downsample.conv_in.weight.dtype)
                lengths = torch.tensor([features.shape[-1]], device=features.device)
                encoded, encoded_lengths = self.model.audio_encoder(features, lengths)
                projected = self.model.audio_projector(encoded[0, :encoded_lengths[0]])
                if int(input_slots.sum()) != len(projected):
                    raise ValueError("Audio input placeholders do not match encoded frame count")
                hidden = hidden.clone()
                hidden[input_slots] = projected
            elif bool(input_slots.any()):
                raise ValueError("Audio input placeholders require real mel features")
            if audio_out_codes is not None:
                expected = (int(output_slots.sum()), config.num_codebooks)
                if tuple(audio_out_codes.shape) != expected:
                    raise ValueError(f"Expected output codes of shape {expected}")
                if bool(((audio_out_codes < 0) | (audio_out_codes >= config.codebook_size)).any()):
                    raise ValueError("Output code lies outside the shared codec vocabulary")
                offsets = torch.arange(config.num_codebooks, device=input_ids.device) * config.codebook_size
                frame_embeds = self.model.codebook_embedding(audio_out_codes + offsets).sum(-2)
                hidden = hidden.clone()
                hidden[output_slots] = frame_embeds
            elif bool(output_slots.any()):
                raise ValueError("Audio output placeholders require teacher-forced code frames")
            if bool(((input_ids == config.image_token_id) | (input_ids == config.video_token_id)).any()):
                raise ValueError("The voice student does not support vision inputs")
            states = self.model.language_model(inputs_embeds=hidden, use_cache=False).last_hidden_state
            logits = torch.nn.functional.linear(states, self.model.language_model.embed_tokens.weight)
            depth_logits = None
            if audio_out_codes is not None and len(audio_out_codes):
                positions = output_slots[0].nonzero().flatten()
                if int(positions.min()) == 0:
                    raise ValueError("An output speech frame needs a preceding language-model state")
                # Mask every codebook: targets cannot leak through the depth input.
                masked = torch.ones_like(audio_out_codes, dtype=torch.bool)
                depth_logits = self.model.depth_decoder(states[0, positions - 1], audio_out_codes, masked)
            return {"logits": logits, "depth_logits": depth_logits}

    with torch.device(device):
        return VoiceStudent()


def load_weights(model, path, torch, device="cpu"):
    """Strict loading prevents a partially initialized student from masquerading as ready."""
    from safetensors import safe_open

    expected = set(model.state_dict())
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        if expected != set(weights.keys()):
            raise ValueError("Checkpoint keys differ from the voice architecture")
        state = {key: weights.get_tensor(key) for key in expected}
        model.load_state_dict(state, assign=True, strict=True)
    model.to(device=device)
    # Rotary buffers were constructed on meta with the parameters. Recreate them
    # in FP32 rather than casting their frequencies to checkpoint storage dtype.
    from importlib import import_module
    language_module = import_module(type(model.model.language_model).__module__)
    for trunk in (model.model.language_model, model.model.depth_decoder.model):
        trunk.rotary_emb = language_module.Lfm3RotaryEmbedding(config=trunk.config).to(device)
    if any(parameter.is_meta for parameter in model.parameters()):
        raise ValueError("A model parameter remained uninitialized")
    return model
