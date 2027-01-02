# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Constants of the native MAGI-2-preview checkpoint, which ships no config or manifest."""

import json
from pathlib import Path
from typing import Any

TRANSFORMER_CONFIG = {
    "num_layers": 40,
    "hidden_size": 3072,
    "num_attention_heads": 24,
    "attention_head_dim": 128,
    "video_channels": 48,
    "audio_channels": 64,
    "text_channels": 5120,
    "time_channels": 64,
    # These layers have one weight set per modality and a dense FFN instead of experts.
    "dense_layers": (0, 1, 38, 39),
    "dense_intermediate_size": 8192,
    # One expert shared by all tokens and one per modality, 1280 channels each.
    "shared_intermediate_size": 2560,
    "num_expert_heads": 12,
    "num_experts": 256,
    "num_experts_per_token": 6,
    "expert_intermediate_size": 1280,
    "expert_scale": 4.9,
}

# The three modality groups, in the order of the checkpoint's grouped weights.
NUM_MODALITIES = 3

VIDEO_FPS = 12.5
VAE_SPATIAL_STRIDE = 16
VAE_TEMPORAL_STRIDE = 4
# The model supports one duration, 10 seconds: 32 video latent frames and 250 audio latents.
NUM_FRAMES = 125

_NATIVE_KEYS = ("block.layers.2.mlp.moe_mlp.W_gate", "block.layers.0.mhc_phi_fused_attn")


def native_transformer_config(checkpoint_dir: str) -> dict[str, Any] | None:
    """Transformer config if the directory holds the official MAGI-2-preview checkpoint."""
    index = Path(checkpoint_dir) / "preview" / "model.safetensors.index.json"
    if not index.is_file():
        return None
    weight_map = json.loads(index.read_text())["weight_map"]
    if any(key not in weight_map for key in _NATIVE_KEYS):
        return None
    return dict(TRANSFORMER_CONFIG)
