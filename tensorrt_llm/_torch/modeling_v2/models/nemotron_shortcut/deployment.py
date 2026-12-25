# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure configuration checks shared by routing and model construction."""

from __future__ import annotations

from typing import Any

from transformers.activations import ACT2FN

VISION_CALL_MAX_PATCHES = 32768


def video_temporal_patch_size(config: Any) -> int:
    """Validate and return the configured video temporal patch size (default 1)."""
    temporal = getattr(config, "video_temporal_patch_size", None)
    if temporal is None:
        return 1
    if not isinstance(temporal, int) or isinstance(temporal, bool) or temporal < 1:
        raise ValueError("video_temporal_patch_size must be a positive integer.")
    return temporal


def check_vision_config(config: Any) -> None:
    """Decline unsupported vision geometry before constructing the encoder."""
    vision = config.vision_config
    if (
        vision is None
        or vision.model_type != "pixtral"
        or vision.hidden_act != "silu"
        or vision.rope_parameters["rope_type"] != "axial"
        or vision.num_channels != 3
        or config.vision_feature_layer != -1
        or config.multimodal_projector_bias
    ):
        raise ValueError(
            "Expected a bias-free Pixtral axial image tower and final-layer projector."
        )
    if vision.num_attention_heads * vision.head_dim != vision.hidden_size or vision.head_dim % 4:
        raise ValueError("Axial vision heads must span the hidden dimension in groups of four.")
    if config.projector_hidden_act not in ACT2FN:
        raise ValueError(f"Unsupported projector activation: {config.projector_hidden_act}")
    side = vision.image_size // vision.patch_size
    if side * side > VISION_CALL_MAX_PATCHES:
        raise ValueError(
            f"Vision frame grid {side}x{side} ({side * side} patches) exceeds "
            f"max_call_tokens ({VISION_CALL_MAX_PATCHES})."
        )
    if video_temporal_patch_size(config) > 1 and not getattr(
        config, "separate_video_embedder", True
    ):
        raise ValueError("Temporal video compression requires separate_video_embedder=True.")
