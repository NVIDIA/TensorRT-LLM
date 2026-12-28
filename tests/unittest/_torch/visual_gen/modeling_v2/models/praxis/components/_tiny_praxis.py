# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Tiny random Praxis-1 DiTs for CPU tests."""

import torch
from torch import nn

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.components.transformer import (
    PraxisTransformer,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.config import PraxisArchConfig


def tiny_arch(**overrides) -> PraxisArchConfig:
    """Width 64, 4 query and 2 KV heads of 16, 4 experts (top 2), all-dense towers by default."""
    values = dict(
        dim=64,
        timestep_dim=16,
        num_registers=2,
        head_dim=16,
        num_kv_heads=2,
        dense_ffn_hidden=32,
        num_routed_experts=4,
        top_k=2,
        expert_hidden=8,
        rope_effective_dim=8,
        text_dim=8,
        latent_channels=8,
        encoder_depth=2,
        encoder_dense_blocks=[0, 1],
        tap_blocks=[0, 1],
        decoder_depth=2,
        decoder_dense_blocks=[0, 1],
        decoder_channels=2,
        expert_dim=32,
        expert_layers=4,
        expert_heads=2,
        expert_head_dim=16,
        expert_trunk_dim=64,
        expert_rope_dim=16,
        expert_rope_effective_dim=8,
        action_dim=4,
        proprio_dim=3,
        num_future_per_chunk=2,
        max_chunks=4,
    )
    values.update(overrides)
    return PraxisArchConfig(**values)


def tiny_model(arch: PraxisArchConfig | None = None, **overrides) -> PraxisTransformer:
    """Random weights (std 0.2) and Fourier features; ``post_load_weights`` has run."""
    torch.manual_seed(0)
    model = PraxisTransformer(arch or tiny_arch(**overrides))
    for param in model.parameters():
        nn.init.normal_(param, std=0.2)
    for name, buffer in model.named_buffers():
        if name.endswith(("freqs", "phases")):
            nn.init.normal_(buffer)
    model.post_load_weights()
    return model.eval()
