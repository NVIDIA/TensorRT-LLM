# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loads the official MAGI-2-preview tensors into the transformer."""

import torch
from torch import nn

from .components.feed_forward import Experts
from .components.functional import SWIGLU_ALPHA, SWIGLU_BETA, SWIGLU_LIMIT
from .components.transformer import Magi2Transformer, TransformerBlock

# The official config routes with the averaged bias, not with the last training value. The rotary
# bands are recomputed.
_UNUSED_SUFFIXES = ("moe_mlp.router.expert_bias", "pre_adapter.rope.bands")


class _Checkpoint:
    """Hands out each tensor once, so that unread and missing tensors are both errors."""

    def __init__(self, tensors: dict[str, torch.Tensor], prefix: str = ""):
        self.tensors = tensors
        self.prefix = prefix

    def scope(self, name: str) -> "_Checkpoint":
        return _Checkpoint(self.tensors, f"{self.prefix}{name}.")

    def take(self, name: str) -> torch.Tensor:
        key = self.prefix + name
        if key not in self.tensors:
            raise KeyError(f"The MAGI-2 checkpoint has no tensor {key!r}.")
        return self.tensors.pop(key)

    def copy(self, name: str, parameter: nn.Parameter) -> None:
        parameter.data.copy_(self.take(name).view_as(parameter))

    def copy_norm(self, name: str, parameter: nn.Parameter) -> None:
        """The checkpoint stores RMSNorm scales minus one."""
        self.copy(name, parameter)
        parameter.data.add_(1)


def _load_attention(source: _Checkpoint, block: TransformerBlock, ulysses_rank: int) -> None:
    attention = block.attention
    source.copy_norm("pre_norm.weight", attention.norm)
    source.copy_norm("q_norm.weight", attention.norm_q)
    source.copy_norm("k_norm.weight", attention.norm_k)
    source.copy("linear_g.weight", attention.to_gate)
    source.copy("linear_qkv.weight", attention.to_qkv)
    source.copy("linear_proj.weight", attention.to_out)
    heads = attention.sinks.shape[0]
    attention.sinks.data.copy_(source.take("sinks").view(-1).narrow(0, ulysses_rank * heads, heads))


def _load_experts(source: _Checkpoint, experts: Experts, ulysses_rank: int) -> None:
    """Copy the rank's heads. Experts are stored head by head along the first dimension."""
    heads, num_experts, head_dim = experts.router.shape
    count = heads * num_experts

    def local(name: str) -> torch.Tensor:
        rows = source.take(name).narrow(0, ulysses_rank * count, count)
        return rows.to(experts.router.device).unflatten(0, (heads, num_experts))

    experts.router.data.copy_(local("gate"))
    experts.router_bias.data.copy_(local("router.expert_bias_ema"))
    up, gate = experts.up_gate.data.chunk(2, dim=2)
    up.copy_(local("W_up").mT)
    gate.copy_(local("W_gate").mT)
    experts.down.data.copy_(local("W_down").mT)
    alpha, beta, limit = experts.activation.data
    alpha.fill_(SWIGLU_ALPHA)
    beta.fill_(SWIGLU_BETA)
    limit.fill_(SWIGLU_LIMIT)


def _load_feed_forward(source: _Checkpoint, block: TransformerBlock, ulysses_rank: int) -> None:
    layer = block.feed_forward
    groups, _, hidden_size = layer.gate_up.shape
    source.copy_norm("pre_norm.weight", layer.norm)
    if layer.experts is None:
        source.copy("down_proj.weight", layer.down)
        gate_up = source.take("up_gate_proj.weight").view(groups, -1, hidden_size)
    else:
        source.copy("split_linear.weight", layer.to_experts)
        source.copy("merge_linear.weight", layer.from_experts)
        shared = source.take("shared_expert_fc1.weight").expand(groups, -1, -1)
        own = source.take("modality_specific_shared_expert_fc1.weight")
        gate_up = torch.cat([shared, own.view(groups, -1, hidden_size)], dim=1)
        shared = source.take("shared_expert_fc2.weight").expand(groups, -1, -1)
        own = source.take("modality_specific_shared_expert_fc2.weight")
        layer.down.data.copy_(torch.cat([shared, own.view(groups, hidden_size, -1)], dim=2))
        _load_experts(source.scope("moe_mlp"), layer.experts, ulysses_rank)
    # Gate and up rows alternate in the checkpoint.
    layer.gate_up.data.copy_(torch.cat([gate_up[:, ::2], gate_up[:, 1::2]], dim=1))


@torch.no_grad()
def load_transformer_weights(model: Magi2Transformer, tensors: dict[str, torch.Tensor]) -> None:
    source = _Checkpoint(dict(tensors))
    for name, layer in (
        ("video", model.video_in),
        ("audio", model.audio_in),
        ("text", model.text_in),
    ):
        source.copy(f"pre_adapter.{name}_embedder.weight", layer.weight)
        source.copy(f"pre_adapter.{name}_embedder.bias", layer.bias)
    source.copy_norm("post_adapter.final_norm_video.weight", model.video_norm)
    source.copy_norm("post_adapter.final_norm_audio.weight", model.audio_norm)
    source.copy("post_adapter.final_linear_video.weight", model.video_out.weight)
    source.copy("post_adapter.final_linear_audio.weight", model.audio_out.weight)

    for index, block in enumerate(model.blocks):
        scope = source.scope(f"block.layers.{index}")
        gain = scope.take("mhc_norm.weight")
        for name, connection in (
            ("attn", block.attention_connection),
            ("mlp", block.feed_forward_connection),
        ):
            parts = [f"{part}_{name}" for part in ("pre", "post", "res")]
            connection.load(
                gain,
                scope.take(f"mhc_phi_fused_{name}"),
                [scope.take(f"mhc_alpha_{part}") for part in parts],
                [scope.take(f"mhc_bias_{part}") for part in parts],
            )
        _load_attention(scope.scope("attention"), block, model.ulysses_rank)
        _load_feed_forward(scope.scope("mlp"), block, model.ulysses_rank)

    unread = [key for key in source.tensors if not key.endswith(_UNUSED_SUFFIXES)]
    if unread:
        raise ValueError(f"The MAGI-2 checkpoint has unexpected tensors: {unread[:5]}")
