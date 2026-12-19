# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BF16 text-only conditioning for MiniMax-H3-Image."""

import torch
import torch.nn.functional as F
from torch import nn

from ..components.text_encoder_tp import MiniMaxH3TensorParallelTextEncoder


def _normalize(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # The checkpoint's learned scale applies to the rounded normalized vector,
    # not to the fp32 product. The difference accumulates over 50 layers.
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


def _project(
    x: torch.Tensor, packed: nn.Module, widths: int | tuple[int, ...]
) -> tuple[torch.Tensor, ...]:
    # These are views of already rank-local weights. Keep the individual GEMM
    # shapes: one larger GEMM can select a different BF16 reduction order.
    weights = packed.weight.split(widths, dim=0)
    biases = (None,) * len(weights) if packed.bias is None else packed.bias.split(widths, dim=0)
    return tuple(F.linear(x, w, b) for w, b in zip(weights, biases))


class MiniMaxH3ImageTextEncoder(MiniMaxH3TensorParallelTextEncoder):
    """Reuse Qwen weight loading, head sharding and row-parallel reductions.

    Image PDD consumes the residual stream, not a token classification. Keep
    the BF16 boundaries of the text-only Qwen3-VL prefix, without changing
    other users of the fused Qwen decoder. All three mRoPE positions coincide
    for text tokens, so only one table is needed for the whole prompt.
    """

    @torch.inference_mode()
    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        input_ids = input_ids.reshape(-1).to(self.device, torch.long)
        valid = (input_ids >= self.vocab_start) & (input_ids < self.vocab_stop)
        ids = (input_ids - self.vocab_start).masked_fill(~valid, 0)
        x = self.reduce(F.embedding(ids, self.embedding).masked_fill(~valid.unsqueeze(-1), 0))
        first = self.layers[0]
        dim = first.dim
        theta = first.theta
        indices = torch.arange(0, dim, 2, dtype=torch.float32, device="cpu")
        inv_freq = (1.0 / (theta ** (indices / dim))).to(x.device)
        angles = torch.outer(
            torch.arange(x.size(0), dtype=torch.float32, device=x.device), inv_freq
        )
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)

        for layer in self.layers:
            h = _normalize(x, layer.input_norm, layer.eps)
            q, k, v = _project(h, layer.qkv_proj, (layer.q_width, layer.kv_width, layer.kv_width))
            q = _rotate(_normalize(q.unflatten(-1, (-1, dim)), layer.q_norm, layer.eps), cos, sin)
            k = _rotate(_normalize(k.unflatten(-1, (-1, dim)), layer.k_norm, layer.eps), cos, sin)
            v = v.unflatten(-1, (-1, dim))
            heads = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                k.transpose(0, 1)[None],
                v.transpose(0, 1)[None],
                is_causal=True,
                enable_gqa=q.size(1) != k.size(1),
            )
            h = heads[0].transpose(0, 1).reshape(x.size(0), -1)
            x = x + self.reduce(F.linear(h, layer.o_proj.weight, layer.o_proj.bias))
            h = _normalize(x, layer.post_attn_norm, layer.eps)
            packed = layer.gate_up_proj
            gate, up = _project(h, packed, packed.weight.size(0) // 2)
            h = F.silu(gate) * up
            x = x + self.reduce(F.linear(h, layer.down_proj.weight, layer.down_proj.bias))
        return x.unsqueeze(0)
