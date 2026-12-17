# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefix attention for the admitted H3 scenarios' token refiner."""

import torch

from ....catalog.attention.cudnn_sdpa import cudnn_sdpa
from .attention_adapters.base import H3PaddingDelivery


class H3CudnnPrefixAttention:
    heads_first = False

    def __init__(self, inner):
        self.runner = inner.runner
        self.num_heads = inner.num_heads
        self.head_dim = inner.head_dim

    @staticmethod
    def support_fused_qkv():
        return False

    def forward(self, q, k, v, *, key_padding_mask=None, valid_seq_len=None, **kwargs):
        if key_padding_mask is None:
            return cudnn_sdpa(q, k, v, runner=self.runner)
        if valid_seq_len is None or not 0 <= valid_seq_len <= q.shape[1]:
            raise ValueError("H3 refiner attention requires a valid host prefix length")
        out = torch.zeros(q.shape, dtype=self.runner.dtype, device=q.device)
        if valid_seq_len:
            out[:, :valid_seq_len] = cudnn_sdpa(
                q[:, :valid_seq_len],
                k[:, :valid_seq_len],
                v[:, :valid_seq_len],
                runner=self.runner,
            )
        return out


def configure_refiner_prefix(transformer):
    transformer.token_refiner._padding_delivery = H3PaddingDelivery.MASK
    transformer.token_refiner._mask_with_prefix_length = True
    for block in transformer.token_refiner.refiner_blocks:
        attention = block.attn.attn
        if hasattr(attention, "inner"):
            if attention.inner_heads_first:
                raise ValueError("The cuDNN prefix adapter requires BSHD Ulysses inputs")
            attention.inner = H3CudnnPrefixAttention(attention.inner)
        else:
            block.attn.attn = H3CudnnPrefixAttention(attention)
