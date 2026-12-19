# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A DeCo-Attention inner backend check for the Ring and Attention2D tests."""

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import deco
from tensorrt_llm._torch.visual_gen.attention.backends.utils import create_attention
from tensorrt_llm.visual_gen.args import AttentionConfig, DeCoQuantAttentionConfig


def _deco_inner(num_heads: int, head_dim: int, device: torch.device):
    """A DeCo-Attention layer with K-mean smoothing, or None when the GPU has no DeCo kernel."""
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3), (10, 7), (12, 0)):
        return None
    assert deco._deco_import_error is None, deco._deco_import_error
    recipe = DeCoQuantAttentionConfig(v_dtype="fp8", qk_smoothing=True)
    return create_attention(
        backend="CUTEDSL",
        layer_idx=0,
        num_heads=num_heads,
        head_dim=head_dim,
        attention_config=AttentionConfig(backend="CUTEDSL", quant_attention_config=recipe),
    )


def _deco_shard_inputs(batch, seq_full, num_heads, head_dim, world_size, device):
    """Seeded BF16 [B, S, H, D] Q, K, V, equal on every rank. Each shard of K gets a channel
    offset of its own, so each block of keys has a different K mean."""
    g = torch.Generator(device=device).manual_seed(42)
    shape = (batch, seq_full, num_heads, head_dim)
    q, k, v = (torch.randn(shape, device=device, generator=g) for _ in range(3))
    offsets = torch.randn((world_size, num_heads, head_dim), device=device, generator=g)
    k = k + 2.0 * offsets.repeat_interleave(seq_full // world_size, dim=0).unsqueeze(0)
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def deco_check(rank, world_size, wrap):
    """Attention with a DeCo inner backend over sequence shards has about the error of one
    DeCo call over all keys. The merge must add the K-mean term to the LSE of each block."""
    batch, num_heads, head_dim, seq_per_rank = 1, 4, 128, 1024
    seq_full = seq_per_rank * world_size
    device = torch.device(f"cuda:{rank}")
    inner = _deco_inner(num_heads, head_dim, device)
    if inner is None:
        pytest.skip("DeCo-Attention kernels need an SM100, SM103, SM107 or SM120 GPU.")
    q, k, v = _deco_shard_inputs(batch, seq_full, num_heads, head_dim, world_size, device)
    rows = slice(rank * seq_per_rank, (rank + 1) * seq_per_rank)
    # The inner calls of Attention2D take more keys than queries: the cross-attention threshold applies.
    saved = deco.MIN_SEQ_LEN, deco.MIN_CROSS_SEQ_LEN
    deco.MIN_SEQ_LEN = deco.MIN_CROSS_SEQ_LEN = 1
    try:
        attn = wrap(inner)
        output = attn(
            q[:, rows].contiguous(),
            k[:, rows].contiguous(),
            v[:, rows].contiguous(),
            batch_size=batch,
        )
        whole = inner.forward(q, k, v)[:, rows]
    finally:
        deco.MIN_SEQ_LEN, deco.MIN_CROSS_SEQ_LEN = saved
    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()
    ).transpose(1, 2)[:, rows]
    error = float((output.float() - ref).norm() / ref.norm())
    whole_error = float((whole.float() - ref).norm() / ref.norm())
    assert error < 1.5 * whole_error, f"Rank {rank}: error {error}, one call {whole_error}"
