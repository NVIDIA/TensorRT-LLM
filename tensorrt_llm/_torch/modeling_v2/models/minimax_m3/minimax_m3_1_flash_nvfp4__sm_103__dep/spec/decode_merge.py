# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Windowed block decode with the native softmax stats consumed by the later-key merge.

The query and later keys retain their BF16 values even when the cache stores FP8.
The merge converts the raw (max, sum) pairs to base-2 LSE on chip.
"""

from __future__ import annotations

from typing import Tuple

import torch

from . import later_key_merge

_CACHE_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)


def takes(
    query, block_key, block_value, layer_cache, block_tables, seq_lens, window_size, out
) -> bool:
    """Whether `decode_merge` takes these operands (shapes, dtypes and layouts only)."""
    if layer_cache.dim() != 5 or not later_key_merge.takes(out, query, block_key, block_value):
        return False
    B, _, _, head_dim = query.shape
    num_kv_heads = block_key.shape[2]
    return (
        window_size[0] >= 0
        and layer_cache.dtype in _CACHE_DTYPES
        and layer_cache.shape[1] == 2
        and layer_cache.shape[2] == num_kv_heads
        and layer_cache.shape[4] == head_dim
        and layer_cache.stride(4) == 1
        and layer_cache.stride(3) == head_dim
        and block_tables.dtype == torch.int32
        and block_tables.dim() == 2
        and block_tables.shape[0] == B
        and block_tables.is_contiguous()
        and seq_lens.dtype == torch.int32
        and tuple(seq_lens.shape) == (B,)
        and seq_lens.is_contiguous()
    )


def decode_merge(
    query: torch.Tensor,
    block_key: torch.Tensor,
    block_value: torch.Tensor,
    layer_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    window_size: Tuple[int, int],
    out: torch.Tensor,
    *,
    draft_model,
    pdl_max_requests: int,
) -> bool:
    """Run causal decode and merge the later keys from the same block.

    The cache must already contain this block. Return False without writing for
    unsupported operands. The native decoder controls PDL for attention.
    The merge enables PDL for at most `pdl_max_requests` requests.
    """
    if not takes(
        query, block_key, block_value, layer_cache, block_tables, seq_lens, window_size, out
    ):
        return False
    B, blk, num_heads, head_dim = query.shape
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen_prepared_decode import (
        trtllm_gen_gqa_decode,
    )

    pdl = 0 < B <= pdl_max_requests
    result = trtllm_gen_gqa_decode(
        query.view(B * blk, num_heads, head_dim),
        layer_cache,
        draft_model._dflash_trtllm_gen_workspace,
        block_tables,
        seq_lens,
        max_seq_len,
        bmm1_scale=head_dim**-0.5,
        window_left=window_size[0],
        out=out,
        q_len_per_req=blk,
        return_softmax_stats=True,
        multi_ctas_kv_counter_buffer=draft_model._dflash_trtllm_gen_counters,
    )
    assert isinstance(result, tuple)
    later_key_merge.launch(
        out,
        result[1],
        query,
        block_key,
        block_value,
        head_dim**-0.5,
        window_size[1],
        pdl=pdl,
        from_stats=True,
    )
    return True
