# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of the attention area's native ops (csrc/attn*), imported by the ModelCore's
`fake_ops` when the loader finds the ModelCore in the family library."""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


def _decode_producer_fake(
    packed,
    kv_data_cache,
    kv_scale_cache,
    index_k_cache,
    out_cache_loc,
    kv_quant_scale,
    num_heads_q,
    num_heads_kv,
    num_heads_index,
    eps,
    q_weight,
    k_weight,
    index_q_weight,
    index_k_weight,
    rotary_cos_sin,
    position_ids,
    lanes,
    block,
):
    """FP8 q [T, Hq, 128] and index-q [T, Hidx, 128]; the paged caches are written in place."""
    num_tokens = packed.shape[0]
    return (
        packed.new_empty((num_tokens, num_heads_q, 128), dtype=torch.float8_e4m3fn),
        packed.new_empty((num_tokens, num_heads_index, 128), dtype=torch.float8_e4m3fn),
    )


def _returns_none(*args, **kwargs):
    return None


torch.library.register_fake(f"{_NS}::minimax_m31_dep_decode_producer")(_decode_producer_fake)
torch.library.register_fake(f"{_NS}::minimax_m31_dep_decode_producer_warm")(_returns_none)
torch.library.register_fake(f"{_NS}::minimax_m31_dep_select_token_major")(_returns_none)
