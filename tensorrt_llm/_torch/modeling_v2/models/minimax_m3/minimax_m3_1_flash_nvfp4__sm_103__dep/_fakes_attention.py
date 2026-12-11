# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of the decode producer ops (csrc/decodeProducerOp.cpp)."""

import torch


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
    enable_pdl,
):
    """FP8 q [T, Hq, 128] and index-q [T, Hidx, 128]; the caches are written in place."""
    num_tokens = packed.shape[0]
    q = packed.new_empty((num_tokens, num_heads_q, 128), dtype=torch.float8_e4m3fn)
    index_q = packed.new_empty((num_tokens, num_heads_index, 128), dtype=torch.float8_e4m3fn)
    return q, index_q


def _returns_none(*args, **kwargs):
    return None


def register(ns: str) -> None:
    """Register the fakes of the decode producer ops in the torch namespace `ns`."""
    torch.library.register_fake(f"{ns}::minimax_m31_sm103_decode_producer")(_decode_producer_fake)
    torch.library.register_fake(f"{ns}::minimax_m31_sm103_decode_producer_warm")(_returns_none)
