# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sparse layers' QKV + indexer RMSNorm / RoPE / KV-insert producer of the TP4 decode, writing NVFP4 index-K.

The kernel (`csrc/producerNvfp4IdxkSm103.cu`) is `cpp/tensorrt_llm/kernels/minimaxM3/producerPw.cu`'s producer
(16 query heads, 1 KV head, 1 index head, head dim 128, rotary dim 64, page 128, NVFP4 K / V): its constant loads are
issued before the PDL grid-dependency wait, the independent loads after it, and it triggers its dependents early. Its
index-K store is the family's NVFP4 index-K page store (`csrc/m31/idxkNvfp4Quant.cuh`, from the BF16-rounded
index-K). Q, index-Q, K and V are bit for bit the built-in producer's.
"""

from __future__ import annotations

from ... import native_ops


def m3_producer_nvfp4_idxk(
    packed,
    kv_data,
    kv_scale,
    index_k,
    out_cache_loc,
    kv_quant_scale,
    eps,
    q_weight,
    k_weight,
    index_q_weight,
    index_k_weight,
    rotary_cos_sin,
    position_ids,
    pdl=True,
    early=True,
):
    """(q FP8 [T, 16, 128], index_q FP8 [T, 1, 128]); writes K / V (NVFP4) and index-K (NVFP4, raw 72-byte rows) into
    each token's slot `out_cache_loc[t]`. `packed` [T, 20 * 128] BF16 holds each token's q heads, k, v, index-q and
    index-k; every head but v gets the Gemma RMSNorm with its weight and NeoX RoPE on its first 64 dims
    (`rotary_cos_sin[position_ids]`). `early` triggers the dependent kernel on entry.
    """
    return native_ops.minimax_m31_tp4_producer_nvfp4_idxk(
        packed,
        kv_data,
        kv_scale,
        index_k,
        out_cache_loc,
        kv_quant_scale,
        float(eps),
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
        rotary_cos_sin,
        position_ids,
        bool(pdl),
        bool(early),
    )
