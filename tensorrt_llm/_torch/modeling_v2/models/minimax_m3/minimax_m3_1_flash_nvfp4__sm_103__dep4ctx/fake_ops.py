# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake (meta) implementations of this target's native ops, built from its csrc/.

The loader imports this module right after the target is found in the family library, so a fake for an op the
library does not define fails the load.
"""

import torch

from tensorrt_llm._torch.modeling_v2._native import namespace_of

_NS = namespace_of(__name__)


def _ctx_insert_fake(
    packed,
    main_cache,
    scale_buffers,
    index_k_cache,
    out_cache_loc,
    kv_quant_scale,
    num_heads_q,
    num_heads_kv,
    num_heads_index,
    head_dim,
    rotary_dim,
    eps,
    q_weight,
    k_weight,
    index_q_weight,
    index_k_weight,
    rotary_cos_sin,
    position_ids,
    enable_pdl=False,
):
    """ctxInsertOp.cpp: E4M3 (q [T, Hq, head_dim], index_q [T, Hidx, head_dim]); the caches are written in place."""
    num_tokens = packed.shape[0]
    q = packed.new_empty((num_tokens, num_heads_q, head_dim), dtype=torch.float8_e4m3fn)
    index_q = packed.new_empty((num_tokens, num_heads_index, head_dim), dtype=torch.float8_e4m3fn)
    return q, index_q


torch.library.register_fake(f"{_NS}::minimax_m31_ctx_insert")(_ctx_insert_fake)
