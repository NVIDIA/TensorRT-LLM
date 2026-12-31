# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Copy a prefill step's GDP inputs into the packed substep rows of the recurrence."""

import triton
import triton.language as tl


@triton.jit
def pack_prefill(
    Q,
    K,
    V,
    LOG_DECAY,
    BETA,
    Q_OUT,
    K_OUT,
    V_OUT,
    G_OUT,
    BETA_OUT,
    q_stride,
    k_stride,
    v_stride,
    g_stride,
    beta_stride,
    M: tl.constexpr,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BLOCK: tl.constexpr,
    H_BLOCK: tl.constexpr,
    MH_BLOCK: tl.constexpr,
):
    """One program per token. Each value is loaded and stored unchanged, except that the gate
    weights widen to FP32, which is exact."""
    token = tl.program_id(0).to(tl.int64)
    KEYS: tl.constexpr = M * H * DK
    VALUES: tl.constexpr = M * H * DV
    QUERY: tl.constexpr = H * DK
    GATES: tl.constexpr = M * H
    # A token's M value rows and M key rows are packed on both sides, so each is one span.
    v_src, v_dst = V + token * v_stride, V_OUT + token * VALUES
    for start in tl.static_range(0, VALUES, BLOCK):
        col = start + tl.arange(0, BLOCK)
        tl.store(v_dst + col, tl.load(v_src + col, mask=col < VALUES), mask=col < VALUES)
    k_src, k_dst = K + token * k_stride, K_OUT + token * KEYS
    for start in tl.static_range(0, KEYS, BLOCK):
        col = start + tl.arange(0, BLOCK)
        tl.store(k_dst + col, tl.load(k_src + col, mask=col < KEYS), mask=col < KEYS)
    # The query enters the last substep; the earlier substeps read zero queries.
    q_src, q_dst = Q + token * q_stride, Q_OUT + token * (M * QUERY)
    for start in tl.static_range(0, QUERY, BLOCK):
        col = start + tl.arange(0, BLOCK)
        query = tl.load(q_src + col, mask=col < QUERY)
        for substep in tl.static_range(M - 1):
            tl.store(q_dst + substep * QUERY + col, tl.zeros_like(query), mask=col < QUERY)
        tl.store(q_dst + (M - 1) * QUERY + col, query, mask=col < QUERY)
    # The log decay enters the first substep; the later substeps keep the state.
    head = tl.arange(0, H_BLOCK)
    decay = tl.load(LOG_DECAY + token * g_stride + head, mask=head < H, other=0.0)
    g_dst = G_OUT + token * GATES
    tl.store(g_dst + head, decay, mask=head < H)
    for substep in tl.static_range(1, M):
        tl.store(g_dst + substep * H + head, tl.zeros_like(decay), mask=head < H)
    gate = tl.arange(0, MH_BLOCK)
    beta = tl.load(BETA + token * beta_stride + gate, mask=gate < GATES, other=0.0)
    tl.store(BETA_OUT + token * GATES + gate, beta.to(tl.float32), mask=gate < GATES)
