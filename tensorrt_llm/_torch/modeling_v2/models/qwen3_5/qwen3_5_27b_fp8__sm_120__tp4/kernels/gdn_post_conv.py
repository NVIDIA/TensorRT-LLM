# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel of the GDN post-conv step (op: `ops/ssm/gdn_post_conv.py`).

It is the prefill part of `_fused_gdn_post_conv_kernel` of Modeling V1 (`modules/mamba/fuse_elementwise_ops.py`) with
the decay gate in linear space. The V1 branch for decode rows is not ported: the target has no use for it.
"""

import triton
import triton.language as tl


@triton.jit
def gdn_post_conv_kernel(
    conv_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    num_tokens,
    conv_stride_token,
    conv_stride_dim,
    a_stride_token,
    a_stride_head,
    b_stride_token,
    b_stride_head,
    l2_norm_eps,
    softplus_threshold,
    NUM_K_HEADS: tl.constexpr,
    NUM_V_HEADS: tl.constexpr,
    HEAD_K_DIM: tl.constexpr,
    HEAD_V_DIM: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """One program per (block of tokens, head): the first `NUM_K_HEADS` programs of a token block split and
    L2-normalize q and k of one key head, the others split v of one value head and write its gates."""
    token_block = tl.program_id(0)
    head_idx = tl.program_id(1)

    token_offsets = token_block * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    token_mask = token_offsets < num_tokens

    if head_idx < NUM_K_HEADS:
        dim_offsets = tl.arange(0, BLOCK_K)
        dim_mask = dim_offsets < HEAD_K_DIM
        load_mask = token_mask[:, None] & dim_mask[None, :]

        q_feature_offsets = head_idx * HEAD_K_DIM + dim_offsets
        q_offsets = (
            token_offsets[:, None].to(tl.int64) * conv_stride_token
            + q_feature_offsets[None, :].to(tl.int64) * conv_stride_dim
        )
        k_offsets = q_offsets + NUM_K_HEADS * HEAD_K_DIM * conv_stride_dim
        q_values = tl.load(conv_ptr + q_offsets, mask=load_mask, other=0.0).to(tl.float32)
        k_values = tl.load(conv_ptr + k_offsets, mask=load_mask, other=0.0).to(tl.float32)

        q_inv_norm = 1.0 / tl.sqrt(tl.sum(q_values * q_values, axis=1) + l2_norm_eps)
        k_inv_norm = 1.0 / tl.sqrt(tl.sum(k_values * k_values, axis=1) + l2_norm_eps)
        q_values *= q_inv_norm[:, None]
        k_values *= k_inv_norm[:, None]

        output_offsets = (
            token_offsets[:, None].to(tl.int64) * (NUM_K_HEADS * HEAD_K_DIM)
            + q_feature_offsets[None, :]
        )
        tl.store(q_ptr + output_offsets, q_values, mask=load_mask)
        tl.store(k_ptr + output_offsets, k_values, mask=load_mask)
    else:
        value_head_idx = head_idx - NUM_K_HEADS
        dim_offsets = tl.arange(0, BLOCK_V)
        dim_mask = dim_offsets < HEAD_V_DIM
        load_mask = token_mask[:, None] & dim_mask[None, :]

        value_feature_offsets = (
            2 * NUM_K_HEADS * HEAD_K_DIM + value_head_idx * HEAD_V_DIM + dim_offsets
        )
        v_offsets = (
            token_offsets[:, None].to(tl.int64) * conv_stride_token
            + value_feature_offsets[None, :].to(tl.int64) * conv_stride_dim
        )
        v_values = tl.load(conv_ptr + v_offsets, mask=load_mask, other=0.0)
        output_offsets = (
            token_offsets[:, None].to(tl.int64) * (NUM_V_HEADS * HEAD_V_DIM)
            + value_head_idx * HEAD_V_DIM
            + dim_offsets[None, :]
        )
        tl.store(v_ptr + output_offsets, v_values, mask=load_mask)

        a_offsets = token_offsets.to(tl.int64) * a_stride_token + value_head_idx * a_stride_head
        b_offsets = token_offsets.to(tl.int64) * b_stride_token + value_head_idx * b_stride_head
        a_values = tl.load(a_ptr + a_offsets, mask=token_mask, other=0.0).to(tl.float32)
        b_values = tl.load(b_ptr + b_offsets, mask=token_mask, other=0.0).to(tl.float32)
        A_log = tl.load(A_log_ptr + value_head_idx).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + value_head_idx).to(tl.float32)

        gate_input = a_values + dt_bias
        softplus = tl.where(
            gate_input <= softplus_threshold,
            tl.log(1.0 + tl.exp(gate_input)),
            gate_input,
        )
        # The FlashInfer prefill kernel reads the decay as alpha = exp(g).
        alpha = tl.exp(-tl.exp(A_log) * softplus)
        beta_values = tl.sigmoid(b_values)
        gate_offsets = token_offsets.to(tl.int64) * NUM_V_HEADS + value_head_idx
        tl.store(g_ptr + gate_offsets, alpha, mask=token_mask)
        tl.store(beta_ptr + gate_offsets, beta_values, mask=token_mask)
