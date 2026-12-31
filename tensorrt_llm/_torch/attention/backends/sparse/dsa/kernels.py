# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.kernels.blackwell.mla.rope_quant_append import RopeInputs


@triton.jit
def _deterministic_indexer_projection_kernel(
    hidden_ptr,
    weight_ptr,
    output_ptr,
    hidden_stride,
    weight_stride,
    HIDDEN_SIZE: tl.constexpr,
    OUT_FEATURES: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    hidden = tl.load(hidden_ptr + row * hidden_stride + k, k < HIDDEN_SIZE, other=0)
    weights = tl.load(
        weight_ptr + columns[:, None] * weight_stride + k[None, :],
        (columns[:, None] < OUT_FEATURES) & (k[None, :] < HIDDEN_SIZE),
        other=0,
    )
    # Each output has the same FP32 reduction tree regardless of batch size or row order.
    output = tl.sum(hidden[None, :].to(tl.float32) * weights.to(tl.float32), axis=1)
    tl.store(output_ptr + row * OUT_FEATURES + columns, output, columns < OUT_FEATURES)


def deterministic_indexer_projection(
    hidden_states: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Project [tokens, hidden] by [features, hidden] with a fixed FP32 reduction.

    The result has the weight dtype. Row-independent reductions keep the
    precision-sensitive indexer scores stable as requests enter or leave a batch.
    """
    assert hidden_states.ndim == weight.ndim == 2
    assert hidden_states.shape[1] == weight.shape[1]
    assert hidden_states.stride(1) == weight.stride(1) == 1
    num_tokens, hidden_size = hidden_states.shape
    out_features = weight.shape[0]
    output = torch.empty(
        (num_tokens, out_features), dtype=weight.dtype, device=hidden_states.device
    )
    if num_tokens:
        _deterministic_indexer_projection_kernel[(num_tokens, triton.cdiv(out_features, 4))](
            hidden_states,
            weight,
            output,
            hidden_states.stride(0),
            weight.stride(0),
            hidden_size,
            out_features,
            triton.next_power_of_2(hidden_size),
            4,
            num_warps=8,
        )
    return output


@triton.jit
def _wkwp_splitk_kernel(
    a_ptr,
    w_ptr,
    part_ptr,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    K_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr,
):
    """``part[s, m, n] = sum_{k in split s} a[m, k] w[n, k]``: bf16 ``a`` [M, K], fp32 ``w`` [N, K]
    rounded to TF32 (to nearest, as cuBLAS's TF32 GEMM rounds; ``a`` is exact in TF32), fp32
    sums."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = pid_s * K_SPLIT + tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rm.to(tl.int64)[:, None] * K + rk[None, :]
    w_ptrs = w_ptr + rn.to(tl.int64)[None, :] * K + rk[:, None]
    in_m = rm[:, None] < M
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for kk in tl.range(0, K_SPLIT // BLOCK_K, num_stages=STAGES):
        a = tl.load(a_ptrs + kk * BLOCK_K, mask=in_m, other=0.0).to(tl.float32)
        w = tl.load(w_ptrs + kk * BLOCK_K).to(tl.int32, bitcast=True)
        w = tl.inline_asm_elementwise(
            "cvt.rna.tf32.f32 $0, $1;", "=r,r", [w], dtype=tl.int32, is_pure=True, pack=1
        ).to(tl.float32, bitcast=True)
        acc = tl.dot(a, w, acc, input_precision="tf32")
    out = part_ptr + (pid_s * M + rm.to(tl.int64))[:, None] * N + rn[None, :]
    tl.store(out, acc, mask=in_m)


@triton.jit
def _rope_pair(x1, x2, c, s):
    """Production's RoPE of a pair (flashinfer: ``x c + (-/+ y) s`` in fp32, the second product
    rounded first), rounded to bf16 as the in-place rotation stores it."""
    o1 = tl.fma(x1, c, -(x2 * s))
    o2 = tl.fma(x2, c, x1 * s)
    return o1.to(tl.bfloat16).to(tl.float32), o2.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _ue8m0_scale(amax):
    """``fused_cat_fp8``'s scale: the power of two at or above ``max(amax, 1e-12) / 448``."""
    ratio = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    bits = ratio.to(tl.int32, bitcast=True)
    exp_bits = (bits & 0x7F800000) + tl.where((bits & 0x007FFFFF) != 0, 0x00800000, 0)
    return exp_bits.to(tl.float32, bitcast=True)


@triton.jit
def _mla_rope_pair(x, y, c, s):
    """The MLA generation RoPE of pairs ``(x, y)`` as ``rope_quant_append`` rounds it
    (``fma(c, x, -rn(s y))``, ``fma(s, x, rn(c y))`` in fp32), rounded to bf16."""
    a = tl.fma(c, x, -(s * y))
    b = tl.fma(s, x, c * y)
    return a.to(tl.bfloat16).to(tl.float32), b.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _mla_rope_append(
    tok,
    mq_ptr,
    mq_stride,
    lat_ptr,
    lat_stride,
    mcs_ptr,
    kvl_ptr,
    bt_ptr,
    bt_stride,
    pool_ptr,
    qq_ptr,
    n,
    block_scale,
    block_offset,
    MH: tl.constexpr,
    NOPE: tl.constexpr,
    TPB: tl.constexpr,
):
    """Rotate Q and append latent KV for a uniform generation row."""
    tok64 = tok.to(tl.int64)
    req = tok // n
    pos = tl.load(kvl_ptr + req) - n + tok % n
    h = tl.arange(0, MH)
    d = tl.arange(0, 64)
    q_dst = qq_ptr + (tok64 * MH + h[:, None]) * 576 + 512 + d[None, :]
    if pos >= 0:
        p = tl.arange(0, 32)
        cs = mcs_ptr + pos.to(tl.int64) * 128 + 2 * p
        c = tl.load(cs)
        s = tl.load(cs + 1)
        q = tl.load(mq_ptr + tok64 * mq_stride + h[:, None] * (NOPE + 64) + NOPE + d[None, :])
        x, y = tl.split(tl.reshape(q.to(tl.float32), [MH, 32, 2]))
        a, b = _mla_rope_pair(x, y, c[None, :], s[None, :])
        qr = tl.reshape(tl.join(a, b), [MH, 64]).to(tl.float8e4nv)
        tl.store(q_dst, qr.to(tl.uint8, bitcast=True))
        blk = tl.load(bt_ptr + req.to(tl.int64) * bt_stride + pos // TPB)
        if blk >= 0:
            prow = (
                pool_ptr + ((blk.to(tl.int64) * block_scale + block_offset) * TPB + pos % TPB) * 576
            )
            lrow = lat_ptr + tok64 * lat_stride
            e = tl.arange(0, 512)
            kv = tl.load(lrow + e).to(tl.float32).to(tl.float8e4nv)
            tl.store(prow + e, kv.to(tl.uint8, bitcast=True))
            kx, ky = tl.split(tl.reshape(tl.load(lrow + 512 + d).to(tl.float32), [32, 2]))
            ka, kb = _mla_rope_pair(kx, ky, c, s)
            kr = tl.reshape(tl.join(ka, kb), [64]).to(tl.float8e4nv)
            tl.store(prow + 512 + d, kr.to(tl.uint8, bitcast=True))
    else:
        tl.store(q_dst, 0)


@triton.jit
def _indexer_prep_kernel(
    part_ptr,
    q_ptr,
    pos_ptr,
    cos_sin_ptr,
    ln_w_ptr,
    ln_b_ptr,
    qf8_ptr,
    qs_ptr,
    kf8_ptr,
    ks_ptr,
    w_ptr,
    cache_ptr,
    slot_ptr,
    slot_s_ptr,
    M,
    cache_stride,
    PAGE_BYTES: tl.constexpr,
    q_stride,
    ln_eps,
    w_factor,
    mq_ptr,
    mq_stride,
    lat_ptr,
    lat_stride,
    mcs_ptr,
    kvl_ptr,
    bt_ptr,
    bt_stride,
    pool_ptr,
    qq_ptr,
    rope_n,
    block_scale,
    block_offset,
    SPLITS: tl.constexpr,
    SPLITS_P2: tl.constexpr,
    H: tl.constexpr,
    NEOX: tl.constexpr,
    MROPE: tl.constexpr,
    MH: tl.constexpr,
    NOPE: tl.constexpr,
    TPB: tl.constexpr,
):
    """Use separate programs for K, query heads with weights, and optional MLA RoPE."""
    tok = tl.program_id(0)
    tok64 = tok.to(tl.int64)
    N: tl.constexpr = 128 + H
    splits = tl.arange(0, SPLITS_P2)
    in_s = splits < SPLITS
    pos = tl.load(pos_ptr + tok).to(tl.int64)
    r32 = tl.arange(0, 32)
    n64 = tl.arange(0, 64)
    h = tl.arange(0, H)
    if NEOX:
        e1 = r32
        e2 = r32 + 32
    else:
        e1 = 2 * r32
        e2 = 2 * r32 + 1
    c = tl.load(cos_sin_ptr + pos * 64 + r32, mask=pos >= 0, other=0.0)
    s = tl.load(cos_sin_ptr + pos * 64 + 32 + r32, mask=pos >= 0, other=0.0)

    if tl.program_id(1) == 0:
        d128 = tl.arange(0, 128)
        ksum = tl.sum(
            tl.load(
                part_ptr + (splits[:, None] * M + tok64) * N + d128[None, :],
                mask=in_s[:, None],
                other=0.0,
            ),
            axis=0,
        )
        k = ksum.to(tl.bfloat16).to(tl.float32)
        mean = tl.sum(k, axis=0) * (1.0 / 128.0)
        var = tl.sum((k - mean) * (k - mean), axis=0) * (1.0 / 128.0)
        ln_w = tl.load(ln_w_ptr + d128).to(tl.float32)
        ln_b = tl.load(ln_b_ptr + d128).to(tl.float32)
        kn = ((k - mean) * tl.rsqrt(var + ln_eps) * ln_w + ln_b).to(tl.bfloat16).to(tl.float32)
        k_rot, k_pass = tl.split(tl.trans(tl.reshape(kn, [2, 64])))
        if NEOX:
            k1, k2 = tl.split(tl.trans(tl.reshape(k_rot, [2, 32])))
        else:
            k1, k2 = tl.split(tl.reshape(k_rot, [32, 2]))
        k1, k2 = _rope_pair(k1, k2, c, s)
        kamax = tl.maximum(
            tl.maximum(tl.max(tl.abs(k1), axis=0), tl.max(tl.abs(k2), axis=0)),
            tl.max(tl.abs(k_pass), axis=0),
        )
        kscale = _ue8m0_scale(kamax)
        kinv = 1.0 / kscale
        k1 = (k1 * kinv).to(tl.float8e4nv)
        k2 = (k2 * kinv).to(tl.float8e4nv)
        k_pass = (k_pass * kinv).to(tl.float8e4nv)
        kbase = kf8_ptr + tok64 * 128
        tl.store(kbase + e1, k1)
        tl.store(kbase + e2, k2)
        tl.store(kbase + 64 + n64, k_pass)
        tl.store(ks_ptr + tok64, kscale)
        # Slot mappings use logical byte offsets. Cache pages may have a larger
        # physical stride when multiple layers share an allocation.
        slot = tl.load(slot_ptr + tok).to(tl.int64)
        slot_s = tl.load(slot_s_ptr + tok).to(tl.int64)
        if (pos >= 0) & (slot >= 0) & (slot_s >= 0):
            page = cache_ptr + (slot // PAGE_BYTES) * cache_stride
            key = page + slot % PAGE_BYTES
            tl.store(key + e1, k1.to(tl.uint8, bitcast=True))
            tl.store(key + e2, k2.to(tl.uint8, bitcast=True))
            tl.store(key + 64 + n64, k_pass.to(tl.uint8, bitcast=True))
            tl.store((page + slot_s % PAGE_BYTES).to(tl.pointer_type(tl.float32)), kscale)
    elif tl.program_id(1) == 1:
        qrow = q_ptr + tok64 * q_stride + h[:, None] * 128
        q1 = tl.load(qrow + e1[None, :]).to(tl.float32)
        q2 = tl.load(qrow + e2[None, :]).to(tl.float32)
        qp = tl.load(qrow + 64 + n64[None, :]).to(tl.float32)
        wsum = tl.sum(
            tl.load(
                part_ptr + (splits[:, None] * M + tok64) * N + 128 + h[None, :],
                mask=in_s[:, None],
                other=0.0,
            ),
            axis=0,
        )
        q1, q2 = _rope_pair(q1, q2, c[None, :], s[None, :])
        qamax = tl.maximum(
            tl.maximum(tl.max(tl.abs(q1), axis=1), tl.max(tl.abs(q2), axis=1)),
            tl.max(tl.abs(qp), axis=1),
        )
        qscale = _ue8m0_scale(qamax)
        qinv = (1.0 / qscale)[:, None]
        q1 = (q1 * qinv).to(tl.float8e4nv)
        q2 = (q2 * qinv).to(tl.float8e4nv)
        qp = (qp * qinv).to(tl.float8e4nv)
        qbase = qf8_ptr + (tok64 * H + h[:, None]) * 128
        tl.store(qbase + e1[None, :], q1)
        tl.store(qbase + e2[None, :], q2)
        tl.store(qbase + 64 + n64[None, :], qp)
        tl.store(qs_ptr + tok64 * H + h, qscale)

        w = wsum * qscale * w_factor
        tl.store(w_ptr + tok64 * H + h, w)

    elif MROPE:
        _mla_rope_append(
            tok,
            mq_ptr,
            mq_stride,
            lat_ptr,
            lat_stride,
            mcs_ptr,
            kvl_ptr,
            bt_ptr,
            bt_stride,
            pool_ptr,
            qq_ptr,
            rope_n,
            block_scale,
            block_offset,
            MH,
            NOPE,
            TPB,
        )


def fused_indexer_prep(
    hidden_states: torch.Tensor,
    w: torch.Tensor,
    q: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    norm_eps: float,
    weight_scale_factor: float,
    cache: torch.Tensor,
    slot_mapping_fp8: torch.Tensor,
    slot_mapping_scale: torch.Tensor,
    *,
    n_heads: int,
    is_neox: bool,
    rope: RopeInputs | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Run split-K wk|wp projection and fused indexer prep / cache append (+ optional MLA RoPE)."""
    m, hidden = hidden_states.shape
    n = w.shape[0]
    k_split = 512 if m >= 512 and hidden % 512 == 0 else 256
    splits = hidden // k_split
    block_m = 16 if m <= 16 else 32
    block_n = 64 if n % 64 == 0 else 32
    part = torch.empty((splits, m, n), dtype=torch.float32, device=hidden_states.device)
    _wkwp_splitk_kernel[(triton.cdiv(m, block_m), n // block_n, splits)](
        hidden_states,
        w,
        part,
        m,
        K=hidden,
        N=n,
        K_SPLIT=k_split,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=64,
        STAGES=3 if m <= 64 or m >= 512 else 2,
        num_warps=4,
    )

    assert q.shape == (m, n_heads * 128) and q.stride(-1) == 1
    device = q.device
    q_fp8 = torch.empty(m, n_heads, 128, dtype=torch.float8_e4m3fn, device=device)
    q_scale = torch.empty(m, n_heads, 1, dtype=torch.float32, device=device)
    k_fp8 = torch.empty(m, 128, dtype=torch.float8_e4m3fn, device=device)
    k_scale = torch.empty(m, 1, dtype=torch.float32, device=device)
    weights = torch.empty(m, n_heads, dtype=torch.float32, device=device)
    quant_q = None
    if rope is None:
        rope_args = (None, 0, None, 0, None, None, None, 0, None, None, 1, 0, 0)
        heads, nope, page = 1, 0, 1
    else:
        heads, nope, page = rope.q.shape[1], rope.q.shape[2] - 64, rope.tokens_per_block
        quant_q = torch.empty((m, heads, 576), dtype=torch.uint8, device=device)
        rope_args = (
            rope.q,
            rope.q.stride(0),
            rope.latent,
            rope.latent.stride(0),
            rope.cos_sin,
            rope.kv_lens,
            rope.block_table,
            rope.block_table.stride(0),
            rope.pool.view(torch.uint8),
            quant_q,
            rope.n,
            rope.block_scale,
            rope.block_offset,
        )
    _indexer_prep_kernel[(m, 3 if rope is not None else 2)](
        part,
        q,
        position_ids,
        cos_sin,
        norm_weight,
        norm_bias,
        q_fp8,
        q_scale,
        k_fp8,
        k_scale,
        weights,
        cache,
        slot_mapping_fp8,
        slot_mapping_scale,
        m,
        cache.stride(0),
        cache.shape[1] * 132,
        q.stride(0),
        norm_eps,
        weight_scale_factor,
        *rope_args,
        SPLITS=splits,
        SPLITS_P2=triton.next_power_of_2(splits),
        H=n_heads,
        NEOX=is_neox,
        MROPE=rope is not None,
        MH=heads,
        NOPE=nope,
        TPB=page,
        num_warps=4,
    )
    return q_fp8, k_fp8, k_scale, weights, q_scale, quant_q


########################################################
# Index gather kernel
########################################################


@triton.jit
def _convert_req_index_to_global_index_kernel_with_stride_factor(
    req_id_ptr,  # int32 [num_tokens]
    block_table_ptr,  # int32 [num_requests, max_num_blocks_per_req]
    token_indices_ptr,  # int32 [num_kv_heads, num_tokens, NUM_TOPK_TOKENS]
    out_ptr,  # int32 [num_kv_heads, num_tokens, kv_factor, NUM_TOPK_TOKENS]
    # shapes (compile-time where possible)
    max_num_blocks_per_req: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,  # tile width along columns
    stride_factor: tl.constexpr,  # elements per physical page in pool
    layer_id: tl.constexpr,  # for multi-layer KV cache
    num_kv_heads: tl.constexpr,
    kv_factor: tl.constexpr,
    bt_stride0,  # stride for batch dim
    bt_stride1,  # stride for page dim
    ti_stride0,
    ti_stride1,
    ti_stride2,
    out_stride0,
    out_stride1,
    out_stride2,
    out_stride3,
):
    """
    Convert request-local token indices to global KV cache pool indices.

    KV cache pool layout: [max_num_pages, num_layers, kv_factor, num_kv_heads, tokens_per_block, head_dim]
    block_table: [num_requests, max_pages_per_req]
      - stores memPoolBlockIdx (physical page index, first dim of pool)
      - same block_table for K and V (K/V share the same physical page)

    stride_factor = num_layers * kv_factor * num_kv_heads * BLOCK_SIZE
      (elements per physical page, excluding head_dim)

    Global index:
      memPoolBlockIdx * stride_factor
        + layer_id * kv_factor * num_kv_heads * BLOCK_SIZE
        + kv_factor_idx * num_kv_heads * BLOCK_SIZE
        + kv_head_idx * BLOCK_SIZE
        + token_in_page
    """
    kv_head_idx = tl.program_id(0)
    token_id = tl.program_id(1)
    tile_id = tl.program_id(2)

    indice_id = tile_id * BLOCK_N + tl.arange(0, BLOCK_N)

    req = tl.load(req_id_ptr + token_id)

    # Load local token indices: token_indices[kv_head_idx, token_id, indice_id]
    ti_ptr = (
        token_indices_ptr
        + kv_head_idx * ti_stride0
        + token_id * ti_stride1
        + indice_id * ti_stride2
    )
    tok = tl.load(ti_ptr)

    is_invalid_tok = tok < 0
    page_idx = tok // BLOCK_SIZE
    token_in_page = tok % BLOCK_SIZE
    valid_page = page_idx < max_num_blocks_per_req

    # block_table[req, page_idx] → memPoolBlockIdx (physical page index)
    bt_ptr = block_table_ptr + req * bt_stride0 + page_idx * bt_stride1
    mem_pool_idx = tl.load(bt_ptr, mask=valid_page, other=0)

    # Base offset within physical page (invariant across kv_factor loop)
    base_off = (
        layer_id * kv_factor * num_kv_heads * BLOCK_SIZE + kv_head_idx * BLOCK_SIZE + token_in_page
    )

    for kv_factor_idx in tl.static_range(kv_factor):
        # Within-page offset: layer → kv_factor → kv_head → token
        inpage_off = base_off + kv_factor_idx * num_kv_heads * BLOCK_SIZE

        global_idx = mem_pool_idx * stride_factor + inpage_off

        out_val = tl.where(is_invalid_tok | (~valid_page), -1, global_idx)

        out_ptr_ij = (
            out_ptr
            + kv_head_idx * out_stride0
            + token_id * out_stride1
            + kv_factor_idx * out_stride2
            + indice_id * out_stride3
        )
        tl.store(out_ptr_ij, out_val)


def triton_convert_req_index_to_global_index(
    req_id: torch.Tensor,  # int32 [num_tokens]
    block_table: torch.Tensor,  # int32 [num_requests, kv_factor, max_num_blocks_per_req]
    token_indices: torch.Tensor,  # int32 [num_kv_heads, num_tokens, NUM_TOPK_TOKENS]
    BLOCK_SIZE: int,
    NUM_TOPK_TOKENS: int = 2048,
    BLOCK_N: int = 128,  # tile width along columns
    stride_factor: int = None,  # elements per block in pool
    layer_id: int = 0,  # for multi-layer KV cache
    num_kv_heads: int = 1,
    kv_factor: int = 1,
):
    """
    Convert request-local token indices to global KV cache pool indices.

    Accepts both 2D and 3D token_indices:
      - 2D [num_tokens, topk]: MLA path (num_kv_heads=1 implicit)
      - 3D [num_kv_heads, num_tokens, topk]: MQA/GQA path

    Output shape: [num_kv_heads, num_tokens, kv_factor, topk]

    Args:
        block_table: [num_requests, max_pages] — physical page indices.
        stride_factor: Elements per physical page
                       (num_layers * kv_factor * num_kv_heads * BLOCK_SIZE).
        num_kv_heads: Number of KV heads.
        kv_factor: 2 for MQA/GQA, 1 for MLA.
    """
    if stride_factor is None:
        stride_factor = kv_factor * num_kv_heads * BLOCK_SIZE
    assert req_id.dtype == torch.int32
    assert block_table.dtype == torch.int32
    assert token_indices.dtype == torch.int32
    assert token_indices.ndim in (2, 3), (
        f"Expected 2D [num_tokens, topk] or 3D [num_kv_heads, num_tokens, topk], got {token_indices.ndim}D"
    )
    assert block_table.ndim == 2, f"Expected 2D [batch, max_pages], got {block_table.ndim}D"
    assert NUM_TOPK_TOKENS % BLOCK_N == 0, (
        f"NUM_TOPK_TOKENS ({NUM_TOPK_TOKENS}) must be divisible by BLOCK_N ({BLOCK_N})"
    )

    num_tokens = req_id.shape[0]
    max_num_blocks_per_req = block_table.shape[1]
    tiles_per_row = NUM_TOPK_TOKENS // BLOCK_N

    req_id_c = req_id.contiguous()
    block_table_c = block_table.contiguous()
    token_indices_c = token_indices.contiguous()
    out = torch.empty(
        (num_kv_heads, num_tokens, kv_factor, NUM_TOPK_TOKENS),
        dtype=torch.int32,
        device=token_indices.device,
    )

    bt_stride0, bt_stride1 = block_table_c.stride()
    # 2D input: ti_stride0=0 (kv_head_idx is always 0, term vanishes)
    if token_indices_c.ndim == 2:
        ti_stride0 = 0
        ti_stride1, ti_stride2 = token_indices_c.stride()
    else:
        ti_stride0, ti_stride1, ti_stride2 = token_indices_c.stride()
    out_stride0, out_stride1, out_stride2, out_stride3 = out.stride()

    grid = (num_kv_heads, num_tokens, tiles_per_row)

    _convert_req_index_to_global_index_kernel_with_stride_factor[grid](
        req_id_c,
        block_table_c,
        token_indices_c,
        out,
        max_num_blocks_per_req,
        BLOCK_SIZE,
        BLOCK_N,
        stride_factor,
        layer_id,
        num_kv_heads,
        kv_factor,
        bt_stride0,
        bt_stride1,
        ti_stride0,
        ti_stride1,
        ti_stride2,
        out_stride0,
        out_stride1,
        out_stride2,
        out_stride3,
    )
    return out


@triton.jit
def _triton_gather_k_cache_kernel(
    k_cache_ptr,
    slot_fp8_ptr,
    slot_scale_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    k_token_start,
    num_k_tokens,
    HEAD_DIM: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    pid = tl.program_id(0)
    token_offsets = (pid * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)).to(tl.int64)
    token_mask = token_offsets < num_k_tokens

    fp8_base = tl.load(slot_fp8_ptr + k_token_start + token_offsets, mask=token_mask, other=0)
    scale_base = tl.load(slot_scale_ptr + k_token_start + token_offsets, mask=token_mask, other=0)

    byte_offsets = tl.arange(0, HEAD_DIM).to(tl.int64)
    src_fp8 = fp8_base[:, None] + byte_offsets[None, :]
    dst_fp8 = token_offsets[:, None] * HEAD_DIM + byte_offsets[None, :]
    gather_mask = token_mask[:, None]

    fp8_data = tl.load(k_cache_ptr + src_fp8, mask=gather_mask, other=0)
    tl.store(out_fp8_ptr + dst_fp8, fp8_data, mask=gather_mask)

    scale_byte_offsets = tl.arange(0, SCALE_BYTES).to(tl.int64)
    src_scale = scale_base[:, None] + scale_byte_offsets[None, :]
    dst_scale = token_offsets[:, None] * SCALE_BYTES + scale_byte_offsets[None, :]

    scale_data = tl.load(k_cache_ptr + src_scale, mask=gather_mask, other=0)
    tl.store(out_scale_ptr + dst_scale, scale_data, mask=gather_mask)


def triton_gather_k_cache(
    k_cache: torch.Tensor,
    slot_mapping_fp8: torch.Tensor,
    slot_mapping_scale: torch.Tensor,
    k_token_start: int,
    k_token_end: int,
    head_dim: int,
):
    """Gather K FP8 values and scales from the indexer K cache for a chunk.

    Replaces ``_gather_k_cache_for_chunk``, fusing ~8-12 small PyTorch ops
    (arange, unsqueeze, broadcast add, _unravel_indices, advanced indexing)
    into a single Triton kernel that directly gathers from flat byte offsets.
    This is purely data movement — bit-exact with the original.

    Args:
        k_cache: Indexer K cache pool data (2D contiguous), uint8.
        slot_mapping_fp8: Flat byte indices for FP8 data
            ``[total_kv_len]``, int64.
        slot_mapping_scale: Flat byte indices for scale data
            ``[total_kv_len]``, int64.
        k_token_start: Start index into slot mapping arrays.
        k_token_end: End index into slot mapping arrays.
        head_dim: FP8 head dimension (typically 128).

    Returns:
        Tuple of (k_fp8, k_scale):
            k_fp8: ``[num_k_tokens, head_dim]``, float8_e4m3fn.
            k_scale: ``[num_k_tokens, 1]``, float32.
    """
    num_k_tokens = k_token_end - k_token_start
    device = k_cache.device

    if num_k_tokens == 0:
        return (
            torch.empty(0, head_dim, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(0, 1, dtype=torch.float32, device=device),
        )

    SCALE_BYTES = 4
    BLOCK_TOKENS = 32

    k_cache_flat = k_cache.reshape(-1)
    out_fp8 = torch.empty(num_k_tokens, head_dim, dtype=torch.uint8, device=device)
    out_scale = torch.empty(num_k_tokens, SCALE_BYTES, dtype=torch.uint8, device=device)

    grid = (triton.cdiv(num_k_tokens, BLOCK_TOKENS),)
    _triton_gather_k_cache_kernel[grid](
        k_cache_flat,
        slot_mapping_fp8,
        slot_mapping_scale,
        out_fp8.view(-1),
        out_scale.view(-1),
        k_token_start,
        num_k_tokens,
        HEAD_DIM=head_dim,
        SCALE_BYTES=SCALE_BYTES,
        BLOCK_TOKENS=BLOCK_TOKENS,
    )

    k_fp8 = out_fp8.view(torch.float8_e4m3fn)
    k_scale = out_scale.view(torch.float32).view(num_k_tokens, 1)
    return k_fp8, k_scale


########################################################
# Fused decode metadata kernel
########################################################


@triton.jit(do_not_specialize=["num_seqs", "num_tokens"])
def _fused_dsa_decode_metadata_kernel(
    seq_lens_ptr,  # int32 [num_seqs]
    kv_lens_ptr,  # int32 [num_seqs]
    block_offsets_ptr,  # int32 [num_seqs, max_blocks]
    req_idx_per_token_ptr,  # int32 [num_tokens] (out)
    slot_fp8_ptr,  # int64 [num_tokens] (out)
    slot_scale_ptr,  # int64 [num_tokens] (out)
    gen_kv_indptr_ptr,  # int64 [num_seqs + 1] (out)
    gen_cached_indptr_ptr,  # int64 [num_seqs + 1] (out)
    block_offsets_stride_0,
    block_offsets_stride_1: tl.constexpr,
    num_seqs,
    num_tokens,
    max_blocks: tl.constexpr,
    tokens_per_block: tl.constexpr,
    data_bytes_per_token: tl.constexpr,
    scale_size: tl.constexpr,
    block_stride: tl.constexpr,
    scale_base_offset: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)

    # ----- header program: the two int64 generation cumsums ------------------
    if pid == num_seqs:
        offs_b = tl.arange(0, BLOCK_S)
        mask_b = offs_b < num_seqs
        seq = tl.load(seq_lens_ptr + offs_b, mask=mask_b, other=0).to(tl.int64)
        kv = tl.load(kv_lens_ptr + offs_b, mask=mask_b, other=0).to(tl.int64)
        cached = kv - seq
        cu_kv = tl.cumsum(kv, 0)
        cu_cached = tl.cumsum(cached, 0)
        tl.store(gen_kv_indptr_ptr, tl.full((), 0, tl.int64))
        tl.store(gen_cached_indptr_ptr, tl.full((), 0, tl.int64))
        tl.store(gen_kv_indptr_ptr + 1 + offs_b, cu_kv, mask=mask_b)
        tl.store(gen_cached_indptr_ptr + 1 + offs_b, cu_cached, mask=mask_b)
        return

    # ----- per-request program: req_idx + slot mappings ----------------------
    r = pid
    # flat_start = sum(seq_lens[0:r]) computed in registers (num_seqs tiny)
    offs_s = tl.arange(0, BLOCK_S)
    seq_all = tl.load(seq_lens_ptr + offs_s, mask=offs_s < num_seqs, other=0)
    flat_start = tl.sum(tl.where(offs_s < r, seq_all, 0)).to(tl.int64)

    seq_r = tl.load(seq_lens_ptr + r).to(tl.int64)
    kv_r = tl.load(kv_lens_ptr + r).to(tl.int64)
    start_pos = kv_r - seq_r

    offs_j = tl.arange(0, BLOCK_T).to(tl.int64)
    g = flat_start + offs_j  # global (flattened) token idx
    # Bound every store by the host-known num_tokens in addition to the
    # per-request length. g is derived from a device-side prefix sum of
    # seq_lens, so a stale/corrupt seq_lens_cuda must never let a write escape
    # the [0, num_tokens) live extent -- the eager chain writes host-sliced
    # buffers and is bounded by construction, and this restores that guarantee.
    mask_j = (offs_j < seq_r) & (g < num_tokens)

    # req_idx_per_token[g] = r
    tl.store(req_idx_per_token_ptr + g, tl.full((BLOCK_T,), r, tl.int32), mask=mask_j)

    gpos = start_pos + offs_j  # global KV position
    blk = gpos // tokens_per_block
    pos = gpos % tokens_per_block
    # Match torch's floor-division / non-negative remainder for gpos < 0: Triton
    # lowers signed //,% to truncate-toward-zero with a sign-following
    # remainder, so normalize pos into [0, tokens_per_block). The lower clamp
    # below already erases the corresponding quotient difference. gpos < 0 only
    # arises from stale token-to-seq mappings (the eager _compute_slot_mappings
    # cuda path defends against the same case).
    pos = tl.where(pos < 0, pos + tokens_per_block, pos)
    # clamp to prevent OOB from stale token-to-seq mappings under CUDA graph
    # replay with MTP + DSA (matches _compute_slot_mappings cuda path).
    blk = tl.minimum(tl.maximum(blk, 0), max_blocks - 1)
    bid = tl.load(
        block_offsets_ptr + r * block_offsets_stride_0 + blk * block_offsets_stride_1,
        mask=mask_j,
        other=0,
    ).to(tl.int64)

    fp8 = bid * block_stride + pos * data_bytes_per_token
    scale = bid * block_stride + scale_base_offset + pos * scale_size
    tl.store(slot_fp8_ptr + g, fp8, mask=mask_j)
    tl.store(slot_scale_ptr + g, scale, mask=mask_j)


def fused_dsa_decode_metadata(
    seq_lens: torch.Tensor,  # int32 [num_seqs]
    kv_lens: torch.Tensor,  # int32 [num_seqs]
    block_offsets: torch.Tensor,  # int32 [num_seqs, max_blocks]
    req_idx_per_token: torch.Tensor,  # int32 [>= num_tokens] (out, sliced view)
    slot_mapping_fp8: torch.Tensor,  # int64 [>= num_tokens] (out, sliced view)
    slot_mapping_scale: torch.Tensor,  # int64 [>= num_tokens] (out, sliced view)
    gen_kv_indptr: torch.Tensor,  # int64 [>= num_seqs + 1] (out, sliced view)
    gen_cached_token_indptr: torch.Tensor,  # int64 [>= num_seqs + 1] (out, sliced)
    num_tokens: int,
    max_query_len: int,
    tokens_per_block: int,
    index_head_dim: int,
    quant_block_size: int,
    data_bytes_per_token: int | None = None,
) -> None:
    """Fill the DSA decode metadata (req_idx + slot mappings + gen indptrs) in one
    Triton launch.  Bit-identical to the eager chain in on_update_kv_lens.

    ``max_query_len`` is the per-request upper bound on query tokens at decode
    (== next_n == 1 + max_draft_tokens). It sizes the per-request lane count
    (BLOCK_T); it must be >= every ``seq_lens[r]``.

    Views must already be sliced to their live extents:
    ``req_idx_per_token[:num_tokens]``, ``slot_mapping_*[:num_tokens]``,
    ``gen_*_indptr[:num_seqs + 1]``.
    """
    num_seqs = seq_lens.shape[0]
    assert num_seqs > 0 and num_tokens > 0
    assert block_offsets.shape[0] == num_seqs
    # Coarse aggregate sanity check. It does NOT prove per-request coverage
    # (each seq_len <= max_query_len): e.g. seq_lens=[10, 1, 1, 1], next_n=8
    # passes yet request 0 needs 10 lanes. The pure-decode contract guarantees
    # every gen request carries exactly next_n query tokens (so sum == num_tokens
    # and each seq_len == next_n <= max_query_len); the per-store g < num_tokens
    # mask in the kernel keeps any invariant violation in-bounds rather than
    # corrupting neighboring buffers.
    assert num_tokens <= num_seqs * max_query_len, (
        f"fused DSA metadata: num_tokens={num_tokens} exceeds "
        f"num_seqs={num_seqs} * max_query_len={max_query_len}"
    )

    if data_bytes_per_token is None:
        data_bytes_per_token = index_head_dim
    scale_size = index_head_dim // quant_block_size * 4  # float32 = 4 bytes
    block_stride = tokens_per_block * (data_bytes_per_token + scale_size)
    scale_base_offset = tokens_per_block * data_bytes_per_token
    max_blocks = block_offsets.shape[1]

    # Per-request lane count: bound by the per-request query length (next_n),
    # NOT num_tokens. Sizing by num_tokens would make each of the num_seqs
    # programs iterate ~num_tokens lanes (O(num_seqs^2) work) and blow up the
    # constexpr BLOCK_T at high concurrency (e.g. bs=256 -> 2048: register
    # spill + a distinct compiled signature per graph bucket). next_n is a
    # batch-independent host constant (typically 8), keeping work O(num_tokens).
    block_t = triton.next_power_of_2(max_query_len)
    block_s = triton.next_power_of_2(num_seqs)
    grid = (num_seqs + 1,)

    _fused_dsa_decode_metadata_kernel[grid](
        seq_lens,
        kv_lens,
        block_offsets,
        req_idx_per_token,
        slot_mapping_fp8,
        slot_mapping_scale,
        gen_kv_indptr,
        gen_cached_token_indptr,
        block_offsets.stride(0),
        block_offsets.stride(1),
        num_seqs,
        num_tokens,
        max_blocks,
        tokens_per_block,
        data_bytes_per_token,
        scale_size,
        block_stride,
        scale_base_offset,
        BLOCK_S=block_s,
        BLOCK_T=block_t,
    )
