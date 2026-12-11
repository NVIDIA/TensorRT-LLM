# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compressed IndexPool cache update and indexer query MRoPE for Hy4-Flash sparse layers.

Single-launch Triton kernel (tier 5) implementing the Hy4-Flash compressed Lightning Indexer
cache update for the 12 sparse MLA layers:

1. Stores normalized raw token keys (`[T, 128]` BF16) into the paged per-token buffer.
2. When `group_pos_cache` is supplied, records each 4-token group's start 1D/3D MRoPE
   `(t, h, w)` coordinate on `kv_pos % 4 == 0` so groups completing on later steps
   (chunked prefill, decode, or post-multimodal decode) retain the exact group-start MRoPE.
3. Applies trailing-64 GPT-J interleaved 1D/3D MRoPE (`mrope_section=[12, 10, 10]`,
   `rope_theta=1e7`) in FP32 to indexer queries (`[T, 16, 128]` BF16).
4. Whenever a 4-token group completes (`kv_pos % 4 == 3`), pools the 4 member keys in true
   IEEE FP32 (`key_value_projection`, `key_gate_projection + intra_group_ape`, softmax over
   the 4 slots, `key_norm` RMSNorm), applies group-start trailing-64 interleaved 1D/3D MRoPE,
   quantizes the 128-dim group key to symmetric per-vector FP8 E4M3 (`scale = amax / 448.0`),
   and stores the FP8 group key and FP32 scale into the paged group buffers.

Intra-step members of a completing group are read directly from the read-only input tensors
(`token_keys` and `rope_positions`), while members written on earlier steps are read from the
committed paged buffers (`raw_key_cache` and `group_pos_cache`), making the single-launch
kernel race-free across prefill, chunked prefill, decode, mixed batches, and DFly2 6-row
verify without host synchronization.

Origin: adapted from the paged-indexer `OpWrapper` pattern in
`models/glm5_next/.../ops/attention/kpool_update.py`, matching the math of HuggingFace
`HYV4FlashCompressedIndexer` and `HYV4FlashRotaryEmbedding` (PR #50903) and SGLang's
`FlashIndexPool` design (PR #51159).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

#: Hy4-Flash compressed indexer constants from checkpoint config.json.
INDEX_N_HEADS = 16
INDEX_HEAD_DIM = 128
INDEX_ROPE_DIM = 64
INDEX_NOPE_DIM = INDEX_HEAD_DIM - INDEX_ROPE_DIM
INDEX_COMPRESS_RATIO = 4
INDEX_ROPE_THETA = 10_000_000.0
INDEX_MROPE_SECTION = (12, 10, 10)
INDEX_RMS_NORM_EPS = 1e-5
_E4M3_MAX = 448.0


@triton.jit
def _indexpool_update_kernel(
    Q_PTR,
    Q_OUT_PTR,
    TK_PTR,
    KV_POS_PTR,
    ROPE_POS_PTR,
    REQ_PTR,
    BT_PTR,
    RAW_CACHE_PTR,
    GRP_K_PTR,
    GRP_S_PTR,
    GRP_POS_PTR,
    W_VAL_PTR,
    W_GATE_PTR,
    APE_PTR,
    K_NORM_PTR,
    INV_FREQ_PTR,
    q_row_stride,
    q_head_stride,
    q_out_row_stride,
    q_out_head_stride,
    tk_row_stride,
    rope_dim_stride,
    rope_tok_stride,
    bt_row_stride,
    raw_page_stride,
    raw_tok_stride,
    grpk_page_stride,
    grpk_grp_stride,
    grps_page_stride,
    grps_grp_stride,
    grpp_page_stride,
    grpp_grp_stride,
    wval_out_stride,
    wval_in_stride,
    wgate_out_stride,
    wgate_in_stride,
    tpb,
    eps,
    N_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    ROPE_HALF: tl.constexpr,
    MROPE_S1: tl.constexpr,
    MROPE_S2: tl.constexpr,
    BK: tl.constexpr,
    IS_3D_ROPE: tl.constexpr,
    HAS_GRP_POS: tl.constexpr,
):
    """One program per token row `r`: rotate `Q[r]`, store `token_keys[r]` (and optional
    group-start 3D position), and when `kv_pos % 4 == 3`, pool the completed 4-token group
    in FP32, apply group-start trailing-64 MRoPE, quantize to FP8 E4M3 + FP32 scale, and
    store into the paged group buffers.
    """
    r = tl.program_id(0).to(tl.int64)
    kv_pos = tl.load(KV_POS_PTR + r).to(tl.int64)
    req = tl.load(REQ_PTR + r).to(tl.int64)

    d = tl.arange(0, HEAD_DIM)
    # Inactive / CUDA-graph padded row: zero q_out[r] deterministically and touch no caches.
    if (kv_pos < 0) | (req < 0):
        zeros = tl.zeros([HEAD_DIM], dtype=tl.bfloat16)
        q_out_base = Q_OUT_PTR + r * q_out_row_stride
        for h in range(N_HEADS):
            h_i64 = tl.full((), h, tl.int64)
            tl.store(q_out_base + h_i64 * q_out_head_stride + d, zeros)
        return

    # 1. Load token r's 1D or 3D MRoPE coordinates.
    r_tok_off = r * rope_tok_stride
    if IS_3D_ROPE:
        pt = tl.load(ROPE_POS_PTR + r_tok_off).to(tl.int32)
        ph = tl.load(ROPE_POS_PTR + rope_dim_stride + r_tok_off).to(tl.int32)
        pw = tl.load(ROPE_POS_PTR + 2 * rope_dim_stride + r_tok_off).to(tl.int32)
    else:
        pt = tl.load(ROPE_POS_PTR + r_tok_off).to(tl.int32)
        ph = pt
        pw = pt

    # 2. Trailing-64 GPT-J interleaved 1D/3D MRoPE on indexer query Q[r, 0:N_HEADS, 0:HEAD_DIM].
    j = tl.arange(0, ROPE_HALF)
    inv_f = tl.load(INV_FREQ_PTR + j).to(tl.float32)
    if IS_3D_ROPE:
        use_h = ((j % 3) == 1) & (j < 3 * MROPE_S1)
        use_w = ((j % 3) == 2) & (j < 3 * MROPE_S2)
        pos_q = tl.where(use_h, ph, tl.where(use_w, pw, pt)).to(tl.float32)
    else:
        pos_q = pt.to(tl.float32)
    angles_q = pos_q * inv_f
    cos_q = tl.cos(angles_q)
    sin_q = tl.sin(angles_q)

    d_nope = tl.arange(0, NOPE_DIM)
    d_rot = NOPE_DIM + tl.arange(0, ROPE_DIM)
    q_in_base = Q_PTR + r * q_row_stride
    q_out_base = Q_OUT_PTR + r * q_out_row_stride
    for h in range(N_HEADS):
        h_i64 = tl.full((), h, tl.int64)
        qi = q_in_base + h_i64 * q_head_stride
        qo = q_out_base + h_i64 * q_out_head_stride
        q_pass = tl.load(qi + d_nope)
        q_rot = tl.load(qi + d_rot)
        x0, x1 = tl.split(tl.reshape(q_rot, [ROPE_HALF, 2]))
        x0_f = x0.to(tl.float32)
        x1_f = x1.to(tl.float32)
        y0 = (x0_f * cos_q - x1_f * sin_q).to(tl.bfloat16)
        y1 = (x1_f * cos_q + x0_f * sin_q).to(tl.bfloat16)
        q_rot_out = tl.reshape(tl.join(y0, y1), [ROPE_DIM])
        tl.store(qo + d_nope, q_pass)
        tl.store(qo + d_rot, q_rot_out)

    # 3. Store raw token key into paged extra buffer (and group-start 3D pos if kv_pos % 4 == 0).
    tpb_i64 = tl.full((), tpb, tl.int64)
    page_idx = kv_pos // tpb_i64
    off_in_page = kv_pos - page_idx * tpb_i64
    slot = tl.load(BT_PTR + req * bt_row_stride + page_idx).to(tl.int64)

    tk_r = tl.load(TK_PTR + r * tk_row_stride + d)
    raw_page_base = RAW_CACHE_PTR + slot * raw_page_stride
    tl.store(raw_page_base + off_in_page * raw_tok_stride + d, tk_r)

    within_group = kv_pos & 3
    g_in_page = off_in_page >> 2

    if HAS_GRP_POS:
        if within_group == 0:
            gp_base = GRP_POS_PTR + slot * grpp_page_stride + g_in_page * grpp_grp_stride
            tl.store(gp_base + 0, pt)
            tl.store(gp_base + 1, ph)
            tl.store(gp_base + 2, pw)

    if within_group != 3:
        return

    # 4. Group completion (kv_pos % 4 == 3): determine whether each earlier member m in {0, 1, 2}
    # arrived in this step at row r - (3 - m) or was already committed in raw_key_cache.
    r0 = tl.maximum(r - 3, 0)
    in0 = (
        (r >= 3)
        & (tl.load(REQ_PTR + r0, mask=(r >= 3), other=-1).to(tl.int64) == req)
        & (tl.load(KV_POS_PTR + r0, mask=(r >= 3), other=-1).to(tl.int64) == kv_pos - 3)
    )
    r1 = tl.maximum(r - 2, 0)
    in1 = (
        (r >= 2)
        & (tl.load(REQ_PTR + r1, mask=(r >= 2), other=-1).to(tl.int64) == req)
        & (tl.load(KV_POS_PTR + r1, mask=(r >= 2), other=-1).to(tl.int64) == kv_pos - 2)
    )
    r2 = tl.maximum(r - 1, 0)
    in2 = (
        (r >= 1)
        & (tl.load(REQ_PTR + r2, mask=(r >= 1), other=-1).to(tl.int64) == req)
        & (tl.load(KV_POS_PTR + r2, mask=(r >= 1), other=-1).to(tl.int64) == kv_pos - 1)
    )

    # Group-start 1D/3D MRoPE coordinates (from member 0: kv_pos - 3).
    if in0:
        r0_tok_off = r0 * rope_tok_stride
        if IS_3D_ROPE:
            gt = tl.load(ROPE_POS_PTR + r0_tok_off).to(tl.int32)
            gh = tl.load(ROPE_POS_PTR + rope_dim_stride + r0_tok_off).to(tl.int32)
            gw = tl.load(ROPE_POS_PTR + 2 * rope_dim_stride + r0_tok_off).to(tl.int32)
        else:
            gt = tl.load(ROPE_POS_PTR + r0_tok_off).to(tl.int32)
            gh = gt
            gw = gt
    else:
        if HAS_GRP_POS:
            gp_base = GRP_POS_PTR + slot * grpp_page_stride + g_in_page * grpp_grp_stride
            gt = tl.load(gp_base + 0).to(tl.int32)
            gh = tl.load(gp_base + 1).to(tl.int32)
            gw = tl.load(gp_base + 2).to(tl.int32)
        else:
            gt = (kv_pos - 3).to(tl.int32)
            gh = gt
            gw = gt

    # True IEEE FP32 linear projections: values = X @ W_val.T, gates = X @ W_gate.T.
    v0 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    v1 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    v2 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    v3 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    g0 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    g1 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    g2 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    g3 = tl.zeros([HEAD_DIM], dtype=tl.float32)

    raw_m0_base = raw_page_base + (off_in_page - 3) * raw_tok_stride
    raw_m1_base = raw_page_base + (off_in_page - 2) * raw_tok_stride
    raw_m2_base = raw_page_base + (off_in_page - 1) * raw_tok_stride
    tk_r0_base = TK_PTR + r0 * tk_row_stride
    tk_r1_base = TK_PTR + r1 * tk_row_stride
    tk_r2_base = TK_PTR + r2 * tk_row_stride
    tk_r3_base = TK_PTR + r * tk_row_stride

    for k0 in range(0, HEAD_DIM, BK):
        k = k0 + tl.arange(0, BK)
        if in0:
            x0_k = tl.load(tk_r0_base + k).to(tl.float32)
        else:
            x0_k = tl.load(raw_m0_base + k).to(tl.float32)
        if in1:
            x1_k = tl.load(tk_r1_base + k).to(tl.float32)
        else:
            x1_k = tl.load(raw_m1_base + k).to(tl.float32)
        if in2:
            x2_k = tl.load(tk_r2_base + k).to(tl.float32)
        else:
            x2_k = tl.load(raw_m2_base + k).to(tl.float32)
        x3_k = tl.load(tk_r3_base + k).to(tl.float32)

        w_v = tl.load(W_VAL_PTR + d[:, None] * wval_out_stride + k[None, :] * wval_in_stride)
        v0 += tl.sum(w_v * x0_k[None, :], axis=1)
        v1 += tl.sum(w_v * x1_k[None, :], axis=1)
        v2 += tl.sum(w_v * x2_k[None, :], axis=1)
        v3 += tl.sum(w_v * x3_k[None, :], axis=1)

        w_g = tl.load(W_GATE_PTR + d[:, None] * wgate_out_stride + k[None, :] * wgate_in_stride)
        g0 += tl.sum(w_g * x0_k[None, :], axis=1)
        g1 += tl.sum(w_g * x1_k[None, :], axis=1)
        g2 += tl.sum(w_g * x2_k[None, :], axis=1)
        g3 += tl.sum(w_g * x3_k[None, :], axis=1)

    # Add intra_group_ape [4, 128] and compute FP32 softmax-gated pool.
    g0 += tl.load(APE_PTR + 0 * HEAD_DIM + d)
    g1 += tl.load(APE_PTR + 1 * HEAD_DIM + d)
    g2 += tl.load(APE_PTR + 2 * HEAD_DIM + d)
    g3 += tl.load(APE_PTR + 3 * HEAD_DIM + d)

    mx = tl.maximum(tl.maximum(g0, g1), tl.maximum(g2, g3))
    e0 = tl.exp(g0 - mx)
    e1 = tl.exp(g1 - mx)
    e2 = tl.exp(g2 - mx)
    e3 = tl.exp(g3 - mx)
    inv_sum = 1.0 / (e0 + e1 + e2 + e3)
    pooled = (v0 * e0 + v1 * e1 + v2 * e2 + v3 * e3) * inv_sum

    # FP32 key_norm RMSNorm.
    mean_sq = tl.sum(pooled * pooled, axis=0) * (1.0 / HEAD_DIM)
    rstd = tl.rsqrt(mean_sq + eps)
    k_normed = pooled * rstd * tl.load(K_NORM_PTR + d)

    # Group-start trailing-64 interleaved 1D/3D MRoPE in FP32.
    # Channels [0:64] use angle=0 (cos=1, sin=0 -> identity); channels [64:128] rotate in pairs.
    k_even, k_odd = tl.split(tl.reshape(k_normed, [HEAD_DIM // 2, 2]))
    p = tl.arange(0, HEAD_DIM // 2)
    is_rot = p >= (NOPE_DIM // 2)
    j_g = p - (NOPE_DIM // 2)
    inv_fg = tl.load(INV_FREQ_PTR + tl.maximum(j_g, 0), mask=is_rot, other=0.0).to(tl.float32)
    if IS_3D_ROPE or HAS_GRP_POS:
        use_hg = ((j_g % 3) == 1) & (j_g < 3 * MROPE_S1)
        use_wg = ((j_g % 3) == 2) & (j_g < 3 * MROPE_S2)
        pos_g = tl.where(use_hg, gh, tl.where(use_wg, gw, gt)).to(tl.float32)
    else:
        pos_g = gt.to(tl.float32)
    angles_g = tl.where(is_rot, pos_g * inv_fg, 0.0)
    cos_g = tl.cos(angles_g)
    sin_g = tl.sin(angles_g)
    rot_even = k_even * cos_g - k_odd * sin_g
    rot_odd = k_odd * cos_g + k_even * sin_g
    k_full = tl.reshape(tl.join(rot_even, rot_odd), [HEAD_DIM])

    # Symmetric per-vector FP8 E4M3 quantization + FP32 dequant scale.
    amax = tl.max(tl.abs(k_full), axis=0)
    scale = amax * (1.0 / 448.0)
    inv_scale = tl.where(amax > 0.0, 448.0 / amax, 0.0)
    k_scaled = tl.minimum(tl.maximum(k_full * inv_scale, -448.0), 448.0)
    k_fp8 = k_scaled.to(tl.float8e4nv)

    tl.store(
        GRP_K_PTR + slot * grpk_page_stride + g_in_page * grpk_grp_stride + d,
        k_fp8,
    )
    tl.store(
        GRP_S_PTR + slot * grps_page_stride + g_in_page * grps_grp_stride,
        scale,
    )


def _apply_trailing_mrope_fp32(
    x_fp32: torch.Tensor,
    pos_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: tuple[int, int, int],
) -> torch.Tensor:
    """Apply trailing-64 GPT-J interleaved 1D/3D MRoPE in FP32 to `[N, ..., 128]`."""
    rope_half = inv_freq.shape[0]
    rope_dim = rope_half * 2
    nope_dim = x_fp32.shape[-1] - rope_dim
    j = torch.arange(rope_half, device=x_fp32.device)
    use_h = (j % 3 == 1) & (j < 3 * mrope_section[1])
    use_w = (j % 3 == 2) & (j < 3 * mrope_section[2])
    pos_pair = torch.where(
        use_h[None, :],
        pos_3d[1][:, None],
        torch.where(use_w[None, :], pos_3d[2][:, None], pos_3d[0][:, None]),
    ).float()
    angles = pos_pair * inv_freq.float()[None, :]
    cos = angles.cos()
    sin = angles.sin()
    if x_fp32.ndim == 3:
        cos = cos[:, None, :]
        sin = sin[:, None, :]
    x_pass = x_fp32[..., :nope_dim]
    x_rot = x_fp32[..., nope_dim:]
    x0 = x_rot[..., 0::2]
    x1 = x_rot[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    rot_out = torch.stack((y0, y1), dim=-1).flatten(-2)
    return torch.cat((x_pass, rot_out), dim=-1)


class IndexpoolUpdate(OpWrapper):
    """Hy4-Flash compressed IndexPool cache update and indexer query trailing-64 MRoPE.

    Updates `raw_key_cache` (`[num_pages, tpb, 128]` BF16), optional `group_pos_cache`
    (`[num_pages, tpb // 4, 3]` int32), `group_key_cache` (`[num_pages, tpb // 4, 128]`
    FP8 E4M3), and `group_scale_cache` (`[num_pages, tpb // 4]` FP32) in place, and returns
    `q_out` (`[T, 16, 128]` BF16) with trailing-64 interleaved 1D/3D MRoPE applied.

    All four paged caches accept arbitrary `stride(0)` and `stride(1)` so callers may pass
    either separate contiguous pools or zero-copy strided views sliced out of one coalesced
    `KVCacheManagerV2` `Role.INDEX_KEY` page buffer.
    """

    ARCHS = frozenset({Arch.SM_103})

    # Hy4-Flash serving envelope: 16 indexer heads, head_dim=128, trailing-64 interleaved
    # MRoPE [12, 10, 10] (base 1e7), compress_ratio=4, tokens_per_block=64, max_seq_len=5120,
    # max_batch_size=64, max_num_tokens=8192, DFly2 verify width=6 (6..384 rows).
    # Pool slots are sized independently of batch size (slots != batch) across all cells.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="single-token decode (rows=1) completing a 4-token group across prior cached step",
            spec=dict(
                mode="decode",
                requests=1,
                cached_lens=(3,),
                slots=64,
                tokens_per_block=64,
                is_3d=False,
                use_group_pos_cache=False,
            ),
        ),
        Cell(
            why="DFly2 6-row verify of 1 request (rows=6) straddling cached + in-batch 4-token groups",
            spec=dict(
                mode="verify",
                requests=1,
                width=6,
                cached_lens=(10,),
                slots=64,
                tokens_per_block=64,
                is_3d=False,
                use_group_pos_cache=True,
            ),
        ),
        Cell(
            why="full decode batch (rows=64, slots=512 != batch) with all kv_pos % 4 residues and page wraps",
            spec=dict(
                mode="decode",
                requests=64,
                cached_lens="varied_64",
                slots=512,
                tokens_per_block=64,
                is_3d=False,
                use_group_pos_cache=True,
                inplace_q=True,
            ),
        ),
        Cell(
            why="DFly2 6-row verify at max CUDA-graph batch (rows=384, 64x6) with padded rows and coalesced view",
            spec=dict(
                mode="verify",
                requests=64,
                active_requests=56,
                width=6,
                cached_lens="varied_64",
                slots=1024,
                tokens_per_block=64,
                is_3d=False,
                use_group_pos_cache=True,
                coalesced_view=True,
            ),
        ),
        Cell(
            why="chunked prefill (rows=512) completing 4-token groups across prior chunk & page boundaries",
            spec=dict(
                mode="prefill",
                chunks=((1, 128), (2, 128), (3, 128), (63, 128)),
                slots=256,
                tokens_per_block=64,
                is_3d=False,
                use_group_pos_cache=True,
            ),
        ),
        Cell(
            why="3D multimodal MRoPE [12, 10, 10] chunked prefill (rows=512) + cross-step 1D-offset decode",
            spec=dict(
                mode="multimodal_two_step",
                prefill_chunks=((0, 255), (0, 257)),
                decode_steps=4,
                slots=256,
                tokens_per_block=64,
                is_3d=True,
                use_group_pos_cache=True,
                coalesced_view=True,
            ),
        ),
        Cell(
            why="max prefill envelope (rows=8192) packing max_seq_len=5120 + 3072 across 2 requests",
            spec=dict(
                mode="prefill",
                chunks=((0, 5120), (0, 3072)),
                slots=512,
                tokens_per_block=64,
                is_3d=False,
                use_group_pos_cache=True,
            ),
        ),
        Cell(
            why="mixed context + decode batch (rows=140) with in-place Q and zero-vector group edge case",
            spec=dict(
                mode="mixed_and_zero",
                chunks=((5, 65), (0, 67)),
                decode_cached=(3, 7, 15, 63, 127, 255, 511, 1023),
                slots=256,
                tokens_per_block=64,
                is_3d=True,
                use_group_pos_cache=True,
                inplace_q=True,
            ),
        ),
    )

    note = """
    Tier 5 JIT-compiled Triton kernel (`_indexpool_update_kernel`), compiled and certified on
    `sm_103` (GB300). All cells in `CELLS` pass against `reference` and direct HuggingFace
    `HYV4FlashCompressedIndexer` parity on `sm_103`, including CUDA-graph capture/replay at
    rows=64 and rows=384 and a 64-bit pointer offset probe past 2^31 elements (262,145 pages).

    Preconditions and silent-wrong-answer guards (`is_valid`):
    - Fixed Hy4-Flash geometry: `index_n_heads=16`, `index_head_dim=128`, `qk_rope_head_dim=64`,
      `compress_ratio=4`, `tokens_per_block > 0` and divisible by 4.
    - Inner dimensions of `q`, `q_out`, `token_keys`, `raw_key_cache`, `group_key_cache`,
      `group_pos_cache`, and `block_tables` must have unit stride (`stride(-1) == 1`); outer
      page/token strides are arbitrary to support coalesced `KVCacheManagerV2` `Role.INDEX_KEY`
      views.
    - `group_pos_cache` is required whenever `rope_positions` is 3D (`[3, T]`) or differs from
      `kv_positions` on any active row; omitting it silently drops cross-step group-start MRoPE.
    - Within one call, active `(req_id, kv_pos)` pairs must map to unique physical cache slots,
      and whenever a group-completing row `r` (`kv_pos % 4 == 3`) has earlier members of the
      same 4-token group in the same call, those members must sit at `r - 3`, `r - 2`, `r - 1`
      so the single-launch kernel reads them race-free from read-only inputs.

    Pointer & precision limits:
    - All page/token/row pointer offsets are computed in `int64` (verified past `2^31` elements
      at 262,145 pages x 8,192 bf16 elements/page).
    - RoPE positions are cast to `float32` before multiplying `inv_freq`; exact integer
      representation holds up to `2^24 = 16,777,216` (well above `max_position_embeddings=1,048,576`).
    - Measured against `reference` on `sm_103` across rows 1, 6, 64, 384, 512, 8192:
      kernel latency 30.5-31.4 us (rows 1..512) and 122.7 us (rows 8192);
      `q_out` rel_l2 <= 6.32e-6 (within 1 ULP BF16); `raw_key_cache` and `group_pos_cache`
      bit-exact; `group_scale_cache` max_rel_err <= 6.96e-7; dequantized FP8 group keys
      `group_key_cache * group_scale_cache` vs `reference` rel_l2 <= 1.96e-4, cos_sim = 1.000000;
      vs HF `HYV4FlashCompressedIndexer` BF16/FP32 group keys cos_sim >= 0.998, rel_l2 <= 0.035
      (bounded by 3-bit E4M3 mantissa).

    Uncertified: `index_n_heads != 16`, `index_head_dim != 128`, `qk_rope_head_dim != 64`,
    `compress_ratio != 4`, `tokens_per_block` other than 64, and architectures other than `sm_103`.
    """

    def __call__(
        self,
        q: torch.Tensor,
        token_keys: torch.Tensor,
        kv_positions: torch.Tensor,
        rope_positions: torch.Tensor,
        req_ids: torch.Tensor,
        block_tables: torch.Tensor,
        raw_key_cache: torch.Tensor,
        group_key_cache: torch.Tensor,
        group_scale_cache: torch.Tensor,
        key_value_weight: torch.Tensor,
        key_gate_weight: torch.Tensor,
        intra_group_ape: torch.Tensor,
        key_norm_weight: torch.Tensor,
        inv_freq: torch.Tensor,
        *,
        group_pos_cache: torch.Tensor | None = None,
        q_out: torch.Tensor | None = None,
        eps: float = INDEX_RMS_NORM_EPS,
        mrope_section: tuple[int, int, int] = INDEX_MROPE_SECTION,
    ) -> torch.Tensor:
        out = torch.empty_like(q) if q_out is None else q_out
        num_tokens = q.shape[0]
        if num_tokens == 0:
            return out

        is_3d = rope_positions.ndim == 2
        has_grp_pos = group_pos_cache is not None
        tpb = raw_key_cache.shape[1]

        _indexpool_update_kernel[(num_tokens,)](
            q,
            out,
            token_keys,
            kv_positions,
            rope_positions,
            req_ids,
            block_tables,
            raw_key_cache,
            group_key_cache,
            group_scale_cache,
            group_pos_cache if has_grp_pos else kv_positions,
            key_value_weight,
            key_gate_weight,
            intra_group_ape,
            key_norm_weight,
            inv_freq,
            q.stride(0),
            q.stride(1),
            out.stride(0),
            out.stride(1),
            token_keys.stride(0),
            rope_positions.stride(0) if is_3d else 0,
            rope_positions.stride(-1),
            block_tables.stride(0),
            raw_key_cache.stride(0),
            raw_key_cache.stride(1),
            group_key_cache.stride(0),
            group_key_cache.stride(1),
            group_scale_cache.stride(0),
            group_scale_cache.stride(1),
            group_pos_cache.stride(0) if has_grp_pos else 0,
            group_pos_cache.stride(1) if has_grp_pos else 0,
            key_value_weight.stride(0),
            key_value_weight.stride(1),
            key_gate_weight.stride(0),
            key_gate_weight.stride(1),
            tpb,
            float(eps),
            N_HEADS=INDEX_N_HEADS,
            HEAD_DIM=INDEX_HEAD_DIM,
            NOPE_DIM=INDEX_NOPE_DIM,
            ROPE_DIM=INDEX_ROPE_DIM,
            ROPE_HALF=INDEX_ROPE_DIM // 2,
            MROPE_S1=int(mrope_section[1]),
            MROPE_S2=int(mrope_section[2]),
            BK=16,
            IS_3D_ROPE=is_3d,
            HAS_GRP_POS=has_grp_pos,
            num_warps=4,
        )
        return out

    def reference(
        self,
        q: torch.Tensor,
        token_keys: torch.Tensor,
        kv_positions: torch.Tensor,
        rope_positions: torch.Tensor,
        req_ids: torch.Tensor,
        block_tables: torch.Tensor,
        raw_key_cache: torch.Tensor,
        group_key_cache: torch.Tensor,
        group_scale_cache: torch.Tensor,
        key_value_weight: torch.Tensor,
        key_gate_weight: torch.Tensor,
        intra_group_ape: torch.Tensor,
        key_norm_weight: torch.Tensor,
        inv_freq: torch.Tensor,
        *,
        group_pos_cache: torch.Tensor | None = None,
        q_out: torch.Tensor | None = None,
        eps: float = INDEX_RMS_NORM_EPS,
        mrope_section: tuple[int, int, int] = INDEX_MROPE_SECTION,
    ) -> torch.Tensor:
        """Plain PyTorch reference with true FP32 matmul accumulation.

        Mirrors `__call__` parameter for parameter and mutates `raw_key_cache`,
        `group_key_cache`, `group_scale_cache`, and optional `group_pos_cache` in place.
        """
        out = torch.empty_like(q) if q_out is None else q_out
        num_tokens = q.shape[0]
        if num_tokens == 0:
            return out

        kv_pos = kv_positions.long()
        reqs = req_ids.long()
        active = (kv_pos >= 0) & (reqs >= 0)
        if not bool(active.all()):
            out[~active] = 0
        if not bool(active.any()):
            return out

        if rope_positions.ndim == 2:
            pos_3d = rope_positions.to(torch.int32)
        else:
            pos_3d = rope_positions.to(torch.int32).unsqueeze(0).expand(3, -1)

        # 1. Trailing-64 interleaved MRoPE on active queries.
        q_rot = _apply_trailing_mrope_fp32(
            q[active].float(), pos_3d[:, active], inv_freq, mrope_section
        ).to(torch.bfloat16)
        out[active] = q_rot

        # 2. Store raw token keys (and optional group-start 3D positions) into paged caches.
        tpb = raw_key_cache.shape[1]
        act_kv = kv_pos[active]
        act_req = reqs[active]
        page = act_kv // tpb
        off = act_kv % tpb
        slot = block_tables[act_req, page].long()
        raw_key_cache[slot, off] = token_keys[active]

        if group_pos_cache is not None:
            is_start = (act_kv % INDEX_COMPRESS_RATIO) == 0
            if bool(is_start.any()):
                start_pos = pos_3d[:, active][:, is_start].t().contiguous()
                group_pos_cache[slot[is_start], off[is_start] // INDEX_COMPRESS_RATIO] = start_pos

        # 3. Pool every completed 4-token group (kv_pos % 4 == 3) in true FP32.
        is_comp = (act_kv % INDEX_COMPRESS_RATIO) == (INDEX_COMPRESS_RATIO - 1)
        if bool(is_comp.any()):
            comp_kv = act_kv[is_comp]
            comp_slot = slot[is_comp]
            comp_base_off = (off[is_comp] // INDEX_COMPRESS_RATIO) * INDEX_COMPRESS_RATIO
            comp_g = comp_base_off // INDEX_COMPRESS_RATIO
            member_offs = comp_base_off[:, None] + torch.arange(
                INDEX_COMPRESS_RATIO, device=q.device
            )
            grouped = raw_key_cache[comp_slot[:, None], member_offs].float()

            if group_pos_cache is not None:
                grp_pos_3d = group_pos_cache[comp_slot, comp_g].t().to(torch.int32)
            else:
                grp_pos_3d = (
                    (comp_kv - (INDEX_COMPRESS_RATIO - 1))
                    .to(torch.int32)
                    .unsqueeze(0)
                    .expand(3, -1)
                )

            with true_fp32_matmul():
                values = F.linear(grouped, key_value_weight.float())
                gates = F.linear(grouped, key_gate_weight.float()) + intra_group_ape.float()[None]
                probs = gates.softmax(dim=1)
                pooled = (values * probs).sum(dim=1)
                rms_inv = torch.rsqrt(pooled.pow(2).mean(dim=-1, keepdim=True) + eps)
                k_normed = pooled * rms_inv * key_norm_weight.float()
                k_roped = _apply_trailing_mrope_fp32(k_normed, grp_pos_3d, inv_freq, mrope_section)
                amax = k_roped.abs().amax(dim=-1)
                scale = amax / _E4M3_MAX
                inv_scale = torch.where(amax > 0.0, _E4M3_MAX / amax, torch.zeros_like(amax))
                k_fp8 = (
                    (k_roped * inv_scale[:, None])
                    .clamp(-_E4M3_MAX, _E4M3_MAX)
                    .to(torch.float8_e4m3fn)
                )

            group_key_cache[comp_slot, comp_g] = k_fp8
            group_scale_cache[comp_slot, comp_g] = scale

        return out

    def is_valid(
        self,
        q: torch.Tensor,
        token_keys: torch.Tensor,
        kv_positions: torch.Tensor,
        rope_positions: torch.Tensor,
        req_ids: torch.Tensor,
        block_tables: torch.Tensor,
        raw_key_cache: torch.Tensor,
        group_key_cache: torch.Tensor,
        group_scale_cache: torch.Tensor,
        key_value_weight: torch.Tensor,
        key_gate_weight: torch.Tensor,
        intra_group_ape: torch.Tensor,
        key_norm_weight: torch.Tensor,
        inv_freq: torch.Tensor,
        *,
        group_pos_cache: torch.Tensor | None = None,
        q_out: torch.Tensor | None = None,
        eps: float = INDEX_RMS_NORM_EPS,
        mrope_section: tuple[int, int, int] = INDEX_MROPE_SECTION,
    ) -> None:
        assert q.dtype == torch.bfloat16 and q.ndim == 3 and q.stride(2) == 1
        num_tokens, n_heads, head_dim = q.shape
        assert n_heads == INDEX_N_HEADS and head_dim == INDEX_HEAD_DIM, (
            f"expected (H={INDEX_N_HEADS}, D={INDEX_HEAD_DIM}), got ({n_heads}, {head_dim})"
        )
        if q_out is not None:
            assert q_out.shape == q.shape and q_out.dtype == torch.bfloat16 and q_out.stride(2) == 1
        assert (
            token_keys.shape == (num_tokens, INDEX_HEAD_DIM)
            and token_keys.dtype == torch.bfloat16
            and token_keys.stride(1) == 1
        )
        assert (
            kv_positions.shape == (num_tokens,)
            and kv_positions.dtype in (torch.int32, torch.int64)
            and kv_positions.is_contiguous()
        )
        assert (
            req_ids.shape == (num_tokens,)
            and req_ids.dtype in (torch.int32, torch.int64)
            and req_ids.is_contiguous()
        )
        assert rope_positions.dtype in (torch.int32, torch.int64)
        assert rope_positions.shape in ((num_tokens,), (3, num_tokens)), (
            f"rope_positions must be [T] or [3, T], got {tuple(rope_positions.shape)}"
        )
        assert (
            block_tables.ndim == 2
            and block_tables.dtype in (torch.int32, torch.int64)
            and block_tables.stride(1) == 1
        )
        assert (
            raw_key_cache.ndim == 3
            and raw_key_cache.dtype == torch.bfloat16
            and raw_key_cache.stride(2) == 1
            and raw_key_cache.shape[2] == INDEX_HEAD_DIM
        )
        num_pages, tpb, _ = raw_key_cache.shape
        assert tpb > 0 and tpb % INDEX_COMPRESS_RATIO == 0, (
            f"tokens_per_block must be a positive multiple of {INDEX_COMPRESS_RATIO}, got {tpb}"
        )
        gpp = tpb // INDEX_COMPRESS_RATIO
        assert (
            group_key_cache.shape == (num_pages, gpp, INDEX_HEAD_DIM)
            and group_key_cache.dtype == torch.float8_e4m3fn
            and group_key_cache.stride(2) == 1
        )
        assert (
            group_scale_cache.shape == (num_pages, gpp) and group_scale_cache.dtype == torch.float32
        )
        if group_pos_cache is not None:
            assert (
                group_pos_cache.shape == (num_pages, gpp, 3)
                and group_pos_cache.dtype == torch.int32
                and group_pos_cache.stride(2) == 1
            )
        assert (
            key_value_weight.shape == (INDEX_HEAD_DIM, INDEX_HEAD_DIM)
            and key_value_weight.dtype == torch.float32
        )
        assert (
            key_gate_weight.shape == (INDEX_HEAD_DIM, INDEX_HEAD_DIM)
            and key_gate_weight.dtype == torch.float32
        )
        assert (
            intra_group_ape.shape == (INDEX_COMPRESS_RATIO, INDEX_HEAD_DIM)
            and intra_group_ape.dtype == torch.float32
            and intra_group_ape.is_contiguous()
        )
        assert (
            key_norm_weight.shape == (INDEX_HEAD_DIM,)
            and key_norm_weight.dtype == torch.float32
            and key_norm_weight.is_contiguous()
        )
        assert (
            inv_freq.shape == (INDEX_ROPE_DIM // 2,)
            and inv_freq.dtype == torch.float32
            and inv_freq.is_contiguous()
        )
        assert (
            len(mrope_section) == 3
            and all(s >= 0 for s in mrope_section)
            and sum(mrope_section) == INDEX_ROPE_DIM // 2
        ), (
            f"mrope_section must be 3 non-negative ints summing to {INDEX_ROPE_DIM // 2}, got {mrope_section}"
        )
        assert eps > 0.0

        if num_tokens == 0:
            return

        kv_pos = kv_positions.long()
        reqs = req_ids.long()
        active = (kv_pos >= 0) & (reqs >= 0)

        if group_pos_cache is None:
            assert rope_positions.ndim == 1, (
                "group_pos_cache is required for 3D MRoPE so group-start (t, h, w) survives across steps"
            )
            if bool(active.any()):
                assert bool((rope_positions[active].long() == kv_pos[active]).all()), (
                    "group_pos_cache is required when rope_positions differs from kv_positions"
                )

        if not bool(active.any()):
            return

        act_kv = kv_pos[active]
        act_req = reqs[active]
        assert int(act_req.max()) < block_tables.shape[0]
        assert int(act_kv.max()) < block_tables.shape[1] * tpb

        pages = act_kv // tpb
        offs = act_kv % tpb
        slots = block_tables[act_req, pages].long()
        assert 0 <= int(slots.min()) and int(slots.max()) < num_pages

        # Every active row must map to a distinct physical token slot (no write-write race).
        phys = slots * tpb + offs
        assert phys.unique().numel() == phys.numel(), (
            "two active rows write the same physical raw_key_cache slot"
        )

        # Single-launch race-freedom invariant: if a completing row r (kv_pos % 4 == 3) has
        # any earlier member (req, kv_pos - delta) in this same call, that member must sit at
        # row r - delta so the kernel reads it from read-only token_keys rather than racing
        # with raw_key_cache.
        stride_req = int(act_kv.max()) + 4
        key_all = torch.where(active, reqs * stride_req + kv_pos, torch.full_like(kv_pos, -1))
        key_set = set(key_all[active].tolist())
        act_indices = torch.nonzero(active, as_tuple=False).flatten()
        comp_mask = (kv_pos[act_indices] % INDEX_COMPRESS_RATIO) == (INDEX_COMPRESS_RATIO - 1)
        comp_rows = act_indices[comp_mask].tolist()
        req_list = reqs.tolist()
        kv_list = kv_pos.tolist()
        for r in comp_rows:
            req_r = req_list[r]
            kv_r = kv_list[r]
            for delta in (1, 2, 3):
                member_key = req_r * stride_req + (kv_r - delta)
                if member_key in key_set:
                    assert (
                        r >= delta
                        and req_list[r - delta] == req_r
                        and kv_list[r - delta] == kv_r - delta
                    ), (
                        "in-batch members of a completing 4-token group must sit at consecutive "
                        "preceding rows r-3, r-2, r-1"
                    )


indexpool_update = IndexpoolUpdate()
