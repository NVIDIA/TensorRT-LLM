# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compressed IndexPool MQA group scoring, top-511 selection, 4x expansion, and own-group append.

Single-launch Triton JIT kernel (tier 5) implementing the Hy4-Flash compressed Lightning Indexer
selection stage for the 12 sparse MLA layers:

1. Reads rotated BF16 indexer queries (``[T, 16, 128]`` from ``IndexpoolUpdate``), per-head
   weights (``[T, 16]`` BF16/FP32), and paged FP8 E4M3 group keys + FP32 dequantization scales
   (``group_key_cache [num_pages, tpb // 4, 128]`` and ``group_scale_cache [num_pages, tpb // 4]``,
   both accepting arbitrary ``stride(0)`` and ``stride(1)`` for zero-copy coalesced page views).
2. For each active query row ``r`` at 0-based logical position ``kv_pos`` (``own_group = kv_pos // 4``):
   - Fast path (``own_group <= 511``, i.e. ``kv_pos < 2048``): every causal position ``0 .. kv_pos``
     is selected directly without scoring or sorting, emitting ``kv_pos + 1`` left-aligned physical
     KV slots and trailing ``-1`` padding.
   - Sparse path (``own_group > 511``, i.e. ``kv_pos >= 2048``): scores all ``own_group`` strictly
     earlier complete 4-token groups via BF16xBF16->FP32 tensor-core dots (every FP8 E4M3 value is
     exact in BF16), ReLU, and scaled head-weight summation; maintains exact deterministic top-511
     groups via in-register streaming ``tl.sort`` over packed ``(score, ~group_id)`` 64-bit keys
     (ties broken toward lower group id, matching HuggingFace ``sort(descending=True, stable=True)``
     with zero intermediate score workspace); sorts the 511 winning group ids ascending; expands
     each to 4 physical KV slots via ``KVCacheManagerV2`` page tables; and appends the ``1..4``
     causal own-group tokens (``own_group * 4 .. kv_pos``) immediately after in columns
     ``2044 .. 2044 + (kv_pos % 4)``, padding any remaining trailing columns with ``-1``.
   - Inactive / CUDA-graph padded rows (``kv_pos < 0`` or ``req < 0`` or ``req >= num_seqs``) emit
     all ``-1`` indices and length ``0``.

Output satisfies ``FlashinferSparseMla``'s strict packed-prefix contract: for every active row,
``indices[r, :lengths[r]]`` contains ``lengths[r] = min(own_group, 511) * 4 + (kv_pos % 4) + 1``
valid non-negative physical KV slot ids with no ``-1`` entries inside the active prefix, and ``-1``
only in trailing columns ``lengths[r] .. 2047``.

Origin: adapted from the paged-indexer ``OpWrapper`` pattern in
``models/glm5_next/.../ops/attention/kpool_select.py`` and sibling ``ops/attention/indexpool_update.py``,
matching the math of HuggingFace ``HYV4FlashCompressedIndexer`` (PR #50903) and SGLang's
``FlashIndexPool`` design (PR #51159).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

#: Hy4-Flash compressed indexer selection constants from checkpoint config.json.
INDEX_N_HEADS = 16
INDEX_HEAD_DIM = 128
INDEX_COMPRESS_RATIO = 4
INDEX_GROUP_TOPK = 512
INDEX_PRIOR_GROUPS = INDEX_GROUP_TOPK - 1  # 511 strictly-earlier complete groups
INDEX_CANDIDATE_TOPK = 2048  # 511 * 4 + up to 4 own-group tokens
DEFAULT_WEIGHT_SCALE = (INDEX_N_HEADS**-0.5) * (INDEX_HEAD_DIM**-0.5)


@triton.jit
def _pack_score_id(scores, g_ids, valid, BG: tl.constexpr):
    """Pack ``(FP32 score, int32 group_id)`` into signed ``int64`` whose descending order
    matches exact IEEE FP32 score descending with ties broken toward lower ``group_id``.

    Invalid entries map to ``INT64_MIN`` (``0x80000000_00000000``), strictly below every
    valid FP32 score (including ``-inf``).
    """
    # Canonicalize -0.0 -> +0.0 so -0.0 and +0.0 tie-break strictly by lower group_id.
    s = scores + 0.0
    bits = s.to(tl.uint32, bitcast=True)
    # Non-negative floats (>= +0.0): bits in [0x00000000, 0x7FFFFFFF] -> signed int32 >= 0.
    # Negative floats (< 0.0): bits ^ 0x7FFFFFFF in [0x80000000, 0xFFFFFFFF] -> signed int32 < 0,
    # strictly increasing with float value.
    s_hi_u32 = tl.where((bits & 0x80000000) != 0, bits ^ 0x7FFFFFFF, bits)
    # Lower group_id gets larger low-32 bits (~g_id), winning ties in descending sort.
    lo_u32 = ~g_ids.to(tl.uint32)
    packed_u64 = (s_hi_u32.to(tl.uint64) << 32) | lo_u32.to(tl.uint64)
    packed = packed_u64.to(tl.int64, bitcast=True)
    neg_inf = (tl.full([BG], 1, tl.uint64) << 63).to(tl.int64, bitcast=True)
    return tl.where(valid, packed, neg_inf)


@triton.jit
def _score_tile(
    q_bf16,
    w_scaled,
    idx_bt_row_ptr,
    GRP_K_PTR,
    GRP_S_PTR,
    grpk_page_stride,
    grpk_grp_stride,
    grps_page_stride,
    grps_grp_stride,
    gpp,
    num_cand,
    g_base,
    HEAD_DIM: tl.constexpr,
    BG: tl.constexpr,
):
    """Score ``BG`` consecutive groups starting at ``g_base`` and return packed ``int64[BG]``."""
    neg_inf = (tl.full([BG], 1, tl.uint64) << 63).to(tl.int64, bitcast=True)
    if g_base >= num_cand:
        return neg_inf

    g = g_base + tl.arange(0, BG)
    g64 = g.to(tl.int64)
    valid = g64 < num_cand
    page = g64 // gpp
    g_in_page = g64 - page * gpp
    slot = tl.load(idx_bt_row_ptr + tl.where(valid, page, 0), mask=valid, other=0).to(tl.int64)

    d = tl.arange(0, HEAD_DIM)
    k_ptrs = (
        GRP_K_PTR
        + slot[:, None] * grpk_page_stride
        + g_in_page[:, None] * grpk_grp_stride
        + d[None, :]
    )
    k_fp8 = tl.load(k_ptrs, mask=valid[:, None], other=0.0)
    k_bf16 = k_fp8.to(tl.bfloat16)

    s_ptrs = GRP_S_PTR + slot * grps_page_stride + g_in_page * grps_grp_stride
    k_scale = tl.load(s_ptrs, mask=valid, other=0.0).to(tl.float32)

    dots = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32)  # [16, BG]
    dots = dots * k_scale[None, :]
    scores = tl.sum(tl.maximum(dots, 0.0) * w_scaled[:, None], axis=0)
    return _pack_score_id(scores, g.to(tl.int32), valid, BG)


@triton.jit(
    do_not_specialize=(
        "w_row_stride",
        "w_head_stride",
        "kv_pos_stride",
        "req_stride",
        "idx_bt_stride",
        "kv_bt_stride",
        "grps_page_stride",
        "grps_grp_stride",
        "out_len_stride",
        "num_seqs",
        "tpb",
        "gpp",
        "base_row",
        "rows_per_slot",
        "weight_scale",
    )
)
def _indexpool_select_kernel(
    Q_PTR,
    W_PTR,
    KV_POS_PTR,
    REQ_PTR,
    IDX_BT_PTR,
    KV_BT_PTR,
    GRP_K_PTR,
    GRP_S_PTR,
    OUT_IDX_PTR,
    OUT_LEN_PTR,
    q_row_stride,
    q_head_stride,
    w_row_stride,
    w_head_stride,
    kv_pos_stride,
    req_stride,
    idx_bt_stride,
    kv_bt_stride,
    grpk_page_stride,
    grpk_grp_stride,
    grps_page_stride,
    grps_grp_stride,
    out_idx_stride,
    out_len_stride,
    num_seqs,
    tpb,
    gpp,
    base_row,
    rows_per_slot,
    weight_scale,
    N_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    GROUP_TOPK: tl.constexpr,
    PRIOR_BUDGET: tl.constexpr,
    CANDIDATE_TOPK: tl.constexpr,
    BG: tl.constexpr,
    PAD_BLOCK: tl.constexpr,
):
    """One program per query row ``r``: score strictly-earlier groups, select top-511,
    expand 4x via KV page tables, and append causal own-group tokens packed left-aligned.
    """
    r = tl.program_id(0).to(tl.int64)
    kv_pos = tl.load(KV_POS_PTR + r * kv_pos_stride).to(tl.int64)
    req = tl.load(REQ_PTR + r * req_stride).to(tl.int64)
    num_seqs_i64 = tl.full((), num_seqs, tl.int64)

    out_row_ptr = OUT_IDX_PTR + r * out_idx_stride

    # Inactive / CUDA-graph padded row: emit all -1 and length 0.
    if (kv_pos < 0) | (req < 0) | (req >= num_seqs_i64):
        tl.store(OUT_LEN_PTR + r * out_len_stride, tl.full((), 0, tl.int32))
        neg1 = tl.full([PAD_BLOCK], -1, tl.int32)
        for c0 in range(0, CANDIDATE_TOPK, PAD_BLOCK):
            c = c0 + tl.arange(0, PAD_BLOCK)
            tl.store(out_row_ptr + c.to(tl.int64), neg1, mask=c < CANDIDATE_TOPK)
        return

    tpb_i64 = tl.full((), tpb, tl.int64)
    gpp_i64 = tl.full((), gpp, tl.int64)
    base_row_i64 = tl.full((), base_row, tl.int64)
    rows_per_slot_i64 = tl.full((), rows_per_slot, tl.int64)
    kv_bt_row_ptr = KV_BT_PTR + req * kv_bt_stride

    own_group = kv_pos // COMPRESS_RATIO

    # Fast path: own_group <= PRIOR_BUDGET (kv_pos < 2048). Every causal token 0..kv_pos fits
    # inside the budget, so no scoring or sorting is needed.
    if own_group <= PRIOR_BUDGET:
        out_len = kv_pos + 1
        tl.store(OUT_LEN_PTR + r * out_len_stride, out_len.to(tl.int32))
        for c0 in range(0, CANDIDATE_TOPK, PAD_BLOCK):
            c = c0 + tl.arange(0, PAD_BLOCK)
            c64 = c.to(tl.int64)
            valid = c64 < out_len
            page = c64 // tpb_i64
            off = c64 - page * tpb_i64
            slot = tl.load(kv_bt_row_ptr + tl.where(valid, page, 0), mask=valid, other=-1).to(
                tl.int64
            )
            phys = base_row_i64 + slot * rows_per_slot_i64 + off
            val = tl.where(valid & (slot >= 0), phys, -1).to(tl.int32)
            tl.store(out_row_ptr + c64, val, mask=c < CANDIDATE_TOPK)
        return

    # Sparse path: own_group > PRIOR_BUDGET (num_cand >= GROUP_TOPK = 512).
    # Load Q[r, 0:16, 0:128] (BF16) and scaled head weights W[r, 0:16] (FP32) once.
    h = tl.arange(0, N_HEADS).to(tl.int64)
    d = tl.arange(0, HEAD_DIM).to(tl.int64)
    q_bf16 = tl.load(Q_PTR + r * q_row_stride + h[:, None] * q_head_stride + d[None, :]).to(
        tl.bfloat16
    )
    w_scaled = tl.load(W_PTR + r * w_row_stride + h * w_head_stride).to(tl.float32) * weight_scale

    idx_bt_row_ptr = IDX_BT_PTR + req * idx_bt_stride
    num_cand = own_group

    # Chunk 0 (groups 0..511, 4 tiles of BG=128): all 512 groups are valid since num_cand >= 512.
    t0 = _score_tile(
        q_bf16,
        w_scaled,
        idx_bt_row_ptr,
        GRP_K_PTR,
        GRP_S_PTR,
        grpk_page_stride,
        grpk_grp_stride,
        grps_page_stride,
        grps_grp_stride,
        gpp_i64,
        num_cand,
        0,
        HEAD_DIM,
        BG,
    )
    t1 = _score_tile(
        q_bf16,
        w_scaled,
        idx_bt_row_ptr,
        GRP_K_PTR,
        GRP_S_PTR,
        grpk_page_stride,
        grpk_grp_stride,
        grps_page_stride,
        grps_grp_stride,
        gpp_i64,
        num_cand,
        BG,
        HEAD_DIM,
        BG,
    )
    t2 = _score_tile(
        q_bf16,
        w_scaled,
        idx_bt_row_ptr,
        GRP_K_PTR,
        GRP_S_PTR,
        grpk_page_stride,
        grpk_grp_stride,
        grps_page_stride,
        grps_grp_stride,
        gpp_i64,
        num_cand,
        2 * BG,
        HEAD_DIM,
        BG,
    )
    t3 = _score_tile(
        q_bf16,
        w_scaled,
        idx_bt_row_ptr,
        GRP_K_PTR,
        GRP_S_PTR,
        grpk_page_stride,
        grpk_grp_stride,
        grps_page_stride,
        grps_grp_stride,
        gpp_i64,
        num_cand,
        3 * BG,
        HEAD_DIM,
        BG,
    )
    top_512 = tl.reshape(
        tl.join(
            tl.reshape(tl.join(t0, t1), [2 * BG]),
            tl.reshape(tl.join(t2, t3), [2 * BG]),
        ),
        [GROUP_TOPK],
    )

    if num_cand == GROUP_TOPK:
        # Exactly 512 prior groups: sort once so top_512[0..510] are the top-511 winners.
        top_512 = tl.sort(top_512, descending=True)
    else:
        # Stream remaining chunks of GROUP_TOPK=512 groups, merging 512 + 512 -> top 512.
        for chunk_start in range(GROUP_TOPK, num_cand, GROUP_TOPK):
            c0 = _score_tile(
                q_bf16,
                w_scaled,
                idx_bt_row_ptr,
                GRP_K_PTR,
                GRP_S_PTR,
                grpk_page_stride,
                grpk_grp_stride,
                grps_page_stride,
                grps_grp_stride,
                gpp_i64,
                num_cand,
                chunk_start,
                HEAD_DIM,
                BG,
            )
            c1 = _score_tile(
                q_bf16,
                w_scaled,
                idx_bt_row_ptr,
                GRP_K_PTR,
                GRP_S_PTR,
                grpk_page_stride,
                grpk_grp_stride,
                grps_page_stride,
                grps_grp_stride,
                gpp_i64,
                num_cand,
                chunk_start + BG,
                HEAD_DIM,
                BG,
            )
            c2 = _score_tile(
                q_bf16,
                w_scaled,
                idx_bt_row_ptr,
                GRP_K_PTR,
                GRP_S_PTR,
                grpk_page_stride,
                grpk_grp_stride,
                grps_page_stride,
                grps_grp_stride,
                gpp_i64,
                num_cand,
                chunk_start + 2 * BG,
                HEAD_DIM,
                BG,
            )
            c3 = _score_tile(
                q_bf16,
                w_scaled,
                idx_bt_row_ptr,
                GRP_K_PTR,
                GRP_S_PTR,
                grpk_page_stride,
                grpk_grp_stride,
                grps_page_stride,
                grps_grp_stride,
                gpp_i64,
                num_cand,
                chunk_start + 3 * BG,
                HEAD_DIM,
                BG,
            )
            chunk_512 = tl.reshape(
                tl.join(
                    tl.reshape(tl.join(c0, c1), [2 * BG]),
                    tl.reshape(tl.join(c2, c3), [2 * BG]),
                ),
                [GROUP_TOPK],
            )
            merged = tl.reshape(tl.join(top_512, chunk_512), [2 * GROUP_TOPK])
            sorted_1024 = tl.sort(merged, descending=True)
            top_512, _ = tl.split(tl.trans(tl.reshape(sorted_1024, [2, GROUP_TOPK])))

    # Unpack top-511 prior group ids, sort ascending, and place own_group in slot 511.
    slot_idx = tl.arange(0, GROUP_TOPK)
    sel_g = (~(top_512.to(tl.uint64, bitcast=True) & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    sel_g = tl.where(slot_idx < PRIOR_BUDGET, sel_g, 0x7FFFFFFF)
    sel_g = tl.sort(sel_g, descending=False)
    sel_g = tl.where(slot_idx < PRIOR_BUDGET, sel_g, own_group.to(tl.int32))

    # Expand all 512 groups by COMPRESS_RATIO=4 via KV page tables (all 4 tokens share a page).
    sel_g64 = sel_g.to(tl.int64)
    grp_page = sel_g64 // gpp_i64
    grp_off = (sel_g64 - grp_page * gpp_i64) * COMPRESS_RATIO
    grp_kv_slot = tl.load(kv_bt_row_ptr + grp_page).to(tl.int64)

    m = tl.arange(0, COMPRESS_RATIO).to(tl.int64)
    pos_2d = sel_g64[:, None] * COMPRESS_RATIO + m[None, :]
    valid_2d = (pos_2d <= kv_pos) & (grp_kv_slot[:, None] >= 0)
    phys_2d = (
        base_row_i64 + grp_kv_slot[:, None] * rows_per_slot_i64 + grp_off[:, None] + m[None, :]
    )
    out_2d = tl.where(valid_2d, phys_2d, -1).to(tl.int32)

    col_2d = slot_idx[:, None].to(tl.int64) * COMPRESS_RATIO + m[None, :]
    tl.store(out_row_ptr + col_2d, out_2d)

    out_len = PRIOR_BUDGET * COMPRESS_RATIO + (kv_pos & (COMPRESS_RATIO - 1)) + 1
    tl.store(OUT_LEN_PTR + r * out_len_stride, out_len.to(tl.int32))


class IndexpoolSelect(OpWrapper):
    """Hy4-Flash compressed IndexPool MQA group scoring, top-511 selection, 4x KV slot expansion,
    and causal own-group token append.

    Takes rotated indexer queries ``q`` (``[T, 16, 128]`` BF16), ``head_weights`` (``[T, 16]``
    BF16/FP32), 0-based ``kv_positions`` (``[T]`` int32/int64), ``req_ids`` (``[T]`` int32/int64),
    ``block_tables`` (``[num_seqs, max_blocks]`` int32/int64), ``group_key_cache``
    (``[num_pages, tpb // 4, 128]`` FP8 E4M3), and ``group_scale_cache``
    (``[num_pages, tpb // 4]`` FP32), and returns ``(indices, lengths)``:

    - ``indices``: ``int32 [T, 2048]`` physical KV token slot ids packed left-aligned in columns
      ``0 .. lengths[r] - 1`` with NO ``-1`` inside the active prefix and ``-1`` only in trailing
      columns ``lengths[r] .. 2047`` (all ``-1`` for padded/inactive rows).
    - ``lengths``: ``int32 [T]`` exact active selected count per row
      (``min(kv_pos // 4, 511) * 4 + (kv_pos % 4) + 1`` in ``[1, 2048]`` for active rows, ``0``
      for padded/inactive rows).

    Both ``group_key_cache`` and ``group_scale_cache`` accept arbitrary ``stride(0)`` and
    ``stride(1)`` so callers may pass zero-copy strided views sliced out of a coalesced
    ``KVCacheManagerV2`` ``Role.INDEX_KEY`` page buffer (matching ``IndexpoolUpdate``). Optional
    ``kv_block_tables``, ``base_row``, and ``rows_per_slot`` support separate or coalesced MLA
    KV pools, and optional ``out_indices`` / ``out_lengths`` support CUDA-graph static buffers.
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode B=1 short context (pos=19 < 2048 fast path), slots!=batch",
            spec=dict(
                mode="decode",
                positions=(19,),
                slots=64,
                tokens_per_block=64,
                w_dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="decode B=1 max_seq_len=5120 (pos=5119, 1279 prior groups), slots!=batch",
            spec=dict(
                mode="decode",
                positions=(5119,),
                slots=128,
                tokens_per_block=64,
                w_dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="exact 2047..2051 boundary across all pos%4 residues and exact-512 sort",
            spec=dict(
                mode="decode",
                positions=(0, 3, 4, 2047, 2048, 2049, 2050, 2051, 2052),
                slots=512,
                tokens_per_block=64,
                w_dtype=torch.float32,
            ),
        ),
        Cell(
            why="DFly2 6-row verify B=1 (rows=6) straddling 2047|2048 and 5114..5119",
            spec=dict(
                mode="verify",
                requests=2,
                width=6,
                cached_lens=(2046, 5114),
                slots=256,
                tokens_per_block=64,
                w_dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="full decode CUDA-graph batch (rows=64) with pads, coalesced index view & prealloc",
            spec=dict(
                mode="decode_batch_64",
                requests=64,
                active_requests=56,
                slots=4096,
                tokens_per_block=64,
                w_dtype=torch.bfloat16,
                coalesced_index=True,
                prealloc=True,
            ),
        ),
        Cell(
            why="DFly2 6-row verify max CUDA-graph batch (rows=384, 64x6), coalesced KV + separate BT",
            spec=dict(
                mode="verify",
                requests=64,
                active_requests=56,
                width=6,
                cached_lens="varied_64",
                slots=4096,
                tokens_per_block=64,
                w_dtype=torch.float32,
                coalesced_index=True,
                separate_kv_bt=True,
                coalesced_kv_layers=4,
            ),
        ),
        Cell(
            why="chunked prefill (rows=512) straddling 2048 and reaching max_seq_len=5120",
            spec=dict(
                mode="prefill",
                chunks=((0, 128), (1984, 128), (3072, 128), (4992, 128)),
                slots=512,
                tokens_per_block=64,
                w_dtype=torch.bfloat16,
                coalesced_index=True,
            ),
        ),
        Cell(
            why="max prefill envelope (rows=8192 = 5120 + 3072 across 2 requests)",
            spec=dict(
                mode="prefill",
                chunks=((0, 5120), (0, 3072)),
                slots=256,
                tokens_per_block=64,
                w_dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="long context (16384 tokens, 4096 groups) + heavy score ties & negative head weights",
            spec=dict(
                mode="ties_and_long",
                positions=(4095, 8195, 16383),
                slots=1024,
                tokens_per_block=64,
                w_dtype=torch.float32,
            ),
        ),
        Cell(
            why="mixed prefill+decode (rows=140) with non-unit group_scale_cache stride(1) and zero scales",
            spec=dict(
                mode="mixed_strided_scale",
                chunks=((2045, 65), (3000, 67)),
                decode_pos=(0, 3, 2047, 2048, 2051, 3500, 4096, 5119),
                slots=512,
                tokens_per_block=64,
                w_dtype=torch.bfloat16,
            ),
        ),
    )

    note = """
    Tier 5 single-launch JIT-compiled Triton kernel (``_indexpool_select_kernel``), compiled and
    certified on ``sm_103`` (NVIDIA GB300). All 10 cells in ``CELLS`` pass against ``reference``,
    direct HuggingFace ``HYV4FlashCompressedIndexer`` parity (5120-token exact dequant + chained
    ``IndexpoolUpdate -> IndexpoolSelect``), end-to-end ``FlashinferSparseMla`` chaining (BF16 and
    FP8 KV caches), negative controls, CUDA-graph capture/replay (rows=64 and rows=384), ``is_valid``
    silent-failure guards, and a 64-bit pointer offset probe past ``2^31`` FP8 elements
    (``1,048,577`` pages).

    Preconditions and silent-wrong-answer guards (``is_valid``):
    - Fixed Hy4-Flash geometry: ``index_n_heads=16``, ``index_head_dim=128``, ``compress_ratio=4``,
      ``group_topk=512`` (511 strictly-earlier complete groups + own group), ``candidate_topk=2048``.
    - ``q`` must be BF16 ``[T, 16, 128]`` with ``stride(2) == 1`` (passing FP32 silently truncates
      to BF16). ``head_weights`` may be BF16 or FP32 ``[T, 16]`` with arbitrary strides.
    - ``group_key_cache`` (``[P, tpb // 4, 128]`` FP8 E4M3, ``stride(2) == 1``) and
      ``group_scale_cache`` (``[P, tpb // 4]`` FP32) accept arbitrary ``stride(0)`` and ``stride(1)``
      to support zero-copy coalesced ``KVCacheManagerV2`` ``Role.INDEX_KEY`` page views.
    - Active rows must have ``kv_pos < kv_block_tables.shape[1] * tpb`` and all referenced pages
      mapped (``>= 0``); unmapped negative pages would place ``-1`` inside the active prefix
      ``indices[r, :lengths[r]]``, violating ``FlashinferSparseMla``'s strict packed-prefix contract.
    - Inactive/padded CUDA-graph rows (``kv_pos < 0`` or ``req < 0`` or ``req >= num_seqs``) emit
      all ``-1`` indices and ``lengths[r] = 0``.

    Index boundaries, numerics, and measured SM_103 latency:
    - All cache/table pointer offsets run in ``int64`` (verified past ``2^31`` FP8 elements at
      ``1,048,577`` pages x ``2,048`` bytes/page). Output physical KV slots are ``int32``, so
      ``base_row + max_kv_slot * rows_per_slot + (tpb - 1) < 2^31`` is enforced by ``is_valid``.
    - Every finite FP8 E4M3 group key converts losslessly to BF16, and BF16xBF16->FP32 tensor-core
      dots are exact per product; only FP32 summation order may differ at sub-1e-4 near-ties on the
      511th threshold. Fast-path rows (``kv_pos < 2048``), lengths, own-group suffixes, and exact
      discrete/tied score cells (including negative scores and zero scales) are bit-for-bit identical
      to IEEE FP32 ``reference``.
    - Measured SM_103 (GB300) single-launch latency: ``6.0 us`` (decode B=1, pos=511 fast path),
      ``76.2 us`` (decode B=1, pos=5119), ``74.2 us`` (DFly2 verify rows=6, pos=5114..5119),
      ``67.6 us`` (decode B=64, pos=5119), ``163.5 us`` (DFly2 verify rows=384, pos=5114..5119),
      ``192.6 us`` (chunked prefill rows=512 at 4608..5119), ``784.8 us`` (max prefill envelope
      rows=8192 = 5120 + 3072), ``181.9 us`` (decode B=64 at 16384 tokens / 4096 groups).

    Uncertified: ``index_n_heads != 16``, ``index_head_dim != 128``, ``compress_ratio != 4``,
    ``group_topk != 512``, ``candidate_topk != 2048``, ``tokens_per_block != 64``, ``rows > 8192``,
    ``seq_len > 16384``, and GPU architectures other than ``sm_103``.
    """

    def __call__(
        self,
        q: torch.Tensor,
        head_weights: torch.Tensor,
        kv_positions: torch.Tensor,
        req_ids: torch.Tensor,
        block_tables: torch.Tensor,
        group_key_cache: torch.Tensor,
        group_scale_cache: torch.Tensor,
        *,
        kv_block_tables: torch.Tensor | None = None,
        tokens_per_block: int | None = None,
        weight_scale: float = DEFAULT_WEIGHT_SCALE,
        group_topk: int = INDEX_GROUP_TOPK,
        candidate_topk: int = INDEX_CANDIDATE_TOPK,
        base_row: int = 0,
        rows_per_slot: int | None = None,
        out_indices: torch.Tensor | None = None,
        out_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = q.shape[0]
        indices = (
            torch.empty((num_tokens, candidate_topk), dtype=torch.int32, device=q.device)
            if out_indices is None
            else out_indices
        )
        lengths = (
            torch.empty((num_tokens,), dtype=torch.int32, device=q.device)
            if out_lengths is None
            else out_lengths
        )
        if num_tokens == 0:
            return indices, lengths

        gpp = group_key_cache.shape[1]
        tpb = gpp * INDEX_COMPRESS_RATIO if tokens_per_block is None else tokens_per_block
        rps = tpb if rows_per_slot is None else rows_per_slot
        kv_bt = block_tables if kv_block_tables is None else kv_block_tables

        with torch.cuda.device(q.device):
            _indexpool_select_kernel[(num_tokens,)](
                q,
                head_weights,
                kv_positions,
                req_ids,
                block_tables,
                kv_bt,
                group_key_cache,
                group_scale_cache,
                indices,
                lengths,
                q.stride(0),
                q.stride(1),
                head_weights.stride(0),
                head_weights.stride(1),
                kv_positions.stride(0),
                req_ids.stride(0),
                block_tables.stride(0),
                kv_bt.stride(0),
                group_key_cache.stride(0),
                group_key_cache.stride(1),
                group_scale_cache.stride(0),
                group_scale_cache.stride(1),
                indices.stride(0),
                lengths.stride(0),
                block_tables.shape[0],
                tpb,
                gpp,
                base_row,
                rps,
                float(weight_scale),
                N_HEADS=INDEX_N_HEADS,
                HEAD_DIM=INDEX_HEAD_DIM,
                COMPRESS_RATIO=INDEX_COMPRESS_RATIO,
                GROUP_TOPK=group_topk,
                PRIOR_BUDGET=group_topk - 1,
                CANDIDATE_TOPK=candidate_topk,
                BG=128,
                PAD_BLOCK=256,
                num_warps=8,
            )
        return indices, lengths

    def reference(
        self,
        q: torch.Tensor,
        head_weights: torch.Tensor,
        kv_positions: torch.Tensor,
        req_ids: torch.Tensor,
        block_tables: torch.Tensor,
        group_key_cache: torch.Tensor,
        group_scale_cache: torch.Tensor,
        *,
        kv_block_tables: torch.Tensor | None = None,
        tokens_per_block: int | None = None,
        weight_scale: float = DEFAULT_WEIGHT_SCALE,
        group_topk: int = INDEX_GROUP_TOPK,
        candidate_topk: int = INDEX_CANDIDATE_TOPK,
        base_row: int = 0,
        rows_per_slot: int | None = None,
        out_indices: torch.Tensor | None = None,
        out_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact IEEE FP32 plain-PyTorch reference mirroring ``__call__``.

        ``out_indices`` and ``out_lengths`` are respected when provided (written in place) and
        fresh tensors are allocated otherwise. Uses ``true_fp32_matmul`` and stable descending
        sort so ties break deterministically toward lower group id, then emits selected prior
        groups in ascending order followed by causal own-group tokens packed left-aligned.
        """
        device = q.device
        num_tokens = q.shape[0]
        indices = (
            torch.full((num_tokens, candidate_topk), -1, dtype=torch.int32, device=device)
            if out_indices is None
            else out_indices.fill_(-1)
        )
        lengths = (
            torch.zeros((num_tokens,), dtype=torch.int32, device=device)
            if out_lengths is None
            else out_lengths.zero_()
        )
        if num_tokens == 0:
            return indices, lengths

        gpp = group_key_cache.shape[1]
        tpb = gpp * INDEX_COMPRESS_RATIO if tokens_per_block is None else tokens_per_block
        rps = tpb if rows_per_slot is None else rows_per_slot
        kv_bt = block_tables if kv_block_tables is None else kv_block_tables
        num_seqs = block_tables.shape[0]
        prior_budget = group_topk - 1

        kv_pos_all = kv_positions.long()
        req_all = req_ids.long()
        active_mask = (kv_pos_all >= 0) & (req_all >= 0) & (req_all < num_seqs)
        if not bool(active_mask.any()):
            return indices, lengths

        # Materialize contiguous copies of group keys/scales for indexed gather in PyTorch.
        # Cast FP8 via uint8 view if needed; float() works directly on E4M3.
        grp_k_f = group_key_cache.float()
        grp_s_f = group_scale_cache.float()
        m_offsets = torch.arange(INDEX_COMPRESS_RATIO, dtype=torch.int64, device=device)

        # Fast-path rows: own_group <= prior_budget (kv_pos < candidate_topk).
        own_groups_all = kv_pos_all // INDEX_COMPRESS_RATIO
        fast_rows = torch.nonzero(
            active_mask & (own_groups_all <= prior_budget), as_tuple=False
        ).flatten()
        if fast_rows.numel() > 0:
            for chunk in fast_rows.split(256):
                pos_c = kv_pos_all[chunk]
                req_c = req_all[chunk]
                lens_c = pos_c + 1
                lengths[chunk] = lens_c.to(torch.int32)
                cols = torch.arange(candidate_topk, dtype=torch.int64, device=device)
                valid = cols[None, :] < lens_c[:, None]
                pages = cols // tpb
                offs = cols - pages * tpb
                safe_pages = pages.clamp(max=kv_bt.shape[1] - 1)
                slots = kv_bt[req_c[:, None], safe_pages[None, :]].long()
                phys = base_row + slots * rps + offs[None, :]
                vals = torch.where(valid & (slots >= 0), phys, -1).to(torch.int32)
                indices[chunk] = vals

        # Sparse-path rows: own_group > prior_budget (need scoring & top-511 selection).
        sparse_rows = torch.nonzero(
            active_mask & (own_groups_all > prior_budget), as_tuple=False
        ).flatten()
        if sparse_rows.numel() > 0:
            # Group by request so each request's group keys are gathered once per request!
            unique_reqs = req_all[sparse_rows].unique()
            for req_t in unique_reqs.tolist():
                rows_req = sparse_rows[req_all[sparse_rows] == req_t]
                max_cand = int(own_groups_all[rows_req].max().item())
                g_all = torch.arange(max_cand, dtype=torch.int64, device=device)
                g_pages = g_all // gpp
                g_offs = g_all - g_pages * gpp
                idx_slots = block_tables[req_t, g_pages].long()
                # Dequantized group keys [max_cand, 128] in FP32.
                k_req = grp_k_f[idx_slots, g_offs] * grp_s_f[idx_slots, g_offs][:, None]

                for r_chunk in rows_req.split(128):
                    q_c = q[r_chunk].float()  # [C, 16, 128]
                    w_c = head_weights[r_chunk].float() * float(weight_scale)  # [C, 16]
                    own_c = own_groups_all[r_chunk]  # [C]
                    pos_c = kv_pos_all[r_chunk]  # [C]
                    with true_fp32_matmul():
                        dots = torch.einsum("chd,gd->chg", q_c, k_req)
                    scores = (F.relu(dots) * w_c[:, :, None]).sum(dim=1)  # [C, max_cand]
                    # Canonicalize -0.0 -> +0.0 and mask g >= own_group to -inf.
                    scores = scores + 0.0
                    scores = scores.masked_fill(g_all[None, :] >= own_c[:, None], float("-inf"))
                    # Stable descending sort breaks ties toward lower group_id.
                    top_g = scores.sort(dim=-1, descending=True, stable=True).indices[
                        :, :prior_budget
                    ]
                    top_g = top_g.sort(dim=-1).values  # ascending prior group ids [C, 511]
                    sel_g = torch.cat((top_g, own_c[:, None]), dim=-1)  # [C, 512]

                    sel_pages = sel_g // gpp
                    sel_offs = (sel_g - sel_pages * gpp) * INDEX_COMPRESS_RATIO
                    kv_slots = kv_bt[req_t, sel_pages].long()  # [C, 512]

                    pos_3d = sel_g[:, :, None] * INDEX_COMPRESS_RATIO + m_offsets[None, None, :]
                    valid_3d = (pos_3d <= pos_c[:, None, None]) & (kv_slots[:, :, None] >= 0)
                    phys_3d = (
                        base_row
                        + kv_slots[:, :, None] * rps
                        + sel_offs[:, :, None]
                        + m_offsets[None, None, :]
                    )
                    out_c = (
                        torch.where(valid_3d, phys_3d, -1)
                        .reshape(-1, candidate_topk)
                        .to(torch.int32)
                    )
                    indices[r_chunk] = out_c
                    lengths[r_chunk] = (
                        prior_budget * INDEX_COMPRESS_RATIO + (pos_c % INDEX_COMPRESS_RATIO) + 1
                    ).to(torch.int32)

        return indices, lengths

    def is_valid(
        self,
        q: torch.Tensor,
        head_weights: torch.Tensor,
        kv_positions: torch.Tensor,
        req_ids: torch.Tensor,
        block_tables: torch.Tensor,
        group_key_cache: torch.Tensor,
        group_scale_cache: torch.Tensor,
        *,
        kv_block_tables: torch.Tensor | None = None,
        tokens_per_block: int | None = None,
        weight_scale: float = DEFAULT_WEIGHT_SCALE,
        group_topk: int = INDEX_GROUP_TOPK,
        candidate_topk: int = INDEX_CANDIDATE_TOPK,
        base_row: int = 0,
        rows_per_slot: int | None = None,
        out_indices: torch.Tensor | None = None,
        out_lengths: torch.Tensor | None = None,
    ) -> None:
        assert q.is_cuda, "q must be a CUDA tensor"
        assert q.dtype == torch.bfloat16 and q.ndim == 3 and q.stride(2) == 1, (
            f"q must be BF16 [T, {INDEX_N_HEADS}, {INDEX_HEAD_DIM}] with stride(2)==1, "
            f"got dtype={q.dtype} shape={tuple(q.shape)} stride={q.stride()}"
        )
        num_tokens, n_heads, head_dim = q.shape
        assert n_heads == INDEX_N_HEADS and head_dim == INDEX_HEAD_DIM, (
            f"expected (H={INDEX_N_HEADS}, D={INDEX_HEAD_DIM}), got ({n_heads}, {head_dim})"
        )
        assert (
            head_weights.is_cuda
            and head_weights.device == q.device
            and head_weights.shape == (num_tokens, INDEX_N_HEADS)
            and head_weights.dtype in (torch.bfloat16, torch.float32)
        ), (
            f"head_weights must be BF16/FP32 [{num_tokens}, {INDEX_N_HEADS}], "
            f"got {head_weights.dtype} {tuple(head_weights.shape)}"
        )
        assert (
            kv_positions.is_cuda
            and kv_positions.device == q.device
            and kv_positions.shape == (num_tokens,)
            and kv_positions.dtype in (torch.int32, torch.int64)
        )
        assert (
            req_ids.is_cuda
            and req_ids.device == q.device
            and req_ids.shape == (num_tokens,)
            and req_ids.dtype in (torch.int32, torch.int64)
        )
        assert (
            block_tables.is_cuda
            and block_tables.device == q.device
            and block_tables.ndim == 2
            and block_tables.dtype in (torch.int32, torch.int64)
            and block_tables.stride(1) == 1
        ), (
            "block_tables must be 2D int32/int64 with stride(1)==1, "
            f"got {block_tables.dtype} {tuple(block_tables.shape)} stride={block_tables.stride()}"
        )

        kv_bt = block_tables if kv_block_tables is None else kv_block_tables
        if kv_block_tables is not None:
            assert (
                kv_bt.is_cuda
                and kv_bt.device == q.device
                and kv_bt.ndim == 2
                and kv_bt.dtype in (torch.int32, torch.int64)
                and kv_bt.stride(1) == 1
                and kv_bt.shape[0] == block_tables.shape[0]
            )

        assert (
            group_key_cache.is_cuda
            and group_key_cache.device == q.device
            and group_key_cache.ndim == 3
            and group_key_cache.dtype == torch.float8_e4m3fn
            and group_key_cache.stride(2) == 1
            and group_key_cache.shape[2] == INDEX_HEAD_DIM
        ), f"group_key_cache must be FP8 E4M3 [P, gpp, {INDEX_HEAD_DIM}] with stride(2)==1"
        num_pages, gpp, _ = group_key_cache.shape
        assert gpp > 0, f"groups_per_page must be positive, got {gpp}"
        assert (
            group_scale_cache.is_cuda
            and group_scale_cache.device == q.device
            and group_scale_cache.shape == (num_pages, gpp)
            and group_scale_cache.dtype == torch.float32
        ), f"group_scale_cache must be FP32 [{num_pages}, {gpp}]"

        tpb = gpp * INDEX_COMPRESS_RATIO if tokens_per_block is None else tokens_per_block
        assert tpb == gpp * INDEX_COMPRESS_RATIO, (
            f"tokens_per_block ({tpb}) must equal group_key_cache.shape[1] * "
            f"{INDEX_COMPRESS_RATIO} ({gpp * INDEX_COMPRESS_RATIO})"
        )
        assert group_topk == INDEX_GROUP_TOPK, (
            f"group_topk must be {INDEX_GROUP_TOPK}, got {group_topk}"
        )
        assert candidate_topk == INDEX_CANDIDATE_TOPK, (
            f"candidate_topk must be {INDEX_CANDIDATE_TOPK}, got {candidate_topk}"
        )
        assert base_row >= 0, f"base_row must be non-negative, got {base_row}"
        rps = tpb if rows_per_slot is None else rows_per_slot
        assert rps >= tpb, f"rows_per_slot ({rps}) must be >= tokens_per_block ({tpb})"

        if out_indices is not None:
            assert (
                out_indices.is_cuda
                and out_indices.device == q.device
                and out_indices.dtype == torch.int32
                and out_indices.shape == (num_tokens, candidate_topk)
                and out_indices.stride(1) == 1
            )
        if out_lengths is not None:
            assert (
                out_lengths.is_cuda
                and out_lengths.device == q.device
                and out_lengths.dtype == torch.int32
                and out_lengths.shape == (num_tokens,)
            )

        if num_tokens == 0:
            return

        kv_pos = kv_positions.long()
        reqs = req_ids.long()
        num_seqs = block_tables.shape[0]
        active = (kv_pos >= 0) & (reqs >= 0)
        if not bool(active.any()):
            return

        act_req = reqs[active]
        act_pos = kv_pos[active]
        assert int(act_req.max()) < num_seqs, (
            f"active req_id {int(act_req.max())} >= block_tables.shape[0] ({num_seqs})"
        )
        assert int(act_pos.max()) < kv_bt.shape[1] * tpb, (
            f"active kv_pos {int(act_pos.max())} exceeds kv_block_tables capacity {kv_bt.shape[1] * tpb}"
        )

        # Verify all referenced KV pages are mapped (>= 0) and output int32 slot ids do not overflow.
        max_kv_page_per_req = {}
        for r_id, p_val in zip(act_req.tolist(), act_pos.tolist()):
            pg = p_val // tpb
            if r_id not in max_kv_page_per_req or pg > max_kv_page_per_req[r_id]:
                max_kv_page_per_req[r_id] = pg

        max_kv_slot = -1
        for r_id, max_pg in max_kv_page_per_req.items():
            row_slots = kv_bt[r_id, : max_pg + 1].long()
            assert int(row_slots.min()) >= 0, (
                f"unmapped negative KV page in kv_block_tables[{r_id}, :{max_pg + 1}] "
                "would place -1 inside the active prefix"
            )
            slot_hi = int(row_slots.max())
            if slot_hi > max_kv_slot:
                max_kv_slot = slot_hi

        if max_kv_slot >= 0:
            max_phys = base_row + max_kv_slot * rps + (tpb - 1)
            assert max_phys < (1 << 31), (
                f"physical KV slot {max_phys} (base_row={base_row} + {max_kv_slot} * {rps} + {tpb - 1}) overflows int32"
            )

        # For sparse rows (own_group > 511), verify referenced index pages stay in bounds of
        # block_tables and group_key_cache.
        own_groups = act_pos // INDEX_COMPRESS_RATIO
        sparse_mask = own_groups > (group_topk - 1)
        if bool(sparse_mask.any()):
            sp_req = act_req[sparse_mask]
            sp_own = own_groups[sparse_mask]
            max_idx_page = int(((sp_own.max().item() - 1) // gpp))
            assert max_idx_page < block_tables.shape[1], (
                f"sparse index page {max_idx_page} >= block_tables.shape[1] ({block_tables.shape[1]})"
            )
            max_idx_page_per_req = {}
            for r_id, og in zip(sp_req.tolist(), sp_own.tolist()):
                pg = (og - 1) // gpp
                if r_id not in max_idx_page_per_req or pg > max_idx_page_per_req[r_id]:
                    max_idx_page_per_req[r_id] = pg
            for r_id, max_pg in max_idx_page_per_req.items():
                idx_slots = block_tables[r_id, : max_pg + 1].long()
                assert int(idx_slots.min()) >= 0 and int(idx_slots.max()) < num_pages, (
                    f"block_tables[{r_id}, :{max_pg + 1}] slot out of [0, {num_pages})"
                )


indexpool_select = IndexpoolSelect()

__all__ = [
    "DEFAULT_WEIGHT_SCALE",
    "INDEX_CANDIDATE_TOPK",
    "INDEX_COMPRESS_RATIO",
    "INDEX_GROUP_TOPK",
    "INDEX_HEAD_DIM",
    "INDEX_N_HEADS",
    "INDEX_PRIOR_GROUPS",
    "IndexpoolSelect",
    "indexpool_select",
]
