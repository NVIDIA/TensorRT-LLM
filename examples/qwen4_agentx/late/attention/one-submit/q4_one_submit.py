# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone candidate for one ordinary four-row QSA verify request; no tensor is cached."""

import triton
import triton.language as tl


@triton.jit
def _q4_refresh_two_pools_and_rows(
    Main,
    Draft,
    MainOut,
    DraftOut,
    Kv,
    Seq,
    Req,
    Pos,
    Length,
    Visible,
    M0: tl.constexpr,
    D0: tl.constexpr,
    MC: tl.constexpr,
    DC: tl.constexpr,
    MS: tl.constexpr,
    DS: tl.constexpr,
    MOS: tl.constexpr,
    DOS: tl.constexpr,
    MP: tl.constexpr,
    DP: tl.constexpr,
    RATIO: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    mtiles: tl.constexpr = triton.cdiv(MC, TILE)
    dtiles: tl.constexpr = triton.cdiv(DC, TILE)
    if pid < mtiles:
        c = pid * TILE + tl.arange(0, TILE)
        v = tl.load(Main + M0 + c * MS, mask=c < MC, other=0)
        tl.store(MainOut + c * MOS, tl.where(v < 0, v, v // MP), mask=c < MC)
    elif pid < mtiles + dtiles:
        c = (pid - mtiles) * TILE + tl.arange(0, TILE)
        v = tl.load(Draft + D0 + c * DS, mask=c < DC, other=0)
        tl.store(DraftOut + c * DOS, tl.where(v < 0, v, v // DP), mask=c < DC)
    else:
        row = tl.arange(0, 4)
        kv = tl.load(Kv).to(tl.int64)
        width = tl.load(Seq).to(tl.int64)
        logical = kv - width + row.to(tl.int64)
        n = logical + 1
        groups = n // RATIO
        # Triton integer division truncates; match the stock floor for negative coordinates.
        groups = tl.where((n % RATIO != 0) & (n < 0), groups - 1, groups)
        tl.store(Req + row, tl.full((4,), 0, tl.int32))
        tl.store(Pos + row, logical)
        tl.store(Length + row, kv.to(tl.int32))
        tl.store(Visible + row, groups.to(tl.int32))


def launch(meta, torch, key_role):
    """Return False without writing for all other layouts. Only host metadata is inspected."""
    if (
        not meta.qsa_has_local_layers
        or meta.num_contexts != 0
        or meta.num_seqs != 1
        or meta.num_tokens != 4
        or meta.qsa_in_mtp_draft_loop
        or meta.qsa_draft_block_table is None
        or meta.kv_cache_manager is meta.draft_kv_cache_manager
        or meta.is_cross
        or not meta.qsa_verify_width_is_four
    ):
        return False
    main, draft = meta.kv_cache_block_offsets, meta.draft_kv_cache_block_offsets
    mout, draft_out = meta.qsa_block_table, meta.qsa_draft_block_table
    if (
        any(t is None for t in (main, draft, mout, draft_out))
        or main is draft
        or mout is draft_out
        or main.ndim != 4
        or draft.ndim != 4
        or mout.ndim != 2
        or draft_out.ndim != 2
    ):
        return False
    kv, seq = meta.kv_lens_cuda_runtime, meta.seq_lens_cuda
    outs = (
        meta.qsa_req_idx_per_token,
        meta.qsa_logical_positions,
        meta.qsa_sequence_lengths,
        meta.qsa_visible_blocks,
    )
    tensors = (main, draft, mout, draft_out, kv, seq, *outs)
    if (
        not main.is_cuda
        or any(t is None or t.device != main.device for t in tensors[1:])
        or len({t.untyped_storage().data_ptr() for t in tensors}) != len(tensors)
    ):
        # Raw addresses and Python object identity cannot exclude aliasing between views.
        # The standalone experiment conservatively declines even disjoint views of one allocation.
        return False
    expected = (torch.int32,) * 7 + (torch.int64, torch.int32, torch.int32)
    if any(t.dtype != dtype for t, dtype in zip(tensors, expected)):
        return False
    if any(t.ndim != 1 or t.numel() < 1 for t in (kv, seq)) or any(
        t.ndim != 1 or t.numel() < 4 or t.stride(0) != 1 for t in outs
    ):
        return False
    mp, dp = meta._qsa_page_index_scale, meta._qsa_draft_page_index_scale
    mi, di = meta._qsa_attention_pool_id, meta._qsa_draft_attention_pool_id
    ratio = meta.sparse_metadata_params.compress_ratio
    if any(type(v) is not int or not 0 < v < (1 << 31) for v in (mp, dp, ratio)):
        return False
    for src, dst, pool in ((main, mout, mi), (draft, draft_out, di)):
        if (
            type(pool) is not int
            or not 0 <= pool < src.shape[0]
            or not 0 <= key_role < src.shape[2]
            or min(src.shape[1], dst.shape[0]) < 1
            or not 0 < src.shape[3] == dst.shape[1]
            or min(src.stride(3), dst.stride(1)) <= 0
        ):
            return False
    mc, dc = main.shape[3], draft.shape[3]
    m0 = mi * main.stride(0) + key_role * main.stride(2)
    d0 = di * draft.stride(0) + key_role * draft.stride(2)
    tile = 256
    _q4_refresh_two_pools_and_rows[(triton.cdiv(mc, tile) + triton.cdiv(dc, tile) + 1,)](
        *tensors,
        m0,
        d0,
        mc,
        dc,
        main.stride(3),
        draft.stride(3),
        mout.stride(1),
        draft_out.stride(1),
        mp,
        dp,
        ratio,
        tile,
        num_warps=4,
    )
    return True
