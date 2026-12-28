# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 SM100 CuTe-DSL fused QKV GEMM + QK-RMSNorm + Partial RoPE + Coalesced symm_mem P2P Scatter.

Epilogue and tile-scheduler design:
  1. Zero-bank-conflict cyclic-swizzled 32 KB SMEM staging (one full (128, 128) BF16 head)
     turning per-row register subtiles into 100% coalesced 512 B/warp (16 threads/row x 16 B)
     streaming global stores (st.global.cs.v4.u32) — 16x fewer L2/NVLink cache-line transactions
     per warp than uncoalesced per-row direct register stores, eliminating LSU/NVLink store stalls.
  2. Early TMEM release immediately after staging Head 1 into SMEM (before draining Head 1 over
     NVLink) so tcgen05 UMMA starts the next tile in parallel with the peer NVLink drain.
  3. Full-M sweep (`eff_group_m = num_m_clusters` for `seq_len <= 5632`, falling back to
     `GROUP_M=8` above 5632) + coprime peer-interleaved stride (`N_TILE_STRIDE=11`,
     `nl = (nl_raw * 11 + shift_nl + g * 7) % 28`): keeps `x` (<=60.6 MB, `EVICT_LAST`)
     L2-resident on GB200's 126 MB L2 across all 84 N-tiles and streams `W_qkv` (231.2 MB,
     `EVICT_FIRST`) 1x from HBM instead of 3x while 4 concurrent N-tiles hit 4 distinct peers.
  4. Per-head single-peer draining ensures even split TILE_N=256 tiles (nl=3,10,17,24) drain
     each 32 KB head contiguously to one peer with zero straddling and zero weight prepack bloat.
  5. Explicit runtime `(row_offset, s_total)` arguments support both uniform and calibrated
     asymmetric per-rank token shards ``M_r`` with the same compiled kernel binary.
  6. Asymmetric FMHA Q-row delegation (``FusedQKVNormRopeP2PDeleg`` +
     ``h3_ulysses_qkv_fmha_out_p2p``): routes Q rows of delegated boundary head(s) exclusively
     to their executing peer (0 extra Q bytes) and multicasts K,V of delegated head(s) from
     on-chip SMEM into packed head-major ``(Q_rag, K_rag, V_rag)`` before the existing Barrier 1,
     followed by single-call ragged Blackwell FMHA and delegated P2P output scatter + Barrier 2.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from ...kernels.qkv_qk_rope_cute import (
    AB_STAGES,
    CLUSTER_M,
    EPS,
    HALF_ROT,
    HEAD_DIM,
    K_DIM,
    N_QKV,
    N_TILES_PER_REGION,
    NUM_HEADS,
    NUM_N_TILES,
    ROT,
    TILE_M,
    TILE_N,
    _ensure_aligned_contiguous,
    qkv_qk_rope_cute,
)
from .fmha_delegation import (
    fmha_delegation_ce_heads,
    fmha_delegation_enabled,
    get_active_fmha_delegation_plan,
    hot_fmha_record_end,
    hot_fmha_record_start,
    record_fmha_execution,
    resolve_fmha_delegation_plan,
)
from .sdpa_flashinfer_cute import (
    flashinfer_cute_dsl_sdpa,
    run_flashinfer_cute_dsl_sdpa,
    run_flashinfer_cute_dsl_sdpa_deleg,
)
from .ulysses_p2p_scatter import (
    _DEFAULT_TIMEOUT_MS,
    _GROUPS,
    _get_workspace,
    _hot_timing_qkv_post_barrier,
    _hot_timing_qkv_pre_barrier,
    _parse_shard_rows_spec,
    h3_ulysses_p2p_out,
    h3_ulysses_p2p_out_deleg,
    h3_ulysses_p2p_qkv,
    launch_ce_w0_scatter,
)

if TYPE_CHECKING:
    from .fmha_delegation import H3FmhaDelegationPlan
    from .ulysses_p2p_scatter import _UlyssesP2PWorkspace

WORLD_SIZE = 8
HEADS_PER_RANK = NUM_HEADS // WORLD_SIZE  # 7
P2P_GROUP_M = 8  # Fallback M-cluster group when seq_len > FULL_M_MAX_SEQ_LEN
FULL_M_MAX_SEQ_LEN = 5632  # <=60.6 MB x stays L2-resident on GB200's 126 MB L2 (1x W_qkv HBM read)
N_TILE_STRIDE = 11  # gcd(11, 28) == 1: 4 concurrent N-tiles hit 4 distinct NVLink peers

# Round 4 Feature 3: Atomic-Free Fused QK-Norm Certification v2 constants
# Must match dit_attn_cute.NORM_TRAILER_* exactly:
# float32[2, NORM_TRAILER_MAX_TASKS=12, WORLD_SIZE=8, NORM_TRAILER_MAX_TILES_PER_RANK=64] = 48 KiB
NORM_TRAILER_WORLD = WORLD_SIZE
NORM_TRAILER_MAX_TASKS = 12
NORM_TRAILER_MAX_TILES_PER_RANK = 64
NORM_TRAILER_STRIDE = NORM_TRAILER_WORLD * NORM_TRAILER_MAX_TILES_PER_RANK  # 512 floats/task
NORM_TRAILER_BYTES = 2 * NORM_TRAILER_MAX_TASKS * NORM_TRAILER_STRIDE * 4  # 49,152 B = 48 KiB
# Strict mathematical upper bound on (1 + 2^-8)^2 = 1.0078277587890625 for BF16 rounding of F32 L2^2:
# Guarantees ||bf16(x)||_2^2 <= _BF16_SQ_UPPER_BOUND * ||x_f32||_2^2 for all finite vectors (0 false certs).
_BF16_SQ_UPPER_BOUND = 1.00783


def fused_qk_norm_v2_enabled() -> bool:
    """Return True when Round-4 atomic-free fused QK-norm certification v2 is enabled."""
    raw = os.environ.get("H3_R4_FUSED_QK_NORM_V2", "1").strip().lower()
    return raw in ("1", "true", "yes", "on")


def simulate_fused_qk_norm_v2_cpu(
    q_f32_per_rank: list[torch.Tensor],
    k_f32_per_rank: list[torch.Tensor],
    head_counts: tuple[int, ...] = (7,) * WORLD_SIZE,
) -> tuple[torch.Tensor, list[int], list[tuple[int, int, int, int]]]:
    """Pure-CPU bit-exact simulation of atomic-free fused QK-norm v2 1-write-per-CTA partials buffer.

    Verifies:
    - Strictly 1 non-atomic scalar float32 write per CTA per head (every write target is unique!).
    - Every entry satisfies ``partials_v2 >= max_row ||bf16(row)||_2^2`` (0 false certifications!).

    Args:
        q_f32_per_rank: list of W F32 tensors ``[M_r, 56, 128]`` (post-RMSNorm+RoPE before BF16 round).
        k_f32_per_rank: list of W F32 tensors ``[M_r, 56, 128]``.
        head_counts: per-rank whole-head counts summing to 56.
    Returns:
        ``(trailers_per_peer [W, 2, 12, 512], rank_m_tiles [W], all_write_coords)``
    """
    world = len(head_counts)
    assert sum(head_counts) == NUM_HEADS
    head_to_peer: list[tuple[int, int]] = []
    for p, hc in enumerate(head_counts):
        for hl in range(hc):
            head_to_peer.append((p, hl))

    trailers = torch.zeros(
        (world, 2, NORM_TRAILER_MAX_TASKS, NORM_TRAILER_STRIDE), dtype=torch.float32
    )
    rank_m_tiles = [(int(q_f32_per_rank[r].shape[0]) + 127) // 128 for r in range(world)]
    write_coords: list[tuple[int, int, int, int]] = []
    for src_r in range(world):
        m_r = int(q_f32_per_rank[src_r].shape[0])
        n_tiles = rank_m_tiles[src_r]
        for region, src_list in ((0, q_f32_per_rank), (1, k_f32_per_rank)):
            t_r = src_list[src_r]
            for tile in range(n_tiles):
                r0 = tile * 128
                r1 = min(m_r, r0 + 128)
                for gh in range(NUM_HEADS):
                    peer, hloc = head_to_peer[gh]
                    sq = (t_r[r0:r1, gh, :] ** 2).sum(dim=-1)
                    bmax = float(sq.max().item()) * _BF16_SQ_UPPER_BOUND if r1 > r0 else 0.0
                    col = src_r * NORM_TRAILER_MAX_TILES_PER_RANK + tile
                    trailers[peer, region, hloc, col] = bmax
                    write_coords.append((peer, region, hloc, col))
    return trailers, rank_m_tiles, write_coords


_CUTE_DSL_AVAILABLE = False
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        import cutlass.utils.blackwell_helpers as sm100_utils
        import tvm_ffi  # noqa: F401
        from cutlass import Float32, Int32, Int64, Uint32
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
        from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if _CUTE_DSL_AVAILABLE:
    BF16 = cutlass.BFloat16
    F32 = cutlass.Float32

    EVICT_FIRST = 0x12F0000000000000
    EVICT_LAST = 0x14F0000000000000

    _PARTNER_TILES = ((3, 4), (5, 0), (1, 2))

    def _asm(ret, args, s, cons, side=False, loc=None, ip=None):
        return llvm.inline_asm(
            ret,
            args,
            s,
            cons,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _ext(res, ty, n, cls, loc=None, ip=None):
        return [cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n)]

    @dsl_user_op
    def _pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_shared_v4(addr: Int32, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
            "r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_shared_v4(addr: Int32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def _st_v4_cs(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_global_cs_f32(addr: Int64, val: Float32, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
            "st.global.cs.f32 [$0], $1;",
            "l,f",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _warp_max_f32(val: Float32, *, loc=None, ip=None) -> Float32:
        out = _asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .f32 r, t;\n"
            "  mov.f32 r, $1;\n"
            "  shfl.sync.bfly.b32 t, r, 16, 31, 0xffffffff;\n"
            "  max.f32 r, r, t;\n"
            "  shfl.sync.bfly.b32 t, r, 8, 31, 0xffffffff;\n"
            "  max.f32 r, r, t;\n"
            "  shfl.sync.bfly.b32 t, r, 4, 31, 0xffffffff;\n"
            "  max.f32 r, r, t;\n"
            "  shfl.sync.bfly.b32 t, r, 2, 31, 0xffffffff;\n"
            "  max.f32 r, r, t;\n"
            "  shfl.sync.bfly.b32 t, r, 1, 31, 0xffffffff;\n"
            "  max.f32 $0, r, t;\n"
            "}\n",
            "=f,f",
            side=False,
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    def _tile_coord_swizzled(tile, num_m_clusters, group_m, shift_nl):
        # Sweep M-clusters within each group_m band (full num_m_clusters when seq_len <= 5632
        # so W_qkv streams 1x from HBM while x stays L2-resident) and step N-tiles by coprime
        # stride 11 mod 28 (+ per-rank shift_nl + per-group rotation g*7) across distinct peers.
        tiles_per_group = group_m * NUM_N_TILES
        g = tile // tiles_per_group
        first_m = g * group_m
        gm = cutlass.min(num_m_clusters - first_m, group_m)
        r = tile - g * tiles_per_group
        m_c = first_m + r % gm
        n_raw = r // gm
        region = n_raw // N_TILES_PER_REGION
        nl_raw = n_raw - region * N_TILES_PER_REGION
        nl = (nl_raw * N_TILE_STRIDE + shift_nl + g * HEADS_PER_RANK) % N_TILES_PER_REGION
        n_t = region * N_TILES_PER_REGION + nl
        return m_c, n_t

    def _round_bf16(frag):
        frag.store(frag.load().to(BF16).to(F32))

    def _clc_next(clc_response_ptr, cluster_m):
        x_idx, _, _, vld = cute.arch.clc_response(clc_response_ptr)
        cute.arch.fence_proxy("async.shared", space="cta")
        return x_idx // cluster_m, vld != 0

    @cute.jit
    def _stage_subtile_to_smem(rOwn, sc_base: Int32, tidx: Int32, col_sub: cutlass.Constexpr):
        # Write 32 F32 elements (4 x 16-byte chunks) of row `tidx` into cyclic-swizzled
        # (128, 128) BF16 SMEM: chunk16 -> (chunk16 + (tidx % 8)) % 16 (0 bank conflicts).
        row_swiz = tidx % 8
        row_smem = sc_base + tidx * 256
        for c in cutlass.range_constexpr(4):
            chunk16 = col_sub * 4 + c
            swiz_c = (chunk16 + row_swiz) % 16
            v4 = [_pack_bf16x2(rOwn[8 * c + 2 * k], rOwn[8 * c + 2 * k + 1]) for k in range(4)]
            _st_shared_v4(row_smem + swiz_c * 16, v4)

    @cute.jit
    def _drain_head_to_peer(
        sc_base: Int32,
        peer_base: Int64,
        plane: Int32,
        s_total: Int32,
        row_offset: Int32,
        seq_len: Int32,
        cta_m_blk: Int32,
        tidx: Int32,
    ):
        # 128 threads = 8 rows x 16 threads/row (each half-warp writes 256 contiguous bytes,
        # each warp writes 512 contiguous bytes = 4 full 128B cache lines per st.global.cs.v4).
        # Because step*8 is a multiple of 8, ((step*8 + row_base) % 8) == row_base is invariant!
        lane_c = tidx % 16
        row_base = tidx // 16  # 0..7
        swiz_c = (lane_c + row_base) % 16
        smem_ptr = sc_base + row_base * 256 + swiz_c * 16
        row0 = cta_m_blk * 128 + row_base
        dst_ptr = (
            peer_base
            + (Int64(plane) * Int64(s_total) + Int64(row_offset) + Int64(row0)) * Int64(256)
            + Int64(lane_c * 16)
        )
        for step in cutlass.range_constexpr(16):
            if row0 + step * 8 < seq_len:
                v4 = _ld_shared_v4(smem_ptr + step * 2048)
                _st_v4_cs(dst_ptr + Int64(step * 2048), v4)

    @cute.jit
    def _drain_head_to_peer_nhd(
        sc_base: Int32,
        peer_base: Int64,
        region: Int32,
        hloc: Int32,
        s_total: Int32,
        row_offset: Int32,
        seq_len: Int32,
        cta_m_blk: Int32,
        tidx: Int32,
    ):
        # Peer layout: [3, 1, S_total, H_loc=7, D=128] (contiguous NHD per Q/K/V plane).
        lane_c = tidx % 16
        row_base = tidx // 16  # 0..7
        swiz_c = (lane_c + row_base) % 16
        smem_ptr = sc_base + row_base * 256 + swiz_c * 16
        row0 = cta_m_blk * 128 + row_base
        row_g0 = Int64(row_offset) + Int64(row0)
        dst_ptr = (
            peer_base
            + ((Int64(region) * Int64(s_total) + row_g0) * Int64(HEADS_PER_RANK) + Int64(hloc))
            * Int64(256)
            + Int64(lane_c * 16)
        )
        for step in cutlass.range_constexpr(16):
            if row0 + step * 8 < seq_len:
                v4 = _ld_shared_v4(smem_ptr + step * 2048)
                _st_v4_cs(dst_ptr + Int64(step * (8 * HEADS_PER_RANK * 256)), v4)

    @cute.jit
    def _drain_head_to_peer_nhd_var_heads(
        sc_base: Int32,
        peer_base: Int64,
        region: Int32,
        hloc: Int32,
        hcnt: Int32,
        s_total: Int32,
        row_offset: Int32,
        seq_len: Int32,
        cta_m_blk: Int32,
        tidx: Int32,
    ):
        # Peer layout: [3, 1, S_total, H_peer, D=128] where H_peer = hcnt in {6, 7, 8}.
        lane_c = tidx % 16
        row_base = tidx // 16  # 0..7
        swiz_c = (lane_c + row_base) % 16
        smem_ptr = sc_base + row_base * 256 + swiz_c * 16
        row0 = cta_m_blk * 128 + row_base
        row_g0 = Int64(row_offset) + Int64(row0)
        hcnt64 = Int64(hcnt)
        dst_ptr = (
            peer_base
            + ((Int64(region) * Int64(s_total) + row_g0) * hcnt64 + Int64(hloc)) * Int64(256)
            + Int64(lane_c * 16)
        )
        step_bytes = Int64(8) * hcnt64 * Int64(256)
        for step in cutlass.range_constexpr(16):
            if row0 + step * 8 < seq_len:
                v4 = _ld_shared_v4(smem_ptr + step * 2048)
                _st_v4_cs(dst_ptr + Int64(step) * step_bytes, v4)

    @cute.jit
    def _drain_head_deleg(
        sc_base: Int32,
        mPeerPtrs: cute.Tensor,
        mHeadMeta: cute.Tensor,
        mSegMeta: cute.Tensor,
        head: Int32,
        region: Int32,
        row_offset: Int32,
        eff_local_end: Int32,
        cta_m_blk: Int32,
        tidx: Int32,
    ):
        # Packed head-major QKV routing for asymmetric FMHA Q-row delegation:
        # - Un-delegated heads (55/56 = 98.2%): single peer, 512 B/warp contiguous drain.
        # - Delegated head Q (region == 0): each global row goes to strictly 1 peer (0 extra Q bytes).
        # - Delegated head K/V (region == 1, 2): multicast from on-chip sC to donor + helper peers.
        lane_c = tidx % 16
        row_base = tidx // 16  # 0..7
        swiz_c = (lane_c + row_base) % 16
        smem_ptr = sc_base + row_base * 256 + swiz_c * 16
        row0 = cta_m_blk * 128 + row_base
        lane_off = Int64(lane_c * 16)

        hb = head * 6
        seg_count = Int32(mHeadMeta[hb])
        if seg_count == 0:
            row_stride = Int32(mHeadMeta[hb + 1])
            dst_peer = Int32(mHeadMeta[hb + 2])
            tok_base = Int32(mHeadMeta[hb + 3 + region])
            peer_base = Int64(mPeerPtrs[dst_peer])
            if row_stride <= 1:
                dst_ptr = (
                    peer_base
                    + (Int64(tok_base) + Int64(row_offset) + Int64(row0)) * Int64(256)
                    + lane_off
                )
                for step in cutlass.range_constexpr(16):
                    if row0 + step * 8 < eff_local_end:
                        v4 = _ld_shared_v4(smem_ptr + step * 2048)
                        _st_v4_cs(dst_ptr + Int64(step * 2048), v4)
            else:
                stride_b = Int64(row_stride) * Int64(256)
                dst_ptr = (
                    peer_base
                    + Int64(tok_base) * Int64(256)
                    + (Int64(row_offset) + Int64(row0)) * stride_b
                    + lane_off
                )
                step_b = Int64(8) * stride_b
                for step in cutlass.range_constexpr(16):
                    if row0 + step * 8 < eff_local_end:
                        v4 = _ld_shared_v4(smem_ptr + step * 2048)
                        _st_v4_cs(dst_ptr + Int64(step) * step_b, v4)
        else:
            seg_start = Int32(mHeadMeta[hb + 1])
            if region == 0:
                tile_g_lo = row_offset + cta_m_blk * 128
                tile_g_hi = row_offset + cutlass.min(eff_local_end, cta_m_blk * 128 + 128)
                for s in cutlass.range(0, seg_count, 1, unroll=1):
                    sb = (seg_start + s) * 6
                    q_lo = Int32(mSegMeta[sb])
                    q_hi = Int32(mSegMeta[sb + 1])
                    if tile_g_hi > q_lo and tile_g_lo < q_hi:
                        dst_peer = Int32(mSegMeta[sb + 2])
                        q_off_minus_lo = Int32(mSegMeta[sb + 3])
                        peer_base = Int64(mPeerPtrs[dst_peer])
                        for step in cutlass.range_constexpr(16):
                            row_l = row0 + step * 8
                            if row_l < eff_local_end:
                                row_g = row_offset + row_l
                                if row_g >= q_lo and row_g < q_hi:
                                    dst_tok = Int64(q_off_minus_lo) + Int64(row_g)
                                    v4 = _ld_shared_v4(smem_ptr + step * 2048)
                                    _st_v4_cs(peer_base + dst_tok * Int64(256) + lane_off, v4)
            else:
                for s in cutlass.range(0, seg_count, 1, unroll=1):
                    sb = (seg_start + s) * 6
                    dst_peer = Int32(mSegMeta[sb + 2])
                    kv_base_tok = Int32(mSegMeta[sb + 3 + region])
                    peer_base = Int64(mPeerPtrs[dst_peer])
                    dst_ptr = (
                        peer_base
                        + (Int64(kv_base_tok) + Int64(row_offset) + Int64(row0)) * Int64(256)
                        + lane_off
                    )
                    for step in cutlass.range_constexpr(16):
                        if row0 + step * 8 < eff_local_end:
                            v4 = _ld_shared_v4(smem_ptr + step * 2048)
                            _st_v4_cs(dst_ptr + Int64(step * 2048), v4)

    class FusedQKVNormRopeP2P:
        def __init__(
            self,
            *,
            me_rank: int,
            num_ab_stage: int = AB_STAGES,
            group_m: int = P2P_GROUP_M,
            max_active_clusters: int = 74,
            cluster_m: int = CLUSTER_M,
            heads_first: bool = True,
            var_heads: bool = False,
            emit_norm_v2: bool = False,
        ):
            self.me_rank = int(me_rank)
            self.heads_first = bool(heads_first)
            self.var_heads = bool(var_heads)
            self.emit_norm_v2 = bool(emit_norm_v2)
            self.shift_nl = (self.me_rank * HEADS_PER_RANK + 1) // 2
            self.acc_dtype = F32
            self.cluster_shape_mn = (cluster_m, 1)
            self.cluster_m = cluster_m
            self.a_policy = EVICT_LAST
            self.b_policy = EVICT_FIRST
            self.cluster_tile_m = 128 * cluster_m
            self.mma_tiler = (TILE_M, TILE_N, 64)
            self.num_ab_stage = num_ab_stage
            self.num_acc_stage = 2
            self.group_m = group_m
            self.max_active_clusters = max_active_clusters
            self.epi_tile = (128, 32)
            self.epilogue_warp_id = (0, 1, 2, 3)
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6
            self.threads_per_cta = 32 * 7
            self.epilog_sync_bar_id = 1
            self.tmem_alloc_sync_bar_id = 2
            self.num_tmem_alloc_cols = 512

        @cute.jit
        def __call__(
            self,
            x: cute.Tensor,
            weight: cute.Tensor,
            wq: cute.Tensor,
            wk: cute.Tensor,
            cos: cute.Tensor,
            sin: cute.Tensor,
            peer_ptrs: cute.Tensor,
            row_offset: Int32,
            s_total: Int32,
            stream,
        ):
            self._launch_impl(
                x,
                weight,
                wq,
                wk,
                cos,
                sin,
                peer_ptrs,
                peer_ptrs,
                row_offset,
                s_total,
                Int64(0),
                stream,
            )

        @cute.jit
        def call_r4(
            self,
            x: cute.Tensor,
            weight: cute.Tensor,
            wq: cute.Tensor,
            wk: cute.Tensor,
            cos: cute.Tensor,
            sin: cute.Tensor,
            peer_ptrs: cute.Tensor,
            head_route: cute.Tensor,
            row_offset: Int32,
            s_total: Int32,
            norm_trailer_off: Int64,
            stream,
        ):
            """Round-4 entrypoint supporting contiguous variable whole-head routing and/or norm v2."""
            self._launch_impl(
                x,
                weight,
                wq,
                wk,
                cos,
                sin,
                peer_ptrs,
                head_route,
                row_offset,
                s_total,
                norm_trailer_off,
                stream,
            )

        @cute.jit
        def _launch_impl(
            self,
            x: cute.Tensor,
            weight: cute.Tensor,
            wq: cute.Tensor,
            wk: cute.Tensor,
            cos: cute.Tensor,
            sin: cute.Tensor,
            peer_ptrs: cute.Tensor,
            head_route: cute.Tensor,
            row_offset: Int32,
            s_total: Int32,
            norm_trailer_off: Int64,
            stream,
        ):
            a_major = utils.LayoutEnum.from_tensor(x).mma_major_mode()
            b_major = utils.LayoutEnum.from_tensor(weight).mma_major_mode()
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                BF16,
                BF16,
                a_major,
                b_major,
                self.acc_dtype,
                tcgen05.CtaGroup.TWO,
                self.mma_tiler[:2],
            )
            cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
            )

            a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, BF16, self.num_ab_stage
            )
            b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, BF16, self.num_ab_stage
            )

            a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, x, a_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, weight, b_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            a_copy_size = cute.size_in_bytes(BF16, a_smem_layout)
            b_copy_size = cute.size_in_bytes(BF16, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + b_copy_size) * 2

            seq_len = x.shape[0]
            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            total_tiles = num_m_clusters * NUM_N_TILES

            self.qkv_qk_rope_p2p_kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                wq,
                wk,
                cos,
                sin,
                peer_ptrs,
                head_route,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                seq_len,
                row_offset,
                s_total,
                norm_trailer_off,
            ).launch(
                grid=(self.cluster_m * total_tiles, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.kernel
        def qkv_qk_rope_p2p_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            mWq: cute.Tensor,
            mWk: cute.Tensor,
            mCos: cute.Tensor,
            mSin: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            mHeadRoute: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            seq_len: Int32,
            row_offset: Int32,
            s_total: Int32,
            norm_trailer_off: Int64,
        ):
            warp_idx = cute.arch.warp_idx()
            warp_idx = cute.arch.make_warp_uniform(warp_idx)

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)

            bidx, bidy, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % 2
            is_leader_cta = mma_tile_coord_v == 0
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
            tidx, _, _ = cute.arch.thread_idx()

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[Int64, self.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[Int64, self.num_acc_stage * 2]
                tmem_dealloc_mbar: Int64
                tmem_holding_buf: Int32
                clc_mbar_ptr: cute.struct.MemRange[Int64, 2]
                clc_response: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]

            smem = utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
                num_stages=self.num_ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                enable_multicast_signaling=True,
                defer_sync=True,
            ).make_participants()

            acc_pipeline = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
                num_stages=self.num_acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, len(self.epilogue_warp_id) * 2
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    32 * (1 + self.cluster_m * (2 + len(self.epilogue_warp_id))),
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_ptr = storage.clc_response.data_ptr()

            tmem_alloc_barrier = pipeline.NamedBarrier(
                barrier_id=self.tmem_alloc_sync_bar_id,
                num_threads=self.threads_per_cta,
            )
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.epilogue_warp_id[0],
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )

            pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

            sA = smem.allocate_tensor(
                element_type=BF16,
                layout=a_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=a_smem_layout_staged.inner,
            )
            sB = smem.allocate_tensor(
                element_type=BF16,
                layout=b_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=b_smem_layout_staged.inner,
            )
            # 32 KB cyclic-swizzled staging buffer for one complete (128, 128) BF16 head.
            sC = smem.allocate_tensor(
                element_type=Uint32, layout=cute.make_layout(128 * 64), byte_alignment=128
            )
            sW = smem.allocate_tensor(
                element_type=F32, layout=cute.make_layout(2 * HEAD_DIM), byte_alignment=16
            )
            if cutlass.const_expr(self.emit_norm_v2):
                sWarpMax = smem.allocate_tensor(
                    element_type=F32, layout=cute.make_layout(4), byte_alignment=16
                )

            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
            gB = cute.local_tile(mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None))
            k_tile_cnt = cute.size(gA, mode=[3])

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            tCgA = thr_mma.partition_A(gA)
            tCgB = thr_mma.partition_B(gB)

            a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                block_in_cluster_coord_vmnk[1],
                b_cta_layout,
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

            pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

            if warp_idx < self.mma_warp_id:
                sW[tidx] = mWq[tidx].to(F32)
                sW[tidx + HEAD_DIM] = mWk[tidx].to(F32)

            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            eff_group_m = Int32(self.group_m)
            if seq_len <= FULL_M_MAX_SEQ_LEN:
                eff_group_m = num_m_clusters
            pair_in_cluster = block_in_cluster_coord_vmnk[1]
            clc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            #
            # TMA producer warp
            #
            if warp_idx == self.tma_warp_id:
                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    m_c, n_t = _tile_coord_swizzled(
                        tile, num_m_clusters, eff_group_m, self.shift_nl
                    )
                    tAgA_slice = tAgA[(None, m_c * (self.cluster_m // 2) + pair_in_cluster, None)]
                    tBgB_slice = tBgB[(None, n_t, None)]

                    ab_producer.reset()
                    peek_ab_empty_status = ab_producer.try_acquire()
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, handle.count)],
                            tAsA[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=a_full_mcast_mask,
                            cache_policy=Int64(self.a_policy),
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB_slice[(None, handle.count)],
                            tBsB[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=b_full_mcast_mask,
                            cache_policy=Int64(self.b_policy),
                        )
                        peek_ab_empty_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_empty_status = ab_producer.try_acquire()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    tile, tile_valid = _clc_next(clc_response_ptr, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                ab_producer.tail()

            #
            # Scheduler warp: CLC dynamic tile stealing
            #
            if warp_idx == self.sched_warp_id and cta_rank_in_cluster == 0:
                clc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.ProducerConsumer, 1
                )
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    clc_pipeline.producer_acquire(clc_producer_state)
                    mbar = clc_pipeline.producer_get_barrier(clc_producer_state)
                    with cute.arch.elect_one():
                        cute.arch.issue_clc_query(mbar, clc_response_ptr)
                    clc_producer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    tile, tile_valid = _clc_next(clc_response_ptr, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                clc_pipeline.producer_tail(clc_producer_state)

            #
            # MMA warp
            #
            if warp_idx == self.mma_warp_id:
                acc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_acc_stage
                )
                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    ab_consumer.reset()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if is_leader_cta:
                        peek_ab_full_status = ab_consumer.try_wait()
                    if is_leader_cta:
                        acc_pipeline.producer_acquire(acc_producer_state)
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        if is_leader_cta:
                            handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                            tile_crd = (None, None, None, handle.index)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[tile_crd], tCrB[tile_crd], tCtAcc)
                            handle.release()
                            peek_ab_full_status = cutlass.Boolean(1)
                            if handle.count + 1 < k_tile_cnt:
                                peek_ab_full_status = ab_consumer.try_wait()
                    if is_leader_cta:
                        acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    tile, tile_valid = _clc_next(clc_response_ptr, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                acc_pipeline.producer_tail(acc_producer_state)

            #
            # Epilogue warps: TMEM -> RMEM -> (RMSNorm + RoPE) -> swizzled sC -> coalesced P2P store
            #
            if warp_idx < self.mma_warp_id:
                sc_base = sC.iterator.toint()
                tAcc = transform_partitioned_tensor_layout(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, self.epi_tile)
                tAcc_e16 = cute.flat_divide(tAcc, (128, 16))

                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                tTR_cEpi = thr_copy_t2r.partition_D(cute.make_identity_tensor(self.epi_tile))

                copy_atom_t2r16 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x16), self.acc_dtype
                )
                tiled_copy_t2r16 = tcgen05.make_tmem_copy(
                    copy_atom_t2r16, tAcc_e16[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r16 = tiled_copy_t2r16.get_slice(tidx)
                tTR16_tAcc = thr_copy_t2r16.partition_S(tAcc_e16)
                tTR16_c = thr_copy_t2r16.partition_D(cute.make_identity_tensor((128, 16)))

                rOwn = cute.make_rmem_tensor(tTR_cEpi.shape, F32)
                rPlo = cute.make_rmem_tensor(tTR16_c.shape, F32)
                rPhi = cute.make_rmem_tensor(tTR16_c.shape, F32)
                rCos = cute.make_rmem_tensor((32,), F32)
                rSin = cute.make_rmem_tensor((32,), F32)

                epi_barrier = pipeline.NamedBarrier(
                    barrier_id=self.epilog_sync_bar_id, num_threads=32 * len(self.epilogue_warp_id)
                )
                acc_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )

                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    m_c, n_t = _tile_coord_swizzled(
                        tile, num_m_clusters, eff_group_m, self.shift_nl
                    )
                    region = n_t // N_TILES_PER_REGION
                    nl = n_t - region * N_TILES_PER_REGION
                    cta_m_blk = (
                        m_c * (self.cluster_m // 2) + pair_in_cluster
                    ) * 2 + mma_tile_coord_v
                    row_ld = cutlass.min(cta_m_blk * 128 + tidx, seq_len - 1)
                    acc_stage = acc_consumer_state.index

                    # Map the 2 heads in this TILE_N=256 tile to their (peer, plane) targets.
                    head0 = nl * 2
                    head1 = head0 + 1
                    if cutlass.const_expr(self.var_heads):
                        peer0 = Int32(mHeadRoute[head0 * 3])
                        hloc0 = Int32(mHeadRoute[head0 * 3 + 1])
                        hcnt0 = Int32(mHeadRoute[head0 * 3 + 2])
                        plane0 = region * hcnt0 + hloc0
                        pbase0 = Int64(mPeerPtrs[peer0])

                        peer1 = Int32(mHeadRoute[head1 * 3])
                        hloc1 = Int32(mHeadRoute[head1 * 3 + 1])
                        hcnt1 = Int32(mHeadRoute[head1 * 3 + 2])
                        plane1 = region * hcnt1 + hloc1
                        pbase1 = Int64(mPeerPtrs[peer1])
                    else:
                        peer0 = head0 // HEADS_PER_RANK
                        hloc0 = head0 - peer0 * HEADS_PER_RANK
                        hcnt0 = Int32(HEADS_PER_RANK)
                        plane0 = region * HEADS_PER_RANK + hloc0
                        pbase0 = Int64(mPeerPtrs[peer0])

                        peer1 = head1 // HEADS_PER_RANK
                        hloc1 = head1 - peer1 * HEADS_PER_RANK
                        hcnt1 = Int32(HEADS_PER_RANK)
                        plane1 = region * HEADS_PER_RANK + hloc1
                        pbase1 = Int64(mPeerPtrs[peer1])

                    pbases = [pbase0, pbase1]
                    planes = [plane0, plane1]
                    hlocs = [hloc0, hloc1]
                    hcnts = [hcnt0, hcnt1]

                    acc_pipeline.consumer_wait(acc_consumer_state)
                    if region != 2:
                        wbase = region * HEAD_DIM
                        cos_v = cute.logical_divide(mCos[(row_ld, None)], cute.make_layout(32))
                        sin_v = cute.logical_divide(mSin[(row_ld, None)], cute.make_layout(32))

                        # Process one complete (128, 128) head at a time through 32 KB swizzled sC
                        # so every peer drain is 100% single-peer and 512 B/warp coalesced.
                        for h in cutlass.range_constexpr(2):
                            # Pass 1: per-head 1/rms of the bf16-rounded projection
                            ss = F32(0.0)
                            for c in cutlass.range_constexpr(4):
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, h * 4 + c, acc_stage)],
                                    rOwn,
                                )
                                v = rOwn.load().to(BF16).to(F32)
                                ss = ss + (v * v).reduce(cute.ReductionOp.ADD, F32(0.0), 0)
                            r = cute.math.rsqrt(ss * F32(1.0 / HEAD_DIM) + F32(EPS), fastmath=True)
                            if cutlass.const_expr(self.emit_norm_v2):
                                row_sq = F32(0.0)

                            # Pass 2: rotary subtiles (cols 0..95) -> swizzled sC
                            for s in cutlass.range_constexpr(3):
                                cute.autovec_copy(cos_v[(None, s)], rCos)
                                cute.autovec_copy(sin_v[(None, s)], rSin)
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, h * 4 + s, acc_stage)],
                                    rOwn,
                                )
                                cute.copy(
                                    tiled_copy_t2r16,
                                    tTR16_tAcc[
                                        (
                                            None,
                                            None,
                                            None,
                                            0,
                                            h * 8 + _PARTNER_TILES[s][0],
                                            acc_stage,
                                        )
                                    ],
                                    rPlo,
                                )
                                cute.copy(
                                    tiled_copy_t2r16,
                                    tTR16_tAcc[
                                        (
                                            None,
                                            None,
                                            None,
                                            0,
                                            h * 8 + _PARTNER_TILES[s][1],
                                            acc_stage,
                                        )
                                    ],
                                    rPhi,
                                )
                                _round_bf16(rOwn)
                                _round_bf16(rPlo)
                                _round_bf16(rPhi)
                                for i in cutlass.range_constexpr(32):
                                    j = 32 * s + i
                                    pj = j + HALF_ROT if j < HALF_ROT else j - HALF_ROT
                                    xp = rPlo[i] if i < 16 else rPhi[i - 16]
                                    a = rOwn[i] * r * sW[wbase + j]
                                    b = xp * r * sW[wbase + pj]
                                    if cutlass.const_expr(j < HALF_ROT):
                                        rOwn[i] = a * rCos[i] - b * rSin[i]
                                    else:
                                        rOwn[i] = a * rCos[i] + b * rSin[i]
                                if cutlass.const_expr(self.emit_norm_v2):
                                    v_out = rOwn.load()
                                    row_sq = row_sq + (v_out * v_out).reduce(
                                        cute.ReductionOp.ADD, F32(0.0), 0
                                    )
                                _stage_subtile_to_smem(rOwn, sc_base, tidx, s)

                            # Pass 3: pass-through dims [96, 128) -> swizzled sC
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, h * 4 + 3, acc_stage)],
                                rOwn,
                            )
                            _round_bf16(rOwn)
                            for i in cutlass.range_constexpr(32):
                                rOwn[i] = rOwn[i] * r * sW[wbase + 96 + i]
                            if cutlass.const_expr(self.emit_norm_v2):
                                v_out = rOwn.load()
                                row_sq = row_sq + (v_out * v_out).reduce(
                                    cute.ReductionOp.ADD, F32(0.0), 0
                                )
                            _stage_subtile_to_smem(rOwn, sc_base, tidx, 3)

                            # Release TMEM as soon as Head 1 is staged in sC so UMMA starts next
                            # tile while epilogue warps drain Head 1 over NVLink!
                            if cutlass.const_expr(h == 1):
                                cute.arch.fence_view_async_tmem_load()
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(acc_consumer_state)

                            if cutlass.const_expr(self.emit_norm_v2):
                                if cta_m_blk * 128 + tidx >= seq_len:
                                    row_sq = F32(0.0)
                                elif not (row_sq < F32(1e30)):
                                    row_sq = F32(1e30)
                                wmax = _warp_max_f32(row_sq)
                                if (tidx & 31) == 0:
                                    sWarpMax[tidx >> 5] = wmax

                            epi_barrier.arrive_and_wait()
                            if cutlass.const_expr(self.emit_norm_v2):
                                if tidx == 0 and cta_m_blk < Int32(NORM_TRAILER_MAX_TILES_PER_RANK):
                                    bmax = sWarpMax[0]
                                    for w in cutlass.range_constexpr(1, 4):
                                        if sWarpMax[w] > bmax:
                                            bmax = sWarpMax[w]
                                    bmax = bmax * F32(_BF16_SQ_UPPER_BOUND)
                                    t_idx = (
                                        Int64(region) * Int64(NORM_TRAILER_MAX_TASKS)
                                        + Int64(hlocs[h])
                                    ) * Int64(NORM_TRAILER_STRIDE) + Int64(
                                        self.me_rank * NORM_TRAILER_MAX_TILES_PER_RANK + cta_m_blk
                                    )
                                    _st_global_cs_f32(
                                        pbases[h] + norm_trailer_off + t_idx * Int64(4), bmax
                                    )
                            if cutlass.const_expr(self.heads_first):
                                _drain_head_to_peer(
                                    sc_base,
                                    pbases[h],
                                    planes[h],
                                    s_total,
                                    row_offset,
                                    seq_len,
                                    cta_m_blk,
                                    tidx,
                                )
                            elif cutlass.const_expr(self.var_heads):
                                _drain_head_to_peer_nhd_var_heads(
                                    sc_base,
                                    pbases[h],
                                    region,
                                    hlocs[h],
                                    hcnts[h],
                                    s_total,
                                    row_offset,
                                    seq_len,
                                    cta_m_blk,
                                    tidx,
                                )
                            else:
                                _drain_head_to_peer_nhd(
                                    sc_base,
                                    pbases[h],
                                    region,
                                    hlocs[h],
                                    s_total,
                                    row_offset,
                                    seq_len,
                                    cta_m_blk,
                                    tidx,
                                )
                            epi_barrier.arrive_and_wait()
                    else:
                        # V projection: stage each (128, 128) head into sC, release TMEM early
                        # on h == 1, and drain 512 B/warp coalesced to peer.
                        for h in cutlass.range_constexpr(2):
                            for s in cutlass.range_constexpr(4):
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, h * 4 + s, acc_stage)],
                                    rOwn,
                                )
                                _stage_subtile_to_smem(rOwn, sc_base, tidx, s)

                            if cutlass.const_expr(h == 1):
                                cute.arch.fence_view_async_tmem_load()
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(acc_consumer_state)

                            epi_barrier.arrive_and_wait()
                            if cutlass.const_expr(self.heads_first):
                                _drain_head_to_peer(
                                    sc_base,
                                    pbases[h],
                                    planes[h],
                                    s_total,
                                    row_offset,
                                    seq_len,
                                    cta_m_blk,
                                    tidx,
                                )
                            elif cutlass.const_expr(self.var_heads):
                                _drain_head_to_peer_nhd_var_heads(
                                    sc_base,
                                    pbases[h],
                                    region,
                                    hlocs[h],
                                    hcnts[h],
                                    s_total,
                                    row_offset,
                                    seq_len,
                                    cta_m_blk,
                                    tidx,
                                )
                            else:
                                _drain_head_to_peer_nhd(
                                    sc_base,
                                    pbases[h],
                                    region,
                                    hlocs[h],
                                    s_total,
                                    row_offset,
                                    seq_len,
                                    cta_m_blk,
                                    tidx,
                                )
                            epi_barrier.arrive_and_wait()

                    acc_consumer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    tile, tile_valid = _clc_next(clc_response_ptr, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()

                epi_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    class FusedQKVNormRopeP2PDeleg:
        """Delegated QKV+QK-Norm+RoPE+P2P kernel writing packed ragged head-major Q/K/V.

        Identical SM100 tcgen05 UMMA/TMA/CLC/RMSNorm/RoPE pipeline to ``FusedQKVNormRopeP2P``,
        draining each (128, 128) SMEM head through ``_drain_head_deleg``:
        - 55 un-delegated heads: single-peer contiguous 512 B/warp drain.
        - Delegated head(s) Q: zero-extra-Q routing to owning peer's ``Q_rag`` slot.
        - Delegated head(s) K,V: on-chip SMEM multicast to donor + helper peers' ``K_rag/V_rag``.
        """

        def __init__(
            self,
            *,
            me_rank: int,
            num_ab_stage: int = AB_STAGES,
            group_m: int = P2P_GROUP_M,
            max_active_clusters: int = 74,
            cluster_m: int = CLUSTER_M,
            emit_norm_v2: bool = False,
        ):
            self.me_rank = int(me_rank)
            self.emit_norm_v2 = bool(emit_norm_v2)
            self.shift_nl = (self.me_rank * HEADS_PER_RANK + 1) // 2
            self.acc_dtype = F32
            self.cluster_shape_mn = (cluster_m, 1)
            self.cluster_m = cluster_m
            self.a_policy = EVICT_LAST
            self.b_policy = EVICT_FIRST
            self.cluster_tile_m = 128 * cluster_m
            self.mma_tiler = (TILE_M, TILE_N, 64)
            self.num_ab_stage = num_ab_stage
            self.num_acc_stage = 2
            self.group_m = group_m
            self.max_active_clusters = max_active_clusters
            self.epi_tile = (128, 32)
            self.epilogue_warp_id = (0, 1, 2, 3)
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6
            self.threads_per_cta = 32 * 7
            self.epilog_sync_bar_id = 1
            self.tmem_alloc_sync_bar_id = 2
            self.num_tmem_alloc_cols = 512

        @cute.jit
        def __call__(
            self,
            x: cute.Tensor,
            weight: cute.Tensor,
            wq: cute.Tensor,
            wk: cute.Tensor,
            cos: cute.Tensor,
            sin: cute.Tensor,
            peer_ptrs: cute.Tensor,
            head_meta: cute.Tensor,
            seg_meta: cute.Tensor,
            row_offset: Int32,
            eff_local_end: Int32,
            stream,
        ):
            a_major = utils.LayoutEnum.from_tensor(x).mma_major_mode()
            b_major = utils.LayoutEnum.from_tensor(weight).mma_major_mode()
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                BF16,
                BF16,
                a_major,
                b_major,
                self.acc_dtype,
                tcgen05.CtaGroup.TWO,
                self.mma_tiler[:2],
            )
            cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
            )

            a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, BF16, self.num_ab_stage
            )
            b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, BF16, self.num_ab_stage
            )

            a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, x, a_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, weight, b_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            a_copy_size = cute.size_in_bytes(BF16, a_smem_layout)
            b_copy_size = cute.size_in_bytes(BF16, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + b_copy_size) * 2

            seq_len = x.shape[0]
            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            total_tiles = num_m_clusters * NUM_N_TILES

            self.qkv_qk_rope_p2p_deleg_kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                wq,
                wk,
                cos,
                sin,
                peer_ptrs,
                head_meta,
                seg_meta,
                head_meta,  # unused when emit_norm_v2=False
                seg_meta,  # unused when emit_norm_v2=False
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                seq_len,
                row_offset,
                eff_local_end,
                Int64(0),
            ).launch(
                grid=(self.cluster_m * total_tiles, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.jit
        def call_r5_norm(
            self,
            x: cute.Tensor,
            weight: cute.Tensor,
            wq: cute.Tensor,
            wk: cute.Tensor,
            cos: cute.Tensor,
            sin: cute.Tensor,
            peer_ptrs: cute.Tensor,
            head_meta: cute.Tensor,
            seg_meta: cute.Tensor,
            head_slot_meta: cute.Tensor,
            seg_slot_meta: cute.Tensor,
            row_offset: Int32,
            eff_local_end: Int32,
            norm_trailer_off: Int64,
            stream,
        ):
            """Round-5 delegated QKV+QK-Norm+RoPE+P2P emitting atomic-free norm v2 trailer."""
            a_major = utils.LayoutEnum.from_tensor(x).mma_major_mode()
            b_major = utils.LayoutEnum.from_tensor(weight).mma_major_mode()
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                BF16,
                BF16,
                a_major,
                b_major,
                self.acc_dtype,
                tcgen05.CtaGroup.TWO,
                self.mma_tiler[:2],
            )
            cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
            )

            a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, BF16, self.num_ab_stage
            )
            b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, BF16, self.num_ab_stage
            )

            a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, x, a_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, weight, b_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            a_copy_size = cute.size_in_bytes(BF16, a_smem_layout)
            b_copy_size = cute.size_in_bytes(BF16, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + b_copy_size) * 2

            seq_len = x.shape[0]
            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            total_tiles = num_m_clusters * NUM_N_TILES

            self.qkv_qk_rope_p2p_deleg_kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                wq,
                wk,
                cos,
                sin,
                peer_ptrs,
                head_meta,
                seg_meta,
                head_slot_meta,
                seg_slot_meta,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                seq_len,
                row_offset,
                eff_local_end,
                norm_trailer_off,
            ).launch(
                grid=(self.cluster_m * total_tiles, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.kernel
        def qkv_qk_rope_p2p_deleg_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            mWq: cute.Tensor,
            mWk: cute.Tensor,
            mCos: cute.Tensor,
            mSin: cute.Tensor,
            mPeerPtrs: cute.Tensor,
            mHeadMeta: cute.Tensor,
            mSegMeta: cute.Tensor,
            mHeadSlotMeta: cute.Tensor,
            mSegSlotMeta: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            seq_len: Int32,
            row_offset: Int32,
            eff_local_end: Int32,
            norm_trailer_off: Int64,
        ):
            warp_idx = cute.arch.warp_idx()
            warp_idx = cute.arch.make_warp_uniform(warp_idx)

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)

            bidx, bidy, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % 2
            is_leader_cta = mma_tile_coord_v == 0
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
            tidx, _, _ = cute.arch.thread_idx()

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[Int64, self.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[Int64, self.num_acc_stage * 2]
                tmem_dealloc_mbar: Int64
                tmem_holding_buf: Int32
                clc_mbar_ptr: cute.struct.MemRange[Int64, 2]
                clc_response: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]

            smem = utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
                num_stages=self.num_ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                enable_multicast_signaling=True,
                defer_sync=True,
            ).make_participants()

            acc_pipeline = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
                num_stages=self.num_acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, len(self.epilogue_warp_id) * 2
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    32 * (1 + self.cluster_m * (2 + len(self.epilogue_warp_id))),
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_ptr = storage.clc_response.data_ptr()

            tmem_alloc_barrier = pipeline.NamedBarrier(
                barrier_id=self.tmem_alloc_sync_bar_id,
                num_threads=self.threads_per_cta,
            )
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.epilogue_warp_id[0],
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )

            pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

            sA = smem.allocate_tensor(
                element_type=BF16,
                layout=a_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=a_smem_layout_staged.inner,
            )
            sB = smem.allocate_tensor(
                element_type=BF16,
                layout=b_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=b_smem_layout_staged.inner,
            )
            sC = smem.allocate_tensor(
                element_type=Uint32, layout=cute.make_layout(128 * 64), byte_alignment=128
            )
            sW = smem.allocate_tensor(
                element_type=F32, layout=cute.make_layout(2 * HEAD_DIM), byte_alignment=16
            )
            if cutlass.const_expr(self.emit_norm_v2):
                sWarpMax = smem.allocate_tensor(
                    element_type=F32, layout=cute.make_layout(4), byte_alignment=16
                )

            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
            gB = cute.local_tile(mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None))
            k_tile_cnt = cute.size(gA, mode=[3])

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            tCgA = thr_mma.partition_A(gA)
            tCgB = thr_mma.partition_B(gB)

            a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                block_in_cluster_coord_vmnk[1],
                b_cta_layout,
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

            pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

            if warp_idx < self.mma_warp_id:
                sW[tidx] = mWq[tidx].to(F32)
                sW[tidx + HEAD_DIM] = mWk[tidx].to(F32)

            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            eff_group_m = Int32(self.group_m)
            if seq_len <= FULL_M_MAX_SEQ_LEN:
                eff_group_m = num_m_clusters
            pair_in_cluster = block_in_cluster_coord_vmnk[1]
            clc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            if warp_idx == self.tma_warp_id:
                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    m_c, n_t = _tile_coord_swizzled(
                        tile, num_m_clusters, eff_group_m, self.shift_nl
                    )
                    tAgA_slice = tAgA[(None, m_c * (self.cluster_m // 2) + pair_in_cluster, None)]
                    tBgB_slice = tBgB[(None, n_t, None)]

                    ab_producer.reset()
                    peek_ab_empty_status = ab_producer.try_acquire()
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, handle.count)],
                            tAsA[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=a_full_mcast_mask,
                            cache_policy=Int64(self.a_policy),
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB_slice[(None, handle.count)],
                            tBsB[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=b_full_mcast_mask,
                            cache_policy=Int64(self.b_policy),
                        )
                        peek_ab_empty_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_empty_status = ab_producer.try_acquire()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    tile, tile_valid = _clc_next(clc_response_ptr, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                ab_producer.tail()

            if warp_idx == self.sched_warp_id and cta_rank_in_cluster == 0:
                clc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.ProducerConsumer, 1
                )
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    clc_pipeline.producer_acquire(clc_producer_state)
                    mbar = clc_pipeline.producer_get_barrier(clc_producer_state)
                    with cute.arch.elect_one():
                        cute.arch.issue_clc_query(mbar, clc_response_ptr)
                    clc_producer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    tile, tile_valid = _clc_next(clc_response_ptr, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                clc_pipeline.producer_tail(clc_producer_state)

            if warp_idx == self.mma_warp_id:
                acc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_acc_stage
                )
                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    ab_consumer.reset()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if is_leader_cta:
                        peek_ab_full_status = ab_consumer.try_wait()
                    if is_leader_cta:
                        acc_pipeline.producer_acquire(acc_producer_state)
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        if is_leader_cta:
                            handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                            tile_crd = (None, None, None, handle.index)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[tile_crd], tCrB[tile_crd], tCtAcc)
                            handle.release()
                            peek_ab_full_status = cutlass.Boolean(1)
                            if handle.count + 1 < k_tile_cnt:
                                peek_ab_full_status = ab_consumer.try_wait()
                    if is_leader_cta:
                        acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    tile, tile_valid = _clc_next(clc_response_ptr, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                acc_pipeline.producer_tail(acc_producer_state)

            if warp_idx < self.mma_warp_id:
                sc_base = sC.iterator.toint()
                tAcc = transform_partitioned_tensor_layout(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, self.epi_tile)
                tAcc_e16 = cute.flat_divide(tAcc, (128, 16))

                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                tTR_cEpi = thr_copy_t2r.partition_D(cute.make_identity_tensor(self.epi_tile))

                copy_atom_t2r16 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x16), self.acc_dtype
                )
                tiled_copy_t2r16 = tcgen05.make_tmem_copy(
                    copy_atom_t2r16, tAcc_e16[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r16 = tiled_copy_t2r16.get_slice(tidx)
                tTR16_tAcc = thr_copy_t2r16.partition_S(tAcc_e16)
                tTR16_c = thr_copy_t2r16.partition_D(cute.make_identity_tensor((128, 16)))

                rOwn = cute.make_rmem_tensor(tTR_cEpi.shape, F32)
                rPlo = cute.make_rmem_tensor(tTR16_c.shape, F32)
                rPhi = cute.make_rmem_tensor(tTR16_c.shape, F32)
                rCos = cute.make_rmem_tensor((32,), F32)
                rSin = cute.make_rmem_tensor((32,), F32)

                epi_barrier = pipeline.NamedBarrier(
                    barrier_id=self.epilog_sync_bar_id, num_threads=32 * len(self.epilogue_warp_id)
                )
                acc_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )

                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    m_c, n_t = _tile_coord_swizzled(
                        tile, num_m_clusters, eff_group_m, self.shift_nl
                    )
                    region = n_t // N_TILES_PER_REGION
                    nl = n_t - region * N_TILES_PER_REGION
                    cta_m_blk = (
                        m_c * (self.cluster_m // 2) + pair_in_cluster
                    ) * 2 + mma_tile_coord_v
                    row_ld = cutlass.min(cta_m_blk * 128 + tidx, seq_len - 1)
                    acc_stage = acc_consumer_state.index

                    head0 = nl * 2
                    head1 = head0 + 1
                    heads = [head0, head1]

                    acc_pipeline.consumer_wait(acc_consumer_state)
                    if region != 2:
                        wbase = region * HEAD_DIM
                        cos_v = cute.logical_divide(mCos[(row_ld, None)], cute.make_layout(32))
                        sin_v = cute.logical_divide(mSin[(row_ld, None)], cute.make_layout(32))

                        for h in cutlass.range_constexpr(2):
                            ss = F32(0.0)
                            for c in cutlass.range_constexpr(4):
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, h * 4 + c, acc_stage)],
                                    rOwn,
                                )
                                v = rOwn.load().to(BF16).to(F32)
                                ss = ss + (v * v).reduce(cute.ReductionOp.ADD, F32(0.0), 0)
                            r = cute.math.rsqrt(ss * F32(1.0 / HEAD_DIM) + F32(EPS), fastmath=True)

                            row_sq = F32(0.0)
                            for s in cutlass.range_constexpr(3):
                                cute.autovec_copy(cos_v[(None, s)], rCos)
                                cute.autovec_copy(sin_v[(None, s)], rSin)
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, h * 4 + s, acc_stage)],
                                    rOwn,
                                )
                                cute.copy(
                                    tiled_copy_t2r16,
                                    tTR16_tAcc[
                                        (
                                            None,
                                            None,
                                            None,
                                            0,
                                            h * 8 + _PARTNER_TILES[s][0],
                                            acc_stage,
                                        )
                                    ],
                                    rPlo,
                                )
                                cute.copy(
                                    tiled_copy_t2r16,
                                    tTR16_tAcc[
                                        (
                                            None,
                                            None,
                                            None,
                                            0,
                                            h * 8 + _PARTNER_TILES[s][1],
                                            acc_stage,
                                        )
                                    ],
                                    rPhi,
                                )
                                _round_bf16(rOwn)
                                _round_bf16(rPlo)
                                _round_bf16(rPhi)
                                for i in cutlass.range_constexpr(32):
                                    j = 32 * s + i
                                    pj = j + HALF_ROT if j < HALF_ROT else j - HALF_ROT
                                    xp = rPlo[i] if i < 16 else rPhi[i - 16]
                                    a = rOwn[i] * r * sW[wbase + j]
                                    b = xp * r * sW[wbase + pj]
                                    if cutlass.const_expr(j < HALF_ROT):
                                        rOwn[i] = a * rCos[i] - b * rSin[i]
                                    else:
                                        rOwn[i] = a * rCos[i] + b * rSin[i]
                                if cutlass.const_expr(self.emit_norm_v2):
                                    v_out = rOwn.load()
                                    row_sq = row_sq + (v_out * v_out).reduce(
                                        cute.ReductionOp.ADD, F32(0.0), 0
                                    )
                                _stage_subtile_to_smem(rOwn, sc_base, tidx, s)

                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, h * 4 + 3, acc_stage)],
                                rOwn,
                            )
                            _round_bf16(rOwn)
                            for i in cutlass.range_constexpr(32):
                                rOwn[i] = rOwn[i] * r * sW[wbase + 96 + i]
                            if cutlass.const_expr(self.emit_norm_v2):
                                v_out = rOwn.load()
                                row_sq = row_sq + (v_out * v_out).reduce(
                                    cute.ReductionOp.ADD, F32(0.0), 0
                                )
                            _stage_subtile_to_smem(rOwn, sc_base, tidx, 3)

                            if cutlass.const_expr(h == 1):
                                cute.arch.fence_view_async_tmem_load()
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(acc_consumer_state)

                            if cutlass.const_expr(self.emit_norm_v2):
                                if cta_m_blk * 128 + tidx >= eff_local_end:
                                    row_sq = F32(0.0)
                                elif not (row_sq < F32(1e30)):
                                    row_sq = F32(1e30)
                                wmax = _warp_max_f32(row_sq)
                                if (tidx & 31) == 0:
                                    sWarpMax[tidx >> 5] = wmax

                            epi_barrier.arrive_and_wait()
                            if cutlass.const_expr(self.emit_norm_v2):
                                if tidx == 0 and cta_m_blk < Int32(NORM_TRAILER_MAX_TILES_PER_RANK):
                                    bmax = sWarpMax[0]
                                    for w in cutlass.range_constexpr(1, 4):
                                        if sWarpMax[w] > bmax:
                                            bmax = sWarpMax[w]
                                    bmax = bmax * F32(_BF16_SQ_UPPER_BOUND)
                                    cur_head = heads[h]
                                    hb = cur_head * 6
                                    seg_cnt = Int32(mHeadMeta[hb])
                                    tile_slot_off = Int64(
                                        self.me_rank * NORM_TRAILER_MAX_TILES_PER_RANK + cta_m_blk
                                    )
                                    if seg_cnt == Int32(0):
                                        dst_peer = Int32(mHeadMeta[hb + 2])
                                        dst_slot = Int32(mHeadSlotMeta[cur_head])
                                        if dst_slot >= Int32(0):
                                            p_base = Int64(mPeerPtrs[dst_peer])
                                            t_idx = (
                                                Int64(region) * Int64(NORM_TRAILER_MAX_TASKS)
                                                + Int64(dst_slot)
                                            ) * Int64(NORM_TRAILER_STRIDE) + tile_slot_off
                                            _st_global_cs_f32(
                                                p_base + norm_trailer_off + t_idx * Int64(4),
                                                bmax,
                                            )
                                    else:
                                        seg_start = Int32(mHeadMeta[hb + 1])
                                        tile_g_lo = row_offset + cta_m_blk * 128
                                        tile_g_hi = row_offset + cutlass.min(
                                            eff_local_end, cta_m_blk * 128 + 128
                                        )
                                        for s_i in cutlass.range(0, seg_cnt, 1, unroll=1):
                                            seg_idx = seg_start + s_i
                                            sb = seg_idx * 6
                                            dst_peer = Int32(mSegMeta[sb + 2])
                                            dst_slot = Int32(mSegSlotMeta[seg_idx])
                                            if dst_slot >= Int32(0):
                                                val = bmax
                                                if region == Int32(0):
                                                    q_lo = Int32(mSegMeta[sb])
                                                    q_hi = Int32(mSegMeta[sb + 1])
                                                    if not (tile_g_hi > q_lo and tile_g_lo < q_hi):
                                                        val = F32(0.0)
                                                p_base = Int64(mPeerPtrs[dst_peer])
                                                t_idx = (
                                                    Int64(region) * Int64(NORM_TRAILER_MAX_TASKS)
                                                    + Int64(dst_slot)
                                                ) * Int64(NORM_TRAILER_STRIDE) + tile_slot_off
                                                _st_global_cs_f32(
                                                    p_base + norm_trailer_off + t_idx * Int64(4),
                                                    val,
                                                )
                            _drain_head_deleg(
                                sc_base,
                                mPeerPtrs,
                                mHeadMeta,
                                mSegMeta,
                                heads[h],
                                region,
                                row_offset,
                                eff_local_end,
                                cta_m_blk,
                                tidx,
                            )
                            epi_barrier.arrive_and_wait()
                    else:
                        for h in cutlass.range_constexpr(2):
                            for s in cutlass.range_constexpr(4):
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, h * 4 + s, acc_stage)],
                                    rOwn,
                                )
                                _stage_subtile_to_smem(rOwn, sc_base, tidx, s)

                            if cutlass.const_expr(h == 1):
                                cute.arch.fence_view_async_tmem_load()
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(acc_consumer_state)

                            epi_barrier.arrive_and_wait()
                            _drain_head_deleg(
                                sc_base,
                                mPeerPtrs,
                                mHeadMeta,
                                mSegMeta,
                                heads[h],
                                region,
                                row_offset,
                                eff_local_end,
                                cta_m_blk,
                                tidx,
                            )
                            epi_barrier.arrive_and_wait()

                    acc_consumer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    tile, tile_valid = _clc_next(clc_response_ptr, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()

                epi_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)


_cache = {}
_r4_cache = {}
_deleg_cache = {}
_deleg_r5_cache = {}
_qkv_qk_rope_p2p_cute_failed = False
_qkv_qk_rope_p2p_deleg_cute_failed = False
_HEAD_ROUTE_DEV_CACHE: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}


def _get_head_route_dev(head_counts: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Return cached int32[56 * 3] routing table ``(peer, hloc, peer_h_cnt)`` on ``device``."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(dev_idx), tuple(int(c) for c in head_counts))
    cached = _HEAD_ROUTE_DEV_CACHE.get(key)
    if cached is not None:
        return cached
    flat: list[int] = []
    for p, hc in enumerate(key[1]):
        for hl in range(hc):
            flat.extend([p, hl, hc])
    if len(flat) != NUM_HEADS * 3:
        raise ValueError(f"head_counts={head_counts} must sum to {NUM_HEADS}")
    with torch.inference_mode(False):
        t = torch.tensor(flat, dtype=torch.int32, device=device)
    _HEAD_ROUTE_DEV_CACHE[key] = t
    return t


def _get_compiled_r4(
    device: torch.device,
    me_rank: int,
    *,
    var_heads: bool,
    emit_norm_v2: bool,
):
    """Compile specialized Round-4 QKV+QK-Norm+RoPE+P2P kernel (NHD layout, symbolic seq_len)."""
    key = (device.index, int(me_rank), bool(var_heads), bool(emit_norm_v2))
    fn = _r4_cache.get(key)
    if fn is None:
        with torch.cuda.device(device):
            mac = 148 // CLUSTER_M
            try:
                mac = utils.HardwareInfo().get_max_active_clusters(CLUSTER_M)
            except Exception:
                pass
            op = FusedQKVNormRopeP2P(
                me_rank=me_rank,
                max_active_clusters=mac,
                cluster_m=CLUSTER_M,
                group_m=P2P_GROUP_M,
                heads_first=False,
                var_heads=bool(var_heads),
                emit_norm_v2=bool(emit_norm_v2),
            )
            s_sym = cute.sym_int()
            x_f = make_fake_compact_tensor(
                BF16, (s_sym, K_DIM), stride_order=(1, 0), assumed_align=16
            )
            w_f = make_fake_compact_tensor(
                BF16, (N_QKV, K_DIM), stride_order=(1, 0), assumed_align=16
            )
            wq_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
            wk_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
            cos_f = make_fake_compact_tensor(
                F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16
            )
            sin_f = make_fake_compact_tensor(
                F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16
            )
            peer_ptrs_f = make_fake_compact_tensor(Int64, (WORLD_SIZE,), assumed_align=16)
            head_route_f = make_fake_compact_tensor(Int32, (NUM_HEADS * 3,), assumed_align=16)
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                op.call_r4,
                x_f,
                w_f,
                wq_f,
                wk_f,
                cos_f,
                sin_f,
                peer_ptrs_f,
                head_route_f,
                Int32(0),
                Int32(0),
                Int64(0),
                stream,
                options="--enable-tvm-ffi",
            )
            _r4_cache[key] = fn
            logger.info(
                f"H3QkvP2PCuteR4[rank={me_rank}]: compiled specialized NHD QKV+P2P "
                f"(var_heads={var_heads}, emit_norm_v2={emit_norm_v2})."
            )
    return fn


def _can_emit_norm_v2(
    ws: "_UlyssesP2PWorkspace",
    payload_bytes: int,
    shard_rows: tuple[int, ...],
    max_heads_per_rank: int,
) -> bool:
    if max_heads_per_rank <= 0 or max_heads_per_rank > NORM_TRAILER_MAX_TASKS:
        return False
    if payload_bytes + NORM_TRAILER_BYTES > ws.qkv_slot_bytes:
        return False
    return all(((int(r) + 127) // 128) <= NORM_TRAILER_MAX_TILES_PER_RANK for r in shard_rows)


def _norm_trailer_view_r4(
    ws: "_UlyssesP2PWorkspace",
    elem_offset: int,
    norm_trailer_off: int,
) -> torch.Tensor:
    slot_byte_off = elem_offset * 2
    start = slot_byte_off + norm_trailer_off
    end = start + NORM_TRAILER_BYTES
    return (
        ws.local_bf16.view(torch.uint8)[start:end]
        .view(torch.float32)
        .view(2, NORM_TRAILER_MAX_TASKS, NORM_TRAILER_STRIDE)
    )


class R4P2PPreflightUnavailableError(RuntimeError):
    """Raised strictly before any P2P slot reservation when symmetric workspace is unavailable or too small."""


def qkv_qk_rope_p2p_cute_r4(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    *,
    head_counts: tuple[int, ...] = (HEADS_PER_RANK,) * WORLD_SIZE,
    emit_norm_v2: bool = False,
    row_offset: int = -1,
    s_total: int = -1,
    shard_rows_spec: str = "",
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Round-4 fused QKV+QK-Norm+RoPE+P2P supporting contiguous whole-head balancing & norm v2.

    Returns ``(qkv [3, 1, S_total, H_r, 128], fused_norm_partials_or_none, rank_m_tiles_or_none)``.
    """
    seq_len = int(x.shape[0])
    shard_rows = _parse_shard_rows_spec(shard_rows_spec, seq_len, WORLD_SIZE, group_name)
    total_seq = s_total if s_total >= 0 else sum(shard_rows)
    var_heads = any(int(c) != HEADS_PER_RANK for c in head_counts)
    max_h = max(int(c) for c in head_counts)
    max_payload_bytes = 3 * 1 * max_h * total_seq * HEAD_DIM * 2
    req_qkv_bytes = max_payload_bytes + (NORM_TRAILER_BYTES if emit_norm_v2 else 0)
    ws = _get_workspace(group_name, x.device, req_qkv_bytes=req_qkv_bytes)
    if (
        _qkv_qk_rope_p2p_cute_failed
        or not _CUTE_DSL_AVAILABLE
        or ws is None
        or ws.world_size != WORLD_SIZE
        or max_payload_bytes > ws.qkv_slot_bytes
    ):
        raise R4P2PPreflightUnavailableError(
            f"qkv_qk_rope_p2p_cute_r4 unavailable (ws={ws is not None}, "
            f"req={req_qkv_bytes}, slot={ws.qkv_slot_bytes if ws else 0})."
        )

    my_h = int(head_counts[ws.rank])
    if total_seq == 0:
        return x.new_empty((3, 1, 0, my_h, HEAD_DIM)), None, None

    can_norm = bool(emit_norm_v2) and _can_emit_norm_v2(ws, max_payload_bytes, shard_rows, max_h)
    norm_trailer_off = (ws.qkv_slot_bytes - NORM_TRAILER_BYTES) if can_norm else 0
    eff_row_offset = sum(shard_rows[: ws.rank]) if row_offset < 0 else row_offset
    slot, peer_ptrs, elem_offset = ws.next_qkv_slot()

    if seq_len > 0:
        x_c = _ensure_aligned_contiguous(x)
        w_c = _ensure_aligned_contiguous(weight)
        wq_c = _ensure_aligned_contiguous(weight_q)
        wk_c = _ensure_aligned_contiguous(weight_k)
        cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
        sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
        cos_c = _ensure_aligned_contiguous(cos_f32)
        sin_c = _ensure_aligned_contiguous(sin_f32)
        head_route_dev = _get_head_route_dev(head_counts, x_c.device)
        fn = _get_compiled_r4(
            x_c.device,
            ws.rank,
            var_heads=var_heads,
            emit_norm_v2=can_norm,
        )
        fn(
            x_c,
            w_c,
            wq_c,
            wk_c,
            cos_c,
            sin_c,
            peer_ptrs,
            head_route_dev,
            int(eff_row_offset),
            int(total_seq),
            int(norm_trailer_off),
        )

    _hot_timing_qkv_pre_barrier(x.device)
    ws.handle.barrier(channel=slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    _hot_timing_qkv_post_barrier(x.device)

    n_elems = 3 * 1 * total_seq * my_h * HEAD_DIM
    qkv_view = ws.local_bf16[elem_offset : elem_offset + n_elems].view(
        3, 1, total_seq, my_h, HEAD_DIM
    )
    if can_norm:
        fused_partials = _norm_trailer_view_r4(ws, elem_offset, norm_trailer_off)
        rank_m_tiles = ws.get_rank_m_tiles(shard_rows)
        return qkv_view, fused_partials, rank_m_tiles
    return qkv_view, None, None


def qkv_qk_rope_p2p_cute_available() -> bool:
    """Return True when the SM100+ CuTe-DSL fused QKV+QK-Norm+RoPE+P2P kernel can run."""
    return (
        not _qkv_qk_rope_p2p_cute_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() >= 100
    )


def _get_compiled(device: torch.device, me_rank: int, heads_first: bool = True):
    key = (device.index, int(me_rank), bool(heads_first))
    fn = _cache.get(key)
    if fn is None:
        with torch.cuda.device(device):
            mac = 148 // CLUSTER_M
            try:
                mac = utils.HardwareInfo().get_max_active_clusters(CLUSTER_M)
            except Exception:
                pass
            op = FusedQKVNormRopeP2P(
                me_rank=me_rank,
                max_active_clusters=mac,
                cluster_m=CLUSTER_M,
                group_m=P2P_GROUP_M,
                heads_first=bool(heads_first),
            )
            s_sym = cute.sym_int()
            x_f = make_fake_compact_tensor(
                BF16, (s_sym, K_DIM), stride_order=(1, 0), assumed_align=16
            )
            w_f = make_fake_compact_tensor(
                BF16, (N_QKV, K_DIM), stride_order=(1, 0), assumed_align=16
            )
            wq_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
            wk_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
            cos_f = make_fake_compact_tensor(
                F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16
            )
            sin_f = make_fake_compact_tensor(
                F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16
            )
            peer_ptrs_f = make_fake_compact_tensor(Int64, (WORLD_SIZE,), assumed_align=16)
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                op,
                x_f,
                w_f,
                wq_f,
                wk_f,
                cos_f,
                sin_f,
                peer_ptrs_f,
                Int32(0),
                Int32(0),
                stream,
                options="--enable-tvm-ffi",
            )
            _cache[key] = fn
            logger.info(
                f"H3QkvP2PCute[rank={me_rank}]: compiled coalesced QKV+QK-Norm+RoPE+P2P "
                f"(world={WORLD_SIZE}, full_m_max={FULL_M_MAX_SEQ_LEN}, "
                f"group_m={P2P_GROUP_M}, n_stride={N_TILE_STRIDE}, "
                f"shift_nl={op.shift_nl}, smem_swiz_sC+st.cs.v4+early_tmem_release+variable-M)."
            )
    return fn


def _get_compiled_deleg(device: torch.device, me_rank: int):
    key = (device.index, int(me_rank))
    fn = _deleg_cache.get(key)
    if fn is None:
        with torch.cuda.device(device):
            mac = 148 // CLUSTER_M
            try:
                mac = utils.HardwareInfo().get_max_active_clusters(CLUSTER_M)
            except Exception:
                pass
            op = FusedQKVNormRopeP2PDeleg(
                me_rank=me_rank,
                max_active_clusters=mac,
                cluster_m=CLUSTER_M,
                group_m=P2P_GROUP_M,
            )
            s_sym = cute.sym_int()
            seg_sym = cute.sym_int()
            x_f = make_fake_compact_tensor(
                BF16, (s_sym, K_DIM), stride_order=(1, 0), assumed_align=16
            )
            w_f = make_fake_compact_tensor(
                BF16, (N_QKV, K_DIM), stride_order=(1, 0), assumed_align=16
            )
            wq_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
            wk_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
            cos_f = make_fake_compact_tensor(
                F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16
            )
            sin_f = make_fake_compact_tensor(
                F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16
            )
            peer_ptrs_f = make_fake_compact_tensor(Int64, (WORLD_SIZE,), assumed_align=16)
            head_meta_f = make_fake_compact_tensor(Int32, (NUM_HEADS * 6,), assumed_align=16)
            seg_meta_f = make_fake_compact_tensor(Int32, (seg_sym,), assumed_align=16)
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                op,
                x_f,
                w_f,
                wq_f,
                wk_f,
                cos_f,
                sin_f,
                peer_ptrs_f,
                head_meta_f,
                seg_meta_f,
                Int32(0),
                Int32(0),
                stream,
                options="--enable-tvm-ffi",
            )
            _deleg_cache[key] = fn
            logger.info(
                f"H3QkvP2PDelegCute[rank={me_rank}]: compiled delegated QKV+QK-Norm+RoPE+P2P "
                f"(world={WORLD_SIZE}, zero-extra-Q routing + SMEM K/V multicast, variable-M)."
            )
    return fn


def launch_qkv_qk_rope_p2p_deleg_hybrid(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    plan: H3FmhaDelegationPlan,
    eff_row_offset: int,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Run Stage 1 delegated QKV+QK-Norm+RoPE+P2P + Barrier 1; return zero-copy Wave-0 & Wave-1 views.

    - Wave 0 (when ``plan.local_ce_heads > 0``): NHD ``[1, S_valid, k_r, 128]`` zero-copy views
      for packed full native heads ``0..k_r-1`` destined for Copy-Engine 2D DMA.
    - Wave 1 (always): ragged ``[local_total_q, 1, 128]`` / ``[local_num_tasks * S_valid, 1, 128]``
      zero-copy views for remaining native heads ``k_r..6`` + delegated helper slices.
    """
    seq_len = x.shape[0]
    fn = _get_compiled_deleg(x.device, ws.rank)
    slot, peer_ptrs, elem_offset = ws.next_qkv_slot()
    if seq_len > 0:
        x_c = _ensure_aligned_contiguous(x)
        w_c = _ensure_aligned_contiguous(weight)
        wq_c = _ensure_aligned_contiguous(weight_q)
        wk_c = _ensure_aligned_contiguous(weight_k)
        cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
        sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
        cos_c = _ensure_aligned_contiguous(cos_f32)
        sin_c = _ensure_aligned_contiguous(sin_f32)
        eff_local_end = max(0, min(seq_len, plan.valid_seq_len - eff_row_offset))
        fn(
            x_c,
            w_c,
            wq_c,
            wk_c,
            cos_c,
            sin_c,
            peer_ptrs,
            plan.head_meta_dev,
            plan.seg_meta_dev,
            int(eff_row_offset),
            int(eff_local_end),
        )
    _hot_timing_qkv_pre_barrier(x.device)
    ws.handle.barrier(channel=slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    _hot_timing_qkv_post_barrier(x.device)

    w0_views: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    if plan.local_ce_heads > 0:
        k_r = plan.local_ce_heads
        w0_elems = k_r * plan.valid_seq_len * HEAD_DIM
        w0_q_s = elem_offset + plan.local_w0_q_base_tok * HEAD_DIM
        w0_k_s = elem_offset + plan.local_w0_k_base_tok * HEAD_DIM
        w0_v_s = elem_offset + plan.local_w0_v_base_tok * HEAD_DIM
        q_w0 = ws.local_bf16[w0_q_s : w0_q_s + w0_elems].view(1, plan.valid_seq_len, k_r, HEAD_DIM)
        k_w0 = ws.local_bf16[w0_k_s : w0_k_s + w0_elems].view(1, plan.valid_seq_len, k_r, HEAD_DIM)
        v_w0 = ws.local_bf16[w0_v_s : w0_v_s + w0_elems].view(1, plan.valid_seq_len, k_r, HEAD_DIM)
        w0_views = (q_w0, k_w0, v_w0)

    kv_tokens = plan.local_num_tasks * plan.valid_seq_len
    q_start = elem_offset + plan.local_w1_q_base_tok * HEAD_DIM
    q_end = q_start + plan.local_total_q * HEAD_DIM
    k_start = elem_offset + plan.local_k_base_tok * HEAD_DIM
    k_end = k_start + kv_tokens * HEAD_DIM
    v_start = elem_offset + plan.local_v_base_tok * HEAD_DIM
    v_end = v_start + kv_tokens * HEAD_DIM

    q_rag = ws.local_bf16[q_start:q_end].view(plan.local_total_q, 1, HEAD_DIM)
    k_rag = ws.local_bf16[k_start:k_end].view(kv_tokens, 1, HEAD_DIM)
    v_rag = ws.local_bf16[v_start:v_end].view(kv_tokens, 1, HEAD_DIM)
    return w0_views, (q_rag, k_rag, v_rag)


def _get_compiled_deleg_r5(device: torch.device, me_rank: int):
    """Compile Round-5 delegated QKV+QK-Norm+RoPE+P2P with atomic-free norm v2 trailer."""
    key = (device.index, int(me_rank))
    fn = _deleg_r5_cache.get(key)
    if fn is None:
        with torch.cuda.device(device):
            mac = 148 // CLUSTER_M
            try:
                mac = utils.HardwareInfo().get_max_active_clusters(CLUSTER_M)
            except Exception:
                pass
            op = FusedQKVNormRopeP2PDeleg(
                me_rank=me_rank,
                max_active_clusters=mac,
                cluster_m=CLUSTER_M,
                group_m=P2P_GROUP_M,
                emit_norm_v2=True,
            )
            s_sym = cute.sym_int()
            seg_sym = cute.sym_int()
            seg_cnt_sym = cute.sym_int()
            x_f = make_fake_compact_tensor(
                BF16, (s_sym, K_DIM), stride_order=(1, 0), assumed_align=16
            )
            w_f = make_fake_compact_tensor(
                BF16, (N_QKV, K_DIM), stride_order=(1, 0), assumed_align=16
            )
            wq_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
            wk_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
            cos_f = make_fake_compact_tensor(
                F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16
            )
            sin_f = make_fake_compact_tensor(
                F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16
            )
            peer_ptrs_f = make_fake_compact_tensor(Int64, (WORLD_SIZE,), assumed_align=16)
            head_meta_f = make_fake_compact_tensor(Int32, (NUM_HEADS * 6,), assumed_align=16)
            seg_meta_f = make_fake_compact_tensor(Int32, (seg_sym,), assumed_align=16)
            head_slot_f = make_fake_compact_tensor(Int32, (NUM_HEADS,), assumed_align=4)
            seg_slot_f = make_fake_compact_tensor(Int32, (seg_cnt_sym,), assumed_align=4)
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                op.call_r5_norm,
                x_f,
                w_f,
                wq_f,
                wk_f,
                cos_f,
                sin_f,
                peer_ptrs_f,
                head_meta_f,
                seg_meta_f,
                head_slot_f,
                seg_slot_f,
                Int32(0),
                Int32(0),
                Int64(0),
                stream,
                options="--enable-tvm-ffi",
            )
            _deleg_r5_cache[key] = fn
            logger.info(
                f"H3QkvP2PDelegR5Cute[rank={me_rank}]: compiled delegated QKV+QK-Norm+RoPE+P2P "
                f"+ atomic-free norm_v2 trailer (world={WORLD_SIZE}, symbolic S/seg)."
            )
    return fn


def launch_qkv_qk_rope_p2p_deleg_r5(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    plan: H3FmhaDelegationPlan,
    eff_row_offset: int,
    shard_rows: tuple[int, ...],
    *,
    emit_norm_v2: bool = True,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Round-5 Stage-1 delegated QKV+QK-Norm+RoPE+P2P + Barrier 1 with atomic-free norm v2 trailer.

    Returns ``((q_rag, k_rag, v_rag), fused_norm_partials, rank_m_tiles)`` ready for zero-scan
    ``certify_all_heads`` + Direct-MNNVL P2P ``forward_ragged_p2p``.
    """
    seq_len = x.shape[0]
    max_tasks = max(plan.per_rank_num_tasks) if plan.per_rank_num_tasks else plan.local_num_tasks
    can_norm = (
        bool(emit_norm_v2)
        and plan.head_slot_meta_dev is not None
        and plan.seg_slot_meta_dev is not None
        and _can_emit_norm_v2(ws, plan.max_slot_bytes, shard_rows, max_tasks)
    )
    norm_trailer_off = (ws.qkv_slot_bytes - NORM_TRAILER_BYTES) if can_norm else 0
    slot, peer_ptrs, elem_offset = ws.next_qkv_slot()

    if seq_len > 0:
        x_c = _ensure_aligned_contiguous(x)
        w_c = _ensure_aligned_contiguous(weight)
        wq_c = _ensure_aligned_contiguous(weight_q)
        wk_c = _ensure_aligned_contiguous(weight_k)
        cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
        sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
        cos_c = _ensure_aligned_contiguous(cos_f32)
        sin_c = _ensure_aligned_contiguous(sin_f32)
        eff_local_end = max(0, min(seq_len, plan.valid_seq_len - eff_row_offset))
        if can_norm:
            fn = _get_compiled_deleg_r5(x_c.device, ws.rank)
            fn(
                x_c,
                w_c,
                wq_c,
                wk_c,
                cos_c,
                sin_c,
                peer_ptrs,
                plan.head_meta_dev,
                plan.seg_meta_dev,
                plan.head_slot_meta_dev,
                plan.seg_slot_meta_dev,
                int(eff_row_offset),
                int(eff_local_end),
                int(norm_trailer_off),
            )
        else:
            fn = _get_compiled_deleg(x_c.device, ws.rank)
            fn(
                x_c,
                w_c,
                wq_c,
                wk_c,
                cos_c,
                sin_c,
                peer_ptrs,
                plan.head_meta_dev,
                plan.seg_meta_dev,
                int(eff_row_offset),
                int(eff_local_end),
            )

    _hot_timing_qkv_pre_barrier(x.device)
    ws.handle.barrier(channel=slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
    _hot_timing_qkv_post_barrier(x.device)

    kv_tokens = plan.local_num_tasks * plan.valid_seq_len
    q_start = elem_offset + plan.local_w1_q_base_tok * HEAD_DIM
    q_end = q_start + plan.local_total_q * HEAD_DIM
    k_start = elem_offset + plan.local_k_base_tok * HEAD_DIM
    k_end = k_start + kv_tokens * HEAD_DIM
    v_start = elem_offset + plan.local_v_base_tok * HEAD_DIM
    v_end = v_start + kv_tokens * HEAD_DIM

    q_rag = ws.local_bf16[q_start:q_end].view(plan.local_total_q, 1, HEAD_DIM)
    k_rag = ws.local_bf16[k_start:k_end].view(kv_tokens, 1, HEAD_DIM)
    v_rag = ws.local_bf16[v_start:v_end].view(kv_tokens, 1, HEAD_DIM)
    if can_norm:
        fused_partials = _norm_trailer_view_r4(ws, elem_offset, norm_trailer_off)
        rank_m_tiles = ws.get_rank_m_tiles(shard_rows)
        return (q_rag, k_rag, v_rag), fused_partials, rank_m_tiles
    return (q_rag, k_rag, v_rag), None, None


def launch_qkv_qk_rope_p2p_deleg(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    ws: _UlyssesP2PWorkspace,
    plan: H3FmhaDelegationPlan,
    eff_row_offset: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Stage 1 delegated QKV+QK-Norm+RoPE+P2P + Barrier 1; return zero-copy (Q,K,V)_rag."""
    _, w1_views = launch_qkv_qk_rope_p2p_deleg_hybrid(
        x, weight, weight_q, weight_k, cos, sin, ws, plan, eff_row_offset
    )
    return w1_views


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_qkv_qk_rope_p2p_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def qkv_qk_rope_p2p_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    heads_first: bool = True,
    row_offset: int = -1,
    s_total: int = -1,
    shard_rows_spec: str = "",
) -> torch.Tensor:
    """Fused QKV GEMM + QK-Norm + Partial RoPE + Coalesced symm_mem P2P scatter + barrier."""
    global _qkv_qk_rope_p2p_cute_failed
    if x.ndim != 2 or x.shape[1] != K_DIM:
        raise ValueError(f"Expected x [S, {K_DIM}], got {tuple(x.shape)}.")
    if weight.shape != (N_QKV, K_DIM):
        raise ValueError(f"Expected weight [{N_QKV}, {K_DIM}], got {tuple(weight.shape)}.")
    seq_len = x.shape[0]
    shard_rows = _parse_shard_rows_spec(shard_rows_spec, seq_len, WORLD_SIZE, group_name)
    total_seq = s_total if s_total >= 0 else sum(shard_rows)
    if total_seq == 0:
        return (
            x.new_empty((3, 1, HEADS_PER_RANK, 0, HEAD_DIM))
            if heads_first
            else x.new_empty((3, 1, 0, HEADS_PER_RANK, HEAD_DIM))
        )

    n_elems = 3 * 1 * HEADS_PER_RANK * total_seq * HEAD_DIM
    n_bytes = n_elems * 2
    ws = _get_workspace(group_name, x.device, req_qkv_bytes=n_bytes)
    if (
        not _qkv_qk_rope_p2p_cute_failed
        and _CUTE_DSL_AVAILABLE
        and ws is not None
        and ws.world_size == WORLD_SIZE
        and n_bytes <= ws.qkv_slot_bytes
        and x.is_cuda
        and weight.is_cuda
        and weight_q.is_cuda
        and weight_k.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and weight.device == x.device
        and weight_q.device == x.device
        and weight_k.device == x.device
        and cos.device == x.device
        and sin.device == x.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight_q.dtype == torch.bfloat16
        and weight_k.dtype == torch.bfloat16
        and weight_q.shape == (HEAD_DIM,)
        and weight_k.shape == (HEAD_DIM,)
        and cos.shape == (seq_len, ROT)
        and sin.shape == (seq_len, ROT)
        and torch.cuda.get_device_capability(x.device)[0] >= 10
    ):
        try:
            eff_row_offset = sum(shard_rows[: ws.rank]) if row_offset < 0 else row_offset
            slot, peer_ptrs, elem_offset = ws.next_qkv_slot()
            if seq_len > 0:
                x_c = _ensure_aligned_contiguous(x)
                w_c = _ensure_aligned_contiguous(weight)
                wq_c = _ensure_aligned_contiguous(weight_q)
                wk_c = _ensure_aligned_contiguous(weight_k)
                cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
                sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
                cos_c = _ensure_aligned_contiguous(cos_f32)
                sin_c = _ensure_aligned_contiguous(sin_f32)
                fn = _get_compiled(x_c.device, ws.rank, heads_first=bool(heads_first))
                fn(
                    x_c,
                    w_c,
                    wq_c,
                    wk_c,
                    cos_c,
                    sin_c,
                    peer_ptrs,
                    int(eff_row_offset),
                    int(total_seq),
                )
            _hot_timing_qkv_pre_barrier(x.device)
            ws.handle.barrier(channel=slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
            _hot_timing_qkv_post_barrier(x.device)
            view_shape = (
                (3, 1, HEADS_PER_RANK, total_seq, HEAD_DIM)
                if heads_first
                else (3, 1, total_seq, HEADS_PER_RANK, HEAD_DIM)
            )
            return ws.local_bf16[elem_offset : elem_offset + n_elems].view(*view_shape)
        except Exception as exc:
            _qkv_qk_rope_p2p_cute_failed = True
            if ws.world_size > 1:
                logger.error(
                    f"H3QkvP2PCute failed on rank {ws.rank}/{ws.world_size} after QKV slot reservation; "
                    f"failing coherently instead of local fallback that changes collective slot order: {exc}"
                )
                raise RuntimeError(
                    f"H3QkvP2PCute failed on rank {ws.rank}/{ws.world_size}: {exc}"
                ) from exc
            logger.warning(f"H3QkvP2PCute failed; falling back to unfused QKV + P2P scatter: {exc}")

    q_2d, k_2d, v_2d = qkv_qk_rope_cute(x, weight, weight_q, weight_k, cos, sin)
    return h3_ulysses_p2p_qkv(
        q_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM),
        k_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM),
        v_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM),
        group_name,
        bool(heads_first),
        WORLD_SIZE,
        row_offset,
        total_seq,
        shard_rows_spec,
    )


@qkv_qk_rope_p2p_cute.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    heads_first: bool = True,
    row_offset: int = -1,
    s_total: int = -1,
    shard_rows_spec: str = "",
) -> torch.Tensor:
    del weight, weight_q, weight_k, cos, sin, group_name, row_offset
    if s_total >= 0:
        total_seq = s_total
    elif shard_rows_spec:
        total_seq = sum(_parse_shard_rows_spec(shard_rows_spec, x.shape[0], WORLD_SIZE))
    else:
        total_seq = x.shape[0] * WORLD_SIZE
    return (
        x.new_empty((3, 1, HEADS_PER_RANK, total_seq, HEAD_DIM))
        if heads_first
        else x.new_empty((3, 1, total_seq, HEADS_PER_RANK, HEAD_DIM))
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ulysses_qkv_fmha_out_p2p_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def h3_ulysses_qkv_fmha_out_p2p(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    scale: float,
    row_offset: int = -1,
    s_total: int = -1,
    valid_seq_len: int = -1,
    shard_rows_spec: str = "",
) -> torch.Tensor:
    """Zero-recompile Ulysses-8 BF16 attention core (QKV+P2P -> FMHA -> Out+P2P).

    Dynamically dispatches to asymmetric FMHA Q-row delegation when an active
    ``H3FmhaDelegationPlan`` is published for ``group_name`` outside ``torch.compile``,
    and otherwise executes the exact ``combine-v2`` NHD FlashInfer P2P fast path.
    Fake shape depends strictly on ``x.shape[0]`` so TorchDynamo compiles one symbolic
    graph across all prompt lengths and delegation plans with zero graph breaks.
    """
    global _qkv_qk_rope_p2p_deleg_cute_failed
    local_rows = x.shape[0]
    shard_rows = _parse_shard_rows_spec(shard_rows_spec, local_rows, WORLD_SIZE, group_name)
    total_seq = s_total if s_total >= 0 else sum(shard_rows)
    if total_seq == 0:
        return x.new_empty((1, local_rows, NUM_HEADS, HEAD_DIM))

    eff_valid_seq = total_seq if valid_seq_len < 0 else min(valid_seq_len, total_seq)
    deleg_plan = get_active_fmha_delegation_plan(group_name)
    if deleg_plan is None and (fmha_delegation_enabled() or fmha_delegation_ce_heads() > 0):
        group = _GROUPS.get(group_name)
        if group is not None:
            deleg_plan = resolve_fmha_delegation_plan(
                group,
                x.device,
                valid_seq_len=eff_valid_seq,
                num_heads=NUM_HEADS,
                head_dim=HEAD_DIM,
                group_name=group_name,
            )

    if (
        deleg_plan is not None
        and deleg_plan.valid_seq_len == eff_valid_seq
        and deleg_plan.world_size == WORLD_SIZE
        and not _qkv_qk_rope_p2p_deleg_cute_failed
        and _CUTE_DSL_AVAILABLE
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight_q.dtype == torch.bfloat16
        and weight_k.dtype == torch.bfloat16
        and weight.device == x.device
        and weight_q.device == x.device
        and weight_k.device == x.device
        and cos.device == x.device
        and sin.device == x.device
        and weight_q.shape == (HEAD_DIM,)
        and weight_k.shape == (HEAD_DIM,)
        and cos.shape == (local_rows, ROT)
        and sin.shape == (local_rows, ROT)
        and torch.cuda.get_device_capability(x.device)[0] >= 10
    ):
        max_peer_rows = max(shard_rows) if shard_rows else 0
        max_out_bytes = max_peer_rows * NUM_HEADS * HEAD_DIM * 2
        ws = _get_workspace(
            group_name,
            x.device,
            req_qkv_bytes=deleg_plan.max_slot_bytes,
            req_out_bytes=max_out_bytes,
        )
        if (
            ws is not None
            and ws.world_size == WORLD_SIZE
            and deleg_plan.max_slot_bytes <= ws.qkv_slot_bytes
            and max_out_bytes <= ws.out_slot_bytes
        ):
            # Compile before touching workspace slots/barriers so any failure falls back
            # collectively on all ranks without barrier desynchronization.
            compiled_ok = True
            try:
                _get_compiled_deleg(x.device, ws.rank)
            except Exception as exc:  # noqa: BLE001
                _qkv_qk_rope_p2p_deleg_cute_failed = True
                compiled_ok = False
                if ws.world_size > 1:
                    logger.error(
                        f"H3QkvP2PDelegCute compilation failed on rank {ws.rank}/{ws.world_size}; "
                        f"failing coherently instead of local fallback that changes collective order: {exc}"
                    )
                    raise RuntimeError(
                        f"H3QkvP2PDelegCute compilation failed on rank {ws.rank}/{ws.world_size}: {exc}"
                    ) from exc
                logger.warning(
                    f"H3QkvP2PDelegCute compilation failed; falling back to uniform P2P: {exc}"
                )

            if compiled_ok:
                eff_row_offset = sum(shard_rows[: ws.rank]) if row_offset < 0 else row_offset
                exec_ctx = record_fmha_execution(
                    group_name=group_name,
                    world_size=WORLD_SIZE,
                    valid_seq_len=eff_valid_seq,
                    num_heads=NUM_HEADS,
                    num_sms=deleg_plan.num_sms,
                    plan=deleg_plan,
                )
                w0_views, (q_rag, k_rag, v_rag) = launch_qkv_qk_rope_p2p_deleg_hybrid(
                    x, weight, weight_q, weight_k, cos, sin, ws, deleg_plan, eff_row_offset
                )
                hot_fmha_record_start(x.device)
                ce_ctx = None
                if w0_views is not None and deleg_plan.local_ce_heads > 0:
                    q_w0, k_w0, v_w0 = w0_views
                    out_w0 = run_flashinfer_cute_dsl_sdpa(q_w0, k_w0, v_w0, scale)
                    ce_ctx = launch_ce_w0_scatter(out_w0, ws, deleg_plan, shard_rows)
                out_rag = run_flashinfer_cute_dsl_sdpa_deleg(q_rag, k_rag, v_rag, deleg_plan, scale)
                hot_fmha_record_end(x.device, exec_ctx)
                return h3_ulysses_p2p_out_deleg(
                    out_rag, ws, deleg_plan, shard_rows, local_rows, ce_ctx=ce_ctx
                )

    # Exact combine-v2 uniform-head FlashInfer NHD P2P fast path.
    exec_ctx = record_fmha_execution(
        group_name=group_name,
        world_size=WORLD_SIZE,
        valid_seq_len=eff_valid_seq,
        num_heads=NUM_HEADS,
        plan=None,
    )
    qkv = qkv_qk_rope_p2p_cute(
        x,
        weight,
        weight_q,
        weight_k,
        cos,
        sin,
        group_name,
        False,  # heads_first=False (zero-copy NHD for FlashInfer CuTe-DSL FMHA)
        row_offset,
        total_seq,
        shard_rows_spec,
    )
    qt = qkv[0][:, :eff_valid_seq, :, :]
    kt = qkv[1][:, :eff_valid_seq, :, :]
    vt = qkv[2][:, :eff_valid_seq, :, :]
    hot_fmha_record_start(x.device)
    out = flashinfer_cute_dsl_sdpa(qt, kt, vt, scale)
    hot_fmha_record_end(x.device, exec_ctx)
    return h3_ulysses_p2p_out(
        out,
        group_name,
        False,
        local_rows,
        WORLD_SIZE,
        shard_rows_spec,
    )


@h3_ulysses_qkv_fmha_out_p2p.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    scale: float,
    row_offset: int = -1,
    s_total: int = -1,
    valid_seq_len: int = -1,
    shard_rows_spec: str = "",
) -> torch.Tensor:
    del (
        weight,
        weight_q,
        weight_k,
        cos,
        sin,
        group_name,
        scale,
        row_offset,
        s_total,
        valid_seq_len,
        shard_rows_spec,
    )
    return x.new_empty((1, x.shape[0], NUM_HEADS, HEAD_DIM))
