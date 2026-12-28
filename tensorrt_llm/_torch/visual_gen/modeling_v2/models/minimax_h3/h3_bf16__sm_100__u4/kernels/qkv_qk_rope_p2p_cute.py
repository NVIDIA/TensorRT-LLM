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
  3. Full-M sweep (``eff_group_m = num_m_clusters`` for ``seq_len <= 5120``; above 5120,
     ``group_m=19`` for W=4 / ``group_m=8`` for W=8) + peer-interleaved N-tile swizzle:
     - W=4 (14 heads/rank, zero split-peer tiles): exact 4-peer Latin-square bijection on
       ``0..27`` so every 4 consecutive N-tiles hit all 4 peers and all ranks target distinct
       receivers concurrently.
     - W=8 (7 heads/rank): coprime stride ``N_TILE_STRIDE=11`` mod 28 (``+ shift_nl + g * 7``).
  4. Per-head single-peer draining ensures even split W=8 TILE_N=256 tiles (nl=3,10,17,24)
     drain each 32 KB head contiguously to one peer with zero straddling and zero prepack bloat.
"""

from typing import Any

import torch
import torch.distributed as dist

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
from .dit_attn_cute import needs_layer_wide_runtime_poly_cert, producer_norm_cert_env_enabled
from .ulysses_p2p_scatter import (
    _DEFAULT_TIMEOUT_MS,
    PRODUCER_NORM_MAX_HEADS,
    PRODUCER_NORM_MAX_M_TILES,
    _get_workspace,
    frac_qkv_slot_layout,
    get_registered_group,
    get_runtime_fmha_plan,
    get_runtime_token_shard,
    get_runtime_valid_seq_len,
    h3_ulysses_p2p_qkv,
    h3_ulysses_p2p_qkv_split,
    record_phase_a_end,
    record_phase_b_start,
    set_pending_split_qkv_slot,
)

SUPPORTED_WORLD_SIZES = (4, 8)
WORLD_SIZE = 8
HEADS_PER_RANK = NUM_HEADS // WORLD_SIZE  # 7 (W=8 default; W=4 uses 14 heads/rank)
P2P_GROUP_M = 8  # Fallback M-cluster group for W=8 when seq_len > FULL_M_MAX_SEQ_LEN
P2P_GROUP_M_BY_WORLD = {
    # W=4 at M=9440 (37 M-clusters): 19 M-clusters = 52.3 MB x (<42% of GB200's 126 MB L2),
    # 2 balanced M-bands (19 + 18) reading W_qkv only 2x while 76/19 = 4 concurrent N-tiles
    # saturate all 4 NVLink peers simultaneously.
    4: 19,
    8: P2P_GROUP_M,
}
FULL_M_MAX_SEQ_LEN = 5120  # <=55 MB x stays L2-resident on GB200's 126 MB L2 (1x W_qkv HBM read)
N_TILE_STRIDE = 11  # W=8 coprime stride mod 28 (gcd(11, 28) == 1)


def _w4_latin_square_nl(nl_raw, me_rank, group_idx):
    """Map ``nl_raw`` in ``0..27`` to a 4-peer Latin-square N-tile index in ``0..27``."""
    peer_step = nl_raw % 4
    sub_tile = nl_raw // 4
    peer = (peer_step + me_rank + 1 + group_idx) % 4
    return peer * 7 + sub_tile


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
    def _st_f32_cs(addr: Int64, val: Float32, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
            "st.global.cs.f32 [$0], $1;",
            "l,f",
            side=True,
            loc=loc,
            ip=ip,
        )

    def _tile_coord_swizzled(
        tile, num_m_clusters, group_m, shift_nl, world_size, me_rank, heads_per_rank
    ):
        # Sweep M-clusters within each group_m band (full num_m_clusters when seq_len <=
        # full_m_max_seq_len so W_qkv streams 1x from HBM while x stays L2-resident).
        # For W=4, 28 N-tiles/region = 4 peers x 7 tiles/peer: use an exact 4-peer Latin-square
        # bijection so every 4 consecutive N-tiles hit all 4 peers and all 4 ranks target distinct
        # receivers simultaneously. For W=8, use coprime stride 11 mod 28 (+ shift_nl + g*7).
        tiles_per_group = group_m * NUM_N_TILES
        g = tile // tiles_per_group
        first_m = g * group_m
        gm = cutlass.min(num_m_clusters - first_m, group_m)
        r = tile - g * tiles_per_group
        m_c = first_m + r % gm
        n_raw = r // gm
        region = n_raw // N_TILES_PER_REGION
        nl_raw = n_raw - region * N_TILES_PER_REGION
        if world_size == 4:
            nl = _w4_latin_square_nl(nl_raw, me_rank, g)
        else:
            nl = (nl_raw * N_TILE_STRIDE + shift_nl + g * heads_per_rank) % N_TILES_PER_REGION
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
    def _map_head_w4(head: Int32, o1: Int32, o2: Int32, o3: Int32):
        # Map global head index in [0, NUM_HEADS) to (peer_rank, local_head_idx, peer_head_count)
        # for arbitrary Ulysses-4 contiguous cutoffs (0, o1, o2, o3, NUM_HEADS).
        peer = Int32(0)
        h_start = Int32(0)
        pheads = o1
        if head >= o1:
            peer = Int32(1)
            h_start = o1
            pheads = o2 - o1
        if head >= o2:
            peer = Int32(2)
            h_start = o2
            pheads = o3 - o2
        if head >= o3:
            peer = Int32(3)
            h_start = o3
            pheads = Int32(NUM_HEADS) - o3
        return peer, head - h_start, pheads

    @cute.jit
    def _drain_head_to_peer_nhd(
        sc_base: Int32,
        peer_base: Int64,
        region: Int32,
        hloc: Int32,
        s_total: Int32,
        row_offset: Int32,
        peer_heads: Int32,
        seq_len: Int32,
        cta_m_blk: Int32,
        tidx: Int32,
    ):
        # Peer layout: [3, 1, S_total, peer_heads, D=128] (contiguous NHD per Q/K/V plane).
        lane_c = tidx % 16
        row_base = tidx // 16  # 0..7
        swiz_c = (lane_c + row_base) % 16
        smem_ptr = sc_base + row_base * 256 + swiz_c * 16
        row0 = cta_m_blk * 128 + row_base
        row_g0 = Int64(row_offset) + Int64(row0)
        dst_ptr = (
            peer_base
            + ((Int64(region) * Int64(s_total) + row_g0) * Int64(peer_heads) + Int64(hloc))
            * Int64(256)
            + Int64(lane_c * 16)
        )
        row_step_bytes = Int64(peer_heads) * Int64(8 * 256)
        for step in cutlass.range_constexpr(16):
            if row0 + step * 8 < seq_len:
                v4 = _ld_shared_v4(smem_ptr + step * 2048)
                _st_v4_cs(dst_ptr + Int64(step) * row_step_bytes, v4)

    @cute.jit
    def _drain_head_to_peer_nhd_split(
        sc_base: Int32,
        peer_base: Int64,
        region: Int32,
        hloc: Int32,
        s_total: Int32,
        row_offset: Int32,
        peer_heads: Int32,
        seq_len: Int32,
        cta_m_blk: Int32,
        tidx: Int32,
        tail_heads: cutlass.Constexpr,
    ):
        # Zero-copy 2-chunk contiguous NHD layout inside the same qkv_slot for both uniform
        # and heterogeneous per-peer head counts (`peer_heads`) and uneven rows (`s_total`,
        # `row_offset`):
        #   split_h0 = peer_heads - tail_heads
        #   hloc <  split_h0 -> chunk0 [3, 1, s_total, split_h0,   128] at peer_base + 0
        #   hloc >= split_h0 -> chunk1 [3, 1, s_total, tail_heads, 128] at
        #                       peer_base + 3 * s_total * split_h0 * 256
        lane_c = tidx % 16
        row_base = tidx // 16  # 0..7
        swiz_c = (lane_c + row_base) % 16
        smem_ptr = sc_base + row_base * 256 + swiz_c * 16
        row0 = cta_m_blk * 128 + row_base
        row_g0 = Int64(row_offset) + Int64(row0)
        split_h0 = peer_heads - Int32(tail_heads)
        if hloc < split_h0:
            dst_ptr = (
                peer_base
                + ((Int64(region) * Int64(s_total) + row_g0) * Int64(split_h0) + Int64(hloc))
                * Int64(256)
                + Int64(lane_c * 16)
            )
            row_step_bytes = Int64(split_h0) * Int64(8 * 256)
            for step in cutlass.range_constexpr(16):
                if row0 + step * 8 < seq_len:
                    v4 = _ld_shared_v4(smem_ptr + step * 2048)
                    _st_v4_cs(dst_ptr + Int64(step) * row_step_bytes, v4)
        else:
            chunk1_base = peer_base + Int64(3) * Int64(s_total) * Int64(split_h0) * Int64(256)
            h1_idx = hloc - split_h0
            dst_ptr = (
                chunk1_base
                + ((Int64(region) * Int64(s_total) + row_g0) * Int64(tail_heads) + Int64(h1_idx))
                * Int64(256)
                + Int64(lane_c * 16)
            )
            row_step_bytes = Int64(tail_heads) * Int64(8 * 256)
            for step in cutlass.range_constexpr(16):
                if row0 + step * 8 < seq_len:
                    v4 = _ld_shared_v4(smem_ptr + step * 2048)
                    _st_v4_cs(dst_ptr + Int64(step) * row_step_bytes, v4)

    @cute.jit
    def _map_head_w4_frac(head: Int32, o1: Int32, o2: Int32, o3: Int32, o4: Int32):
        # Map global head index in [0, NUM_HEADS) for hybrid fractional-Q Ulysses-4:
        #   head <  o4 -> integer Ulysses head on peer in {0..3}
        #   head >= o4 -> shared-Q head (is_shared=1, hloc=head-o4, pheads=NUM_HEADS-o4)
        is_shared = Int32(0)
        peer = Int32(0)
        h_start = Int32(0)
        pheads = o1
        if head >= o1:
            peer = Int32(1)
            h_start = o1
            pheads = o2 - o1
        if head >= o2:
            peer = Int32(2)
            h_start = o2
            pheads = o3 - o2
        if head >= o3:
            peer = Int32(3)
            h_start = o3
            pheads = o4 - o3
        if head >= o4:
            is_shared = Int32(1)
            peer = Int32(0)
            h_start = o4
            pheads = Int32(NUM_HEADS) - o4
        return is_shared, peer, head - h_start, pheads

    @cute.jit
    def _drain_head_to_peer_nhd_frac(
        sc_base: Int32,
        mPeerPtrs: cute.Tensor,
        is_shared: Int32,
        peer_base: Int64,
        region: Int32,
        hloc: Int32,
        s_total: Int32,
        row_offset: Int32,
        peer_heads: Int32,
        h_int_max: Int32,
        q1: Int32,
        q2: Int32,
        q3: Int32,
        q4: Int32,
        seq_len: Int32,
        cta_m_blk: Int32,
        tidx: Int32,
        me_rank: cutlass.Constexpr,
    ):
        # Hybrid fractional-Q slot layout on peer p:
        #   [0, 3*S*h_int_p*256):                 qkv_main [3, 1, S, h_int_p, 128]
        #   sh_base = 3*S*h_int_max*256:
        #   [sh_base, +S*h_sh*256):               k_sh [1, S, h_sh, 128] (4-peer multicast)
        #   [sh_base+S*h_sh*256, +S*h_sh*256):    v_sh [1, S, h_sh, 128] (4-peer multicast)
        #   [sh_base+2*S*h_sh*256, +q_p*h_sh*256):q_sh [1, q_p, h_sh, 128] (routed by q1..q4)
        lane_c = tidx % 16
        row_base = tidx // 16  # 0..7
        swiz_c = (lane_c + row_base) % 16
        smem_ptr = sc_base + row_base * 256 + swiz_c * 16
        row0 = cta_m_blk * 128 + row_base
        row_g0 = Int64(row_offset) + Int64(row0)
        if is_shared == 0:
            dst_ptr = (
                peer_base
                + ((Int64(region) * Int64(s_total) + row_g0) * Int64(peer_heads) + Int64(hloc))
                * Int64(256)
                + Int64(lane_c * 16)
            )
            row_step_bytes = Int64(peer_heads) * Int64(8 * 256)
            for step in cutlass.range_constexpr(16):
                if row0 + step * 8 < seq_len:
                    v4 = _ld_shared_v4(smem_ptr + step * 2048)
                    _st_v4_cs(dst_ptr + Int64(step) * row_step_bytes, v4)
        else:
            sh_base_bytes = Int64(3) * Int64(s_total) * Int64(h_int_max) * Int64(256)
            if region != 0:
                # K (region=1) / V (region=2): rank-rotated 4-peer multicast (compile-time index).
                p_rot0 = Int64(mPeerPtrs[cutlass.const_expr((me_rank + 1) % 4)])
                p_rot1 = Int64(mPeerPtrs[cutlass.const_expr((me_rank + 2) % 4)])
                p_rot2 = Int64(mPeerPtrs[cutlass.const_expr((me_rank + 3) % 4)])
                p_rot3 = Int64(mPeerPtrs[cutlass.const_expr(me_rank % 4)])
                kv_off_bytes = (
                    sh_base_bytes
                    + (
                        (Int64(region - 1) * Int64(s_total) + row_g0) * Int64(peer_heads)
                        + Int64(hloc)
                    )
                    * Int64(256)
                    + Int64(lane_c * 16)
                )
                row_step_bytes = Int64(peer_heads) * Int64(8 * 256)
                for step in cutlass.range_constexpr(16):
                    if row0 + step * 8 < seq_len:
                        v4 = _ld_shared_v4(smem_ptr + step * 2048)
                        off = kv_off_bytes + Int64(step) * row_step_bytes
                        _st_v4_cs(p_rot0 + off, v4)
                        _st_v4_cs(p_rot1 + off, v4)
                        _st_v4_cs(p_rot2 + off, v4)
                        _st_v4_cs(p_rot3 + off, v4)
            else:
                # Q (region=0): route each valid row_g < q4 to its single owning Q peer.
                p0 = Int64(mPeerPtrs[0])
                p1 = Int64(mPeerPtrs[1])
                p2 = Int64(mPeerPtrs[2])
                p3 = Int64(mPeerPtrs[3])
                q_section_base = sh_base_bytes + Int64(2) * Int64(s_total) * Int64(
                    peer_heads
                ) * Int64(256)
                for step in cutlass.range_constexpr(16):
                    r_loc = row0 + step * 8
                    if r_loc < seq_len:
                        row_g = row_offset + r_loc
                        if row_g < q4:
                            v4 = _ld_shared_v4(smem_ptr + step * 2048)
                            dst_base = p0
                            q_start = Int32(0)
                            if row_g >= q1:
                                dst_base = p1
                                q_start = q1
                            if row_g >= q2:
                                dst_base = p2
                                q_start = q2
                            if row_g >= q3:
                                dst_base = p3
                                q_start = q3
                            local_q_row = row_g - q_start
                            dst_q_ptr = (
                                dst_base
                                + q_section_base
                                + (Int64(local_q_row) * Int64(peer_heads) + Int64(hloc))
                                * Int64(256)
                                + Int64(lane_c * 16)
                            )
                            _st_v4_cs(dst_q_ptr, v4)

    class FusedQKVNormRopeP2P:
        def __init__(
            self,
            *,
            me_rank: int,
            world_size: int = WORLD_SIZE,
            num_ab_stage: int = AB_STAGES,
            group_m: int | None = None,
            full_m_max_seq_len: int = FULL_M_MAX_SEQ_LEN,
            max_active_clusters: int = 74,
            cluster_m: int = CLUSTER_M,
            heads_first: bool = True,
            tail_heads: int = 0,
            frac_mode: bool = False,
            emit_norm_max: bool = False,
        ):
            ws_int = int(world_size)
            if ws_int not in SUPPORTED_WORLD_SIZES or NUM_HEADS % ws_int != 0:
                raise ValueError(
                    f"Unsupported world_size={world_size}; expected one of {SUPPORTED_WORLD_SIZES}."
                )
            self.me_rank = int(me_rank)
            self.world_size = ws_int
            self.heads_per_rank = NUM_HEADS // ws_int
            self.heads_first = bool(heads_first)
            self.frac_mode = bool(frac_mode)
            if self.frac_mode and (ws_int != 4 or self.heads_first):
                raise ValueError("frac_mode=True requires world_size=4 and heads_first=False.")
            tail_int = int(tail_heads)
            if tail_int < 0 or tail_int >= NUM_HEADS:
                raise ValueError(
                    f"Expected 0 <= tail_heads < NUM_HEADS={NUM_HEADS}, got {tail_heads}."
                )
            if tail_int > 0 and self.heads_first:
                raise ValueError("tail_heads > 0 requires NHD layout (heads_first=False).")
            if self.frac_mode and tail_int > 0:
                raise ValueError("frac_mode=True is mutually exclusive with tail_heads > 0.")
            self.emit_norm_max = bool(emit_norm_max)
            if self.emit_norm_max and (self.frac_mode or self.heads_first or ws_int != 4):
                raise ValueError(
                    "emit_norm_max=True requires world_size=4, heads_first=False, and frac_mode=False."
                )
            self.tail_heads = tail_int
            self.shift_nl = (self.me_rank * self.heads_per_rank + 1) // 2
            self.full_m_max_seq_len = int(full_m_max_seq_len)
            self.acc_dtype = F32
            self.cluster_shape_mn = (cluster_m, 1)
            self.cluster_m = cluster_m
            self.a_policy = EVICT_LAST
            self.b_policy = EVICT_FIRST
            self.cluster_tile_m = 128 * cluster_m
            self.mma_tiler = (TILE_M, TILE_N, 64)
            self.num_ab_stage = num_ab_stage
            self.num_acc_stage = 2
            self.group_m = int(P2P_GROUP_M_BY_WORLD[ws_int] if group_m is None else group_m)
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
            o1: Int32,
            o2: Int32,
            o3: Int32,
            s_total: Int32,
            row_offset: Int32,
            o4: Int32,
            h_int_max: Int32,
            q1: Int32,
            q2: Int32,
            q3: Int32,
            q4: Int32,
            norm_byte_offset: Int64,
            valid_s_run: Int32,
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
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                seq_len,
                o1,
                o2,
                o3,
                s_total,
                row_offset,
                o4,
                h_int_max,
                q1,
                q2,
                q3,
                q4,
                norm_byte_offset,
                valid_s_run,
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
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            seq_len: Int32,
            o1: Int32,
            o2: Int32,
            o3: Int32,
            s_total: Int32,
            row_offset: Int32,
            o4: Int32,
            h_int_max: Int32,
            q1: Int32,
            q2: Int32,
            q3: Int32,
            q4: Int32,
            norm_byte_offset: Int64,
            valid_s_run: Int32,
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
            if cutlass.const_expr(self.emit_norm_max):
                sNormMax = smem.allocate_tensor(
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
            if seq_len <= self.full_m_max_seq_len:
                eff_group_m = num_m_clusters
            else:
                if cutlass.const_expr(self.world_size == 4):
                    if num_m_clusters > Int32(2 * self.group_m):
                        eff_group_m = (num_m_clusters + Int32(1)) // Int32(2)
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
                        tile,
                        num_m_clusters,
                        eff_group_m,
                        self.shift_nl,
                        self.world_size,
                        self.me_rank,
                        self.heads_per_rank,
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
                        tile,
                        num_m_clusters,
                        eff_group_m,
                        self.shift_nl,
                        self.world_size,
                        self.me_rank,
                        self.heads_per_rank,
                    )
                    region = n_t // N_TILES_PER_REGION
                    nl = n_t - region * N_TILES_PER_REGION
                    cta_m_blk = (
                        m_c * (self.cluster_m // 2) + pair_in_cluster
                    ) * 2 + mma_tile_coord_v
                    row_ld = cutlass.min(cta_m_blk * 128 + tidx, seq_len - 1)
                    acc_stage = acc_consumer_state.index

                    # Map the 2 heads in this TILE_N=256 tile to their (peer, plane, hloc, pheads)
                    # targets. For W=4, runtime cutoffs (o1, o2, o3) support both uniform
                    # (14, 28, 42) and uneven per-layer head rotation with zero extra copies.
                    head0 = nl * 2
                    head1 = head0 + 1
                    is_sh0 = Int32(0)
                    is_sh1 = Int32(0)
                    if cutlass.const_expr(self.frac_mode):
                        is_sh0, peer0, hloc0, pheads0 = _map_head_w4_frac(head0, o1, o2, o3, o4)
                        plane0 = region * pheads0 + hloc0
                        pbase0 = Int64(mPeerPtrs[peer0])

                        is_sh1, peer1, hloc1, pheads1 = _map_head_w4_frac(head1, o1, o2, o3, o4)
                        plane1 = region * pheads1 + hloc1
                        pbase1 = Int64(mPeerPtrs[peer1])
                    elif cutlass.const_expr(self.world_size == 4):
                        peer0, hloc0, pheads0 = _map_head_w4(head0, o1, o2, o3)
                        plane0 = region * pheads0 + hloc0
                        pbase0 = Int64(mPeerPtrs[peer0])

                        peer1, hloc1, pheads1 = _map_head_w4(head1, o1, o2, o3)
                        plane1 = region * pheads1 + hloc1
                        pbase1 = Int64(mPeerPtrs[peer1])
                    else:
                        peer0 = head0 // self.heads_per_rank
                        hloc0 = head0 - peer0 * self.heads_per_rank
                        plane0 = region * self.heads_per_rank + hloc0
                        pbase0 = Int64(mPeerPtrs[peer0])
                        pheads0 = Int32(self.heads_per_rank)

                        if cutlass.const_expr(self.heads_per_rank % 2 == 0):
                            hloc1 = hloc0 + 1
                            plane1 = plane0 + 1
                            pbase1 = pbase0
                            pheads1 = pheads0
                        else:
                            peer1 = head1 // self.heads_per_rank
                            hloc1 = head1 - peer1 * self.heads_per_rank
                            plane1 = region * self.heads_per_rank + hloc1
                            pbase1 = Int64(mPeerPtrs[peer1])
                            pheads1 = pheads0

                    is_shareds = [is_sh0, is_sh1]
                    pbases = [pbase0, pbase1]
                    planes = [plane0, plane1]
                    hlocs = [hloc0, hloc1]
                    pheads = [pheads0, pheads1]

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

                            if cutlass.const_expr(self.emit_norm_max):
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
                                if cutlass.const_expr(self.emit_norm_max):
                                    v_bf16 = rOwn.load().to(BF16).to(F32)
                                    row_sq = row_sq + (v_bf16 * v_bf16).reduce(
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
                            if cutlass.const_expr(self.emit_norm_max):
                                v_bf16 = rOwn.load().to(BF16).to(F32)
                                row_sq = row_sq + (v_bf16 * v_bf16).reduce(
                                    cute.ReductionOp.ADD, F32(0.0), 0
                                )
                                row_loc = cta_m_blk * 128 + tidx
                                if row_loc >= seq_len:
                                    row_sq = F32(0.0)
                                if row_offset + row_loc >= valid_s_run:
                                    row_sq = F32(0.0)
                                if not row_sq < F32.inf:
                                    row_sq = F32.inf
                                w_max = cute.arch.warp_reduction(row_sq, cute.arch.fmax)
                                if tidx % 32 == 0:
                                    sNormMax[warp_idx] = w_max
                            _stage_subtile_to_smem(rOwn, sc_base, tidx, 3)

                            # Release TMEM as soon as Head 1 is staged in sC so UMMA starts next
                            # tile while epilogue warps drain Head 1 over NVLink!
                            if cutlass.const_expr(h == 1):
                                cute.arch.fence_view_async_tmem_load()
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(acc_consumer_state)

                            epi_barrier.arrive_and_wait()
                            if cutlass.const_expr(self.emit_norm_max):
                                if tidx == 0:
                                    if cta_m_blk < Int32(PRODUCER_NORM_MAX_M_TILES) and hlocs[
                                        h
                                    ] < Int32(PRODUCER_NORM_MAX_HEADS):
                                        m01 = cute.arch.fmax(sNormMax[0], sNormMax[1])
                                        m23 = cute.arch.fmax(sNormMax[2], sNormMax[3])
                                        tile_max = cute.arch.fmax(m01, m23)
                                        norm_idx = (
                                            (Int64(hlocs[h]) * Int64(2) + Int64(region))
                                            * Int64(self.world_size)
                                            + Int64(self.me_rank)
                                        ) * Int64(PRODUCER_NORM_MAX_M_TILES) + Int64(cta_m_blk)
                                        _st_f32_cs(
                                            pbases[h] + norm_byte_offset + norm_idx * Int64(4),
                                            tile_max,
                                        )
                            if cutlass.const_expr(self.frac_mode):
                                _drain_head_to_peer_nhd_frac(
                                    sc_base,
                                    mPeerPtrs,
                                    is_shareds[h],
                                    pbases[h],
                                    region,
                                    hlocs[h],
                                    s_total,
                                    row_offset,
                                    pheads[h],
                                    h_int_max,
                                    q1,
                                    q2,
                                    q3,
                                    q4,
                                    seq_len,
                                    cta_m_blk,
                                    tidx,
                                    self.me_rank,
                                )
                            elif cutlass.const_expr(self.heads_first):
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
                            elif cutlass.const_expr(self.tail_heads > 0):
                                _drain_head_to_peer_nhd_split(
                                    sc_base,
                                    pbases[h],
                                    region,
                                    hlocs[h],
                                    s_total,
                                    row_offset,
                                    pheads[h],
                                    seq_len,
                                    cta_m_blk,
                                    tidx,
                                    self.tail_heads,
                                )
                            else:
                                _drain_head_to_peer_nhd(
                                    sc_base,
                                    pbases[h],
                                    region,
                                    hlocs[h],
                                    s_total,
                                    row_offset,
                                    pheads[h],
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
                            if cutlass.const_expr(self.frac_mode):
                                _drain_head_to_peer_nhd_frac(
                                    sc_base,
                                    mPeerPtrs,
                                    is_shareds[h],
                                    pbases[h],
                                    region,
                                    hlocs[h],
                                    s_total,
                                    row_offset,
                                    pheads[h],
                                    h_int_max,
                                    q1,
                                    q2,
                                    q3,
                                    q4,
                                    seq_len,
                                    cta_m_blk,
                                    tidx,
                                    self.me_rank,
                                )
                            elif cutlass.const_expr(self.heads_first):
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
                            elif cutlass.const_expr(self.tail_heads > 0):
                                _drain_head_to_peer_nhd_split(
                                    sc_base,
                                    pbases[h],
                                    region,
                                    hlocs[h],
                                    s_total,
                                    row_offset,
                                    pheads[h],
                                    seq_len,
                                    cta_m_blk,
                                    tidx,
                                    self.tail_heads,
                                )
                            else:
                                _drain_head_to_peer_nhd(
                                    sc_base,
                                    pbases[h],
                                    region,
                                    hlocs[h],
                                    s_total,
                                    row_offset,
                                    pheads[h],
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


_cache = {}
_qkv_qk_rope_p2p_cute_failed = False
_verified_compile_keys: set[tuple[str, tuple]] = set()


def reset_qkv_p2p_compile_state(group_name: str | None = None) -> None:
    """Clear coordinated compile-verification keys and reset the P2P fallback flag."""
    global _qkv_qk_rope_p2p_cute_failed
    if group_name is None:
        _verified_compile_keys.clear()
        _qkv_qk_rope_p2p_cute_failed = False
    else:
        for entry in [key for key in _verified_compile_keys if key[0] == group_name]:
            _verified_compile_keys.discard(entry)
        _qkv_qk_rope_p2p_cute_failed = False


def _make_qkv_p2p_shared_key(
    device: torch.device,
    *,
    heads_first: bool,
    world_size: int,
    tail_heads: int = 0,
    frac_mode: bool = False,
    emit_norm_max: bool = False,
) -> tuple:
    """Build a rank- and device-index-invariant compile coordination key across peer ranks."""
    arch = (
        tuple(int(v) for v in torch.cuda.get_device_capability(device))
        if (device.type == "cuda" and torch.cuda.is_available())
        else None
    )
    return (
        arch,
        bool(heads_first),
        int(world_size),
        int(tail_heads),
        bool(frac_mode),
        bool(emit_norm_max),
    )


def _coordinate_qkv_p2p_compile(
    group_name: str,
    shared_key: tuple,
    device: torch.device,
    world_size: int,
    compile_fn,
):
    """Coordinate QKV P2P compilation across all ranks before advancing any workspace slot.

    Fast path: once ``(group_name, shared_key)`` is in ``_verified_compile_keys``, calls
    ``compile_fn()`` directly (hitting ``_cache``) with zero collective overhead.
    First-use path: runs ``compile_fn()`` inside ``try/except`` and reduces ``local_ok`` via
    ``dist.all_reduce(MIN)`` on the registered Ulysses group so either every rank enters the
    P2P slot/barrier together or every rank disables fused P2P and takes the unfused fallback.
    """
    global _qkv_qk_rope_p2p_cute_failed
    verify_key = (group_name, shared_key)
    if verify_key in _verified_compile_keys:
        return compile_fn()

    fn = None
    local_ok = 0
    try:
        fn = compile_fn()
        local_ok = 1 if fn is not None else 0
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            f"H3QkvP2PCute compile failed locally (group={group_name!r}, key={shared_key}): {exc}"
        )
        fn = None
        local_ok = 0

    if world_size > 1 and dist.is_initialized():
        group = get_registered_group(group_name)
        flag = torch.tensor([local_ok], dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        all_ok = int(flag.item()) != 0
    else:
        all_ok = bool(local_ok)

    if not all_ok:
        _qkv_qk_rope_p2p_cute_failed = True
        return None

    _verified_compile_keys.add(verify_key)
    return fn


def qkv_qk_rope_p2p_cute_available() -> bool:
    """Return True when the SM100+ CuTe-DSL fused QKV+QK-Norm+RoPE+P2P kernel can run."""
    return (
        not _qkv_qk_rope_p2p_cute_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() >= 100
    )


def _get_compiled(
    device: torch.device,
    me_rank: int,
    heads_first: bool = True,
    world_size: int = WORLD_SIZE,
    group_m: int | None = None,
    full_m_max_seq_len: int | None = None,
    tail_heads: int = 0,
    frac_mode: bool = False,
    emit_norm_max: bool = False,
):
    ws_int = int(world_size)
    if ws_int not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"Unsupported world_size={world_size}; expected one of {SUPPORTED_WORLD_SIZES}."
        )
    tail_int = int(tail_heads)
    frac_bool = bool(frac_mode)
    emit_norm_bool = bool(emit_norm_max)
    eff_group_m = int(P2P_GROUP_M_BY_WORLD[ws_int] if group_m is None else group_m)
    eff_full_m_max = int(FULL_M_MAX_SEQ_LEN if full_m_max_seq_len is None else full_m_max_seq_len)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (
        dev_idx,
        int(me_rank),
        bool(heads_first),
        ws_int,
        eff_group_m,
        eff_full_m_max,
        tail_int,
        frac_bool,
        emit_norm_bool,
    )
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
                world_size=ws_int,
                max_active_clusters=mac,
                cluster_m=CLUSTER_M,
                group_m=eff_group_m,
                full_m_max_seq_len=eff_full_m_max,
                heads_first=bool(heads_first),
                tail_heads=tail_int,
                frac_mode=frac_bool,
                emit_norm_max=emit_norm_bool,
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
            peer_ptrs_f = make_fake_compact_tensor(Int64, (ws_int,), assumed_align=16)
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
                Int32(14),
                Int32(28),
                Int32(42),
                Int32(0),
                Int32(0),
                Int32(NUM_HEADS),
                Int32(14),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int64(0),
                Int32(0),
                stream,
                options="--enable-tvm-ffi",
            )
            _cache[key] = fn
            layout_tag = (
                "HND"
                if heads_first
                else (
                    "NHD_FRAC_SHARED_Q"
                    if frac_bool
                    else (f"NHD_SPLIT_TAIL{tail_int}" if tail_int > 0 else "NHD")
                )
            )
            if emit_norm_bool:
                layout_tag = f"{layout_tag}_NORMMAX"
            logger.info(
                f"H3QkvP2PCute[rank={me_rank}]: compiled coalesced QKV+QK-Norm+RoPE+P2P "
                f"(world={ws_int}, heads_per_rank={op.heads_per_rank}, layout={layout_tag}, "
                f"full_m_max={eff_full_m_max}, group_m={eff_group_m}, "
                f"shift_nl={op.shift_nl}, dynamic_w4_cutoffs=True, dynamic_row_offset=True, "
                f"emit_norm_max={emit_norm_bool})."
            )
    return fn


def get_compiled_qkv_p2p_count() -> int:
    """Return count of compiled QKV+QK-Norm+RoPE+P2P CuTe-DSL kernels."""
    return len(_cache)


def prewarm_qkv_qk_rope_p2p_cute(
    device: torch.device,
    me_rank: int,
    *,
    world_size: int = 4,
    tail_heads: int = 2,
    include_frac: bool = False,
) -> int:
    """Eagerly compile SM100 QKV+QK-Norm+RoPE+P2P CuTe-DSL kernel(s) outside request timing."""
    if (
        not _CUTE_DSL_AVAILABLE
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability(device)[0] < 10
    ):
        return len(_cache)
    ws_int = int(world_size)
    if ws_int not in SUPPORTED_WORLD_SIZES:
        return len(_cache)
    with torch.cuda.device(device):
        _get_compiled(
            device,
            int(me_rank),
            heads_first=False,
            world_size=ws_int,
            tail_heads=int(tail_heads),
            frac_mode=False,
            emit_norm_max=False,
        )
        if ws_int == 4 and producer_norm_cert_env_enabled():
            _get_compiled(
                device,
                int(me_rank),
                heads_first=False,
                world_size=4,
                tail_heads=int(tail_heads),
                frac_mode=False,
                emit_norm_max=True,
            )
        if include_frac and ws_int == 4:
            _get_compiled(
                device,
                int(me_rank),
                heads_first=False,
                world_size=4,
                tail_heads=0,
                frac_mode=True,
                emit_norm_max=False,
            )
    return len(_cache)


def _resolve_qkv_cutoffs(
    world_size: int, local_heads: int, o1: int, o2: int, o3: int
) -> tuple[int, int, int, int, int, int]:
    """Return ``(eff_local_heads, eff_o1, eff_o2, eff_o3, min_peer_heads, max_peer_heads)``."""
    base_h = NUM_HEADS // world_size
    if local_heads <= 0 and o1 == 0 and o2 == 0 and o3 == 0:
        return base_h, base_h, 2 * base_h, 3 * base_h, base_h, base_h
    if world_size != 4:
        raise ValueError(
            f"Uneven head cutoffs (local_heads={local_heads}, o=({o1},{o2},{o3})) require world_size=4."
        )
    if not (0 < o1 < o2 < o3 < NUM_HEADS):
        raise ValueError(
            f"Invalid Ulysses-4 cutoffs ({o1}, {o2}, {o3}); require 0 < o1 < o2 < o3 < {NUM_HEADS}."
        )
    counts = (o1, o2 - o1, o3 - o2, NUM_HEADS - o3)
    if local_heads <= 0 or local_heads not in counts:
        raise ValueError(
            f"local_heads={local_heads} incompatible with cutoffs ({o1}, {o2}, {o3}) -> counts {counts}."
        )
    return local_heads, o1, o2, o3, min(counts), max(counts)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_qkv_qk_rope_p2p_cute_u4",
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
    world_size: int = WORLD_SIZE,
    local_heads: int = 0,
    o1: int = 0,
    o2: int = 0,
    o3: int = 0,
    s_total: int = 0,
    row_offset: int = -1,
) -> torch.Tensor:
    """Fused QKV GEMM + QK-Norm + Partial RoPE + Coalesced symm_mem P2P scatter + barrier."""
    global _qkv_qk_rope_p2p_cute_failed
    if x.ndim != 2 or x.shape[1] != K_DIM:
        raise ValueError(f"Expected x [S, {K_DIM}], got {tuple(x.shape)}.")
    if weight.shape != (N_QKV, K_DIM):
        raise ValueError(f"Expected weight [{N_QKV}, {K_DIM}], got {tuple(weight.shape)}.")
    if world_size < 2 or NUM_HEADS % world_size != 0:
        raise ValueError(
            f"Expected world_size >= 2 dividing NUM_HEADS={NUM_HEADS}, got {world_size}."
        )
    eff_local_heads, eff_o1, eff_o2, eff_o3, _, max_peer_heads = _resolve_qkv_cutoffs(
        world_size, local_heads, o1, o2, o3
    )
    seq_len = x.shape[0]
    eff_s_total = int(s_total) if s_total > 0 else seq_len * world_size
    if seq_len == 0:
        return (
            x.new_empty((3, 1, eff_local_heads, eff_s_total, HEAD_DIM))
            if heads_first
            else x.new_empty((3, 1, eff_s_total, eff_local_heads, HEAD_DIM))
        )

    n_elems = 3 * 1 * eff_local_heads * eff_s_total * HEAD_DIM
    req_qkv_bytes = 3 * 1 * max_peer_heads * eff_s_total * HEAD_DIM * 2
    req_out_bytes = max((req_qkv_bytes + 2) // 3, seq_len * NUM_HEADS * HEAD_DIM * 2)
    ws = _get_workspace(
        group_name, x.device, req_qkv_bytes=req_qkv_bytes, req_out_bytes=req_out_bytes
    )
    if (
        not _qkv_qk_rope_p2p_cute_failed
        and _CUTE_DSL_AVAILABLE
        and world_size in SUPPORTED_WORLD_SIZES
        and ws is not None
        and ws.world_size == world_size
        and req_qkv_bytes <= ws.qkv_slot_bytes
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
        eff_row_offset = int(row_offset) if row_offset >= 0 else ws.rank * seq_len
        if eff_row_offset < 0 or eff_row_offset + seq_len > eff_s_total:
            raise ValueError(
                f"Invalid QKV P2P slice [{eff_row_offset}, {eff_row_offset + seq_len}) "
                f"for s_total={eff_s_total}."
            )
        shared_key = _make_qkv_p2p_shared_key(
            x.device,
            heads_first=bool(heads_first),
            world_size=world_size,
            tail_heads=0,
            frac_mode=False,
            emit_norm_max=False,
        )
        fn = _coordinate_qkv_p2p_compile(
            group_name,
            shared_key,
            x.device,
            world_size,
            lambda: _get_compiled(
                x.device, ws.rank, heads_first=bool(heads_first), world_size=world_size
            ),
        )
        if fn is not None:
            x_c = _ensure_aligned_contiguous(x)
            w_c = _ensure_aligned_contiguous(weight)
            wq_c = _ensure_aligned_contiguous(weight_q)
            wk_c = _ensure_aligned_contiguous(weight_k)
            cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
            sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
            cos_c = _ensure_aligned_contiguous(cos_f32)
            sin_c = _ensure_aligned_contiguous(sin_f32)
            slot, peer_ptrs, elem_offset = ws.next_qkv_slot()
            with torch.cuda.device(x_c.device):
                fn(
                    x_c,
                    w_c,
                    wq_c,
                    wk_c,
                    cos_c,
                    sin_c,
                    peer_ptrs,
                    eff_o1,
                    eff_o2,
                    eff_o3,
                    eff_s_total,
                    eff_row_offset,
                    NUM_HEADS,
                    max_peer_heads,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            ws.handle.barrier(channel=slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
            view_shape = (
                (3, 1, eff_local_heads, eff_s_total, HEAD_DIM)
                if heads_first
                else (3, 1, eff_s_total, eff_local_heads, HEAD_DIM)
            )
            return ws.local_bf16[elem_offset : elem_offset + n_elems].view(*view_shape)

    q_2d, k_2d, v_2d = qkv_qk_rope_cute(x, weight, weight_q, weight_k, cos, sin)
    return h3_ulysses_p2p_qkv(
        q_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM),
        k_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM),
        v_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM),
        group_name,
        bool(heads_first),
        world_size,
        local_heads,
        o1,
        o2,
        o3,
        eff_s_total,
        row_offset,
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
    world_size: int = WORLD_SIZE,
    local_heads: int = 0,
    o1: int = 0,
    o2: int = 0,
    o3: int = 0,
    s_total: int = 0,
    row_offset: int = -1,
) -> torch.Tensor:
    eff_local_heads = local_heads if local_heads > 0 else NUM_HEADS // world_size
    eff_s_total = s_total if s_total > 0 else x.shape[0] * world_size
    return (
        x.new_empty((3, 1, eff_local_heads, eff_s_total, HEAD_DIM))
        if heads_first
        else x.new_empty((3, 1, eff_s_total, eff_local_heads, HEAD_DIM))
    )


def _run_qkv_qk_rope_p2p_split_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    world_size: int = 4,
    tail_heads: int = 2,
    local_heads: int = 0,
    o1: int = 0,
    o2: int = 0,
    o3: int = 0,
    s_total: int = 0,
    row_offset: int = -1,
    layer_idx: int = -1,
    valid_seq_len: int = -1,
    max_rank_rows: int = 0,
    emit_norm_max: bool | None = None,
) -> tuple[int, int, int, int, int, torch.Tensor, tuple[int, int, int] | None]:
    """Shared impl for split QKV+QK-Norm+RoPE+P2P returning ``(slot, elem_offset, s_total, h_loc, tail_h, packed,
    producer_norm_meta)``.
    """
    global _qkv_qk_rope_p2p_cute_failed
    if x.ndim != 2 or x.shape[1] != K_DIM:
        raise ValueError(f"Expected x [S, {K_DIM}], got {tuple(x.shape)}.")
    if weight.shape != (N_QKV, K_DIM):
        raise ValueError(f"Expected weight [{N_QKV}, {K_DIM}], got {tuple(weight.shape)}.")
    if world_size != 4:
        raise ValueError(f"qkv_qk_rope_p2p_split_cute requires world_size=4, got {world_size}.")
    eff_local_heads, eff_o1, eff_o2, eff_o3, min_peer_heads, max_peer_heads = _resolve_qkv_cutoffs(
        world_size, local_heads, o1, o2, o3
    )
    if not (0 < tail_heads < min_peer_heads):
        raise ValueError(
            f"Expected 0 < tail_heads < min_peer_heads={min_peer_heads}, got {tail_heads}."
        )

    seq_len = x.shape[0]
    eff_s_total = int(s_total) if s_total > 0 else seq_len * world_size
    if seq_len == 0:
        return -1, 0, 0, eff_local_heads, int(tail_heads), x.new_empty((0,)), None

    n_elems = 3 * 1 * eff_local_heads * eff_s_total * HEAD_DIM
    req_qkv_bytes = 3 * 1 * max_peer_heads * eff_s_total * HEAD_DIM * 2
    req_out_bytes = max((req_qkv_bytes + 2) // 3, seq_len * NUM_HEADS * HEAD_DIM * 2)
    ws = _get_workspace(
        group_name, x.device, req_qkv_bytes=req_qkv_bytes, req_out_bytes=req_out_bytes
    )
    if (
        not _qkv_qk_rope_p2p_cute_failed
        and _CUTE_DSL_AVAILABLE
        and ws is not None
        and ws.world_size == world_size
        and req_qkv_bytes <= ws.qkv_slot_bytes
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
        eff_row_offset = int(row_offset) if row_offset >= 0 else ws.rank * seq_len
        if eff_row_offset < 0 or eff_row_offset + seq_len > eff_s_total:
            raise ValueError(
                f"Invalid QKV split P2P slice [{eff_row_offset}, {eff_row_offset + seq_len}) "
                f"for s_total={eff_s_total}."
            )
        eff_s_valid = (
            eff_s_total if int(valid_seq_len) < 0 else max(0, min(int(valid_seq_len), eff_s_total))
        )
        eff_max_rows = int(max_rank_rows) if int(max_rank_rows) > 0 else seq_len
        norm_byte_offset = ws.producer_norm_byte_offset(req_qkv_bytes)
        want_emit_norm = (
            bool(emit_norm_max)
            if emit_norm_max is not None
            else (
                producer_norm_cert_env_enabled()
                and layer_idx >= 0
                and eff_s_valid > 0
                and needs_layer_wide_runtime_poly_cert(
                    layer_idx,
                    eff_s_valid,
                    total_heads=NUM_HEADS,
                    device=x.device,
                )
            )
        )
        use_emit_norm = bool(
            want_emit_norm
            and norm_byte_offset >= 0
            and max_peer_heads <= PRODUCER_NORM_MAX_HEADS
            and ((eff_max_rows + 127) // 128) <= PRODUCER_NORM_MAX_M_TILES
        )
        shared_key = _make_qkv_p2p_shared_key(
            x.device,
            heads_first=False,
            world_size=world_size,
            tail_heads=tail_heads,
            frac_mode=False,
            emit_norm_max=use_emit_norm,
        )
        fn = _coordinate_qkv_p2p_compile(
            group_name,
            shared_key,
            x.device,
            world_size,
            lambda: _get_compiled(
                x.device,
                ws.rank,
                heads_first=False,
                world_size=world_size,
                tail_heads=tail_heads,
                emit_norm_max=use_emit_norm,
            ),
        )
        if fn is not None:
            x_c = _ensure_aligned_contiguous(x)
            w_c = _ensure_aligned_contiguous(weight)
            wq_c = _ensure_aligned_contiguous(weight_q)
            wk_c = _ensure_aligned_contiguous(weight_k)
            cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
            sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
            cos_c = _ensure_aligned_contiguous(cos_f32)
            sin_c = _ensure_aligned_contiguous(sin_f32)
            slot, peer_ptrs, elem_offset = ws.next_qkv_slot()
            with torch.cuda.device(x_c.device):
                fn(
                    x_c,
                    w_c,
                    wq_c,
                    wk_c,
                    cos_c,
                    sin_c,
                    peer_ptrs,
                    eff_o1,
                    eff_o2,
                    eff_o3,
                    eff_s_total,
                    eff_row_offset,
                    NUM_HEADS,
                    max_peer_heads,
                    0,
                    0,
                    0,
                    0,
                    norm_byte_offset if use_emit_norm else 0,
                    eff_s_valid if use_emit_norm else 0,
                )
            record_phase_a_end(group_name, layer_idx)
            ws.handle.barrier(channel=slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
            record_phase_b_start(group_name, layer_idx)
            packed = ws.local_bf16[elem_offset : elem_offset + n_elems]
            producer_norm_meta = (
                (int(slot), int(norm_byte_offset), int(eff_s_valid)) if use_emit_norm else None
            )
            return (
                slot,
                elem_offset,
                eff_s_total,
                eff_local_heads,
                int(tail_heads),
                packed,
                producer_norm_meta,
            )

    q_2d, k_2d, v_2d = qkv_qk_rope_cute(x, weight, weight_q, weight_k, cos, sin)
    packed = h3_ulysses_p2p_qkv_split(
        q_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM),
        k_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM),
        v_2d.view(1, seq_len, NUM_HEADS, HEAD_DIM),
        group_name,
        world_size,
        tail_heads,
        local_heads,
        o1,
        o2,
        o3,
        eff_s_total,
        row_offset,
    )
    return -1, 0, eff_s_total, eff_local_heads, int(tail_heads), packed, None


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_qkv_qk_rope_p2p_split_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def qkv_qk_rope_p2p_split_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    world_size: int = 4,
    tail_heads: int = 2,
    local_heads: int = 0,
    o1: int = 0,
    o2: int = 0,
    o3: int = 0,
    s_total: int = 0,
    row_offset: int = -1,
) -> torch.Tensor:
    """Zero-copy 2-chunk contiguous NHD fused QKV+QK-Norm+RoPE+P2P returning one packed 1D buffer.

    Jointly supports Ulysses-4 uniform or heterogeneous head cutoffs ``(o1, o2, o3)`` and
    uneven per-rank sequence shards ``(s_total, row_offset)``. Each peer ``p`` with ``h_p``
    heads receives two back-to-back contiguous NHD buffers inside its ``qkv_slot``:
      - ``qkv0``: ``[3, 1, eff_s_total, h_p - tail_heads, 128]``
      - ``qkv1``: ``[3, 1, eff_s_total, tail_heads,       128]``
    Returned as ONE flat 1D tensor of length ``3 * 1 * eff_s_total * eff_local_heads * 128``
    (unpacked into ``(qkv0, qkv1)`` outside the custom op via ``unpack_split_qkv`` so PyTorch's
    custom-op aliasing check never sees two outputs sharing ``ws.local_bf16`` storage).
    """
    _, _, _, _, _, packed, _ = _run_qkv_qk_rope_p2p_split_impl(
        x,
        weight,
        weight_q,
        weight_k,
        cos,
        sin,
        group_name,
        world_size,
        tail_heads,
        local_heads,
        o1,
        o2,
        o3,
        s_total,
        row_offset,
    )
    return packed


@qkv_qk_rope_p2p_split_cute.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    world_size: int = 4,
    tail_heads: int = 2,
    local_heads: int = 0,
    o1: int = 0,
    o2: int = 0,
    o3: int = 0,
    s_total: int = 0,
    row_offset: int = -1,
) -> torch.Tensor:
    del weight, weight_q, weight_k, cos, sin, group_name, tail_heads, o1, o2, o3, row_offset
    eff_local_heads = local_heads if local_heads > 0 else NUM_HEADS // world_size
    eff_s_total = s_total if s_total > 0 else x.shape[0] * world_size
    return x.new_empty((3 * 1 * eff_s_total * eff_local_heads * HEAD_DIM,))


def _fallback_frac_qkv_allgather(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    *,
    o1: int,
    o2: int,
    o3: int,
    o4: int,
    q_offsets: tuple[int, int, int, int, int],
    rank_offsets: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PyTorch/NCCL fallback for fractional-Q QKV exchange when symm_mem/CuTe is unavailable."""
    import torch.distributed as dist

    from .ulysses_p2p_scatter import _GROUPS

    group = _GROUPS[group_name]
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    q_2d, k_2d, v_2d = qkv_qk_rope_cute(x, weight, weight_q, weight_k, cos, sin)
    seq_len = x.shape[0]
    rank_rows = [int(rank_offsets[p + 1] - rank_offsets[p]) for p in range(world_size)]
    max_rows = max(rank_rows)
    qkv_loc = torch.stack(
        (
            q_2d.view(seq_len, NUM_HEADS, HEAD_DIM),
            k_2d.view(seq_len, NUM_HEADS, HEAD_DIM),
            v_2d.view(seq_len, NUM_HEADS, HEAD_DIM),
        ),
        dim=0,
    )  # [3, M_r, 56, 128]
    if seq_len < max_rows:
        pad = qkv_loc.new_zeros((3, max_rows - seq_len, NUM_HEADS, HEAD_DIM))
        qkv_send = torch.cat((qkv_loc, pad), dim=1).contiguous()
    else:
        qkv_send = qkv_loc.contiguous()
    gathered = [torch.empty_like(qkv_send) for _ in range(world_size)]
    dist.all_gather(gathered, qkv_send, group=group)
    full_qkv = torch.cat([gathered[p][:, : rank_rows[p]] for p in range(world_size)], dim=1)
    cuts = (0, o1, o2, o3, o4)
    h_start, h_end = cuts[rank], cuts[rank + 1]
    qkv_main = full_qkv[:, :, h_start:h_end, :].unsqueeze(1).contiguous()
    q_s, q_e = q_offsets[rank], q_offsets[rank + 1]
    q_sh = full_qkv[0, q_s:q_e, o4:, :].unsqueeze(0).contiguous()
    k_sh = full_qkv[1, :, o4:, :].unsqueeze(0).contiguous()
    v_sh = full_qkv[2, :, o4:, :].unsqueeze(0).contiguous()
    return qkv_main, q_sh, k_sh, v_sh


def _run_qkv_qk_rope_p2p_frac_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    *,
    o1: int,
    o2: int,
    o3: int,
    o4: int,
    h_int_local: int,
    h_int_max: int,
    local_head_offset: int,
    q_offsets: tuple[int, int, int, int, int],
    s_total: int,
    row_offset: int,
    rank_offsets: tuple[int, ...],
    layer_idx: int = -1,
) -> tuple[Any, ...]:
    """Fused QKV+QK-Norm+RoPE+P2P for hybrid fractional-Q (integer heads + shared-Q heads)."""
    global _qkv_qk_rope_p2p_cute_failed
    if x.ndim != 2 or x.shape[1] != K_DIM:
        raise ValueError(f"Expected x [S, {K_DIM}], got {tuple(x.shape)}.")
    if weight.shape != (N_QKV, K_DIM):
        raise ValueError(f"Expected weight [{N_QKV}, {K_DIM}], got {tuple(weight.shape)}.")
    h_shared = NUM_HEADS - int(o4)
    if not (0 < o1 < o2 < o3 < o4 < NUM_HEADS) or h_shared <= 0:
        raise ValueError(
            f"Invalid frac cutoffs ({o1}, {o2}, {o3}, {o4}) for NUM_HEADS={NUM_HEADS}."
        )

    seq_len = x.shape[0]
    eff_s_total = int(s_total) if s_total > 0 else seq_len * 4
    q1, q2, q3, q4 = int(q_offsets[1]), int(q_offsets[2]), int(q_offsets[3]), int(q_offsets[4])
    q_lens = (q1, q2 - q1, q3 - q2, q4 - q3)
    q_max = max(q_lens)

    _, _, _, _, _, req_qkv_bytes = frac_qkv_slot_layout(
        s_total=eff_s_total,
        h_int_local=h_int_local,
        h_int_max=h_int_max,
        h_shared=h_shared,
        q_len_local=q_max,
        q_max=q_max,
        head_dim=HEAD_DIM,
    )
    req_out_bytes = max((req_qkv_bytes + 2) // 3, seq_len * NUM_HEADS * HEAD_DIM * 2)
    ws = _get_workspace(
        group_name, x.device, req_qkv_bytes=req_qkv_bytes, req_out_bytes=req_out_bytes
    )
    if (
        not _qkv_qk_rope_p2p_cute_failed
        and _CUTE_DSL_AVAILABLE
        and ws is not None
        and ws.world_size == 4
        and req_qkv_bytes <= ws.qkv_slot_bytes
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
        eff_row_offset = int(row_offset) if row_offset >= 0 else ws.rank * seq_len
        if eff_row_offset < 0 or eff_row_offset + seq_len > eff_s_total:
            raise ValueError(
                f"Invalid QKV frac P2P slice [{eff_row_offset}, {eff_row_offset + seq_len}) "
                f"for s_total={eff_s_total}."
            )
        shared_key = _make_qkv_p2p_shared_key(
            x.device,
            heads_first=False,
            world_size=4,
            tail_heads=0,
            frac_mode=True,
            emit_norm_max=False,
        )
        fn = _coordinate_qkv_p2p_compile(
            group_name,
            shared_key,
            x.device,
            4,
            lambda: _get_compiled(
                x.device,
                ws.rank,
                heads_first=False,
                world_size=4,
                tail_heads=0,
                frac_mode=True,
            ),
        )
        if fn is not None:
            x_c = _ensure_aligned_contiguous(x)
            w_c = _ensure_aligned_contiguous(weight)
            wq_c = _ensure_aligned_contiguous(weight_q)
            wk_c = _ensure_aligned_contiguous(weight_k)
            cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
            sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
            cos_c = _ensure_aligned_contiguous(cos_f32)
            sin_c = _ensure_aligned_contiguous(sin_f32)
            slot, peer_ptrs, elem_offset = ws.next_qkv_slot()
            with torch.cuda.device(x_c.device):
                fn(
                    x_c,
                    w_c,
                    wq_c,
                    wk_c,
                    cos_c,
                    sin_c,
                    peer_ptrs,
                    int(o1),
                    int(o2),
                    int(o3),
                    eff_s_total,
                    eff_row_offset,
                    int(o4),
                    int(h_int_max),
                    q1,
                    q2,
                    q3,
                    q4,
                    0,
                    0,
                )
            record_phase_a_end(group_name, layer_idx)
            ws.handle.barrier(channel=slot, timeout_ms=_DEFAULT_TIMEOUT_MS)
            record_phase_b_start(group_name, layer_idx)
            return (
                "frac",
                slot,
                elem_offset,
                eff_s_total,
                int(h_int_local),
                int(h_int_max),
                int(h_shared),
                int(o4),
                q_offsets,
                int(local_head_offset),
                None,
            )

    record_phase_a_end(group_name, layer_idx)
    fallback_qkv = _fallback_frac_qkv_allgather(
        x,
        weight,
        weight_q,
        weight_k,
        cos,
        sin,
        group_name,
        o1=int(o1),
        o2=int(o2),
        o3=int(o3),
        o4=int(o4),
        q_offsets=q_offsets,
        rank_offsets=rank_offsets,
    )
    record_phase_b_start(group_name, layer_idx)
    return (
        "frac",
        -1,
        0,
        eff_s_total,
        int(h_int_local),
        int(h_int_max),
        int(h_shared),
        int(o4),
        q_offsets,
        int(local_head_offset),
        fallback_qkv,
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_qkv_qk_rope_p2p_split_slot_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def qkv_qk_rope_p2p_split_slot_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    world_size: int = 4,
    tail_heads: int = 2,
    local_heads: int = 0,
    o1: int = 0,
    o2: int = 0,
    o3: int = 0,
    layer_idx: int = -1,
) -> torch.Tensor:
    """Zero-guard unified QKV+QK-Norm+RoPE+P2P slot handoff for split OR fractional-Q FMHA.

    Reads request-varying uneven shard ``(s_total, row_offset, valid_seq_len)`` AND any active
    opaque runtime FMHA plan ``get_runtime_fmha_plan(group_name, layer_idx)`` strictly inside
    the custom op, returning a constant-shape ``(1,)`` uint8 ordering token so ``torch.compile``
    never specializes on ``S_padded``, ``rank_rows``, ``o1..o4``, ``h_shared``, or ``q_offsets``.
    """
    token_shard = get_runtime_token_shard(
        group_name, local_rows=x.shape[0], batch=1, world_size=world_size
    )
    eff_s_total = int(token_shard.s_total) if token_shard is not None else x.shape[0] * world_size
    eff_row_offset = int(token_shard.row_offset) if token_shard is not None else -1
    plan = get_runtime_fmha_plan(group_name, layer_idx) if world_size == 4 else None

    if plan is not None and plan.h_shared > 0:
        rt_valid = get_runtime_valid_seq_len(group_name)
        eff_s_valid = rt_valid if (0 < rt_valid <= eff_s_total) else eff_s_total
        rank_offsets = (
            token_shard.rank_offsets
            if token_shard is not None
            else tuple(p * x.shape[0] for p in range(world_size + 1))
        )
        q_offsets = plan.resolve_q_offsets(eff_s_valid, rank_offsets)
        entry = _run_qkv_qk_rope_p2p_frac_impl(
            x,
            weight,
            weight_q,
            weight_k,
            cos,
            sin,
            group_name,
            o1=plan.o1,
            o2=plan.o2,
            o3=plan.o3,
            o4=plan.o4,
            h_int_local=plan.local_h_int,
            h_int_max=plan.h_int_max,
            local_head_offset=plan.local_head_offset,
            q_offsets=q_offsets,
            s_total=eff_s_total,
            row_offset=eff_row_offset,
            rank_offsets=rank_offsets,
            layer_idx=layer_idx,
        )
        set_pending_split_qkv_slot(group_name, entry)
        return x.new_empty((1,), dtype=torch.uint8)

    eff_tail = tail_heads
    eff_local_h = local_heads
    eff_o1, eff_o2, eff_o3 = o1, o2, o3
    eff_head_off_override = -1
    if plan is not None:
        eff_o1, eff_o2, eff_o3 = plan.o1, plan.o2, plan.o3
        eff_local_h = plan.local_h_int
        eff_head_off_override = plan.local_head_offset
        if plan.tail_heads > 0:
            eff_tail = plan.tail_heads

    eff_valid_seq = get_runtime_valid_seq_len(group_name)
    eff_max_rank_rows = int(token_shard.max_rows) if token_shard is not None else int(x.shape[0])
    (
        slot,
        elem_offset,
        resolved_s_total,
        resolved_local_heads,
        resolved_tail_heads,
        packed,
        producer_norm_meta,
    ) = _run_qkv_qk_rope_p2p_split_impl(
        x,
        weight,
        weight_q,
        weight_k,
        cos,
        sin,
        group_name,
        world_size,
        eff_tail,
        eff_local_h,
        eff_o1,
        eff_o2,
        eff_o3,
        eff_s_total if token_shard is not None else 0,
        eff_row_offset,
        layer_idx,
        valid_seq_len=eff_valid_seq,
        max_rank_rows=eff_max_rank_rows,
    )
    set_pending_split_qkv_slot(
        group_name,
        (
            slot,
            elem_offset,
            resolved_s_total,
            resolved_local_heads,
            resolved_tail_heads,
            packed,
            eff_head_off_override,
            producer_norm_meta,
        ),
    )
    return x.new_empty((1,), dtype=torch.uint8)


@qkv_qk_rope_p2p_split_slot_cute.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    world_size: int = 4,
    tail_heads: int = 2,
    local_heads: int = 0,
    o1: int = 0,
    o2: int = 0,
    o3: int = 0,
    layer_idx: int = -1,
) -> torch.Tensor:
    del weight, weight_q, weight_k, cos, sin, group_name, world_size
    del tail_heads, local_heads, o1, o2, o3, layer_idx
    return x.new_empty((1,), dtype=torch.uint8)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_qkv_qk_rope_p2p_frac_slot_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def qkv_qk_rope_p2p_frac_slot_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    o1: int,
    o2: int,
    o3: int,
    o4: int,
    h_int_local: int,
    h_int_max: int,
    local_head_offset: int,
    q1: int,
    q2: int,
    q3: int,
    q4: int,
    s_total: int = 0,
    row_offset: int = -1,
    layer_idx: int = -1,
) -> torch.Tensor:
    """Explicit fractional-Q QKV+QK-Norm+RoPE+P2P slot custom op (parity & microbench entry)."""
    token_shard = get_runtime_token_shard(group_name, local_rows=x.shape[0], batch=1, world_size=4)
    eff_s_total = (
        int(s_total)
        if s_total > 0
        else (int(token_shard.s_total) if token_shard is not None else x.shape[0] * 4)
    )
    eff_row_offset = (
        int(row_offset)
        if row_offset >= 0
        else (int(token_shard.row_offset) if token_shard is not None else -1)
    )
    rank_offsets = (
        token_shard.rank_offsets
        if token_shard is not None
        else tuple(p * x.shape[0] for p in range(5))
    )
    q_offsets = (0, int(q1), int(q2), int(q3), int(q4))
    entry = _run_qkv_qk_rope_p2p_frac_impl(
        x,
        weight,
        weight_q,
        weight_k,
        cos,
        sin,
        group_name,
        o1=int(o1),
        o2=int(o2),
        o3=int(o3),
        o4=int(o4),
        h_int_local=int(h_int_local),
        h_int_max=int(h_int_max),
        local_head_offset=int(local_head_offset),
        q_offsets=q_offsets,
        s_total=eff_s_total,
        row_offset=eff_row_offset,
        rank_offsets=rank_offsets,
        layer_idx=int(layer_idx),
    )
    set_pending_split_qkv_slot(group_name, entry)
    return x.new_empty((1,), dtype=torch.uint8)


@qkv_qk_rope_p2p_frac_slot_cute.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group_name: str,
    o1: int,
    o2: int,
    o3: int,
    o4: int,
    h_int_local: int,
    h_int_max: int,
    local_head_offset: int,
    q1: int,
    q2: int,
    q3: int,
    q4: int,
    s_total: int = 0,
    row_offset: int = -1,
    layer_idx: int = -1,
) -> torch.Tensor:
    del weight, weight_q, weight_k, cos, sin, group_name
    del o1, o2, o3, o4, h_int_local, h_int_max, local_head_offset
    del q1, q2, q3, q4, s_total, row_offset, layer_idx
    return x.new_empty((1,), dtype=torch.uint8)


try:  # Enforce strict Inductor ordering for slot-handoff QKV P2P custom ops on PyTorch 2.6+.
    from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

    _register_effectful_op(
        torch.ops.trtllm.minimax_h3_v2_qkv_qk_rope_p2p_split_slot_cute_u4.default,
        _EffectType.ORDERED,
    )
    _register_effectful_op(
        torch.ops.trtllm.minimax_h3_v2_qkv_qk_rope_p2p_frac_slot_cute_u4.default,
        _EffectType.ORDERED,
    )
except Exception:  # noqa: BLE001
    pass
