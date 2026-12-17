# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""In-kernel split-KV reducers (Cluster-DSMEM and 16-warp L2 fused)."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass.experimental import primitives as prims

from .config import Nvfp4PrimsConfig
from .ptx_intrinsics import (
    bf16x2_fma8_accum,
    ld_dsmem_f32,
    ld_dsmem_v4_b32,
    ld_global_v4_b32,
    scale_pack8_o_bf16,
    st_global_v4_b32_cs,
    st_shared_f32,
)


@cute.jit
def fused_split_kv_reduce_16w(
    warp_idx: Int32,
    lane: Int32,
    cur_route: Int32,
    cur_hk: Int32,
    cur_q_off: Int32,
    cur_q_len: Int32,
    active_splits: Int32,
    runtime_q_cap_rows: Int32,
    o_ptr: cute.Pointer,
    partial_o_ptr: cute.Pointer,
    partial_stats_ptr: cute.Pointer,
    slot_base_in: Int64,
    split_idx_in: Int32,
    *,
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
) -> None:
    """16-warp (512-thread) warp-parallel fused L2 split-KV reduction for ALL G >= 1.

    Each of the 16 warps reduces 1 row per pass across 1..8 passes (G=1: 1 pass,
    Q64: up to 4 passes, Q128: up to 8 passes), eliminating standalone reduction.py.
    """
    total_valid_rows = cur_q_len * Int32(cfg.heads_q_per_kv)
    slot_base = slot_base_in
    split_row_stride = Int64(runtime_q_cap_rows)
    col_byte_off = Int64(lane * 16)  # 32 lanes x 16 B = 512 B (256 BF16)
    split_byte_stride = split_row_stride * Int64(512)
    base_slot0_o64 = (
        partial_o_ptr.toint() + slot_base * split_byte_stride + col_byte_off
    )
    base_slot_lse64 = partial_stats_ptr.toint() + (
        slot_base + Int64(lane)
    ) * split_row_stride * Int64(4)
    n_passes = (
        (cfg.heads_q_per_kv + 15) // 16 if cfg.is_direct_q1 else (cfg.tile_q // 16)
    )

    for pass_i in cutlass.range_constexpr(n_passes):
        r_idx = Int32(pass_i * 16) + warp_idx
        if r_idx < total_valid_rows:
            # Pass 1: parallel LSE load across lanes 0..active_splits-1 (1 L2 trip!)
            lse_lane = Float32(-Float32.inf)
            if lane < active_splits:
                lse_p = cutlass.inttoptr(
                    base_slot_lse64 + Int64(r_idx) * Int64(4),
                    mem_space=1,
                    dtype=Float32,
                )
                lse_lane = lse_p.load(alignment=4)

            max_bfly_s = 32
            m_max = lse_lane
            for bi in cutlass.range_constexpr(5):
                if cutlass.const_expr((16 >> bi) < max_bfly_s):
                    peer = Float32(
                        prims.shfl_sync(
                            thread_mask=0xFFFFFFFF,
                            val=m_max,
                            offset=(16 >> bi),
                            mask_and_clamp=0x1F,
                            kind=prims.Shfl.BFLY,
                        )
                    )
                    m_max = cute.math.max(m_max, peer, ftz=True)

            w_lane = Float32(0.0)
            if (lane < active_splits) & (lse_lane > Float32(-1.0e30)):
                w_lane = cute.math.exp2(lse_lane - m_max, fastmath=True)

            w_sum = w_lane
            for bi in cutlass.range_constexpr(5):
                if cutlass.const_expr((16 >> bi) < max_bfly_s):
                    peer_w = Float32(
                        prims.shfl_sync(
                            thread_mask=0xFFFFFFFF,
                            val=w_sum,
                            offset=(16 >> bi),
                            mask_and_clamp=0x1F,
                            kind=prims.Shfl.BFLY,
                        )
                    )
                    w_sum = w_sum + peer_w

            inv_sum = cute.math.rcp(
                cute.math.max(w_sum, Float32(1.0e-12), ftz=True), approx=True
            )
            norm_w_lane = w_lane * inv_sum

            # Pass 2: 4-way pipelined coalesced L2 loads across splits
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            a2 = Float32(0.0)
            a3 = Float32(0.0)
            a4 = Float32(0.0)
            a5 = Float32(0.0)
            a6 = Float32(0.0)
            a7 = Float32(0.0)

            slot0_addr64 = base_slot0_o64 + Int64(r_idx) * Int64(512)

            n_full4 = active_splits >> Int32(2)
            for g4 in cutlass.range(n_full4, unroll=1):
                sp0 = g4 << Int32(2)
                w0 = Float32(
                    prims.shfl_sync(
                        0xFFFFFFFF, norm_w_lane, sp0 + Int32(0), 0x1F, prims.Shfl.IDX
                    )
                )
                w1 = Float32(
                    prims.shfl_sync(
                        0xFFFFFFFF, norm_w_lane, sp0 + Int32(1), 0x1F, prims.Shfl.IDX
                    )
                )
                w2 = Float32(
                    prims.shfl_sync(
                        0xFFFFFFFF, norm_w_lane, sp0 + Int32(2), 0x1F, prims.Shfl.IDX
                    )
                )
                w3 = Float32(
                    prims.shfl_sync(
                        0xFFFFFFFF, norm_w_lane, sp0 + Int32(3), 0x1F, prims.Shfl.IDX
                    )
                )
                b0 = slot0_addr64 + Int64(sp0) * split_byte_stride
                q00, q01, q02, q03 = ld_global_v4_b32(b0)
                q10, q11, q12, q13 = ld_global_v4_b32(b0 + split_byte_stride)
                q20, q21, q22, q23 = ld_global_v4_b32(b0 + split_byte_stride * Int64(2))
                q30, q31, q32, q33 = ld_global_v4_b32(b0 + split_byte_stride * Int64(3))
                a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                    q00, q01, q02, q03, w0, a0, a1, a2, a3, a4, a5, a6, a7
                )
                a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                    q10, q11, q12, q13, w1, a0, a1, a2, a3, a4, a5, a6, a7
                )
                a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                    q20, q21, q22, q23, w2, a0, a1, a2, a3, a4, a5, a6, a7
                )
                a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                    q30, q31, q32, q33, w3, a0, a1, a2, a3, a4, a5, a6, a7
                )

            rem_start = n_full4 << Int32(2)
            rem = active_splits - rem_start
            if rem == Int32(1):
                w0 = Float32(
                    prims.shfl_sync(
                        0xFFFFFFFF, norm_w_lane, rem_start, 0x1F, prims.Shfl.IDX
                    )
                )
                q00, q01, q02, q03 = ld_global_v4_b32(
                    slot0_addr64 + Int64(rem_start) * split_byte_stride
                )
                a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                    q00, q01, q02, q03, w0, a0, a1, a2, a3, a4, a5, a6, a7
                )
            elif rem == Int32(2):
                w0 = Float32(
                    prims.shfl_sync(
                        0xFFFFFFFF, norm_w_lane, rem_start, 0x1F, prims.Shfl.IDX
                    )
                )
                w1 = Float32(
                    prims.shfl_sync(
                        0xFFFFFFFF,
                        norm_w_lane,
                        rem_start + Int32(1),
                        0x1F,
                        prims.Shfl.IDX,
                    )
                )
                b0 = slot0_addr64 + Int64(rem_start) * split_byte_stride
                q00, q01, q02, q03 = ld_global_v4_b32(b0)
                q10, q11, q12, q13 = ld_global_v4_b32(b0 + split_byte_stride)
                a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                    q00, q01, q02, q03, w0, a0, a1, a2, a3, a4, a5, a6, a7
                )
                a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                    q10, q11, q12, q13, w1, a0, a1, a2, a3, a4, a5, a6, a7
                )
            elif rem == Int32(3):
                w0 = Float32(
                    prims.shfl_sync(
                        0xFFFFFFFF, norm_w_lane, rem_start, 0x1F, prims.Shfl.IDX
                    )
                )
                w1 = Float32(
                    prims.shfl_sync(
                        0xFFFFFFFF,
                        norm_w_lane,
                        rem_start + Int32(1),
                        0x1F,
                        prims.Shfl.IDX,
                    )
                )
                w2 = Float32(
                    prims.shfl_sync(
                        0xFFFFFFFF,
                        norm_w_lane,
                        rem_start + Int32(2),
                        0x1F,
                        prims.Shfl.IDX,
                    )
                )
                b0 = slot0_addr64 + Int64(rem_start) * split_byte_stride
                q00, q01, q02, q03 = ld_global_v4_b32(b0)
                q10, q11, q12, q13 = ld_global_v4_b32(b0 + split_byte_stride)
                q20, q21, q22, q23 = ld_global_v4_b32(b0 + split_byte_stride * Int64(2))
                a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                    q00, q01, q02, q03, w0, a0, a1, a2, a3, a4, a5, a6, a7
                )
                a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                    q10, q11, q12, q13, w1, a0, a1, a2, a3, a4, a5, a6, a7
                )
                a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                    q20, q21, q22, q23, w2, a0, a1, a2, a3, a4, a5, a6, a7
                )

            o0, o1, o2, o3 = scale_pack8_o_bf16(a0, a1, a2, a3, a4, a5, a6, a7)
            q_tok_in_grp = r_idx // Int32(cfg.heads_q_per_kv)
            local_head = r_idx - q_tok_in_grp * Int32(cfg.heads_q_per_kv)
            phys_row = (
                (cur_q_off + q_tok_in_grp)
                * Int32(cfg.num_kv_heads * cfg.heads_q_per_kv)
                + cur_hk * Int32(cfg.heads_q_per_kv)
                + local_head
            )
            dst64 = o_ptr.toint() + Int64(phys_row) * Int64(512) + col_byte_off
            st_global_v4_b32_cs(dst64, o0, o1, o2, o3)


@cute.jit
def cluster4_q32_reduce_16w(
    warp_idx: Int32,
    lane: Int32,
    cluster_rank: Int32,
    cur_hk: Int32,
    cur_q_off: Int32,
    total_valid_rows: Int32,
    active_splits: Int32,
    dsmem_o_base: Int32,
    dsmem_lse_base: Int32,
    o_ptr: cute.Pointer,
    *,
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
) -> None:
    """2-warp-per-row parallel Cluster-4 DSMEM reduce for Q64 with <= 32 valid rows."""
    smem_scratch_base = dsmem_o_base - Int32(cfg.smem_xf_offset)
    col_byte_off = Int64(lane * 16)
    row_slot = warp_idx & Int32(7)
    s_half = warp_idx >> Int32(3)
    r_idx = cluster_rank + row_slot * Int32(4)
    a0 = Float32(0.0)
    a1 = Float32(0.0)
    a2 = Float32(0.0)
    a3 = Float32(0.0)
    a4 = Float32(0.0)
    a5 = Float32(0.0)
    a6 = Float32(0.0)
    a7 = Float32(0.0)
    if r_idx < total_valid_rows:
        lse_lane = Float32(-Float32.inf)
        if lane < active_splits:
            lse_lane = ld_dsmem_f32(dsmem_lse_base + (r_idx << Int32(2)), lane)
        m_max = lse_lane
        m_max = cute.math.max(
            m_max,
            Float32(prims.shfl_sync(0xFFFFFFFF, m_max, 2, 0x1F, prims.Shfl.BFLY)),
            ftz=True,
        )
        m_max = cute.math.max(
            m_max,
            Float32(prims.shfl_sync(0xFFFFFFFF, m_max, 1, 0x1F, prims.Shfl.BFLY)),
            ftz=True,
        )
        w_lane = Float32(0.0)
        if (lane < active_splits) & (lse_lane > Float32(-1.0e30)):
            w_lane = cute.math.exp2(lse_lane - m_max, fastmath=True)
        w_sum = w_lane
        w_sum = w_sum + Float32(
            prims.shfl_sync(0xFFFFFFFF, w_sum, 2, 0x1F, prims.Shfl.BFLY)
        )
        w_sum = w_sum + Float32(
            prims.shfl_sync(0xFFFFFFFF, w_sum, 1, 0x1F, prims.Shfl.BFLY)
        )
        norm_w_lane = w_lane * cute.math.rcp(
            cute.math.max(w_sum, Float32(1.0e-12), ftz=True), approx=True
        )
        swz_off = (lane ^ (r_idx & Int32(7))) << Int32(4)
        row_smem_addr = dsmem_o_base + (r_idx << Int32(9)) + swz_off
        for si in cutlass.range_constexpr(2):
            s_p = (s_half << Int32(1)) + Int32(si)
            if s_p < active_splits:
                ws = Float32(
                    prims.shfl_sync(0xFFFFFFFF, norm_w_lane, s_p, 0x1F, prims.Shfl.IDX)
                )
                q0, q1, q2, q3 = ld_dsmem_v4_b32(row_smem_addr, s_p)
                a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                    q0, q1, q2, q3, ws, a0, a1, a2, a3, a4, a5, a6, a7
                )
        if s_half == Int32(1):
            wb = smem_scratch_base + row_slot * Int32(1024) + (lane << Int32(2))
            st_shared_f32(wb + Int32(0), a0)
            st_shared_f32(wb + Int32(128), a1)
            st_shared_f32(wb + Int32(256), a2)
            st_shared_f32(wb + Int32(384), a3)
            st_shared_f32(wb + Int32(512), a4)
            st_shared_f32(wb + Int32(640), a5)
            st_shared_f32(wb + Int32(768), a6)
            st_shared_f32(wb + Int32(896), a7)
    prims.barrier_cta_sync(2, thread_count=512)
    if (s_half == Int32(0)) & (r_idx < total_valid_rows):
        sb = smem_scratch_base + row_slot * Int32(1024) + (lane << Int32(2))
        a0 = a0 + cute.arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[Float32],
            read_only_args=[sb + Int32(0)],
        )
        a1 = a1 + cute.arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[Float32],
            read_only_args=[sb + Int32(128)],
        )
        a2 = a2 + cute.arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[Float32],
            read_only_args=[sb + Int32(256)],
        )
        a3 = a3 + cute.arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[Float32],
            read_only_args=[sb + Int32(384)],
        )
        a4 = a4 + cute.arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[Float32],
            read_only_args=[sb + Int32(512)],
        )
        a5 = a5 + cute.arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[Float32],
            read_only_args=[sb + Int32(640)],
        )
        a6 = a6 + cute.arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[Float32],
            read_only_args=[sb + Int32(768)],
        )
        a7 = a7 + cute.arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[Float32],
            read_only_args=[sb + Int32(896)],
        )
        o0, o1, o2, o3 = scale_pack8_o_bf16(a0, a1, a2, a3, a4, a5, a6, a7)
        q_tok_in_grp = r_idx // Int32(cfg.heads_q_per_kv)
        local_head = r_idx - q_tok_in_grp * Int32(cfg.heads_q_per_kv)
        phys_row = (
            (cur_q_off + q_tok_in_grp) * Int32(cfg.num_kv_heads * cfg.heads_q_per_kv)
            + cur_hk * Int32(cfg.heads_q_per_kv)
            + local_head
        )
        st_global_v4_b32_cs(
            o_ptr.toint() + Int64(phys_row) * Int64(512) + col_byte_off, o0, o1, o2, o3
        )


@cute.jit
def cluster_dsmem_split_reduce_16w(
    warp_idx: Int32,
    lane: Int32,
    cluster_rank: Int32,
    cur_hk: Int32,
    cur_q_off: Int32,
    cur_q_len: Int32,
    active_splits: Int32,
    runtime_splits: Int32,
    dsmem_o_base: Int32,
    dsmem_lse_base: Int32,
    o_ptr: cute.Pointer,
    *,
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
) -> None:
    """All-S-CTAs x 16-warp cooperative Cluster-DSMEM split-KV reduction with runtime S.

    Every split CTA holds its normalized BF16 O (XOR-swizzled 0-way conflict)
    and FP32 LSE inside dead sXF SMEM. Each CTA reduces 1/S of the output rows
    via mapa.shared::cluster + ld.shared::cluster and writes final BF16 O directly.
    """
    total_valid_rows = cur_q_len * Int32(cfg.heads_q_per_kv)
    col_byte_off = Int64(lane * 16)

    skip_generic = cutlass.Boolean(False)

    # Parallel multi-warp-per-row DSMEM reduction for G=1 with <= 16 heads/KV
    # and S in {4, 8, 16} (ceil(H / S) * S <= 16 warps, covering every live row).
    if cutlass.const_expr(cfg.is_direct_q1 and cfg.heads_q_per_kv <= 16):
        is_pow2_mw = (
            (runtime_splits == Int32(4))
            | (runtime_splits == Int32(8))
            | (runtime_splits == Int32(16))
        )
        if is_pow2_mw:
            skip_generic = cutlass.Boolean(True)
            smem_scratch_base = dsmem_o_base - Int32(cfg.smem_xf_offset)
            s_shift = cutlass.select_(
                runtime_splits == Int32(4),
                Int32(2),
                cutlass.select_(runtime_splits == Int32(8), Int32(3), Int32(4)),
            )
            rows_per_cta = (
                Int32(cfg.heads_q_per_kv) + runtime_splits - Int32(1)
            ) >> s_shift
            row_slot = warp_idx >> s_shift
            s_peer = warp_idx & (runtime_splits - Int32(1))
            active_w = row_slot < rows_per_cta
            r_idx = cluster_rank + row_slot * runtime_splits
            if active_w & (r_idx < total_valid_rows):
                lse_lane = Float32(-Float32.inf)
                if lane < active_splits:
                    lse_lane = ld_dsmem_f32(dsmem_lse_base + (r_idx << Int32(2)), lane)
                m_max = lse_lane
                for bi in cutlass.range_constexpr(4):
                    peer = Float32(
                        prims.shfl_sync(
                            0xFFFFFFFF, m_max, (8 >> bi), 0x1F, prims.Shfl.BFLY
                        )
                    )
                    m_max = cute.math.max(m_max, peer, ftz=True)
                w_lane = Float32(0.0)
                if (lane < active_splits) & (lse_lane > Float32(-1.0e30)):
                    w_lane = cute.math.exp2(lse_lane - m_max, fastmath=True)
                w_sum = w_lane
                for bi in cutlass.range_constexpr(4):
                    peer_w = Float32(
                        prims.shfl_sync(
                            0xFFFFFFFF, w_sum, (8 >> bi), 0x1F, prims.Shfl.BFLY
                        )
                    )
                    w_sum = w_sum + peer_w
                inv_sum = cute.math.rcp(
                    cute.math.max(w_sum, Float32(1.0e-12), ftz=True), approx=True
                )
                norm_w_lane = w_lane * inv_sum
                ws = Float32(
                    prims.shfl_sync(
                        0xFFFFFFFF, norm_w_lane, s_peer, 0x1F, prims.Shfl.IDX
                    )
                )
                a0 = Float32(0.0)
                a1 = Float32(0.0)
                a2 = Float32(0.0)
                a3 = Float32(0.0)
                a4 = Float32(0.0)
                a5 = Float32(0.0)
                a6 = Float32(0.0)
                a7 = Float32(0.0)
                if s_peer < active_splits:
                    swz_off = (lane ^ (r_idx & Int32(7))) << Int32(4)
                    row_smem_addr = dsmem_o_base + (r_idx << Int32(9)) + swz_off
                    q0, q1, q2, q3 = ld_dsmem_v4_b32(row_smem_addr, s_peer)
                    a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                        q0, q1, q2, q3, ws, a0, a1, a2, a3, a4, a5, a6, a7
                    )
                w_base = smem_scratch_base + warp_idx * Int32(1024) + (lane << Int32(2))
                st_shared_f32(w_base + Int32(0), a0)
                st_shared_f32(w_base + Int32(128), a1)
                st_shared_f32(w_base + Int32(256), a2)
                st_shared_f32(w_base + Int32(384), a3)
                st_shared_f32(w_base + Int32(512), a4)
                st_shared_f32(w_base + Int32(640), a5)
                st_shared_f32(w_base + Int32(768), a6)
                st_shared_f32(w_base + Int32(896), a7)

            prims.barrier_cta_sync(2, thread_count=512)

            is_reducer = (s_peer == Int32(0)) & active_w & (r_idx < total_valid_rows)
            if is_reducer:
                base_w = row_slot << s_shift
                r0 = Float32(0.0)
                r1 = Float32(0.0)
                r2 = Float32(0.0)
                r3 = Float32(0.0)
                r4 = Float32(0.0)
                r5 = Float32(0.0)
                r6 = Float32(0.0)
                r7 = Float32(0.0)
                for s in cutlass.range(active_splits, unroll=1):
                    sb = (
                        smem_scratch_base
                        + (base_w + s) * Int32(1024)
                        + (lane << Int32(2))
                    )
                    r0 = r0 + cute.arch.inline_ptx(
                        "ld.shared.f32 {$w0}, [{$r0}];",
                        write_only_types=[Float32],
                        read_only_args=[sb + Int32(0)],
                    )
                    r1 = r1 + cute.arch.inline_ptx(
                        "ld.shared.f32 {$w0}, [{$r0}];",
                        write_only_types=[Float32],
                        read_only_args=[sb + Int32(128)],
                    )
                    r2 = r2 + cute.arch.inline_ptx(
                        "ld.shared.f32 {$w0}, [{$r0}];",
                        write_only_types=[Float32],
                        read_only_args=[sb + Int32(256)],
                    )
                    r3 = r3 + cute.arch.inline_ptx(
                        "ld.shared.f32 {$w0}, [{$r0}];",
                        write_only_types=[Float32],
                        read_only_args=[sb + Int32(384)],
                    )
                    r4 = r4 + cute.arch.inline_ptx(
                        "ld.shared.f32 {$w0}, [{$r0}];",
                        write_only_types=[Float32],
                        read_only_args=[sb + Int32(512)],
                    )
                    r5 = r5 + cute.arch.inline_ptx(
                        "ld.shared.f32 {$w0}, [{$r0}];",
                        write_only_types=[Float32],
                        read_only_args=[sb + Int32(640)],
                    )
                    r6 = r6 + cute.arch.inline_ptx(
                        "ld.shared.f32 {$w0}, [{$r0}];",
                        write_only_types=[Float32],
                        read_only_args=[sb + Int32(768)],
                    )
                    r7 = r7 + cute.arch.inline_ptx(
                        "ld.shared.f32 {$w0}, [{$r0}];",
                        write_only_types=[Float32],
                        read_only_args=[sb + Int32(896)],
                    )
                o0, o1, o2, o3 = scale_pack8_o_bf16(r0, r1, r2, r3, r4, r5, r6, r7)
                phys_row = (
                    cur_q_off * Int32(cfg.num_kv_heads * cfg.heads_q_per_kv)
                    + cur_hk * Int32(cfg.heads_q_per_kv)
                    + r_idx
                )
                dst64 = o_ptr.toint() + Int64(phys_row) * Int64(512) + col_byte_off
                st_global_v4_b32_cs(dst64, o0, o1, o2, o3)

    # 2-warp-per-row parallel Cluster-4 DSMEM reduction for Q64 with <= 32 valid rows.
    if cutlass.const_expr((not cfg.is_direct_q1) and (cfg.tile_q == 64)):
        if (runtime_splits == Int32(4)) & (total_valid_rows <= Int32(32)):
            skip_generic = cutlass.Boolean(True)
            cluster4_q32_reduce_16w(
                warp_idx,
                lane,
                cluster_rank,
                cur_hk,
                cur_q_off,
                total_valid_rows,
                active_splits,
                dsmem_o_base,
                dsmem_lse_base,
                o_ptr,
                cfg=cfg,
            )

    max_rows = cfg.heads_q_per_kv if cfg.is_direct_q1 else cfg.tile_q
    n_passes = (max_rows + 31) // 32

    for pass_i in cutlass.range_constexpr(n_passes):
        r_idx = cluster_rank + (Int32(pass_i * 16) + warp_idx) * runtime_splits
        if (not skip_generic) & (r_idx < total_valid_rows):
            lse_lane = Float32(-Float32.inf)
            if lane < active_splits:
                lse_lane = ld_dsmem_f32(dsmem_lse_base + (r_idx << Int32(2)), lane)

            m_max = lse_lane
            for bi in cutlass.range_constexpr(4):
                peer = Float32(
                    prims.shfl_sync(
                        thread_mask=0xFFFFFFFF,
                        val=m_max,
                        offset=(8 >> bi),
                        mask_and_clamp=0x1F,
                        kind=prims.Shfl.BFLY,
                    )
                )
                m_max = cute.math.max(m_max, peer, ftz=True)

            w_lane = Float32(0.0)
            if (lane < active_splits) & (lse_lane > Float32(-1.0e30)):
                w_lane = cute.math.exp2(lse_lane - m_max, fastmath=True)

            w_sum = w_lane
            for bi in cutlass.range_constexpr(4):
                peer_w = Float32(
                    prims.shfl_sync(
                        thread_mask=0xFFFFFFFF,
                        val=w_sum,
                        offset=(8 >> bi),
                        mask_and_clamp=0x1F,
                        kind=prims.Shfl.BFLY,
                    )
                )
                w_sum = w_sum + peer_w

            inv_sum = cute.math.rcp(
                cute.math.max(w_sum, Float32(1.0e-12), ftz=True), approx=True
            )
            norm_w_lane = w_lane * inv_sum

            a0 = Float32(0.0)
            a1 = Float32(0.0)
            a2 = Float32(0.0)
            a3 = Float32(0.0)
            a4 = Float32(0.0)
            a5 = Float32(0.0)
            a6 = Float32(0.0)
            a7 = Float32(0.0)

            swz_off = (lane ^ (r_idx & Int32(7))) << Int32(4)
            row_smem_addr = dsmem_o_base + (r_idx << Int32(9)) + swz_off

            for s in cutlass.range(active_splits, unroll=1):
                ws = Float32(
                    prims.shfl_sync(0xFFFFFFFF, norm_w_lane, s, 0x1F, prims.Shfl.IDX)
                )
                q0, q1, q2, q3 = ld_dsmem_v4_b32(row_smem_addr, s)
                a0, a1, a2, a3, a4, a5, a6, a7 = bf16x2_fma8_accum(
                    q0, q1, q2, q3, ws, a0, a1, a2, a3, a4, a5, a6, a7
                )

            o0, o1, o2, o3 = scale_pack8_o_bf16(a0, a1, a2, a3, a4, a5, a6, a7)
            q_tok_in_grp = r_idx // Int32(cfg.heads_q_per_kv)
            local_head = r_idx - q_tok_in_grp * Int32(cfg.heads_q_per_kv)
            phys_row = (
                (cur_q_off + q_tok_in_grp)
                * Int32(cfg.num_kv_heads * cfg.heads_q_per_kv)
                + cur_hk * Int32(cfg.heads_q_per_kv)
                + local_head
            )
            dst64 = o_ptr.toint() + Int64(phys_row) * Int64(512) + col_byte_off
            st_global_v4_b32_cs(dst64, o0, o1, o2, o3)
