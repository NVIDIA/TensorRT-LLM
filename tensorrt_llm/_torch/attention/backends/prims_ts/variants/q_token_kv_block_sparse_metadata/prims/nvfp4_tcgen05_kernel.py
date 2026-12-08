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

"""Main 16-warp tcgen05 NVFP4 QToken-KvBlock-Sparse attention kernel."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass.experimental import primitives as prims

from .config import (
    LAZY_REBASE_MARGIN_LOG2,
    MB_CLC,
    MB_CLC_GO,
    MB_O_EMPTY,
    MB_P_FULL,
    MB_P_HI,
    MB_PV_DONE,
    MB_Q_EMPTY,
    MB_Q_FULL,
    MB_RAW_EMPTY,
    MB_RAW_FULL,
    MB_SF_FULL,
    MB_S_FULL,
    MB_WORK_EMPTY,
    MB_WORK_FULL,
    MB_XF_EMPTY,
    MB_XF_FULL,
    META_CLC_OFF,
    META_EPI_FLAG_OFF,
    META_INIT_WORK_OFF,
    META_MBAR_OFF,
    META_TMEM_OFF,
    META_WORK_OFF,
    NEG_INF_SCORE,
    NUM_MBARS,
    TMEM_O_COL,
    TMEM_S0_COL,
    TMEM_S1_COL,
    TMEM_TOTAL_COLS,
    WORK_STRIDE_I32,
    Nvfp4PrimsConfig,
)
from .kv_loader import (
    compute_cta_kv_tile_range,
    decode_tail_split_idx,
    issue_raw_kv_half,
    issue_raw_sep_scales_full,
    load_membership_keep_word,
    load_tile_fragment_locators,
    resolve_direct_q1_route,
    resolve_init_work,
)
from .ptx_intrinsics import (
    ballot_sync_i32,
    blend4_bf16x2,
    ctz_i32,
    exp2_pack16_bf16,
    fence_and_atomic_add_s32,
    fmax8,
    ld_global_v4_b32,
    mask_fmax16,
    mbar_wait,
    scale_pack16_o_bf16,
    scale_tmem_o_inline,
    shfl_up_i32,
    st_global_relaxed_s32,
    st_global_v8_b32_cs,
    st_shared_f32,
    st_shared_v4_b32,
    tmem_ld,
    tmem_st_i32,
)
from .split_kv_reduce import (
    cluster_dsmem_split_reduce_16w,
    fused_split_kv_reduce_16w,
)
from .kv_transform import (
    transform_half_tile,
    transform_rows_tile_both_halves,
)


@cute.kernel
def q_token_kv_block_nvfp4_tcgen05_kernel(
    tma_desc_q: cutlass.GridConstant[cuda.TensorMap],
    tma_desc_k: cutlass.GridConstant[cuda.TensorMap],
    tma_desc_v: cutlass.GridConstant[cuda.TensorMap],
    tma_desc_k_sf: cutlass.GridConstant[cuda.TensorMap],
    tma_desc_v_sf: cutlass.GridConstant[cuda.TensorMap],
    k_sf_ptr: cute.Pointer,
    v_sf_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    partial_o_ptr: cute.Pointer,
    partial_stats_ptr: cute.Pointer,
    split_kv_counter_ptr: cute.Pointer,
    g_seqlens_kv: cute.Pointer,
    g_cu_seqlens_q: cute.Pointer,
    g_page_table: cute.Pointer,
    page_table_stride: Int64,
    g_memberships: cute.Pointer,
    membership_stride: Int32,
    # Direct Q1 raw inputs (unused when not cfg.is_direct_q1):
    g_q1_block_ids: cute.Pointer,
    q1_block_ids_stride: Int64,
    q1_num_rows: Int32,
    q1_block_topk: Int32,
    g_q1_block_table: cute.Pointer,
    q1_block_table_stride: Int64,
    q1_block_table_rows: Int32,
    q1_block_table_width: Int32,
    g_q1_t2r: cute.Pointer,
    g_q1_pos: cute.Pointer,
    q1_pos_len: Int32,
    q1_model_len: Int32,
    q1_fixed_query_len: Int32,
    # Runtime scalars:
    softmax_scale_log2: Float32,
    output_scale: Float32,
    num_routes: Int32,
    runtime_q_cap_rows: Int32,
    tail_unsplit_n: Int32,
    runtime_splits: Int32,
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
) -> None:
    """16-warp (512-thread) prims QToken-KvBlock-Sparse NVFP4 BF16 attention kernel."""

    # --- Dynamic SMEM Arena (1024-byte aligned, <= 227 KiB) ---
    smem = cutlass.Array(
        Uint8,
        cfg.total_smem_bytes,
        space=cutlass.AddressSpace.smem,
        alignment=1024,
    )
    smem_base_addr = smem.data_ptr().toint(Int32)
    meta_addr = smem_base_addr + Int32(cfg.smem_meta_offset)

    mbar_arr = cutlass.Array(
        smem.data_ptr() + cfg.smem_meta_offset + META_MBAR_OFF,
        dtype=Int64,
        shape=(NUM_MBARS,),
        addrspace=3,
    )
    tmem_addr_smem = cutlass.Array(
        smem.data_ptr() + cfg.smem_meta_offset + META_TMEM_OFF,
        dtype=Int32,
        shape=(1,),
        addrspace=3,
    )
    clc_resp_ptr = cute.make_ptr(
        cutlass.Int128,
        smem.data_ptr() + cfg.smem_meta_offset + META_CLC_OFF,
        mem_space=cutlass.AddressSpace.smem,
    )
    work_ring = cutlass.Array(
        smem.data_ptr() + cfg.smem_meta_offset + META_WORK_OFF,
        dtype=Int32,
        shape=(2 * WORK_STRIDE_I32,),
        addrspace=3,
    )
    init_work = cutlass.Array(
        smem.data_ptr() + cfg.smem_meta_offset + META_INIT_WORK_OFF,
        dtype=Int32,
        shape=(WORK_STRIDE_I32,),
        addrspace=3,
    )
    epi_flag = cutlass.Array(
        smem.data_ptr() + cfg.smem_meta_offset + META_EPI_FLAG_OFF,
        dtype=Int32,
        shape=(4,),
        addrspace=3,
    )

    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

    # --- Prologue: Initialize Mbarriers & Allocate 512 TMEM Columns ---
    if warp_idx == Int32(0):
        l0 = cute.arch.lane_idx()
        raw_full_arrivals = Int32(3 if cfg.use_3warp_sep_loader else 2)
        cnt_l0 = Int32(1)
        if (l0 >= Int32(MB_RAW_FULL)) & (l0 < Int32(MB_RAW_FULL + 3)):
            cnt_l0 = raw_full_arrivals
        elif (l0 >= Int32(MB_RAW_EMPTY)) & (l0 < Int32(MB_RAW_EMPTY + 3)) or (
            l0 >= Int32(MB_XF_FULL)
        ) & (l0 < Int32(MB_XF_FULL + 4)):
            cnt_l0 = Int32(256)
        elif (l0 >= Int32(MB_P_FULL)) & (l0 < Int32(MB_P_FULL + 2)) or l0 == Int32(
            MB_O_EMPTY
        ):
            cnt_l0 = Int32(128)
        elif (l0 >= Int32(MB_WORK_EMPTY)) & (l0 < Int32(MB_WORK_EMPTY + 2)):
            cnt_l0 = Int32(15)
        elif l0 == Int32(MB_P_HI):
            cnt_l0 = Int32(128)
        prims.mbarrier_init(mbar_arr.subview(l0).data_ptr(), cnt_l0)
        if l0 < Int32(3):
            prims.mbarrier_init(mbar_arr.subview(MB_SF_FULL + l0).data_ptr(), Int32(64))
        if l0 == Int32(0):
            prims.mbarrier_init(mbar_arr.subview(MB_P_HI + 1).data_ptr(), 128)
            work_ring[Int32(0)] = Int32(0)
        prims.tcgen05_alloc(tmem_addr_smem, TMEM_TOTAL_COLS, group=prims.CTAGroup.CTA_1)
        prims.tcgen05_relinquish_alloc_permit(group=prims.CTAGroup.CTA_1)

    prims.fence_mbarrier_init()
    prims.barrier_cta_sync(0)

    # Wait on upstream producer/metadata kernel (PDL) AFTER TMEM/mbarrier init
    # and BEFORE reading any global route/query metadata!
    if cutlass.const_expr(cfg.use_pdl):
        prims.griddepcontrol(kind=prims.GridDepAction.WAIT)

    if cutlass.const_expr(cfg.is_direct_q1):
        if warp_idx == Int32(0):
            if cute.arch.lane_idx() == Int32(0):
                bx0, by0, bz0 = cute.arch.block_idx()
                r0 = Int32(bz0)
                q1_r, q1_req, q1_vis, q1_skv, q1_qlen = resolve_direct_q1_route(
                    r0,
                    g_cu_seqlens_q,
                    g_q1_t2r,
                    g_q1_pos,
                    q1_num_rows,
                    q1_block_table_rows,
                    q1_pos_len,
                    q1_block_topk,
                    q1_model_len,
                    q1_fixed_query_len,
                    is_packed_q1=cfg.is_packed_q1,
                    is_fixed_q1=cfg.is_fixed_q1,
                )
                init_work[Int32(0)] = r0
                init_work[Int32(1)] = Int32(by0)
                init_work[Int32(2)] = q1_skv
                init_work[Int32(3)] = q1_r
                init_work[Int32(4)] = q1_qlen
                init_work[Int32(5)] = Int32(bx0) if cfg.use_split_kv else Int32(0)
                init_work[Int32(6)] = q1_req
                init_work[Int32(7)] = q1_vis
        prims.barrier_cta_sync(0)

    # 1-warp exact minimax water-filling over num_routes <= 64 (0.03 us, zero extra metadata!)
    if cutlass.const_expr(cfg.use_adaptive_wf):
        if warp_idx == Int32(0):
            _, by0, bz0 = cute.arch.block_idx()
            my_hk = Int32(by0)
            my_slot = Int32(bz0)
            wf_budget = tail_unsplit_n
            l0 = cute.arch.lane_idx()
            r0 = l0
            r1 = l0 + Int32(32)
            t0 = Int32(0)
            t1 = Int32(0)
            if r0 < num_routes:
                t0 = (Int32(g_seqlens_kv[r0]) + Int32(127)) >> Int32(7)
            if r1 < num_routes:
                t1 = (Int32(g_seqlens_kv[r1]) + Int32(127)) >> Int32(7)

            max_t = cute.math.max(t0, t1)
            for bi in cutlass.range_constexpr(5):
                max_t = cute.math.max(
                    max_t,
                    Int32(
                        prims.shfl_sync(
                            0xFFFFFFFF, max_t, (16 >> bi), 0x1F, prims.Shfl.BFLY
                        )
                    ),
                )
            lo = cute.math.max((max_t + Int32(31)) >> Int32(5), Int32(1))
            hi = cute.math.max(max_t, lo)
            for _ in cutlass.range_constexpr(11):
                mid = (lo + hi) >> Int32(1)
                s0 = cutlass.select_(
                    r0 < num_routes,
                    cute.math.max((t0 + mid - Int32(1)) // mid, Int32(1)),
                    Int32(0),
                )
                s1 = cutlass.select_(
                    r1 < num_routes,
                    cute.math.max((t1 + mid - Int32(1)) // mid, Int32(1)),
                    Int32(0),
                )
                tot = s0 + s1
                for bi in cutlass.range_constexpr(5):
                    tot = tot + Int32(
                        prims.shfl_sync(
                            0xFFFFFFFF, tot, (16 >> bi), 0x1F, prims.Shfl.BFLY
                        )
                    )
                if tot <= wf_budget:
                    hi = mid
                else:
                    lo = mid + Int32(1)

            T_opt = hi
            s0 = cutlass.select_(
                r0 < num_routes,
                cute.math.max((t0 + T_opt - Int32(1)) // T_opt, Int32(1)),
                Int32(0),
            )
            s1 = cutlass.select_(
                r1 < num_routes,
                cute.math.max((t1 + T_opt - Int32(1)) // T_opt, Int32(1)),
                Int32(0),
            )

            inc0 = s0
            for d in cutlass.range_constexpr(5):
                sh = Int32(1 << d)
                up = shfl_up_i32(inc0, sh)
                if l0 >= sh:
                    inc0 = inc0 + up
            excl0 = inc0 - s0
            sum_lo = Int32(
                prims.shfl_sync(0xFFFFFFFF, inc0, Int32(31), 0x1F, prims.Shfl.IDX)
            )

            inc1 = s1
            for d in cutlass.range_constexpr(5):
                sh = Int32(1 << d)
                up = shfl_up_i32(inc1, sh)
                if l0 >= sh:
                    inc1 = inc1 + up
            excl1 = (inc1 - s1) + sum_lo

            hit0 = (r0 < num_routes) & (my_slot >= excl0) & (my_slot < (excl0 + s0))
            hit1 = (r1 < num_routes) & (my_slot >= excl1) & (my_slot < (excl1 + s1))
            bm0 = ballot_sync_i32(cutlass.select_(hit0, Int32(1), Int32(0)))
            bm1 = ballot_sync_i32(cutlass.select_(hit1, Int32(1), Int32(0)))

            own_route = Int32(0)
            own_sr = Int32(0)
            own_sbase = Int32(0)
            if bm0 != Int32(0):
                ol = ctz_i32(bm0)
                own_route = ol
                own_sr = Int32(
                    prims.shfl_sync(0xFFFFFFFF, s0, ol, 0x1F, prims.Shfl.IDX)
                )
                own_sbase = Int32(
                    prims.shfl_sync(0xFFFFFFFF, excl0, ol, 0x1F, prims.Shfl.IDX)
                )
            elif bm1 != Int32(0):
                ol = ctz_i32(bm1)
                own_route = ol + Int32(32)
                own_sr = Int32(
                    prims.shfl_sync(0xFFFFFFFF, s1, ol, 0x1F, prims.Shfl.IDX)
                )
                own_sbase = Int32(
                    prims.shfl_sync(0xFFFFFFFF, excl1, ol, 0x1F, prims.Shfl.IDX)
                )

            if l0 == Int32(0):
                if own_sr > Int32(0):
                    skv = Int32(g_seqlens_kv[own_route])
                    qoff = Int32(g_cu_seqlens_q[own_route])
                    qlen = Int32(g_cu_seqlens_q[own_route + Int32(1)]) - qoff
                    init_work[Int32(0)] = own_route
                    init_work[Int32(1)] = my_hk
                    init_work[Int32(2)] = skv
                    init_work[Int32(3)] = qoff
                    init_work[Int32(4)] = qlen
                    init_work[Int32(5)] = my_slot - own_sbase
                    init_work[Int32(6)] = own_sr
                    init_work[Int32(7)] = own_sbase
                else:
                    init_work[Int32(0)] = Int32(0)
                    init_work[Int32(1)] = my_hk
                    init_work[Int32(2)] = Int32(0)
                    init_work[Int32(3)] = Int32(0)
                    init_work[Int32(4)] = Int32(0)
                    init_work[Int32(5)] = Int32(0)
                    init_work[Int32(6)] = Int32(0)
                    init_work[Int32(7)] = Int32(0)
        prims.barrier_cta_sync(0)

    # Keep ZERO scalar/work values live across setmaxregister to prevent ptxas local-memory spills!

    # =====================================================================
    # Non-convergent 4-Warpgroup Register-Specialized Dispatch
    #   WG0 (warps 0..3):  240 regs  — Softmax + Inline scale_o + Epilogue
    #   WG1 (warps 4..7):   96 regs  — TransformKv (slab_in_half = 0)
    #   WG2 (warps 8..11):  96 regs  — TransformKv (slab_in_half = 1)
    #   WG3 (warps 12..15): 80 regs  — MMA (12), Loaders (13..14), Scale/CLC (15)
    #   Total RF: 240*128 + 96*256 + 80*128 = 65,536 / 65,536 (100% packed!)
    # =====================================================================

    if warp_idx < Int32(4):
        # -----------------------------------------------------------------
        # WG0: Softmax + Inline Lazy scale_o + Direct Epilogue (240 regs)
        # -----------------------------------------------------------------
        cute.arch.setmaxregister_increase(240)
        lane = cute.arch.lane_idx()
        tmem_base = cute.arch.make_warp_uniform(Int32(tmem_addr_smem[0]))
        (
            init_split_idx,
            init_hk,
            init_route,
            init_seq_kv,
            init_q_off,
            init_q_len,
            init_q1_row_unused,
            init_q1_req_unused,
            init_q1_vis_unused,
        ) = resolve_init_work(
            init_work,
            g_seqlens_kv,
            g_cu_seqlens_q,
            g_q1_t2r,
            g_q1_pos,
            q1_block_topk,
            q1_model_len,
            num_routes,
            tail_unsplit_n,
            cfg=cfg,
        )
        wg_tid = warp_idx * Int32(32) + lane
        if cutlass.const_expr(cfg.tile_q == 128):
            row_idx = wg_tid
            col_base = Int32(0)
        else:
            row_idx = warp_idx * Int32(16) + (lane & Int32(15))
            col_base = (lane >> Int32(4)) * Int32(64)

        q_tok_in_grp = row_idx // Int32(cfg.heads_q_per_kv)
        local_head = row_idx - q_tok_in_grp * Int32(cfg.heads_q_per_kv)

        # Persistent flat scalar state
        s_phase0 = Int32(0)
        s_phase1 = Int32(0)
        pv_global_idx = Int32(0)
        w_slot = Int32(0)
        w_phase = Int32(0)

        cur_route = init_route
        cur_hk = init_hk
        cur_seq_kv = init_seq_kv
        cur_q_off = init_q_off
        cur_q_len = init_q_len
        cur_tail_slot = init_q1_req_unused
        cur_split_id = init_q1_vis_unused
        cur_valid = cutlass.Boolean(True)
        active_splits = Int32(1)
        epilogue_ready = cutlass.Boolean(False)
        epilogue_norm_scale = Float32(0.0)
        epilogue_lse = Float32(-Float32.inf)

        while cur_valid:
            total_kv_tiles, tile_begin, n_tiles, active_splits = (
                compute_cta_kv_tile_range(
                    cur_seq_kv,
                    init_split_idx,
                    cur_tail_slot,
                    cur_split_id,
                    runtime_splits,
                    cfg=cfg,
                )
            )
            if (n_tiles > Int32(0)) & (cur_q_len > Int32(0)):
                if cutlass.const_expr(cfg.is_direct_q1):
                    # On Q64 G=1, each WG0 warp owns 16 output rows; inactive upper
                    # warps (warp_idx >= ceil(heads_q_per_kv / 16)) skip Softmax & Epilogue.
                    active_q1_warps = (cfg.heads_q_per_kv + 15) // 16
                    if warp_idx >= Int32(active_q1_warps):
                        for local_t in cutlass.range(n_tiles, unroll=1):
                            s_slot = local_t & Int32(1)
                            if s_slot == Int32(0):
                                mbar_wait(
                                    mbar_arr.subview(MB_S_FULL + 0).data_ptr(),
                                    s_phase0,
                                )
                                s_phase0 = s_phase0 ^ Int32(1)
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_P_FULL + 0).data_ptr()
                                )
                            else:
                                mbar_wait(
                                    mbar_arr.subview(MB_S_FULL + 1).data_ptr(),
                                    s_phase1,
                                )
                                s_phase1 = s_phase1 ^ Int32(1)
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_P_FULL + 1).data_ptr()
                                )
                        pv_global_idx = pv_global_idx + n_tiles
                        g_last = pv_global_idx - Int32(1)
                        last_slot = g_last & Int32(1)
                        last_phase = (g_last >> Int32(1)) & Int32(1)
                        if last_slot == Int32(0):
                            mbar_wait(
                                mbar_arr.subview(MB_PV_DONE + 0).data_ptr(), last_phase
                            )
                        else:
                            mbar_wait(
                                mbar_arr.subview(MB_PV_DONE + 1).data_ptr(), last_phase
                            )
                        prims.mbarrier_arrive(mbar_arr.subview(MB_O_EMPTY).data_ptr())
                    else:
                        num_valid_pages = (cur_seq_kv + Int32(3)) >> Int32(2)
                        m_log2 = Float32(NEG_INF_SCORE)
                        acc_sum = Float32(0.0)
                        has_valid_mass = cutlass.Boolean(False)
                        g_row_base = pv_global_idx
                        for local_t in cutlass.range(n_tiles, unroll=1):
                            t_abs = tile_begin + local_t
                            s_slot = local_t & Int32(1)
                            s_tmem_col = Int32(TMEM_S0_COL)
                            if s_slot == Int32(0):
                                mbar_wait(
                                    mbar_arr.subview(MB_S_FULL + 0).data_ptr(),
                                    s_phase0,
                                )
                                s_phase0 = s_phase0 ^ Int32(1)
                                s_tmem_col = Int32(TMEM_S0_COL)
                            else:
                                mbar_wait(
                                    mbar_arr.subview(MB_S_FULL + 1).data_ptr(),
                                    s_phase1,
                                )
                                s_phase1 = s_phase1 ^ Int32(1)
                                s_tmem_col = Int32(TMEM_S1_COL)
                            num_s_regs = 64
                            s_base = tmem_base + s_tmem_col
                            s_vals = cutlass.Array(
                                Float32, num_s_regs, space=cutlass.AddressSpace.rmem
                            )
                            loaded_chunks = []
                            for ci in cutlass.range_constexpr(2):
                                loaded_chunks.append(
                                    tmem_ld(
                                        s_base + Int32(ci * 32),
                                        num=32,
                                        tile_q=cfg.tile_q,
                                        q64_offset=64,
                                    )
                                )
                            prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                            for ci in cutlass.range_constexpr(2):
                                for rj in cutlass.range_constexpr(32):
                                    s_vals[ci * 32 + rj] = loaded_chunks[ci][rj]
                            tile_off_k = t_abs * Int32(128)
                            if (tile_off_k + Int32(128)) > cur_seq_kv:
                                for rj in cutlass.range_constexpr(64):
                                    ok = (
                                        tile_off_k + col_base + Int32(rj)
                                    ) < cur_seq_kv
                                    s_vals[rj] = cutlass.select_(
                                        ok, s_vals[rj], Float32(NEG_INF_SCORE)
                                    )
                            t_max = Float32(NEG_INF_SCORE)
                            for g8 in cutlass.range_constexpr(8):
                                m8 = fmax8(
                                    s_vals[g8 * 8 + 0],
                                    s_vals[g8 * 8 + 1],
                                    s_vals[g8 * 8 + 2],
                                    s_vals[g8 * 8 + 3],
                                    s_vals[g8 * 8 + 4],
                                    s_vals[g8 * 8 + 5],
                                    s_vals[g8 * 8 + 6],
                                    s_vals[g8 * 8 + 7],
                                )
                                t_max = cute.math.max(t_max, m8, ftz=True)
                            peer_max = Float32(
                                prims.shfl_sync(
                                    thread_mask=0xFFFFFFFF,
                                    val=t_max,
                                    offset=16,
                                    mask_and_clamp=0x1F,
                                    kind=prims.Shfl.BFLY,
                                )
                            )
                            t_max = cute.math.max(t_max, peer_max, ftz=True)
                            tile_has_valid = t_max > Float32(-1.0e37)
                            t_max_log2 = t_max * softmax_scale_log2
                            need_rescale = cutlass.Boolean(False)
                            alpha = Float32(1.0)
                            if tile_has_valid:
                                if not has_valid_mass:
                                    m_log2 = t_max_log2
                                    has_valid_mass = cutlass.Boolean(True)
                                elif t_max_log2 > m_log2 + Float32(
                                    LAZY_REBASE_MARGIN_LOG2
                                ):
                                    alpha = cute.math.exp2(
                                        m_log2 - t_max_log2, fastmath=True
                                    )
                                    m_log2 = t_max_log2
                                    acc_sum = acc_sum * alpha
                                    need_rescale = cutlass.Boolean(True)
                            any_rescale = prims.vote_sync(
                                0xFFFFFFFF, need_rescale, prims.VoteSync.ANY
                            )
                            if any_rescale:
                                g_prev = g_row_base + local_t - Int32(1)
                                prev_slot = g_prev & Int32(1)
                                prev_phase = (g_prev >> Int32(1)) & Int32(1)
                                if prev_slot == Int32(0):
                                    mbar_wait(
                                        mbar_arr.subview(MB_PV_DONE + 0).data_ptr(),
                                        prev_phase,
                                    )
                                else:
                                    mbar_wait(
                                        mbar_arr.subview(MB_PV_DONE + 1).data_ptr(),
                                        prev_phase,
                                    )
                                scale_tmem_o_inline(tmem_base, alpha, tile_q=cfg.tile_q)
                            neg_m = Float32(0.0) - m_log2
                            if not has_valid_mass:
                                neg_m = Float32(0.0)
                            a0 = Float32(0.0)
                            a1 = Float32(0.0)
                            a2 = Float32(0.0)
                            a3 = Float32(0.0)
                            p_buf = cutlass.Array(
                                Int32, 16, space=cutlass.AddressSpace.rmem
                            )
                            for b32 in cutlass.range_constexpr(2):
                                base0 = b32 * 32
                                r0 = exp2_pack16_bf16(
                                    s_vals[base0 + 0],
                                    s_vals[base0 + 1],
                                    s_vals[base0 + 2],
                                    s_vals[base0 + 3],
                                    s_vals[base0 + 4],
                                    s_vals[base0 + 5],
                                    s_vals[base0 + 6],
                                    s_vals[base0 + 7],
                                    s_vals[base0 + 8],
                                    s_vals[base0 + 9],
                                    s_vals[base0 + 10],
                                    s_vals[base0 + 11],
                                    s_vals[base0 + 12],
                                    s_vals[base0 + 13],
                                    s_vals[base0 + 14],
                                    s_vals[base0 + 15],
                                    softmax_scale_log2,
                                    neg_m,
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                )
                                for k in cutlass.range_constexpr(8):
                                    p_buf[k] = r0[k]
                                a0, a1, a2, a3 = r0[8], r0[9], r0[10], r0[11]
                                base1 = b32 * 32 + 16
                                r1 = exp2_pack16_bf16(
                                    s_vals[base1 + 0],
                                    s_vals[base1 + 1],
                                    s_vals[base1 + 2],
                                    s_vals[base1 + 3],
                                    s_vals[base1 + 4],
                                    s_vals[base1 + 5],
                                    s_vals[base1 + 6],
                                    s_vals[base1 + 7],
                                    s_vals[base1 + 8],
                                    s_vals[base1 + 9],
                                    s_vals[base1 + 10],
                                    s_vals[base1 + 11],
                                    s_vals[base1 + 12],
                                    s_vals[base1 + 13],
                                    s_vals[base1 + 14],
                                    s_vals[base1 + 15],
                                    softmax_scale_log2,
                                    neg_m,
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                )
                                for k in cutlass.range_constexpr(8):
                                    p_buf[8 + k] = r1[k]
                                a0, a1, a2, a3 = r1[8], r1[9], r1[10], r1[11]
                                tmem_st_i32(
                                    s_base + Int32(b32 * 16),
                                    p_buf.data_ptr().load(count=16, alignment=4),
                                    tile_q=cfg.tile_q,
                                    q64_offset=32,
                                )
                            acc_sum = acc_sum + (a0 + a1) + (a2 + a3)
                            cute.arch.fence_view_async_tmem_store()
                            if s_slot == Int32(0):
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_P_FULL + 0).data_ptr()
                                )
                            else:
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_P_FULL + 1).data_ptr()
                                )
                        pv_global_idx = g_row_base + n_tiles
                        g_last = pv_global_idx - Int32(1)
                        last_slot = g_last & Int32(1)
                        last_phase = (g_last >> Int32(1)) & Int32(1)
                        if last_slot == Int32(0):
                            mbar_wait(
                                mbar_arr.subview(MB_PV_DONE + 0).data_ptr(), last_phase
                            )
                        else:
                            mbar_wait(
                                mbar_arr.subview(MB_PV_DONE + 1).data_ptr(), last_phase
                            )
                        acc_sum = acc_sum + Float32(
                            prims.shfl_sync(
                                thread_mask=0xFFFFFFFF,
                                val=acc_sum,
                                offset=16,
                                mask_and_clamp=0x1F,
                                kind=prims.Shfl.BFLY,
                            )
                        )
                        norm_rcp = cute.math.rcp(
                            cute.math.max(acc_sum, Float32(1.0e-12), ftz=True),
                            approx=True,
                        )
                        norm_scale = output_scale * norm_rcp
                        if cutlass.const_expr(cfg.use_cluster_dsmem_reduce):
                            epilogue_ready = cutlass.Boolean(True)
                            epilogue_norm_scale = norm_scale
                            epilogue_lse = Float32(-Float32.inf)
                            if acc_sum > Float32(0.0):
                                epilogue_lse = m_log2 + cute.math.log2(
                                    acc_sum, fastmath=True
                                )
                        else:
                            valid_out_row = q_tok_in_grp < cur_q_len
                            o_col_base = (lane >> Int32(4)) * Int32(128)
                            packed_o = cutlass.Array(
                                Int32, 64, space=cutlass.AddressSpace.rmem
                            )
                            for blk in cutlass.range_constexpr(8):
                                o_vals = tmem_ld(
                                    tmem_base + Int32(TMEM_O_COL + blk * 16),
                                    num=16,
                                    tile_q=cfg.tile_q,
                                    q64_offset=128,
                                )
                                prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                                p_lo = scale_pack16_o_bf16(
                                    o_vals[0],
                                    o_vals[1],
                                    o_vals[2],
                                    o_vals[3],
                                    o_vals[4],
                                    o_vals[5],
                                    o_vals[6],
                                    o_vals[7],
                                    o_vals[8],
                                    o_vals[9],
                                    o_vals[10],
                                    o_vals[11],
                                    o_vals[12],
                                    o_vals[13],
                                    o_vals[14],
                                    o_vals[15],
                                    norm_scale,
                                )
                                for k in cutlass.range_constexpr(8):
                                    packed_o[blk * 8 + k] = p_lo[k]
                            prims.mbarrier_arrive(
                                mbar_arr.subview(MB_O_EMPTY).data_ptr()
                            )
                            if cutlass.const_expr(cfg.use_split_kv):
                                if active_splits > Int32(1):
                                    logical_kv_idx = Int64(cur_route) * Int64(
                                        cfg.num_kv_heads
                                    ) + Int64(cur_hk)
                                    partial_row = (
                                        logical_kv_idx * Int64(runtime_splits)
                                        + Int64(init_split_idx)
                                    ) * Int64(runtime_q_cap_rows) + Int64(row_idx)
                                    dst_base64 = (
                                        partial_o_ptr.toint()
                                        + partial_row * Int64(256 * 2)
                                        + Int64(o_col_base) * Int64(2)
                                    )
                                    if valid_out_row:
                                        for sec in cutlass.range_constexpr(8):
                                            st_global_v8_b32_cs(
                                                dst_base64 + Int64(sec * 32),
                                                packed_o[sec * 8 + 0],
                                                packed_o[sec * 8 + 1],
                                                packed_o[sec * 8 + 2],
                                                packed_o[sec * 8 + 3],
                                                packed_o[sec * 8 + 4],
                                                packed_o[sec * 8 + 5],
                                                packed_o[sec * 8 + 6],
                                                packed_o[sec * 8 + 7],
                                            )
                                        if o_col_base == Int32(0):
                                            lse_val = Float32(-Float32.inf)
                                            if acc_sum > Float32(0.0):
                                                lse_val = m_log2 + cute.math.log2(
                                                    acc_sum, fastmath=True
                                                )
                                            stats_p = cutlass.inttoptr(
                                                partial_stats_ptr.toint()
                                                + partial_row * Int64(4),
                                                mem_space=1,
                                                dtype=Float32,
                                            )
                                            stats_p.store(lse_val, alignment=4)
                                else:
                                    phys_row = (
                                        (cur_q_off + q_tok_in_grp)
                                        * Int32(cfg.num_kv_heads * cfg.heads_q_per_kv)
                                        + cur_hk * Int32(cfg.heads_q_per_kv)
                                        + local_head
                                    )
                                    dst_base64 = (
                                        o_ptr.toint()
                                        + Int64(phys_row) * Int64(256 * 2)
                                        + Int64(o_col_base) * Int64(2)
                                    )
                                    if valid_out_row:
                                        for sec in cutlass.range_constexpr(8):
                                            st_global_v8_b32_cs(
                                                dst_base64 + Int64(sec * 32),
                                                packed_o[sec * 8 + 0],
                                                packed_o[sec * 8 + 1],
                                                packed_o[sec * 8 + 2],
                                                packed_o[sec * 8 + 3],
                                                packed_o[sec * 8 + 4],
                                                packed_o[sec * 8 + 5],
                                                packed_o[sec * 8 + 6],
                                                packed_o[sec * 8 + 7],
                                            )
                            else:
                                phys_row = (
                                    (cur_q_off + q_tok_in_grp)
                                    * Int32(cfg.num_kv_heads * cfg.heads_q_per_kv)
                                    + cur_hk * Int32(cfg.heads_q_per_kv)
                                    + local_head
                                )
                                dst_base64 = (
                                    o_ptr.toint()
                                    + Int64(phys_row) * Int64(256 * 2)
                                    + Int64(o_col_base) * Int64(2)
                                )
                                if valid_out_row:
                                    for sec in cutlass.range_constexpr(8):
                                        st_global_v8_b32_cs(
                                            dst_base64 + Int64(sec * 32),
                                            packed_o[sec * 8 + 0],
                                            packed_o[sec * 8 + 1],
                                            packed_o[sec * 8 + 2],
                                            packed_o[sec * 8 + 3],
                                            packed_o[sec * 8 + 4],
                                            packed_o[sec * 8 + 5],
                                            packed_o[sec * 8 + 6],
                                            packed_o[sec * 8 + 7],
                                        )
                    # Atomic split arrival (only for non-cluster G=1 L2 fused path!)
                    if cutlass.const_expr(
                        cfg.use_split_kv and not cfg.use_cluster_dsmem_reduce
                    ):
                        if active_splits > Int32(1):
                            prims.barrier_cta_sync(2, thread_count=128)
                            if wg_tid == Int32(0):
                                logical_kv_idx = Int64(cur_route) * Int64(
                                    cfg.num_kv_heads
                                ) + Int64(cur_hk)
                                cnt_addr64 = (
                                    split_kv_counter_ptr.toint()
                                    + logical_kv_idx * Int64(4)
                                )
                                prev = fence_and_atomic_add_s32(cnt_addr64)
                                is_last = prev == (active_splits - Int32(1))
                                work_ring[Int32(0)] = cutlass.select_(
                                    is_last, Int32(1), Int32(0)
                                )
                                if is_last:
                                    st_global_relaxed_s32(cnt_addr64, Int32(0))
                elif cutlass.const_expr(
                    cfg.tile_q == 64 and (cfg.group_size * cfg.heads_q_per_kv) <= 32
                ):
                    active_wg0_warps = (cfg.group_size * cfg.heads_q_per_kv + 15) // 16
                    if warp_idx >= Int32(active_wg0_warps):
                        for local_t in cutlass.range(n_tiles, unroll=1):
                            s_slot = local_t & Int32(1)
                            if s_slot == Int32(0):
                                mbar_wait(
                                    mbar_arr.subview(MB_S_FULL + 0).data_ptr(),
                                    s_phase0,
                                )
                                s_phase0 = s_phase0 ^ Int32(1)
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_P_FULL + 0).data_ptr()
                                )
                            else:
                                mbar_wait(
                                    mbar_arr.subview(MB_S_FULL + 1).data_ptr(),
                                    s_phase1,
                                )
                                s_phase1 = s_phase1 ^ Int32(1)
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_P_FULL + 1).data_ptr()
                                )
                        pv_global_idx = pv_global_idx + n_tiles
                        g_last = pv_global_idx - Int32(1)
                        last_slot = g_last & Int32(1)
                        last_phase = (g_last >> Int32(1)) & Int32(1)
                        if last_slot == Int32(0):
                            mbar_wait(
                                mbar_arr.subview(MB_PV_DONE + 0).data_ptr(), last_phase
                            )
                        else:
                            mbar_wait(
                                mbar_arr.subview(MB_PV_DONE + 1).data_ptr(), last_phase
                            )
                        prims.mbarrier_arrive(mbar_arr.subview(MB_O_EMPTY).data_ptr())
                    else:
                        num_valid_pages = (cur_seq_kv + Int32(3)) >> Int32(2)
                        causal_end = cur_seq_kv - cur_q_len + q_tok_in_grp + Int32(1)
                        causal_tail_toks = causal_end & Int32(3)
                        causal_tail_blk_tok = causal_end - causal_tail_toks
                        unmasked_end_limit = cur_seq_kv - cur_q_len

                        m_log2 = Float32(NEG_INF_SCORE)
                        acc_sum = Float32(0.0)
                        has_valid_mass = cutlass.Boolean(False)
                        g_row_base = pv_global_idx

                        next_keep = load_membership_keep_word(
                            cur_route,
                            tile_begin,
                            q_tok_in_grp,
                            col_base,
                            num_valid_pages,
                            g_memberships,
                            membership_stride,
                            cfg=cfg,
                        )
                        for local_t in cutlass.range(n_tiles, unroll=1):
                            t_abs = tile_begin + local_t
                            s_slot = local_t & Int32(1)
                            s_tmem_col = Int32(TMEM_S0_COL)
                            if s_slot == Int32(0):
                                mbar_wait(
                                    mbar_arr.subview(MB_S_FULL + 0).data_ptr(),
                                    s_phase0,
                                )
                                s_phase0 = s_phase0 ^ Int32(1)
                                s_tmem_col = Int32(TMEM_S0_COL)
                            else:
                                mbar_wait(
                                    mbar_arr.subview(MB_S_FULL + 1).data_ptr(),
                                    s_phase1,
                                )
                                s_phase1 = s_phase1 ^ Int32(1)
                                s_tmem_col = Int32(TMEM_S1_COL)
                            keep_word = next_keep
                            if local_t + Int32(1) < n_tiles:
                                next_keep = load_membership_keep_word(
                                    cur_route,
                                    t_abs + Int32(1),
                                    q_tok_in_grp,
                                    col_base,
                                    num_valid_pages,
                                    g_memberships,
                                    membership_stride,
                                    cfg=cfg,
                                )
                            s_base = tmem_base + s_tmem_col
                            s_vals = cutlass.Array(
                                Float32, 64, space=cutlass.AddressSpace.rmem
                            )
                            c0 = tmem_ld(
                                s_base, num=32, tile_q=cfg.tile_q, q64_offset=64
                            )
                            c1 = tmem_ld(
                                s_base + Int32(32),
                                num=32,
                                tile_q=cfg.tile_q,
                                q64_offset=64,
                            )
                            prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                            for rj in cutlass.range_constexpr(32):
                                s_vals[rj] = c0[rj]
                                s_vals[32 + rj] = c1[rj]
                            tile_off_k = t_abs * Int32(128)
                            tile_unmasked = (
                                tile_off_k + Int32(128)
                            ) <= unmasked_end_limit
                            t_max = Float32(NEG_INF_SCORE)
                            if tile_unmasked:
                                for g16 in cutlass.range_constexpr(4):
                                    b0 = g16 * 16
                                    mf = mask_fmax16(
                                        s_vals[b0 + 0],
                                        s_vals[b0 + 1],
                                        s_vals[b0 + 2],
                                        s_vals[b0 + 3],
                                        s_vals[b0 + 4],
                                        s_vals[b0 + 5],
                                        s_vals[b0 + 6],
                                        s_vals[b0 + 7],
                                        s_vals[b0 + 8],
                                        s_vals[b0 + 9],
                                        s_vals[b0 + 10],
                                        s_vals[b0 + 11],
                                        s_vals[b0 + 12],
                                        s_vals[b0 + 13],
                                        s_vals[b0 + 14],
                                        s_vals[b0 + 15],
                                        (keep_word >> Uint32(g16 * 4)) & Uint32(0xF),
                                        t_max,
                                    )
                                    for k in cutlass.range_constexpr(16):
                                        s_vals[b0 + k] = mf[k]
                                    t_max = mf[16]
                            else:
                                tail_rel = causal_tail_blk_tok - tile_off_k
                                for blk in cutlass.range_constexpr(16):
                                    blk_keep = (
                                        (keep_word >> Uint32(blk)) & Uint32(1)
                                    ) != Uint32(0)
                                    blk_col = col_base + Int32(blk * 4)
                                    is_tail_blk = (causal_tail_toks != Int32(0)) & (
                                        blk_col == tail_rel
                                    )
                                    for tk in cutlass.range_constexpr(4):
                                        ok = blk_keep
                                        if cutlass.const_expr(tk > 0):
                                            ok = ok & (
                                                not (
                                                    is_tail_blk
                                                    & (Int32(tk) >= causal_tail_toks)
                                                )
                                            )
                                        s_vals[blk * 4 + tk] = cutlass.select_(
                                            ok,
                                            s_vals[blk * 4 + tk],
                                            Float32(NEG_INF_SCORE),
                                        )
                                for g8 in cutlass.range_constexpr(8):
                                    m8 = fmax8(
                                        s_vals[g8 * 8 + 0],
                                        s_vals[g8 * 8 + 1],
                                        s_vals[g8 * 8 + 2],
                                        s_vals[g8 * 8 + 3],
                                        s_vals[g8 * 8 + 4],
                                        s_vals[g8 * 8 + 5],
                                        s_vals[g8 * 8 + 6],
                                        s_vals[g8 * 8 + 7],
                                    )
                                    t_max = cute.math.max(t_max, m8, ftz=True)
                            peer_max = Float32(
                                prims.shfl_sync(
                                    0xFFFFFFFF, t_max, 16, 0x1F, prims.Shfl.BFLY
                                )
                            )
                            t_max = cute.math.max(t_max, peer_max, ftz=True)
                            tile_has_valid = t_max > Float32(-1.0e37)
                            t_max_log2 = t_max * softmax_scale_log2
                            need_rescale = cutlass.Boolean(False)
                            alpha = Float32(1.0)
                            if tile_has_valid:
                                if not has_valid_mass:
                                    m_log2 = t_max_log2
                                    has_valid_mass = cutlass.Boolean(True)
                                elif t_max_log2 > m_log2 + Float32(
                                    LAZY_REBASE_MARGIN_LOG2
                                ):
                                    alpha = cute.math.exp2(
                                        m_log2 - t_max_log2, fastmath=True
                                    )
                                    m_log2 = t_max_log2
                                    acc_sum = acc_sum * alpha
                                    need_rescale = cutlass.Boolean(True)
                            any_rescale = prims.vote_sync(
                                0xFFFFFFFF, need_rescale, prims.VoteSync.ANY
                            )
                            if any_rescale:
                                g_prev = g_row_base + local_t - Int32(1)
                                prev_slot = g_prev & Int32(1)
                                prev_phase = (g_prev >> Int32(1)) & Int32(1)
                                if prev_slot == Int32(0):
                                    mbar_wait(
                                        mbar_arr.subview(MB_PV_DONE + 0).data_ptr(),
                                        prev_phase,
                                    )
                                else:
                                    mbar_wait(
                                        mbar_arr.subview(MB_PV_DONE + 1).data_ptr(),
                                        prev_phase,
                                    )
                                scale_tmem_o_inline(tmem_base, alpha, tile_q=cfg.tile_q)
                            neg_m = Float32(0.0) - m_log2
                            if not has_valid_mass:
                                neg_m = Float32(0.0)
                            a0 = Float32(0.0)
                            a1 = Float32(0.0)
                            a2 = Float32(0.0)
                            a3 = Float32(0.0)
                            p_buf = cutlass.Array(
                                Int32, 16, space=cutlass.AddressSpace.rmem
                            )
                            for b32 in cutlass.range_constexpr(2):
                                base0 = b32 * 32
                                r0 = exp2_pack16_bf16(
                                    s_vals[base0 + 0],
                                    s_vals[base0 + 1],
                                    s_vals[base0 + 2],
                                    s_vals[base0 + 3],
                                    s_vals[base0 + 4],
                                    s_vals[base0 + 5],
                                    s_vals[base0 + 6],
                                    s_vals[base0 + 7],
                                    s_vals[base0 + 8],
                                    s_vals[base0 + 9],
                                    s_vals[base0 + 10],
                                    s_vals[base0 + 11],
                                    s_vals[base0 + 12],
                                    s_vals[base0 + 13],
                                    s_vals[base0 + 14],
                                    s_vals[base0 + 15],
                                    softmax_scale_log2,
                                    neg_m,
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                )
                                for k in cutlass.range_constexpr(8):
                                    p_buf[k] = r0[k]
                                a0, a1, a2, a3 = r0[8], r0[9], r0[10], r0[11]
                                base1 = b32 * 32 + 16
                                r1 = exp2_pack16_bf16(
                                    s_vals[base1 + 0],
                                    s_vals[base1 + 1],
                                    s_vals[base1 + 2],
                                    s_vals[base1 + 3],
                                    s_vals[base1 + 4],
                                    s_vals[base1 + 5],
                                    s_vals[base1 + 6],
                                    s_vals[base1 + 7],
                                    s_vals[base1 + 8],
                                    s_vals[base1 + 9],
                                    s_vals[base1 + 10],
                                    s_vals[base1 + 11],
                                    s_vals[base1 + 12],
                                    s_vals[base1 + 13],
                                    s_vals[base1 + 14],
                                    s_vals[base1 + 15],
                                    softmax_scale_log2,
                                    neg_m,
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                )
                                for k in cutlass.range_constexpr(8):
                                    p_buf[8 + k] = r1[k]
                                a0, a1, a2, a3 = r1[8], r1[9], r1[10], r1[11]
                                tmem_st_i32(
                                    s_base + Int32(b32 * 16),
                                    p_buf.data_ptr().load(count=16, alignment=4),
                                    tile_q=cfg.tile_q,
                                    q64_offset=32,
                                )
                            acc_sum = acc_sum + (a0 + a1) + (a2 + a3)
                            cute.arch.fence_view_async_tmem_store()
                            if s_slot == Int32(0):
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_P_FULL + 0).data_ptr()
                                )
                            else:
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_P_FULL + 1).data_ptr()
                                )
                        pv_global_idx = g_row_base + n_tiles
                        g_last = pv_global_idx - Int32(1)
                        last_slot = g_last & Int32(1)
                        last_phase = (g_last >> Int32(1)) & Int32(1)
                        if last_slot == Int32(0):
                            mbar_wait(
                                mbar_arr.subview(MB_PV_DONE + 0).data_ptr(), last_phase
                            )
                        else:
                            mbar_wait(
                                mbar_arr.subview(MB_PV_DONE + 1).data_ptr(), last_phase
                            )
                        acc_sum = acc_sum + Float32(
                            prims.shfl_sync(
                                0xFFFFFFFF, acc_sum, 16, 0x1F, prims.Shfl.BFLY
                            )
                        )
                        norm_rcp = cute.math.rcp(
                            cute.math.max(acc_sum, Float32(1.0e-12), ftz=True),
                            approx=True,
                        )
                        norm_scale = output_scale * norm_rcp
                        if cutlass.const_expr(cfg.use_cluster_dsmem_reduce):
                            epilogue_ready = cutlass.Boolean(True)
                            epilogue_norm_scale = norm_scale
                            epilogue_lse = Float32(-Float32.inf)
                            if acc_sum > Float32(0.0):
                                epilogue_lse = m_log2 + cute.math.log2(
                                    acc_sum, fastmath=True
                                )
                        else:
                            valid_out_row = q_tok_in_grp < cur_q_len
                            o_col_base = (lane >> Int32(4)) * Int32(128)
                            packed_o = cutlass.Array(
                                Int32, 64, space=cutlass.AddressSpace.rmem
                            )
                            for blk in cutlass.range_constexpr(8):
                                o_vals = tmem_ld(
                                    tmem_base + Int32(TMEM_O_COL + blk * 16),
                                    num=16,
                                    tile_q=cfg.tile_q,
                                    q64_offset=128,
                                )
                                prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                                p_lo = scale_pack16_o_bf16(
                                    o_vals[0],
                                    o_vals[1],
                                    o_vals[2],
                                    o_vals[3],
                                    o_vals[4],
                                    o_vals[5],
                                    o_vals[6],
                                    o_vals[7],
                                    o_vals[8],
                                    o_vals[9],
                                    o_vals[10],
                                    o_vals[11],
                                    o_vals[12],
                                    o_vals[13],
                                    o_vals[14],
                                    o_vals[15],
                                    norm_scale,
                                )
                                for k in cutlass.range_constexpr(8):
                                    packed_o[blk * 8 + k] = p_lo[k]
                            prims.mbarrier_arrive(
                                mbar_arr.subview(MB_O_EMPTY).data_ptr()
                            )
                            phys_row = (
                                (cur_q_off + q_tok_in_grp)
                                * Int32(cfg.num_kv_heads * cfg.heads_q_per_kv)
                                + cur_hk * Int32(cfg.heads_q_per_kv)
                                + local_head
                            )
                            dst_base64 = (
                                o_ptr.toint()
                                + Int64(phys_row) * Int64(512)
                                + Int64(o_col_base) * Int64(2)
                            )
                            if valid_out_row:
                                for sec in cutlass.range_constexpr(8):
                                    st_global_v8_b32_cs(
                                        dst_base64 + Int64(sec * 32),
                                        packed_o[sec * 8 + 0],
                                        packed_o[sec * 8 + 1],
                                        packed_o[sec * 8 + 2],
                                        packed_o[sec * 8 + 3],
                                        packed_o[sec * 8 + 4],
                                        packed_o[sec * 8 + 5],
                                        packed_o[sec * 8 + 6],
                                        packed_o[sec * 8 + 7],
                                    )
                else:
                    num_valid_pages = (cur_seq_kv + Int32(3)) >> Int32(2)
                    causal_end = cur_seq_kv - cur_q_len + q_tok_in_grp + Int32(1)
                    causal_tail_toks = causal_end & Int32(3)
                    causal_tail_blk_tok = causal_end - causal_tail_toks
                    unmasked_end_limit = cur_seq_kv - cur_q_len

                    m_log2 = Float32(NEG_INF_SCORE)
                    acc_sum = Float32(0.0)
                    has_valid_mass = cutlass.Boolean(False)
                    g_row_base = pv_global_idx

                    # Preload tile 0's membership word before waiting on S0
                    next_keep = load_membership_keep_word(
                        cur_route,
                        tile_begin,
                        q_tok_in_grp,
                        col_base,
                        num_valid_pages,
                        g_memberships,
                        membership_stride,
                        cfg=cfg,
                    )

                    for local_t in cutlass.range(n_tiles, unroll=1):
                        t_abs = tile_begin + local_t
                        s_slot = local_t & Int32(1)
                        s_tmem_col = Int32(TMEM_S0_COL)
                        if s_slot == Int32(0):
                            mbar_wait(
                                mbar_arr.subview(MB_S_FULL + 0).data_ptr(), s_phase0
                            )
                            s_phase0 = s_phase0 ^ Int32(1)
                            s_tmem_col = Int32(TMEM_S0_COL)
                        else:
                            mbar_wait(
                                mbar_arr.subview(MB_S_FULL + 1).data_ptr(), s_phase1
                            )
                            s_phase1 = s_phase1 ^ Int32(1)
                            s_tmem_col = Int32(TMEM_S1_COL)

                        keep_word = next_keep
                        if local_t + Int32(1) < n_tiles:
                            next_keep = load_membership_keep_word(
                                cur_route,
                                t_abs + Int32(1),
                                q_tok_in_grp,
                                col_base,
                                num_valid_pages,
                                g_memberships,
                                membership_stride,
                                cfg=cfg,
                            )

                        # Load S from TMEM (128 cols Q128 or 64 cols Q64) + sparse mask + row max
                        num_s_regs = 128 if cfg.tile_q == 128 else 64
                        s_base = tmem_base + s_tmem_col
                        s_vals = cutlass.Array(
                            Float32, num_s_regs, space=cutlass.AddressSpace.rmem
                        )
                        loaded_chunks = []
                        for ci in cutlass.range_constexpr(num_s_regs // 32):
                            loaded_chunks.append(
                                tmem_ld(
                                    s_base + Int32(ci * 32),
                                    num=32,
                                    tile_q=cfg.tile_q,
                                    q64_offset=64,
                                )
                            )
                        prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                        for ci in cutlass.range_constexpr(num_s_regs // 32):
                            for rj in cutlass.range_constexpr(32):
                                s_vals[ci * 32 + rj] = loaded_chunks[ci][rj]

                        tile_off_k = t_abs * Int32(128)
                        tile_unmasked = (tile_off_k + Int32(128)) <= unmasked_end_limit
                        t_max = Float32(NEG_INF_SCORE)

                        if tile_unmasked:
                            for g16 in cutlass.range_constexpr(num_s_regs // 16):
                                b0 = g16 * 16
                                mf = mask_fmax16(
                                    s_vals[b0 + 0],
                                    s_vals[b0 + 1],
                                    s_vals[b0 + 2],
                                    s_vals[b0 + 3],
                                    s_vals[b0 + 4],
                                    s_vals[b0 + 5],
                                    s_vals[b0 + 6],
                                    s_vals[b0 + 7],
                                    s_vals[b0 + 8],
                                    s_vals[b0 + 9],
                                    s_vals[b0 + 10],
                                    s_vals[b0 + 11],
                                    s_vals[b0 + 12],
                                    s_vals[b0 + 13],
                                    s_vals[b0 + 14],
                                    s_vals[b0 + 15],
                                    (keep_word >> Uint32(g16 * 4)) & Uint32(0xF),
                                    t_max,
                                )
                                for k in cutlass.range_constexpr(16):
                                    s_vals[b0 + k] = mf[k]
                                t_max = mf[16]
                        else:
                            tail_rel = causal_tail_blk_tok - tile_off_k
                            for blk in cutlass.range_constexpr(num_s_regs // 4):
                                blk_keep = (
                                    (keep_word >> Uint32(blk)) & Uint32(1)
                                ) != Uint32(0)
                                blk_col = col_base + Int32(blk * 4)
                                is_tail_blk = (causal_tail_toks != Int32(0)) & (
                                    blk_col == tail_rel
                                )
                                for tk in cutlass.range_constexpr(4):
                                    ok = blk_keep
                                    if cutlass.const_expr(tk > 0):
                                        ok = ok & (
                                            not (
                                                is_tail_blk
                                                & (Int32(tk) >= causal_tail_toks)
                                            )
                                        )
                                    s_vals[blk * 4 + tk] = cutlass.select_(
                                        ok,
                                        s_vals[blk * 4 + tk],
                                        Float32(NEG_INF_SCORE),
                                    )
                            for g8 in cutlass.range_constexpr(num_s_regs // 8):
                                m8 = fmax8(
                                    s_vals[g8 * 8 + 0],
                                    s_vals[g8 * 8 + 1],
                                    s_vals[g8 * 8 + 2],
                                    s_vals[g8 * 8 + 3],
                                    s_vals[g8 * 8 + 4],
                                    s_vals[g8 * 8 + 5],
                                    s_vals[g8 * 8 + 6],
                                    s_vals[g8 * 8 + 7],
                                )
                                t_max = cute.math.max(t_max, m8, ftz=True)

                        if cutlass.const_expr(cfg.tile_q == 64):
                            peer_max = Float32(
                                prims.shfl_sync(
                                    thread_mask=0xFFFFFFFF,
                                    val=t_max,
                                    offset=16,
                                    mask_and_clamp=0x1F,
                                    kind=prims.Shfl.BFLY,
                                )
                            )
                            t_max = cute.math.max(t_max, peer_max, ftz=True)

                        # Lazy online softmax rebase check (inline scale_o only if > +16 log2 jump!)
                        tile_has_valid = t_max > Float32(-1.0e37)
                        t_max_log2 = t_max * softmax_scale_log2
                        need_rescale = cutlass.Boolean(False)
                        alpha = Float32(1.0)
                        if tile_has_valid:
                            if not has_valid_mass:
                                m_log2 = t_max_log2
                                has_valid_mass = cutlass.Boolean(True)
                            elif t_max_log2 > m_log2 + Float32(LAZY_REBASE_MARGIN_LOG2):
                                alpha = cute.math.exp2(
                                    m_log2 - t_max_log2, fastmath=True
                                )
                                m_log2 = t_max_log2
                                acc_sum = acc_sum * alpha
                                need_rescale = cutlass.Boolean(True)

                        any_rescale = prims.vote_sync(
                            0xFFFFFFFF,
                            need_rescale,
                            prims.VoteSync.ANY,
                        )
                        if any_rescale:
                            g_prev = g_row_base + local_t - Int32(1)
                            prev_slot = g_prev & Int32(1)
                            prev_phase = (g_prev >> Int32(1)) & Int32(1)
                            if prev_slot == Int32(0):
                                mbar_wait(
                                    mbar_arr.subview(MB_PV_DONE + 0).data_ptr(),
                                    prev_phase,
                                )
                            else:
                                mbar_wait(
                                    mbar_arr.subview(MB_PV_DONE + 1).data_ptr(),
                                    prev_phase,
                                )
                            scale_tmem_o_inline(tmem_base, alpha, tile_q=cfg.tile_q)

                        # Fused Softmax exp2 + BF16x2 pack + in-place TMEM P store
                        neg_m = Float32(0.0) - m_log2
                        if not has_valid_mass:
                            neg_m = Float32(0.0)
                        a0 = Float32(0.0)
                        a1 = Float32(0.0)
                        a2 = Float32(0.0)
                        a3 = Float32(0.0)
                        p_buf = cutlass.Array(
                            Int32, 16, space=cutlass.AddressSpace.rmem
                        )
                        for b32 in cutlass.range_constexpr(num_s_regs // 32):
                            base0 = b32 * 32
                            r0 = exp2_pack16_bf16(
                                s_vals[base0 + 0],
                                s_vals[base0 + 1],
                                s_vals[base0 + 2],
                                s_vals[base0 + 3],
                                s_vals[base0 + 4],
                                s_vals[base0 + 5],
                                s_vals[base0 + 6],
                                s_vals[base0 + 7],
                                s_vals[base0 + 8],
                                s_vals[base0 + 9],
                                s_vals[base0 + 10],
                                s_vals[base0 + 11],
                                s_vals[base0 + 12],
                                s_vals[base0 + 13],
                                s_vals[base0 + 14],
                                s_vals[base0 + 15],
                                softmax_scale_log2,
                                neg_m,
                                a0,
                                a1,
                                a2,
                                a3,
                            )
                            for k in cutlass.range_constexpr(8):
                                p_buf[k] = r0[k]
                            a0, a1, a2, a3 = r0[8], r0[9], r0[10], r0[11]

                            base1 = b32 * 32 + 16
                            r1 = exp2_pack16_bf16(
                                s_vals[base1 + 0],
                                s_vals[base1 + 1],
                                s_vals[base1 + 2],
                                s_vals[base1 + 3],
                                s_vals[base1 + 4],
                                s_vals[base1 + 5],
                                s_vals[base1 + 6],
                                s_vals[base1 + 7],
                                s_vals[base1 + 8],
                                s_vals[base1 + 9],
                                s_vals[base1 + 10],
                                s_vals[base1 + 11],
                                s_vals[base1 + 12],
                                s_vals[base1 + 13],
                                s_vals[base1 + 14],
                                s_vals[base1 + 15],
                                softmax_scale_log2,
                                neg_m,
                                a0,
                                a1,
                                a2,
                                a3,
                            )
                            for k in cutlass.range_constexpr(8):
                                p_buf[8 + k] = r1[k]
                            a0, a1, a2, a3 = r1[8], r1[9], r1[10], r1[11]

                            tmem_st_i32(
                                s_base + Int32(b32 * 16),
                                p_buf.data_ptr().load(count=16, alignment=4),
                                tile_q=cfg.tile_q,
                                q64_offset=32,
                            )
                            if cutlass.const_expr(cfg.tile_q == 128 and b32 == 1):
                                # 2x64 P streaming: release first 64 keys to MMA while Softmax
                                # computes exp2 on keys 64..127!
                                cute.arch.fence_view_async_tmem_store()
                                if s_slot == Int32(0):
                                    prims.mbarrier_arrive(
                                        mbar_arr.subview(MB_P_FULL + 0).data_ptr()
                                    )
                                else:
                                    prims.mbarrier_arrive(
                                        mbar_arr.subview(MB_P_FULL + 1).data_ptr()
                                    )

                        acc_sum = acc_sum + (a0 + a1) + (a2 + a3)
                        cute.arch.fence_view_async_tmem_store()
                        if cutlass.const_expr(cfg.tile_q == 128):
                            if s_slot == Int32(0):
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_P_HI + 0).data_ptr()
                                )
                            else:
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_P_HI + 1).data_ptr()
                                )
                        else:
                            if s_slot == Int32(0):
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_P_FULL + 0).data_ptr()
                                )
                            else:
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_P_FULL + 1).data_ptr()
                                )

                    # --- Epilogue: Wait final PV, drain TMEM O -> Regs, release TMEM O EARLY, store! ---
                    pv_global_idx = g_row_base + n_tiles
                    g_last = pv_global_idx - Int32(1)
                    last_slot = g_last & Int32(1)
                    last_phase = (g_last >> Int32(1)) & Int32(1)
                    if last_slot == Int32(0):
                        mbar_wait(
                            mbar_arr.subview(MB_PV_DONE + 0).data_ptr(), last_phase
                        )
                    else:
                        mbar_wait(
                            mbar_arr.subview(MB_PV_DONE + 1).data_ptr(), last_phase
                        )

                    if cutlass.const_expr(cfg.tile_q == 64):
                        acc_sum = acc_sum + Float32(
                            prims.shfl_sync(
                                thread_mask=0xFFFFFFFF,
                                val=acc_sum,
                                offset=16,
                                mask_and_clamp=0x1F,
                                kind=prims.Shfl.BFLY,
                            )
                        )

                    norm_rcp = cute.math.rcp(
                        cute.math.max(acc_sum, Float32(1.0e-12), ftz=True), approx=True
                    )
                    norm_scale = output_scale * norm_rcp
                    if cutlass.const_expr(cfg.use_cluster_dsmem_reduce):
                        epilogue_ready = cutlass.Boolean(True)
                        epilogue_norm_scale = norm_scale
                        epilogue_lse = Float32(-Float32.inf)
                        if acc_sum > Float32(0.0):
                            epilogue_lse = m_log2 + cute.math.log2(
                                acc_sum, fastmath=True
                            )
                    else:
                        valid_out_row = q_tok_in_grp < cur_q_len
                        o_cols = 256 if cfg.tile_q == 128 else 128
                        o_col_base = (
                            Int32(0)
                            if cfg.tile_q == 128
                            else (lane >> Int32(4)) * Int32(128)
                        )
                        packed_o = cutlass.Array(
                            Int32, o_cols // 2, space=cutlass.AddressSpace.rmem
                        )
                        for blk in cutlass.range_constexpr(o_cols // 16):
                            o_vals = tmem_ld(
                                tmem_base + Int32(TMEM_O_COL + blk * 16),
                                num=16,
                                tile_q=cfg.tile_q,
                                q64_offset=128,
                            )
                            prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                            p_lo = scale_pack16_o_bf16(
                                o_vals[0],
                                o_vals[1],
                                o_vals[2],
                                o_vals[3],
                                o_vals[4],
                                o_vals[5],
                                o_vals[6],
                                o_vals[7],
                                o_vals[8],
                                o_vals[9],
                                o_vals[10],
                                o_vals[11],
                                o_vals[12],
                                o_vals[13],
                                o_vals[14],
                                o_vals[15],
                                norm_scale,
                            )
                            for k in cutlass.range_constexpr(8):
                                packed_o[blk * 8 + k] = p_lo[k]

                        prims.mbarrier_arrive(mbar_arr.subview(MB_O_EMPTY).data_ptr())

                        if cutlass.const_expr(cfg.use_split_kv):
                            if active_splits > Int32(1):
                                logical_kv_idx = Int64(cur_route) * Int64(
                                    cfg.num_kv_heads
                                ) + Int64(cur_hk)
                                if cutlass.const_expr(cfg.use_adaptive_wf):
                                    wf_slot = (
                                        Int64(cur_hk) * Int64(tail_unsplit_n)
                                        + Int64(cur_split_id)
                                        + Int64(init_split_idx)
                                    )
                                    partial_row = wf_slot * Int64(
                                        runtime_q_cap_rows
                                    ) + Int64(row_idx)
                                else:
                                    partial_row = (
                                        logical_kv_idx * Int64(runtime_splits)
                                        + Int64(init_split_idx)
                                    ) * Int64(runtime_q_cap_rows) + Int64(row_idx)
                                dst_base64 = (
                                    partial_o_ptr.toint()
                                    + partial_row * Int64(256 * 2)
                                    + Int64(o_col_base) * Int64(2)
                                )
                                if valid_out_row:
                                    for sec in cutlass.range_constexpr(o_cols // 16):
                                        st_global_v8_b32_cs(
                                            dst_base64 + Int64(sec * 32),
                                            packed_o[sec * 8 + 0],
                                            packed_o[sec * 8 + 1],
                                            packed_o[sec * 8 + 2],
                                            packed_o[sec * 8 + 3],
                                            packed_o[sec * 8 + 4],
                                            packed_o[sec * 8 + 5],
                                            packed_o[sec * 8 + 6],
                                            packed_o[sec * 8 + 7],
                                        )
                                    if o_col_base == Int32(0):
                                        lse_val = Float32(-Float32.inf)
                                        if acc_sum > Float32(0.0):
                                            lse_val = m_log2 + cute.math.log2(
                                                acc_sum, fastmath=True
                                            )
                                        stats_p = cutlass.inttoptr(
                                            partial_stats_ptr.toint()
                                            + partial_row * Int64(4),
                                            mem_space=1,
                                            dtype=Float32,
                                        )
                                        stats_p.store(lse_val, alignment=4)
                                if cutlass.const_expr(cfg.use_fused_split_reduce):
                                    # Lock-free last-CTA-reduces completion (no co-residency spin-wait,
                                    # safe under MPS and green-context SM partitioning).
                                    prims.barrier_cta_sync(2, thread_count=128)
                                    if wg_tid == Int32(0):
                                        cnt_addr64 = (
                                            split_kv_counter_ptr.toint()
                                            + logical_kv_idx * Int64(4)
                                        )
                                        prev = fence_and_atomic_add_s32(cnt_addr64)
                                        is_last = prev == (active_splits - Int32(1))
                                        work_ring[Int32(0)] = cutlass.select_(
                                            is_last, Int32(1), Int32(0)
                                        )
                                        if is_last:
                                            st_global_relaxed_s32(cnt_addr64, Int32(0))
                            else:
                                phys_row = (
                                    (cur_q_off + q_tok_in_grp)
                                    * Int32(cfg.num_kv_heads * cfg.heads_q_per_kv)
                                    + cur_hk * Int32(cfg.heads_q_per_kv)
                                    + local_head
                                )
                                dst_base64 = (
                                    o_ptr.toint()
                                    + Int64(phys_row) * Int64(256 * 2)
                                    + Int64(o_col_base) * Int64(2)
                                )
                                if valid_out_row:
                                    for sec in cutlass.range_constexpr(o_cols // 16):
                                        st_global_v8_b32_cs(
                                            dst_base64 + Int64(sec * 32),
                                            packed_o[sec * 8 + 0],
                                            packed_o[sec * 8 + 1],
                                            packed_o[sec * 8 + 2],
                                            packed_o[sec * 8 + 3],
                                            packed_o[sec * 8 + 4],
                                            packed_o[sec * 8 + 5],
                                            packed_o[sec * 8 + 6],
                                            packed_o[sec * 8 + 7],
                                        )
                        elif cutlass.const_expr(cfg.use_tail_split):
                            if (cur_tail_slot >= Int32(0)) & (
                                total_kv_tiles >= Int32(2)
                            ):
                                my_lse = Float32(-Float32.inf)
                                if acc_sum > Float32(0.0):
                                    my_lse = m_log2 + cute.math.log2(
                                        acc_sum, fastmath=True
                                    )
                                my_slot = cur_tail_slot * Int32(2) + cur_split_id
                                p_row = Int64(my_slot) * Int64(128) + Int64(row_idx)
                                col_b = Int64(o_col_base) * Int64(2)
                                dst_p64 = (
                                    partial_o_ptr.toint() + p_row * Int64(512) + col_b
                                )
                                if valid_out_row:
                                    for sec in cutlass.range_constexpr(o_cols // 16):
                                        st_global_v8_b32_cs(
                                            dst_p64 + Int64(sec * 32),
                                            packed_o[sec * 8 + 0],
                                            packed_o[sec * 8 + 1],
                                            packed_o[sec * 8 + 2],
                                            packed_o[sec * 8 + 3],
                                            packed_o[sec * 8 + 4],
                                            packed_o[sec * 8 + 5],
                                            packed_o[sec * 8 + 6],
                                            packed_o[sec * 8 + 7],
                                        )
                                    if o_col_base == Int32(0):
                                        st_p = cutlass.inttoptr(
                                            partial_stats_ptr.toint()
                                            + p_row * Int64(4),
                                            mem_space=1,
                                            dtype=Float32,
                                        )
                                        st_p.store(my_lse, alignment=4)
                                prims.barrier_cta_sync(2, thread_count=128)
                                if wg_tid == Int32(0):
                                    cnt64 = split_kv_counter_ptr.toint() + Int64(
                                        cur_tail_slot
                                    ) * Int64(4)
                                    prev = fence_and_atomic_add_s32(cnt64)
                                    is_second = prev == Int32(1)
                                    epi_flag[Int32(0)] = cutlass.select_(
                                        is_second, Int32(1), Int32(0)
                                    )
                                    if is_second:
                                        st_global_relaxed_s32(cnt64, Int32(0))
                                prims.barrier_cta_sync(2, thread_count=128)
                                if Int32(epi_flag[Int32(0)]) != Int32(0):
                                    if valid_out_row:
                                        peer_slot = cur_tail_slot * Int32(2) + (
                                            cur_split_id ^ Int32(1)
                                        )
                                        peer_row = Int64(peer_slot) * Int64(
                                            128
                                        ) + Int64(row_idx)
                                        peer_lse = cutlass.inttoptr(
                                            partial_stats_ptr.toint()
                                            + peer_row * Int64(4),
                                            mem_space=1,
                                            dtype=Float32,
                                        ).load(alignment=4)
                                        m_both = cute.math.max(
                                            my_lse, peer_lse, ftz=True
                                        )
                                        wm = Float32(0.0)
                                        if my_lse > Float32(-1.0e30):
                                            wm = cute.math.exp2(
                                                my_lse - m_both, fastmath=True
                                            )
                                        wp = Float32(0.0)
                                        if peer_lse > Float32(-1.0e30):
                                            wp = cute.math.exp2(
                                                peer_lse - m_both, fastmath=True
                                            )
                                        inv_w = cute.math.rcp(
                                            cute.math.max(
                                                wm + wp, Float32(1.0e-12), ftz=True
                                            ),
                                            approx=True,
                                        )
                                        w_me = wm * inv_w
                                        w_peer = wp * inv_w
                                        phys_row = (
                                            (cur_q_off + q_tok_in_grp)
                                            * Int32(
                                                cfg.num_kv_heads * cfg.heads_q_per_kv
                                            )
                                            + cur_hk * Int32(cfg.heads_q_per_kv)
                                            + local_head
                                        )
                                        dst_base64 = (
                                            o_ptr.toint()
                                            + Int64(phys_row) * Int64(512)
                                            + col_b
                                        )
                                        peer_base64 = (
                                            partial_o_ptr.toint()
                                            + peer_row * Int64(512)
                                            + col_b
                                        )
                                        for sec in cutlass.range_constexpr(
                                            o_cols // 16
                                        ):
                                            m0, m1, m2, m3 = ld_global_v4_b32(
                                                dst_p64 + Int64(sec * 32)
                                            )
                                            m4, m5, m6, m7 = ld_global_v4_b32(
                                                dst_p64 + Int64(sec * 32 + 16)
                                            )
                                            q0, q1, q2, q3 = ld_global_v4_b32(
                                                peer_base64 + Int64(sec * 32)
                                            )
                                            q4, q5, q6, q7 = ld_global_v4_b32(
                                                peer_base64 + Int64(sec * 32 + 16)
                                            )
                                            r0, r1, r2, r3 = blend4_bf16x2(
                                                m0,
                                                m1,
                                                m2,
                                                m3,
                                                q0,
                                                q1,
                                                q2,
                                                q3,
                                                w_me,
                                                w_peer,
                                            )
                                            r4, r5, r6, r7 = blend4_bf16x2(
                                                m4,
                                                m5,
                                                m6,
                                                m7,
                                                q4,
                                                q5,
                                                q6,
                                                q7,
                                                w_me,
                                                w_peer,
                                            )
                                            st_global_v8_b32_cs(
                                                dst_base64 + Int64(sec * 32),
                                                r0,
                                                r1,
                                                r2,
                                                r3,
                                                r4,
                                                r5,
                                                r6,
                                                r7,
                                            )
                            else:
                                phys_row = (
                                    (cur_q_off + q_tok_in_grp)
                                    * Int32(cfg.num_kv_heads * cfg.heads_q_per_kv)
                                    + cur_hk * Int32(cfg.heads_q_per_kv)
                                    + local_head
                                )
                                dst_base64 = (
                                    o_ptr.toint()
                                    + Int64(phys_row) * Int64(256 * 2)
                                    + Int64(o_col_base) * Int64(2)
                                )
                                if valid_out_row:
                                    for sec in cutlass.range_constexpr(o_cols // 16):
                                        st_global_v8_b32_cs(
                                            dst_base64 + Int64(sec * 32),
                                            packed_o[sec * 8 + 0],
                                            packed_o[sec * 8 + 1],
                                            packed_o[sec * 8 + 2],
                                            packed_o[sec * 8 + 3],
                                            packed_o[sec * 8 + 4],
                                            packed_o[sec * 8 + 5],
                                            packed_o[sec * 8 + 6],
                                            packed_o[sec * 8 + 7],
                                        )
                        else:
                            phys_row = (
                                (cur_q_off + q_tok_in_grp)
                                * Int32(cfg.num_kv_heads * cfg.heads_q_per_kv)
                                + cur_hk * Int32(cfg.heads_q_per_kv)
                                + local_head
                            )
                            dst_base64 = (
                                o_ptr.toint()
                                + Int64(phys_row) * Int64(256 * 2)
                                + Int64(o_col_base) * Int64(2)
                            )
                            if valid_out_row:
                                for sec in cutlass.range_constexpr(o_cols // 16):
                                    st_global_v8_b32_cs(
                                        dst_base64 + Int64(sec * 32),
                                        packed_o[sec * 8 + 0],
                                        packed_o[sec * 8 + 1],
                                        packed_o[sec * 8 + 2],
                                        packed_o[sec * 8 + 3],
                                        packed_o[sec * 8 + 4],
                                        packed_o[sec * 8 + 5],
                                        packed_o[sec * 8 + 6],
                                        packed_o[sec * 8 + 7],
                                    )

            if cutlass.const_expr(cfg.use_persistent):
                mbar_wait(mbar_arr.subview(MB_WORK_FULL + w_slot).data_ptr(), w_phase)
                wb = w_slot * Int32(WORK_STRIDE_I32)
                cur_route = cute.arch.make_warp_uniform(Int32(work_ring[wb + Int32(0)]))
                cur_hk = cute.arch.make_warp_uniform(Int32(work_ring[wb + Int32(1)]))
                cur_seq_kv = cute.arch.make_warp_uniform(
                    Int32(work_ring[wb + Int32(2)])
                )
                cur_q_off = cute.arch.make_warp_uniform(Int32(work_ring[wb + Int32(3)]))
                cur_q_len = cute.arch.make_warp_uniform(Int32(work_ring[wb + Int32(4)]))
                cur_valid = cute.arch.make_warp_uniform(
                    Int32(work_ring[wb + Int32(5)])
                ) != Int32(0)
                if cutlass.const_expr(cfg.use_tail_split):
                    cur_tail_slot = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(6)])
                    )
                    cur_split_id = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(7)])
                    )
                cute.arch.sync_warp()
                if prims.elect_sync():
                    prims.mbarrier_arrive(
                        mbar_arr.subview(MB_WORK_EMPTY + w_slot).data_ptr()
                    )
                w_slot = w_slot ^ Int32(1)
                if w_slot == Int32(0):
                    w_phase = w_phase ^ Int32(1)
            else:
                cur_valid = cutlass.Boolean(False)

        # Wait for WG1/WG2/WG3 to retire mainloop (sXF is now 100% FREE!)
        prims.barrier_cta_sync(1, thread_count=512)
        if cutlass.const_expr(cfg.use_cluster_dsmem_reduce):
            dsmem_o_base = smem_base_addr + Int32(cfg.smem_xf_offset)
            dsmem_lse_base = dsmem_o_base + Int32(cfg.tile_q * 512)
            o_cols = 256 if cfg.tile_q == 128 else 128
            o_col_base = (
                Int32(0) if cfg.tile_q == 128 else (lane >> Int32(4)) * Int32(128)
            )
            if epilogue_ready:
                row_smem = dsmem_o_base + (row_idx << Int32(9))
                r_swz = row_idx & Int32(7)
                c_base = o_col_base >> Int32(3)
                for blk in cutlass.range_constexpr(o_cols // 16):
                    o_vals = tmem_ld(
                        tmem_base + Int32(TMEM_O_COL + blk * 16),
                        num=16,
                        tile_q=cfg.tile_q,
                        q64_offset=128,
                    )
                    prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                    p_lo = scale_pack16_o_bf16(
                        o_vals[0],
                        o_vals[1],
                        o_vals[2],
                        o_vals[3],
                        o_vals[4],
                        o_vals[5],
                        o_vals[6],
                        o_vals[7],
                        o_vals[8],
                        o_vals[9],
                        o_vals[10],
                        o_vals[11],
                        o_vals[12],
                        o_vals[13],
                        o_vals[14],
                        o_vals[15],
                        epilogue_norm_scale,
                    )
                    st_shared_v4_b32(
                        row_smem + (((c_base + Int32(blk * 2)) ^ r_swz) << Int32(4)),
                        p_lo[0],
                        p_lo[1],
                        p_lo[2],
                        p_lo[3],
                    )
                    st_shared_v4_b32(
                        row_smem
                        + (((c_base + Int32(blk * 2 + 1)) ^ r_swz) << Int32(4)),
                        p_lo[4],
                        p_lo[5],
                        p_lo[6],
                        p_lo[7],
                    )
                if o_col_base == Int32(0):
                    st_shared_f32(dsmem_lse_base + (row_idx << Int32(2)), epilogue_lse)
            else:
                if o_col_base == Int32(0):
                    st_shared_f32(
                        dsmem_lse_base + (row_idx << Int32(2)), Float32(-Float32.inf)
                    )
            prims.barrier_cta_sync(2, thread_count=128)
            if warp_idx == Int32(0):
                prims.tcgen05_dealloc(
                    prims.make_tmem_ptr(tmem_base, cutlass.Int8),
                    TMEM_TOTAL_COLS,
                    group=prims.CTAGroup.CTA_1,
                )
            prims.barrier_cta_sync(1, thread_count=512)
            prims.barrier_cluster_arrive()
            prims.barrier_cluster_wait()
            cluster_dsmem_split_reduce_16w(
                warp_idx,
                lane,
                init_split_idx,
                cur_hk,
                cur_q_off,
                cur_q_len,
                active_splits,
                runtime_splits,
                dsmem_o_base,
                dsmem_lse_base,
                o_ptr,
                cfg=cfg,
            )
            prims.barrier_cluster_arrive_relaxed()
            prims.barrier_cluster_wait()
        else:
            if warp_idx == Int32(0):
                prims.tcgen05_dealloc(
                    prims.make_tmem_ptr(tmem_base, cutlass.Int8),
                    TMEM_TOTAL_COLS,
                    group=prims.CTAGroup.CTA_1,
                )
            if cutlass.const_expr(cfg.use_fused_split_reduce):
                if Int32(work_ring[Int32(0)]) != Int32(0):
                    if cutlass.const_expr(cfg.use_adaptive_wf):
                        sb0 = Int64(cur_hk) * Int64(tail_unsplit_n) + Int64(
                            cur_split_id
                        )
                    else:
                        sb0 = (
                            Int64(cur_route) * Int64(cfg.num_kv_heads) + Int64(cur_hk)
                        ) * Int64(runtime_splits)
                    fused_split_kv_reduce_16w(
                        warp_idx,
                        lane,
                        cur_route,
                        cur_hk,
                        cur_q_off,
                        cur_q_len,
                        active_splits,
                        runtime_q_cap_rows,
                        o_ptr,
                        partial_o_ptr,
                        partial_stats_ptr,
                        sb0,
                        init_split_idx,
                        cfg=cfg,
                    )
            elif cutlass.const_expr(cfg.use_pdl and cfg.use_split_kv):
                prims.barrier_cta_sync(2, thread_count=128)
                prims.griddepcontrol(kind=prims.GridDepAction.LAUNCH_DEPENDENTS)

    elif warp_idx < Int32(12):
        # -----------------------------------------------------------------
        # WG1 + WG2 (warps 4..11): NVFP4 -> BF16 SW128 Transform (96 regs)
        # -----------------------------------------------------------------
        cute.arch.setmaxregister_decrease(96)
        lane = cute.arch.lane_idx()
        (
            init_split_idx,
            init_hk,
            init_route,
            init_seq_kv,
            init_q_off,
            init_q_len,
            init_q1_row_unused,
            init_q1_req_unused,
            init_q1_vis_unused,
        ) = resolve_init_work(
            init_work,
            g_seqlens_kv,
            g_cu_seqlens_q,
            g_q1_t2r,
            g_q1_pos,
            q1_block_topk,
            q1_model_len,
            num_routes,
            tail_unsplit_n,
            cfg=cfg,
        )
        t_warp = warp_idx - Int32(4)  # 0..7
        if cutlass.const_expr(not cfg.interleaved_kv):
            # sep gather4 0-way SMEM bank-conflict mapping: 16 tokens x 2 slabs per warp
            slab_in_half = lane & Int32(1)
            token = (t_warp << Int32(4)) + (lane >> Int32(1))
        else:
            slab_in_half = t_warp >> Int32(2)  # 0 or 1
            token = ((t_warp & Int32(3)) << Int32(5)) + lane  # 0..127

        raw_slot = Int32(0)
        raw_phase = Int32(0)
        xf_slot = Int32(0)
        xf_empty_phase = Int32(1)  # producers start at phase 1 (immediately free)
        w_slot = Int32(0)
        w_phase = Int32(0)

        cur_seq_kv = init_seq_kv
        cur_q_len = init_q_len
        cur_tail_slot = init_q1_req_unused
        cur_split_id = init_q1_vis_unused
        cur_valid = cutlass.Boolean(True)

        raw_base_addr = smem_base_addr + Int32(cfg.smem_raw_offset)
        xf_base_addr = smem_base_addr + Int32(cfg.smem_xf_offset)

        while cur_valid:
            _, _, n_tiles, _ = compute_cta_kv_tile_range(
                cur_seq_kv,
                init_split_idx,
                cur_tail_slot,
                cur_split_id,
                runtime_splits,
                cfg=cfg,
            )
            if (n_tiles > Int32(0)) & (cur_q_len > Int32(0)):
                # Order matches Loader & MMA: K(0), [K(t+1), V(t)] for t=0..n_tiles-2, V(n_tiles-1)
                if cutlass.const_expr(cfg.interleaved_kv):
                    # Rows layout is identical for K and V -> 1 unified 0-way 16-byte ld.shared scale loop!
                    total_raw_tiles = n_tiles + n_tiles
                    for _ in cutlass.range(total_raw_tiles, unroll=1):
                        mbar_wait(
                            mbar_arr.subview(MB_RAW_FULL + raw_slot).data_ptr(),
                            raw_phase,
                        )
                        if cutlass.const_expr(cfg.is_nhd_kv and not cfg.interleaved_kv):
                            mbar_wait(
                                mbar_arr.subview(MB_SF_FULL + raw_slot).data_ptr(),
                                raw_phase,
                            )
                        r_addr = raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes)
                        xf_slot, xf_empty_phase = transform_rows_tile_both_halves(
                            r_addr,
                            xf_base_addr,
                            xf_slot,
                            xf_empty_phase,
                            raw_slot,
                            token,
                            slab_in_half,
                            mbar_arr,
                            cfg=cfg,
                        )
                        raw_slot = raw_slot + Int32(1)
                        if raw_slot == Int32(cfg.num_raw_stages):
                            raw_slot = Int32(0)
                            raw_phase = raw_phase ^ Int32(1)
                else:
                    # Head: K(0)
                    mbar_wait(
                        mbar_arr.subview(MB_RAW_FULL + raw_slot).data_ptr(), raw_phase
                    )
                    if cutlass.const_expr(cfg.is_nhd_kv and not cfg.interleaved_kv):
                        mbar_wait(
                            mbar_arr.subview(MB_SF_FULL + raw_slot).data_ptr(),
                            raw_phase,
                        )
                    r_addr = raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes)
                    for d_half in cutlass.range_constexpr(2):
                        mbar_wait(
                            mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                            xf_empty_phase,
                        )
                        transform_half_tile(
                            r_addr,
                            xf_base_addr + xf_slot * Int32(cfg.xf_stage_bytes),
                            token,
                            slab_in_half,
                            d_half=d_half,
                            is_v=False,
                            cfg=cfg,
                        )
                        if cutlass.const_expr(d_half == 1):
                            prims.mbarrier_arrive(
                                mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr()
                            )
                        cute.arch.fence_view_async_shared()
                        prims.mbarrier_arrive(
                            mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr()
                        )
                        xf_slot = xf_slot + Int32(1)
                        if xf_slot == Int32(cfg.num_xf_stages):
                            xf_slot = Int32(0)
                            xf_empty_phase = xf_empty_phase ^ Int32(1)
                    raw_slot = raw_slot + Int32(1)
                    if raw_slot == Int32(cfg.num_raw_stages):
                        raw_slot = Int32(0)
                        raw_phase = raw_phase ^ Int32(1)

                    # Loop: K(t+1), then V(t)
                    for _ in cutlass.range(n_tiles - Int32(1), unroll=1):
                        mbar_wait(
                            mbar_arr.subview(MB_RAW_FULL + raw_slot).data_ptr(),
                            raw_phase,
                        )
                        if cutlass.const_expr(cfg.is_nhd_kv and not cfg.interleaved_kv):
                            mbar_wait(
                                mbar_arr.subview(MB_SF_FULL + raw_slot).data_ptr(),
                                raw_phase,
                            )
                        r_addr = raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes)
                        for d_half in cutlass.range_constexpr(2):
                            mbar_wait(
                                mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                                xf_empty_phase,
                            )
                            transform_half_tile(
                                r_addr,
                                xf_base_addr + xf_slot * Int32(cfg.xf_stage_bytes),
                                token,
                                slab_in_half,
                                d_half=d_half,
                                is_v=False,
                                cfg=cfg,
                            )
                            if cutlass.const_expr(d_half == 1):
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr()
                                )
                            cute.arch.fence_view_async_shared()
                            prims.mbarrier_arrive(
                                mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr()
                            )
                            xf_slot = xf_slot + Int32(1)
                            if xf_slot == Int32(cfg.num_xf_stages):
                                xf_slot = Int32(0)
                                xf_empty_phase = xf_empty_phase ^ Int32(1)
                        raw_slot = raw_slot + Int32(1)
                        if raw_slot == Int32(cfg.num_raw_stages):
                            raw_slot = Int32(0)
                            raw_phase = raw_phase ^ Int32(1)

                        mbar_wait(
                            mbar_arr.subview(MB_RAW_FULL + raw_slot).data_ptr(),
                            raw_phase,
                        )
                        if cutlass.const_expr(cfg.is_nhd_kv and not cfg.interleaved_kv):
                            mbar_wait(
                                mbar_arr.subview(MB_SF_FULL + raw_slot).data_ptr(),
                                raw_phase,
                            )
                        r_addr = raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes)
                        for d_half in cutlass.range_constexpr(2):
                            mbar_wait(
                                mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                                xf_empty_phase,
                            )
                            transform_half_tile(
                                r_addr,
                                xf_base_addr + xf_slot * Int32(cfg.xf_stage_bytes),
                                token,
                                slab_in_half,
                                d_half=d_half,
                                is_v=True,
                                cfg=cfg,
                            )
                            if cutlass.const_expr(d_half == 1):
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr()
                                )
                            cute.arch.fence_view_async_shared()
                            prims.mbarrier_arrive(
                                mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr()
                            )
                            xf_slot = xf_slot + Int32(1)
                            if xf_slot == Int32(cfg.num_xf_stages):
                                xf_slot = Int32(0)
                                xf_empty_phase = xf_empty_phase ^ Int32(1)
                        raw_slot = raw_slot + Int32(1)
                        if raw_slot == Int32(cfg.num_raw_stages):
                            raw_slot = Int32(0)
                            raw_phase = raw_phase ^ Int32(1)

                    # Tail: V(n_tiles - 1)
                    mbar_wait(
                        mbar_arr.subview(MB_RAW_FULL + raw_slot).data_ptr(), raw_phase
                    )
                    if cutlass.const_expr(cfg.is_nhd_kv and not cfg.interleaved_kv):
                        mbar_wait(
                            mbar_arr.subview(MB_SF_FULL + raw_slot).data_ptr(),
                            raw_phase,
                        )
                    r_addr = raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes)
                    for d_half in cutlass.range_constexpr(2):
                        mbar_wait(
                            mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                            xf_empty_phase,
                        )
                        transform_half_tile(
                            r_addr,
                            xf_base_addr + xf_slot * Int32(cfg.xf_stage_bytes),
                            token,
                            slab_in_half,
                            d_half=d_half,
                            is_v=True,
                            cfg=cfg,
                        )
                        if cutlass.const_expr(d_half == 1):
                            prims.mbarrier_arrive(
                                mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr()
                            )
                        cute.arch.fence_view_async_shared()
                        prims.mbarrier_arrive(
                            mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr()
                        )
                        xf_slot = xf_slot + Int32(1)
                        if xf_slot == Int32(cfg.num_xf_stages):
                            xf_slot = Int32(0)
                            xf_empty_phase = xf_empty_phase ^ Int32(1)
                    raw_slot = raw_slot + Int32(1)
                    if raw_slot == Int32(cfg.num_raw_stages):
                        raw_slot = Int32(0)
                        raw_phase = raw_phase ^ Int32(1)

            if cutlass.const_expr(cfg.use_persistent):
                mbar_wait(mbar_arr.subview(MB_WORK_FULL + w_slot).data_ptr(), w_phase)
                wb = w_slot * Int32(WORK_STRIDE_I32)
                cur_seq_kv = cute.arch.make_warp_uniform(
                    Int32(work_ring[wb + Int32(2)])
                )
                cur_q_len = cute.arch.make_warp_uniform(Int32(work_ring[wb + Int32(4)]))
                cur_valid = cute.arch.make_warp_uniform(
                    Int32(work_ring[wb + Int32(5)])
                ) != Int32(0)
                if cutlass.const_expr(cfg.use_tail_split):
                    cur_tail_slot = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(6)])
                    )
                    cur_split_id = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(7)])
                    )
                cute.arch.sync_warp()
                if prims.elect_sync():
                    prims.mbarrier_arrive(
                        mbar_arr.subview(MB_WORK_EMPTY + w_slot).data_ptr()
                    )
                w_slot = w_slot ^ Int32(1)
                if w_slot == Int32(0):
                    w_phase = w_phase ^ Int32(1)
            else:
                cur_valid = cutlass.Boolean(False)

        if cutlass.const_expr(cfg.use_cluster_dsmem_reduce):
            # Sync 1: retire mainloop so WG0 can write TMEM O -> dead sXF SMEM
            prims.barrier_cta_sync(1, thread_count=512)
            # Sync 2: wait for WG0 to finish writing dsmem_o & dsmem_lse
            prims.barrier_cta_sync(1, thread_count=512)
            prims.barrier_cluster_arrive()
            prims.barrier_cluster_wait()
            t_tot = (init_seq_kv + Int32(127)) >> Int32(7)
            t_act = cute.math.min(runtime_splits, cute.math.max(t_tot, Int32(1)))
            dsmem_o_base = smem_base_addr + Int32(cfg.smem_xf_offset)
            dsmem_lse_base = dsmem_o_base + Int32(cfg.tile_q * 512)
            cluster_dsmem_split_reduce_16w(
                warp_idx,
                lane,
                init_split_idx,
                init_hk,
                init_q_off,
                init_q_len,
                t_act,
                runtime_splits,
                dsmem_o_base,
                dsmem_lse_base,
                o_ptr,
                cfg=cfg,
            )
            prims.barrier_cluster_arrive_relaxed()
            prims.barrier_cluster_wait()
        elif cutlass.const_expr(cfg.use_fused_split_reduce):
            # Sync with WG0 (which writes work_ring[0] before barrier 1) so WG1-2
            # joins WG0+WG3 for 16-warp 1-pass reduction without converging!
            prims.barrier_cta_sync(1, thread_count=512)
            if Int32(work_ring[Int32(0)]) != Int32(0):
                if cutlass.const_expr(cfg.use_adaptive_wf):
                    t_act = init_q1_req_unused
                    sb12 = Int64(init_hk) * Int64(tail_unsplit_n) + Int64(
                        init_q1_vis_unused
                    )
                else:
                    t_tot = (init_seq_kv + Int32(127)) >> Int32(7)
                    t_act = cute.math.min(
                        runtime_splits, cute.math.max(t_tot, Int32(1))
                    )
                    sb12 = (
                        Int64(init_route) * Int64(cfg.num_kv_heads) + Int64(init_hk)
                    ) * Int64(runtime_splits)
                fused_split_kv_reduce_16w(
                    warp_idx,
                    lane,
                    init_route,
                    init_hk,
                    init_q_off,
                    init_q_len,
                    t_act,
                    runtime_q_cap_rows,
                    o_ptr,
                    partial_o_ptr,
                    partial_stats_ptr,
                    sb12,
                    init_split_idx,
                    cfg=cfg,
                )
        else:
            prims.barrier_cta_arrive(1, thread_count=512)

    else:
        # -----------------------------------------------------------------
        # WG3 (warps 12..15): MMA (12), Loaders (13..14), Scale/CLC (15) (80 regs)
        # -----------------------------------------------------------------
        cute.arch.setmaxregister_decrease(80)
        lane = cute.arch.lane_idx()
        (
            init_split_idx,
            init_hk,
            init_route,
            init_seq_kv,
            init_q_off,
            init_q_len,
            init_q1_row,
            init_q1_req,
            init_q1_vis,
        ) = resolve_init_work(
            init_work,
            g_seqlens_kv,
            g_cu_seqlens_q,
            g_q1_t2r,
            g_q1_pos,
            q1_block_topk,
            q1_model_len,
            num_routes,
            tail_unsplit_n,
            cfg=cfg,
        )

        if warp_idx == Int32(12):
            tmem_base = cute.arch.make_warp_uniform(Int32(tmem_addr_smem[0]))
            # ==================== WARP 12: MMA ====================
            q_desc_root = prims.Tcgen05SmemDesc.build(
                smem.subview(cfg.smem_q_offset),
                leading_byte_offset=Int32(cfg.tile_q * 64 * 2),
                stride_byte_offset=Int32(1024),
                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            )
            kv_desc_root = prims.Tcgen05SmemDesc.build(
                smem.subview(cfg.smem_xf_offset),
                leading_byte_offset=Int32(128 * 64 * 2),
                stride_byte_offset=Int32(1024),
                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            )
            idesc_qk = prims.Tcgen05InstrDesc.build(
                c_dtype=Float32,
                a_dtype=BFloat16,
                b_dtype=BFloat16,
                a_major=0,
                b_major=0,
                m_dim=cfg.tile_q,
                n_dim=128,
            )
            idesc_pv = prims.Tcgen05InstrDesc.build(
                c_dtype=Float32,
                a_dtype=BFloat16,
                b_dtype=BFloat16,
                a_major=0,
                b_major=1,
                m_dim=cfg.tile_q,
                n_dim=128,
            )
            q_slab_bytes = cfg.tile_q * 128  # tile_q x 64 BF16 x 2 B

            q_slot = Int32(0)
            q_full_phase = Int32(0)
            xf_slot = Int32(0)
            xf_full_phase = Int32(0)
            p_phase0 = Int32(0)
            p_phase1 = Int32(0)
            o_empty_phase = Int32(1)  # TMEM O initially free on row 0
            pv_global_idx = Int32(0)
            w_slot = Int32(0)
            w_phase = Int32(0)

            cur_seq_kv = init_seq_kv
            cur_q_len = init_q_len
            cur_tail_slot = init_q1_req
            cur_split_id = init_q1_vis
            cur_valid = cutlass.Boolean(True)

            while cur_valid:
                _, _, n_tiles, _ = compute_cta_kv_tile_range(
                    cur_seq_kv,
                    init_split_idx,
                    cur_tail_slot,
                    cur_split_id,
                    runtime_splits,
                    cfg=cfg,
                )
                if (n_tiles > Int32(0)) & (cur_q_len > Int32(0)):
                    # Wait Q tile
                    mbar_wait(
                        mbar_arr.subview(MB_Q_FULL + q_slot).data_ptr(), q_full_phase
                    )
                    q_desc_stage = q_desc_root.advance_start_address(
                        q_slot * Int32(cfg.q_stage_bytes)
                    )

                    # --- HEAD: QK(0) -> S0 ---
                    s0_ptr = prims.make_tmem_ptr(
                        tmem_base + Int32(TMEM_S0_COL), Float32
                    )
                    # K_d0(0)
                    mbar_wait(
                        mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr(),
                        xf_full_phase,
                    )
                    k_desc = kv_desc_root.advance_start_address(
                        xf_slot * Int32(cfg.xf_stage_bytes)
                    )
                    if prims.elect_sync():
                        for ki in cutlass.range_constexpr(8):
                            slab_off_k = 16384 if ki >= 4 else 0
                            slab_off_q = q_slab_bytes if ki >= 4 else 0
                            k_in = (ki & 3) * 32
                            prims.tcgen05_mma(
                                prims.Tcgen05MMAKind.F16,
                                prims.CTAGroup.CTA_1,
                                s0_ptr,
                                q_desc_stage.advance_start_address(
                                    Int32(slab_off_q + k_in)
                                ),
                                k_desc.advance_start_address(Int32(slab_off_k + k_in)),
                                idesc_qk,
                                cutlass.Boolean(ki != 0),
                            )
                        prims.tcgen05_commit(
                            mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                            group=prims.CTAGroup.CTA_1,
                        )
                    xf_slot = xf_slot + Int32(1)
                    if xf_slot == Int32(cfg.num_xf_stages):
                        xf_slot = Int32(0)
                        xf_full_phase = xf_full_phase ^ Int32(1)

                    # K_d1(0)
                    mbar_wait(
                        mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr(),
                        xf_full_phase,
                    )
                    k_desc = kv_desc_root.advance_start_address(
                        xf_slot * Int32(cfg.xf_stage_bytes)
                    )
                    if prims.elect_sync():
                        for ki in cutlass.range_constexpr(8):
                            slab_off_k = 16384 if ki >= 4 else 0
                            slab_off_q = (3 if ki >= 4 else 2) * q_slab_bytes
                            k_in = (ki & 3) * 32
                            prims.tcgen05_mma(
                                prims.Tcgen05MMAKind.F16,
                                prims.CTAGroup.CTA_1,
                                s0_ptr,
                                q_desc_stage.advance_start_address(
                                    Int32(slab_off_q + k_in)
                                ),
                                k_desc.advance_start_address(Int32(slab_off_k + k_in)),
                                idesc_qk,
                                cutlass.Boolean(True),
                            )
                        prims.tcgen05_commit(
                            mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                            group=prims.CTAGroup.CTA_1,
                        )
                        prims.tcgen05_commit(
                            mbar_arr.subview(MB_S_FULL + 0).data_ptr(),
                            group=prims.CTAGroup.CTA_1,
                        )
                        if n_tiles == Int32(1):
                            prims.tcgen05_commit(
                                mbar_arr.subview(MB_Q_EMPTY + q_slot).data_ptr(),
                                group=prims.CTAGroup.CTA_1,
                            )
                    xf_slot = xf_slot + Int32(1)
                    if xf_slot == Int32(cfg.num_xf_stages):
                        xf_slot = Int32(0)
                        xf_full_phase = xf_full_phase ^ Int32(1)

                    # --- LOOP: QK(t+1), then PV(t) for t = 0 .. n_tiles - 2 ---
                    o0_ptr = prims.make_tmem_ptr(tmem_base + Int32(TMEM_O_COL), Float32)
                    o1_ptr = prims.make_tmem_ptr(
                        tmem_base + Int32(TMEM_O_COL + 128), Float32
                    )

                    for t in cutlass.range(n_tiles - Int32(1), unroll=1):
                        next_s_slot = (t + Int32(1)) & Int32(1)
                        s_next_col = cutlass.select_(
                            next_s_slot == Int32(0),
                            Int32(TMEM_S0_COL),
                            Int32(TMEM_S1_COL),
                        )
                        s_next_ptr = prims.make_tmem_ptr(
                            tmem_base + s_next_col, Float32
                        )

                        # QK_d0(t+1)
                        mbar_wait(
                            mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr(),
                            xf_full_phase,
                        )
                        k_desc = kv_desc_root.advance_start_address(
                            xf_slot * Int32(cfg.xf_stage_bytes)
                        )
                        if prims.elect_sync():
                            for ki in cutlass.range_constexpr(8):
                                slab_off_k = 16384 if ki >= 4 else 0
                                slab_off_q = q_slab_bytes if ki >= 4 else 0
                                k_in = (ki & 3) * 32
                                prims.tcgen05_mma(
                                    prims.Tcgen05MMAKind.F16,
                                    prims.CTAGroup.CTA_1,
                                    s_next_ptr,
                                    q_desc_stage.advance_start_address(
                                        Int32(slab_off_q + k_in)
                                    ),
                                    k_desc.advance_start_address(
                                        Int32(slab_off_k + k_in)
                                    ),
                                    idesc_qk,
                                    cutlass.Boolean(ki != 0),
                                )
                            prims.tcgen05_commit(
                                mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                                group=prims.CTAGroup.CTA_1,
                            )
                        xf_slot = xf_slot + Int32(1)
                        if xf_slot == Int32(cfg.num_xf_stages):
                            xf_slot = Int32(0)
                            xf_full_phase = xf_full_phase ^ Int32(1)

                        # QK_d1(t+1)
                        mbar_wait(
                            mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr(),
                            xf_full_phase,
                        )
                        k_desc = kv_desc_root.advance_start_address(
                            xf_slot * Int32(cfg.xf_stage_bytes)
                        )
                        if prims.elect_sync():
                            for ki in cutlass.range_constexpr(8):
                                slab_off_k = 16384 if ki >= 4 else 0
                                slab_off_q = (3 if ki >= 4 else 2) * q_slab_bytes
                                k_in = (ki & 3) * 32
                                prims.tcgen05_mma(
                                    prims.Tcgen05MMAKind.F16,
                                    prims.CTAGroup.CTA_1,
                                    s_next_ptr,
                                    q_desc_stage.advance_start_address(
                                        Int32(slab_off_q + k_in)
                                    ),
                                    k_desc.advance_start_address(
                                        Int32(slab_off_k + k_in)
                                    ),
                                    idesc_qk,
                                    cutlass.Boolean(True),
                                )
                            prims.tcgen05_commit(
                                mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                                group=prims.CTAGroup.CTA_1,
                            )
                            if next_s_slot == Int32(0):
                                prims.tcgen05_commit(
                                    mbar_arr.subview(MB_S_FULL + 0).data_ptr(),
                                    group=prims.CTAGroup.CTA_1,
                                )
                            else:
                                prims.tcgen05_commit(
                                    mbar_arr.subview(MB_S_FULL + 1).data_ptr(),
                                    group=prims.CTAGroup.CTA_1,
                                )
                            if t + Int32(2) == n_tiles:
                                prims.tcgen05_commit(
                                    mbar_arr.subview(MB_Q_EMPTY + q_slot).data_ptr(),
                                    group=prims.CTAGroup.CTA_1,
                                )
                        xf_slot = xf_slot + Int32(1)
                        if xf_slot == Int32(cfg.num_xf_stages):
                            xf_slot = Int32(0)
                            xf_full_phase = xf_full_phase ^ Int32(1)

                        # PV(t): wait TMEM O empty before tile 0's PV; wait P(t) ready!
                        if t == Int32(0):
                            mbar_wait(
                                mbar_arr.subview(MB_O_EMPTY).data_ptr(), o_empty_phase
                            )
                            o_empty_phase = o_empty_phase ^ Int32(1)
                        cur_p_slot = t & Int32(1)
                        p_tmem_col = Int32(TMEM_S0_COL)
                        cur_p_phase = Int32(0)
                        if cur_p_slot == Int32(0):
                            cur_p_phase = p_phase0
                            mbar_wait(
                                mbar_arr.subview(MB_P_FULL + 0).data_ptr(), p_phase0
                            )
                            p_phase0 = p_phase0 ^ Int32(1)
                            p_tmem_col = Int32(TMEM_S0_COL)
                        else:
                            cur_p_phase = p_phase1
                            mbar_wait(
                                mbar_arr.subview(MB_P_FULL + 1).data_ptr(), p_phase1
                            )
                            p_phase1 = p_phase1 ^ Int32(1)
                            p_tmem_col = Int32(TMEM_S1_COL)
                        accum_o = t != Int32(0)

                        # PV_d0(t) -> O[0..127]
                        mbar_wait(
                            mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr(),
                            xf_full_phase,
                        )
                        v_desc = kv_desc_root.advance_start_address(
                            xf_slot * Int32(cfg.xf_stage_bytes)
                        )
                        if cutlass.const_expr(cfg.tile_q == 128):
                            if prims.elect_sync():
                                for ki in cutlass.range_constexpr(4):
                                    p_op = prims.make_tmem_ptr(
                                        tmem_base + p_tmem_col + Int32(ki * 8), Int32
                                    )
                                    prims.tcgen05_mma(
                                        prims.Tcgen05MMAKind.F16,
                                        prims.CTAGroup.CTA_1,
                                        o0_ptr,
                                        p_op,
                                        v_desc.advance_start_address(Int32(ki * 2048)),
                                        idesc_pv,
                                        cutlass.Boolean(accum_o or (ki != 0)),
                                    )
                            if cur_p_slot == Int32(0):
                                mbar_wait(
                                    mbar_arr.subview(MB_P_HI + 0).data_ptr(),
                                    cur_p_phase,
                                )
                            else:
                                mbar_wait(
                                    mbar_arr.subview(MB_P_HI + 1).data_ptr(),
                                    cur_p_phase,
                                )
                            if prims.elect_sync():
                                for ki in cutlass.range_constexpr(4):
                                    p_op = prims.make_tmem_ptr(
                                        tmem_base + p_tmem_col + Int32((4 + ki) * 8),
                                        Int32,
                                    )
                                    prims.tcgen05_mma(
                                        prims.Tcgen05MMAKind.F16,
                                        prims.CTAGroup.CTA_1,
                                        o0_ptr,
                                        p_op,
                                        v_desc.advance_start_address(
                                            Int32((4 + ki) * 2048)
                                        ),
                                        idesc_pv,
                                        cutlass.Boolean(True),
                                    )
                                prims.tcgen05_commit(
                                    mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                                    group=prims.CTAGroup.CTA_1,
                                )
                        else:
                            if prims.elect_sync():
                                for ki in cutlass.range_constexpr(8):
                                    p_op = prims.make_tmem_ptr(
                                        tmem_base + p_tmem_col + Int32(ki * 8), Int32
                                    )
                                    prims.tcgen05_mma(
                                        prims.Tcgen05MMAKind.F16,
                                        prims.CTAGroup.CTA_1,
                                        o0_ptr,
                                        p_op,
                                        v_desc.advance_start_address(Int32(ki * 2048)),
                                        idesc_pv,
                                        cutlass.Boolean(accum_o or (ki != 0)),
                                    )
                                prims.tcgen05_commit(
                                    mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                                    group=prims.CTAGroup.CTA_1,
                                )
                        xf_slot = xf_slot + Int32(1)
                        if xf_slot == Int32(cfg.num_xf_stages):
                            xf_slot = Int32(0)
                            xf_full_phase = xf_full_phase ^ Int32(1)

                        # PV_d1(t) -> O[128..255]
                        mbar_wait(
                            mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr(),
                            xf_full_phase,
                        )
                        v_desc = kv_desc_root.advance_start_address(
                            xf_slot * Int32(cfg.xf_stage_bytes)
                        )
                        if prims.elect_sync():
                            for ki in cutlass.range_constexpr(8):
                                p_op = prims.make_tmem_ptr(
                                    tmem_base + p_tmem_col + Int32(ki * 8), Int32
                                )
                                prims.tcgen05_mma(
                                    prims.Tcgen05MMAKind.F16,
                                    prims.CTAGroup.CTA_1,
                                    o1_ptr,
                                    p_op,
                                    v_desc.advance_start_address(Int32(ki * 2048)),
                                    idesc_pv,
                                    cutlass.Boolean(accum_o or (ki != 0)),
                                )
                            prims.tcgen05_commit(
                                mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                                group=prims.CTAGroup.CTA_1,
                            )
                            if (pv_global_idx & Int32(1)) == Int32(0):
                                prims.tcgen05_commit(
                                    mbar_arr.subview(MB_PV_DONE + 0).data_ptr(),
                                    group=prims.CTAGroup.CTA_1,
                                )
                            else:
                                prims.tcgen05_commit(
                                    mbar_arr.subview(MB_PV_DONE + 1).data_ptr(),
                                    group=prims.CTAGroup.CTA_1,
                                )
                        pv_global_idx = pv_global_idx + Int32(1)
                        xf_slot = xf_slot + Int32(1)
                        if xf_slot == Int32(cfg.num_xf_stages):
                            xf_slot = Int32(0)
                            xf_full_phase = xf_full_phase ^ Int32(1)

                    # --- TAIL: PV(n_tiles - 1) ---
                    if n_tiles == Int32(1):
                        mbar_wait(
                            mbar_arr.subview(MB_O_EMPTY).data_ptr(), o_empty_phase
                        )
                        o_empty_phase = o_empty_phase ^ Int32(1)
                    tail_p_slot = (n_tiles - Int32(1)) & Int32(1)
                    p_tmem_col = Int32(TMEM_S0_COL)
                    tail_p_phase = Int32(0)
                    if tail_p_slot == Int32(0):
                        tail_p_phase = p_phase0
                        mbar_wait(mbar_arr.subview(MB_P_FULL + 0).data_ptr(), p_phase0)
                        p_phase0 = p_phase0 ^ Int32(1)
                        p_tmem_col = Int32(TMEM_S0_COL)
                    else:
                        tail_p_phase = p_phase1
                        mbar_wait(mbar_arr.subview(MB_P_FULL + 1).data_ptr(), p_phase1)
                        p_phase1 = p_phase1 ^ Int32(1)
                        p_tmem_col = Int32(TMEM_S1_COL)
                    accum_tail = n_tiles != Int32(1)

                    # PV_d0(tail)
                    mbar_wait(
                        mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr(),
                        xf_full_phase,
                    )
                    v_desc = kv_desc_root.advance_start_address(
                        xf_slot * Int32(cfg.xf_stage_bytes)
                    )
                    if cutlass.const_expr(cfg.tile_q == 128):
                        if prims.elect_sync():
                            for ki in cutlass.range_constexpr(4):
                                p_op = prims.make_tmem_ptr(
                                    tmem_base + p_tmem_col + Int32(ki * 8), Int32
                                )
                                prims.tcgen05_mma(
                                    prims.Tcgen05MMAKind.F16,
                                    prims.CTAGroup.CTA_1,
                                    o0_ptr,
                                    p_op,
                                    v_desc.advance_start_address(Int32(ki * 2048)),
                                    idesc_pv,
                                    cutlass.Boolean(accum_tail or (ki != 0)),
                                )
                        if tail_p_slot == Int32(0):
                            mbar_wait(
                                mbar_arr.subview(MB_P_HI + 0).data_ptr(), tail_p_phase
                            )
                        else:
                            mbar_wait(
                                mbar_arr.subview(MB_P_HI + 1).data_ptr(), tail_p_phase
                            )
                        if prims.elect_sync():
                            for ki in cutlass.range_constexpr(4):
                                p_op = prims.make_tmem_ptr(
                                    tmem_base + p_tmem_col + Int32((4 + ki) * 8), Int32
                                )
                                prims.tcgen05_mma(
                                    prims.Tcgen05MMAKind.F16,
                                    prims.CTAGroup.CTA_1,
                                    o0_ptr,
                                    p_op,
                                    v_desc.advance_start_address(
                                        Int32((4 + ki) * 2048)
                                    ),
                                    idesc_pv,
                                    cutlass.Boolean(True),
                                )
                            prims.tcgen05_commit(
                                mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                                group=prims.CTAGroup.CTA_1,
                            )
                    else:
                        if prims.elect_sync():
                            for ki in cutlass.range_constexpr(8):
                                p_op = prims.make_tmem_ptr(
                                    tmem_base + p_tmem_col + Int32(ki * 8), Int32
                                )
                                prims.tcgen05_mma(
                                    prims.Tcgen05MMAKind.F16,
                                    prims.CTAGroup.CTA_1,
                                    o0_ptr,
                                    p_op,
                                    v_desc.advance_start_address(Int32(ki * 2048)),
                                    idesc_pv,
                                    cutlass.Boolean(accum_tail or (ki != 0)),
                                )
                            prims.tcgen05_commit(
                                mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                                group=prims.CTAGroup.CTA_1,
                            )
                    xf_slot = xf_slot + Int32(1)
                    if xf_slot == Int32(cfg.num_xf_stages):
                        xf_slot = Int32(0)
                        xf_full_phase = xf_full_phase ^ Int32(1)

                    # PV_d1(tail)
                    mbar_wait(
                        mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr(),
                        xf_full_phase,
                    )
                    v_desc = kv_desc_root.advance_start_address(
                        xf_slot * Int32(cfg.xf_stage_bytes)
                    )
                    if prims.elect_sync():
                        for ki in cutlass.range_constexpr(8):
                            p_op = prims.make_tmem_ptr(
                                tmem_base + p_tmem_col + Int32(ki * 8), Int32
                            )
                            prims.tcgen05_mma(
                                prims.Tcgen05MMAKind.F16,
                                prims.CTAGroup.CTA_1,
                                o1_ptr,
                                p_op,
                                v_desc.advance_start_address(Int32(ki * 2048)),
                                idesc_pv,
                                cutlass.Boolean(accum_tail or (ki != 0)),
                            )
                        prims.tcgen05_commit(
                            mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(),
                            group=prims.CTAGroup.CTA_1,
                        )
                        if (pv_global_idx & Int32(1)) == Int32(0):
                            prims.tcgen05_commit(
                                mbar_arr.subview(MB_PV_DONE + 0).data_ptr(),
                                group=prims.CTAGroup.CTA_1,
                            )
                        else:
                            prims.tcgen05_commit(
                                mbar_arr.subview(MB_PV_DONE + 1).data_ptr(),
                                group=prims.CTAGroup.CTA_1,
                            )
                    pv_global_idx = pv_global_idx + Int32(1)
                    xf_slot = xf_slot + Int32(1)
                    if xf_slot == Int32(cfg.num_xf_stages):
                        xf_slot = Int32(0)
                        xf_full_phase = xf_full_phase ^ Int32(1)

                    # Advance Q stage
                    q_slot = q_slot + Int32(1)
                    if q_slot == Int32(cfg.num_q_stages):
                        q_slot = Int32(0)
                        q_full_phase = q_full_phase ^ Int32(1)

                if cutlass.const_expr(cfg.use_persistent):
                    mbar_wait(
                        mbar_arr.subview(MB_WORK_FULL + w_slot).data_ptr(), w_phase
                    )
                    wb = w_slot * Int32(WORK_STRIDE_I32)
                    cur_seq_kv = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(2)])
                    )
                    cur_q_len = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(4)])
                    )
                    cur_valid = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(5)])
                    ) != Int32(0)
                    if cutlass.const_expr(cfg.use_tail_split):
                        cur_tail_slot = cute.arch.make_warp_uniform(
                            Int32(work_ring[wb + Int32(6)])
                        )
                        cur_split_id = cute.arch.make_warp_uniform(
                            Int32(work_ring[wb + Int32(7)])
                        )
                    cute.arch.sync_warp()
                    if prims.elect_sync():
                        prims.mbarrier_arrive(
                            mbar_arr.subview(MB_WORK_EMPTY + w_slot).data_ptr()
                        )
                    w_slot = w_slot ^ Int32(1)
                    if w_slot == Int32(0):
                        w_phase = w_phase ^ Int32(1)
                else:
                    cur_valid = cutlass.Boolean(False)

        elif warp_idx < Int32(15):
            # ==================== WARPS 13 & 14: 2-WARP Q + KV TMA LOADER ====================
            ld_rank = warp_idx - Int32(13)  # 0 (Warp 13) or 1 (Warp 14)
            frag_in_tile = (ld_rank << Int32(4)) + (lane & Int32(15))
            q_slot = Int32(0)
            q_empty_phase = Int32(1)  # producer empty starts at 1
            raw_slot = Int32(0)
            raw_empty_phase = Int32(1)
            w_slot = Int32(0)
            w_phase = Int32(0)

            cur_route = init_route
            cur_hk = init_hk
            cur_seq_kv = init_seq_kv
            cur_q_off = init_q_off
            cur_q_len = init_q_len
            cur_q1_row = init_q1_row
            cur_q1_req = init_q1_req
            cur_q1_vis = init_q1_vis
            cur_valid = cutlass.Boolean(True)
            is_first_route = cutlass.Boolean(True)

            raw_base_addr = smem_base_addr + Int32(cfg.smem_raw_offset)
            tma_q_ptr = tma_desc_q.get_ptr()
            tma_k_ptr = tma_desc_k.get_ptr()
            tma_v_ptr = tma_desc_v.get_ptr()
            tma_ksf_ptr = tma_desc_k_sf.get_ptr()
            tma_vsf_ptr = tma_desc_v_sf.get_ptr()
            half_raw_bytes = (
                Int32(8192)
                if (
                    cfg.use_3warp_sep_loader
                    or (cfg.is_nhd_kv and not cfg.interleaved_kv)
                )
                else Int32(cfg.raw_tma_tx_bytes // 2)
            )

            while cur_valid:
                _, tile_begin, n_tiles, _ = compute_cta_kv_tile_range(
                    cur_seq_kv,
                    init_split_idx,
                    cur_q1_req,
                    cur_q1_vis,
                    runtime_splits,
                    cfg=cfg,
                )
                if (n_tiles > Int32(0)) & (cur_q_len > Int32(0)):
                    num_valid_pages = (cur_seq_kv + Int32(3)) >> Int32(2)
                    # Trigger CLC lookahead 2 tiles before end of route (keeps perfect load balance!).
                    clc_trigger_t = cute.math.max(n_tiles - Int32(3), Int32(0))

                    # On route 0 (or non-persistent), issue Q FIRST (MB_Q_EMPTY is already free).
                    # On persistent routes >= 1 with single-buffered Q128, issue K(0) FIRST so
                    # next route K(0) TMA + Transform overlaps current route final QK/PV/Epilogue!
                    q_first = cutlass.Boolean(True)
                    if cutlass.const_expr(cfg.use_persistent and cfg.num_q_stages == 1):
                        q_first = is_first_route

                    if q_first:
                        if ld_rank == Int32(0):
                            mbar_wait(
                                mbar_arr.subview(MB_Q_EMPTY + q_slot).data_ptr(),
                                q_empty_phase,
                            )
                            q_mbar_ptr = mbar_arr.subview(MB_Q_FULL + q_slot).data_ptr()
                            q_stage_byte_off = Int32(
                                cfg.smem_q_offset
                            ) + q_slot * Int32(cfg.q_stage_bytes)
                            if prims.elect_sync():
                                prims.mbarrier_arrive_expect_tx(
                                    q_mbar_ptr, Int32(cfg.q_tma_tx_bytes)
                                )
                                for c_idx in cutlass.range_constexpr(4):
                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                        smem.subview(
                                            q_stage_byte_off
                                            + Int32(c_idx * cfg.tile_q * 128)
                                        ),
                                        tma_q_ptr,
                                        [
                                            Int32(c_idx * 64),
                                            cur_hk * Int32(cfg.heads_q_per_kv),
                                            cur_q_off,
                                        ],
                                        q_mbar_ptr,
                                    )
                            q_slot = q_slot + Int32(1)
                            if q_slot == Int32(cfg.num_q_stages):
                                q_slot = Int32(0)
                                q_empty_phase = q_empty_phase ^ Int32(1)

                    # --- HEAD: issue K(0) IMMEDIATELY, then prefetch tile 1 locators! ---
                    prev_loc = load_tile_fragment_locators(
                        cur_route,
                        cur_hk,
                        tile_begin,
                        frag_in_tile,
                        num_valid_pages,
                        g_page_table,
                        page_table_stride,
                        cur_q1_row,
                        cur_q1_req,
                        cur_q1_vis,
                        g_q1_block_ids,
                        q1_block_ids_stride,
                        q1_block_topk,
                        g_q1_block_table,
                        q1_block_table_stride,
                        q1_block_table_width,
                        cfg=cfg,
                    )
                    mbar_wait(
                        mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr(),
                        raw_empty_phase,
                    )
                    r_mbar_ptr = mbar_arr.subview(MB_RAW_FULL + raw_slot).data_ptr()
                    r_mbar_addr = meta_addr + Int32(
                        META_MBAR_OFF + (MB_RAW_FULL + raw_slot) * 8
                    )
                    if prims.elect_sync():
                        prims.mbarrier_arrive_expect_tx(r_mbar_ptr, half_raw_bytes)
                    issue_raw_kv_half(
                        raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes),
                        r_mbar_addr,
                        meta_addr
                        + Int32(META_MBAR_OFF)
                        + (Int32(MB_SF_FULL) + raw_slot) * Int32(8),
                        tma_k_ptr,
                        tma_ksf_ptr,
                        k_sf_ptr,
                        prev_loc,
                        cur_hk,
                        lane,
                        ld_rank,
                        cfg=cfg,
                    )
                    raw_slot = raw_slot + Int32(1)
                    if raw_slot == Int32(cfg.num_raw_stages):
                        raw_slot = Int32(0)
                        raw_empty_phase = raw_empty_phase ^ Int32(1)
                    next_loc = Int32(-1)
                    if cutlass.const_expr(not cfg.is_direct_q1):
                        if n_tiles > Int32(1):
                            next_loc = load_tile_fragment_locators(
                                cur_route,
                                cur_hk,
                                tile_begin + Int32(1),
                                frag_in_tile,
                                num_valid_pages,
                                g_page_table,
                                page_table_stride,
                                cur_q1_row,
                                cur_q1_req,
                                cur_q1_vis,
                                g_q1_block_ids,
                                q1_block_ids_stride,
                                q1_block_topk,
                                g_q1_block_table,
                                q1_block_table_stride,
                                q1_block_table_width,
                                cfg=cfg,
                            )

                    if not q_first:
                        if ld_rank == Int32(0):
                            mbar_wait(
                                mbar_arr.subview(MB_Q_EMPTY + q_slot).data_ptr(),
                                q_empty_phase,
                            )
                            q_mbar_ptr = mbar_arr.subview(MB_Q_FULL + q_slot).data_ptr()
                            q_stage_byte_off = Int32(
                                cfg.smem_q_offset
                            ) + q_slot * Int32(cfg.q_stage_bytes)
                            if prims.elect_sync():
                                prims.mbarrier_arrive_expect_tx(
                                    q_mbar_ptr, Int32(cfg.q_tma_tx_bytes)
                                )
                                for c_idx in cutlass.range_constexpr(4):
                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                        smem.subview(
                                            q_stage_byte_off
                                            + Int32(c_idx * cfg.tile_q * 128)
                                        ),
                                        tma_q_ptr,
                                        [
                                            Int32(c_idx * 64),
                                            cur_hk * Int32(cfg.heads_q_per_kv),
                                            cur_q_off,
                                        ],
                                        q_mbar_ptr,
                                    )
                            q_slot = q_slot + Int32(1)
                            if q_slot == Int32(cfg.num_q_stages):
                                q_slot = Int32(0)
                                q_empty_phase = q_empty_phase ^ Int32(1)

                    # Short route (n_tiles <= 2): trigger CLC right away
                    if cutlass.const_expr(
                        cfg.use_persistent and not cfg.use_3warp_sep_loader
                    ):
                        if (ld_rank == Int32(0)) & (n_tiles <= Int32(2)):
                            if prims.elect_sync():
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_CLC_GO).data_ptr()
                                )

                    # --- LOOP: K(t+1), then V(t) with 1-tile lookahead locator prefetch (grouped)! ---
                    for t in cutlass.range(n_tiles - Int32(1), unroll=1):
                        lookahead_loc = Int32(-1)
                        if cutlass.const_expr(cfg.is_direct_q1):
                            next_loc = load_tile_fragment_locators(
                                cur_route,
                                cur_hk,
                                tile_begin + t + Int32(1),
                                frag_in_tile,
                                num_valid_pages,
                                g_page_table,
                                page_table_stride,
                                cur_q1_row,
                                cur_q1_req,
                                cur_q1_vis,
                                g_q1_block_ids,
                                q1_block_ids_stride,
                                q1_block_topk,
                                g_q1_block_table,
                                q1_block_table_stride,
                                q1_block_table_width,
                                cfg=cfg,
                            )
                        else:
                            if t + Int32(2) < n_tiles:
                                lookahead_loc = load_tile_fragment_locators(
                                    cur_route,
                                    cur_hk,
                                    tile_begin + t + Int32(2),
                                    frag_in_tile,
                                    num_valid_pages,
                                    g_page_table,
                                    page_table_stride,
                                    cur_q1_row,
                                    cur_q1_req,
                                    cur_q1_vis,
                                    g_q1_block_ids,
                                    q1_block_ids_stride,
                                    q1_block_topk,
                                    g_q1_block_table,
                                    q1_block_table_stride,
                                    q1_block_table_width,
                                    cfg=cfg,
                                )
                        # K(t+1) using already-prefetched next_loc (zero global-load stall!)
                        mbar_wait(
                            mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr(),
                            raw_empty_phase,
                        )
                        r_mbar_ptr = mbar_arr.subview(MB_RAW_FULL + raw_slot).data_ptr()
                        r_mbar_addr = meta_addr + Int32(
                            META_MBAR_OFF + (MB_RAW_FULL + raw_slot) * 8
                        )
                        if prims.elect_sync():
                            prims.mbarrier_arrive_expect_tx(r_mbar_ptr, half_raw_bytes)
                        issue_raw_kv_half(
                            raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes),
                            r_mbar_addr,
                            meta_addr
                            + Int32(META_MBAR_OFF)
                            + (Int32(MB_SF_FULL) + raw_slot) * Int32(8),
                            tma_k_ptr,
                            tma_ksf_ptr,
                            k_sf_ptr,
                            next_loc,
                            cur_hk,
                            lane,
                            ld_rank,
                            cfg=cfg,
                        )
                        raw_slot = raw_slot + Int32(1)
                        if raw_slot == Int32(cfg.num_raw_stages):
                            raw_slot = Int32(0)
                            raw_empty_phase = raw_empty_phase ^ Int32(1)

                        # V(t) using prev_loc!
                        mbar_wait(
                            mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr(),
                            raw_empty_phase,
                        )
                        r_mbar_ptr = mbar_arr.subview(MB_RAW_FULL + raw_slot).data_ptr()
                        r_mbar_addr = meta_addr + Int32(
                            META_MBAR_OFF + (MB_RAW_FULL + raw_slot) * 8
                        )
                        if prims.elect_sync():
                            prims.mbarrier_arrive_expect_tx(r_mbar_ptr, half_raw_bytes)
                        issue_raw_kv_half(
                            raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes),
                            r_mbar_addr,
                            meta_addr
                            + Int32(META_MBAR_OFF)
                            + (Int32(MB_SF_FULL) + raw_slot) * Int32(8),
                            tma_v_ptr,
                            tma_vsf_ptr,
                            v_sf_ptr,
                            prev_loc,
                            cur_hk,
                            lane,
                            ld_rank,
                            cfg=cfg,
                        )
                        raw_slot = raw_slot + Int32(1)
                        if raw_slot == Int32(cfg.num_raw_stages):
                            raw_slot = Int32(0)
                            raw_empty_phase = raw_empty_phase ^ Int32(1)
                        prev_loc = next_loc
                        next_loc = lookahead_loc

                        if cutlass.const_expr(
                            cfg.use_persistent and not cfg.use_3warp_sep_loader
                        ):
                            if (
                                (ld_rank == Int32(0))
                                & (n_tiles > Int32(2))
                                & (t == clc_trigger_t)
                            ):
                                if prims.elect_sync():
                                    prims.mbarrier_arrive(
                                        mbar_arr.subview(MB_CLC_GO).data_ptr()
                                    )

                    # --- TAIL: V(n_tiles - 1) ---
                    mbar_wait(
                        mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr(),
                        raw_empty_phase,
                    )
                    r_mbar_ptr = mbar_arr.subview(MB_RAW_FULL + raw_slot).data_ptr()
                    r_mbar_addr = meta_addr + Int32(
                        META_MBAR_OFF + (MB_RAW_FULL + raw_slot) * 8
                    )
                    if prims.elect_sync():
                        prims.mbarrier_arrive_expect_tx(r_mbar_ptr, half_raw_bytes)
                    issue_raw_kv_half(
                        raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes),
                        r_mbar_addr,
                        meta_addr
                        + Int32(META_MBAR_OFF)
                        + (Int32(MB_SF_FULL) + raw_slot) * Int32(8),
                        tma_v_ptr,
                        tma_vsf_ptr,
                        v_sf_ptr,
                        prev_loc,
                        cur_hk,
                        lane,
                        ld_rank,
                        cfg=cfg,
                    )
                    raw_slot = raw_slot + Int32(1)
                    if raw_slot == Int32(cfg.num_raw_stages):
                        raw_slot = Int32(0)
                        raw_empty_phase = raw_empty_phase ^ Int32(1)
                else:
                    if cutlass.const_expr(
                        cfg.use_persistent and not cfg.use_3warp_sep_loader
                    ):
                        if ld_rank == Int32(0):
                            if prims.elect_sync():
                                prims.mbarrier_arrive(
                                    mbar_arr.subview(MB_CLC_GO).data_ptr()
                                )

                if cutlass.const_expr(cfg.use_persistent):
                    mbar_wait(
                        mbar_arr.subview(MB_WORK_FULL + w_slot).data_ptr(), w_phase
                    )
                    wb = w_slot * Int32(WORK_STRIDE_I32)
                    cur_route = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(0)])
                    )
                    cur_hk = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(1)])
                    )
                    cur_seq_kv = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(2)])
                    )
                    cur_q_off = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(3)])
                    )
                    cur_q_len = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(4)])
                    )
                    cur_valid = cute.arch.make_warp_uniform(
                        Int32(work_ring[wb + Int32(5)])
                    ) != Int32(0)
                    is_first_route = cutlass.Boolean(False)
                    if cutlass.const_expr(cfg.is_direct_q1 or cfg.use_tail_split):
                        cur_q1_row = cur_q_off
                        cur_q1_req = cute.arch.make_warp_uniform(
                            Int32(work_ring[wb + Int32(6)])
                        )
                        cur_q1_vis = cute.arch.make_warp_uniform(
                            Int32(work_ring[wb + Int32(7)])
                        )
                    cute.arch.sync_warp()
                    if prims.elect_sync():
                        prims.mbarrier_arrive(
                            mbar_arr.subview(MB_WORK_EMPTY + w_slot).data_ptr()
                        )
                    w_slot = w_slot ^ Int32(1)
                    if w_slot == Int32(0):
                        w_phase = w_phase ^ Int32(1)
                else:
                    cur_valid = cutlass.Boolean(False)

        else:
            # ==================== WARP 15: 3RD SEP SCALE LOADER (+ CLC IF PERSISTENT) ====================
            if cutlass.const_expr(cfg.use_3warp_sep_loader):
                # Mutually exclusive with cfg.use_persistent (see config.py).
                raw_slot = Int32(0)
                raw_empty_phase = Int32(1)
                raw_base_addr = smem_base_addr + Int32(cfg.smem_raw_offset)
                tma_ksf_ptr = tma_desc_k_sf.get_ptr()
                tma_vsf_ptr = tma_desc_v_sf.get_ptr()
                sf_tile_bytes = Int32(2048)

                cur_route = init_route
                cur_hk = init_hk
                cur_seq_kv = init_seq_kv
                cur_q_off = init_q_off
                cur_q_len = init_q_len
                cur_q1_row = init_q1_row
                cur_q1_req = init_q1_req
                cur_q1_vis = init_q1_vis
                cur_valid = cutlass.Boolean(True)

                w_slot = Int32(0)
                w_empty_phase = Int32(1)
                clc_phase = Int32(0)
                clc_mbar_ptr = mbar_arr.subview(MB_CLC).data_ptr()
                clc_mbar_cute_ptr = cute.make_ptr(
                    Int64, clc_mbar_ptr, mem_space=cutlass.AddressSpace.smem
                )

                while cur_valid:
                    _, tile_begin, n_tiles, _ = compute_cta_kv_tile_range(
                        cur_seq_kv,
                        init_split_idx,
                        cur_q1_req,
                        cur_q1_vis,
                        runtime_splits,
                        cfg=cfg,
                    )
                    if (n_tiles > Int32(0)) & (cur_q_len > Int32(0)):
                        num_valid_pages = (cur_seq_kv + Int32(3)) >> Int32(2)
                        clc_trigger_t = cute.math.max(n_tiles - Int32(3), Int32(0))
                        # HEAD: issue K_sf(0) IMMEDIATELY, then prefetch tile 1 locators
                        prev_loc = load_tile_fragment_locators(
                            cur_route,
                            cur_hk,
                            tile_begin,
                            lane,
                            num_valid_pages,
                            g_page_table,
                            page_table_stride,
                            cur_q1_row,
                            cur_q1_req,
                            cur_q1_vis,
                            g_q1_block_ids,
                            q1_block_ids_stride,
                            q1_block_topk,
                            g_q1_block_table,
                            q1_block_table_stride,
                            q1_block_table_width,
                            cfg=cfg,
                        )
                        mbar_wait(
                            mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr(),
                            raw_empty_phase,
                        )
                        r_mbar_ptr = mbar_arr.subview(MB_RAW_FULL + raw_slot).data_ptr()
                        r_mbar_addr = meta_addr + Int32(
                            META_MBAR_OFF + (MB_RAW_FULL + raw_slot) * 8
                        )
                        if prims.elect_sync():
                            prims.mbarrier_arrive_expect_tx(r_mbar_ptr, sf_tile_bytes)
                        issue_raw_sep_scales_full(
                            raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes),
                            r_mbar_addr,
                            tma_ksf_ptr,
                            prev_loc,
                            cur_hk,
                            lane,
                            cfg=cfg,
                        )
                        raw_slot = raw_slot + Int32(1)
                        if raw_slot == Int32(cfg.num_raw_stages):
                            raw_slot = Int32(0)
                            raw_empty_phase = raw_empty_phase ^ Int32(1)
                        next_loc = Int32(-1)
                        if cutlass.const_expr(not cfg.is_direct_q1):
                            if n_tiles > Int32(1):
                                next_loc = load_tile_fragment_locators(
                                    cur_route,
                                    cur_hk,
                                    tile_begin + Int32(1),
                                    lane,
                                    num_valid_pages,
                                    g_page_table,
                                    page_table_stride,
                                    cur_q1_row,
                                    cur_q1_req,
                                    cur_q1_vis,
                                    g_q1_block_ids,
                                    q1_block_ids_stride,
                                    q1_block_topk,
                                    g_q1_block_table,
                                    q1_block_table_stride,
                                    q1_block_table_width,
                                    cfg=cfg,
                                )

                        # Short route (n_tiles <= 2): issue early non-blocking CLC query right away!
                        if cutlass.const_expr(cfg.use_persistent):
                            if n_tiles <= Int32(2):
                                mbar_wait(
                                    mbar_arr.subview(MB_WORK_EMPTY + w_slot).data_ptr(),
                                    w_empty_phase,
                                )
                                if prims.elect_sync():
                                    prims.mbarrier_arrive_expect_tx(
                                        clc_mbar_ptr, Int32(16)
                                    )
                                    cute.arch.issue_clc_query(
                                        clc_mbar_cute_ptr, clc_resp_ptr, multicast=False
                                    )
                                clc_issued = cutlass.Boolean(True)

                        # LOOP: K_sf(t+1), V_sf(t) with 1-tile locator prefetch + early CLC at t == n_tiles - 3!
                        for t in cutlass.range(n_tiles - Int32(1), unroll=1):
                            lookahead_loc = Int32(-1)
                            if cutlass.const_expr(cfg.is_direct_q1):
                                next_loc = load_tile_fragment_locators(
                                    cur_route,
                                    cur_hk,
                                    tile_begin + t + Int32(1),
                                    lane,
                                    num_valid_pages,
                                    g_page_table,
                                    page_table_stride,
                                    cur_q1_row,
                                    cur_q1_req,
                                    cur_q1_vis,
                                    g_q1_block_ids,
                                    q1_block_ids_stride,
                                    q1_block_topk,
                                    g_q1_block_table,
                                    q1_block_table_stride,
                                    q1_block_table_width,
                                    cfg=cfg,
                                )
                            else:
                                if t + Int32(2) < n_tiles:
                                    lookahead_loc = load_tile_fragment_locators(
                                        cur_route,
                                        cur_hk,
                                        tile_begin + t + Int32(2),
                                        lane,
                                        num_valid_pages,
                                        g_page_table,
                                        page_table_stride,
                                        cur_q1_row,
                                        cur_q1_req,
                                        cur_q1_vis,
                                        g_q1_block_ids,
                                        q1_block_ids_stride,
                                        q1_block_topk,
                                        g_q1_block_table,
                                        q1_block_table_stride,
                                        q1_block_table_width,
                                        cfg=cfg,
                                    )
                            mbar_wait(
                                mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr(),
                                raw_empty_phase,
                            )
                            r_mbar_ptr = mbar_arr.subview(
                                MB_RAW_FULL + raw_slot
                            ).data_ptr()
                            r_mbar_addr = meta_addr + Int32(
                                META_MBAR_OFF + (MB_RAW_FULL + raw_slot) * 8
                            )
                            if prims.elect_sync():
                                prims.mbarrier_arrive_expect_tx(
                                    r_mbar_ptr, sf_tile_bytes
                                )
                            issue_raw_sep_scales_full(
                                raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes),
                                r_mbar_addr,
                                tma_ksf_ptr,
                                next_loc,
                                cur_hk,
                                lane,
                                cfg=cfg,
                            )
                            raw_slot = raw_slot + Int32(1)
                            if raw_slot == Int32(cfg.num_raw_stages):
                                raw_slot = Int32(0)
                                raw_empty_phase = raw_empty_phase ^ Int32(1)

                            mbar_wait(
                                mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr(),
                                raw_empty_phase,
                            )
                            r_mbar_ptr = mbar_arr.subview(
                                MB_RAW_FULL + raw_slot
                            ).data_ptr()
                            r_mbar_addr = meta_addr + Int32(
                                META_MBAR_OFF + (MB_RAW_FULL + raw_slot) * 8
                            )
                            if prims.elect_sync():
                                prims.mbarrier_arrive_expect_tx(
                                    r_mbar_ptr, sf_tile_bytes
                                )
                            issue_raw_sep_scales_full(
                                raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes),
                                r_mbar_addr,
                                tma_vsf_ptr,
                                prev_loc,
                                cur_hk,
                                lane,
                                cfg=cfg,
                            )
                            raw_slot = raw_slot + Int32(1)
                            if raw_slot == Int32(cfg.num_raw_stages):
                                raw_slot = Int32(0)
                                raw_empty_phase = raw_empty_phase ^ Int32(1)
                            prev_loc = next_loc
                            next_loc = lookahead_loc

                        # TAIL: V_sf(n_tiles - 1)
                        mbar_wait(
                            mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr(),
                            raw_empty_phase,
                        )
                        r_mbar_ptr = mbar_arr.subview(MB_RAW_FULL + raw_slot).data_ptr()
                        r_mbar_addr = meta_addr + Int32(
                            META_MBAR_OFF + (MB_RAW_FULL + raw_slot) * 8
                        )
                        if prims.elect_sync():
                            prims.mbarrier_arrive_expect_tx(r_mbar_ptr, sf_tile_bytes)
                        issue_raw_sep_scales_full(
                            raw_base_addr + raw_slot * Int32(cfg.raw_stage_bytes),
                            r_mbar_addr,
                            tma_vsf_ptr,
                            prev_loc,
                            cur_hk,
                            lane,
                            cfg=cfg,
                        )
                        raw_slot = raw_slot + Int32(1)
                        if raw_slot == Int32(cfg.num_raw_stages):
                            raw_slot = Int32(0)
                            raw_empty_phase = raw_empty_phase ^ Int32(1)

                    if cutlass.const_expr(cfg.use_persistent):
                        if not clc_issued:
                            mbar_wait(
                                mbar_arr.subview(MB_WORK_EMPTY + w_slot).data_ptr(),
                                w_empty_phase,
                            )
                            if prims.elect_sync():
                                prims.mbarrier_arrive_expect_tx(clc_mbar_ptr, Int32(16))
                                cute.arch.issue_clc_query(
                                    clc_mbar_cute_ptr, clc_resp_ptr, multicast=False
                                )
                        mbar_wait(clc_mbar_ptr, clc_phase)
                        clc_phase = clc_phase ^ Int32(1)

                        _, next_hk, next_rpos, is_valid_i32 = cute.arch.clc_response(
                            clc_resp_ptr
                        )
                        cute.arch.fence_proxy("async.shared", space="cta")
                        is_valid = is_valid_i32 != Int32(0)
                        wb = w_slot * Int32(WORK_STRIDE_I32)
                        if prims.elect_sync():
                            if is_valid:
                                if cutlass.const_expr(cfg.use_tail_split):
                                    next_route, dec_hk, n_tslot, n_sid = (
                                        decode_tail_split_idx(
                                            next_rpos,
                                            tail_unsplit_n,
                                            num_routes,
                                            g_seqlens_kv,
                                            cfg=cfg,
                                        )
                                    )
                                    nskv = Int32(g_seqlens_kv[next_route])
                                    nqoff = Int32(g_cu_seqlens_q[next_route])
                                    nqlen = (
                                        Int32(g_cu_seqlens_q[next_route + Int32(1)])
                                        - nqoff
                                    )
                                    work_ring[wb + Int32(0)] = next_route
                                    work_ring[wb + Int32(1)] = dec_hk
                                    work_ring[wb + Int32(2)] = nskv
                                    work_ring[wb + Int32(3)] = nqoff
                                    work_ring[wb + Int32(4)] = nqlen
                                    work_ring[wb + Int32(5)] = Int32(1)
                                    work_ring[wb + Int32(6)] = n_tslot
                                    work_ring[wb + Int32(7)] = n_sid
                                else:
                                    if cutlass.const_expr(cfg.use_route_order):
                                        next_route = Int32(
                                            g_seqlens_kv[num_routes + next_rpos]
                                        )
                                    else:
                                        next_route = next_rpos
                                    if cutlass.const_expr(cfg.is_direct_q1):
                                        nr, nreq, nvis, nskv, nqlen = (
                                            resolve_direct_q1_route(
                                                next_route,
                                                g_cu_seqlens_q,
                                                g_q1_t2r,
                                                g_q1_pos,
                                                q1_num_rows,
                                                q1_block_table_rows,
                                                q1_pos_len,
                                                q1_block_topk,
                                                q1_model_len,
                                                q1_fixed_query_len,
                                                is_packed_q1=cfg.is_packed_q1,
                                                is_fixed_q1=cfg.is_fixed_q1,
                                            )
                                        )
                                        work_ring[wb + Int32(0)] = next_route
                                        work_ring[wb + Int32(1)] = next_hk
                                        work_ring[wb + Int32(2)] = nskv
                                        work_ring[wb + Int32(3)] = nr
                                        work_ring[wb + Int32(4)] = nqlen
                                        work_ring[wb + Int32(5)] = Int32(1)
                                        work_ring[wb + Int32(6)] = nreq
                                        work_ring[wb + Int32(7)] = nvis
                                    else:
                                        nskv = Int32(g_seqlens_kv[next_route])
                                        nqoff = Int32(g_cu_seqlens_q[next_route])
                                        nqlen = (
                                            Int32(g_cu_seqlens_q[next_route + Int32(1)])
                                            - nqoff
                                        )
                                        work_ring[wb + Int32(0)] = next_route
                                        work_ring[wb + Int32(1)] = next_hk
                                        work_ring[wb + Int32(2)] = nskv
                                        work_ring[wb + Int32(3)] = nqoff
                                        work_ring[wb + Int32(4)] = nqlen
                                        work_ring[wb + Int32(5)] = Int32(1)
                            else:
                                work_ring[wb + Int32(0)] = Int32(0)
                                work_ring[wb + Int32(1)] = Int32(0)
                                work_ring[wb + Int32(2)] = Int32(0)
                                work_ring[wb + Int32(3)] = Int32(0)
                                work_ring[wb + Int32(4)] = Int32(0)
                                work_ring[wb + Int32(5)] = Int32(0)
                        cute.arch.sync_warp()
                        cur_route = cute.arch.make_warp_uniform(
                            Int32(work_ring[wb + Int32(0)])
                        )
                        cur_hk = cute.arch.make_warp_uniform(
                            Int32(work_ring[wb + Int32(1)])
                        )
                        cur_seq_kv = cute.arch.make_warp_uniform(
                            Int32(work_ring[wb + Int32(2)])
                        )
                        cur_q_off = cute.arch.make_warp_uniform(
                            Int32(work_ring[wb + Int32(3)])
                        )
                        cur_q_len = cute.arch.make_warp_uniform(
                            Int32(work_ring[wb + Int32(4)])
                        )
                        cur_valid = cute.arch.make_warp_uniform(
                            Int32(work_ring[wb + Int32(5)])
                        ) != Int32(0)
                        if cutlass.const_expr(cfg.is_direct_q1 or cfg.use_tail_split):
                            cur_q1_row = cur_q_off
                            cur_q1_req = cute.arch.make_warp_uniform(
                                Int32(work_ring[wb + Int32(6)])
                            )
                            cur_q1_vis = cute.arch.make_warp_uniform(
                                Int32(work_ring[wb + Int32(7)])
                            )
                        cute.arch.sync_warp()
                        if prims.elect_sync():
                            prims.mbarrier_arrive(
                                mbar_arr.subview(MB_WORK_FULL + w_slot).data_ptr()
                            )
                        w_slot = w_slot ^ Int32(1)
                        if w_slot == Int32(0):
                            w_empty_phase = w_empty_phase ^ Int32(1)
                    cur_valid = cutlass.Boolean(False)
            elif cutlass.const_expr(cfg.use_persistent):
                w_slot = Int32(0)
                w_empty_phase = Int32(1)  # producer empty starts at 1
                clc_phase = Int32(0)
                clc_go_phase = Int32(0)
                keep_going = cutlass.Boolean(True)
                clc_mbar_ptr = mbar_arr.subview(MB_CLC).data_ptr()
                clc_mbar_cute_ptr = cute.make_ptr(
                    Int64, clc_mbar_ptr, mem_space=cutlass.AddressSpace.smem
                )

                while keep_going:
                    # Wait until Loader is ~2 tiles from finishing current route (true dynamic LPT!)
                    mbar_wait(mbar_arr.subview(MB_CLC_GO).data_ptr(), clc_go_phase)
                    clc_go_phase = clc_go_phase ^ Int32(1)
                    mbar_wait(
                        mbar_arr.subview(MB_WORK_EMPTY + w_slot).data_ptr(),
                        w_empty_phase,
                    )
                    if prims.elect_sync():
                        prims.mbarrier_arrive_expect_tx(clc_mbar_ptr, Int32(16))
                        cute.arch.issue_clc_query(
                            clc_mbar_cute_ptr, clc_resp_ptr, multicast=False
                        )
                    mbar_wait(clc_mbar_ptr, clc_phase)
                    clc_phase = clc_phase ^ Int32(1)

                    _, next_hk, next_rpos, is_valid_i32 = cute.arch.clc_response(
                        clc_resp_ptr
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    is_valid = is_valid_i32 != Int32(0)
                    wb = w_slot * Int32(WORK_STRIDE_I32)
                    if prims.elect_sync():
                        if is_valid:
                            if cutlass.const_expr(cfg.use_tail_split):
                                next_route, dec_hk, n_tslot, n_sid = (
                                    decode_tail_split_idx(
                                        next_rpos,
                                        tail_unsplit_n,
                                        num_routes,
                                        g_seqlens_kv,
                                        cfg=cfg,
                                    )
                                )
                                nskv = Int32(g_seqlens_kv[next_route])
                                nqoff = Int32(g_cu_seqlens_q[next_route])
                                nqlen = (
                                    Int32(g_cu_seqlens_q[next_route + Int32(1)]) - nqoff
                                )
                                work_ring[wb + Int32(0)] = next_route
                                work_ring[wb + Int32(1)] = dec_hk
                                work_ring[wb + Int32(2)] = nskv
                                work_ring[wb + Int32(3)] = nqoff
                                work_ring[wb + Int32(4)] = nqlen
                                work_ring[wb + Int32(5)] = Int32(1)
                                work_ring[wb + Int32(6)] = n_tslot
                                work_ring[wb + Int32(7)] = n_sid
                            else:
                                if cutlass.const_expr(cfg.use_route_order):
                                    next_route = Int32(
                                        g_seqlens_kv[num_routes + next_rpos]
                                    )
                                else:
                                    next_route = next_rpos
                                if cutlass.const_expr(cfg.is_direct_q1):
                                    nr, nreq, nvis, nskv, nqlen = (
                                        resolve_direct_q1_route(
                                            next_route,
                                            g_cu_seqlens_q,
                                            g_q1_t2r,
                                            g_q1_pos,
                                            q1_num_rows,
                                            q1_block_table_rows,
                                            q1_pos_len,
                                            q1_block_topk,
                                            q1_model_len,
                                            q1_fixed_query_len,
                                            is_packed_q1=cfg.is_packed_q1,
                                            is_fixed_q1=cfg.is_fixed_q1,
                                        )
                                    )
                                    work_ring[wb + Int32(0)] = next_route
                                    work_ring[wb + Int32(1)] = next_hk
                                    work_ring[wb + Int32(2)] = nskv
                                    work_ring[wb + Int32(3)] = nr
                                    work_ring[wb + Int32(4)] = nqlen
                                    work_ring[wb + Int32(5)] = Int32(1)
                                    work_ring[wb + Int32(6)] = nreq
                                    work_ring[wb + Int32(7)] = nvis
                                else:
                                    nskv = Int32(g_seqlens_kv[next_route])
                                    nqoff = Int32(g_cu_seqlens_q[next_route])
                                    nqlen = (
                                        Int32(g_cu_seqlens_q[next_route + Int32(1)])
                                        - nqoff
                                    )
                                    work_ring[wb + Int32(0)] = next_route
                                    work_ring[wb + Int32(1)] = next_hk
                                    work_ring[wb + Int32(2)] = nskv
                                    work_ring[wb + Int32(3)] = nqoff
                                    work_ring[wb + Int32(4)] = nqlen
                                    work_ring[wb + Int32(5)] = Int32(1)
                        else:
                            work_ring[wb + Int32(0)] = Int32(0)
                            work_ring[wb + Int32(1)] = Int32(0)
                            work_ring[wb + Int32(2)] = Int32(0)
                            work_ring[wb + Int32(3)] = Int32(0)
                            work_ring[wb + Int32(4)] = Int32(0)
                            work_ring[wb + Int32(5)] = Int32(0)
                        prims.mbarrier_arrive(
                            mbar_arr.subview(MB_WORK_FULL + w_slot).data_ptr()
                        )
                    w_slot = w_slot ^ Int32(1)
                    if w_slot == Int32(0):
                        w_empty_phase = w_empty_phase ^ Int32(1)
                    keep_going = is_valid

        # Warp 12..15 join WG0+WG1-2 for Cluster-DSMEM or G=1 L2 fused reduction!
        if cutlass.const_expr(cfg.use_cluster_dsmem_reduce):
            prims.barrier_cta_sync(1, thread_count=512)
            prims.barrier_cta_sync(1, thread_count=512)
            prims.barrier_cluster_arrive()
            prims.barrier_cluster_wait()
            t_tot = (init_seq_kv + Int32(127)) >> Int32(7)
            t_act = cute.math.min(runtime_splits, cute.math.max(t_tot, Int32(1)))
            dsmem_o_base = smem_base_addr + Int32(cfg.smem_xf_offset)
            dsmem_lse_base = dsmem_o_base + Int32(cfg.tile_q * 512)
            cluster_dsmem_split_reduce_16w(
                warp_idx,
                lane,
                init_split_idx,
                init_hk,
                init_q_off,
                init_q_len,
                t_act,
                runtime_splits,
                dsmem_o_base,
                dsmem_lse_base,
                o_ptr,
                cfg=cfg,
            )
            prims.barrier_cluster_arrive_relaxed()
            prims.barrier_cluster_wait()
        elif cutlass.const_expr(cfg.use_fused_split_reduce):
            prims.barrier_cta_sync(1, thread_count=512)
            if Int32(work_ring[Int32(0)]) != Int32(0):
                if cutlass.const_expr(cfg.use_adaptive_wf):
                    t_act = init_q1_req
                    sb3 = Int64(init_hk) * Int64(tail_unsplit_n) + Int64(init_q1_vis)
                else:
                    t_tot = (init_seq_kv + Int32(127)) >> Int32(7)
                    t_act = cute.math.min(
                        runtime_splits, cute.math.max(t_tot, Int32(1))
                    )
                    sb3 = (
                        Int64(init_route) * Int64(cfg.num_kv_heads) + Int64(init_hk)
                    ) * Int64(runtime_splits)
                fused_split_kv_reduce_16w(
                    warp_idx,
                    lane,
                    init_route,
                    init_hk,
                    init_q_off,
                    init_q_len,
                    t_act,
                    runtime_q_cap_rows,
                    o_ptr,
                    partial_o_ptr,
                    partial_stats_ptr,
                    sb3,
                    init_split_idx,
                    cfg=cfg,
                )
        else:
            prims.barrier_cta_arrive(1, thread_count=512)


# ---------------------------------------------------------------------------
# Host-Side JIT Launcher & Eligibility Check
# ---------------------------------------------------------------------------
