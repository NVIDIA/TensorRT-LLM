# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SM103 tcgen05 low-M FP8 GEMV + SSMax + RoPE + K_B absorption kernel.

Computes ``fused_q[M, H, 576]`` in a single cluster split-K launch for ``M <= 8``:
  1. ``q[M, H, 128] = quant_1x128(x[M, 6144]) @ wq[H*128, 6144]^T`` (tcgen05 MXFP8)
  2. ``q = bf16(bf16(q) * ssmax_scale(pos, s, b))`` (exact SSMax scaling)
  3. For RoPE layers (``nope=64``): ``fused_q[:, h, 512:576] = rope(q[:, h, 64:128], pos)``;
     for NoPE layers (``nope=128``): ``fused_q[:, h, 512:576] = 0``.
  4. ``fused_q[:, h, 0:512] = q[:, h, 0:nope] @ k_b[h, 0:nope, 0:512]`` in FP32 -> BF16,
     with ``k_b`` prefetched via TMA on idle warp 3 during the ``wq`` GEMV and ``q_nope``
     exchanged across the cluster via ``st.async.shared::cluster``.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cutlass_dsl import T as _T
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

from ._ml4_mx_gemv_dsl import (
    A_COLS_PER_MMA,
    CTA_K,
    CTA_M,
    EVICT_FIRST,
    K_BLOCKS,
    MMA_INST_K,
    SF_ATOM_BYTES,
    SF_COLS,
    THREADS,
    W_TILE_BYTES,
    _absmax,
    _add_rn,
    _atom_map,
    _bf16_round,
    _bf16x2_word,
    _bytes_map,
    _e4m3x4,
    _exact_log_f32,
    _k_tile,
    _ld_global_bf16_as_f32,
    _ld_global_pos_i64_clamped,
    _ld_global_s32,
    _ld_shared_v4_f32,
    _mapa_u32,
    _mul_rn,
    _rcp_approx_ftz,
    _shfl_bfly_pair_f32,
    _st_async_v4,
    _test_wait_cluster,
    a_col0,
    a_dtype,
    acc_cols,
    b_dtype,
    num_k_tiles,
    tmem_cols,
)

KV_LORA = 512
Q_ABSORB_MMA_N = 8


@dsl_user_op
def _prmt_b32(a, b, sel: int, *, loc=None, ip=None):
    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [
                cutlass.Int32(a).ir_value(loc=loc, ip=ip),
                cutlass.Int32(b).ir_value(loc=loc, ip=ip),
            ],
            f"prmt.b32 $0, $1, $2, {sel};",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_u16x2(lo_u16, hi_u16, *, loc=None, ip=None):
    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [
                cutlass.Uint16(lo_u16).ir_value(loc=loc, ip=ip),
                cutlass.Uint16(hi_u16).ir_value(loc=loc, ip=ip),
            ],
            "mov.b32 $0, {$1, $2};",
            "=r,h,h",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([_T.f32(), _T.f32(), _T.f32(), _T.f32()]),
        [
            cutlass.Int32(a0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(a1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(a2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(a3).ir_value(loc=loc, ip=ip),
            cutlass.Int32(b0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(b1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(_llvm.extractvalue(_T.f32(), out, [0], loc=loc, ip=ip)),
        cutlass.Float32(_llvm.extractvalue(_T.f32(), out, [1], loc=loc, ip=ip)),
        cutlass.Float32(_llvm.extractvalue(_T.f32(), out, [2], loc=loc, ip=ip)),
        cutlass.Float32(_llvm.extractvalue(_T.f32(), out, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_ca_v4_f32(addr, *, loc=None, ip=None):
    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([_T.f32()] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.ca.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        cutlass.Float32(_llvm.extractvalue(_T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def _st_global_i32(addr, w0, *, loc=None, ip=None):
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
        ],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v2_i32(addr, w0, w1, *, loc=None, ip=None):
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v4_i32(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _kb_map(k_b_u16, total_rows: int, box_cols: int):
    swz = (
        cuda.TensorMapSwizzle.s64b
        if box_cols == 32
        else (cuda.TensorMapSwizzle.s128b if box_cols == 64 else cuda.TensorMapSwizzle.none)
    )
    return cuda.create_tensor_map_tiled(
        global_address=k_b_u16.iterator.toint(),
        dtype=cutlass.Uint16,
        global_dims=[KV_LORA, total_rows],
        global_strides=[(KV_LORA * 2) // 16],
        box_dims=[box_cols, 64],
        swizzle=swz,
    )


class Ml4MxGemvQAbsorbKernel:
    """Single-launch tcgen05 wq + SSMax + RoPE + K_B absorption kernel for M <= 8."""

    def __init__(
        self,
        n_out: int,
        k_in: int,
        split: int,
        ring: int,
        contig: bool,
        a_tmem: bool,
        is_rope: bool,
        pos_i64: bool,
        use_pdl: bool,
    ):
        assert n_out % CTA_M == 0, f"n_out={n_out} must be multiple of {CTA_M}"
        assert KV_LORA % split == 0 and split in (4, 8, 16), f"unsupported split={split}"
        self.n_out = n_out
        self.k_in = k_in
        self.split = split
        self.ring = ring
        self.contig = contig
        self.a_tmem = a_tmem
        self.is_rope = is_rope
        self.pos_i64 = pos_i64
        self.use_pdl = use_pdl

    @cute.kernel
    def kernel(
        self,
        tma_desc_w0: cutlass.GridConstant[cuda.TensorMap],
        tma_desc_wsf0: cutlass.GridConstant[cuda.TensorMap],
        tma_desc_kb: cutlass.GridConstant[cuda.TensorMap],
        x_words: cutlass.Array,
        num_tokens: cutlass.Int32,
        ssmax_pos_ptr: cutlass.Int64,
        ssmax_s_ptr: cutlass.Int64,
        ssmax_b_ptr: cutlass.Int64,
        fq_ptr: cutlass.Int64,
        ssmax_s_st: cutlass.Int32,
        ssmax_b_st: cutlass.Int32,
        fq_st: cutlass.Int32,
        fq_sh: cutlass.Int32,
        ssmax_rope_ptr: cutlass.Int64,
        ssmax_rope_max_pos: cutlass.Int32,
    ) -> None:
        k_in: cutlass.Constexpr[int] = self.k_in
        split: cutlass.Constexpr[int] = self.split
        ring: cutlass.Constexpr[int] = self.ring
        contig: cutlass.Constexpr[bool] = self.contig
        a_tmem: cutlass.Constexpr[bool] = self.a_tmem
        is_rope: cutlass.Constexpr[bool] = self.is_rope
        pos_i64: cutlass.Constexpr[bool] = self.pos_i64
        mma_n: cutlass.Constexpr[int] = Q_ABSORB_MMA_N
        nacc: cutlass.Constexpr[int] = 1

        nope: cutlass.Constexpr[int] = 64 if is_rope else 128
        kb_cols: cutlass.Constexpr[int] = KV_LORA // split
        kb_chunks: cutlass.Constexpr[int] = nope // 64
        kb_chunk_bytes: cutlass.Constexpr[int] = 64 * kb_cols * 2

        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        warp_id = tx // 32
        lane = tx % 32

        k_tiles: cutlass.Constexpr[int] = num_k_tiles(k_in)
        my_tiles: cutlass.Constexpr[int] = k_tiles // split
        rows_per_rank: cutlass.Constexpr[int] = CTA_M // split
        sender_ranks: cutlass.Constexpr[int] = nope // rows_per_rank
        x_tile_bytes: cutlass.Constexpr[int] = mma_n * CTA_K
        mb_stride: cutlass.Constexpr[int] = mma_n + 4

        rank = bx % cutlass.Int32(split)
        n_tile = bx // cutlass.Int32(split)
        m_offset = n_tile * cutlass.Int32(CTA_M)

        tma_ptr_w0 = tma_desc_w0.get_ptr()
        tma_ptr_wsf0 = tma_desc_wsf0.get_ptr()
        tma_ptr_kb = tma_desc_kb.get_ptr()

        smem_a = cutlass.Array(
            cutlass.Uint8, ring * W_TILE_BYTES, space=cutlass.AddressSpace.smem, alignment=1024
        )
        smem_sfa = cutlass.Array(
            cutlass.Uint8, ring * SF_ATOM_BYTES, space=cutlass.AddressSpace.smem, alignment=1024
        )
        smem_b = cutlass.Array(
            cutlass.Uint8, my_tiles * x_tile_bytes, space=cutlass.AddressSpace.smem, alignment=1024
        )
        smem_sfb = cutlass.Array(
            cutlass.Uint8, my_tiles * SF_ATOM_BYTES, space=cutlass.AddressSpace.smem, alignment=1024
        )
        smem_kb = cutlass.Array(
            cutlass.Uint16, nope * kb_cols, space=cutlass.AddressSpace.smem, alignment=1024
        )
        smem_qnope = cutlass.Array(
            cutlass.Int32, nope * 4, space=cutlass.AddressSpace.smem, alignment=16
        )
        w_full = cutlass.Array(cutlass.Int64, ring, space=cutlass.AddressSpace.smem, alignment=8)
        mma_done = cutlass.Array(cutlass.Int64, ring, space=cutlass.AddressSpace.smem, alignment=8)
        act_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
        acc_done = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
        kb_full = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
        tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)
        mailbox = cutlass.Array(
            cutlass.Float32,
            split * rows_per_rank * mb_stride,
            space=cutlass.AddressSpace.smem,
            alignment=16,
        )
        reduce_ready = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
        qnope_ready = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
        s_ss_sc = cutlass.Array(
            cutlass.Float32, mma_n, space=cutlass.AddressSpace.smem, alignment=16
        )
        s_ss_pos = cutlass.Array(
            cutlass.Int32, mma_n if is_rope else 1, space=cutlass.AddressSpace.smem, alignment=16
        )
        s_rope = cutlass.Array(
            cutlass.Float32,
            mma_n * 64 if is_rope else 1,
            space=cutlass.AddressSpace.smem,
            alignment=16,
        )

        if warp_id == 0:
            prims.prefetch_tensormap(tma_ptr_w0)
            prims.prefetch_tensormap(tma_ptr_wsf0)
            prims.prefetch_tensormap(tma_ptr_kb)
            if prims.elect_sync():
                for s in cutlass.range_constexpr(ring):
                    prims.mbarrier_init(w_full.subview(s), 1)
                    prims.mbarrier_init(mma_done.subview(s), 1)
                prims.mbarrier_init(act_full, 1)
                prims.mbarrier_init(acc_done, 1)
                prims.mbarrier_init(kb_full, 1)
                prims.mbarrier_init(reduce_ready, 1)
                prims.mbarrier_arrive_expect_tx(
                    reduce_ready, (split - 1) * rows_per_rank * mma_n * 4
                )
                prims.mbarrier_init(qnope_ready, 1)
                expect_qnope = cutlass.select_(
                    rank < cutlass.Int32(sender_ranks),
                    cutlass.Int32((nope - rows_per_rank) * 16),
                    cutlass.Int32(nope * 16),
                )
                prims.mbarrier_arrive_expect_tx(qnope_ready, expect_qnope)
        if warp_id == 2:
            prims.tcgen05_alloc(tmem_ptr_i32, tmem_cols(ring, nacc, a_tmem, my_tiles, mma_n))
            prims.tcgen05_relinquish_alloc_permit()
        prims.fence_mbarrier_init()
        prims.barrier_cluster_arrive_relaxed()
        prims.barrier_cluster_wait()
        prims.barrier_cta_sync(0)

        if warp_id == 0:
            if prims.elect_sync():
                for i in cutlass.range_constexpr(ring, my_tiles):
                    k_global = _k_tile(rank, i, split, my_tiles, contig)
                    prims.cp_async_bulk_tensor_prefetch(
                        tma_ptr_w0, [k_global * cutlass.Int32(CTA_K), m_offset], []
                    )
                for i in cutlass.range_constexpr(my_tiles):
                    stage = i % ring
                    if cutlass.const_expr(i >= ring):
                        while not cute.arch.mbarrier_try_wait(
                            mma_done.subview(stage).data_ptr(), (i // ring - 1) % 2
                        ):
                            pass
                    k_global = _k_tile(rank, i, split, my_tiles, contig)
                    prims.mbarrier_arrive_expect_tx(
                        w_full.subview(stage), W_TILE_BYTES + SF_ATOM_BYTES
                    )
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        smem_a.subview(stage * W_TILE_BYTES),
                        tma_ptr_w0,
                        (k_global * cutlass.Int32(CTA_K), m_offset),
                        w_full.subview(stage),
                        l2_cache_hint=EVICT_FIRST,
                    )
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        smem_sfa.subview(stage * SF_ATOM_BYTES),
                        tma_ptr_wsf0,
                        (cutlass.Int32(0), n_tile * cutlass.Int32(k_tiles) + k_global),
                        w_full.subview(stage),
                        l2_cache_hint=EVICT_FIRST,
                    )

        elif warp_id == 1:
            if cutlass.const_expr(self.use_pdl):
                prims.griddepcontrol(prims.GridDepAction.WAIT)

        elif warp_id == 3:
            if prims.elect_sync():
                prims.mbarrier_arrive_expect_tx(kb_full, kb_chunks * kb_chunk_bytes)
                kb_col0 = rank * cutlass.Int32(kb_cols)
                kb_row0 = n_tile * cutlass.Int32(nope)
                for kc in cutlass.range_constexpr(kb_chunks):
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        smem_kb.subview(kc * 64 * kb_cols),
                        tma_ptr_kb,
                        (kb_col0, kb_row0 + cutlass.Int32(kc * 64)),
                        kb_full,
                        l2_cache_hint=EVICT_FIRST,
                    )

        elif warp_id == 2:
            tmem_raw = tmem_ptr_i32.load()
            base_col = tmem_raw & 0xFFFF
            base_row = tmem_raw >> 16
            idesc = prims.Tcgen05MxInstrDesc.build(
                a_dtype=a_dtype, b_dtype=b_dtype, scale_format=1, n_dim=mma_n, m_dim=CTA_M
            )
            s2t_shape, s2t_multicast = prims.S2TCopyMode.S2T_32x128b_WARPX4
            if cutlass.const_expr(a_tmem):
                sfa_col0 = base_col + acc_cols(nacc, mma_n)
                sfb_col0 = sfa_col0 + my_tiles * SF_COLS
                a_base = tmem_raw + cutlass.Int32(a_col0(nacc, my_tiles, mma_n))
                for i in cutlass.range_constexpr(my_tiles):
                    stage = i % ring
                    while not cute.arch.mbarrier_try_wait(
                        w_full.subview(stage).data_ptr(), (i // ring) % 2
                    ):
                        pass
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    desc_a = prims.Tcgen05SmemDesc.build(
                        smem_a.subview(stage * W_TILE_BYTES),
                        leading_byte_offset=16,
                        stride_byte_offset=1024,
                        base_offset=0,
                        layout=2,
                    )
                    desc_sfa = prims.Tcgen05SmemDesc.build(
                        smem_sfa.subview(stage * SF_ATOM_BYTES),
                        leading_byte_offset=16,
                        stride_byte_offset=128,
                        base_offset=0,
                        layout=0,
                    )
                    if prims.elect_sync():
                        for kb in cutlass.range_constexpr(K_BLOCKS):
                            prims.tcgen05_cp(
                                prims.Tcgen05CpShape.SHAPE_128X256B,
                                cutlass.inttoptr(
                                    a_base + cutlass.Int32((i * K_BLOCKS + kb) * A_COLS_PER_MMA),
                                    6,
                                    cutlass.Int32,
                                ),
                                desc_a + ((MMA_INST_K >> 4) * kb),
                                group=prims.CTAGroup.CTA_1,
                            )
                        prims.tcgen05_cp(
                            s2t_shape,
                            cutlass.inttoptr(
                                (base_row << 16) | (sfa_col0 + i * SF_COLS), 6, cutlass.Int32
                            ),
                            desc_sfa,
                            multicast=s2t_multicast,
                        )
                        if cutlass.const_expr(i + ring < my_tiles):
                            prims.tcgen05_commit(mma_done.subview(stage))
                while not cute.arch.mbarrier_test_wait(act_full.data_ptr(), 0):
                    pass
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                if prims.elect_sync():
                    for i in cutlass.range_constexpr(my_tiles):
                        desc_sfb = prims.Tcgen05SmemDesc.build(
                            smem_sfb.subview(i * SF_ATOM_BYTES),
                            leading_byte_offset=16,
                            stride_byte_offset=128,
                            base_offset=0,
                            layout=0,
                        )
                        desc_b = prims.Tcgen05SmemDesc.build(
                            smem_b.subview(i * x_tile_bytes),
                            leading_byte_offset=16,
                            stride_byte_offset=1024,
                            base_offset=0,
                            layout=2,
                        )
                        sfa_tmem = cutlass.inttoptr(
                            (base_row << 16) | (sfa_col0 + i * SF_COLS), 6, cutlass.Int32
                        )
                        sfb_tmem = cutlass.inttoptr((base_row << 16) | sfb_col0, 6, cutlass.Int32)
                        prims.tcgen05_cp(s2t_shape, sfb_tmem, desc_sfb, multicast=s2t_multicast)
                        for kb in cutlass.range_constexpr(K_BLOCKS):
                            prims.tcgen05_mma_block_scale(
                                prims.MMABlockScaleKind.MXF8F6F4,
                                prims.CTAGroup.CTA_1,
                                cutlass.inttoptr(tmem_raw, 6, cutlass.Float32),
                                cutlass.inttoptr(
                                    a_base + cutlass.Int32((i * K_BLOCKS + kb) * A_COLS_PER_MMA),
                                    6,
                                    cutlass.Int32,
                                ),
                                desc_b + ((MMA_INST_K >> 4) * kb),
                                idesc.set_sf_ids(a_sf_id=kb, b_sf_id=kb),
                                i > 0 or kb > 0,
                                sfa_tmem,
                                sfb_tmem,
                            )
                if prims.elect_sync():
                    prims.tcgen05_commit(acc_done)
            else:
                sfa_col0 = base_col + acc_cols(nacc, mma_n)
                sfb_col0 = sfa_col0 + ring * SF_COLS
                while not cute.arch.mbarrier_test_wait(act_full.data_ptr(), 0):
                    pass
                for i in cutlass.range_constexpr(my_tiles):
                    stage = i % ring
                    while not cute.arch.mbarrier_try_wait(
                        w_full.subview(stage).data_ptr(), (i // ring) % 2
                    ):
                        pass
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                    sfa_tmem = (base_row << 16) | (sfa_col0 + stage * SF_COLS)
                    sfb_tmem = (base_row << 16) | (sfb_col0 + stage * SF_COLS)
                    desc_sfa = prims.Tcgen05SmemDesc.build(
                        smem_sfa.subview(stage * SF_ATOM_BYTES),
                        leading_byte_offset=16,
                        stride_byte_offset=128,
                        base_offset=0,
                        layout=0,
                    )
                    desc_sfb = prims.Tcgen05SmemDesc.build(
                        smem_sfb.subview(i * SF_ATOM_BYTES),
                        leading_byte_offset=16,
                        stride_byte_offset=128,
                        base_offset=0,
                        layout=0,
                    )
                    desc_a = prims.Tcgen05SmemDesc.build(
                        smem_a.subview(stage * W_TILE_BYTES),
                        leading_byte_offset=16,
                        stride_byte_offset=1024,
                        base_offset=0,
                        layout=2,
                    )
                    desc_b = prims.Tcgen05SmemDesc.build(
                        smem_b.subview(i * x_tile_bytes),
                        leading_byte_offset=16,
                        stride_byte_offset=1024,
                        base_offset=0,
                        layout=2,
                    )
                    if prims.elect_sync():
                        prims.tcgen05_cp(
                            s2t_shape,
                            cutlass.inttoptr(sfa_tmem, 6, cutlass.Int32),
                            desc_sfa,
                            multicast=s2t_multicast,
                        )
                        prims.tcgen05_cp(
                            s2t_shape,
                            cutlass.inttoptr(sfb_tmem, 6, cutlass.Int32),
                            desc_sfb,
                            multicast=s2t_multicast,
                        )
                        for kb in cutlass.range_constexpr(K_BLOCKS):
                            inc = (MMA_INST_K >> 4) * kb
                            j = i * K_BLOCKS + kb
                            prims.tcgen05_mma_block_scale(
                                prims.MMABlockScaleKind.MXF8F6F4,
                                prims.CTAGroup.CTA_1,
                                cutlass.inttoptr(tmem_raw, 6, cutlass.Float32),
                                desc_a + inc,
                                desc_b + inc,
                                idesc.set_sf_ids(a_sf_id=kb, b_sf_id=kb),
                                j > 0,
                                cutlass.inttoptr(sfa_tmem, 6, cutlass.Int32),
                                cutlass.inttoptr(sfb_tmem, 6, cutlass.Int32),
                            )
                        prims.tcgen05_commit(mma_done.subview(stage))
                if prims.elect_sync():
                    prims.tcgen05_commit(acc_done)

        elif warp_id >= 4:
            row = (warp_id % 4) * 32 + lane
            qz_tid = tx - cutlass.Int32(128)
            prims.griddepcontrol(prims.GridDepAction.WAIT)

            # Exact ML4 1x128 BF16 -> FP8 activation quantization.
            qz_b_words = cutlass.Array(
                smem_b.data_ptr(0),
                shape=(my_tiles * x_tile_bytes // 4,),
                dtype=cutlass.Int32,
                alignment=16,
            )
            qz_items = my_tiles * K_BLOCKS * mma_n
            qz_rounds = (qz_items + 127) // 128
            for qz_r in cutlass.range_constexpr(qz_rounds):
                qz_item = qz_tid + cutlass.Int32(qz_r * 128)
                qz_kb = qz_item & cutlass.Int32(3)
                qz_t = (qz_item >> cutlass.Int32(2)) % cutlass.Int32(mma_n)
                qz_i = (qz_item >> cutlass.Int32(2)) // cutlass.Int32(mma_n)
                if cutlass.const_expr(qz_r * 128 + 127 >= qz_items):
                    qz_i = cutlass.select_(
                        qz_item < cutlass.Int32(qz_items), qz_i, cutlass.Int32(0)
                    )
                qz_k_global = rank + qz_i * cutlass.Int32(split)
                if cutlass.const_expr(contig):
                    qz_k_global = rank * cutlass.Int32(my_tiles) + qz_i
                qz_t_ld = cutlass.select_(qz_t < num_tokens, qz_t, cutlass.Int32(0))
                qz_x_base = (
                    qz_t_ld * cutlass.Int32(k_in // 2)
                    + qz_k_global * cutlass.Int32(CTA_K // 2)
                    + qz_kb * cutlass.Int32(MMA_INST_K // 2)
                )
                qz_vecs = [
                    x_words.load(
                        idx=qz_x_base + cutlass.Int32(qz_v * 4), vector_size=4, alignment=16
                    )
                    for qz_v in range(4)
                ]
                qz_vals = []
                qz_amax = cutlass.Float32(0.0)
                for qz_v in cutlass.range_constexpr(4):
                    for qz_e4 in cutlass.range_constexpr(4):
                        qz_word = cutlass.Int32(qz_vecs[qz_v][qz_e4])
                        qz_lo = (qz_word << cutlass.Int32(16)).bitcast(cutlass.Float32)
                        qz_hi = (qz_word & cutlass.Int32(-65536)).bitcast(cutlass.Float32)
                        qz_vals.append(qz_lo)
                        qz_vals.append(qz_hi)
                        qz_amax = _absmax(_absmax(qz_amax, qz_lo), qz_hi)

                qz_amax = cute.arch.fmax(qz_amax, cute.arch.shuffle_sync_bfly(qz_amax, offset=1))
                qz_amax = cute.arch.fmax(qz_amax, cute.arch.shuffle_sync_bfly(qz_amax, offset=2))
                qz_amax = cute.arch.fmax(qz_amax, cutlass.Float32(1.0e-10))
                qz_bits = (qz_amax * _rcp_approx_ftz(cutlass.Float32(448.0))).bitcast(cutlass.Int32)
                qz_e = ((qz_bits >> cutlass.Int32(23)) & cutlass.Int32(0xFF)) + cutlass.select_(
                    (qz_bits & cutlass.Int32(0x7FFFFF)) != cutlass.Int32(0),
                    cutlass.Int32(1),
                    cutlass.Int32(0),
                )
                qz_e = cutlass.select_(qz_e > cutlass.Int32(254), cutlass.Int32(254), qz_e)
                qz_scale = ((cutlass.Int32(254) - qz_e) << cutlass.Int32(23)).bitcast(
                    cutlass.Float32
                )
                qz_q = [
                    _e4m3x4(
                        qz_vals[4 * qz_j] * qz_scale,
                        qz_vals[4 * qz_j + 1] * qz_scale,
                        qz_vals[4 * qz_j + 2] * qz_scale,
                        qz_vals[4 * qz_j + 3] * qz_scale,
                    )
                    for qz_j in range(8)
                ]
                if qz_item < cutlass.Int32(qz_items):
                    if qz_t < num_tokens:
                        qz_row_w = qz_i * cutlass.Int32(x_tile_bytes // 4) + qz_t * cutlass.Int32(
                            CTA_K // 4
                        )
                        qz_c0 = qz_kb * cutlass.Int32(2)
                        qz_b_words.store(
                            (qz_q[0], qz_q[1], qz_q[2], qz_q[3]),
                            idx=qz_row_w + (qz_c0 ^ (qz_t & cutlass.Int32(7))) * cutlass.Int32(4),
                            alignment=16,
                        )
                        qz_b_words.store(
                            (qz_q[4], qz_q[5], qz_q[6], qz_q[7]),
                            idx=qz_row_w
                            + ((qz_c0 + cutlass.Int32(1)) ^ (qz_t & cutlass.Int32(7)))
                            * cutlass.Int32(4),
                            alignment=16,
                        )
                        smem_sfb.store(
                            cutlass.Uint8(qz_e),
                            idx=qz_i * cutlass.Int32(SF_ATOM_BYTES)
                            + (qz_t % cutlass.Int32(32)) * cutlass.Int32(16)
                            + (qz_t // cutlass.Int32(32)) * cutlass.Int32(4)
                            + qz_kb,
                        )
            prims.fence_proxy("async_shared", space=prims.SharedSpace.shared_cta)
            prims.barrier_cta_sync(2, thread_count=128)
            if qz_tid == cutlass.Int32(0):
                prims.mbarrier_arrive(act_full)

            # Precompute SSMax per-token scale and clamped RoPE position.
            if qz_tid < cutlass.Int32(mma_n):
                s_h = _ld_global_bf16_as_f32(
                    ssmax_s_ptr
                    + cutlass.Int64(n_tile) * cutlass.Int64(ssmax_s_st) * cutlass.Int64(2)
                )
                b_h = _ld_global_bf16_as_f32(
                    ssmax_b_ptr
                    + cutlass.Int64(n_tile) * cutlass.Int64(ssmax_b_st) * cutlass.Int64(2)
                )
                t_pre = cutlass.select_(qz_tid < num_tokens, qz_tid, cutlass.Int32(0))
                if cutlass.const_expr(pos_i64):
                    pos_clamped = _ld_global_pos_i64_clamped(
                        ssmax_pos_ptr + cutlass.Int64(t_pre) * cutlass.Int64(8)
                    )
                else:
                    pos_raw = _ld_global_s32(
                        ssmax_pos_ptr + cutlass.Int64(t_pre) * cutlass.Int64(4)
                    )
                    pos_clamped = cutlass.select_(
                        pos_raw < cutlass.Int32(0), cutlass.Int32(0), pos_raw
                    )
                lp_pre = _bf16_round(_exact_log_f32(pos_clamped))
                s_ss_sc.store(
                    _bf16_round(_add_rn(_bf16_round(_mul_rn(lp_pre, s_h)), b_h)),
                    idx=qz_tid,
                )
                if cutlass.const_expr(is_rope):
                    safe_pos = cutlass.select_(
                        pos_clamped > ssmax_rope_max_pos, ssmax_rope_max_pos, pos_clamped
                    )
                    s_ss_pos.store(safe_pos, idx=qz_tid)
            prims.barrier_cta_sync(3, thread_count=128)

            # Overlap RoPE cos/sin SMEM prefetch (or NoPE tail zeroing) with tcgen05 wq MMA.
            if cutlass.const_expr(is_rope):
                r_tok = qz_tid >> cutlass.Int32(4)
                r_c4 = (qz_tid & cutlass.Int32(15)) * cutlass.Int32(4)
                if r_tok < num_tokens:
                    r_pos = s_ss_pos.load(idx=r_tok)
                    r_addr = ssmax_rope_ptr + (
                        cutlass.Int64(r_pos) * cutlass.Int64(64) + cutlass.Int64(r_c4)
                    ) * cutlass.Int64(4)
                    rv = _ld_global_ca_v4_f32(r_addr)
                    s_rope.store(
                        (rv[0], rv[1], rv[2], rv[3]),
                        idx=r_tok * cutlass.Int32(64) + r_c4,
                        alignment=16,
                    )
                prims.barrier_cta_sync(3, thread_count=128)
            else:
                if rank == cutlass.Int32(0):
                    z_tok = qz_tid >> cutlass.Int32(3)
                    z_c8 = (qz_tid & cutlass.Int32(7)) * cutlass.Int32(8)
                    if z_tok < num_tokens:
                        z_addr = fq_ptr + (
                            cutlass.Int64(z_tok) * cutlass.Int64(fq_st)
                            + cutlass.Int64(n_tile) * cutlass.Int64(fq_sh)
                            + cutlass.Int64(KV_LORA)
                            + cutlass.Int64(z_c8)
                        ) * cutlass.Int64(2)
                        z0 = cutlass.Int32(0)
                        _st_global_v4_i32(z_addr, z0, z0, z0, z0)

            # Wait for wq MMA, load partial accumulators from TMEM.
            while not cute.arch.mbarrier_test_wait(acc_done.data_ptr(), 0):
                pass
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            piece = prims.tcgen05_ld(
                "32x32b",
                cutlass.inttoptr(tmem_ptr_i32.load(), 6, cutlass.Float32),
                num=mma_n,
            )
            prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
            acc = [cutlass.Float32(piece[t]) for t in range(mma_n)]
            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)

            # Stage 1 cluster reduce: each rank owns `rows_per_rank` rows of q[M, 128].
            owner = row // cutlass.Int32(rows_per_rank)
            local = row % cutlass.Int32(rows_per_rank)
            if owner != rank:
                base = (rank * cutlass.Int32(rows_per_rank) + local) * cutlass.Int32(mb_stride)
                dst = _mapa_u32(mailbox.subview(base).data_ptr(), owner)
                mb = _mapa_u32(reduce_ready.data_ptr(), owner)
                words = [acc[t].bitcast(cutlass.Int32) for t in range(mma_n)]
                for g in cutlass.range_constexpr(mma_n // 4):
                    _st_async_v4(
                        dst + cutlass.Int32(16 * g),
                        words[4 * g],
                        words[4 * g + 1],
                        words[4 * g + 2],
                        words[4 * g + 3],
                        mb,
                    )
            else:
                while not _test_wait_cluster(reduce_ready.data_ptr(), 0):
                    pass
                scaled = []
                for g in cutlass.range_constexpr(mma_n // 4):
                    sums = [cutlass.Float32(0.0)] * 4
                    for q in cutlass.range_constexpr(split):
                        parts = _ld_shared_v4_f32(
                            mailbox.subview(
                                (cutlass.Int32(q * rows_per_rank) + local)
                                * cutlass.Int32(mb_stride)
                                + cutlass.Int32(4 * g)
                            ).data_ptr()
                        )
                        sums = [
                            sums[j]
                            + cutlass.select_(
                                rank == cutlass.Int32(q),
                                acc[4 * g + j],
                                parts[j],
                            )
                            for j in range(4)
                        ]
                    for j in cutlass.range_constexpr(4):
                        t_idx = 4 * g + j
                        vs = _mul_rn(
                            _bf16_round(sums[j]),
                            s_ss_sc.load(idx=cutlass.Int32(t_idx)),
                        )
                        scaled.append(vs)

                # Stage 2 cluster broadcast of bf16 q_nope[nope, 8] -> all CTAs in cluster first.
                if row < cutlass.Int32(nope):
                    qw0 = _bf16x2_word(scaled[0], scaled[1])
                    qw1 = _bf16x2_word(scaled[2], scaled[3])
                    qw2 = _bf16x2_word(scaled[4], scaled[5])
                    qw3 = _bf16x2_word(scaled[6], scaled[7])
                    q_off = row * cutlass.Int32(4)
                    smem_qnope.store((qw0, qw1, qw2, qw3), idx=q_off, alignment=16)
                    for p in cutlass.range_constexpr(split):
                        if cutlass.Int32(p) != rank:
                            dst_q = _mapa_u32(
                                smem_qnope.subview(q_off).data_ptr(), cutlass.Int32(p)
                            )
                            mb_q = _mapa_u32(qnope_ready.data_ptr(), cutlass.Int32(p))
                            _st_async_v4(dst_q, qw0, qw1, qw2, qw3, mb_q)

                # Emit fused_q[:, h, 512:576] RoPE tail from SMEM cos/sin via 32-bit paired stores.
                if cutlass.const_expr(is_rope):
                    if row >= cutlass.Int32(64):
                        tail_ptr = fq_ptr + cutlass.Int64(KV_LORA * 2)
                        pair_mask = cutlass.Int32(3) << (lane & cutlass.Int32(-2))
                        pair_idx = (row - cutlass.Int32(64)) >> cutlass.Int32(1)
                        sign = cutlass.select_(
                            (row & cutlass.Int32(1)) == cutlass.Int32(0),
                            cutlass.Float32(-1.0),
                            cutlass.Float32(1.0),
                        )
                        is_even_row = (row & cutlass.Int32(1)) == cutlass.Int32(0)
                        head_tail_off = cutlass.Int64(n_tile) * cutlass.Int64(
                            fq_sh
                        ) + cutlass.Int64(row - cutlass.Int32(64))
                        for t_idx in cutlass.range_constexpr(mma_n):
                            if cutlass.Int32(t_idx) < num_tokens:
                                me = _bf16_round(scaled[t_idx])
                                other = _shfl_bfly_pair_f32(me, pair_mask)
                                c_val = s_rope.load(idx=cutlass.Int32(t_idx * 64) + pair_idx)
                                s_val = s_rope.load(idx=cutlass.Int32(t_idx * 64 + 32) + pair_idx)
                                rot_val = _add_rn(
                                    _mul_rn(me, c_val), _mul_rn(sign, _mul_rn(other, s_val))
                                )
                                rot_other = _shfl_bfly_pair_f32(rot_val, pair_mask)
                                if is_even_row:
                                    t_dst = tail_ptr + (
                                        cutlass.Int64(t_idx) * cutlass.Int64(fq_st) + head_tail_off
                                    ) * cutlass.Int64(2)
                                    _st_global_i32(t_dst, _bf16x2_word(rot_val, rot_other))

            # Wait for local smem_qnope writes, cluster q_nope broadcast, and TMA k_b load.
            prims.barrier_cta_sync(1, thread_count=128)
            while not _test_wait_cluster(qnope_ready.data_ptr(), 0):
                pass
            while not cute.arch.mbarrier_try_wait(kb_full.data_ptr(), 0):
                pass

            # Compute q_nope[M, nope] @ k_b[nope, kb_cols] -> fused_q[M, n_tile, rank*kb_cols..]
            # via warp-level BF16 mma.sync.aligned.m16n8k16 (flat M=1..8 latency, 64-bit stores).
            smem_kb_i32 = cutlass.Array(
                smem_kb.data_ptr(0),
                shape=(nope * (kb_cols // 2),),
                dtype=cutlass.Int32,
                alignment=16,
            )
            smem_qnope_u16 = cutlass.Array(
                smem_qnope.data_ptr(0),
                shape=(nope * 8,),
                dtype=cutlass.Uint16,
                alignment=16,
            )
            w_sub = warp_id - cutlass.Int32(4)
            head_byte_off = cutlass.Int64(n_tile) * cutlass.Int64(fq_sh) * cutlass.Int64(2)
            row_byte_stride = cutlass.Int64(fq_st) * cutlass.Int64(2)
            gid = lane >> cutlass.Int32(2)
            tid4 = lane & cutlass.Int32(3)
            kb_stride_i32: cutlass.Constexpr[int] = kb_cols // 2
            zero_i32 = cutlass.Int32(0)

            if cutlass.const_expr(split == 16):
                # kb_cols == 32 (s64b swizzle): warps 0..1 each compute 16 cols x 8 tokens.
                if w_sub < cutlass.Int32(2):
                    c_base = w_sub * cutlass.Int32(16)
                    cp_swz = ((c_base >> cutlass.Int32(1)) + gid) ^ (tid4 << cutlass.Int32(2))
                    de0 = cutlass.Float32(0.0)
                    de1 = cutlass.Float32(0.0)
                    de2 = cutlass.Float32(0.0)
                    de3 = cutlass.Float32(0.0)
                    do0 = cutlass.Float32(0.0)
                    do1 = cutlass.Float32(0.0)
                    do2 = cutlass.Float32(0.0)
                    do3 = cutlass.Float32(0.0)
                    for k0 in cutlass.range_constexpr(0, nope, 16):
                        k_lo = cutlass.Int32(k0) + tid4 * cutlass.Int32(2)
                        k_hi = k_lo + cutlass.Int32(8)
                        a0 = _pack_u16x2(
                            smem_qnope_u16.load(idx=k_lo * cutlass.Int32(8) + gid),
                            smem_qnope_u16.load(
                                idx=(k_lo + cutlass.Int32(1)) * cutlass.Int32(8) + gid
                            ),
                        )
                        a2 = _pack_u16x2(
                            smem_qnope_u16.load(idx=k_hi * cutlass.Int32(8) + gid),
                            smem_qnope_u16.load(
                                idx=(k_hi + cutlass.Int32(1)) * cutlass.Int32(8) + gid
                            ),
                        )
                        u0 = smem_kb_i32.load(idx=k_lo * cutlass.Int32(kb_stride_i32) + cp_swz)
                        u1 = smem_kb_i32.load(
                            idx=(k_lo + cutlass.Int32(1)) * cutlass.Int32(kb_stride_i32) + cp_swz
                        )
                        u2 = smem_kb_i32.load(idx=k_hi * cutlass.Int32(kb_stride_i32) + cp_swz)
                        u3 = smem_kb_i32.load(
                            idx=(k_hi + cutlass.Int32(1)) * cutlass.Int32(kb_stride_i32) + cp_swz
                        )
                        de0, de1, de2, de3 = _mma_m16n8k16_bf16(
                            a0,
                            zero_i32,
                            a2,
                            zero_i32,
                            _prmt_b32(u0, u1, 0x5410),
                            _prmt_b32(u2, u3, 0x5410),
                            de0,
                            de1,
                            de2,
                            de3,
                        )
                        do0, do1, do2, do3 = _mma_m16n8k16_bf16(
                            a0,
                            zero_i32,
                            a2,
                            zero_i32,
                            _prmt_b32(u0, u1, 0x7632),
                            _prmt_b32(u2, u3, 0x7632),
                            do0,
                            do1,
                            do2,
                            do3,
                        )
                    if gid < num_tokens:
                        out_col = rank * cutlass.Int32(32) + c_base + tid4 * cutlass.Int32(4)
                        dst = (
                            fq_ptr
                            + cutlass.Int64(gid) * row_byte_stride
                            + head_byte_off
                            + cutlass.Int64(out_col) * cutlass.Int64(2)
                        )
                        _st_global_v2_i32(dst, _bf16x2_word(de0, do0), _bf16x2_word(de1, do1))
            elif cutlass.const_expr(split == 8):
                # kb_cols == 64 (s128b swizzle): warps 0..3 each compute 16 cols x 8 tokens.
                c_base = w_sub * cutlass.Int32(16)
                cp_even = ((c_base >> cutlass.Int32(1)) + gid) ^ (tid4 << cutlass.Int32(3))
                cp_odd = cp_even ^ cutlass.Int32(4)
                de0 = cutlass.Float32(0.0)
                de1 = cutlass.Float32(0.0)
                de2 = cutlass.Float32(0.0)
                de3 = cutlass.Float32(0.0)
                do0 = cutlass.Float32(0.0)
                do1 = cutlass.Float32(0.0)
                do2 = cutlass.Float32(0.0)
                do3 = cutlass.Float32(0.0)
                for k0 in cutlass.range_constexpr(0, nope, 16):
                    k_lo = cutlass.Int32(k0) + tid4 * cutlass.Int32(2)
                    k_hi = k_lo + cutlass.Int32(8)
                    a0 = _pack_u16x2(
                        smem_qnope_u16.load(idx=k_lo * cutlass.Int32(8) + gid),
                        smem_qnope_u16.load(idx=(k_lo + cutlass.Int32(1)) * cutlass.Int32(8) + gid),
                    )
                    a2 = _pack_u16x2(
                        smem_qnope_u16.load(idx=k_hi * cutlass.Int32(8) + gid),
                        smem_qnope_u16.load(idx=(k_hi + cutlass.Int32(1)) * cutlass.Int32(8) + gid),
                    )
                    u0 = smem_kb_i32.load(idx=k_lo * cutlass.Int32(kb_stride_i32) + cp_even)
                    u1 = smem_kb_i32.load(
                        idx=(k_lo + cutlass.Int32(1)) * cutlass.Int32(kb_stride_i32) + cp_odd
                    )
                    u2 = smem_kb_i32.load(idx=k_hi * cutlass.Int32(kb_stride_i32) + cp_even)
                    u3 = smem_kb_i32.load(
                        idx=(k_hi + cutlass.Int32(1)) * cutlass.Int32(kb_stride_i32) + cp_odd
                    )
                    de0, de1, de2, de3 = _mma_m16n8k16_bf16(
                        a0,
                        zero_i32,
                        a2,
                        zero_i32,
                        _prmt_b32(u0, u1, 0x5410),
                        _prmt_b32(u2, u3, 0x5410),
                        de0,
                        de1,
                        de2,
                        de3,
                    )
                    do0, do1, do2, do3 = _mma_m16n8k16_bf16(
                        a0,
                        zero_i32,
                        a2,
                        zero_i32,
                        _prmt_b32(u0, u1, 0x7632),
                        _prmt_b32(u2, u3, 0x7632),
                        do0,
                        do1,
                        do2,
                        do3,
                    )
                if gid < num_tokens:
                    out_col = rank * cutlass.Int32(64) + c_base + tid4 * cutlass.Int32(4)
                    dst = (
                        fq_ptr
                        + cutlass.Int64(gid) * row_byte_stride
                        + head_byte_off
                        + cutlass.Int64(out_col) * cutlass.Int64(2)
                    )
                    _st_global_v2_i32(dst, _bf16x2_word(de0, do0), _bf16x2_word(de1, do1))
            else:
                # split == 4, kb_cols == 128: warps 0..3 each compute 32 cols x 8 tokens (4 MMAs/k16).
                c_base0 = w_sub * cutlass.Int32(32)
                cp0 = (c_base0 >> cutlass.Int32(1)) + gid
                cp1 = cp0 + cutlass.Int32(8)
                de00 = cutlass.Float32(0.0)
                de01 = cutlass.Float32(0.0)
                de02 = cutlass.Float32(0.0)
                de03 = cutlass.Float32(0.0)
                do00 = cutlass.Float32(0.0)
                do01 = cutlass.Float32(0.0)
                do02 = cutlass.Float32(0.0)
                do03 = cutlass.Float32(0.0)
                de10 = cutlass.Float32(0.0)
                de11 = cutlass.Float32(0.0)
                de12 = cutlass.Float32(0.0)
                de13 = cutlass.Float32(0.0)
                do10 = cutlass.Float32(0.0)
                do11 = cutlass.Float32(0.0)
                do12 = cutlass.Float32(0.0)
                do13 = cutlass.Float32(0.0)
                for k0 in cutlass.range_constexpr(0, nope, 16):
                    k_lo = cutlass.Int32(k0) + tid4 * cutlass.Int32(2)
                    k_hi = k_lo + cutlass.Int32(8)
                    a0 = _pack_u16x2(
                        smem_qnope_u16.load(idx=k_lo * cutlass.Int32(8) + gid),
                        smem_qnope_u16.load(idx=(k_lo + cutlass.Int32(1)) * cutlass.Int32(8) + gid),
                    )
                    a2 = _pack_u16x2(
                        smem_qnope_u16.load(idx=k_hi * cutlass.Int32(8) + gid),
                        smem_qnope_u16.load(idx=(k_hi + cutlass.Int32(1)) * cutlass.Int32(8) + gid),
                    )
                    u0 = smem_kb_i32.load(idx=k_lo * cutlass.Int32(kb_stride_i32) + cp0)
                    u1 = smem_kb_i32.load(
                        idx=(k_lo + cutlass.Int32(1)) * cutlass.Int32(kb_stride_i32) + cp0
                    )
                    u2 = smem_kb_i32.load(idx=k_hi * cutlass.Int32(kb_stride_i32) + cp0)
                    u3 = smem_kb_i32.load(
                        idx=(k_hi + cutlass.Int32(1)) * cutlass.Int32(kb_stride_i32) + cp0
                    )
                    de00, de01, de02, de03 = _mma_m16n8k16_bf16(
                        a0,
                        zero_i32,
                        a2,
                        zero_i32,
                        _prmt_b32(u0, u1, 0x5410),
                        _prmt_b32(u2, u3, 0x5410),
                        de00,
                        de01,
                        de02,
                        de03,
                    )
                    do00, do01, do02, do03 = _mma_m16n8k16_bf16(
                        a0,
                        zero_i32,
                        a2,
                        zero_i32,
                        _prmt_b32(u0, u1, 0x7632),
                        _prmt_b32(u2, u3, 0x7632),
                        do00,
                        do01,
                        do02,
                        do03,
                    )
                    v0 = smem_kb_i32.load(idx=k_lo * cutlass.Int32(kb_stride_i32) + cp1)
                    v1 = smem_kb_i32.load(
                        idx=(k_lo + cutlass.Int32(1)) * cutlass.Int32(kb_stride_i32) + cp1
                    )
                    v2 = smem_kb_i32.load(idx=k_hi * cutlass.Int32(kb_stride_i32) + cp1)
                    v3 = smem_kb_i32.load(
                        idx=(k_hi + cutlass.Int32(1)) * cutlass.Int32(kb_stride_i32) + cp1
                    )
                    de10, de11, de12, de13 = _mma_m16n8k16_bf16(
                        a0,
                        zero_i32,
                        a2,
                        zero_i32,
                        _prmt_b32(v0, v1, 0x5410),
                        _prmt_b32(v2, v3, 0x5410),
                        de10,
                        de11,
                        de12,
                        de13,
                    )
                    do10, do11, do12, do13 = _mma_m16n8k16_bf16(
                        a0,
                        zero_i32,
                        a2,
                        zero_i32,
                        _prmt_b32(v0, v1, 0x7632),
                        _prmt_b32(v2, v3, 0x7632),
                        do10,
                        do11,
                        do12,
                        do13,
                    )
                if gid < num_tokens:
                    out_col0 = rank * cutlass.Int32(128) + c_base0 + tid4 * cutlass.Int32(4)
                    dst0 = (
                        fq_ptr
                        + cutlass.Int64(gid) * row_byte_stride
                        + head_byte_off
                        + cutlass.Int64(out_col0) * cutlass.Int64(2)
                    )
                    _st_global_v2_i32(dst0, _bf16x2_word(de00, do00), _bf16x2_word(de01, do01))
                    _st_global_v2_i32(
                        dst0 + cutlass.Int64(32), _bf16x2_word(de10, do10), _bf16x2_word(de11, do11)
                    )

            prims.barrier_cta_sync(1, thread_count=128)
            if tx == 128:
                if cutlass.const_expr(self.use_pdl):
                    prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)
            if warp_id == 4:
                prims.tcgen05_dealloc(
                    cutlass.inttoptr(tmem_ptr_i32.load(), 6, cutlass.Int32),
                    tmem_cols(ring, nacc, a_tmem, my_tiles, mma_n),
                )

    @cute.jit
    def __call__(
        self,
        w0: cute.Tensor,
        wsf0: cute.Tensor,
        kb_u16: cute.Tensor,
        x_words: cute.Tensor,
        num_tokens: cutlass.Int32,
        ssmax_pos_ptr: cutlass.Int64,
        ssmax_s_ptr: cutlass.Int64,
        ssmax_b_ptr: cutlass.Int64,
        fq_ptr: cutlass.Int64,
        ssmax_s_st: cutlass.Int32,
        ssmax_b_st: cutlass.Int32,
        fq_st: cutlass.Int32,
        fq_sh: cutlass.Int32,
        ssmax_rope_ptr: cutlass.Int64,
        ssmax_rope_max_pos: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ) -> None:
        k_tiles = num_k_tiles(self.k_in)
        heads = self.n_out // CTA_M
        nope = 64 if self.is_rope else 128
        kb_cols = KV_LORA // self.split
        tma_desc_w0 = _bytes_map(w0, self.k_in, self.n_out, CTA_M, cuda.TensorMapSwizzle.s128b)
        tma_desc_wsf0 = _atom_map(wsf0, heads * k_tiles)
        tma_desc_kb = _kb_map(kb_u16, heads * nope, kb_cols)
        self.kernel(
            tma_desc_w0,
            tma_desc_wsf0,
            tma_desc_kb,
            x_words,
            num_tokens,
            ssmax_pos_ptr,
            ssmax_s_ptr,
            ssmax_b_ptr,
            fq_ptr,
            ssmax_s_st,
            ssmax_b_st,
            fq_st,
            fq_sh,
            ssmax_rope_ptr,
            ssmax_rope_max_pos,
        ).launch(
            grid=(heads * self.split, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(self.split, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


Ml4MxGemvQAbsorbKernel.kernel.set_name_prefix(
    Ml4MxGemvQAbsorbKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
