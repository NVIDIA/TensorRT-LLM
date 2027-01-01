# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 prequant NVFP4 GEMM with fused clamped ReLU^2 + 128x4 swizzled NVFP4 quant epilogue.

Replaces the 2-kernel ``up_proj -> ClampedRelu2Kernel(plan=NVFP4)`` block with a single
``tcgen05`` kernel that applies ``soft_clamped_relu2`` in registers, quantizes 16-element
blocks directly to 128x4 swizzled NVFP4 ``(data, scales)``, and overlaps coalesced 32-bit
zero-padding of scale tail rows with the TMA+MMA mainloop.
"""

from __future__ import annotations

import functools
import math
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import numpy as np
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.cute_dsl_utils import gmem_ptr
from tensorrt_llm.logger import logger

from ..dense import act_quant
from ..dense.act_quant import max_f32, nvfp4_block_scale
from ..dense.clamped_relu2 import is_exact_clamp as _relu2_exact
from ..dense.clamped_relu2 import launch_clamped_relu2 as fused_clamped_relu2
from ..dense.ptx_math import tanh_approx
from ..rubin_tcgen05 import is_sm107, nvfp4_gemm_fast
from . import nvfp4_low_m as nlm
from .nvfp4_low_m import (
    EPI_THREADS,
    EPI_WARP0,
    MAX_STAGES,
    QUANT_THREADS,
    QUANT_WARP0,
    TILE_M,
    Nvfp4LowMKernel,
    _add_rn,
    _bar_sync,
    _fence_acquire_cluster,
    _ld_global_f32,
    _ld_shared_f32,
    _mapa,
    _mul_rn,
    _rcp_approx_ftz,
    _st_async_v4,
    _st_global_u8,
    _st_shared_v4_f32,
    _try_wait_cluster,
)

# Diagnostic A/B switches (default on up to 24/16 rows; set "0" or adjust caps
# when profiling unfused ClampedReLU2 + NVFP4 quant).
_ENABLED = os.environ.get("SHORTCUT_RUBIN_NVFP4_RELU2_QUANT", "1") == "1"
_MAX_ROWS = int(os.environ.get("SHORTCUT_RUBIN_NVFP4_RELU2_QUANT_MAX_M", "24"))
_WIDE_MAX_ROWS = int(os.environ.get("SHORTCUT_RUBIN_NVFP4_RELU2_QUANT_WIDE_MAX_M", "16"))
_TUNED_OP = "trtllm::shortcut_sm107_nvfp4_preq_relu2_quant"
_ROW_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24)


def _row_bucket(rows: int) -> int:
    for b in _ROW_BUCKETS:
        if rows <= b:
            return b
    return int(rows)


@dsl_user_op
def _f32_round_bf16(val, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 b, zz; mov.b16 zz, 0; cvt.rn.bf16.f32 b, $1; mov.b32 $0, {zz, b}; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _abs_f32(val, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "abs.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_bfly_f32(val, off: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(off)}, 31, -1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_bfly_i32(val, off: int, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(off)}, 31, -1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_e2m1x2_byte(hi_val, lo_val, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(hi_val).ir_value(loc=loc, ip=ip),
                Float32(lo_val).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b8 q; .reg .b32 w; cvt.rn.satfinite.e2m1x2.f32 q, $1, $2; "
            "mov.b32 w, {q, q, q, q}; and.b32 $0, w, 0xFF; }",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_u32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Nvfp4PreQRelu2QuantKernel(Nvfp4LowMKernel):
    """Prequant NVFP4 GEMM with fused clamped ReLU^2 + 128x4 swizzled NVFP4 quant + zero_pad."""

    def __init__(self, *args, clamp: float = 10.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.clamp = float(clamp)
        self.inv_clamp = float(np.float32(1.0 / clamp))
        self.small_thresh = float(clamp / 16.0)
        self.padded_cols = act_quant.padded_scale_cols(self.n_pad)

    @cute.jit
    def _clamped_relu2_bf16(self, v_bf16: Float32) -> Float32:
        pos = max_f32(v_bf16, Float32(0.0))
        t = Float32(self.clamp) * tanh_approx(pos * Float32(self.inv_clamp))
        y_f = cutlass.select_(pos < Float32(self.small_thresh), pos, t)
        y = _f32_round_bf16(y_f)
        return _f32_round_bf16(_mul_rn(y, y))

    @cute.jit
    def _quant_and_store_16_swiz(
        self,
        val_bf16: Float32,
        valid: Int32,
        lane: Int32,
        q_addr: Int64,
        sf_addr: Int64,
        out_sf_scale: Float32,
        rcp_out_sf: Float32,
        rcp_six: Float32,
    ):
        av = _abs_f32(val_bf16)
        av = max_f32(av, _shfl_bfly_f32(av, 1))
        av = max_f32(av, _shfl_bfly_f32(av, 2))
        av = max_f32(av, _shfl_bfly_f32(av, 4))
        av = max_f32(av, _shfl_bfly_f32(av, 8))
        sf_byte, out_scale = nvfp4_block_scale(av, out_sf_scale, rcp_out_sf, rcp_six)
        sc = _mul_rn(val_bf16, out_scale)
        sc_odd = _shfl_bfly_f32(sc, 1)
        b0 = _cvt_e2m1x2_byte(sc_odd, sc)
        b1 = _shfl_bfly_i32(b0, 2)
        w16 = b0 | (b1 << Int32(8))
        w16_hi = _shfl_bfly_i32(w16, 4)
        word32 = w16 | (w16_hi << Int32(16))
        if valid != Int32(0):
            if (lane & Int32(7)) == Int32(0):
                _st_u32(q_addr, word32)
            if (lane & Int32(15)) == Int32(0):
                _st_global_u8(sf_addr, sf_byte)

    @cute.jit
    def _swiz_sf_addr(self, out_sf_addr: Int64, row: Int32, col: Int32) -> Int64:
        blk = col >> Int32(4)
        off = (
            (blk & Int32(3))
            + (blk >> Int32(2)) * Int32(512)
            + (row & Int32(31)) * Int32(16)
            + ((row & Int32(127)) >> Int32(5)) * Int32(4)
            + (row >> Int32(7)) * Int32(128 * self.padded_cols)
        )
        return out_sf_addr + Int64(off)

    @cute.jit
    def drain(
        self,
        acc_full,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        epi_tid: Int32,
        mail_base: Int32,
        mail,
        mt: Int32,
        rank: Int32,
        y_addr: Int64,
        alpha: Float32,
        table_addr: Int64,
        rows: Int32,
        out_sf_addr: Int64,
    ):
        share = TILE_M // self.ksplit
        if cutlass.const_expr(self.ksplit > 1):
            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    mail, (self.ksplit - 1) * share * self.tile_n * 4
                )
        thr_mma = tiled_mma.get_slice(0)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, self.tile_n))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tCcL = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, self.tile_n)))
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.mbarrier_wait(tmem_bar, 0)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)
        copy_atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(self.tile_n), tcgen05.Pack.NONE), Float32
        )
        epi_tile = (TILE_M, self.tile_n)
        tAcc = cute.flat_divide(
            cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[((None, None), 0, 0)], epi_tile
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc[(None, None, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tTR_cL = thr_copy_t2r.partition_D(cute.flat_divide(tCcL[((None, None), 0, 0)], epi_tile))
        rAcc = cute.make_rmem_tensor(tTR_cL[(None, None, None, 0, 0)].shape, Float32)
        crd = tTR_cL[(None, None, None, 0, 0)]
        row, _c0 = crd[0]
        out_sf_scale = _ld_global_f32(table_addr)
        rcp_out_sf = _rcp_approx_ftz(out_sf_scale)
        rcp_six = act_quant.rcp_approx_ftz(Float32(6.0))
        lane = epi_tid & Int32(31)

        rem = rows & Int32(127)
        if rem != Int32(0):
            base = out_sf_addr + Int64(rows >> Int32(7)) * Int64(128 * self.padded_cols)
            tile_words = Int32(32 * self.padded_cols)
            grid_ctas = Int32((self.n_pad // TILE_M) * self.ksplit)
            gtid = (mt * self.ksplit + rank) * EPI_THREADS + epi_tid
            gstride = grid_ctas * EPI_THREADS
            for w in cutlass.range(gtid, tile_words, gstride, unroll=1):
                r_in_tile = ((w & Int32(3)) << Int32(5)) | ((w >> Int32(2)) & Int32(31))
                if r_in_tile >= rem:
                    _st_u32(base + Int64(w) * Int64(4), Int32(0))

        cute.arch.mbarrier_wait(acc_full, 0)
        cute.copy(tiled_copy_t2r, thr_copy_t2r.partition_S(tAcc)[(None, None, None, 0, 0)], rAcc)
        cute.arch.fence_view_async_tmem_load()

        if cutlass.const_expr(self.ksplit == 1):
            col = Int32(mt * TILE_M + row)
            for j in cutlass.range_constexpr(self.tile_n):
                if j < rows:
                    v_pre = _f32_round_bf16(_mul_rn(rAcc[j], alpha))
                    v = self._clamped_relu2_bf16(v_pre)
                    q_a = y_addr + Int64(j) * Int64(self.n_pad // 2) + Int64(col >> Int32(1))
                    sf_a = self._swiz_sf_addr(out_sf_addr, Int32(j), col)
                    self._quant_and_store_16_swiz(
                        v, Int32(1), lane, q_a, sf_a, out_sf_scale, rcp_out_sf, rcp_six
                    )
        else:
            cute.arch.cluster_wait()
            owner = row // share
            slot = mail_base + (rank * share + row % share) * (self.tile_n * 4)
            if owner != rank:
                dst = _mapa(slot, owner)
                bar = _mapa(mail.toint(), owner)
                for j in cutlass.range_constexpr(0, self.tile_n, 4):
                    _st_async_v4(dst + j * 4, rAcc[j], rAcc[j + 1], rAcc[j + 2], rAcc[j + 3], bar)
            else:
                for j in cutlass.range_constexpr(0, self.tile_n, 4):
                    _st_shared_v4_f32(slot + j * 4, rAcc[j], rAcc[j + 1], rAcc[j + 2], rAcc[j + 3])
            _bar_sync(2, EPI_THREADS)
            while not _try_wait_cluster(mail, 0):
                pass
            _fence_acquire_cluster()
            rank_stride = share * self.tile_n * 4
            n_total = rows * share
            n_padded = ((n_total + Int32(31)) // Int32(32)) * Int32(32)
            for idx in cutlass.range(epi_tid, n_padded, EPI_THREADS, unroll=1):
                valid = Int32(idx < n_total)
                v = Float32(0.0)
                q_a = Int64(0)
                sf_a = Int64(0)
                if valid != Int32(0):
                    j = idx // share
                    i = idx % share
                    offset = mail_base + (i * self.tile_n + j) * 4
                    total = _ld_shared_f32(offset)
                    for p in cutlass.range_constexpr(1, self.ksplit):
                        total = _add_rn(total, _ld_shared_f32(offset + p * rank_stride))
                    v_pre = _f32_round_bf16(_mul_rn(total, alpha))
                    v = self._clamped_relu2_bf16(v_pre)
                    col = Int32(mt * TILE_M + rank * share + i)
                    q_a = y_addr + Int64(j) * Int64(self.n_pad // 2) + Int64(col >> Int32(1))
                    sf_a = self._swiz_sf_addr(out_sf_addr, Int32(j), col)
                self._quant_and_store_16_swiz(
                    v, valid, lane, q_a, sf_a, out_sf_scale, rcp_out_sf, rcp_six
                )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_epi: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        w_base: Int64,
        sfw_base: Int64,
        x_addr: Int64,
        y_addr: Int64,
        scale_addr: Int64,
        alpha_addr: Int64,
        dq_addr: Int64,
        ds_addr: Int64,
        table_addr: Int64,
        rows: Int32,
        x_stride: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        ksplit = self.ksplit
        mt = bidx // ksplit
        rank = bidx % ksplit
        n_local = Int32(self.base)
        if rank < self.extra:
            n_local = n_local + 1
        t0 = rank * self.base + cutlass.min(rank, Int32(self.extra))
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_sfa)

        Stages = self.stages

        @cute.struct
        class SharedStorage:
            full: cute.struct.MemRange[cutlass.Int64, Stages]
            empty: cute.struct.MemRange[cutlass.Int64, Stages]
            b_full: cute.struct.MemRange[cutlass.Int64, Stages]
            acc_full: cutlass.Int64
            tmem_bar: cutlass.Int64
            mail: cutlass.Int64
            tmem_base: cutlass.Int32

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        full = storage.full.data_ptr()
        empty = storage.empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        acc_full = storage.acc_full.ptr
        tmem_bar = storage.tmem_bar.ptr
        mail = storage.mail.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr
        if warp_idx == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(Stages):
                    cute.arch.mbarrier_init(full + s, 1)
                    cute.arch.mbarrier_init(empty + s, 1)
                    cute.arch.mbarrier_init(b_full + s, QUANT_THREADS)
                cute.arch.mbarrier_init(acc_full, 1)
                cute.arch.mbarrier_init(tmem_bar, 32 + EPI_THREADS)
                cute.arch.mbarrier_init(mail, 1)
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(ksplit > 1):
            cute.arch.cluster_arrive()

        sA = smem.allocate_tensor(
            element_type=self.ab_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.ab_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_staged.inner,
        )
        sSFA = smem.allocate_tensor(
            element_type=self.sf_dtype, layout=sfa_smem_layout_staged, byte_alignment=128
        )
        sSFB = smem.allocate_tensor(
            element_type=self.sf_dtype, layout=sfb_smem_layout_staged, byte_alignment=128
        )
        part = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.tile_n * TILE_M if self.ksplit > 1 else 1,)),
            byte_alignment=16,
        )
        cute.arch.barrier()

        if warp_idx == 0:
            self.load_weights(
                full,
                empty,
                tma_atom_a,
                mA_mkl,
                sA,
                tma_atom_sfa,
                mSFA_mkl,
                sSFA,
                tiled_mma,
                cluster_layout_vmnk,
                mt,
                t0,
                n_local,
                w_base,
                sfw_base,
            )
        elif warp_idx == 1:
            self.mma(
                full,
                empty,
                b_full,
                acc_full,
                tmem_bar,
                tmem_base_smem_ptr,
                tiled_mma,
                sA,
                sB,
                sSFA,
                sSFB,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                n_local,
            )
        else:
            alpha = _ld_global_f32(alpha_addr)
            self.load_prequant(
                b_full,
                empty,
                sB.iterator.toint(),
                sSFB.iterator.toint(),
                tidx - QUANT_WARP0 * 32,
                t0,
                n_local,
                x_addr,
                dq_addr,
                rows,
            )
            if warp_idx >= EPI_WARP0:
                self.drain(
                    acc_full,
                    tmem_bar,
                    tmem_base_smem_ptr,
                    tiled_mma_epi,
                    tidx - EPI_WARP0 * 32,
                    part.iterator.toint(),
                    mail,
                    mt,
                    rank,
                    y_addr,
                    alpha,
                    table_addr,
                    rows,
                    ds_addr,
                )
        if cutlass.const_expr(ksplit > 1):
            if warp_idx < EPI_WARP0:
                cute.arch.cluster_wait()
        cute.arch.barrier()
        if warp_idx == 1:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)


Nvfp4PreQRelu2QuantKernel.kernel.set_name_prefix(
    Nvfp4PreQRelu2QuantKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


_COMPILED = {}
_FAILED = set()


def _key(
    n_pad: int, k: int, tactic, clamp: float, tile_k: int, device: torch.device | None = None
) -> tuple:
    dev_idx = (
        torch.cuda.current_device()
        if device is None
        else (device.index if device.index is not None else torch.cuda.current_device())
    )
    return (
        dev_idx,
        torch.cuda.get_device_capability(dev_idx),
        n_pad,
        k,
        tile_k,
        *tactic,
        float(clamp),
        nlm.ENABLE_PDL,
    )


def supports_relu2_clamp(clamp: float, device: torch.device) -> bool:
    """Use the fused activation only after its BF16 exactness probe succeeds."""
    return math.isfinite(clamp) and clamp > 0 and _relu2_exact(float(clamp), device)


def nvfp4_preq_relu2_quant(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    out_inv_scale: torch.Tensor,
    clamp: float,
    *,
    tactic=None,
    out_q: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run ``Nvfp4PreQRelu2QuantKernel`` returning ``(out_q [M, N/2], out_sf)`` or None."""
    if not (
        x_q.is_cuda
        # Tactic sizing, capture detection and kernel construction use the current device.
        and x_q.device.index == torch.cuda.current_device()
        and x_q.ndim == 2
        and x_q.dtype == torch.uint8
        and x_q.is_contiguous()
        and x_sf.is_cuda
        and x_sf.device == x_q.device
        and x_sf.is_contiguous()
        and out_inv_scale.is_cuda
        and out_inv_scale.device == x_q.device
        and out_inv_scale.dtype == torch.float32
        and out_inv_scale.numel() == 1
    ):
        return None
    rows, half_k = x_q.shape
    k = half_k * 2
    n_pad = weight.shape[0]
    if rows == 0:
        return act_quant.alloc_nvfp4(0, n_pad, x_q.device)
    if n_pad <= 0 or k <= 0 or n_pad % TILE_M != 0:
        return None
    tk = nlm.tile_k_for(k)
    sf_min = act_quant.padded_rows(rows) * act_quant.padded_scale_cols(k)
    if (
        k % tk != 0
        or (x_q.data_ptr() | x_sf.data_ptr()) % 16 != 0
        or x_sf.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or weight_scale.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or x_sf.numel() < sf_min
        or not weight.is_cuda
        or weight.device != x_q.device
        or weight.ndim != 2
        or weight.dtype != torch.uint8
        or not weight.is_contiguous()
        or weight.shape[1] * 2 != k
        or weight.data_ptr() % 32 != 0
        or not weight_scale.is_cuda
        or weight_scale.device != x_q.device
        or not weight_scale.is_contiguous()
        or weight_scale.data_ptr() % 16 != 0
        or weight_scale.numel() < act_quant.padded_rows(n_pad) * act_quant.padded_scale_cols(k)
        or not alpha.is_cuda
        or alpha.device != x_q.device
        or alpha.dtype != torch.float32
        or alpha.numel() != 1
        or not nlm.supported(n_pad, k, rows, tk)
        or not supports_relu2_clamp(clamp, x_q.device)
    ):
        return None
    if tactic is None:
        tactic = nlm.default_tactic(n_pad, k, rows, tk)
    tile_n, ksplit, stages = tactic
    if rows > tile_n:
        return None
    local = nlm._local_tiles(k, ksplit, tk)
    if not nlm._fits(tile_n, local, max(1, min(stages, local, MAX_STAGES)), ksplit, tk):
        return None
    key = _key(n_pad, k, tactic, clamp, tk, x_q.device)
    fn = _COMPILED.get(key)
    stream = cuda.CUstream(torch.cuda.current_stream(x_q.device).cuda_stream)
    if out_q is None:
        out_q = torch.empty((rows, n_pad // 2), dtype=torch.uint8, device=x_q.device)
    if out_sf is None:
        out_sf = torch.empty(
            (act_quant.padded_rows(rows) * act_quant.padded_scale_cols(n_pad),),
            dtype=torch.uint8,
            device=x_q.device,
        )
    a_ptr = gmem_ptr(weight, cutlass.Float4E2M1FN, 32)
    sfa_ptr = gmem_ptr(weight_scale, cutlass.Float8E4M3FN, 16)
    args = (
        a_ptr,
        sfa_ptr,
        Int64(x_q.data_ptr()),
        Int64(out_q.data_ptr()),
        Int64(alpha.data_ptr()),
        Int64(alpha.data_ptr()),
        Int64(x_sf.data_ptr()),
        Int64(out_sf.data_ptr()),
        Int64(out_inv_scale.data_ptr()),
        Int32(rows),
        Int32(k),
        stream,
    )
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        kobj = Nvfp4PreQRelu2QuantKernel(
            n_pad,
            k,
            tile_n,
            ksplit,
            stages,
            use_pdl=nlm.ENABLE_PDL,
            early_trigger=False,
            debug=False,
            act=False,
            prequant=True,
            tile_k=tk,
            clamp=clamp,
        )
        with torch.cuda.device(x_q.device):
            fn = _COMPILED[key] = cute.compile(kobj, *args)
    with torch.cuda.device(x_q.device):
        fn(*args)
    return out_q, out_sf


@functools.lru_cache(maxsize=None)
def _tuning():
    from tensorrt_llm._torch.autotuner import (
        DistributedTuningStrategy,
        DynamicTensorSpec,
        TunableRunner,
        TuningConfig,
    )

    class FusedRelu2QuantRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_sm107_nvfp4_preq_relu2_quant_fused",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            x_q, _, weight = inputs[0], inputs[1], inputs[2]
            rows, k = x_q.shape[0], x_q.shape[1] * 2
            return nlm.candidate_tactics(weight.shape[0], k, rows, max_ctas=106)

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x_q, x_sf, weight, weight_scale, alpha, out_inv_scale = inputs
            clamp = float(kwargs["clamp"])
            return nvfp4_preq_relu2_quant(
                x_q,
                x_sf,
                weight,
                weight_scale,
                alpha,
                out_inv_scale,
                clamp,
                tactic=None if tactic == -1 else tuple(tactic),
            )

    class TwoKernelFallbackRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_sm107_nvfp4_preq_relu2_quant_2k",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x_q, x_sf, weight, weight_scale, alpha, out_inv_scale = inputs
            clamp = float(kwargs["clamp"])
            k = x_q.shape[1] * 2
            sf_need = act_quant.padded_rows(x_q.shape[0]) * act_quant.padded_scale_cols(k)
            bf16 = nvfp4_gemm_fast(
                x_q,
                weight,
                x_sf.reshape(-1)[:sf_need],
                weight_scale,
                alpha,
                torch.bfloat16,
                do_preparation=do_preparation,
                allow_catalog_autotune=False,
            )
            res = fused_clamped_relu2(
                bf16, clamp, quant=act_quant.NVFP4, q_scale=out_inv_scale.reshape(1)
            )
            return bf16 if res is None else res[0]

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0,
                dim_idx=0,
                gen_tuning_buckets=_ROW_BUCKETS,
                map_to_tuning_buckets=_row_bucket,
            ),
        ),
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    return FusedRelu2QuantRunner(), TwoKernelFallbackRunner(), config


def tuned_nvfp4_preq_relu2_quant(
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    clamp: float,
    plan: object,
) -> torch.Tensor | None:
    """AutoTuned fused ``up_proj + clamped_relu2 + swizzled NVFP4 quant`` or None."""
    if not _ENABLED or not is_sm107(x_q.device) or x_q.device.index != torch.cuda.current_device():
        return None
    from tensorrt_llm._torch.autotuner import AutoTuner

    rows = x_q.shape[0]
    k = x_q.shape[1] * 2
    n_pad = weight.shape[0]
    tk = nlm.tile_k_for(k)
    if (
        plan is None
        or plan.kind not in (act_quant.NVFP4, "nvfp4")
        or not plan.wants(rows)
        or n_pad % TILE_M != 0
        or k % tk != 0
        or not (x_q.is_contiguous() and x_sf.is_contiguous())
        or (x_q.data_ptr() | x_sf.data_ptr()) % 16 != 0
        or not supports_relu2_clamp(clamp, x_q.device)
    ):
        return None

    max_rows = _MAX_ROWS if n_pad <= 3072 else min(_MAX_ROWS, _WIDE_MAX_ROWS)
    tuner = AutoTuner.get()
    if (
        rows > max_rows
        and tuner.is_tuning_mode
        and not tuner.skip_dynamic_tuning_buckets
        and nlm.supported(n_pad, k, max_rows, tk)
    ):
        sf_need = act_quant.padded_rows(max_rows) * act_quant.padded_scale_cols(k)
        if x_sf.numel() >= sf_need:
            try:
                fused_runner, fb_runner, config = _tuning()
                tuner.choose_one(
                    _TUNED_OP,
                    [fused_runner, fb_runner],
                    config,
                    [
                        x_q[:max_rows].contiguous(),
                        x_sf.reshape(-1)[:sf_need].contiguous(),
                        weight,
                        weight_scale,
                        alpha,
                        plan.scale.reshape(1),
                    ],
                    clamp=float(clamp),
                )
            except Exception:  # noqa: BLE001
                pass
        return None

    fail_key = (n_pad, k, _row_bucket(rows), float(clamp))
    sf_min = act_quant.padded_rows(rows) * act_quant.padded_scale_cols(k)
    if (
        rows > max_rows
        or x_sf.numel() < sf_min
        or not nlm.supported(n_pad, k, rows, tk)
        or fail_key in _FAILED
    ):
        return None

    capturing = torch.cuda.is_current_stream_capturing()
    try:
        fused_runner, fb_runner, config = _tuning()
        inputs = [x_q, x_sf, weight, weight_scale, alpha, plan.scale.reshape(1)]
        runner, tactic = tuner.choose_one(
            _TUNED_OP,
            [fused_runner, fb_runner],
            config,
            inputs,
            clamp=float(clamp),
        )
        if runner is fb_runner:
            return None
        tactic = nlm.default_tactic(n_pad, k, rows, tk) if tactic == -1 else tuple(tactic)
        if capturing and _key(n_pad, k, tactic, clamp, tk, x_q.device) not in _COMPILED:
            return None
        qd_u8, qs_u8 = act_quant.alloc_nvfp4(rows, n_pad, x_q.device)
        res = nvfp4_preq_relu2_quant(
            x_q,
            x_sf,
            weight,
            weight_scale,
            alpha,
            plan.scale.reshape(1),
            clamp,
            tactic=tactic,
            out_q=qd_u8,
            out_sf=qs_u8,
        )
        if res is None:
            return None
        return qd_u8, qs_u8
    except Exception as error:  # noqa: BLE001
        if capturing:
            raise
        _FAILED.add(fail_key)
        logger.warning(
            "SM107 Nvfp4PreQRelu2QuantKernel fallback to 2-kernel path "
            f"after {type(error).__name__}: {error}"
        )
        return None
