# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 projection at decode row counts with the activation quantization inside the kernel.

``y[m, n] = bf16(alpha * sum_k Q(x)[m, k] * W[n, k])`` for ``m < M <= tile_n`` BF16 rows
``x`` and an NVFP4 weight ``W`` (packed E2M1, one E4M3 scale per 16 values of K in the 128x4
swizzled layout). ``Q`` is ``fp4_quantize``'s arithmetic with the projection's global activation
scale, bit for bit, so the MMA reads the E2M1 codes and E4M3 scales today's separate quantize
kernel writes.

Swap-AB: the weight rows are the MMA's M (one 128-row tile per CTA) and the activation rows its N
(``tile_n`` = 8, 16 or 32; rows past M are zero), in block-scaled
``tcgen05.mma.kind::mxf4nvf4`` (M 128, K 64) with FP32 accumulation in tensor memory. K is split
over a cluster of ``ksplit`` CTAs; each finishes ``128 / ksplit`` rows of the tile: the other CTAs
send their partial sums of those rows into its shared memory (``st.async`` counted on its
barrier), and it adds the cluster's partials in rank order; ``alpha`` multiplies the sum and one
rounding to BF16 follows.

Warps: 0 streams the CTA's weight tiles and scales by TMA before ``griddepcontrol.wait`` (tiles past
the shared-memory ring are prefetched into L2 and copied as stages free up); 1 allocates tensor
memory and issues the MMAs; 2-7 read the projection's two scalars, zero the activation stages,
then after the dependency wait load the BF16 rows, quantize each 16-value block and store the E2M1
codes in the 128-byte swizzle the MMA reads and the E4M3 scales in the 128x4 scale atom; 4-7 then
drain the accumulator and store the output. Only ``x`` is read after the wait: the weights, their
scales, the activation scale and ``alpha`` must not be written by the kernel launched just before.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.cute_dsl_utils import gmem_ptr
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm.logger import logger

from ..dense.act_quant import padded_rows, padded_scale_cols
from ..rubin_tcgen05 import (
    _nvfp4_local_leaf,
    blockscaled_gemm,
    is_sm107,
    make_blockscaled_tiled_mma,
    nvfp4_gemm_fast,
    s2t_copy_arch,
    sm107_cute_dsl_fp4_enabled,
    tmem_alloc_cols,
    tmem_sf_cols,
)

ENABLE_PDL = get_env_enable_pdl()
TILE_M = 128  # weight rows per CTA (the MMA's M)
TILE_K = 256  # K per stage: one 128-byte row of E2M1 codes per weight or activation row
SF_VEC = 16
BLOCKS = TILE_K // SF_VEC  # scale blocks per stage
ROW_BYTES = TILE_K // 2
SFB_ROWS = 128  # the activation scales fill rows 0..tile_n-1 of one 128-row scale atom per stage
SF_STAGE_BYTES = SFB_ROWS * BLOCKS
THREADS = 256
QUANT_WARP0 = 2
EPI_WARP0 = 4
QUANT_THREADS = THREADS - 32 * QUANT_WARP0
EPI_THREADS = 128
TMEM_COLS = 64
SFA_COL = 32  # tensor-memory columns: accumulator 0..tile_n-1, then the two scale operands
SFB_COL = 48
TILE_NS = (8, 16, 32, 64)
KSPLITS = (1, 2, 4, 8)
MAX_STAGES = 12
DEFAULT_STAGES = 6  # the untuned ring of a single-wave split; deeper rings are AutoTuner candidates
LOAD_ROUND = 4  # activation blocks each quantizer thread has in flight at once


# ------------------------------------------------------------------------------------------------
# PTX helpers
# ------------------------------------------------------------------------------------------------


@dsl_user_op
def _quantize_block(
    w0, w1, w2, w3, w4, w5, w6, w7, sf_scale, rcp_sf_scale, rcp_six, *, loc=None, ip=None
):
    """NVFP4 codes of 16 BF16 values (eight bf16x2 words, element 0 in the low half), and scale.

    The arithmetic of ``cvt_warp_fp16_to_fp4`` (``fp4_quantize`` with E4M3 scales): the block's
    absolute maximum in BF16; ``sf = e4m3(sf_scale * (vmax * rcp(6)))``; the output scale
    ``rcp(f32(sf) * rcp(sf_scale))`` (0 when vmax is 0), both reciprocals ``rcp.approx.ftz``; each
    value times the output scale in FP32, rounded to E2M1 in pairs, element 0 in the low nibble.
    Returns (codes of elements 0..7, codes of elements 8..15, scale byte).
    """
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 3),
        [Int32(v).ir_value(loc=loc, ip=ip) for v in (w0, w1, w2, w3, w4, w5, w6, w7)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in (sf_scale, rcp_sf_scale, rcp_six)],
        "{\n\t"
        ".reg .b32 a0, a1, a2, a3, a4, a5, a6, a7, mx, vb, sfh;\n\t"
        ".reg .b16 ml, mh, zz, sfp, sl, sh;\n\t"
        ".reg .f32 vmax, t, sfv, sfb, os, l0, h0;\n\t"
        ".reg .pred pz;\n\t"
        ".reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;\n\t"
        "abs.bf16x2 a0, $3;\n\t"
        "abs.bf16x2 a1, $4;\n\t"
        "abs.bf16x2 a2, $5;\n\t"
        "abs.bf16x2 a3, $6;\n\t"
        "abs.bf16x2 a4, $7;\n\t"
        "abs.bf16x2 a5, $8;\n\t"
        "abs.bf16x2 a6, $9;\n\t"
        "abs.bf16x2 a7, $10;\n\t"
        "max.bf16x2 mx, a0, a1;\n\t"
        "max.bf16x2 mx, mx, a2;\n\t"
        "max.bf16x2 mx, mx, a3;\n\t"
        "max.bf16x2 mx, mx, a4;\n\t"
        "max.bf16x2 mx, mx, a5;\n\t"
        "max.bf16x2 mx, mx, a6;\n\t"
        "max.bf16x2 mx, mx, a7;\n\t"
        "mov.b32 {ml, mh}, mx;\n\t"
        "max.bf16 ml, ml, mh;\n\t"
        "mov.b16 zz, 0;\n\t"
        "mov.b32 vb, {zz, ml};\n\t"
        "mov.b32 vmax, vb;\n\t"
        "mul.rn.f32 t, vmax, $13;\n\t"
        "mul.rn.f32 sfv, $11, t;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 sfp, 0f00000000, sfv;\n\t"
        "cvt.rn.f16x2.e4m3x2 sfh, sfp;\n\t"
        "mov.b32 {sl, sh}, sfh;\n\t"
        "cvt.f32.f16 sfb, sl;\n\t"
        "mul.rn.f32 t, sfb, $12;\n\t"
        "rcp.approx.ftz.f32 os, t;\n\t"
        "setp.eq.f32 pz, vmax, 0f00000000;\n\t"
        "selp.f32 os, 0f00000000, os, pz;\n\t"
        + "".join(
            f"shl.b32 vb, ${3 + i}, 16;\n\t"
            "mov.b32 l0, vb;\n\t"
            f"and.b32 vb, ${3 + i}, 0xFFFF0000;\n\t"
            "mov.b32 h0, vb;\n\t"
            "mul.rn.f32 l0, l0, os;\n\t"
            "mul.rn.f32 h0, h0, os;\n\t"
            f"cvt.rn.satfinite.e2m1x2.f32 q{i}, h0, l0;\n\t"
            for i in range(8)
        )
        + "mov.b32 $0, {q0, q1, q2, q3};\n\t"
        "mov.b32 $1, {q4, q5, q6, q7};\n\t"
        "cvt.u32.u16 $2, sfp;\n\t"
        "and.b32 $2, $2, 0xFF;\n\t"
        "}\n",
        "=r,=r,=r,r,r,r,r,r,r,r,r,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(3))


def _rcp_approx_ftz(a):
    return cute.arch.inline_ptx(
        "rcp.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[a]
    )


def _ld_global_v4(addr):
    return cute.arch.inline_ptx(
        "ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32] * 4,
        read_only_args=[Int64(addr)],
    )


def _ld_global_f32(addr):
    return cute.arch.inline_ptx(
        "ld.global.nc.f32 {$w0}, [{$r0}];", write_only_types=[Float32], read_only_args=[Int64(addr)]
    )


def _st_shared_v2(addr, a, b):
    cute.arch.inline_ptx(
        "st.shared.v2.b32 [{$r0}], {{$r1}, {$r2}};",
        read_only_args=[Int32(addr), Int32(a), Int32(b)],
    )


def _st_shared_v4_zero(addr):
    cute.arch.inline_ptx(
        "st.shared.v4.b32 [{$r0}], {{$r1}, {$r1}, {$r1}, {$r1}};",
        read_only_args=[Int32(addr), Int32(0)],
    )


def _st_shared_v4(addr, a, b, c, d):
    cute.arch.inline_ptx(
        "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[Int32(addr), Int32(a), Int32(b), Int32(c), Int32(d)],
    )


def _st_shared_u8(addr, v):
    cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.u16.u32 t, {$r1}; st.shared.u8 [{$r0}], t; }",
        read_only_args=[Int32(addr), Int32(v)],
    )


def _st_global_v2(addr, a, b):
    cute.arch.inline_ptx(
        "st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};",
        read_only_args=[Int64(addr), Int32(a), Int32(b)],
    )


def _st_global_u8(addr, v):
    cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.u16.u32 t, {$r1}; st.global.u8 [{$r0}], t; }",
        read_only_args=[Int64(addr), Int32(v)],
    )


def _st_global_bf16(addr, v):
    cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.rn.bf16.f32 t, {$r1}; st.global.b16 [{$r0}], t; }",
        read_only_args=[Int64(addr), Float32(v)],
    )


def _st_global_table(addr, v, table):
    """``table[bf16(v)]``: the activation of the rounded value, from a 65536-entry table."""
    cute.arch.inline_ptx(
        "{ .reg .b16 h; .reg .b32 i; .reg .b64 p; cvt.rn.bf16.f32 h, {$r1}; cvt.u32.u16 i, h;"
        " mad.wide.u32 p, i, 2, {$r2}; ld.global.nc.b16 h, [p]; st.global.b16 [{$r0}], h; }",
        read_only_args=[Int64(addr), Float32(v), Int64(table)],
    )


def _mul_rn(a, b):
    return cute.arch.inline_ptx(
        "mul.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b]
    )


def _add_rn(a, b):
    return cute.arch.inline_ptx(
        "add.rn.f32 {$w0}, {$r0}, {$r1};", write_only_types=[Float32], read_only_args=[a, b]
    )


def _fence_proxy_async_smem():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


def _bar_sync(bar_id, n):
    """Named barrier ``bar_id`` over ``n`` threads (a compile-time count)."""
    cute.arch.inline_ptx(f"bar.sync {{$r0}}, {n};", read_only_args=[Int32(bar_id)])


def _prefetch_l2(addr, nbytes):
    cute.arch.inline_ptx(
        "cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};",
        read_only_args=[Int64(addr), Int32(nbytes)],
    )


def _mapa(addr, rank):
    return cute.arch.inline_ptx(
        "mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Int32],
        read_only_args=[Int32(addr), Int32(rank)],
    )


def _ld_shared_f32(addr):
    return cute.arch.inline_ptx(
        "ld.shared.f32 {$w0}, [{$r0}];", write_only_types=[Float32], read_only_args=[Int32(addr)]
    )


def _st_shared_v4_f32(addr, a, b, c, d):
    cute.arch.inline_ptx(
        "st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[Int32(addr), Float32(a), Float32(b), Float32(c), Float32(d)],
    )


def _st_async_v4(addr, a, b, c, d, bar):
    """Four FP32 values into a peer CTA's shared memory, counted on the peer's barrier ``bar``
    (both cluster addresses)."""
    cute.arch.inline_ptx(
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32"
        " [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}}, [{$r5}];",
        read_only_args=[Int32(addr), Float32(a), Float32(b), Float32(c), Float32(d), Int32(bar)],
    )


@dsl_user_op
def _try_wait_cluster(mbar, parity, *, loc=None, ip=None):
    """Try-wait on a local mbarrier completed by peer CTAs' st.async with cluster acquire scope."""
    done = Int32(
        llvm.inline_asm(
            T.i32(),
            [mbar.toint(loc=loc, ip=ip).ir_value(), Int32(parity).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p;\n\t"
            "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], $2;\n\t"
            "selp.u32 $0, 1, 0, p;\n\t}",
            "=r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )
    return done != 0


@dsl_user_op
def _fence_acquire_cluster(*, loc=None, ip=None):
    """Explicit cluster-scope shared-memory acquire fence after mailbox completion."""
    llvm.inline_asm(
        None,
        [],
        "fence.acquire.sync_restrict::shared::cluster.cluster;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ------------------------------------------------------------------------------------------------
# Kernel
# ------------------------------------------------------------------------------------------------


class Nvfp4LowMKernel:
    """One specialization: ``n_pad`` weight rows (a multiple of 128), K, ``tile_n``, ``ksplit``
    and the ring's stages."""

    def __init__(
        self,
        n_pad,
        k,
        tile_n,
        ksplit,
        stages,
        use_pdl,
        early_trigger,
        debug,
        act=False,
        prequant=False,
        tile_k=None,
    ):
        tk = tile_k_for(k) if tile_k is None else int(tile_k)
        if (
            n_pad % TILE_M
            or k % 64
            or tk not in (128, 256)
            or tile_n not in TILE_NS
            or ksplit not in KSPLITS
        ):
            raise ValueError(
                f"unsupported NVFP4 low-M shape {n_pad}x{k} tile {tile_n} split {ksplit} tk {tk}"
            )
        self.n_pad = n_pad
        self.k = k
        self.tile_n = tile_n
        self.tile_k = tk
        self.k_blocks = tk // SF_VEC
        self.k_row_bytes = tk // 2
        self.sf_stage_bytes = SFB_ROWS * self.k_blocks
        self.sm107 = is_sm107()
        self.tmem_cols = 128 if tile_n > 32 else 64
        self.sfa_col = 64 if tile_n > 32 else 32
        self.sfb_col = 80 if tile_n > 32 else 48
        self.ksplit = ksplit
        self.k_tiles = -(-k // tk)
        if ksplit > self.k_tiles:
            raise ValueError("every rank of the K split needs at least one K tile")
        self.base, self.extra = divmod(self.k_tiles, ksplit)
        self.max_local = self.base + (1 if self.extra else 0)
        self.stages = max(1, min(stages, self.max_local, MAX_STAGES))
        self.use_pdl = use_pdl
        self.early_trigger = early_trigger
        self.debug = debug
        # The output is an activation of the rounded projection, read from a table.
        self.act = act
        self.prequant = prequant
        self.cta_group = tcgen05.CtaGroup.ONE
        self.b_stage_bytes = tile_n * self.k_row_bytes

    def _setup(self):
        tiler = (TILE_M, self.tile_n, self.tile_k)
        self.tiled_mma = make_blockscaled_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            self.major,
            self.major,
            self.sf_dtype,
            SF_VEC,
            self.cta_group,
            (TILE_M, self.tile_n),
            sm107=self.sm107,
        )
        # The MMA warp sets fields of its TiledMma; the epilogue reads its own, unmodified copy.
        self.tiled_mma_epi = make_blockscaled_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            self.major,
            self.major,
            self.sf_dtype,
            SF_VEC,
            self.cta_group,
            (TILE_M, self.tile_n),
            sm107=self.sm107,
        )
        self.tiled_mma_sfb = make_blockscaled_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            self.major,
            self.major,
            self.sf_dtype,
            SF_VEC,
            self.cta_group,
            (TILE_M, SFB_ROWS),
            sm107=self.sm107,
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, tiler, self.ab_dtype, self.stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, tiler, self.ab_dtype, self.stages
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, tiler, SF_VEC, self.stages
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma_sfb, (TILE_M, SFB_ROWS, self.tile_k), SF_VEC, self.stages
        )
        sfa_tmem_layout = blockscaled_utils.make_tmem_layout_sfa(
            self.tiled_mma,
            tiler,
            SF_VEC,
            cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0)),
        )
        sfb_tmem_layout = blockscaled_utils.make_tmem_layout_sfb(
            self.tiled_mma,
            tiler,
            SF_VEC,
            cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0)),
        )
        sfa_cols = tmem_sf_cols(sfa_tmem_layout, self.sf_dtype)
        sfb_cols = tmem_sf_cols(sfb_tmem_layout, self.sf_dtype)
        acc_cols = 64 if self.tile_n > 32 else 32
        self.sfa_col = acc_cols
        self.sfb_col = acc_cols + sfa_cols
        total_cols = self.sfb_col + sfb_cols
        self.tmem_cols = tmem_alloc_cols(total_cols, sm107=self.sm107)

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        sfw_ptr: cute.Pointer,
        x_addr: Int64,
        y_addr: Int64,
        scale_addr: Int64,
        alpha_addr: Int64,
        dq_addr: Int64,
        ds_addr: Int64,
        table_addr: Int64,
        rows: Int32,
        x_stride: Int32,
        stream: cuda.CUstream,
    ):
        a = cute.make_tensor(
            w_ptr, cute.make_ordered_layout((self.n_pad, self.k, 1), order=(1, 0, 2))
        )
        self.ab_dtype = w_ptr.value_type
        self.sf_dtype = sfw_ptr.value_type
        self.major = cutlass.utils.LayoutEnum.from_tensor(a).mma_major_mode()
        sfa = cute.make_tensor(sfw_ptr, blockscaled_utils.tile_atom_to_shape_SF(a.shape, SF_VEC))
        self._setup()
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a,
            a_smem_layout,
            (TILE_M, self.tile_n, self.tile_k),
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            sfa,
            sfa_smem_layout,
            (TILE_M, self.tile_n, self.tile_k),
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        self.tma_bytes = cute.size_in_bytes(self.ab_dtype, a_smem_layout) + cute.size_in_bytes(
            self.sf_dtype, sfa_smem_layout
        )
        grid = [(self.n_pad // TILE_M) * self.ksplit, 1, 1]
        self.kernel(
            self.tiled_mma,
            self.tiled_mma_epi,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_sfa,
            tma_tensor_sfa,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            w_ptr.toint(),
            sfw_ptr.toint(),
            x_addr,
            y_addr,
            scale_addr,
            alpha_addr,
            dq_addr,
            ds_addr,
            table_addr,
            rows,
            x_stride,
        ).launch(
            grid=grid,
            block=[THREADS, 1, 1],
            cluster=(self.ksplit, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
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
        # Ranks below `extra` take one more K tile.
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
        # The peers' partial sums of the rows this rank finishes have all landed.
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
            # Peers write into this CTA's mailbox only after the cluster wait that pairs with this
            # (releasing) arrive, so the barrier's initialization is visible to them first.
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
            # The projection's scales do not depend on the previous kernel either: their loads
            # leave before the dependency wait, like the weights.
            alpha = _ld_global_f32(alpha_addr)
            if cutlass.const_expr(self.prequant):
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
            else:
                sf_scale = _ld_global_f32(scale_addr)
                self.quantize(
                    b_full,
                    empty,
                    sB.iterator.toint(),
                    sSFB.iterator.toint(),
                    tidx - QUANT_WARP0 * 32,
                    t0,
                    n_local,
                    x_addr,
                    sf_scale,
                    dq_addr,
                    ds_addr,
                    rows,
                    x_stride,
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
                )
        if cutlass.const_expr(ksplit > 1):
            if warp_idx < EPI_WARP0:
                cute.arch.cluster_wait()
        cute.arch.barrier()
        if warp_idx == 1:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)

    @cute.jit
    def load_weights(
        self,
        full,
        empty,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        sA: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        sSFA: cute.Tensor,
        tiled_mma: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        mt: Int32,
        t0: Int32,
        n_local: Int32,
        w_base: Int64,
        sfw_base: Int64,
    ):
        """Weights and scales do not depend on the previous kernel: the first ring's worth goes to
        shared memory and the rest of the CTA's slice into L2 before any wait."""
        thr_mma = tiled_mma.get_slice(0)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        gA = cute.local_tile(mA_mkl, (TILE_M, self.tile_k), (None, None, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA), 0, 3),
        )
        gSFA = cute.local_tile(mSFA_mkl, (TILE_M, self.tile_k), (None, None, None))
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa,
            0,
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gSFA), 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        Stages = self.stages
        first = cutlass.min(n_local, Int32(Stages))
        for i in cutlass.range(first, unroll=1):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full + i, self.tma_bytes)
            cute.copy(
                tma_atom_a, tAgA[(None, mt, t0 + i, 0)], tAsA[(None, i)], tma_bar_ptr=full + i
            )
            cute.copy(
                tma_atom_sfa, tAgSFA[(None, mt, t0 + i, 0)], tAsSFA[(None, i)], tma_bar_ptr=full + i
            )
        if n_local > Stages:
            # The tiles past the ring: one bulk prefetch per weight row and one for their scales.
            lane = cute.arch.lane_idx()
            row_bytes = Int64(self.k // 2)
            start = Int64(t0 + Stages) * self.k_row_bytes
            nbytes = cutlass.min(Int64(n_local - Stages) * self.k_row_bytes, row_bytes - start)
            for r in cutlass.range(lane, TILE_M, 32, unroll=1):
                _prefetch_l2(w_base + (Int64(mt) * TILE_M + r) * row_bytes + start, Int32(nbytes))
            if lane == 0:
                sf_row_block = Int64(TILE_M) * Int64(self.k // SF_VEC)
                sf_start = Int64(t0 + Stages) * (TILE_M * self.k_blocks)
                sf_bytes = cutlass.min(
                    Int64(n_local - Stages) * (TILE_M * self.k_blocks), sf_row_block - sf_start
                )
                _prefetch_l2(sfw_base + Int64(mt) * sf_row_block + sf_start, Int32(sf_bytes))
        if cutlass.const_expr(self.use_pdl and self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()
        for i in cutlass.range(Stages, n_local, unroll=1):
            s = i % Stages
            cute.arch.mbarrier_wait(empty + s, ((i // Stages) - 1) % 2)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.tma_bytes)
            cute.copy(
                tma_atom_a, tAgA[(None, mt, t0 + i, 0)], tAsA[(None, s)], tma_bar_ptr=full + s
            )
            cute.copy(
                tma_atom_sfa, tAgSFA[(None, mt, t0 + i, 0)], tAsSFA[(None, s)], tma_bar_ptr=full + s
            )

    @cute.jit
    def mma(
        self,
        full,
        empty,
        b_full,
        acc_full,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        sSFA: cute.Tensor,
        sSFB: cute.Tensor,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        n_local: Int32,
    ):
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, self.tile_n))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        cute.arch.alloc_tmem(self.tmem_cols, tmem_base_smem_ptr)
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.relinquish_tmem_alloc_permit()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)
        tiler = (TILE_M, self.tile_n, self.tile_k)
        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            tiler,
            SF_VEC,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            tiler,
            SF_VEC,
            cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.sfa_col, dtype=self.sf_dtype), tCtSFA_layout
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.sfb_col, dtype=self.sf_dtype), tCtSFB_layout
        )
        copy_sfa, tCsSFA_s2t, tCtSFA_s2t = s2t_copy_arch(
            sSFA, tCtSFA, self.cta_group, self.sf_dtype, sm107=self.sm107
        )
        copy_sfb, tCsSFB_s2t, tCtSFB_s2t = s2t_copy_arch(
            sSFB, tCtSFB, self.cta_group, self.sf_dtype, sm107=self.sm107
        )
        num_kphases = cute.size(tCrA, mode=[2])
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        Stages = self.stages
        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        for i in cutlass.range(n_local, unroll=1):
            s = i % Stages
            phase = (i // Stages) % 2
            cute.arch.mbarrier_wait(full + s, phase)
            cute.arch.mbarrier_wait(b_full + s, phase)
            cute.copy(copy_sfa, tCsSFA_s2t[(None, None, None, None, s)], tCtSFA_s2t)
            cute.copy(copy_sfb, tCsSFB_s2t[(None, None, None, None, s)], tCtSFB_s2t)
            for kp in cutlass.range(num_kphases, unroll_full=True):
                blockscaled_gemm(
                    tiled_mma,
                    tCtAcc,
                    tCrA[(None, None, kp, s)],
                    tCtSFA[(None, None, kp)],
                    tCrB[(None, None, kp, s)],
                    tCtSFB[(None, None, kp)],
                    sm107=self.sm107,
                )
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(empty + s, None, self.cta_group)
        with cute.arch.elect_one():
            tcgen05.commit(acc_full, None, self.cta_group)

    @cute.jit
    def quantize(
        self,
        b_full,
        empty,
        sb_base: Int32,
        sfb_base: Int32,
        qt: Int32,
        t0: Int32,
        n_local: Int32,
        x_addr: Int64,
        sf_scale: Float32,
        dq_addr: Int64,
        ds_addr: Int64,
        rows: Int32,
        x_stride: Int32,
    ):
        """Zero the activation ring stages, wait for x, then pipeline stage-by-stage quantization."""
        Stages = self.stages
        b_bytes = Stages * self.b_stage_bytes
        k_blocks = self.k_blocks
        if rows < self.tile_n or cutlass.const_expr(self.k % self.tile_k != 0):
            for off in cutlass.range(qt * 16, b_bytes, QUANT_THREADS * 16, unroll=1):
                _st_shared_v4_zero(sb_base + off)
        for off in cutlass.range(
            qt * 16, Stages * self.sf_stage_bytes, QUANT_THREADS * 16, unroll=1
        ):
            _st_shared_v4_zero(sfb_base + off)
        _bar_sync(1, QUANT_THREADS)
        rcp_sf_scale = _rcp_approx_ftz(sf_scale)
        rcp_six = _rcp_approx_ftz(Float32(6.0))
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        stage_total = rows * k_blocks
        stage_rounds = (self.tile_n * k_blocks + QUANT_THREADS - 1) // QUANT_THREADS
        vals = cute.make_rmem_tensor(cute.make_layout((stage_rounds, 8), stride=(8, 1)), Int32)
        for i in cutlass.range(n_local, unroll=1):
            s = i % Stages
            if i >= Stages:
                cute.arch.mbarrier_wait(empty + s, ((i // Stages) - 1) % 2)
            for r in cutlass.range_constexpr(stage_rounds):
                f = qt + r * QUANT_THREADS
                if f < stage_total:
                    m = f // k_blocks
                    jb = f % k_blocks
                    k0 = (t0 + i) * self.tile_k + jb * SF_VEC
                    if k0 < self.k:
                        src = x_addr + (Int64(m) * Int64(x_stride) + Int64(k0)) * 2
                        v0, v1, v2, v3 = _ld_global_v4(src)
                        v4, v5, v6, v7 = _ld_global_v4(src + 16)
                        vals[r, 0] = v0
                        vals[r, 1] = v1
                        vals[r, 2] = v2
                        vals[r, 3] = v3
                        vals[r, 4] = v4
                        vals[r, 5] = v5
                        vals[r, 6] = v6
                        vals[r, 7] = v7
            for r in cutlass.range_constexpr(stage_rounds):
                f = qt + r * QUANT_THREADS
                if f < stage_total:
                    m = f // k_blocks
                    jb = f % k_blocks
                    k0 = (t0 + i) * self.tile_k + jb * SF_VEC
                    if cutlass.const_expr(self.tile_k == 128):
                        chunk = (jb // 2) ^ ((m // 2) % 4)
                    else:
                        chunk = (jb // 2) ^ (m % 8)
                    dst = (
                        sb_base
                        + s * self.b_stage_bytes
                        + m * self.k_row_bytes
                        + chunk * 16
                        + (jb % 2) * 8
                    )
                    sf_dst = (
                        sfb_base
                        + s * self.sf_stage_bytes
                        + (jb // 4) * 512
                        + (m % 32) * 16
                        + (m // 32) * 4
                        + (jb % 4)
                    )
                    if k0 < self.k:
                        lo, hi, sf = _quantize_block(
                            vals[r, 0],
                            vals[r, 1],
                            vals[r, 2],
                            vals[r, 3],
                            vals[r, 4],
                            vals[r, 5],
                            vals[r, 6],
                            vals[r, 7],
                            sf_scale,
                            rcp_sf_scale,
                            rcp_six,
                        )
                        _st_shared_v2(dst, lo, hi)
                        _st_shared_u8(sf_dst, sf)
                        if cutlass.const_expr(self.debug):
                            _st_global_v2(
                                dq_addr + Int64(m) * (self.k // 2) + Int64(k0 // 2), lo, hi
                            )
                            _st_global_u8(
                                ds_addr + Int64(m) * (self.k // SF_VEC) + Int64(k0 // SF_VEC), sf
                            )
                    elif cutlass.const_expr(self.k % self.tile_k != 0):
                        _st_shared_v2(dst, Int32(0), Int32(0))
                        _st_shared_u8(sf_dst, Int32(0))
            _fence_proxy_async_smem()
            cute.arch.mbarrier_arrive(b_full + s)

    @cute.jit
    def load_prequant(
        self,
        b_full,
        empty,
        sb_base: Int32,
        sfb_base: Int32,
        qt: Int32,
        t0: Int32,
        n_local: Int32,
        xq_addr: Int64,
        xsf_addr: Int64,
        rows: Int32,
    ):
        """Load pre-quantized NVFP4 codes [rows, K/2] and 128x4-swizzled scales directly into SMEM."""
        Stages = self.stages
        b_bytes = Stages * self.b_stage_bytes
        if rows < self.tile_n:
            for off in cutlass.range(qt * 16, b_bytes, QUANT_THREADS * 16, unroll=1):
                _st_shared_v4_zero(sb_base + off)
            _bar_sync(1, QUANT_THREADS)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        chunks_per_row = self.k_row_bytes // 16
        sf_vecs = self.sf_stage_bytes // 16
        stage_chunks = rows * chunks_per_row
        stage_rounds = (self.tile_n * chunks_per_row + QUANT_THREADS - 1) // QUANT_THREADS
        vals = cute.make_rmem_tensor(cute.make_layout((stage_rounds, 4), stride=(4, 1)), Int32)
        row_bytes_total = Int64(self.k // 2)
        for i in cutlass.range(n_local, unroll=1):
            s = i % Stages
            if i >= Stages:
                cute.arch.mbarrier_wait(empty + s, ((i // Stages) - 1) % 2)
            t = t0 + i
            for r in cutlass.range_constexpr(stage_rounds):
                f = qt + r * QUANT_THREADS
                if f < stage_chunks:
                    m = f // chunks_per_row
                    c = f % chunks_per_row
                    src = (
                        xq_addr + Int64(m) * row_bytes_total + Int64(t * self.k_row_bytes + c * 16)
                    )
                    v0, v1, v2, v3 = _ld_global_v4(src)
                    vals[r, 0] = v0
                    vals[r, 1] = v1
                    vals[r, 2] = v2
                    vals[r, 3] = v3
            sf0 = Int32(0)
            sf1 = Int32(0)
            sf2 = Int32(0)
            sf3 = Int32(0)
            if qt < sf_vecs:
                sf0, sf1, sf2, sf3 = _ld_global_v4(
                    xsf_addr + Int64(t * self.sf_stage_bytes + qt * 16)
                )
            for r in cutlass.range_constexpr(stage_rounds):
                f = qt + r * QUANT_THREADS
                if f < stage_chunks:
                    m = f // chunks_per_row
                    c = f % chunks_per_row
                    if cutlass.const_expr(self.tile_k == 128):
                        swiz_c = c ^ ((m // 2) % 4)
                    else:
                        swiz_c = c ^ (m % 8)
                    dst = sb_base + s * self.b_stage_bytes + m * self.k_row_bytes + swiz_c * 16
                    _st_shared_v4(dst, vals[r, 0], vals[r, 1], vals[r, 2], vals[r, 3])
            if qt < sf_vecs:
                _st_shared_v4(sfb_base + s * self.sf_stage_bytes + qt * 16, sf0, sf1, sf2, sf3)
            _fence_proxy_async_smem()
            cute.arch.mbarrier_arrive(b_full + s)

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
    ):
        """The accumulator, one weight row per thread, stored scaled. With a K split, rank ``r``
        finishes rows ``[r R, r R + R)`` (``R = 128 / ksplit``): every other rank sends its partial
        sums of those rows into ``r``'s mailbox (one slot per sender rank), ``r`` puts its own in
        its slot, and ``r``'s epilogue threads add the slots in rank order, times alpha, one BF16
        rounding."""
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
        cute.arch.mbarrier_wait(acc_full, 0)
        cute.copy(tiled_copy_t2r, thr_copy_t2r.partition_S(tAcc)[(None, None, None, 0, 0)], rAcc)
        cute.arch.fence_view_async_tmem_load()
        col = Int64(mt * TILE_M + row)
        if cutlass.const_expr(self.ksplit == 1):
            for j in cutlass.range_constexpr(self.tile_n):
                if j < rows:
                    self._store(
                        y_addr + (Int64(j) * self.n_pad + col) * 2,
                        _mul_rn(rAcc[j], alpha),
                        table_addr,
                    )
        else:
            # Every mailbox's barrier is initialized (paired with the arrive after the inits).
            cute.arch.cluster_wait()
            owner = row // share
            # Slot (sender rank p, row i of the owner's share): tile_n partial sums.
            slot = mail_base + (rank * share + row % share) * (self.tile_n * 4)
            if owner != rank:
                dst = _mapa(slot, owner)
                bar = _mapa(mail.toint(), owner)
                for j in cutlass.range_constexpr(0, self.tile_n, 4):
                    _st_async_v4(dst + j * 4, rAcc[j], rAcc[j + 1], rAcc[j + 2], rAcc[j + 3], bar)
            else:
                for j in cutlass.range_constexpr(0, self.tile_n, 4):
                    _st_shared_v4_f32(slot + j * 4, rAcc[j], rAcc[j + 1], rAcc[j + 2], rAcc[j + 3])
            # This rank's own partials are in its slot, the peers' have landed.
            _bar_sync(2, EPI_THREADS)
            while not _try_wait_cluster(mail, 0):
                pass
            _fence_acquire_cluster()
            rank_stride = share * self.tile_n * 4
            for idx in cutlass.range(epi_tid, rows * share, EPI_THREADS, unroll=1):
                j = idx // share
                i = idx % share
                offset = mail_base + (i * self.tile_n + j) * 4
                total = _ld_shared_f32(offset)
                for p in cutlass.range_constexpr(1, self.ksplit):
                    total = _add_rn(total, _ld_shared_f32(offset + p * rank_stride))
                self._store(
                    y_addr + (Int64(j) * self.n_pad + Int64(mt * TILE_M + rank * share + i)) * 2,
                    _mul_rn(total, alpha),
                    table_addr,
                )

    @cute.jit
    def _store(self, addr: Int64, value: Float32, table_addr: Int64):
        """BF16 of the scaled sum, or its activation from the table."""
        if cutlass.const_expr(self.act):
            _st_global_table(addr, value, table_addr)
        else:
            _st_global_bf16(addr, value)


Nvfp4LowMKernel.kernel.set_name_prefix(
    Nvfp4LowMKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ------------------------------------------------------------------------------------------------
# Host side
# ------------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _num_sms():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


@functools.lru_cache(maxsize=None)
def _smem_per_block():
    return int(
        torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
    )


@functools.lru_cache(maxsize=None)
def _smem_per_sm():
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return int(getattr(props, "shared_memory_per_multiprocessor", _smem_per_block()))


@functools.lru_cache(maxsize=None)
def _tmem_cols_per_sm():
    return 576 if is_sm107() else 512


#: Shared memory one CTA may take, what one SM holds, and the CTAs an SM can hold at most (threads
#: and tensor-memory columns); every resident CTA also reserves 1 KB of the SM's shared memory.
SMEM_PER_CTA = 227 << 10
SMEM_PER_SM = 228 << 10
MAX_CTAS_PER_SM = 8


def tile_k_for(k: int) -> int:
    return 128 if (k % TILE_K != 0 and k % 128 == 0) else TILE_K


def _smem_bytes(tile_n, local, stages, ksplit=2, tile_k=TILE_K):
    """Shared memory of one CTA: the barriers (padded to the weight ring's 1 KB alignment), the
    staged weight/scale/activation ring, and the cluster reduction partials (when ksplit > 1)."""
    row_bytes = tile_k // 2
    blocks = tile_k // SF_VEC
    sf_stage = SFB_ROWS * blocks
    stage_bytes = TILE_M * row_bytes + TILE_M * blocks + tile_n * row_bytes + sf_stage
    part_bytes = tile_n * TILE_M * 4 if ksplit > 1 else 16
    return 1024 + stages * stage_bytes + part_bytes


def _fits(tile_n, local, stages, ksplit=2, tile_k=TILE_K):
    return _smem_bytes(tile_n, local, stages, ksplit, tile_k) <= (_smem_per_block() - 1024)


def _ctas_per_sm(tile_n, local, stages, ksplit=2, tile_k=TILE_K):
    tmem_cap = _tmem_cols_per_sm() // (128 if tile_n > 32 else 64)
    return min(
        MAX_CTAS_PER_SM,
        tmem_cap,
        _smem_per_sm() // (_smem_bytes(tile_n, local, stages, ksplit, tile_k) + 1024),
    )


def _local_tiles(k, ksplit, tile_k=None):
    """The most K tiles one rank of the split takes."""
    tk = tile_k_for(k) if tile_k is None else int(tile_k)
    k_tiles = -(-k // tk)
    return -(-k_tiles // ksplit)


def _deepest(tile_n, local, ksplit=2, tile_k=TILE_K):
    """The deepest weight ring of a CTA with ``local`` K tiles that fits its shared memory (0:
    none)."""
    return next(
        (
            s
            for s in range(min(local, MAX_STAGES), 0, -1)
            if _fits(tile_n, local, s, ksplit, tile_k)
        ),
        0,
    )


def supported(n_pad, k, rows, tile_k=None):
    """Whole weight tiles, K in steps of 64, at most 64 rows, and a K split whose activation stages
    fit one CTA's shared memory."""
    if n_pad <= 0 or k <= 0 or n_pad % TILE_M or k % 64 or not 1 <= rows <= TILE_NS[-1]:
        return False
    tk = tile_k_for(k) if tile_k is None else int(tile_k)
    tile_n = next(t for t in TILE_NS if t >= rows)
    k_tiles = -(-k // tk)
    widest = max(s for s in KSPLITS if s <= k_tiles)
    return _fits(tile_n, _local_tiles(k, widest, tk), 1, widest, tk)


def default_tactic(n_pad, k, rows, tile_k=None, *, max_ctas=0):
    """(tile_n, ksplit, stages) before tuning: the smallest activation tile that holds the rows; a
    short K stays on one CTA per weight tile (the cluster reduction would cost more than it
    spreads); otherwise the K split whose CTAs all fit in one wave with a ring of up to
    DEFAULT_STAGES, preferring every stage of a CTA resident in shared memory, then more CTAs. When
    no K split fits one wave: the fewest waves, each CTA's K tiles plus a fixed cost of a few tiles
    per wave, then the deeper ring; a ring of one stage only when no deeper one fits."""
    tk = tile_k_for(k) if tile_k is None else int(tile_k)
    tile_n = next(t for t in TILE_NS if t >= rows)
    m_tiles = n_pad // TILE_M
    k_tiles = -(-k // tk)
    if k_tiles <= 4:
        return tile_n, 1, k_tiles
    best = None
    for ksplit in KSPLITS:
        if ksplit > k_tiles:
            continue
        if max_ctas > 0 and ksplit > 1 and m_tiles * ksplit > max_ctas:
            continue
        local = _local_tiles(k, ksplit, tk)
        stages = min(_deepest(tile_n, local, ksplit, tk), DEFAULT_STAGES)
        ctas = m_tiles * ksplit
        if stages == 0 or ctas > _ctas_per_sm(tile_n, local, stages, ksplit, tk) * _num_sms():
            continue
        key = (stages == local, ctas)
        if best is None or key > best[0]:
            best = (key, (tile_n, ksplit, stages))
    for rings in ((DEFAULT_STAGES, 3, 2), (1,)):
        if best is not None:
            return best[1]
        for ksplit in KSPLITS:
            if ksplit > k_tiles:
                continue
            if max_ctas > 0 and ksplit > 1 and m_tiles * ksplit > max_ctas:
                continue
            local = _local_tiles(k, ksplit, tk)
            for stages in dict.fromkeys(min(s, local) for s in rings):
                if not _fits(tile_n, local, stages, ksplit, tk):
                    continue
                slots = _ctas_per_sm(tile_n, local, stages, ksplit, tk) * _num_sms()
                waves = -(-(m_tiles * ksplit) // slots)
                key = (-waves * (local + 4), stages)
                if best is None or key > best[0]:
                    best = (key, (tile_n, ksplit, stages))
    return best[1]


def candidate_tactics(n_pad, k, rows, max_ctas=0, tile_k=None):
    """The tactics the AutoTuner times: the heuristic's, then every K split with rings of three
    and six stages and the deepest ring that fits a CTA's shared memory."""
    tk = tile_k_for(k) if tile_k is None else int(tile_k)
    tile_n = next(t for t in TILE_NS if t >= rows)
    m_tiles = n_pad // TILE_M
    k_tiles = -(-k // tk)
    out = {}
    d_t = default_tactic(n_pad, k, rows, tk, max_ctas=max_ctas)
    if max_ctas <= 0 or m_tiles * d_t[1] <= max_ctas or d_t[1] == 1:
        out[d_t] = None
    for ksplit in KSPLITS:
        if ksplit > k_tiles:
            continue
        if max_ctas > 0 and ksplit > 1 and m_tiles * ksplit > max_ctas:
            continue
        local = _local_tiles(k, ksplit, tk)
        for stages in (
            min(2, local),
            min(3, local),
            min(4, local),
            min(6, local),
            _deepest(tile_n, local, ksplit, tk),
        ):
            if stages and _fits(tile_n, local, stages, ksplit, tk):
                out[(tile_n, ksplit, stages)] = None
    return list(out) if out else [d_t]


_COMPILED = {}


def _key(n_pad, k, tactic, debug, act=False, prequant=False, tile_k=None, device=None):
    tk = tile_k_for(k) if tile_k is None else int(tile_k)
    dev_idx = (
        torch.cuda.current_device()
        if device is None
        else (device.index if device.index is not None else torch.cuda.current_device())
    )
    return (
        dev_idx,
        torch.cuda.get_device_capability(0),
        n_pad,
        k,
        tk,
        *tactic,
        ENABLE_PDL,
        debug,
        act,
        prequant,
    )


_ACT_TABLES = {}


def activation_table(fn, name, device):
    """``fn`` of every BF16 value, indexed by its bit pattern (int16 [65536]): an elementwise
    activation the epilogue applies exactly as ``fn`` does. ``name`` identifies ``fn``."""
    key = (name, device)
    if key not in _ACT_TABLES:
        bits = torch.arange(1 << 16, dtype=torch.int32, device=device).to(torch.int16)
        table = fn(bits.view(torch.bfloat16))
        assert table.dtype == torch.bfloat16 and table.shape == bits.shape
        _ACT_TABLES[key] = table.contiguous().view(torch.int16)
    return _ACT_TABLES[key]


def nvfp4_low_m(
    x,
    weight,
    weight_scale,
    inverse_input_scale,
    alpha,
    *,
    tactic=None,
    debug=None,
    act_table=None,
    tile_k=None,
):
    """``bf16(alpha * (fp4_quantize(x) @ weight.T))`` for BF16 ``x`` [M <= 32, K]: [M, N_pad].

    ``weight`` [N_pad, K/2] uint8 (E2M1 pairs, element 0 in the low nibble), ``weight_scale``
    the weight's 128x4-swizzled E4M3 bytes, ``inverse_input_scale`` and ``alpha`` one-element FP32
    tensors. ``debug``: (codes [M, K/2] uint8, scales [M, K/16] uint8) tensors that receive the
    kernel's quantized activation in the linear layout. ``act_table``: an ``activation_table``; the
    output is then that activation of the BF16 projection.
    """
    assert x.ndim == 2 and x.is_cuda and x.dtype == torch.bfloat16
    rows, k = x.shape
    n_pad = weight.shape[0]
    tk = tile_k_for(k) if tile_k is None else int(tile_k)
    assert x.stride(1) == 1 and x.stride(0) >= 0 and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0
    validate_weight_and_scales(
        weight, weight_scale, alpha, x.device, k, inverse_input_scale=inverse_input_scale
    )
    validate_act_table(act_table, x.device)
    assert supported(n_pad, k, rows, tk)
    tactic = tuple(tactic) if tactic is not None else default_tactic(n_pad, k, rows, tk)
    tile_n, ksplit, stages = tactic
    assert rows <= tile_n
    local = _local_tiles(k, ksplit, tk)
    if not _fits(tile_n, local, max(1, min(stages, local, MAX_STAGES)), ksplit, tk):
        raise ValueError("the NVFP4 low-M tactic needs more shared memory than a CTA has")
    with torch.cuda.device(x.device):
        return _nvfp4_low_m_on_device(
            x,
            weight,
            weight_scale,
            inverse_input_scale,
            alpha,
            n_pad,
            k,
            rows,
            tk,
            tactic,
            debug,
            act_table,
        )


def _nvfp4_low_m_on_device(
    x,
    weight,
    weight_scale,
    inverse_input_scale,
    alpha,
    n_pad,
    k,
    rows,
    tk,
    tactic,
    debug,
    act_table,
):
    tile_n, ksplit, stages = tactic
    use_pdl = ENABLE_PDL
    key = _key(n_pad, k, tactic, debug is not None, act_table is not None, False, tk, x.device)
    out = torch.empty((rows, n_pad), dtype=torch.bfloat16, device=x.device)
    dq, ds = debug if debug is not None else (out, out)
    table = act_table if act_table is not None else out
    args = (
        gmem_ptr(weight, cutlass.Float4E2M1FN, 32),
        gmem_ptr(weight_scale, cutlass.Float8E4M3FN, 16),
        Int64(x.data_ptr()),
        Int64(out.data_ptr()),
        Int64(inverse_input_scale.data_ptr()),
        Int64(alpha.data_ptr()),
        Int64(dq.data_ptr()),
        Int64(ds.data_ptr()),
        Int64(table.data_ptr()),
        Int32(rows),
        Int32(x.stride(0)),
        cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("compile the NVFP4 low-M projection before CUDA graph capture")
        kernel = Nvfp4LowMKernel(
            n_pad,
            k,
            tile_n,
            ksplit,
            stages,
            use_pdl,
            True,
            debug is not None,
            act_table is not None,
            False,
            tile_k=tk,
        )
        fn = cute.compile(kernel, *args)
        _COMPILED[key] = fn
    fn(*args)
    return out


def nvfp4_preq_low_m(
    x_q,
    x_sf,
    weight,
    weight_scale,
    alpha,
    *,
    tactic=None,
    act_table=None,
    tile_k=None,
):
    """``bf16(alpha * (x_q @ weight.T))`` for pre-quantized NVFP4 ``x_q`` [M <= 64, K/2] and
    128x4-swizzled E4M3 ``x_sf`` (from ``act_quant`` / ``fp4_quantize``): [M, N_pad]."""
    assert x_q.ndim == 2 and x_q.is_cuda and x_q.dtype == torch.uint8
    rows = x_q.shape[0]
    k = x_q.shape[1] * 2
    n_pad = weight.shape[0]
    tk = tile_k_for(k) if tile_k is None else int(tile_k)
    validate_weight_and_scales(weight, weight_scale, alpha, x_q.device, k)
    validate_act_table(act_table, x_q.device)
    assert k % tk == 0 and x_q.is_contiguous() and x_sf.is_contiguous()
    assert (
        x_sf.is_cuda
        and x_sf.device == x_q.device
        and x_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
        and x_sf.numel() >= padded_rows(rows) * padded_scale_cols(k)
    ), "x_sf is smaller than the required 128x4 swizzled scale buffer"
    assert x_q.data_ptr() % 16 == 0 and x_sf.data_ptr() % 16 == 0 and supported(n_pad, k, rows, tk)
    tactic = tuple(tactic) if tactic is not None else default_tactic(n_pad, k, rows, tk)
    tile_n, ksplit, stages = tactic
    assert rows <= tile_n
    local = _local_tiles(k, ksplit, tk)
    if not _fits(tile_n, local, max(1, min(stages, local, MAX_STAGES)), ksplit, tk):
        raise ValueError("the NVFP4 prequant low-M tactic needs more shared memory than a CTA has")
    with torch.cuda.device(x_q.device):
        return _nvfp4_preq_low_m_on_device(
            x_q, x_sf, weight, weight_scale, alpha, n_pad, k, rows, tk, tactic, act_table
        )


def _nvfp4_preq_low_m_on_device(
    x_q, x_sf, weight, weight_scale, alpha, n_pad, k, rows, tk, tactic, act_table
):
    tile_n, ksplit, stages = tactic
    use_pdl = ENABLE_PDL
    key = _key(n_pad, k, tactic, False, act_table is not None, True, tk, x_q.device)
    out = torch.empty((rows, n_pad), dtype=torch.bfloat16, device=x_q.device)
    table = act_table if act_table is not None else out
    args = (
        gmem_ptr(weight, cutlass.Float4E2M1FN, 32),
        gmem_ptr(weight_scale, cutlass.Float8E4M3FN, 16),
        Int64(x_q.data_ptr()),
        Int64(out.data_ptr()),
        Int64(alpha.data_ptr()),
        Int64(alpha.data_ptr()),
        Int64(x_sf.data_ptr()),
        Int64(out.data_ptr()),
        Int64(table.data_ptr()),
        Int32(rows),
        Int32(k),
        cuda.CUstream(torch.cuda.current_stream(x_q.device).cuda_stream),
    )
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "compile the NVFP4 prequant low-M projection before CUDA graph capture"
            )
        kernel = Nvfp4LowMKernel(
            n_pad,
            k,
            tile_n,
            ksplit,
            stages,
            use_pdl,
            True,
            False,
            act_table is not None,
            True,
            tile_k=tk,
        )
        fn = cute.compile(kernel, *args)
        _COMPILED[key] = fn
    fn(*args)
    return out


# ------------------------------------------------------------------------------------------------
# Tactic choice by the AutoTuner
# ------------------------------------------------------------------------------------------------

#: The most rows the inline-quant projections run here; past it prequant or separate GEMM runs.
MAX_ROWS = 32
#: The most rows the pre-quantized low-M projection runs here (M=33..64 is gated strictly to
#: non-overlapped large-K dense_dn K>=16384, 1.35-1.38x vs cuBLASLt with zero dual-stream contention).
MAX_PREQ_ROWS = 64
#: Cap CTAs for rows > 16 so dual-stream MoE kernels on moe_stream are never starved.
_HIGH_M_MAX_CTAS = 112
_TUNED_OP = "trtllm::shortcut_nvfp4_low_m"
_TUNED_PREQ_OP = "trtllm::shortcut_nvfp4_preq_low_m"
_TUNED_PREQ_ACT_OP = "trtllm::shortcut_nvfp4_preq_act_low_m"
_ROW_BUCKETS = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32)
_PREQ_ROW_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
_PREQ_ACT_ROW_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16)


def _row_bucket(rows):
    return rows if rows <= 8 else next((b for b in _ROW_BUCKETS if b >= rows), -1)


def _preq_row_bucket(rows):
    return next((b for b in _PREQ_ROW_BUCKETS if b >= rows), -1)


def _preq_act_row_bucket(rows):
    return next((b for b in _PREQ_ACT_ROW_BUCKETS if b >= rows), -1)


def _dual_stream_max_ctas(rows: int) -> int:
    """Return the CTA cap for M=17..32 so concurrent MoE kernels keep SM headroom."""
    return int(_num_sms() * 0.75) if 16 < rows <= 32 else 0


def _apply_act_lut(out: torch.Tensor, act_table: torch.Tensor) -> torch.Tensor:
    idx = out.view(torch.int16).to(torch.int32) & 0xFFFF
    return act_table[idx].view(torch.bfloat16)


def _fallback_nvfp4_gemm(
    act_fp4: torch.Tensor,
    weight: torch.Tensor,
    act_sf: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    output_dtype: torch.dtype,
    *,
    use_fi_gemm: bool = True,
    enable_pdl: bool | None = None,
    do_preparation: bool = False,
) -> torch.Tensor:
    """Run the actual fallback backend without nested collective AutoTuner dispatch."""
    if not use_fi_gemm:
        return _nvfp4_local_leaf(act_fp4, weight, act_sf, weight_scale, alpha, output_dtype)
    if not is_sm107(act_fp4.device):
        from ...ops.gemm.nvfp4_fi_gemm import nvfp4_fi_gemm, nvfp4_fi_gemm_supported

        if nvfp4_fi_gemm_supported(act_fp4, weight, act_sf, weight_scale, output_dtype):
            return nvfp4_fi_gemm(
                act_fp4,
                weight,
                act_sf,
                weight_scale,
                alpha,
                output_dtype,
                enable_pdl=enable_pdl,
            )
    return nvfp4_gemm_fast(
        act_fp4,
        weight,
        act_sf,
        weight_scale,
        alpha,
        output_dtype,
        do_preparation=do_preparation,
        allow_catalog_autotune=False,
    )


@functools.lru_cache(maxsize=None)
def _tuning(
    use_fi_gemm: bool = True,
    enable_pdl: bool | None = None,
    has_act: bool = False,
    logical_out: int | None = None,
):
    from tensorrt_llm._torch.autotuner import (
        DistributedTuningStrategy,
        DynamicTensorSpec,
        TunableRunner,
        TuningConfig,
    )

    class Nvfp4LowMRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_nvfp4_low_m", has_act, logical_out)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            x, weight = inputs[0], inputs[1]
            cap = _dual_stream_max_ctas(x.shape[0])
            return candidate_tactics(weight.shape[0], x.shape[1], x.shape[0], max_ctas=cap)

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x, weight, weight_scale, inverse_input_scale, alpha = inputs[:5]
            act_table = inputs[5] if has_act else None
            resolved = (
                default_tactic(
                    weight.shape[0],
                    x.shape[1],
                    x.shape[0],
                    max_ctas=_dual_stream_max_ctas(x.shape[0]),
                )
                if tactic == -1
                else tactic
            )
            return nvfp4_low_m(
                x,
                weight,
                weight_scale,
                inverse_input_scale,
                alpha,
                tactic=resolved,
                act_table=act_table,
            )

    class SeparateFp4Runner(TunableRunner):
        def unique_id(self):
            return ("shortcut_nvfp4_separate", use_fi_gemm, enable_pdl, has_act, logical_out)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import (
                fp4_quantize,
            )

            x, weight, weight_scale, inverse_input_scale, alpha = inputs[:5]
            packed, scales = fp4_quantize(x.contiguous(), inverse_input_scale.reshape(1), 16)
            out = _fallback_nvfp4_gemm(
                packed,
                weight,
                scales,
                weight_scale,
                alpha,
                x.dtype,
                use_fi_gemm=use_fi_gemm,
                enable_pdl=enable_pdl,
                do_preparation=do_preparation,
            )
            if has_act:
                if logical_out is not None and logical_out < out.shape[1]:
                    out = out[:, :logical_out]
                out = _apply_act_lut(out, inputs[5])
            return out

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0,
                dim_idx=0,
                gen_tuning_buckets=_ROW_BUCKETS,
                map_to_tuning_buckets=_row_bucket,
            ),
        ),
        # Time the kernels as the decode CUDA graphs replay them, the weights cold in L2.
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        # Each rank holds its own weight shard and tunes it alone.
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    return Nvfp4LowMRunner(), SeparateFp4Runner(), config


#: (N_pad, K, row bucket, activation) of the calls whose compile or launch failed once: today's
#: path serves them from then on.
_FAILED = set()


def tuned_nvfp4_low_m(
    x,
    weight,
    weight_scale,
    inverse_input_scale,
    alpha,
    act_table=None,
    *,
    out_features=None,
    enable_pdl=None,
    use_fi_gemm=True,
):
    """:func:`nvfp4_low_m` with the AutoTuner's tactic for the shape and row bucket, or None for
    calls it does not take: more than ``MAX_ROWS`` rows, an unsupported shape, a CUDA graph
    capture that would need a kernel not compiled yet, or a shape and row bucket whose compile or
    launch failed before (logged once)."""
    from tensorrt_llm._torch.autotuner import AutoTuner

    rows, k = x.shape
    n_pad = weight.shape[0]
    act = act_table is not None
    logical_out = (
        out_features if (act and out_features is not None and 0 < out_features < n_pad) else None
    )
    validate_weight_and_scales(
        weight, weight_scale, alpha, x.device, k, inverse_input_scale=inverse_input_scale
    )
    validate_act_table(act_table, x.device)
    override = not use_fi_gemm or enable_pdl is not None
    if override and is_sm107(x.device):
        return None
    op_name = _TUNED_OP
    if act:
        op_name = f"{op_name}:act:{logical_out if logical_out is not None else n_pad}"
    if not use_fi_gemm:
        op_name = f"{op_name}:cublas"
    tuner = AutoTuner.get()
    if (
        rows > MAX_ROWS
        and tuner.is_tuning_mode
        and not tuner.skip_dynamic_tuning_buckets
        and not act
        and supported(n_pad, k, MAX_ROWS)
    ):
        try:
            low_m_runner, sep_runner, config = _tuning(use_fi_gemm, enable_pdl, False, None)
            tuner.choose_one(
                op_name,
                [low_m_runner, sep_runner],
                config,
                [x[:MAX_ROWS].contiguous(), weight, weight_scale, inverse_input_scale, alpha],
            )
        except Exception:  # noqa: BLE001
            pass
        return None
    if (
        not override
        and sm107_cute_dsl_fp4_enabled(x.device)
        and not act
        and (rows > 24 or n_pad > 8192 or k > 8192 or (rows > 16 and k > 2048))
    ):
        return None
    failure = (n_pad, k, _row_bucket(rows), act)
    if rows > MAX_ROWS or not supported(n_pad, k, rows) or failure in _FAILED:
        return None
    with torch.cuda.device(x.device):
        capturing = torch.cuda.is_current_stream_capturing()
    try:
        low_m_runner, sep_runner, config = _tuning(use_fi_gemm, enable_pdl, act, logical_out)
        inputs = [x, weight, weight_scale, inverse_input_scale, alpha]
        if act:
            inputs.append(act_table)
        runner, tactic = AutoTuner.get().choose_one(
            op_name, [low_m_runner, sep_runner], config, inputs
        )
        if runner is sep_runner:
            return None
        tactic = (
            default_tactic(n_pad, k, rows, max_ctas=_dual_stream_max_ctas(rows))
            if tactic == -1
            else tuple(tactic)
        )
        if (
            capturing
            and _key(n_pad, k, tactic, False, act, False, tile_k_for(k), x.device) not in _COMPILED
        ):
            return None
        return nvfp4_low_m(
            x, weight, weight_scale, inverse_input_scale, alpha, tactic=tactic, act_table=act_table
        )
    except Exception as error:  # noqa: BLE001 (any compile or launch failure: today's path)
        if capturing:
            raise
        _FAILED.add(failure)
        logger.warning(
            "Nemotron Shortcut decode-row NVFP4 projection: today's quantize + GEMM path serves "
            f"this shape and row bucket from now on, after {type(error).__name__}: {error}"
        )
        return None


@functools.lru_cache(maxsize=None)
def _preq_tuning(
    use_fi_gemm: bool = True,
    enable_pdl: bool | None = None,
    has_act: bool = False,
    logical_out: int | None = None,
):
    from tensorrt_llm._torch.autotuner import (
        DistributedTuningStrategy,
        DynamicTensorSpec,
        TunableRunner,
        TuningConfig,
    )

    class Nvfp4PreQRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_nvfp4_preq_low_m", has_act, logical_out)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            x_q, _, weight = inputs[0], inputs[1], inputs[2]
            rows, k = x_q.shape[0], x_q.shape[1] * 2
            # Non-overlapped large-K dense_dn (K>=16384) gets full ksplit; M=17..32 caps CTAs for dual-stream.
            cap = _dual_stream_max_ctas(rows)
            return candidate_tactics(weight.shape[0], k, rows, max_ctas=cap)

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x_q, x_sf, weight, weight_scale, alpha = inputs[:5]
            act_table = inputs[5] if has_act else None
            resolved = (
                default_tactic(
                    weight.shape[0],
                    x_q.shape[1] * 2,
                    x_q.shape[0],
                    max_ctas=_dual_stream_max_ctas(x_q.shape[0]),
                )
                if tactic == -1
                else tactic
            )
            return nvfp4_preq_low_m(
                x_q,
                x_sf,
                weight,
                weight_scale,
                alpha,
                tactic=resolved,
                act_table=act_table,
            )

    class CublasPreQRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_nvfp4_preq_cublas", use_fi_gemm, enable_pdl, has_act, logical_out)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [0]

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x_q, x_sf, weight, weight_scale, alpha = inputs[:5]
            k = x_q.shape[1] * 2
            sf_need = 128 * (-(-(k // SF_VEC) // 4) * 4)
            out = _fallback_nvfp4_gemm(
                x_q,
                weight,
                x_sf.reshape(-1)[:sf_need],
                weight_scale,
                alpha,
                torch.bfloat16,
                use_fi_gemm=use_fi_gemm,
                enable_pdl=enable_pdl,
                do_preparation=do_preparation,
            )
            if has_act:
                if logical_out is not None and logical_out < out.shape[1]:
                    out = out[:, :logical_out]
                out = _apply_act_lut(out, inputs[5])
            return out

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0,
                dim_idx=0,
                gen_tuning_buckets=_PREQ_ROW_BUCKETS,
                map_to_tuning_buckets=_preq_row_bucket,
            ),
        ),
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    return Nvfp4PreQRunner(), CublasPreQRunner(), config


@functools.lru_cache(maxsize=None)
def _preq_act_tuning():
    from tensorrt_llm._torch.autotuner import (
        DistributedTuningStrategy,
        DynamicTensorSpec,
        TunableRunner,
        TuningConfig,
    )

    class Nvfp4PreQActRunner(TunableRunner):
        def unique_id(self):
            return ("shortcut_nvfp4_preq_act_low_m",)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            x_q, _, weight = inputs[0], inputs[1], inputs[2]
            rows, k = x_q.shape[0], x_q.shape[1] * 2
            return candidate_tactics(weight.shape[0], k, rows, max_ctas=0)

        def forward(self, inputs, *, tactic=-1, do_preparation=False, **kwargs):
            x_q, x_sf, weight, weight_scale, alpha, act_table = inputs
            return nvfp4_preq_low_m(
                x_q,
                x_sf,
                weight,
                weight_scale,
                alpha,
                tactic=None if tactic == -1 else tactic,
                act_table=act_table,
            )

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=0,
                dim_idx=0,
                gen_tuning_buckets=_PREQ_ACT_ROW_BUCKETS,
                map_to_tuning_buckets=_preq_act_row_bucket,
            ),
        ),
        use_cold_l2_cache=True,
        use_cuda_graph=True,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
    )
    return Nvfp4PreQActRunner(), config


_PREQ_FAILED = set()


def tuned_nvfp4_preq_low_m(
    x_q,
    x_sf,
    weight,
    weight_scale,
    alpha,
    act_table=None,
    *,
    allow_high_m: bool = False,
    out_features=None,
    enable_pdl=None,
    use_fi_gemm=True,
):
    """AutoTuned :func:`nvfp4_preq_low_m` racing against ``nvfp4_gemm`` for M <= 64, or None."""
    from tensorrt_llm._torch.autotuner import AutoTuner

    rows = x_q.shape[0]
    k = x_q.shape[1] * 2
    n_pad = weight.shape[0]
    act = act_table is not None
    logical_out = (
        out_features if (act and out_features is not None and 0 < out_features < n_pad) else None
    )
    validate_weight_and_scales(weight, weight_scale, alpha, x_q.device, k)
    validate_act_table(act_table, x_q.device)
    if x_sf.numel() < padded_rows(rows) * padded_scale_cols(k):
        return None
    override = not use_fi_gemm or enable_pdl is not None
    if override and is_sm107(x_q.device):
        return None
    op_name = _TUNED_PREQ_OP
    if act:
        op_name = f"{op_name}:act:{logical_out if logical_out is not None else n_pad}"
    if not use_fi_gemm:
        op_name = f"{op_name}:cublas"
    sm107_fi = not override and sm107_cute_dsl_fp4_enabled(x_q.device)
    max_rows = 16 if sm107_fi else MAX_PREQ_ROWS
    tuner = AutoTuner.get()
    tk = tile_k_for(k)
    if (
        rows > max_rows
        and tuner.is_tuning_mode
        and not tuner.skip_dynamic_tuning_buckets
        and k % tk == 0
        and supported(n_pad, k, max_rows, tk)
    ):
        sf_128 = 128 * (-(-(k // SF_VEC) // 4) * 4)
        if x_sf.numel() >= sf_128:
            try:
                if act and sm107_fi:
                    act_runner, act_config = _preq_act_tuning()
                    tuner.choose_one(
                        _TUNED_PREQ_ACT_OP,
                        [act_runner],
                        act_config,
                        [
                            x_q[:max_rows].contiguous(),
                            x_sf.reshape(-1)[:sf_128].contiguous(),
                            weight,
                            weight_scale,
                            alpha,
                            act_table,
                        ],
                    )
                elif not act:
                    preq_runner, cublas_runner, config = _preq_tuning(
                        use_fi_gemm, enable_pdl, False, None
                    )
                    tuner.choose_one(
                        op_name,
                        [preq_runner, cublas_runner],
                        config,
                        [
                            x_q[:max_rows].contiguous(),
                            x_sf.reshape(-1)[:sf_128].contiguous(),
                            weight,
                            weight_scale,
                            alpha,
                        ],
                    )
            except Exception:  # noqa: BLE001
                pass
        return None
    if sm107_fi and act and rows > 16:
        return None
    if sm107_fi and not act and (rows > 16 or n_pad > 4096 or k < 4096):
        return None
    failure = (n_pad, k, _preq_row_bucket(rows), act)
    if (
        rows > MAX_PREQ_ROWS
        or (rows > 32 and not allow_high_m and k < 16384)
        or k % tk != 0
        or not (x_q.is_contiguous() and x_sf.is_contiguous())
        or (x_q.data_ptr() | x_sf.data_ptr()) % 16 != 0
        or not supported(n_pad, k, rows, tk)
        or failure in _PREQ_FAILED
    ):
        return None
    with torch.cuda.device(x_q.device):
        capturing = torch.cuda.is_current_stream_capturing()
    try:
        if act and sm107_fi:
            act_runner, act_config = _preq_act_tuning()
            inputs = [x_q, x_sf, weight, weight_scale, alpha, act_table]
            _, tactic = tuner.choose_one(_TUNED_PREQ_ACT_OP, [act_runner], act_config, inputs)
        else:
            preq_runner, cublas_runner, config = _preq_tuning(
                use_fi_gemm, enable_pdl, act, logical_out
            )
            inputs = [x_q, x_sf, weight, weight_scale, alpha]
            if act:
                inputs.append(act_table)
            runner, tactic = tuner.choose_one(op_name, [preq_runner, cublas_runner], config, inputs)
            if runner is cublas_runner:
                return None
        tactic = (
            default_tactic(n_pad, k, rows, max_ctas=_dual_stream_max_ctas(rows))
            if tactic == -1
            else tuple(tactic)
        )
        if capturing and _key(n_pad, k, tactic, False, act, True, tk, x_q.device) not in _COMPILED:
            return None
        return nvfp4_preq_low_m(
            x_q, x_sf, weight, weight_scale, alpha, tactic=tactic, act_table=act_table
        )
    except Exception as error:  # noqa: BLE001
        if capturing:
            raise
        _PREQ_FAILED.add(failure)
        logger.warning(
            "Nemotron Shortcut prequant low-M NVFP4 projection fallback to nvfp4_gemm "
            f"after {type(error).__name__}: {error}"
        )
        return None


def validate_act_table(act_table: torch.Tensor | None, device: torch.device) -> None:
    """Validate an optional 65536-entry BF16 activation LUT on ``device``."""
    if act_table is not None:
        assert (
            act_table.is_cuda
            and act_table.device == device
            and act_table.dtype == torch.int16
            and act_table.shape == (65536,)
            and act_table.is_contiguous()
        ), "act_table must be a contiguous CUDA int16[65536] tensor on the input device"


def validate_weight_and_scales(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    device: torch.device,
    k: int,
    *,
    inverse_input_scale: torch.Tensor | None = None,
) -> None:
    """Validate NVFP4 weight, swizzled weight scales, and scalar multipliers on ``device``."""
    assert (
        weight.ndim == 2
        and weight.dtype == torch.uint8
        and weight.is_cuda
        and weight.device == device
        and weight.is_contiguous()
        and weight.data_ptr() % 32 == 0
    ), "weight must be a contiguous 32-byte-aligned 2-D CUDA uint8 tensor on the input device"
    assert weight.shape[1] * 2 == k, "weight K must match input K"
    min_scale_bytes = padded_rows(weight.shape[0]) * padded_scale_cols(k)
    assert (
        weight_scale.is_cuda
        and weight_scale.device == device
        and weight_scale.dtype in (torch.uint8, torch.float8_e4m3fn)
        and weight_scale.is_contiguous()
        and weight_scale.data_ptr() % 16 == 0
        and weight_scale.numel() >= min_scale_bytes
    ), (
        f"weight_scale must be contiguous 16-byte-aligned CUDA uint8/e4m3 on the input device "
        f"with at least {min_scale_bytes} bytes"
    )
    assert (
        alpha.is_cuda
        and alpha.device == device
        and alpha.dtype == torch.float32
        and alpha.numel() == 1
    ), "alpha must be a 1-element CUDA FP32 tensor on the input device"
    if inverse_input_scale is not None:
        assert (
            inverse_input_scale.is_cuda
            and inverse_input_scale.device == device
            and inverse_input_scale.dtype == torch.float32
            and inverse_input_scale.numel() == 1
        ), "inverse_input_scale must be a 1-element CUDA FP32 tensor on the input device"


def build_activation_table(
    fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device | str,
) -> torch.Tensor:
    """Build a contiguous 65536-entry BF16 lookup table (int16) for elementwise ``fn``."""
    bits = torch.arange(1 << 16, dtype=torch.int32, device=device).to(torch.int16)
    table = fn(bits.view(torch.bfloat16))
    if table.dtype != torch.bfloat16 or table.shape != bits.shape:
        raise ValueError(
            f"activation fn must preserve shape {tuple(bits.shape)} and dtype bfloat16"
        )
    return table.contiguous().view(torch.int16)
