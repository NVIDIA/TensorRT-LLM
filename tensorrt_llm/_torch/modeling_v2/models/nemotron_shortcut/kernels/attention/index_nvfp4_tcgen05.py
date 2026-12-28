# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hardware tcgen05.mma.kind::mxf4nvf4 paged NVFP4 index-key scoring kernel (CuTe DSL).

Computes `logits[row0 + r, pos] = sum_d Q_nvfp4(q[row0 + r, d]) * K_nvfp4(req, pos, d)` using
Blackwell/Rubin native block-scaled FP4 Tensor Cores (`tcgen05.mma.kind::mxf4nvf4`, M=128,
N=tile_n, K=64 on SM100/SM103 or K=128 on SM107) in a 3-stage SMEM + 2-stage TMEM warp-specialized
pipeline:
  - Warps 0..3 (128 threads): quantize query rows once into `sB`/`sSFB`, then stream 128-token
    paged NVFP4 key tiles (4 x 32-token pages) into 3-stage swizzled `sA`/`sSFA`.
  - Warp 4 (32 threads): allocate 2-stage TMEM accumulators + scale columns, copy `sSFB` once,
    then issue `s2t_copy(sSFA)` + `k_phases` x `tcgen05.mma.kind::mxf4nvf4` per 128-token tile.
  - Warps 5..8 (128 threads): drain TMEM FP32 scores directly to `logits`.
"""

from __future__ import annotations

import functools
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.base_dsl.common import DSLBaseError
from cutlass.base_dsl.compiler import CompileOptions
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import CuTeDSL, T, dsl_user_op

from ..gemm.nvfp4_low_m import (
    _bar_sync,
    _fence_proxy_async_smem,
    _quantize_block,
    _rcp_approx_ftz,
    _st_shared_u8,
    _st_shared_v2,
    _st_shared_v4_zero,
)
from ._sm107_mma import (
    blockscaled_gemm,
    device_sm_count,
    is_sm107,
    is_tcgen05_supported,
    make_blockscaled_tiled_mma,
    s2t_copy_arch,
    tmem_alloc_cols,
    tmem_sf_cols,
)

TILE_M = 128
TILE_K = 256  # 128-byte swizzle stage (same atom as nvfp4_low_m); D=128 runs first 2 k-phases
SF_VEC = 16
BLOCKS_STAGE = TILE_K // SF_VEC  # 16
ROW_BYTES = TILE_K // 2  # 128 bytes
A_STAGE_BYTES = TILE_M * ROW_BYTES  # 16,384 bytes
SFB_ROWS = 128
SF_STAGE_BYTES = SFB_ROWS * BLOCKS_STAGE  # 2,048 bytes
# Diagnostic A/B switches (parsed only on matching SM107 targets): control cache-streaming,
# split layout, pipeline stages, and vectorized epilogue. Note: TLLM_SHORTCUT_SM107_NVFP4_INDEX_CS
# changes only synchronous (TLLM_SHORTCUT_SM107_NVFP4_INDEX_ASYNC=0) D=128, 32-token-page loads;
# toggling CS alone on the default asynchronous path compares identical cp.async loads.
_ENV_INDEX_CS = os.environ.get("TLLM_SHORTCUT_SM107_NVFP4_INDEX_CS")
_ENV_INDEX_CONTIG = os.environ.get("TLLM_SHORTCUT_SM107_NVFP4_INDEX_CONTIG")
_ENV_INDEX_ASYNC = os.environ.get("TLLM_SHORTCUT_SM107_NVFP4_INDEX_ASYNC")
_ENV_INDEX_STAGES = os.environ.get("TLLM_SHORTCUT_SM107_NVFP4_INDEX_STAGES")
_ENV_INDEX_KEEP_L2 = os.environ.get("TLLM_SHORTCUT_SM107_NVFP4_INDEX_KEEP_L2")
_ENV_INDEX_VECEPI = os.environ.get("TLLM_SHORTCUT_SM107_NVFP4_INDEX_VECEPI", "1") != "0"

STAGES = 3
LOADER_THREADS = 128
EPI_WARP0 = (
    4  # Must be a multiple of 4 so hardware tcgen05.ld maps warp_idx % 4 -> rows 0..127 in order
)
MMA_WARP = 8
EPI_THREADS = 128
THREADS = 288  # Warps 0..3 loader, 4..7 epilogue, 8 mma
TMEM_COLS = 64
ACC0_COL = 0
ACC1_COL = 16
SFA_COL = 32
SFB_COL = 48


@dsl_user_op
def _ld_global_nc_v4(addr, *, loc=None, ip=None):
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_global_nc_v2(addr, *, loc=None, ip=None):
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _ld_global_nc_u32(addr, *, loc=None, ip=None):
    out = llvm.inline_asm(
        T.i32(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.u32 $0, [$1];",
        "=r,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(out)


@dsl_user_op
def _ld_global_cs_v4(addr, *, loc=None, ip=None):
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_global_cs_v2(addr, *, loc=None, ip=None):
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(2))


def _st_shared_v4(addr, v0, v1, v2, v3):
    cute.arch.inline_ptx(
        "st.shared.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[Int32(addr), Int32(v0), Int32(v1), Int32(v2), Int32(v3)],
    )


def _st_shared_u32(addr, v):
    cute.arch.inline_ptx(
        "st.shared.u32 [{$r0}], {$r1};",
        read_only_args=[Int32(addr), Int32(v)],
    )


@dsl_user_op
def _cp_async_cg_16(dst, src, *, loc=None, ip=None):
    llvm.inline_asm(
        T.i32(),
        [Int32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
        "{ cp.async.cg.shared.global [$1], [$2], 16; mov.u32 $0, 0; }",
        "=r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_cg_16_evict(dst, src, *, loc=None, ip=None):
    llvm.inline_asm(
        T.i32(),
        [Int32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "cp.async.cg.shared.global.L2::cache_hint [$1], [$2], 16, pol; mov.u32 $0, 0; }",
        "=r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_ca_4(dst, src, *, loc=None, ip=None):
    llvm.inline_asm(
        T.i32(),
        [Int32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
        "{ cp.async.ca.shared.global [$1], [$2], 4; mov.u32 $0, 0; }",
        "=r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_ca_4_evict(dst, src, *, loc=None, ip=None):
    llvm.inline_asm(
        T.i32(),
        [Int32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "cp.async.ca.shared.global.L2::cache_hint [$1], [$2], 4, pol; mov.u32 $0, 0; }",
        "=r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


def _st_global_cs_f32(addr, v):
    cute.arch.inline_ptx(
        "st.global.cs.f32 [{$r0}], {$r1};",
        read_only_args=[Int64(addr), Float32(v)],
    )


def _st_global_cs_f16(addr, v):
    cute.arch.inline_ptx(
        "{ .reg .b16 h; cvt.rn.f16.f32 h, {$r1}; st.global.cs.u16 [{$r0}], h; }",
        read_only_args=[Int64(addr), Float32(v)],
    )


def _st_global_wb_f32(addr, v):
    cute.arch.inline_ptx(
        "st.global.wb.f32 [{$r0}], {$r1};",
        read_only_args=[Int64(addr), Float32(v)],
    )


def _st_global_wb_f16(addr, v):
    cute.arch.inline_ptx(
        "{ .reg .b16 h; cvt.rn.f16.f32 h, {$r1}; st.global.wb.u16 [{$r0}], h; }",
        read_only_args=[Int64(addr), Float32(v)],
    )


@dsl_user_op
def _st_shared_f16_from_f32(saddr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(saddr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.rn.f16.f32 h, $1; st.shared.u16 [$0], h; }",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4(saddr, *, loc=None, ip=None):
    st = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(saddr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), st, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), st, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_cs_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(v0).ir_value(loc=loc, ip=ip),
            Int32(v1).ir_value(loc=loc, ip=ip),
            Int32(v2).ir_value(loc=loc, ip=ip),
            Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_wb_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(v0).ir_value(loc=loc, ip=ip),
            Int32(v1).ir_value(loc=loc, ip=ip),
            Int32(v2).ir_value(loc=loc, ip=ip),
            Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.wb.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Nvfp4IndexTcgen05Kernel:
    """Warp-specialized SM100/SM103/SM107 tcgen05.mma.kind::mxf4nvf4 paged index scoring kernel."""

    def __init__(
        self,
        dim: int,
        tpb: int,
        tile_n: int,
        out_fp16: bool = False,
        use_cs: bool = False,
        contig_splits: bool = False,
        stages: int = STAGES,
        async_copy: int = 0,
        keep_logits_l2: bool = False,
        vec_epi: bool = False,
    ):
        assert dim in (64, 128, 256) and tpb in (32, 64, 128) and tile_n in (8, 16, 32, 64)
        assert stages >= 2
        self.dim = dim
        self.tpb = tpb
        self.tile_n = tile_n
        self.out_fp16 = out_fp16
        self.use_cs = bool(use_cs)
        self.contig_splits = bool(contig_splits)
        self.stages = int(stages)
        self.async_copy = int(async_copy)
        self.keep_logits_l2 = bool(keep_logits_l2)
        self.vec_epi = bool(vec_epi and out_fp16 and tile_n >= 8)
        self.sm107 = is_sm107()
        # Use 64-byte swizzled TILE_K=128 for D<=128: halves SMEM per CTA (2x resident occupancy,
        # ~5.1 TB/s HBM3e on GB300) with bitwise-identical output (max_diff=0.0).
        self.tile_k = 128 if dim <= 128 else TILE_K
        self.row_bytes = self.tile_k // 2
        self.blocks_stage = self.tile_k // SF_VEC
        self.a_stage_bytes = TILE_M * self.row_bytes
        self.sf_stage_bytes = SFB_ROWS * self.blocks_stage
        acc_cols = max(16, tile_n)
        self.acc0_col = 0
        self.acc1_col = acc_cols
        self.sfa_col = 2 * acc_cols
        self.sfb_col = 2 * acc_cols + 16
        self.tmem_cols = 64 if tile_n <= 16 else (128 if tile_n == 32 else 256)
        self.k_phases = max(1, dim // (128 if self.sm107 else 64))
        self.blocks_d = dim // SF_VEC
        self.chunks_16b = (dim // 2) // 16
        self.ab_dtype = cutlass.Float4E2M1FN
        self.sf_dtype = cutlass.Float8E4M3FN
        self.major = tcgen05.OperandMajorMode.K
        self.cta_group = tcgen05.CtaGroup.ONE
        self.b_stage_bytes = tile_n * self.row_bytes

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
        mma_inst_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        self.k_phases = max(1, self.dim // mma_inst_k)
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, tiler, self.ab_dtype, self.stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, tiler, self.ab_dtype, 1
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, tiler, SF_VEC, self.stages
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma_sfb, (TILE_M, SFB_ROWS, self.tile_k), SF_VEC, 1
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
        self.sfb_col = self.sfa_col + sfa_cols
        total_cols = self.sfb_col + sfb_cols
        self.tmem_cols = tmem_alloc_cols(total_cols, sm107=self.sm107)

    @cute.jit
    def __call__(
        self,
        q_addr: Int64,
        q_stride: Int64,
        cache_addr: Int64,
        cache_slot_stride: Int64,
        offsets: cute.Tensor,
        row_req: cute.Tensor,
        row_len: cute.Tensor,
        tile_row0: cute.Tensor,
        tile_rows: cute.Tensor,
        logits_addr: Int64,
        logits_stride: Int64,
        slot_scale: Int32,
        num_tiles: Int32,
        num_splits: Int32,
        stream: cuda.CUstream,
    ):
        self._setup()
        self.kernel(
            self.tiled_mma,
            self.tiled_mma_epi,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            q_addr,
            q_stride,
            cache_addr,
            cache_slot_stride,
            offsets,
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            logits_addr,
            logits_stride,
            slot_scale,
            num_splits,
        ).launch(
            grid=(num_tiles, num_splits, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_epi: cute.TiledMma,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        q_addr: Int64,
        q_stride: Int64,
        cache_addr: Int64,
        cache_slot_stride: Int64,
        offsets: cute.Tensor,
        row_req: cute.Tensor,
        row_len: cute.Tensor,
        tile_row0: cute.Tensor,
        tile_rows: cute.Tensor,
        logits_addr: Int64,
        logits_stride: Int64,
        slot_scale: Int32,
        num_splits: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        tile, split, _ = cute.arch.block_idx()

        row0 = Int32(tile_row0[tile])
        nrows = Int32(tile_rows[tile])
        b = Int64(row_req[row0])
        extent = Int32(row_len[row0 + nrows - 1])
        num_kt = (extent + TILE_M - 1) // TILE_M
        if cutlass.const_expr(self.contig_splits):
            kt0 = (split * num_kt) // num_splits
            kt1 = ((split + 1) * num_kt) // num_splits
            num_steps = kt1 - kt0
        else:
            kt0 = split
            num_steps = Int32(0)
            if split < num_kt:
                num_steps = (num_kt - 1 - split) // num_splits + 1

        n_stages = self.stages
        epi_words = (self.tile_n * TILE_M) // 2 if self.vec_epi else 4

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, n_stages]
            a_empty: cute.struct.MemRange[cutlass.Int64, n_stages]
            acc_full: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
            b_full: cutlass.Int64
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32
            epi_buf: cute.struct.Align[cute.struct.MemRange[Uint32, epi_words], 16]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        a_full = storage.a_full.data_ptr()
        a_empty = storage.a_empty.data_ptr()
        acc_full = storage.acc_full.data_ptr()
        acc_empty = storage.acc_empty.data_ptr()
        b_full = storage.b_full.ptr
        tmem_bar = storage.tmem_bar.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr
        epi_base = storage.epi_buf.data_ptr().toint()

        if warp_idx == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(a_full + s, LOADER_THREADS)
                    cute.arch.mbarrier_init(a_empty + s, 1)
                for ab in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(acc_full + ab, 1)
                    cute.arch.mbarrier_init(acc_empty + ab, EPI_THREADS)
                cute.arch.mbarrier_init(b_full, LOADER_THREADS)
                cute.arch.mbarrier_init(tmem_bar, 32 + EPI_THREADS)
        cute.arch.mbarrier_init_fence()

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
        cute.arch.barrier()

        if num_steps > 0:
            if warp_idx < EPI_WARP0:
                self._loader(
                    tidx,
                    b,
                    row0,
                    nrows,
                    extent,
                    kt0,
                    num_splits,
                    num_steps,
                    q_addr,
                    q_stride,
                    cache_addr,
                    cache_slot_stride,
                    offsets,
                    slot_scale,
                    sA.iterator.toint(),
                    sSFA.iterator.toint(),
                    sB.iterator.toint(),
                    sSFB.iterator.toint(),
                    b_full,
                    a_full,
                    a_empty,
                )
            elif warp_idx < MMA_WARP:
                self._epilogue(
                    tidx - EPI_WARP0 * 32,
                    row0,
                    nrows,
                    kt0,
                    num_splits,
                    num_steps,
                    row_len,
                    logits_addr,
                    logits_stride,
                    epi_base,
                    acc_full,
                    acc_empty,
                    tmem_bar,
                    tmem_base_smem_ptr,
                    tiled_mma_epi,
                )
            else:
                self._mma(
                    num_steps,
                    b_full,
                    a_full,
                    a_empty,
                    acc_full,
                    acc_empty,
                    tmem_bar,
                    tmem_base_smem_ptr,
                    tiled_mma,
                    sA,
                    sB,
                    sSFA,
                    sSFB,
                    sfa_smem_layout_staged,
                    sfb_smem_layout_staged,
                )

        cute.arch.barrier()
        if num_steps > 0 and warp_idx == MMA_WARP:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)

    @cute.jit
    def _loader(
        self,
        lt: Int32,
        b: Int64,
        row0: Int32,
        nrows: Int32,
        extent: Int32,
        split: Int32,
        num_splits: Int32,
        num_steps: Int32,
        q_addr: Int64,
        q_stride: Int64,
        cache_addr: Int64,
        cache_slot_stride: Int64,
        offsets: cute.Tensor,
        slot_scale: Int32,
        sa_base: Int32,
        sfa_base: Int32,
        sb_base: Int32,
        sfb_base: Int32,
        b_full,
        a_full,
        a_empty,
    ):
        # 1. Zero sB and sSFB, then quantize query rows [row0..row0+nrows) once with gs=1.0.
        for off in cutlass.range(lt * 16, self.b_stage_bytes, LOADER_THREADS * 16, unroll=1):
            _st_shared_v4_zero(sb_base + off)
        for off in cutlass.range(lt * 16, self.sf_stage_bytes, LOADER_THREADS * 16, unroll=1):
            _st_shared_v4_zero(sfb_base + off)
        _bar_sync(1, LOADER_THREADS)

        rcp_six = _rcp_approx_ftz(Float32(6.0))
        one_f32 = Float32(1.0)
        total_qb = nrows * self.blocks_d
        for qb in cutlass.range(lt, total_qb, LOADER_THREADS, unroll=1):
            m = qb // self.blocks_d
            jb = qb - m * self.blocks_d
            src = q_addr + (Int64(row0 + m) * q_stride + Int64(jb * SF_VEC)) * 2
            v0, v1, v2, v3 = _ld_global_nc_v4(src)
            v4, v5, v6, v7 = _ld_global_nc_v4(src + 16)
            lo, hi, sf = _quantize_block(v0, v1, v2, v3, v4, v5, v6, v7, one_f32, one_f32, rcp_six)
            if cutlass.const_expr(self.tile_k == 128):
                chunk = (jb // 2) ^ ((m // 2) % 4)
                dst = sb_base + m * 64 + chunk * 16 + (jb % 2) * 8
            else:
                chunk = (jb // 2) ^ (m % 8)
                dst = sb_base + (m // 8) * 1024 + (m % 8) * ROW_BYTES + chunk * 16 + (jb % 2) * 8
            _st_shared_v2(dst, lo, hi)
            sf_dst = sfb_base + (jb // 4) * 512 + (m % 32) * 16 + (m // 32) * 4 + (jb % 4)
            _st_shared_u8(sf_dst, sf)
        _fence_proxy_async_smem()
        cute.arch.mbarrier_arrive(b_full)

        # 2. Stream 128-token NVFP4 key tiles into 3-stage sA/sSFA.
        # Page SoA layout: [0, TPB*HALF) packed E2M1 (16-B aligned),
        # [TPB*HALF, TPB*(HALF+GROUPS)) E4M3 scales (8-B aligned).
        HALF = self.dim // 2
        GROUPS = self.dim // SF_VEC
        TPB = self.tpb
        m = lt
        m_div8 = m // 8
        m_mod8 = m % 8
        m_sf_row = (m % 32) * 16 + (m // 32) * 4
        m_a_row = (
            (m * 64)
            if cutlass.const_expr(self.tile_k == 128)
            else (m_div8 * 1024 + m_mod8 * ROW_BYTES)
        )
        m_sw = ((m // 2) % 4) if cutlass.const_expr(self.tile_k == 128) else m_mod8

        if cutlass.const_expr(self.chunks_16b == 4 and TPB == 32):
            # Coalesced warp-per-page fast path (D=128, TPB=32, SW64 TILE_K=128):
            # Each warp owns one 32-token page (2048B data + 256B scales).
            # 32 lanes read 4 x 512B contiguous bursts -> 100% HBM sector coalescing.
            w_id = lt // 32
            lane = lt % 32
            sub_tok = lane // 4
            chunk = lane % 4
            lane_byte = Int64(lane * 16)
            sf_byte = Int64(TPB * HALF + lane * GROUPS)
            a_off_base = sub_tok * 64 + (chunk ^ ((sub_tok // 2) % 4)) * 16
            w_a_base = w_id * 2048 + a_off_base

            for step in cutlass.range(num_steps, unroll=1):
                s = step % self.stages
                if step >= self.stages:
                    cute.arch.mbarrier_wait(a_empty + s, ((step // self.stages) - 1) % 2)
                kt = (
                    (split + step)
                    if cutlass.const_expr(self.contig_splits)
                    else (split + step * num_splits)
                )
                w_pos0 = kt * TILE_M + w_id * 32
                a_s = sa_base + s * self.a_stage_bytes + w_a_base
                sf_s = sfa_base + s * self.sf_stage_bytes + m_sf_row

                if cutlass.const_expr(self.async_copy > 0):
                    if w_pos0 + 32 <= extent:
                        pg = kt * 4 + w_id
                        slot = Int64(Int32(offsets[b, pg]) // slot_scale)
                        page_ptr = cache_addr + slot * cache_slot_stride
                        if cutlass.const_expr(self.async_copy == 2):
                            _cp_async_cg_16_evict(a_s, page_ptr + lane_byte)
                            _cp_async_cg_16_evict(a_s + 512, page_ptr + Int64(512) + lane_byte)
                            _cp_async_cg_16_evict(a_s + 1024, page_ptr + Int64(1024) + lane_byte)
                            _cp_async_cg_16_evict(a_s + 1536, page_ptr + Int64(1536) + lane_byte)
                            _cp_async_ca_4_evict(sf_s, page_ptr + sf_byte)
                            _cp_async_ca_4_evict(sf_s + 512, page_ptr + sf_byte + Int64(4))
                        else:
                            _cp_async_cg_16(a_s, page_ptr + lane_byte)
                            _cp_async_cg_16(a_s + 512, page_ptr + Int64(512) + lane_byte)
                            _cp_async_cg_16(a_s + 1024, page_ptr + Int64(1024) + lane_byte)
                            _cp_async_cg_16(a_s + 1536, page_ptr + Int64(1536) + lane_byte)
                            _cp_async_ca_4(sf_s, page_ptr + sf_byte)
                            _cp_async_ca_4(sf_s + 512, page_ptr + sf_byte + Int64(4))
                    elif w_pos0 < extent:
                        pg = kt * 4 + w_id
                        slot = Int64(Int32(offsets[b, pg]) // slot_scale)
                        page_ptr = cache_addr + slot * cache_slot_stride
                        for p in cutlass.range_constexpr(4):
                            if w_pos0 + p * 8 + sub_tok < extent:
                                if cutlass.const_expr(self.async_copy == 2):
                                    _cp_async_cg_16_evict(
                                        a_s + p * 512, page_ptr + Int64(p * 512) + lane_byte
                                    )
                                else:
                                    _cp_async_cg_16(
                                        a_s + p * 512, page_ptr + Int64(p * 512) + lane_byte
                                    )
                            else:
                                _st_shared_v4_zero(a_s + p * 512)
                        if w_pos0 + lane < extent:
                            if cutlass.const_expr(self.async_copy == 2):
                                _cp_async_ca_4_evict(sf_s, page_ptr + sf_byte)
                                _cp_async_ca_4_evict(sf_s + 512, page_ptr + sf_byte + Int64(4))
                            else:
                                _cp_async_ca_4(sf_s, page_ptr + sf_byte)
                                _cp_async_ca_4(sf_s + 512, page_ptr + sf_byte + Int64(4))
                        else:
                            _st_shared_u32(sf_s, Int32(0))
                            _st_shared_u32(sf_s + 512, Int32(0))
                        _fence_proxy_async_smem()
                    else:
                        for p in cutlass.range_constexpr(4):
                            _st_shared_v4_zero(a_s + p * 512)
                        _st_shared_u32(sf_s, Int32(0))
                        _st_shared_u32(sf_s + 512, Int32(0))
                        _fence_proxy_async_smem()
                    cute.arch.cp_async_mbarrier_arrive_noinc(a_full + s)
                else:
                    if w_pos0 + 32 <= extent:
                        pg = kt * 4 + w_id
                        slot = Int64(Int32(offsets[b, pg]) // slot_scale)
                        page_ptr = cache_addr + slot * cache_slot_stride
                        if cutlass.const_expr(self.use_cs):
                            a0, a1, a2, a3 = _ld_global_cs_v4(page_ptr + lane_byte)
                            b0, b1, b2, b3 = _ld_global_cs_v4(page_ptr + Int64(512) + lane_byte)
                            c0, c1, c2, c3 = _ld_global_cs_v4(page_ptr + Int64(1024) + lane_byte)
                            d0, d1, d2, d3 = _ld_global_cs_v4(page_ptr + Int64(1536) + lane_byte)
                            s0, s1 = _ld_global_cs_v2(page_ptr + sf_byte)
                        else:
                            a0, a1, a2, a3 = _ld_global_nc_v4(page_ptr + lane_byte)
                            b0, b1, b2, b3 = _ld_global_nc_v4(page_ptr + Int64(512) + lane_byte)
                            c0, c1, c2, c3 = _ld_global_nc_v4(page_ptr + Int64(1024) + lane_byte)
                            d0, d1, d2, d3 = _ld_global_nc_v4(page_ptr + Int64(1536) + lane_byte)
                            s0, s1 = _ld_global_nc_v2(page_ptr + sf_byte)
                        _st_shared_v4(a_s, a0, a1, a2, a3)
                        _st_shared_v4(a_s + 512, b0, b1, b2, b3)
                        _st_shared_v4(a_s + 1024, c0, c1, c2, c3)
                        _st_shared_v4(a_s + 1536, d0, d1, d2, d3)
                        _st_shared_u32(sf_s, s0)
                        _st_shared_u32(sf_s + 512, s1)
                    elif w_pos0 < extent:
                        pg = kt * 4 + w_id
                        slot = Int64(Int32(offsets[b, pg]) // slot_scale)
                        page_ptr = cache_addr + slot * cache_slot_stride
                        for p in cutlass.range_constexpr(4):
                            if w_pos0 + p * 8 + sub_tok < extent:
                                if cutlass.const_expr(self.use_cs):
                                    v0, v1, v2, v3 = _ld_global_cs_v4(
                                        page_ptr + Int64(p * 512) + lane_byte
                                    )
                                else:
                                    v0, v1, v2, v3 = _ld_global_nc_v4(
                                        page_ptr + Int64(p * 512) + lane_byte
                                    )
                                _st_shared_v4(a_s + p * 512, v0, v1, v2, v3)
                            else:
                                _st_shared_v4_zero(a_s + p * 512)
                        if w_pos0 + lane < extent:
                            if cutlass.const_expr(self.use_cs):
                                s0, s1 = _ld_global_cs_v2(page_ptr + sf_byte)
                            else:
                                s0, s1 = _ld_global_nc_v2(page_ptr + sf_byte)
                            _st_shared_u32(sf_s, s0)
                            _st_shared_u32(sf_s + 512, s1)
                        else:
                            _st_shared_u32(sf_s, Int32(0))
                            _st_shared_u32(sf_s + 512, Int32(0))
                    else:
                        for p in cutlass.range_constexpr(4):
                            _st_shared_v4_zero(a_s + p * 512)
                        _st_shared_u32(sf_s, Int32(0))
                        _st_shared_u32(sf_s + 512, Int32(0))

                    _fence_proxy_async_smem()
                    cute.arch.mbarrier_arrive(a_full + s)
        else:
            for step in cutlass.range(num_steps, unroll=1):
                s = step % self.stages
                if step >= self.stages:
                    cute.arch.mbarrier_wait(a_empty + s, ((step // self.stages) - 1) % 2)
                kt = (
                    (split + step)
                    if cutlass.const_expr(self.contig_splits)
                    else (split + step * num_splits)
                )
                n0 = kt * TILE_M
                pos = n0 + m
                a_stage = sa_base + s * self.a_stage_bytes + m_a_row
                sf_stage = sfa_base + s * self.sf_stage_bytes + m_sf_row

                if pos < extent:
                    page = pos // TPB
                    within = pos - page * TPB
                    slot = Int64(Int32(offsets[b, page]) // slot_scale)
                    page_ptr = cache_addr + slot * cache_slot_stride
                    data_ptr = page_ptr + Int64(within) * HALF
                    sf_ptr = page_ptr + Int64(TPB * HALF) + Int64(within) * GROUPS

                    if cutlass.const_expr(self.chunks_16b == 4):
                        a0, a1, a2, a3 = _ld_global_nc_v4(data_ptr)
                        b0, b1, b2, b3 = _ld_global_nc_v4(data_ptr + 16)
                        c0, c1, c2, c3 = _ld_global_nc_v4(data_ptr + 32)
                        d0, d1, d2, d3 = _ld_global_nc_v4(data_ptr + 48)
                        s0, s1 = _ld_global_nc_v2(sf_ptr)
                        _st_shared_v4(a_stage + (0 ^ m_sw) * 16, a0, a1, a2, a3)
                        _st_shared_v4(a_stage + (1 ^ m_sw) * 16, b0, b1, b2, b3)
                        _st_shared_v4(a_stage + (2 ^ m_sw) * 16, c0, c1, c2, c3)
                        _st_shared_v4(a_stage + (3 ^ m_sw) * 16, d0, d1, d2, d3)
                        _st_shared_u32(sf_stage, s0)
                        _st_shared_u32(sf_stage + 512, s1)
                    else:
                        for c in cutlass.range_constexpr(self.chunks_16b):
                            w0, w1, w2, w3 = _ld_global_nc_v4(data_ptr + c * 16)
                            _st_shared_v4(a_stage + (c ^ m_sw) * 16, w0, w1, w2, w3)
                        if cutlass.const_expr(self.blocks_d == 4):
                            s0 = _ld_global_nc_u32(sf_ptr)
                            _st_shared_u32(sf_stage, s0)
                            if cutlass.const_expr(self.sm107):
                                _st_shared_u32(sf_stage + 512, Int32(0))
                        else:
                            s0, s1 = _ld_global_nc_v2(sf_ptr)
                            s2, s3 = _ld_global_nc_v2(sf_ptr + 8)
                            _st_shared_u32(sf_stage, s0)
                            _st_shared_u32(sf_stage + 512, s1)
                            _st_shared_u32(sf_stage + 1024, s2)
                            _st_shared_u32(sf_stage + 1536, s3)
                else:
                    for c in cutlass.range_constexpr(self.chunks_16b):
                        _st_shared_v4_zero(a_stage + (c ^ m_sw) * 16)
                    for g in cutlass.range_constexpr(self.blocks_stage // 4):
                        _st_shared_u32(sf_stage + g * 512, Int32(0))

                _fence_proxy_async_smem()
                cute.arch.mbarrier_arrive(a_full + s)

    @cute.jit
    def _mma(
        self,
        num_steps: Int32,
        b_full,
        a_full,
        a_empty,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        sSFA: cute.Tensor,
        sSFB: cute.Tensor,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
    ):
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, self.tile_n))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)

        cute.arch.alloc_tmem(self.tmem_cols, tmem_base_smem_ptr)
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.relinquish_tmem_alloc_permit()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)

        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            (TILE_M, self.tile_n, self.tile_k),
            SF_VEC,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            (TILE_M, self.tile_n, self.tile_k),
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

        tCtAcc0 = cute.make_tensor(tmem_ptr + self.acc0_col, tCtAcc_fake.layout)
        tCtAcc1 = cute.make_tensor(tmem_ptr + self.acc1_col, tCtAcc_fake.layout)

        cute.arch.mbarrier_wait(b_full, 0)
        cute.copy(copy_sfb, tCsSFB_s2t[(None, None, None, None, 0)], tCtSFB_s2t)

        for step in cutlass.range(num_steps, unroll=1):
            s = step % self.stages
            ab = step % 2
            cute.arch.mbarrier_wait(a_full + s, (step // self.stages) % 2)
            if cutlass.const_expr(self.async_copy > 0):
                _fence_proxy_async_smem()
            if step >= 2:
                cute.arch.mbarrier_wait(acc_empty + ab, ((step // 2) - 1) % 2)
            cute.copy(copy_sfa, tCsSFA_s2t[(None, None, None, None, s)], tCtSFA_s2t)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            if ab == 0:
                for kp in cutlass.range_constexpr(self.k_phases):
                    blockscaled_gemm(
                        tiled_mma,
                        tCtAcc0,
                        tCrA[(None, None, kp, s)],
                        tCtSFA[(None, None, kp)],
                        tCrB[(None, None, kp, 0)],
                        tCtSFB[(None, None, kp)],
                        sm107=self.sm107,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            else:
                for kp in cutlass.range_constexpr(self.k_phases):
                    blockscaled_gemm(
                        tiled_mma,
                        tCtAcc1,
                        tCrA[(None, None, kp, s)],
                        tCtSFA[(None, None, kp)],
                        tCrB[(None, None, kp, 0)],
                        tCtSFB[(None, None, kp)],
                        sm107=self.sm107,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(a_empty + s, None, self.cta_group)
                tcgen05.commit(acc_full + ab, None, self.cta_group)

    @cute.jit
    def _epilogue(
        self,
        epi_tid: Int32,
        row0: Int32,
        nrows: Int32,
        split: Int32,
        num_splits: Int32,
        num_steps: Int32,
        row_len: cute.Tensor,
        logits_addr: Int64,
        logits_stride: Int64,
        epi_base: Int32,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
    ):
        thr_mma = tiled_mma.get_slice(0)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, self.tile_n))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tCcL = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, self.tile_n)))

        if cutlass.const_expr(self.vec_epi or self.tile_n >= 32):
            min_len = Int32(0x7FFFFFFF)
            for j in cutlass.range(nrows, unroll=1):
                rj = Int32(row_len[row0 + j])
                min_len = cutlass.select_(rj < min_len, rj, min_len)
        else:
            r_lens = []
            for j in cutlass.range_constexpr(self.tile_n):
                r_idx = cutlass.select_(j < nrows, row0 + j, row0)
                r_lens.append(Int32(row_len[r_idx]))

        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.mbarrier_wait(tmem_bar, 0)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)

        copy_atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(self.tile_n), tcgen05.Pack.NONE), Float32
        )
        epi_tile = (TILE_M, self.tile_n)
        tAcc0 = cute.flat_divide(
            cute.make_tensor(tmem_ptr + self.acc0_col, tCtAcc_fake.layout)[((None, None), 0, 0)],
            epi_tile,
        )
        tAcc1 = cute.flat_divide(
            cute.make_tensor(tmem_ptr + self.acc1_col, tCtAcc_fake.layout)[((None, None), 0, 0)],
            epi_tile,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc0[(None, None, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tTR_cL = thr_copy_t2r.partition_D(cute.flat_divide(tCcL[((None, None), 0, 0)], epi_tile))
        rAcc = cute.make_rmem_tensor(tTR_cL[(None, None, None, 0, 0)].shape, Float32)
        crd = tTR_cL[(None, None, None, 0, 0)]
        tok_in_tile, _c0 = crd[0]

        for step in cutlass.range(num_steps, unroll=1):
            ab = step % 2
            cute.arch.mbarrier_wait(acc_full + ab, (step // 2) % 2)
            if ab == 0:
                cute.copy(
                    tiled_copy_t2r,
                    thr_copy_t2r.partition_S(tAcc0)[(None, None, None, 0, 0)],
                    rAcc,
                )
            else:
                cute.copy(
                    tiled_copy_t2r,
                    thr_copy_t2r.partition_S(tAcc1)[(None, None, None, 0, 0)],
                    rAcc,
                )
            cute.arch.fence_view_async_tmem_load()
            cute.arch.mbarrier_arrive(acc_empty + ab)

            kt_e = (
                (split + step)
                if cutlass.const_expr(self.contig_splits)
                else (split + step * num_splits)
            )
            tile_pos0 = kt_e * TILE_M
            pos = tile_pos0 + tok_in_tile
            if cutlass.const_expr(self.vec_epi):
                chunk_id = epi_tid & Int32(15)
                row_lane = epi_tid >> Int32(4)
                n_passes = self.tile_n // 8
                if tile_pos0 + TILE_M <= min_len:
                    for j in cutlass.range_constexpr(self.tile_n):
                        if j < nrows:
                            _st_shared_f16_from_f32(
                                epi_base + j * Int32(256) + (tok_in_tile << 1), rAcc[j]
                            )
                    _bar_sync(2, EPI_THREADS)
                    for p in cutlass.range_constexpr(n_passes):
                        j = Int32(p * 8) + row_lane
                        if j < nrows:
                            v0, v1, v2, v3 = _ld_shared_v4(
                                epi_base + j * Int32(256) + (chunk_id << 4)
                            )
                            dst = (
                                logits_addr
                                + (
                                    Int64(row0 + j) * logits_stride
                                    + Int64(tile_pos0 + (chunk_id << 3))
                                )
                                * 2
                            )
                            if cutlass.const_expr(self.keep_logits_l2):
                                _st_global_wb_v4(dst, v0, v1, v2, v3)
                            else:
                                _st_global_cs_v4(dst, v0, v1, v2, v3)
                    _bar_sync(2, EPI_THREADS)
                else:
                    for j in cutlass.range_constexpr(self.tile_n):
                        if j < nrows:
                            rj = Int32(row_len[row0 + j])
                            if pos < rj:
                                if cutlass.const_expr(self.keep_logits_l2):
                                    _st_global_wb_f16(
                                        logits_addr
                                        + (Int64(row0 + j) * logits_stride + Int64(pos)) * 2,
                                        rAcc[j],
                                    )
                                else:
                                    _st_global_cs_f16(
                                        logits_addr
                                        + (Int64(row0 + j) * logits_stride + Int64(pos)) * 2,
                                        rAcc[j],
                                    )
            elif cutlass.const_expr(self.tile_n >= 32):
                if pos < min_len:
                    for j in cutlass.range_constexpr(self.tile_n):
                        if j < nrows:
                            if cutlass.const_expr(self.out_fp16):
                                if cutlass.const_expr(self.keep_logits_l2):
                                    _st_global_wb_f16(
                                        logits_addr
                                        + (Int64(row0 + j) * logits_stride + Int64(pos)) * 2,
                                        rAcc[j],
                                    )
                                else:
                                    _st_global_cs_f16(
                                        logits_addr
                                        + (Int64(row0 + j) * logits_stride + Int64(pos)) * 2,
                                        rAcc[j],
                                    )
                            else:
                                if cutlass.const_expr(self.keep_logits_l2):
                                    _st_global_wb_f32(
                                        logits_addr
                                        + (Int64(row0 + j) * logits_stride + Int64(pos)) * 4,
                                        rAcc[j],
                                    )
                                else:
                                    _st_global_cs_f32(
                                        logits_addr
                                        + (Int64(row0 + j) * logits_stride + Int64(pos)) * 4,
                                        rAcc[j],
                                    )
                else:
                    for j in cutlass.range_constexpr(self.tile_n):
                        if j < nrows:
                            rj = Int32(row_len[row0 + j])
                            if pos < rj:
                                if cutlass.const_expr(self.out_fp16):
                                    if cutlass.const_expr(self.keep_logits_l2):
                                        _st_global_wb_f16(
                                            logits_addr
                                            + (Int64(row0 + j) * logits_stride + Int64(pos)) * 2,
                                            rAcc[j],
                                        )
                                    else:
                                        _st_global_cs_f16(
                                            logits_addr
                                            + (Int64(row0 + j) * logits_stride + Int64(pos)) * 2,
                                            rAcc[j],
                                        )
                                else:
                                    if cutlass.const_expr(self.keep_logits_l2):
                                        _st_global_wb_f32(
                                            logits_addr
                                            + (Int64(row0 + j) * logits_stride + Int64(pos)) * 4,
                                            rAcc[j],
                                        )
                                    else:
                                        _st_global_cs_f32(
                                            logits_addr
                                            + (Int64(row0 + j) * logits_stride + Int64(pos)) * 4,
                                            rAcc[j],
                                        )
            else:
                for j in cutlass.range_constexpr(self.tile_n):
                    if (j < nrows) & (pos < r_lens[j]):
                        if cutlass.const_expr(self.out_fp16):
                            if cutlass.const_expr(self.keep_logits_l2):
                                _st_global_wb_f16(
                                    logits_addr
                                    + (Int64(row0 + j) * logits_stride + Int64(pos)) * 2,
                                    rAcc[j],
                                )
                            else:
                                _st_global_cs_f16(
                                    logits_addr
                                    + (Int64(row0 + j) * logits_stride + Int64(pos)) * 2,
                                    rAcc[j],
                                )
                        else:
                            if cutlass.const_expr(self.keep_logits_l2):
                                _st_global_wb_f32(
                                    logits_addr
                                    + (Int64(row0 + j) * logits_stride + Int64(pos)) * 4,
                                    rAcc[j],
                                )
                            else:
                                _st_global_cs_f32(
                                    logits_addr
                                    + (Int64(row0 + j) * logits_stride + Int64(pos)) * 4,
                                    rAcc[j],
                                )


Nvfp4IndexTcgen05Kernel.kernel.set_name_prefix(
    Nvfp4IndexTcgen05Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


def _index_compile_options() -> tuple[cute.OptLevel, cute.EnableTVMFFI]:
    return (cute.OptLevel(2), cute.EnableTVMFFI(True))


@functools.cache
def _validate_cute_target(
    cap_q: tuple[int, int],
    prefix: str,
    runtime_arch: str,
    compiler_opt: str,
    env_tvm_ffi: bool,
) -> tuple[str, tuple[int, int]]:
    del env_tvm_ffi
    dsl = CuTeDSL._get_dsl()
    envar = dsl.envar
    merged = CompileOptions(_index_compile_options())
    try:
        merged.apply_envar_settings(envar, "index_scores_nvfp4_tcgen05")
    except (KeyError, ValueError, DSLBaseError) as exc:
        raise RuntimeError(
            f"Invalid CuTe compilation options from {prefix}_COMPILER_OPT={compiler_opt!r} "
            f"for query device capability {cap_q}. Restart with unset or valid "
            f"{prefix}_COMPILER_OPT and {prefix}_ARCH."
        ) from exc

    if not merged.options[cute.EnableTVMFFI].value:
        raise RuntimeError(
            f"NVFP4 tcgen05 index scoring requires TVM-FFI, but {prefix}_COMPILER_OPT="
            f"{compiler_opt!r} disabled it. Restart with {prefix}_COMPILER_OPT unset or "
            "without disabling enable-tvm-ffi."
        )
    _ = merged.enable_tvm_ffi

    target_arch = merged.gpu_arch or runtime_arch
    if merged.gpu_arch:
        source_desc = f"{prefix}_COMPILER_OPT={compiler_opt!r}"
    elif runtime_arch and os.environ.get(f"{prefix}_ARCH", "").strip() == runtime_arch:
        source_desc = f"{prefix}_ARCH={runtime_arch!r}"
    else:
        source_desc = (
            f"CuTe runtime arch {runtime_arch!r} (CUDA_VISIBLE_DEVICES ordinal 0 / {prefix}_ARCH)"
        )

    try:
        target_enum = cutlass.Arch.from_string(target_arch)
    except KeyError as exc:
        raise RuntimeError(
            f"Unknown CuTe compilation target {target_arch!r} from {source_desc} for query "
            f"device capability {cap_q}. Restart with compatible CUDA_VISIBLE_DEVICES and "
            f"unset or matching {prefix}_ARCH / {prefix}_COMPILER_OPT."
        ) from exc

    q_arch = f"sm_{cap_q[0]}{cap_q[1]}a"
    runtime_ok = bool(runtime_arch) and dsl._runtime_can_run_compiled(runtime_arch, target_arch)
    device_ok = dsl._runtime_can_run_compiled(q_arch, target_arch)
    mma_op_cls = (
        getattr(tcgen05, "SM107MmaMXF4NVF4Op", None) if cap_q == (10, 7) else tcgen05.MmaMXF4NVF4Op
    )
    mma_ok = mma_op_cls is not None and target_enum in mma_op_cls.admissible_archs
    if runtime_ok and device_ok and mma_ok:
        return target_arch, (target_enum.major, target_enum.minor)

    if not runtime_ok:
        reason = f"CuTe runtime arch {runtime_arch!r} cannot execute target {target_arch!r}"
    elif not device_ok:
        reason = f"query device ({q_arch}) cannot execute target {target_arch!r}"
    else:
        mma_name = mma_op_cls.__name__ if mma_op_cls is not None else "tcgen05 MMA"
        reason = f"selected MMA {mma_name} does not support target {target_arch!r}"
    raise RuntimeError(
        f"Incompatible CuTe compilation target {target_arch!r} from {source_desc}: {reason}. "
        f"Restart with compatible CUDA_VISIBLE_DEVICES and unset or matching "
        f"{prefix}_ARCH / {prefix}_COMPILER_OPT."
    )


def _require_compatible_cute_target(q_dev: torch.device) -> tuple[str, tuple[int, int]]:
    cap_q = tuple(torch.cuda.get_device_capability(q_dev))
    if not is_tcgen05_supported(q_dev):
        raise RuntimeError(
            f"NVFP4 tcgen05 index scoring is not supported on query device capability {cap_q}."
        )
    envar = CuTeDSL._get_dsl().envar
    return _validate_cute_target(
        cap_q,
        envar.prefix,
        envar.arch or "",
        envar.compiler_opt or "",
        bool(envar.enable_tvm_ffi),
    )


@functools.cache
def _compile_tcgen05(
    dim: int,
    tpb: int,
    tile_n: int,
    out_fp16: bool = False,
    use_cs: bool = False,
    contig_splits: bool = False,
    stages: int = STAGES,
    async_copy: int = 0,
    keep_logits_l2: bool = False,
    vec_epi: bool = False,
    target_arch: str = "",
):
    del target_arch
    k = Nvfp4IndexTcgen05Kernel(
        dim,
        tpb,
        tile_n,
        out_fp16=out_fp16,
        use_cs=use_cs,
        contig_splits=contig_splits,
        stages=stages,
        async_copy=async_copy,
        keep_logits_l2=keep_logits_l2,
        vec_epi=vec_epi,
    )
    return cute.compile[_index_compile_options()](
        k,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        cute.runtime.make_fake_tensor(
            Int32, (cute.sym_int(), cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
        ),
        cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4),
        cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4),
        cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4),
        cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4),
        Int64(0),
        Int64(0),
        Int32(1),
        Int32(1),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
    )


def index_scores_nvfp4_tcgen05(
    q: torch.Tensor,
    cache: torch.Tensor,
    k_offsets: torch.Tensor,
    slot_scale: int,
    row_req: torch.Tensor,
    row_len: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    logits: torch.Tensor,
    splits: int = 1,
    tile_n: int = 16,
    *,
    use_cs: bool | None = None,
    contig_splits: bool | None = None,
    stages: int | None = None,
    async_copy: int | None = None,
    keep_logits_l2: bool | None = None,
    target_ctas_override: int | None = None,
) -> torch.Tensor:
    from ...ops.attention.index_nvfp4 import compute_effective_splits

    num_tiles = tile_row0.numel()
    if num_tiles == 0:
        return logits
    d = q.shape[1]
    tpb = cache.shape[1]
    for _op_t in (q, cache, k_offsets, row_req, row_len, tile_row0, tile_rows, logits):
        if not (_op_t.is_cuda and _op_t.device == q.device):
            raise ValueError(
                "All index_scores_nvfp4_tcgen05 tensor operands must reside on the same CUDA device"
            )
    cap_q = tuple(torch.cuda.get_device_capability(q.device))
    target_arch, target_cap = _require_compatible_cute_target(q.device)
    cap_cur = tuple(torch.cuda.get_device_capability(torch.cuda.current_device()))
    sm107_dev = cap_q == (10, 7)
    sm107_env_ok = sm107_dev and cap_cur == (10, 7) and target_cap == (10, 7)
    if target_ctas_override is not None:
        eff_splits = compute_effective_splits(
            d, tile_n, num_tiles, splits, target_ctas_override=target_ctas_override
        )
    elif sm107_dev:
        eff_splits = compute_effective_splits(
            d, tile_n, num_tiles, splits, sm_count=device_sm_count(q.device)
        )
    else:
        eff_splits = max(1, int(splits))
    out_fp16 = logits.dtype == torch.float16
    sm107_async_fast = sm107_dev and d == 128 and tpb == 32
    if use_cs is None:
        env_cs = _ENV_INDEX_CS if sm107_env_ok else None
        use_cs = (env_cs == "1") if env_cs is not None else (sm107_dev and tile_n in (8, 16))
    if contig_splits is None:
        env_cg = _ENV_INDEX_CONTIG if sm107_env_ok else None
        contig_splits = (env_cg == "1") if env_cg is not None else sm107_dev
    if async_copy is None:
        env_ac = _ENV_INDEX_ASYNC if sm107_env_ok else None
        if env_ac is not None:
            async_copy = int(env_ac)
        elif sm107_async_fast and tile_n in (16, 32, 64):
            async_copy = 2
        elif sm107_async_fast and tile_n == 8:
            async_copy = 1
        else:
            async_copy = 0
    if stages is None:
        env_st = _ENV_INDEX_STAGES if sm107_env_ok else None
        if env_st is not None:
            stages = int(env_st)
        elif async_copy > 0:
            stages = 4
        else:
            stages = STAGES
    if keep_logits_l2 is None:
        env_l2 = _ENV_INDEX_KEEP_L2 if sm107_env_ok else None
        keep_logits_l2 = env_l2 == "1" if env_l2 is not None else False
    vec_epi = (
        (_ENV_INDEX_VECEPI if sm107_env_ok else sm107_dev)
        and sm107_dev
        and out_fp16
        and tile_n >= 8
        and (int(logits.stride(0)) & 7) == 0
        and (int(logits.data_ptr()) & 15) == 0
    )
    with torch.cuda.device(q.device):
        fn = _compile_tcgen05(
            d,
            tpb,
            tile_n,
            out_fp16=out_fp16,
            use_cs=bool(use_cs),
            contig_splits=bool(contig_splits),
            stages=int(stages),
            async_copy=int(async_copy),
            keep_logits_l2=bool(keep_logits_l2),
            vec_epi=bool(vec_epi),
            target_arch=target_arch,
        )
        fn(
            int(q.data_ptr()),
            int(q.stride(0)),
            int(cache.data_ptr()),
            int(cache.stride(0)),
            k_offsets,
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            int(logits.data_ptr()),
            int(logits.stride(0)),
            int(slot_scale),
            int(num_tiles),
            int(eff_splits),
        )
    return logits
