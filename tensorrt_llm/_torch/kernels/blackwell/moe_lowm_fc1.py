# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed MoE FC1 (gated SwiGLU, block-scaled output) for decode-sized batches, bit-identical to the trtllm-gen tile-8
FC1 cubins: NVFP4, and with ``mx`` MXFP4 weights x MXFP8 activations with MXFP8 output. On SM103 the TRTLLM-Gen NVFP4
runner's six-row decode pair (``moe/fused_moe/trtllm_gen/sm103_decode_pair``) runs it with the K-64 MMA of the sm100f
cubins."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import (
    Agent,
    CooperativeGroup,
    PipelineAsync,
    PipelineUmmaAsync,
    PipelineUserType,
    make_pipeline_state,
    pipeline_init_arrive,
    pipeline_init_wait,
)

from tensorrt_llm._torch.cute_dsl_utils import gmem_ptr
from tensorrt_llm._torch.kernels.blackwell.moe_decode_front import (
    _asm,
    _i32,
    _ld_shared,
    _smem_addr,
    _st_shared,
    _struct,
)
from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc2 import _fence_proxy_async_smem, num_sms
from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

if TYPE_CHECKING:
    import torch
from tensorrt_llm._torch.kernels.blackwell.ptx_helpers import (
    _add_rn,
    _bar_sync,
    _cp_async_16,
    _cp_async_arrive_noinc,
    _cp_async_commit,
    _ex2,
    _ld_nc_f32,
    _ld_s32,
    _mul_rn,
    _policy_evict_first,
    _rcp,
    s2t_copy,
)

from . import moe_route_fold as _fold


def _s2t_copy_bcast(sSF, tSF, cta_group, sf_dtype):
    """``ptx_helpers.s2t_copy`` with the warpx4 replication of ``tcgen05.cp`` explicit on the shared-memory side, where
    the DSL models it on the TMEM side only."""
    tCsSF_compact = cute.filter_zeros(sSF)
    tCtSF_compact = cute.filter_zeros(tSF)
    op = tcgen05.Cp4x32x128bOp(cta_group)
    copy_atom_s2t = cute.make_copy_atom(op, sf_dtype)
    tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
    thr_copy_s2t = tiled_copy_s2t.get_slice(0)
    tCsSF_compact = tcgen05.append_s2t_broadcast_mode(op, tCsSF_compact)
    tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
    tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
    tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
    return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t


TILE_M = 128
TILE_N = 8
SF_VEC = 16
SF_ATOM_K = 4 * SF_VEC  # K of one 128x4 scale atom (4 TMEM columns)
EPI_WARP0 = 4
EPI_BAR = 1  # named barrier of the four epilogue warps
NUM_ACC = 2
TILE_K = 512
NUM_STAGES = 5
CTAS_PER_SM = 1
LOG2E = 1.4426950216293334961  # fp32 of the cubin's 1 / ln 2
RCP6 = 0.16666667163372039795  # fp32(1 / 6)
NEG_FLT_MAX = -3.4028234663852886e38
MX_SF_VEC = 32
MX_TILE_K = 256
MX_NUM_STAGES = 10
RCP448 = 0.0022321429569274187  # fp32(1 / 448)


def _cp_async_4(dst: Int32, src: Int64) -> None:
    cute.arch.inline_ptx(
        "cp.async.ca.shared.global [{$r0}], [{$r1}], 4;", read_only_args=[dst, src]
    )


def _st_global_u8(addr: Int64, v) -> None:
    cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.u16.u32 t, {$r1}; st.global.u8 [{$r0}], t; }", read_only_args=[addr, v]
    )


def _st_global_u32(addr: Int64, v) -> None:
    cute.arch.inline_ptx("st.global.u32 [{$r0}], {$r1};", read_only_args=[addr, v])


def _shfl_down_b32(v: Int32, offset: int) -> Int32:
    return cute.arch.inline_ptx(
        f"shfl.sync.down.b32 {{$w0}}, {{$r0}}, {offset}, 31, 0xffffffff;",
        write_only_types=[Int32],
        read_only_args=[v],
    )


def _fma_rn(a, b, c):
    return cute.arch.inline_ptx(
        "fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};",
        write_only_types=[cutlass.Float32],
        read_only_args=[a, b, c],
    )


def _clamp_f32(x, lo, hi):
    """min(max(x, lo), hi)."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 t; max.f32 t, {$r0}, {$r1}; min.f32 {$w0}, t, {$r2}; }",
        write_only_types=[cutlass.Float32],
        read_only_args=[x, lo, hi],
    )


def _abs_max_bfly(x, off: int):
    """max(x, shfl.bfly(x, off)) of non-negative x."""
    return cute.arch.inline_ptx(
        f"{{ .reg .f32 t; shfl.sync.bfly.b32 t, {{$r0}}, {off}, 0x1f, 0xffffffff; max.f32 {{$w0}}, {{$r0}}, t; }}",
        write_only_types=[cutlass.Float32],
        read_only_args=[x],
    )


def _max_f32(a, b):
    return cute.arch.inline_ptx(
        "max.f32 {$w0}, {$r0}, {$r1};", write_only_types=[cutlass.Float32], read_only_args=[a, b]
    )


@dsl_user_op
def _tcgen05_after_sync(*, loc=None, ip=None) -> None:
    _asm(None, [], "tcgen05.fence::after_thread_sync;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _tcgen05_before_sync(*, loc=None, ip=None) -> None:
    _asm(None, [], "tcgen05.fence::before_thread_sync;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _tmem_ld_16x256b_pair(a0: Int32, a1: Int32, *, loc=None, ip=None):
    """Two tcgen05.ld 16x256b (x1, 8 columns) at TMEM addresses a0 and a1, then the wait: lane l gets, per load,
    rows l / 4 (words 0, 1) and l / 4 + 8 (words 2, 3) of columns 2 (l % 4) and 2 (l % 4) + 1."""
    out = _asm(
        _struct(8),
        [_i32(a0, loc, ip), _i32(a1, loc, ip)],
        "tcgen05.ld.sync.aligned.16x256b.x1.b32 {$0, $1, $2, $3}, [$8];\n\t"
        "tcgen05.ld.sync.aligned.16x256b.x1.b32 {$4, $5, $6, $7}, [$9];\n\t"
        "tcgen05.wait::ld.sync.aligned;",
        ",".join(["=r"] * 8) + ",r,r,~{memory}",
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(
            llvm.bitcast(
                T.f32(), llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip), loc=loc, ip=ip
            )
        )
        for i in range(8)
    )


def _abs_f32(x):
    return cute.arch.inline_ptx(
        "abs.f32 {$w0}, {$r0};", write_only_types=[cutlass.Float32], read_only_args=[x]
    )


def _e4m3_bits(x):
    """E4M3 (nearest even, saturating) of x as 0..255."""
    return cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, 0f00000000, {$r0}; cvt.u32.u16 {$w0}, t; }",
        write_only_types=[Int32],
        read_only_args=[x],
    ) & Int32(0xFF)


def _e4m3_to_f32(b):
    return cute.arch.inline_ptx(
        "{ .reg .b16 t, l, u; .reg .b32 h; cvt.u16.u32 t, {$r0}; cvt.rn.f16x2.e4m3x2 h, t; mov.b32 {l, u}, h;"
        " cvt.f32.f16 {$w0}, l; }",
        write_only_types=[cutlass.Float32],
        read_only_args=[b],
    )


def _e2m1x2(hi, lo):
    """One byte of two E2M1 codes (lo in the low nibble), nearest even, saturating."""
    return cute.arch.inline_ptx(
        "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, {$r0}, {$r1}; cvt.u32.u8 {$w0}, t; }",
        write_only_types=[Int32],
        read_only_args=[hi, lo],
    )


def _e4m3x2_bits(hi, lo):
    """Two E4M3 bytes (lo in the low byte), nearest even, saturating, as 0..65535."""
    return cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, {$r0}, {$r1}; cvt.u32.u16 {$w0}, t; }",
        write_only_types=[Int32],
        read_only_args=[hi, lo],
    )


def _ue8m0_rp(x):
    """UE8M0 of x >= 0, rounded toward +inf, saturating, as 0..255."""
    return cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.rp.satfinite.ue8m0x2.f32 t, 0f00000000, {$r0}; cvt.u32.u16 {$w0}, t; }",
        write_only_types=[Int32],
        read_only_args=[x],
    ) & Int32(0xFF)


def _ue8m0_rcp(e):
    """2^(127 - e) as FP32 (the reciprocal of the UE8M0 scale e), for 1 <= e <= 253; e = 0: 2^127."""
    return cute.arch.inline_ptx(
        "{ .reg .s32 t; .reg .pred z; sub.s32 t, 254, {$r0}; setp.eq.s32 z, {$r0}, 0; selp.s32 t, 254, t, z;"
        " shl.b32 t, t, 23; mov.b32 {$w0}, t; }",
        write_only_types=[cutlass.Float32],
        read_only_args=[e],
    )


def _zero_to(x, alt):
    """x == 0 ? alt : x."""
    return cute.arch.inline_ptx(
        "{ .reg .pred z; setp.eq.f32 z, {$r0}, 0f00000000; selp.f32 {$w0}, {$r1}, {$r0}, z; }",
        write_only_types=[cutlass.Float32],
        read_only_args=[x, alt],
    )


def _st_shared_f32(addr: Int32, v) -> None:
    cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


def _ld_shared_f32(addr: Int32):
    return cute.arch.inline_ptx(
        "ld.shared.f32 {$w0}, [{$r0}];", write_only_types=[cutlass.Float32], read_only_args=[addr]
    )


def _st_global_u16(addr: Int64, v) -> None:
    cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.u16.u32 t, {$r1}; st.global.u16 [{$r0}], t; }", read_only_args=[addr, v]
    )


def _sel_f32(p, a, b):
    """p != 0 ? a : b."""
    return cute.arch.inline_ptx(
        "{ .reg .pred q; setp.ne.s32 q, {$r0}, 0; selp.f32 {$w0}, {$r1}, {$r2}, q; }",
        write_only_types=[cutlass.Float32],
        read_only_args=[p, a, b],
    )


class LowMBlockScaledBase:
    """The tile walk and block-scaled MMA shared by the CuTe low-M FC1 and FC2."""

    @cute.jit
    def _unit(self, t, m_tiles):
        """(token tile, m tile) of unit t, token-tile major."""
        y = t // m_tiles
        mt = t % m_tiles
        return y, mt

    def _make_tiled_mma(self, n: int):
        if self.sm107_mma:
            import cutlass.utils.rubin_helpers as sm107_utils

            return sm107_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.sf_dtype,
                self.sf_vec,
                tcgen05.CtaGroup.ONE,
                (TILE_M, n, self.mma_k),
            )
        return sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec,
            tcgen05.CtaGroup.ONE,
            (TILE_M, n),
        )


class MoeLowMFc1Nvfp4(LowMBlockScaledBase):
    """Routed NVFP4 (``mx``: MXFP4 x MXFP8) gated FC1, tile 128 (gated weight rows) x 8 (rows) x ``tile_k``,
    ``num_stages`` K stages."""

    def __init__(
        self,
        hidden: int,
        inter: int,
        tile_k: int = TILE_K,
        num_stages: int = NUM_STAGES,
        ctas_per_sm: int = CTAS_PER_SM,
        clamp: bool = True,
        use_pdl: bool = True,
        mma_k: int = 128,
        mx: bool = False,
        release_kt: int = 0,
        last_wave_pdl: bool = True,
        route_fold: bool = False,
        fold_n: int = 2,
        tmem_fences: bool = False,
        single_unit: bool = False,
    ):
        sf_vec = MX_SF_VEC if mx else SF_VEC
        # the routing folded into the prologue (moe_route_fold); fold_n is its dynamic split size (2 or 4 ranks)
        self.route_fold = route_fold
        self.fold_n = fold_n
        # tcgen05 fences around every TMEM accumulator hand-off between the MMA and epilogue warps
        self.tmem_fences = tmem_fences
        # a grid of one block per unit: a running block takes its own unit only (the host checks the grid)
        self.single_unit = single_unit
        # mx: the K halves accumulate separately and the epilogue adds them in FP32, as the cubins' split-K
        split_k = 2 if mx else 1
        if (hidden // tile_k) % split_k != 0:
            raise ValueError(f"unsupported split-K {split_k} for {hidden // tile_k} K tiles")
        if mma_k not in ((64,) if mx else (64, 128)):
            raise ValueError(f"unsupported MMA K {mma_k}")
        if tile_k not in (256, 512) or hidden % tile_k != 0:
            raise ValueError(f"unsupported K tile {tile_k} for hidden {hidden}")
        if (2 * inter) % TILE_M != 0 or inter % (4 * sf_vec) != 0:
            raise ValueError(f"unsupported intermediate size {inter}")
        self.mx = mx
        self.sf_vec = sf_vec
        self.split_k = split_k
        self.acc_cols = TILE_N * split_k  # TMEM columns of one unit's accumulators
        self.mma_k = mma_k
        # the SM 10.7 MMAs (NVFP4 K 128, MX K 64), whose scales go to TMEM with the explicit warpx4 replication
        self.sm107_mma = mma_k == (64 if mx else 128)
        self.use_pdl = use_pdl
        self.clamp = clamp
        # the dependent launch fires at this K tile of the last wave (last_wave_pdl) or of each CTA's first unit
        self.release_kt = release_kt
        self.last_wave_pdl = last_wave_pdl
        self.hidden = hidden
        self.inter = inter
        self.tile_k = tile_k
        self.k_tiles = hidden // tile_k
        self.m_tiles = 2 * inter // TILE_M
        self.groups = inter // (4 * sf_vec)  # 8x4 scale groups per output row
        self.num_stages = num_stages
        self.ctas_per_sm = ctas_per_sm
        self.cta_group = tcgen05.CtaGroup.ONE
        self.acc_dtype = cutlass.Float32
        self.threads_per_cta = 256
        self.sfb_n = 128  # SFB rows per stage: one whole 128-row scale atom; rows 8.. are not written and not read
        self.row_bytes = hidden if mx else hidden // 2  # activation bytes per token (E4M3 / E2M1x2)
        self.kc = tile_k // (16 if mx else 32)  # 16-byte chunks of one activation row per K tile
        self.kg = tile_k // (4 * sf_vec)  # 4-byte scale words of one activation row per K tile
        self.b_stage_bytes = TILE_N * tile_k // (1 if mx else 2)
        self.sfb_stage_bytes = self.sfb_n * (tile_k // sf_vec)

    def _setup_attributes(self):
        self.tiled_mma = self._make_tiled_mma(TILE_N)
        mma_inst_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        if mma_inst_k != self.mma_k:
            raise ValueError(f"tiled MMA K {mma_inst_k} != {self.mma_k}")
        # 4 TMEM columns per 128x4 scale atom (K 4 sf_vec), room for one atom per MMA in any case
        slots = max(self.tile_k // (4 * self.sf_vec), self.tile_k // self.mma_k)
        self.num_sfa_tmem_cols = (TILE_M // 32) * slots
        self.num_sfb_tmem_cols = (self.sfb_n // 32) * slots
        total = NUM_ACC * self.acc_cols + self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        cols = 32
        while cols < total:
            cols *= 2
        self.num_tmem_cols = cols
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        tiler = (TILE_M, TILE_N, self.tile_k)
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, tiler, self.a_dtype, self.num_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, tiler, self.b_dtype, self.num_stages
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, tiler, self.sf_vec, self.num_stages
        )
        self.tiled_mma_sfb = self._make_tiled_mma(self.sfb_n)
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma_sfb, (TILE_M, self.sfb_n, self.tile_k), self.sf_vec, self.num_stages
        )

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        wsf_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        xsf_addr: Int64,
        p2t_addr: Int64,
        h_addr: Int64,
        hsf_addr: Int64,
        sg_addr: Int64,
        sc_addr: Int64,
        clamp_addr: Int64,
        cta_batch_addr: Int64,
        cta_limit_addr: Int64,
        num_ctas_addr: Int64,
        max_ctas: Int32,
        max_rows: Int32,
        fold_hi_addr: Int64,
        fold_sc_addr: Int64,
        fold_tables_addr: Int64,
        fold_ids_addr: Int64,
        fold_wts_addr: Int64,
        fold_flag_addr: Int64,
        fold_m: Int32,
        fold_rank: Int32,
        fold_width: Int32,
        fold_rsf: cutlass.Float32,
        problem: tuple,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        """problem = (2 I, H, E); ``grid_ctas`` persistent CTAs over tables of ``max_ctas`` token tiles and ``max_rows``
        permuted rows."""
        m2, k, e = problem
        w = cute.make_tensor(w_ptr, cute.make_ordered_layout((m2, k, e), order=(1, 0, 2)))
        b_probe = cute.make_tensor(
            x_ptr, cute.make_ordered_layout((TILE_N, self.tile_k, 1), order=(1, 0, 2))
        )
        self.a_dtype = w_ptr.value_type
        self.b_dtype = x_ptr.value_type
        self.sf_dtype = wsf_ptr.value_type
        self.a_major_mode = cutlass.utils.LayoutEnum.from_tensor(w).mma_major_mode()
        self.b_major_mode = cutlass.utils.LayoutEnum.from_tensor(b_probe).mma_major_mode()
        wsf = cute.make_tensor(
            wsf_ptr, blockscaled_utils.tile_atom_to_shape_SF(w.shape, self.sf_vec)
        )
        self._setup_attributes()
        tiled_mma = self.tiled_mma
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            w,
            a_smem_layout,
            (TILE_M, TILE_N, self.tile_k),
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            wsf,
            sfa_smem_layout,
            (TILE_M, TILE_N, self.tile_k),
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        self.tma_bytes_a = cute.size_in_bytes(self.a_dtype, a_smem_layout) + cute.size_in_bytes(
            self.sf_dtype, sfa_smem_layout
        )
        self.kernel(
            tiled_mma,
            self.tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_sfa,
            tma_tensor_sfa,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            x_ptr.toint(),
            xsf_addr,
            p2t_addr,
            h_addr,
            hsf_addr,
            sg_addr,
            sc_addr,
            clamp_addr,
            cta_batch_addr,
            cta_limit_addr,
            num_ctas_addr,
            max_ctas,
            max_rows,
            fold_hi_addr,
            fold_sc_addr,
            fold_tables_addr,
            fold_ids_addr,
            fold_wts_addr,
            fold_flag_addr,
            fold_m,
            fold_rank,
            fold_width,
            fold_rsf,
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=self.ctas_per_sm,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        x_addr: Int64,
        xsf_addr: Int64,
        p2t_addr: Int64,
        h_addr: Int64,
        hsf_addr: Int64,
        sg_addr: Int64,
        sc_addr: Int64,
        clamp_addr: Int64,
        cta_batch_addr: Int64,
        cta_limit_addr: Int64,
        num_ctas_addr: Int64,
        max_ctas: Int32,
        max_rows: Int32,
        fold_hi_addr: Int64,
        fold_sc_addr: Int64,
        fold_tables_addr: Int64,
        fold_ids_addr: Int64,
        fold_wts_addr: Int64,
        fold_flag_addr: Int64,
        fold_m: Int32,
        fold_rank: Int32,
        fold_width: Int32,
        fold_rsf: cutlass.Float32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        m_tiles = self.m_tiles
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_sfa)

        Stages = self.num_stages

        @cute.struct
        class SharedStorage:
            ab_bars: cute.struct.MemRange[cutlass.Int64, Stages * 2]
            b_full_bars: cute.struct.MemRange[cutlass.Int64, Stages]
            acc_bars: cute.struct.MemRange[cutlass.Int64, NUM_ACC * 2]
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32
            # mx: 16-column maxima per (accumulator, epilogue warp, token row) for the 32-column scale groups
            amax: cute.struct.MemRange[cutlass.Float32, NUM_ACC * 4 * TILE_N]

        @cute.struct
        class SharedStorageFold:
            ab_bars: cute.struct.MemRange[cutlass.Int64, Stages * 2]
            b_full_bars: cute.struct.MemRange[cutlass.Int64, Stages]
            acc_bars: cute.struct.MemRange[cutlass.Int64, NUM_ACC * 2]
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32
            amax: cute.struct.MemRange[cutlass.Float32, NUM_ACC * 4 * TILE_N]
            # the routing fold's words (moe_route_fold.SMEM_WORDS)
            fold: cute.struct.MemRange[cutlass.Int32, _fold.SMEM_WORDS]

        smem = cutlass.utils.SmemAllocator()
        fold_base = Int32(0)
        if cutlass.const_expr(self.route_fold):
            storage = smem.allocate(SharedStorageFold)
            fold_base = storage.fold.data_ptr().toint()
        else:
            storage = smem.allocate(SharedStorage)
        # Full barriers: ab_full for the weight TMA (1 thread), b_full for the activation cp.async (32 threads).
        ab_pipeline = PipelineAsync.create(
            barrier_storage=storage.ab_bars.data_ptr(),
            num_stages=Stages,
            producer_group=CooperativeGroup(Agent.Thread, 1),
            consumer_group=CooperativeGroup(Agent.Thread),
            defer_sync=True,
        )
        ab_full = ab_pipeline.sync_object_full.barrier_storage
        ab_empty = ab_pipeline.sync_object_empty.barrier_storage
        b_full = storage.b_full_bars.data_ptr()
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_bars.data_ptr(),
            num_stages=NUM_ACC,
            producer_group=CooperativeGroup(Agent.Thread),
            consumer_group=CooperativeGroup(Agent.Thread, 128),
            defer_sync=True,
        )
        acc_full = acc_pipeline.sync_object_full.barrier_storage
        acc_empty = acc_pipeline.sync_object_empty.barrier_storage
        tmem_bar = storage.tmem_bar.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr
        sA = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.b_dtype,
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
        sb_base = sB.iterator.toint()
        sfb_base = sSFB.iterator.toint()
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(tmem_bar, 32 + 128)
                for i in cutlass.range_constexpr(Stages):
                    cute.arch.mbarrier_init(b_full + i, 32)
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_sfa)
        if cutlass.const_expr(self.route_fold):
            if tidx < 16:
                _st_shared(fold_base + (_fold.BITS_OFF + tidx) * 4, Int32(0))
        pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=None)
        cute.arch.barrier()
        # TMEM is allocated before the dependency wait
        if warp_idx == 2:
            cute.arch.alloc_tmem(self.num_tmem_cols, tmem_base_smem_ptr)
            cute.arch.mbarrier_arrive(tmem_bar)
            cute.arch.relinquish_tmem_alloc_permit()
        elif warp_idx >= EPI_WARP0:
            cute.arch.mbarrier_arrive(tmem_bar)

        y0 = cutlass.min(bidx // m_tiles, max_ctas - 1)
        lane0 = cute.arch.lane_idx()

        # Routing tables, activations and their scales come from the previous grid.
        cute.arch.griddepcontrol_wait()
        # The first unit's table entries load beside the tile count; they are used only once the count shows the unit.
        e0_spec = Int32(0)
        lim0_spec = Int32(0)
        tok0_spec = Int32(0)
        if cutlass.const_expr(self.route_fold):
            # routing from the router's keys; the grid's last (idle) CTA writes the full tables and the FC2 flag
            _fold.fold_rows(fold_hi_addr, fold_m, fold_base, warp_idx, lane0)
            cute.arch.barrier()
            if warp_idx == 0:
                _fold.fold_mine(fold_m, fold_rank, y0, fold_base, lane0, self.fold_n)
            cute.arch.barrier()
            n_ctas = _ld_shared(fold_base + _fold.MINE_OFF * 4)
            e0_spec = _ld_shared(fold_base + (_fold.MINE_OFF + 1) * 4)
            lim0_spec = _ld_shared(fold_base + (_fold.MINE_OFF + 2) * 4)
            tok0_spec = _ld_shared(fold_base + (_fold.MINE_OFF + 4 + lane0 % 8) * 4)
            if bidx == gdx - 1:
                # the writer has no unit: it releases the dependent FC2 first, which reads the tables behind the flag
                cute.arch.griddepcontrol_launch_dependents()
                _fold.fold_writer(fold_m, fold_rank, fold_rsf, fold_sc_addr, fold_base, fold_tables_addr, fold_width,
                                  fold_ids_addr, fold_wts_addr, fold_flag_addr, warp_idx, lane0, self.fold_n)  # noqa: E501 # fmt: skip
        else:
            n_ctas = _ld_s32(num_ctas_addr)
            if warp_idx == 0:
                e0_spec = _ld_s32(cta_batch_addr + Int64(y0) * 4)
            elif warp_idx == 1:
                lim0_spec = _ld_s32(cta_limit_addr + Int64(y0) * 4)
                tok0_spec = _ld_s32(
                    p2t_addr + Int64(cutlass.min(y0 * TILE_N + lane0 % 8, max_rows - 1)) * 4
                )
        num_tiles = n_ctas * m_tiles
        run_cta = Int32(1)
        if bidx >= num_tiles:
            run_cta = Int32(0)
            if warp_idx == 0:
                cute.arch.griddepcontrol_launch_dependents()
        if run_cta != 0:
            if cutlass.const_expr(self.single_unit):
                # the unit loops below run once, on unit bidx
                num_tiles = Int32(1)
                gdx = Int32(1)
            if warp_idx == 0:
                self.load_a(
                    ab_full,
                    ab_empty,
                    tma_atom_a,
                    mA_mkl,
                    sA,
                    tma_atom_sfa,
                    mSFA_mkl,
                    sSFA,
                    tiled_mma,
                    cluster_layout_vmnk,
                    cta_batch_addr,
                    e0_spec,
                    bidx,
                    gdx,
                    num_tiles,
                )
            elif warp_idx == 1:
                self.load_b(
                    b_full,
                    ab_empty,
                    sb_base,
                    sfb_base,
                    x_addr,
                    xsf_addr,
                    p2t_addr,
                    cta_limit_addr,
                    lim0_spec,
                    tok0_spec,
                    bidx,
                    gdx,
                    num_tiles,
                )
            elif warp_idx == 2:
                self.mma(
                    ab_full,
                    b_full,
                    ab_empty,
                    acc_full,
                    acc_empty,
                    tmem_base_smem_ptr,
                    tiled_mma,
                    sA,
                    sB,
                    sSFA,
                    sSFB,
                    sfa_smem_layout_staged,
                    sfb_smem_layout_staged,
                    bidx,
                    gdx,
                    num_tiles,
                )
            elif warp_idx >= EPI_WARP0:
                if cutlass.const_expr(self.mx):
                    self.epilogue_mx(
                        acc_full,
                        acc_empty,
                        tmem_bar,
                        tmem_base_smem_ptr,
                        h_addr,
                        hsf_addr,
                        clamp_addr,
                        cta_batch_addr,
                        cta_limit_addr,
                        storage.amax.data_ptr().toint(),
                        tidx - EPI_WARP0 * 32,
                        bidx,
                        gdx,
                        num_tiles,
                    )
                else:
                    self.epilogue(
                        acc_full,
                        acc_empty,
                        tmem_bar,
                        tmem_base_smem_ptr,
                        tiled_mma,
                        h_addr,
                        hsf_addr,
                        sg_addr,
                        sc_addr,
                        clamp_addr,
                        cta_batch_addr,
                        cta_limit_addr,
                        tidx - EPI_WARP0 * 32,
                        bidx,
                        gdx,
                        num_tiles,
                        e0_spec,
                        lim0_spec,
                    )
        else:
            # a CTA without units frees the TMEM it allocated before the dependency wait
            if warp_idx == 2:
                tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
                cute.arch.dealloc_tmem(tmem_ptr, self.num_tmem_cols)
        return

    @cute.jit
    def load_a(
        self,
        ab_full,
        ab_empty,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        sA: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        sSFA: cute.Tensor,
        tiled_mma: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        cta_batch_addr: Int64,
        e0: Int32,
        bidx: Int32,
        gdx: Int32,
        num_tiles: Int32,
    ):
        """Weights + scales of the unit's expert and m tile, one K tile per stage."""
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
        st = make_pipeline_state(PipelineUserType.Producer, self.num_stages)
        wp = _policy_evict_first()
        first = 0 if cutlass.const_expr(self.single_unit) else bidx
        for unit in cutlass.range(first, num_tiles, gdx, unroll=1):
            t = bidx if cutlass.const_expr(self.single_unit) else unit
            ya, mt = self._unit(t, self.m_tiles)
            ey = e0
            if t != bidx:
                ey = _ld_s32(cta_batch_addr + Int64(ya) * 4)
            for kt in cutlass.range(self.k_tiles, unroll=1):
                cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(ab_full + st.index, self.tma_bytes_a)
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, mt, kt, ey)],
                    tAsA[(None, st.index)],
                    tma_bar_ptr=ab_full + st.index,
                    cache_policy=wp,
                )
                cute.copy(
                    tma_atom_sfa,
                    tAgSFA[(None, mt, kt, ey)],
                    tAsSFA[(None, st.index)],
                    tma_bar_ptr=ab_full + st.index,
                    cache_policy=wp,
                )
                if cutlass.const_expr(self.last_wave_pdl):
                    if t + gdx >= num_tiles:
                        if kt == self.release_kt:
                            cute.arch.griddepcontrol_launch_dependents()
                else:
                    if t == bidx:
                        if kt == self.release_kt:
                            cute.arch.griddepcontrol_launch_dependents()
                st.advance()
        cute.arch.griddepcontrol_launch_dependents()  # a CTA without units (a repeat is a no-op)

    @cute.jit
    def load_b(
        self,
        ab_full,
        ab_empty,
        sb_base: Int32,
        sfb_base: Int32,
        x_addr: Int64,
        xsf_addr: Int64,
        p2t_addr: Int64,
        cta_limit_addr: Int64,
        lim0: Int32,
        tok0: Int32,
        bidx: Int32,
        gdx: Int32,
        num_tiles: Int32,
    ):
        """Gathers the token tile's activation rows (permuted index -> token) and their scales into the stage by
        cp.async, then arms the stage's full barrier with one arrival; rows past the tile's limit are not loaded."""
        lane = cute.arch.lane_idx()
        n = lane % 8
        q4 = lane // 8
        hb = self.row_bytes
        hs = self.hidden // self.sf_vec
        st = make_pipeline_state(PipelineUserType.Producer, self.num_stages)
        first = 0 if cutlass.const_expr(self.single_unit) else bidx
        for unit in cutlass.range(first, num_tiles, gdx, unroll=1):
            t = bidx if cutlass.const_expr(self.single_unit) else unit
            y, _mtb = self._unit(t, self.m_tiles)
            limit = lim0
            if t != bidx:
                limit = _ld_s32(cta_limit_addr + Int64(y) * 4)
            r = y * TILE_N + n
            tok = Int32(-1)
            if r < limit:
                tok = tok0
                if t != bidx:
                    tok = _ld_s32(p2t_addr + Int64(r) * 4)
            src = x_addr + Int64(tok) * Int64(hb)
            ssrc = xsf_addr + Int64(tok) * Int64(hs)
            for kt in cutlass.range(self.k_tiles, unroll=1):
                cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                sb = sb_base + st.index * self.b_stage_bytes
                sfb = sfb_base + st.index * self.sfb_stage_bytes
                if tok >= 0:
                    for i in cutlass.range_constexpr(self.kc // 4):
                        c = q4 + 4 * i
                        _cp_async_16(
                            sb + (c // 8) * 1024 + n * 128 + (((c % 8) ^ n) * 16),
                            src + Int64(kt * (self.tile_k // (1 if self.mx else 2)) + c * 16),
                        )
                    for i in cutlass.range_constexpr((self.kg + 3) // 4):
                        g = q4 + 4 * i
                        if g < self.kg:
                            _cp_async_4(
                                sfb + g * 512 + n * 16, ssrc + Int64(kt * (self.kg * 4) + g * 4)
                            )
                _cp_async_commit()
                _cp_async_arrive_noinc((ab_full + st.index).toint())
                st.advance()

    @cute.jit
    def mma(
        self,
        ab_full,
        b_full,
        ab_empty,
        acc_full,
        acc_empty,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        sSFA: cute.Tensor,
        sSFB: cute.Tensor,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        bidx: Int32,
        gdx: Int32,
        num_tiles: Int32,
    ):
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, TILE_N))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
        sfa_col = NUM_ACC * self.acc_cols
        sfb_col = sfa_col + self.num_sfa_tmem_cols
        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            tiled_mma.shape_mnk,
            self.sf_vec,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            tiled_mma.shape_mnk,
            self.sf_vec,
            cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + sfa_col, dtype=self.sf_dtype), tCtSFA_layout
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + sfb_col, dtype=self.sf_dtype), tCtSFB_layout
        )
        if cutlass.const_expr(self.sm107_mma):
            copy_sfa, tCsSFA_s2t, tCtSFA_s2t = _s2t_copy_bcast(
                sSFA, tCtSFA, self.cta_group, self.sf_dtype
            )
            copy_sfb, tCsSFB_s2t, tCtSFB_s2t = _s2t_copy_bcast(
                sSFB, tCtSFB, self.cta_group, self.sf_dtype
            )
        else:
            copy_sfa, tCsSFA_s2t, tCtSFA_s2t = s2t_copy(sSFA, tCtSFA, self.cta_group, self.sf_dtype)
            copy_sfb, tCsSFB_s2t, tCtSFB_s2t = s2t_copy(sSFB, tCtSFB, self.cta_group, self.sf_dtype)
        num_kphases = cute.size(tCrA, mode=[2])
        ab_st = make_pipeline_state(PipelineUserType.Consumer, self.num_stages)
        acc_st = make_pipeline_state(PipelineUserType.Producer, NUM_ACC)
        n_done = Int32(0)
        first = 0 if cutlass.const_expr(self.single_unit) else bidx
        for _t in cutlass.range(first, num_tiles, gdx, unroll=1):
            cute.arch.mbarrier_wait(acc_empty + acc_st.index, acc_st.phase)
            if cutlass.const_expr(self.tmem_fences):
                _tcgen05_after_sync()
            for half in cutlass.range_constexpr(self.split_k):
                # each K part (split_k 2: the contiguous halves) into its own fresh accumulator
                tCtAcc = cute.make_tensor(
                    tmem_ptr + acc_st.index * self.acc_cols + half * TILE_N, tCtAcc_fake.layout
                )
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for _kt in cutlass.range(self.k_tiles // self.split_k, unroll=1):
                    cute.arch.mbarrier_wait(b_full + ab_st.index, ab_st.phase)
                    # the activation rows and scales were written by cp.async (generic proxy)
                    _fence_proxy_async_smem()
                    cute.copy(
                        copy_sfb, tCsSFB_s2t[(None, None, None, None, ab_st.index)], tCtSFB_s2t
                    )
                    cute.arch.mbarrier_wait(ab_full + ab_st.index, ab_st.phase)
                    cute.copy(
                        copy_sfa, tCsSFA_s2t[(None, None, None, None, ab_st.index)], tCtSFA_s2t
                    )
                    for kp in cutlass.range(num_kphases, unroll_full=True):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, kp, ab_st.index)],
                            tCrB[(None, None, kp, ab_st.index)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(ab_empty + ab_st.index, None, self.cta_group)
                    ab_st.advance()
            with cute.arch.elect_one():
                tcgen05.commit(acc_full + acc_st.index, None, self.cta_group)
            acc_st.advance()
            n_done = n_done + Int32(1)
        # wait for the epilogue's tcgen05.ld of the last slots, then free TMEM without a trailing CTA barrier
        drain = n_done
        if drain > Int32(NUM_ACC):
            drain = Int32(NUM_ACC)
        u_start = n_done - drain
        for d in cutlass.range(drain, unroll=1):
            u = u_start + d
            cute.arch.mbarrier_wait(
                acc_empty + (u % Int32(NUM_ACC)), (u // Int32(NUM_ACC)) & Int32(1)
            )
        if cutlass.const_expr(self.tmem_fences):
            _tcgen05_after_sync()
        cute.arch.dealloc_tmem(tmem_ptr, self.num_tmem_cols)

    @cute.jit
    def epilogue(
        self,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        h_addr: Int64,
        hsf_addr: Int64,
        sg_addr: Int64,
        sc_addr: Int64,
        clamp_addr: Int64,
        cta_batch_addr: Int64,
        cta_limit_addr: Int64,
        epi_tid: Int32,
        bidx: Int32,
        gdx: Int32,
        num_tiles: Int32,
        fold_e0: Int32,
        fold_lim0: Int32,
    ):
        """Epilogue warp w reads TMEM lanes 32 w .. 32 w + 31 (up and gate rows), runs the gated SwiGLU and quantizes
        each 16-column group (``mx``: 32-column groups across a warp pair, which swap maxima through shared memory)."""
        cute.arch.mbarrier_wait(tmem_bar, 0)
        tmem_raw = _ld_shared(_smem_addr(tmem_base_smem_ptr))
        wq = (
            epi_tid // 32
        )  # TMEM lane quadrant of this warp = 16-column scale group of the output tile
        lane = cute.arch.lane_idx()
        quad = lane % 4  # token rows 2 quad, 2 quad + 1 of the tile
        prow = lane // 4  # output column pair 16 wq + 2 prow, + 1
        lane_addr = ((tmem_raw >> 16) + wq * 32) << 16
        ih = self.inter // 2
        acc_st = make_pipeline_state(PipelineUserType.Consumer, NUM_ACC)
        first = 0 if cutlass.const_expr(self.single_unit) else bidx
        for unit in cutlass.range(first, num_tiles, gdx, unroll=1):
            t = bidx if cutlass.const_expr(self.single_unit) else unit
            y, mt = self._unit(t, self.m_tiles)
            if cutlass.const_expr(self.route_fold):
                # one unit per CTA (t == bidx): its expert and limit from the fold
                ey = fold_e0
                limit = fold_lim0
            else:
                ey = _ld_s32(cta_batch_addr + Int64(y) * 4)
                limit = _ld_s32(cta_limit_addr + Int64(y) * 4)
            a = _ld_nc_f32(sg_addr + Int64(ey) * 4)
            c = _ld_nc_f32(sc_addr + Int64(ey) * 4)
            c1 = _mul_rn(cutlass.Float32(LOG2E), a)  # (alpha * log2 e) * scaleGate, alpha = 1
            a0 = _mul_rn(cutlass.Float32(0.0), a)  # beta * scaleGate, beta = 0
            lim = cutlass.Float32(0.0)
            if cutlass.const_expr(self.clamp):
                lim = _ld_nc_f32(clamp_addr + Int64(ey) * 4)
            cute.arch.mbarrier_wait(acc_full + acc_st.index, acc_st.phase)
            _tcgen05_after_sync()
            col = (tmem_raw & 0xFFFF) + acc_st.index * self.acc_cols
            v = _tmem_ld_16x256b_pair(lane_addr | col, (lane_addr + (16 << 16)) | col)
            cute.arch.fence_view_async_tmem_load()
            if cutlass.const_expr(self.tmem_fences):
                _tcgen05_before_sync()
            cute.arch.mbarrier_arrive(acc_empty + acc_st.index)
            acc_st.advance()
            for j in cutlass.range_constexpr(2):
                # (up, gate) of the two up rows: v[j], v[2 + j] (load 0) and v[4 + j], v[6 + j] (load 1)
                hs = []
                for u in cutlass.range_constexpr(2):
                    x0 = v[4 * u + j]
                    x1 = v[4 * u + 2 + j]
                    if cutlass.const_expr(self.clamp):
                        x0 = _clamp_f32(x0, -lim, lim)
                        x1 = _clamp_f32(x1, cutlass.Float32(NEG_FLT_MAX), lim)
                    sgm = _rcp(_add_rn(_ex2(-_mul_rn(x1, c1)), cutlass.Float32(1.0)))
                    gs = _mul_rn(x1, sgm)
                    hs.append(_mul_rn(_fma_rn(x0, a, a0), gs))
                # |h c| = |h| c (c >= 0)
                amax = _max_f32(_abs_f32(_mul_rn(hs[0], c)), _abs_f32(_mul_rn(hs[1], c)))
                for off in cutlass.range_constexpr(3):
                    amax = _abs_max_bfly(amax, 4 << off)
                sfb = _e4m3_bits(_mul_rn(amax, cutlass.Float32(RCP6)))
                sff = _e4m3_to_f32(sfb)
                osc = _sel_f32(sfb, _rcp(sff), cutlass.Float32(0.0))  # sfb != 0 <=> scale != 0
                byte = _e2m1x2(_mul_rn(_mul_rn(hs[1], osc), c), _mul_rn(_mul_rn(hs[0], osc), c))
                r = y * TILE_N + 2 * quad + j
                # four lanes' bytes (prow 4 i .. 4 i + 3) go out as one 32-bit store
                b0 = Int32(byte) & Int32(0xFF)
                b1 = _shfl_down_b32(b0, 4)
                b2 = _shfl_down_b32(b0, 8)
                b3 = _shfl_down_b32(b0, 12)
                if r < limit:
                    if (prow & 3) == 0:
                        w32 = b0 | (b1 << Int32(8)) | (b2 << Int32(16)) | (b3 << Int32(24))
                        _st_global_u32(
                            h_addr + Int64(r) * Int64(ih) + Int64(mt * 32 + wq * 8 + prow), w32
                        )
                    if prow == 0:
                        _st_global_u8(
                            hsf_addr
                            + (Int64(r >> 3) * Int64(self.groups) + Int64(mt)) * 32
                            + Int64(r & 7) * 4
                            + Int64(wq),
                            sfb,
                        )

    @cute.jit
    def epilogue_mx(
        self,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        h_addr: Int64,
        hsf_addr: Int64,
        clamp_addr: Int64,
        cta_batch_addr: Int64,
        cta_limit_addr: Int64,
        amax_base: Int32,
        epi_tid: Int32,
        bidx: Int32,
        gdx: Int32,
        num_tiles: Int32,
    ):
        """The MXFP8 epilogue: SwiGLU with ``scale_gate`` = 1, then a UE8M0 scale of ``amax / 448`` (rounded up) per
        32-column group and token, and E4M3 values ``h * 2^-scale``."""
        cute.arch.mbarrier_wait(tmem_bar, 0)
        tmem_raw = _ld_shared(_smem_addr(tmem_base_smem_ptr))
        wq = epi_tid // 32  # 16-column quarter of the m tile's 64 output columns
        lane = cute.arch.lane_idx()
        quad = lane % 4  # token rows 2 quad, 2 quad + 1 of the tile
        prow = lane // 4  # output column pair 16 wq + 2 prow, + 1
        lane_addr = ((tmem_raw >> 16) + wq * 32) << 16
        i_cols = self.inter
        one = cutlass.Float32(1.0)
        zero = cutlass.Float32(0.0)
        c1 = cutlass.Float32(LOG2E)
        acc_st = make_pipeline_state(PipelineUserType.Consumer, NUM_ACC)
        for t in cutlass.range(bidx, num_tiles, gdx, unroll=1):
            y, mt = self._unit(t, self.m_tiles)
            limit = _ld_s32(cta_limit_addr + Int64(y) * 4)
            lim = cutlass.Float32(0.0)
            if cutlass.const_expr(self.clamp):
                ey = _ld_s32(cta_batch_addr + Int64(y) * 4)
                lim = _ld_nc_f32(clamp_addr + Int64(ey) * 4)
            buf = acc_st.index
            cute.arch.mbarrier_wait(acc_full + acc_st.index, acc_st.phase)
            _tcgen05_after_sync()
            col = (tmem_raw & 0xFFFF) + acc_st.index * self.acc_cols
            v = _tmem_ld_16x256b_pair(lane_addr | col, (lane_addr + (16 << 16)) | col)
            if cutlass.const_expr(self.split_k == 2):
                v2 = _tmem_ld_16x256b_pair(
                    lane_addr | (col + TILE_N), (lane_addr + (16 << 16)) | (col + TILE_N)
                )
                v = tuple(_add_rn(v[i], v2[i]) for i in range(8))  # K half 0 + K half 1
            cute.arch.fence_view_async_tmem_load()
            if cutlass.const_expr(self.tmem_fences):
                _tcgen05_before_sync()
            cute.arch.mbarrier_arrive(acc_empty + acc_st.index)
            acc_st.advance()
            hs = []
            wmax = []
            for j in cutlass.range_constexpr(2):
                # (up, gate) of the two up rows: v[j], v[2 + j] (load 0) and v[4 + j], v[6 + j] (load 1)
                hj = []
                for u in cutlass.range_constexpr(2):
                    x0 = v[4 * u + j]
                    x1 = v[4 * u + 2 + j]
                    if cutlass.const_expr(self.clamp):
                        x0 = _clamp_f32(x0, -lim, lim)
                        x1 = _clamp_f32(x1, cutlass.Float32(NEG_FLT_MAX), lim)
                    sgm = _rcp(_add_rn(_ex2(-_mul_rn(x1, c1)), one))
                    gs = _mul_rn(x1, sgm)
                    hj.append(_mul_rn(_fma_rn(x0, one, zero), gs))
                m = _max_f32(_abs_f32(hj[0]), _abs_f32(hj[1]))
                for off in cutlass.range_constexpr(3):
                    m = _abs_max_bfly(m, 4 << off)
                hs.append(hj)
                wmax.append(m)
                if prow == 0:
                    _st_shared_f32(amax_base + ((buf * 4 + wq) * TILE_N + 2 * quad + j) * 4, m)
            _bar_sync(Int32(EPI_BAR), 128)
            for j in cutlass.range_constexpr(2):
                other = _ld_shared_f32(
                    amax_base + ((buf * 4 + (wq ^ 1)) * TILE_N + 2 * quad + j) * 4
                )
                amax = _max_f32(wmax[j], other)
                num = _zero_to(amax, cutlass.Float32(448.0))
                sfb = _ue8m0_rp(_mul_rn(num, cutlass.Float32(RCP448)))
                enc = _ue8m0_rcp(sfb)
                pair = _e4m3x2_bits(_mul_rn(hs[j][1], enc), _mul_rn(hs[j][0], enc))
                r = y * TILE_N + 2 * quad + j
                if r < limit:
                    _st_global_u16(
                        h_addr + Int64(r) * Int64(i_cols) + Int64(mt * 64 + wq * 16 + 2 * prow),
                        pair,
                    )
                    if prow == 0:
                        if wq % 2 == 0:
                            g = mt * 2 + wq // 2  # 32-column group of the output row
                            _st_global_u8(
                                hsf_addr
                                + (Int64(r >> 3) * Int64(self.groups) + Int64(g // 4)) * 32
                                + Int64(r & 7) * 4
                                + Int64(g % 4),
                                sfb,
                            )


_COMPILED = {}


def supports(w1_shape, hidden_k_tile: int = TILE_K, mx: bool = False) -> bool:
    """Whether :func:`moe_lowm_fc1` takes uint8 gated FC1 weights [E, 2 I, H / 2] with K tile ``hidden_k_tile``."""
    _, m2, half_h = w1_shape
    h = 2 * half_h
    sf_vec = MX_SF_VEC if mx else SF_VEC
    return m2 % TILE_M == 0 and (m2 // 2) % (4 * sf_vec) == 0 and h % hidden_k_tile == 0


def moe_lowm_fc1(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    p2t: torch.Tensor,
    w1: torch.Tensor,
    w1_sf: torch.Tensor,
    scale_gate: Optional[torch.Tensor],
    scale_c: Optional[torch.Tensor],
    clamp: Optional[torch.Tensor],
    cta_batch: torch.Tensor,
    cta_limit: torch.Tensor,
    num_non_exiting: torch.Tensor,
    h_out: torch.Tensor,
    h_sf_out: torch.Tensor,
    tile_k: Optional[int] = None,
    num_stages: Optional[int] = None,
    ctas_per_sm: int = CTAS_PER_SM,
    mma_k: Optional[int] = None,
    mx: bool = False,
    release_kt: Optional[int] = None,
    last_wave_pdl: bool = True,
    reserve_sms: Optional[int] = None,
    route_fold=None,
    tmem_fences: bool = False,
    single_unit: bool = False,
) -> torch.Tensor:
    """Gated FC1 of the trtllm-gen MoE path, bit for bit the tile-8 FC1 cubin, on the MoE runner's tensors and routing
    tables; writes the valid rows of ``h_out`` and their 8x4 scales in ``h_sf_out``. ``tmem_fences`` adds tcgen05
    fences around the TMEM accumulator hand-offs; with ``single_unit`` each block of the 81-block grid of six rows
    over nine EP4 tiles takes exactly its own unit."""
    import torch

    tile_k = (MX_TILE_K if mx else TILE_K) if tile_k is None else tile_k
    num_stages = (MX_NUM_STAGES if mx else NUM_STAGES) if num_stages is None else num_stages
    tokens, row_bytes = x.shape
    mma_k = (64 if mx else 128) if mma_k is None else mma_k
    sf_vec = MX_SF_VEC if mx else SF_VEC
    e, m2, half_h2 = w1.shape
    hidden = row_bytes if mx else 2 * row_bytes
    inter = m2 // 2
    if release_kt is None:
        release_kt = max(0, hidden // tile_k - 3)
    if 2 * half_h2 != hidden or not supports(w1.shape, tile_k, mx):
        raise ValueError(
            f"unsupported FC1 shape tokens {tokens} H {hidden} 2I {m2} E {e} K tile {tile_k}"
        )
    if x_sf.numel() < tokens * (hidden // sf_vec):
        raise ValueError(f"x_sf must hold the linear [tokens, H / {sf_vec}] scales")
    out_cols = inter if mx else inter // 2
    if h_out.dim() != 2 or h_out.shape[1] != out_cols or not h_out.is_contiguous():
        raise ValueError(f"h_out must be a contiguous [padded rows, {out_cols}] byte tensor")
    if mx != (scale_gate is None and scale_c is None):
        raise ValueError("the MXFP8 FC1 takes no scale_gate / scale_c; NVFP4 needs both")
    sm_count = num_sms(x.device)
    if reserve_sms is None:
        reserve_sms = 28 if not mx and sm_count >= 192 else 0
    grid_ctas = max(1, (sm_count - reserve_sms) * ctas_per_sm)
    if single_unit and not (
        (tokens, e, hidden, inter, tile_k, mma_k) == (6, 384, 5120, 576, 512, 64)
        and (grid_ctas, num_stages, ctas_per_sm) == (81, 5, 1)
        and not mx
        and TRTLLM_ENABLE_PDL
        and release_kt == 7
        and not last_wave_pdl
        and route_fold is None
        and cta_batch.numel() == cta_limit.numel() == 9
        and (m2 // TILE_M) * cta_batch.numel() == grid_ctas
        and num_non_exiting.numel() == 1
        and tuple(w1_sf.shape) == (384, 1152, 320)
        and tuple(h_out.shape) == (72, 288)
        and x.device == w1.device == w1_sf.device == cta_batch.device
        and torch.cuda.get_device_capability(x.device) == (10, 3)
    ):
        raise ValueError("the single-unit FC1 takes the 81-block SM103 EP4 launch only")
    if route_fold is not None:
        # one unit per CTA and an idle last CTA (the writer): the host-side contract of the fold
        m_tiles = w1.shape[1] // TILE_M
        if mx or ctas_per_sm != 1 or cta_batch.numel() * m_tiles > grid_ctas - 1:
            raise ValueError(
                f"the routing fold needs <= {grid_ctas - 1} units (got {cta_batch.numel()} x {m_tiles})"
            )
    ptrs = (
        gmem_ptr(w1, cutlass.Float4E2M1FN, 32),
        gmem_ptr(w1_sf, cutlass.Float8E8M0FNU if mx else cutlass.Float8E4M3FN, 16),
        gmem_ptr(x, cutlass.Float8E4M3FN if mx else cutlass.Float4E2M1FN, 16),
    )
    addrs = (
        Int64(x_sf.data_ptr()),
        Int64(p2t.data_ptr()),
        Int64(h_out.data_ptr()),
        Int64(h_sf_out.data_ptr()),
        Int64(scale_gate.data_ptr() if scale_gate is not None else 0),
        Int64(scale_c.data_ptr() if scale_c is not None else 0),
        Int64(clamp.data_ptr() if clamp is not None else 0),
        Int64(cta_batch.data_ptr()),
        Int64(cta_limit.data_ptr()),
        Int64(num_non_exiting.data_ptr()),
        Int32(cta_batch.numel()),
        Int32(p2t.numel()),
    )
    rf = route_fold
    # the fold's dynamic split size (RouteFold.size: 2 on tep8, 4 on tep16); a compile-time constant of the build
    fold_n = int(rf.size) if rf is not None else 2
    addrs = addrs + (
        Int64(rf.hi.data_ptr() if rf is not None else 0),
        Int64(rf.sc.data_ptr() if rf is not None else 0),
        Int64(rf.tables.data_ptr() if rf is not None else 0),
        Int64(rf.ids.data_ptr() if rf is not None else 0),
        Int64(rf.weights.data_ptr() if rf is not None else 0),
        Int64(rf.flag.data_ptr() if rf is not None else 0),
        Int32(rf.rows if rf is not None else 0),
        Int32(rf.rank if rf is not None else 0),
        Int32(rf.tables.shape[-1] if rf is not None else 0),
        cutlass.Float32(rf.rsf if rf is not None else 0.0),
    )
    problem = (Int32(m2), Int32(hidden), Int32(e))
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    use_pdl = TRTLLM_ENABLE_PDL
    key = (
        mx,
        hidden,
        inter,
        tile_k,
        num_stages,
        ctas_per_sm,
        clamp is not None,
        use_pdl,
        mma_k,
        release_kt,
        last_wave_pdl,
        route_fold is not None,
        fold_n,
        tmem_fences,
        single_unit,
    )
    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("compile the low-M MoE FC1 before CUDA graph capture")
        kern = MoeLowMFc1Nvfp4(
            hidden,
            inter,
            tile_k,
            num_stages,
            ctas_per_sm,
            clamp is not None,
            use_pdl,
            mma_k,
            mx,
            release_kt,
            last_wave_pdl,
            route_fold is not None,
            fold_n,
            tmem_fences,
            single_unit,
        )
        fn = cute.compile(kern, *ptrs, *addrs, problem, Int32(grid_ctas), stream)
        _COMPILED[key] = fn
    fn(*ptrs, *addrs, problem, Int32(grid_ctas), stream)
    return h_out
