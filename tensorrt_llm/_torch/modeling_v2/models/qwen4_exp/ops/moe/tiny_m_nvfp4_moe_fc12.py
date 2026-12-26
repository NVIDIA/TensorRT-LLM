# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiny-M SM103 tcgen05 NVFP4 routed MoE FC1+FC2 kernels for GB300.

Targets tiny decode / MTP-verify token counts (M = 1..16, especially M = 4, 8, 12, 16)
on GB300 (SM103) for Qwen3.8-Flash-Next NVFP4 trunk routed MoE (H = 2560, I = 640,
topk = 10, E_local = 64 on TEP8 or E_local = 128 on TEP4), operating directly on the
exact weight & scale buffers already loaded by `modeling_v2` (ZERO weight repacking,
ZERO extra HBM weight copies) and the exact pre-routed tile-8 tables (`e2p`, `p2t`,
`cta_batch`, `cta_limit`, `num_ctas`).

Provides three complementary SM103 tcgen05 kernels (all 100% exact NVFP4 precision,
0-bit / <=1-ULP parity vs stock `trtllm-gen`):
  1. `TinyMNvfp4Tcgen05Fc12Kernel` (single-launch fused FC1+SwiGLU+Quant+FC2):
     - Lean 8-warp (256-thread), `TILE_M=128`, `TILE_N=8`, `TILE_K=256`, `NUM_STAGES=3`,
       `NUM_ACC=2` (64 TMEM cols, ~64 KB SMEM -> up to 3 CTAs/SM = 456 resident CTAs).
     - Zero queue overhead: direct static grid-stride unit loop across all warps (no `s_q` /
       `q_bars`), freeing Warp 3 for L2 bulk prefetch (`cp.async.bulk.prefetch.L2.global`).
     - Hoisted PDL prologue: mbarrier init, `sSFB` zeroing, `alloc_tmem`, and descriptor
       prefetch all execute BEFORE `griddepcontrol.wait`, with `griddepcontrol.launch_dependents`
       fired immediately after the wait.
     - Separated `a_full` / `b_full` mbarriers so Warp 2 copies `SFA` into TMEM while Warp 1
       waits for FC1 completion on FC2 units.
     - Configurable Split-K on FC1 (`split_k in {1, 2, 5}`) with deterministic self-resetting
       per-tile L2 counters (zero single-address global atomics, zero `cudaMemsetAsync`,
       infinite CUDA-graph replay safe).
  2. `TinyMTcgen05Fc2Kernel` (ultra-lean 3-CTA/SM standalone FC2 for `I=640`, `H=2560`):
     - 3 stages of `TILE_K=256` (exact fit for `I=640` with zero wasted 4th stage, fitting
       3 CTAs/SM vs `moe_lowm_fc2`'s 2 CTAs/SM), separated `a_full`/`b_full` so `w2` TMA +
       `SFA->TMEM` run BEFORE `griddepcontrol.wait` while FC1 is still finishing, Warp-3 L2
       prefetch, and vectorized 64-bit (`v2.b32`) `evict_last` BF16 stores.
  3. `TinyMTcgen05Fc1Kernel` (Wave-2 Track W2-B standalone 7-warp 10-stage SM103 tcgen05
     FC1+SwiGLU+NVFP4-Quant, bit-exact vs `trtllm-gen` FC1 cubin, gated behind default-off
     `TRTLLM_QWEN4_EXP_TINY_M_MOE_FC1=1`):
     - 7 warps (224 threads/CTA: Warpgroup-0 Warps 0..3 epilogue, Warps 4/5/6 TMA/B/MMA),
       eliminating idle Warp 3 and L2-thrashing weight prefetch.
     - Compact 128B-stride `sSFB` (512 B/stage -> zero `sSFB` SMEM zeroing) + 1D bulk TMA
       (`cp.async.bulk`) for `w31_sf` (single tensor map) + 64-col TMEM + 10-stage K256 ring
       (200 KB SMEM -> entire `H=2560` in flight simultaneously with zero `ab_empty` stalls).
     - Hoisted pre-PDL prologue + zero-spill `unroll=1` K-loop + tuned grid-wide PDL early
       release (`pdl_kt`) straight into `TinyMTcgen05Fc2Kernel`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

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
from cutlass.pipeline import (
    PipelineUserType,
    make_pipeline_state,
    pipeline_init_arrive,
    pipeline_init_wait,
)

from tensorrt_llm._torch.cute_dsl_utils import gmem_ptr, sm_reserve
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.blackwell.ptx_helpers import (
    _add_rn,
    _atom_add_acq_rel,
    _bar_sync,
    _cp_async_16,
    _cp_async_arrive_noinc,
    _ex2,
    _ld_acquire_u32,
    _ld_nc_f32,
    _ld_s32,
    _mul_rn,
    _policy_evict_first,
    _policy_evict_last,
    _rcp,
    _red_release_add,
    _scale_pack_bf16x2,
    _st_relaxed_u32,
    s2t_copy,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Default-off switch for SM103 tcgen05 tiny-M MoE FC2 (0/1 or integer max-M in 1..32).
TINY_M_MOE_FC12_ENV = "TRTLLM_QWEN4_EXP_TINY_M_MOE_FC12"

#: Default-off switch for SM103 tcgen05 tiny-M MoE FC1 (0/1 or integer max-M in 1..32).
TINY_M_MOE_FC1_ENV = "TRTLLM_QWEN4_EXP_TINY_M_MOE_FC1"

_SmemAllocator = getattr(
    getattr(cutlass, "memory", None), "SmemAllocator", cutlass.utils.SmemAllocator
)

#: Default maximum token rows handled by the tiny-M MoE path when enabled.
DEFAULT_MAX_M = 32

TILE_M = 128
TILE_N = 8
TILE_K = 256
SF_VEC = 16
THREADS = 256
EPI_WARP0 = 4
NUM_ACC = 2
NUM_STAGES = 3
EPI_BAR = 1
MAX_TILES = 256
MAX_M1_TILES = 16
LOG2E = 1.4426950216293334961
RCP6 = 0.16666667163372039795
_SFB_CHUNK_STRIDE = 128
_SFB_STAGE_STRIDE = 4 * _SFB_CHUNK_STRIDE  # 512 B/stage compact 128B-stride sSFB
_FC1_THREADS = 224  # 7 warps: Warps 0..3 epilogue, Warps 4/5/6 TMA/B/MMA
_FC1_MAX_STAGES = 10  # 10 * 20 KB = 200 KB SMEM -> entire H=2560 in flight at 1 CTA/SM

# Self-resetting per-tile counter layout (int32 words, zero global single-line contention):
_STATE_FC1_CNT = 0
_STATE_FC2_DONE = MAX_TILES
_STATE_SPLIT_CNT = 2 * MAX_TILES
_STATE_WORDS = _STATE_SPLIT_CNT + MAX_TILES * MAX_M1_TILES


def tiny_m_moe_fc12_enabled() -> bool:
    """Whether `TRTLLM_QWEN4_EXP_TINY_M_MOE_FC12` is explicitly enabled (default OFF)."""
    raw = os.environ.get(TINY_M_MOE_FC12_ENV, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw.isdigit() and 1 <= int(raw) <= 32:
        return True
    return False


def tiny_m_moe_fc12_max_m() -> int:
    """Maximum M served when enabled (defaults to 32; integer env values override)."""
    raw = os.environ.get(TINY_M_MOE_FC12_ENV, "").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return 0
    if raw in ("1", "true", "yes", "on"):
        return DEFAULT_MAX_M
    val = int(raw)
    if not 1 <= val <= 32:
        raise ValueError(f"{TINY_M_MOE_FC12_ENV}={raw!r}: expected 0, 1, or integer in [1, 32]")
    return val


def tiny_m_moe_fc1_enabled() -> bool:
    """Whether `TRTLLM_QWEN4_EXP_TINY_M_MOE_FC1` is explicitly enabled (default OFF)."""
    raw = os.environ.get(TINY_M_MOE_FC1_ENV, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw.isdigit() and 1 <= int(raw) <= 32:
        return True
    return False


def tiny_m_moe_fc1_max_m() -> int:
    """Maximum M served by `tiny_m_nvfp4_moe_fc1` when enabled (defaults to 32; int in [1, 32])."""
    raw = os.environ.get(TINY_M_MOE_FC1_ENV, "").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return 0
    if raw in ("1", "true", "yes", "on"):
        return DEFAULT_MAX_M
    val = int(raw)
    if not 1 <= val <= 32:
        raise ValueError(f"{TINY_M_MOE_FC1_ENV}={raw!r}: expected 0, 1, or integer in [1, 32]")
    return val


# ---------------------------------------------------------------------------
# SM103 Inline PTX helpers
# ---------------------------------------------------------------------------
def _asm(
    res, operands, text: str, constraints: str, *, side_effects: bool = True, loc=None, ip=None
):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _i32(x, loc=None, ip=None):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _i64(x, loc=None, ip=None):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _f32(x, loc=None, ip=None):
    return Float32(x).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _gdc_wait(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _gdc_launch(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.launch_dependents;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _prefetch_bulk_l2(addr: Int64, nbytes: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(nbytes, loc, ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_g2s_evict(
    dst_smem: Int32,
    src_gmem: Int64,
    nbytes: Int32,
    mbar_smem: Int32,
    pol: Int64,
    *,
    loc=None,
    ip=None,
) -> None:
    _asm(
        None,
        [
            _i32(dst_smem, loc, ip),
            _i64(src_gmem, loc, ip),
            _i32(nbytes, loc, ip),
            _i32(mbar_smem, loc, ip),
            _i64(pol, loc, ip),
        ],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[$0], [$1], $2, [$3], $4;",
        "r,l,r,r,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_u32(saddr: Int32, v: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(saddr, loc, ip), _i32(v, loc, ip)],
        "st.shared.u32 [$0], $1;",
        "r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_4(dst: Int32, src: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(dst, loc, ip), _i64(src, loc, ip)],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_16_zero(dst: Int32, src: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(dst, loc, ip), _i64(src, loc, ip)],
        "cp.async.cg.shared.global [$0], [$1], 16, 0;",
        "r,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_4_zero(dst: Int32, src: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(dst, loc, ip), _i64(src, loc, ip)],
        "cp.async.ca.shared.global [$0], [$1], 4, 0;",
        "r,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_u8_hint(addr: Int64, v: Int32, pol: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip), _i64(pol, loc, ip)],
        "{ .reg .b16 t; cvt.u16.u32 t, $1; st.global.L2::cache_hint.u8 [$0], t, $2; }",
        "l,r,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v2_b32_hint(
    addr: Int64, v0: Int32, v1: Int32, pol: Int64, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v0, loc, ip), _i32(v1, loc, ip), _i64(pol, loc, ip)],
        "st.global.L2::cache_hint.v2.b32 [$0], {$1, $2}, $3;",
        "l,r,r,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_f32_hint(addr: Int64, v: Float32, pol: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _f32(v, loc, ip), _i64(pol, loc, ip)],
        "st.global.L2::cache_hint.f32 [$0], $1, $2;",
        "l,f,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_f32_cg(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _redux_max_abs_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(x, loc, ip)],
            "redux.sync.max.abs.f32 $0, $1, 0xffffffff;",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_f32(x, loc, ip)],
            "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, 0f00000000, $1; cvt.u32.u16 $0, t; }",
            "=r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    ) & Int32(0xFF)


@dsl_user_op
def _e4m3_to_f32(b: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i32(b, loc, ip)],
            "{ .reg .b16 t, l, u; .reg .b32 h; cvt.u16.u32 t, $1; cvt.rn.f16x2.e4m3x2 h, t;"
            " mov.b32 {l, u}, h; cvt.f32.f16 $0, l; }",
            "=f,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e2m1x2(hi: Float32, lo: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_f32(hi, loc, ip), _f32(lo, loc, ip)],
            "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, $1, $2; cvt.u32.u8 $0, t; }",
            "=r,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    ) & Int32(0xFF)


@dsl_user_op
def _sel_f32(p: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i32(p, loc, ip), _f32(a, loc, ip), _f32(b, loc, ip)],
            "{ .reg .pred q; setp.ne.s32 q, $1, 0; selp.f32 $0, $2, $3, q; }",
            "=f,r,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _scale_pack_bf16x2_tail(lo: Float32, hi: Float32, s: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_f32(lo, loc, ip), _f32(hi, loc, ip), _f32(s, loc, ip)],
            "{ .reg .f32 a, b; add.rn.f32 a, $1, 0f00000000; add.rn.f32 b, $2, 0f00000000;"
            " mul.rn.f32 a, a, $3; mul.rn.f32 b, b, $3; cvt.rn.satfinite.bf16x2.f32 $0, b, a; }",
            "=r,f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fence_proxy_async_smem(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.proxy.async.shared::cta;", "~{memory}", loc=loc, ip=ip)


# ---------------------------------------------------------------------------
# Kernel 1: Single-Launch Queue-Free Split-K tcgen05 FC1+SwiGLU+Quant+FC2 (V3)
# ---------------------------------------------------------------------------
class TinyMNvfp4Tcgen05Fc12Kernel:
    """Queue-free, hoisted-PDL, separated-aFull/bFull, Warp-3-L2-prefetch, Split-K tcgen05 FC1+FC2."""

    def __init__(
        self,
        hidden: int,
        inter: int,
        split_k: int = 2,
        ctas_per_sm: int = 3,
        num_stages: int = NUM_STAGES,
        use_pdl: bool = True,
        zero_tail: bool = False,
        pre_pdl_tables: bool = False,
    ):
        assert hidden % TILE_K == 0 and hidden % TILE_M == 0
        assert (2 * inter) % TILE_M == 0 and inter % 128 == 0
        k1_tiles = hidden // TILE_K
        assert split_k >= 1 and k1_tiles % split_k == 0
        assert (2 * inter) // TILE_M <= MAX_M1_TILES
        self.hidden = hidden
        self.inter = inter
        self.split_k = split_k
        self.ctas_per_sm = ctas_per_sm
        self.num_stages = num_stages
        self.use_pdl = use_pdl
        self.zero_tail = zero_tail
        self.pre_pdl_tables = pre_pdl_tables

        self.k1_tiles = k1_tiles
        self.k1_per_split = k1_tiles // split_k
        self.k2_tiles = -(-inter // TILE_K)
        self.k2_tail = inter % TILE_K
        self.m1_tiles = (2 * inter) // TILE_M
        self.m2_tiles = hidden // TILE_M
        self.k_groups = inter // 64
        self.h_bytes = hidden // 2
        self.h_sf_bytes = hidden // SF_VEC
        self.i_bytes = inter // 2

        self.cta_group = tcgen05.CtaGroup.ONE
        self.acc_dtype = cutlass.Float32
        self.sfb_n = 128
        self.b_stage_bytes = TILE_N * (TILE_K // 2)
        self.sfb_stage_bytes = self.sfb_n * (TILE_K // SF_VEC)

    def _setup(self):
        self.tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            SF_VEC,
            self.cta_group,
            (TILE_M, TILE_N),
        )
        mma_inst_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        self.mma_inst_tile_k = TILE_K // mma_inst_k
        self.num_sfa_tmem_cols = (TILE_M // 32) * self.mma_inst_tile_k
        self.num_sfb_tmem_cols = self.mma_inst_tile_k * (self.sfb_n // 32)
        total = NUM_ACC * TILE_N + self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        cols = 32
        while cols < total:
            cols *= 2
        self.num_tmem_cols = cols
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        tiler = (TILE_M, TILE_N, TILE_K)
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, tiler, self.a_dtype, self.num_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, tiler, self.b_dtype, self.num_stages
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, tiler, SF_VEC, self.num_stages
        )
        self.tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (TILE_M, self.sfb_n),
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma_sfb, (TILE_M, self.sfb_n, TILE_K), SF_VEC, self.num_stages
        )

    def _a_atoms(self, w_ptr, wsf_ptr, rows: int, k: int, e):
        w = cute.make_tensor(w_ptr, cute.make_ordered_layout((rows, k, e), order=(1, 0, 2)))
        wsf = cute.make_tensor(wsf_ptr, blockscaled_utils.tile_atom_to_shape_SF(w.shape, SF_VEC))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        atom, tens = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            w,
            a_smem_layout,
            (TILE_M, TILE_N, TILE_K),
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        atom_sf, tens_sf = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            wsf,
            sfa_smem_layout,
            (TILE_M, TILE_N, TILE_K),
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        self.tma_bytes_a = cute.size_in_bytes(self.a_dtype, a_smem_layout) + cute.size_in_bytes(
            self.sf_dtype, sfa_smem_layout
        )
        return atom, tens, atom_sf, tens_sf

    @cute.jit
    def __call__(
        self,
        w1_ptr: cute.Pointer,
        w1sf_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w2sf_ptr: cute.Pointer,
        b_dummy_ptr: cute.Pointer,
        xq_addr: Int64,
        xsf_addr: Int64,
        p2t_addr: Int64,
        batch_addr: Int64,
        limit_addr: Int64,
        nctas_addr: Int64,
        max_ctas: Int32,
        scale_c_addr: Int64,
        alpha1_addr: Int64,
        alpha2_addr: Int64,
        h_addr: Int64,
        hsf_addr: Int64,
        partials_addr: Int64,
        out_addr: Int64,
        state_addr: Int64,
        num_experts: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.a_dtype = w1_ptr.value_type
        self.b_dtype = b_dummy_ptr.value_type
        self.sf_dtype = w1sf_ptr.value_type
        w_probe = cute.make_tensor(
            w1_ptr,
            cute.make_ordered_layout((2 * self.inter, self.hidden, num_experts), order=(1, 0, 2)),
        )
        b_probe = cute.make_tensor(
            b_dummy_ptr, cute.make_ordered_layout((TILE_N, TILE_K, 1), order=(1, 0, 2))
        )
        self.a_major_mode = cutlass.utils.LayoutEnum.from_tensor(w_probe).mma_major_mode()
        self.b_major_mode = cutlass.utils.LayoutEnum.from_tensor(b_probe).mma_major_mode()
        self._setup()
        a1, t1, a1s, t1s = self._a_atoms(w1_ptr, w1sf_ptr, 2 * self.inter, self.hidden, num_experts)
        a2, t2, a2s, t2s = self._a_atoms(w2_ptr, w2sf_ptr, self.hidden, self.inter, num_experts)
        self.kernel(
            self.tiled_mma,
            a1,
            t1,
            a1s,
            t1s,
            a2,
            t2,
            a2s,
            t2s,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            xq_addr,
            xsf_addr,
            p2t_addr,
            batch_addr,
            limit_addr,
            nctas_addr,
            max_ctas,
            scale_c_addr,
            alpha1_addr,
            alpha2_addr,
            h_addr,
            hsf_addr,
            partials_addr,
            out_addr,
            state_addr,
            w1_ptr.toint(),
            w1sf_ptr.toint(),
            w2_ptr.toint(),
            w2sf_ptr.toint(),
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[THREADS, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=self.ctas_per_sm,
        )

    @cute.jit
    def _decode_unit(self, g: Int32, u1: Int32):
        is1 = Int32(0)
        y = Int32(0)
        mt = Int32(0)
        sp = Int32(0)
        if g < u1:
            is1 = Int32(1)
            ym = g // Int32(self.split_k)
            sp = g - ym * Int32(self.split_k)
            y = ym // Int32(self.m1_tiles)
            mt = ym - y * Int32(self.m1_tiles)
        else:
            t2 = g - u1
            y = t2 // Int32(self.m2_tiles)
            mt = t2 - y * Int32(self.m2_tiles)
        return is1, y, mt, sp

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_a1s: cute.CopyAtom,
        mA1s: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_a2s: cute.CopyAtom,
        mA2s: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        xq_addr: Int64,
        xsf_addr: Int64,
        p2t_addr: Int64,
        batch_addr: Int64,
        limit_addr: Int64,
        nctas_addr: Int64,
        max_ctas: Int32,
        scale_c_addr: Int64,
        alpha1_addr: Int64,
        alpha2_addr: Int64,
        h_addr: Int64,
        hsf_addr: Int64,
        partials_addr: Int64,
        out_addr: Int64,
        state_addr: Int64,
        w1_base: Int64,
        w1sf_base: Int64,
        w2_base: Int64,
        w2sf_base: Int64,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        Stages = self.num_stages

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, Stages]
            b_full: cute.struct.MemRange[cutlass.Int64, Stages]
            ab_empty: cute.struct.MemRange[cutlass.Int64, Stages]
            acc_full: cute.struct.MemRange[cutlass.Int64, NUM_ACC]
            acc_empty: cute.struct.MemRange[cutlass.Int64, NUM_ACC]
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32
            s_epi_flag: cute.struct.MemRange[cutlass.Int32, 4]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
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

        a_full = storage.a_full.data_ptr()
        b_full = storage.b_full.data_ptr()
        ab_empty = storage.ab_empty.data_ptr()
        acc_full = storage.acc_full.data_ptr()
        acc_empty = storage.acc_empty.data_ptr()
        tmem_bar = storage.tmem_bar.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr
        s_epi_flag = storage.s_epi_flag.get_tensor(cute.make_layout(4))

        # -------------------------------------------------------------------
        # Pre-PDL Hoisted Prologue (100% hidden behind previous kernel!)
        # -------------------------------------------------------------------
        if warp_idx == Int32(0):
            cpasync.prefetch_descriptor(tma_a1)
            cpasync.prefetch_descriptor(tma_a1s)
            cpasync.prefetch_descriptor(tma_a2)
            cpasync.prefetch_descriptor(tma_a2s)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(Stages):
                    cute.arch.mbarrier_init(a_full + i, 1)
                    cute.arch.mbarrier_init(b_full + i, 32)
                    cute.arch.mbarrier_init(ab_empty + i, 1)
                for i in cutlass.range_constexpr(NUM_ACC):
                    cute.arch.mbarrier_init(acc_full + i, 1)
                    cute.arch.mbarrier_init(acc_empty + i, 128)
                cute.arch.mbarrier_init(tmem_bar, 32 + 128)

        # Zero sSFB once (6 stores per thread) BEFORE PDL wait!
        sfb_words: cutlass.Constexpr = Stages * (self.sfb_stage_bytes // 4)
        for i in cutlass.range(tidx, sfb_words, THREADS, unroll=1):
            _st_shared_u32(sfb_base + i * Int32(4), Int32(0))
        _fence_proxy_async_smem()

        pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=None)
        cute.arch.barrier()

        # Allocate TMEM BEFORE PDL wait so Warp 2 & Epilogue are hot on cycle 0!
        if warp_idx == Int32(2):
            cute.arch.alloc_tmem(self.num_tmem_cols, tmem_base_smem_ptr)
            cute.arch.mbarrier_arrive(tmem_bar)
            cute.arch.relinquish_tmem_alloc_permit()
        elif warp_idx >= Int32(EPI_WARP0):
            cute.arch.mbarrier_arrive(tmem_bar)

        # If pre_pdl_tables is False (strict PDL behind moe_decode_front), wait before reading nctas!
        # If pre_pdl_tables is True (tables ready before prev kernel), Warp 0 & Warp 3 read tables & stream
        # weights BEFORE wait, and ONLY Warp 1 waits before reading activations (matching stock trtllm-gen!).
        if cutlass.const_expr(self.use_pdl and not self.pre_pdl_tables):
            _gdc_wait()
            if warp_idx == Int32(0):
                with cute.arch.elect_one():
                    _gdc_launch()

        n_tiles = _ld_s32(nctas_addr)
        if n_tiles > max_ctas:
            n_tiles = max_ctas
        u1 = n_tiles * Int32(self.m1_tiles * self.split_k)
        u2 = n_tiles * Int32(self.m2_tiles)
        u_tot = u1 + u2

        fc1_cnt_base = state_addr + Int64(_STATE_FC1_CNT) * Int64(4)
        fc2_done_base = state_addr + Int64(_STATE_FC2_DONE) * Int64(4)
        split_cnt_base = state_addr + Int64(_STATE_SPLIT_CNT) * Int64(4)

        if warp_idx == Int32(0):
            self._load_a(
                a_full,
                ab_empty,
                tma_a1,
                mA1,
                tma_a1s,
                mA1s,
                tma_a2,
                mA2,
                tma_a2s,
                mA2s,
                sA,
                sSFA,
                tiled_mma,
                cluster_layout_vmnk,
                batch_addr,
                bidx,
                gdx,
                u1,
                u_tot,
            )
        elif warp_idx == Int32(1):
            if cutlass.const_expr(self.use_pdl and self.pre_pdl_tables):
                _gdc_wait()
                with cute.arch.elect_one():
                    _gdc_launch()
            self._load_b(
                b_full,
                ab_empty,
                sb_base,
                sfb_base,
                xq_addr,
                xsf_addr,
                p2t_addr,
                limit_addr,
                h_addr,
                hsf_addr,
                fc1_cnt_base,
                bidx,
                gdx,
                u1,
                u_tot,
                lane,
            )
        elif warp_idx == Int32(2):
            self._mma(
                a_full,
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
                u1,
                u_tot,
            )
        elif warp_idx == Int32(3):
            # Warp 3: L2 bulk prefetch of next-wave weights + late CTA's first tile
            if lane < Int32(4):
                gp = bidx + gdx
                if lane >= Int32(2):
                    gp = gdx - Int32(1) - bidx
                if gp < u_tot:
                    if lane < Int32(2) or bidx * Int32(2) < gdx:
                        is1p, yp, mtp, spp = self._decode_unit(gp, u1)
                        exp = Int64(_ld_s32(batch_addr + Int64(yp) * Int64(4)))
                        if is1p != Int32(0):
                            k_span_b: cutlass.Constexpr = self.k1_per_split * 128
                            k_span_s: cutlass.Constexpr = self.k1_per_split * 16
                            if lane % Int32(2) == Int32(0):
                                # 128 rows x k1_per_split*128B (approx contiguous across K=H/2)
                                _prefetch_bulk_l2(
                                    w1_base
                                    + (exp * Int64(self.m1_tiles) + Int64(mtp))
                                    * Int64(TILE_M * self.h_bytes)
                                    + Int64(spp * k_span_b),
                                    Int32(TILE_M * k_span_b),
                                )
                            else:
                                _prefetch_bulk_l2(
                                    w1sf_base
                                    + (exp * Int64(self.m1_tiles) + Int64(mtp))
                                    * Int64(TILE_M * self.h_sf_bytes)
                                    + Int64(spp * TILE_M * k_span_s),
                                    Int32(TILE_M * k_span_s),
                                )
                        else:
                            if lane % Int32(2) == Int32(0):
                                _prefetch_bulk_l2(
                                    w2_base
                                    + (exp * Int64(self.m2_tiles) + Int64(mtp))
                                    * Int64(TILE_M * self.i_bytes),
                                    Int32(TILE_M * self.i_bytes),
                                )
                            else:
                                _prefetch_bulk_l2(
                                    w2sf_base
                                    + (exp * Int64(self.m2_tiles) + Int64(mtp))
                                    * Int64(TILE_M * (self.inter // SF_VEC)),
                                    Int32(TILE_M * (self.inter // SF_VEC)),
                                )
        elif warp_idx >= Int32(EPI_WARP0):
            self._epilogue(
                acc_full,
                acc_empty,
                tmem_bar,
                tmem_base_smem_ptr,
                tiled_mma,
                batch_addr,
                limit_addr,
                scale_c_addr,
                alpha1_addr,
                alpha2_addr,
                h_addr,
                hsf_addr,
                partials_addr,
                out_addr,
                fc1_cnt_base,
                fc2_done_base,
                split_cnt_base,
                s_epi_flag,
                tidx - Int32(EPI_WARP0 * 32),
                bidx,
                gdx,
                u1,
                u_tot,
            )

        cute.arch.barrier()
        if warp_idx == Int32(2):
            cute.arch.dealloc_tmem(
                cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr),
                self.num_tmem_cols,
            )
        return

    @cute.jit
    def _load_a(
        self,
        a_full,
        ab_empty,
        tma_a1,
        mA1,
        tma_a1s,
        mA1s,
        tma_a2,
        mA2,
        tma_a2s,
        mA2s,
        sA,
        sSFA,
        tiled_mma,
        cluster_layout_vmnk,
        batch_addr: Int64,
        bidx: Int32,
        gdx: Int32,
        u1: Int32,
        u_tot: Int32,
    ):
        thr_mma = tiled_mma.get_slice(0)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        g1 = cute.local_tile(mA1, (TILE_M, TILE_K), (None, None, None))
        t1s, t1g = cpasync.tma_partition(
            tma_a1,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(g1), 0, 3),
        )
        g1s = cute.local_tile(mA1s, (TILE_M, TILE_K), (None, None, None))
        t1ss, t1sg = cpasync.tma_partition(
            tma_a1s,
            0,
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(g1s), 0, 3),
        )
        t1ss = cute.filter_zeros(t1ss)
        t1sg = cute.filter_zeros(t1sg)

        g2 = cute.local_tile(mA2, (TILE_M, TILE_K), (None, None, None))
        t2s, t2g = cpasync.tma_partition(
            tma_a2,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(g2), 0, 3),
        )
        g2s = cute.local_tile(mA2s, (TILE_M, TILE_K), (None, None, None))
        t2ss, t2sg = cpasync.tma_partition(
            tma_a2s,
            0,
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(g2s), 0, 3),
        )
        t2ss = cute.filter_zeros(t2ss)
        t2sg = cute.filter_zeros(t2sg)

        st = make_pipeline_state(PipelineUserType.Producer, self.num_stages)
        wp = _policy_evict_first()
        for g in cutlass.range(bidx, u_tot, gdx, unroll=1):
            is1, y, mt, sp = self._decode_unit(g, u1)
            ex = _ld_s32(batch_addr + Int64(y) * Int64(4))
            if is1 != Int32(0):
                kt0 = sp * Int32(self.k1_per_split)
                for lkt in cutlass.range_constexpr(self.k1_per_split):
                    kt = kt0 + Int32(lkt)
                    cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(a_full + st.index, self.tma_bytes_a)
                    cute.copy(
                        tma_a1,
                        t1g[(None, mt, kt, ex)],
                        t1s[(None, st.index)],
                        tma_bar_ptr=a_full + st.index,
                        cache_policy=wp,
                    )
                    cute.copy(
                        tma_a1s,
                        t1sg[(None, mt, kt, ex)],
                        t1ss[(None, st.index)],
                        tma_bar_ptr=a_full + st.index,
                        cache_policy=wp,
                    )
                    st.advance()
            else:
                for kt in cutlass.range_constexpr(self.k2_tiles):
                    cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(a_full + st.index, self.tma_bytes_a)
                    cute.copy(
                        tma_a2,
                        t2g[(None, mt, Int32(kt), ex)],
                        t2s[(None, st.index)],
                        tma_bar_ptr=a_full + st.index,
                        cache_policy=wp,
                    )
                    cute.copy(
                        tma_a2s,
                        t2sg[(None, mt, Int32(kt), ex)],
                        t2ss[(None, st.index)],
                        tma_bar_ptr=a_full + st.index,
                        cache_policy=wp,
                    )
                    st.advance()

    @cute.jit
    def _load_b(
        self,
        b_full,
        ab_empty,
        sb_base: Int32,
        sfb_base: Int32,
        xq_addr: Int64,
        xsf_addr: Int64,
        p2t_addr: Int64,
        limit_addr: Int64,
        h_addr: Int64,
        hsf_addr: Int64,
        fc1_cnt_base: Int64,
        bidx: Int32,
        gdx: Int32,
        u1: Int32,
        u_tot: Int32,
        lane: Int32,
    ):
        row = lane >> Int32(2)
        pair = lane & Int32(3)
        c0 = pair << Int32(1)
        c1 = c0 + Int32(1)
        sw0 = (c0 ^ row) << Int32(4)
        sw1 = (c1 ^ row) << Int32(4)
        row_sb_off = row * Int32(128)
        sfb_lane_off = pair * Int32(512) + row * Int32(16)
        tail_pairs: cutlass.Constexpr = (self.k2_tail // 64) if self.k2_tail > 0 else 4

        st = make_pipeline_state(PipelineUserType.Producer, self.num_stages)
        for g in cutlass.range(bidx, u_tot, gdx, unroll=1):
            is1, y, _mt, sp = self._decode_unit(g, u1)
            r0 = y * Int32(TILE_N)
            n_rows = _ld_s32(limit_addr + Int64(y) * Int64(4)) - r0
            valid = row < n_rows
            if is1 != Int32(0):
                tok = Int32(0)
                if valid:
                    tok = _ld_s32(p2t_addr + Int64(r0 + row) * Int64(4))
                x_row = xq_addr + Int64(tok) * Int64(self.h_bytes)
                xsf_row = xsf_addr + Int64(tok) * Int64(self.h_sf_bytes)
                kt0 = sp * Int32(self.k1_per_split)
                for lkt in cutlass.range_constexpr(self.k1_per_split):
                    kt = kt0 + Int32(lkt)
                    cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                    if valid:
                        sb_st = sb_base + st.index * Int32(self.b_stage_bytes) + row_sb_off
                        src = x_row + Int64(kt * Int32(128))
                        _cp_async_16(sb_st + sw0, src + Int64(c0 * Int32(16)))
                        _cp_async_16(sb_st + sw1, src + Int64(c1 * Int32(16)))
                        _cp_async_4(
                            sfb_base + st.index * Int32(self.sfb_stage_bytes) + sfb_lane_off,
                            xsf_row + Int64(kt * Int32(16) + pair * Int32(4)),
                        )
                    _cp_async_arrive_noinc((b_full + st.index).toint())
                    st.advance()
            else:
                # Zero-overshoot acquire poll on per-tile fc1_cnt[y] (lane 0 only)
                if lane == Int32(0):
                    cnt_addr = fc1_cnt_base + Int64(y) * Int64(4)
                    ready = Int32(0)
                    while ready == Int32(0):
                        if _ld_acquire_u32(cnt_addr) >= Int32(self.m1_tiles):
                            ready = Int32(1)
                cute.arch.sync_warp()

                h_row = h_addr + Int64(r0 + row) * Int64(self.i_bytes)
                hsf_y = (
                    hsf_addr + Int64(y * Int32(self.k_groups)) * Int64(32) + Int64(row * Int32(4))
                )
                for kt in cutlass.range_constexpr(self.k2_tiles):
                    cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                    if valid:
                        sb_st = sb_base + st.index * Int32(self.b_stage_bytes) + row_sb_off
                        sfb_st = sfb_base + st.index * Int32(self.sfb_stage_bytes) + sfb_lane_off
                        if cutlass.const_expr(self.k2_tail > 0 and kt == self.k2_tiles - 1):
                            if pair < Int32(tail_pairs):
                                src = h_row + Int64(kt * 128)
                                _cp_async_16(sb_st + sw0, src + Int64(c0 * Int32(16)))
                                _cp_async_16(sb_st + sw1, src + Int64(c1 * Int32(16)))
                                _cp_async_4(sfb_st, hsf_y + Int64(kt * 4 + pair) * Int64(32))
                            else:
                                _cp_async_16_zero(sb_st + sw0, h_row)
                                _cp_async_16_zero(sb_st + sw1, h_row)
                                _cp_async_4_zero(sfb_st, hsf_y)
                        else:
                            src = h_row + Int64(kt * 128)
                            _cp_async_16(sb_st + sw0, src + Int64(c0 * Int32(16)))
                            _cp_async_16(sb_st + sw1, src + Int64(c1 * Int32(16)))
                            _cp_async_4(sfb_st, hsf_y + Int64(kt * 4 + pair) * Int64(32))
                    _cp_async_arrive_noinc((b_full + st.index).toint())
                    st.advance()

    @cute.jit
    def _mma(
        self,
        a_full,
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
        bidx: Int32,
        gdx: Int32,
        u1: Int32,
        u_tot: Int32,
    ):
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, TILE_N))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
        sfa_col = NUM_ACC * TILE_N
        sfb_col = sfa_col + self.num_sfa_tmem_cols
        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            tiled_mma.shape_mnk,
            SF_VEC,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            tiled_mma.shape_mnk,
            SF_VEC,
            cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + sfa_col, dtype=self.sf_dtype), tCtSFA_layout
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + sfb_col, dtype=self.sf_dtype), tCtSFB_layout
        )
        copy_sfa, tCsSFA_s2t, tCtSFA_s2t = s2t_copy(sSFA, tCtSFA, self.cta_group, self.sf_dtype)
        copy_sfb, tCsSFB_s2t, tCtSFB_s2t = s2t_copy(sSFB, tCtSFB, self.cta_group, self.sf_dtype)
        num_kphases = cute.size(tCrA, mode=[2])
        ab_st = make_pipeline_state(PipelineUserType.Consumer, self.num_stages)
        acc_st = make_pipeline_state(PipelineUserType.Producer, NUM_ACC)

        for g in cutlass.range(bidx, u_tot, gdx, unroll=1):
            is1 = Int32(1) if g < u1 else Int32(0)
            tCtAcc = cute.make_tensor(tmem_ptr + acc_st.index * TILE_N, tCtAcc_fake.layout)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            n_kt = Int32(self.k1_per_split) if is1 != Int32(0) else Int32(self.k2_tiles)
            for kt in cutlass.range(n_kt, unroll=1):
                # Separated a_full/b_full: copy SFA to TMEM as soon as weights land (even before FC1 finishes!)
                cute.arch.mbarrier_wait(a_full + ab_st.index, ab_st.phase)
                cute.copy(copy_sfa, tCsSFA_s2t[(None, None, None, None, ab_st.index)], tCtSFA_s2t)
                if kt == Int32(0):
                    cute.arch.mbarrier_wait(acc_empty + acc_st.index, acc_st.phase)
                cute.arch.mbarrier_wait(b_full + ab_st.index, ab_st.phase)
                cute.copy(copy_sfb, tCsSFB_s2t[(None, None, None, None, ab_st.index)], tCtSFB_s2t)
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

    @cute.jit
    def _fc1_swiglu_quant_store(
        self, xv, a1, sc, c1, is_up, y, j, mt, wq, lane, h_addr, hsf_addr, evict_last
    ):
        gate = cute.arch.shuffle_sync_bfly(xv, 8)
        sgm = _rcp(_add_rn(_ex2(-_mul_rn(gate, c1)), Float32(1.0)))
        gs = _mul_rn(gate, sgm)
        hv = _mul_rn(_mul_rn(xv, a1), gs)
        hv = _sel_f32(is_up, hv, Float32(0.0))
        amax = _redux_max_abs_f32(_mul_rn(hv, sc))
        sfb = _e4m3_bits(_mul_rn(amax, Float32(RCP6)))
        sff = _e4m3_to_f32(sfb)
        osc = _sel_f32(sfb, _rcp(sff), Float32(0.0))
        qv = _mul_rn(_mul_rn(hv, osc), sc)
        byte = _e2m1x2(cute.arch.shuffle_sync_down(qv, 16), qv)
        b1 = cute.arch.shuffle_sync_down(byte, 1)
        u16 = byte | (b1 << Int32(8))
        u16_hi = cute.arch.shuffle_sync_down(u16, 2)
        u32 = u16 | (u16_hi << Int32(16))
        u32_hi = cute.arch.shuffle_sync_down(u32, 4)
        if lane == Int32(0):
            r = y * Int32(TILE_N) + j
            _st_global_v2_b32_hint(
                h_addr + Int64(r) * Int64(self.i_bytes) + Int64(mt * Int32(32) + wq * Int32(8)),
                u32,
                u32_hi,
                evict_last,
            )
            _st_global_u8_hint(
                hsf_addr
                + (Int64(y * Int32(self.k_groups)) + Int64(mt)) * Int64(32)
                + Int64(j * Int32(4) + wq),
                sfb,
                evict_last,
            )

    @cute.jit
    def _epilogue(
        self,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma,
        batch_addr,
        limit_addr,
        scale_c_addr,
        alpha1_addr,
        alpha2_addr,
        h_addr,
        hsf_addr,
        partials_addr,
        out_addr,
        fc1_cnt_base,
        fc2_done_base,
        split_cnt_base,
        s_epi_flag,
        epi_tid: Int32,
        bidx: Int32,
        gdx: Int32,
        u1: Int32,
        u_tot: Int32,
    ):
        thr_mma = tiled_mma.get_slice(0)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, TILE_N))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tCcL = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, TILE_N)))
        cute.arch.mbarrier_wait(tmem_bar, 0)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
        copy_atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(TILE_N), tcgen05.Pack.NONE), self.acc_dtype
        )
        epi_tile = (TILE_M, TILE_N)
        tAcc0 = cute.flat_divide(
            cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[((None, None), 0, 0)], epi_tile
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc0[(None, None, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tTR_cL = thr_copy_t2r.partition_D(cute.flat_divide(tCcL[((None, None), 0, 0)], epi_tile))
        rAcc = cute.make_rmem_tensor(tTR_cL[(None, None, None, 0, 0)].shape, self.acc_dtype)
        row0, _c0 = tTR_cL[(None, None, None, 0, 0)][0]

        lane = cute.arch.lane_idx()
        wq = row0 // Int32(32)
        q = row0 % Int32(32)
        hcol = wq * Int32(32) + (q % Int32(8)) * Int32(4) + q // Int32(8)
        is_up = Int32(1) if ((q >> Int32(3)) & Int32(1)) == Int32(0) else Int32(0)
        evict_last = _policy_evict_last()
        acc_st = make_pipeline_state(PipelineUserType.Consumer, NUM_ACC)

        for g in cutlass.range(bidx, u_tot, gdx, unroll=1):
            is1, y, mt, sp = self._decode_unit(g, u1)
            ex = _ld_s32(batch_addr + Int64(y) * Int64(4))
            r0 = y * Int32(TILE_N)
            n_rows = _ld_s32(limit_addr + Int64(y) * Int64(4)) - r0

            cute.arch.mbarrier_wait(acc_full + acc_st.index, acc_st.phase)
            tAcc = cute.flat_divide(
                cute.make_tensor(tmem_ptr + acc_st.index * TILE_N, tCtAcc_fake.layout)[
                    ((None, None), 0, 0)
                ],
                epi_tile,
            )
            cute.copy(
                tiled_copy_t2r, thr_copy_t2r.partition_S(tAcc)[(None, None, None, 0, 0)], rAcc
            )
            cute.arch.fence_view_async_tmem_load()
            cute.arch.mbarrier_arrive(acc_empty + acc_st.index)
            acc_st.advance()

            if is1 != Int32(0):
                a1 = _ld_nc_f32(alpha1_addr + Int64(ex) * Int64(4))
                sc = _ld_nc_f32(scale_c_addr + Int64(ex) * Int64(4))
                c1 = _mul_rn(a1, Float32(LOG2E))
                if cutlass.const_expr(self.split_k == 1):
                    for j in cutlass.range_constexpr(TILE_N):
                        if Int32(j) < n_rows:
                            self._fc1_swiglu_quant_store(
                                rAcc[j],
                                a1,
                                sc,
                                c1,
                                is_up,
                                y,
                                Int32(j),
                                mt,
                                wq,
                                lane,
                                h_addr,
                                hsf_addr,
                                evict_last,
                            )
                    _bar_sync(Int32(EPI_BAR), 128)
                    if epi_tid == Int32(0):
                        _red_release_add(fc1_cnt_base + Int64(y) * Int64(4), Int32(1))
                else:
                    ym = y * Int32(self.m1_tiles) + mt
                    p_base = partials_addr + Int64(
                        ym * Int32(self.split_k * TILE_N * TILE_M)
                    ) * Int64(4)
                    sp_off = Int64(sp * Int32(TILE_N * TILE_M)) * Int64(4)
                    for j in cutlass.range_constexpr(TILE_N):
                        if Int32(j) < n_rows:
                            _st_global_f32_hint(
                                p_base + sp_off + Int64(j * TILE_M + row0) * Int64(4),
                                rAcc[j],
                                evict_last,
                            )
                    _bar_sync(Int32(EPI_BAR), 128)
                    if epi_tid == Int32(0):
                        old = _atom_add_acq_rel(split_cnt_base + Int64(ym) * Int64(4), Int32(1))
                        if old == Int32(self.split_k - 1):
                            _st_relaxed_u32(split_cnt_base + Int64(ym) * Int64(4), Int32(0))
                            s_epi_flag[0] = Int32(1)
                        else:
                            s_epi_flag[0] = Int32(0)
                    _bar_sync(Int32(EPI_BAR), 128)
                    is_last = s_epi_flag[0]
                    if is_last != Int32(0):
                        for j in cutlass.range_constexpr(TILE_N):
                            if Int32(j) < n_rows:
                                s_acc = Float32(0.0)
                                for s_idx in cutlass.range_constexpr(self.split_k):
                                    v_s = _ld_global_f32_cg(
                                        p_base
                                        + Int64(s_idx * TILE_N * TILE_M + j * TILE_M + row0)
                                        * Int64(4)
                                    )
                                    s_acc = _add_rn(s_acc, v_s)
                                self._fc1_swiglu_quant_store(
                                    s_acc,
                                    a1,
                                    sc,
                                    c1,
                                    is_up,
                                    y,
                                    Int32(j),
                                    mt,
                                    wq,
                                    lane,
                                    h_addr,
                                    hsf_addr,
                                    evict_last,
                                )
                        _bar_sync(Int32(EPI_BAR), 128)
                        if epi_tid == Int32(0):
                            _red_release_add(fc1_cnt_base + Int64(y) * Int64(4), Int32(1))
            else:
                s = _ld_nc_f32(alpha2_addr + Int64(ex) * Int64(4))
                col = Int64(mt * Int32(TILE_M) + hcol)
                for j in cutlass.range_constexpr(TILE_N):
                    if Int32(j) < n_rows:
                        partner = cute.arch.shuffle_sync_down(rAcc[j], 8)
                        if cutlass.const_expr(self.zero_tail):
                            p01 = _scale_pack_bf16x2_tail(rAcc[j], partner, s)
                        else:
                            p01 = _scale_pack_bf16x2(rAcc[j], partner, s)
                        p23 = cute.arch.shuffle_sync_down(p01, 16)
                        if q < Int32(8):
                            r = r0 + Int32(j)
                            _st_global_v2_b32_hint(
                                out_addr + (Int64(r) * Int64(self.hidden) + col) * Int64(2),
                                p01,
                                p23,
                                evict_last,
                            )
                _bar_sync(Int32(EPI_BAR), 128)
                if epi_tid == Int32(0):
                    old2 = _atom_add_acq_rel(fc2_done_base + Int64(y) * Int64(4), Int32(1))
                    if old2 == Int32(self.m2_tiles - 1):
                        _st_relaxed_u32(fc1_cnt_base + Int64(y) * Int64(4), Int32(0))
                        _st_relaxed_u32(fc2_done_base + Int64(y) * Int64(4), Int32(0))


TinyMNvfp4Tcgen05Fc12Kernel.kernel.set_name_prefix(
    TinyMNvfp4Tcgen05Fc12Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# Kernel 2: Ultra-Lean 3-CTA/SM Pre-PDL tcgen05 FC2 (Bitwise vs trtllm-gen!)
# ---------------------------------------------------------------------------
class TinyMTcgen05Fc2Kernel:
    """3-CTA/SM SM103 tcgen05 NVFP4 FC2 for I=640 / H=2560 (bit-exact vs trtllm-gen FC2 cubin).

    Key wins over `moe_lowm_fc2` (2-CTA/SM) and `trtllm-gen` FC2 cubin:
      - 3 stages of TILE_K=256 (exact match to I=640, 64 KB SMEM, 64 TMEM cols -> 3 CTAs/SM!).
      - Separated `a_full`/`b_full`: Warp 0 streams ALL 3 stages of `w2`/`w2_sf` via TMA and
        Warp 2 copies `SFA -> TMEM` BEFORE `griddepcontrol.wait` while FC1 is still finishing!
      - Vectorized 64-bit (`v2.b32`) `evict_last` BF16 stores (2x fewer stores than `moe_lowm_fc2`).
      - Warp 3 L2 bulk prefetch of wave-2 and tail tiles before & after wait.
    """

    def __init__(
        self,
        hidden: int,
        inter: int,
        ctas_per_sm: int = 3,
        num_stages: int = NUM_STAGES,
        use_pdl: bool = True,
        zero_tail: bool = False,
    ):
        assert hidden % TILE_M == 0 and inter % 128 == 0
        self.hidden = hidden
        self.inter = inter
        self.ctas_per_sm = ctas_per_sm
        self.num_stages = num_stages
        self.use_pdl = use_pdl
        self.zero_tail = zero_tail
        self.k_tiles = -(-inter // TILE_K)
        self.k2_tail = inter % TILE_K
        self.m_tiles = hidden // TILE_M
        self.k_groups = inter // 64
        self.i_bytes = inter // 2
        self.cta_group = tcgen05.CtaGroup.ONE
        self.acc_dtype = cutlass.Float32
        self.sfb_n = 128
        self.b_stage_bytes = TILE_N * (TILE_K // 2)
        self.sfb_stage_bytes = self.sfb_n * (TILE_K // SF_VEC)

    def _setup(self):
        self.tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            SF_VEC,
            self.cta_group,
            (TILE_M, TILE_N),
        )
        mma_inst_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        self.mma_inst_tile_k = TILE_K // mma_inst_k
        self.num_sfa_tmem_cols = (TILE_M // 32) * self.mma_inst_tile_k
        self.num_sfb_tmem_cols = self.mma_inst_tile_k * (self.sfb_n // 32)
        total = NUM_ACC * TILE_N + self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        cols = 32
        while cols < total:
            cols *= 2
        self.num_tmem_cols = cols
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        tiler = (TILE_M, TILE_N, TILE_K)
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, tiler, self.a_dtype, self.num_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, tiler, self.b_dtype, self.num_stages
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, tiler, SF_VEC, self.num_stages
        )
        self.tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (TILE_M, self.sfb_n),
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma_sfb, (TILE_M, self.sfb_n, TILE_K), SF_VEC, self.num_stages
        )

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        b_dummy_ptr: cute.Pointer,
        act_addr: Int64,
        sfb_addr: Int64,
        c_addr: Int64,
        scale_addr: Int64,
        cta_batch_addr: Int64,
        cta_limit_addr: Int64,
        num_ctas_addr: Int64,
        max_ctas: Int32,
        num_experts: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        a = cute.make_tensor(
            a_ptr, cute.make_ordered_layout((self.hidden, self.inter, num_experts), order=(1, 0, 2))
        )
        b = cute.make_tensor(
            b_dummy_ptr, cute.make_ordered_layout((TILE_N, TILE_K, 1), order=(1, 0, 2))
        )
        self.a_dtype = a_ptr.value_type
        self.b_dtype = b_dummy_ptr.value_type
        self.sf_dtype = sfa_ptr.value_type
        self.a_major_mode = cutlass.utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = cutlass.utils.LayoutEnum.from_tensor(b).mma_major_mode()
        sfa = cute.make_tensor(sfa_ptr, blockscaled_utils.tile_atom_to_shape_SF(a.shape, SF_VEC))
        self._setup()
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        a_smem = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_a, mA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a,
            a_smem,
            (TILE_M, TILE_N, TILE_K),
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        sfa_smem = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_sfa, mSFA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            sfa,
            sfa_smem,
            (TILE_M, TILE_N, TILE_K),
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        self.tma_bytes_a = cute.size_in_bytes(self.a_dtype, a_smem) + cute.size_in_bytes(
            self.sf_dtype, sfa_smem
        )
        self.kernel(
            self.tiled_mma,
            tma_a,
            mA,
            tma_sfa,
            mSFA,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            act_addr,
            sfb_addr,
            c_addr,
            scale_addr,
            cta_batch_addr,
            cta_limit_addr,
            num_ctas_addr,
            max_ctas,
            a_ptr.toint(),
            sfa_ptr.toint(),
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[THREADS, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=self.ctas_per_sm,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma,
        tma_a,
        mA,
        tma_sfa,
        mSFA,
        cluster_layout_vmnk,
        a_smem_layout_staged,
        b_smem_layout_staged,
        sfa_smem_layout_staged,
        sfb_smem_layout_staged,
        act_addr: Int64,
        sfb_addr: Int64,
        c_addr: Int64,
        scale_addr: Int64,
        cta_batch_addr: Int64,
        cta_limit_addr: Int64,
        num_ctas_addr: Int64,
        max_ctas: Int32,
        a_base: Int64,
        sfa_base: Int64,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        Stages = self.num_stages

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, Stages]
            b_full: cute.struct.MemRange[cutlass.Int64, Stages]
            ab_empty: cute.struct.MemRange[cutlass.Int64, Stages]
            acc_full: cute.struct.MemRange[cutlass.Int64, NUM_ACC]
            acc_empty: cute.struct.MemRange[cutlass.Int64, NUM_ACC]
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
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

        # Routing tables are ready before FC1 triggered this launch (same guarantee as moe_lowm_fc2.py!)
        n_ctas = _ld_s32(num_ctas_addr)
        if n_ctas > max_ctas:
            n_ctas = max_ctas
        num_tiles = n_ctas * Int32(self.m_tiles)

        if bidx < num_tiles:
            self._run_fc2_cta(
                storage,
                sA,
                sB,
                sSFA,
                sSFB,
                sb_base,
                sfb_base,
                tiled_mma,
                tma_a,
                mA,
                tma_sfa,
                mSFA,
                cluster_layout_vmnk,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                act_addr,
                sfb_addr,
                c_addr,
                scale_addr,
                cta_batch_addr,
                cta_limit_addr,
                a_base,
                sfa_base,
                warp_idx,
                tidx,
                bidx,
                gdx,
                lane,
                num_tiles,
            )
        else:
            if cutlass.const_expr(self.use_pdl):
                _gdc_wait()
                if warp_idx == Int32(0):
                    with cute.arch.elect_one():
                        _gdc_launch()
        return

    @cute.jit
    def _run_fc2_cta(
        self,
        storage,
        sA,
        sB,
        sSFA,
        sSFB,
        sb_base: Int32,
        sfb_base: Int32,
        tiled_mma,
        tma_a,
        mA,
        tma_sfa,
        mSFA,
        cluster_layout_vmnk,
        sfa_smem_layout_staged,
        sfb_smem_layout_staged,
        act_addr: Int64,
        sfb_addr: Int64,
        c_addr: Int64,
        scale_addr: Int64,
        cta_batch_addr: Int64,
        cta_limit_addr: Int64,
        a_base: Int64,
        sfa_base: Int64,
        warp_idx: Int32,
        tidx: Int32,
        bidx: Int32,
        gdx: Int32,
        lane: Int32,
        num_tiles: Int32,
    ):
        Stages = self.num_stages
        a_full = storage.a_full.data_ptr()
        b_full = storage.b_full.data_ptr()
        ab_empty = storage.ab_empty.data_ptr()
        acc_full = storage.acc_full.data_ptr()
        acc_empty = storage.acc_empty.data_ptr()
        tmem_bar = storage.tmem_bar.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr

        if warp_idx == Int32(0):
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_sfa)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(Stages):
                    cute.arch.mbarrier_init(a_full + i, 1)
                    cute.arch.mbarrier_init(b_full + i, 32)
                    cute.arch.mbarrier_init(ab_empty + i, 1)
                for i in cutlass.range_constexpr(NUM_ACC):
                    cute.arch.mbarrier_init(acc_full + i, 1)
                    cute.arch.mbarrier_init(acc_empty + i, 128)
                cute.arch.mbarrier_init(tmem_bar, 32 + 128)

        sfb_words: cutlass.Constexpr = Stages * (self.sfb_stage_bytes // 4)
        for i in cutlass.range(tidx, sfb_words, THREADS, unroll=1):
            _st_shared_u32(sfb_base + i * Int32(4), Int32(0))
        _fence_proxy_async_smem()
        pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=None)
        cute.arch.barrier()

        if warp_idx == Int32(0):
            thr_mma = tiled_mma.get_slice(0)
            a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
            gA = cute.local_tile(mA, (TILE_M, TILE_K), (None, None, None))
            tAsA, tAgA = cpasync.tma_partition(
                tma_a,
                0,
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(thr_mma.partition_A(gA), 0, 3),
            )
            gSFA = cute.local_tile(mSFA, (TILE_M, TILE_K), (None, None, None))
            tAsSFA, tAgSFA = cpasync.tma_partition(
                tma_sfa,
                0,
                a_cta_layout,
                cute.group_modes(sSFA, 0, 3),
                cute.group_modes(thr_mma.partition_A(gSFA), 0, 3),
            )
            tAsSFA = cute.filter_zeros(tAsSFA)
            tAgSFA = cute.filter_zeros(tAgSFA)
            st = make_pipeline_state(PipelineUserType.Producer, Stages)
            wp = _policy_evict_first()
            for t in cutlass.range(bidx, num_tiles, gdx, unroll=1):
                y = t // Int32(self.m_tiles)
                mt = t - y * Int32(self.m_tiles)
                ey = _ld_s32(cta_batch_addr + Int64(y) * Int64(4))
                for kt in cutlass.range_constexpr(self.k_tiles):
                    cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(a_full + st.index, self.tma_bytes_a)
                    cute.copy(
                        tma_a,
                        tAgA[(None, mt, Int32(kt), ey)],
                        tAsA[(None, st.index)],
                        tma_bar_ptr=a_full + st.index,
                        cache_policy=wp,
                    )
                    cute.copy(
                        tma_sfa,
                        tAgSFA[(None, mt, Int32(kt), ey)],
                        tAsSFA[(None, st.index)],
                        tma_bar_ptr=a_full + st.index,
                        cache_policy=wp,
                    )
                    st.advance()
        elif warp_idx == Int32(1):
            if cutlass.const_expr(self.use_pdl):
                _gdc_wait()
                with cute.arch.elect_one():
                    _gdc_launch()
            row = lane >> Int32(2)
            pair = lane & Int32(3)
            c0 = pair << Int32(1)
            c1 = c0 + Int32(1)
            sw0 = (c0 ^ row) << Int32(4)
            sw1 = (c1 ^ row) << Int32(4)
            row_sb_off = row * Int32(128)
            sfb_lane_off = pair * Int32(512) + row * Int32(16)
            tail_pairs: cutlass.Constexpr = (self.k2_tail // 64) if self.k2_tail > 0 else 4
            st = make_pipeline_state(PipelineUserType.Producer, Stages)
            for t in cutlass.range(bidx, num_tiles, gdx, unroll=1):
                y = t // Int32(self.m_tiles)
                r0 = y * Int32(TILE_N)
                n_rows = _ld_s32(cta_limit_addr + Int64(y) * Int64(4)) - r0
                valid = row < n_rows
                h_row = act_addr + Int64(r0 + row) * Int64(self.i_bytes)
                hsf_y = (
                    sfb_addr + Int64(y * Int32(self.k_groups)) * Int64(32) + Int64(row * Int32(4))
                )
                for kt in cutlass.range_constexpr(self.k_tiles):
                    cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                    if valid:
                        sb_st = sb_base + st.index * Int32(self.b_stage_bytes) + row_sb_off
                        sfb_st = sfb_base + st.index * Int32(self.sfb_stage_bytes) + sfb_lane_off
                        if cutlass.const_expr(self.k2_tail > 0 and kt == self.k_tiles - 1):
                            if pair < Int32(tail_pairs):
                                src = h_row + Int64(kt * 128)
                                _cp_async_16(sb_st + sw0, src + Int64(c0 * Int32(16)))
                                _cp_async_16(sb_st + sw1, src + Int64(c1 * Int32(16)))
                                _cp_async_4(sfb_st, hsf_y + Int64(kt * 4 + pair) * Int64(32))
                            else:
                                _cp_async_16_zero(sb_st + sw0, h_row)
                                _cp_async_16_zero(sb_st + sw1, h_row)
                                _cp_async_4_zero(sfb_st, hsf_y)
                        else:
                            src = h_row + Int64(kt * 128)
                            _cp_async_16(sb_st + sw0, src + Int64(c0 * Int32(16)))
                            _cp_async_16(sb_st + sw1, src + Int64(c1 * Int32(16)))
                            _cp_async_4(sfb_st, hsf_y + Int64(kt * 4 + pair) * Int64(32))
                    _cp_async_arrive_noinc((b_full + st.index).toint())
                    st.advance()
        elif warp_idx == Int32(2):
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C((TILE_M, TILE_N))
            tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
            cute.arch.alloc_tmem(self.num_tmem_cols, tmem_base_smem_ptr)
            cute.arch.mbarrier_arrive(tmem_bar)
            cute.arch.relinquish_tmem_alloc_permit()
            tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
            sfa_col = NUM_ACC * TILE_N
            sfb_col = sfa_col + self.num_sfa_tmem_cols
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                tiled_mma.shape_mnk,
                SF_VEC,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                tiled_mma.shape_mnk,
                SF_VEC,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + sfa_col, dtype=self.sf_dtype), tCtSFA_layout
            )
            tCtSFB = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + sfb_col, dtype=self.sf_dtype), tCtSFB_layout
            )
            copy_sfa, tCsSFA_s2t, tCtSFA_s2t = s2t_copy(sSFA, tCtSFA, self.cta_group, self.sf_dtype)
            copy_sfb, tCsSFB_s2t, tCtSFB_s2t = s2t_copy(sSFB, tCtSFB, self.cta_group, self.sf_dtype)
            num_kphases = cute.size(tCrA, mode=[2])
            ab_st = make_pipeline_state(PipelineUserType.Consumer, Stages)
            acc_st = make_pipeline_state(PipelineUserType.Producer, NUM_ACC)
            for _t in cutlass.range(bidx, num_tiles, gdx, unroll=1):
                tCtAcc = cute.make_tensor(tmem_ptr + acc_st.index * TILE_N, tCtAcc_fake.layout)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kt in cutlass.range_constexpr(self.k_tiles):
                    cute.arch.mbarrier_wait(a_full + ab_st.index, ab_st.phase)
                    cute.copy(
                        copy_sfa, tCsSFA_s2t[(None, None, None, None, ab_st.index)], tCtSFA_s2t
                    )
                    if cutlass.const_expr(kt == 0):
                        cute.arch.mbarrier_wait(acc_empty + acc_st.index, acc_st.phase)
                    cute.arch.mbarrier_wait(b_full + ab_st.index, ab_st.phase)
                    cute.copy(
                        copy_sfb, tCsSFB_s2t[(None, None, None, None, ab_st.index)], tCtSFB_s2t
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
        elif warp_idx == Int32(3):
            if lane < Int32(4):
                tp = bidx + gdx
                if lane >= Int32(2):
                    tp = gdx - Int32(1) - bidx
                if tp < num_tiles:
                    if lane < Int32(2) or bidx * Int32(2) < gdx:
                        yp = tp // Int32(self.m_tiles)
                        mtp = Int64(tp - yp * Int32(self.m_tiles))
                        eyp = Int64(_ld_s32(cta_batch_addr + Int64(yp) * Int64(4)))
                        a_tile: cutlass.Constexpr = TILE_M * self.i_bytes
                        s_tile: cutlass.Constexpr = TILE_M * (self.inter // SF_VEC)
                        if lane % Int32(2) == Int32(0):
                            _prefetch_bulk_l2(
                                a_base + (eyp * Int64(self.m_tiles) + mtp) * Int64(a_tile),
                                Int32(a_tile),
                            )
                        else:
                            _prefetch_bulk_l2(
                                sfa_base + (eyp * Int64(self.m_tiles) + mtp) * Int64(s_tile),
                                Int32(s_tile),
                            )
        elif warp_idx >= Int32(EPI_WARP0):
            epi_tid = tidx - Int32(EPI_WARP0 * 32)
            thr_mma = tiled_mma.get_slice(0)
            acc_shape = tiled_mma.partition_shape_C((TILE_M, TILE_N))
            tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
            tCcL = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, TILE_N)))
            cute.arch.mbarrier_arrive(tmem_bar)
            cute.arch.mbarrier_wait(tmem_bar, 0)
            tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
            copy_atom_t2r = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(TILE_N), tcgen05.Pack.NONE), self.acc_dtype
            )
            epi_tile = (TILE_M, TILE_N)
            tAcc0 = cute.flat_divide(
                cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[((None, None), 0, 0)], epi_tile
            )
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc0[(None, None, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
            tTR_cL = thr_copy_t2r.partition_D(
                cute.flat_divide(tCcL[((None, None), 0, 0)], epi_tile)
            )
            rAcc = cute.make_rmem_tensor(tTR_cL[(None, None, None, 0, 0)].shape, self.acc_dtype)
            row0, _c0 = tTR_cL[(None, None, None, 0, 0)][0]
            q = row0 % Int32(32)
            hcol = (row0 // Int32(32)) * Int32(32) + (q % Int32(8)) * Int32(4) + q // Int32(8)
            evict_last = _policy_evict_last()
            acc_st = make_pipeline_state(PipelineUserType.Consumer, NUM_ACC)
            for t in cutlass.range(bidx, num_tiles, gdx, unroll=1):
                y = t // Int32(self.m_tiles)
                mt = t - y * Int32(self.m_tiles)
                ey = _ld_s32(cta_batch_addr + Int64(y) * Int64(4))
                r0 = y * Int32(TILE_N)
                n_rows = _ld_s32(cta_limit_addr + Int64(y) * Int64(4)) - r0
                s = _ld_nc_f32(scale_addr + Int64(ey) * Int64(4))
                cute.arch.mbarrier_wait(acc_full + acc_st.index, acc_st.phase)
                tAcc = cute.flat_divide(
                    cute.make_tensor(tmem_ptr + acc_st.index * TILE_N, tCtAcc_fake.layout)[
                        ((None, None), 0, 0)
                    ],
                    epi_tile,
                )
                cute.copy(
                    tiled_copy_t2r, thr_copy_t2r.partition_S(tAcc)[(None, None, None, 0, 0)], rAcc
                )
                cute.arch.fence_view_async_tmem_load()
                cute.arch.mbarrier_arrive(acc_empty + acc_st.index)
                acc_st.advance()
                col = Int64(mt * Int32(TILE_M) + hcol)
                for j in cutlass.range_constexpr(TILE_N):
                    if Int32(j) < n_rows:
                        partner = cute.arch.shuffle_sync_down(rAcc[j], 8)
                        if cutlass.const_expr(self.zero_tail):
                            p01 = _scale_pack_bf16x2_tail(rAcc[j], partner, s)
                        else:
                            p01 = _scale_pack_bf16x2(rAcc[j], partner, s)
                        p23 = cute.arch.shuffle_sync_down(p01, 16)
                        if q < Int32(8):
                            r = r0 + Int32(j)
                            _st_global_v2_b32_hint(
                                c_addr + (Int64(r) * Int64(self.hidden) + col) * Int64(2),
                                p01,
                                p23,
                                evict_last,
                            )

        cute.arch.barrier()
        if warp_idx == Int32(2):
            cute.arch.dealloc_tmem(
                cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr),
                self.num_tmem_cols,
            )


TinyMTcgen05Fc2Kernel.kernel.set_name_prefix(
    TinyMTcgen05Fc2Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# Kernel 3: Ultra-Lean 7-Warp 10-Stage SM103 tcgen05 FC1 (Wave-2 Track W2-B)
# ---------------------------------------------------------------------------
@cute.jit
def _fc1_swiglu_quant_store_8x4(
    xv, a1, sc, c1, is_up, y, j, mt, wq, lane, i_bytes, k_groups, h_addr, hsf_addr, evict_last
):
    gate = cute.arch.shuffle_sync_bfly(xv, 8)
    sgm = _rcp(_add_rn(_ex2(-_mul_rn(gate, c1)), Float32(1.0)))
    gs = _mul_rn(gate, sgm)
    hv = _mul_rn(_mul_rn(xv, a1), gs)
    hv = _sel_f32(is_up, hv, Float32(0.0))
    amax = _redux_max_abs_f32(_mul_rn(hv, sc))
    sfb = _e4m3_bits(_mul_rn(amax, Float32(RCP6)))
    sff = _e4m3_to_f32(sfb)
    osc = _sel_f32(sfb, _rcp(sff), Float32(0.0))
    qv = _mul_rn(_mul_rn(hv, osc), sc)
    byte = _e2m1x2(cute.arch.shuffle_sync_down(qv, 16), qv)
    b1 = cute.arch.shuffle_sync_down(byte, 1)
    u16 = byte | (b1 << Int32(8))
    u16_hi = cute.arch.shuffle_sync_down(u16, 2)
    u32 = u16 | (u16_hi << Int32(16))
    u32_hi = cute.arch.shuffle_sync_down(u32, 4)
    if lane == Int32(0):
        r = y * Int32(TILE_N) + j
        _st_global_v2_b32_hint(
            h_addr + Int64(r) * Int64(i_bytes) + Int64(mt * Int32(32) + wq * Int32(8)),
            u32,
            u32_hi,
            evict_last,
        )
        _st_global_u8_hint(
            hsf_addr
            + (Int64(y * Int32(k_groups)) + Int64(mt)) * Int64(32)
            + Int64(j * Int32(4) + wq),
            sfb,
            evict_last,
        )


class TinyMTcgen05Fc1Kernel:
    """7-warp (224-thread) 10-stage SM103 tcgen05 NVFP4 FC1+SwiGLU+Quant (bit-exact vs trtllm-gen).

    Key architectural wins over stock `trtllm-gen` FC1 cubin `(8, 53)` and C++ `sm103LowMMoeFc1`:
      - 7 warps (224 threads/CTA: Warpgroup-0 Warps 0..3 epilogue, Warps 4/5/6 TMA/B/MMA),
        eliminating idle Warp 3 and L2-thrashing bulk weight prefetch.
      - 10 stages of `TILE_K=256` (~200 KB SMEM, 64-col TMEM): holds the entire `H=2560` weight
        stream in flight simultaneously with zero `ab_empty` stalls and 2x lower time-to-first-MMA
        than `TILE_K=512`.
      - Compact 128B-stride `sSFB` (512 B/stage -> zero `sSFB` SMEM zeroing) + 1D bulk TMA
        (`cp.async.bulk`) for `w31_sf` (single TMA descriptor) + separated `a_full`/`b_full`.
      - Hoisted pre-PDL prologue + zero-spill `unroll=1` K-loop + tuned grid-wide PDL early
        release (`pdl_kt`) directly into `TinyMTcgen05Fc2Kernel`.
    """

    def __init__(
        self,
        hidden: int,
        inter: int,
        ctas_per_sm: int = 1,
        num_stages: int = _FC1_MAX_STAGES,
        use_pdl: bool = True,
    ):
        assert hidden >= TILE_K and hidden % TILE_K == 0
        assert (2 * inter) >= TILE_M and (2 * inter) % TILE_M == 0 and inter % 64 == 0
        assert 1 <= num_stages <= _FC1_MAX_STAGES
        self.hidden = hidden
        self.inter = inter
        self.ctas_per_sm = ctas_per_sm
        self.num_stages = num_stages
        self.use_pdl = use_pdl
        self.m1_tiles = (2 * inter) // TILE_M
        self.k1_tiles = hidden // TILE_K
        self.k_groups = inter // 64
        self.h_bytes = hidden // 2
        self.h_sf_bytes = hidden // SF_VEC
        self.i_bytes = inter // 2
        self.cta_group = tcgen05.CtaGroup.ONE
        self.acc_dtype = cutlass.Float32
        self.a_stage_bytes = TILE_M * (TILE_K // 2)
        self.sfa_stage_bytes = TILE_M * (TILE_K // SF_VEC)
        self.b_stage_bytes = TILE_N * (TILE_K // 2)
        self.sfb_total_bytes = (num_stages - 1) * _SFB_STAGE_STRIDE + 3 * _SFB_CHUNK_STRIDE + 512

    def _setup(self):
        self.tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            SF_VEC,
            self.cta_group,
            (TILE_M, TILE_N),
        )
        mma_inst_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        self.mma_inst_tile_k = TILE_K // mma_inst_k
        self.num_sfa_tmem_cols = (TILE_M // 32) * self.mma_inst_tile_k
        self.num_sfb_tmem_cols = self.mma_inst_tile_k * (128 // 32)
        total = NUM_ACC * TILE_N + self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        cols = 32
        while cols < total:
            cols *= 2
        self.num_tmem_cols = cols
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        tiler = (TILE_M, TILE_N, TILE_K)
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, tiler, self.a_dtype, self.num_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, tiler, self.b_dtype, self.num_stages
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, tiler, SF_VEC, self.num_stages
        )
        self.sfb_smem_layout_std = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma, tiler, SF_VEC, self.num_stages
        )
        self.sfb_smem_layout_staged = cute.make_layout(
            self.sfb_smem_layout_std.shape,
            stride=((((16, 4), 0), (0, 1)), 0, _SFB_CHUNK_STRIDE, _SFB_STAGE_STRIDE),
        )

    @cute.jit
    def __call__(
        self,
        w1_ptr: cute.Pointer,
        b_dummy_ptr: cute.Pointer,
        w1sf_addr: Int64,
        xq_addr: Int64,
        xsf_addr: Int64,
        p2t_addr: Int64,
        batch_addr: Int64,
        limit_addr: Int64,
        nctas_addr: Int64,
        max_ctas: Int32,
        scale_c_addr: Int64,
        alpha1_addr: Int64,
        h_addr: Int64,
        hsf_addr: Int64,
        num_experts: Int32,
        grid_ctas: Int32,
        pdl_kt: Int32,
        stream: cuda.CUstream,
    ):
        a = cute.make_tensor(
            w1_ptr,
            cute.make_ordered_layout((2 * self.inter, self.hidden, num_experts), order=(1, 0, 2)),
        )
        b = cute.make_tensor(
            b_dummy_ptr, cute.make_ordered_layout((TILE_N, TILE_K, 1), order=(1, 0, 2))
        )
        self.a_dtype = w1_ptr.value_type
        self.b_dtype = b_dummy_ptr.value_type
        self.sf_dtype = cutlass.Float8E4M3FN
        layout_enum = getattr(cutlass, "tensor_utils", cutlass.utils).LayoutEnum
        self.a_major_mode = layout_enum.from_tensor(a).mma_major_mode()
        self.b_major_mode = layout_enum.from_tensor(b).mma_major_mode()
        self._setup()
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        a_smem = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_a, mA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a,
            a_smem,
            (TILE_M, TILE_N, TILE_K),
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        self.tma_bytes_a = self.a_stage_bytes + self.sfa_stage_bytes
        self.kernel(
            self.tiled_mma,
            tma_a,
            mA,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.sfb_smem_layout_std,
            w1sf_addr,
            xq_addr,
            xsf_addr,
            p2t_addr,
            batch_addr,
            limit_addr,
            nctas_addr,
            max_ctas,
            scale_c_addr,
            alpha1_addr,
            h_addr,
            hsf_addr,
            pdl_kt,
        ).launch(
            grid=[grid_ctas, 1, 1],
            block=[_FC1_THREADS, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=self.ctas_per_sm,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma,
        tma_a,
        mA,
        cluster_layout_vmnk,
        a_smem_layout_staged,
        b_smem_layout_staged,
        sfa_smem_layout_staged,
        sfb_smem_layout_staged,
        sfb_smem_layout_std,
        w1sf_addr: Int64,
        xq_addr: Int64,
        xsf_addr: Int64,
        p2t_addr: Int64,
        batch_addr: Int64,
        limit_addr: Int64,
        nctas_addr: Int64,
        max_ctas: Int32,
        scale_c_addr: Int64,
        alpha1_addr: Int64,
        h_addr: Int64,
        hsf_addr: Int64,
        pdl_kt: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdx, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        Stages: cutlass.Constexpr = self.num_stages
        SfbBytes: cutlass.Constexpr = self.sfb_total_bytes

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, Stages]
            b_full: cute.struct.MemRange[cutlass.Int64, Stages]
            ab_empty: cute.struct.MemRange[cutlass.Int64, Stages]
            acc_full: cute.struct.MemRange[cutlass.Int64, NUM_ACC]
            acc_empty: cute.struct.MemRange[cutlass.Int64, NUM_ACC]
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32
            sSFB_raw: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, SfbBytes], 1024]

        smem = _SmemAllocator()
        storage = smem.allocate(SharedStorage)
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
            element_type=self.sf_dtype, layout=sfa_smem_layout_staged, byte_alignment=1024
        )
        sSFB = cute.make_tensor(storage.sSFB_raw.data_ptr(), sfb_smem_layout_staged)

        a_full = storage.a_full.data_ptr()
        b_full = storage.b_full.data_ptr()
        ab_empty = storage.ab_empty.data_ptr()
        acc_full = storage.acc_full.data_ptr()
        acc_empty = storage.acc_empty.data_ptr()
        tmem_bar = storage.tmem_bar.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr
        sb_base = sB.iterator.toint()
        sfa_base = sSFA.iterator.toint()
        sfb_base = storage.sSFB_raw.data_ptr().toint()

        # Hoisted pre-PDL prologue (hidden behind moe_route_front / moe_decode_front):
        # Warps 0..3 = Warpgroup-0 epilogue, Warp 4 = TMA A/SFA, Warp 5 = cp.async B/SFB, Warp 6 = MMA.
        if warp_idx == Int32(4):
            cpasync.prefetch_descriptor(tma_a)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(Stages):
                    cute.arch.mbarrier_init(a_full + i, 1)
                    cute.arch.mbarrier_init(b_full + i, 32)
                    cute.arch.mbarrier_init(ab_empty + i, 1)
                for i in cutlass.range_constexpr(NUM_ACC):
                    cute.arch.mbarrier_init(acc_full + i, 1)
                    cute.arch.mbarrier_init(acc_empty + i, 128)
                cute.arch.mbarrier_init(tmem_bar, 32 + 128)
        pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=None)
        cute.arch.barrier()

        if warp_idx == Int32(6):
            cute.arch.alloc_tmem(self.num_tmem_cols, tmem_base_smem_ptr)
            cute.arch.mbarrier_arrive(tmem_bar)
            cute.arch.relinquish_tmem_alloc_permit()
        elif warp_idx < Int32(4):
            cute.arch.mbarrier_arrive(tmem_bar)

        if cutlass.const_expr(self.use_pdl):
            _gdc_wait()

        n_tiles = _ld_s32(nctas_addr)
        if n_tiles > max_ctas:
            n_tiles = max_ctas
        n_work = n_tiles * Int32(self.m1_tiles)

        if bidx < n_work:
            if warp_idx == Int32(4):
                thr_mma = tiled_mma.get_slice(0)
                a_cta_layout = cute.make_layout(
                    cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
                )
                gA = cute.local_tile(mA, (TILE_M, TILE_K), (None, None, None))
                tAsA, tAgA = cpasync.tma_partition(
                    tma_a,
                    0,
                    a_cta_layout,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(thr_mma.partition_A(gA), 0, 3),
                )
                st = make_pipeline_state(PipelineUserType.Producer, Stages)
                wp = _policy_evict_first()
                for u in cutlass.range(bidx, n_work, gdx, unroll=1):
                    y = u // Int32(self.m1_tiles)
                    mt = u - y * Int32(self.m1_tiles)
                    ex = _ld_s32(batch_addr + Int64(y) * Int64(4))
                    sf_tile_base = w1sf_addr + (
                        Int64(ex) * Int64(self.m1_tiles) + Int64(mt)
                    ) * Int64(self.k1_tiles * self.sfa_stage_bytes)
                    is_last_u = Int32(1) if (u + gdx >= n_work) else Int32(0)
                    for kt in cutlass.range(self.k1_tiles, unroll=1):
                        cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                a_full + st.index, self.tma_bytes_a
                            )
                            _bulk_g2s_evict(
                                sfa_base + st.index * Int32(self.sfa_stage_bytes),
                                sf_tile_base + Int64(kt * Int32(self.sfa_stage_bytes)),
                                Int32(self.sfa_stage_bytes),
                                (a_full + st.index).toint(),
                                wp,
                            )
                        cute.copy(
                            tma_a,
                            tAgA[(None, mt, kt, ex)],
                            tAsA[(None, st.index)],
                            tma_bar_ptr=a_full + st.index,
                            cache_policy=wp,
                        )
                        if cutlass.const_expr(self.use_pdl):
                            if is_last_u != Int32(0) and kt == pdl_kt:
                                with cute.arch.elect_one():
                                    _gdc_launch()
                        st.advance()
            elif warp_idx == Int32(5):
                row = lane >> Int32(2)
                pair = lane & Int32(3)
                c0 = pair << Int32(1)
                c1 = c0 + Int32(1)
                sw0 = (c0 ^ row) << Int32(4)
                sw1 = (c1 ^ row) << Int32(4)
                row_sb_off = row * Int32(128)
                sfb_lane_off = pair * Int32(_SFB_CHUNK_STRIDE) + row * Int32(16)
                st = make_pipeline_state(PipelineUserType.Producer, Stages)
                for u in cutlass.range(bidx, n_work, gdx, unroll=1):
                    y = u // Int32(self.m1_tiles)
                    r0 = y * Int32(TILE_N)
                    n_rows = _ld_s32(limit_addr + Int64(y) * Int64(4)) - r0
                    valid = row < n_rows
                    tok = Int32(0)
                    if valid:
                        tok = _ld_s32(p2t_addr + Int64(r0 + row) * Int64(4))
                    x_row = xq_addr + Int64(tok) * Int64(self.h_bytes)
                    xsf_row = xsf_addr + Int64(tok) * Int64(self.h_sf_bytes)
                    for kt in cutlass.range(self.k1_tiles, unroll=1):
                        cute.arch.mbarrier_wait(ab_empty + st.index, st.phase)
                        if valid:
                            sb_st = sb_base + st.index * Int32(self.b_stage_bytes) + row_sb_off
                            src = x_row + Int64(kt * Int32(128))
                            _cp_async_16(sb_st + sw0, src + Int64(c0 * Int32(16)))
                            _cp_async_16(sb_st + sw1, src + Int64(c1 * Int32(16)))
                            _cp_async_4(
                                sfb_base + st.index * Int32(_SFB_STAGE_STRIDE) + sfb_lane_off,
                                xsf_row + Int64(kt * Int32(16) + pair * Int32(4)),
                            )
                        _cp_async_arrive_noinc((b_full + st.index).toint())
                        st.advance()
            elif warp_idx == Int32(6):
                tCrA = tiled_mma.make_fragment_A(sA)
                tCrB = tiled_mma.make_fragment_B(sB)
                acc_shape = tiled_mma.partition_shape_C((TILE_M, TILE_N))
                tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
                tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
                sfa_col = NUM_ACC * TILE_N
                sfb_col = sfa_col + self.num_sfa_tmem_cols
                tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma,
                    tiled_mma.shape_mnk,
                    SF_VEC,
                    cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
                )
                tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma,
                    (TILE_M, TILE_N, TILE_K),
                    SF_VEC,
                    cute.slice_(sfb_smem_layout_std, (None, None, None, 0)),
                )
                tCtSFA = cute.make_tensor(
                    cute.recast_ptr(tmem_ptr + sfa_col, dtype=self.sf_dtype), tCtSFA_layout
                )
                tCtSFB = cute.make_tensor(
                    cute.recast_ptr(tmem_ptr + sfb_col, dtype=self.sf_dtype), tCtSFB_layout
                )
                copy_sfa, tCsSFA_s2t, tCtSFA_s2t = s2t_copy(
                    sSFA, tCtSFA, self.cta_group, self.sf_dtype
                )
                copy_sfb, tCsSFB_s2t, tCtSFB_s2t = s2t_copy(
                    sSFB, tCtSFB, self.cta_group, self.sf_dtype
                )
                num_kphases = cute.size(tCrA, mode=[2])
                ab_st = make_pipeline_state(PipelineUserType.Consumer, Stages)
                acc_st = make_pipeline_state(PipelineUserType.Producer, NUM_ACC)
                for _u in cutlass.range(bidx, n_work, gdx, unroll=1):
                    tCtAcc = cute.make_tensor(tmem_ptr + acc_st.index * TILE_N, tCtAcc_fake.layout)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kt in cutlass.range(self.k1_tiles, unroll=1):
                        cute.arch.mbarrier_wait(a_full + ab_st.index, ab_st.phase)
                        cute.copy(
                            copy_sfa, tCsSFA_s2t[(None, None, None, None, ab_st.index)], tCtSFA_s2t
                        )
                        if kt == Int32(0):
                            cute.arch.mbarrier_wait(acc_empty + acc_st.index, acc_st.phase)
                        cute.arch.mbarrier_wait(b_full + ab_st.index, ab_st.phase)
                        cute.copy(
                            copy_sfb, tCsSFB_s2t[(None, None, None, None, ab_st.index)], tCtSFB_s2t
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
            elif warp_idx < Int32(4):
                thr_mma = tiled_mma.get_slice(0)
                acc_shape = tiled_mma.partition_shape_C((TILE_M, TILE_N))
                tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
                tCcL = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, TILE_N)))
                cute.arch.mbarrier_wait(tmem_bar, 0)
                tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(TILE_N), tcgen05.Pack.NONE),
                    self.acc_dtype,
                )
                epi_tile = (TILE_M, TILE_N)
                tAcc0 = cute.flat_divide(
                    cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[((None, None), 0, 0)], epi_tile
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc0[(None, None, 0, 0)])
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                tTR_cL = thr_copy_t2r.partition_D(
                    cute.flat_divide(tCcL[((None, None), 0, 0)], epi_tile)
                )
                rAcc = cute.make_rmem_tensor(tTR_cL[(None, None, None, 0, 0)].shape, self.acc_dtype)
                row0, _c0 = tTR_cL[(None, None, None, 0, 0)][0]
                wq = row0 // Int32(32)
                q = row0 % Int32(32)
                is_up = Int32(1) if ((q >> Int32(3)) & Int32(1)) == Int32(0) else Int32(0)
                evict_last = _policy_evict_last()
                acc_st = make_pipeline_state(PipelineUserType.Consumer, NUM_ACC)

                for u in cutlass.range(bidx, n_work, gdx, unroll=1):
                    y = u // Int32(self.m1_tiles)
                    mt = u - y * Int32(self.m1_tiles)
                    ex = _ld_s32(batch_addr + Int64(y) * Int64(4))
                    r0 = y * Int32(TILE_N)
                    n_rows = _ld_s32(limit_addr + Int64(y) * Int64(4)) - r0
                    cute.arch.mbarrier_wait(acc_full + acc_st.index, acc_st.phase)
                    tAcc = cute.flat_divide(
                        cute.make_tensor(tmem_ptr + acc_st.index * TILE_N, tCtAcc_fake.layout)[
                            ((None, None), 0, 0)
                        ],
                        epi_tile,
                    )
                    cute.copy(
                        tiled_copy_t2r,
                        thr_copy_t2r.partition_S(tAcc)[(None, None, None, 0, 0)],
                        rAcc,
                    )
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.mbarrier_arrive(acc_empty + acc_st.index)
                    acc_st.advance()
                    a1 = _ld_nc_f32(alpha1_addr + Int64(ex) * Int64(4))
                    sc = _ld_nc_f32(scale_c_addr + Int64(ex) * Int64(4))
                    c1 = _mul_rn(a1, Float32(LOG2E))
                    for j in cutlass.range_constexpr(TILE_N):
                        if Int32(j) < n_rows:
                            _fc1_swiglu_quant_store_8x4(
                                rAcc[j],
                                a1,
                                sc,
                                c1,
                                is_up,
                                y,
                                Int32(j),
                                mt,
                                wq,
                                lane,
                                self.i_bytes,
                                self.k_groups,
                                h_addr,
                                hsf_addr,
                                evict_last,
                            )
        else:
            if cutlass.const_expr(self.use_pdl):
                if warp_idx == Int32(4):
                    with cute.arch.elect_one():
                        _gdc_launch()

        cute.arch.barrier()
        if warp_idx == Int32(6):
            cute.arch.dealloc_tmem(
                cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr),
                self.num_tmem_cols,
            )
        return


TinyMTcgen05Fc1Kernel.kernel.set_name_prefix(
    TinyMTcgen05Fc1Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# Workspace & Host Launch APIs
# ---------------------------------------------------------------------------
@dataclass
class TinyMMoeWorkspace:
    """Pre-allocated GPU buffers for zero-allocation CUDA-graph replay."""

    h: torch.Tensor
    hsf: torch.Tensor
    partials: torch.Tensor
    state: torch.Tensor
    out: torch.Tensor
    cap_rows: int
    max_ctas: int
    hidden: int
    inter: int
    max_split_k: int


def make_workspace(
    cap_rows: int,
    hidden: int,
    inter: int,
    device: torch.device,
    *,
    max_split_k: int = 5,
) -> TinyMMoeWorkspace:
    cap = max(TILE_N, ((int(cap_rows) + TILE_N - 1) // TILE_N) * TILE_N)
    max_ctas = cap // TILE_N
    m1_tiles = (2 * inter) // TILE_M
    k_groups = inter // 64
    return TinyMMoeWorkspace(
        h=torch.empty((cap, inter // 2), dtype=torch.uint8, device=device),
        hsf=torch.empty((max_ctas * k_groups * 32,), dtype=torch.uint8, device=device),
        partials=torch.empty(
            (max_ctas * m1_tiles, max(1, int(max_split_k)), TILE_N, TILE_M),
            dtype=torch.float32,
            device=device,
        ),
        state=torch.zeros((_STATE_WORDS,), dtype=torch.int32, device=device),
        out=torch.empty((cap, hidden), dtype=torch.bfloat16, device=device),
        cap_rows=cap,
        max_ctas=max_ctas,
        hidden=hidden,
        inter=inter,
        max_split_k=max(1, int(max_split_k)),
    )


_COMPILED_FC12: dict = {}
_COMPILED_FC2: dict = {}
_COMPILED_FC1: dict = {}


def _get_default_workspace(
    cap_rows: int, hidden: int, inter: int, device: torch.device, max_split_k: int = 5
) -> TinyMMoeWorkspace:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "tiny_m_nvfp4_moe_fc12: pre-allocate workspace via make_workspace() before CUDA graph capture"
        )
    return make_workspace(
        max(cap_rows, MAX_TILES * TILE_N),
        hidden,
        inter,
        device,
        max_split_k=max(max_split_k, 5),
    )


def supports(
    w31_shape: tuple[int, ...],
    w2_shape: tuple[int, ...],
    max_ctas: int,
    split_k: int = 2,
) -> bool:
    if len(w31_shape) != 3 or len(w2_shape) != 3:
        return False
    e1, two_i, half_h = w31_shape
    e2, h, half_i = w2_shape
    if e1 != e2 or e1 <= 0:
        return False
    if two_i != 2 * (2 * half_i) or h != 2 * half_h:
        return False
    inter = two_i // 2
    return (
        h >= TILE_K
        and h % TILE_K == 0
        and h % TILE_M == 0
        and inter >= 128
        and inter % 128 == 0
        and two_i // TILE_M <= MAX_M1_TILES
        and split_k >= 1
        and (h // TILE_K) % split_k == 0
        and 1 <= max_ctas <= MAX_TILES
    )


def compile_tiny_m_fc12(
    hidden: int,
    inter: int,
    device: Optional[torch.device] = None,
    *,
    split_k: int = 2,
    ctas_per_sm: int = 3,
    num_stages: int = NUM_STAGES,
    use_pdl: Optional[bool] = None,
    zero_tail: bool = False,
    pre_pdl_tables: bool = False,
):
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device(device)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    pdl = bool(get_env_enable_pdl()) if use_pdl is None else bool(use_pdl)
    key = (
        dev_idx,
        int(hidden),
        int(inter),
        int(split_k),
        int(ctas_per_sm),
        int(num_stages),
        pdl,
        bool(zero_tail),
        bool(pre_pdl_tables),
    )
    fn = _COMPILED_FC12.get(key)
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("compile_tiny_m_fc12 must run before CUDA graph capture")
    kern = TinyMNvfp4Tcgen05Fc12Kernel(
        int(hidden),
        int(inter),
        split_k=int(split_k),
        ctas_per_sm=int(ctas_per_sm),
        num_stages=int(num_stages),
        use_pdl=pdl,
        zero_tail=bool(zero_tail),
        pre_pdl_tables=bool(pre_pdl_tables),
    )
    d_w = torch.empty((1, 2 * inter, hidden // 2), dtype=torch.uint8, device=device)
    d_s = torch.empty((1, 2 * inter, hidden // SF_VEC), dtype=torch.uint8, device=device)
    d_w2 = torch.empty((1, hidden, inter // 2), dtype=torch.uint8, device=device)
    d_s2 = torch.empty((1, hidden, inter // SF_VEC), dtype=torch.uint8, device=device)
    ptrs = (
        gmem_ptr(d_w, cutlass.Float4E2M1FN, 32),
        gmem_ptr(d_s, cutlass.Float8E4M3FN, 16),
        gmem_ptr(d_w2, cutlass.Float4E2M1FN, 32),
        gmem_ptr(d_s2, cutlass.Float8E4M3FN, 16),
        gmem_ptr(d_w2, cutlass.Float4E2M1FN, 32),
    )
    z64 = Int64(0)
    z32 = Int32(0)
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    fn = cute.compile(
        kern,
        *ptrs,
        z64,
        z64,
        z64,
        z64,
        z64,
        z64,
        z32,
        z64,
        z64,
        z64,
        z64,
        z64,
        z64,
        z64,
        z64,
        Int32(64),
        Int32(152),
        stream,
    )
    _COMPILED_FC12[key] = fn
    return fn


def compile_tiny_m_fc2(
    hidden: int,
    inter: int,
    device: Optional[torch.device] = None,
    *,
    ctas_per_sm: int = 3,
    num_stages: int = NUM_STAGES,
    use_pdl: Optional[bool] = None,
    zero_tail: bool = False,
):
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device(device)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    pdl = bool(get_env_enable_pdl()) if use_pdl is None else bool(use_pdl)
    key = (
        dev_idx,
        int(hidden),
        int(inter),
        int(ctas_per_sm),
        int(num_stages),
        pdl,
        bool(zero_tail),
    )
    fn = _COMPILED_FC2.get(key)
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("compile_tiny_m_fc2 must run before CUDA graph capture")
    kern = TinyMTcgen05Fc2Kernel(
        int(hidden),
        int(inter),
        ctas_per_sm=int(ctas_per_sm),
        num_stages=int(num_stages),
        use_pdl=pdl,
        zero_tail=bool(zero_tail),
    )
    d_w2 = torch.empty((1, hidden, inter // 2), dtype=torch.uint8, device=device)
    d_s2 = torch.empty((1, hidden, inter // SF_VEC), dtype=torch.uint8, device=device)
    ptrs = (
        gmem_ptr(d_w2, cutlass.Float4E2M1FN, 32),
        gmem_ptr(d_s2, cutlass.Float8E4M3FN, 16),
        gmem_ptr(d_w2, cutlass.Float4E2M1FN, 32),
    )
    z64 = Int64(0)
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    fn = cute.compile(
        kern,
        *ptrs,
        z64,
        z64,
        z64,
        z64,
        z64,
        z64,
        z64,
        Int32(64),
        Int32(64),
        Int32(152),
        stream,
    )
    _COMPILED_FC2[key] = fn
    return fn


#: Recommended bitwise-identical tile-8 trtllm-gen FC1 cubin tactic to pair with
#: `tiny_m_nvfp4_moe_fc2` on 64- and 128-expert TEP windows (`M = 4..16`), matching
#: `modeling.py`'s `_DP_MOE_LOWM_FC2_TACTIC` (adds +10..21 us at M=8,12 over `(8, 0)`).
TINY_M_FC1_TACTIC = (8, 53)


def select_tiny_m_fc2_plan(rows: int, local_experts: int) -> tuple[int, int]:
    """Select measured-optimal `(ctas_per_sm, num_stages)` on GB300 SM103 for `(rows, local_experts)`.

    Verified via 48-layer HBM-cold ABBA CUDA-graph sweeps on GB300:
      - `rows <= 4` (E=64 or E=128) or `E <= 64 and rows <= 8`: `(2, 4)` (2 CTAs/SM, 4 stages;
        full register budget + overlaps multi-tile experts cleanly; +29.0 / +40.2 / +29.1 us).
      - `E <= 64 and rows > 8` or `E >= 128 and 5 <= rows <= 12`: `(3, 3)` (3 CTAs/SM = 456
        resident CTAs fits 160..400 FC2 tiles in 1 wave; +47.9..71.1 us).
      - `E >= 128 and rows > 12` (multi-wave 480+ FC2 tiles): `(2, 4)` (overlaps wave-1 TMA
        with wave-0 MMA; +43.4 us Mode A, +54.9 us Mode B).
    """
    if (
        rows <= 4
        or (local_experts <= 64 and (rows <= 8 or rows >= 24))
        or (local_experts >= 128 and rows > 12)
    ):
        return (2, 4)
    return (3, 3)


def tiny_m_nvfp4_moe_fc2(
    act: torch.Tensor,
    act_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    scale: torch.Tensor,
    cta_batch: torch.Tensor,
    cta_limit: torch.Tensor,
    num_ctas: torch.Tensor,
    out: torch.Tensor,
    *,
    ctas_per_sm: Optional[int] = None,
    num_stages: Optional[int] = None,
    rows_hint: Optional[int] = None,
    use_pdl: Optional[bool] = None,
    cubin_k_tile: int = 256,
) -> torch.Tensor:
    """Run ultra-lean SM103 tcgen05 NVFP4 FC2 (bitwise identical to trtllm-gen FC2 cubin)."""
    dev = act.device
    w2_u8 = w2.view(torch.uint8)
    act_u8 = act.view(torch.uint8)
    act_sf_u8 = act_sf.view(torch.uint8)
    e_local, hidden, half_i = w2_u8.shape
    inter = 2 * half_i
    max_ctas = int(cta_batch.numel())
    cap_rows = max_ctas * TILE_N
    if (
        not act_u8.is_cuda
        or not act_u8.is_contiguous()
        or act_u8.data_ptr() % 16 != 0
        or act_u8.dim() != 2
        or act_u8.shape[0] < cap_rows
        or act_u8.shape[1] != inter // 2
    ):
        raise ValueError(
            f"act must be 16B-aligned contiguous CUDA uint8 [>={cap_rows}, {inter // 2}], "
            f"got {tuple(act_u8.shape)}"
        )
    if not act_sf_u8.is_cuda or act_sf_u8.device != dev or not act_sf_u8.is_contiguous():
        raise ValueError("act_sf must be contiguous CUDA tensor on act.device")
    if (
        not out.is_cuda
        or out.device != dev
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or out.data_ptr() % 8 != 0
        or out.dim() != 2
        or out.shape[0] < cap_rows
        or out.shape[1] != hidden
    ):
        raise ValueError(
            f"out must be 8B-aligned contiguous CUDA bf16 [>={cap_rows}, {hidden}], "
            f"got {tuple(out.shape)}"
        )
    if ctas_per_sm is None or num_stages is None:
        r_hint = rows_hint if rows_hint is not None else max(1, min(32, max_ctas // 4))
        auto_csm, auto_st = select_tiny_m_fc2_plan(r_hint, e_local)
        ctas_per_sm = auto_csm if ctas_per_sm is None else ctas_per_sm
        num_stages = auto_st if num_stages is None else num_stages
    zero_tail = inter % int(cubin_k_tile) != 0 and inter % TILE_K == 0
    fn = compile_tiny_m_fc2(
        hidden,
        inter,
        dev,
        ctas_per_sm=ctas_per_sm,
        num_stages=num_stages,
        use_pdl=use_pdl,
        zero_tail=zero_tail,
    )
    avail_sms = max(1, torch.cuda.get_device_properties(dev).multi_processor_count - sm_reserve())
    grid_ctas = min(max(1, max_ctas * (hidden // TILE_M)), avail_sms * int(ctas_per_sm))
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    ptrs = (
        gmem_ptr(w2_u8, cutlass.Float4E2M1FN, 32),
        gmem_ptr(w2_sf.view(torch.uint8), cutlass.Float8E4M3FN, 16),
        gmem_ptr(w2_u8, cutlass.Float4E2M1FN, 32),
    )
    fn(
        *ptrs,
        Int64(act.data_ptr()),
        Int64(act_sf.data_ptr()),
        Int64(out.data_ptr()),
        Int64(scale.data_ptr()),
        Int64(cta_batch.data_ptr()),
        Int64(cta_limit.data_ptr()),
        Int64(num_ctas.data_ptr()),
        Int32(max_ctas),
        Int32(e_local),
        Int32(grid_ctas),
        stream,
    )
    return out


def tiny_m_nvfp4_moe_fc12(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    p2t: torch.Tensor,
    cta_batch: torch.Tensor,
    cta_limit: torch.Tensor,
    num_ctas: torch.Tensor,
    w31: torch.Tensor,
    w31_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    scale_c: torch.Tensor,
    alpha1: torch.Tensor,
    alpha2: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    workspace: Optional[TinyMMoeWorkspace] = None,
    split_k: int = 2,
    ctas_per_sm: int = 3,
    num_stages: int = NUM_STAGES,
    use_pdl: Optional[bool] = None,
    zero_tail: bool = False,
    pre_pdl_tables: bool = False,
) -> torch.Tensor:
    """Run single-launch queue-free Split-K tcgen05 NVFP4 MoE FC1+SwiGLU+Quant+FC2."""
    dev = xq.device
    w31_u8 = w31.view(torch.uint8)
    w2_u8 = w2.view(torch.uint8)
    e_local, two_i, half_h = w31_u8.shape
    hidden = 2 * half_h
    inter = two_i // 2
    max_ctas = int(cta_batch.numel())
    cap_rows = max_ctas * TILE_N

    if not supports(w31_u8.shape, w2_u8.shape, max_ctas, split_k=split_k):
        raise ValueError(
            f"tiny_m_nvfp4_moe_fc12: unsupported shape w31={tuple(w31_u8.shape)}, "
            f"w2={tuple(w2_u8.shape)}, max_ctas={max_ctas}, split_k={split_k}"
        )

    ws = (
        workspace
        if workspace is not None
        else _get_default_workspace(cap_rows, hidden, inter, dev, max_split_k=split_k)
    )
    if (
        ws.cap_rows < cap_rows
        or ws.max_split_k < split_k
        or ws.hidden != hidden
        or ws.inter != inter
    ):
        raise ValueError(
            f"workspace (cap_rows={ws.cap_rows}, hidden={ws.hidden}, inter={ws.inter}, "
            f"max_split_k={ws.max_split_k}) incompatible with required "
            f"({cap_rows}, {hidden}, {inter}, {split_k})"
        )
    out_t = out if out is not None else ws.out[:cap_rows]
    if (
        out_t.dim() != 2
        or out_t.shape[0] < cap_rows
        or out_t.shape[1] != hidden
        or out_t.dtype != torch.bfloat16
        or not out_t.is_contiguous()
    ):
        raise ValueError(
            f"out must be contiguous bf16 [>={cap_rows}, {hidden}], got {tuple(out_t.shape)}"
        )

    fn = compile_tiny_m_fc12(
        hidden,
        inter,
        dev,
        split_k=split_k,
        ctas_per_sm=ctas_per_sm,
        num_stages=num_stages,
        use_pdl=use_pdl,
        zero_tail=zero_tail,
        pre_pdl_tables=pre_pdl_tables,
    )
    avail_sms = max(1, torch.cuda.get_device_properties(dev).multi_processor_count - sm_reserve())
    grid_ctas = avail_sms * int(ctas_per_sm)
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)

    ptrs = (
        gmem_ptr(w31_u8, cutlass.Float4E2M1FN, 32),
        gmem_ptr(w31_sf.view(torch.uint8), cutlass.Float8E4M3FN, 16),
        gmem_ptr(w2_u8, cutlass.Float4E2M1FN, 32),
        gmem_ptr(w2_sf.view(torch.uint8), cutlass.Float8E4M3FN, 16),
        gmem_ptr(w2_u8, cutlass.Float4E2M1FN, 32),
    )
    fn(
        *ptrs,
        Int64(xq.data_ptr()),
        Int64(xsf.data_ptr()),
        Int64(p2t.data_ptr()),
        Int64(cta_batch.data_ptr()),
        Int64(cta_limit.data_ptr()),
        Int64(num_ctas.data_ptr()),
        Int32(max_ctas),
        Int64(scale_c.data_ptr()),
        Int64(alpha1.data_ptr()),
        Int64(alpha2.data_ptr()),
        Int64(ws.h.data_ptr()),
        Int64(ws.hsf.data_ptr()),
        Int64(ws.partials.data_ptr()),
        Int64(out_t.data_ptr()),
        Int64(ws.state.data_ptr()),
        Int32(e_local),
        Int32(grid_ctas),
        stream,
    )
    return out_t


def supports_fc1(w31_shape: tuple[int, ...], max_ctas: int) -> bool:
    """Whether `tiny_m_nvfp4_moe_fc1` supports `w31_shape=[E, 2*I, H//2]` and `max_ctas`."""
    if len(w31_shape) != 3:
        return False
    e_local, two_i, half_h = w31_shape
    if e_local <= 0 or two_i <= 0 or half_h <= 0 or two_i % 2 != 0:
        return False
    hidden = 2 * half_h
    inter = two_i // 2
    return (
        hidden >= TILE_K
        and hidden % TILE_K == 0
        and two_i >= TILE_M
        and two_i % TILE_M == 0
        and inter % 64 == 0
        and 1 <= max_ctas <= MAX_TILES
    )


def select_tiny_m_fc1_plan(rows: int, local_experts: int) -> tuple[int, int, int]:
    """Select measured-optimal `(ctas_per_sm, num_stages, pdl_kt)` on GB300 SM103 for FC1.

    Verified via 48-layer HBM-cold ABBA CUDA-graph sweeps on GB300 against
    the Wave-1 winner (`run_moe_prerouted_fc1(8,53) + tiny_m_nvfp4_moe_fc2`):
      - Single 7-warp 10-stage K256 kernel (`ctas_per_sm=1, num_stages=10`, 200 KB SMEM,
        entire `H=2560` in flight simultaneously) beats baseline across ALL 8 `(E, M)` configs
        (`M=4,8,12,16` on both `E=64` TEP8 and `E=128` TEP4) with 0-bit-diff parity:
        +11.6..+21.2 us on TEP8 and +11.6..+27.2 us on TEP4.
      - Runtime `pdl_kt` schedules `griddepcontrol.launch_dependents` cleanly into
        `TinyMTcgen05Fc2Kernel` without Cycle-0 contention: `7` for `rows <= 4`, `6` for
        `5 <= rows <= 8`, `0` for `local_experts >= 128 and rows >= 16`, and `5` otherwise.
    """
    if rows <= 4:
        return (1, _FC1_MAX_STAGES, 7)
    if rows <= 8:
        return (1, _FC1_MAX_STAGES, 6)
    if local_experts >= 128 and rows >= 16:
        return (1, _FC1_MAX_STAGES, 0)
    return (1, _FC1_MAX_STAGES, 5)


def compile_tiny_m_fc1(
    hidden: int,
    inter: int,
    device: Optional[torch.device] = None,
    *,
    ctas_per_sm: int = 1,
    num_stages: int = _FC1_MAX_STAGES,
    use_pdl: Optional[bool] = None,
):
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device(device)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    pdl = bool(get_env_enable_pdl()) if use_pdl is None else bool(use_pdl)
    eff_stages = min(int(num_stages), int(hidden) // TILE_K, _FC1_MAX_STAGES)
    key = (dev_idx, int(hidden), int(inter), int(ctas_per_sm), eff_stages, pdl)
    fn = _COMPILED_FC1.get(key)
    if fn is not None:
        return fn
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("compile_tiny_m_fc1 must run before CUDA graph capture")
    kern = TinyMTcgen05Fc1Kernel(
        int(hidden),
        int(inter),
        ctas_per_sm=int(ctas_per_sm),
        num_stages=eff_stages,
        use_pdl=pdl,
    )
    d_w1 = torch.empty((1, 2 * inter, hidden // 2), dtype=torch.uint8, device=device)
    ptrs = (
        gmem_ptr(d_w1, cutlass.Float4E2M1FN, 32),
        gmem_ptr(d_w1, cutlass.Float4E2M1FN, 32),
    )
    z64 = Int64(0)
    z32 = Int32(0)
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    fn = cute.compile(
        kern,
        *ptrs,
        z64,
        z64,
        z64,
        z64,
        z64,
        z64,
        z64,
        z32,
        z64,
        z64,
        z64,
        z64,
        Int32(64),
        Int32(152),
        Int32(5),
        stream,
    )
    _COMPILED_FC1[key] = fn
    return fn


def tiny_m_nvfp4_moe_fc1(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    p2t: torch.Tensor,
    cta_batch: torch.Tensor,
    cta_limit: torch.Tensor,
    num_ctas: torch.Tensor,
    w31: torch.Tensor,
    w31_sf: torch.Tensor,
    scale_c: torch.Tensor,
    alpha1: torch.Tensor,
    h: Optional[torch.Tensor] = None,
    hsf: Optional[torch.Tensor] = None,
    *,
    workspace: Optional[TinyMMoeWorkspace] = None,
    ctas_per_sm: Optional[int] = None,
    num_stages: Optional[int] = None,
    pdl_kt: Optional[int] = None,
    rows_hint: Optional[int] = None,
    use_pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run 7-warp 10-stage SM103 tcgen05 NVFP4 MoE FC1+SwiGLU+Quant (bit-exact vs trtllm-gen)."""
    dev = xq.device
    w31_u8 = w31.view(torch.uint8)
    w31_sf_u8 = w31_sf.view(torch.uint8)
    xq_u8 = xq.view(torch.uint8)
    xsf_u8 = xsf.view(torch.uint8)
    e_local, two_i, half_h = w31_u8.shape
    hidden = 2 * half_h
    inter = two_i // 2
    max_ctas = int(cta_batch.numel())
    cap_rows = max_ctas * TILE_N
    k_groups = inter // 64
    req_hsf = max_ctas * k_groups * 32

    if not supports_fc1(w31_u8.shape, max_ctas):
        raise ValueError(
            f"tiny_m_nvfp4_moe_fc1: unsupported shape w31={tuple(w31_u8.shape)}, max_ctas={max_ctas}"
        )
    if (
        not w31_sf_u8.is_cuda
        or w31_sf_u8.device != dev
        or not w31_sf_u8.is_contiguous()
        or w31_sf_u8.data_ptr() % 16 != 0
    ):
        raise ValueError("w31_sf must be 16B-aligned contiguous CUDA tensor on xq.device")
    if (
        not xq_u8.is_cuda
        or not xq_u8.is_contiguous()
        or xq_u8.data_ptr() % 16 != 0
        or xq_u8.dim() != 2
        or xq_u8.shape[1] != hidden // 2
    ):
        raise ValueError(
            f"xq must be 16B-aligned contiguous CUDA uint8 [M, {hidden // 2}], got {tuple(xq_u8.shape)}"
        )
    if (
        not xsf_u8.is_cuda
        or xsf_u8.device != dev
        or not xsf_u8.is_contiguous()
        or xsf_u8.data_ptr() % 4 != 0
    ):
        raise ValueError("xsf must be 4B-aligned contiguous CUDA tensor on xq.device")

    if h is None or hsf is None:
        ws = (
            workspace
            if workspace is not None
            else _get_default_workspace(cap_rows, hidden, inter, dev, max_split_k=1)
        )
        if ws.cap_rows < cap_rows:
            raise ValueError(f"workspace cap_rows={ws.cap_rows} < required {cap_rows}")
        h_out = h if h is not None else ws.h[:cap_rows]
        hsf_out = hsf if hsf is not None else ws.hsf[:req_hsf]
    else:
        h_out = h
        hsf_out = hsf

    h_u8 = h_out.view(torch.uint8)
    hsf_u8 = hsf_out.view(torch.uint8)
    if (
        h_u8.dim() != 2
        or h_u8.shape[0] < cap_rows
        or h_u8.shape[1] != inter // 2
        or not h_u8.is_contiguous()
        or h_u8.data_ptr() % 8 != 0
    ):
        raise ValueError(
            f"h must be 8B-aligned contiguous uint8 [>={cap_rows}, {inter // 2}], got {tuple(h_u8.shape)}"
        )
    if not hsf_u8.is_contiguous() or hsf_u8.numel() < req_hsf:
        raise ValueError(
            f"hsf must be contiguous uint8 with >= {req_hsf} bytes, got {hsf_u8.numel()}"
        )

    r_hint = int(rows_hint) if rows_hint is not None else int(xq_u8.shape[0])
    auto_csm, auto_st, auto_pdl_kt = select_tiny_m_fc1_plan(r_hint, e_local)
    eff_csm = auto_csm if ctas_per_sm is None else int(ctas_per_sm)
    eff_st = auto_st if num_stages is None else int(num_stages)
    k1_tiles = hidden // TILE_K
    eff_pdl_kt = auto_pdl_kt if pdl_kt is None else int(pdl_kt)
    if eff_pdl_kt < 0:
        eff_pdl_kt = 0
    elif eff_pdl_kt >= k1_tiles:
        eff_pdl_kt = k1_tiles - 1

    fn = compile_tiny_m_fc1(
        hidden,
        inter,
        dev,
        ctas_per_sm=eff_csm,
        num_stages=eff_st,
        use_pdl=use_pdl,
    )
    avail_sms = max(1, torch.cuda.get_device_properties(dev).multi_processor_count - sm_reserve())
    grid_ctas = min(max(1, max_ctas * (two_i // TILE_M)), avail_sms * eff_csm)
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    ptrs = (
        gmem_ptr(w31_u8, cutlass.Float4E2M1FN, 32),
        gmem_ptr(w31_u8, cutlass.Float4E2M1FN, 32),
    )
    fn(
        *ptrs,
        Int64(w31_sf_u8.data_ptr()),
        Int64(xq_u8.data_ptr()),
        Int64(xsf_u8.data_ptr()),
        Int64(p2t.data_ptr()),
        Int64(cta_batch.data_ptr()),
        Int64(cta_limit.data_ptr()),
        Int64(num_ctas.data_ptr()),
        Int32(max_ctas),
        Int64(scale_c.data_ptr()),
        Int64(alpha1.data_ptr()),
        Int64(h_u8.data_ptr()),
        Int64(hsf_u8.data_ptr()),
        Int32(e_local),
        Int32(grid_ctas),
        Int32(eff_pdl_kt),
        stream,
    )
    return h_out, hsf_out


class TinyMNvfp4MoeFc1(OpWrapper):
    """SM103 tcgen05 7-warp 10-stage tiny-M NVFP4 MoE FC1 + SwiGLU + NVFP4 activation quant."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="TEP8 E=64 M=4 (b=1 MTP-3 verify)", spec=dict(local_experts=64, rows=4)),
        Cell(why="TEP8 E=64 M=8 (b=2 MTP-3 verify)", spec=dict(local_experts=64, rows=8)),
        Cell(why="TEP8 E=64 M=16 (b=4 MTP-3 verify)", spec=dict(local_experts=64, rows=16)),
        Cell(why="TEP4 E=128 M=4 (b=1 MTP-3 verify)", spec=dict(local_experts=128, rows=4)),
        Cell(why="TEP4 E=128 M=8 (b=2 MTP-3 verify)", spec=dict(local_experts=128, rows=8)),
        Cell(why="TEP4 E=128 M=16 (b=4 MTP-3 verify)", spec=dict(local_experts=128, rows=16)),
    )

    note = """
    Persistent 7-warp 10-stage K256 SM103 tcgen05 NVFP4 MoE FC1+SwiGLU+Quant kernel for tiny-M
    decode (M <= 32, E in {64, 128}, H=2560, I=640). Stateless; workspace is caller-owned.
    """

    def __call__(
        self,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        p2t: torch.Tensor,
        cta_batch: torch.Tensor,
        cta_limit: torch.Tensor,
        num_ctas: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        scale_c: torch.Tensor,
        alpha1: torch.Tensor,
        h: Optional[torch.Tensor] = None,
        hsf: Optional[torch.Tensor] = None,
        *,
        workspace: Optional[TinyMMoeWorkspace] = None,
        ctas_per_sm: Optional[int] = None,
        num_stages: Optional[int] = None,
        pdl_kt: Optional[int] = None,
        rows_hint: Optional[int] = None,
        use_pdl: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return tiny_m_nvfp4_moe_fc1(
            xq,
            xsf,
            p2t,
            cta_batch,
            cta_limit,
            num_ctas,
            w31,
            w31_sf,
            scale_c,
            alpha1,
            h,
            hsf,
            workspace=workspace,
            ctas_per_sm=ctas_per_sm,
            num_stages=num_stages,
            pdl_kt=pdl_kt,
            rows_hint=rows_hint,
            use_pdl=use_pdl,
        )

    def reference(self, *args, **kwargs):
        raise NotImplementedError(
            "test_w2b_tiny_m_moe_fc1.py builds the fp32 reference from dequantized NVFP4 weights"
        )

    def is_valid(
        self,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        p2t: torch.Tensor,
        cta_batch: torch.Tensor,
        cta_limit: torch.Tensor,
        num_ctas: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        scale_c: torch.Tensor,
        alpha1: torch.Tensor,
        h: Optional[torch.Tensor] = None,
        hsf: Optional[torch.Tensor] = None,
        *,
        workspace: Optional[TinyMMoeWorkspace] = None,
        ctas_per_sm: Optional[int] = None,
        num_stages: Optional[int] = None,
        pdl_kt: Optional[int] = None,
        rows_hint: Optional[int] = None,
        use_pdl: Optional[bool] = None,
    ) -> None:
        _ = (
            xsf,
            p2t,
            cta_limit,
            num_ctas,
            w31_sf,
            scale_c,
            alpha1,
            h,
            hsf,
            workspace,
            ctas_per_sm,
            num_stages,
            pdl_kt,
            rows_hint,
            use_pdl,
        )
        assert xq.dim() == 2 and xq.is_contiguous()
        assert supports_fc1(tuple(w31.view(torch.uint8).shape), int(cta_batch.numel()))


class TinyMNvfp4MoeFc2(OpWrapper):
    """SM103 tcgen05 3-CTA/SM tiny-M NVFP4 MoE FC2 (`[tiles*8, I/2] -> [tiles*8, H] bf16`)."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="TEP8 E=64 M=4 (b=1 MTP-3 verify)", spec=dict(local_experts=64, rows=4)),
        Cell(why="TEP8 E=64 M=8 (b=2 MTP-3 verify)", spec=dict(local_experts=64, rows=8)),
        Cell(why="TEP8 E=64 M=16 (b=4 MTP-3 verify)", spec=dict(local_experts=64, rows=16)),
        Cell(why="TEP4 E=128 M=4 (b=1 MTP-3 verify)", spec=dict(local_experts=128, rows=4)),
        Cell(why="TEP4 E=128 M=8 (b=2 MTP-3 verify)", spec=dict(local_experts=128, rows=8)),
        Cell(why="TEP4 E=128 M=16 (b=4 MTP-3 verify)", spec=dict(local_experts=128, rows=16)),
    )

    note = """
    Ultra-lean 3-CTA/SM SM103 tcgen05 NVFP4 MoE FC2 kernel for tiny-M decode (M <= 32, E in
    {64, 128}, I=640, H=2560) with pre-PDL weight TMA/SFA->TMEM prefetch.
    """

    def __call__(
        self,
        act: torch.Tensor,
        act_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        scale: torch.Tensor,
        cta_batch: torch.Tensor,
        cta_limit: torch.Tensor,
        num_ctas: torch.Tensor,
        out: torch.Tensor,
        *,
        ctas_per_sm: Optional[int] = None,
        num_stages: Optional[int] = None,
        rows_hint: Optional[int] = None,
        use_pdl: Optional[bool] = None,
        cubin_k_tile: int = 256,
    ) -> torch.Tensor:
        return tiny_m_nvfp4_moe_fc2(
            act,
            act_sf,
            w2,
            w2_sf,
            scale,
            cta_batch,
            cta_limit,
            num_ctas,
            out,
            ctas_per_sm=ctas_per_sm,
            num_stages=num_stages,
            rows_hint=rows_hint,
            use_pdl=use_pdl,
            cubin_k_tile=cubin_k_tile,
        )

    def reference(self, *args, **kwargs):
        raise NotImplementedError(
            "test_t7_tiny_m_trunk_moe_fc12.py builds the fp32 reference from dequantized NVFP4 weights"
        )

    def is_valid(
        self,
        act: torch.Tensor,
        act_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        scale: torch.Tensor,
        cta_batch: torch.Tensor,
        cta_limit: torch.Tensor,
        num_ctas: torch.Tensor,
        out: torch.Tensor,
        *,
        ctas_per_sm: Optional[int] = None,
        num_stages: Optional[int] = None,
        rows_hint: Optional[int] = None,
        use_pdl: Optional[bool] = None,
        cubin_k_tile: int = 256,
    ) -> None:
        _ = (
            act_sf,
            w2_sf,
            scale,
            cta_limit,
            num_ctas,
            ctas_per_sm,
            num_stages,
            rows_hint,
            use_pdl,
            cubin_k_tile,
        )
        w2_u8 = w2.view(torch.uint8)
        assert act.dim() == 2 and act.is_contiguous()
        assert w2_u8.dim() == 3 and out.dim() == 2 and out.dtype == torch.bfloat16
        assert int(cta_batch.numel()) >= 1 and out.shape[1] == w2_u8.shape[1]


tiny_m_nvfp4_moe_fc1_op = TinyMNvfp4MoeFc1()
tiny_m_nvfp4_moe_fc2_op = TinyMNvfp4MoeFc2()


__all__ = [
    "DEFAULT_MAX_M",
    "MAX_TILES",
    "TINY_M_FC1_TACTIC",
    "TINY_M_MOE_FC12_ENV",
    "TINY_M_MOE_FC1_ENV",
    "TinyMMoeWorkspace",
    "TinyMNvfp4MoeFc1",
    "TinyMNvfp4MoeFc2",
    "TinyMNvfp4Tcgen05Fc12Kernel",
    "TinyMTcgen05Fc1Kernel",
    "TinyMTcgen05Fc2Kernel",
    "compile_tiny_m_fc1",
    "compile_tiny_m_fc12",
    "compile_tiny_m_fc2",
    "make_workspace",
    "select_tiny_m_fc1_plan",
    "select_tiny_m_fc2_plan",
    "supports",
    "supports_fc1",
    "tiny_m_moe_fc12_enabled",
    "tiny_m_moe_fc12_max_m",
    "tiny_m_moe_fc1_enabled",
    "tiny_m_moe_fc1_max_m",
    "tiny_m_nvfp4_moe_fc1",
    "tiny_m_nvfp4_moe_fc1_op",
    "tiny_m_nvfp4_moe_fc12",
    "tiny_m_nvfp4_moe_fc2",
    "tiny_m_nvfp4_moe_fc2_op",
]
