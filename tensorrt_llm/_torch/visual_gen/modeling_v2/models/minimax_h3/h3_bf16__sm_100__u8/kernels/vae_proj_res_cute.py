# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blackwell SM100+ CuTe-DSL FP16 projections + fused FP32 residual + partial-sq RMSNorm
for MiniMax-H3 Video VAE.

Covers BOTH Video VAE decoder linear projections (``N = 2048``, dynamic ``M`` via ``cute.sym_int()``):
  1. ``attn.to_out[0]``: ``A [M, 2048]`` FP16 @ ``W [2048, 2048]^T`` FP16 + ``b [2048]`` FP16
  2. ``ff.net[2]`` (``ffn_down``): ``A [M, 8192]`` FP16 @ ``W [2048, 8192]^T`` FP16 + ``b [2048]`` FP16

Provides three composable ops:
  1. ``vae_proj_res_sumsq_cute(a, weight, bias, x, scale) -> (x1, sum_sq)``:
     Fuses FP16 projection + FP16 bias + FP32 scaled residual ``x1 = x + scale * (a @ W^T + b)``
     and emits per-N-tile FP32 partial sum-of-squares ``sum_sq [M, 8]`` directly from the GEMM
     epilogue (eliminating the standalone 184 MB FP16 projection write+read and the full-row
     squaring pass of ``scale_resid_rmsnorm``).
     Supports BOTH ``nsub=1`` (7-stage 2-CTA) and ``nsub=2`` + SM100 ``tcgen05`` A-operand
     collector (reading 736 MB ``ffn_down`` activations only 4x instead of 16x).
  2. ``vae_rmsnorm_from_partial_sq_cute(x1, sum_sq, weight, eps) -> norm_fp16``:
     Barrier-free, 0-SMEM single-pass SM100 CuTe-DSL RMSNorm consuming ``sum_sq [M, 8]`` via a
     single 32-byte L1-broadcast load per thread, converting FP32 ``x1`` -> FP16 ``norm_fp16``
     at HBM streaming peak.
  3. ``vae_proj_cute(a, weight, bias) -> out_fp16``:
     Standalone SM100 2-CTA FP16 GEMM + bias (used to cleanly decompose pure GEMM gain vs
     residual+sum_sq epilogue fusion gain).
"""

import os

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

N_DIM = 2048
SUPPORTED_K = (2048, 8192)
N_PARTIALS = N_DIM // 256  # 8 partial sum-of-squares columns per row
MIN_FUSED_ROWS = 16384  # Engage fused ffn_down on large single-wave decode batches (B >= 10)

# L2 cache-hint policy codes (Constexpr).
_POL_FIRST = 0
_POL_NORMAL = 1
_POL_LAST = 2

# Persistent CLC tile schedule codes (Constexpr).
_SCHED_MBAND_MINNER = 0
_SCHED_MBAND_NINNER = 1
_SCHED_NGROUP = 2

DEFAULT_VARIANT_TO_OUT = "nsub1_ninner_s7_wlast"
DEFAULT_VARIANT_FFN_DOWN = "nsub1_ninner_s7_wlast"
VARIANT_ENV_TO_OUT = "H3_VAE_TO_OUT_CUTE_VARIANT"
VARIANT_ENV_FFN_DOWN = "H3_VAE_FFN_DOWN_CUTE_VARIANT"

VARIANTS: dict[str, dict[str, object]] = {
    # ---- nsub=2 + tcgen05 A-collector (primary candidates) ----
    "nsub2_ninner_p2_2eg_wlast": dict(
        arch="nsub2",
        stages=4,
        hold_p=2,
        epi_groups=2,
        use_a_collector=True,
        schedule_mode=_SCHED_MBAND_NINNER,
        band_param=1,
        w_policy=_POL_LAST,
        x_policy=_POL_NORMAL,
        out_policy=_POL_NORMAL,
    ),
    "nsub2_ninner_p2_1eg_wlast": dict(
        arch="nsub2",
        stages=4,
        hold_p=2,
        epi_groups=1,
        use_a_collector=True,
        schedule_mode=_SCHED_MBAND_NINNER,
        band_param=1,
        w_policy=_POL_LAST,
        x_policy=_POL_NORMAL,
        out_policy=_POL_NORMAL,
    ),
    "nsub2_ninner_p2_2eg_xfirst": dict(
        arch="nsub2",
        stages=4,
        hold_p=2,
        epi_groups=2,
        use_a_collector=True,
        schedule_mode=_SCHED_MBAND_NINNER,
        band_param=1,
        w_policy=_POL_LAST,
        x_policy=_POL_FIRST,
        out_policy=_POL_NORMAL,
    ),
    "nsub2_ninner_p2_2eg_outfirst": dict(
        arch="nsub2",
        stages=4,
        hold_p=2,
        epi_groups=2,
        use_a_collector=True,
        schedule_mode=_SCHED_MBAND_NINNER,
        band_param=1,
        w_policy=_POL_LAST,
        x_policy=_POL_NORMAL,
        out_policy=_POL_FIRST,
    ),
    "nsub2_mband8_p2_2eg_wlast": dict(
        arch="nsub2",
        stages=4,
        hold_p=2,
        epi_groups=2,
        use_a_collector=True,
        schedule_mode=_SCHED_MBAND_MINNER,
        band_param=8,
        w_policy=_POL_LAST,
        x_policy=_POL_LAST,
        out_policy=_POL_NORMAL,
    ),
    "nsub2_mband16_p2_2eg_wlast": dict(
        arch="nsub2",
        stages=4,
        hold_p=2,
        epi_groups=2,
        use_a_collector=True,
        schedule_mode=_SCHED_MBAND_MINNER,
        band_param=16,
        w_policy=_POL_LAST,
        x_policy=_POL_LAST,
        out_policy=_POL_NORMAL,
    ),
    "nsub2_ngrp2_p2_2eg_wlast": dict(
        arch="nsub2",
        stages=4,
        hold_p=2,
        epi_groups=2,
        use_a_collector=True,
        schedule_mode=_SCHED_NGROUP,
        band_param=2,
        w_policy=_POL_LAST,
        x_policy=_POL_FIRST,
        out_policy=_POL_NORMAL,
    ),
    "nsub2_ninner_p2_2eg_noacol": dict(
        arch="nsub2",
        stages=4,
        hold_p=2,
        epi_groups=2,
        use_a_collector=False,
        schedule_mode=_SCHED_MBAND_NINNER,
        band_param=1,
        w_policy=_POL_LAST,
        x_policy=_POL_NORMAL,
        out_policy=_POL_NORMAL,
    ),
    # ---- nsub=1 (7-stage deep-pipeline comparators) ----
    "nsub1_ninner_s7_wlast": dict(
        arch="nsub1",
        stages=7,
        schedule_mode=_SCHED_MBAND_NINNER,
        band_param=1,
        w_policy=_POL_LAST,
        x_policy=_POL_LAST,
        out_policy=_POL_NORMAL,
    ),
    "nsub1_mband8_s7_wlast": dict(
        arch="nsub1",
        stages=7,
        schedule_mode=_SCHED_MBAND_MINNER,
        band_param=8,
        w_policy=_POL_LAST,
        x_policy=_POL_LAST,
        out_policy=_POL_NORMAL,
    ),
    "nsub1_mband16_s7_wlast": dict(
        arch="nsub1",
        stages=7,
        schedule_mode=_SCHED_MBAND_MINNER,
        band_param=16,
        w_policy=_POL_LAST,
        x_policy=_POL_LAST,
        out_policy=_POL_NORMAL,
    ),
    "nsub1_ngrp4_s7_wlast": dict(
        arch="nsub1",
        stages=7,
        schedule_mode=_SCHED_NGROUP,
        band_param=4,
        w_policy=_POL_LAST,
        x_policy=_POL_FIRST,
        out_policy=_POL_NORMAL,
    ),
}


def list_variants() -> tuple[str, ...]:
    """Return all registered Video VAE projection CuTe-DSL variant names."""
    return tuple(VARIANTS.keys())


def get_active_variant(k_dim: int) -> str:
    """Return the active variant for ``k_dim`` (2048 = to_out, 8192 = ffn_down)."""
    if k_dim == 2048:
        env_name = VARIANT_ENV_TO_OUT
        default = DEFAULT_VARIANT_TO_OUT
    else:
        env_name = VARIANT_ENV_FFN_DOWN
        default = DEFAULT_VARIANT_FFN_DOWN
    name = os.environ.get(env_name, default).strip()
    if name not in VARIANTS:
        logger.warning(
            f"Unknown {env_name}={name!r}; falling back to {default!r} "
            f"(available: {', '.join(VARIANTS)})"
        )
        return default
    return name


_CUTE_DSL_AVAILABLE = False
_PRIMS_AVAILABLE = False
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        import tvm_ffi  # noqa: F401
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.utils import blackwell_helpers as sm100

        _CUTE_DSL_AVAILABLE = True
        try:
            from cutlass.experimental import primitives as prims

            _PRIMS_AVAILABLE = True
        except ImportError:
            _PRIMS_AVAILABLE = False
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if _CUTE_DSL_AVAILABLE:
    F16 = cutlass.Float16
    F32 = cutlass.Float32
    KT = 64
    MAIN = (256, 256, KT)
    TAIL = (128, 256, KT)
    N_TILES = N_DIM // 256  # 8
    N_PAIRS = N_TILES // 2  # 4
    EPILOGUE_COLS = 32
    TMEM_PAGE_COLS = EPILOGUE_COLS  # 32
    CLUSTER = (2, 1, 1)
    THREADS_NSUB1 = 6 * 32
    CLC_READERS_NSUB1 = (2 * (1 + 4) + 1) * 32
    CLC_STAGES = 2
    CLC_RESPONSE_WORDS = 4
    MAX_STAGES = 7
    ACC_STAGES = 2
    ACC_COLS = 256
    MAIN_TX = 2 * (MAIN[0] // 2 + MAIN[1] // 2) * KT * 2
    TAIL_TX = 2 * (TAIL[0] // 2 + TAIL[1] // 2) * KT * 2
    MAIN_TX_NSUB2 = 2 * (MAIN[0] // 2 + 2 * (MAIN[1] // 2)) * KT * 2
    TAIL_TX_NSUB2 = 2 * (TAIL[0] // 2 + 2 * (TAIL[1] // 2)) * KT * 2

    EVICT_LAST = 0x14F0000000000000
    EVICT_FIRST = 0x12F0000000000000
    EVICT_NORMAL = 0x1000000000000000

    def _policy_i64(code: int):
        if code == _POL_FIRST:
            return cutlass.Int64(EVICT_FIRST)
        if code == _POL_LAST:
            return cutlass.Int64(EVICT_LAST)
        return cutlass.Int64(EVICT_NORMAL)

    @cute.jit
    def _decode_work(
        work: cutlass.Int32,
        main_rows: cutlass.Int32,
        n_units: cutlass.Constexpr,
        schedule_mode: cutlass.Constexpr,
        band_param: cutlass.Constexpr,
    ):
        main_items = main_rows * n_units
        is_main = work < main_items
        tw = work - main_items
        row = 2 * main_rows + tw // n_units
        col_u = tw % n_units
        if is_main:
            if cutlass.const_expr(schedule_mode == _SCHED_MBAND_MINNER):
                band_size = band_param * n_units
                band = work // band_size
                within = work % band_size
                height = cutlass.min(band_param, main_rows - band * band_param)
                safe_h = cutlass.max(height, cutlass.Int32(1))
                row = band * band_param + within % safe_h
                col_u = within // safe_h
            elif cutlass.const_expr(schedule_mode == _SCHED_MBAND_NINNER):
                row = work // n_units
                col_u = work % n_units
            else:
                group_size = cutlass.max(main_rows * band_param, cutlass.Int32(1))
                grp = work // group_size
                within = work % group_size
                row = within // band_param
                col_u = grp * band_param + within % band_param
        return is_main, row, col_u

    @dsl_user_op
    def _claimed_work(response: cute.Pointer, *, loc=None, ip=None):
        return cutlass.Int32(
            llvm.inline_asm(
                T.i32(),
                [response.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
                """{
                    .reg .b128 result;
                    .reg .pred cancelled;
                    ld.shared.b128 result, [$1];
                    clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 cancelled, result;
                    mov.s32 $0, -1;
                    @cancelled clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 $0, result;
                    @cancelled shr.u32 $0, $0, 1;
                }""",
                "=r,r,~{memory}",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ld_v8_stream(addr: cutlass.Int64, *, loc=None, ip=None):
        """32-byte streaming non-coherent load (8 FP32 elements)."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 "
            "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            cutlass.Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
        )

    @dsl_user_op
    def _ld_v8_keep(addr: cutlass.Int64, *, loc=None, ip=None):
        """32-byte L1-keep non-coherent load (8 FP32 or 16 FP16 elements)."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::evict_last.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return tuple(
            cutlass.Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
        )

    @dsl_user_op
    def _st_f32_l2_last(addr: cutlass.Int64, val: cutlass.Float32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Float32(val).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
            "st.global.L1::no_allocate.L2::cache_hint.f32 [$0], $1, pol;\n}",
            "l,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_v4_l2_normal(
        addr: cutlass.Int64,
        v0: cutlass.Uint32,
        v1: cutlass.Uint32,
        v2: cutlass.Uint32,
        v3: cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ):
        llvm.inline_asm(
            None,
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(v0).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(v1).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(v2).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(v3).ir_value(loc=loc, ip=ip),
            ],
            "st.global.L1::no_allocate.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _bias_pack_f16x2(
        acc_pair: cutlass.Uint64,
        bias_f16x2: cutlass.Uint32,
        *,
        loc=None,
        ip=None,
    ):
        """FP32 acc_pair + FP16 bias_f16x2 -> packed f16x2."""
        return cutlass.Uint32(
            llvm.inline_asm(
                T.i32(),
                [
                    acc_pair.ir_value(loc=loc, ip=ip),
                    bias_f16x2.ir_value(loc=loc, ip=ip),
                ],
                """{
                    .reg .b16 b0h, b1h;
                    .reg .f32 b0, b1, y0, y1;
                    .reg .b64 av, bv, yv;
                    mov.b64 av, $1;
                    mov.b32 { b0h, b1h }, $2;
                    cvt.f32.f16 b0, b0h;
                    cvt.f32.f16 b1, b1h;
                    mov.b64 bv, { b0, b1 };
                    add.rn.f32x2 yv, av, bv;
                    mov.b64 { y0, y1 }, yv;
                    cvt.rn.f16x2.f32 $0, y1, y0;
                }""",
                "=r,l,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _nobias_pack_f16x2(acc_pair: cutlass.Uint64, *, loc=None, ip=None):
        """FP32 acc_pair -> packed f16x2."""
        return cutlass.Uint32(
            llvm.inline_asm(
                T.i32(),
                [acc_pair.ir_value(loc=loc, ip=ip)],
                """{
                    .reg .f32 y0, y1;
                    mov.b64 { y0, y1 }, $1;
                    cvt.rn.f16x2.f32 $0, y1, y0;
                }""",
                "=r,l",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _fused_bias_res_sumsq_f32x2(
        acc_pair: cutlass.Uint64,
        bias_f16x2: cutlass.Uint32,
        x0_u32: cutlass.Uint32,
        x1_u32: cutlass.Uint32,
        s0_u32: cutlass.Uint32,
        s1_u32: cutlass.Uint32,
        ss0: cutlass.Float32,
        ss1: cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        """FP32 y = x + scale * (acc + bias_fp16), accumulating y^2 into (ss0, ss1)."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i64(), T.f32(), T.f32()]),
            [
                acc_pair.ir_value(loc=loc, ip=ip),
                bias_f16x2.ir_value(loc=loc, ip=ip),
                x0_u32.ir_value(loc=loc, ip=ip),
                x1_u32.ir_value(loc=loc, ip=ip),
                s0_u32.ir_value(loc=loc, ip=ip),
                s1_u32.ir_value(loc=loc, ip=ip),
                cutlass.Float32(ss0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(ss1).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b16 b0h, b1h;
                .reg .f32 b0, b1, y0, y1;
                .reg .b64 av, bv, xv, sv, yv;
                mov.b64 av, $3;
                mov.b32 { b0h, b1h }, $4;
                cvt.f32.f16 b0, b0h;
                cvt.f32.f16 b1, b1h;
                mov.b64 bv, { b0, b1 };
                add.rn.f32x2 av, av, bv;
                mov.b64 xv, { $5, $6 };
                mov.b64 sv, { $7, $8 };
                fma.rn.f32x2 yv, av, sv, xv;
                mov.b64 $0, yv;
                mov.b64 { y0, y1 }, yv;
                fma.rn.f32 $1, y0, y0, $9;
                fma.rn.f32 $2, y1, y1, $10;
            }""",
            "=l,=f,=f,l,r,r,r,r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            cutlass.Uint64(llvm.extractvalue(T.i64(), res, [0], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _fused_nobias_res_sumsq_f32x2(
        acc_pair: cutlass.Uint64,
        x0_u32: cutlass.Uint32,
        x1_u32: cutlass.Uint32,
        s0_u32: cutlass.Uint32,
        s1_u32: cutlass.Uint32,
        ss0: cutlass.Float32,
        ss1: cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        """FP32 y = x + scale * acc, accumulating y^2 into (ss0, ss1)."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i64(), T.f32(), T.f32()]),
            [
                acc_pair.ir_value(loc=loc, ip=ip),
                x0_u32.ir_value(loc=loc, ip=ip),
                x1_u32.ir_value(loc=loc, ip=ip),
                s0_u32.ir_value(loc=loc, ip=ip),
                s1_u32.ir_value(loc=loc, ip=ip),
                cutlass.Float32(ss0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(ss1).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f32 y0, y1;
                .reg .b64 av, xv, sv, yv;
                mov.b64 av, $3;
                mov.b64 xv, { $4, $5 };
                mov.b64 sv, { $6, $7 };
                fma.rn.f32x2 yv, av, sv, xv;
                mov.b64 $0, yv;
                mov.b64 { y0, y1 }, yv;
                fma.rn.f32 $1, y0, y0, $8;
                fma.rn.f32 $2, y1, y1, $9;
            }""",
            "=l,=f,=f,l,r,r,r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            cutlass.Uint64(llvm.extractvalue(T.i64(), res, [0], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
            cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _rstd_from_8_partial_sq_u32(
        s0: cutlass.Uint32,
        s1: cutlass.Uint32,
        s2: cutlass.Uint32,
        s3: cutlass.Uint32,
        s4: cutlass.Uint32,
        s5: cutlass.Uint32,
        s6: cutlass.Uint32,
        s7: cutlass.Uint32,
        eps: cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        """Exact IEEE FP32 1 / sqrt((s0+...+s7) / 2048 + eps)."""
        return cutlass.Float32(
            llvm.inline_asm(
                T.f32(),
                [
                    s0.ir_value(loc=loc, ip=ip),
                    s1.ir_value(loc=loc, ip=ip),
                    s2.ir_value(loc=loc, ip=ip),
                    s3.ir_value(loc=loc, ip=ip),
                    s4.ir_value(loc=loc, ip=ip),
                    s5.ir_value(loc=loc, ip=ip),
                    s6.ir_value(loc=loc, ip=ip),
                    s7.ir_value(loc=loc, ip=ip),
                    cutlass.Float32(eps).ir_value(loc=loc, ip=ip),
                ],
                """{
                    .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, t0, t1, tot, var, sq;
                    mov.b32 f0, $1;
                    mov.b32 f1, $2;
                    mov.b32 f2, $3;
                    mov.b32 f3, $4;
                    mov.b32 f4, $5;
                    mov.b32 f5, $6;
                    mov.b32 f6, $7;
                    mov.b32 f7, $8;
                    add.rn.f32 f0, f0, f1;
                    add.rn.f32 f2, f2, f3;
                    add.rn.f32 f4, f4, f5;
                    add.rn.f32 f6, f6, f7;
                    add.rn.f32 t0, f0, f2;
                    add.rn.f32 t1, f4, f6;
                    add.rn.f32 tot, t0, t1;
                    fma.rn.f32 var, tot, 0f3A000000, $9;
                    sqrt.rn.f32 sq, var;
                    div.rn.f32 $0, 0f3F800000, sq;
                }""",
                "=f,r,r,r,r,r,r,r,r,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _norm_pack_f32x2_to_f16x2(
        x0_u32: cutlass.Uint32,
        x1_u32: cutlass.Uint32,
        w0_u32: cutlass.Uint32,
        w1_u32: cutlass.Uint32,
        rstd: cutlass.Float32,
        *,
        loc=None,
        ip=None,
    ):
        """FP32 (x * rstd) * weight -> packed f16x2."""
        return cutlass.Uint32(
            llvm.inline_asm(
                T.i32(),
                [
                    x0_u32.ir_value(loc=loc, ip=ip),
                    x1_u32.ir_value(loc=loc, ip=ip),
                    w0_u32.ir_value(loc=loc, ip=ip),
                    w1_u32.ir_value(loc=loc, ip=ip),
                    cutlass.Float32(rstd).ir_value(loc=loc, ip=ip),
                ],
                """{
                    .reg .f32 y0, y1;
                    .reg .b64 xv, wv, rv, yv;
                    mov.b64 xv, { $1, $2 };
                    mov.b64 wv, { $3, $4 };
                    mov.b64 rv, { $5, $5 };
                    mul.rn.f32x2 yv, xv, rv;
                    mul.rn.f32x2 yv, yv, wv;
                    mov.b64 { y0, y1 }, yv;
                    cvt.rn.f16x2.f32 $0, y1, y0;
                }""",
                "=r,r,r,r,r,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @cute.struct
    class _SharedBarriers:
        operand: cute.struct.MemRange[cutlass.Int64, 2 * MAX_STAGES]
        acc: cute.struct.MemRange[cutlass.Int64, 2 * ACC_STAGES]
        dealloc: cutlass.Int64
        tmem_address: cutlass.Int32
        clc: cute.struct.MemRange[cutlass.Int64, 2 * CLC_STAGES]
        clc_response: cute.struct.Align[
            cute.struct.MemRange[cutlass.Int32, CLC_STAGES * CLC_RESPONSE_WORDS], 16
        ]

    # ------------------------------------------------------------------
    # Architecture 1: Dual-tile 2-CTA persistent CLC (nsub=1)
    # ------------------------------------------------------------------
    @cute.kernel
    def _vae_proj_nsub1(
        mma_main: cute.TiledMma,
        mma_tail: cute.TiledMma,
        atom_xm: cute.CopyAtom,
        map_xm: cute.Tensor,
        atom_xt: cute.CopyAtom,
        map_xt: cute.Tensor,
        atom_w: cute.CopyAtom,
        map_w: cute.Tensor,
        la: cute.ComposedLayout,
        lb: cute.ComposedLayout,
        tail_la: cute.ComposedLayout,
        bias: cute.Tensor,
        x_res: cute.Tensor,
        scale: cute.Tensor,
        x1_out: cute.Tensor,
        sum_sq: cute.Tensor,
        y_fp16: cute.Tensor,
        acc_main_layout: cute.Layout,
        acc_tail_layout: cute.Layout,
        cluster_layout: cute.Layout,
        main_rows: cutlass.Int32,
        k_blocks: cutlass.Constexpr,
        has_bias: cutlass.Constexpr,
        fuse_res: cutlass.Constexpr,
        stages: cutlass.Constexpr,
        schedule_mode: cutlass.Constexpr,
        band_param: cutlass.Constexpr,
        w_policy: cutlass.Constexpr,
        x_policy: cutlass.Constexpr,
        out_policy: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        peer = block % 2
        first_work = block // 2

        arena = utils.SmemAllocator()
        barriers = arena.allocate(_SharedBarriers)
        epi_ss = arena.allocate_tensor(F32, cute.make_layout((128,)), byte_alignment=16)
        sx = arena.allocate_tensor(F16, la.outer, 1024, la.inner)
        sw = arena.allocate_tensor(F16, lb.outer, 1024, lb.inner)
        sx_tail = cute.make_tensor(sx.iterator, tail_la.outer)

        one_thread = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        operand_prod, operand_cons = pipeline.PipelineTmaUmma.create(
            num_stages=stages,
            producer_group=one_thread,
            consumer_group=one_thread,
            tx_count=MAIN_TX,
            barrier_storage=barriers.operand.data_ptr(),
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        ).make_participants()
        acc_prod, acc_cons = pipeline.PipelineUmmaAsync.create(
            num_stages=ACC_STAGES,
            producer_group=one_thread,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            barrier_storage=barriers.acc.data_ptr(),
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        ).make_participants()
        tmem = utils.TmemAllocator(
            barriers.tmem_address.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(1, THREADS_NSUB1),
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=barriers.dealloc.ptr,
        )
        epi_barrier = pipeline.NamedBarrier(2, 4 * 32)
        schedule = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=barriers.clc.data_ptr(),
            num_stages=CLC_STAGES,
            producer_group=one_thread,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, CLC_READERS_NSUB1),
            tx_count=4 * CLC_RESPONSE_WORDS,
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        )
        responses = cute.recast_ptr(barriers.clc_response.data_ptr(), dtype=cutlass.Int128)
        schedule_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, CLC_STAGES
        )

        pipeline.pipeline_init_arrive(cluster_shape_mn=CLUSTER, is_relaxed=True)
        if warp == 5:
            cpasync.prefetch_descriptor(atom_xm)
            cpasync.prefetch_descriptor(atom_xt)
            cpasync.prefetch_descriptor(atom_w)
        pipeline.pipeline_init_wait(cluster_shape_mn=CLUSTER)
        tmem.allocate(ACC_STAGES * ACC_COLS)
        tmem.wait_for_alloc()
        ptr = tmem.retrieve_ptr(F32)

        if warp == 5:
            main_slice = mma_main.get_slice(peer)
            tail_slice = mma_tail.get_slice(peer)
            gxm = cute.local_tile(map_xm, (MAIN[0], KT), (None, None))
            gxt = cute.local_tile(map_xt, (TAIL[0], KT), (None, None))
            gw = cute.local_tile(map_w, (MAIN[1], KT), (None, None))
            one_cta = cute.make_layout(1)
            sm_xm, gm_xm = cpasync.tma_partition(
                atom_xm,
                0,
                one_cta,
                cute.group_modes(sx, 0, 3),
                cute.group_modes(main_slice.partition_A(gxm), 0, 3),
            )
            sm_xt, gm_xt = cpasync.tma_partition(
                atom_xt,
                0,
                one_cta,
                cute.group_modes(sx_tail, 0, 3),
                cute.group_modes(tail_slice.partition_A(gxt), 0, 3),
            )
            sm_w, gm_w = cpasync.tma_partition(
                atom_w,
                0,
                one_cta,
                cute.group_modes(sw, 0, 3),
                cute.group_modes(main_slice.partition_B(gw), 0, 3),
            )
            fetch_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, CLC_STAGES
            )
            work = first_work
            while work >= 0:
                if peer == 0:
                    schedule.producer_acquire(fetch_state)
                    with cute.arch.elect_one():
                        cute.arch.issue_clc_query(
                            schedule.producer_get_barrier(fetch_state),
                            responses + fetch_state.index,
                        )
                    fetch_state.advance()
                is_main, row, col_tile = _decode_work(
                    work, main_rows, N_TILES, schedule_mode, band_param
                )
                tx = cutlass.Int32(MAIN_TX)
                if not is_main:
                    tx = cutlass.Int32(TAIL_TX)
                if is_main:
                    for k in cutlass.range(k_blocks, unroll=1):
                        slot = operand_prod.acquire_and_advance(expected_tx=tx)
                        cute.copy(
                            atom_w,
                            gm_w[None, col_tile, k],
                            sm_w[None, slot.index],
                            tma_bar_ptr=slot.barrier,
                            cache_policy=_policy_i64(w_policy),
                        )
                        cute.copy(
                            atom_xm,
                            gm_xm[None, row, k],
                            sm_xm[None, slot.index],
                            tma_bar_ptr=slot.barrier,
                            cache_policy=_policy_i64(x_policy),
                        )
                else:
                    for k in cutlass.range(k_blocks, unroll=1):
                        slot = operand_prod.acquire_and_advance(expected_tx=tx)
                        cute.copy(
                            atom_w,
                            gm_w[None, col_tile, k],
                            sm_w[None, slot.index],
                            tma_bar_ptr=slot.barrier,
                            cache_policy=_policy_i64(w_policy),
                        )
                        cute.copy(
                            atom_xt,
                            gm_xt[None, row, k],
                            sm_xt[None, slot.index],
                            tma_bar_ptr=slot.barrier,
                            cache_policy=_policy_i64(x_policy),
                        )
                schedule.consumer_wait(schedule_state)
                work = _claimed_work(responses + schedule_state.index)
                cute.arch.fence_proxy("async.shared", space="cta")
                schedule.consumer_release(schedule_state)
                schedule_state.advance()
            operand_prod.tail()
            if peer == 0:
                schedule.producer_tail(fetch_state)

        elif warp == 4:
            if peer == 0:
                xm_frag = mma_main.make_fragment_A(sx)
                wm_frag = mma_main.make_fragment_B(sw)
                xt_frag = mma_tail.make_fragment_A(sx_tail)
                wt_frag = mma_tail.make_fragment_B(sw)
                acc_main = cute.make_tensor(ptr, acc_main_layout)
                acc_tail = cute.make_tensor(ptr, acc_tail_layout)

                work = first_work
                while work >= 0:
                    is_main, _, _ = _decode_work(
                        work, main_rows, N_TILES, schedule_mode, band_param
                    )
                    dst = acc_prod.acquire_and_advance()
                    if is_main:
                        acc = acc_main[None, None, None, dst.index]
                        mma_main.set(tcgen05.Field.ACCUMULATE, False)
                        for _ in cutlass.range(k_blocks, unroll=1):
                            operands = operand_cons.wait_and_advance()
                            coord = (None, None, None, operands.index)
                            cute.gemm(mma_main, acc, xm_frag[coord], wm_frag[coord], acc)
                            mma_main.set(tcgen05.Field.ACCUMULATE, True)
                            operands.release()
                    else:
                        acc = acc_tail[None, None, None, dst.index]
                        mma_tail.set(tcgen05.Field.ACCUMULATE, False)
                        for _ in cutlass.range(k_blocks, unroll=1):
                            operands = operand_cons.wait_and_advance()
                            coord = (None, None, None, operands.index)
                            cute.gemm(mma_tail, acc, xt_frag[coord], wt_frag[coord], acc)
                            mma_tail.set(tcgen05.Field.ACCUMULATE, True)
                            operands.release()
                    dst.commit()

                    schedule.consumer_wait(schedule_state)
                    work = _claimed_work(responses + schedule_state.index)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    schedule.consumer_release(schedule_state)
                    schedule_state.advance()
                acc_prod.tail()

        else:
            acc_pages = cute.flat_divide(
                cute.make_tensor(
                    ptr, cute.make_layout((128, ACC_STAGES * ACC_COLS), stride=(65536, 1))
                ),
                (128, TMEM_PAGE_COLS),
            )
            tmem_op = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), F32)
            t2r = tcgen05.make_tmem_copy(tmem_op, acc_pages[None, None, 0, 0])
            t2r_thread = t2r.get_slice(tid)
            pages = t2r_thread.partition_S(acc_pages)
            coordinates = cute.make_identity_tensor((128, TMEM_PAGE_COLS))
            reg_shape = t2r_thread.partition_D(coordinates).shape
            acc_regs = cute.make_rmem_tensor(reg_shape, F32)
            acc_pairs = cute.recast_tensor(acc_regs, cutlass.Uint64)
            lane, _ = t2r_thread.partition_D(coordinates)[0, 0, 0]

            bias_base = bias.iterator.toint()
            if cutlass.const_expr(fuse_res):
                x1_layout = cute.make_layout((8, EPILOGUE_COLS // 8), stride=(1, 8))
                x1_regs = cute.make_rmem_tensor(x1_layout, F32)
                x1_pairs = cute.recast_tensor(x1_regs, cutlass.Uint64)
                store_f32 = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), F32, num_bits_per_copy=256)
                rows = x1_out.shape[0]
                x_base = x_res.iterator.toint()
                s_base = scale.iterator.toint()
                ss_base = sum_sq.iterator.toint()
            else:
                y_layout = cute.make_layout((16, EPILOGUE_COLS // 16), stride=(1, 16))
                y_regs = cute.make_rmem_tensor(y_layout, F16)
                y_pairs = cute.recast_tensor(y_regs, cutlass.Uint32)
                store_f16 = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), F16, num_bits_per_copy=256)
                rows = y_fp16.shape[0]

            pages_per_acc = ACC_COLS // TMEM_PAGE_COLS
            work = first_work
            while work >= 0:
                is_main, tile_row, col_tile = _decode_work(
                    work, main_rows, N_TILES, schedule_mode, band_param
                )
                row = tile_row * 128 + peer * 64 + lane % 64
                col_half = (lane // 64) * 128
                num_groups = cutlass.Int32(4)
                if is_main:
                    num_groups = cutlass.Int32(8)
                    row = (2 * tile_row + peer) * 128 + lane
                    col_half = cutlass.Int32(0)

                src = acc_cons.wait_and_advance()
                ss0 = F32(0.0)
                ss1 = F32(0.0)
                for group in cutlass.range(num_groups, unroll=1):
                    page = src.index * pages_per_acc + group
                    cute.copy(t2r, pages[None, None, None, 0, page], acc_regs)
                    cute.arch.fence_view_async_tmem_load()
                    if group == num_groups - 1:
                        with cute.arch.elect_one():
                            src.release()
                    if is_main or row < rows:
                        col = col_tile * 256 + col_half + group * EPILOGUE_COLS
                        if cutlass.const_expr(fuse_res):
                            x_row_ptr = x_base + (cutlass.Int64(row) * N_DIM + col) * 4
                            s_col_ptr = s_base + cutlass.Int64(col) * 4
                            xv0 = _ld_v8_stream(x_row_ptr)
                            xv1 = _ld_v8_stream(x_row_ptr + 32)
                            xv2 = _ld_v8_stream(x_row_ptr + 64)
                            xv3 = _ld_v8_stream(x_row_ptr + 96)
                            sv0 = _ld_v8_keep(s_col_ptr)
                            sv1 = _ld_v8_keep(s_col_ptr + 32)
                            sv2 = _ld_v8_keep(s_col_ptr + 64)
                            sv3 = _ld_v8_keep(s_col_ptr + 96)
                            if cutlass.const_expr(has_bias):
                                b_ptr = bias_base + cutlass.Int64(col) * 2
                                bv0 = _ld_v8_keep(b_ptr)
                                bv1 = _ld_v8_keep(b_ptr + 32)
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[i], ss0, ss1 = _fused_bias_res_sumsq_f32x2(
                                        acc_pairs[i],
                                        bv0[i],
                                        xv0[2 * i],
                                        xv0[2 * i + 1],
                                        sv0[2 * i],
                                        sv0[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[4 + i], ss0, ss1 = _fused_bias_res_sumsq_f32x2(
                                        acc_pairs[4 + i],
                                        bv0[4 + i],
                                        xv1[2 * i],
                                        xv1[2 * i + 1],
                                        sv1[2 * i],
                                        sv1[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[8 + i], ss0, ss1 = _fused_bias_res_sumsq_f32x2(
                                        acc_pairs[8 + i],
                                        bv1[i],
                                        xv2[2 * i],
                                        xv2[2 * i + 1],
                                        sv2[2 * i],
                                        sv2[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[12 + i], ss0, ss1 = _fused_bias_res_sumsq_f32x2(
                                        acc_pairs[12 + i],
                                        bv1[4 + i],
                                        xv3[2 * i],
                                        xv3[2 * i + 1],
                                        sv3[2 * i],
                                        sv3[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                            else:
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[i], ss0, ss1 = _fused_nobias_res_sumsq_f32x2(
                                        acc_pairs[i],
                                        xv0[2 * i],
                                        xv0[2 * i + 1],
                                        sv0[2 * i],
                                        sv0[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[4 + i], ss0, ss1 = _fused_nobias_res_sumsq_f32x2(
                                        acc_pairs[4 + i],
                                        xv1[2 * i],
                                        xv1[2 * i + 1],
                                        sv1[2 * i],
                                        sv1[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[8 + i], ss0, ss1 = _fused_nobias_res_sumsq_f32x2(
                                        acc_pairs[8 + i],
                                        xv2[2 * i],
                                        xv2[2 * i + 1],
                                        sv2[2 * i],
                                        sv2[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[12 + i], ss0, ss1 = _fused_nobias_res_sumsq_f32x2(
                                        acc_pairs[12 + i],
                                        xv3[2 * i],
                                        xv3[2 * i + 1],
                                        sv3[2 * i],
                                        sv3[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                            offset = cutlass.Int64(row) * N_DIM + col
                            address = x1_out.iterator + cute.assume(offset, divby=8)
                            cute.copy(
                                store_f32,
                                x1_regs,
                                cute.make_tensor(address, x1_layout),
                                cache_policy=_policy_i64(out_policy),
                            )
                        else:
                            if cutlass.const_expr(has_bias):
                                b_ptr = bias_base + cutlass.Int64(col) * 2
                                bv0 = _ld_v8_keep(b_ptr)
                                bv1 = _ld_v8_keep(b_ptr + 32)
                                for i in cutlass.range_constexpr(8):
                                    y_pairs[i] = _bias_pack_f16x2(acc_pairs[i], bv0[i])
                                for i in cutlass.range_constexpr(8):
                                    y_pairs[8 + i] = _bias_pack_f16x2(acc_pairs[8 + i], bv1[i])
                            else:
                                for i in cutlass.range_constexpr(16):
                                    y_pairs[i] = _nobias_pack_f16x2(acc_pairs[i])
                            offset = cutlass.Int64(row) * N_DIM + col
                            address = y_fp16.iterator + cute.assume(offset, divby=16)
                            cute.copy(
                                store_f16,
                                y_regs,
                                cute.make_tensor(address, y_layout),
                                cache_policy=_policy_i64(out_policy),
                            )

                if cutlass.const_expr(fuse_res):
                    ss_total = ss0 + ss1
                    if is_main:
                        _st_f32_l2_last(
                            ss_base + (cutlass.Int64(row) * N_TILES + col_tile) * 4,
                            ss_total,
                        )
                    else:
                        if lane >= 64:
                            epi_ss[lane - 64] = ss_total
                        epi_barrier.arrive_and_wait()
                        if lane < 64 and row < rows:
                            _st_f32_l2_last(
                                ss_base + (cutlass.Int64(row) * N_TILES + col_tile) * 4,
                                ss_total + epi_ss[lane],
                            )
                        epi_barrier.arrive_and_wait()

                schedule.consumer_wait(schedule_state)
                work = _claimed_work(responses + schedule_state.index)
                cute.arch.fence_proxy("async.shared", space="cta")
                schedule.consumer_release(schedule_state)
                schedule_state.advance()

            epi_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(ptr)

    # ------------------------------------------------------------------
    # Architecture 2: Dual-tile 2-CTA (nsub=2) + tcgen05 A-Collector
    # ------------------------------------------------------------------
    @cute.kernel
    def _vae_proj_nsub2(
        mma_main: cute.TiledMma,
        mma_tail: cute.TiledMma,
        atom_xm: cute.CopyAtom,
        map_xm: cute.Tensor,
        atom_xt: cute.CopyAtom,
        map_xt: cute.Tensor,
        atom_w: cute.CopyAtom,
        map_w: cute.Tensor,
        la: cute.ComposedLayout,
        lb: cute.ComposedLayout,
        tail_la: cute.ComposedLayout,
        bias: cute.Tensor,
        x_res: cute.Tensor,
        scale: cute.Tensor,
        x1_out: cute.Tensor,
        sum_sq: cute.Tensor,
        y_fp16: cute.Tensor,
        acc_main_layout: cute.Layout,
        acc_tail_layout: cute.Layout,
        cluster_layout: cute.Layout,
        main_rows: cutlass.Int32,
        k_blocks: cutlass.Constexpr,
        has_bias: cutlass.Constexpr,
        fuse_res: cutlass.Constexpr,
        stages: cutlass.Constexpr,
        hold_p: cutlass.Constexpr,
        epi_groups: cutlass.Constexpr,
        use_a_collector: cutlass.Constexpr,
        schedule_mode: cutlass.Constexpr,
        band_param: cutlass.Constexpr,
        w_policy: cutlass.Constexpr,
        x_policy: cutlass.Constexpr,
        out_policy: cutlass.Constexpr,
    ):
        block, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        peer = block % 2
        first_work = block // 2
        epi_warps = 4 * epi_groups
        total_threads = (2 + epi_warps) * 32
        clc_readers = (2 * (1 + epi_warps) + 1) * 32
        acc_consumers = 2 * epi_warps

        arena = utils.SmemAllocator()
        barriers = arena.allocate(_SharedBarriers)
        epi_ss = arena.allocate_tensor(F32, cute.make_layout((128,)), byte_alignment=16)
        sx = arena.allocate_tensor(F16, la.outer, 1024, la.inner)
        sw0 = arena.allocate_tensor(F16, lb.outer, 1024, lb.inner)
        sw1 = arena.allocate_tensor(F16, lb.outer, 1024, lb.inner)
        sx_tail = cute.make_tensor(sx.iterator, tail_la.outer)

        one_thread = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        operand_prod, operand_cons = pipeline.PipelineTmaUmma.create(
            num_stages=stages,
            producer_group=one_thread,
            consumer_group=one_thread,
            tx_count=MAIN_TX_NSUB2,
            barrier_storage=barriers.operand.data_ptr(),
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        ).make_participants()
        acc0_prod, acc0_cons = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=one_thread,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, acc_consumers),
            barrier_storage=barriers.acc.data_ptr(),
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        ).make_participants()
        acc1_prod, acc1_cons = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=one_thread,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, acc_consumers),
            barrier_storage=barriers.acc.data_ptr() + 2,
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        ).make_participants()
        tmem = utils.TmemAllocator(
            barriers.tmem_address.ptr,
            barrier_for_retrieve=pipeline.NamedBarrier(1, total_threads),
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=barriers.dealloc.ptr,
        )
        epi_barrier = pipeline.NamedBarrier(2, epi_warps * 32)
        schedule = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=barriers.clc.data_ptr(),
            num_stages=CLC_STAGES,
            producer_group=one_thread,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, clc_readers),
            tx_count=4 * CLC_RESPONSE_WORDS,
            cta_layout_vmnk=cluster_layout,
            defer_sync=True,
        )
        responses = cute.recast_ptr(barriers.clc_response.data_ptr(), dtype=cutlass.Int128)
        schedule_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, CLC_STAGES
        )

        pipeline.pipeline_init_arrive(cluster_shape_mn=CLUSTER, is_relaxed=True)
        if warp == 5:
            cpasync.prefetch_descriptor(atom_xm)
            cpasync.prefetch_descriptor(atom_xt)
            cpasync.prefetch_descriptor(atom_w)
        pipeline.pipeline_init_wait(cluster_shape_mn=CLUSTER)
        tmem.allocate(2 * ACC_COLS)
        tmem.wait_for_alloc()
        ptr = tmem.retrieve_ptr(F32)

        if warp == 5:
            main_slice = mma_main.get_slice(peer)
            tail_slice = mma_tail.get_slice(peer)
            gxm = cute.local_tile(map_xm, (MAIN[0], KT), (None, None))
            gxt = cute.local_tile(map_xt, (TAIL[0], KT), (None, None))
            gw = cute.local_tile(map_w, (MAIN[1], KT), (None, None))
            one_cta = cute.make_layout(1)
            sm_xm, gm_xm = cpasync.tma_partition(
                atom_xm,
                0,
                one_cta,
                cute.group_modes(sx, 0, 3),
                cute.group_modes(main_slice.partition_A(gxm), 0, 3),
            )
            sm_xt, gm_xt = cpasync.tma_partition(
                atom_xt,
                0,
                one_cta,
                cute.group_modes(sx_tail, 0, 3),
                cute.group_modes(tail_slice.partition_A(gxt), 0, 3),
            )
            sm_w0, gm_w = cpasync.tma_partition(
                atom_w,
                0,
                one_cta,
                cute.group_modes(sw0, 0, 3),
                cute.group_modes(main_slice.partition_B(gw), 0, 3),
            )
            sm_w1, _ = cpasync.tma_partition(
                atom_w,
                0,
                one_cta,
                cute.group_modes(sw1, 0, 3),
                cute.group_modes(main_slice.partition_B(gw), 0, 3),
            )
            fetch_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, CLC_STAGES
            )
            work = first_work
            while work >= 0:
                if peer == 0:
                    schedule.producer_acquire(fetch_state)
                    with cute.arch.elect_one():
                        cute.arch.issue_clc_query(
                            schedule.producer_get_barrier(fetch_state),
                            responses + fetch_state.index,
                        )
                    fetch_state.advance()
                is_main, row, pair_col = _decode_work(
                    work, main_rows, N_PAIRS, schedule_mode, band_param
                )
                col0 = 2 * pair_col
                tx = cutlass.Int32(MAIN_TX_NSUB2)
                if not is_main:
                    tx = cutlass.Int32(TAIL_TX_NSUB2)
                if is_main:
                    for k in cutlass.range(k_blocks, unroll=1):
                        slot = operand_prod.acquire_and_advance(expected_tx=tx)
                        cute.copy(
                            atom_w,
                            gm_w[None, col0, k],
                            sm_w0[None, slot.index],
                            tma_bar_ptr=slot.barrier,
                            cache_policy=_policy_i64(w_policy),
                        )
                        cute.copy(
                            atom_w,
                            gm_w[None, col0 + 1, k],
                            sm_w1[None, slot.index],
                            tma_bar_ptr=slot.barrier,
                            cache_policy=_policy_i64(w_policy),
                        )
                        cute.copy(
                            atom_xm,
                            gm_xm[None, row, k],
                            sm_xm[None, slot.index],
                            tma_bar_ptr=slot.barrier,
                            cache_policy=_policy_i64(x_policy),
                        )
                else:
                    for k in cutlass.range(k_blocks, unroll=1):
                        slot = operand_prod.acquire_and_advance(expected_tx=tx)
                        cute.copy(
                            atom_w,
                            gm_w[None, col0, k],
                            sm_w0[None, slot.index],
                            tma_bar_ptr=slot.barrier,
                            cache_policy=_policy_i64(w_policy),
                        )
                        cute.copy(
                            atom_w,
                            gm_w[None, col0 + 1, k],
                            sm_w1[None, slot.index],
                            tma_bar_ptr=slot.barrier,
                            cache_policy=_policy_i64(w_policy),
                        )
                        cute.copy(
                            atom_xt,
                            gm_xt[None, row, k],
                            sm_xt[None, slot.index],
                            tma_bar_ptr=slot.barrier,
                            cache_policy=_policy_i64(x_policy),
                        )
                schedule.consumer_wait(schedule_state)
                work = _claimed_work(responses + schedule_state.index)
                cute.arch.fence_proxy("async.shared", space="cta")
                schedule.consumer_release(schedule_state)
                schedule_state.advance()
            operand_prod.tail()
            if peer == 0:
                schedule.producer_tail(fetch_state)

        elif warp == 4:
            if peer == 0:
                xm_frag = mma_main.make_fragment_A(sx)
                wm0_frag = mma_main.make_fragment_B(sw0)
                wm1_frag = mma_main.make_fragment_B(sw1)
                xt_frag = mma_tail.make_fragment_A(sx_tail)
                wt0_frag = mma_tail.make_fragment_B(sw0)
                wt1_frag = mma_tail.make_fragment_B(sw1)
                acc_main = cute.make_tensor(ptr, acc_main_layout)
                acc_tail = cute.make_tensor(ptr, acc_tail_layout)
                acc_m0 = acc_main[None, None, None, 0]
                acc_m1 = acc_main[None, None, None, 1]
                acc_t0 = acc_tail[None, None, None, 0]
                acc_t1 = acc_tail[None, None, None, 1]

                if cutlass.const_expr(use_a_collector):
                    stage_bytes = (MAIN[0] // 2) * KT * 2
                    kphase_bytes = 16 * 2
                    num_kphase = KT // 16
                    idesc = prims.Tcgen05InstrDesc.build(
                        c_dtype=F32,
                        a_dtype=F16,
                        b_dtype=F16,
                        a_major=0,
                        b_major=0,
                        m_dim=MAIN[0],
                        n_dim=MAIN[1],
                    )
                    acc_tmem0 = prims.make_tmem_ptr(acc_m0.iterator.toint(), F32)
                    acc_tmem1 = prims.make_tmem_ptr(acc_m1.iterator.toint(), F32)
                    da_base = prims.Tcgen05SmemDesc.build(
                        start_address=sx.iterator.toint(),
                        leading_byte_offset=16,
                        stride_byte_offset=1024,
                        layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
                    )
                    db0_base = prims.Tcgen05SmemDesc.build(
                        start_address=sw0.iterator.toint(),
                        leading_byte_offset=16,
                        stride_byte_offset=1024,
                        layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
                    )
                    db1_base = prims.Tcgen05SmemDesc.build(
                        start_address=sw1.iterator.toint(),
                        leading_byte_offset=16,
                        stride_byte_offset=1024,
                        layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
                    )

                work = first_work
                while work >= 0:
                    is_main, _, _ = _decode_work(
                        work, main_rows, N_PAIRS, schedule_mode, band_param
                    )
                    dst0 = acc0_prod.acquire_and_advance()
                    if is_main:
                        held_m = []
                        for kk in cutlass.range_constexpr(hold_p):
                            hm = operand_cons.wait_and_advance()
                            coord_m = (None, None, None, hm.index)
                            mma_main.set(tcgen05.Field.ACCUMULATE, kk != 0)
                            cute.gemm(mma_main, acc_m0, xm_frag[coord_m], wm0_frag[coord_m], acc_m0)
                            held_m.append(hm)
                        dst1_m = acc1_prod.acquire_and_advance()
                        for kk in cutlass.range_constexpr(hold_p):
                            coord_m = (None, None, None, held_m[kk].index)
                            mma_main.set(tcgen05.Field.ACCUMULATE, kk != 0)
                            cute.gemm(mma_main, acc_m1, xm_frag[coord_m], wm1_frag[coord_m], acc_m1)
                            held_m[kk].release()

                        for _ in cutlass.range(hold_p, k_blocks - hold_p, unroll=1):
                            hm = operand_cons.wait_and_advance()
                            if cutlass.const_expr(use_a_collector):
                                off = cutlass.Int32(hm.index) * stage_bytes
                                da = da_base.advance_start_address(off)
                                db0 = db0_base.advance_start_address(off)
                                db1 = db1_base.advance_start_address(off)
                                if prims.elect_sync():
                                    for kp in cutlass.range_constexpr(num_kphase):
                                        koff = kp * kphase_bytes
                                        dak = da.advance_start_address(koff)
                                        prims.tcgen05_mma(
                                            prims.Tcgen05MMAKind.F16,
                                            prims.CTAGroup.CTA_2,
                                            acc_tmem0,
                                            dak,
                                            db0.advance_start_address(koff),
                                            idesc,
                                            True,
                                            collector_op=prims.Tcgen05MMACollectorOp.FILL,
                                        )
                                        prims.tcgen05_mma(
                                            prims.Tcgen05MMAKind.F16,
                                            prims.CTAGroup.CTA_2,
                                            acc_tmem1,
                                            dak,
                                            db1.advance_start_address(koff),
                                            idesc,
                                            True,
                                            collector_op=prims.Tcgen05MMACollectorOp.LASTUSE,
                                        )
                            else:
                                coord_m = (None, None, None, hm.index)
                                mma_main.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(
                                    mma_main,
                                    acc_m0,
                                    xm_frag[coord_m],
                                    wm0_frag[coord_m],
                                    acc_m0,
                                )
                                cute.gemm(
                                    mma_main,
                                    acc_m1,
                                    xm_frag[coord_m],
                                    wm1_frag[coord_m],
                                    acc_m1,
                                )
                            hm.release()

                        held2_m = []
                        for kk in cutlass.range_constexpr(hold_p):
                            hm = operand_cons.wait_and_advance()
                            coord_m = (None, None, None, hm.index)
                            mma_main.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(mma_main, acc_m0, xm_frag[coord_m], wm0_frag[coord_m], acc_m0)
                            held2_m.append(hm)
                        dst0.commit()
                        for kk in cutlass.range_constexpr(hold_p):
                            coord_m = (None, None, None, held2_m[kk].index)
                            mma_main.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(mma_main, acc_m1, xm_frag[coord_m], wm1_frag[coord_m], acc_m1)
                            held2_m[kk].release()
                        dst1_m.commit()
                    else:
                        held_t = []
                        for kk in cutlass.range_constexpr(hold_p):
                            ht = operand_cons.wait_and_advance()
                            coord_t = (None, None, None, ht.index)
                            mma_tail.set(tcgen05.Field.ACCUMULATE, kk != 0)
                            cute.gemm(mma_tail, acc_t0, xt_frag[coord_t], wt0_frag[coord_t], acc_t0)
                            held_t.append(ht)
                        dst1_t = acc1_prod.acquire_and_advance()
                        for kk in cutlass.range_constexpr(hold_p):
                            coord_t = (None, None, None, held_t[kk].index)
                            mma_tail.set(tcgen05.Field.ACCUMULATE, kk != 0)
                            cute.gemm(mma_tail, acc_t1, xt_frag[coord_t], wt1_frag[coord_t], acc_t1)
                            held_t[kk].release()

                        for _ in cutlass.range(hold_p, k_blocks - hold_p, unroll=1):
                            ht = operand_cons.wait_and_advance()
                            coord_t = (None, None, None, ht.index)
                            mma_tail.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(mma_tail, acc_t0, xt_frag[coord_t], wt0_frag[coord_t], acc_t0)
                            cute.gemm(mma_tail, acc_t1, xt_frag[coord_t], wt1_frag[coord_t], acc_t1)
                            ht.release()

                        held2_t = []
                        for kk in cutlass.range_constexpr(hold_p):
                            ht = operand_cons.wait_and_advance()
                            coord_t = (None, None, None, ht.index)
                            mma_tail.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(mma_tail, acc_t0, xt_frag[coord_t], wt0_frag[coord_t], acc_t0)
                            held2_t.append(ht)
                        dst0.commit()
                        for kk in cutlass.range_constexpr(hold_p):
                            coord_t = (None, None, None, held2_t[kk].index)
                            mma_tail.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(mma_tail, acc_t1, xt_frag[coord_t], wt1_frag[coord_t], acc_t1)
                            held2_t[kk].release()
                        dst1_t.commit()

                    schedule.consumer_wait(schedule_state)
                    work = _claimed_work(responses + schedule_state.index)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    schedule.consumer_release(schedule_state)
                    schedule_state.advance()
                acc0_prod.tail()
                acc1_prod.tail()

        else:
            epi_group = cutlass.Int32(0)
            if cutlass.const_expr(epi_groups == 2):
                if warp >= 6:
                    epi_group = cutlass.Int32(1)
            epi_tid = (warp % 4) * 32 + cute.arch.lane_idx()

            acc_pages = cute.flat_divide(
                cute.make_tensor(ptr, cute.make_layout((128, 2 * ACC_COLS), stride=(65536, 1))),
                (128, TMEM_PAGE_COLS),
            )
            tmem_op = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), F32)
            t2r = tcgen05.make_tmem_copy(tmem_op, acc_pages[None, None, 0, 0])
            t2r_thread = t2r.get_slice(epi_tid)
            pages = t2r_thread.partition_S(acc_pages)
            coordinates = cute.make_identity_tensor((128, TMEM_PAGE_COLS))
            reg_shape = t2r_thread.partition_D(coordinates).shape
            acc_regs = cute.make_rmem_tensor(reg_shape, F32)
            acc_pairs = cute.recast_tensor(acc_regs, cutlass.Uint64)
            lane, _ = t2r_thread.partition_D(coordinates)[0, 0, 0]

            bias_base = bias.iterator.toint()
            if cutlass.const_expr(fuse_res):
                x1_layout = cute.make_layout((8, EPILOGUE_COLS // 8), stride=(1, 8))
                x1_regs = cute.make_rmem_tensor(x1_layout, F32)
                x1_pairs = cute.recast_tensor(x1_regs, cutlass.Uint64)
                store_f32 = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), F32, num_bits_per_copy=256)
                rows = x1_out.shape[0]
                x_base = x_res.iterator.toint()
                s_base = scale.iterator.toint()
                ss_base = sum_sq.iterator.toint()
            else:
                y_layout = cute.make_layout((16, EPILOGUE_COLS // 16), stride=(1, 16))
                y_regs = cute.make_rmem_tensor(y_layout, F16)
                y_pairs = cute.recast_tensor(y_regs, cutlass.Uint32)
                store_f16 = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), F16, num_bits_per_copy=256)
                rows = y_fp16.shape[0]

            pages_per_acc = ACC_COLS // TMEM_PAGE_COLS
            work = first_work
            while work >= 0:
                is_main, tile_row, pair_col = _decode_work(
                    work, main_rows, N_PAIRS, schedule_mode, band_param
                )
                col0 = 2 * pair_col
                row = tile_row * 128 + peer * 64 + lane % 64
                col_half = (lane // 64) * 128
                if cutlass.const_expr(epi_groups == 2):
                    start_group = epi_group * 2
                    num_groups = cutlass.Int32(2)
                    if is_main:
                        start_group = epi_group * 4
                        num_groups = cutlass.Int32(4)
                        row = (2 * tile_row + peer) * 128 + lane
                        col_half = cutlass.Int32(0)
                else:
                    start_group = cutlass.Int32(0)
                    num_groups = cutlass.Int32(4)
                    if is_main:
                        num_groups = cutlass.Int32(8)
                        row = (2 * tile_row + peer) * 128 + lane
                        col_half = cutlass.Int32(0)

                # ---- Drain acc0 (col0) ----
                src0 = acc0_cons.wait_and_advance()
                ss0 = F32(0.0)
                ss1 = F32(0.0)
                for local_g in cutlass.range(num_groups, unroll=1):
                    group = start_group + local_g
                    page = group
                    cute.copy(t2r, pages[None, None, None, 0, page], acc_regs)
                    cute.arch.fence_view_async_tmem_load()
                    if local_g == num_groups - 1:
                        with cute.arch.elect_one():
                            src0.release()
                    if is_main or row < rows:
                        col = col0 * 256 + col_half + group * EPILOGUE_COLS
                        if cutlass.const_expr(fuse_res):
                            x_row_ptr = x_base + (cutlass.Int64(row) * N_DIM + col) * 4
                            s_col_ptr = s_base + cutlass.Int64(col) * 4
                            xv0 = _ld_v8_stream(x_row_ptr)
                            xv1 = _ld_v8_stream(x_row_ptr + 32)
                            xv2 = _ld_v8_stream(x_row_ptr + 64)
                            xv3 = _ld_v8_stream(x_row_ptr + 96)
                            sv0 = _ld_v8_keep(s_col_ptr)
                            sv1 = _ld_v8_keep(s_col_ptr + 32)
                            sv2 = _ld_v8_keep(s_col_ptr + 64)
                            sv3 = _ld_v8_keep(s_col_ptr + 96)
                            if cutlass.const_expr(has_bias):
                                b_ptr = bias_base + cutlass.Int64(col) * 2
                                bv0 = _ld_v8_keep(b_ptr)
                                bv1 = _ld_v8_keep(b_ptr + 32)
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[i], ss0, ss1 = _fused_bias_res_sumsq_f32x2(
                                        acc_pairs[i],
                                        bv0[i],
                                        xv0[2 * i],
                                        xv0[2 * i + 1],
                                        sv0[2 * i],
                                        sv0[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[4 + i], ss0, ss1 = _fused_bias_res_sumsq_f32x2(
                                        acc_pairs[4 + i],
                                        bv0[4 + i],
                                        xv1[2 * i],
                                        xv1[2 * i + 1],
                                        sv1[2 * i],
                                        sv1[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[8 + i], ss0, ss1 = _fused_bias_res_sumsq_f32x2(
                                        acc_pairs[8 + i],
                                        bv1[i],
                                        xv2[2 * i],
                                        xv2[2 * i + 1],
                                        sv2[2 * i],
                                        sv2[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[12 + i], ss0, ss1 = _fused_bias_res_sumsq_f32x2(
                                        acc_pairs[12 + i],
                                        bv1[4 + i],
                                        xv3[2 * i],
                                        xv3[2 * i + 1],
                                        sv3[2 * i],
                                        sv3[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                            else:
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[i], ss0, ss1 = _fused_nobias_res_sumsq_f32x2(
                                        acc_pairs[i],
                                        xv0[2 * i],
                                        xv0[2 * i + 1],
                                        sv0[2 * i],
                                        sv0[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[4 + i], ss0, ss1 = _fused_nobias_res_sumsq_f32x2(
                                        acc_pairs[4 + i],
                                        xv1[2 * i],
                                        xv1[2 * i + 1],
                                        sv1[2 * i],
                                        sv1[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[8 + i], ss0, ss1 = _fused_nobias_res_sumsq_f32x2(
                                        acc_pairs[8 + i],
                                        xv2[2 * i],
                                        xv2[2 * i + 1],
                                        sv2[2 * i],
                                        sv2[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[12 + i], ss0, ss1 = _fused_nobias_res_sumsq_f32x2(
                                        acc_pairs[12 + i],
                                        xv3[2 * i],
                                        xv3[2 * i + 1],
                                        sv3[2 * i],
                                        sv3[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                            offset = cutlass.Int64(row) * N_DIM + col
                            address = x1_out.iterator + cute.assume(offset, divby=8)
                            cute.copy(
                                store_f32,
                                x1_regs,
                                cute.make_tensor(address, x1_layout),
                                cache_policy=_policy_i64(out_policy),
                            )
                        else:
                            if cutlass.const_expr(has_bias):
                                b_ptr = bias_base + cutlass.Int64(col) * 2
                                bv0 = _ld_v8_keep(b_ptr)
                                bv1 = _ld_v8_keep(b_ptr + 32)
                                for i in cutlass.range_constexpr(8):
                                    y_pairs[i] = _bias_pack_f16x2(acc_pairs[i], bv0[i])
                                for i in cutlass.range_constexpr(8):
                                    y_pairs[8 + i] = _bias_pack_f16x2(acc_pairs[8 + i], bv1[i])
                            else:
                                for i in cutlass.range_constexpr(16):
                                    y_pairs[i] = _nobias_pack_f16x2(acc_pairs[i])
                            offset = cutlass.Int64(row) * N_DIM + col
                            address = y_fp16.iterator + cute.assume(offset, divby=16)
                            cute.copy(
                                store_f16,
                                y_regs,
                                cute.make_tensor(address, y_layout),
                                cache_policy=_policy_i64(out_policy),
                            )

                if cutlass.const_expr(fuse_res):
                    ss_total = ss0 + ss1
                    if cutlass.const_expr(epi_groups == 2):
                        if epi_group == 1:
                            epi_ss[lane] = ss_total
                        epi_barrier.arrive_and_wait()
                        if epi_group == 0:
                            ss_total = ss_total + epi_ss[lane]
                        epi_barrier.arrive_and_wait()
                        if is_main:
                            if epi_group == 0:
                                _st_f32_l2_last(
                                    ss_base + (cutlass.Int64(row) * N_TILES + col0) * 4,
                                    ss_total,
                                )
                        else:
                            if epi_group == 0 and lane >= 64:
                                epi_ss[lane - 64] = ss_total
                            epi_barrier.arrive_and_wait()
                            if epi_group == 0 and lane < 64 and row < rows:
                                _st_f32_l2_last(
                                    ss_base + (cutlass.Int64(row) * N_TILES + col0) * 4,
                                    ss_total + epi_ss[lane],
                                )
                            epi_barrier.arrive_and_wait()
                    else:
                        if is_main:
                            _st_f32_l2_last(
                                ss_base + (cutlass.Int64(row) * N_TILES + col0) * 4,
                                ss_total,
                            )
                        else:
                            if lane >= 64:
                                epi_ss[lane - 64] = ss_total
                            epi_barrier.arrive_and_wait()
                            if lane < 64 and row < rows:
                                _st_f32_l2_last(
                                    ss_base + (cutlass.Int64(row) * N_TILES + col0) * 4,
                                    ss_total + epi_ss[lane],
                                )
                            epi_barrier.arrive_and_wait()

                # ---- Drain acc1 (col0 + 1) ----
                src1 = acc1_cons.wait_and_advance()
                ss0 = F32(0.0)
                ss1 = F32(0.0)
                for local_g in cutlass.range(num_groups, unroll=1):
                    group = start_group + local_g
                    page = pages_per_acc + group
                    cute.copy(t2r, pages[None, None, None, 0, page], acc_regs)
                    cute.arch.fence_view_async_tmem_load()
                    if local_g == num_groups - 1:
                        with cute.arch.elect_one():
                            src1.release()
                    if is_main or row < rows:
                        col = (col0 + 1) * 256 + col_half + group * EPILOGUE_COLS
                        if cutlass.const_expr(fuse_res):
                            x_row_ptr = x_base + (cutlass.Int64(row) * N_DIM + col) * 4
                            s_col_ptr = s_base + cutlass.Int64(col) * 4
                            xv0 = _ld_v8_stream(x_row_ptr)
                            xv1 = _ld_v8_stream(x_row_ptr + 32)
                            xv2 = _ld_v8_stream(x_row_ptr + 64)
                            xv3 = _ld_v8_stream(x_row_ptr + 96)
                            sv0 = _ld_v8_keep(s_col_ptr)
                            sv1 = _ld_v8_keep(s_col_ptr + 32)
                            sv2 = _ld_v8_keep(s_col_ptr + 64)
                            sv3 = _ld_v8_keep(s_col_ptr + 96)
                            if cutlass.const_expr(has_bias):
                                b_ptr = bias_base + cutlass.Int64(col) * 2
                                bv0 = _ld_v8_keep(b_ptr)
                                bv1 = _ld_v8_keep(b_ptr + 32)
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[i], ss0, ss1 = _fused_bias_res_sumsq_f32x2(
                                        acc_pairs[i],
                                        bv0[i],
                                        xv0[2 * i],
                                        xv0[2 * i + 1],
                                        sv0[2 * i],
                                        sv0[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[4 + i], ss0, ss1 = _fused_bias_res_sumsq_f32x2(
                                        acc_pairs[4 + i],
                                        bv0[4 + i],
                                        xv1[2 * i],
                                        xv1[2 * i + 1],
                                        sv1[2 * i],
                                        sv1[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[8 + i], ss0, ss1 = _fused_bias_res_sumsq_f32x2(
                                        acc_pairs[8 + i],
                                        bv1[i],
                                        xv2[2 * i],
                                        xv2[2 * i + 1],
                                        sv2[2 * i],
                                        sv2[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[12 + i], ss0, ss1 = _fused_bias_res_sumsq_f32x2(
                                        acc_pairs[12 + i],
                                        bv1[4 + i],
                                        xv3[2 * i],
                                        xv3[2 * i + 1],
                                        sv3[2 * i],
                                        sv3[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                            else:
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[i], ss0, ss1 = _fused_nobias_res_sumsq_f32x2(
                                        acc_pairs[i],
                                        xv0[2 * i],
                                        xv0[2 * i + 1],
                                        sv0[2 * i],
                                        sv0[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[4 + i], ss0, ss1 = _fused_nobias_res_sumsq_f32x2(
                                        acc_pairs[4 + i],
                                        xv1[2 * i],
                                        xv1[2 * i + 1],
                                        sv1[2 * i],
                                        sv1[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[8 + i], ss0, ss1 = _fused_nobias_res_sumsq_f32x2(
                                        acc_pairs[8 + i],
                                        xv2[2 * i],
                                        xv2[2 * i + 1],
                                        sv2[2 * i],
                                        sv2[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                                for i in cutlass.range_constexpr(4):
                                    x1_pairs[12 + i], ss0, ss1 = _fused_nobias_res_sumsq_f32x2(
                                        acc_pairs[12 + i],
                                        xv3[2 * i],
                                        xv3[2 * i + 1],
                                        sv3[2 * i],
                                        sv3[2 * i + 1],
                                        ss0,
                                        ss1,
                                    )
                            offset = cutlass.Int64(row) * N_DIM + col
                            address = x1_out.iterator + cute.assume(offset, divby=8)
                            cute.copy(
                                store_f32,
                                x1_regs,
                                cute.make_tensor(address, x1_layout),
                                cache_policy=_policy_i64(out_policy),
                            )
                        else:
                            if cutlass.const_expr(has_bias):
                                b_ptr = bias_base + cutlass.Int64(col) * 2
                                bv0 = _ld_v8_keep(b_ptr)
                                bv1 = _ld_v8_keep(b_ptr + 32)
                                for i in cutlass.range_constexpr(8):
                                    y_pairs[i] = _bias_pack_f16x2(acc_pairs[i], bv0[i])
                                for i in cutlass.range_constexpr(8):
                                    y_pairs[8 + i] = _bias_pack_f16x2(acc_pairs[8 + i], bv1[i])
                            else:
                                for i in cutlass.range_constexpr(16):
                                    y_pairs[i] = _nobias_pack_f16x2(acc_pairs[i])
                            offset = cutlass.Int64(row) * N_DIM + col
                            address = y_fp16.iterator + cute.assume(offset, divby=16)
                            cute.copy(
                                store_f16,
                                y_regs,
                                cute.make_tensor(address, y_layout),
                                cache_policy=_policy_i64(out_policy),
                            )

                if cutlass.const_expr(fuse_res):
                    ss_total = ss0 + ss1
                    if cutlass.const_expr(epi_groups == 2):
                        if epi_group == 1:
                            epi_ss[lane] = ss_total
                        epi_barrier.arrive_and_wait()
                        if epi_group == 0:
                            ss_total = ss_total + epi_ss[lane]
                        epi_barrier.arrive_and_wait()
                        if is_main:
                            if epi_group == 0:
                                _st_f32_l2_last(
                                    ss_base + (cutlass.Int64(row) * N_TILES + col0 + 1) * 4,
                                    ss_total,
                                )
                        else:
                            if epi_group == 0 and lane >= 64:
                                epi_ss[lane - 64] = ss_total
                            epi_barrier.arrive_and_wait()
                            if epi_group == 0 and lane < 64 and row < rows:
                                _st_f32_l2_last(
                                    ss_base + (cutlass.Int64(row) * N_TILES + col0 + 1) * 4,
                                    ss_total + epi_ss[lane],
                                )
                            epi_barrier.arrive_and_wait()
                    else:
                        if is_main:
                            _st_f32_l2_last(
                                ss_base + (cutlass.Int64(row) * N_TILES + col0 + 1) * 4,
                                ss_total,
                            )
                        else:
                            if lane >= 64:
                                epi_ss[lane - 64] = ss_total
                            epi_barrier.arrive_and_wait()
                            if lane < 64 and row < rows:
                                _st_f32_l2_last(
                                    ss_base + (cutlass.Int64(row) * N_TILES + col0 + 1) * 4,
                                    ss_total + epi_ss[lane],
                                )
                            epi_barrier.arrive_and_wait()

                schedule.consumer_wait(schedule_state)
                work = _claimed_work(responses + schedule_state.index)
                cute.arch.fence_proxy("async.shared", space="cta")
                schedule.consumer_release(schedule_state)
                schedule_state.advance()

            epi_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(ptr)

    # ------------------------------------------------------------------
    # Barrier-Free 0-SMEM Single-Pass Partial-Sq RMSNorm (FP32 -> FP16)
    # ------------------------------------------------------------------
    @cute.kernel
    def _vae_rmsnorm_from_partial_sq_kernel(
        mX1: cute.Tensor,
        mSumSq: cute.Tensor,
        mW: cute.Tensor,
        mOut: cute.Tensor,
        eps: F32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()

        ss_p = mSumSq.iterator.toint() + cutlass.Int64(row) * cutlass.Int64(N_PARTIALS * 4)
        ss = _ld_v8_keep(ss_p)
        rstd = _rstd_from_8_partial_sq_u32(
            ss[0], ss[1], ss[2], ss[3], ss[4], ss[5], ss[6], ss[7], eps
        )

        x_row_p = mX1.iterator.toint() + cutlass.Int64(row) * cutlass.Int64(N_DIM * 4)
        w_p = mW.iterator.toint()
        o_row_p = mOut.iterator.toint() + cutlass.Int64(row) * cutlass.Int64(N_DIM * 2)

        off_f32_0 = cutlass.Int64(tidx * 32)
        off_f16_0 = cutlass.Int64(tidx * 16)
        xv0 = _ld_v8_stream(x_row_p + off_f32_0)
        wv0 = _ld_v8_keep(w_p + off_f32_0)
        p0 = _norm_pack_f32x2_to_f16x2(xv0[0], xv0[1], wv0[0], wv0[1], rstd)
        p1 = _norm_pack_f32x2_to_f16x2(xv0[2], xv0[3], wv0[2], wv0[3], rstd)
        p2 = _norm_pack_f32x2_to_f16x2(xv0[4], xv0[5], wv0[4], wv0[5], rstd)
        p3 = _norm_pack_f32x2_to_f16x2(xv0[6], xv0[7], wv0[6], wv0[7], rstd)
        _st_v4_l2_normal(o_row_p + off_f16_0, p0, p1, p2, p3)

        off_f32_1 = cutlass.Int64(4096 + tidx * 32)
        off_f16_1 = cutlass.Int64(2048 + tidx * 16)
        xv1 = _ld_v8_stream(x_row_p + off_f32_1)
        wv1 = _ld_v8_keep(w_p + off_f32_1)
        q0 = _norm_pack_f32x2_to_f16x2(xv1[0], xv1[1], wv1[0], wv1[1], rstd)
        q1 = _norm_pack_f32x2_to_f16x2(xv1[2], xv1[3], wv1[2], wv1[3], rstd)
        q2 = _norm_pack_f32x2_to_f16x2(xv1[4], xv1[5], wv1[4], wv1[5], rstd)
        q3 = _norm_pack_f32x2_to_f16x2(xv1[6], xv1[7], wv1[6], wv1[7], rstd)
        _st_v4_l2_normal(o_row_p + off_f16_1, q0, q1, q2, q3)

    @cute.jit
    def _launch_rmsnorm_partial_sq(
        mX1: cute.Tensor,
        mSumSq: cute.Tensor,
        mW: cute.Tensor,
        mOut: cute.Tensor,
        eps: F32,
        stream: cuda.CUstream,
    ):
        _vae_rmsnorm_from_partial_sq_kernel(mX1, mSumSq, mW, mOut, eps).launch(
            grid=(mX1.shape[0], 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _launch_proj_nsub1(
        a: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        x_res: cute.Tensor,
        scale: cute.Tensor,
        x1_out: cute.Tensor,
        sum_sq: cute.Tensor,
        y_fp16: cute.Tensor,
        stream: cuda.CUstream,
        k_blocks: cutlass.Constexpr,
        has_bias: cutlass.Constexpr,
        fuse_res: cutlass.Constexpr,
        stages: cutlass.Constexpr,
        schedule_mode: cutlass.Constexpr,
        band_param: cutlass.Constexpr,
        w_policy: cutlass.Constexpr,
        x_policy: cutlass.Constexpr,
        out_policy: cutlass.Constexpr,
    ):
        def make_mma(tile):
            return cute.make_tiled_mma(
                tcgen05.MmaF16BF16Op(
                    F16,
                    F32,
                    (tile[0], tile[1], 16),
                    tcgen05.CtaGroup.TWO,
                    tcgen05.OperandSource.SMEM,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                )
            )

        mma_main = make_mma(MAIN)
        mma_tail = make_mma(TAIL)
        cluster_layout = cute.tiled_divide(cute.make_layout(CLUSTER), (mma_main.thr_id,))
        la = sm100.make_smem_layout_a(mma_main, MAIN, F16, stages)
        lb = sm100.make_smem_layout_b(mma_main, MAIN, F16, stages)
        compact_tail = sm100.make_smem_layout_a(mma_tail, TAIL, F16, stages)
        compact_outer = compact_tail.outer
        padded_outer = cute.make_layout(
            compact_outer.shape,
            stride=(*compact_outer.stride[:3], la.outer.stride[3]),
        )
        tail_la = cute.make_composed_layout(compact_tail.inner, 0, padded_outer)
        load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        atom_xm, map_xm = cute.nvgpu.make_tiled_tma_atom_A(
            load, a, cute.slice_(la, (None, None, None, 0)), MAIN, mma_main, cluster_layout.shape
        )
        atom_xt, map_xt = cute.nvgpu.make_tiled_tma_atom_A(
            load,
            a,
            cute.slice_(tail_la, (None, None, None, 0)),
            TAIL,
            mma_tail,
            cluster_layout.shape,
        )
        atom_w, map_w = cute.nvgpu.make_tiled_tma_atom_B(
            load,
            weight,
            cute.slice_(lb, (None, None, None, 0)),
            MAIN,
            mma_main,
            cluster_layout.shape,
        )
        acc_main_layout = mma_main.make_fragment_C(
            cute.append(mma_main.partition_shape_C(MAIN[:2]), ACC_STAGES)
        ).layout
        tail_frag = mma_tail.make_fragment_C(
            cute.append(mma_tail.partition_shape_C(TAIL[:2]), ACC_STAGES)
        ).layout
        acc_tail_layout = cute.make_layout(
            tail_frag.shape, stride=(*tail_frag.stride[:3], ACC_COLS)
        )
        blocks = cute.ceil_div(a.shape[0], 128)
        main_rows = a.shape[0] // MAIN[0]
        tail_blocks = blocks - 2 * main_rows
        work_count = (main_rows + tail_blocks) * N_TILES
        _vae_proj_nsub1(
            mma_main,
            mma_tail,
            atom_xm,
            map_xm,
            atom_xt,
            map_xt,
            atom_w,
            map_w,
            la,
            lb,
            tail_la,
            bias,
            x_res,
            scale,
            x1_out,
            sum_sq,
            y_fp16,
            acc_main_layout,
            acc_tail_layout,
            cluster_layout,
            main_rows,
            k_blocks,
            has_bias,
            fuse_res,
            stages,
            schedule_mode,
            band_param,
            w_policy,
            x_policy,
            out_policy,
        ).launch(
            grid=(2 * work_count, 1, 1),
            block=(THREADS_NSUB1, 1, 1),
            cluster=CLUSTER,
            stream=stream,
        )

    @cute.jit
    def _launch_proj_nsub2(
        a: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        x_res: cute.Tensor,
        scale: cute.Tensor,
        x1_out: cute.Tensor,
        sum_sq: cute.Tensor,
        y_fp16: cute.Tensor,
        stream: cuda.CUstream,
        k_blocks: cutlass.Constexpr,
        has_bias: cutlass.Constexpr,
        fuse_res: cutlass.Constexpr,
        stages: cutlass.Constexpr,
        hold_p: cutlass.Constexpr,
        epi_groups: cutlass.Constexpr,
        use_a_collector: cutlass.Constexpr,
        schedule_mode: cutlass.Constexpr,
        band_param: cutlass.Constexpr,
        w_policy: cutlass.Constexpr,
        x_policy: cutlass.Constexpr,
        out_policy: cutlass.Constexpr,
    ):
        def make_mma(tile):
            return cute.make_tiled_mma(
                tcgen05.MmaF16BF16Op(
                    F16,
                    F32,
                    (tile[0], tile[1], 16),
                    tcgen05.CtaGroup.TWO,
                    tcgen05.OperandSource.SMEM,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                )
            )

        mma_main = make_mma(MAIN)
        mma_tail = make_mma(TAIL)
        cluster_layout = cute.tiled_divide(cute.make_layout(CLUSTER), (mma_main.thr_id,))
        la = sm100.make_smem_layout_a(mma_main, MAIN, F16, stages)
        lb = sm100.make_smem_layout_b(mma_main, MAIN, F16, stages)
        compact_tail = sm100.make_smem_layout_a(mma_tail, TAIL, F16, stages)
        compact_outer = compact_tail.outer
        padded_outer = cute.make_layout(
            compact_outer.shape,
            stride=(*compact_outer.stride[:3], la.outer.stride[3]),
        )
        tail_la = cute.make_composed_layout(compact_tail.inner, 0, padded_outer)
        load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        atom_xm, map_xm = cute.nvgpu.make_tiled_tma_atom_A(
            load, a, cute.slice_(la, (None, None, None, 0)), MAIN, mma_main, cluster_layout.shape
        )
        atom_xt, map_xt = cute.nvgpu.make_tiled_tma_atom_A(
            load,
            a,
            cute.slice_(tail_la, (None, None, None, 0)),
            TAIL,
            mma_tail,
            cluster_layout.shape,
        )
        atom_w, map_w = cute.nvgpu.make_tiled_tma_atom_B(
            load,
            weight,
            cute.slice_(lb, (None, None, None, 0)),
            MAIN,
            mma_main,
            cluster_layout.shape,
        )
        acc_main_layout = mma_main.make_fragment_C(
            cute.append(mma_main.partition_shape_C(MAIN[:2]), 2)
        ).layout
        tail_frag = mma_tail.make_fragment_C(
            cute.append(mma_tail.partition_shape_C(TAIL[:2]), 2)
        ).layout
        acc_tail_layout = cute.make_layout(
            tail_frag.shape, stride=(*tail_frag.stride[:3], ACC_COLS)
        )
        blocks = cute.ceil_div(a.shape[0], 128)
        main_rows = a.shape[0] // MAIN[0]
        tail_blocks = blocks - 2 * main_rows
        work_count = (main_rows + tail_blocks) * N_PAIRS
        total_threads = (2 + 4 * epi_groups) * 32
        _vae_proj_nsub2(
            mma_main,
            mma_tail,
            atom_xm,
            map_xm,
            atom_xt,
            map_xt,
            atom_w,
            map_w,
            la,
            lb,
            tail_la,
            bias,
            x_res,
            scale,
            x1_out,
            sum_sq,
            y_fp16,
            acc_main_layout,
            acc_tail_layout,
            cluster_layout,
            main_rows,
            k_blocks,
            has_bias,
            fuse_res,
            stages,
            hold_p,
            epi_groups,
            use_a_collector,
            schedule_mode,
            band_param,
            w_policy,
            x_policy,
            out_policy,
        ).launch(
            grid=(2 * work_count, 1, 1),
            block=(total_threads, 1, 1),
            cluster=CLUSTER,
            stream=stream,
        )


_compiled_proj = {}
_compiled_norm = {}
_dummy_bufs = {}
_vae_proj_res_cute_failed = False


def vae_proj_res_cute_available() -> bool:
    """Return True when SM100+ Video VAE CuTe-DSL projection+residual+partial_sq kernels can run."""
    return (
        not _vae_proj_res_cute_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() >= 100
    )


def vae_proj_res_cute_shape_ok(weight_shape: tuple[int, ...], in_features: int) -> bool:
    """Return True when projection dimensions match H3 Video VAE to_out or ffn_down."""
    return (
        len(weight_shape) == 2
        and weight_shape[0] == N_DIM
        and weight_shape[1] == in_features
        and in_features in SUPPORTED_K
    )


def _ensure_aligned_contiguous(tensor: torch.Tensor, align: int = 256) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & (align - 1)) != 0:
        tensor = tensor.clone()
    return tensor


def _get_dummies(device: torch.device):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    entry = _dummy_bufs.get(dev_idx)
    if entry is None:
        entry = (
            torch.zeros((N_DIM,), dtype=torch.float16, device=device),  # bias
            torch.zeros((1, N_DIM), dtype=torch.float32, device=device),  # x_res / x1_out
            torch.zeros((N_DIM,), dtype=torch.float32, device=device),  # scale
            torch.zeros((1, N_PARTIALS), dtype=torch.float32, device=device),  # sum_sq
            torch.zeros((1, N_DIM), dtype=torch.float16, device=device),  # y_fp16
        )
        _dummy_bufs[dev_idx] = entry
    return entry


def _get_compiled_proj(
    device: torch.device,
    k_dim: int,
    has_bias: bool,
    fuse_res: bool,
    variant: str | None = None,
):
    if k_dim not in SUPPORTED_K:
        raise ValueError(f"Unsupported Video VAE projection K={k_dim}; expected {SUPPORTED_K}")
    if variant is None:
        variant = get_active_variant(k_dim)
    if variant not in VARIANTS:
        raise ValueError(
            f"Unknown Video VAE projection variant {variant!r}; expected one of {list(VARIANTS)}"
        )
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, k_dim, has_bias, fuse_res, variant)
    fn = _compiled_proj.get(key)
    if fn is None:
        cfg = VARIANTS[variant]
        arch = cfg["arch"]
        k_blocks = k_dim // KT
        with torch.cuda.device(device):
            rows_a = cute.sym_int()
            rows_x = cute.sym_int()
            rows_y = cute.sym_int()
            fa = make_fake_compact_tensor(
                F16, (rows_a, k_dim), stride_order=(1, 0), assumed_align=256
            )
            fw = make_fake_compact_tensor(
                F16, (N_DIM, k_dim), stride_order=(1, 0), assumed_align=256
            )
            fb = make_fake_compact_tensor(F16, (N_DIM,), stride_order=(0,), assumed_align=32)
            fx = make_fake_compact_tensor(
                F32, (rows_x, N_DIM), stride_order=(1, 0), assumed_align=32
            )
            fs = make_fake_compact_tensor(F32, (N_DIM,), stride_order=(0,), assumed_align=32)
            fx1 = make_fake_compact_tensor(
                F32, (rows_x, N_DIM), stride_order=(1, 0), assumed_align=32
            )
            fss = make_fake_compact_tensor(
                F32, (rows_x, N_PARTIALS), stride_order=(1, 0), assumed_align=32
            )
            fy = make_fake_compact_tensor(
                F16, (rows_y, N_DIM), stride_order=(1, 0), assumed_align=32
            )
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            if arch == "nsub1":
                fn = cute.compile(
                    _launch_proj_nsub1,
                    fa,
                    fw,
                    fb,
                    fx,
                    fs,
                    fx1,
                    fss,
                    fy,
                    stream,
                    k_blocks,
                    bool(has_bias),
                    bool(fuse_res),
                    int(cfg["stages"]),
                    int(cfg["schedule_mode"]),
                    int(cfg["band_param"]),
                    int(cfg["w_policy"]),
                    int(cfg["x_policy"]),
                    int(cfg["out_policy"]),
                    options="--enable-tvm-ffi",
                )
            elif arch == "nsub2":
                use_acol = bool(cfg["use_a_collector"]) and _PRIMS_AVAILABLE
                if bool(cfg["use_a_collector"]) and not _PRIMS_AVAILABLE:
                    logger.warning(
                        f"Variant {variant!r} requested tcgen05 A-collector, but "
                        "cutlass.experimental.primitives is unavailable; falling back to "
                        "use_a_collector=False."
                    )
                fn = cute.compile(
                    _launch_proj_nsub2,
                    fa,
                    fw,
                    fb,
                    fx,
                    fs,
                    fx1,
                    fss,
                    fy,
                    stream,
                    k_blocks,
                    bool(has_bias),
                    bool(fuse_res),
                    int(cfg["stages"]),
                    int(cfg["hold_p"]),
                    int(cfg["epi_groups"]),
                    use_acol,
                    int(cfg["schedule_mode"]),
                    int(cfg["band_param"]),
                    int(cfg["w_policy"]),
                    int(cfg["x_policy"]),
                    int(cfg["out_policy"]),
                    options="--enable-tvm-ffi",
                )
            else:
                raise ValueError(f"Unsupported Video VAE projection arch {arch!r}")
            _compiled_proj[key] = fn
    return fn


def _get_compiled_norm(device: torch.device):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    fn = _compiled_norm.get(dev_idx)
    if fn is None:
        with torch.cuda.device(device):
            rows = cute.sym_int()
            fx1 = make_fake_compact_tensor(
                F32, (rows, N_DIM), stride_order=(1, 0), assumed_align=32
            )
            fss = make_fake_compact_tensor(
                F32, (rows, N_PARTIALS), stride_order=(1, 0), assumed_align=32
            )
            fw = make_fake_compact_tensor(F32, (N_DIM,), stride_order=(0,), assumed_align=32)
            fout = make_fake_compact_tensor(
                F16, (rows, N_DIM), stride_order=(1, 0), assumed_align=32
            )
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                _launch_rmsnorm_partial_sq,
                fx1,
                fss,
                fw,
                fout,
                F32(1e-6),
                stream,
                options="--enable-tvm-ffi",
            )
            _compiled_norm[dev_idx] = fn
    return fn


@torch.no_grad()
def run_proj_res_sumsq(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    x_res: torch.Tensor,
    scale: torch.Tensor,
    x1_out: torch.Tensor,
    sum_sq: torch.Tensor,
    variant: str | None = None,
) -> None:
    """Execute fused projection + bias + FP32 scaled residual + partial sum_sq into preallocated outputs."""
    d_bias, _, _, _, d_y = _get_dummies(a.device)
    has_bias = bias is not None
    bias_arg = bias if has_bias else d_bias
    with torch.cuda.device(a.device):
        fn = _get_compiled_proj(a.device, int(a.shape[1]), has_bias, True, variant=variant)
        fn(a, weight, bias_arg, x_res, scale, x1_out, sum_sq, d_y)


@torch.no_grad()
def run_proj_only(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    y_fp16: torch.Tensor,
    variant: str | None = None,
) -> None:
    """Execute standalone FP16 projection + bias into preallocated ``y_fp16``."""
    d_bias, d_x, d_s, d_ss, _ = _get_dummies(a.device)
    has_bias = bias is not None
    bias_arg = bias if has_bias else d_bias
    with torch.cuda.device(a.device):
        fn = _get_compiled_proj(a.device, int(a.shape[1]), has_bias, False, variant=variant)
        fn(a, weight, bias_arg, d_x, d_s, d_x, d_ss, y_fp16)


@torch.no_grad()
def run_rmsnorm_from_partial_sq(
    x1: torch.Tensor,
    sum_sq: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
) -> None:
    """Execute barrier-free 0-SMEM partial-sq RMSNorm into preallocated FP16 ``out``."""
    with torch.cuda.device(x1.device):
        fn = _get_compiled_norm(x1.device)
        fn(x1, sum_sq, weight, out, float(eps))


def _reference_proj_res_sumsq(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    x_res: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type=a.device.type, enabled=False):
        proj = F.linear(
            a.float(),
            weight.float(),
            bias.float() if bias is not None else None,
        )
    x1 = x_res.float() + proj * scale.float()
    sum_sq = (x1 * x1).reshape(x1.shape[0], N_PARTIALS, 256).sum(dim=-1)
    return x1, sum_sq


def _reference_rmsnorm_from_partial_sq(
    x1: torch.Tensor,
    sum_sq: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    rstd = torch.rsqrt(sum_sq.float().sum(dim=-1, keepdim=True) * (1.0 / x1.shape[-1]) + eps)
    return ((x1.float() * rstd) * weight.float()).to(torch.float16)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_proj_res_sumsq_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def vae_proj_res_sumsq_cute(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    x_res: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque custom op for SM100 Video VAE FP16 proj + bias + FP32 scale_resid + partial sum_sq."""
    global _vae_proj_res_cute_failed
    out_shape = (*a.shape[:-1], weight.shape[0])
    a_2d = a.reshape(-1, a.shape[-1])
    x_2d = x_res.reshape(-1, x_res.shape[-1])
    rows = int(a_2d.shape[0])
    if rows == 0:
        return (
            torch.empty(out_shape, dtype=torch.float32, device=a.device),
            torch.empty((0, N_PARTIALS), dtype=torch.float32, device=a.device),
        )
    bias_ok = bias is None or (
        bias.is_cuda
        and bias.device == a.device
        and bias.dtype == torch.float16
        and bias.ndim == 1
        and bias.shape[0] == N_DIM
    )
    if (
        not _vae_proj_res_cute_failed
        and _CUTE_DSL_AVAILABLE
        and a.is_cuda
        and weight.is_cuda
        and x_res.is_cuda
        and scale.is_cuda
        and weight.device == a.device
        and x_res.device == a.device
        and scale.device == a.device
        and a.dtype == torch.float16
        and weight.dtype == torch.float16
        and x_res.dtype == torch.float32
        and scale.dtype == torch.float32
        and x_2d.shape == (rows, N_DIM)
        and scale.ndim == 1
        and scale.shape[0] == N_DIM
        and vae_proj_res_cute_shape_ok(tuple(weight.shape), int(a_2d.shape[1]))
        and bias_ok
        and torch.cuda.get_device_capability(a.device)[0] >= 10
    ):
        try:
            a_c = _ensure_aligned_contiguous(a_2d, align=256)
            w_c = _ensure_aligned_contiguous(weight, align=256)
            b_c = _ensure_aligned_contiguous(bias, align=32) if bias is not None else None
            x_c = _ensure_aligned_contiguous(x_2d, align=32)
            s_c = _ensure_aligned_contiguous(scale, align=32)
            x1_out = torch.empty((rows, N_DIM), dtype=torch.float32, device=a_c.device)
            sum_sq = torch.empty((rows, N_PARTIALS), dtype=torch.float32, device=a_c.device)
            run_proj_res_sumsq(a_c, w_c, b_c, x_c, s_c, x1_out, sum_sq)
            return x1_out.reshape(out_shape), sum_sq
        except Exception as exc:
            _vae_proj_res_cute_failed = True
            logger.warning(
                f"CuTe-DSL Video VAE fused proj+res+sumsq failed; falling back to eager FP32: {exc}"
            )
    x1_ref, ss_ref = _reference_proj_res_sumsq(a_2d, weight, bias, x_2d, scale)
    return x1_ref.reshape(out_shape), ss_ref


@vae_proj_res_sumsq_cute.register_fake
def _(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    x_res: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = 1
    for dim in a.shape[:-1]:
        rows *= dim
    return (
        torch.empty((*a.shape[:-1], weight.shape[0]), dtype=torch.float32, device=a.device),
        torch.empty((rows, N_PARTIALS), dtype=torch.float32, device=a.device),
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_rmsnorm_from_partial_sq_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def vae_rmsnorm_from_partial_sq_cute(
    x1: torch.Tensor,
    sum_sq: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Opaque custom op for barrier-free 0-SMEM Video VAE RMSNorm consuming partial sum_sq."""
    global _vae_proj_res_cute_failed
    out_shape = tuple(x1.shape)
    x1_2d = x1.reshape(-1, x1.shape[-1])
    rows = int(x1_2d.shape[0])
    if rows == 0:
        return torch.empty(out_shape, dtype=torch.float16, device=x1.device)
    if (
        not _vae_proj_res_cute_failed
        and _CUTE_DSL_AVAILABLE
        and x1.is_cuda
        and sum_sq.is_cuda
        and weight.is_cuda
        and sum_sq.device == x1.device
        and weight.device == x1.device
        and x1.dtype == torch.float32
        and sum_sq.dtype == torch.float32
        and weight.dtype == torch.float32
        and x1_2d.shape[1] == N_DIM
        and sum_sq.ndim == 2
        and sum_sq.shape == (rows, N_PARTIALS)
        and weight.ndim == 1
        and weight.shape[0] == N_DIM
        and torch.cuda.get_device_capability(x1.device)[0] >= 10
    ):
        try:
            x1_c = _ensure_aligned_contiguous(x1_2d, align=32)
            ss_c = _ensure_aligned_contiguous(sum_sq, align=32)
            w_c = _ensure_aligned_contiguous(weight, align=32)
            out = torch.empty((rows, N_DIM), dtype=torch.float16, device=x1_c.device)
            run_rmsnorm_from_partial_sq(x1_c, ss_c, w_c, out, float(eps))
            return out.reshape(out_shape)
        except Exception as exc:
            _vae_proj_res_cute_failed = True
            logger.warning(
                f"CuTe-DSL Video VAE partial-sq RMSNorm failed; falling back to eager: {exc}"
            )
    return _reference_rmsnorm_from_partial_sq(x1_2d, sum_sq, weight, float(eps)).reshape(out_shape)


@vae_rmsnorm_from_partial_sq_cute.register_fake
def _(
    x1: torch.Tensor,
    sum_sq: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return torch.empty(x1.shape, dtype=torch.float16, device=x1.device)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_proj_cute_u8",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def vae_proj_cute(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Opaque custom op for standalone SM100 Video VAE FP16 projection + bias."""
    global _vae_proj_res_cute_failed
    out_shape = (*a.shape[:-1], weight.shape[0])
    a_2d = a.reshape(-1, a.shape[-1])
    rows = int(a_2d.shape[0])
    if rows == 0:
        return torch.empty(out_shape, dtype=torch.float16, device=a.device)
    bias_ok = bias is None or (
        bias.is_cuda
        and bias.device == a.device
        and bias.dtype == torch.float16
        and bias.ndim == 1
        and bias.shape[0] == N_DIM
    )
    if (
        not _vae_proj_res_cute_failed
        and _CUTE_DSL_AVAILABLE
        and a.is_cuda
        and weight.is_cuda
        and weight.device == a.device
        and a.dtype == torch.float16
        and weight.dtype == torch.float16
        and vae_proj_res_cute_shape_ok(tuple(weight.shape), int(a_2d.shape[1]))
        and bias_ok
        and torch.cuda.get_device_capability(a.device)[0] >= 10
    ):
        try:
            a_c = _ensure_aligned_contiguous(a_2d, align=256)
            w_c = _ensure_aligned_contiguous(weight, align=256)
            b_c = _ensure_aligned_contiguous(bias, align=32) if bias is not None else None
            y_out = torch.empty((rows, N_DIM), dtype=torch.float16, device=a_c.device)
            run_proj_only(a_c, w_c, b_c, y_out)
            return y_out.reshape(out_shape)
        except Exception as exc:
            _vae_proj_res_cute_failed = True
            logger.warning(
                f"CuTe-DSL Video VAE standalone projection failed; falling back to F.linear: {exc}"
            )
    return F.linear(a, weight, bias)


@vae_proj_cute.register_fake
def _(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty((*a.shape[:-1], weight.shape[0]), dtype=torch.float16, device=a.device)


__all__ = [
    "DEFAULT_VARIANT_FFN_DOWN",
    "DEFAULT_VARIANT_TO_OUT",
    "MIN_FUSED_ROWS",
    "N_DIM",
    "N_PARTIALS",
    "SUPPORTED_K",
    "VARIANTS",
    "get_active_variant",
    "list_variants",
    "run_proj_only",
    "run_proj_res_sumsq",
    "run_rmsnorm_from_partial_sq",
    "vae_proj_cute",
    "vae_proj_res_cute_available",
    "vae_proj_res_cute_shape_ok",
    "vae_proj_res_sumsq_cute",
    "vae_rmsnorm_from_partial_sq_cute",
]
