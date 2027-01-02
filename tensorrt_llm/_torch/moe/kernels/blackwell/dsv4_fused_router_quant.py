# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 2-CTA CuTe-DSL fused router GEMM, top-k routing, and NVFP4 (+MXFP8) quantization.

Reads BF16 ``hidden_states [M, 5120]`` once from HBM into a 5-stage TMA ring buffer while:
  - 2-CTA ``tcgen05`` BF16->FP32 MMA computes router logits ``[M, 384]`` in TMEM.
  - 512 quant threads quantize ``sA`` directly from shared memory into NVFP4 (and optional
    MXFP8 or swizzled NVFP4 shared-expert scale factors) bitwise identical to ``fp4_quantize``.
  - Warps 0-3 spill TMEM logits into an XOR-swizzled shared-memory staging tile, and all 16
    compute warps perform approximate sqrt-softplus top-k routing, optional launch-bucket
    staging/remapping/replicas, warmup placement counting, and unrouted-row masking in one
    persistent launch.
"""

from __future__ import annotations

import functools
from typing import Optional, Sequence

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from tensorrt_llm._torch.custom_ops.router_logit_partials import RouterLogitPartials
from tensorrt_llm._torch.cute_dsl_utils import (
    gmem_ptr,
    reserved_max_active_clusters,
    sm_reserve,
    smem_optin_bytes,
)
from tensorrt_llm._torch.kernels.blackwell.moe_decode_front import (
    _asm,
    _f32,
    _i32,
    _i64,
    _ld_f32,
    _ld_shared,
    _smem_addr,
    _st_v2,
    _struct,
    _unpack,
)
from tensorrt_llm._torch.kernels.blackwell.moe_router_gemm import (
    _ld_shared_v4_b32,
    _tcgen05_after_sync,
)
from tensorrt_llm.logger import logger

try:
    from cuda.bindings import driver as cuda
except ImportError:
    from cuda import cuda

__all__ = [
    "DSv4FusedRouterGemmQuantRouteV4Kernel",
    "DeferredRouterGemm",
    "FUSED_ROUTER_HIDDEN_SIZE",
    "FUSED_ROUTER_MAX_TOP_K",
    "FUSED_ROUTER_MIN_ROWS",
    "FUSED_ROUTER_NUM_EXPERTS",
    "fused_router_gemm_quant_route",
    "prewarm",
    "supports_fused_router_quant",
]

# Shape contract for the SM103 2-CTA fused router+quant kernel.
# Below 8192 tokens, 256-row 2-CTA clusters under-fill SM103 and stock route+quant is faster.
FUSED_ROUTER_MIN_ROWS = 8192
FUSED_ROUTER_HIDDEN_SIZE = 5120
FUSED_ROUTER_NUM_EXPERTS = 384
FUSED_ROUTER_MAX_TOP_K = 32

# Single-wave 2-CTA cluster cap on GB300 (148 CTAs = 74 clusters) to prevent Wave-2 TMEM/PDL
# cluster spillover.
_MAX_SINGLE_WAVE_CLUSTERS = 74

# Shared memory footprint: 5 stages of (sA 16KB + sB0 16KB + sB1 8KB) = 200KB + SharedStorage.
_REQUIRED_SMEM_BYTES = 207_872

# Blackwell TMA L2 cache eviction policies: stream activations, retain router weights.
_TMA_CACHE_EVICT_FIRST = 0x12F0000000000000
_TMA_CACHE_EVICT_LAST = 0x14F0000000000000


class DeferredRouterGemm(RouterLogitPartials):
    """Carries BF16 ``(x, gate.weight)`` across ``MoEScheduler`` into ``dsv4_route_nvfp4_quant``
    so router GEMM, top-k routing, and NVFP4 (+MXFP8) quantization run in a single HBM pass."""

    __slots__ = ("x", "weight")

    def __init__(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        # Expose row count at parts.shape[1] for RouterLogitPartials callers without allocating.
        self.parts = x.unsqueeze(0)
        self.x = x
        self.weight = weight

    def __getitem__(self, rows: slice) -> "DeferredRouterGemm":
        if not isinstance(rows, slice):
            raise TypeError("DeferredRouterGemm takes row slices only")
        return DeferredRouterGemm(self.x[rows], self.weight)

    def split(self, sizes: Sequence[int]) -> list["DeferredRouterGemm"]:
        return [
            DeferredRouterGemm(chunk, self.weight) for chunk in self.x.split(list(sizes), dim=0)
        ]


# ---------------------------------------------------------------------------
# Inline-PTX primitives (memory ops carry side effects + memory clobber so
# LLVM cannot hoist loads above griddepcontrol.wait or across persistent tiles)
# ---------------------------------------------------------------------------


@dsl_user_op
def _st_global_v4_b32(
    addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [
            _i64(addr, loc, ip),
            _i32(a, loc, ip),
            _i32(b, loc, ip),
            _i32(c, loc, ip),
            _i32(d, loc, ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v8_u32(
    addr: Int64,
    v0: Int32,
    v1: Int32,
    v2: Int32,
    v3: Int32,
    v4: Int32,
    v5: Int32,
    v6: Int32,
    v7: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip)] + [_i32(v, loc, ip) for v in (v0, v1, v2, v3, v4, v5, v6, v7)],
        "st.global.v8.u32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "l,r,r,r,r,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_v4_b32(
    saddr: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [
            _i32(saddr, loc, ip),
            _i32(a, loc, ip),
            _i32(b, loc, ip),
            _i32(c, loc, ip),
            _i32(d, loc, ip),
        ],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(val, loc, ip)],
        "st.global.s32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_i64(addr: Int64, val: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i64(val, loc, ip)],
        "st.global.s64 [$0], $1;",
        "l,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _f32(val, loc, ip)],
        "st.global.f32 [$0], $1;",
        "l,f,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_bf16(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _f32(val, loc, ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.u16 [$0], h; }",
        "l,f,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_nc_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_u8(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "{ .reg .u16 t; ld.global.nc.u8 t, [$1]; cvt.u32.u16 $0, t; }",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_i8(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "{ .reg .s16 t; ld.global.nc.s8 t, [$1]; cvt.s32.s16 $0, t; }",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atomic_add_global_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(val, loc, ip)],
        "{ .reg .s32 old; atom.relaxed.gpu.global.add.s32 old, [$0], $1; }",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tcgen05_before_sync(*, loc=None, ip=None) -> None:
    _asm(None, [], "tcgen05.fence::before_thread_sync;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _tmem_ld32(taddr: Int32, *, loc=None, ip=None):
    """Load 32 consecutive TMEM columns for this thread's lane (32x32b shape)."""
    regs = ", ".join(f"${k}" for k in range(32))
    out = _asm(
        _struct(32),
        [_i32(taddr, loc, ip)],
        f"tcgen05.ld.sync.aligned.32x32b.x32.b32 {{{regs}}}, [$32];\n"
        "tcgen05.wait::ld.sync.aligned;",
        ",".join(["=r"] * 32) + ",r,~{memory}",
        loc=loc,
        ip=ip,
    )
    return _unpack(out, 32, loc, ip)


@dsl_user_op
def _tcgen05_commit_2cta_mcast(saddr: Int32, mask: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(saddr, loc, ip), _i32(mask, loc, ip)],
        "{ .reg .b16 m; cvt.u16.u32 m, $1; "
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 "
        "[$0], m; }",
        "r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cluster_arrive(*, loc=None, ip=None) -> None:
    nvvm.cluster_arrive(aligned=True, loc=loc, ip=ip)


@dsl_user_op
def _cluster_wait(*, loc=None, ip=None) -> None:
    nvvm.cluster_wait(aligned=True, loc=loc, ip=ip)


@dsl_user_op
def _fmax_f32_bits(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(a, loc, ip), _i32(b, loc, ip)],
            "max.f32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _add_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp_approx_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(val, loc, ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _nvfp4_block_hoisted(
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    w4: Int32,
    w5: Int32,
    w6: Int32,
    w7: Int32,
    gs: Float32,
    r6: Float32,
    rg: Float32,
    *,
    loc=None,
    ip=None,
):
    """Quantize 16 BF16 elements (8 packed b32 words) into NVFP4 with hoisted rcp(6) and rcp(gs)."""
    lines = [
        "{",
        ".reg .b32 m0, m1, m2, m3, m01, m23, mall, mhi, mlo, m;",
        ".reg .b32 " + ", ".join(f"f{j}" for j in range(16)) + ";",
        ".reg .b32 t, s, sff, osc, sfw, c;",
        ".reg .b64 fp, op, yp;",
        ".reg .b16 sfh, h0, h1;",
        ".reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;",
        ".reg .pred nz;",
        "abs.bf16x2 m0, $4;  abs.bf16x2 m1, $5;  max.bf16x2 m0, m0, m1;",
        "abs.bf16x2 m2, $6;  abs.bf16x2 m3, $7;  max.bf16x2 m2, m2, m3;",
        "max.bf16x2 m01, m0, m2;",
        "abs.bf16x2 m0, $8;  abs.bf16x2 m1, $9;  max.bf16x2 m0, m0, m1;",
        "abs.bf16x2 m2, $10; abs.bf16x2 m3, $11; max.bf16x2 m2, m2, m3;",
        "max.bf16x2 m23, m0, m2;",
        "max.bf16x2 mall, m01, m23;",
        "shl.b32 mlo, mall, 16;  and.b32 mhi, mall, 0xffff0000;  max.f32 m, mlo, mhi;",
        "mul.rn.f32 t, m, $13;  mul.rn.f32 s, $12, t;",
        "cvt.rn.satfinite.e4m3x2.f32 sfh, 0f00000000, s;",
        "cvt.rn.f16x2.e4m3x2 sfw, sfh;  mov.b32 {h0, h1}, sfw;  cvt.f32.f16 sff, h0;",
        "mul.rn.f32 t, sff, $14;  rcp.approx.ftz.f32 osc, t;",
        "setp.neu.f32 nz, m, 0f00000000;  selp.f32 osc, osc, 0f00000000, nz;",
        "mov.b64 op, {osc, osc};",
    ]
    for i in range(8):
        lines += [
            f"shl.b32 f{2 * i}, ${4 + i}, 16;  and.b32 f{2 * i + 1}, ${4 + i}, 0xffff0000;",
            f"mov.b64 fp, {{f{2 * i}, f{2 * i + 1}}};  mul.rn.f32x2 yp, fp, op;  "
            f"mov.b64 {{f{2 * i}, f{2 * i + 1}}}, yp;",
            f"cvt.rn.satfinite.e2m1x2.f32 q{i}, f{2 * i + 1}, f{2 * i};",
        ]
    lines += [
        "mov.b32 $0, {q0, q1, q2, q3};",
        "mov.b32 $1, {q4, q5, q6, q7};",
        "cvt.u32.u16 c, sfh;  and.b32 $2, c, 255;",
        "mov.b32 $3, m;",
        "}",
    ]
    out = _asm(
        _struct(4),
        [_i32(w, loc, ip) for w in (w0, w1, w2, w3, w4, w5, w6, w7)]
        + [_f32(gs, loc, ip), _f32(r6, loc, ip), _f32(rg, loc, ip)],
        "\n\t".join(lines),
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,f,f,f",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack(out, 4, loc, ip)


@dsl_user_op
def _mxfp8_half16_sm103(
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    w4: Int32,
    w5: Int32,
    w6: Int32,
    w7: Int32,
    amax32_bits: Int32,
    *,
    loc=None,
    ip=None,
):
    """Quantize one 16-element half of a 32-element MXFP8 block and return its UE8M0 exponent."""
    lines = [
        "{",
        ".reg .b32 bits, ex, c, enc, f0, f1, f2, f3;",
        ".reg .b64 ep, fp, yp;",
        ".reg .b16 h0, h1;",
        ".reg .pred p_nz, p_gt;",
        "mul.rn.f32 bits, $13, 0f3B124925;  shr.u32 ex, bits, 23;  and.b32 c, bits, 8388607;",
        "setp.ne.u32 p_nz, c, 0;  selp.u32 c, 1, 0, p_nz;  add.u32 ex, ex, c;",
        # Match the standalone and routed writers at the UE8M0 floor (448 * 2**-127).
        "min.u32 ex, ex, 254;  max.u32 ex, ex, 1;",
        "setp.gt.u32 p_gt, $13, 0x04600000;  selp.u32 ex, ex, 0, p_gt;",
        "sub.u32 enc, 254, ex;  shl.b32 enc, enc, 23;  mov.b64 ep, {enc, enc};",
    ]
    for g in range(4):
        wa, wb = 5 + 2 * g, 6 + 2 * g
        lines += [
            f"shl.b32 f0, ${wa}, 16;  and.b32 f1, ${wa}, 0xffff0000;",
            "mov.b64 fp, {f0, f1};  mul.rn.f32x2 yp, fp, ep;  mov.b64 {f0, f1}, yp;",
            "cvt.rn.satfinite.e4m3x2.f32 h0, f1, f0;",
            f"shl.b32 f2, ${wb}, 16;  and.b32 f3, ${wb}, 0xffff0000;",
            "mov.b64 fp, {f2, f3};  mul.rn.f32x2 yp, fp, ep;  mov.b64 {f2, f3}, yp;",
            "cvt.rn.satfinite.e4m3x2.f32 h1, f3, f2;",
            f"mov.b32 ${g}, {{h0, h1}};",
        ]
    lines += ["mov.b32 $4, ex;", "}"]
    out = _asm(
        _struct(5),
        [_i32(w, loc, ip) for w in (w0, w1, w2, w3, w4, w5, w6, w7, amax32_bits)],
        "\n\t".join(lines),
        "=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r,r",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack(out, 5, loc, ip)


@dsl_user_op
def _fast_sqrt_softplus(logit: Float32, *, loc=None, ip=None) -> Float32:
    """Fast ``sqrt(softplus(logit))`` using ``ex2.approx``/``lg2.approx`` and ``sqrt.rn.f32``."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(logit, loc, ip)],
            "{\n"
            "  .reg .f32 t, e, s, sp;\n"
            "  .reg .pred p_hi, p_lo;\n"
            "  setp.gt.f32 p_hi, $1, 0f41A00000;\n"
            "  setp.lt.f32 p_lo, $1, 0fC1200000;\n"
            "  mul.rn.f32 t, $1, 0f3FB8AA3B;\n"
            "  ex2.approx.ftz.f32 e, t;\n"
            "  add.rn.f32 s, e, 0f3F800000;\n"
            "  lg2.approx.ftz.f32 sp, s;\n"
            "  mul.rn.f32 sp, sp, 0f3F317218;\n"
            "  selp.f32 sp, e, sp, p_lo;\n"
            "  selp.f32 sp, $1, sp, p_hi;\n"
            "  sqrt.rn.f32 $0, sp;\n"
            "}",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fast_key_softplus_approx(logit: Float32, bias: Float32, *, loc=None, ip=None) -> Int32:
    """Order-preserving Int32 selection key for ``sqrt(softplus(logit)) + bias``."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(logit, loc, ip), _f32(bias, loc, ip)],
            "{\n"
            "  .reg .f32 t, e, s, sp, sc, v;\n"
            "  .reg .b32 bits, mask;\n"
            "  .reg .pred p_hi, p_lo;\n"
            "  setp.gt.f32 p_hi, $1, 0f41A00000;\n"
            "  setp.lt.f32 p_lo, $1, 0fC1200000;\n"
            "  mul.rn.f32 t, $1, 0f3FB8AA3B;\n"
            "  ex2.approx.ftz.f32 e, t;\n"
            "  add.rn.f32 s, e, 0f3F800000;\n"
            "  lg2.approx.ftz.f32 sp, s;\n"
            "  mul.rn.f32 sp, sp, 0f3F317218;\n"
            "  selp.f32 sp, e, sp, p_lo;\n"
            "  selp.f32 sp, $1, sp, p_hi;\n"
            "  sqrt.approx.ftz.f32 sc, sp;\n"
            "  add.rn.f32 v, sc, $2;\n"
            "  mov.b32 bits, v;\n"
            "  shr.s32 mask, bits, 31;\n"
            "  and.b32 mask, mask, 2147483647;\n"
            "  xor.b32 $0, bits, mask;\n"
            "}",
            "=r,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


class DSv4FusedRouterGemmQuantRouteV4Kernel:
    """SM103 2-CTA persistent router GEMM + NVFP4 (+MXFP8 / shared NVFP4 SF) quant + top-k route.

    Cluster shape is ``(2, 1, 1)`` (256 rows per cluster, 128 rows per CTA) with a 5-stage TMA
    ring (200 KB SMEM) and 512 TMEM columns. The grid is capped to at most one resident wave of
    2-CTA clusters on the device (queried via ``HardwareInfo.get_max_active_clusters(2)``, honoring
    ``sm_reserve()``) so every cluster stays resident without second-wave spillover.
    """

    BK = 64
    STAGES = 5
    Q_THREADS = 512
    THREADS = 576

    def __init__(
        self,
        *,
        hidden_size: int = FUSED_ROUTER_HIDDEN_SIZE,
        num_experts: int = FUSED_ROUTER_NUM_EXPERTS,
        top_k: int = 6,
        routed_scaling_factor: float = 1.5,
        with_mxfp8: bool = False,
        with_shared_nvfp4_sf: bool = False,
        weights_bf16: bool = False,
        staged: bool = False,
        staged_i64: bool = False,
        remap: bool = False,
        replicas: bool = False,
        has_count: bool = False,
        has_count_mask: bool = False,
        has_unrouted: bool = False,
        has_drop_rows: bool = False,
        use_pdl: bool = True,
    ) -> None:
        # The constructor accepts use_pdl for compatibility. V4 launches in stream order.
        self.use_pdl = False
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.routed_scaling_factor = routed_scaling_factor
        self.with_mxfp8 = with_mxfp8
        self.with_shared_nvfp4_sf = with_shared_nvfp4_sf
        self.weights_bf16 = weights_bf16
        self.staged = staged
        self.staged_i64 = staged_i64
        self.remap = remap
        self.replicas = replicas
        self.has_count = has_count
        self.has_count_mask = has_count_mask
        self.has_unrouted = has_unrouted
        self.has_drop_rows = has_drop_rows
        self.k_tiles = hidden_size // self.BK
        assert self.k_tiles % (2 * self.STAGES) == 0, (
            f"k_tiles={self.k_tiles} must be a multiple of 2*STAGES={2 * self.STAGES} "
            "so ring-buffer barrier phases reset cleanly across persistent tiles"
        )
        self.k_atoms = hidden_size // 128
        self.nv4_k_atoms = hidden_size // 64
        self.tmem_cols = 512

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        w0_ptr: cute.Pointer,
        w1_ptr: cute.Pointer,
        gs_ptr: Int64,
        bias_ptr: Int64,
        xq_ptr: Int64,
        xsf_ptr: Int64,
        xf8_ptr: Int64,
        xsf8_ptr: Int64,
        ids_ptr: Int64,
        weights_ptr: Int64,
        staged_ids_ptr: Int64,
        slot_table_ptr: Int64,
        count_hist_ptr: Int64,
        count_flag_ptr: Int64,
        count_bound_ptr: Int64,
        count_rows_ptr: Int64,
        count_rows_len: Int32,
        count_row_offset: Int32,
        unrouted_ptr: Int64,
        live_word_ptr: Int64,
        num_rows: Int32,
        bucket_rows: Int32,
        max_clusters: Int32,
        stream,
    ):
        mA = cute.make_tensor(
            x_ptr,
            cute.make_layout(
                (num_rows, self.hidden_size, 1),
                stride=(self.hidden_size, 1, num_rows * self.hidden_size),
            ),
        )
        mB0 = cute.make_tensor(
            w0_ptr,
            cute.make_layout(
                (256, self.hidden_size, 1),
                stride=(self.hidden_size, 1, 256 * self.hidden_size),
            ),
        )
        mB1 = cute.make_tensor(
            w1_ptr,
            cute.make_layout(
                (128, self.hidden_size, 1),
                stride=(self.hidden_size, 1, 128 * self.hidden_size),
            ),
        )
        a_major = utils.LayoutEnum.from_tensor(mA).mma_major_mode()
        b_major = utils.LayoutEnum.from_tensor(mB0).mma_major_mode()
        tiled_mma_a1 = utils.sm100.make_trivial_tiled_mma(
            BFloat16, BFloat16, a_major, b_major, Float32, tcgen05.CtaGroup.ONE, (128, 256)
        )
        tiled_mma0 = utils.sm100.make_trivial_tiled_mma(
            BFloat16, BFloat16, a_major, b_major, Float32, tcgen05.CtaGroup.TWO, (256, 256)
        )
        tiled_mma1 = utils.sm100.make_trivial_tiled_mma(
            BFloat16, BFloat16, a_major, b_major, Float32, tcgen05.CtaGroup.TWO, (256, 128)
        )
        mma_inst_k = cute.size(tiled_mma0.shape_mnk, mode=[2])
        tiler_a1 = (128, 256, self.BK)
        tiler0, tiler1 = (256, 256, self.BK), (256, 128, self.BK)
        cl_a1 = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma_a1.thr_id.shape,))
        cl_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma0.thr_id.shape,))
        sA_staged = utils.sm100.make_smem_layout_a(tiled_mma0, tiler0, BFloat16, self.STAGES)
        sB0_staged = utils.sm100.make_smem_layout_b(tiled_mma0, tiler0, BFloat16, self.STAGES)
        sB1_staged = utils.sm100.make_smem_layout_b(tiled_mma1, tiler1, BFloat16, self.STAGES)
        sA_one = cute.slice_(sA_staged, (None, None, None, 0))
        sB0_one = cute.slice_(sB0_staged, (None, None, None, 0))
        sB1_one = cute.slice_(sB1_staged, (None, None, None, 0))
        a_op = utils.sm100.cluster_shape_to_tma_atom_A((1, 1), tiled_mma_a1.thr_id)
        # Each CTA owns the TMA transactions for its local B tiles.
        b_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        tma_a, gA_tma = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mA, sA_one, tiler_a1, tiled_mma_a1, cl_a1.shape
        )
        tma_b0, gB0_tma = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB0, sB0_one, tiler0, tiled_mma0, cl_vmnk.shape
        )
        tma_b1, gB1_tma = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mB1, sB1_one, tiler1, tiled_mma1, cl_vmnk.shape
        )
        tx_a = cute.size_in_bytes(BFloat16, sA_one)
        tx_b = cute.size_in_bytes(BFloat16, sB0_one) + cute.size_in_bytes(BFloat16, sB1_one)
        num_cl = (num_rows + 255) // 256
        launch_cl = max_clusters if num_cl > max_clusters else num_cl
        self.kernel(
            tiled_mma_a1,
            tiled_mma0,
            tiled_mma1,
            tma_a,
            gA_tma,
            tma_b0,
            gB0_tma,
            tma_b1,
            gB1_tma,
            sA_staged,
            sB0_staged,
            sB1_staged,
            tx_a,
            tx_b,
            mma_inst_k,
            gs_ptr,
            bias_ptr,
            xq_ptr,
            xsf_ptr,
            xf8_ptr,
            xsf8_ptr,
            ids_ptr,
            weights_ptr,
            staged_ids_ptr,
            slot_table_ptr,
            count_hist_ptr,
            count_flag_ptr,
            count_bound_ptr,
            count_rows_ptr,
            count_rows_len,
            count_row_offset,
            unrouted_ptr,
            live_word_ptr,
            num_rows,
            bucket_rows,
            num_cl,
        ).launch(
            grid=[launch_cl * 2, 1, 1],
            block=[self.THREADS, 1, 1],
            cluster=(2, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma_a1: cute.TiledMma,
        tiled_mma0: cute.TiledMma,
        tiled_mma1: cute.TiledMma,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_b0: cute.CopyAtom,
        mB0: cute.Tensor,
        tma_b1: cute.CopyAtom,
        mB1: cute.Tensor,
        sA_staged: cute.ComposedLayout,
        sB0_staged: cute.ComposedLayout,
        sB1_staged: cute.ComposedLayout,
        tx_a: cutlass.Constexpr,
        tx_b: cutlass.Constexpr,
        mma_inst_k: cutlass.Constexpr,
        gs_ptr: Int64,
        bias_ptr: Int64,
        xq_ptr: Int64,
        xsf_ptr: Int64,
        xf8_ptr: Int64,
        xsf8_ptr: Int64,
        ids_ptr: Int64,
        weights_ptr: Int64,
        staged_ids_ptr: Int64,
        slot_table_ptr: Int64,
        count_hist_ptr: Int64,
        count_flag_ptr: Int64,
        count_bound_ptr: Int64,
        count_rows_ptr: Int64,
        count_rows_len: Int32,
        count_row_offset: Int32,
        unrouted_ptr: Int64,
        live_word_ptr: Int64,
        num_rows: Int32,
        bucket_rows: Int32,
        num_cl: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tidx & Int32(31)
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        is_leader = cta_rank == Int32(0)
        STAGES: cutlass.Constexpr = self.STAGES
        K_TILES: cutlass.Constexpr = self.k_tiles

        if warp == 16:
            cpasync.prefetch_descriptor(tma_a)
            cpasync.prefetch_descriptor(tma_b0)
            cpasync.prefetch_descriptor(tma_b1)

        @cute.struct
        class SharedStorage:
            full_a_mbar: cute.struct.MemRange[cutlass.Int64, STAGES]
            full_b_local_mbar: cute.struct.MemRange[cutlass.Int64, STAGES]
            peer_b_ready: cute.struct.MemRange[cutlass.Int64, STAGES]
            mma_empty: cute.struct.MemRange[cutlass.Int64, STAGES]
            quant_empty: cute.struct.MemRange[cutlass.Int64, STAGES]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_dealloc_mbar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding_buf: cutlass.Int32
            bias_s: cute.struct.MemRange[cutlass.Float32, 384]

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = smem.allocate_tensor(
            BFloat16, sA_staged.outer, byte_alignment=1024, swizzle=sA_staged.inner
        )
        sB0 = smem.allocate_tensor(
            BFloat16, sB0_staged.outer, byte_alignment=1024, swizzle=sB0_staged.inner
        )
        sB1 = smem.allocate_tensor(
            BFloat16, sB1_staged.outer, byte_alignment=1024, swizzle=sB1_staged.inner
        )

        full_a_mbar = storage.full_a_mbar.data_ptr()
        full_b_local_mbar = storage.full_b_local_mbar.data_ptr()
        peer_b_ready = storage.peer_b_ready.data_ptr()
        mma_empty = storage.mma_empty.data_ptr()
        quant_empty = storage.quant_empty.data_ptr()
        acc_mbar = storage.acc_mbar.data_ptr()
        tmem_dealloc_mbar = storage.tmem_dealloc_mbar.data_ptr()
        bias_s = storage.bias_s.get_tensor(cute.make_layout(384))

        if warp == 16:
            with cute.arch.elect_one():
                for st in cutlass.range_constexpr(STAGES):
                    cute.arch.mbarrier_init(full_a_mbar + st, 1)
                    cute.arch.mbarrier_init(full_b_local_mbar + st, 1)
                    cute.arch.mbarrier_init(peer_b_ready + st, 1)
                    cute.arch.mbarrier_init(mma_empty + st, 1)
                    cute.arch.mbarrier_init(quant_empty + st, self.Q_THREADS)
                cute.arch.mbarrier_init(acc_mbar, 1)
                cute.arch.mbarrier_init(tmem_dealloc_mbar, 1)
            cute.arch.mbarrier_init_fence()
        if tidx < Int32(384):
            bias_s[tidx] = _ld_global_nc_f32(bias_ptr + Int64(tidx) * Int64(4))
        live_n = num_rows
        if const_expr(self.has_drop_rows):
            word = _ld_global_nc_i32(live_word_ptr)
            real = word & Int32(0xFFFF)
            requests = (word >> Int32(16)) & Int32(0xFFFF)
            divisor = cutlass.max(requests, Int32(1))
            live_n = cutlass.select_(
                num_rows % divisor == Int32(0),
                num_rows // divisor * real,
                num_rows,
            )
            live_n = cutlass.select_(real < requests, live_n, num_rows)
            live_n = cutlass.select_(requests == Int32(0), Int32(0), live_n)
        if warp == 17:
            cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding_buf, is_two_cta=True)
        cute.arch.sync_threads()
        _cluster_arrive()
        _cluster_wait()

        gA = cute.local_tile(
            mA, cute.slice_((128, 256, self.BK), (None, 0, None)), (None, None, None)
        )
        gB0 = cute.local_tile(
            mB0, cute.slice_((256, 256, self.BK), (0, None, None)), (None, None, None)
        )
        gB1 = cute.local_tile(
            mB1, cute.slice_((256, 128, self.BK), (0, None, None)), (None, None, None)
        )
        thr_mma_a1 = tiled_mma_a1.get_slice(0)
        thr_mma0 = tiled_mma0.get_slice(cta_rank)
        thr_mma1 = tiled_mma1.get_slice(cta_rank)
        tAsA, tAgA = cpasync.tma_partition(
            tma_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma_a1.partition_A(gA), 0, 3),
        )
        tBsB0, tBgB0 = cpasync.tma_partition(
            tma_b0,
            0,
            cute.make_layout(1),
            cute.group_modes(sB0, 0, 3),
            cute.group_modes(thr_mma0.partition_B(gB0), 0, 3),
        )
        tBsB1, tBgB1 = cpasync.tma_partition(
            tma_b1,
            0,
            cute.make_layout(1),
            cute.group_modes(sB1, 0, 3),
            cute.group_modes(thr_mma1.partition_B(gB1), 0, 3),
        )
        tBgB0_0 = tBgB0[(None, 0, None, 0)]
        tBgB1_0 = tBgB1[(None, 0, None, 0)]

        tmem_ptr0 = cute.arch.retrieve_tmem_ptr(Float32, 16, storage.tmem_holding_buf)
        tmem_ptr1 = tmem_ptr0 + 256
        tmem_base = _ld_shared(_smem_addr(storage.tmem_holding_buf.ptr))
        # Epilogue reuses the contiguous 200 KB (sA + sB0 + sB1) region for 192 KB of FP32 logits.
        epi_smem = _smem_addr(sA.iterator)
        taken = Int32(-(2**31))

        cl_tile = bidx >> Int32(1)
        cl_stride = gdim >> Int32(1)
        tile_iter = Int32(0)
        while cl_tile < num_cl:
            m_tile = cl_tile * Int32(2) + cta_rank

            tAgA_m = tAgA[(None, m_tile, None, 0)]
            if warp == 16:
                st = Int32(0)
                ph = Int32(0)
                for kt in cutlass.range(K_TILES, unroll=1):
                    # Always wait with parity ``ph ^ 1``: returns immediately on fresh barriers
                    # in tile 0 and drains the previous tile's final STAGES commits on later tiles.
                    cute.arch.mbarrier_wait(mma_empty + st, ph ^ Int32(1))
                    cute.arch.mbarrier_wait(quant_empty + st, ph ^ Int32(1))
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full_a_mbar + st, tx_a)
                        cute.arch.mbarrier_arrive_and_expect_tx(full_b_local_mbar + st, tx_b)
                    cute.copy(
                        tma_a,
                        tAgA_m[(None, kt)],
                        tAsA[(None, st)],
                        tma_bar_ptr=full_a_mbar + st,
                        cache_policy=Int64(_TMA_CACHE_EVICT_FIRST),
                    )
                    cute.copy(
                        tma_b0,
                        tBgB0_0[(None, kt)],
                        tBsB0[(None, st)],
                        tma_bar_ptr=full_b_local_mbar + st,
                        cache_policy=Int64(_TMA_CACHE_EVICT_LAST),
                    )
                    cute.copy(
                        tma_b1,
                        tBgB1_0[(None, kt)],
                        tBsB1[(None, st)],
                        tma_bar_ptr=full_b_local_mbar + st,
                        cache_policy=Int64(_TMA_CACHE_EVICT_LAST),
                    )
                    st = st + Int32(1)
                    if st == Int32(STAGES):
                        st = Int32(0)
                        ph = ph ^ Int32(1)

            elif warp == 17:
                if is_leader:
                    tCrA0 = tiled_mma0.make_fragment_A(sA)
                    tCrB0 = tiled_mma0.make_fragment_B(sB0)
                    tCrA1 = tiled_mma1.make_fragment_A(sA)
                    tCrB1 = tiled_mma1.make_fragment_B(sB1)
                    acc0 = cute.make_tensor(
                        tmem_ptr0,
                        tiled_mma0.make_fragment_C(tiled_mma0.partition_shape_C((256, 256))).layout,
                    )
                    acc1 = cute.make_tensor(
                        tmem_ptr1,
                        tiled_mma1.make_fragment_C(tiled_mma1.partition_shape_C((256, 128))).layout,
                    )
                    st = Int32(0)
                    ph = Int32(0)
                    tiled_mma0.set(tcgen05.Field.ACCUMULATE, False)
                    tiled_mma1.set(tcgen05.Field.ACCUMULATE, False)
                    for kt in cutlass.range(K_TILES, unroll=1):
                        cute.arch.mbarrier_wait(full_a_mbar + st, ph)
                        cute.arch.mbarrier_wait(full_b_local_mbar + st, ph)
                        # Only the peer's shared A/B tiles cross this barrier. Acquire them
                        # once after the successful cluster wait, before issuing the MMA.
                        while not prims.mbarrier_try_wait_parity(
                            peer_b_ready + st,
                            ph,
                            scope=prims.MBarrierScope.CLUSTER,
                            order=prims.MemOrder.RELAXED,
                        ):
                            pass
                        # The peer signals via the generic proxy. Order the async MMA
                        # reads after the handoff without fencing unrelated global stores.
                        prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
                        prims.fence_proxy_sync_restrict(prims.MemOrder.ACQUIRE)
                        _tcgen05_after_sync()
                        for kb in cutlass.range_constexpr(self.BK // mma_inst_k):
                            cute.gemm(
                                tiled_mma0,
                                acc0,
                                tCrA0[(None, None, kb, st)],
                                tCrB0[(None, None, kb, st)],
                                acc0,
                            )
                            cute.gemm(
                                tiled_mma1,
                                acc1,
                                tCrA1[(None, None, kb, st)],
                                tCrB1[(None, None, kb, st)],
                                acc1,
                            )
                            tiled_mma0.set(tcgen05.Field.ACCUMULATE, True)
                            tiled_mma1.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            _tcgen05_commit_2cta_mcast(_smem_addr(mma_empty + st), Int32(3))
                        st = st + Int32(1)
                        if st == Int32(STAGES):
                            st = Int32(0)
                            ph = ph ^ Int32(1)
                    with cute.arch.elect_one():
                        _tcgen05_commit_2cta_mcast(_smem_addr(acc_mbar), Int32(3))
                else:
                    st = Int32(0)
                    ph = Int32(0)
                    for kt in cutlass.range(K_TILES, unroll=1):
                        cute.arch.mbarrier_wait(full_a_mbar + st, ph)
                        cute.arch.mbarrier_wait(full_b_local_mbar + st, ph)
                        with cute.arch.elect_one():
                            # Pair a cluster-scope shared-memory release with the relaxed
                            # arrival. A full release also drains global stores every K tile.
                            prims.fence_sync_restrict(prims.MemOrder.RELEASE)
                            prims.fence_proxy_sync_restrict(prims.MemOrder.RELEASE)
                            cute.arch.mbarrier_arrive(
                                peer_b_ready + st, 0, relaxed=True, scope=nvvm.MemScopeKind.CLUSTER
                            )
                        st = st + Int32(1)
                        if st == Int32(STAGES):
                            st = Int32(0)
                            ph = ph ^ Int32(1)

            else:
                blk4 = tidx & Int32(3)
                quad = (tidx >> Int32(2)) & Int32(3)
                row_32 = tidx >> Int32(4)
                r_loc = (quad << Int32(5)) + row_32
                row = m_tile * Int32(128) + r_loc
                valid = row < num_rows
                tile_valid = (m_tile * Int32(128)) < num_rows
                c0 = blk4 * Int32(2)
                sw = r_loc & Int32(7)
                off_lo = ((c0 ^ sw) * Int32(16)) + r_loc * Int32(128)
                off_hi = (((c0 + Int32(1)) ^ sw) * Int32(16)) + r_loc * Int32(128)
                gs = _ld_f32(gs_ptr)
                r6 = _rcp_approx_f32(Float32(6.0))
                rg = _rcp_approx_f32(gs)
                sA_base = _smem_addr(sA.iterator)
                row_xq = xq_ptr + Int64(row) * Int64(self.hidden_size // 2) + Int64(blk4) * Int64(8)
                row_xsf = xsf_ptr + Int64(row) * Int64(self.hidden_size // 16)
                row_xf8 = xf8_ptr + Int64(row) * Int64(self.hidden_size) + Int64(blk4) * Int64(16)
                is_lane0 = blk4 == Int32(0)
                is_q0 = (lane & Int32(15)) == Int32(0)
                sf8_qbase = (
                    xsf8_ptr + Int64(m_tile) * Int64(self.k_atoms * 512) + Int64(row_32) * Int64(16)
                )
                nv4_sf_qbase = (
                    xsf8_ptr
                    + Int64(m_tile) * Int64(self.nv4_k_atoms * 512)
                    + Int64(row_32) * Int64(16)
                )

                st = Int32(0)
                ph = Int32(0)
                sf8_prev0 = Int32(0)
                sf8_prev1 = Int32(0)
                for ko in cutlass.range(self.k_tiles // 8, unroll=1):
                    sf_buf = [Int32(0)] * 8
                    for ki in cutlass.range_constexpr(8):
                        kt = ko * Int32(8) + Int32(ki)
                        cute.arch.mbarrier_wait(full_a_mbar + st, ph)
                        stage_base = sA_base + st * Int32(128 * 64 * 2)
                        w0 = Int32(0)
                        w1 = Int32(0)
                        w2 = Int32(0)
                        w3 = Int32(0)
                        w4 = Int32(0)
                        w5 = Int32(0)
                        w6 = Int32(0)
                        w7 = Int32(0)
                        if valid:
                            w0, w1, w2, w3 = _ld_shared_v4_b32(stage_base + off_lo)
                            w4, w5, w6, w7 = _ld_shared_v4_b32(stage_base + off_hi)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.mbarrier_arrive(quant_empty + st)
                        q0, q1, sf4, amax16 = _nvfp4_block_hoisted(
                            w0, w1, w2, w3, w4, w5, w6, w7, gs, r6, rg
                        )
                        sf4_1 = cute.arch.shuffle_sync_bfly(sf4, offset=1)
                        sf4_pair = sf4 | (sf4_1 << Int32(8))
                        sf4_hi = cute.arch.shuffle_sync_bfly(sf4_pair, offset=2)
                        sf4_quad = sf4_pair | (sf4_hi << Int32(16))
                        if const_expr(self.with_mxfp8):
                            partner_amax = cute.arch.shuffle_sync_bfly(amax16, offset=1)
                            amax32 = _fmax_f32_bits(amax16, partner_amax)
                            e0, e1, e2, e3, sf8 = _mxfp8_half16_sm103(
                                w0, w1, w2, w3, w4, w5, w6, w7, amax32
                            )
                            sf8_b2 = cute.arch.shuffle_sync_bfly(sf8, offset=2)
                            if valid:
                                _st_v2(row_xq + Int64(kt) * Int64(32), q0, q1)
                                _st_global_v4_b32(row_xf8 + Int64(kt) * Int64(64), e0, e1, e2, e3)
                            else:
                                sf4_quad = Int32(0)
                                sf8 = Int32(0)
                                sf8_b2 = Int32(0)
                            sf_buf[ki] = sf4_quad
                            if (ki & 1) == 0:
                                sf8_prev0 = sf8
                                sf8_prev1 = sf8_b2
                            else:
                                sf8_quad = (
                                    sf8_prev0
                                    | (sf8_prev1 << Int32(8))
                                    | (sf8 << Int32(16))
                                    | (sf8_b2 << Int32(24))
                                )
                                s8_q1 = cute.arch.shuffle_sync_bfly(sf8_quad, offset=4)
                                s8_q2 = cute.arch.shuffle_sync_bfly(sf8_quad, offset=8)
                                s8_q3 = cute.arch.shuffle_sync_bfly(sf8_quad, offset=12)
                                if is_q0 and tile_valid:
                                    _st_global_v4_b32(
                                        sf8_qbase + Int64(kt >> Int32(1)) * Int64(512),
                                        sf8_quad,
                                        s8_q1,
                                        s8_q2,
                                        s8_q3,
                                    )
                        elif const_expr(self.with_shared_nvfp4_sf):
                            if valid:
                                _st_v2(row_xq + Int64(kt) * Int64(32), q0, q1)
                            else:
                                sf4_quad = Int32(0)
                            sf_buf[ki] = sf4_quad
                            sh_q1 = cute.arch.shuffle_sync_bfly(sf4_quad, offset=4)
                            sh_q2 = cute.arch.shuffle_sync_bfly(sf4_quad, offset=8)
                            sh_q3 = cute.arch.shuffle_sync_bfly(sf4_quad, offset=12)
                            if is_q0 and tile_valid:
                                _st_global_v4_b32(
                                    nv4_sf_qbase + Int64(kt) * Int64(512),
                                    sf4_quad,
                                    sh_q1,
                                    sh_q2,
                                    sh_q3,
                                )
                        else:
                            if valid:
                                _st_v2(row_xq + Int64(kt) * Int64(32), q0, q1)
                            sf_buf[ki] = sf4_quad
                        st = st + Int32(1)
                        if st == Int32(STAGES):
                            st = Int32(0)
                            ph = ph ^ Int32(1)
                    if valid and is_lane0:
                        _st_global_v8_u32(
                            row_xsf + Int64(ko) * Int64(32),
                            sf_buf[0],
                            sf_buf[1],
                            sf_buf[2],
                            sf_buf[3],
                            sf_buf[4],
                            sf_buf[5],
                            sf_buf[6],
                            sf_buf[7],
                        )

            cute.arch.mbarrier_wait(acc_mbar, tile_iter & Int32(1))
            _tcgen05_after_sync()
            cute.arch.sync_threads()

            # Stage TMEM logits [128, 384] into XOR-swizzled shared memory in one pass.
            if warp < 4:
                taddr_row = tmem_base + ((warp * Int32(32)) << Int32(16))
                s_row_base = epi_smem + tidx * Int32(384 * 4)
                sw_r = tidx & Int32(7)
                for c in cutlass.range(12, unroll=1):
                    words = _tmem_ld32(taddr_row + c * Int32(32))
                    vbase = c * Int32(8)
                    for q in cutlass.range_constexpr(8):
                        _st_shared_v4_b32(
                            s_row_base + ((vbase + Int32(q)) ^ sw_r) * Int32(16),
                            words[q * 4],
                            words[q * 4 + 1],
                            words[q * 4 + 2],
                            words[q * 4 + 3],
                        )
                # Finish all TMEM reads before the next persistent tile reuses these columns.
                _tcgen05_before_sync()
            cute.arch.sync_threads()

            # All 16 compute warps route 8 rows each directly from shared memory.
            if warp < 16:
                b_reg = []
                for c in cutlass.range_constexpr(3):
                    hb_base_e = (Int32(c * 32) + lane) * Int32(4)
                    for j in cutlass.range_constexpr(4):
                        b_reg.append(bias_s[hb_base_e + Int32(j)])
                for ri in cutlass.range(8, unroll=1):
                    r_loc = warp + ri * Int32(16)
                    g_row = m_tile * Int32(128) + r_loc
                    if g_row < num_rows:
                        skip_row = cutlass.Boolean(False)
                        if const_expr(self.has_unrouted):
                            skip_row = _ld_global_nc_u8(unrouted_ptr + Int64(g_row)) != Int32(0)
                        if skip_row:
                            if lane < Int32(self.top_k):
                                off_el = Int64(g_row) * Int64(self.top_k) + Int64(lane)
                                _st_global_i32(ids_ptr + off_el * Int64(4), Int32(-1))
                                if const_expr(self.staged):
                                    if const_expr(self.staged_i64):
                                        _st_global_i64(
                                            staged_ids_ptr + off_el * Int64(8), Int64(-1)
                                        )
                                    else:
                                        _st_global_i32(
                                            staged_ids_ptr + off_el * Int64(4), Int32(-1)
                                        )
                                if const_expr(self.weights_bf16):
                                    _st_global_bf16(weights_ptr + off_el * Int64(2), Float32(0.0))
                                else:
                                    _st_global_f32(weights_ptr + off_el * Int64(4), Float32(0.0))
                        else:
                            s_row_base = epi_smem + r_loc * Int32(384 * 4)
                            sw_r = r_loc & Int32(7)
                            keys = []
                            nonzero = Int32(0)
                            for c in cutlass.range_constexpr(3):
                                vidx = Int32(c * 32) + lane
                                w0, w1, w2, w3 = _ld_shared_v4_b32(
                                    s_row_base + (vidx ^ sw_r) * Int32(16)
                                )
                                for j, wi in enumerate((w0, w1, w2, w3)):
                                    logit = Float32(llvm.bitcast(T.f32(), wi.ir_value()))
                                    if const_expr(self.has_count):
                                        if logit != Float32(0.0):
                                            nonzero = Int32(1)
                                    keys.append(_fast_key_softplus_approx(logit, b_reg[c * 4 + j]))

                            my_expert = Int32(0)
                            for k in cutlass.range_constexpr(self.top_k):
                                best = keys[0]
                                best_exp = lane << Int32(2)
                                for v in cutlass.range_constexpr(1, 12):
                                    ev = Int32((v // 4) * 128 + (v % 4)) + (lane << Int32(2))
                                    if keys[v] > best:
                                        best = keys[v]
                                        best_exp = ev
                                top = cute.arch.warp_redux_sync(best, "max")
                                rem = Int32(0)
                                if best == top:
                                    rem = Int32(384) - best_exp
                                win_exp = Int32(384) - cute.arch.warp_redux_sync(rem, "max")
                                if lane == Int32(k):
                                    my_expert = win_exp
                                if const_expr(k < self.top_k - 1):
                                    for v in cutlass.range_constexpr(12):
                                        ev = Int32((v // 4) * 128 + (v % 4)) + (lane << Int32(2))
                                        if ev == win_exp:
                                            keys[v] = taken

                            my_score = Float32(0.0)
                            if lane < Int32(self.top_k):
                                w_vidx = my_expert >> Int32(2)
                                w_el = my_expert & Int32(3)
                                w_bits = _ld_shared(
                                    s_row_base + ((w_vidx ^ sw_r) * Int32(16)) + w_el * Int32(4)
                                )
                                my_score = _fast_sqrt_softplus(
                                    Float32(llvm.bitcast(T.f32(), w_bits.ir_value()))
                                )

                            total = my_score
                            for offset in (16, 8, 4, 2, 1):
                                total = _add_rn_f32(
                                    total, cute.arch.shuffle_sync_bfly(total, offset=offset)
                                )

                            counted = Int32(0)
                            if const_expr(self.has_count):
                                counted = cute.arch.warp_redux_sync(nonzero, "max")
                                if _ld_global_nc_i32(count_flag_ptr) == Int32(0):
                                    counted = Int32(0)
                                g_idx = g_row + count_row_offset
                                bound = _ld_global_nc_i32(count_bound_ptr)
                                if bound >= Int32(0):
                                    if g_idx >= bound:
                                        counted = Int32(0)
                                if const_expr(self.has_count_mask):
                                    if g_idx >= Int32(0) and g_idx < count_rows_len:
                                        if _ld_global_nc_i8(count_rows_ptr + Int64(g_idx)) == Int32(
                                            0
                                        ):
                                            counted = Int32(0)
                                    else:
                                        counted = Int32(0)

                            if lane < Int32(self.top_k):
                                off_el = Int64(g_row) * Int64(self.top_k) + Int64(lane)
                                _st_global_i32(ids_ptr + off_el * Int64(4), my_expert)
                                if const_expr(self.has_count):
                                    if counted != Int32(0):
                                        _atomic_add_global_i32(
                                            count_hist_ptr + Int64(my_expert) * Int64(4), Int32(1)
                                        )
                                drop_row = Int32(0)
                                if const_expr(self.has_drop_rows):
                                    if g_row >= live_n:
                                        drop_row = Int32(1)
                                if const_expr(self.staged):
                                    bucket_id = my_expert
                                    if const_expr(self.replicas):
                                        meta = _ld_global_nc_i32(
                                            slot_table_ptr + Int64(my_expert) * Int64(4)
                                        )
                                        copies = meta >> Int32(16)
                                        hashed = (Int64(g_row) * Int64(0x9E3779B1)) & Int64(
                                            0xFFFFFFFF
                                        )
                                        copy = Int32((hashed >> Int64(16)) % Int64(copies))
                                        bucket_id = _ld_global_nc_i32(
                                            slot_table_ptr
                                            + Int64(
                                                self.num_experts + (meta & Int32(0xFFFF)) + copy
                                            )
                                            * Int64(4)
                                        )
                                    elif const_expr(self.remap):
                                        bucket_id = _ld_global_nc_i32(
                                            slot_table_ptr + Int64(my_expert) * Int64(4)
                                        )
                                    if const_expr(self.has_drop_rows):
                                        if drop_row != Int32(0):
                                            bucket_id = Int32(-1)
                                    if const_expr(self.staged_i64):
                                        _st_global_i64(
                                            staged_ids_ptr + off_el * Int64(8), Int64(bucket_id)
                                        )
                                    else:
                                        _st_global_i32(
                                            staged_ids_ptr + off_el * Int64(4), bucket_id
                                        )
                                wt = cute.math.div(
                                    my_score,
                                    _add_rn_f32(total, Float32(1e-20)),
                                    rounding=cute.math.RoundingMode.NEAREST_EVEN,
                                )
                                wt = _mul_rn_f32(wt, Float32(self.routed_scaling_factor))
                                if const_expr(self.has_drop_rows):
                                    if drop_row != Int32(0):
                                        wt = Float32(0.0)
                                if const_expr(self.weights_bf16):
                                    _st_global_bf16(weights_ptr + off_el * Int64(2), wt)
                                else:
                                    _st_global_f32(weights_ptr + off_el * Int64(4), wt)
                    elif const_expr(self.staged):
                        if g_row < bucket_rows and lane < Int32(self.top_k):
                            off_el = Int64(g_row) * Int64(self.top_k) + Int64(lane)
                            if const_expr(self.staged_i64):
                                _st_global_i64(staged_ids_ptr + off_el * Int64(8), Int64(-1))
                            else:
                                _st_global_i32(staged_ids_ptr + off_el * Int64(4), Int32(-1))
                            if const_expr(self.weights_bf16):
                                _st_global_bf16(weights_ptr + off_el * Int64(2), Float32(0.0))
                            else:
                                _st_global_f32(weights_ptr + off_el * Int64(4), Float32(0.0))
            # Make epilogue generic SMEM accesses visible to async TMA before reusing the ring,
            # and sync across the 2-CTA cluster before the next tile starts writing TMEM/SMEM.
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            cl_tile = cl_tile + cl_stride
            tile_iter = tile_iter + Int32(1)
            if cl_tile < num_cl:
                _cluster_arrive()
                _cluster_wait()

        # Producer tail: drain final-tile mma_empty/quant_empty commits before exit.
        if warp == 16 and tile_iter > Int32(0):
            for st in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_wait(mma_empty + st, Int32(1))
                cute.arch.mbarrier_wait(quant_empty + st, Int32(1))

        if warp == 17:
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(
                    tmem_dealloc_mbar, cta_rank ^ Int32(1), scope=nvvm.MemScopeKind.CLUSTER
                )
            while not prims.mbarrier_try_wait_parity(
                tmem_dealloc_mbar,
                0,
                scope=prims.MBarrierScope.CLUSTER,
                order=prims.MemOrder.ACQUIRE,
            ):
                pass
            cute.arch.dealloc_tmem(tmem_ptr0, self.tmem_cols, is_two_cta=True)
        # Both CTAs remain resident until their peer has completed the 2-CTA TMEM deallocation.
        cute.arch.sync_threads()
        _cluster_arrive()
        _cluster_wait()


DSv4FusedRouterGemmQuantRouteV4Kernel.kernel.set_name_prefix(
    DSv4FusedRouterGemmQuantRouteV4Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


_V4_COMPILED_CACHE: dict[tuple, object] = {}
_BASE_CLUSTERS_CACHE: dict[int, int] = {}
_MAX_CLUSTERS_CACHE: dict[tuple[int, int], int] = {}


@functools.lru_cache(maxsize=None)
def _device_sm_version(device_index: int) -> int:
    prop = torch.cuda.get_device_properties(device_index)
    return prop.major * 10 + prop.minor


def _sm_version(device: Optional[torch.device] = None) -> int:
    if not torch.cuda.is_available():
        return -1
    if device is None:
        device_index = torch.cuda.current_device()
    elif device.type != "cuda":
        return -1
    else:
        device_index = device.index if device.index is not None else torch.cuda.current_device()
    return _device_sm_version(device_index)


def _is_stream_capturing(device: Optional[torch.device] = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is None:
        return torch.cuda.is_current_stream_capturing()
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _max_clusters_for_device(device: Optional[torch.device] = None) -> int:
    """Return resident 2-CTA cluster count on ``device``, honoring ``sm_reserve()``.

    Returns ``0`` on a cache miss during CUDA graph capture (avoiding probe-kernel loads inside
    capture) or when the hardware occupancy query reports no resident 2-CTA clusters.
    """
    if not torch.cuda.is_available():
        return 0
    if device is None:
        device_index = torch.cuda.current_device()
        dev = torch.device("cuda", device_index)
    elif device.type != "cuda":
        return 0
    else:
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        dev = device
    reserve = int(sm_reserve())
    base = _BASE_CLUSTERS_CACHE.get(device_index)
    if base is not None:
        queried = reserved_max_active_clusters(base, 2, reserve)
        return min(_MAX_SINGLE_WAVE_CLUSTERS, queried) if queried > 0 else 0
    key = (device_index, reserve)
    cached = _MAX_CLUSTERS_CACHE.get(key)
    if cached is not None:
        return cached
    if _is_stream_capturing(dev):
        return 0
    with torch.cuda.device(dev):
        torch.cuda.current_stream(dev)
        queried = int(utils.HardwareInfo(device_id=device_index).get_max_active_clusters(2))
    if reserve == 0:
        _BASE_CLUSTERS_CACHE[device_index] = queried
    val = min(_MAX_SINGLE_WAVE_CLUSTERS, queried) if queried > 0 else 0
    _MAX_CLUSTERS_CACHE[key] = val
    return val


def supports_fused_router_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    min_rows: int = FUSED_ROUTER_MIN_ROWS,
) -> bool:
    """Return True if the SM103 2-CTA fused router+quant kernel supports ``(x, weight)``.

    Args:
        x: Contiguous BF16 CUDA activation tensor of shape ``[M, 5120]``, 16-byte aligned.
        weight: Contiguous BF16 CUDA router weight tensor of shape ``[384, 5120]``, 16-byte aligned.
        min_rows: Minimum row count ``M`` required to fuse (default ``FUSED_ROUTER_MIN_ROWS``).
    """
    if not (x.is_cuda and weight.is_cuda and weight.device == x.device):
        return False
    if _sm_version(x.device) != 103:
        return False
    if x.ndim != 2 or weight.ndim != 2:
        return False
    m, k = x.shape
    return (
        m >= max(1, min_rows)
        and k == FUSED_ROUTER_HIDDEN_SIZE
        and weight.shape == (FUSED_ROUTER_NUM_EXPERTS, FUSED_ROUTER_HIDDEN_SIZE)
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and smem_optin_bytes(x.device) >= _REQUIRED_SMEM_BYTES
    )


def _get_v4_compiled(
    hidden_size: int,
    num_experts: int,
    top_k: int,
    routed_scaling_factor: float,
    with_mxfp8: bool,
    with_shared_nvfp4_sf: bool,
    weights_bf16: bool,
    staged: bool,
    staged_i64: bool,
    remap: bool,
    replicas: bool,
    has_count: bool,
    has_count_mask: bool,
    has_unrouted: bool,
    has_drop_rows: bool,
    *,
    device: Optional[torch.device] = None,
) -> Optional[object]:
    key = (
        hidden_size,
        num_experts,
        top_k,
        routed_scaling_factor,
        with_mxfp8,
        with_shared_nvfp4_sf,
        weights_bf16,
        staged,
        staged_i64,
        remap,
        replicas,
        has_count,
        has_count_mask,
        has_unrouted,
        has_drop_rows,
    )
    fn = _V4_COMPILED_CACHE.get(key)
    if fn is None:
        if _is_stream_capturing(device):
            return None
        kern = DSv4FusedRouterGemmQuantRouteV4Kernel(
            hidden_size=hidden_size,
            num_experts=num_experts,
            top_k=top_k,
            routed_scaling_factor=routed_scaling_factor,
            with_mxfp8=with_mxfp8,
            with_shared_nvfp4_sf=with_shared_nvfp4_sf,
            weights_bf16=weights_bf16,
            staged=staged,
            staged_i64=staged_i64,
            remap=remap,
            replicas=replicas,
            has_count=has_count,
            has_count_mask=has_count_mask,
            has_unrouted=has_unrouted,
            has_drop_rows=has_drop_rows,
        )
        fp = cute.runtime.make_ptr(BFloat16, 0, cute.AddressSpace.gmem, assumed_align=16)
        fn = cute.compile(
            kern,
            fp,
            fp,
            fp,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int32(0),
            Int32(0),
            Int64(0),
            Int64(0),
            Int32(256),
            Int32(256),
            Int32(74),
            cuda.CUstream(0),
        )
        _V4_COMPILED_CACHE[key] = fn
        logger.debug(
            "Compiled DSv4FusedRouterGemmQuantRouteV4Kernel "
            "(K=%d, E=%d, top_k=%d, mxfp8=%s, shared_nvfp4_sf=%s, staged=%s, "
            "remap=%s, replicas=%s, count=%s, unrouted=%s, pdl=False)",
            hidden_size,
            num_experts,
            top_k,
            with_mxfp8,
            with_shared_nvfp4_sf,
            staged,
            remap,
            replicas,
            has_count,
            has_unrouted,
        )
    return fn


def prewarm(
    *,
    top_k: int = 6,
    routed_scaling_factor: float = 1.5,
    with_mxfp8: bool = False,
    with_shared_nvfp4_sf: bool = False,
    weights_bf16: bool = False,
    staged: bool = False,
    staged_i64: bool = False,
    remap: bool = False,
    replicas: bool = False,
    has_count: bool = False,
    has_count_mask: bool = False,
    has_unrouted: bool = False,
    has_drop_rows: bool = False,
    use_pdl: bool = True,
    device: Optional[torch.device] = None,
) -> bool:
    """Compile and cache SM103 V4 before capture. V4 launches serially regardless of use_pdl."""
    if _sm_version(device) != 103 or _is_stream_capturing(device):
        return False
    if _max_clusters_for_device(device) <= 0:
        return False
    return (
        _get_v4_compiled(
            FUSED_ROUTER_HIDDEN_SIZE,
            FUSED_ROUTER_NUM_EXPERTS,
            top_k,
            float(routed_scaling_factor),
            with_mxfp8,
            with_shared_nvfp4_sf,
            weights_bf16,
            staged,
            staged_i64,
            remap,
            replicas,
            has_count,
            has_count_mask,
            has_unrouted,
            has_drop_rows,
            device=device,
        )
        is not None
    )


def fused_router_gemm_quant_route(
    x: torch.Tensor,
    weight: torch.Tensor,
    selection_bias: torch.Tensor,
    global_scale: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    ids: torch.Tensor,
    weights: torch.Tensor,
    x_fp4_u8: torch.Tensor,
    x_sf: torch.Tensor,
    x_fp8_u8: Optional[torch.Tensor] = None,
    x_sf8: Optional[torch.Tensor] = None,
    staged_ids: Optional[torch.Tensor] = None,
    slot_of_expert: Optional[torch.Tensor] = None,
    replicas: bool = False,
    count_hist: Optional[torch.Tensor] = None,
    count_flag: Optional[torch.Tensor] = None,
    count_bound: Optional[torch.Tensor] = None,
    count_rows: Optional[torch.Tensor] = None,
    count_row_offset: int = 0,
    unrouted_u8: Optional[torch.Tensor] = None,
    use_pdl: bool = True,
    shared_nvfp4_sf: Optional[torch.Tensor] = None,
    live_row_word: Optional[torch.Tensor] = None,
    *,
    min_rows: int = FUSED_ROUTER_MIN_ROWS,
) -> bool:
    """Run 1-kernel fused router GEMM, top-k routing, and NVFP4 (+MXFP8) quantization on SM103.

    Args:
        x: Contiguous BF16 CUDA input ``[M, 5120]`` (16B aligned).
        weight: Contiguous BF16 CUDA router weights ``[384, 5120]`` (16B aligned).
        selection_bias: Contiguous FP32 CUDA bias ``[384]``.
        global_scale: Contiguous FP32 CUDA NVFP4 global scale (``numel >= 1``).
        top_k: Number of selected experts per token (``1 <= top_k <= 32``).
        routed_scaling_factor: Multiplier applied to normalized top-k weights.
        ids: Contiguous int32 CUDA output ``[M, top_k]``.
        weights: Contiguous FP32 or BF16 CUDA output ``[>= M, top_k]`` (bucket rows when staged).
        x_fp4_u8: Contiguous 1B-element CUDA output ``[M, 2560]`` (8B aligned).
        x_sf: Contiguous 1B-element CUDA NVFP4 scales ``[M, 320]`` (32B aligned).
        x_fp8_u8: Optional contiguous 1B-element CUDA MXFP8 output ``[M, 5120]`` (16B aligned).
        x_sf8: Optional contiguous 1B-element CUDA 128x4 swizzled MXFP8 scales (16B aligned).
        staged_ids: Optional contiguous int32/int64 CUDA bucket IDs ``[>= M, top_k]``.
        slot_of_expert: Optional int32 CUDA remap table ``[384]`` or replica table ``[> 384]``.
        replicas: Whether ``slot_of_expert`` uses replica-copy table layout.
        count_hist: Optional contiguous int32 CUDA warmup histogram ``[384]``.
        count_flag: Optional contiguous int32 CUDA count enable flag (``numel >= 1``).
        count_bound: Optional contiguous int32 CUDA exclusive row bound (``numel >= 1``).
        count_rows: Optional contiguous 1D int8 CUDA per-row count mask.
        count_row_offset: Non-negative starting global row index for warmup counting.
        unrouted_u8: Optional contiguous 1B-element CUDA mask (``numel >= M``) zeroing rows.
        use_pdl: Accepted for compatibility. V4 uses stream ordering for successive 2-CTA grids.
        shared_nvfp4_sf: Optional 1B-element CUDA 128x4 swizzled NVFP4 scales (mutually exclusive
            with MXFP8 outputs).
        live_row_word: Optional 1-element int32 CUDA live-row word (``moe/live_rows.py``, requires
            ``staged_ids``); padding-request rows past live rows get staged id ``-1`` and weight
            ``0.0`` while returned ``ids`` keep their picks.
        min_rows: Minimum ``M`` threshold to launch the fused kernel.

    Returns:
        ``True`` if launched; ``False`` (fail-closed, outputs untouched) for unsupported devices,
        shapes, alignments, occupancy-query misses during capture, or uncompiled specializations
        during capture.

    Raises:
        ValueError: On contradictory optional argument combinations.
    """
    if (x_fp8_u8 is not None or x_sf8 is not None) and shared_nvfp4_sf is not None:
        raise ValueError("shared_nvfp4_sf cannot be combined with MXFP8 outputs (x_fp8_u8 / x_sf8)")
    if (slot_of_expert is not None or replicas) and staged_ids is None:
        raise ValueError("slot_of_expert / replicas requires staged_ids")
    if live_row_word is not None and staged_ids is None:
        raise ValueError("live_row_word requires staged_ids")
    if (
        count_flag is not None or count_bound is not None or count_rows is not None
    ) and count_hist is None:
        raise ValueError("count_flag / count_bound / count_rows requires count_hist")
    if not supports_fused_router_quant(x, weight, min_rows=min_rows):
        return False
    dev = x.device
    m, k = x.shape
    e = weight.shape[0]
    if (
        not 0 < top_k <= FUSED_ROUTER_MAX_TOP_K
        or selection_bias.device != dev
        or selection_bias.shape != (e,)
        or selection_bias.dtype != torch.float32
        or not selection_bias.is_contiguous()
        or global_scale.device != dev
        or global_scale.dtype != torch.float32
        or global_scale.numel() < 1
        or not global_scale.is_contiguous()
        or ids.device != dev
        or ids.shape != (m, top_k)
        or ids.dtype != torch.int32
        or not ids.is_contiguous()
        or weights.device != dev
        or weights.dtype not in (torch.float32, torch.bfloat16)
        or weights.ndim != 2
        or weights.shape[1] != top_k
        or not weights.is_contiguous()
        or x_fp4_u8.device != dev
        or x_fp4_u8.element_size() != 1
        or x_fp4_u8.shape != (m, k // 2)
        or not x_fp4_u8.is_contiguous()
        or x_fp4_u8.data_ptr() % 8 != 0
        or x_sf.device != dev
        or x_sf.element_size() != 1
        or x_sf.shape != (m, k // 16)
        or not x_sf.is_contiguous()
        or x_sf.data_ptr() % 32 != 0
    ):
        return False
    if (x_fp8_u8 is None) != (x_sf8 is None):
        return False
    with_mxfp8 = x_fp8_u8 is not None and x_sf8 is not None
    with_sh_nv4 = (not with_mxfp8) and shared_nvfp4_sf is not None
    if with_mxfp8 and (
        x_fp8_u8.device != dev
        or x_fp8_u8.element_size() != 1
        or x_fp8_u8.shape != (m, k)
        or not x_fp8_u8.is_contiguous()
        or x_fp8_u8.data_ptr() % 16 != 0
        or x_sf8.device != dev
        or x_sf8.element_size() != 1
        or not x_sf8.is_contiguous()
        or x_sf8.data_ptr() % 16 != 0
        or x_sf8.numel() < ((m + 127) // 128) * 128 * (k // 32)
    ):
        return False
    if with_sh_nv4 and (
        shared_nvfp4_sf.device != dev
        or shared_nvfp4_sf.element_size() != 1
        or not shared_nvfp4_sf.is_contiguous()
        or shared_nvfp4_sf.data_ptr() % 16 != 0
        or shared_nvfp4_sf.numel() < ((m + 127) // 128) * 128 * (k // 16)
    ):
        return False
    staged = staged_ids is not None
    if staged:
        if (
            staged_ids.device != dev
            or staged_ids.dtype not in (torch.int32, torch.int64)
            or staged_ids.ndim != 2
            or staged_ids.shape[0] < m
            or staged_ids.shape[1] != top_k
            or not staged_ids.is_contiguous()
            or weights.shape[0] < staged_ids.shape[0]
        ):
            return False
    elif weights.shape[0] < m:
        return False
    staged_i64 = staged and (staged_ids.dtype == torch.int64)
    remap = slot_of_expert is not None
    if replicas and not remap:
        return False
    if remap and (
        slot_of_expert.device != dev
        or slot_of_expert.dtype != torch.int32
        or not slot_of_expert.is_contiguous()
        or (
            slot_of_expert.ndim != 1 or slot_of_expert.numel() <= e
            if replicas
            else slot_of_expert.shape != (e,)
        )
    ):
        return False
    has_count = count_hist is not None
    if has_count and (
        count_flag is None
        or count_bound is None
        or count_row_offset < 0
        or count_row_offset + m > 0x7FFFFFFF
        or count_hist.device != dev
        or count_hist.shape != (e,)
        or count_hist.dtype != torch.int32
        or not count_hist.is_contiguous()
        or count_flag.device != dev
        or count_flag.dtype != torch.int32
        or count_flag.numel() < 1
        or not count_flag.is_contiguous()
        or count_bound.device != dev
        or count_bound.dtype != torch.int32
        or count_bound.numel() < 1
        or not count_bound.is_contiguous()
    ):
        return False
    has_count_mask = has_count and (count_rows is not None)
    if has_count_mask and (
        count_rows.device != dev
        or count_rows.ndim != 1
        or count_rows.dtype != torch.int8
        or not count_rows.is_contiguous()
    ):
        return False
    has_unrouted = unrouted_u8 is not None
    if has_unrouted and (
        unrouted_u8.device != dev
        or unrouted_u8.element_size() != 1
        or unrouted_u8.numel() < m
        or not unrouted_u8.is_contiguous()
    ):
        return False
    has_drop_rows = staged and (live_row_word is not None)
    if has_drop_rows and (
        live_row_word.device != dev
        or live_row_word.dtype != torch.int32
        or live_row_word.numel() != 1
        or not live_row_word.is_contiguous()
    ):
        return False
    max_clusters = _max_clusters_for_device(dev)
    if max_clusters <= 0:
        return False
    weights_bf16 = weights.dtype == torch.bfloat16
    fn = _get_v4_compiled(
        k,
        e,
        top_k,
        float(routed_scaling_factor),
        with_mxfp8,
        with_sh_nv4,
        weights_bf16,
        staged,
        staged_i64,
        remap,
        bool(replicas),
        has_count,
        has_count_mask,
        has_unrouted,
        has_drop_rows,
        device=dev,
    )
    if fn is None:
        return False
    bucket_rows = int(staged_ids.shape[0]) if staged else m
    fn(
        gmem_ptr(x, BFloat16, 16),
        gmem_ptr(weight[:256], BFloat16, 16),
        gmem_ptr(weight[256:], BFloat16, 16),
        Int64(global_scale.data_ptr()),
        Int64(selection_bias.data_ptr()),
        Int64(x_fp4_u8.data_ptr()),
        Int64(x_sf.data_ptr()),
        Int64(0 if not with_mxfp8 else x_fp8_u8.data_ptr()),
        Int64(
            x_sf8.data_ptr() if with_mxfp8 else (shared_nvfp4_sf.data_ptr() if with_sh_nv4 else 0)
        ),
        Int64(ids.data_ptr()),
        Int64(weights.data_ptr()),
        Int64(0 if not staged else staged_ids.data_ptr()),
        Int64(0 if not remap else slot_of_expert.data_ptr()),
        Int64(0 if not has_count else count_hist.data_ptr()),
        Int64(0 if not has_count else count_flag.data_ptr()),
        Int64(0 if not has_count else count_bound.data_ptr()),
        Int64(0 if not has_count_mask else count_rows.data_ptr()),
        Int32(0 if not has_count_mask else int(count_rows.shape[0])),
        Int32(int(count_row_offset)),
        Int64(0 if not has_unrouted else unrouted_u8.data_ptr()),
        Int64(0 if not has_drop_rows else live_row_word.data_ptr()),
        Int32(m),
        Int32(bucket_rows),
        Int32(max_clusters),
        cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )
    if staged:
        covered = ((m + 255) // 256) * 256
        if bucket_rows > covered:
            staged_ids[covered:bucket_rows].fill_(-1)
            weights[covered:bucket_rows].zero_()
    return True
