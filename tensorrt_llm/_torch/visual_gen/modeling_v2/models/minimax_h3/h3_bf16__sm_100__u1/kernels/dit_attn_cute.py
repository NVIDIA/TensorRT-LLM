# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blackwell SM100/SM103 CuTe-DSL 2-CTA BF16 dense self-attention kernel for MiniMax-H3.

Supports:
  - Optional precomputed ``(2, H)`` float32 max squared Q/K head norms with a 1-CTA
    ``h3_dit_attn_certify_precomp_rt_cute`` head certifier and configurable faithfully-rounded
    (< 1.0 ULP) degree-6 FFMA2 exp2f chunks (``poly_chunks in {0, 1, 2, 3, 4}``) plus packed f32x2
    ``chunk16`` native exp2.
  - Per-head 64-bit online-softmax bitmask dispatch via single-launch
    ``h3_dit_attn_cute_head_mask_rt_kernel`` and fixed-anchor Pass-1 via
    ``h3_dit_attn_cute_rt_kernel`` / ``h3_dit_attn_cute_kernel``.
  - Guarded persistent 2-CTA online-softmax Pass-2 recovery via
    ``h3_dit_attn_cute_pass2_kernel``.
  - Reusable grow-only workspace caching via ``H3DitAttnCuteCache`` and
    ``h3_dit_attn_cute_cleanup()``.
"""

import math
import operator
import weakref
from typing import Protocol

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def _no_grad():
    if torch is not None:
        return torch.no_grad()
    return lambda fn: fn


_SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))

try:
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
except ImportError:
    try:
        import cutlass.cute  # noqa: F401

        IS_CUTLASS_DSL_AVAILABLE = True
    except ImportError:
        IS_CUTLASS_DSL_AVAILABLE = False


def cute_dsl_target_matches(capability: tuple[int, int]) -> bool:
    return IS_CUTLASS_DSL_AVAILABLE and capability in _SUPPORTED_CAPABILITIES


M = 128
N = 128
D = 128
KV_STAGES = 4
_VALID_KV_STAGES = (3, 4, 5)
# Packed f32x2 native-exp modes (Constexpr int codes for CuTe-DSL specialization).
_PACKED_OFF = 0
_PACKED_PIPE4 = 1
_PACKED_CHUNK16 = 2
# L2 eviction-priority cache policies for TMA (createpolicy encodings, fraction 1.0).
L2_EVICT_FIRST = 0x12F0000000000000
L2_EVICT_LAST = 0x14F0000000000000
_L2_OFF = 0
_L2_QO_FIRST = 1
_L2_ALL = 2
# Denominator safety bounds for fixed-anchor Pass-1 (Constexpr int codes).
# Legacy PR #24441 (0): [1e-20, 1e20] (~132.9 bits).
# Wide exact-safe  (1): [1e-27, 1e28] (~182.7 bits; peak P_j >= 2^-105.7 >> 2^-126 BF16 min-normal
#   and <= 1e28 << 3.39e38 BF16 max, with finite_output still catching any V-scale overflow).
# Ultra exact-safe (2): [1e-32, 1e33] (~215.9 bits; even uniform row at S=65536 has P_j >= 2^-122.3
#   >> 2^-126 BF16 min-normal and peak P_j <= 1e33 << 3.39e38 BF16 max; finite_output guards V-scale).
_SAFE_BOUNDS_LEGACY = 0
_SAFE_BOUNDS_WIDE = 1
_SAFE_BOUNDS_ULTRA = 2
_SAFE_TOTAL_MIN_LEGACY = 1e-20
_SAFE_TOTAL_MAX_LEGACY = 1e20
_SAFE_TOTAL_MIN_WIDE = 1e-27
_SAFE_TOTAL_MAX_WIDE = 1e28
_SAFE_TOTAL_MIN_ULTRA = 1e-32
_SAFE_TOTAL_MAX_ULTRA = 1e33
DEFAULT_ONLINE_RESCALE_THRESHOLD = 48.0
ROW_THREADS = 128
CLUSTER = (2, 1, 1)
PAIR_M = M * 2
CLUSTER_M = PAIR_M * 2
BLOCK_THREADS = 384
SCALE = 1.0 / math.sqrt(D)
SCALE_LOG2 = 0.12751743082459868  # (1 / sqrt(128)) * log2(e)
NORM_ROWS = 256
NORM_THREADS = 256
NORM_LANES = 8  # 8 lanes x 32 B (v8.u32 = 16 BF16) = 256 B = 1 full D=128 head vector
WEIGHT_CHUNK = 16

_CERT_EXP_BOUND = 120
_CERT_MARGIN = 1.125

# Interleaved 16-element chunk schedules out of N // WEIGHT_CHUNK = 8 chunks.
# Key 2 -> (1, 5) matches PR #24441 bit-for-bit.
_POLY_CHUNK_MAP: dict[int, tuple[int, ...]] = {
    0: (),
    1: (3,),
    2: (1, 5),
    3: (1, 4, 6),
    4: (1, 3, 5, 7),
}

_CUTE_DSL_AVAILABLE = False
cutlass = None
cute = None
dsl_user_op = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import tvm_ffi  # noqa: F401
        from cutlass import BFloat16, Float32, Int32, Int64, Uint32
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
        from cutlass.cute.runtime import (
            make_fake_compact_tensor,
            make_fake_stream,
            make_fake_tensor,
        )
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.pipeline import NamedBarrier
        from cutlass.utils import SmemAllocator, TmemAllocator
        from cutlass.utils import blackwell_helpers as bw

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


class DitAttnWorkspaceProvider(Protocol):
    """Caller-owned workspace provider for per-call flags, norm partials, and certification."""

    def get_workspace(
        self, device: torch.device, total_clusters: int, heads: int, norm_tiles: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


@_no_grad()
def compute_head_norm_max(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Compute exact ``(2, H)`` contiguous ``float32`` ``precomputed_head_norm_max`` for ``[1, S, H, D]`` Q/K.

    Produces:
      - ``out[0, h] = max_{0 <= t < S} ||q[0, t, h, :]||_2^2``
      - ``out[1, h] = max_{0 <= t < S} ||k[0, t, h, :]||_2^2``
    Non-finite values (``NaN`` / ``+/-inf``) propagate cleanly so ``h3_dit_attn_certify_precomp_rt_cute``
    sets ``certified[h] = 0`` and forces exact ``MUFU.EX2`` + Pass-2 recovery.
    """
    q_v, _ = _normalize_shd_view(q)
    k_v, _ = _normalize_shd_view(k)
    q_norm_sq = q_v.float().square().sum(dim=-1)
    k_norm_sq = k_v.float().square().sum(dim=-1)
    q_max = q_norm_sq.amax(dim=0)
    k_max = k_norm_sq.amax(dim=0)
    return torch.stack((q_max, k_max), dim=0).contiguous()


if _CUTE_DSL_AVAILABLE and cutlass is not None and cute is not None and dsl_user_op is not None:

    @dsl_user_op
    def tmem_after_wait(*, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            "tcgen05.fence::after_thread_sync;",
            "",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def tmem_before_arrive(*, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            "tcgen05.fence::before_thread_sync;",
            "",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mbarrier_inval(ptr, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [ptr.toint(loc=loc, ip=ip).ir_value()],
            "mbarrier.inval.shared::cta.b64 [$0];",
            "r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def normal_exp2_pair(x, y, *, loc=None, ip=None):
        # IEEE-754 faithfully-rounded packed f32x2 exp2f on FFMA2 (< 1.0 ULP, max 0.948 ULP
        # across all 2,247,622,658 FP32 inputs in [-126, +126]; strictly more accurate than
        # SM100 hardware MUFU.EX2 ex2.approx.ftz.f32 and CUDA exp2f).
        # Head norm certification bounds exponents to [-120, 120].
        # Clamping to [-126, 126] keeps the integer exponent addition in normal FP32 range.
        f32 = Float32.mlir_type
        result = llvm.inline_asm(
            llvm.StructType.get_literal([f32, f32]),
            [x.ir_value(loc=loc, ip=ip), y.ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .f32 cx, cy;
                .reg .b64 input, rounded, fraction, poly, bias, coeff;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                max.f32 cx, $2, 0fC2FC0000;
                min.f32 cx, cx, 0f42FC0000;
                max.f32 cy, $3, 0fC2FC0000;
                min.f32 cy, cy, 0f42FC0000;
                mov.b64 input, {cx, cy};
                mov.b64 bias, 0x4b4000004b400000;
                add.rn.f32x2 rounded, input, bias;
                sub.rn.f32x2 fraction, rounded, bias;
                sub.rn.f32x2 fraction, input, fraction;
                mov.b64 poly,  0x3920e99a3920e99a;
                mov.b64 coeff, 0x3aafa2b53aafa2b5;
                fma.rn.f32x2 poly, poly, fraction, coeff;
                mov.b64 coeff, 0x3c1d96de3c1d96de;
                fma.rn.f32x2 poly, poly, fraction, coeff;
                mov.b64 coeff, 0x3d63576a3d63576a;
                fma.rn.f32x2 poly, poly, fraction, coeff;
                mov.b64 coeff, 0x3e75fded3e75fded;
                fma.rn.f32x2 poly, poly, fraction, coeff;
                mov.b64 coeff, 0x3f3172183f317218;
                fma.rn.f32x2 poly, poly, fraction, coeff;
                mov.b64 coeff, 0x3f8000003f800000;
                fma.rn.f32x2 poly, poly, fraction, coeff;
                mov.b64 {exp_lo, exp_hi}, rounded;
                mov.b64 {bits_lo, bits_hi}, poly;
                shl.b32 exp_lo, exp_lo, 23;
                shl.b32 exp_hi, exp_hi, 23;
                add.s32 bits_lo, bits_lo, exp_lo;
                add.s32 bits_hi, bits_hi, exp_hi;
                mov.b32 $0, bits_lo;
                mov.b32 $1, bits_hi;
            }
            """,
            "=f,=f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(f32, result, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, result, [1], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def normal_exp2_pair_nan_safe(x, y, *, loc=None, ip=None):
        """Zero-HBM in-register guarded faithfully-rounded exp2f pair for ``skip_norm_with_poly=True``.

        - ``x, y in [-126, +126]``: degree-6 packed ``f32x2`` Horner polynomial (< 1.0 ULP,
          max 0.948 ULP, max rel err 7.98e-8; strictly more accurate than SM100 MUFU.EX2).
        - ``x < -126`` (incl. ``-inf``): exact ``+0.0f`` FTZ flush via ``setp.lt.f32`` + ``selp.b32``
          (matching ``ex2.approx.ftz.f32``; all-underflow rows produce ``total=0`` -> Pass-2).
        - ``x > +93.01`` (incl. ``+126..+inf``): clamped at ``+126`` -> ``8.507e+37 >> 1e28``
          (exceeds ``wide_b1`` & ``ultra_b1`` denominator caps -> guaranteed Pass-2 fallback).
        - ``NaN`` on either lane: ``setp.nan.f32`` + ``selp.b32`` forces quiet ``NaN`` into
          ``bits_lo`` -> ``total = NaN`` -> ``checked_sum = False`` -> guaranteed Pass-2 fallback.
        """
        f32 = Float32.mlir_type
        result = llvm.inline_asm(
            llvm.StructType.get_literal([f32, f32]),
            [x.ir_value(loc=loc, ip=ip), y.ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p_nan, p_zlo, p_zhi;
                .reg .f32 cx, cy;
                .reg .b64 input, rounded, fraction, poly, bias, coeff;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                setp.nan.f32 p_nan, $2, $3;
                setp.lt.f32 p_zlo, $2, 0fC2FC0000;
                setp.lt.f32 p_zhi, $3, 0fC2FC0000;
                max.f32 cx, $2, 0fC2FC0000;
                min.f32 cx, cx, 0f42FC0000;
                max.f32 cy, $3, 0fC2FC0000;
                min.f32 cy, cy, 0f42FC0000;
                mov.b64 input, {cx, cy};
                mov.b64 bias, 0x4b4000004b400000;
                add.rn.f32x2 rounded, input, bias;
                sub.rn.f32x2 fraction, rounded, bias;
                sub.rn.f32x2 fraction, input, fraction;
                mov.b64 poly,  0x3920e99a3920e99a;
                mov.b64 coeff, 0x3aafa2b53aafa2b5;
                fma.rn.f32x2 poly, poly, fraction, coeff;
                mov.b64 coeff, 0x3c1d96de3c1d96de;
                fma.rn.f32x2 poly, poly, fraction, coeff;
                mov.b64 coeff, 0x3d63576a3d63576a;
                fma.rn.f32x2 poly, poly, fraction, coeff;
                mov.b64 coeff, 0x3e75fded3e75fded;
                fma.rn.f32x2 poly, poly, fraction, coeff;
                mov.b64 coeff, 0x3f3172183f317218;
                fma.rn.f32x2 poly, poly, fraction, coeff;
                mov.b64 coeff, 0x3f8000003f800000;
                fma.rn.f32x2 poly, poly, fraction, coeff;
                mov.b64 {exp_lo, exp_hi}, rounded;
                mov.b64 {bits_lo, bits_hi}, poly;
                shl.b32 exp_lo, exp_lo, 23;
                shl.b32 exp_hi, exp_hi, 23;
                add.s32 bits_lo, bits_lo, exp_lo;
                add.s32 bits_hi, bits_hi, exp_hi;
                selp.b32 bits_lo, 0, bits_lo, p_zlo;
                selp.b32 bits_hi, 0, bits_hi, p_zhi;
                selp.b32 bits_lo, 0x7fc00000, bits_lo, p_nan;
                mov.b32 $0, bits_lo;
                mov.b32 $1, bits_hi;
            }
            """,
            "=f,=f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(f32, result, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, result, [1], loc=loc, ip=ip)),
        )

    def _asm(ret, args, s, cons, side=False, loc=None, ip=None):
        return llvm.inline_asm(
            ret,
            args,
            s,
            cons,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _ext(res, ty, n, cls, loc=None, ip=None):
        return [cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n)]

    @dsl_user_op
    def ld_stream_v8(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def sumsq_bf16x2(v: Uint32, acc0: Float32, acc1: Float32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                Uint32(v).ir_value(loc=loc, ip=ip),
                Float32(acc0).ir_value(loc=loc, ip=ip),
                Float32(acc1).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b16 l, h;\nmov.b32 {l, h}, $2;\n"
            "fma.rn.f32.bf16 $0, l, l, $3;\nfma.rn.f32.bf16 $1, h, h, $4;\n}",
            "=f,=f,r,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def atomic_or_global_i32(addr: Int64, val: Int32, *, loc=None, ip=None):
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.global.or.b32 $0, [$1], $2;",
            "=r,l,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def atomic_add_global_acq_rel_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
        res = _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.global.acq_rel.gpu.add.s32 $0, [$1], $2;",
            "=r,l,r",
            side=True,
            loc=loc,
            ip=ip,
        )
        return Int32(res)

    @dsl_user_op
    def test_head_mask_bit(
        mask_lo: Int32, mask_hi: Int32, head: Int32, *, loc=None, ip=None
    ) -> Int32:
        """Return 1 iff bit ``head`` (0 <= head < 64) of ``(mask_hi << 32) | uint32(mask_lo)`` is set."""
        res = _asm(
            T.i32(),
            [
                Int32(mask_lo).ir_value(loc=loc, ip=ip),
                Int32(mask_hi).ir_value(loc=loc, ip=ip),
                Int32(head).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .b64 m64;\n"
            ".reg .b32 lo, hi;\n"
            "mov.b64 m64, {$1, $2};\n"
            "shr.b64 m64, m64, $3;\n"
            "mov.b64 {lo, hi}, m64;\n"
            "and.b32 $0, lo, 1;\n"
            "}\n",
            "=r,r,r,r",
            side=False,
            loc=loc,
            ip=ip,
        )
        return Int32(res)

    @cute.kernel
    def h3_dit_attn_norm_partials_cute(
        q: cute.Tensor,
        k: cute.Tensor,
        partials: cute.Tensor,
        q_row_stride: cutlass.Constexpr,
        k_row_stride: cutlass.Constexpr,
    ):
        head, tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % NORM_LANES
        row_slot = tid // NORM_LANES
        rows_at_once = NORM_THREADS // NORM_LANES
        q_row_bytes = Int64(q_row_stride * 2)
        k_row_bytes = Int64(k_row_stride * 2)
        head_lane_off = Int64(head * (D * 2) + lane * 32)
        q_base = q.iterator.toint() + head_lane_off  # pyrefly: ignore[missing-attribute]
        k_base = k.iterator.toint() + head_lane_off  # pyrefly: ignore[missing-attribute]
        q_max = Float32(0)
        k_max = Float32(0)
        for step in cutlass.range(NORM_ROWS // rows_at_once, unroll=2):
            row = tile * NORM_ROWS + step * rows_at_once + row_slot
            q_norm = Float32(0)
            k_norm = Float32(0)
            if row < q.shape[0]:
                q_off = Int64(row) * q_row_bytes
                qv = ld_stream_v8(q_base + q_off)
                qa0 = Float32(0)
                qa1 = Float32(0)
                for j in cutlass.range_constexpr(8):
                    qa0, qa1 = sumsq_bf16x2(qv[j], qa0, qa1)
                q_norm = qa0 + qa1
            if row < k.shape[0]:
                k_off = Int64(row) * k_row_bytes
                kv = ld_stream_v8(k_base + k_off)
                ka0 = Float32(0)
                ka1 = Float32(0)
                for j in cutlass.range_constexpr(8):
                    ka0, ka1 = sumsq_bf16x2(kv[j], ka0, ka1)
                k_norm = ka0 + ka1
            q_norm = cute.arch.warp_reduction(q_norm, operator.add, threads_in_group=NORM_LANES)
            k_norm = cute.arch.warp_reduction(k_norm, operator.add, threads_in_group=NORM_LANES)
            # A nonfinite input excludes this head from the polynomial arm.
            if not q_norm < Float32.inf:
                q_norm = Float32.inf
            if not k_norm < Float32.inf:
                k_norm = Float32.inf
            q_max = cute.arch.fmax(q_max, q_norm)
            k_max = cute.arch.fmax(k_max, k_norm)

        q_max = cute.arch.warp_reduction(q_max, cute.arch.fmax)
        k_max = cute.arch.warp_reduction(k_max, cute.arch.fmax)
        arena = SmemAllocator()
        warp_max = cute.make_tensor(arena.allocate_array(Float32, 16), cute.make_layout((8, 2)))
        warp = tid // 32
        if tid % 32 == 0:
            warp_max[warp, 0] = q_max
            warp_max[warp, 1] = k_max
        cute.arch.sync_threads()
        if warp == 0:
            q_max = Float32(0)
            k_max = Float32(0)
            if tid < 8:
                q_max = warp_max[tid, 0]
                k_max = warp_max[tid, 1]
            q_max = cute.arch.warp_reduction(q_max, cute.arch.fmax)
            k_max = cute.arch.warp_reduction(k_max, cute.arch.fmax)
            if tid == 0:
                partials[head, 0, tile] = q_max
                partials[head, 1, tile] = k_max

    @cute.jit
    def _certify_heads_body(
        partials: cute.Tensor,
        certified: cute.Tensor,
        flags: cute.Tensor,
        limit_sq,
    ):
        head, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        q_max = Float32(0)
        k_max = Float32(0)
        for i in cutlass.range(tid, partials.shape[2], 32, unroll=1):
            q_max = cute.arch.fmax(q_max, partials[head, 0, i])
            k_max = cute.arch.fmax(k_max, partials[head, 1, i])
        q_max = cute.arch.warp_reduction(q_max, cute.arch.fmax)
        k_max = cute.arch.warp_reduction(k_max, cute.arch.fmax)
        if tid == 0:
            # Adding one bounds losses from underflow. The host also reserves
            # a relative margin for the FP32 reductions and score calculation.
            norm_product = (q_max + Float32(1)) * (k_max + Float32(1))
            certified[head] = Int32(norm_product <= Float32(limit_sq))
            # Zero the trailing any_retry flag and Pass-2 launch counter once before Pass 1.
            if head == 0:
                flags[flags.shape[0] - 2] = Int32(0)
                flags[flags.shape[0] - 1] = Int32(0)

    @cute.kernel
    def h3_dit_attn_certify_heads_cute(
        partials: cute.Tensor,
        certified: cute.Tensor,
        flags: cute.Tensor,
        limit_sq: cutlass.Constexpr,
    ):
        _certify_heads_body(partials, certified, flags, limit_sq)

    @cute.kernel
    def h3_dit_attn_certify_heads_rt_cute(
        partials: cute.Tensor,
        certified: cute.Tensor,
        flags: cute.Tensor,
        limit_sq: Float32,
    ):
        _certify_heads_body(partials, certified, flags, limit_sq)

    @cute.kernel
    def h3_dit_attn_certify_precomp_rt_cute(
        precomp_norm: cute.Tensor,
        certified: cute.Tensor,
        flags: cute.Tensor,
        limit_sq: Float32,
    ):
        """1-CTA (64-thread, ~2.5 us) zero-HBM head certification from precomputed (2, H) Q/K max norms.

        Replaces both ``h3_dit_attn_norm_partials_cute`` (1,087 MB/call HBM read) and
        ``h3_dit_attn_certify_heads_rt_cute`` while zeroing ``flags[-2..-1]`` in the same launch.
        Ordered IEEE-754 FP32 comparisons guarantee ``certified[head] = 0`` for NaN, +/-inf,
        negative norms, or ``(q_max + 1) * (k_max + 1) > limit_sq``.
        """
        tid, _, _ = cute.arch.thread_idx()
        heads = certified.shape[0]
        for head in cutlass.range(tid, heads, 64, unroll=1):
            q_max = precomp_norm[0, head]
            k_max = precomp_norm[1, head]
            q_ok = (q_max >= Float32(0)) & (q_max < Float32.inf)
            k_ok = (k_max >= Float32(0)) & (k_max < Float32.inf)
            norm_product = (q_max + Float32(1)) * (k_max + Float32(1))
            prod_ok = norm_product <= limit_sq
            certified[head] = Int32(q_ok & k_ok & prod_ok)
        if tid == 0:
            flags[flags.shape[0] - 2] = Int32(0)
            flags[flags.shape[0] - 1] = Int32(0)

    @cute.kernel
    def h3_dit_attn_reset_flags_cute(
        certified: cute.Tensor,
        flags: cute.Tensor,
    ):
        """Lightweight 1-warp reset used when poly_chunks==0 and skip_norm_when_no_poly=True."""
        tid, _, _ = cute.arch.thread_idx()
        for h in cutlass.range(tid, certified.shape[0], 32, unroll=1):
            certified[h] = Int32(0)
        if tid == 0:
            flags[flags.shape[0] - 2] = Int32(0)
            flags[flags.shape[0] - 1] = Int32(0)

    @cute.jit
    def normal_exp2_chunk(values, nan_safe: cutlass.Constexpr = False):
        weights = cute.make_rmem_tensor((WEIGHT_CHUNK,), Float32)
        for pair in cutlass.range_constexpr(WEIGHT_CHUNK // 2):
            col = pair * 2
            if cutlass.const_expr(nan_safe):
                lo, hi = normal_exp2_pair_nan_safe(values[col], values[col + 1])
            else:
                lo, hi = normal_exp2_pair(values[col], values[col + 1])
            weights[col] = lo
            weights[col + 1] = hi
        return weights.load()

    @cute.jit
    def fixed_weights(
        scores,
        probs,
        poly_chunks: cutlass.Constexpr,
        weight_shift,
        packed_mode: cutlass.Constexpr = _PACKED_OFF,
        poly_in_reg_guard: cutlass.Constexpr = False,
    ):
        total = Float32(0)
        if cutlass.const_expr(packed_mode == _PACKED_PIPE4 and poly_chunks == 0):
            # Software-pipelined in-place FFMA2 + EX2 + FADD2 + BF16 conversion.
            # Halves scalar FP32 issue/RF energy under SwPowerCap with zero extra temp regs.
            fma_ahead = 4
            cvt_lag = 4
            scale_pair = (Float32(SCALE_LOG2), Float32(SCALE_LOG2))
            neg_ws = -Float32(weight_shift)
            neg_ws_pair = (neg_ws, neg_ws)
            acc = (Float32(0), Float32(0))
            s_vec = cute.composition(scores, cute.make_layout((4, N // 4)))
            p_vec = cute.composition(probs, cute.make_layout((4, N // 4)))
            for i in cutlass.range_constexpr(0, fma_ahead, 2):
                scores[i], scores[i + 1] = cute.arch.fma_packed_f32x2(
                    (scores[i], scores[i + 1]), scale_pair, neg_ws_pair
                )
            for i in cutlass.range_constexpr(0, N, 2):
                if cutlass.const_expr(i >= cvt_lag):
                    acc = cute.arch.add_packed_f32x2(
                        acc, (scores[i - cvt_lag], scores[i - cvt_lag + 1])
                    )
                    if cutlass.const_expr((i - cvt_lag) % 4 == 2):
                        k = (i - cvt_lag) // 4
                        p_vec[None, k].store(s_vec[None, k].load().to(BFloat16))
                scores[i] = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                    scores[i], fastmath=True
                )
                if cutlass.const_expr(i + fma_ahead < N):
                    scores[i + fma_ahead], scores[i + fma_ahead + 1] = cute.arch.fma_packed_f32x2(
                        (scores[i + fma_ahead], scores[i + fma_ahead + 1]),
                        scale_pair,
                        neg_ws_pair,
                    )
                scores[i + 1] = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                    scores[i + 1], fastmath=True
                )
            for i in cutlass.range_constexpr(N - cvt_lag, N, 2):
                acc = cute.arch.add_packed_f32x2(acc, (scores[i], scores[i + 1]))
                if cutlass.const_expr(i % 4 == 2):
                    k = i // 4
                    p_vec[None, k].store(s_vec[None, k].load().to(BFloat16))
            total = acc[0] + acc[1]
        elif cutlass.const_expr(packed_mode == _PACKED_CHUNK16):
            # W11 decoupled chunk-pipelined (16-elem) in-place FFMA2 + interleaved
            # (MUFU.EX2 or faithfully-rounded packed f32x2 deg-6 exp2f) + delayed FADD2 + 4-wide BF16 convert.
            # When poly_chunks == 0, emits bit-identical IR to deployed C18.
            # When poly_chunks in {1, 2, 3}, offloads selected chunks from SFU onto FFMA2 ALU
            # with zero extra temp register arrays and NaN/underflow/overflow in-register guarding.
            scale_pair = (Float32(SCALE_LOG2), Float32(SCALE_LOG2))
            neg_ws = -Float32(weight_shift)
            neg_ws_pair = (neg_ws, neg_ws)
            acc = (Float32(0), Float32(0))
            s_vec = cute.composition(scores, cute.make_layout((4, N // 4)))
            p_vec = cute.composition(probs, cute.make_layout((4, N // 4)))
            for j in cutlass.range_constexpr(0, WEIGHT_CHUNK, 2):
                scores[j], scores[j + 1] = cute.arch.fma_packed_f32x2(
                    (scores[j], scores[j + 1]), scale_pair, neg_ws_pair
                )
            if cutlass.const_expr(0 in _POLY_CHUNK_MAP[poly_chunks]):
                for j in cutlass.range_constexpr(0, WEIGHT_CHUNK, 2):
                    if cutlass.const_expr(poly_in_reg_guard):
                        scores[j], scores[j + 1] = normal_exp2_pair_nan_safe(
                            scores[j], scores[j + 1]
                        )
                    else:
                        scores[j], scores[j + 1] = normal_exp2_pair(scores[j], scores[j + 1])
            else:
                for j in cutlass.range_constexpr(WEIGHT_CHUNK):
                    scores[j] = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                        scores[j], fastmath=True
                    )
            for c in cutlass.range_constexpr(1, N // WEIGHT_CHUNK):
                cur = c * WEIGHT_CHUNK
                prev = (c - 1) * WEIGHT_CHUNK
                for j in cutlass.range_constexpr(0, WEIGHT_CHUNK, 2):
                    scores[cur + j], scores[cur + j + 1] = cute.arch.fma_packed_f32x2(
                        (scores[cur + j], scores[cur + j + 1]), scale_pair, neg_ws_pair
                    )
                for j in cutlass.range_constexpr(0, WEIGHT_CHUNK, 2):
                    acc = cute.arch.add_packed_f32x2(acc, (scores[prev + j], scores[prev + j + 1]))
                prev_vec = (c - 1) * (WEIGHT_CHUNK // 4)
                for k in cutlass.range_constexpr(WEIGHT_CHUNK // 4):
                    p_vec[None, prev_vec + k].store(s_vec[None, prev_vec + k].load().to(BFloat16))
                if cutlass.const_expr(c in _POLY_CHUNK_MAP[poly_chunks]):
                    for j in cutlass.range_constexpr(0, WEIGHT_CHUNK, 2):
                        if cutlass.const_expr(poly_in_reg_guard):
                            scores[cur + j], scores[cur + j + 1] = normal_exp2_pair_nan_safe(
                                scores[cur + j], scores[cur + j + 1]
                            )
                        else:
                            scores[cur + j], scores[cur + j + 1] = normal_exp2_pair(
                                scores[cur + j], scores[cur + j + 1]
                            )
                else:
                    for j in cutlass.range_constexpr(WEIGHT_CHUNK):
                        scores[cur + j] = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                            scores[cur + j], fastmath=True
                        )
            last = N - WEIGHT_CHUNK
            for j in cutlass.range_constexpr(0, WEIGHT_CHUNK, 2):
                acc = cute.arch.add_packed_f32x2(acc, (scores[last + j], scores[last + j + 1]))
            last_vec = (N // WEIGHT_CHUNK - 1) * (WEIGHT_CHUNK // 4)
            for k in cutlass.range_constexpr(WEIGHT_CHUNK // 4):
                p_vec[None, last_vec + k].store(s_vec[None, last_vec + k].load().to(BFloat16))
            total = acc[0] + acc[1]
        else:
            layout = cute.make_layout((WEIGHT_CHUNK, N // WEIGHT_CHUNK))
            score_chunks = cute.composition(scores, layout)
            prob_chunks = cute.composition(probs, layout)
            for chunk in cutlass.range_constexpr(N // WEIGHT_CHUNK):
                shifted = score_chunks[None, chunk].load() * SCALE_LOG2 - Float32(weight_shift)
                if cutlass.const_expr(chunk in _POLY_CHUNK_MAP[poly_chunks]):
                    weights = normal_exp2_chunk(shifted, poly_in_reg_guard)
                else:
                    weights = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                        shifted, fastmath=True
                    )
                prob_chunks[None, chunk].store(weights.to(BFloat16))
                total += weights.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)
        return total

    @cute.jit
    def smem_tensor(arena, layout):
        return arena.allocate_tensor(BFloat16, layout.outer, 1024, layout.inner)

    @cute.jit
    def upload(
        atom,
        src,
        dst,
        ready,
        leader,
        byte_count: cutlass.Constexpr,
        cache_policy: cutlass.Constexpr = 0,
    ):
        # In a CTA-group-2 TMA copy, both transfers complete on the leader barrier.
        if leader:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(ready, byte_count)
        if cutlass.const_expr(cache_policy != 0):
            cute.copy(atom, src, dst, tma_bar_ptr=ready, cache_policy=cutlass.Int64(cache_policy))
        else:
            cute.copy(atom, src, dst, tma_bar_ptr=ready)

    @cute.jit
    def commit_mma(event):
        with cute.arch.elect_one():
            tcgen05.commit(event, 3, tcgen05.CtaGroup.TWO)

    @cute.jit
    def arrive_warp(event):
        tmem_before_arrive()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(event, 0)

    @cute.jit
    def drain_ring(empty, count, kv_stages: cutlass.Constexpr = KV_STAGES):
        for offset in cutlass.range_constexpr(kv_stages):
            next_tile = count + offset
            if next_tile >= kv_stages:
                slot = next_tile % kv_stages
                phase = ((next_tile // kv_stages) & 1) ^ 1
                cute.arch.mbarrier_wait(empty + slot, phase)

    @cute.jit
    def multiply(mma, lhs, rhs, out, accumulate):
        mma = mma.__new_from_mlir_values__(mma.__extract_mlir_values__())
        for depth in cutlass.range_constexpr(cute.size(lhs, mode=[2])):
            mma.set(tcgen05.Field.ACCUMULATE, accumulate if depth == 0 else True)
            cute.gemm(mma, out, lhs[None, None, depth], rhs[None, None, depth], out)

    @cute.jit
    def _update_rows_step(
        tile,
        is_partial_last: cutlass.Constexpr,
        step_poly_chunks: cutlass.Constexpr,
        last_cols,
        load_score,
        store_prob,
        load_out,
        store_out,
        src_scores,
        dst_probs,
        src_out,
        score_shape,
        prob_shape,
        out_shape,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        fixed_anchor: cutlass.Constexpr,
        weight_shift,
        anchor,
        total,
        packed_f32x2: cutlass.Constexpr = _PACKED_OFF,
        online_rescale_threshold: cutlass.Constexpr = 8.0,
        poly_in_reg_guard: cutlass.Constexpr = False,
    ):
        phase = tile & 1
        cute.arch.mbarrier_wait(score_ready, phase)
        tmem_after_wait()
        r_score = cute.make_rmem_tensor(score_shape, Float32)
        cute.copy(load_score, src_scores, r_score)
        cute.arch.fence_view_async_tmem_load()
        arrive_warp(score_free)

        score_row = cute.composition(r_score, cute.make_layout((N,)))
        if cutlass.const_expr(is_partial_last):
            valid = cutlass.vector.create_mask((N,), [last_cols])
            keep = cute.TensorSSA(valid.ir_value(), (N,), cutlass.Boolean)
            score_row.store(cute.where(keep, score_row.load(), -Float32.inf))
        r_weights = cute.make_rmem_tensor(prob_shape, BFloat16)
        tile_sum = Float32(0)
        new_anchor = anchor
        if cutlass.const_expr(fixed_anchor):
            tile_sum = fixed_weights(
                score_row,
                r_weights,
                step_poly_chunks,
                weight_shift,
                packed_f32x2,
                poly_in_reg_guard,
            )
        else:
            scores_flat = score_row.load()
            tile_max = scores_flat.reduce(cute.ReductionOp.MAX, anchor, reduction_profile=0)
            if tile == 0:
                new_anchor = tile_max
            elif (tile_max - anchor) * Float32(SCALE_LOG2) > Float32(online_rescale_threshold):
                new_anchor = tile_max
            if cutlass.const_expr(packed_f32x2 != _PACKED_OFF):
                # In-place packed f32x2 FFMA2 + EX2 + FADD2 + BF16 using dynamic row anchor.
                tile_sum = fixed_weights(
                    score_row,
                    r_weights,
                    0,
                    new_anchor * Float32(SCALE_LOG2),
                    packed_f32x2,
                )
            else:
                shifted = (scores_flat - new_anchor) * Float32(SCALE_LOG2)
                weights = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                    shifted, fastmath=True
                )
                cute.composition(r_weights, cute.make_layout((N,))).store(weights.to(BFloat16))
                tile_sum = weights.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)
        if tile > 0:
            cute.arch.mbarrier_wait(out_ready, phase ^ 1)
            tmem_after_wait()
        cute.copy(store_prob, r_weights, dst_probs)

        alpha = Float32(1.0)
        if cutlass.const_expr(not fixed_anchor):
            if tile > 0 and new_anchor > anchor:
                alpha = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                    (anchor - new_anchor) * Float32(SCALE_LOG2), fastmath=True
                )
            if cute.arch.vote_any_sync(alpha != 1.0):
                r_out = cute.make_rmem_tensor(out_shape, Float32)
                cute.copy(load_out, src_out, r_out)
                cute.arch.fence_view_async_tmem_load()
                r_out.store(r_out.load() * alpha)
                cute.copy(store_out, r_out, src_out)
        cute.arch.fence_view_async_tmem_store()
        arrive_warp(prob_ready)

        if cutlass.const_expr(fixed_anchor):
            total = total + tile_sum
        else:
            total = tile_sum + total * alpha
            anchor = new_anchor
        return anchor, total

    @cute.jit
    def update_rows(
        tid,
        parts,
        last_cols,
        load_score,
        store_prob,
        load_out,
        store_out,
        scores,
        probs,
        out,
        epilogue,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        head_in_range,
        fixed_anchor: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
        weight_shift,
        packed_f32x2: cutlass.Constexpr = _PACKED_OFF,
        online_rescale_threshold: cutlass.Constexpr = 8.0,
        wide_safe_bounds: cutlass.Constexpr = _SAFE_BOUNDS_LEGACY,
        head_selective_online: cutlass.Constexpr = False,
        head_is_online=None,
        poly_in_reg_guard: cutlass.Constexpr = False,
    ):
        score_copy = tcgen05.make_tmem_copy(load_score, scores).get_slice(tid)
        prob_copy = tcgen05.make_tmem_copy(store_prob, probs).get_slice(tid)
        out_copy = tcgen05.make_tmem_copy(load_out, out).get_slice(tid)
        src_scores = score_copy.partition_S(scores)
        dst_probs = prob_copy.partition_D(probs)
        src_out = out_copy.partition_S(out)
        score_shape = score_copy.partition_D(scores).shape
        prob_shape = prob_copy.partition_S(probs).shape
        out_shape = out_copy.partition_D(out).shape
        anchor = -Float32.inf
        total = Float32(0)

        has_partial_last = last_cols < Int32(N)
        main_parts = parts - Int32(1) if has_partial_last else parts

        if cutlass.const_expr(head_selective_online):
            if head_is_online:
                for tile in cutlass.range(main_parts, unroll=1):
                    anchor, total = _update_rows_step(
                        tile,
                        False,
                        0,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        src_scores,
                        dst_probs,
                        src_out,
                        score_shape,
                        prob_shape,
                        out_shape,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        False,
                        weight_shift,
                        anchor,
                        total,
                        packed_f32x2,
                        online_rescale_threshold,
                        False,
                    )
                if has_partial_last:
                    anchor, total = _update_rows_step(
                        parts - Int32(1),
                        True,
                        0,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        src_scores,
                        dst_probs,
                        src_out,
                        score_shape,
                        prob_shape,
                        out_shape,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        False,
                        weight_shift,
                        anchor,
                        total,
                        packed_f32x2,
                        online_rescale_threshold,
                        False,
                    )
            else:
                if cutlass.const_expr(poly_chunks > 0 and not poly_in_reg_guard):
                    if head_in_range:
                        for tile in cutlass.range(main_parts, unroll=1):
                            anchor, total = _update_rows_step(
                                tile,
                                False,
                                poly_chunks,
                                last_cols,
                                load_score,
                                store_prob,
                                load_out,
                                store_out,
                                src_scores,
                                dst_probs,
                                src_out,
                                score_shape,
                                prob_shape,
                                out_shape,
                                score_ready,
                                score_free,
                                prob_ready,
                                out_ready,
                                True,
                                weight_shift,
                                anchor,
                                total,
                                packed_f32x2,
                                online_rescale_threshold,
                                False,
                            )
                    else:
                        for tile in cutlass.range(main_parts, unroll=1):
                            anchor, total = _update_rows_step(
                                tile,
                                False,
                                0,
                                last_cols,
                                load_score,
                                store_prob,
                                load_out,
                                store_out,
                                src_scores,
                                dst_probs,
                                src_out,
                                score_shape,
                                prob_shape,
                                out_shape,
                                score_ready,
                                score_free,
                                prob_ready,
                                out_ready,
                                True,
                                weight_shift,
                                anchor,
                                total,
                                packed_f32x2,
                                online_rescale_threshold,
                                False,
                            )
                else:
                    for tile in cutlass.range(main_parts, unroll=1):
                        anchor, total = _update_rows_step(
                            tile,
                            False,
                            poly_chunks,
                            last_cols,
                            load_score,
                            store_prob,
                            load_out,
                            store_out,
                            src_scores,
                            dst_probs,
                            src_out,
                            score_shape,
                            prob_shape,
                            out_shape,
                            score_ready,
                            score_free,
                            prob_ready,
                            out_ready,
                            True,
                            weight_shift,
                            anchor,
                            total,
                            packed_f32x2,
                            online_rescale_threshold,
                            poly_in_reg_guard,
                        )
                if has_partial_last:
                    anchor, total = _update_rows_step(
                        parts - Int32(1),
                        True,
                        0,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        src_scores,
                        dst_probs,
                        src_out,
                        score_shape,
                        prob_shape,
                        out_shape,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        True,
                        weight_shift,
                        anchor,
                        total,
                        packed_f32x2,
                        online_rescale_threshold,
                        False,
                    )
        elif cutlass.const_expr(fixed_anchor):
            if cutlass.const_expr(poly_chunks > 0 and poly_in_reg_guard):
                # W11 zero-HBM in-register guarded poly path: no certified[h] branch!
                for tile in cutlass.range(main_parts, unroll=1):
                    anchor, total = _update_rows_step(
                        tile,
                        False,
                        poly_chunks,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        src_scores,
                        dst_probs,
                        src_out,
                        score_shape,
                        prob_shape,
                        out_shape,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        fixed_anchor,
                        weight_shift,
                        anchor,
                        total,
                        packed_f32x2,
                        online_rescale_threshold,
                        True,
                    )
            elif cutlass.const_expr(poly_chunks > 0):
                if head_in_range:
                    for tile in cutlass.range(main_parts, unroll=1):
                        anchor, total = _update_rows_step(
                            tile,
                            False,
                            poly_chunks,
                            last_cols,
                            load_score,
                            store_prob,
                            load_out,
                            store_out,
                            src_scores,
                            dst_probs,
                            src_out,
                            score_shape,
                            prob_shape,
                            out_shape,
                            score_ready,
                            score_free,
                            prob_ready,
                            out_ready,
                            fixed_anchor,
                            weight_shift,
                            anchor,
                            total,
                            packed_f32x2,
                            online_rescale_threshold,
                            False,
                        )
                else:
                    for tile in cutlass.range(main_parts, unroll=1):
                        anchor, total = _update_rows_step(
                            tile,
                            False,
                            0,
                            last_cols,
                            load_score,
                            store_prob,
                            load_out,
                            store_out,
                            src_scores,
                            dst_probs,
                            src_out,
                            score_shape,
                            prob_shape,
                            out_shape,
                            score_ready,
                            score_free,
                            prob_ready,
                            out_ready,
                            fixed_anchor,
                            weight_shift,
                            anchor,
                            total,
                            packed_f32x2,
                            online_rescale_threshold,
                            False,
                        )
            else:
                for tile in cutlass.range(main_parts, unroll=1):
                    anchor, total = _update_rows_step(
                        tile,
                        False,
                        0,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        src_scores,
                        dst_probs,
                        src_out,
                        score_shape,
                        prob_shape,
                        out_shape,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        fixed_anchor,
                        weight_shift,
                        anchor,
                        total,
                        packed_f32x2,
                        online_rescale_threshold,
                        False,
                    )
        else:
            for tile in cutlass.range(main_parts, unroll=1):
                anchor, total = _update_rows_step(
                    tile,
                    False,
                    0,
                    last_cols,
                    load_score,
                    store_prob,
                    load_out,
                    store_out,
                    src_scores,
                    dst_probs,
                    src_out,
                    score_shape,
                    prob_shape,
                    out_shape,
                    score_ready,
                    score_free,
                    prob_ready,
                    out_ready,
                    fixed_anchor,
                    weight_shift,
                    anchor,
                    total,
                    packed_f32x2,
                    online_rescale_threshold,
                )

        if cutlass.const_expr(not head_selective_online):
            if has_partial_last:
                anchor, total = _update_rows_step(
                    parts - Int32(1),
                    True,
                    0,
                    last_cols,
                    load_score,
                    store_prob,
                    load_out,
                    store_out,
                    src_scores,
                    dst_probs,
                    src_out,
                    score_shape,
                    prob_shape,
                    out_shape,
                    score_ready,
                    score_free,
                    prob_ready,
                    out_ready,
                    fixed_anchor,
                    weight_shift,
                    anchor,
                    total,
                    packed_f32x2,
                    online_rescale_threshold,
                )

        cute.arch.mbarrier_wait(out_ready, (parts - 1) & 1)
        tmem_after_wait()
        final = cute.make_rmem_tensor(out_shape, Float32)
        cute.copy(load_out, src_out, final)
        cute.arch.fence_view_async_tmem_load()
        bf = cute.make_rmem_tensor((D,), BFloat16)
        values = cute.composition(final, cute.make_layout((D,))).load()
        row_bad = cutlass.Boolean(False)
        if cutlass.const_expr(head_selective_online):
            if not head_is_online:
                numerator_probe = values.reduce(
                    cute.ReductionOp.ADD, Float32(0), reduction_profile=0
                )
                if cutlass.const_expr(wide_safe_bounds == _SAFE_BOUNDS_ULTRA):
                    checked_sum = (total >= Float32(_SAFE_TOTAL_MIN_ULTRA)) & (
                        total <= Float32(_SAFE_TOTAL_MAX_ULTRA)
                    )
                elif cutlass.const_expr(wide_safe_bounds == _SAFE_BOUNDS_WIDE):
                    checked_sum = (total >= Float32(_SAFE_TOTAL_MIN_WIDE)) & (
                        total <= Float32(_SAFE_TOTAL_MAX_WIDE)
                    )
                else:
                    checked_sum = (total >= Float32(_SAFE_TOTAL_MIN_LEGACY)) & (
                        total <= Float32(_SAFE_TOTAL_MAX_LEGACY)
                    )
                finite_output = (numerator_probe < Float32.inf) & (numerator_probe > -Float32.inf)
                row_bad = ~(checked_sum & finite_output)
            else:
                row_bad = cutlass.Boolean(False)
        elif cutlass.const_expr(fixed_anchor):
            numerator_probe = values.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)
            if cutlass.const_expr(wide_safe_bounds == _SAFE_BOUNDS_ULTRA):
                checked_sum = (total >= Float32(_SAFE_TOTAL_MIN_ULTRA)) & (
                    total <= Float32(_SAFE_TOTAL_MAX_ULTRA)
                )
            elif cutlass.const_expr(wide_safe_bounds == _SAFE_BOUNDS_WIDE):
                checked_sum = (total >= Float32(_SAFE_TOTAL_MIN_WIDE)) & (
                    total <= Float32(_SAFE_TOTAL_MAX_WIDE)
                )
            else:
                checked_sum = (total >= Float32(_SAFE_TOTAL_MIN_LEGACY)) & (
                    total <= Float32(_SAFE_TOTAL_MAX_LEGACY)
                )
            finite_output = (numerator_probe < Float32.inf) & (numerator_probe > -Float32.inf)
            row_bad = ~(checked_sum & finite_output)
        bf.store((values * cute.arch.rcp_approx(total)).to(BFloat16))
        cute.autovec_copy(bf, epilogue[tid, None])
        cute.arch.fence_proxy("async.shared", space="cta")
        return row_bad

    @cute.jit
    def _producer_tile_work(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        qk_thr,
        pv_thr,
        tq,
        tk,
        tv,
        to,
        sq,
        sk,
        sv,
        so0,
        so1,
        score,
        prob0,
        prob1,
        out0,
        out1,
        q_ready,
        k_ready,
        k_empty,
        v_ready,
        v_empty,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        warp_flags,
        flags,
        any_retry_addr: Int64,
        warp,
        peer,
        leader,
        s,
        n_tiles,
        pair_idx,
        h,
        fixed_anchor: cutlass.Constexpr,
        group_tiles,
        l2_hints: cutlass.Constexpr = _L2_OFF,
        kv_stages: cutlass.Constexpr = KV_STAGES,
    ):
        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < s
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer
        q_policy = L2_EVICT_FIRST if l2_hints != _L2_OFF else 0
        kv_policy = L2_EVICT_LAST if l2_hints == _L2_ALL else 0

        if warp == 10:
            gq0 = cute.local_tile(tq.tma_tensor, (PAIR_M, D), (q_tile0, 0, h))
            gk = cute.local_tile(tk.tma_tensor, (N, D), (None, 0, h))
            single = cute.make_layout(1)
            sq_tma, gq0_tma = cpasync.tma_partition(
                tq.atom,
                0,
                single,
                cute.group_modes(sq, 0, 3),
                cute.group_modes(qk_thr.partition_A(gq0), 0, 3),
            )
            sk_tma, gk_tma = cpasync.tma_partition(
                tk.atom,
                0,
                single,
                cute.group_modes(sk, 0, 3),
                cute.group_modes(qk_thr.partition_B(gk), 0, 3),
            )
            upload(tq.atom, gq0_tma, sq_tma[None, 0], q_ready, leader, PAIR_M * D * 2, q_policy)
            if has_q1:
                gq1 = cute.local_tile(tq.tma_tensor, (PAIR_M, D), (q_tile1, 0, h))
                _, gq1_tma = cpasync.tma_partition(
                    tq.atom,
                    0,
                    single,
                    cute.group_modes(sq, 0, 3),
                    cute.group_modes(qk_thr.partition_A(gq1), 0, 3),
                )
                upload(
                    tq.atom,
                    gq1_tma,
                    sq_tma[None, 1],
                    q_ready + 1,
                    leader,
                    PAIR_M * D * 2,
                    q_policy,
                )

            for tile in cutlass.range(n_tiles, unroll=1):
                slot = tile % kv_stages
                phase = (tile // kv_stages) & 1
                if tile >= kv_stages:
                    cute.arch.mbarrier_wait(k_empty + slot, phase ^ 1)
                upload(
                    tk.atom,
                    gk_tma[None, tile],
                    sk_tma[None, slot],
                    k_ready + slot,
                    leader,
                    N * D * 2,
                    kv_policy,
                )
            drain_ring(k_empty, n_tiles, kv_stages)

        elif warp == 11:
            single = cute.make_layout(1)
            gv = cute.local_tile(tv.tma_tensor, (D, N), (0, None, h))
            sv_tma, gv_tma = cpasync.tma_partition(
                tv.atom,
                0,
                single,
                cute.group_modes(sv, 0, 3),
                cute.group_modes(pv_thr.partition_B(gv), 0, 3),
            )
            for tile in cutlass.range(n_tiles, unroll=1):
                slot = tile % kv_stages
                phase = (tile // kv_stages) & 1
                if tile >= kv_stages:
                    cute.arch.mbarrier_wait(v_empty + slot, phase ^ 1)
                upload(
                    tv.atom,
                    gv_tma[None, tile],
                    sv_tma[None, slot],
                    v_ready + slot,
                    leader,
                    N * D * 2,
                    kv_policy,
                )
            drain_ring(v_empty, n_tiles, kv_stages)

            NamedBarrier(1, 288).arrive_and_wait()
            if cutlass.const_expr(fixed_anchor):
                with cute.arch.elect_one():
                    retry = Int32(0)
                    for w in cutlass.range_constexpr(8):
                        retry |= warp_flags[w]
                    cta_slot = (h * group_tiles + pair_idx) * 2 + peer
                    flags[cta_slot] = retry
                    if retry != 0:
                        atomic_or_global_i32(any_retry_addr, Int32(1))
            if out_tile0 * M < s:
                go0 = cute.local_tile(to.tma_tensor, (M, D), (out_tile0, 0, h))
                so0_tma, go0_tma = cpasync.tma_partition(
                    to.atom,
                    0,
                    single,
                    cute.group_modes(so0, 0, 2),
                    cute.group_modes(go0, 0, 2),
                )
                if cutlass.const_expr(l2_hints != _L2_OFF):
                    cute.copy(
                        to.atom,
                        so0_tma,
                        go0_tma,
                        cache_policy=cutlass.Int64(L2_EVICT_FIRST),
                    )
                else:
                    cute.copy(to.atom, so0_tma, go0_tma)
            if out_tile1 * M < s:
                go1 = cute.local_tile(to.tma_tensor, (M, D), (out_tile1, 0, h))
                so1_tma, go1_tma = cpasync.tma_partition(
                    to.atom,
                    0,
                    single,
                    cute.group_modes(so1, 0, 2),
                    cute.group_modes(go1, 0, 2),
                )
                if cutlass.const_expr(l2_hints != _L2_OFF):
                    cute.copy(
                        to.atom,
                        so1_tma,
                        go1_tma,
                        cache_policy=cutlass.Int64(L2_EVICT_FIRST),
                    )
                else:
                    cute.copy(to.atom, so1_tma, go1_tma)
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0)

        elif warp == 8 and leader:
            aq = qk_thr.make_fragment_A(sq)
            bk = qk_thr.make_fragment_B(sk)
            q0 = aq[None, None, None, 0]
            q1 = aq[None, None, None, 1]
            cute.arch.mbarrier_wait(q_ready, 0)
            if has_q1:
                cute.arch.mbarrier_wait(q_ready + 1, 0)
            final_reader = score_free
            if has_q1:
                final_reader = score_free + 1
            for tile in cutlass.range(n_tiles, unroll=1):
                slot = tile % kv_stages
                kv_phase = (tile // kv_stages) & 1
                phase = tile & 1
                cute.arch.mbarrier_wait(k_ready + slot, kv_phase)
                ki = bk[None, None, None, slot]
                if tile > 0:
                    cute.arch.mbarrier_wait(final_reader, phase ^ 1)
                    tmem_after_wait()
                multiply(qk, q0, ki, score, False)
                commit_mma(score_ready)
                if has_q1:
                    cute.arch.mbarrier_wait(score_free, phase)
                    tmem_after_wait()
                    multiply(qk, q1, ki, score, False)
                    commit_mma(score_ready + 1)
                commit_mma(k_empty + slot)
            cute.arch.mbarrier_wait(final_reader, (n_tiles - 1) & 1)

        elif warp == 9 and leader:
            bv = pv_thr.make_fragment_B(sv)
            for tile in cutlass.range(n_tiles, unroll=1):
                slot = tile % kv_stages
                kv_phase = (tile // kv_stages) & 1
                phase = tile & 1
                cute.arch.mbarrier_wait(v_ready + slot, kv_phase)
                vi = bv[None, None, None, slot]
                cute.arch.mbarrier_wait(prob_ready, phase)
                tmem_after_wait()
                multiply(pv, prob0, vi, out0, tile > 0)
                commit_mma(out_ready)
                if has_q1:
                    cute.arch.mbarrier_wait(prob_ready + 1, phase)
                    tmem_after_wait()
                    multiply(pv, prob1, vi, out1, tile > 0)
                    commit_mma(out_ready + 1)
                commit_mma(v_empty + slot)

    @cute.jit
    def _consumer_tile_work(
        load_score,
        store_prob,
        load_out,
        store_out,
        score,
        prob0,
        prob1,
        out0,
        out1,
        so0,
        so1,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        warp_flags,
        certified,
        tid,
        warp,
        peer,
        s,
        n_tiles,
        last_cols,
        pair_idx,
        h,
        fixed_anchor: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
        weight_shift,
        packed_f32x2: cutlass.Constexpr = _PACKED_OFF,
        online_rescale_threshold: cutlass.Constexpr = 8.0,
        wide_safe_bounds: cutlass.Constexpr = _SAFE_BOUNDS_LEGACY,
        cta1_oob_skip: cutlass.Constexpr = False,
        head_selective_online: cutlass.Constexpr = False,
        online_mask_lo=None,
        online_mask_hi=None,
        poly_in_reg_guard: cutlass.Constexpr = False,
    ):
        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < s
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

        row_bad = cutlass.Boolean(False)
        head_in_range = cutlass.Boolean(False)
        if cutlass.const_expr(fixed_anchor and poly_chunks > 0 and not poly_in_reg_guard):
            head_in_range = certified[h] != 0
        head_is_online = None
        if cutlass.const_expr(head_selective_online):
            head_is_online = test_head_mask_bit(online_mask_lo, online_mask_hi, h) != Int32(0)
        if warp < 4:
            if cutlass.const_expr(cta1_oob_skip):
                if out_tile0 * M < s:
                    bad = update_rows(
                        tid,
                        n_tiles,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score,
                        prob0,
                        out0,
                        so0,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        head_in_range,
                        fixed_anchor,
                        poly_chunks,
                        weight_shift,
                        packed_f32x2,
                        online_rescale_threshold,
                        wide_safe_bounds,
                        head_selective_online,
                        head_is_online,
                        poly_in_reg_guard,
                    )
                    if cutlass.const_expr(fixed_anchor):
                        row_bad = bad & (out_tile0 * M + tid < s)
                else:
                    # Entire CTA tile (typically CTA1 on tail <= 128 rows) is OOB:
                    # satisfy 2-CTA MMA mbarriers in lockstep without TMEM/SFU/epilogue work.
                    for tile in cutlass.range(n_tiles, unroll=1):
                        phase = tile & 1
                        cute.arch.mbarrier_wait(score_ready, phase)
                        arrive_warp(score_free)
                        if tile > 0:
                            cute.arch.mbarrier_wait(out_ready, phase ^ 1)
                        arrive_warp(prob_ready)
                    cute.arch.mbarrier_wait(out_ready, (n_tiles - 1) & 1)
            else:
                bad = update_rows(
                    tid,
                    n_tiles,
                    last_cols,
                    load_score,
                    store_prob,
                    load_out,
                    store_out,
                    score,
                    prob0,
                    out0,
                    so0,
                    score_ready,
                    score_free,
                    prob_ready,
                    out_ready,
                    head_in_range,
                    fixed_anchor,
                    poly_chunks,
                    weight_shift,
                    packed_f32x2,
                    online_rescale_threshold,
                    wide_safe_bounds,
                    head_selective_online,
                    head_is_online,
                    poly_in_reg_guard,
                )
                if cutlass.const_expr(fixed_anchor):
                    row_bad = bad & (out_tile0 * M + tid < s)
        elif has_q1:
            row = tid - ROW_THREADS
            if cutlass.const_expr(cta1_oob_skip):
                if out_tile1 * M < s:
                    bad = update_rows(
                        row,
                        n_tiles,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score,
                        prob1,
                        out1,
                        so1,
                        score_ready + 1,
                        score_free + 1,
                        prob_ready + 1,
                        out_ready + 1,
                        head_in_range,
                        fixed_anchor,
                        poly_chunks,
                        weight_shift,
                        packed_f32x2,
                        online_rescale_threshold,
                        wide_safe_bounds,
                        head_selective_online,
                        head_is_online,
                        poly_in_reg_guard,
                    )
                    if cutlass.const_expr(fixed_anchor):
                        row_bad = bad & (out_tile1 * M + row < s)
                else:
                    # Entire CTA1 q_tile1 (256 < tail_rows <= 384, e.g. S=37757) is OOB:
                    # satisfy 2-CTA MMA mbarriers (+1) in lockstep without TMEM/SFU/epilogue work.
                    for tile in cutlass.range(n_tiles, unroll=1):
                        phase = tile & 1
                        cute.arch.mbarrier_wait(score_ready + 1, phase)
                        arrive_warp(score_free + 1)
                        if tile > 0:
                            cute.arch.mbarrier_wait(out_ready + 1, phase ^ 1)
                        arrive_warp(prob_ready + 1)
                    cute.arch.mbarrier_wait(out_ready + 1, (n_tiles - 1) & 1)
            else:
                bad = update_rows(
                    row,
                    n_tiles,
                    last_cols,
                    load_score,
                    store_prob,
                    load_out,
                    store_out,
                    score,
                    prob1,
                    out1,
                    so1,
                    score_ready + 1,
                    score_free + 1,
                    prob_ready + 1,
                    out_ready + 1,
                    head_in_range,
                    fixed_anchor,
                    poly_chunks,
                    weight_shift,
                    packed_f32x2,
                    online_rescale_threshold,
                    wide_safe_bounds,
                    head_selective_online,
                    head_is_online,
                    poly_in_reg_guard,
                )
                if cutlass.const_expr(fixed_anchor):
                    row_bad = bad & (out_tile1 * M + row < s)
        if cutlass.const_expr(fixed_anchor):
            retry_warp = cute.arch.vote_any_sync(row_bad)
            with cute.arch.elect_one():
                warp_flags[warp] = Int32(retry_warp)
        NamedBarrier(1, 288).arrive()

    @cute.jit
    def pass1_body(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        weight_shift,
        fixed_anchor: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
        tail_last_sched: cutlass.Constexpr,
        packed_f32x2: cutlass.Constexpr,
        l2_hints: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
        online_rescale_threshold: cutlass.Constexpr,
        wide_safe_bounds: cutlass.Constexpr,
        cta1_oob_skip: cutlass.Constexpr,
        group_tiles: Int32,
        num_heads: Int32,
        head_selective_online: cutlass.Constexpr = False,
        online_mask_lo=None,
        online_mask_hi=None,
        poly_in_reg_guard: cutlass.Constexpr = False,
    ):
        s_q = tq.tma_tensor.shape[0]
        s_k = tk.tma_tensor.shape[0]
        if cutlass.const_expr(tail_last_sched):
            x, _, _ = cute.arch.block_idx()
            cluster_idx = x // 2
            peer = x % 2
            tail_rows = s_q - (group_tiles - Int32(1)) * Int32(CLUSTER_M)
            has_short_tail = (group_tiles > Int32(1)) & (tail_rows <= Int32(PAIR_M))
            main_per_head = group_tiles - Int32(1) if has_short_tail else group_tiles
            main_clusters = num_heads * main_per_head
            is_tail = has_short_tail & (cluster_idx >= main_clusters)
            h = (cluster_idx - main_clusters) if is_tail else (cluster_idx // main_per_head)
            pair_idx = main_per_head if is_tail else (cluster_idx % main_per_head)
        else:
            x, h, _ = cute.arch.block_idx()
            pair_idx = x // 2
            peer = x % 2

        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
        n_tiles = cute.ceil_div(s_k, N)
        # Compute any_retry global address once at entry so it dominates all regions.
        # In self_reset_pass2 mode, certified holds the dedicated 0-initialized reset_state
        # buffer ([internal_any_retry, pass2_done_ctas, ...]), so no pre-Pass-1 reset kernel
        # launch is needed.
        if cutlass.const_expr(self_reset_pass2):
            any_retry_addr = certified.iterator.toint()  # pyrefly: ignore[missing-attribute]
        else:
            any_retry_addr = (
                flags.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(flags.shape[0] - 2) * 4
            )

        arena = SmemAllocator()
        base = arena.allocate_array(Int32, 1)
        free_bar = arena.allocate_array(Int64, 1)
        q_ready = arena.allocate_array(Int64, 2)
        k_ready = arena.allocate_array(Int64, kv_stages)
        k_empty = arena.allocate_array(Int64, kv_stages)
        v_ready = arena.allocate_array(Int64, kv_stages)
        v_empty = arena.allocate_array(Int64, kv_stages)
        score_ready = arena.allocate_array(Int64, 2)
        score_free = arena.allocate_array(Int64, 2)
        prob_ready = arena.allocate_array(Int64, 2)
        out_ready = arena.allocate_array(Int64, 2)
        warp_flags = cute.make_tensor(arena.allocate_array(Int32, 8), cute.make_layout(8))
        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(q_ready + i, 1)
                    cute.arch.mbarrier_init(score_ready + i, 1)
                    cute.arch.mbarrier_init(score_free + i, 8)
                    cute.arch.mbarrier_init(prob_ready + i, 8)
                    cute.arch.mbarrier_init(out_ready + i, 1)
                for i in cutlass.range_constexpr(kv_stages):
                    cute.arch.mbarrier_init(k_ready + i, 1)
                    cute.arch.mbarrier_init(k_empty + i, 1)
                    cute.arch.mbarrier_init(v_ready + i, 1)
                    cute.arch.mbarrier_init(v_empty + i, 1)

        allocator = TmemAllocator(
            base,
            barrier_for_retrieve=NamedBarrier(2, BLOCK_THREADS),
            allocator_warp_id=8,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=free_bar,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)

        sq = smem_tensor(arena, tq.smem_layout)
        sk = smem_tensor(arena, tk.smem_layout)
        sv = smem_tensor(arena, tv.smem_layout)
        so0 = cute.make_tensor(
            cute.recast_ptr(sq.iterator, to.smem_layout.inner, BFloat16),
            to.smem_layout.outer,
        )
        so1 = cute.make_tensor(
            cute.recast_ptr(sq[None, None, None, 1].iterator, to.smem_layout.inner, BFloat16),
            to.smem_layout.outer,
        )
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
        allocator.allocate(512)
        allocator.wait_for_alloc()
        tmem = allocator.retrieve_ptr(Float32)

        qk_thr = qk.get_slice(peer)
        pv_thr = pv.get_slice(peer)
        c_layout = qk.make_fragment_C(qk.partition_shape_C((PAIR_M, N))).layout
        p_layout = pv.make_fragment_A(pv.partition_shape_A((PAIR_M, N))).layout
        o_layout = pv.make_fragment_C(pv.partition_shape_C((PAIR_M, D))).layout
        score = cute.make_tensor(tmem, c_layout)
        prob0 = cute.make_tensor(cute.recast_ptr(tmem + N, dtype=BFloat16), p_layout)
        prob1 = cute.make_tensor(cute.recast_ptr(tmem + N + N // 2, dtype=BFloat16), p_layout)
        out0 = cute.make_tensor(tmem + 2 * N, o_layout)
        out1 = cute.make_tensor(tmem + 2 * N + D, o_layout)

        if warp >= 8:
            cute.arch.setmaxregister_decrease(40)
            _producer_tile_work(
                qk,
                pv,
                qk_thr,
                pv_thr,
                tq,
                tk,
                tv,
                to,
                sq,
                sk,
                sv,
                so0,
                so1,
                score,
                prob0,
                prob1,
                out0,
                out1,
                q_ready,
                k_ready,
                k_empty,
                v_ready,
                v_empty,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                warp_flags,
                flags,
                any_retry_addr,
                warp,
                peer,
                leader,
                s_q,
                n_tiles,
                pair_idx,
                h,
                fixed_anchor,
                group_tiles,
                l2_hints,
                kv_stages,
            )
        else:
            cute.arch.setmaxregister_increase(232)
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = s_k - (n_tiles - 1) * N
            _consumer_tile_work(
                load_score,
                store_prob,
                load_out,
                store_out,
                score,
                prob0,
                prob1,
                out0,
                out1,
                so0,
                so1,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                warp_flags,
                certified,
                tid,
                warp,
                peer,
                s_q,
                n_tiles,
                last_cols,
                pair_idx,
                h,
                fixed_anchor,
                poly_chunks,
                weight_shift,
                packed_f32x2,
                online_rescale_threshold,
                wide_safe_bounds,
                cta1_oob_skip,
                head_selective_online,
                online_mask_lo,
                online_mask_hi,
                poly_in_reg_guard,
            )

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.jit
    def pass2_persistent_body(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        cluster_id,
        peer,
        group_tiles,
        total_clusters,
        num_clusters,
        l2_hints: cutlass.Constexpr = _L2_OFF,
        kv_stages: cutlass.Constexpr = KV_STAGES,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
        s_q = tq.tma_tensor.shape[0]
        s_k = tk.tma_tensor.shape[0]
        n_tiles = cute.ceil_div(s_k, N)

        arena = SmemAllocator()
        base = arena.allocate_array(Int32, 1)
        free_bar = arena.allocate_array(Int64, 1)
        q_ready = arena.allocate_array(Int64, 2)
        k_ready = arena.allocate_array(Int64, kv_stages)
        k_empty = arena.allocate_array(Int64, kv_stages)
        v_ready = arena.allocate_array(Int64, kv_stages)
        v_empty = arena.allocate_array(Int64, kv_stages)
        score_ready = arena.allocate_array(Int64, 2)
        score_free = arena.allocate_array(Int64, 2)
        prob_ready = arena.allocate_array(Int64, 2)
        out_ready = arena.allocate_array(Int64, 2)

        allocator = TmemAllocator(
            base,
            barrier_for_retrieve=NamedBarrier(2, BLOCK_THREADS),
            allocator_warp_id=8,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=free_bar,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)

        sq = smem_tensor(arena, tq.smem_layout)
        sk = smem_tensor(arena, tk.smem_layout)
        sv = smem_tensor(arena, tv.smem_layout)
        so0 = cute.make_tensor(
            cute.recast_ptr(sq.iterator, to.smem_layout.inner, BFloat16),
            to.smem_layout.outer,
        )
        so1 = cute.make_tensor(
            cute.recast_ptr(sq[None, None, None, 1].iterator, to.smem_layout.inner, BFloat16),
            to.smem_layout.outer,
        )
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
        allocator.allocate(512)
        allocator.wait_for_alloc()
        tmem = allocator.retrieve_ptr(Float32)

        qk_thr = qk.get_slice(peer)
        pv_thr = pv.get_slice(peer)
        c_layout = qk.make_fragment_C(qk.partition_shape_C((PAIR_M, N))).layout
        p_layout = pv.make_fragment_A(pv.partition_shape_A((PAIR_M, N))).layout
        o_layout = pv.make_fragment_C(pv.partition_shape_C((PAIR_M, D))).layout
        score = cute.make_tensor(tmem, c_layout)
        prob0 = cute.make_tensor(cute.recast_ptr(tmem + N, dtype=BFloat16), p_layout)
        prob1 = cute.make_tensor(cute.recast_ptr(tmem + N + N // 2, dtype=BFloat16), p_layout)
        out0 = cute.make_tensor(tmem + 2 * N, o_layout)
        out1 = cute.make_tensor(tmem + 2 * N + D, o_layout)

        # Keep producer (warp >= 8, 40 regs) and consumer (warp < 8, 232 regs) loops strictly
        # separated so ptxas never merges their live register ranges across persistent iterations.
        if warp >= 8:
            cute.arch.setmaxregister_decrease(40)
            for tile_idx in cutlass.range(cluster_id, total_clusters, num_clusters, unroll=1):
                base_slot = tile_idx * 2
                if (flags[base_slot] | flags[base_slot + 1]) != 0:
                    pair_idx = tile_idx % group_tiles
                    h = tile_idx // group_tiles
                    if warp == 8:
                        with cute.arch.elect_one():
                            for i in cutlass.range_constexpr(2):
                                cute.arch.mbarrier_init(q_ready + i, 1)
                                cute.arch.mbarrier_init(score_ready + i, 1)
                                cute.arch.mbarrier_init(score_free + i, 8)
                                cute.arch.mbarrier_init(prob_ready + i, 8)
                                cute.arch.mbarrier_init(out_ready + i, 1)
                            for i in cutlass.range_constexpr(kv_stages):
                                cute.arch.mbarrier_init(k_ready + i, 1)
                                cute.arch.mbarrier_init(k_empty + i, 1)
                                cute.arch.mbarrier_init(v_ready + i, 1)
                                cute.arch.mbarrier_init(v_empty + i, 1)
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

                    _producer_tile_work(
                        qk,
                        pv,
                        qk_thr,
                        pv_thr,
                        tq,
                        tk,
                        tv,
                        to,
                        sq,
                        sk,
                        sv,
                        so0,
                        so1,
                        score,
                        prob0,
                        prob1,
                        out0,
                        out1,
                        q_ready,
                        k_ready,
                        k_empty,
                        v_ready,
                        v_empty,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        flags,
                        flags,
                        Int64(0),
                        warp,
                        peer,
                        leader,
                        s_q,
                        n_tiles,
                        pair_idx,
                        h,
                        False,
                        group_tiles,
                        l2_hints,
                        kv_stages,
                    )
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
                    if warp == 8:
                        with cute.arch.elect_one():
                            for i in cutlass.range_constexpr(2):
                                mbarrier_inval(q_ready + i)
                                mbarrier_inval(score_ready + i)
                                mbarrier_inval(score_free + i)
                                mbarrier_inval(prob_ready + i)
                                mbarrier_inval(out_ready + i)
                            for i in cutlass.range_constexpr(kv_stages):
                                mbarrier_inval(k_ready + i)
                                mbarrier_inval(k_empty + i)
                                mbarrier_inval(v_ready + i)
                                mbarrier_inval(v_empty + i)
        else:
            cute.arch.setmaxregister_increase(232)
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = s_k - (n_tiles - 1) * N
            for tile_idx in cutlass.range(cluster_id, total_clusters, num_clusters, unroll=1):
                base_slot = tile_idx * 2
                if (flags[base_slot] | flags[base_slot + 1]) != 0:
                    pair_idx = tile_idx % group_tiles
                    h = tile_idx // group_tiles
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

                    _consumer_tile_work(
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score,
                        prob0,
                        prob1,
                        out0,
                        out1,
                        so0,
                        so1,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        flags,
                        certified,
                        tid,
                        warp,
                        peer,
                        s_q,
                        n_tiles,
                        last_cols,
                        pair_idx,
                        h,
                        False,
                        0,
                        0,
                        _PACKED_OFF,
                    )
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_cute_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        weight_shift: cutlass.Constexpr,
        fixed_anchor: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
        tail_last_sched: cutlass.Constexpr,
        packed_f32x2: cutlass.Constexpr,
        l2_hints: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
        online_rescale_threshold: cutlass.Constexpr,
        wide_safe_bounds: cutlass.Constexpr,
        cta1_oob_skip: cutlass.Constexpr,
        group_tiles: Int32,
        num_heads: Int32,
        poly_in_reg_guard: cutlass.Constexpr = False,
    ):
        pass1_body(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            weight_shift,
            fixed_anchor,
            poly_chunks,
            tail_last_sched,
            packed_f32x2,
            l2_hints,
            kv_stages,
            self_reset_pass2,
            online_rescale_threshold,
            wide_safe_bounds,
            cta1_oob_skip,
            group_tiles,
            num_heads,
            False,
            None,
            None,
            poly_in_reg_guard,
        )

    @cute.kernel
    def h3_dit_attn_cute_rt_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        weight_shift: Float32,
        fixed_anchor: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
        tail_last_sched: cutlass.Constexpr,
        packed_f32x2: cutlass.Constexpr,
        l2_hints: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
        online_rescale_threshold: cutlass.Constexpr,
        wide_safe_bounds: cutlass.Constexpr,
        cta1_oob_skip: cutlass.Constexpr,
        group_tiles: Int32,
        num_heads: Int32,
        poly_in_reg_guard: cutlass.Constexpr = False,
    ):
        pass1_body(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            weight_shift,
            fixed_anchor,
            poly_chunks,
            tail_last_sched,
            packed_f32x2,
            l2_hints,
            kv_stages,
            self_reset_pass2,
            online_rescale_threshold,
            wide_safe_bounds,
            cta1_oob_skip,
            group_tiles,
            num_heads,
            False,
            None,
            None,
            poly_in_reg_guard,
        )

    @cute.kernel
    def h3_dit_attn_cute_head_mask_rt_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        weight_shift: Float32,
        online_mask_lo: Int32,
        online_mask_hi: Int32,
        poly_chunks: cutlass.Constexpr,
        tail_last_sched: cutlass.Constexpr,
        packed_f32x2: cutlass.Constexpr,
        l2_hints: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
        online_rescale_threshold: cutlass.Constexpr,
        wide_safe_bounds: cutlass.Constexpr,
        cta1_oob_skip: cutlass.Constexpr,
        group_tiles: Int32,
        num_heads: Int32,
        poly_in_reg_guard: cutlass.Constexpr = False,
    ):
        """Single-launch 2-CTA Pass-1 routing heads selected by 64-bit bitmask to online8."""
        pass1_body(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            weight_shift,
            True,
            poly_chunks,
            tail_last_sched,
            packed_f32x2,
            l2_hints,
            kv_stages,
            self_reset_pass2,
            online_rescale_threshold,
            wide_safe_bounds,
            cta1_oob_skip,
            group_tiles,
            num_heads,
            True,
            online_mask_lo,
            online_mask_hi,
            poly_in_reg_guard,
        )

    @cute.kernel
    def h3_dit_attn_cute_pass2_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        l2_hints: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
        group_tiles: Int32,
        total_clusters: Int32,
        num_clusters: Int32,
        preserve_flags_on_noop: cutlass.Constexpr = False,
    ):
        bx, _, _ = cute.arch.block_idx()
        cluster_id = bx // 2
        peer = bx % 2
        any_retry_idx = 2 * total_clusters
        # Both CTAs read the identical scalar any_retry flag before entering any collective path.
        if cutlass.const_expr(self_reset_pass2):
            any_retry = certified[0]
            if any_retry != 0:
                tid, _, _ = cute.arch.thread_idx()
                if cutlass.const_expr(not preserve_flags_on_noop):
                    if bx == 0 and tid == 0:
                        flags[any_retry_idx] = Int32(1)
                        flags[any_retry_idx + 1] = Int32(1)
                has_work = Int32(0)
                for scan in cutlass.range(cluster_id, total_clusters, num_clusters, unroll=1):
                    base_slot = scan * 2
                    has_work |= flags[base_slot] | flags[base_slot + 1]
                if has_work != 0:
                    pass2_persistent_body(
                        qk,
                        pv,
                        cluster_layout,
                        tq,
                        tk,
                        tv,
                        to,
                        flags,
                        certified,
                        cluster_id,
                        peer,
                        group_tiles,
                        total_clusters,
                        num_clusters,
                        l2_hints,
                        kv_stages,
                    )
                cute.arch.sync_threads()
                if tid == 0:
                    done_addr = (
                        certified.iterator.toint() + Int64(4)  # pyrefly: ignore[missing-attribute]
                    )
                    prev = atomic_add_global_acq_rel_i32(done_addr, Int32(1))
                    if prev == Int32(2) * num_clusters - Int32(1):
                        certified[0] = Int32(0)
                        certified[1] = Int32(0)
            else:
                if cutlass.const_expr(not preserve_flags_on_noop):
                    tid, _, _ = cute.arch.thread_idx()
                    if bx == 0 and tid == 0:
                        flags[any_retry_idx] = Int32(0)
                        flags[any_retry_idx + 1] = Int32(0)
        else:
            if flags[any_retry_idx] != 0:
                tid, _, _ = cute.arch.thread_idx()
                if bx == 0 and tid == 0:
                    flags[any_retry_idx + 1] = flags[any_retry_idx + 1] + Int32(1)
                has_work = Int32(0)
                for scan in cutlass.range(cluster_id, total_clusters, num_clusters, unroll=1):
                    base_slot = scan * 2
                    has_work |= flags[base_slot] | flags[base_slot + 1]
                if has_work != 0:
                    pass2_persistent_body(
                        qk,
                        pv,
                        cluster_layout,
                        tq,
                        tk,
                        tv,
                        to,
                        flags,
                        certified,
                        cluster_id,
                        peer,
                        group_tiles,
                        total_clusters,
                        num_clusters,
                        l2_hints,
                        kv_stages,
                    )

    @cute.jit
    def _build_mma_and_tma(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        kv_stages: cutlass.Constexpr = KV_STAGES,
    ):
        qk = bw.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.TWO,
            (PAIR_M, N),
            tcgen05.OperandSource.SMEM,
        )
        pv = bw.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.MN,
            Float32,
            tcgen05.CtaGroup.TWO,
            (PAIR_M, D),
            tcgen05.OperandSource.TMEM,
        )
        cluster_layout = cute.tiled_divide(cute.make_layout(CLUSTER), (qk.thr_id,))
        qsk = bw.make_smem_layout_a(qk, (PAIR_M, N, D), BFloat16, 2)
        ksk = bw.make_smem_layout_b(qk, (PAIR_M, N, D), BFloat16, kv_stages)
        vsk = bw.make_smem_layout_b(pv, (PAIR_M, D, N), BFloat16, kv_stages)
        osk = cute.tile_to_shape(
            bw.make_smem_layout_atom(
                bw.get_smem_layout_atom_ab(OperandMajorMode.K, BFloat16, (M, D)),
                BFloat16,
            ),
            (M, D),
            order=(0, 1),
        )
        mq = cute.make_tensor(q.iterator, cute.select(q.layout, mode=[0, 2, 1]))
        mk = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[0, 2, 1]))
        mv = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[2, 0, 1]))
        mo = cute.make_tensor(out.iterator, cute.select(out.layout, mode=[0, 2, 1]))
        load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tq = cute.nvgpu.make_tiled_tma_atom_A(
            load, mq, qsk, (PAIR_M, N, D), qk, cluster_layout.shape
        )
        tk = cute.nvgpu.make_tiled_tma_atom_B(
            load, mk, ksk, (PAIR_M, N, D), qk, cluster_layout.shape
        )
        tv = cute.nvgpu.make_tiled_tma_atom_B(
            load, mv, vsk, (PAIR_M, D, N), pv, cluster_layout.shape
        )
        to = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mo, osk, (M, D))
        return qk, pv, cluster_layout, tq, tk, tv, to

    @cute.jit
    def _launch_dit_attn(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        partials: cute.Tensor,
        certified: cute.Tensor,
        stream,
        weight_shift: cutlass.Constexpr,
        norm_limit_sq: cutlass.Constexpr,
        pass2_budget: cutlass.Constexpr,
        q_row_stride: cutlass.Constexpr,
        k_row_stride: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
        tail_last_sched: cutlass.Constexpr,
        skip_norm_when_no_poly: cutlass.Constexpr,
        packed_f32x2: cutlass.Constexpr,
        l2_hints: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
        single_pass_online: cutlass.Constexpr,
        online_rescale_threshold: cutlass.Constexpr,
        wide_safe_bounds: cutlass.Constexpr,
        cta1_oob_skip: cutlass.Constexpr,
        poly_in_reg_guard: cutlass.Constexpr = False,
    ):
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out, kv_stages)
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        if cutlass.const_expr(not single_pass_online):
            if cutlass.const_expr(
                (poly_chunks == 0 or poly_in_reg_guard) and skip_norm_when_no_poly
            ):
                if cutlass.const_expr(not self_reset_pass2):
                    h3_dit_attn_reset_flags_cute(certified, flags).launch(
                        grid=(1, 1, 1), block=(32, 1, 1), stream=stream
                    )
            else:
                h3_dit_attn_norm_partials_cute(q, k, partials, q_row_stride, k_row_stride).launch(
                    grid=(heads, partials.shape[2], 1), block=(NORM_THREADS, 1, 1), stream=stream
                )
                h3_dit_attn_certify_heads_cute(partials, certified, flags, norm_limit_sq).launch(
                    grid=(heads, 1, 1), block=(32, 1, 1), stream=stream
                )
        if cutlass.const_expr(tail_last_sched):
            pass1_grid = (2 * total_clusters, 1, 1)
        else:
            pass1_grid = (2 * group_tiles, heads, 1)
        h3_dit_attn_cute_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            weight_shift,
            not single_pass_online,
            poly_chunks,
            tail_last_sched,
            packed_f32x2,
            l2_hints,
            kv_stages,
            self_reset_pass2,
            online_rescale_threshold,
            wide_safe_bounds,
            cta1_oob_skip,
            group_tiles,
            Int32(heads),
            poly_in_reg_guard,
        ).launch(
            grid=pass1_grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        if cutlass.const_expr(not single_pass_online):
            pass2_grid = (2 * pass2_clusters, 1, 1)
            h3_dit_attn_cute_pass2_kernel(
                qk,
                pv,
                cluster_layout,
                tq,
                tk,
                tv,
                to,
                flags,
                certified,
                l2_hints,
                kv_stages,
                self_reset_pass2,
                group_tiles,
                total_clusters,
                pass2_clusters,
            ).launch(
                grid=pass2_grid,
                block=(BLOCK_THREADS, 1, 1),
                cluster=CLUSTER,
                stream=stream,
                min_blocks_per_mp=1,
            )

    @cute.jit
    def _launch_dit_attn_rt_ws(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        partials: cute.Tensor,
        certified: cute.Tensor,
        weight_shift: Float32,
        norm_limit_sq: Float32,
        stream,
        pass2_budget: cutlass.Constexpr,
        q_row_stride: cutlass.Constexpr,
        k_row_stride: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
        tail_last_sched: cutlass.Constexpr,
        skip_norm_when_no_poly: cutlass.Constexpr,
        packed_f32x2: cutlass.Constexpr,
        l2_hints: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
        single_pass_online: cutlass.Constexpr,
        online_rescale_threshold: cutlass.Constexpr,
        wide_safe_bounds: cutlass.Constexpr,
        cta1_oob_skip: cutlass.Constexpr,
        poly_in_reg_guard: cutlass.Constexpr = False,
    ):
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out, kv_stages)
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        if cutlass.const_expr(not single_pass_online):
            if cutlass.const_expr(
                (poly_chunks == 0 or poly_in_reg_guard) and skip_norm_when_no_poly
            ):
                if cutlass.const_expr(not self_reset_pass2):
                    h3_dit_attn_reset_flags_cute(certified, flags).launch(
                        grid=(1, 1, 1), block=(32, 1, 1), stream=stream
                    )
            else:
                h3_dit_attn_norm_partials_cute(q, k, partials, q_row_stride, k_row_stride).launch(
                    grid=(heads, partials.shape[2], 1), block=(NORM_THREADS, 1, 1), stream=stream
                )
                h3_dit_attn_certify_heads_rt_cute(partials, certified, flags, norm_limit_sq).launch(
                    grid=(heads, 1, 1), block=(32, 1, 1), stream=stream
                )
        if cutlass.const_expr(tail_last_sched):
            pass1_grid = (2 * total_clusters, 1, 1)
        else:
            pass1_grid = (2 * group_tiles, heads, 1)
        h3_dit_attn_cute_rt_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            weight_shift,
            not single_pass_online,
            poly_chunks,
            tail_last_sched,
            packed_f32x2,
            l2_hints,
            kv_stages,
            self_reset_pass2,
            online_rescale_threshold,
            wide_safe_bounds,
            cta1_oob_skip,
            group_tiles,
            Int32(heads),
            poly_in_reg_guard,
        ).launch(
            grid=pass1_grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        if cutlass.const_expr(not single_pass_online):
            pass2_grid = (2 * pass2_clusters, 1, 1)
            h3_dit_attn_cute_pass2_kernel(
                qk,
                pv,
                cluster_layout,
                tq,
                tk,
                tv,
                to,
                flags,
                certified,
                l2_hints,
                kv_stages,
                self_reset_pass2,
                group_tiles,
                total_clusters,
                pass2_clusters,
            ).launch(
                grid=pass2_grid,
                block=(BLOCK_THREADS, 1, 1),
                cluster=CLUSTER,
                stream=stream,
                min_blocks_per_mp=1,
            )

    @cute.jit
    def _launch_dit_attn_head_mask_rt_ws(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        weight_shift: Float32,
        online_mask_lo: Int32,
        online_mask_hi: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
        tail_last_sched: cutlass.Constexpr,
        packed_f32x2: cutlass.Constexpr,
        l2_hints: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
        self_reset_pass2: cutlass.Constexpr,
        online_rescale_threshold: cutlass.Constexpr,
        wide_safe_bounds: cutlass.Constexpr,
        cta1_oob_skip: cutlass.Constexpr,
        poly_in_reg_guard: cutlass.Constexpr = False,
    ):
        """Launch single-grid head-selective Pass-1 (online on masked heads, fixed-anchor on rest) + Pass-2."""
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out, kv_stages)
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        if cutlass.const_expr(not self_reset_pass2):
            h3_dit_attn_reset_flags_cute(certified, flags).launch(
                grid=(1, 1, 1), block=(32, 1, 1), stream=stream
            )
        if cutlass.const_expr(tail_last_sched):
            pass1_grid = (2 * total_clusters, 1, 1)
        else:
            pass1_grid = (2 * group_tiles, heads, 1)
        h3_dit_attn_cute_head_mask_rt_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            weight_shift,
            online_mask_lo,
            online_mask_hi,
            poly_chunks,
            tail_last_sched,
            packed_f32x2,
            l2_hints,
            kv_stages,
            self_reset_pass2,
            online_rescale_threshold,
            wide_safe_bounds,
            cta1_oob_skip,
            group_tiles,
            Int32(heads),
            poly_in_reg_guard,
        ).launch(
            grid=pass1_grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        pass2_grid = (2 * pass2_clusters, 1, 1)
        h3_dit_attn_cute_pass2_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            l2_hints,
            kv_stages,
            self_reset_pass2,
            group_tiles,
            total_clusters,
            pass2_clusters,
        ).launch(
            grid=pass2_grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_dit_attn_rt_precomp_ws(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        precomp_norm: cute.Tensor,
        certified: cute.Tensor,
        weight_shift: Float32,
        norm_limit_sq: Float32,
        stream,
        pass2_budget: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
        tail_last_sched: cutlass.Constexpr,
        packed_f32x2: cutlass.Constexpr,
        l2_hints: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
        online_rescale_threshold: cutlass.Constexpr,
        wide_safe_bounds: cutlass.Constexpr,
        cta1_oob_skip: cutlass.Constexpr,
    ):
        """Zero-HBM precomputed-norm Pass-1 (unguarded fast normal_exp2_pair + chunk16) + Pass-2."""
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out, kv_stages)
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        h3_dit_attn_certify_precomp_rt_cute(precomp_norm, certified, flags, norm_limit_sq).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )
        if cutlass.const_expr(tail_last_sched):
            pass1_grid = (2 * total_clusters, 1, 1)
        else:
            pass1_grid = (2 * group_tiles, heads, 1)
        h3_dit_attn_cute_rt_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            weight_shift,
            True,
            poly_chunks,
            tail_last_sched,
            packed_f32x2,
            l2_hints,
            kv_stages,
            False,
            online_rescale_threshold,
            wide_safe_bounds,
            cta1_oob_skip,
            group_tiles,
            Int32(heads),
            False,
        ).launch(
            grid=pass1_grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        pass2_grid = (2 * pass2_clusters, 1, 1)
        h3_dit_attn_cute_pass2_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            l2_hints,
            kv_stages,
            False,
            group_tiles,
            total_clusters,
            pass2_clusters,
        ).launch(
            grid=pass2_grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_dit_attn_head_mask_rt_precomp_ws(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        precomp_norm: cute.Tensor,
        certified: cute.Tensor,
        weight_shift: Float32,
        norm_limit_sq: Float32,
        online_mask_lo: Int32,
        online_mask_hi: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
        tail_last_sched: cutlass.Constexpr,
        packed_f32x2: cutlass.Constexpr,
        l2_hints: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
        online_rescale_threshold: cutlass.Constexpr,
        wide_safe_bounds: cutlass.Constexpr,
        cta1_oob_skip: cutlass.Constexpr,
    ):
        """Zero-HBM precomputed-norm head-selective Pass-1 + Pass-2."""
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out, kv_stages)
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        h3_dit_attn_certify_precomp_rt_cute(precomp_norm, certified, flags, norm_limit_sq).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )
        if cutlass.const_expr(tail_last_sched):
            pass1_grid = (2 * total_clusters, 1, 1)
        else:
            pass1_grid = (2 * group_tiles, heads, 1)
        h3_dit_attn_cute_head_mask_rt_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            weight_shift,
            online_mask_lo,
            online_mask_hi,
            poly_chunks,
            tail_last_sched,
            packed_f32x2,
            l2_hints,
            kv_stages,
            False,
            online_rescale_threshold,
            wide_safe_bounds,
            cta1_oob_skip,
            group_tiles,
            Int32(heads),
            False,
        ).launch(
            grid=pass1_grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        pass2_grid = (2 * pass2_clusters, 1, 1)
        h3_dit_attn_cute_pass2_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            l2_hints,
            kv_stages,
            False,
            group_tiles,
            total_clusters,
            pass2_clusters,
        ).launch(
            grid=pass2_grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_dit_attn_head_mask_rt_norm_ws(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        partials: cute.Tensor,
        certified: cute.Tensor,
        weight_shift: Float32,
        norm_limit_sq: Float32,
        online_mask_lo: Int32,
        online_mask_hi: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        q_row_stride: cutlass.Constexpr,
        k_row_stride: cutlass.Constexpr,
        poly_chunks: cutlass.Constexpr,
        tail_last_sched: cutlass.Constexpr,
        packed_f32x2: cutlass.Constexpr,
        l2_hints: cutlass.Constexpr,
        kv_stages: cutlass.Constexpr,
        online_rescale_threshold: cutlass.Constexpr,
        wide_safe_bounds: cutlass.Constexpr,
        cta1_oob_skip: cutlass.Constexpr,
    ):
        """Norm-certified head-selective Pass-1 + Pass-2."""
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out, kv_stages)
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        h3_dit_attn_norm_partials_cute(q, k, partials, q_row_stride, k_row_stride).launch(
            grid=(heads, partials.shape[2], 1), block=(NORM_THREADS, 1, 1), stream=stream
        )
        h3_dit_attn_certify_heads_rt_cute(partials, certified, flags, norm_limit_sq).launch(
            grid=(heads, 1, 1), block=(32, 1, 1), stream=stream
        )
        if cutlass.const_expr(tail_last_sched):
            pass1_grid = (2 * total_clusters, 1, 1)
        else:
            pass1_grid = (2 * group_tiles, heads, 1)
        h3_dit_attn_cute_head_mask_rt_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            weight_shift,
            online_mask_lo,
            online_mask_hi,
            poly_chunks,
            tail_last_sched,
            packed_f32x2,
            l2_hints,
            kv_stages,
            False,
            online_rescale_threshold,
            wide_safe_bounds,
            cta1_oob_skip,
            group_tiles,
            Int32(heads),
            False,
        ).launch(
            grid=pass1_grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        pass2_grid = (2 * pass2_clusters, 1, 1)
        h3_dit_attn_cute_pass2_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            l2_hints,
            kv_stages,
            False,
            group_tiles,
            total_clusters,
            pass2_clusters,
        ).launch(
            grid=pass2_grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )


_compiled: dict[tuple[object, ...], object] = {}
_LIVE_CACHES: weakref.WeakSet["H3DitAttnCuteCache"] = weakref.WeakSet()
_DEFAULT_CACHES: dict[int, "H3DitAttnCuteCache"] = {}


def _split_mask_i32(mask: int) -> tuple[int, int]:
    """Split a 64-bit unsigned head bitmask into two signed 32-bit ints ``(lo, hi)``."""
    masked = int(mask) & 0xFFFFFFFFFFFFFFFF
    lo = masked & 0xFFFFFFFF
    hi = (masked >> 32) & 0xFFFFFFFF
    if lo >= 0x80000000:
        lo -= 0x100000000
    if hi >= 0x80000000:
        hi -= 0x100000000
    return lo, hi


def head_indices_to_mask(heads: list[int] | tuple[int, ...] | set[int]) -> int:
    """Pack a collection of head indices ``0 <= head < 64`` into a 64-bit integer bitmask."""
    mask = 0
    for head in heads:
        head_idx = int(head)
        if not (0 <= head_idx < 64):
            raise ValueError(f"Head index out of 64-bit mask range [0, 64): {head_idx}")
        mask |= 1 << head_idx
    return mask


def get_compile_count() -> int:
    """Return number of cached compiled kernel variants (for compile/recompile audits)."""
    return len(_compiled)


def get_compiled_keys() -> list[tuple[object, ...]]:
    """Return a snapshot of all currently cached compile keys."""
    return list(_compiled.keys())


def clear_compiled_cache() -> None:
    """Clear compiled kernel cache (used by compile-time audit benchmarks)."""
    _compiled.clear()


def _is_supported_device(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is None:
        return torch.cuda.get_device_capability() in _SUPPORTED_CAPABILITIES
    return device.type == "cuda" and torch.cuda.get_device_capability(device) in (
        _SUPPORTED_CAPABILITIES
    )


def dit_attn_cute_available(
    device: torch.device | None = None,
    *,
    capability: tuple[int, int] | None = None,
) -> bool:
    """Return True when the Blackwell SM100/SM103 CuTe-DSL 2-CTA attention kernel can run."""
    if not _CUTE_DSL_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    if capability is None:
        capability = (
            torch.cuda.get_device_capability()
            if device is None
            else torch.cuda.get_device_capability(device)
        )
    return capability in _SUPPORTED_CAPABILITIES and cute_dsl_target_matches(capability)


def _device_pass2_clusters(device: torch.device) -> int:
    """Return the active 2-CTA cluster budget for one Pass-2 wave on ``device``."""
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, num_sms // 2)


def _compute_weight_shift(kv_len: int) -> int:
    """Return the fixed-anchor softmax exponent shift for ``kv_len`` keys."""
    return (kv_len - 1).bit_length() + 3


def compute_weight_shift(kv_len: int) -> int:
    """Public helper returning the fixed-anchor softmax exponent shift for ``kv_len`` keys."""
    return _compute_weight_shift(kv_len)


def decode_flagged_cta_slot(slot: int, group_tiles: int) -> tuple[int, int, int]:
    """Decode ``cta_slot = (h * group_tiles + pair_idx) * 2 + peer`` into ``(head, pair_idx, peer)``."""
    cluster_idx = int(slot) // 2
    peer = int(slot) % 2
    head = cluster_idx // int(group_tiles)
    pair_idx = cluster_idx % int(group_tiles)
    return head, pair_idx, peer


def _compute_norm_limit_sq(weight_shift: int | float) -> float:
    """Return the squared Cauchy-Schwarz norm limit bounding shifted scores to [-120, 120]."""
    headroom = _CERT_EXP_BOUND - abs(float(weight_shift))
    if headroom <= 0.0:
        return 0.0
    limit_sq = (headroom / (_CERT_MARGIN * SCALE_LOG2)) ** 2
    assert math.isfinite(limit_sq) and limit_sq > 0.0
    return limit_sq


def _use_polynomial_for_capability(capability: tuple[int, int]) -> bool:
    """Return whether Pass-1 fixed-anchor softmax supports degree-6 FFMA2 exp2f chunks on ``capability``."""
    return capability == (10, 0) or capability == (10, 3)


def _resolve_poly_chunks(
    capability: tuple[int, int],
    use_polynomial: bool | None,
    poly_chunks: int | None,
) -> int:
    """Resolve polynomial chunk count in ``0..4`` (native-exp2 default ``0``)."""
    if poly_chunks is not None:
        n_chunks = int(poly_chunks)
        if n_chunks not in _POLY_CHUNK_MAP:
            raise ValueError(
                f"poly_chunks must be one of {sorted(_POLY_CHUNK_MAP)}, got {poly_chunks!r}."
            )
        return n_chunks
    use_poly = False if use_polynomial is None else bool(use_polynomial)
    return 2 if use_poly else 0


def resolve_safe_bounds_mode(wide_safe_bounds: bool | str | int) -> int:
    """Resolve fixed-anchor denominator safety bounds into ``0`` (legacy), ``1`` (wide), ``2`` (ultra)."""
    if isinstance(wide_safe_bounds, bool):
        return _SAFE_BOUNDS_WIDE if wide_safe_bounds else _SAFE_BOUNDS_LEGACY
    if isinstance(wide_safe_bounds, int):
        if wide_safe_bounds in (_SAFE_BOUNDS_LEGACY, _SAFE_BOUNDS_WIDE, _SAFE_BOUNDS_ULTRA):
            return wide_safe_bounds
        raise ValueError(f"Unsupported wide_safe_bounds int code: {wide_safe_bounds!r}.")
    mode = str(wide_safe_bounds).strip().lower()
    if mode in ("legacy", "false", "0", "off", "default"):
        return _SAFE_BOUNDS_LEGACY
    if mode in ("wide", "wide_b1", "true", "1"):
        return _SAFE_BOUNDS_WIDE
    if mode in ("ultra", "wide_ultra", "fp32_max", "2"):
        return _SAFE_BOUNDS_ULTRA
    raise ValueError(
        "wide_safe_bounds must be bool or one of ('legacy', 'wide', 'ultra'), "
        f"got {wide_safe_bounds!r}."
    )


def get_safe_bounds_limits(mode: bool | str | int) -> tuple[float, float]:
    """Return ``(safe_min, safe_max)`` denominator limits for ``mode``."""
    resolved = resolve_safe_bounds_mode(mode)
    if resolved == _SAFE_BOUNDS_ULTRA:
        return (_SAFE_TOTAL_MIN_ULTRA, _SAFE_TOTAL_MAX_ULTRA)
    if resolved == _SAFE_BOUNDS_WIDE:
        return (_SAFE_TOTAL_MIN_WIDE, _SAFE_TOTAL_MAX_WIDE)
    return (_SAFE_TOTAL_MIN_LEGACY, _SAFE_TOTAL_MAX_LEGACY)


def _normalize_shd_view(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return a 32-byte-aligned ``[S, H, 128]`` view of ``[1, S, H, 128]`` and its row stride.

    Preserves contiguous ``[1, S, H, 128]`` tensors and head-sliced views whose
    ``stride(1)`` is a multiple of ``D`` with ``stride(2) == D`` and ``stride(3) == 1``.
    """
    if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[3] != D:
        raise ValueError(f"Expected [1, S, H, {D}] tensor, got {tuple(tensor.shape)}.")
    seq_len, heads = tensor.shape[1], tensor.shape[2]
    if (
        tensor.stride(3) == 1
        and tensor.stride(2) == D
        and (tensor.stride(1) % D) == 0
        and tensor.stride(1) >= heads * D
        and (tensor.data_ptr() & 31) == 0
    ):
        row_stride = tensor.stride(1)
        return torch.as_strided(tensor, (seq_len, heads, D), (row_stride, D, 1)), row_stride
    contig = tensor.contiguous()
    if (contig.data_ptr() & 31) != 0:
        contig = contig.clone()
    row_stride = heads * D
    return contig.squeeze(0), row_stride


def _resolve_packed_mode(packed_f32x2: bool | str | int) -> int:
    if isinstance(packed_f32x2, bool):
        return _PACKED_PIPE4 if packed_f32x2 else _PACKED_OFF
    if isinstance(packed_f32x2, int):
        if packed_f32x2 in (_PACKED_OFF, _PACKED_PIPE4, _PACKED_CHUNK16):
            return packed_f32x2
        raise ValueError(f"Unsupported packed_f32x2 int code: {packed_f32x2!r}.")
    mode = str(packed_f32x2).strip().lower()
    if mode in ("off", "false", "0", "none"):
        return _PACKED_OFF
    if mode in ("pipe4", "true", "1"):
        return _PACKED_PIPE4
    if mode in ("chunk16", "2"):
        return _PACKED_CHUNK16
    raise ValueError(
        f"packed_f32x2 must be bool or one of ('off', 'pipe4', 'chunk16'), got {packed_f32x2!r}."
    )


def _resolve_l2_mode(l2_hints: bool | str | int) -> int:
    if isinstance(l2_hints, bool):
        return _L2_ALL if l2_hints else _L2_OFF
    if isinstance(l2_hints, int):
        if l2_hints in (_L2_OFF, _L2_QO_FIRST, _L2_ALL):
            return l2_hints
        raise ValueError(f"Unsupported l2_hints int code: {l2_hints!r}.")
    mode = str(l2_hints).strip().lower()
    if mode in ("off", "false", "0", "none"):
        return _L2_OFF
    if mode in ("qo_first", "qo", "1"):
        return _L2_QO_FIRST
    if mode in ("all", "true", "2"):
        return _L2_ALL
    raise ValueError(
        f"l2_hints must be bool or one of ('off', 'qo_first', 'all'), got {l2_hints!r}."
    )


def allocate_workspace(
    device: torch.device, total_clusters: int, heads: int, norm_tiles: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate per-call flags, norm partials, and head-certification scratch buffers."""
    flags = torch.zeros((2 * total_clusters + 2,), dtype=torch.int32, device=device)
    partials = torch.empty((heads, 2, norm_tiles), dtype=torch.float32, device=device)
    certified = torch.zeros((heads,), dtype=torch.int32, device=device)
    return flags, partials, certified


class H3DitAttnCuteCache:
    """Reusable grow-only workspace and tail-length cache for ``dit_attn_cute``.

    Maintains one high-water contiguous scratch allocation per ``(device_index, heads)``
    so varying sequence lengths reuse existing buffers without accumulating allocations.
    Call ``cleanup()`` (or module-level ``h3_dit_attn_cute_cleanup()``) on pipeline
    sleep or teardown to release retained GPU buffers.
    """

    def __init__(self) -> None:
        self.workspaces: dict[
            tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self.tail_lengths: dict[tuple[int, int], torch.Tensor] = {}
        self.last_flags: torch.Tensor | None = None
        self.last_certified: torch.Tensor | None = None
        self._self_reset_state: dict[tuple[int, int, int], torch.Tensor] = {}
        _LIVE_CACHES.add(self)

    def get_workspace(
        self, device: torch.device, total_clusters: int, heads: int, norm_tiles: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return stream-isolated scratch views for ``(device, stream, total_clusters, heads, norm_tiles)``."""
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        flags_len = 2 * total_clusters + 2
        partials_numel = heads * 2 * norm_tiles
        key = (dev_idx, stream_ptr, heads)
        ws = self.workspaces.get(key)
        if ws is None:
            flags_buf, partials_buf, certified_buf = allocate_workspace(
                device, total_clusters, heads, norm_tiles
            )
            ws = (flags_buf, partials_buf.reshape(-1), certified_buf)
            self.workspaces[key] = ws
        else:
            flags_buf, partials_buf, certified_buf = ws
            if flags_buf.numel() < flags_len or partials_buf.numel() < partials_numel:
                if flags_buf.numel() < flags_len:
                    flags_buf = torch.zeros((flags_len,), dtype=torch.int32, device=device)
                if partials_buf.numel() < partials_numel:
                    partials_buf = torch.empty(
                        (partials_numel,), dtype=torch.float32, device=device
                    )
                ws = (flags_buf, partials_buf, certified_buf)
                self.workspaces[key] = ws
        flags = flags_buf[:flags_len]
        partials = partials_buf[:partials_numel].view(heads, 2, norm_tiles)
        self.last_flags = flags
        self.last_certified = certified_buf
        return flags, partials, certified_buf

    def get_tail_lengths(self, device: torch.device, valid_keys: int) -> torch.Tensor:
        """Return a cached 1-element int32 tensor ``[valid_keys]`` on ``device``."""
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = (dev_idx, valid_keys)
        tensor = self.tail_lengths.get(key)
        if tensor is None:
            tensor = torch.tensor([valid_keys], dtype=torch.int32, device=device)
            self.tail_lengths[key] = tensor
        return tensor

    def cleanup(self) -> None:
        """Release all cached GPU workspaces, tail-length tensors, and diagnostic views."""
        self.workspaces.clear()
        self.tail_lengths.clear()
        self.last_flags = None
        self.last_certified = None
        self._self_reset_state.clear()


def h3_dit_attn_cute_cleanup() -> None:
    """Release all retained GPU scratch buffers across live ``H3DitAttnCuteCache`` instances."""
    for cache in list(_LIVE_CACHES):
        cache.cleanup()
    _DEFAULT_CACHES.clear()


def _get_self_reset_state(
    device: torch.device,
    heads: int,
    workspace_provider: DitAttnWorkspaceProvider | None,
) -> torch.Tensor:
    """Return a dedicated zero-initialized int32[heads] self-reset state buffer.

    Isolated from ``certified`` and independent of sequence-length slicing so mixed
    ``poly_chunks`` / variable-length runs reusing one ``H3DitAttnCuteCache`` never
    collide. Index 0 holds ``internal_any_retry``, index 1 holds ``pass2_done_ctas``.
    """
    if workspace_provider is None:
        return torch.zeros((heads,), dtype=torch.int32, device=device)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    store: dict[tuple[int, int, int], torch.Tensor] | None = getattr(
        workspace_provider, "_self_reset_state", None
    )
    if store is None:
        store = {}
        setattr(workspace_provider, "_self_reset_state", store)
    key = (dev_idx, stream_ptr, heads)
    buf = store.get(key)
    if buf is None:
        buf = torch.zeros((heads,), dtype=torch.int32, device=device)
        store[key] = buf
    return buf


def resolve_compile_config(
    capability: tuple[int, int],
    heads: int,
    *,
    use_polynomial: bool | None = None,
    poly_chunks: int | None = None,
    runtime_weight_shift: bool = True,
    tail_last_sched: bool = False,
    skip_norm_when_no_poly: bool = True,
    skip_norm_with_poly: bool = False,
    use_precomp_norm: bool = False,
    packed_f32x2: bool | str | int = "chunk16",
    l2_hints: bool | str | int = False,
    kv_stages: int = KV_STAGES,
    self_reset_pass2: bool = True,
    single_pass_online: bool = False,
    online_rescale_threshold: float = DEFAULT_ONLINE_RESCALE_THRESHOLD,
    wide_safe_bounds: bool | str | int = False,
    cta1_oob_skip: bool = False,
    head_selective_online: bool = False,
) -> dict[str, int | float | bool]:
    """Pure-CPU resolver for CuTe-DSL compile specialization and launch topology.

    When ``use_polynomial is None and poly_chunks is None``, selects native exp2
    (``poly_chunks=0``), whether or not precomputed norms are supplied.
    """
    if int(kv_stages) not in _VALID_KV_STAGES:
        raise ValueError(f"kv_stages must be one of {_VALID_KV_STAGES}, got {kv_stages!r}.")
    resolved_kv_stages = int(kv_stages)
    eff_single_pass = bool(single_pass_online)
    eff_head_selective = (not eff_single_pass) and bool(head_selective_online)
    if eff_single_pass:
        resolved_poly = 0
    elif use_polynomial is None and poly_chunks is None:
        resolved_poly = 0
    else:
        resolved_poly = _resolve_poly_chunks(capability, use_polynomial, poly_chunks)
    eff_use_precomp_norm = bool(resolved_poly > 0 and bool(use_precomp_norm))
    eff_poly_in_reg_guard = bool(
        resolved_poly > 0 and (not eff_use_precomp_norm) and bool(skip_norm_with_poly)
    )
    eff_skip_norm = (
        True
        if (eff_single_pass or (eff_head_selective and resolved_poly == 0))
        else bool(
            skip_norm_when_no_poly
            and (resolved_poly == 0 or eff_poly_in_reg_guard)
            and (not eff_use_precomp_norm)
        )
    )
    raw_packed = _resolve_packed_mode(packed_f32x2)
    eff_packed_mode = (
        _PACKED_OFF if (resolved_poly > 0 and raw_packed == _PACKED_PIPE4) else raw_packed
    )
    eff_l2_mode = _resolve_l2_mode(l2_hints)
    eff_self_reset = (
        False
        if eff_single_pass
        else bool(
            self_reset_pass2 and eff_skip_norm and (not eff_use_precomp_norm) and int(heads) >= 2
        )
    )
    eff_online_thresh = (
        float(online_rescale_threshold) if (eff_single_pass or eff_head_selective) else 8.0
    )
    eff_wide_bounds = (
        _SAFE_BOUNDS_LEGACY if eff_single_pass else resolve_safe_bounds_mode(wide_safe_bounds)
    )
    eff_tail_last = bool(tail_last_sched)
    eff_cta1_oob_skip = bool(cta1_oob_skip)
    eff_rt_ws = True if (eff_head_selective or eff_use_precomp_norm) else bool(runtime_weight_shift)
    launches_norm_partials = (
        (not eff_single_pass) and (not eff_skip_norm) and (not eff_use_precomp_norm)
    )
    launches_certify_precomp = (not eff_single_pass) and eff_use_precomp_norm
    launches_reset_flags = (
        (not eff_single_pass)
        and (not launches_norm_partials)
        and (not launches_certify_precomp)
        and (not eff_self_reset)
    )
    launches_pass2 = not eff_single_pass
    return {
        "resolved_kv_stages": resolved_kv_stages,
        "eff_single_pass": eff_single_pass,
        "eff_head_selective": eff_head_selective,
        "resolved_poly": resolved_poly,
        "eff_use_precomp_norm": eff_use_precomp_norm,
        "eff_poly_in_reg_guard": eff_poly_in_reg_guard,
        "eff_skip_norm": eff_skip_norm,
        "eff_packed_mode": eff_packed_mode,
        "eff_l2_mode": eff_l2_mode,
        "eff_self_reset": eff_self_reset,
        "eff_online_thresh": eff_online_thresh,
        "eff_wide_bounds": eff_wide_bounds,
        "eff_tail_last": eff_tail_last,
        "eff_cta1_oob_skip": eff_cta1_oob_skip,
        "eff_rt_ws": eff_rt_ws,
        "launches_norm_partials": launches_norm_partials,
        "launches_certify_precomp": launches_certify_precomp,
        "launches_reset_flags": launches_reset_flags,
        "launches_pass2": launches_pass2,
    }


def _get_compiled(
    device: torch.device,
    weight_shift: int,
    heads: int,
    q_row_stride: int,
    k_row_stride: int,
    v_row_stride: int,
    o_row_stride: int,
    *,
    use_polynomial: bool | None = None,
    poly_chunks: int | None = None,
    runtime_weight_shift: bool = True,
    tail_last_sched: bool = False,
    skip_norm_when_no_poly: bool = True,
    skip_norm_with_poly: bool = False,
    use_precomp_norm: bool = False,
    packed_f32x2: bool | str | int = "chunk16",
    l2_hints: bool | str | int = False,
    kv_stages: int = KV_STAGES,
    self_reset_pass2: bool = True,
    single_pass_online: bool = False,
    online_rescale_threshold: float = DEFAULT_ONLINE_RESCALE_THRESHOLD,
    wide_safe_bounds: bool | str | int = False,
    cta1_oob_skip: bool = False,
    head_selective_online: bool = False,
):
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    cfg = resolve_compile_config(
        capability,
        heads,
        use_polynomial=use_polynomial,
        poly_chunks=poly_chunks,
        runtime_weight_shift=runtime_weight_shift,
        tail_last_sched=tail_last_sched,
        skip_norm_when_no_poly=skip_norm_when_no_poly,
        skip_norm_with_poly=skip_norm_with_poly,
        use_precomp_norm=use_precomp_norm,
        packed_f32x2=packed_f32x2,
        l2_hints=l2_hints,
        kv_stages=kv_stages,
        self_reset_pass2=self_reset_pass2,
        single_pass_online=single_pass_online,
        online_rescale_threshold=online_rescale_threshold,
        wide_safe_bounds=wide_safe_bounds,
        cta1_oob_skip=cta1_oob_skip,
        head_selective_online=head_selective_online,
    )
    resolved_kv_stages = int(cfg["resolved_kv_stages"])
    eff_single_pass = bool(cfg["eff_single_pass"])
    eff_head_selective = bool(cfg["eff_head_selective"])
    resolved_poly = int(cfg["resolved_poly"])
    eff_use_precomp_norm = bool(cfg["eff_use_precomp_norm"])
    eff_poly_in_reg_guard = bool(cfg["eff_poly_in_reg_guard"])
    eff_skip_norm = bool(cfg["eff_skip_norm"])
    eff_packed_mode = int(cfg["eff_packed_mode"])
    eff_l2_mode = int(cfg["eff_l2_mode"])
    eff_self_reset = bool(cfg["eff_self_reset"])
    eff_online_thresh = float(cfg["eff_online_thresh"])
    eff_wide_bounds = int(cfg["eff_wide_bounds"])
    eff_tail_last = bool(cfg["eff_tail_last"])
    eff_cta1_oob_skip = bool(cfg["eff_cta1_oob_skip"])
    eff_rt_ws = bool(cfg["eff_rt_ws"])
    launches_norm_partials = bool(cfg["launches_norm_partials"])
    ws_key = None if (eff_rt_ws or eff_single_pass) else weight_shift
    key = (
        device_idx,
        capability,
        pass2_budget,
        ws_key,
        heads,
        q_row_stride,
        k_row_stride,
        v_row_stride,
        o_row_stride,
        resolved_poly,
        eff_use_precomp_norm,
        eff_poly_in_reg_guard,
        eff_rt_ws,
        eff_tail_last,
        eff_skip_norm,
        eff_packed_mode,
        eff_l2_mode,
        resolved_kv_stages,
        eff_self_reset,
        eff_single_pass,
        eff_online_thresh,
        eff_wide_bounds,
        eff_cta1_oob_skip,
        eff_head_selective,
    )
    code = _compiled.get(key)
    if code is None:
        norm_limit_sq = _compute_norm_limit_sq(weight_shift)
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            assert cute is not None
            s_q = cute.sym_int()
            s_k = cute.sym_int()
            flags_len = cute.sym_int()
            norm_tiles = cute.sym_int()
            q_f = make_fake_tensor(
                BFloat16, (s_q, heads, D), stride=(q_row_stride, D, 1), assumed_align=32
            )
            k_f = make_fake_tensor(
                BFloat16, (s_k, heads, D), stride=(k_row_stride, D, 1), assumed_align=32
            )
            v_f = make_fake_tensor(
                BFloat16, (s_k, heads, D), stride=(v_row_stride, D, 1), assumed_align=32
            )
            o_f = make_fake_tensor(
                BFloat16, (s_q, heads, D), stride=(o_row_stride, D, 1), assumed_align=32
            )
            flags_f = make_fake_tensor(Int32, (flags_len,), stride=(1,), assumed_align=32)
            partials_f = make_fake_compact_tensor(
                Float32, (heads, 2, norm_tiles), stride_order=(2, 1, 0), assumed_align=32
            )
            precomp_f = make_fake_tensor(Float32, (2, heads), stride=(heads, 1), assumed_align=4)
            certified_f = make_fake_tensor(Int32, (heads,), stride=(1,), assumed_align=32)
            fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            if eff_head_selective:
                if eff_use_precomp_norm:
                    code = cute.compile(
                        _launch_dit_attn_head_mask_rt_precomp_ws,
                        q_f,
                        k_f,
                        v_f,
                        o_f,
                        flags_f,
                        precomp_f,
                        certified_f,
                        Float32(weight_shift),
                        Float32(norm_limit_sq),
                        Int32(0),
                        Int32(0),
                        fake_stream,
                        pass2_budget,
                        resolved_poly,
                        eff_tail_last,
                        eff_packed_mode,
                        eff_l2_mode,
                        resolved_kv_stages,
                        eff_online_thresh,
                        eff_wide_bounds,
                        eff_cta1_oob_skip,
                        options="--enable-tvm-ffi",
                    )
                elif launches_norm_partials:
                    code = cute.compile(
                        _launch_dit_attn_head_mask_rt_norm_ws,
                        q_f,
                        k_f,
                        v_f,
                        o_f,
                        flags_f,
                        partials_f,
                        certified_f,
                        Float32(weight_shift),
                        Float32(norm_limit_sq),
                        Int32(0),
                        Int32(0),
                        fake_stream,
                        pass2_budget,
                        q_row_stride,
                        k_row_stride,
                        resolved_poly,
                        eff_tail_last,
                        eff_packed_mode,
                        eff_l2_mode,
                        resolved_kv_stages,
                        eff_online_thresh,
                        eff_wide_bounds,
                        eff_cta1_oob_skip,
                        options="--enable-tvm-ffi",
                    )
                else:
                    code = cute.compile(
                        _launch_dit_attn_head_mask_rt_ws,
                        q_f,
                        k_f,
                        v_f,
                        o_f,
                        flags_f,
                        certified_f,
                        Float32(weight_shift),
                        Int32(0),
                        Int32(0),
                        fake_stream,
                        pass2_budget,
                        resolved_poly,
                        eff_tail_last,
                        eff_packed_mode,
                        eff_l2_mode,
                        resolved_kv_stages,
                        eff_self_reset,
                        eff_online_thresh,
                        eff_wide_bounds,
                        eff_cta1_oob_skip,
                        eff_poly_in_reg_guard,
                        options="--enable-tvm-ffi",
                    )
            elif eff_use_precomp_norm:
                code = cute.compile(
                    _launch_dit_attn_rt_precomp_ws,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    flags_f,
                    precomp_f,
                    certified_f,
                    Float32(weight_shift),
                    Float32(norm_limit_sq),
                    fake_stream,
                    pass2_budget,
                    resolved_poly,
                    eff_tail_last,
                    eff_packed_mode,
                    eff_l2_mode,
                    resolved_kv_stages,
                    eff_online_thresh,
                    eff_wide_bounds,
                    eff_cta1_oob_skip,
                    options="--enable-tvm-ffi",
                )
            elif eff_rt_ws:
                code = cute.compile(
                    _launch_dit_attn_rt_ws,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    flags_f,
                    partials_f,
                    certified_f,
                    Float32(weight_shift),
                    Float32(norm_limit_sq),
                    fake_stream,
                    pass2_budget,
                    q_row_stride,
                    k_row_stride,
                    resolved_poly,
                    eff_tail_last,
                    eff_skip_norm,
                    eff_packed_mode,
                    eff_l2_mode,
                    resolved_kv_stages,
                    eff_self_reset,
                    eff_single_pass,
                    eff_online_thresh,
                    eff_wide_bounds,
                    eff_cta1_oob_skip,
                    eff_poly_in_reg_guard,
                    options="--enable-tvm-ffi",
                )
            else:
                code = cute.compile(
                    _launch_dit_attn,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    flags_f,
                    partials_f,
                    certified_f,
                    fake_stream,
                    weight_shift,
                    norm_limit_sq,
                    pass2_budget,
                    q_row_stride,
                    k_row_stride,
                    resolved_poly,
                    eff_tail_last,
                    eff_skip_norm,
                    eff_packed_mode,
                    eff_l2_mode,
                    resolved_kv_stages,
                    eff_self_reset,
                    eff_single_pass,
                    eff_online_thresh,
                    eff_wide_bounds,
                    eff_cta1_oob_skip,
                    eff_poly_in_reg_guard,
                    options="--enable-tvm-ffi",
                )
            _compiled[key] = code
    return code


@_no_grad()
def run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    workspace_provider: DitAttnWorkspaceProvider | None = None,
    return_flags: bool = False,
    use_polynomial: bool | None = None,
    poly_chunks: int | None = None,
    runtime_weight_shift: bool = True,
    tail_last_sched: bool = False,
    skip_norm_when_no_poly: bool = True,
    skip_norm_with_poly: bool = False,
    packed_f32x2: bool | str | int = "chunk16",
    l2_hints: bool | str | int = False,
    kv_stages: int = KV_STAGES,
    self_reset_pass2: bool = True,
    single_pass_online: bool = False,
    online_rescale_threshold: float = DEFAULT_ONLINE_RESCALE_THRESHOLD,
    wide_safe_bounds: bool | str | int = False,
    weight_shift_bias: float = 0.0,
    cta1_oob_skip: bool = False,
    online_head_mask: int = 0,
    precomputed_head_norm_max: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Execute the SM100/SM103 2-CTA CuTe-DSL BF16 attention kernel into ``out``."""
    q_v, q_rs = _normalize_shd_view(q)
    k_v, k_rs = _normalize_shd_view(k)
    v_v, v_rs = _normalize_shd_view(v)
    o_v, o_rs = _normalize_shd_view(out)
    q_len, heads = q_v.shape[0], q_v.shape[1]
    kv_len = k_v.shape[0]
    if q_len < 1 or kv_len < 1 or heads < 1:
        raise ValueError(
            f"CuTe-DSL attention requires q_len, kv_len, heads >= 1, got {(q_len, kv_len, heads)}."
        )
    if k_v.shape[1] != heads or v_v.shape[0] != kv_len or v_v.shape[1] != heads:
        raise ValueError(
            f"Mismatched K/V shapes {tuple(k_v.shape)}, {tuple(v_v.shape)} for Q {tuple(q_v.shape)}."
        )
    if o_v.shape[0] != q_len or o_v.shape[1] != heads:
        raise ValueError(f"Mismatched out shape {tuple(o_v.shape)} for Q {tuple(q_v.shape)}.")

    full_head_mask = (1 << heads) - 1
    eff_mask = int(online_head_mask) & full_head_mask
    eff_single_pass = bool(single_pass_online)
    eff_head_selective = False
    if not eff_single_pass and eff_mask != 0:
        if eff_mask == full_head_mask:
            eff_single_pass = True
        else:
            eff_head_selective = True

    group_tiles = (q_len + CLUSTER_M - 1) // CLUSTER_M
    total_clusters = group_tiles * heads
    norm_tiles = (max(q_len, kv_len) + NORM_ROWS - 1) // NORM_ROWS
    base_ws = _compute_weight_shift(kv_len)
    eff_ws_float = float(base_ws) + float(weight_shift_bias)
    eff_ws_int = base_ws + int(round(weight_shift_bias))
    if workspace_provider is not None:
        flags, partials, certified = workspace_provider.get_workspace(
            q_v.device, total_clusters, heads, norm_tiles
        )
    else:
        flags, partials, certified = allocate_workspace(
            q_v.device, total_clusters, heads, norm_tiles
        )

    precomp_v: torch.Tensor | None = None
    if precomputed_head_norm_max is not None:
        if precomputed_head_norm_max.ndim != 2 or tuple(precomputed_head_norm_max.shape) != (
            2,
            heads,
        ):
            raise ValueError(
                f"precomputed_head_norm_max must have shape (2, {heads}), "
                f"got {tuple(precomputed_head_norm_max.shape)}."
            )
        if precomputed_head_norm_max.dtype != torch.float32:
            raise ValueError(
                f"precomputed_head_norm_max must be float32, got {precomputed_head_norm_max.dtype}."
            )
        if precomputed_head_norm_max.device != q_v.device:
            raise ValueError(
                f"precomputed_head_norm_max must be on {q_v.device}, "
                f"got {precomputed_head_norm_max.device}."
            )
        precomp_v = precomputed_head_norm_max.contiguous()

    capability = torch.cuda.get_device_capability(q_v.device)
    has_precomp = precomp_v is not None
    cfg = resolve_compile_config(
        capability,
        heads,
        use_polynomial=use_polynomial,
        poly_chunks=poly_chunks,
        runtime_weight_shift=True if (eff_head_selective or has_precomp) else runtime_weight_shift,
        tail_last_sched=tail_last_sched,
        skip_norm_when_no_poly=skip_norm_when_no_poly,
        skip_norm_with_poly=skip_norm_with_poly,
        use_precomp_norm=has_precomp,
        packed_f32x2=packed_f32x2,
        l2_hints=l2_hints,
        kv_stages=kv_stages,
        self_reset_pass2=self_reset_pass2,
        single_pass_online=eff_single_pass,
        online_rescale_threshold=online_rescale_threshold,
        wide_safe_bounds=wide_safe_bounds,
        cta1_oob_skip=cta1_oob_skip,
        head_selective_online=eff_head_selective,
    )
    eff_self_reset = bool(cfg["eff_self_reset"])
    eff_use_precomp_norm = bool(cfg["eff_use_precomp_norm"])
    eff_rt_ws = bool(cfg["eff_rt_ws"])
    launches_norm_partials = bool(cfg["launches_norm_partials"])

    cert_arg = (
        _get_self_reset_state(q_v.device, heads, workspace_provider)
        if eff_self_reset
        else certified
    )
    code = _get_compiled(
        q_v.device,
        eff_ws_int,
        heads,
        q_rs,
        k_rs,
        v_rs,
        o_rs,
        use_polynomial=use_polynomial,
        poly_chunks=poly_chunks,
        runtime_weight_shift=True if (eff_head_selective or has_precomp) else runtime_weight_shift,
        tail_last_sched=tail_last_sched,
        skip_norm_when_no_poly=skip_norm_when_no_poly,
        skip_norm_with_poly=skip_norm_with_poly,
        use_precomp_norm=has_precomp,
        packed_f32x2=packed_f32x2,
        l2_hints=l2_hints,
        kv_stages=kv_stages,
        self_reset_pass2=self_reset_pass2,
        single_pass_online=eff_single_pass,
        online_rescale_threshold=online_rescale_threshold,
        wide_safe_bounds=wide_safe_bounds,
        cta1_oob_skip=cta1_oob_skip,
        head_selective_online=eff_head_selective,
    )
    with torch.cuda.device(q_v.device):
        norm_limit_sq = _compute_norm_limit_sq(eff_ws_float)
        if eff_head_selective:
            mask_lo, mask_hi = _split_mask_i32(eff_mask)
            if eff_use_precomp_norm:
                assert precomp_v is not None
                code(
                    q_v,
                    k_v,
                    v_v,
                    o_v,
                    flags,
                    precomp_v,
                    cert_arg,
                    eff_ws_float,
                    float(norm_limit_sq),
                    mask_lo,
                    mask_hi,
                )
            elif launches_norm_partials:
                code(
                    q_v,
                    k_v,
                    v_v,
                    o_v,
                    flags,
                    partials,
                    cert_arg,
                    eff_ws_float,
                    float(norm_limit_sq),
                    mask_lo,
                    mask_hi,
                )
            else:
                code(
                    q_v,
                    k_v,
                    v_v,
                    o_v,
                    flags,
                    cert_arg,
                    eff_ws_float,
                    mask_lo,
                    mask_hi,
                )
        elif eff_use_precomp_norm:
            assert precomp_v is not None
            code(
                q_v,
                k_v,
                v_v,
                o_v,
                flags,
                precomp_v,
                cert_arg,
                eff_ws_float,
                float(norm_limit_sq),
            )
        elif eff_rt_ws:
            code(
                q_v,
                k_v,
                v_v,
                o_v,
                flags,
                partials,
                cert_arg,
                eff_ws_float,
                float(norm_limit_sq),
            )
        else:
            code(q_v, k_v, v_v, o_v, flags, partials, cert_arg)
    if (
        eff_single_pass
        and workspace_provider is not None
        and hasattr(workspace_provider, "last_flags")
    ):
        workspace_provider.last_flags = None
    if o_v.data_ptr() != out.data_ptr():
        out.copy_(o_v.unsqueeze(0))
    if return_flags:
        if eff_single_pass:
            return torch.zeros((2 * total_clusters + 2,), dtype=torch.int32, device=q_v.device)
        return flags
    return None


__all__ = [
    "CLUSTER_M",
    "D",
    "DEFAULT_ONLINE_RESCALE_THRESHOLD",
    "DitAttnWorkspaceProvider",
    "H3DitAttnCuteCache",
    "KV_STAGES",
    "M",
    "N",
    "PAIR_M",
    "SCALE",
    "allocate_workspace",
    "clear_compiled_cache",
    "compute_head_norm_max",
    "compute_weight_shift",
    "cute_dsl_target_matches",
    "decode_flagged_cta_slot",
    "dit_attn_cute_available",
    "get_compile_count",
    "get_compiled_keys",
    "get_safe_bounds_limits",
    "h3_dit_attn_cute_cleanup",
    "head_indices_to_mask",
    "resolve_compile_config",
    "resolve_safe_bounds_mode",
    "run",
]
