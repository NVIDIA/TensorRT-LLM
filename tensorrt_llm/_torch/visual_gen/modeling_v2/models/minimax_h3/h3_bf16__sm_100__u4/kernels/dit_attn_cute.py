# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for 4-GPU (Ulysses=4) SM100 BF16 hetero-FMHA / P2P-overlap path.

"""Blackwell SM100/SM103 CuTe-DSL 2-CTA BF16 dense self-attention kernel for MiniMax-H3.

Implements non-causal BF16 ``head_dim=128`` attention with 2-CTA ``tcgen05`` cluster MMA,
FP32 score and output accumulation, per-head Cauchy-Schwarz norm certification, guarded
fixed-anchor softmax with packed cubic-polynomial ``exp2`` on two of eight 16-element
chunks, and an exact adaptive online-softmax Pass-2 fallback per CTA pair whenever any valid
row denominator leaves ``[1e-20, 1e20]`` or produces a non-finite probe.

Round-4 production configuration (100% lossless dense BF16, 2 startup binaries total,
zero extra specialization keys for lengths, heads, or strides):
1. Pure 2D Pass-1 grid ``(2 * group_tiles, heads, 1)`` restoring ``baseline``'s hardware CTA
   head-locality and removing all 1D flattening / partial-head modulo overhead.
2. Default ``use_polynomial=True`` (``TRTLLM_H3_DIT_ATTN_USE_POLY=1``, 9.18M SM cycles vs
   9.98M for pure ``MUFU.EX2``) to minimize mixed-op GEMM+FMHA latency under SwPowerCap.
3. Default ``TRTLLM_H3_DIT_ATTN_STATIC_ZERO_LAUNCH=poly``: all 38/50 statically-certified
   layers run single-kernel 2D ``h3_dit_attn_cute_static_kernel`` (0 ``reset_flags``,
   0 ``pass2``, 0 ``norm_partials``, 0 ``warp_flags`` SMEM).
4. Default ``TRTLLM_H3_DIT_ATTN_RUNTIME_NATIVE=0`` (7 runtime layers [3, 36, 37, 38, 40, 43,
   44] run 2D ``poly_guarded``) and ``TRTLLM_H3_DIT_ATTN_HEAD_SELECTIVE=0`` (whole-layer
   FlashInfer on outlier layers L45..L49, eliminating ``index_select``/``index_copy_`` overhead).
"""

from __future__ import annotations

import json
import math
import operator
import os
import tempfile
import time
from typing import Any, Protocol, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger


def cute_dsl_target_matches(capability: tuple[int, int]) -> bool:
    """Return True when the active CUTLASS DSL target matches ``capability``."""
    if not IS_CUTLASS_DSL_AVAILABLE:
        return False
    major, minor = capability
    prefix = f"sm_{major}{minor}"
    try:
        from cutlass.cutlass_dsl import BaseDSL

        arch_name = str(BaseDSL._get_dsl().get_arch_enum().name).lower()
        return arch_name.startswith(prefix)
    except Exception:  # noqa: BLE001
        return capability in ((10, 0), (10, 3)) or get_sm_version() in (100, 103)


M = 128
N = 128
D = 128
KV_STAGES = 4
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

_SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))
_CERT_EXP_BOUND = 120
_CERT_MARGIN = 1.125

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
        # Head norm certification bounds exponents to [-120, 120].
        # Clamping to [-125, 126] keeps the integer exponent addition in normal FP32 range.
        f32 = Float32.mlir_type
        result = llvm.inline_asm(
            llvm.StructType.get_literal([f32, f32]),
            [x.ir_value(loc=loc, ip=ip), y.ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .f32 cx, cy;
                .reg .b64 input, rounded, fraction, poly, bias, c0, c1, c2, c3;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                max.f32 cx, $2, 0fC2FA0000;
                min.f32 cx, cx, 0f42FC0000;
                max.f32 cy, $3, 0fC2FA0000;
                min.f32 cy, cy, 0f42FC0000;
                mov.b64 input, {cx, cy};
                mov.b64 bias, 0x4b4000004b400000;
                mov.b64 c3, 0x3d650e813d650e81;
                mov.b64 c2, 0x3e7876a43e7876a4;
                mov.b64 c1, 0x3f3170613f317061;
                mov.b64 c0, 0x3f7ffb0d3f7ffb0d;
                add.rn.f32x2 rounded, input, bias;
                sub.rn.f32x2 fraction, rounded, bias;
                sub.rn.f32x2 fraction, input, fraction;
                fma.rn.f32x2 poly, c3, fraction, c2;
                fma.rn.f32x2 poly, poly, fraction, c1;
                fma.rn.f32x2 poly, poly, fraction, c0;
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
    def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
        """Pack two FP32 values into one little-endian BF16x2 ``u32`` (exact IEEE RN)."""
        return Uint32(
            _asm(
                T.i32(),
                [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_shared_v4(addr: Int32, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
            "r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_shared_v4(addr: Int32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def st_global_v4_l2ef(addr: Int64, v, *, loc=None, ip=None):
        """128-bit streaming global store with L1 bypass + L2 evict-first for remote NVLink peers."""
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, pol;\n}",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_global_v4_wb(addr: Int64, v, *, loc=None, ip=None):
        """128-bit L2-writeback global store for local-rank HBM output slices."""
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.wb.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @cute.kernel
    def h3_dit_attn_norm_partials_cute(
        q: cute.Tensor,
        k: cute.Tensor,
        partials: cute.Tensor,
        q_row_stride: Int32,
        k_row_stride: Int32,
    ):
        head, tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % NORM_LANES
        row_slot = tid // NORM_LANES
        rows_at_once = NORM_THREADS // NORM_LANES
        q_row_bytes = Int64(q_row_stride) * Int64(2)
        k_row_bytes = Int64(k_row_stride) * Int64(2)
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

    @cute.kernel
    def h3_dit_attn_certify_heads_cute(
        partials: cute.Tensor,
        certified: cute.Tensor,
        flags: cute.Tensor,
        limit_sq: Float32,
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
            certified[head] = Int32(norm_product <= limit_sq)
            # Zero the trailing any_retry flag and Pass-2 launch counter once before Pass 1.
            if head == 0:
                flags[flags.shape[0] - 2] = Int32(0)
                flags[flags.shape[0] - 1] = Int32(0)

    @cute.kernel
    def h3_dit_attn_reset_flags_cute(
        flags: cute.Tensor,
    ):
        flags[flags.shape[0] - 2] = Int32(0)
        flags[flags.shape[0] - 1] = Int32(0)

    @cute.kernel
    def h3_dit_attn_norm_partials_split_cute(
        q0: cute.Tensor,
        k0: cute.Tensor,
        q1: cute.Tensor,
        k1: cute.Tensor,
        partials: cute.Tensor,
        q0_row_stride: Int32,
        k0_row_stride: Int32,
        q1_row_stride: Int32,
        k1_row_stride: Int32,
    ):
        """Combined dual-chunk (e.g. 12+2 = 14 head) norm-partials kernel.

        Computes exact per-head squared L2 norm tile maxima for both split chunks
        ``(q0, k0)`` (heads ``[0, h0)``) and ``(q1, k1)`` (heads ``[h0, h0 + h1)``)
        in one full-occupancy launch with zero ``torch.cat`` copies.
        """
        head, tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % NORM_LANES
        row_slot = tid // NORM_LANES
        rows_at_once = NORM_THREADS // NORM_LANES
        h0 = Int32(q0.shape[1])

        q_base = Int64(0)
        k_base = Int64(0)
        q_row_bytes = Int64(0)
        k_row_bytes = Int64(0)
        s_q = Int32(0)
        s_k = Int32(0)
        if head < h0:
            head_lane_off = Int64(head * (D * 2) + lane * 32)
            q_base = q0.iterator.toint() + head_lane_off  # pyrefly: ignore[missing-attribute]
            k_base = k0.iterator.toint() + head_lane_off  # pyrefly: ignore[missing-attribute]
            q_row_bytes = Int64(q0_row_stride) * Int64(2)
            k_row_bytes = Int64(k0_row_stride) * Int64(2)
            s_q = Int32(q0.shape[0])
            s_k = Int32(k0.shape[0])
        else:
            h1_idx = head - h0
            head_lane_off = Int64(h1_idx * (D * 2) + lane * 32)
            q_base = q1.iterator.toint() + head_lane_off  # pyrefly: ignore[missing-attribute]
            k_base = k1.iterator.toint() + head_lane_off  # pyrefly: ignore[missing-attribute]
            q_row_bytes = Int64(q1_row_stride) * Int64(2)
            k_row_bytes = Int64(k1_row_stride) * Int64(2)
            s_q = Int32(q1.shape[0])
            s_k = Int32(k1.shape[0])

        q_max = Float32(0)
        k_max = Float32(0)
        for step in cutlass.range(NORM_ROWS // rows_at_once, unroll=2):
            row = tile * NORM_ROWS + step * rows_at_once + row_slot
            q_norm = Float32(0)
            k_norm = Float32(0)
            if row < s_q:
                q_off = Int64(row) * q_row_bytes
                qv = ld_stream_v8(q_base + q_off)
                qa0 = Float32(0)
                qa1 = Float32(0)
                for j in cutlass.range_constexpr(8):
                    qa0, qa1 = sumsq_bf16x2(qv[j], qa0, qa1)
                q_norm = qa0 + qa1
            if row < s_k:
                k_off = Int64(row) * k_row_bytes
                kv = ld_stream_v8(k_base + k_off)
                ka0 = Float32(0)
                ka1 = Float32(0)
                for j in cutlass.range_constexpr(8):
                    ka0, ka1 = sumsq_bf16x2(kv[j], ka0, ka1)
                k_norm = ka0 + ka1
            q_norm = cute.arch.warp_reduction(q_norm, operator.add, threads_in_group=NORM_LANES)
            k_norm = cute.arch.warp_reduction(k_norm, operator.add, threads_in_group=NORM_LANES)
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

    @cute.kernel
    def h3_dit_attn_certify_heads_split_cute(
        partials: cute.Tensor,
        certified0: cute.Tensor,
        certified1: cute.Tensor,
        flags0: cute.Tensor,
        flags1: cute.Tensor,
        limit_sq: Float32,
    ):
        """Combined dual-chunk head certification + simultaneous dual-chunk flag zeroing."""
        head, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        h0 = Int32(certified0.shape[0])
        q_max = Float32(0)
        k_max = Float32(0)
        for i in cutlass.range(tid, partials.shape[2], 32, unroll=1):
            q_max = cute.arch.fmax(q_max, partials[head, 0, i])
            k_max = cute.arch.fmax(k_max, partials[head, 1, i])
        q_max = cute.arch.warp_reduction(q_max, cute.arch.fmax)
        k_max = cute.arch.warp_reduction(k_max, cute.arch.fmax)
        if tid == 0:
            norm_product = (q_max + Float32(1)) * (k_max + Float32(1))
            is_cert = Int32(norm_product <= limit_sq)
            if head < h0:
                certified0[head] = is_cert
            else:
                certified1[head - h0] = is_cert
            if head == 0:
                flags0[flags0.shape[0] - 2] = Int32(0)
                flags0[flags0.shape[0] - 1] = Int32(0)
                flags1[flags1.shape[0] - 2] = Int32(0)
                flags1[flags1.shape[0] - 1] = Int32(0)

    @cute.kernel
    def h3_dit_attn_certify_heads_producer_cute(
        prod_partials: cute.Tensor,
        certified0: cute.Tensor,
        certified1: cute.Tensor,
        flags0: cute.Tensor,
        flags1: cute.Tensor,
        limit_sq: Float32,
        m_tiles0: Int32,
        m_tiles1: Int32,
        m_tiles2: Int32,
        m_tiles3: Int32,
    ):
        """Certify dual-chunk heads directly from producer-emitted per-rank M-tile norm maxima."""
        head, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        h0 = Int32(certified0.shape[0])
        q_max = Float32(0)
        k_max = Float32(0)
        for i in cutlass.range(tid, m_tiles0, 32, unroll=1):
            q_max = cute.arch.fmax(q_max, prod_partials[head, 0, 0, i])
            k_max = cute.arch.fmax(k_max, prod_partials[head, 1, 0, i])
        for i in cutlass.range(tid, m_tiles1, 32, unroll=1):
            q_max = cute.arch.fmax(q_max, prod_partials[head, 0, 1, i])
            k_max = cute.arch.fmax(k_max, prod_partials[head, 1, 1, i])
        for i in cutlass.range(tid, m_tiles2, 32, unroll=1):
            q_max = cute.arch.fmax(q_max, prod_partials[head, 0, 2, i])
            k_max = cute.arch.fmax(k_max, prod_partials[head, 1, 2, i])
        for i in cutlass.range(tid, m_tiles3, 32, unroll=1):
            q_max = cute.arch.fmax(q_max, prod_partials[head, 0, 3, i])
            k_max = cute.arch.fmax(k_max, prod_partials[head, 1, 3, i])
        q_max = cute.arch.warp_reduction(q_max, cute.arch.fmax)
        k_max = cute.arch.warp_reduction(k_max, cute.arch.fmax)
        if tid == 0:
            if not q_max < Float32.inf:
                q_max = Float32.inf
            if not k_max < Float32.inf:
                k_max = Float32.inf
            norm_product = (q_max + Float32(1)) * (k_max + Float32(1))
            is_cert = Int32(norm_product <= limit_sq)
            if head < h0:
                certified0[head] = is_cert
            else:
                certified1[head - h0] = is_cert
            if head == 0:
                flags0[flags0.shape[0] - 2] = Int32(0)
                flags0[flags0.shape[0] - 1] = Int32(0)
                flags1[flags1.shape[0] - 2] = Int32(0)
                flags1[flags1.shape[0] - 1] = Int32(0)

    @cute.jit
    def normal_exp2_chunk(values):
        weights = cute.make_rmem_tensor((WEIGHT_CHUNK,), Float32)
        for pair in cutlass.range_constexpr(WEIGHT_CHUNK // 2):
            col = pair * 2
            lo, hi = normal_exp2_pair(values[col], values[col + 1])
            weights[col] = lo
            weights[col + 1] = hi
        return weights.load()

    @cute.jit
    def fixed_weights(scores, probs, use_polynomial: cutlass.Constexpr, weight_shift: Float32):
        layout = cute.make_layout((WEIGHT_CHUNK, N // WEIGHT_CHUNK))
        score_chunks = cute.composition(scores, layout)
        prob_chunks = cute.composition(probs, layout)
        total = Float32(0)
        for chunk in cutlass.range_constexpr(N // WEIGHT_CHUNK):
            shifted = score_chunks[None, chunk].load() * SCALE_LOG2 - weight_shift
            if cutlass.const_expr(use_polynomial and chunk in (1, 5)):
                weights = normal_exp2_chunk(shifted)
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
    def upload(atom, src, dst, ready, leader, byte_count: cutlass.Constexpr):
        # In a CTA-group-2 TMA copy, both transfers complete on the leader barrier.
        if leader:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(ready, byte_count)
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
    def drain_ring(empty, count):
        for offset in cutlass.range_constexpr(KV_STAGES):
            next_tile = count + offset
            if next_tile >= KV_STAGES:
                slot = next_tile % KV_STAGES
                phase = ((next_tile // KV_STAGES) & 1) ^ 1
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
        use_poly: cutlass.Constexpr,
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
        weight_shift: Float32,
        anchor,
        total,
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
            tile_sum = fixed_weights(score_row, r_weights, use_poly, weight_shift)
        else:
            scores_flat = score_row.load()
            tile_max = scores_flat.reduce(cute.ReductionOp.MAX, anchor, reduction_profile=0)
            if tile == 0 or (tile_max - anchor) * SCALE_LOG2 > 8.0:
                new_anchor = tile_max
            shifted = (scores_flat - new_anchor) * SCALE_LOG2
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
                    (anchor - new_anchor) * SCALE_LOG2, fastmath=True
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
        use_polynomial: cutlass.Constexpr,
        weight_shift: Float32,
        always_certified: cutlass.Constexpr,
        check_row_bad: cutlass.Constexpr,
        stage_cyclic_smem: cutlass.Constexpr = False,
        so_base=None,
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

        if cutlass.const_expr(fixed_anchor):
            if cutlass.const_expr(use_polynomial):
                if cutlass.const_expr(always_certified):
                    for tile in cutlass.range(main_parts, unroll=1):
                        anchor, total = _update_rows_step(
                            tile,
                            False,
                            True,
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
                        )
                else:
                    if head_in_range:
                        for tile in cutlass.range(main_parts, unroll=1):
                            anchor, total = _update_rows_step(
                                tile,
                                False,
                                True,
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
                            )
                    else:
                        for tile in cutlass.range(main_parts, unroll=1):
                            anchor, total = _update_rows_step(
                                tile,
                                False,
                                False,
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
                            )
            else:
                for tile in cutlass.range(main_parts, unroll=1):
                    anchor, total = _update_rows_step(
                        tile,
                        False,
                        False,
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
                    )
        else:
            for tile in cutlass.range(main_parts, unroll=1):
                anchor, total = _update_rows_step(
                    tile,
                    False,
                    False,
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
                )

        if has_partial_last:
            anchor, total = _update_rows_step(
                parts - Int32(1),
                True,
                False,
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
            )

        cute.arch.mbarrier_wait(out_ready, (parts - 1) & 1)
        tmem_after_wait()
        final = cute.make_rmem_tensor(out_shape, Float32)
        cute.copy(load_out, src_out, final)
        cute.arch.fence_view_async_tmem_load()
        values = cute.composition(final, cute.make_layout((D,))).load()
        row_bad = cutlass.Boolean(False)
        if cutlass.const_expr(fixed_anchor and check_row_bad):
            numerator_probe = values.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)
            checked_sum = (total >= Float32(1e-20)) & (total <= Float32(1e20))
            finite_output = (numerator_probe < Float32.inf) & (numerator_probe > -Float32.inf)
            row_bad = ~(checked_sum & finite_output)
        if cutlass.const_expr(stage_cyclic_smem):
            scaled = cute.make_rmem_tensor((D,), Float32)
            scaled.store(values * cute.arch.rcp_approx(total))
            row_swiz = tid % 8
            row_smem = so_base + tid * 256
            for chunk16 in cutlass.range_constexpr(16):
                swiz_c = (chunk16 + row_swiz) % 16
                v4 = [
                    pack_bf16x2(scaled[8 * chunk16 + 2 * k], scaled[8 * chunk16 + 2 * k + 1])
                    for k in range(4)
                ]
                st_shared_v4(row_smem + swiz_c * 16, v4)
        else:
            bf = cute.make_rmem_tensor((D,), BFloat16)
            bf.store((values * cute.arch.rcp_approx(total)).to(BFloat16))
            cute.autovec_copy(bf, epilogue[tid, None])
            cute.arch.fence_proxy("async.shared", space="cta")
        return row_bad

    @cute.jit
    def _drain_smem_to_peers_v4(
        so_base: Int32,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        h: Int32,
        out_tile: Int32,
        s_q: Int32,
        local_tid: Int32,
    ):
        """Coalesced 16-threads/row x 16B = 256B direct SMEM->peer symm_mem epilogue scatter.

        Maps every global query row ``g_row`` dynamically across arbitrary (including uneven)
        rank boundaries ``(0, r1, r2, r3, r4)`` with zero recompilation:
          - ``g_row < s_q`` and ``g_row < r4``: writes exact BF16 attention row directly to peer.
          - ``s_q <= g_row < r4``: writes exact BF16 zeros to trailing pad rows.
          - ``g_row >= r4``: guarded out (never touches OOB memory).
        Uses ``st.global.wb.v4.u32`` for local self (``dst_peer == me_rank``) and
        ``st.global.L1::no_allocate.L2::cache_hint.v4.u32`` (evict-first) for remote NVLink5 peers.
        """
        lane_c = local_tid % 16
        row_base = local_tid // 16
        swiz_c = (lane_c + row_base) % 16
        smem_ptr = so_base + row_base * 256 + swiz_c * 16
        row0 = out_tile * M + row_base
        dst_row_bytes = Int64(full_heads) * Int64(D * 2)
        dst_head_off_bytes = Int64(dst_head_offset + h) * Int64(D * 2) + Int64(lane_c * 16)
        p0 = Int64(peer_ptrs[0])
        p1 = Int64(peer_ptrs[1])
        p2 = Int64(peer_ptrs[2])
        p3 = Int64(peer_ptrs[3])
        z = Uint32(0)
        for step in cutlass.range_constexpr(16):
            g_row = row0 + Int32(step * 8)
            if g_row < r4:
                dst_peer = Int32(0)
                dst_base = p0
                peer_start = Int32(0)
                if g_row >= r1:
                    dst_peer = Int32(1)
                    dst_base = p1
                    peer_start = r1
                if g_row >= r2:
                    dst_peer = Int32(2)
                    dst_base = p2
                    peer_start = r2
                if g_row >= r3:
                    dst_peer = Int32(3)
                    dst_base = p3
                    peer_start = r3
                dst_r = g_row - peer_start
                dst_ptr = dst_base + Int64(dst_r) * dst_row_bytes + dst_head_off_bytes
                if g_row < s_q:
                    v4 = ld_shared_v4(smem_ptr + Int32(step * 2048))
                    if dst_peer == me_rank:
                        st_global_v4_wb(dst_ptr, v4)
                    else:
                        st_global_v4_l2ef(dst_ptr, v4)
                else:
                    if dst_peer == me_rank:
                        st_global_v4_wb(dst_ptr, [z, z, z, z])
                    else:
                        st_global_v4_l2ef(dst_ptr, [z, z, z, z])

    @cute.jit
    def _zero_peer_rows_v4(
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        h: Int32,
        out_tile: Int32,
        local_tid: Int32,
    ):
        """Zero trailing padding rows ``[out_tile * M, min(out_tile * M + M, r4))`` in peer memory."""
        lane_c = local_tid % 16
        row_base = local_tid // 16
        row0 = out_tile * M + row_base
        dst_row_bytes = Int64(full_heads) * Int64(D * 2)
        dst_head_off_bytes = Int64(dst_head_offset + h) * Int64(D * 2) + Int64(lane_c * 16)
        p0 = Int64(peer_ptrs[0])
        p1 = Int64(peer_ptrs[1])
        p2 = Int64(peer_ptrs[2])
        p3 = Int64(peer_ptrs[3])
        z = Uint32(0)
        for step in cutlass.range_constexpr(16):
            g_row = row0 + Int32(step * 8)
            if g_row < r4:
                dst_peer = Int32(0)
                dst_base = p0
                peer_start = Int32(0)
                if g_row >= r1:
                    dst_peer = Int32(1)
                    dst_base = p1
                    peer_start = r1
                if g_row >= r2:
                    dst_peer = Int32(2)
                    dst_base = p2
                    peer_start = r2
                if g_row >= r3:
                    dst_peer = Int32(3)
                    dst_base = p3
                    peer_start = r3
                dst_r = g_row - peer_start
                dst_ptr = dst_base + Int64(dst_r) * dst_row_bytes + dst_head_off_bytes
                if dst_peer == me_rank:
                    st_global_v4_wb(dst_ptr, [z, z, z, z])
                else:
                    st_global_v4_l2ef(dst_ptr, [z, z, z, z])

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
        cluster_id,
        fixed_anchor: cutlass.Constexpr,
        skip_pass2: cutlass.Constexpr,
        direct_p2p_scatter: cutlass.Constexpr = False,
    ):
        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < s
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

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
            upload(tq.atom, gq0_tma, sq_tma[None, 0], q_ready, leader, PAIR_M * D * 2)
            if has_q1:
                gq1 = cute.local_tile(tq.tma_tensor, (PAIR_M, D), (q_tile1, 0, h))
                _, gq1_tma = cpasync.tma_partition(
                    tq.atom,
                    0,
                    single,
                    cute.group_modes(sq, 0, 3),
                    cute.group_modes(qk_thr.partition_A(gq1), 0, 3),
                )
                upload(tq.atom, gq1_tma, sq_tma[None, 1], q_ready + 1, leader, PAIR_M * D * 2)

            for tile in cutlass.range(n_tiles, unroll=1):
                slot = tile % KV_STAGES
                phase = (tile // KV_STAGES) & 1
                if tile >= KV_STAGES:
                    cute.arch.mbarrier_wait(k_empty + slot, phase ^ 1)
                upload(
                    tk.atom,
                    gk_tma[None, tile],
                    sk_tma[None, slot],
                    k_ready + slot,
                    leader,
                    N * D * 2,
                )
            drain_ring(k_empty, n_tiles)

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
                slot = tile % KV_STAGES
                phase = (tile // KV_STAGES) & 1
                if tile >= KV_STAGES:
                    cute.arch.mbarrier_wait(v_empty + slot, phase ^ 1)
                upload(
                    tv.atom,
                    gv_tma[None, tile],
                    sv_tma[None, slot],
                    v_ready + slot,
                    leader,
                    N * D * 2,
                )
            drain_ring(v_empty, n_tiles)

            if cutlass.const_expr((not direct_p2p_scatter) or (fixed_anchor and not skip_pass2)):
                NamedBarrier(1, 288).arrive_and_wait()
                if cutlass.const_expr(fixed_anchor and not skip_pass2):
                    with cute.arch.elect_one():
                        retry = Int32(0)
                        for w in cutlass.range_constexpr(8):
                            retry |= warp_flags[w]
                        cta_slot = cluster_id * Int32(2) + peer
                        flags[cta_slot] = retry
                        if retry != 0:
                            atomic_or_global_i32(any_retry_addr, Int32(1))
            if cutlass.const_expr(not direct_p2p_scatter):
                if out_tile0 * M < s:
                    go0 = cute.local_tile(to.tma_tensor, (M, D), (out_tile0, 0, h))
                    so0_tma, go0_tma = cpasync.tma_partition(
                        to.atom,
                        0,
                        single,
                        cute.group_modes(so0, 0, 2),
                        cute.group_modes(go0, 0, 2),
                    )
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
                slot = tile % KV_STAGES
                kv_phase = (tile // KV_STAGES) & 1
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
                slot = tile % KV_STAGES
                kv_phase = (tile // KV_STAGES) & 1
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
        use_polynomial: cutlass.Constexpr,
        weight_shift: Float32,
        skip_pass2: cutlass.Constexpr,
    ):
        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < s
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

        row_bad = cutlass.Boolean(False)
        head_in_range = cutlass.Boolean(True)
        if cutlass.const_expr(fixed_anchor and use_polynomial and not skip_pass2):
            head_in_range = certified[h] != 0
        if warp < 4:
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
                use_polynomial,
                weight_shift,
                skip_pass2,
                not skip_pass2,
            )
            if cutlass.const_expr(fixed_anchor and not skip_pass2):
                row_bad = bad & (out_tile0 * M + tid < s)
        elif has_q1:
            row = tid - ROW_THREADS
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
                use_polynomial,
                weight_shift,
                skip_pass2,
                not skip_pass2,
            )
            if cutlass.const_expr(fixed_anchor and not skip_pass2):
                row_bad = bad & (out_tile1 * M + row < s)
        if cutlass.const_expr(fixed_anchor and not skip_pass2):
            retry_warp = cute.arch.vote_any_sync(row_bad)
            with cute.arch.elect_one():
                warp_flags[warp] = Int32(retry_warp)
        NamedBarrier(1, 288).arrive()

    @cute.jit
    def _consumer_tile_work_p2p_scatter(
        load_score,
        store_prob,
        load_out,
        store_out,
        score,
        prob0,
        prob1,
        out0,
        out1,
        so0_base: Int32,
        so1_base: Int32,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        tid,
        warp,
        peer,
        s,
        n_tiles,
        last_cols,
        pair_idx,
        h,
        use_polynomial: cutlass.Constexpr,
        weight_shift: Float32,
        fixed_anchor: cutlass.Constexpr = True,
        skip_pass2: cutlass.Constexpr = True,
        warp_flags=None,
        certified=None,
    ):
        """Consumer path with direct coalesced SMEM->peer symm_mem scatter (static, guarded Pass-1, or Pass-2)."""
        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < s
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

        row_bad = cutlass.Boolean(False)
        head_in_range = cutlass.Boolean(True)
        if cutlass.const_expr(fixed_anchor and use_polynomial and not skip_pass2):
            head_in_range = certified[h] != 0
        if warp < 4:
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
                None,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                head_in_range,
                fixed_anchor,
                use_polynomial,
                weight_shift,
                skip_pass2,
                not skip_pass2,
                True,
                so0_base,
            )
            if cutlass.const_expr(fixed_anchor and not skip_pass2):
                row_bad = bad & (out_tile0 * M + tid < s)
            NamedBarrier(3, 128).arrive_and_wait()
            if out_tile0 * M < r4:
                _drain_smem_to_peers_v4(
                    so0_base,
                    peer_ptrs,
                    r1,
                    r2,
                    r3,
                    r4,
                    me_rank,
                    dst_head_offset,
                    full_heads,
                    h,
                    out_tile0,
                    s,
                    tid,
                )
        elif has_q1:
            row = tid - ROW_THREADS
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
                None,
                score_ready + 1,
                score_free + 1,
                prob_ready + 1,
                out_ready + 1,
                head_in_range,
                fixed_anchor,
                use_polynomial,
                weight_shift,
                skip_pass2,
                not skip_pass2,
                True,
                so1_base,
            )
            if cutlass.const_expr(fixed_anchor and not skip_pass2):
                row_bad = bad & (out_tile1 * M + row < s)
            NamedBarrier(4, 128).arrive_and_wait()
            if out_tile1 * M < r4:
                _drain_smem_to_peers_v4(
                    so1_base,
                    peer_ptrs,
                    r1,
                    r2,
                    r3,
                    r4,
                    me_rank,
                    dst_head_offset,
                    full_heads,
                    h,
                    out_tile1,
                    s,
                    row,
                )
        elif out_tile1 * M < r4:
            row = tid - ROW_THREADS
            _zero_peer_rows_v4(
                peer_ptrs,
                r1,
                r2,
                r3,
                r4,
                me_rank,
                dst_head_offset,
                full_heads,
                h,
                out_tile1,
                row,
            )
        if cutlass.const_expr(fixed_anchor and not skip_pass2):
            retry_warp = cute.arch.vote_any_sync(row_bad)
            with cute.arch.elect_one():
                warp_flags[warp] = Int32(retry_warp)
            NamedBarrier(1, 288).arrive()

    @cute.jit
    def pass1_p2p_scatter_body(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        weight_shift: Float32,
        use_polynomial: cutlass.Constexpr,
        group_tiles: Int32,
        flags=None,
        certified=None,
        skip_pass2: cutlass.Constexpr = True,
    ):
        """2D 2-CTA Pass-1 body scattering output directly to 4 peer symm_mem buffers (static or guarded)."""
        x, h, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        pair_idx = x // 2
        peer = x % 2
        leader = peer == 0
        cluster_id = h * group_tiles + pair_idx
        s_q = tq.tma_tensor.shape[0]
        s_k = tk.tma_tensor.shape[0]
        n_tiles = cute.ceil_div(s_k, N)
        if cutlass.const_expr(skip_pass2):
            any_retry_addr = Int64(0)
        else:
            any_retry_addr = (
                flags.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(flags.shape[0] - 2) * 4
            )

        arena = SmemAllocator()
        base = arena.allocate_array(Int32, 1)
        free_bar = arena.allocate_array(Int64, 1)
        q_ready = arena.allocate_array(Int64, 2)
        k_ready = arena.allocate_array(Int64, KV_STAGES)
        k_empty = arena.allocate_array(Int64, KV_STAGES)
        v_ready = arena.allocate_array(Int64, KV_STAGES)
        v_empty = arena.allocate_array(Int64, KV_STAGES)
        score_ready = arena.allocate_array(Int64, 2)
        score_free = arena.allocate_array(Int64, 2)
        prob_ready = arena.allocate_array(Int64, 2)
        out_ready = arena.allocate_array(Int64, 2)
        if cutlass.const_expr(skip_pass2):
            warp_flags = None
        else:
            warp_flags = cute.make_tensor(arena.allocate_array(Int32, 8), cute.make_layout(8))
        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(q_ready + i, 1)
                    cute.arch.mbarrier_init(score_ready + i, 1)
                    cute.arch.mbarrier_init(score_free + i, 8)
                    cute.arch.mbarrier_init(prob_ready + i, 8)
                    cute.arch.mbarrier_init(out_ready + i, 1)
                for i in cutlass.range_constexpr(KV_STAGES):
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
        # Reuse sq stage-0 (32 KB) and stage-1 (32 KB) as cyclic-swizzled output staging buffers.
        so0_base = Int32(sq.iterator.toint())  # pyrefly: ignore[missing-attribute]
        so1_base = Int32(
            sq[None, None, None, 1].iterator.toint()  # pyrefly: ignore[missing-attribute]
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
                None,
                sq,
                sk,
                sv,
                None,
                None,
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
                cluster_id,
                True,
                skip_pass2,
                True,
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
            _consumer_tile_work_p2p_scatter(
                load_score,
                store_prob,
                load_out,
                store_out,
                score,
                prob0,
                prob1,
                out0,
                out1,
                so0_base,
                so1_base,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                peer_ptrs,
                r1,
                r2,
                r3,
                r4,
                me_rank,
                dst_head_offset,
                full_heads,
                tid,
                warp,
                peer,
                s_q,
                n_tiles,
                last_cols,
                pair_idx,
                h,
                use_polynomial,
                weight_shift,
                True,
                skip_pass2,
                warp_flags,
                certified,
            )

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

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
        weight_shift: Float32,
        fixed_anchor: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
        skip_pass2: cutlass.Constexpr,
        group_tiles: Int32,
    ):
        x, h, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        pair_idx = x // 2
        peer = x % 2
        leader = peer == 0
        cluster_id = h * group_tiles + pair_idx
        s_q = tq.tma_tensor.shape[0]
        s_k = tk.tma_tensor.shape[0]
        n_tiles = cute.ceil_div(s_k, N)
        if cutlass.const_expr(skip_pass2):
            any_retry_addr = Int64(0)
        else:
            # Compute any_retry global address once at entry so it dominates all regions.
            any_retry_addr = (
                flags.iterator.toint()  # pyrefly: ignore[missing-attribute]
                + Int64(flags.shape[0] - 2) * 4
            )

        arena = SmemAllocator()
        base = arena.allocate_array(Int32, 1)
        free_bar = arena.allocate_array(Int64, 1)
        q_ready = arena.allocate_array(Int64, 2)
        k_ready = arena.allocate_array(Int64, KV_STAGES)
        k_empty = arena.allocate_array(Int64, KV_STAGES)
        v_ready = arena.allocate_array(Int64, KV_STAGES)
        v_empty = arena.allocate_array(Int64, KV_STAGES)
        score_ready = arena.allocate_array(Int64, 2)
        score_free = arena.allocate_array(Int64, 2)
        prob_ready = arena.allocate_array(Int64, 2)
        out_ready = arena.allocate_array(Int64, 2)
        if cutlass.const_expr(skip_pass2):
            warp_flags = None
        else:
            warp_flags = cute.make_tensor(arena.allocate_array(Int32, 8), cute.make_layout(8))
        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(q_ready + i, 1)
                    cute.arch.mbarrier_init(score_ready + i, 1)
                    cute.arch.mbarrier_init(score_free + i, 8)
                    cute.arch.mbarrier_init(prob_ready + i, 8)
                    cute.arch.mbarrier_init(out_ready + i, 1)
                for i in cutlass.range_constexpr(KV_STAGES):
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
                cluster_id,
                fixed_anchor,
                skip_pass2,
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
                use_polynomial,
                weight_shift,
                skip_pass2,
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
        weight_shift: Float32,
        group_tiles: Int32,
        total_clusters: Int32,
        num_clusters: Int32,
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
        k_ready = arena.allocate_array(Int64, KV_STAGES)
        k_empty = arena.allocate_array(Int64, KV_STAGES)
        v_ready = arena.allocate_array(Int64, KV_STAGES)
        v_empty = arena.allocate_array(Int64, KV_STAGES)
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
                            for i in cutlass.range_constexpr(KV_STAGES):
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
                        tile_idx,
                        False,
                        True,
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
                            for i in cutlass.range_constexpr(KV_STAGES):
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
                        False,
                        weight_shift,
                        True,
                    )
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.jit
    def pass2_persistent_p2p_scatter_body(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        flags,
        certified,
        cluster_id,
        peer,
        weight_shift: Float32,
        group_tiles: Int32,
        total_clusters: Int32,
        num_clusters: Int32,
    ):
        """Persistent Pass-2 online-softmax retry overwriting retried tiles directly in 4 peer symm_mem buffers."""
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
        k_ready = arena.allocate_array(Int64, KV_STAGES)
        k_empty = arena.allocate_array(Int64, KV_STAGES)
        v_ready = arena.allocate_array(Int64, KV_STAGES)
        v_empty = arena.allocate_array(Int64, KV_STAGES)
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
        so0_base = Int32(sq.iterator.toint())  # pyrefly: ignore[missing-attribute]
        so1_base = Int32(
            sq[None, None, None, 1].iterator.toint()  # pyrefly: ignore[missing-attribute]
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
                            for i in cutlass.range_constexpr(KV_STAGES):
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
                        None,
                        sq,
                        sk,
                        sv,
                        None,
                        None,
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
                        None,
                        None,
                        Int64(0),
                        warp,
                        peer,
                        leader,
                        s_q,
                        n_tiles,
                        pair_idx,
                        h,
                        tile_idx,
                        False,
                        True,
                        True,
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
                            for i in cutlass.range_constexpr(KV_STAGES):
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

                    _consumer_tile_work_p2p_scatter(
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score,
                        prob0,
                        prob1,
                        out0,
                        out1,
                        so0_base,
                        so1_base,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        peer_ptrs,
                        r1,
                        r2,
                        r3,
                        r4,
                        me_rank,
                        dst_head_offset,
                        full_heads,
                        tid,
                        warp,
                        peer,
                        s_q,
                        n_tiles,
                        last_cols,
                        pair_idx,
                        h,
                        False,
                        weight_shift,
                        False,
                        True,
                        None,
                        certified,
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
        weight_shift: Float32,
        use_polynomial: cutlass.Constexpr,
        group_tiles: Int32,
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
            True,
            use_polynomial,
            False,
            group_tiles,
        )

    @cute.kernel
    def h3_dit_attn_cute_static_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        weight_shift: Float32,
        use_polynomial: cutlass.Constexpr,
        group_tiles: Int32,
    ):
        """Single-kernel static-certified 2D Pass-1 entry with zero flags/Pass-2 overhead."""
        pass1_body(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            None,
            None,
            weight_shift,
            True,
            use_polynomial,
            True,
            group_tiles,
        )

    @cute.kernel
    def h3_dit_attn_cute_static_p2p_scatter_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        weight_shift: Float32,
        use_polynomial: cutlass.Constexpr,
        group_tiles: Int32,
    ):
        """Single-kernel static-certified 2D 2-CTA attention with direct 4-peer symm_mem scatter.

        Eliminates intermediate output HBM write/read and standalone ``PersistentV8`` launch
        for static 2-head chunks while handling arbitrary uneven rank-row boundaries
        ``(0, r1, r2, r3, r4)`` via runtime scalars with zero recompilation.
        """
        pass1_p2p_scatter_body(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            peer_ptrs,
            r1,
            r2,
            r3,
            r4,
            me_rank,
            dst_head_offset,
            full_heads,
            weight_shift,
            use_polynomial,
            group_tiles,
        )

    @cute.kernel
    def h3_dit_attn_cute_runtime_p2p_scatter_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        flags,
        certified,
        weight_shift: Float32,
        use_polynomial: cutlass.Constexpr,
        group_tiles: Int32,
    ):
        """Guarded runtime-checked 2D 2-CTA Pass-1 attention with direct 4-peer symm_mem scatter."""
        pass1_p2p_scatter_body(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            peer_ptrs,
            r1,
            r2,
            r3,
            r4,
            me_rank,
            dst_head_offset,
            full_heads,
            weight_shift,
            use_polynomial,
            group_tiles,
            flags,
            certified,
            False,
        )

    @cute.kernel
    def h3_dit_attn_cute_pass2_p2p_scatter_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        flags,
        certified,
        weight_shift: Float32,
        group_tiles: Int32,
        total_clusters: Int32,
        num_clusters: Int32,
    ):
        """Persistent Pass-2 online-softmax retry directly overwriting retried tiles in 4 peer buffers."""
        bx, _, _ = cute.arch.block_idx()
        cluster_id = bx // 2
        peer = bx % 2
        any_retry_idx = 2 * total_clusters
        if flags[any_retry_idx] != 0:
            tid, _, _ = cute.arch.thread_idx()
            if bx == 0 and tid == 0:
                flags[any_retry_idx + 1] = flags[any_retry_idx + 1] + Int32(1)
            has_work = Int32(0)
            for scan in cutlass.range(cluster_id, total_clusters, num_clusters, unroll=1):
                base_slot = scan * 2
                has_work |= flags[base_slot] | flags[base_slot + 1]
            if has_work != 0:
                pass2_persistent_p2p_scatter_body(
                    qk,
                    pv,
                    cluster_layout,
                    tq,
                    tk,
                    tv,
                    peer_ptrs,
                    r1,
                    r2,
                    r3,
                    r4,
                    me_rank,
                    dst_head_offset,
                    full_heads,
                    flags,
                    certified,
                    cluster_id,
                    peer,
                    weight_shift,
                    group_tiles,
                    total_clusters,
                    num_clusters,
                )

    @cute.kernel
    def h3_dit_attn_cute_online_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        group_tiles: Int32,
    ):
        """Single-kernel exact 1-pass online-softmax 2D 2-CTA entry (MUFU.EX2, lazy threshold=8).

        Unconditionally overflow/underflow-safe for arbitrary finite BF16 Q/K/V norms
        (including L45..L49 extreme outliers) with zero norm checks, zero flags, and zero Pass-2.
        """
        pass1_body(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            None,
            None,
            Float32(0.0),
            False,
            False,
            True,
            group_tiles,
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
        weight_shift: Float32,
        group_tiles: Int32,
        total_clusters: Int32,
        num_clusters: Int32,
    ):
        bx, _, _ = cute.arch.block_idx()
        cluster_id = bx // 2
        peer = bx % 2
        any_retry_idx = 2 * total_clusters
        # Both CTAs read the identical scalar any_retry flag before entering any collective path.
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
                    weight_shift,
                    group_tiles,
                    total_clusters,
                    num_clusters,
                )

    @cute.jit
    def _launch_dit_attn_passes(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags,
        certified,
        stream,
        weight_shift: Float32,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
        skip_pass2: cutlass.Constexpr,
        online_softmax: cutlass.Constexpr,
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
        ksk = bw.make_smem_layout_b(qk, (PAIR_M, N, D), BFloat16, KV_STAGES)
        vsk = bw.make_smem_layout_b(pv, (PAIR_M, D, N), BFloat16, KV_STAGES)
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
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass1_grid = (2 * group_tiles, heads, 1)
        if cutlass.const_expr(online_softmax):
            h3_dit_attn_cute_online_kernel(
                qk,
                pv,
                cluster_layout,
                tq,
                tk,
                tv,
                to,
                group_tiles,
            ).launch(
                grid=pass1_grid,
                block=(BLOCK_THREADS, 1, 1),
                cluster=CLUSTER,
                stream=stream,
                min_blocks_per_mp=1,
            )
        elif cutlass.const_expr(skip_pass2):
            h3_dit_attn_cute_static_kernel(
                qk,
                pv,
                cluster_layout,
                tq,
                tk,
                tv,
                to,
                weight_shift,
                use_polynomial,
                group_tiles,
            ).launch(
                grid=pass1_grid,
                block=(BLOCK_THREADS, 1, 1),
                cluster=CLUSTER,
                stream=stream,
                min_blocks_per_mp=1,
            )
        else:
            pass2_clusters = (
                total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
            )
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
                use_polynomial,
                group_tiles,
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
                weight_shift,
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
    def _launch_dit_attn(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        partials: cute.Tensor,
        certified: cute.Tensor,
        stream,
        weight_shift: Float32,
        norm_limit_sq: Float32,
        q_row_stride: Int32,
        k_row_stride: Int32,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        heads = q.shape[1]
        h3_dit_attn_norm_partials_cute(q, k, partials, q_row_stride, k_row_stride).launch(
            grid=(heads, partials.shape[2], 1), block=(NORM_THREADS, 1, 1), stream=stream
        )
        h3_dit_attn_certify_heads_cute(partials, certified, flags, norm_limit_sq).launch(
            grid=(heads, 1, 1), block=(32, 1, 1), stream=stream
        )
        _launch_dit_attn_passes(
            q,
            k,
            v,
            out,
            flags,
            certified,
            stream,
            weight_shift,
            pass2_budget,
            use_polynomial,
            False,
            False,
        )

    @cute.jit
    def _launch_dit_attn_skip_norm(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        stream,
        weight_shift: Float32,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        h3_dit_attn_reset_flags_cute(flags).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)
        _launch_dit_attn_passes(
            q,
            k,
            v,
            out,
            flags,
            certified,
            stream,
            weight_shift,
            pass2_budget,
            use_polynomial,
            False,
            False,
        )

    @cute.jit
    def _launch_dit_attn_static_zero_launch(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        stream,
        weight_shift: Float32,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        """Zero-overhead single-kernel 2D launcher for statically certified layers."""
        _launch_dit_attn_passes(
            q,
            k,
            v,
            out,
            None,
            None,
            stream,
            weight_shift,
            pass2_budget,
            use_polynomial,
            True,
            False,
        )

    @cute.jit
    def _launch_dit_attn_online_1pass(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        stream,
        pass2_budget: cutlass.Constexpr,
    ):
        """Single-kernel exact 1-pass online-softmax 2D launcher (all-input safe, zero Pass-2)."""
        _launch_dit_attn_passes(
            q,
            k,
            v,
            out,
            None,
            None,
            stream,
            Float32(0.0),
            pass2_budget,
            False,
            True,
            True,
        )

    @cute.jit
    def _launch_dit_attn_split_cert(
        q0: cute.Tensor,
        k0: cute.Tensor,
        q1: cute.Tensor,
        k1: cute.Tensor,
        partials: cute.Tensor,
        certified0: cute.Tensor,
        certified1: cute.Tensor,
        flags0: cute.Tensor,
        flags1: cute.Tensor,
        stream,
        norm_limit_sq: Float32,
        q0_row_stride: Int32,
        k0_row_stride: Int32,
        q1_row_stride: Int32,
        k1_row_stride: Int32,
    ):
        """Launch ONE combined (H0+H1)-head norm-partials + dual-chunk head certification."""
        total_heads = q0.shape[1] + q1.shape[1]
        h3_dit_attn_norm_partials_split_cute(
            q0,
            k0,
            q1,
            k1,
            partials,
            q0_row_stride,
            k0_row_stride,
            q1_row_stride,
            k1_row_stride,
        ).launch(
            grid=(total_heads, partials.shape[2], 1),
            block=(NORM_THREADS, 1, 1),
            stream=stream,
        )
        h3_dit_attn_certify_heads_split_cute(
            partials,
            certified0,
            certified1,
            flags0,
            flags1,
            norm_limit_sq,
        ).launch(
            grid=(total_heads, 1, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _launch_dit_attn_producer_split_cert(
        prod_partials: cute.Tensor,
        certified0: cute.Tensor,
        certified1: cute.Tensor,
        flags0: cute.Tensor,
        flags1: cute.Tensor,
        stream,
        norm_limit_sq: Float32,
        m_tiles0: Int32,
        m_tiles1: Int32,
        m_tiles2: Int32,
        m_tiles3: Int32,
    ):
        """Launch producer-partial dual-chunk head certification (0 norm_partials HBM reads)."""
        total_heads = certified0.shape[0] + certified1.shape[0]
        h3_dit_attn_certify_heads_producer_cute(
            prod_partials,
            certified0,
            certified1,
            flags0,
            flags1,
            norm_limit_sq,
            m_tiles0,
            m_tiles1,
            m_tiles2,
            m_tiles3,
        ).launch(
            grid=(total_heads, 1, 1),
            block=(32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _launch_dit_attn_precertified(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        stream,
        weight_shift: Float32,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        """Launch Pass-1 + Pass-2 using pre-populated ``(flags, certified)`` with zero reset/norm."""
        _launch_dit_attn_passes(
            q,
            k,
            v,
            out,
            flags,
            certified,
            stream,
            weight_shift,
            pass2_budget,
            use_polynomial,
            False,
            False,
        )

    @cute.jit
    def _launch_dit_attn_static_p2p_scatter(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        stream,
        weight_shift: Float32,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        """Single-kernel static-certified 2-CTA attention with direct 4-peer symm_mem scatter."""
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
        ksk = bw.make_smem_layout_b(qk, (PAIR_M, N, D), BFloat16, KV_STAGES)
        vsk = bw.make_smem_layout_b(pv, (PAIR_M, D, N), BFloat16, KV_STAGES)
        mq = cute.make_tensor(q.iterator, cute.select(q.layout, mode=[0, 2, 1]))
        mk = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[0, 2, 1]))
        mv = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[2, 0, 1]))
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
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        h3_dit_attn_cute_static_p2p_scatter_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            peer_ptrs,
            r1,
            r2,
            r3,
            r4,
            me_rank,
            dst_head_offset,
            full_heads,
            weight_shift,
            use_polynomial,
            group_tiles,
        ).launch(
            grid=(2 * group_tiles, heads, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_dit_attn_runtime_p2p_scatter(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        peer_ptrs: cute.Tensor,
        r1: Int32,
        r2: Int32,
        r3: Int32,
        r4: Int32,
        me_rank: Int32,
        dst_head_offset: Int32,
        full_heads: Int32,
        flags: cute.Tensor,
        certified: cute.Tensor,
        stream,
        weight_shift: Float32,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        """Guarded Pass-1 direct-P2P scatter + Pass-2 persistent direct-P2P retry (0 out1 HBM round-trip)."""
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
        ksk = bw.make_smem_layout_b(qk, (PAIR_M, N, D), BFloat16, KV_STAGES)
        vsk = bw.make_smem_layout_b(pv, (PAIR_M, D, N), BFloat16, KV_STAGES)
        mq = cute.make_tensor(q.iterator, cute.select(q.layout, mode=[0, 2, 1]))
        mk = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[0, 2, 1]))
        mv = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[2, 0, 1]))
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
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = heads * group_tiles
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        h3_dit_attn_cute_runtime_p2p_scatter_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            peer_ptrs,
            r1,
            r2,
            r3,
            r4,
            me_rank,
            dst_head_offset,
            full_heads,
            flags,
            certified,
            weight_shift,
            use_polynomial,
            group_tiles,
        ).launch(
            grid=(2 * group_tiles, heads, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        h3_dit_attn_cute_pass2_p2p_scatter_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            peer_ptrs,
            r1,
            r2,
            r3,
            r4,
            me_rank,
            dst_head_offset,
            full_heads,
            flags,
            certified,
            weight_shift,
            group_tiles,
            total_clusters,
            pass2_clusters,
        ).launch(
            grid=(2 * pass2_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_dit_attn_single_cert(
        q: cute.Tensor,
        k: cute.Tensor,
        partials: cute.Tensor,
        certified: cute.Tensor,
        flags: cute.Tensor,
        stream,
        norm_limit_sq: Float32,
        q_row_stride: Int32,
        k_row_stride: Int32,
    ):
        """Single-chunk norm-partials + head certification + flag zeroing for standalone callers."""
        heads = q.shape[1]
        h3_dit_attn_norm_partials_cute(
            q,
            k,
            partials,
            q_row_stride,
            k_row_stride,
        ).launch(
            grid=(heads, partials.shape[2], 1),
            block=(NORM_THREADS, 1, 1),
            stream=stream,
        )
        h3_dit_attn_certify_heads_cute(
            partials,
            certified,
            flags,
            norm_limit_sq,
        ).launch(
            grid=(heads, 1, 1),
            block=(32, 1, 1),
            stream=stream,
        )


_compiled: dict[tuple[object, ...], object] = {}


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


def _compute_norm_limit_sq(weight_shift: int) -> float:
    """Return the squared Cauchy-Schwarz norm limit bounding shifted scores to [-120, 120]."""
    headroom = _CERT_EXP_BOUND - weight_shift
    if headroom <= 0:
        return 0.0
    limit_sq = (headroom / (_CERT_MARGIN * SCALE_LOG2)) ** 2
    assert math.isfinite(limit_sq) and limit_sq > 0.0
    return limit_sq


_DENOM_LOG2_BOUND = math.log2(1e20)  # 66.43856189774725 -> total in [1e-20, 1e20]


def _compute_no_retry_norm_limit_sq(
    weight_shift: int,
    kv_len: int,
    *,
    with_margin: bool = False,
) -> float:
    """Return the strict squared norm bound proving Pass-1 denominator ``total in [1e-20, 1e20]``.

    Since ``total = sum_{j=0}^{S_kv - 1} 2^{s_j - ws}``, bounding ``|s_j| <= s_max`` gives:
      * ``total >= S_kv * 2^{-s_max - ws} >= 1e-20``  <=>  ``s_max <= 66.4386 + log2(S_kv) - ws``
      * ``total <= S_kv * 2^{+s_max - ws} <= 1e20``   <=>  ``s_max <= 66.4386 - log2(S_kv) + ws``
    Any layer whose RMSNorm supremum ``prod_bnd`` satisfies ``prod_bnd <= limit_sq`` is
    mathematically proven unable to trigger Pass-2 denominator underflow or overflow for
    all finite ``Q, K``.
    """
    if kv_len < 1:
        return 0.0
    log2_skv = math.log2(float(kv_len))
    s_max_lo = _DENOM_LOG2_BOUND + log2_skv - float(weight_shift)
    s_max_hi = _DENOM_LOG2_BOUND - log2_skv + float(weight_shift)
    s_max = min(s_max_lo, s_max_hi)
    if s_max <= 0.0:
        return 0.0
    denom = (_CERT_MARGIN * SCALE_LOG2) if with_margin else SCALE_LOG2
    limit_sq = (s_max / denom) ** 2
    assert math.isfinite(limit_sq) and limit_sq > 0.0
    return limit_sq


def _use_polynomial_for_capability(capability: tuple[int, int]) -> bool:
    """Return whether Pass-1 fixed-anchor softmax splits 2 of 8 chunks onto cubic FMA.

    Defaults to ``True`` on SM100/SM103 (9.18M SM cycles vs 9.98M for pure ``MUFU.EX2``,
    an -8.0% cycle advantage): under mixed-op DiT execution (GEMM-interleaved SwPowerCap),
    the GPU runs at the GEMM-anchored clock (~1270-1360 MHz) rather than the single-op
    FMHA clock (1450 MHz), so cycle count directly determines E2E attention latency.
    Set ``TRTLLM_H3_DIT_ATTN_USE_POLY=0`` to opt into pure ``MUFU.EX2`` (8/8 chunks).
    """
    if capability not in _SUPPORTED_CAPABILITIES:
        return False
    return _env_flag("TRTLLM_H3_DIT_ATTN_USE_POLY", "1")


def _normalize_shd_view(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return a 32-byte-aligned ``[S, H, 128]`` view of ``[1, S, H, 128]`` and its row stride.

    Preserves contiguous ``[1, S, H, 128]`` tensors and head-sliced views whose
    ``stride(1)`` is a multiple of ``D`` with ``stride(2) == D`` and ``stride(3) == 1``.
    """
    if t.ndim != 4 or t.shape[0] != 1 or t.shape[3] != D:
        raise ValueError(f"Expected [1, S, H, {D}] tensor, got {tuple(t.shape)}.")
    s, h = t.shape[1], t.shape[2]
    if (
        t.stride(3) == 1
        and t.stride(2) == D
        and (t.stride(1) % D) == 0
        and t.stride(1) >= h * D
        and (t.data_ptr() & 31) == 0
    ):
        row_stride = t.stride(1)
        return torch.as_strided(t, (s, h, D), (row_stride, D, 1)), row_stride
    tc = t.contiguous()
    if (tc.data_ptr() & 31) != 0:
        tc = tc.clone()
    row_stride = h * D
    return tc.squeeze(0), row_stride


_COMPILE_EVENTS: list[dict[str, Any]] = []
_RUNTIME_STATS: dict[str, int] = {}


def get_compile_events() -> list[dict[str, Any]]:
    """Return recorded CuTe-DSL compile events for compile-once telemetry audits."""
    return list(_COMPILE_EVENTS)


def reset_compile_events() -> None:
    """Clear recorded CuTe-DSL compile telemetry events (does not evict compiled binaries)."""
    _COMPILE_EVENTS.clear()


def _bump_stat(name: str, delta: int = 1) -> None:
    _RUNTIME_STATS[name] = _RUNTIME_STATS.get(name, 0) + int(delta)


def get_runtime_stats() -> dict[str, int]:
    """Return recorded runtime dispatch/certification counters for audit scripts."""
    return dict(_RUNTIME_STATS)


def reset_runtime_stats() -> None:
    """Clear recorded runtime dispatch/certification counters."""
    _RUNTIME_STATS.clear()


def _get_compiled(
    device: torch.device,
    *,
    use_polynomial: bool | None = None,
    skip_norm_check: bool = False,
    skip_pass2: bool = False,
    online_softmax: bool = False,
    precertified: bool = False,
):
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    online = bool(online_softmax)
    if online:
        use_poly = False
        skip_p2 = True
        skip_norm = True
        precert = False
    else:
        use_poly = (
            _use_polynomial_for_capability(capability)
            if use_polynomial is None
            else bool(use_polynomial)
        )
        skip_p2 = bool(skip_pass2)
        precert = bool(precertified) and not skip_p2
        skip_norm = bool(skip_norm_check) or skip_p2 or precert
    key = (
        device_idx,
        capability,
        pass2_budget,
        use_poly,
        skip_norm,
        skip_p2,
        online,
        precert,
    )
    code = _compiled.get(key)
    if code is None:
        t0 = time.perf_counter()
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            assert cute is not None
            s_q = cute.sym_int()
            s_k = cute.sym_int()
            heads_sym = cute.sym_int()
            q_rs_sym = cute.sym_int(divisibility=D)
            k_rs_sym = cute.sym_int(divisibility=D)
            v_rs_sym = cute.sym_int(divisibility=D)
            o_rs_sym = cute.sym_int(divisibility=D)
            q_f = make_fake_tensor(
                BFloat16, (s_q, heads_sym, D), stride=(q_rs_sym, D, 1), assumed_align=32
            )
            k_f = make_fake_tensor(
                BFloat16, (s_k, heads_sym, D), stride=(k_rs_sym, D, 1), assumed_align=32
            )
            v_f = make_fake_tensor(
                BFloat16, (s_k, heads_sym, D), stride=(v_rs_sym, D, 1), assumed_align=32
            )
            o_f = make_fake_tensor(
                BFloat16, (s_q, heads_sym, D), stride=(o_rs_sym, D, 1), assumed_align=32
            )
            if online:
                variant = "native_online_1pass"
                code = cute.compile(
                    _launch_dit_attn_online_1pass,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    pass2_budget,
                    options="--enable-tvm-ffi",
                )
            elif skip_p2:
                variant = "poly_zero_launch" if use_poly else "native_zero_launch"
                code = cute.compile(
                    _launch_dit_attn_static_zero_launch,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    Float32(19.0),
                    pass2_budget,
                    use_poly,
                    options="--enable-tvm-ffi",
                )
            elif precert:
                variant = "poly_precertified" if use_poly else "native_precertified"
                flags_len = cute.sym_int()
                flags_f = make_fake_tensor(Int32, (flags_len,), stride=(1,), assumed_align=32)
                certified_f = make_fake_tensor(Int32, (heads_sym,), stride=(1,), assumed_align=32)
                code = cute.compile(
                    _launch_dit_attn_precertified,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    flags_f,
                    certified_f,
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    Float32(19.0),
                    pass2_budget,
                    use_poly,
                    options="--enable-tvm-ffi",
                )
            elif skip_norm:
                variant = "skip_norm_guarded" if use_poly else "native_guarded"
                flags_len = cute.sym_int()
                flags_f = make_fake_tensor(Int32, (flags_len,), stride=(1,), assumed_align=32)
                certified_f = make_fake_tensor(Int32, (heads_sym,), stride=(1,), assumed_align=32)
                code = cute.compile(
                    _launch_dit_attn_skip_norm,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    flags_f,
                    certified_f,
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    Float32(19.0),
                    pass2_budget,
                    use_poly,
                    options="--enable-tvm-ffi",
                )
            else:
                variant = "poly_guarded" if use_poly else "norm_native_guarded"
                flags_len = cute.sym_int()
                norm_tiles = cute.sym_int()
                flags_f = make_fake_tensor(Int32, (flags_len,), stride=(1,), assumed_align=32)
                certified_f = make_fake_tensor(Int32, (heads_sym,), stride=(1,), assumed_align=32)
                partials_f = make_fake_compact_tensor(
                    Float32, (heads_sym, 2, norm_tiles), stride_order=(2, 1, 0), assumed_align=32
                )
                code = cute.compile(
                    _launch_dit_attn,
                    q_f,
                    k_f,
                    v_f,
                    o_f,
                    flags_f,
                    partials_f,
                    certified_f,
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    Float32(19.0),
                    Float32(495677.1),
                    Int32(1792),
                    Int32(1792),
                    pass2_budget,
                    use_poly,
                    options="--enable-tvm-ffi",
                )
            _compiled[key] = code
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _COMPILE_EVENTS.append(
            {
                "variant": variant,
                "key": tuple(str(x) for x in key),
                "use_polynomial": use_poly,
                "skip_norm_check": skip_norm,
                "skip_pass2": skip_p2,
                "online_softmax": online,
                "precertified": precert,
                "elapsed_ms": round(elapsed_ms, 3),
            }
        )
    return code


def _get_compiled_split_cert(device: torch.device):
    """Compile symbolic combined (H0+H1)-head runtime norm-partials + dual-chunk certification."""
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    key = ("split_cert", device_idx, capability)
    code = _compiled.get(key)
    if code is None:
        t0 = time.perf_counter()
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            assert cute is not None
            s_q0 = cute.sym_int()
            s_k0 = cute.sym_int()
            h0_sym = cute.sym_int()
            s_q1 = cute.sym_int()
            s_k1 = cute.sym_int()
            h1_sym = cute.sym_int()
            q0_rs_sym = cute.sym_int(divisibility=D)
            k0_rs_sym = cute.sym_int(divisibility=D)
            q1_rs_sym = cute.sym_int(divisibility=D)
            k1_rs_sym = cute.sym_int(divisibility=D)
            h_tot_sym = cute.sym_int()
            norm_tiles_sym = cute.sym_int()
            flags0_len = cute.sym_int()
            flags1_len = cute.sym_int()
            q0_f = make_fake_tensor(
                BFloat16, (s_q0, h0_sym, D), stride=(q0_rs_sym, D, 1), assumed_align=32
            )
            k0_f = make_fake_tensor(
                BFloat16, (s_k0, h0_sym, D), stride=(k0_rs_sym, D, 1), assumed_align=32
            )
            q1_f = make_fake_tensor(
                BFloat16, (s_q1, h1_sym, D), stride=(q1_rs_sym, D, 1), assumed_align=32
            )
            k1_f = make_fake_tensor(
                BFloat16, (s_k1, h1_sym, D), stride=(k1_rs_sym, D, 1), assumed_align=32
            )
            partials_f = make_fake_compact_tensor(
                Float32, (h_tot_sym, 2, norm_tiles_sym), stride_order=(2, 1, 0), assumed_align=32
            )
            certified0_f = make_fake_tensor(Int32, (h0_sym,), stride=(1,), assumed_align=32)
            certified1_f = make_fake_tensor(Int32, (h1_sym,), stride=(1,), assumed_align=32)
            flags0_f = make_fake_tensor(Int32, (flags0_len,), stride=(1,), assumed_align=32)
            flags1_f = make_fake_tensor(Int32, (flags1_len,), stride=(1,), assumed_align=32)
            code = cute.compile(
                _launch_dit_attn_split_cert,
                q0_f,
                k0_f,
                q1_f,
                k1_f,
                partials_f,
                certified0_f,
                certified1_f,
                flags0_f,
                flags1_f,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                Float32(495677.1),
                Int32(1536),
                Int32(1536),
                Int32(256),
                Int32(256),
                options="--enable-tvm-ffi",
            )
            _compiled[key] = code
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _COMPILE_EVENTS.append(
            {
                "variant": "split_cert",
                "key": tuple(str(x) for x in key),
                "use_polynomial": True,
                "skip_norm_check": False,
                "skip_pass2": False,
                "online_softmax": False,
                "precertified": False,
                "elapsed_ms": round(elapsed_ms, 3),
            }
        )
    return code


PRODUCER_NORM_TAIL_BYTES = 131072
PRODUCER_NORM_MAX_HEADS = 20
PRODUCER_NORM_MAX_M_TILES = 128


def _get_compiled_producer_split_cert(device: torch.device):
    """Compile symbolic dual-chunk head certification consuming producer-emitted Q/K norm maxima."""
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    key = ("producer_split_cert", device_idx, capability)
    code = _compiled.get(key)
    if code is None:
        t0 = time.perf_counter()
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            assert cute is not None
            h_tot_sym = cute.sym_int()
            h0_sym = cute.sym_int()
            h1_sym = cute.sym_int()
            flags0_len = cute.sym_int()
            flags1_len = cute.sym_int()
            mt = PRODUCER_NORM_MAX_M_TILES
            prod_partials_f = make_fake_tensor(
                Float32,
                (h_tot_sym, 2, 4, mt),
                stride=(2 * 4 * mt, 4 * mt, mt, 1),
                assumed_align=16,
            )
            certified0_f = make_fake_tensor(Int32, (h0_sym,), stride=(1,), assumed_align=32)
            certified1_f = make_fake_tensor(Int32, (h1_sym,), stride=(1,), assumed_align=32)
            flags0_f = make_fake_tensor(Int32, (flags0_len,), stride=(1,), assumed_align=32)
            flags1_f = make_fake_tensor(Int32, (flags1_len,), stride=(1,), assumed_align=32)
            code = cute.compile(
                _launch_dit_attn_producer_split_cert,
                prod_partials_f,
                certified0_f,
                certified1_f,
                flags0_f,
                flags1_f,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                Float32(495677.1),
                Int32(76),
                Int32(76),
                Int32(74),
                Int32(72),
                options="--enable-tvm-ffi",
            )
            _compiled[key] = code
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _COMPILE_EVENTS.append(
            {
                "variant": "producer_split_cert",
                "key": tuple(str(x) for x in key),
                "use_polynomial": True,
                "skip_norm_check": False,
                "skip_pass2": False,
                "online_softmax": False,
                "precertified": False,
                "producer_norm_cert": True,
                "elapsed_ms": round(elapsed_ms, 3),
            }
        )
    return code


def _get_compiled_static_p2p_scatter(
    device: torch.device,
    *,
    use_polynomial: bool | None = None,
):
    """Compile symbolic static-certified 2-CTA attention with direct 4-peer symm_mem scatter."""
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    use_poly = (
        _use_polynomial_for_capability(capability)
        if use_polynomial is None
        else bool(use_polynomial)
    )
    key = ("static_p2p_scatter", device_idx, capability, pass2_budget, use_poly)
    code = _compiled.get(key)
    if code is None:
        t0 = time.perf_counter()
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            assert cute is not None
            s_q = cute.sym_int()
            s_k = cute.sym_int()
            heads_sym = cute.sym_int()
            q_rs_sym = cute.sym_int(divisibility=D)
            k_rs_sym = cute.sym_int(divisibility=D)
            v_rs_sym = cute.sym_int(divisibility=D)
            q_f = make_fake_tensor(
                BFloat16, (s_q, heads_sym, D), stride=(q_rs_sym, D, 1), assumed_align=32
            )
            k_f = make_fake_tensor(
                BFloat16, (s_k, heads_sym, D), stride=(k_rs_sym, D, 1), assumed_align=32
            )
            v_f = make_fake_tensor(
                BFloat16, (s_k, heads_sym, D), stride=(v_rs_sym, D, 1), assumed_align=32
            )
            peer_ptrs_f = make_fake_tensor(Int64, (4,), stride=(1,), assumed_align=8)
            variant = "poly_static_p2p_scatter" if use_poly else "native_static_p2p_scatter"
            code = cute.compile(
                _launch_dit_attn_static_p2p_scatter,
                q_f,
                k_f,
                v_f,
                peer_ptrs_f,
                Int32(9472),
                Int32(18944),
                Int32(28416),
                Int32(37888),
                Int32(0),
                Int32(12),
                Int32(56),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                Float32(19.0),
                pass2_budget,
                use_poly,
                options="--enable-tvm-ffi",
            )
            _compiled[key] = code
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _COMPILE_EVENTS.append(
            {
                "variant": variant,
                "key": tuple(str(x) for x in key),
                "use_polynomial": use_poly,
                "skip_norm_check": True,
                "skip_pass2": True,
                "online_softmax": False,
                "direct_p2p_scatter": True,
                "elapsed_ms": round(elapsed_ms, 3),
            }
        )
    return code


def _get_compiled_runtime_p2p_scatter(
    device: torch.device,
    *,
    use_polynomial: bool | None = None,
):
    """Compile symbolic guarded runtime 2-CTA attention with direct 4-peer symm_mem scatter + Pass-2 retry."""
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    use_poly = (
        _use_polynomial_for_capability(capability)
        if use_polynomial is None
        else bool(use_polynomial)
    )
    key = ("runtime_p2p_scatter", device_idx, capability, pass2_budget, use_poly)
    code = _compiled.get(key)
    if code is None:
        t0 = time.perf_counter()
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            assert cute is not None
            s_q = cute.sym_int()
            s_k = cute.sym_int()
            heads_sym = cute.sym_int()
            flags_len = cute.sym_int()
            q_rs_sym = cute.sym_int(divisibility=D)
            k_rs_sym = cute.sym_int(divisibility=D)
            v_rs_sym = cute.sym_int(divisibility=D)
            q_f = make_fake_tensor(
                BFloat16, (s_q, heads_sym, D), stride=(q_rs_sym, D, 1), assumed_align=32
            )
            k_f = make_fake_tensor(
                BFloat16, (s_k, heads_sym, D), stride=(k_rs_sym, D, 1), assumed_align=32
            )
            v_f = make_fake_tensor(
                BFloat16, (s_k, heads_sym, D), stride=(v_rs_sym, D, 1), assumed_align=32
            )
            peer_ptrs_f = make_fake_tensor(Int64, (4,), stride=(1,), assumed_align=8)
            flags_f = make_fake_tensor(Int32, (flags_len,), stride=(1,), assumed_align=32)
            certified_f = make_fake_tensor(Int32, (heads_sym,), stride=(1,), assumed_align=32)
            variant = "poly_runtime_p2p_scatter" if use_poly else "native_runtime_p2p_scatter"
            code = cute.compile(
                _launch_dit_attn_runtime_p2p_scatter,
                q_f,
                k_f,
                v_f,
                peer_ptrs_f,
                Int32(9472),
                Int32(18944),
                Int32(28416),
                Int32(37888),
                Int32(0),
                Int32(12),
                Int32(56),
                flags_f,
                certified_f,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                Float32(19.0),
                pass2_budget,
                use_poly,
                options="--enable-tvm-ffi",
            )
            _compiled[key] = code
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _COMPILE_EVENTS.append(
            {
                "variant": variant,
                "key": tuple(str(x) for x in key),
                "use_polynomial": use_poly,
                "skip_norm_check": True,
                "skip_pass2": False,
                "online_softmax": False,
                "direct_p2p_scatter": True,
                "runtime_direct_p2p_scatter": True,
                "elapsed_ms": round(elapsed_ms, 3),
            }
        )
    return code


def _get_compiled_single_cert(device: torch.device):
    """Compile symbolic single-chunk norm-partials + head certification for standalone direct-P2P callers."""
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    key = ("single_cert", device_idx, capability)
    code = _compiled.get(key)
    if code is None:
        t0 = time.perf_counter()
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            assert cute is not None
            s_q = cute.sym_int()
            s_k = cute.sym_int()
            heads_sym = cute.sym_int()
            norm_tiles_sym = cute.sym_int()
            flags_len = cute.sym_int()
            q_rs_sym = cute.sym_int(divisibility=D)
            k_rs_sym = cute.sym_int(divisibility=D)
            q_f = make_fake_tensor(
                BFloat16, (s_q, heads_sym, D), stride=(q_rs_sym, D, 1), assumed_align=32
            )
            k_f = make_fake_tensor(
                BFloat16, (s_k, heads_sym, D), stride=(k_rs_sym, D, 1), assumed_align=32
            )
            partials_f = make_fake_compact_tensor(
                Float32, (heads_sym, 2, norm_tiles_sym), stride_order=(2, 1, 0), assumed_align=32
            )
            certified_f = make_fake_tensor(Int32, (heads_sym,), stride=(1,), assumed_align=32)
            flags_f = make_fake_tensor(Int32, (flags_len,), stride=(1,), assumed_align=32)
            code = cute.compile(
                _launch_dit_attn_single_cert,
                q_f,
                k_f,
                partials_f,
                certified_f,
                flags_f,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                Float32(495677.1),
                Int32(256),
                Int32(256),
                options="--enable-tvm-ffi",
            )
            _compiled[key] = code
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _COMPILE_EVENTS.append(
            {
                "variant": "single_cert",
                "key": tuple(str(x) for x in key),
                "use_polynomial": True,
                "skip_norm_check": False,
                "skip_pass2": False,
                "online_softmax": False,
                "elapsed_ms": round(elapsed_ms, 3),
            }
        )
    return code


_CERTIFIED_ONES_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _get_certified_ones(device: torch.device, heads: int) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, int(heads))
    t = _CERTIFIED_ONES_CACHE.get(key)
    if t is None:
        t = torch.ones((int(heads),), dtype=torch.int32, device=device)
        _CERTIFIED_ONES_CACHE[key] = t
    return t


# ---------------------------------------------------------------------------
# SwPowerCap-aware tail-row split & FlashInfer NHD auxiliary runner
# ---------------------------------------------------------------------------
_TAIL_FI_WS_BYTES = 128 * 1024 * 1024
_TAIL_FI_WS: dict[int, torch.Tensor] = {}
_TAIL_FI_WRAPPERS: dict[tuple[int, str, int, int, int, torch.dtype, float], Any] = {}
_TAIL_FI_PLAN_EVENTS: list[dict[str, Any]] = []


def get_tail_plan_events() -> list[dict[str, Any]]:
    """Return recorded FlashInfer tail-wrapper plan events for compile/plan audits."""
    return list(_TAIL_FI_PLAN_EVENTS)


def reset_tail_plan_events() -> None:
    """Clear recorded FlashInfer tail-wrapper plan telemetry events."""
    _TAIL_FI_PLAN_EVENTS.clear()


def compute_tail_split_rows(
    q_len: int,
    kv_len: int,
    *,
    max_tail_rows: int = PAIR_M,
    min_kv: int = CLUSTER_M,
) -> tuple[int, int]:
    """Return ``(s_q_main, tail_rows)`` for SwPowerCap-aware tail splitting.

    When ``0 < q_len % 512 <= max_tail_rows`` (default ``256`` = one 2-CTA half-cluster),
    the partial final 2-CTA cluster wastes 50% of its Q MMA and TMEM capacity on empty
    ``q_tile1`` rows while keeping full power draw across ``H`` partial clusters.
    Splitting out the final ``tail_rows`` into FlashInfer NHD leaves ``s_q_main`` an
    exact multiple of ``CLUSTER_M = 512`` with 100% full 2-CTA clusters.
    """
    if q_len <= CLUSTER_M or kv_len < min_kv or max_tail_rows <= 0:
        return q_len, 0
    rem = q_len % CLUSTER_M
    if 0 < rem <= max_tail_rows:
        return q_len - rem, rem
    return q_len, 0


def _get_flashinfer_nhd_wrapper(
    device: torch.device,
    backend: str,
    s_q: int,
    s_kv: int,
    heads: int,
    dtype: torch.dtype,
    scale: float,
) -> Any | None:
    if not IS_FLASHINFER_AVAILABLE:
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, backend, int(s_q), int(s_kv), int(heads), dtype, round(float(scale), 8))
    wrapper = _TAIL_FI_WRAPPERS.get(key)
    if wrapper is not None:
        return wrapper
    try:
        import flashinfer
    except Exception:  # noqa: BLE001
        return None
    t0 = time.perf_counter()
    ws = _TAIL_FI_WS.get(dev_idx)
    if ws is None:
        ws = torch.empty(_TAIL_FI_WS_BYTES, dtype=torch.uint8, device=device)
        _TAIL_FI_WS[dev_idx] = ws
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        ws,
        kv_layout="NHD",
        backend=backend,
    )
    qo_indptr = torch.tensor([0, int(s_q)], dtype=torch.int32, device=device)
    kv_indptr = torch.tensor([0, int(s_kv)], dtype=torch.int32, device=device)
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        int(heads),
        int(heads),
        D,
        causal=False,
        sm_scale=float(scale),
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    if len(_TAIL_FI_WRAPPERS) >= 64:
        _TAIL_FI_WRAPPERS.clear()
    _TAIL_FI_WRAPPERS[key] = wrapper
    _TAIL_FI_PLAN_EVENTS.append(
        {
            "backend": backend,
            "s_q": int(s_q),
            "s_kv": int(s_kv),
            "heads": int(heads),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    )
    return wrapper


@torch.no_grad()
def _run_flashinfer_or_sdpa_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    scale: float = SCALE,
    *,
    backend: str = "cute-dsl",
) -> torch.Tensor:
    """Compute dense BF16 attention on ``[1, S_q, H, 128]`` directly into ``out``."""
    s_q, heads = int(q.shape[1]), int(q.shape[2])
    s_kv = int(k.shape[1])
    if backend != "sdpa":
        wrapper = _get_flashinfer_nhd_wrapper(q.device, backend, s_q, s_kv, heads, q.dtype, scale)
        if wrapper is not None:
            q_rag = q.squeeze(0).contiguous()
            k_rag = k.squeeze(0).contiguous()
            v_rag = v.squeeze(0).contiguous()
            out_view = out.squeeze(0)
            if out_view.is_contiguous():
                wrapper.run(q_rag, k_rag, v_rag, out=out_view)
                return out
            res = wrapper.run(q_rag, k_rag, v_rag)
            out.copy_(res.unsqueeze(0))
            return out
    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    res_t = F.scaled_dot_product_attention(q_t, k_t, v_t, scale=float(scale), is_causal=False)
    out.copy_(res_t.transpose(1, 2))
    return out


def allocate_workspace(
    device: torch.device, total_clusters: int, heads: int, norm_tiles: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate per-call flags, norm partials, and head-certification scratch buffers."""
    flags = torch.zeros((2 * total_clusters + 2,), dtype=torch.int32, device=device)
    partials = torch.empty((heads, 2, norm_tiles), dtype=torch.float32, device=device)
    certified = torch.empty((heads,), dtype=torch.int32, device=device)
    return flags, partials, certified


@torch.no_grad()
def _run_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    workspace_provider: DitAttnWorkspaceProvider | None = None,
    return_flags: bool = False,
    use_polynomial: bool | None = None,
    skip_norm_check: bool = False,
    skip_pass2: bool = False,
    online_softmax: bool = False,
    pre_certified: torch.Tensor | None = None,
    pre_flags: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Low-level 2D 2-CTA CuTe-DSL launch onto ``q, k, v, out`` without tail splitting."""
    q_v, q_rs = _normalize_shd_view(q)
    k_v, k_rs = _normalize_shd_view(k)
    v_v, _v_rs = _normalize_shd_view(v)
    o_v, _o_rs = _normalize_shd_view(out)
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
    group_tiles = (q_len + CLUSTER_M - 1) // CLUSTER_M
    total_clusters = heads * group_tiles
    if total_clusters <= 0:
        return None

    if online_softmax:
        _bump_stat("native_online_1pass")
        if workspace_provider is _WORKSPACE_CACHE:
            _WORKSPACE_CACHE.last_flags = None
            _WORKSPACE_CACHE.last_certified = _get_certified_ones(q_v.device, heads)
        code = _get_compiled(q_v.device, online_softmax=True)
        with torch.cuda.device(q_v.device):
            code(q_v, k_v, v_v, o_v)
        if o_v.data_ptr() != out.data_ptr():
            out.copy_(o_v.unsqueeze(0))
        return None

    norm_tiles = (max(q_len, kv_len) + NORM_ROWS - 1) // NORM_ROWS
    weight_shift = _compute_weight_shift(kv_len)
    norm_limit_sq = _compute_norm_limit_sq(weight_shift)

    eff_skip_p2 = bool(skip_pass2) and not return_flags
    if eff_skip_p2:
        _bump_stat("poly_zero_launch" if use_polynomial is not False else "native_zero_launch")
        if workspace_provider is _WORKSPACE_CACHE:
            _WORKSPACE_CACHE.last_flags = None
            _WORKSPACE_CACHE.last_certified = _get_certified_ones(q_v.device, heads)
        code = _get_compiled(
            q_v.device,
            use_polynomial=use_polynomial,
            skip_norm_check=True,
            skip_pass2=True,
        )
        with torch.cuda.device(q_v.device):
            code(q_v, k_v, v_v, o_v, float(weight_shift))
        if o_v.data_ptr() != out.data_ptr():
            out.copy_(o_v.unsqueeze(0))
        return None

    if pre_certified is not None and pre_flags is not None:
        _bump_stat("poly_precertified" if use_polynomial is not False else "native_precertified")
        if workspace_provider is _WORKSPACE_CACHE:
            _WORKSPACE_CACHE.last_flags = pre_flags
            _WORKSPACE_CACHE.last_certified = pre_certified
        code = _get_compiled(
            q_v.device,
            use_polynomial=use_polynomial,
            skip_norm_check=True,
            skip_pass2=False,
            precertified=True,
        )
        with torch.cuda.device(q_v.device):
            code(q_v, k_v, v_v, o_v, pre_flags, pre_certified, float(weight_shift))
        if o_v.data_ptr() != out.data_ptr():
            out.copy_(o_v.unsqueeze(0))
        if return_flags:
            return pre_flags
        return None

    if workspace_provider is not None:
        flags, partials, certified = workspace_provider.get_workspace(
            q_v.device, total_clusters, heads, norm_tiles
        )
    else:
        flags, partials, certified = allocate_workspace(
            q_v.device, total_clusters, heads, norm_tiles
        )
    if skip_norm_check:
        _bump_stat("skip_norm_guarded" if use_polynomial is not False else "native_guarded")
        cert_ones = _get_certified_ones(q_v.device, heads)
        if workspace_provider is _WORKSPACE_CACHE:
            _WORKSPACE_CACHE.last_certified = cert_ones
        code = _get_compiled(
            q_v.device,
            use_polynomial=use_polynomial,
            skip_norm_check=True,
            skip_pass2=False,
        )
        with torch.cuda.device(q_v.device):
            code(q_v, k_v, v_v, o_v, flags, cert_ones, float(weight_shift))
    else:
        _bump_stat("poly_guarded" if use_polynomial is not False else "norm_native_guarded")
        _bump_stat("single_norm_partials_launches")
        if workspace_provider is _WORKSPACE_CACHE:
            _WORKSPACE_CACHE.last_certified = certified
        code = _get_compiled(
            q_v.device,
            use_polynomial=use_polynomial,
            skip_norm_check=False,
            skip_pass2=False,
        )
        with torch.cuda.device(q_v.device):
            code(
                q_v,
                k_v,
                v_v,
                o_v,
                flags,
                partials,
                certified,
                float(weight_shift),
                float(norm_limit_sq),
                int(q_rs),
                int(k_rs),
            )
    if o_v.data_ptr() != out.data_ptr():
        out.copy_(o_v.unsqueeze(0))
    if return_flags:
        return flags
    return None


@torch.no_grad()
def run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    workspace_provider: DitAttnWorkspaceProvider | None = None,
    return_flags: bool = False,
    use_polynomial: bool | None = None,
    skip_norm_check: bool = False,
    skip_pass2: bool = False,
    online_softmax: bool = False,
    tail_split: bool = False,
    tail_backend: str | None = None,
    tail_max_rows: int = PAIR_M,
    pre_certified: torch.Tensor | None = None,
    pre_flags: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Execute the SM100/SM103 2D 2-CTA CuTe-DSL BF16 attention kernel into ``out``.

    Supports optional SwPowerCap-aware tail splitting (``tail_split=True``), zero-launch
    static execution (``skip_pass2=True``), pre-certified dual-chunk execution
    (``pre_certified`` + ``pre_flags``), and exact 1-pass online-softmax execution
    (``online_softmax=True``).
    """
    q_len = int(q.shape[1])
    kv_len = int(k.shape[1])
    s_q_main, tail_rows = (
        compute_tail_split_rows(q_len, kv_len, max_tail_rows=tail_max_rows)
        if tail_split
        else (q_len, 0)
    )
    if tail_rows <= 0:
        return _run_core(
            q,
            k,
            v,
            out,
            workspace_provider=workspace_provider,
            return_flags=return_flags,
            use_polynomial=use_polynomial,
            skip_norm_check=skip_norm_check,
            skip_pass2=skip_pass2,
            online_softmax=online_softmax,
            pre_certified=pre_certified,
            pre_flags=pre_flags,
        )

    flags = _run_core(
        q[:, :s_q_main],
        k,
        v,
        out[:, :s_q_main],
        workspace_provider=workspace_provider,
        return_flags=return_flags,
        use_polynomial=use_polynomial,
        skip_norm_check=skip_norm_check,
        skip_pass2=skip_pass2,
        online_softmax=online_softmax,
        pre_certified=pre_certified,
        pre_flags=pre_flags,
    )
    eff_tail_backend = _tail_backend_env() if tail_backend is None else str(tail_backend)
    _run_flashinfer_or_sdpa_bshd(
        q[:, s_q_main:],
        k,
        v,
        out[:, s_q_main:],
        scale=SCALE,
        backend=eff_tail_backend,
    )
    return flags


class _DitAttnCuteWorkspaceCache:
    """Per-device workspace cache matching ``DitAttnWorkspaceProvider``."""

    def __init__(self) -> None:
        self.workspaces: dict[
            tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self.last_flags: torch.Tensor | None = None
        self.last_certified: torch.Tensor | None = None

    def get_workspace(
        self,
        device: torch.device,
        total_clusters: int,
        heads: int,
        norm_tiles: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = (dev_idx, total_clusters, heads, norm_tiles)
        ws = self.workspaces.get(key)
        if ws is None:
            if len(self.workspaces) >= 64:
                self.workspaces.clear()
            ws = allocate_workspace(device, total_clusters, heads, norm_tiles)
            self.workspaces[key] = ws
        self.last_flags = ws[0]
        self.last_certified = ws[2]
        return ws


class _DitAttnSplitCertWorkspaceCache:
    """Per-device workspace cache for combined (H0+H1)-head dual-chunk runtime certification."""

    def __init__(self) -> None:
        self.workspaces: dict[
            tuple[int, int, int, int, int, int],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self.last_flags0: torch.Tensor | None = None
        self.last_flags1: torch.Tensor | None = None
        self.last_certified0: torch.Tensor | None = None
        self.last_certified1: torch.Tensor | None = None

    def get_workspace(
        self,
        device: torch.device,
        clusters0: int,
        clusters1: int,
        h0: int,
        h1: int,
        norm_tiles: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = (dev_idx, int(clusters0), int(clusters1), int(h0), int(h1), int(norm_tiles))
        ws = self.workspaces.get(key)
        if ws is None:
            if len(self.workspaces) >= 64:
                self.workspaces.clear()
            flags0 = torch.zeros((2 * int(clusters0) + 2,), dtype=torch.int32, device=device)
            flags1 = torch.zeros((2 * int(clusters1) + 2,), dtype=torch.int32, device=device)
            partials = torch.empty(
                (int(h0) + int(h1), 2, int(norm_tiles)), dtype=torch.float32, device=device
            )
            cert0 = torch.empty((int(h0),), dtype=torch.int32, device=device)
            cert1 = torch.empty((int(h1),), dtype=torch.int32, device=device)
            ws = (flags0, flags1, partials, cert0, cert1)
            self.workspaces[key] = ws
        self.last_flags0 = ws[0]
        self.last_flags1 = ws[1]
        self.last_certified0 = ws[3]
        self.last_certified1 = ws[4]
        return ws


_WORKSPACE_CACHE = _DitAttnCuteWorkspaceCache()
_SPLIT_CERT_WORKSPACE_CACHE = _DitAttnSplitCertWorkspaceCache()
_DEVICE_CLUSTERS_CACHE: dict[int, int] = {}
_STATIC_CERT_ROUNDING_MARGIN = 1.02
_DEFAULT_ROPE_ROTARY_DIM = 96
_DEFAULT_ROPE_LAYOUT = "half_split"
_STARTUP_FORCE_FI_RATIO_SQ = 16.0
_STARTUP_FORCE_FI_EXTREME_RATIO_SQ = 10000.0
_HEAD_SELECTIVE_WHOLE_LAYER_FRAC = 0.5

_LAYER_NORM_PROD_BOUNDS: dict[int, float] = {}
_LAYER_NAIVE_NORM_PROD_BOUNDS: dict[int, float] = {}
_LAYER_ROPE_NORM_PROD_BOUNDS: dict[int, float] = {}
_LAYER_HEAD_NORM_PROD_BOUNDS: dict[int, list[float]] = {}
_LAYER_CERT_AUDIT: dict[int, dict[str, Any]] = {}
_LAYER_FORCE_FLASHINFER: set[int] = set()
_LAYER_ONLINE_SOFTMAX: set[int] = set()
_LAYER_FORCE_FI_HEADS: dict[int, frozenset[int]] = {}
_WARMUP_RETRY_BUF: dict[int, torch.Tensor] = {}
_WARMUP_HEAD_RETRY_BUF: dict[int, torch.Tensor] = {}
_WARMUP_NUM_HEADS: dict[int, int] = {}
_RUNTIME_RETRY_COUNTERS: dict[int, dict[str, torch.Tensor]] = {}
_RUNTIME_RETRY_LOG_SEQ: dict[int, int] = {}
_MAX_LOG_LAYERS = 64
_MAX_LOG_HEADS = 64


def _env_flag(name: str, default: str = "1") -> bool:
    raw = os.environ.get(name, default).strip().lower()
    return raw not in ("0", "false", "no", "off")


def _dit_attn_cute_env_enabled() -> bool:
    return _env_flag("TRTLLM_H3_DIT_ATTN_CUTE", "1")


def _static_cert_env_enabled() -> bool:
    return _env_flag("TRTLLM_H3_DIT_ATTN_STATIC_CERT", "1")


def _pass2_route_env_enabled() -> bool:
    return _env_flag("TRTLLM_H3_DIT_ATTN_PASS2_ROUTE", "1")


def _retry_counter_log_env_enabled() -> bool:
    """Opt-in zero-sync device-side retry/cert counter logging (default OFF = 0 overhead)."""
    return _env_flag("TRTLLM_H3_DIT_ATTN_LOG_RETRY_COUNTERS", "0")


def _get_runtime_retry_counters(
    device: torch.device,
    *,
    num_layers: int = _MAX_LOG_LAYERS,
    num_heads: int = _MAX_LOG_HEADS,
) -> dict[str, torch.Tensor]:
    """Allocate static CUDA int32 counter buffers once per device (CUDA-graph safe)."""
    dev_idx = (
        device.index
        if device.index is not None
        else (torch.cuda.current_device() if device.type == "cuda" else 0)
    )
    bufs = _RUNTIME_RETRY_COUNTERS.get(dev_idx)
    if bufs is not None:
        return bufs
    bufs = {
        "calls": torch.zeros((num_layers, 2), dtype=torch.int32, device=device),
        "pass2_any_retry_launches": torch.zeros((num_layers, 2), dtype=torch.int32, device=device),
        "pass2_exec_launches": torch.zeros((num_layers, 2), dtype=torch.int32, device=device),
        "pass2_retry_ctas": torch.zeros((num_layers, num_heads), dtype=torch.int32, device=device),
        "pass2_retry_heads": torch.zeros((num_layers, num_heads), dtype=torch.int32, device=device),
        "uncertified_heads": torch.zeros((num_layers, num_heads), dtype=torch.int32, device=device),
    }
    _RUNTIME_RETRY_COUNTERS[dev_idx] = bufs
    return bufs


@torch.no_grad()
def _accumulate_runtime_retry_counters(
    bufs: dict[str, torch.Tensor],
    *,
    layer_idx: int,
    head_offset: int,
    heads: int,
    flags: torch.Tensor,
    certified: torch.Tensor | None,
) -> None:
    """Accumulate per-layer/per-head retry & cert counters strictly on device (zero host sync)."""
    if layer_idx < 0 or layer_idx >= int(bufs["calls"].shape[0]):
        return
    chunk_idx = 1 if heads <= 2 else 0
    bufs["calls"][layer_idx, chunk_idx].add_(1)
    any_retry = (flags[-2:-1] != 0).to(torch.int32).squeeze(0)
    exec_p2 = (flags[-1:] != 0).to(torch.int32).squeeze(0)
    bufs["pass2_any_retry_launches"][layer_idx, chunk_idx].add_(any_retry)
    bufs["pass2_exec_launches"][layer_idx, chunk_idx].add_(exec_p2)
    max_h = int(bufs["pass2_retry_ctas"].shape[1])
    if head_offset >= 0 and head_offset + heads <= max_h:
        cta_slots = int(flags.shape[0]) - 2
        if cta_slots > 0 and (cta_slots % heads) == 0:
            nz = flags[:cta_slots].view(heads, cta_slots // heads) != 0
            cta_cnt = nz.sum(dim=1, dtype=torch.int32)
            head_any = (cta_cnt != 0).to(torch.int32)
            bufs["pass2_retry_ctas"][layer_idx, head_offset : head_offset + heads].add_(cta_cnt)
            bufs["pass2_retry_heads"][layer_idx, head_offset : head_offset + heads].add_(head_any)
        if certified is not None and int(certified.shape[0]) >= heads:
            uncert = (certified[:heads] == 0).to(torch.int32)
            bufs["uncertified_heads"][layer_idx, head_offset : head_offset + heads].add_(uncert)


@torch.no_grad()
def reset_runtime_retry_counters(device: torch.device | None = None) -> None:
    """Zero device-side runtime retry & certification counters without reallocating."""
    if device is None:
        for bufs in _RUNTIME_RETRY_COUNTERS.values():
            for t in bufs.values():
                t.zero_()
        return
    dev_idx = (
        device.index
        if device.index is not None
        else (torch.cuda.current_device() if device.type == "cuda" else 0)
    )
    bufs = _RUNTIME_RETRY_COUNTERS.get(dev_idx)
    if bufs is not None:
        for t in bufs.values():
            t.zero_()


@torch.no_grad()
def dump_runtime_retry_counters(
    device: torch.device | None = None,
    *,
    group: Any = None,
    request_tag: str = "",
    out_jsonl: str | None = None,
    reset: bool = True,
) -> dict[str, Any] | None:
    """Read & emit per-layer/per-head retry & certification counters ONCE after denoise completes."""
    if not _retry_counter_log_env_enabled():
        return None
    if device is None:
        dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    else:
        dev_idx = (
            device.index
            if device.index is not None
            else (torch.cuda.current_device() if device.type == "cuda" else 0)
        )
    bufs = _RUNTIME_RETRY_COUNTERS.get(dev_idx)
    if bufs is None:
        return None
    rank = (
        dist.get_rank(group)
        if (group is not None and dist.is_available() and dist.is_initialized())
        else (dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0)
    )
    local_cpu = {k: v.detach().cpu().tolist() for k, v in bufs.items()}
    per_layer: dict[str, Any] = {}
    total_calls = 0
    total_any_retry = 0
    total_exec = 0
    total_retry_ctas = 0
    total_uncert_head_calls = 0
    for l_idx, (c0, c1) in enumerate(local_cpu["calls"]):
        c_tot = int(c0) + int(c1)
        if c_tot <= 0:
            continue
        ar0, ar1 = (int(x) for x in local_cpu["pass2_any_retry_launches"][l_idx])
        ex0, ex1 = (int(x) for x in local_cpu["pass2_exec_launches"][l_idx])
        ctas_by_h = {
            str(h): int(v) for h, v in enumerate(local_cpu["pass2_retry_ctas"][l_idx]) if int(v) > 0
        }
        heads_retry = {
            str(h): int(v)
            for h, v in enumerate(local_cpu["pass2_retry_heads"][l_idx])
            if int(v) > 0
        }
        heads_uncert = {
            str(h): int(v)
            for h, v in enumerate(local_cpu["uncertified_heads"][l_idx])
            if int(v) > 0
        }
        l_ctas = sum(ctas_by_h.values())
        l_uncert = sum(heads_uncert.values())
        total_calls += c_tot
        total_any_retry += ar0 + ar1
        total_exec += ex0 + ex1
        total_retry_ctas += l_ctas
        total_uncert_head_calls += l_uncert
        per_layer[str(l_idx)] = {
            "calls_by_chunk": [int(c0), int(c1)],
            "pass2_any_retry_by_chunk": [ar0, ar1],
            "pass2_exec_by_chunk": [ex0, ex1],
            "pass2_retry_ctas_by_global_head": ctas_by_h,
            "pass2_retry_launches_by_global_head": heads_retry,
            "uncertified_launches_by_global_head": heads_uncert,
        }
    seq_idx = _RUNTIME_RETRY_LOG_SEQ.get(dev_idx, 0)
    _RUNTIME_RETRY_LOG_SEQ[dev_idx] = seq_idx + 1
    record = {
        "schema": "r7.dit_attn_retry_counters/1",
        "rank": int(rank),
        "device_index": int(dev_idx),
        "dump_index": int(seq_idx),
        "request_tag": request_tag,
        "total_runtime_chunk_calls": total_calls,
        "total_pass2_any_retry_launches": total_any_retry,
        "total_pass2_exec_launches": total_exec,
        "total_pass2_retry_ctas": total_retry_ctas,
        "total_uncertified_head_launches": total_uncert_head_calls,
        "per_layer": per_layer,
    }
    if reset:
        for t in bufs.values():
            t.zero_()
    target_path = out_jsonl or os.environ.get(
        "TRTLLM_H3_DIT_ATTN_RETRY_LOG_PATH",
        os.path.join(tempfile.gettempdir(), f"h3_dit_attn_retry_counters_rank{rank}.jsonl"),
    )
    if target_path:
        with open(target_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    if total_calls > 0:
        nonzero_layers = {
            k: (v["pass2_exec_by_chunk"], sum(v["pass2_retry_ctas_by_global_head"].values()))
            for k, v in per_layer.items()
            if sum(v["pass2_any_retry_by_chunk"]) > 0 or v["uncertified_launches_by_global_head"]
        }
        logger.info(
            f"H3DitAttnCute retry counters [rank={rank} dump={seq_idx} tag={request_tag!r}]: "
            f"calls={total_calls} pass2_any_retry={total_any_retry} pass2_exec={total_exec} "
            f"retry_ctas={total_retry_ctas} uncert_head_calls={total_uncert_head_calls} "
            f"nonzero_layers={nonzero_layers}"
        )
    return record


def _direct_p2p_scatter_env_enabled() -> bool:
    """When True (default), static 2-head Chunk-1 scatters directly from epilogue SMEM to 4 peers."""
    return _env_flag("TRTLLM_H3_DIT_ATTN_DIRECT_P2P_SCATTER", "1")


def _split_cert_env_enabled() -> bool:
    """When True (default), runtime 12+2 chunks share ONE combined 14-head norm_partials/certify pass."""
    return _env_flag("TRTLLM_H3_DIT_ATTN_SPLIT_CERT", "1")


def _rope_coupled_cert_env_enabled() -> bool:
    """When True (default), use exact RoPE-coupled RMSNorm block-operator-norm static bound."""
    return _env_flag("TRTLLM_H3_DIT_ATTN_ROPE_COUPLED_CERT", "1")


def producer_norm_cert_env_enabled() -> bool:
    """When True (default), QKV producer emits post-RoPE Q/K tile norm maxima for runtime-checked layers."""
    if "H3_PRODUCER_NORM_CERT" in os.environ:
        return _env_flag("H3_PRODUCER_NORM_CERT", "1")
    return _env_flag("TRTLLM_H3_PRODUCER_NORM_CERT", "1")


def _runtime_direct_p2p_scatter_env_enabled() -> bool:
    """When True (default), runtime-checked 2-head Chunk-1 scatters directly to 4 peers with Pass-2 retry."""
    if "H3_RUNTIME_DIRECT_P2P_SCATTER" in os.environ:
        return _env_flag("H3_RUNTIME_DIRECT_P2P_SCATTER", "1")
    return _env_flag("TRTLLM_H3_DIT_ATTN_RUNTIME_DIRECT_P2P_SCATTER", "1")


def _static_zero_launch_mode() -> str:
    """Return static zero-launch policy: ``'poly'`` (default, 38/50 layers), ``'strict'``, or ``'off'``.

    Under ``'poly'``, all 38 polynomial-statically-certified layers run the single-kernel 2D
    ``h3_dit_attn_cute_static_kernel`` (0 ``reset_flags``, 0 ``pass2``, 0 ``norm_partials``,
    0 ``warp_flags`` SMEM). Mathematically, ``prod_bnd <= _compute_norm_limit_sq(ws)`` bounds
    ``|s_ij| <= 89.78`` and ``total = sum_j 2^(s_ij - 19) in [6.9e-29, 7.7e+25]`` for all
    ``kv_len <= 38144`` — 9+ orders of magnitude above FP32 min normal (1.18e-38) and 12+ orders
    below FP32 max (3.40e+38), with 0/14,896 observed retries across all 4 ranks in baseline.
    """
    raw = os.environ.get("TRTLLM_H3_DIT_ATTN_STATIC_ZERO_LAUNCH", "poly").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return "off"
    if raw in ("strict", "no_retry"):
        return "strict"
    return "poly"


def _runtime_native_env_enabled() -> bool:
    """When True (opt-in), uncertified runtime layers skip ``norm_partials`` via native exp2+Pass2.

    Defaults to ``False`` (use ``use_poly=True`` + ``norm_partials`` on the 7 runtime layers
    [3, 36, 37, 38, 40, 43, 44]): under GEMM-interleaved SwPowerCap, avoiding MUFU.EX2's +8.7%
    SM cycle penalty across 343 runtime layers/req outweighs the ~25 ms/req norm_partials cost.
    """
    return _env_flag("TRTLLM_H3_DIT_ATTN_RUNTIME_NATIVE", "0")


def _online_outlier_env_enabled() -> bool:
    """When True (opt-in), outlier layers (e.g. L45..49) use 1-pass online 2-CTA CuTe-DSL instead of FlashInfer.

    Defaults to ``False``: GB200 Wave-5 steady-state measurements proved 1-pass online softmax
    (7.33-7.39 ms) is +250..+290 us slower than FlashInfer NHD (7.08-7.10 ms), so L45..L49
    stay on FlashInfer while L0..L44 run ``native_zero_launch`` + ``native_guarded`` (2 startup
    binaries total, 0 measured compile misses).
    """
    return _env_flag("TRTLLM_H3_DIT_ATTN_ONLINE_OUTLIER", "0")


def _online_all_env_enabled() -> bool:
    """When True (opt-in), route all layers through 1-pass online 2-CTA CuTe-DSL (single binary)."""
    return _env_flag("TRTLLM_H3_DIT_ATTN_ONLINE_ALL", "0")


def _tail_split_env_enabled() -> bool:
    """Default OFF: GB200 Wave-2 benchmarks proved unsplit beats tail-split by 150-370 us."""
    return _env_flag("TRTLLM_H3_DIT_ATTN_TAIL_SPLIT", "0")


def _tail_max_rows_env() -> int:
    raw = os.environ.get("TRTLLM_H3_DIT_ATTN_TAIL_MAX_ROWS", str(PAIR_M)).strip()
    try:
        return max(0, min(CLUSTER_M - 1, int(raw)))
    except ValueError:
        return PAIR_M


def _tail_backend_env() -> str:
    raw = os.environ.get("TRTLLM_H3_DIT_ATTN_TAIL_BACKEND", "cute-dsl").strip().lower()
    return raw if raw in ("cute-dsl", "fa2", "auto", "sdpa") else "cute-dsl"


def _head_selective_env_enabled() -> bool:
    """Default OFF: baseline ABBA showed head-selective index_select/index_copy_ regressed +157.4 ms."""
    return _env_flag("TRTLLM_H3_DIT_ATTN_HEAD_SELECTIVE", "0")


def _cached_device_clusters(device: torch.device) -> int:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _DEVICE_CLUSTERS_CACHE.get(dev_idx)
    if n is None:
        n = _device_pass2_clusters(device)
        _DEVICE_CLUSTERS_CACHE[dev_idx] = n
    return n


def compute_rope_coupled_rmsnorm_bound(
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    *,
    rotary_dim: int = _DEFAULT_ROPE_ROTARY_DIM,
    rope_layout: str = _DEFAULT_ROPE_LAYOUT,
    rounding_margin: float = _STATIC_CERT_ROUNDING_MARGIN,
) -> dict[str, Any]:
    """Compute exact RoPE-coupled RMSNorm dot-product supremum over ALL finite inputs and angles.

    Mathematical theorem (unconditional, input-independent):
      For ``PerHeadRMSNorm`` (``use_gemma=False, eps > 0``) followed by orthogonal 2D RoPE on
      ``rotary_dim`` channels (``half_split`` pairs ``(j, j + rotary_dim // 2)`` or
      ``interleaved`` pairs ``(2j, 2j + 1)``) and identity pass-through on ``[rotary_dim, D)``:
        ``u = x / sqrt(mean(x^2) + eps_q)`` satisfies ``||u||_2 < sqrt(D)``,
        ``v = y / sqrt(mean(y^2) + eps_k)`` satisfies ``||v||_2 < sqrt(D)``.
      Under relative RoPE rotation ``R(dtheta) = R(theta_p)^T R(theta_r)``, the coupled operator
      ``A(dtheta) = diag(w_q) R(dtheta) diag(w_k)`` decomposes into ``rotary_dim // 2``
      independent 2x2 blocks ``A_j(phi_j)`` and ``D - rotary_dim`` independent 1x1 blocks:
        * For each 2x2 rotary block ``(a, b)``,
          ``sup_{phi in [0, 2pi)} ||A_j(phi)||_2 = max(|w_q[a]|, |w_q[b]|) * max(|w_k[a]|, |w_k[b]|)``
          (upper bound by submultiplicativity; attained at ``phi in {0, pi/2}``).
        * For each unrotated channel ``c >= rotary_dim``,
          ``|w_q[c] * w_k[c]|``.
      With coordinate-wise BF16 rounding ``|delta| <= 2^-8``, blockwise Cauchy-Schwarz yields
      ``|q_bf16^T k_bf16| < (1 + 2^-8)^2 * D * op_norm <= rounding_margin^2 * D * op_norm``
      for ALL finite ``x, y in R^D`` and ALL token positions.
    """
    wq = w_q.detach().float().abs().reshape(-1)
    wk = w_k.detach().float().abs().reshape(-1)
    dim = int(wq.numel())
    if dim != D or int(wk.numel()) != D:
        raise ValueError(
            f"Expected 1D weights of length {D}, got {int(wq.numel())}, {int(wk.numel())}."
        )
    rot = int(rotary_dim)
    if rot < 0 or rot > dim or (rot % 2) != 0:
        raise ValueError(f"Invalid rotary_dim={rot} for dim={dim}.")

    q_max = float(wq.max().item())
    k_max = float(wk.max().item())
    q_bnd_naive = float(dim) * q_max * q_max * float(rounding_margin)
    k_bnd_naive = float(dim) * k_max * k_max * float(rounding_margin)
    naive_prod_bnd = (q_bnd_naive + 1.0) * (k_bnd_naive + 1.0)

    block_op_norms: list[tuple[float, str]] = []
    half_rot = rot // 2
    if half_rot > 0:
        if rope_layout == "half_split":
            wq_pair = torch.maximum(wq[:half_rot], wq[half_rot:rot])
            wk_pair = torch.maximum(wk[:half_rot], wk[half_rot:rot])
            rot_ops = (wq_pair * wk_pair).tolist()
            for j, val in enumerate(rot_ops):
                block_op_norms.append((float(val), f"rot_pair({j},{j + half_rot})"))
        elif rope_layout == "interleaved":
            wq_pair = torch.maximum(wq[0:rot:2], wq[1:rot:2])
            wk_pair = torch.maximum(wk[0:rot:2], wk[1:rot:2])
            rot_ops = (wq_pair * wk_pair).tolist()
            for j, val in enumerate(rot_ops):
                block_op_norms.append((float(val), f"rot_pair({2 * j},{2 * j + 1})"))
        else:
            raise ValueError(f"Unsupported rope_layout={rope_layout!r}.")
    if rot < dim:
        pass_ops = (wq[rot:dim] * wk[rot:dim]).tolist()
        for off, val in enumerate(pass_ops):
            block_op_norms.append((float(val), f"passthrough({rot + off})"))

    op_norm, peak_block = max(block_op_norms, key=lambda x: x[0])
    # Conservative margin^2 (1.0404) covers 5x worst-case BF16 rounding (1 + 2^-8)^2 = 1.007828.
    dot_sup = float(dim) * op_norm * (float(rounding_margin) ** 2)
    rope_prod_bnd = dot_sup * dot_sup
    # Never looser than naive Cauchy-Schwarz bound.
    eff_rope_prod_bnd = min(naive_prod_bnd, rope_prod_bnd)
    return {
        "naive_prod_bnd": naive_prod_bnd,
        "rope_prod_bnd": eff_rope_prod_bnd,
        "raw_rope_prod_bnd": rope_prod_bnd,
        "dot_sup_rope": dot_sup,
        "op_norm_rope": op_norm,
        "naive_op_norm": q_max * k_max,
        "tightening_ratio_sq": naive_prod_bnd / max(eff_rope_prod_bnd, 1e-12),
        "peak_block": peak_block,
        "rotary_dim": rot,
        "rope_layout": rope_layout,
    }


def _extract_rmsnorm_per_head_bounds(
    norm_q: Any,
    norm_k: Any,
    *,
    num_heads: int = 56,
    rotary_dim: int | None = _DEFAULT_ROPE_ROTARY_DIM,
    rope_layout: str = _DEFAULT_ROPE_LAYOUT,
    use_rope_coupled: bool | None = None,
) -> tuple[float | None, list[float] | None, dict[str, Any] | None]:
    """Compute exact RMSNorm static squared dot-product bound (layer max + optional per-head + audit)."""
    if norm_q is None or norm_k is None:
        return None, None, None
    if bool(getattr(norm_q, "use_gemma", False)) or bool(getattr(norm_k, "use_gemma", False)):
        return None, None, None
    eps_q = float(getattr(norm_q, "variance_epsilon", getattr(norm_q, "eps", 0.0)) or 0.0)
    eps_k = float(getattr(norm_k, "variance_epsilon", getattr(norm_k, "eps", 0.0)) or 0.0)
    w_q = getattr(norm_q, "weight", None)
    w_k = getattr(norm_k, "weight", None)
    if eps_q <= 0.0 or eps_k <= 0.0 or w_q is None or w_k is None:
        return None, None, None
    eff_rope = (
        _rope_coupled_cert_env_enabled() if use_rope_coupled is None else bool(use_rope_coupled)
    )
    nq, nk = int(w_q.numel()), int(w_k.numel())
    if nq == D and nk == D:
        if rotary_dim is not None:
            info = compute_rope_coupled_rmsnorm_bound(
                w_q, w_k, rotary_dim=int(rotary_dim), rope_layout=rope_layout
            )
            active = info["rope_prod_bnd"] if eff_rope else info["naive_prod_bnd"]
            return active, None, info
        q_max = float(w_q.detach().float().abs().max().item())
        k_max = float(w_k.detach().float().abs().max().item())
        q_bnd = float(D) * q_max * q_max * _STATIC_CERT_ROUNDING_MARGIN
        k_bnd = float(D) * k_max * k_max * _STATIC_CERT_ROUNDING_MARGIN
        naive = (q_bnd + 1.0) * (k_bnd + 1.0)
        return (
            naive,
            None,
            {"naive_prod_bnd": naive, "rope_prod_bnd": naive, "tightening_ratio_sq": 1.0},
        )
    if nq == nk and (nq % D) == 0 and (nq // D) >= 1:
        h_cnt = nq // D
        wq_2d = w_q.detach().float().reshape(h_cnt, D)
        wk_2d = w_k.detach().float().reshape(h_cnt, D)
        per_head_naive: list[float] = []
        per_head_rope: list[float] = []
        for h_i in range(h_cnt):
            if rotary_dim is not None:
                info_h = compute_rope_coupled_rmsnorm_bound(
                    wq_2d[h_i], wk_2d[h_i], rotary_dim=int(rotary_dim), rope_layout=rope_layout
                )
                per_head_naive.append(float(info_h["naive_prod_bnd"]))
                per_head_rope.append(float(info_h["rope_prod_bnd"]))
            else:
                qm = float(wq_2d[h_i].abs().max().item())
                km = float(wk_2d[h_i].abs().max().item())
                val = (float(D) * qm * qm * _STATIC_CERT_ROUNDING_MARGIN + 1.0) * (
                    float(D) * km * km * _STATIC_CERT_ROUNDING_MARGIN + 1.0
                )
                per_head_naive.append(val)
                per_head_rope.append(val)
        active_list = per_head_rope if eff_rope else per_head_naive
        naive_max = max(per_head_naive)
        rope_max = max(per_head_rope)
        info = {
            "naive_prod_bnd": naive_max,
            "rope_prod_bnd": rope_max,
            "tightening_ratio_sq": naive_max / max(rope_max, 1e-12),
            "rotary_dim": rotary_dim,
            "rope_layout": rope_layout,
        }
        return max(active_list), active_list, info
    return None, None, None


def get_layer_cert_audit() -> dict[int, dict[str, Any]]:
    """Return per-layer naive vs exact RoPE-coupled RMSNorm certification proof audit."""
    return {k: dict(v) for k, v in _LAYER_CERT_AUDIT.items()}


def register_dit_attn_layer_norm_bounds(
    blocks: Sequence[Any],
    device: torch.device,
    *,
    rank: int = 0,
    ref_weight_shift: int = 19,
    ref_kv_len: int = 37912,
    num_heads: int = 56,
    rotary_dim: int | None = _DEFAULT_ROPE_ROTARY_DIM,
    rope_layout: str = _DEFAULT_ROPE_LAYOUT,
) -> dict[str, Any]:
    """Compute exact RMSNorm-derived per-layer and per-head static dot-product bounds at startup.

    Uses the exact RoPE-coupled block-operator-norm theorem (``compute_rope_coupled_rmsnorm_bound``)
    when ``TRTLLM_H3_DIT_ATTN_ROPE_COUPLED_CERT=1`` (default) and ``rotary_dim`` is provided,
    and also records the naive uncoupled Cauchy-Schwarz bound for side-by-side audit telemetry.
    Never certifies any layer from observed activations alone — every static promotion is
    unconditionally proven across all finite inputs and all RoPE angles.
    """
    _LAYER_NORM_PROD_BOUNDS.clear()
    _LAYER_NAIVE_NORM_PROD_BOUNDS.clear()
    _LAYER_ROPE_NORM_PROD_BOUNDS.clear()
    _LAYER_HEAD_NORM_PROD_BOUNDS.clear()
    _LAYER_CERT_AUDIT.clear()
    _LAYER_FORCE_FLASHINFER.clear()
    _LAYER_ONLINE_SOFTMAX.clear()
    _LAYER_FORCE_FI_HEADS.clear()
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ref_limit_sq = _compute_norm_limit_sq(int(ref_weight_shift))
    ref_no_retry_sq = _compute_no_retry_norm_limit_sq(int(ref_weight_shift), int(ref_kv_len))
    head_sel = _head_selective_env_enabled()
    online_outlier = _online_outlier_env_enabled()
    rope_coupled_enabled = _rope_coupled_cert_env_enabled() and rotary_dim is not None
    startup_ratio_sq = (
        _STARTUP_FORCE_FI_RATIO_SQ
        if online_outlier
        else (_STARTUP_FORCE_FI_EXTREME_RATIO_SQ if head_sel else _STARTUP_FORCE_FI_RATIO_SQ)
    )

    strict_no_retry_layers: list[int] = []
    static_cert_layers: list[int] = []
    runtime_check_layers: list[int] = []
    startup_fi_layers: list[int] = []
    startup_online_layers: list[int] = []
    per_head_partial_layers: list[int] = []
    rope_promoted_static_layers: list[int] = []
    rope_promoted_strict_layers: list[int] = []

    def _classify_tier(bnd: float) -> str:
        if bnd <= ref_no_retry_sq:
            return "strict_no_retry"
        if bnd <= ref_limit_sq:
            return "static_poly"
        if _pass2_route_env_enabled() and bnd > startup_ratio_sq * ref_limit_sq:
            return "startup_online" if online_outlier else "startup_flashinfer"
        return "runtime_check"

    for idx, blk in enumerate(blocks):
        raw_blk = getattr(blk, "_orig_mod", blk)
        attn = getattr(raw_blk, "attn", None)
        norm_q = getattr(attn, "norm_q", None)
        norm_k = getattr(attn, "norm_k", None)
        blk_rot = getattr(attn, "rotary_dim", rotary_dim)
        prod_bnd, per_head_bnds, info = _extract_rmsnorm_per_head_bounds(
            norm_q,
            norm_k,
            num_heads=num_heads,
            rotary_dim=int(blk_rot) if blk_rot is not None else None,
            rope_layout=rope_layout,
            use_rope_coupled=rope_coupled_enabled,
        )
        if prod_bnd is None:
            runtime_check_layers.append(idx)
            _LAYER_CERT_AUDIT[idx] = {
                "layer_idx": idx,
                "active_tier": "runtime_check",
                "reason": "non_rmsnorm_or_missing_weight",
            }
            continue
        _LAYER_NORM_PROD_BOUNDS[idx] = prod_bnd
        naive_bnd = float(info["naive_prod_bnd"]) if info is not None else prod_bnd
        rope_bnd = float(info["rope_prod_bnd"]) if info is not None else prod_bnd
        _LAYER_NAIVE_NORM_PROD_BOUNDS[idx] = naive_bnd
        _LAYER_ROPE_NORM_PROD_BOUNDS[idx] = rope_bnd
        naive_tier = _classify_tier(naive_bnd)
        rope_tier = _classify_tier(rope_bnd)
        active_tier = _classify_tier(prod_bnd)
        if naive_bnd > ref_limit_sq and rope_bnd <= ref_limit_sq:
            rope_promoted_static_layers.append(idx)
        if naive_bnd > ref_no_retry_sq and rope_bnd <= ref_no_retry_sq:
            rope_promoted_strict_layers.append(idx)
        _LAYER_CERT_AUDIT[idx] = {
            "layer_idx": idx,
            "naive_prod_bnd": naive_bnd,
            "rope_prod_bnd": rope_bnd,
            "active_prod_bnd": prod_bnd,
            "ref_limit_sq": ref_limit_sq,
            "ref_no_retry_sq": ref_no_retry_sq,
            "naive_ratio_to_limit": naive_bnd / max(ref_limit_sq, 1e-12),
            "rope_ratio_to_limit": rope_bnd / max(ref_limit_sq, 1e-12),
            "tightening_ratio_sq": naive_bnd / max(rope_bnd, 1e-12),
            "naive_tier": naive_tier,
            "rope_tier": rope_tier,
            "active_tier": active_tier,
            "promoted_to_static_by_rope": bool(
                naive_bnd > ref_limit_sq and rope_bnd <= ref_limit_sq
            ),
            "promoted_to_strict_by_rope": bool(
                naive_bnd > ref_no_retry_sq and rope_bnd <= ref_no_retry_sq
            ),
            "peak_block": info.get("peak_block") if info is not None else None,
            "rotary_dim": info.get("rotary_dim") if info is not None else None,
            "rope_layout": info.get("rope_layout") if info is not None else None,
        }
        if per_head_bnds is not None:
            _LAYER_HEAD_NORM_PROD_BOUNDS[idx] = per_head_bnds
            if any(b <= ref_limit_sq for b in per_head_bnds) and any(
                b > ref_limit_sq for b in per_head_bnds
            ):
                per_head_partial_layers.append(idx)
        if prod_bnd <= ref_no_retry_sq:
            strict_no_retry_layers.append(idx)
            static_cert_layers.append(idx)
        elif prod_bnd <= ref_limit_sq:
            static_cert_layers.append(idx)
        elif _pass2_route_env_enabled() and prod_bnd > startup_ratio_sq * ref_limit_sq:
            if online_outlier:
                _LAYER_ONLINE_SOFTMAX.add(idx)
                startup_online_layers.append(idx)
            else:
                _LAYER_FORCE_FLASHINFER.add(idx)
                startup_fi_layers.append(idx)
        else:
            runtime_check_layers.append(idx)

    if _pass2_route_env_enabled() and len(blocks) > 0:
        _WARMUP_RETRY_BUF[dev_idx] = torch.zeros((len(blocks),), dtype=torch.int32, device=device)
        if head_sel and not online_outlier and int(num_heads) > 0:
            _WARMUP_HEAD_RETRY_BUF[dev_idx] = torch.zeros(
                (len(blocks), int(num_heads)), dtype=torch.int32, device=device
            )
            _WARMUP_NUM_HEADS[dev_idx] = int(num_heads)
        else:
            _WARMUP_HEAD_RETRY_BUF.pop(dev_idx, None)
            _WARMUP_NUM_HEADS.pop(dev_idx, None)
    else:
        _WARMUP_RETRY_BUF.pop(dev_idx, None)
        _WARMUP_HEAD_RETRY_BUF.pop(dev_idx, None)
        _WARMUP_NUM_HEADS.pop(dev_idx, None)

    summary = {
        "num_layers": len(blocks),
        "strict_no_retry_count": len(strict_no_retry_layers),
        "strict_no_retry_layers": strict_no_retry_layers,
        "static_cert_count": len(static_cert_layers),
        "static_cert_layers": static_cert_layers,
        "runtime_check_layers": runtime_check_layers,
        "startup_flashinfer_layers": startup_fi_layers,
        "startup_online_layers": startup_online_layers,
        "per_head_partial_layers": per_head_partial_layers,
        "rope_coupled_cert": rope_coupled_enabled,
        "rope_promoted_static_layers": rope_promoted_static_layers,
        "rope_promoted_strict_layers": rope_promoted_strict_layers,
        "head_selective": head_sel,
        "static_zero_launch_mode": _static_zero_launch_mode(),
        "direct_p2p_scatter": _direct_p2p_scatter_env_enabled(),
        "split_cert": _split_cert_env_enabled(),
        "runtime_native": _runtime_native_env_enabled(),
        "online_outlier": online_outlier,
        "online_all": _online_all_env_enabled(),
        "tail_split": _tail_split_env_enabled(),
    }
    if rank == 0:
        _use_poly_log = (
            _use_polynomial_for_capability(torch.cuda.get_device_capability(device))
            if device.type == "cuda"
            else _env_flag("TRTLLM_H3_DIT_ATTN_USE_POLY", "1")
        )
        logger.info(
            "H3DitAttnCute static RMSNorm cert (r4-2d): "
            f"strict_no_retry={len(strict_no_retry_layers)}/{len(blocks)} "
            f"static_cert={len(static_cert_layers)}/{len(blocks)} "
            f"rope_coupled={rope_coupled_enabled} "
            f"rope_promoted_static={rope_promoted_static_layers} "
            f"rope_promoted_strict={rope_promoted_strict_layers} "
            f"runtime_check={runtime_check_layers} "
            f"startup_online={startup_online_layers} "
            f"startup_flashinfer={startup_fi_layers} "
            f"use_poly={_use_poly_log} "
            f"zero_launch={summary['static_zero_launch_mode']} "
            f"direct_p2p={summary['direct_p2p_scatter']} "
            f"split_cert={summary['split_cert']} "
            f"head_selective={head_sel} "
            f"runtime_native={summary['runtime_native']} "
            f"online_outlier={online_outlier} "
            f"tail_split={summary['tail_split']}"
        )
    return summary


def finalize_dit_attn_warmup_routing(
    group: Any,
    device: torch.device,
) -> list[int]:
    """Finalize layer- and head-level outlier promotion from warmup Pass-2 retry telemetry."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _WARMUP_RETRY_BUF.pop(dev_idx, None)
    head_buf = _WARMUP_HEAD_RETRY_BUF.pop(dev_idx, None)
    full_heads = _WARMUP_NUM_HEADS.pop(dev_idx, 0)
    if buf is None or not _pass2_route_env_enabled():
        return sorted(_LAYER_FORCE_FLASHINFER)
    if group is not None and dist.is_available() and dist.is_initialized():
        dist.all_reduce(buf, op=dist.ReduceOp.MAX, group=group)
        if head_buf is not None:
            dist.all_reduce(head_buf, op=dist.ReduceOp.MAX, group=group)

    online_outlier = _online_outlier_env_enabled()
    promoted_layers: list[int] = []
    promoted_online_layers: list[int] = []
    promoted_head_map: dict[int, list[int]] = {}
    layer_vals = buf.cpu().tolist()
    head_vals = head_buf.cpu().tolist() if head_buf is not None else None

    for idx, flag in enumerate(layer_vals):
        if int(flag) <= 0 or idx in _LAYER_FORCE_FLASHINFER or idx in _LAYER_ONLINE_SOFTMAX:
            continue
        if online_outlier:
            _LAYER_ONLINE_SOFTMAX.add(idx)
            promoted_online_layers.append(idx)
            continue
        if head_vals is not None and full_heads > 0 and _head_selective_env_enabled():
            failing_heads = [h for h, hf in enumerate(head_vals[idx]) if int(hf) > 0]
            if (
                0
                < len(failing_heads)
                < int(math.ceil(full_heads * _HEAD_SELECTIVE_WHOLE_LAYER_FRAC))
            ):
                _LAYER_FORCE_FI_HEADS[idx] = frozenset(failing_heads)
                promoted_head_map[idx] = failing_heads
                continue
        _LAYER_FORCE_FLASHINFER.add(idx)
        promoted_layers.append(idx)

    rank = (
        dist.get_rank(group)
        if (group is not None and dist.is_available() and dist.is_initialized())
        else 0
    )
    if rank == 0:
        logger.info(
            "H3DitAttnCute warmup Pass-2 routing finalized (r4-2d): "
            f"promoted_online={promoted_online_layers} "
            f"all_online_layers={sorted(_LAYER_ONLINE_SOFTMAX)} "
            f"promoted_fi_layers={promoted_layers} "
            f"promoted_fi_heads={promoted_head_map} "
            f"all_flashinfer_layers={sorted(_LAYER_FORCE_FLASHINFER)}"
        )
    return sorted(_LAYER_FORCE_FLASHINFER)


def is_layer_force_flashinfer(layer_idx: int) -> bool:
    if layer_idx < 0 or not _pass2_route_env_enabled():
        return False
    if _online_all_env_enabled() or _online_outlier_env_enabled():
        return False
    return int(layer_idx) in _LAYER_FORCE_FLASHINFER


def is_layer_online_softmax(layer_idx: int) -> bool:
    """Return True when ``layer_idx`` should run 1-pass online-softmax 2-CTA CuTe-DSL."""
    if _online_all_env_enabled():
        return True
    if layer_idx < 0 or not _pass2_route_env_enabled() or not _online_outlier_env_enabled():
        return False
    return int(layer_idx) in _LAYER_ONLINE_SOFTMAX


def get_layer_force_flashinfer_heads(layer_idx: int) -> frozenset[int]:
    """Return global head indices promoted to FlashInfer on ``layer_idx`` (empty if none)."""
    if layer_idx < 0 or not _pass2_route_env_enabled():
        return frozenset()
    return _LAYER_FORCE_FI_HEADS.get(int(layer_idx), frozenset())


def _layer_head_prod_bound(layer_idx: int, head_offset: int, local_heads: int) -> float | None:
    """Return worst-case RMSNorm squared product bound for this rank's active head slice."""
    per_head = _LAYER_HEAD_NORM_PROD_BOUNDS.get(int(layer_idx))
    if per_head is not None and head_offset >= 0 and head_offset + local_heads <= len(per_head):
        return max(per_head[head_offset : head_offset + local_heads])
    return _LAYER_NORM_PROD_BOUNDS.get(int(layer_idx))


def _can_skip_norm_for_layer(
    layer_idx: int,
    kv_len: int,
    *,
    head_offset: int = 0,
    local_heads: int = 0,
) -> bool:
    if layer_idx < 0 or not _static_cert_env_enabled():
        return False
    prod_bnd = _layer_head_prod_bound(layer_idx, head_offset, local_heads)
    if prod_bnd is None:
        return False
    limit_sq = _compute_norm_limit_sq(_compute_weight_shift(int(kv_len)))
    return prod_bnd <= limit_sq


def _can_skip_pass2_for_layer(
    layer_idx: int,
    kv_len: int,
    *,
    head_offset: int = 0,
    local_heads: int = 0,
) -> bool:
    mode = _static_zero_launch_mode()
    if mode == "off" or layer_idx < 0 or not _static_cert_env_enabled():
        return False
    prod_bnd = _layer_head_prod_bound(layer_idx, head_offset, local_heads)
    if prod_bnd is None:
        return False
    ws = _compute_weight_shift(int(kv_len))
    if mode == "poly":
        return prod_bnd <= _compute_norm_limit_sq(ws)
    return prod_bnd <= _compute_no_retry_norm_limit_sq(ws, int(kv_len))


def can_use_dit_attn_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float = SCALE,
) -> bool:
    """Return True when SM100/SM103 2-CTA CuTe-DSL attention is eligible and occupancy-profitable."""
    if not _dit_attn_cute_env_enabled():
        return False
    if (
        not q.is_cuda
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
    ):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
        return False
    if q.shape[3] != D or k.shape[3] != D or v.shape[3] != D:
        return False
    if k.shape[1] != v.shape[1] or k.shape[2] != q.shape[2] or v.shape[2] != q.shape[2]:
        return False
    if q.shape[1] < 1 or k.shape[1] < 1 or q.shape[2] < 1:
        return False
    if abs(float(scale) - SCALE) > 1e-6:
        return False
    if not dit_attn_cute_available(q.device):
        return False
    num_clusters = _cached_device_clusters(q.device)
    group_tiles = (q.shape[1] + CLUSTER_M - 1) // CLUSTER_M
    total_clusters = group_tiles * q.shape[2]
    return total_clusters > num_clusters // 2


@torch.no_grad()
def _run_head_selective_dit_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    fi_local_indices: list[int],
    *,
    scale: float,
    use_polynomial: bool | None,
    skip_norm_check: bool,
    skip_pass2: bool,
    tail_split: bool,
    tail_backend: str | None,
) -> torch.Tensor:
    """Route only promoted outlier heads to FlashInfer while clean heads stay on 2-CTA CuTe-DSL."""
    heads = int(q.shape[2])
    fi_set = set(fi_local_indices)
    cute_indices = [h for h in range(heads) if h not in fi_set]
    eff_backend = _tail_backend_env() if tail_backend is None else str(tail_backend)

    if len(fi_local_indices) == heads:
        return _run_flashinfer_or_sdpa_bshd(q, k, v, out, scale=scale, backend=eff_backend)

    # Contiguous prefix/suffix fast paths avoid gather/scatter copies completely.
    if cute_indices == list(range(len(cute_indices))):
        split = len(cute_indices)
        run(
            q[:, :, :split],
            k[:, :, :split],
            v[:, :, :split],
            out[:, :, :split],
            workspace_provider=_WORKSPACE_CACHE,
            use_polynomial=use_polynomial,
            skip_norm_check=skip_norm_check,
            skip_pass2=skip_pass2,
            tail_split=tail_split,
            tail_backend=eff_backend,
        )
        _run_flashinfer_or_sdpa_bshd(
            q[:, :, split:],
            k[:, :, split:],
            v[:, :, split:],
            out[:, :, split:],
            scale=scale,
            backend=eff_backend,
        )
        return out

    if fi_local_indices == list(range(len(fi_local_indices))):
        split = len(fi_local_indices)
        _run_flashinfer_or_sdpa_bshd(
            q[:, :, :split],
            k[:, :, :split],
            v[:, :, :split],
            out[:, :, :split],
            scale=scale,
            backend=eff_backend,
        )
        run(
            q[:, :, split:],
            k[:, :, split:],
            v[:, :, split:],
            out[:, :, split:],
            workspace_provider=_WORKSPACE_CACHE,
            use_polynomial=use_polynomial,
            skip_norm_check=skip_norm_check,
            skip_pass2=skip_pass2,
            tail_split=tail_split,
            tail_backend=eff_backend,
        )
        return out

    cute_idx_t = torch.tensor(cute_indices, dtype=torch.long, device=q.device)
    fi_idx_t = torch.tensor(fi_local_indices, dtype=torch.long, device=q.device)
    o_cute = q.new_empty((1, q.shape[1], len(cute_indices), D))
    run(
        q.index_select(2, cute_idx_t),
        k.index_select(2, cute_idx_t),
        v.index_select(2, cute_idx_t),
        o_cute,
        workspace_provider=_WORKSPACE_CACHE,
        use_polynomial=use_polynomial,
        skip_norm_check=skip_norm_check,
        skip_pass2=skip_pass2,
        tail_split=tail_split,
        tail_backend=eff_backend,
    )
    out.index_copy_(2, cute_idx_t, o_cute)
    o_fi = q.new_empty((1, q.shape[1], len(fi_local_indices), D))
    _run_flashinfer_or_sdpa_bshd(
        q.index_select(2, fi_idx_t),
        k.index_select(2, fi_idx_t),
        v.index_select(2, fi_idx_t),
        o_fi,
        scale=scale,
        backend=eff_backend,
    )
    out.index_copy_(2, fi_idx_t, o_fi)
    return out


@torch.no_grad()
def can_use_dit_attn_direct_p2p_scatter(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float = SCALE,
    *,
    layer_idx: int = -1,
    head_offset: int = 0,
    world_size: int = 4,
    force_static: bool = False,
) -> bool:
    """Return True when static-certified 2-CTA attention can scatter directly to 4 peer symm_mem buffers."""
    if not _direct_p2p_scatter_env_enabled() or int(world_size) != 4:
        return False
    if not can_use_dit_attn_cute(q, k, v, scale):
        return False
    if force_static:
        return True
    if layer_idx < 0 or is_layer_force_flashinfer(layer_idx) or is_layer_online_softmax(layer_idx):
        return False
    if _online_all_env_enabled() or _tail_split_env_enabled():
        return False
    heads = int(q.shape[2])
    kv_len = int(k.shape[1])
    if not _can_skip_pass2_for_layer(layer_idx, kv_len, head_offset=head_offset, local_heads=heads):
        return False
    fi_heads = get_layer_force_flashinfer_heads(layer_idx)
    if fi_heads and any((head_offset + h) in fi_heads for h in range(heads)):
        return False
    return True


@torch.no_grad()
def run_dit_attn_cute_static_p2p_scatter(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    peer_ptrs: torch.Tensor,
    r1: int,
    r2: int,
    r3: int,
    r4: int,
    me_rank: int,
    dst_head_offset: int,
    full_heads: int,
    scale: float = SCALE,
    *,
    use_polynomial: bool | None = None,
    layer_idx: int = -1,
) -> None:
    """Run single-kernel static 2-CTA attention scattering BF16 outputs directly to 4 peer symm_mem buffers."""
    del scale, layer_idx
    if peer_ptrs.dtype != torch.int64 or peer_ptrs.ndim != 1 or peer_ptrs.shape[0] != 4:
        raise ValueError(
            f"peer_ptrs must be int64[4] on CUDA, got {peer_ptrs.dtype}{tuple(peer_ptrs.shape)}."
        )
    if not peer_ptrs.is_cuda:
        raise ValueError("peer_ptrs must be a CUDA tensor.")
    q_v, _q_rs = _normalize_shd_view(q)
    k_v, _k_rs = _normalize_shd_view(k)
    v_v, _v_rs = _normalize_shd_view(v)
    q_len, heads = int(q_v.shape[0]), int(q_v.shape[1])
    kv_len = int(k_v.shape[0])
    if q_len < 1 or kv_len < 1 or heads < 1:
        raise ValueError(
            f"CuTe-DSL direct P2P attention requires q_len, kv_len, heads >= 1, got {(q_len, kv_len, heads)}."
        )
    if k_v.shape[1] != heads or v_v.shape[0] != kv_len or v_v.shape[1] != heads:
        raise ValueError(
            f"Mismatched K/V shapes {tuple(k_v.shape)}, {tuple(v_v.shape)} for Q {tuple(q_v.shape)}."
        )
    r1_i, r2_i, r3_i, r4_i = int(r1), int(r2), int(r3), int(r4)
    if not (0 <= r1_i <= r2_i <= r3_i <= r4_i):
        raise ValueError(f"Non-monotonic peer boundaries (r1,r2,r3,r4)={(r1_i, r2_i, r3_i, r4_i)}.")
    covered_rows = ((q_len + CLUSTER_M - 1) // CLUSTER_M) * CLUSTER_M
    if r4_i > covered_rows:
        raise ValueError(
            f"Peer boundary r4={r4_i} exceeds launched cluster row coverage {covered_rows} for q_len={q_len}."
        )
    weight_shift = _compute_weight_shift(kv_len)
    peer_ptrs_c = peer_ptrs if peer_ptrs.is_contiguous() else peer_ptrs.contiguous()
    eff_use_poly = (
        _use_polynomial_for_capability(torch.cuda.get_device_capability(q_v.device))
        if use_polynomial is None
        else bool(use_polynomial)
    )
    _bump_stat("poly_static_p2p_scatter" if eff_use_poly else "native_static_p2p_scatter")
    code = _get_compiled_static_p2p_scatter(q_v.device, use_polynomial=eff_use_poly)
    with torch.cuda.device(q_v.device):
        code(
            q_v,
            k_v,
            v_v,
            peer_ptrs_c,
            int(r1),
            int(r2),
            int(r3),
            int(r4),
            int(me_rank),
            int(dst_head_offset),
            int(full_heads),
            float(weight_shift),
        )


def can_use_dit_attn_runtime_direct_p2p_scatter(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float = SCALE,
    *,
    layer_idx: int = -1,
    head_offset: int = 0,
    world_size: int = 4,
) -> bool:
    """Return True when Chunk-1 can run guarded direct-P2P scatter + Pass-2 direct-P2P retry."""
    if not _direct_p2p_scatter_env_enabled() or not _runtime_direct_p2p_scatter_env_enabled():
        return False
    if world_size != 4 or q.ndim != 4 or int(q.shape[0]) != 1:
        return False
    if _online_all_env_enabled() or is_layer_online_softmax(layer_idx):
        return False
    if is_layer_force_flashinfer(layer_idx):
        return False
    if not can_use_dit_attn_cute(q, k, v, scale):
        return False
    heads = int(q.shape[2])
    kv_len = int(k.shape[1])
    if heads < 1 or kv_len < 1:
        return False
    if _can_skip_pass2_for_layer(layer_idx, kv_len, head_offset=head_offset, local_heads=heads):
        return False
    fi_heads = get_layer_force_flashinfer_heads(layer_idx)
    if fi_heads and any((head_offset + h) in fi_heads for h in range(heads)):
        return False
    return True


@torch.no_grad()
def run_dit_attn_cute_runtime_p2p_scatter(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    peer_ptrs: torch.Tensor,
    r1: int,
    r2: int,
    r3: int,
    r4: int,
    me_rank: int,
    dst_head_offset: int,
    full_heads: int,
    scale: float = SCALE,
    *,
    use_polynomial: bool | None = None,
    layer_idx: int = -1,
    head_offset: int = 0,
    skip_norm_check: bool | None = None,
    pre_certified: torch.Tensor | None = None,
    pre_flags: torch.Tensor | None = None,
    return_flags: bool = False,
) -> torch.Tensor | None:
    """Run guarded runtime 2-CTA attention with direct 4-peer symm_mem scatter + Pass-2 direct-P2P retry."""
    del scale
    if peer_ptrs.dtype != torch.int64 or peer_ptrs.ndim != 1 or peer_ptrs.shape[0] != 4:
        raise ValueError(
            f"peer_ptrs must be int64[4] on CUDA, got {peer_ptrs.dtype}{tuple(peer_ptrs.shape)}."
        )
    if not peer_ptrs.is_cuda:
        raise ValueError("peer_ptrs must be a CUDA tensor.")
    q_v, q_rs = _normalize_shd_view(q)
    k_v, k_rs = _normalize_shd_view(k)
    v_v, _v_rs = _normalize_shd_view(v)
    q_len, heads = int(q_v.shape[0]), int(q_v.shape[1])
    kv_len = int(k_v.shape[0])
    if q_len < 1 or kv_len < 1 or heads < 1:
        raise ValueError(
            f"CuTe-DSL runtime direct P2P attention requires q_len, kv_len, heads >= 1, "
            f"got {(q_len, kv_len, heads)}."
        )
    if k_v.shape[1] != heads or v_v.shape[0] != kv_len or v_v.shape[1] != heads:
        raise ValueError(
            f"Mismatched K/V shapes {tuple(k_v.shape)}, {tuple(v_v.shape)} for Q {tuple(q_v.shape)}."
        )
    r1_i, r2_i, r3_i, r4_i = int(r1), int(r2), int(r3), int(r4)
    if not (0 <= r1_i <= r2_i <= r3_i <= r4_i):
        raise ValueError(f"Non-monotonic peer boundaries (r1,r2,r3,r4)={(r1_i, r2_i, r3_i, r4_i)}.")
    group_tiles = (q_len + CLUSTER_M - 1) // CLUSTER_M
    covered_rows = group_tiles * CLUSTER_M
    if r4_i > covered_rows:
        raise ValueError(
            f"Peer boundary r4={r4_i} exceeds launched cluster row coverage {covered_rows} for q_len={q_len}."
        )
    total_clusters = heads * group_tiles
    weight_shift = _compute_weight_shift(kv_len)
    norm_limit_sq = _compute_norm_limit_sq(weight_shift)
    peer_ptrs_c = peer_ptrs if peer_ptrs.is_contiguous() else peer_ptrs.contiguous()

    default_use_poly = (
        _use_polynomial_for_capability(torch.cuda.get_device_capability(q_v.device))
        if use_polynomial is None
        else bool(use_polynomial)
    )
    has_precert = pre_certified is not None and pre_flags is not None
    static_poly_cert = _can_skip_norm_for_layer(
        layer_idx, kv_len, head_offset=head_offset, local_heads=heads
    )
    if has_precert:
        eff_skip_norm = True
        eff_use_poly = default_use_poly
    elif skip_norm_check is not None:
        eff_skip_norm = bool(skip_norm_check)
        eff_use_poly = default_use_poly
    elif not default_use_poly:
        eff_skip_norm = True
        eff_use_poly = False
    elif static_poly_cert:
        eff_skip_norm = True
        eff_use_poly = True
    elif _runtime_native_env_enabled() and use_polynomial is None:
        eff_skip_norm = True
        eff_use_poly = False
    else:
        eff_skip_norm = False
        eff_use_poly = default_use_poly

    if has_precert:
        assert pre_flags is not None and pre_certified is not None
        flags = pre_flags
        certified = pre_certified
    else:
        norm_tiles = (max(q_len, kv_len) + NORM_ROWS - 1) // NORM_ROWS
        flags, partials, certified = _WORKSPACE_CACHE.get_workspace(
            q_v.device, total_clusters, heads, norm_tiles
        )
        if eff_skip_norm:
            flags[-2:].zero_()
            certified = _get_certified_ones(q_v.device, heads)
        else:
            cert_code = _get_compiled_single_cert(q_v.device)
            with torch.cuda.device(q_v.device):
                cert_code(
                    q_v,
                    k_v,
                    partials,
                    certified,
                    flags,
                    float(norm_limit_sq),
                    int(q_rs),
                    int(k_rs),
                )

    _WORKSPACE_CACHE.last_flags = flags
    _WORKSPACE_CACHE.last_certified = certified
    _bump_stat("poly_runtime_p2p_scatter" if eff_use_poly else "native_runtime_p2p_scatter")
    code = _get_compiled_runtime_p2p_scatter(q_v.device, use_polynomial=eff_use_poly)
    with torch.cuda.device(q_v.device):
        code(
            q_v,
            k_v,
            v_v,
            peer_ptrs_c,
            r1_i,
            r2_i,
            r3_i,
            r4_i,
            int(me_rank),
            int(dst_head_offset),
            int(full_heads),
            flags,
            certified,
            float(weight_shift),
        )

    dev_idx = q_v.device.index if q_v.device.index is not None else torch.cuda.current_device()
    track_runtime = layer_idx >= 0 and not static_poly_cert
    retry_buf = _WARMUP_RETRY_BUF.get(dev_idx) if track_runtime else None
    head_retry_buf = _WARMUP_HEAD_RETRY_BUF.get(dev_idx) if retry_buf is not None else None
    if (
        track_runtime
        and retry_buf is None
        and "_retry_counter_log_env_enabled" in globals()
        and globals()["_retry_counter_log_env_enabled"]()
    ):
        log_bufs = globals()["_get_runtime_retry_counters"](q_v.device)
        globals()["_accumulate_runtime_retry_counters"](
            log_bufs,
            layer_idx=layer_idx,
            head_offset=head_offset,
            heads=heads,
            flags=flags,
            certified=certified,
        )
    if retry_buf is not None and layer_idx < retry_buf.shape[0]:
        torch.maximum(
            retry_buf[layer_idx : layer_idx + 1],
            flags[-2:-1],
            out=retry_buf[layer_idx : layer_idx + 1],
        )
        if (
            head_retry_buf is not None
            and layer_idx < head_retry_buf.shape[0]
            and head_offset >= 0
            and head_offset + heads <= head_retry_buf.shape[1]
        ):
            cta_slots = int(flags.shape[0]) - 2
            if cta_slots > 0 and (cta_slots % heads) == 0:
                per_head_retry = (
                    (flags[:cta_slots].view(heads, cta_slots // heads) != 0)
                    .any(dim=1)
                    .to(torch.int32)
                )
                dst = head_retry_buf[layer_idx, head_offset : head_offset + heads]
                torch.maximum(dst, per_head_retry, out=dst)
    if return_flags:
        return flags
    return None


def needs_runtime_poly_cert(
    layer_idx: int,
    kv_len: int,
    *,
    head_offset: int = 0,
    local_heads: int = 0,
    device: torch.device | None = None,
) -> bool:
    """Return True when ``layer_idx`` uses runtime polynomial norm certification (eligible for split-cert)."""
    if not _split_cert_env_enabled() or not _dit_attn_cute_env_enabled():
        return False
    if _online_all_env_enabled() or _runtime_native_env_enabled():
        return False
    if layer_idx >= 0:
        if is_layer_force_flashinfer(layer_idx) or is_layer_online_softmax(layer_idx):
            return False
        if _can_skip_norm_for_layer(
            layer_idx, kv_len, head_offset=head_offset, local_heads=local_heads
        ):
            return False
        if _can_skip_pass2_for_layer(
            layer_idx, kv_len, head_offset=head_offset, local_heads=local_heads
        ):
            return False
    if device is not None and device.type == "cuda":
        if not _use_polynomial_for_capability(torch.cuda.get_device_capability(device)):
            return False
    elif not _env_flag("TRTLLM_H3_DIT_ATTN_USE_POLY", "1"):
        return False
    return True


def needs_layer_wide_runtime_poly_cert(
    layer_idx: int,
    kv_len: int,
    *,
    total_heads: int = 56,
    device: torch.device | None = None,
) -> bool:
    """Rank-invariant layer-wide runtime poly-cert predicate so all 4 ranks agree on producer norm emission."""
    return needs_runtime_poly_cert(
        layer_idx,
        kv_len,
        head_offset=0,
        local_heads=int(total_heads),
        device=device,
    )


@torch.no_grad()
def certify_dit_attn_split_chunks_from_producer(
    prod_partials: torch.Tensor,
    s_q0: int,
    s_q1: int,
    h0: int,
    h1: int,
    rank_m_tiles: tuple[int, int, int, int],
    *,
    s_k: int | None = None,
    allocate_fresh: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Certify dual-chunk heads directly from producer-emitted Q/K per-M-tile norm maxima.

    Reads only ``[0, rank_m_tiles[r])`` per rank from ``prod_partials`` of shape
    ``[h0 + h1, 2, 4, PRODUCER_NORM_MAX_M_TILES]`` (no zero-init required) and returns the exact
    ``(flags0, certified0, flags1, certified1)`` contract consumed by ``run_dit_attn_cute`` and
    ``run_dit_attn_cute_runtime_p2p_scatter`` with ``flags0[-2:]`` and ``flags1[-2:]`` zeroed.
    """
    h0_i, h1_i = int(h0), int(h1)
    h_tot = h0_i + h1_i
    if (
        prod_partials.dtype != torch.float32
        or prod_partials.ndim != 4
        or int(prod_partials.shape[0]) < h_tot
        or int(prod_partials.shape[1]) != 2
        or int(prod_partials.shape[2]) != 4
        or int(prod_partials.shape[3]) != PRODUCER_NORM_MAX_M_TILES
    ):
        raise ValueError(
            f"Expected prod_partials float32[>={h_tot}, 2, 4, {PRODUCER_NORM_MAX_M_TILES}], "
            f"got {prod_partials.dtype}{tuple(prod_partials.shape)}."
        )
    if len(rank_m_tiles) != 4:
        raise ValueError(f"Expected 4 rank_m_tiles entries, got {rank_m_tiles}.")
    mt0, mt1, mt2, mt3 = (int(x) for x in rank_m_tiles)
    if any(mt < 0 or mt > PRODUCER_NORM_MAX_M_TILES for mt in (mt0, mt1, mt2, mt3)):
        raise ValueError(
            f"rank_m_tiles={rank_m_tiles} out of range [0, {PRODUCER_NORM_MAX_M_TILES}]."
        )
    s_q0_i, s_q1_i = int(s_q0), int(s_q1)
    s_k_i = max(s_q0_i, s_q1_i) if s_k is None else int(s_k)
    g0 = (s_q0_i + CLUSTER_M - 1) // CLUSTER_M
    g1 = (s_q1_i + CLUSTER_M - 1) // CLUSTER_M
    clusters0 = h0_i * g0
    clusters1 = h1_i * g1
    weight_shift = _compute_weight_shift(s_k_i)
    norm_limit_sq = _compute_norm_limit_sq(weight_shift)

    prod_v = prod_partials[:h_tot]
    if not prod_v.is_contiguous():
        prod_v = prod_v.contiguous()

    if allocate_fresh:
        flags0 = torch.zeros((2 * clusters0 + 2,), dtype=torch.int32, device=prod_v.device)
        flags1 = torch.zeros((2 * clusters1 + 2,), dtype=torch.int32, device=prod_v.device)
        cert0 = torch.empty((h0_i,), dtype=torch.int32, device=prod_v.device)
        cert1 = torch.empty((h1_i,), dtype=torch.int32, device=prod_v.device)
    else:
        flags0, flags1, _partials, cert0, cert1 = _SPLIT_CERT_WORKSPACE_CACHE.get_workspace(
            prod_v.device, clusters0, clusters1, h0_i, h1_i, 1
        )

    _bump_stat("producer_split_cert_launches")
    code = _get_compiled_producer_split_cert(prod_v.device)
    with torch.cuda.device(prod_v.device):
        code(
            prod_v,
            cert0,
            cert1,
            flags0,
            flags1,
            float(norm_limit_sq),
            mt0,
            mt1,
            mt2,
            mt3,
        )
    return flags0, cert0, flags1, cert1


@torch.no_grad()
def certify_dit_attn_split_chunks(
    q0: torch.Tensor,
    k0: torch.Tensor,
    q1: torch.Tensor,
    k1: torch.Tensor,
    *,
    allocate_fresh: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ONE combined (H0+H1)-head norm-partials + dual-chunk certify pass for split chunks.

    Returns ``(flags0, certified0, flags1, certified1)`` with ``flags0[-2:]`` and ``flags1[-2:]``
    already zeroed on GPU so subsequent ``run_dit_attn_cute(..., pre_certified=..., pre_flags=...)``
    launches Pass-1 + Pass-2 directly with zero extra ``norm_partials``, ``certify_heads``, or
    ``reset_flags`` launches.
    """
    q0_v, q0_rs = _normalize_shd_view(q0)
    k0_v, k0_rs = _normalize_shd_view(k0)
    q1_v, q1_rs = _normalize_shd_view(q1)
    k1_v, k1_rs = _normalize_shd_view(k1)
    s_q0, h0 = int(q0_v.shape[0]), int(q0_v.shape[1])
    s_k0 = int(k0_v.shape[0])
    s_q1, h1 = int(q1_v.shape[0]), int(q1_v.shape[1])
    s_k1 = int(k1_v.shape[0])
    if s_k0 != s_k1:
        raise ValueError(
            f"Split-chunk certification requires equal KV lengths, got {s_k0} vs {s_k1}."
        )
    if k0_v.shape[1] != h0 or k1_v.shape[1] != h1:
        raise ValueError("Mismatched Q/K head counts in certify_dit_attn_split_chunks.")
    g0 = (s_q0 + CLUSTER_M - 1) // CLUSTER_M
    g1 = (s_q1 + CLUSTER_M - 1) // CLUSTER_M
    clusters0 = h0 * g0
    clusters1 = h1 * g1
    norm_tiles = (max(s_q0, s_k0, s_q1, s_k1) + NORM_ROWS - 1) // NORM_ROWS
    weight_shift = _compute_weight_shift(s_k0)
    norm_limit_sq = _compute_norm_limit_sq(weight_shift)

    if allocate_fresh:
        flags0 = torch.zeros((2 * clusters0 + 2,), dtype=torch.int32, device=q0_v.device)
        flags1 = torch.zeros((2 * clusters1 + 2,), dtype=torch.int32, device=q0_v.device)
        partials = torch.empty((h0 + h1, 2, norm_tiles), dtype=torch.float32, device=q0_v.device)
        cert0 = torch.empty((h0,), dtype=torch.int32, device=q0_v.device)
        cert1 = torch.empty((h1,), dtype=torch.int32, device=q0_v.device)
    else:
        flags0, flags1, partials, cert0, cert1 = _SPLIT_CERT_WORKSPACE_CACHE.get_workspace(
            q0_v.device, clusters0, clusters1, h0, h1, norm_tiles
        )

    _bump_stat("split_cert_launches")
    code = _get_compiled_split_cert(q0_v.device)
    with torch.cuda.device(q0_v.device):
        code(
            q0_v,
            k0_v,
            q1_v,
            k1_v,
            partials,
            cert0,
            cert1,
            flags0,
            flags1,
            float(norm_limit_sq),
            int(q0_rs),
            int(k0_rs),
            int(q1_rs),
            int(k1_rs),
        )
    return flags0, cert0, flags1, cert1


@torch.no_grad()
def run_dit_attn_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float = SCALE,
    *,
    out: torch.Tensor | None = None,
    use_polynomial: bool | None = None,
    layer_idx: int = -1,
    head_offset: int = 0,
    skip_norm_check: bool | None = None,
    skip_pass2: bool | None = None,
    online_softmax: bool | None = None,
    tail_split: bool | None = None,
    tail_backend: str | None = None,
    pre_certified: torch.Tensor | None = None,
    pre_flags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run SM100/SM103 2D 2-CTA CuTe-DSL BF16 attention on ``[1, S, H, 128]`` BSHD tensors."""
    if out is None:
        out = q.new_empty(q.shape)
    heads = int(q.shape[2])
    kv_len = int(k.shape[1])

    eff_tail_split = _tail_split_env_enabled() if tail_split is None else bool(tail_split)
    eff_tail_max = _tail_max_rows_env()

    eff_online = (
        bool(online_softmax) if online_softmax is not None else is_layer_online_softmax(layer_idx)
    )
    if eff_online:
        run(
            q,
            k,
            v,
            out,
            workspace_provider=_WORKSPACE_CACHE,
            online_softmax=True,
            tail_split=eff_tail_split,
            tail_backend=tail_backend,
            tail_max_rows=eff_tail_max,
        )
        return out

    static_poly_cert = _can_skip_norm_for_layer(
        layer_idx, kv_len, head_offset=head_offset, local_heads=heads
    )
    eff_skip_pass2 = (
        bool(skip_pass2)
        if skip_pass2 is not None
        else _can_skip_pass2_for_layer(
            layer_idx, kv_len, head_offset=head_offset, local_heads=heads
        )
    )
    default_use_poly = (
        _use_polynomial_for_capability(torch.cuda.get_device_capability(q.device))
        if use_polynomial is None
        else bool(use_polynomial)
    )
    has_precert = (pre_certified is not None and pre_flags is not None) and not eff_skip_pass2
    # Hardware MUFU.EX2 (use_polynomial=False) never requires norm_partials/certify_heads
    # because MUFU.EX2 smoothly flushes negative scores to 0 and overflows to +inf caught by row_bad.
    if has_precert:
        eff_skip_norm = True
        eff_use_poly = default_use_poly
    elif skip_norm_check is not None:
        eff_skip_norm = bool(skip_norm_check)
        eff_use_poly = default_use_poly
    elif not default_use_poly:
        eff_skip_norm = True
        eff_use_poly = False
    elif static_poly_cert:
        eff_skip_norm = True
        eff_use_poly = True
    elif _runtime_native_env_enabled() and use_polynomial is None and not eff_skip_pass2:
        eff_skip_norm = True
        eff_use_poly = False
    else:
        eff_skip_norm = False
        eff_use_poly = default_use_poly

    fi_heads = get_layer_force_flashinfer_heads(layer_idx)
    if fi_heads and not _online_outlier_env_enabled():
        fi_local = [h for h in range(heads) if (head_offset + h) in fi_heads]
        if fi_local:
            return _run_head_selective_dit_attn(
                q,
                k,
                v,
                out,
                fi_local,
                scale=scale,
                use_polynomial=eff_use_poly,
                skip_norm_check=eff_skip_norm,
                skip_pass2=eff_skip_pass2,
                tail_split=eff_tail_split,
                tail_backend=tail_backend,
            )

    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    track_runtime = layer_idx >= 0 and not static_poly_cert and not eff_skip_pass2
    retry_buf = _WARMUP_RETRY_BUF.get(dev_idx) if track_runtime else None
    head_retry_buf = _WARMUP_HEAD_RETRY_BUF.get(dev_idx) if retry_buf is not None else None
    log_bufs = (
        _get_runtime_retry_counters(q.device)
        if (track_runtime and retry_buf is None and _retry_counter_log_env_enabled())
        else None
    )
    flags = run(
        q,
        k,
        v,
        out,
        workspace_provider=_WORKSPACE_CACHE,
        return_flags=(retry_buf is not None or log_bufs is not None),
        use_polynomial=eff_use_poly,
        skip_norm_check=eff_skip_norm,
        skip_pass2=eff_skip_pass2,
        tail_split=eff_tail_split,
        tail_backend=tail_backend,
        tail_max_rows=eff_tail_max,
        pre_certified=pre_certified if has_precert else None,
        pre_flags=pre_flags if has_precert else None,
    )
    if log_bufs is not None and flags is not None:
        _accumulate_runtime_retry_counters(
            log_bufs,
            layer_idx=layer_idx,
            head_offset=head_offset,
            heads=heads,
            flags=flags,
            certified=pre_certified if has_precert else _WORKSPACE_CACHE.last_certified,
        )
    if retry_buf is not None and flags is not None and layer_idx < retry_buf.shape[0]:
        torch.maximum(
            retry_buf[layer_idx : layer_idx + 1],
            flags[-2:-1],
            out=retry_buf[layer_idx : layer_idx + 1],
        )
        if (
            head_retry_buf is not None
            and layer_idx < head_retry_buf.shape[0]
            and head_offset >= 0
            and head_offset + heads <= head_retry_buf.shape[1]
        ):
            cta_slots = int(flags.shape[0]) - 2
            if cta_slots > 0 and (cta_slots % heads) == 0:
                per_head_retry = (
                    (flags[:cta_slots].view(heads, cta_slots // heads) != 0)
                    .any(dim=1)
                    .to(torch.int32)
                )
                dst = head_retry_buf[layer_idx, head_offset : head_offset + heads]
                torch.maximum(dst, per_head_retry, out=dst)
    return out


dit_attn_cute_forward = run_dit_attn_cute


def prewarm_dit_attn_cute(device: torch.device) -> bool:
    """Compile the active symbolic SM100/SM103 2-CTA attention binaries once at startup."""
    if not _dit_attn_cute_env_enabled() or not dit_attn_cute_available(device):
        return False
    if _online_all_env_enabled():
        _get_compiled(device, online_softmax=True)
        return True
    capability = torch.cuda.get_device_capability(device)
    use_poly = _use_polynomial_for_capability(capability)
    mode = _static_zero_launch_mode()
    if mode in ("strict", "poly"):
        _get_compiled(device, use_polynomial=use_poly, skip_norm_check=True, skip_pass2=True)
        if _direct_p2p_scatter_env_enabled():
            _get_compiled_static_p2p_scatter(device, use_polynomial=use_poly)
    if _direct_p2p_scatter_env_enabled() and _runtime_direct_p2p_scatter_env_enabled():
        if _runtime_native_env_enabled() or not use_poly:
            _get_compiled_runtime_p2p_scatter(device, use_polynomial=False)
        else:
            _get_compiled_runtime_p2p_scatter(device, use_polynomial=use_poly)
    if not use_poly:
        _get_compiled(device, use_polynomial=False, skip_norm_check=True, skip_pass2=False)
    else:
        if mode in ("strict", "off"):
            _get_compiled(device, use_polynomial=True, skip_norm_check=True, skip_pass2=False)
        if _runtime_native_env_enabled():
            _get_compiled(device, use_polynomial=False, skip_norm_check=True, skip_pass2=False)
        elif _split_cert_env_enabled():
            _get_compiled_split_cert(device)
            if producer_norm_cert_env_enabled():
                _get_compiled_producer_split_cert(device)
            _get_compiled(
                device,
                use_polynomial=True,
                skip_norm_check=True,
                skip_pass2=False,
                precertified=True,
            )
        else:
            _get_compiled(device, use_polynomial=True, skip_norm_check=False, skip_pass2=False)
    if _online_outlier_env_enabled():
        _get_compiled(device, online_softmax=True)
    return True
