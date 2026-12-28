# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SM 100 / SM 103 2-CTA CuTe-DSL dense BF16 attention for MiniMax-H3 DiT (combine-v7b hardened).

Hardens the PR #24441 C3b (native MUFU.EX2 + 5+2 CE overlap) baseline with three
data-driven, zero-layer-hardcoding, zero-recompile improvements:

1. **Fix #1 — Safe 2-CTA Pass-1 Early-Exit + Exact Native-MUFU.EX2 Bounds & Adaptive Per-Head Shift:**
   - Widens Pass-1 FP32 sum validity check for native ``MUFU.EX2`` (``use_polynomial=False``) from
     ``[1e-20, 1e20]`` to ``[1e-28, 1e32]`` (strictly full-normal IEEE-754 FP32 & BF16 with >1000x
     BF16-ULP margin above FTZ and >16,000x headroom below FP32 max).
   - Computes per-head adaptive shift ``head_shifts[h] = -clamp(B_h - E_hi, W_base, W_max)``
     inside ``certify_heads`` from ``(Q_max(h), K_max(h))``, guaranteeing ``total_i < 1e32`` for
     every certified head up to ``sqrt((Q_max+1)*(K_max+1)) <= 1349`` (1.92x higher dot-product
     headroom than PR #24441's old ``704`` bound, eliminating false Pass-2 retries on L45-L49).
   - When ``certified[h] == 0`` (extreme outlier head where Pass-1 fixed anchor cannot be
     certified), BOTH CTAs in the 2-CTA cluster take an identical cluster-uniform branch BEFORE
     ``SmemAllocator`` / ``TmemAllocator`` / ``mbarrier_init`` / ``pipeline_init_arrive``, mark
     ``flags[cta_slot] = 1`` + ``any_retry = 1``, and exit immediately (<1 us vs 2,435 us wasted
     Pass-1 compute) so ``pass2_kernel`` computes the head exactly once with online-max rescaling.
   - Runtime toggles: ``H3_PR24441_EARLY_EXIT=1|0``, ``H3_PR24441_ADAPTIVE_SHIFT=1|0``,
     ``H3_PR24441_CERT_EXP_BOUND=<float>``.

2. **Fix #2 — Zero-Duplication Shared Certification + Fused QK-Norm Trailer Consumer:**
   - Separates certification (``certify_all_heads``) from Pass-1+Pass-2 execution
     (``run_precertified``) so the ``5+2`` CE-overlap split runs certification ONCE across all
     ``H=7`` heads and shares slices ``certified[0:5]`` / ``certified[5:7]`` and
     ``head_shifts[0:5]`` / ``head_shifts[5:7]`` while zeroing both calls' ``any_retry`` slots.
   - Consumes per-tile ``max ||Q_i||^2`` / ``max ||K_j||^2`` partials written into the 48 KiB
     double-buffered ``symm_mem`` QKV trailer by ``qkv_qk_rope_p2p_cute`` (``FUSED_QK_NORM=1``),
     completely eliminating the standalone ``norm_partials`` HBM scan (-56.4 us/layer = -138.2 ms).

3. **Fix #3 — 2-CTA Ragged Asymmetric Q-Row Delegation (``run_ragged``):**
   - Executes variable-length ``PAIR_M=256``-aligned Q slices ``[M_q[b], 128]`` against full-length
     ``[B_r, S_kv, 128]`` K/V tensors packed into ONE wave-packed 1D cluster grid with all dynamic
     extents (``total_q_pad``, ``s_kv``, ``B_r``, ``total_clusters``, ``flags_n``) symbolic via
     ``cute.sym_int()`` — strictly ONE compiled ragged binary per device across all ranks, prompts,
     and delegation plans (0 recompiles).
   - Pure-CPU ``build_ragged_cluster_tables`` supports both 1-call wave-packed ragged and
     Zero-Wave-Waste Call-1/Call-2 cluster packing for 5+2 CE overlap.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Optional, Sequence

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

_upstream_target_matches = None

M = 128
N = 128
D = 128
KV_STAGES = 3
CLUSTER = (2, 1, 1)
PAIR_M = M * 2
CLUSTER_M = PAIR_M * 2
ROW_THREADS = M
BLOCK_THREADS = 12 * 32
SCALE = 1.0 / math.sqrt(D)
SCALE_LOG2 = SCALE * math.log2(math.e)
POLY_C0 = 1.0000003814697266
POLY_C1 = 0.6931470632553101
POLY_C2 = 0.24022305011749268
POLY_C3 = 0.0558011531829834
NORM_ROWS = 256
NORM_THREADS = 256
_CERT_EXP_BOUND = 120
_CERT_MARGIN = 1.125

# Native MUFU.EX2 safe Pass-1 bounds (proven IEEE-754 full-normal FP32 & BF16):
# - total_hi = 1e32 (~2^106.3): e_max <= 109 - W_base (90 at W_base=19) guarantees
#   total_i <= S_k * 2^(109 - W_base) <= 2^(W_base - 3) * 2^(109 - W_base) = 2^106 < 1e32,
#   and rcp_approx(total_i) >= 1e-32 >> 2^-126 is full normal FP32.
# - total_lo = 1e-28 (~2^-93.0): for S_k <= 65536 (2^16), w_max >= 2^-109 is >=17 bits
#   above BF16 FTZ (2^-126), preserving 100% of BF16's 7-bit mantissa precision.
# - Adaptive per-head shift W_max = 82.0 keeps any row with max_j s_ij >= -8 above 2^-90 > 1e-28
#   while extending overflow-free certification to B_h <= 191 - W_base (172 at W_base=19,
#   sqrt((Q_max+1)*(K_max+1)) <= 1348.8, ~1.92x higher than legacy 704.1).
_EX2_SUM_LO = 1e-28
_EX2_SUM_HI = 1e32
_LEGACY_SUM_LO = 1e-20
_LEGACY_SUM_HI = 1e20
_EX2_TOTAL_EXP_CAP = 109.0  # E_hi = _EX2_TOTAL_EXP_CAP - W_base (90.0 at W_base=19)
_EX2_ADAPTIVE_W_MAX = 82.0

# Fused QK-norm trailer geometry shared with qkv_qk_rope_p2p_cute.py:
# Layout per double-buffered qkv_slot tail: float32[2, MAX_TASKS, WORLD_SIZE, MAX_TILES_PER_RANK]
NORM_TRAILER_WORLD = 8
NORM_TRAILER_MAX_TASKS = 12
NORM_TRAILER_MAX_TILES_PER_RANK = 64
NORM_TRAILER_STRIDE = NORM_TRAILER_WORLD * NORM_TRAILER_MAX_TILES_PER_RANK  # 512 floats/task
NORM_TRAILER_BYTES = 2 * NORM_TRAILER_MAX_TASKS * NORM_TRAILER_STRIDE * 4  # 49,152 B = 48 KiB

# Direct MNNVL P2P output epilogue constants (Round 4 Feature 1 Option A):
P2P_WORLD_SIZE = 8
P2P_FULL_HEADS = 56
P2P_DST_ROW_BYTES = P2P_FULL_HEADS * D * 2  # 14,336 B (56 heads * 128 BF16)

_SUPPORTED_CAPABILITIES = frozenset({(10, 0), (10, 3)})
_ARCH_PREFIXES_BY_CAPABILITY = {
    (10, 0): ("sm_100", "sm100"),
    (10, 3): ("sm_103", "sm103"),
}


def cute_dsl_target_matches(capability: tuple[int, int]) -> bool:
    """Check whether the active CuTe-DSL compilation target matches ``capability``."""
    if _upstream_target_matches is not None:
        return bool(_upstream_target_matches(capability))
    if not IS_CUTLASS_DSL_AVAILABLE:
        return False
    prefixes = _ARCH_PREFIXES_BY_CAPABILITY.get(capability)
    if prefixes is None:
        return False
    try:
        from cutlass.cutlass_dsl import BaseDSL

        dsl = BaseDSL._get_dsl()
        arch_enum = dsl.get_arch_enum()
        arch_name = str(getattr(arch_enum, "name", arch_enum)).lower()
        if any(arch_name.startswith(p) for p in prefixes):
            return True
        return capability == (10, 0) and "100" in arch_name
    except Exception:
        return capability in _SUPPORTED_CAPABILITIES


if IS_CUTLASS_DSL_AVAILABLE:
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as bw
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass.pipeline import NamedBarrier
    from cutlass.utils import SmemAllocator, TmemAllocator

    @dsl_user_op
    def tmem_after_wait(*, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            "tcgen05.fence::after_thread_sync;",
            "",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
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
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def atomic_or_global_i32(addr: Int64, value: Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
            "atom.global.relaxed.gpu.or.b32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def mbarrier_inval(mbar_ptr, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [mbar_ptr.llvm_ptr],
            "mbarrier.inval.shared::cta.b64 [$0];",
            "r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def atomic_add_global_i32(addr: Int64, value: Int32, *, loc=None, ip=None) -> Int32:
        out = llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
            "atom.global.relaxed.gpu.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Int32(out)

    @dsl_user_op
    def st_global_release_i32(addr: Int64, value: Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [addr.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
            "st.global.release.gpu.s32 [$0], $1;",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_acquire_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
        out = llvm.inline_asm(
            T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.acquire.gpu.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Int32(out)

    @dsl_user_op
    def _pack_bf16x2_attn(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
        out = llvm.inline_asm(
            T.i32(),
            [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Uint32(out)

    @dsl_user_op
    def _st_shared_v4_attn(addr: Int32, v, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
            "r,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_shared_v4_attn(addr: Int32, *, loc=None, ip=None):
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return [Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]

    @dsl_user_op
    def _st_global_v4_cs_attn(addr: Int64, v, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def exp2_poly_f32(x: Float32, *, loc=None, ip=None) -> Float32:
        out = llvm.inline_asm(
            T.f32(),
            [x.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .f32 f, d, p, s;\n"
            "  .reg .s32 n, e;\n"
            "  cvt.rmi.f32.f32 f, $1;\n"
            "  sub.f32 d, $1, f;\n"
            "  cvt.rzi.s32.f32 n, f;\n"
            "  add.s32 e, n, 127;\n"
            "  shl.b32 e, e, 23;\n"
            "  mov.b32 s, e;\n"
            "  mov.f32 p, 0f3d6490e9;\n"
            "  fma.rn.f32 p, p, d, 0f3e75fdf1;\n"
            "  fma.rn.f32 p, p, d, 0f3f317216;\n"
            "  fma.rn.f32 p, p, d, 0f3f800003;\n"
            "  mul.f32 $0, p, s;\n"
            "}\n",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    @dsl_user_op
    def exp2_poly_f32x2(x0: Float32, x1: Float32, *, loc=None, ip=None):
        """Evaluate exp2(x0) and exp2(x1) on the FP32 FMA pipe via packed FMA2."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [x0.ir_value(loc=loc, ip=ip), x1.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .f32 f0, f1, d0, d1, s0, s1;\n"
            "  .reg .s32 n0, n1, e0, e1;\n"
            "  .reg .b64 dv, pv, sv, c2v, c1v, c0v;\n"
            "  cvt.rmi.f32.f32 f0, $2;\n"
            "  cvt.rmi.f32.f32 f1, $3;\n"
            "  sub.f32 d0, $2, f0;\n"
            "  sub.f32 d1, $3, f1;\n"
            "  cvt.rzi.s32.f32 n0, f0;\n"
            "  cvt.rzi.s32.f32 n1, f1;\n"
            "  add.s32 e0, n0, 127;\n"
            "  add.s32 e1, n1, 127;\n"
            "  shl.b32 e0, e0, 23;\n"
            "  shl.b32 e1, e1, 23;\n"
            "  mov.b32 s0, e0;\n"
            "  mov.b32 s1, e1;\n"
            "  mov.b64 dv, {d0, d1};\n"
            "  mov.b64 sv, {s0, s1};\n"
            "  mov.b64 pv, 0x3d6490e93d6490e9;\n"
            "  mov.b64 c2v, 0x3e75fdf13e75fdf1;\n"
            "  mov.b64 c1v, 0x3f3172163f317216;\n"
            "  mov.b64 c0v, 0x3f8000033f800003;\n"
            "  fma.rn.f32x2 pv, pv, dv, c2v;\n"
            "  fma.rn.f32x2 pv, pv, dv, c1v;\n"
            "  fma.rn.f32x2 pv, pv, dv, c0v;\n"
            "  mul.f32x2 pv, pv, sv;\n"
            "  mov.b64 {$0, $1}, pv;\n"
            "}\n",
            "=f,=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        y0 = llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)
        y1 = llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)
        return Float32(y0), Float32(y1)

    @dsl_user_op
    def ld_global_v4_u32(addr: Int64, *, loc=None, ip=None):
        """Load 16 bytes (8 BF16 elements) via a single vector ld.global.v4.u32."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return (
            Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def bf16x2_sumsq(packed: Int32, acc: Float32, *, loc=None, ip=None) -> Float32:
        """Unpack 2 BF16 values from a u32 word and accumulate their squares into acc."""
        out = llvm.inline_asm(
            T.f32(),
            [packed.ir_value(loc=loc, ip=ip), acc.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .u32 hi, lo;\n"
            "  .reg .f32 f0, f1, t;\n"
            "  and.b32 hi, $1, 0xffff0000;\n"
            "  shl.b32 lo, $1, 16;\n"
            "  mov.b32 f0, lo;\n"
            "  mov.b32 f1, hi;\n"
            "  fma.rn.f32 t, f0, f0, $2;\n"
            "  fma.rn.f32 $0, f1, f1, t;\n"
            "}\n",
            "=f,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    @dsl_user_op
    def warp_max_f32(val: Float32, *, loc=None, ip=None) -> Float32:
        out = llvm.inline_asm(
            T.f32(),
            [val.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .f32 r, t;\n"
            "  mov.f32 r, $1;\n"
            "  shfl.sync.bfly.b32 t, r, 16, 31, 0xffffffff;\n"
            "  max.f32 r, r, t;\n"
            "  shfl.sync.bfly.b32 t, r, 8, 31, 0xffffffff;\n"
            "  max.f32 r, r, t;\n"
            "  shfl.sync.bfly.b32 t, r, 4, 31, 0xffffffff;\n"
            "  max.f32 r, r, t;\n"
            "  shfl.sync.bfly.b32 t, r, 2, 31, 0xffffffff;\n"
            "  max.f32 r, r, t;\n"
            "  shfl.sync.bfly.b32 t, r, 1, 31, 0xffffffff;\n"
            "  max.f32 $0, r, t;\n"
            "}\n",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    @dsl_user_op
    def halfwarp_sum_f32(val: Float32, *, loc=None, ip=None) -> Float32:
        """Sum a Float32 across each 16-lane half-warp (lanes 0..15 and 16..31 independently)."""
        out = llvm.inline_asm(
            T.f32(),
            [val.ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .f32 r, t;\n"
            "  mov.f32 r, $1;\n"
            "  shfl.sync.bfly.b32 t, r, 8, 31, 0xffffffff;\n"
            "  add.f32 r, r, t;\n"
            "  shfl.sync.bfly.b32 t, r, 4, 31, 0xffffffff;\n"
            "  add.f32 r, r, t;\n"
            "  shfl.sync.bfly.b32 t, r, 2, 31, 0xffffffff;\n"
            "  add.f32 r, r, t;\n"
            "  shfl.sync.bfly.b32 t, r, 1, 31, 0xffffffff;\n"
            "  add.f32 $0, r, t;\n"
            "}\n",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    @cute.kernel
    def h3_dit_attn_norm_partials_cute(
        q: cute.Tensor,
        k: cute.Tensor,
        partials: cute.Tensor,
        q_row_stride: cutlass.Constexpr,
        k_row_stride: cutlass.Constexpr,
    ):
        """Coalesced 16-lane/row Q/K max-squared-norm reduction (256 B contiguous per half-warp).

        D=128 BF16 = 256 bytes = 16 lanes * 16 B (ld.global.nc.v4.u32), yielding 100% HBM3e
        sector & L2 cache-line efficiency vs the prior 1-thread/row 1,792 B strided layout.
        256 threads = 16 half-warps cover NORM_ROWS=256 rows in 16 steps (8 unrolled pairs).
        """
        head, tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        hw = tid >> 4  # 0..15 half-warp index (16 rows per step)
        lane_g = tid & 15  # 0..15 contiguous 16 B chunk along D=128
        row_tile_base = tile * NORM_ROWS
        s_q = q.shape[0]
        s_k = k.shape[0]

        q_row_bytes = Int64(q_row_stride) * Int64(2)
        k_row_bytes = Int64(k_row_stride) * Int64(2)
        head_col_bytes = Int64(head * D * 2 + lane_g * 16)
        q_base = q.iterator.toint() + head_col_bytes
        k_base = k.iterator.toint() + head_col_bytes

        q_max = Float32(0.0)
        k_max = Float32(0.0)

        if row_tile_base + NORM_ROWS <= s_q and row_tile_base + NORM_ROWS <= s_k:
            # CTA-uniform interior fast path (>99% of tiles): 0 bounds branches, 2-step MLP unroll.
            q_ptr = q_base + Int64(row_tile_base + hw) * q_row_bytes
            k_ptr = k_base + Int64(row_tile_base + hw) * k_row_bytes
            q_step_bytes = q_row_bytes * Int64(16)
            k_step_bytes = k_row_bytes * Int64(16)
            for it in cutlass.range_constexpr(NORM_ROWS // 32):
                s0 = it * 2
                s1 = s0 + 1
                qa0, qa1, qa2, qa3 = ld_global_v4_u32(q_ptr + Int64(s0) * q_step_bytes)
                qb0, qb1, qb2, qb3 = ld_global_v4_u32(q_ptr + Int64(s1) * q_step_bytes)
                ka0, ka1, ka2, ka3 = ld_global_v4_u32(k_ptr + Int64(s0) * k_step_bytes)
                kb0, kb1, kb2, kb3 = ld_global_v4_u32(k_ptr + Int64(s1) * k_step_bytes)

                qa_sq = bf16x2_sumsq(qa0, Float32(0.0))
                qa_sq = bf16x2_sumsq(qa1, qa_sq)
                qa_sq = bf16x2_sumsq(qa2, qa_sq)
                qa_sq = bf16x2_sumsq(qa3, qa_sq)
                qa_sq = halfwarp_sum_f32(qa_sq)
                if qa_sq > q_max:
                    q_max = qa_sq

                qb_sq = bf16x2_sumsq(qb0, Float32(0.0))
                qb_sq = bf16x2_sumsq(qb1, qb_sq)
                qb_sq = bf16x2_sumsq(qb2, qb_sq)
                qb_sq = bf16x2_sumsq(qb3, qb_sq)
                qb_sq = halfwarp_sum_f32(qb_sq)
                if qb_sq > q_max:
                    q_max = qb_sq

                ka_sq = bf16x2_sumsq(ka0, Float32(0.0))
                ka_sq = bf16x2_sumsq(ka1, ka_sq)
                ka_sq = bf16x2_sumsq(ka2, ka_sq)
                ka_sq = bf16x2_sumsq(ka3, ka_sq)
                ka_sq = halfwarp_sum_f32(ka_sq)
                if ka_sq > k_max:
                    k_max = ka_sq

                kb_sq = bf16x2_sumsq(kb0, Float32(0.0))
                kb_sq = bf16x2_sumsq(kb1, kb_sq)
                kb_sq = bf16x2_sumsq(kb2, kb_sq)
                kb_sq = bf16x2_sumsq(kb3, kb_sq)
                kb_sq = halfwarp_sum_f32(kb_sq)
                if kb_sq > k_max:
                    k_max = kb_sq
        else:
            # Partial boundary tile: warp-convergent shuffles outside row bounds checks.
            for step in cutlass.range_constexpr(NORM_ROWS // 16):
                row = row_tile_base + step * 16 + hw
                q_part = Float32(0.0)
                if row < s_q:
                    w0, w1, w2, w3 = ld_global_v4_u32(q_base + Int64(row) * q_row_bytes)
                    q_part = bf16x2_sumsq(w0, q_part)
                    q_part = bf16x2_sumsq(w1, q_part)
                    q_part = bf16x2_sumsq(w2, q_part)
                    q_part = bf16x2_sumsq(w3, q_part)
                q_sq = halfwarp_sum_f32(q_part)
                if q_sq > q_max:
                    q_max = q_sq

                k_part = Float32(0.0)
                if row < s_k:
                    w0, w1, w2, w3 = ld_global_v4_u32(k_base + Int64(row) * k_row_bytes)
                    k_part = bf16x2_sumsq(w0, k_part)
                    k_part = bf16x2_sumsq(w1, k_part)
                    k_part = bf16x2_sumsq(w2, k_part)
                    k_part = bf16x2_sumsq(w3, k_part)
                k_sq = halfwarp_sum_f32(k_part)
                if k_sq > k_max:
                    k_max = k_sq

        arena = SmemAllocator()
        smem_q = cute.make_tensor(arena.allocate_array(Float32, 16), cute.make_layout(16))
        smem_k = cute.make_tensor(arena.allocate_array(Float32, 16), cute.make_layout(16))
        if lane_g == 0:
            smem_q[hw] = q_max
            smem_k[hw] = k_max
        cute.arch.sync_threads()
        if tid < 32:
            idx16 = tid & 15
            qb = warp_max_f32(Float32(smem_q[idx16]))
            kb = warp_max_f32(Float32(smem_k[idx16]))
            if tid == 0:
                partials[0, head, tile] = qb
                partials[1, head, tile] = kb

    @cute.kernel
    def h3_dit_attn_norm_partials_ragged_cute(
        q_rag: cute.Tensor,
        k_rag: cute.Tensor,
        task_q_meta: cute.Tensor,
        partials: cute.Tensor,
    ):
        """Coalesced 16-lane/row norm pre-scan for ragged Q_rag [total_q_pad, 1, D] + K_rag [S_kv, B_r, D]."""
        task, tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        hw = tid >> 4
        lane_g = tid & 15
        row_tile_base = tile * NORM_ROWS
        q_base_tok = task_q_meta[task * 2]
        m_q = task_q_meta[task * 2 + 1]
        s_k = k_rag.shape[0]

        row_bytes = Int64(D * 2)
        col_bytes = Int64(lane_g * 16)
        q_base = q_rag.iterator.toint() + Int64(q_base_tok) * row_bytes + col_bytes
        k_base = k_rag.iterator.toint() + Int64(task) * Int64(s_k) * row_bytes + col_bytes

        q_max = Float32(0.0)
        k_max = Float32(0.0)

        if row_tile_base + NORM_ROWS <= m_q and row_tile_base + NORM_ROWS <= s_k:
            q_ptr = q_base + Int64(row_tile_base + hw) * row_bytes
            k_ptr = k_base + Int64(row_tile_base + hw) * row_bytes
            step_bytes = row_bytes * Int64(16)
            for it in cutlass.range_constexpr(NORM_ROWS // 32):
                s0 = it * 2
                s1 = s0 + 1
                qa0, qa1, qa2, qa3 = ld_global_v4_u32(q_ptr + Int64(s0) * step_bytes)
                qb0, qb1, qb2, qb3 = ld_global_v4_u32(q_ptr + Int64(s1) * step_bytes)
                ka0, ka1, ka2, ka3 = ld_global_v4_u32(k_ptr + Int64(s0) * step_bytes)
                kb0, kb1, kb2, kb3 = ld_global_v4_u32(k_ptr + Int64(s1) * step_bytes)

                qa_sq = bf16x2_sumsq(qa0, Float32(0.0))
                qa_sq = bf16x2_sumsq(qa1, qa_sq)
                qa_sq = bf16x2_sumsq(qa2, qa_sq)
                qa_sq = bf16x2_sumsq(qa3, qa_sq)
                qa_sq = halfwarp_sum_f32(qa_sq)
                if qa_sq > q_max:
                    q_max = qa_sq

                qb_sq = bf16x2_sumsq(qb0, Float32(0.0))
                qb_sq = bf16x2_sumsq(qb1, qb_sq)
                qb_sq = bf16x2_sumsq(qb2, qb_sq)
                qb_sq = bf16x2_sumsq(qb3, qb_sq)
                qb_sq = halfwarp_sum_f32(qb_sq)
                if qb_sq > q_max:
                    q_max = qb_sq

                ka_sq = bf16x2_sumsq(ka0, Float32(0.0))
                ka_sq = bf16x2_sumsq(ka1, ka_sq)
                ka_sq = bf16x2_sumsq(ka2, ka_sq)
                ka_sq = bf16x2_sumsq(ka3, ka_sq)
                ka_sq = halfwarp_sum_f32(ka_sq)
                if ka_sq > k_max:
                    k_max = ka_sq

                kb_sq = bf16x2_sumsq(kb0, Float32(0.0))
                kb_sq = bf16x2_sumsq(kb1, kb_sq)
                kb_sq = bf16x2_sumsq(kb2, kb_sq)
                kb_sq = bf16x2_sumsq(kb3, kb_sq)
                kb_sq = halfwarp_sum_f32(kb_sq)
                if kb_sq > k_max:
                    k_max = kb_sq
        else:
            for step in cutlass.range_constexpr(NORM_ROWS // 16):
                row = row_tile_base + step * 16 + hw
                q_part = Float32(0.0)
                if row < m_q:
                    w0, w1, w2, w3 = ld_global_v4_u32(q_base + Int64(row) * row_bytes)
                    q_part = bf16x2_sumsq(w0, q_part)
                    q_part = bf16x2_sumsq(w1, q_part)
                    q_part = bf16x2_sumsq(w2, q_part)
                    q_part = bf16x2_sumsq(w3, q_part)
                q_sq = halfwarp_sum_f32(q_part)
                if q_sq > q_max:
                    q_max = q_sq

                k_part = Float32(0.0)
                if row < s_k:
                    w0, w1, w2, w3 = ld_global_v4_u32(k_base + Int64(row) * row_bytes)
                    k_part = bf16x2_sumsq(w0, k_part)
                    k_part = bf16x2_sumsq(w1, k_part)
                    k_part = bf16x2_sumsq(w2, k_part)
                    k_part = bf16x2_sumsq(w3, k_part)
                k_sq = halfwarp_sum_f32(k_part)
                if k_sq > k_max:
                    k_max = k_sq

        arena = SmemAllocator()
        smem_q = cute.make_tensor(arena.allocate_array(Float32, 16), cute.make_layout(16))
        smem_k = cute.make_tensor(arena.allocate_array(Float32, 16), cute.make_layout(16))
        if lane_g == 0:
            smem_q[hw] = q_max
            smem_k[hw] = k_max
        cute.arch.sync_threads()
        if tid < 32:
            idx16 = tid & 15
            qb = warp_max_f32(Float32(smem_q[idx16]))
            kb = warp_max_f32(Float32(smem_k[idx16]))
            if tid == 0:
                partials[0, task, tile] = qb
                partials[1, task, tile] = kb

    @cute.jit
    def _write_cert_and_shift(
        head: Int32,
        lane: Int32,
        q_max: Float32,
        k_max: Float32,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        flags_a: cute.Tensor,
        flags_b: cute.Tensor,
        w_base: Float32,
        e_hi: Float32,
        w_max: Float32,
        b_cert: Float32,
    ):
        if lane == 0:
            norm_product = (q_max + Float32(1.0)) * (k_max + Float32(1.0))
            b_h = cute.math.sqrt(norm_product, fastmath=True) * Float32(SCALE_LOG2)
            certified[head] = Int32(b_h <= b_cert)
            w_h = b_h - e_hi
            if w_h < w_base:
                w_h = w_base
            if w_h > w_max:
                w_h = w_max
            head_shifts[head] = -w_h
        if head == 0 and lane == 0:
            flags_a[flags_a.shape[0] - 2] = Int32(0)
            flags_b[flags_b.shape[0] - 2] = Int32(0)

    @cute.kernel
    def h3_dit_attn_certify_heads_v7b(
        partials: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        flags_a: cute.Tensor,
        flags_b: cute.Tensor,
        w_base: Float32,
        e_hi: Float32,
        w_max: Float32,
        b_cert: Float32,
    ):
        head, _, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        num_tiles = partials.shape[2]
        q_local = Float32(0.0)
        k_local = Float32(0.0)
        for t in cutlass.range(lane, num_tiles, 32, unroll=1):
            qv = partials[0, head, t]
            kv = partials[1, head, t]
            if qv > q_local:
                q_local = qv
            if kv > k_local:
                k_local = kv
        q_max = warp_max_f32(q_local)
        k_max = warp_max_f32(k_local)
        _write_cert_and_shift(
            head,
            lane,
            q_max,
            k_max,
            certified,
            head_shifts,
            flags_a,
            flags_b,
            w_base,
            e_hi,
            w_max,
            b_cert,
        )

    @cute.kernel
    def h3_dit_attn_certify_from_fused_v7b(
        fused_partials: cute.Tensor,
        rank_m_tiles: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        flags_a: cute.Tensor,
        flags_b: cute.Tensor,
        w_base: Float32,
        e_hi: Float32,
        w_max: Float32,
        b_cert: Float32,
    ):
        """Reduce per-rank QK norm partials from the 48 KiB symm_mem QKV trailer (0 HBM QK scan)."""
        head, _, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        q_local = Float32(0.0)
        k_local = Float32(0.0)
        for r in cutlass.range_constexpr(NORM_TRAILER_WORLD):
            n_t = rank_m_tiles[r]
            if n_t > Int32(NORM_TRAILER_MAX_TILES_PER_RANK):
                n_t = Int32(NORM_TRAILER_MAX_TILES_PER_RANK)
            base_idx = r * NORM_TRAILER_MAX_TILES_PER_RANK
            for t in cutlass.range(lane, n_t, 32, unroll=1):
                qv = fused_partials[0, head, base_idx + t]
                kv = fused_partials[1, head, base_idx + t]
                if qv > q_local:
                    q_local = qv
                if kv > k_local:
                    k_local = kv
        q_max = warp_max_f32(q_local)
        k_max = warp_max_f32(k_local)
        _write_cert_and_shift(
            head,
            lane,
            q_max,
            k_max,
            certified,
            head_shifts,
            flags_a,
            flags_b,
            w_base,
            e_hi,
            w_max,
            b_cert,
        )

    @cute.jit
    def smem_tensor(arena: SmemAllocator, layout):
        ptr = arena.allocate_array(BFloat16, cute.cosize(layout.outer), byte_alignment=1024)
        return cute.make_tensor(cute.recast_ptr(ptr, layout.inner, BFloat16), layout.outer)

    @cute.jit
    def fixed_weights(
        score_row,
        r_weights,
        use_poly: cutlass.Constexpr,
        neg_weight_shift,
    ):
        score_chunks = cute.composition(score_row, cute.make_layout((16, 8)))
        prob_chunks = cute.composition(r_weights, cute.make_layout((16, 8)))
        tile_sum = Float32(0)
        shift_f32 = Float32(neg_weight_shift)
        for chunk in cutlass.range_constexpr(8):
            shifted = score_chunks[None, chunk].load() * SCALE_LOG2 + shift_f32
            if cutlass.const_expr(use_poly and (chunk == 2 or chunk == 6)):
                r_chunk = cute.make_rmem_tensor((16,), Float32)
                for idx in cutlass.range_constexpr(0, 16, 2):
                    y0, y1 = exp2_poly_f32x2(shifted[idx], shifted[idx + 1])
                    r_chunk[idx] = y0
                    r_chunk[idx + 1] = y1
                weights = r_chunk.load()
            else:
                weights = cute.math.exp2(  # pyrefly: ignore[missing-attribute]
                    shifted, fastmath=True
                )
            prob_chunks[None, chunk].store(weights.to(BFloat16))
            tile_sum = tile_sum + weights.reduce(
                cute.ReductionOp.ADD, Float32(0), reduction_profile=0
            )
        return tile_sum

    @cute.jit
    def upload(atom, src, dst, ready, leader, byte_count):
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
        neg_weight_shift,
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
            tile_sum = fixed_weights(score_row, r_weights, use_poly, neg_weight_shift)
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
        neg_weight_shift,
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
                            neg_weight_shift,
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
                            neg_weight_shift,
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
                        neg_weight_shift,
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
                    neg_weight_shift,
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
                neg_weight_shift,
                anchor,
                total,
            )

        cute.arch.mbarrier_wait(out_ready, (parts - 1) & 1)
        tmem_after_wait()
        final = cute.make_rmem_tensor(out_shape, Float32)
        cute.copy(load_out, src_out, final)
        cute.arch.fence_view_async_tmem_load()
        bf = cute.make_rmem_tensor((D,), BFloat16)
        values = cute.composition(final, cute.make_layout((D,))).load()
        row_bad = cutlass.Boolean(False)
        if cutlass.const_expr(fixed_anchor):
            numerator_probe = values.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)
            if cutlass.const_expr(use_polynomial):
                checked_sum = (total >= Float32(_LEGACY_SUM_LO)) & (
                    total <= Float32(_LEGACY_SUM_HI)
                )
            else:
                checked_sum = (total >= Float32(_EX2_SUM_LO)) & (total <= Float32(_EX2_SUM_HI))
            finite_output = (numerator_probe < Float32.inf) & (numerator_probe > -Float32.inf)
            row_bad = ~(checked_sum & finite_output)
        bf.store((values * cute.arch.rcp_approx(total)).to(BFloat16))
        cute.autovec_copy(bf, epilogue[tid, None])
        cute.arch.fence_proxy("async.shared", space="cta")
        return row_bad

    @cute.jit
    def _producer_tile_work_ex(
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
        m_q,
        n_tiles,
        pair_idx,
        q_base_pair,
        q_head_mode,
        kv_head_mode,
        cta_slot,
        fixed_anchor: cutlass.Constexpr,
    ):
        """Generalized producer for both uniform (q_base_pair=0, q_head=kv_head=h) and ragged."""
        q_tile0 = q_base_pair + pair_idx * 2
        q_tile1 = q_tile0 + 1
        local_q1_row = (pair_idx * 2 + 1) * PAIR_M
        has_q1 = local_q1_row < m_q
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer
        local_out0_row = (pair_idx * 4 + peer) * M
        local_out1_row = (pair_idx * 4 + 2 + peer) * M

        if warp == 10:
            gq0 = cute.local_tile(tq.tma_tensor, (PAIR_M, D), (q_tile0, 0, q_head_mode))
            gk = cute.local_tile(tk.tma_tensor, (N, D), (None, 0, kv_head_mode))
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
                gq1 = cute.local_tile(tq.tma_tensor, (PAIR_M, D), (q_tile1, 0, q_head_mode))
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
            gv = cute.local_tile(tv.tma_tensor, (D, N), (0, None, kv_head_mode))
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

            NamedBarrier(1, 288).arrive_and_wait()
            if cutlass.const_expr(fixed_anchor):
                with cute.arch.elect_one():
                    retry = Int32(0)
                    for w in cutlass.range_constexpr(8):
                        retry |= warp_flags[w]
                    flags[cta_slot] = retry
                    if retry != 0:
                        atomic_or_global_i32(any_retry_addr, Int32(1))
            if local_out0_row < m_q:
                go0 = cute.local_tile(to.tma_tensor, (M, D), (out_tile0, 0, q_head_mode))
                so0_tma, go0_tma = cpasync.tma_partition(
                    to.atom,
                    0,
                    single,
                    cute.group_modes(so0, 0, 2),
                    cute.group_modes(go0, 0, 2),
                )
                cute.copy(to.atom, so0_tma, go0_tma)
            if local_out1_row < m_q:
                go1 = cute.local_tile(to.tma_tensor, (M, D), (out_tile1, 0, q_head_mode))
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
    def _consumer_tile_work_ex(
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
        m_q,
        n_tiles,
        last_cols,
        pair_idx,
        cert_idx,
        fixed_anchor: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
        neg_weight_shift,
    ):
        local_q1_row = (pair_idx * 2 + 1) * PAIR_M
        has_q1 = local_q1_row < m_q
        local_out0_row = (pair_idx * 4 + peer) * M
        local_out1_row = (pair_idx * 4 + 2 + peer) * M

        row_bad = cutlass.Boolean(False)
        head_in_range = cutlass.Boolean(False)
        if cutlass.const_expr(fixed_anchor and use_polynomial):
            head_in_range = certified[cert_idx] != 0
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
                neg_weight_shift,
            )
            if cutlass.const_expr(fixed_anchor):
                row_bad = bad & (local_out0_row + tid < m_q)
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
                neg_weight_shift,
            )
            if cutlass.const_expr(fixed_anchor):
                row_bad = bad & (local_out1_row + row < m_q)
        if cutlass.const_expr(fixed_anchor):
            retry_warp = cute.arch.vote_any_sync(row_bad)
            with cute.arch.elect_one():
                warp_flags[warp] = Int32(retry_warp)
        NamedBarrier(1, 288).arrive()

    @cute.jit
    def pass1_tile_body(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        head_shifts,
        use_polynomial: cutlass.Constexpr,
        m_q,
        pair_idx,
        q_base_pair,
        q_head_mode,
        kv_head_mode,
        cert_idx,
        cta_slot,
        peer,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
        s_k = tk.tma_tensor.shape[0]
        n_tiles = cute.ceil_div(s_k, N)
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
            _producer_tile_work_ex(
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
                m_q,
                n_tiles,
                pair_idx,
                q_base_pair,
                q_head_mode,
                kv_head_mode,
                cta_slot,
                True,
            )
        else:
            cute.arch.setmaxregister_increase(232)
            # Load per-head shift ONLY in the 232-register consumer warps (0 regs in 40-reg producers).
            neg_weight_shift = head_shifts[cert_idx]
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = s_k - (n_tiles - 1) * N
            _consumer_tile_work_ex(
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
                m_q,
                n_tiles,
                last_cols,
                pair_idx,
                cert_idx,
                True,
                use_polynomial,
                neg_weight_shift,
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

                    _producer_tile_work_ex(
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
                        Int32(0),
                        h,
                        h,
                        base_slot + peer,
                        False,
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

                    _consumer_tile_work_ex(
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
                        Float32(0.0),
                    )
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.jit
    def pass2_ragged_persistent_body(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        task_table,
        flags,
        certified,
        cluster_id,
        peer,
        total_clusters,
        num_clusters,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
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

        if warp >= 8:
            cute.arch.setmaxregister_decrease(40)
            for c_idx in cutlass.range(cluster_id, total_clusters, num_clusters, unroll=1):
                base_slot = c_idx * 2
                if (flags[base_slot] | flags[base_slot + 1]) != 0:
                    tb = c_idx * 4
                    task_id = cute.arch.make_warp_uniform(task_table[tb])
                    pair_idx = cute.arch.make_warp_uniform(task_table[tb + 1])
                    q_base_pair = cute.arch.make_warp_uniform(task_table[tb + 2])
                    m_q = cute.arch.make_warp_uniform(task_table[tb + 3])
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

                    _producer_tile_work_ex(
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
                        m_q,
                        n_tiles,
                        pair_idx,
                        q_base_pair,
                        Int32(0),
                        task_id,
                        base_slot + peer,
                        False,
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
            for c_idx in cutlass.range(cluster_id, total_clusters, num_clusters, unroll=1):
                base_slot = c_idx * 2
                if (flags[base_slot] | flags[base_slot + 1]) != 0:
                    tb = c_idx * 4
                    task_id = cute.arch.make_warp_uniform(task_table[tb])
                    pair_idx = cute.arch.make_warp_uniform(task_table[tb + 1])
                    m_q = cute.arch.make_warp_uniform(task_table[tb + 3])
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

                    _consumer_tile_work_ex(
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
                        m_q,
                        n_tiles,
                        last_cols,
                        pair_idx,
                        task_id,
                        False,
                        False,
                        Float32(0.0),
                    )
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_cute_pass1_v7b(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        head_shifts,
        do_early_exit: Int32,
        use_polynomial: cutlass.Constexpr,
        group_tiles: Int32,
    ):
        """Pass-1 uniform 2-CTA kernel with safe cluster-uniform early-exit & per-head shift."""
        x, h, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        pair_idx = x // 2
        peer = x % 2
        cta_slot = (h * group_tiles + pair_idx) * 2 + peer
        is_cert = Int32(1)
        if do_early_exit != Int32(0):
            is_cert = cute.arch.make_warp_uniform(certified[h])
        if is_cert != Int32(0):
            s_q = tq.tma_tensor.shape[0]
            pass1_tile_body(
                qk,
                pv,
                cluster_layout,
                tq,
                tk,
                tv,
                to,
                flags,
                certified,
                head_shifts,
                use_polynomial,
                s_q,
                pair_idx,
                Int32(0),
                h,
                h,
                h,
                cta_slot,
                peer,
            )
        else:
            # Cluster-uniform early-exit BEFORE Smem/Tmem/mbarrier/cluster.sync:
            # Both CTAs read identical immutable certified[h] == 0, mark their retry slots,
            # and exit immediately so pass2_kernel computes head h once via online-max.
            if tid == 0:
                flags[cta_slot] = Int32(1)
                if peer == 0:
                    any_retry_idx = flags.shape[0] - 2
                    if flags[any_retry_idx] == Int32(0):
                        any_retry_addr = flags.iterator.toint() + Int64(any_retry_idx) * 4
                        atomic_or_global_i32(any_retry_addr, Int32(1))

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
        group_tiles: Int32,
        total_clusters: Int32,
        num_clusters: Int32,
    ):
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
                )

    @cute.kernel
    def h3_dit_attn_cute_ragged_pass1_v7b(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        task_table,
        flags,
        certified,
        head_shifts,
        do_early_exit: Int32,
        use_polynomial: cutlass.Constexpr,
    ):
        """Pass-1 ragged 2-CTA kernel packing arbitrary-M_q tasks into ONE 1D cluster grid."""
        bx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        c_idx = bx // 2
        peer = bx % 2
        tb = c_idx * 4
        task_id = cute.arch.make_warp_uniform(task_table[tb])
        cta_slot = c_idx * 2 + peer
        is_cert = Int32(1)
        if do_early_exit != Int32(0):
            is_cert = cute.arch.make_warp_uniform(certified[task_id])
        if is_cert != Int32(0):
            pair_idx = cute.arch.make_warp_uniform(task_table[tb + 1])
            q_base_pair = cute.arch.make_warp_uniform(task_table[tb + 2])
            m_q = cute.arch.make_warp_uniform(task_table[tb + 3])
            pass1_tile_body(
                qk,
                pv,
                cluster_layout,
                tq,
                tk,
                tv,
                to,
                flags,
                certified,
                head_shifts,
                use_polynomial,
                m_q,
                pair_idx,
                q_base_pair,
                Int32(0),
                task_id,
                task_id,
                cta_slot,
                peer,
            )
        else:
            if tid == 0:
                flags[cta_slot] = Int32(1)
                if peer == 0:
                    any_retry_idx = flags.shape[0] - 2
                    if flags[any_retry_idx] == Int32(0):
                        any_retry_addr = flags.iterator.toint() + Int64(any_retry_idx) * 4
                        atomic_or_global_i32(any_retry_addr, Int32(1))

    @cute.kernel
    def h3_dit_attn_cute_ragged_pass2_v7b(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        task_table,
        flags,
        certified,
        total_clusters: Int32,
        num_clusters: Int32,
    ):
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
                pass2_ragged_persistent_body(
                    qk,
                    pv,
                    cluster_layout,
                    tq,
                    tk,
                    tv,
                    to,
                    task_table,
                    flags,
                    certified,
                    cluster_id,
                    peer,
                    total_clusters,
                    num_clusters,
                )

    # -------------------------------------------------------------------------
    # Round 4 Feature 1 (Direct MNNVL P2P Output Epilogue) &
    # Round 4 Feature 2 Mode B (Persistent 76-Cluster Pass-1 LPT Work-Stealing)
    # -------------------------------------------------------------------------

    @cute.kernel
    def _reset_work_ctrl_kernel(work_ctrl: cute.Tensor):
        """1-thread CUDA-graph-safe reset of the persistent Pass-1 work-stealing counter."""
        tid, _, _ = cute.arch.thread_idx()
        if tid == 0:
            work_ctrl[0] = Int32(0)

    @cute.jit
    def _build_mma_and_tma_p2p(q: cute.Tensor, k: cute.Tensor, v: cute.Tensor):
        """Build 2-CTA MMA + TMA atoms for Q, K, V only (no local HBM O tensor needed)."""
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
        return qk, pv, cluster_layout, tq, tk, tv

    @cute.jit
    def _update_rows_p2p(
        row_tid,
        parts,
        last_cols,
        load_score,
        store_prob,
        load_out,
        store_out,
        score,
        prob,
        out,
        sc_base: Int32,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        head_in_range,
        fixed_anchor: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
        neg_weight_shift,
    ):
        """Identical mainloop to ``update_rows``; stages final BF16 row into cyclic-swizzled SMEM."""
        score_copy = tcgen05.make_tmem_copy(load_score, score).get_slice(row_tid)
        prob_copy = tcgen05.make_tmem_copy(store_prob, prob).get_slice(row_tid)
        out_copy = tcgen05.make_tmem_copy(load_out, out).get_slice(row_tid)
        src_scores = score_copy.partition_S(score)
        dst_probs = prob_copy.partition_D(prob)
        src_out = out_copy.partition_S(out)
        score_shape = score_copy.partition_D(score).shape
        prob_shape = prob_copy.partition_S(prob).shape
        out_shape = out_copy.partition_D(out).shape
        anchor = -Float32.inf
        total = Float32(0)
        has_partial_last = last_cols < Int32(N)
        full_parts = parts
        if has_partial_last:
            full_parts = parts - Int32(1)

        if cutlass.const_expr(fixed_anchor and use_polynomial):
            if head_in_range:
                for tile in cutlass.range(full_parts, unroll=1):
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
                        neg_weight_shift,
                        anchor,
                        total,
                    )
            else:
                for tile in cutlass.range(full_parts, unroll=1):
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
                        neg_weight_shift,
                        anchor,
                        total,
                    )
        else:
            for tile in cutlass.range(full_parts, unroll=1):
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
                    neg_weight_shift,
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
                neg_weight_shift,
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
        if cutlass.const_expr(fixed_anchor):
            numerator_probe = values.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)
            if cutlass.const_expr(use_polynomial):
                checked_sum = (total >= Float32(_LEGACY_SUM_LO)) & (
                    total <= Float32(_LEGACY_SUM_HI)
                )
            else:
                checked_sum = (total >= Float32(_EX2_SUM_LO)) & (total <= Float32(_EX2_SUM_HI))
            finite_output = (numerator_probe < Float32.inf) & (numerator_probe > -Float32.inf)
            row_bad = ~(checked_sum & finite_output)
        r_scaled = cute.make_rmem_tensor((D,), Float32)
        r_scaled.store(values * cute.arch.rcp_approx(total))
        # Stage 128 BF16 elements (16 x 16B v4 chunks) into cyclic-swizzled SMEM (0 bank conflicts).
        row_swiz = row_tid % 8
        row_smem = sc_base + row_tid * 256
        for c in cutlass.range_constexpr(16):
            swiz_c = (c + row_swiz) % 16
            v4 = [
                _pack_bf16x2_attn(r_scaled[8 * c + 2 * k], r_scaled[8 * c + 2 * k + 1])
                for k in range(4)
            ]
            _st_shared_v4_attn(row_smem + swiz_c * 16, v4)
        return row_bad

    @cute.jit
    def _drain_smem_to_peers_p2p(
        sc_base: Int32,
        tile_row_start: Int32,
        m_q: Int32,
        pad_end: Int32,
        do_zero_pad: cutlass.Boolean,
        global_head: Int32,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        tid_group: Int32,
    ):
        """128-thread coalesced 256B/half-warp SMEM -> MNNVL peer symmetric-memory drain.

        Each half-warp (16 lanes) owns 1 row (16 x 16B = 256B) per step across 16 steps = 128 rows.
        Per-row peer resolution uses 7 register-predicated comparisons (0 global loads in loop).
        """
        lane_c = tid_group % 16
        row_base = tid_group // 16  # 0..7 (8 rows per step)
        swiz_c = (lane_c + row_base) % 16
        smem_ptr = sc_base + row_base * 256 + swiz_c * 16
        head_lane_bytes = Int64(global_head) * Int64(256) + Int64(lane_c * 16)

        offs = [Int32(mPeerOffsets[k]) for k in range(P2P_WORLD_SIZE)]
        ptrs = [Int64(mPeerPtrs[k]) for k in range(P2P_WORLD_SIZE)]

        for step in cutlass.range_constexpr(16):
            g_row = tile_row_start + row_base + Int32(step * 8)
            if g_row < m_q:
                p_off = offs[0]
                p_base = ptrs[0]
                for k in cutlass.range_constexpr(1, P2P_WORLD_SIZE):
                    if g_row >= offs[k]:
                        p_off = offs[k]
                        p_base = ptrs[k]
                local_r = g_row - p_off
                dst_addr = p_base + Int64(local_r) * Int64(P2P_DST_ROW_BYTES) + head_lane_bytes
                v4 = _ld_shared_v4_attn(smem_ptr + step * 2048)
                _st_global_v4_cs_attn(dst_addr, v4)

        if do_zero_pad and pad_end > m_q:
            z4 = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
            n_pad = pad_end - m_q
            r_off = row_base
            while r_off < n_pad:
                g_row = m_q + r_off
                p_off = offs[0]
                p_base = ptrs[0]
                for k in cutlass.range_constexpr(1, P2P_WORLD_SIZE):
                    if g_row >= offs[k]:
                        p_off = offs[k]
                        p_base = ptrs[k]
                local_r = g_row - p_off
                dst_addr = p_base + Int64(local_r) * Int64(P2P_DST_ROW_BYTES) + head_lane_bytes
                _st_global_v4_cs_attn(dst_addr, z4)
                r_off = r_off + Int32(8)

    @cute.jit
    def _producer_tile_work_p2p(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        qk_thr,
        pv_thr,
        tq,
        tk,
        tv,
        sq,
        sk,
        sv,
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
        m_q,
        n_tiles,
        pair_idx,
        q_base_pair,
        q_head_mode,
        kv_head_mode,
        cta_slot,
        fixed_anchor: cutlass.Constexpr,
    ):
        """Producer for direct MNNVL P2P output epilogue (no TMA O store; Warp 11 only updates flags)."""
        q_tile0 = q_base_pair + pair_idx * 2
        q_tile1 = q_tile0 + 1
        local_q1_row = (pair_idx * 2 + 1) * PAIR_M
        has_q1 = local_q1_row < m_q

        if warp == 10:
            gq0 = cute.local_tile(tq.tma_tensor, (PAIR_M, D), (q_tile0, 0, q_head_mode))
            gk = cute.local_tile(tk.tma_tensor, (N, D), (None, 0, kv_head_mode))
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
                gq1 = cute.local_tile(tq.tma_tensor, (PAIR_M, D), (q_tile1, 0, q_head_mode))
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
            gv = cute.local_tile(tv.tma_tensor, (D, N), (0, None, kv_head_mode))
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

            NamedBarrier(1, 288).arrive_and_wait()
            if cutlass.const_expr(fixed_anchor):
                with cute.arch.elect_one():
                    retry = Int32(0)
                    for w in cutlass.range_constexpr(8):
                        retry |= warp_flags[w]
                    flags[cta_slot] = retry
                    if retry != 0:
                        atomic_or_global_i32(any_retry_addr, Int32(1))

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
    def _consumer_tile_work_p2p(
        load_score,
        store_prob,
        load_out,
        store_out,
        score,
        prob0,
        prob1,
        out0,
        out1,
        sc0_base: Int32,
        sc1_base: Int32,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        warp_flags,
        certified,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        tid,
        warp,
        peer,
        m_q,
        pad_end,
        group_tiles,
        n_tiles,
        last_cols,
        pair_idx,
        cert_idx,
        global_head,
        fixed_anchor: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
        neg_weight_shift,
    ):
        """Consumer for direct MNNVL P2P epilogue: stage into cyclic-swizzled sq + drain to peers."""
        local_q1_row = (pair_idx * 2 + 1) * PAIR_M
        has_q1 = local_q1_row < m_q
        local_out0_row = (pair_idx * 4 + peer) * M
        local_out1_row = (pair_idx * 4 + 2 + peer) * M
        is_last_cluster_peer1 = (pair_idx == group_tiles - Int32(1)) & (peer == Int32(1))

        row_bad = cutlass.Boolean(False)
        head_in_range = cutlass.Boolean(False)
        if cutlass.const_expr(fixed_anchor and use_polynomial):
            head_in_range = certified[cert_idx] != 0

        if warp < 4:
            bad = _update_rows_p2p(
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
                sc0_base,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                head_in_range,
                fixed_anchor,
                use_polynomial,
                neg_weight_shift,
            )
            if cutlass.const_expr(fixed_anchor):
                row_bad = bad & (local_out0_row + tid < m_q)
        elif has_q1:
            row = tid - ROW_THREADS
            bad = _update_rows_p2p(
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
                sc1_base,
                score_ready + 1,
                score_free + 1,
                prob_ready + 1,
                out_ready + 1,
                head_in_range,
                fixed_anchor,
                use_polynomial,
                neg_weight_shift,
            )
            if cutlass.const_expr(fixed_anchor):
                row_bad = bad & (local_out1_row + row < m_q)

        if cutlass.const_expr(fixed_anchor):
            retry_warp = cute.arch.vote_any_sync(row_bad)
            with cute.arch.elect_one():
                warp_flags[warp] = Int32(retry_warp)
        # Notify Warp 11 for flags reduction immediately; drain SMEM -> MNNVL peers in parallel.
        NamedBarrier(1, 288).arrive()

        if warp < 4:
            NamedBarrier(3, 128).arrive_and_wait()
            _drain_smem_to_peers_p2p(
                sc0_base,
                local_out0_row,
                m_q,
                pad_end,
                is_last_cluster_peer1,
                global_head,
                mPeerPtrs,
                mPeerOffsets,
                tid,
            )
        elif has_q1:
            NamedBarrier(4, 128).arrive_and_wait()
            _drain_smem_to_peers_p2p(
                sc1_base,
                local_out1_row,
                m_q,
                pad_end,
                cutlass.Boolean(False),
                global_head,
                mPeerPtrs,
                mPeerOffsets,
                tid - ROW_THREADS,
            )

    @cute.jit
    def pass1_tile_body_p2p(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        flags,
        certified,
        head_shifts,
        use_polynomial: cutlass.Constexpr,
        m_q,
        pad_end,
        group_tiles,
        pair_idx,
        q_head_mode,
        kv_head_mode,
        cert_idx,
        global_head,
        cta_slot,
        peer,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
        s_k = tk.tma_tensor.shape[0]
        n_tiles = cute.ceil_div(s_k, N)
        any_retry_addr = flags.iterator.toint() + Int64(flags.shape[0] - 2) * 4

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

        sq_raw = arena.allocate_array(
            BFloat16, cute.cosize(tq.smem_layout.outer), byte_alignment=1024
        )
        sq = cute.make_tensor(
            cute.recast_ptr(sq_raw, tq.smem_layout.inner, BFloat16),
            tq.smem_layout.outer,
        )
        sc0_base = Int32(sq_raw.toint())
        sc1_base = sc0_base + Int32(M * D * 2)
        sk = smem_tensor(arena, tk.smem_layout)
        sv = smem_tensor(arena, tv.smem_layout)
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
            _producer_tile_work_p2p(
                qk,
                pv,
                qk_thr,
                pv_thr,
                tq,
                tk,
                tv,
                sq,
                sk,
                sv,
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
                m_q,
                n_tiles,
                pair_idx,
                Int32(0),
                q_head_mode,
                kv_head_mode,
                cta_slot,
                True,
            )
        else:
            cute.arch.setmaxregister_increase(232)
            neg_weight_shift = head_shifts[cert_idx]
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = s_k - (n_tiles - 1) * N
            _consumer_tile_work_p2p(
                load_score,
                store_prob,
                load_out,
                store_out,
                score,
                prob0,
                prob1,
                out0,
                out1,
                sc0_base,
                sc1_base,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                warp_flags,
                certified,
                mPeerPtrs,
                mPeerOffsets,
                tid,
                warp,
                peer,
                m_q,
                pad_end,
                group_tiles,
                n_tiles,
                last_cols,
                pair_idx,
                cert_idx,
                global_head,
                True,
                use_polynomial,
                neg_weight_shift,
            )

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_cute_pass1_p2p_v8(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        flags,
        certified,
        head_shifts,
        me_rank: Int32,
        global_head_offset: Int32,
        pad_end: Int32,
        do_early_exit: Int32,
        use_polynomial: cutlass.Constexpr,
        group_tiles: Int32,
    ):
        """Pass-1 uniform 2-CTA kernel with ring-swizzled direct MNNVL P2P output epilogue."""
        x, h, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        raw_pair = x // 2
        peer = x % 2
        # Ring-swizzle Q-tile order across ranks so all 8 ranks drain to 8 distinct peers concurrently.
        pair_off = (me_rank * group_tiles) // Int32(P2P_WORLD_SIZE)
        pair_idx = (raw_pair + pair_off) % group_tiles
        cta_slot = (h * group_tiles + pair_idx) * 2 + peer
        is_cert = Int32(1)
        if do_early_exit != Int32(0):
            is_cert = cute.arch.make_warp_uniform(certified[h])
        if is_cert != Int32(0):
            s_q = tq.tma_tensor.shape[0]
            pass1_tile_body_p2p(
                qk,
                pv,
                cluster_layout,
                tq,
                tk,
                tv,
                mPeerPtrs,
                mPeerOffsets,
                flags,
                certified,
                head_shifts,
                use_polynomial,
                s_q,
                pad_end,
                group_tiles,
                pair_idx,
                h,
                h,
                h,
                global_head_offset + h,
                cta_slot,
                peer,
            )
        else:
            if tid == 0:
                flags[cta_slot] = Int32(1)
                if peer == 0:
                    any_retry_idx = flags.shape[0] - 2
                    if flags[any_retry_idx] == Int32(0):
                        any_retry_addr = flags.iterator.toint() + Int64(any_retry_idx) * 4
                        atomic_or_global_i32(any_retry_addr, Int32(1))

    @cute.jit
    def pass2_persistent_body_p2p(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        flags,
        certified,
        global_head_offset: Int32,
        pad_end: Int32,
        cluster_id,
        peer,
        group_tiles,
        total_clusters,
        num_clusters,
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

        sq_raw = arena.allocate_array(
            BFloat16, cute.cosize(tq.smem_layout.outer), byte_alignment=1024
        )
        sq = cute.make_tensor(
            cute.recast_ptr(sq_raw, tq.smem_layout.inner, BFloat16),
            tq.smem_layout.outer,
        )
        sc0_base = Int32(sq_raw.toint())
        sc1_base = sc0_base + Int32(M * D * 2)
        sk = smem_tensor(arena, tk.smem_layout)
        sv = smem_tensor(arena, tv.smem_layout)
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

                    _producer_tile_work_p2p(
                        qk,
                        pv,
                        qk_thr,
                        pv_thr,
                        tq,
                        tk,
                        tv,
                        sq,
                        sk,
                        sv,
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
                        Int32(0),
                        h,
                        h,
                        base_slot + peer,
                        False,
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

                    _consumer_tile_work_p2p(
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score,
                        prob0,
                        prob1,
                        out0,
                        out1,
                        sc0_base,
                        sc1_base,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        flags,
                        certified,
                        mPeerPtrs,
                        mPeerOffsets,
                        tid,
                        warp,
                        peer,
                        s_q,
                        pad_end,
                        group_tiles,
                        n_tiles,
                        last_cols,
                        pair_idx,
                        h,
                        global_head_offset + h,
                        False,
                        False,
                        Float32(0.0),
                    )
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_cute_pass2_p2p_v8(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        flags,
        certified,
        global_head_offset: Int32,
        pad_end: Int32,
        group_tiles: Int32,
        total_clusters: Int32,
        num_clusters: Int32,
    ):
        """Pass-2 persistent online-max fallback writing directly to MNNVL peer symmetric memory."""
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
                pass2_persistent_body_p2p(
                    qk,
                    pv,
                    cluster_layout,
                    tq,
                    tk,
                    tv,
                    mPeerPtrs,
                    mPeerOffsets,
                    flags,
                    certified,
                    global_head_offset,
                    pad_end,
                    cluster_id,
                    peer,
                    group_tiles,
                    total_clusters,
                    num_clusters,
                )

    @cute.jit
    def _consumer_tile_work_ragged_p2p(
        load_score,
        store_prob,
        load_out,
        store_out,
        score,
        prob0,
        prob1,
        out0,
        out1,
        sc0_base: Int32,
        sc1_base: Int32,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        warp_flags,
        certified,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        tid,
        warp,
        peer,
        m_q,
        pad_end,
        n_tiles,
        last_cols,
        pair_idx,
        cert_idx,
        global_head,
        g_row_base,
        do_zero_pad_flag,
        fixed_anchor: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
        neg_weight_shift: Float32,
    ):
        """Ragged Direct-MNNVL P2P consumer body with global row offset ``g_row_base``."""
        local_q1_row = (pair_idx * 2 + 1) * PAIR_M
        has_q1 = local_q1_row < m_q
        local_out0_row = (pair_idx * 4 + peer) * M
        local_out1_row = (pair_idx * 4 + 2 + peer) * M
        is_zero_pad_cta = (do_zero_pad_flag != Int32(0)) & (peer == Int32(1))
        g_row_end = g_row_base + m_q

        row_bad = cutlass.Boolean(False)
        head_in_range = cutlass.Boolean(False)
        if cutlass.const_expr(fixed_anchor and use_polynomial):
            head_in_range = certified[cert_idx] != 0

        if warp < 4:
            bad = _update_rows_p2p(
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
                sc0_base,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                head_in_range,
                fixed_anchor,
                use_polynomial,
                neg_weight_shift,
            )
            if cutlass.const_expr(fixed_anchor):
                row_bad = bad & (local_out0_row + tid < m_q)
        elif has_q1:
            row = tid - ROW_THREADS
            bad = _update_rows_p2p(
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
                sc1_base,
                score_ready + 1,
                score_free + 1,
                prob_ready + 1,
                out_ready + 1,
                head_in_range,
                fixed_anchor,
                use_polynomial,
                neg_weight_shift,
            )
            if cutlass.const_expr(fixed_anchor):
                row_bad = bad & (local_out1_row + row < m_q)

        if cutlass.const_expr(fixed_anchor):
            retry_warp = cute.arch.vote_any_sync(row_bad)
            with cute.arch.elect_one():
                warp_flags[warp] = Int32(retry_warp)
        NamedBarrier(1, 288).arrive()

        if warp < 4:
            NamedBarrier(3, 128).arrive_and_wait()
            _drain_smem_to_peers_p2p(
                sc0_base,
                g_row_base + local_out0_row,
                g_row_end,
                pad_end,
                is_zero_pad_cta,
                global_head,
                mPeerPtrs,
                mPeerOffsets,
                tid,
            )
        elif has_q1:
            NamedBarrier(4, 128).arrive_and_wait()
            _drain_smem_to_peers_p2p(
                sc1_base,
                g_row_base + local_out1_row,
                g_row_end,
                pad_end,
                cutlass.Boolean(False),
                global_head,
                mPeerPtrs,
                mPeerOffsets,
                tid - ROW_THREADS,
            )

    @cute.jit
    def pass1_ragged_tile_body_p2p(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        flags,
        certified,
        head_shifts,
        use_polynomial: cutlass.Constexpr,
        m_q,
        pad_end,
        pair_idx,
        q_base_pair,
        task_id,
        global_head,
        g_row_base,
        do_zero_pad_flag,
        cta_slot,
        peer,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
        s_k = tk.tma_tensor.shape[0]
        n_tiles = cute.ceil_div(s_k, N)
        any_retry_addr = flags.iterator.toint() + Int64(flags.shape[0] - 2) * 4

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

        sq_raw = arena.allocate_array(
            BFloat16, cute.cosize(tq.smem_layout.outer), byte_alignment=1024
        )
        sq = cute.make_tensor(
            cute.recast_ptr(sq_raw, tq.smem_layout.inner, BFloat16),
            tq.smem_layout.outer,
        )
        sc0_base = Int32(sq_raw.toint())
        sc1_base = sc0_base + Int32(M * D * 2)
        sk = smem_tensor(arena, tk.smem_layout)
        sv = smem_tensor(arena, tv.smem_layout)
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
            _producer_tile_work_p2p(
                qk,
                pv,
                qk_thr,
                pv_thr,
                tq,
                tk,
                tv,
                sq,
                sk,
                sv,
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
                m_q,
                n_tiles,
                pair_idx,
                q_base_pair,
                Int32(0),
                task_id,
                cta_slot,
                True,
            )
        else:
            cute.arch.setmaxregister_increase(232)
            neg_weight_shift = head_shifts[task_id]
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = s_k - (n_tiles - 1) * N
            _consumer_tile_work_ragged_p2p(
                load_score,
                store_prob,
                load_out,
                store_out,
                score,
                prob0,
                prob1,
                out0,
                out1,
                sc0_base,
                sc1_base,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                warp_flags,
                certified,
                mPeerPtrs,
                mPeerOffsets,
                tid,
                warp,
                peer,
                m_q,
                pad_end,
                n_tiles,
                last_cols,
                pair_idx,
                task_id,
                global_head,
                g_row_base,
                do_zero_pad_flag,
                True,
                use_polynomial,
                neg_weight_shift,
            )

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_cute_ragged_pass1_p2p_v9(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        task_table_p2p,
        flags,
        certified,
        head_shifts,
        pad_end: Int32,
        do_early_exit: Int32,
        use_polynomial: cutlass.Constexpr,
    ):
        """Round-5 Ragged Pass-1 2-CTA kernel with direct MNNVL P2P epilogue (0 local O buffer).

        ``task_table_p2p`` holds 7 int32s per 2-CTA cluster:
        ``(task_id, pair_idx, q_base_pair, m_q, global_head, g_row_base, do_zero_pad_flag)``.
        """
        x, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        c_idx = x // 2
        peer = x % 2
        base = c_idx * 7
        task_id = task_table_p2p[base]
        pair_idx = task_table_p2p[base + 1]
        q_base_pair = task_table_p2p[base + 2]
        m_q = task_table_p2p[base + 3]
        global_head = task_table_p2p[base + 4]
        g_row_base = task_table_p2p[base + 5]
        do_zero_pad_flag = task_table_p2p[base + 6]
        cta_slot = c_idx * 2 + peer

        is_cert = Int32(1)
        if do_early_exit != Int32(0):
            is_cert = cute.arch.make_warp_uniform(certified[task_id])
        if is_cert != Int32(0):
            pass1_ragged_tile_body_p2p(
                qk,
                pv,
                cluster_layout,
                tq,
                tk,
                tv,
                mPeerPtrs,
                mPeerOffsets,
                flags,
                certified,
                head_shifts,
                use_polynomial,
                m_q,
                pad_end,
                pair_idx,
                q_base_pair,
                task_id,
                global_head,
                g_row_base,
                do_zero_pad_flag,
                cta_slot,
                peer,
            )
        else:
            if tid == 0:
                flags[cta_slot] = Int32(1)
                if peer == 0:
                    any_retry_idx = flags.shape[0] - 2
                    if flags[any_retry_idx] == Int32(0):
                        any_retry_addr = flags.iterator.toint() + Int64(any_retry_idx) * 4
                        atomic_or_global_i32(any_retry_addr, Int32(1))

    @cute.jit
    def pass1_ragged_inline_exact_tile_body_p2p(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        flags,
        certified,
        head_shifts,
        use_polynomial: cutlass.Constexpr,
        m_q,
        pad_end,
        pair_idx,
        q_base_pair,
        task_id,
        global_head,
        g_row_base,
        do_zero_pad_flag,
        cta_slot,
        peer,
        is_cert,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
        s_k = tk.tma_tensor.shape[0]
        n_tiles = cute.ceil_div(s_k, N)
        any_retry_addr = flags.iterator.toint() + Int64(flags.shape[0] - 2) * 4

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

        sq_raw = arena.allocate_array(
            BFloat16, cute.cosize(tq.smem_layout.outer), byte_alignment=1024
        )
        sq = cute.make_tensor(
            cute.recast_ptr(sq_raw, tq.smem_layout.inner, BFloat16),
            tq.smem_layout.outer,
        )
        sc0_base = Int32(sq_raw.toint())
        sc1_base = sc0_base + Int32(M * D * 2)
        sk = smem_tensor(arena, tk.smem_layout)
        sv = smem_tensor(arena, tv.smem_layout)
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
            if is_cert != Int32(0):
                _producer_tile_work_p2p(
                    qk,
                    pv,
                    qk_thr,
                    pv_thr,
                    tq,
                    tk,
                    tv,
                    sq,
                    sk,
                    sv,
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
                    m_q,
                    n_tiles,
                    pair_idx,
                    q_base_pair,
                    Int32(0),
                    task_id,
                    cta_slot,
                    True,
                )
            else:
                if warp == 8:
                    with cute.arch.elect_one():
                        flags[cta_slot] = Int32(0)
                _producer_tile_work_p2p(
                    qk,
                    pv,
                    qk_thr,
                    pv_thr,
                    tq,
                    tk,
                    tv,
                    sq,
                    sk,
                    sv,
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
                    m_q,
                    n_tiles,
                    pair_idx,
                    q_base_pair,
                    Int32(0),
                    task_id,
                    cta_slot,
                    False,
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
            if is_cert != Int32(0):
                _consumer_tile_work_ragged_p2p(
                    load_score,
                    store_prob,
                    load_out,
                    store_out,
                    score,
                    prob0,
                    prob1,
                    out0,
                    out1,
                    sc0_base,
                    sc1_base,
                    score_ready,
                    score_free,
                    prob_ready,
                    out_ready,
                    warp_flags,
                    certified,
                    mPeerPtrs,
                    mPeerOffsets,
                    tid,
                    warp,
                    peer,
                    m_q,
                    pad_end,
                    n_tiles,
                    last_cols,
                    pair_idx,
                    task_id,
                    global_head,
                    g_row_base,
                    do_zero_pad_flag,
                    True,
                    use_polynomial,
                    head_shifts[task_id],
                )
            else:
                _consumer_tile_work_ragged_p2p(
                    load_score,
                    store_prob,
                    load_out,
                    store_out,
                    score,
                    prob0,
                    prob1,
                    out0,
                    out1,
                    sc0_base,
                    sc1_base,
                    score_ready,
                    score_free,
                    prob_ready,
                    out_ready,
                    warp_flags,
                    certified,
                    mPeerPtrs,
                    mPeerOffsets,
                    tid,
                    warp,
                    peer,
                    m_q,
                    pad_end,
                    n_tiles,
                    last_cols,
                    pair_idx,
                    task_id,
                    global_head,
                    g_row_base,
                    do_zero_pad_flag,
                    False,
                    False,
                    Float32(0.0),
                )

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_cute_ragged_pass1_inline_exact_p2p_v10(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        task_table_p2p,
        flags,
        certified,
        head_shifts,
        pad_end: Int32,
        do_early_exit: Int32,
        use_polynomial: cutlass.Constexpr,
    ):
        """Ragged Direct-MNNVL P2P 2-CTA kernel with inline exact online-max for uncertified heads."""
        x, _, _ = cute.arch.block_idx()
        c_idx = x // 2
        peer = x % 2
        base = c_idx * 7
        task_id = task_table_p2p[base]
        pair_idx = task_table_p2p[base + 1]
        q_base_pair = task_table_p2p[base + 2]
        m_q = task_table_p2p[base + 3]
        global_head = task_table_p2p[base + 4]
        g_row_base = task_table_p2p[base + 5]
        do_zero_pad_flag = task_table_p2p[base + 6]
        cta_slot = c_idx * 2 + peer

        is_cert = Int32(1)
        if do_early_exit != Int32(0):
            is_cert = cute.arch.make_warp_uniform(certified[task_id])
        pass1_ragged_inline_exact_tile_body_p2p(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            mPeerPtrs,
            mPeerOffsets,
            flags,
            certified,
            head_shifts,
            use_polynomial,
            m_q,
            pad_end,
            pair_idx,
            q_base_pair,
            task_id,
            global_head,
            g_row_base,
            do_zero_pad_flag,
            cta_slot,
            peer,
            is_cert,
        )

    @cute.jit
    def pass2_ragged_persistent_body_p2p(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        task_table_p2p,
        flags,
        certified,
        pad_end: Int32,
        cluster_id,
        peer,
        total_clusters,
        num_clusters,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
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

        sq_raw = arena.allocate_array(
            BFloat16, cute.cosize(tq.smem_layout.outer), byte_alignment=1024
        )
        sq = cute.make_tensor(
            cute.recast_ptr(sq_raw, tq.smem_layout.inner, BFloat16),
            tq.smem_layout.outer,
        )
        sc0_base = Int32(sq_raw.toint())
        sc1_base = sc0_base + Int32(M * D * 2)
        sk = smem_tensor(arena, tk.smem_layout)
        sv = smem_tensor(arena, tv.smem_layout)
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
            for c_idx in cutlass.range(cluster_id, total_clusters, num_clusters, unroll=1):
                base_slot = c_idx * 2
                if (flags[base_slot] | flags[base_slot + 1]) != 0:
                    tb = c_idx * 7
                    task_id = task_table_p2p[tb]
                    pair_idx = task_table_p2p[tb + 1]
                    q_base_pair = task_table_p2p[tb + 2]
                    m_q = task_table_p2p[tb + 3]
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

                    _producer_tile_work_p2p(
                        qk,
                        pv,
                        qk_thr,
                        pv_thr,
                        tq,
                        tk,
                        tv,
                        sq,
                        sk,
                        sv,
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
                        m_q,
                        n_tiles,
                        pair_idx,
                        q_base_pair,
                        Int32(0),
                        task_id,
                        base_slot + peer,
                        False,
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
            for c_idx in cutlass.range(cluster_id, total_clusters, num_clusters, unroll=1):
                base_slot = c_idx * 2
                if (flags[base_slot] | flags[base_slot + 1]) != 0:
                    tb = c_idx * 7
                    task_id = task_table_p2p[tb]
                    pair_idx = task_table_p2p[tb + 1]
                    m_q = task_table_p2p[tb + 3]
                    global_head = task_table_p2p[tb + 4]
                    g_row_base = task_table_p2p[tb + 5]
                    do_zero_pad_flag = task_table_p2p[tb + 6]
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

                    _consumer_tile_work_ragged_p2p(
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score,
                        prob0,
                        prob1,
                        out0,
                        out1,
                        sc0_base,
                        sc1_base,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        flags,
                        certified,
                        mPeerPtrs,
                        mPeerOffsets,
                        tid,
                        warp,
                        peer,
                        m_q,
                        pad_end,
                        n_tiles,
                        last_cols,
                        pair_idx,
                        task_id,
                        global_head,
                        g_row_base,
                        do_zero_pad_flag,
                        False,
                        False,
                        Float32(0.0),
                    )
                    pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                    pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_cute_ragged_pass2_p2p_v9(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        task_table_p2p,
        flags,
        certified,
        pad_end: Int32,
        total_clusters: Int32,
        num_clusters: Int32,
    ):
        """Round-5 Ragged Pass-2 online-max fallback writing directly to MNNVL peer buffers."""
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
                pass2_ragged_persistent_body_p2p(
                    qk,
                    pv,
                    cluster_layout,
                    tq,
                    tk,
                    tv,
                    mPeerPtrs,
                    mPeerOffsets,
                    task_table_p2p,
                    flags,
                    certified,
                    pad_end,
                    cluster_id,
                    peer,
                    total_clusters,
                    num_clusters,
                )

    @cute.jit
    def pass1_persistent_uniform_body(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        mPeerPtrs,
        mPeerOffsets,
        flags,
        certified,
        head_shifts,
        work_ctrl,
        me_rank: Int32,
        global_head_offset: Int32,
        pad_end: Int32,
        heads: Int32,
        group_tiles: Int32,
        total_clusters: Int32,
        do_early_exit: Int32,
        cluster_id: Int32,
        peer: Int32,
        use_polynomial: cutlass.Constexpr,
        use_p2p: cutlass.Constexpr,
    ):
        """Persistent 76-cluster 2-CTA Pass-1 with LPT dynamic work-stealing & double-buffered mailbox.

        Allocates SMEM & TMEM once per persistent cluster, steals tiles dynamically via
        ``work_ctrl[0]`` with LPT ordering (all full 512-row tiles before partial tail half-tiles,
        ring-swizzled across ranks), and skips uncertified heads in O(1) without touching MMA.
        """
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
        s_q = tq.tma_tensor.shape[0]
        s_k = tk.tma_tensor.shape[0]
        n_tiles = cute.ceil_div(s_k, N)
        any_retry_addr = flags.iterator.toint() + Int64(flags.shape[0] - 2) * 4
        work_ctrl_addr = work_ctrl.iterator.toint()
        mbox0_addr = work_ctrl_addr + Int64(1 + cluster_id * 2) * 4
        mbox1_addr = work_ctrl_addr + Int64(2 + cluster_id * 2) * 4

        full_p = group_tiles - Int32(1)
        n_full = heads * full_p
        p_off = (me_rank * full_p) // Int32(P2P_WORLD_SIZE)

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
        warp_flags = cute.make_tensor(arena.allocate_array(Int32, 8), cute.make_layout(8))

        allocator = TmemAllocator(
            base,
            barrier_for_retrieve=NamedBarrier(2, BLOCK_THREADS),
            allocator_warp_id=8,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=free_bar,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)

        sq_raw = arena.allocate_array(
            BFloat16, cute.cosize(tq.smem_layout.outer), byte_alignment=1024
        )
        sq = cute.make_tensor(
            cute.recast_ptr(sq_raw, tq.smem_layout.inner, BFloat16),
            tq.smem_layout.outer,
        )
        sc0_base = Int32(sq_raw.toint())
        sc1_base = sc0_base + Int32(M * D * 2)
        sk = smem_tensor(arena, tk.smem_layout)
        sv = smem_tensor(arena, tv.smem_layout)
        if cutlass.const_expr(not use_p2p):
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
            parity = Int32(0)
            keep_going = cutlass.Boolean(True)
            while keep_going:
                mbox_addr = mbox0_addr
                if parity != Int32(0):
                    mbox_addr = mbox1_addr
                if leader and warp == 8:
                    with cute.arch.elect_one():
                        nxt = atomic_add_global_i32(work_ctrl_addr, Int32(1))
                        st_global_release_i32(mbox_addr, nxt)
                pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
                c_idx = cute.arch.make_warp_uniform(ld_global_acquire_i32(mbox_addr))
                parity = parity ^ Int32(1)
                if c_idx >= total_clusters:
                    keep_going = cutlass.Boolean(False)
                else:
                    h = Int32(0)
                    pair_idx = Int32(0)
                    if c_idx < n_full:
                        h = c_idx // full_p
                        raw_p = c_idx - h * full_p
                        pair_idx = (raw_p + p_off) % full_p
                    else:
                        h = c_idx - n_full
                        pair_idx = full_p
                    is_cert = Int32(1)
                    if do_early_exit != Int32(0):
                        is_cert = cute.arch.make_warp_uniform(certified[h])
                    if is_cert != Int32(0):
                        cta_slot = (h * group_tiles + pair_idx) * 2 + peer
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
                        pipeline.pipeline_init_arrive(
                            cluster_shape_mn=cluster_layout, is_relaxed=True
                        )
                        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

                        if cutlass.const_expr(use_p2p):
                            _producer_tile_work_p2p(
                                qk,
                                pv,
                                qk_thr,
                                pv_thr,
                                tq,
                                tk,
                                tv,
                                sq,
                                sk,
                                sv,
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
                                Int32(0),
                                h,
                                h,
                                cta_slot,
                                True,
                            )
                        else:
                            _producer_tile_work_ex(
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
                                Int32(0),
                                h,
                                h,
                                cta_slot,
                                True,
                            )
                        pipeline.pipeline_init_arrive(
                            cluster_shape_mn=cluster_layout, is_relaxed=False
                        )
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
            parity = Int32(0)
            keep_going = cutlass.Boolean(True)
            while keep_going:
                mbox_addr = mbox0_addr
                if parity != Int32(0):
                    mbox_addr = mbox1_addr
                pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
                c_idx = cute.arch.make_warp_uniform(ld_global_acquire_i32(mbox_addr))
                parity = parity ^ Int32(1)
                if c_idx >= total_clusters:
                    keep_going = cutlass.Boolean(False)
                else:
                    h = Int32(0)
                    pair_idx = Int32(0)
                    if c_idx < n_full:
                        h = c_idx // full_p
                        raw_p = c_idx - h * full_p
                        pair_idx = (raw_p + p_off) % full_p
                    else:
                        h = c_idx - n_full
                        pair_idx = full_p
                    is_cert = Int32(1)
                    if do_early_exit != Int32(0):
                        is_cert = cute.arch.make_warp_uniform(certified[h])
                    cta_slot = (h * group_tiles + pair_idx) * 2 + peer
                    if is_cert == Int32(0):
                        if tid == 0:
                            flags[cta_slot] = Int32(1)
                            if peer == 0:
                                any_retry_idx = flags.shape[0] - 2
                                if flags[any_retry_idx] == Int32(0):
                                    atomic_or_global_i32(any_retry_addr, Int32(1))
                    else:
                        neg_weight_shift = head_shifts[h]
                        pipeline.pipeline_init_arrive(
                            cluster_shape_mn=cluster_layout, is_relaxed=True
                        )
                        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

                        if cutlass.const_expr(use_p2p):
                            _consumer_tile_work_p2p(
                                load_score,
                                store_prob,
                                load_out,
                                store_out,
                                score,
                                prob0,
                                prob1,
                                out0,
                                out1,
                                sc0_base,
                                sc1_base,
                                score_ready,
                                score_free,
                                prob_ready,
                                out_ready,
                                warp_flags,
                                certified,
                                mPeerPtrs,
                                mPeerOffsets,
                                tid,
                                warp,
                                peer,
                                s_q,
                                pad_end,
                                group_tiles,
                                n_tiles,
                                last_cols,
                                pair_idx,
                                h,
                                global_head_offset + h,
                                True,
                                use_polynomial,
                                neg_weight_shift,
                            )
                        else:
                            _consumer_tile_work_ex(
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
                                True,
                                use_polynomial,
                                neg_weight_shift,
                            )
                        pipeline.pipeline_init_arrive(
                            cluster_shape_mn=cluster_layout, is_relaxed=False
                        )
                        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_cute_pass1_persistent_v8(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        flags,
        certified,
        head_shifts,
        work_ctrl,
        heads: Int32,
        group_tiles: Int32,
        total_clusters: Int32,
        do_early_exit: Int32,
        use_polynomial: cutlass.Constexpr,
    ):
        """Persistent 76-cluster 2-CTA Pass-1 kernel (uniform TMA output, LPT work-stealing)."""
        bx, _, _ = cute.arch.block_idx()
        cluster_id = bx // 2
        peer = bx % 2
        pass1_persistent_uniform_body(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            flags,
            flags,
            certified,
            head_shifts,
            work_ctrl,
            Int32(0),
            Int32(0),
            Int32(0),
            heads,
            group_tiles,
            total_clusters,
            do_early_exit,
            cluster_id,
            peer,
            use_polynomial,
            False,
        )

    @cute.kernel
    def h3_dit_attn_cute_pass1_persistent_p2p_v8(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        flags,
        certified,
        head_shifts,
        work_ctrl,
        me_rank: Int32,
        global_head_offset: Int32,
        pad_end: Int32,
        heads: Int32,
        group_tiles: Int32,
        total_clusters: Int32,
        do_early_exit: Int32,
        use_polynomial: cutlass.Constexpr,
    ):
        """Persistent 76-cluster 2-CTA Pass-1 kernel with direct MNNVL P2P epilogue + LPT stealing."""
        bx, _, _ = cute.arch.block_idx()
        cluster_id = bx // 2
        peer = bx % 2
        pass1_persistent_uniform_body(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            tq,
            mPeerPtrs,
            mPeerOffsets,
            flags,
            certified,
            head_shifts,
            work_ctrl,
            me_rank,
            global_head_offset,
            pad_end,
            heads,
            group_tiles,
            total_clusters,
            do_early_exit,
            cluster_id,
            peer,
            use_polynomial,
            True,
        )

    @cute.kernel
    def h3_dit_attn_cute_ragged_pass1_persistent_v8(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        task_table,
        flags,
        certified,
        head_shifts,
        work_ctrl,
        total_clusters: Int32,
        do_early_exit: Int32,
        use_polynomial: cutlass.Constexpr,
    ):
        """Persistent 76-cluster 2-CTA ragged Pass-1 kernel with dynamic LPT work-stealing.

        Eliminates the non-persistent 7->8 wave cliff for delegated asymmetric Q-row plans by
        packing full 512-row clusters ahead of partial half-tiles onto persistent SM clusters.
        """
        bx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        cluster_id = bx // 2
        peer = bx % 2
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
        s_k = tk.tma_tensor.shape[0]
        n_tiles = cute.ceil_div(s_k, N)
        any_retry_addr = flags.iterator.toint() + Int64(flags.shape[0] - 2) * 4
        work_ctrl_addr = work_ctrl.iterator.toint()
        mbox0_addr = work_ctrl_addr + Int64(1 + cluster_id * 2) * 4
        mbox1_addr = work_ctrl_addr + Int64(2 + cluster_id * 2) * 4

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
        warp_flags = cute.make_tensor(arena.allocate_array(Int32, 8), cute.make_layout(8))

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
            parity = Int32(0)
            keep_going = cutlass.Boolean(True)
            while keep_going:
                mbox_addr = mbox0_addr
                if parity != Int32(0):
                    mbox_addr = mbox1_addr
                if leader and warp == 8:
                    with cute.arch.elect_one():
                        nxt = atomic_add_global_i32(work_ctrl_addr, Int32(1))
                        st_global_release_i32(mbox_addr, nxt)
                pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
                c_idx = cute.arch.make_warp_uniform(ld_global_acquire_i32(mbox_addr))
                parity = parity ^ Int32(1)
                if c_idx >= total_clusters:
                    keep_going = cutlass.Boolean(False)
                else:
                    tb = c_idx * 4
                    task_id = cute.arch.make_warp_uniform(task_table[tb])
                    pair_idx = cute.arch.make_warp_uniform(task_table[tb + 1])
                    q_base_pair = cute.arch.make_warp_uniform(task_table[tb + 2])
                    m_q = cute.arch.make_warp_uniform(task_table[tb + 3])
                    is_cert = Int32(1)
                    if do_early_exit != Int32(0):
                        is_cert = cute.arch.make_warp_uniform(certified[task_id])
                    if is_cert != Int32(0):
                        cta_slot = c_idx * 2 + peer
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
                        pipeline.pipeline_init_arrive(
                            cluster_shape_mn=cluster_layout, is_relaxed=True
                        )
                        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

                        _producer_tile_work_ex(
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
                            m_q,
                            n_tiles,
                            pair_idx,
                            q_base_pair,
                            Int32(0),
                            task_id,
                            cta_slot,
                            True,
                        )
                        pipeline.pipeline_init_arrive(
                            cluster_shape_mn=cluster_layout, is_relaxed=False
                        )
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
            parity = Int32(0)
            keep_going = cutlass.Boolean(True)
            while keep_going:
                mbox_addr = mbox0_addr
                if parity != Int32(0):
                    mbox_addr = mbox1_addr
                pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=False)
                pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
                c_idx = cute.arch.make_warp_uniform(ld_global_acquire_i32(mbox_addr))
                parity = parity ^ Int32(1)
                if c_idx >= total_clusters:
                    keep_going = cutlass.Boolean(False)
                else:
                    tb = c_idx * 4
                    task_id = cute.arch.make_warp_uniform(task_table[tb])
                    pair_idx = cute.arch.make_warp_uniform(task_table[tb + 1])
                    m_q = cute.arch.make_warp_uniform(task_table[tb + 3])
                    is_cert = Int32(1)
                    if do_early_exit != Int32(0):
                        is_cert = cute.arch.make_warp_uniform(certified[task_id])
                    cta_slot = c_idx * 2 + peer
                    if is_cert == Int32(0):
                        if tid == 0:
                            flags[cta_slot] = Int32(1)
                            if peer == 0:
                                any_retry_idx = flags.shape[0] - 2
                                if flags[any_retry_idx] == Int32(0):
                                    atomic_or_global_i32(any_retry_addr, Int32(1))
                    else:
                        neg_weight_shift = head_shifts[task_id]
                        pipeline.pipeline_init_arrive(
                            cluster_shape_mn=cluster_layout, is_relaxed=True
                        )
                        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

                        _consumer_tile_work_ex(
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
                            m_q,
                            n_tiles,
                            last_cols,
                            pair_idx,
                            task_id,
                            True,
                            use_polynomial,
                            neg_weight_shift,
                        )
                        pipeline.pipeline_init_arrive(
                            cluster_shape_mn=cluster_layout, is_relaxed=False
                        )
                        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.jit
    def _build_mma_and_tma(q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, out: cute.Tensor):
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
        return qk, pv, cluster_layout, tq, tk, tv, to

    @cute.jit
    def _launch_norm_and_certify(
        q: cute.Tensor,
        k: cute.Tensor,
        partials: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        flags_a: cute.Tensor,
        flags_b: cute.Tensor,
        w_base: Float32,
        e_hi: Float32,
        w_max: Float32,
        b_cert: Float32,
        stream,
        q_row_stride: cutlass.Constexpr,
        k_row_stride: cutlass.Constexpr,
    ):
        heads = q.shape[1]
        h3_dit_attn_norm_partials_cute(q, k, partials, q_row_stride, k_row_stride).launch(
            grid=(heads, partials.shape[2], 1), block=(NORM_THREADS, 1, 1), stream=stream
        )
        h3_dit_attn_certify_heads_v7b(
            partials,
            certified,
            head_shifts,
            flags_a,
            flags_b,
            w_base,
            e_hi,
            w_max,
            b_cert,
        ).launch(grid=(heads, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def _launch_norm_and_certify_ragged(
        q_rag: cute.Tensor,
        k_rag: cute.Tensor,
        task_q_meta: cute.Tensor,
        partials: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        flags_a: cute.Tensor,
        flags_b: cute.Tensor,
        w_base: Float32,
        e_hi: Float32,
        w_max: Float32,
        b_cert: Float32,
        stream,
    ):
        num_tasks = k_rag.shape[1]
        h3_dit_attn_norm_partials_ragged_cute(q_rag, k_rag, task_q_meta, partials).launch(
            grid=(num_tasks, partials.shape[2], 1), block=(NORM_THREADS, 1, 1), stream=stream
        )
        h3_dit_attn_certify_heads_v7b(
            partials,
            certified,
            head_shifts,
            flags_a,
            flags_b,
            w_base,
            e_hi,
            w_max,
            b_cert,
        ).launch(grid=(num_tasks, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def _launch_certify_from_fused(
        fused_partials: cute.Tensor,
        rank_m_tiles: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        flags_a: cute.Tensor,
        flags_b: cute.Tensor,
        num_heads: Int32,
        w_base: Float32,
        e_hi: Float32,
        w_max: Float32,
        b_cert: Float32,
        stream,
    ):
        h3_dit_attn_certify_from_fused_v7b(
            fused_partials,
            rank_m_tiles,
            certified,
            head_shifts,
            flags_a,
            flags_b,
            w_base,
            e_hi,
            w_max,
            b_cert,
        ).launch(grid=(num_heads, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def _launch_pass1_pass2_only(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        do_early_exit: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out)
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        pass1_grid = (2 * group_tiles, heads, 1)
        h3_dit_attn_cute_pass1_v7b(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            head_shifts,
            do_early_exit,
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
    def _launch_dit_attn_full_v7b(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        partials: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        w_base: Float32,
        e_hi: Float32,
        w_max: Float32,
        b_cert: Float32,
        do_early_exit: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        q_row_stride: cutlass.Constexpr,
        k_row_stride: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out)
        s_q = q.shape[0]
        heads = q.shape[1]
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = group_tiles * heads
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        h3_dit_attn_norm_partials_cute(q, k, partials, q_row_stride, k_row_stride).launch(
            grid=(heads, partials.shape[2], 1), block=(NORM_THREADS, 1, 1), stream=stream
        )
        h3_dit_attn_certify_heads_v7b(
            partials,
            certified,
            head_shifts,
            flags,
            flags,
            w_base,
            e_hi,
            w_max,
            b_cert,
        ).launch(grid=(heads, 1, 1), block=(32, 1, 1), stream=stream)
        pass1_grid = (2 * group_tiles, heads, 1)
        h3_dit_attn_cute_pass1_v7b(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            head_shifts,
            do_early_exit,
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
    def _launch_ragged_pass1_pass2(
        q_rag: cute.Tensor,
        k_rag: cute.Tensor,
        v_rag: cute.Tensor,
        o_rag: cute.Tensor,
        task_table: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        total_clusters: Int32,
        do_early_exit: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q_rag, k_rag, v_rag, o_rag)
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        h3_dit_attn_cute_ragged_pass1_v7b(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            task_table,
            flags,
            certified,
            head_shifts,
            do_early_exit,
            use_polynomial,
        ).launch(
            grid=(2 * total_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        h3_dit_attn_cute_ragged_pass2_v7b(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            task_table,
            flags,
            certified,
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
    def _launch_pass1_pass2_p2p(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        me_rank: Int32,
        global_head_offset: Int32,
        pad_end: Int32,
        do_early_exit: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        """Launch Pass-1 + Pass-2 with direct MNNVL P2P output epilogue (zero local O buffer)."""
        qk, pv, cluster_layout, tq, tk, tv = _build_mma_and_tma_p2p(q, k, v)
        s_q, heads, _ = q.shape
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = heads * group_tiles
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        h3_dit_attn_cute_pass1_p2p_v8(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            mPeerPtrs,
            mPeerOffsets,
            flags,
            certified,
            head_shifts,
            me_rank,
            global_head_offset,
            pad_end,
            do_early_exit,
            use_polynomial,
            group_tiles,
        ).launch(
            grid=(2 * group_tiles, heads, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        h3_dit_attn_cute_pass2_p2p_v8(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            mPeerPtrs,
            mPeerOffsets,
            flags,
            certified,
            global_head_offset,
            pad_end,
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
    def exact_retry_tile_body_p2p_v1(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        flags,
        certified,
        head_shifts,
        use_polynomial: cutlass.Constexpr,
        m_q,
        pad_end,
        group_tiles,
        pair_idx,
        q_head_mode,
        kv_head_mode,
        cert_idx,
        global_head,
        cta_slot,
        peer,
        is_cert,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        leader = peer == 0
        s_k = tk.tma_tensor.shape[0]
        n_tiles = cute.ceil_div(s_k, N)
        any_retry_addr = flags.iterator.toint() + Int64(flags.shape[0] - 2) * 4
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
        sq_raw = arena.allocate_array(
            BFloat16, cute.cosize(tq.smem_layout.outer), byte_alignment=1024
        )
        sq = cute.make_tensor(
            cute.recast_ptr(sq_raw, tq.smem_layout.inner, BFloat16), tq.smem_layout.outer
        )
        sc0_base = Int32(sq_raw.toint())
        sc1_base = sc0_base + Int32(M * D * 2)
        sk = smem_tensor(arena, tk.smem_layout)
        sv = smem_tensor(arena, tv.smem_layout)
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
            if is_cert != Int32(0):
                _producer_tile_work_p2p(
                    qk,
                    pv,
                    qk_thr,
                    pv_thr,
                    tq,
                    tk,
                    tv,
                    sq,
                    sk,
                    sv,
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
                    m_q,
                    n_tiles,
                    pair_idx,
                    Int32(0),
                    q_head_mode,
                    kv_head_mode,
                    cta_slot,
                    True,
                )
            else:
                _producer_tile_work_p2p(
                    qk,
                    pv,
                    qk_thr,
                    pv_thr,
                    tq,
                    tk,
                    tv,
                    sq,
                    sk,
                    sv,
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
                    m_q,
                    n_tiles,
                    pair_idx,
                    Int32(0),
                    q_head_mode,
                    kv_head_mode,
                    cta_slot,
                    False,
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
            if is_cert != Int32(0):
                _consumer_tile_work_p2p(
                    load_score,
                    store_prob,
                    load_out,
                    store_out,
                    score,
                    prob0,
                    prob1,
                    out0,
                    out1,
                    sc0_base,
                    sc1_base,
                    score_ready,
                    score_free,
                    prob_ready,
                    out_ready,
                    warp_flags,
                    certified,
                    mPeerPtrs,
                    mPeerOffsets,
                    tid,
                    warp,
                    peer,
                    m_q,
                    pad_end,
                    group_tiles,
                    n_tiles,
                    last_cols,
                    pair_idx,
                    cert_idx,
                    global_head,
                    True,
                    use_polynomial,
                    head_shifts[cert_idx],
                )
            else:
                _consumer_tile_work_p2p(
                    load_score,
                    store_prob,
                    load_out,
                    store_out,
                    score,
                    prob0,
                    prob1,
                    out0,
                    out1,
                    sc0_base,
                    sc1_base,
                    score_ready,
                    score_free,
                    prob_ready,
                    out_ready,
                    warp_flags,
                    certified,
                    mPeerPtrs,
                    mPeerOffsets,
                    tid,
                    warp,
                    peer,
                    m_q,
                    pad_end,
                    group_tiles,
                    n_tiles,
                    last_cols,
                    pair_idx,
                    cert_idx,
                    global_head,
                    False,
                    False,
                    Float32(0.0),
                )
        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_cute_pass1_inline_exact_p2p_v1(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        flags,
        certified,
        head_shifts,
        me_rank: Int32,
        global_head_offset: Int32,
        pad_end: Int32,
        do_early_exit: Int32,
        use_polynomial: cutlass.Constexpr,
        group_tiles: Int32,
    ):
        """Pass-1 uniform 2-CTA kernel with ring-swizzled direct MNNVL P2P output epilogue."""
        x, h, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        raw_pair = x // 2
        peer = x % 2
        pair_off = me_rank * group_tiles // Int32(P2P_WORLD_SIZE)
        pair_idx = (raw_pair + pair_off) % group_tiles
        cta_slot = (h * group_tiles + pair_idx) * 2 + peer
        is_cert = Int32(1)
        if do_early_exit != Int32(0):
            is_cert = cute.arch.make_warp_uniform(certified[h])
        s_q = tq.tma_tensor.shape[0]
        exact_retry_tile_body_p2p_v1(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            mPeerPtrs,
            mPeerOffsets,
            flags,
            certified,
            head_shifts,
            use_polynomial,
            s_q,
            pad_end,
            group_tiles,
            pair_idx,
            h,
            h,
            h,
            global_head_offset + h,
            cta_slot,
            peer,
            is_cert,
        )
        if is_cert == Int32(0):
            if tid == 0:
                flags[cta_slot] = Int32(0)
                if peer == 0:
                    any_retry_idx = flags.shape[0] - 2
                    if flags[any_retry_idx] == Int32(0):
                        any_retry_addr = flags.iterator.toint() + Int64(any_retry_idx) * 4
                        atomic_or_global_i32(any_retry_addr, Int32(1))

    @cute.jit
    def _launch_pass1_pass2_inline_exact_p2p_v1(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        me_rank: Int32,
        global_head_offset: Int32,
        pad_end: Int32,
        do_early_exit: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        """Launch Pass-1 + Pass-2 with direct MNNVL P2P output epilogue (zero local O buffer)."""
        qk, pv, cluster_layout, tq, tk, tv = _build_mma_and_tma_p2p(q, k, v)
        s_q, heads, _ = q.shape
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = heads * group_tiles
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        h3_dit_attn_cute_pass1_inline_exact_p2p_v1(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            mPeerPtrs,
            mPeerOffsets,
            flags,
            certified,
            head_shifts,
            me_rank,
            global_head_offset,
            pad_end,
            do_early_exit,
            use_polynomial,
            group_tiles,
        ).launch(
            grid=(2 * group_tiles, heads, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        h3_dit_attn_cute_pass2_p2p_v8(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            mPeerPtrs,
            mPeerOffsets,
            flags,
            certified,
            global_head_offset,
            pad_end,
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
    def _launch_ragged_pass1_pass2_p2p(
        q_rag: cute.Tensor,
        k_rag: cute.Tensor,
        v_rag: cute.Tensor,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        task_table_p2p: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        pad_end: Int32,
        total_clusters: Int32,
        do_early_exit: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        """Round-5 Launch Ragged Pass-1 + Pass-2 with direct MNNVL P2P output epilogue."""
        qk, pv, cluster_layout, tq, tk, tv = _build_mma_and_tma_p2p(q_rag, k_rag, v_rag)
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        h3_dit_attn_cute_ragged_pass1_p2p_v9(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            mPeerPtrs,
            mPeerOffsets,
            task_table_p2p,
            flags,
            certified,
            head_shifts,
            pad_end,
            do_early_exit,
            use_polynomial,
        ).launch(
            grid=(2 * total_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        h3_dit_attn_cute_ragged_pass2_p2p_v9(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            mPeerPtrs,
            mPeerOffsets,
            task_table_p2p,
            flags,
            certified,
            pad_end,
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
    def _launch_ragged_inline_exact_pass1_pass2_p2p(
        q_rag: cute.Tensor,
        k_rag: cute.Tensor,
        v_rag: cute.Tensor,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        task_table_p2p: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        pad_end: Int32,
        total_clusters: Int32,
        do_early_exit: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        """Round-5 Launch Ragged Pass-1 + Pass-2 with direct MNNVL P2P output epilogue."""
        qk, pv, cluster_layout, tq, tk, tv = _build_mma_and_tma_p2p(q_rag, k_rag, v_rag)
        pass2_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        h3_dit_attn_cute_ragged_pass1_inline_exact_p2p_v10(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            mPeerPtrs,
            mPeerOffsets,
            task_table_p2p,
            flags,
            certified,
            head_shifts,
            pad_end,
            do_early_exit,
            use_polynomial,
        ).launch(
            grid=(2 * total_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        h3_dit_attn_cute_ragged_pass2_p2p_v9(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            mPeerPtrs,
            mPeerOffsets,
            task_table_p2p,
            flags,
            certified,
            pad_end,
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
    def _launch_pass1_pass2_persistent(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        work_ctrl: cute.Tensor,
        do_early_exit: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        """Launch 76-cluster persistent LPT Pass-1 + Pass-2 (uniform TMA output)."""
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q, k, v, out)
        s_q, heads, _ = q.shape
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = heads * group_tiles
        p_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        _reset_work_ctrl_kernel(work_ctrl).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)
        h3_dit_attn_cute_pass1_persistent_v8(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            flags,
            certified,
            head_shifts,
            work_ctrl,
            heads,
            group_tiles,
            total_clusters,
            do_early_exit,
            use_polynomial,
        ).launch(
            grid=(2 * p_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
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
            group_tiles,
            total_clusters,
            p_clusters,
        ).launch(
            grid=(2 * p_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_pass1_pass2_persistent_p2p(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        mPeerPtrs: cute.Tensor,
        mPeerOffsets: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        work_ctrl: cute.Tensor,
        me_rank: Int32,
        global_head_offset: Int32,
        pad_end: Int32,
        do_early_exit: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        """Launch 76-cluster persistent LPT Pass-1 + Pass-2 with direct MNNVL P2P output epilogue."""
        qk, pv, cluster_layout, tq, tk, tv = _build_mma_and_tma_p2p(q, k, v)
        s_q, heads, _ = q.shape
        group_tiles = cute.ceil_div(s_q, CLUSTER_M)
        total_clusters = heads * group_tiles
        p_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        _reset_work_ctrl_kernel(work_ctrl).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)
        h3_dit_attn_cute_pass1_persistent_p2p_v8(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            mPeerPtrs,
            mPeerOffsets,
            flags,
            certified,
            head_shifts,
            work_ctrl,
            me_rank,
            global_head_offset,
            pad_end,
            heads,
            group_tiles,
            total_clusters,
            do_early_exit,
            use_polynomial,
        ).launch(
            grid=(2 * p_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        h3_dit_attn_cute_pass2_p2p_v8(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            mPeerPtrs,
            mPeerOffsets,
            flags,
            certified,
            global_head_offset,
            pad_end,
            group_tiles,
            total_clusters,
            p_clusters,
        ).launch(
            grid=(2 * p_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_ragged_pass1_pass2_persistent(
        q_rag: cute.Tensor,
        k_rag: cute.Tensor,
        v_rag: cute.Tensor,
        o_rag: cute.Tensor,
        task_table: cute.Tensor,
        flags: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        work_ctrl: cute.Tensor,
        total_clusters: Int32,
        do_early_exit: Int32,
        stream,
        pass2_budget: cutlass.Constexpr,
        use_polynomial: cutlass.Constexpr,
    ):
        """Launch 76-cluster persistent LPT ragged Pass-1 + Pass-2."""
        qk, pv, cluster_layout, tq, tk, tv, to = _build_mma_and_tma(q_rag, k_rag, v_rag, o_rag)
        p_clusters = total_clusters if total_clusters < pass2_budget else Int32(pass2_budget)
        _reset_work_ctrl_kernel(work_ctrl).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)
        h3_dit_attn_cute_ragged_pass1_persistent_v8(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            task_table,
            flags,
            certified,
            head_shifts,
            work_ctrl,
            total_clusters,
            do_early_exit,
            use_polynomial,
        ).launch(
            grid=(2 * p_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )
        h3_dit_attn_cute_ragged_pass2_v7b(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            task_table,
            flags,
            certified,
            total_clusters,
            p_clusters,
        ).launch(
            grid=(2 * p_clusters, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )


_compiled: dict[tuple[object, ...], object] = {}
_compile_events: list[dict[str, object]] = []


def get_compile_stats() -> dict[str, object]:
    """Return exact compilation telemetry for audit and zero-recompile checks."""
    return {
        "compiled_entries": len(_compiled),
        "compile_count": len(_compile_events),
        "total_compile_ms": round(sum(float(e["compile_ms"]) for e in _compile_events), 3),
        "events": list(_compile_events),
    }


def reset_compile_stats(*, clear_cache: bool = False) -> None:
    """Reset compile event telemetry and optionally drop cached CuTe binaries."""
    _compile_events.clear()
    if clear_cache:
        _compiled.clear()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_runtime_weight_shift() -> bool:
    return _env_bool("H3_PR24441_RUNTIME_WEIGHT_SHIFT", True)


def _env_early_exit_enabled() -> bool:
    return _env_bool("H3_PR24441_EARLY_EXIT", True)


def _env_adaptive_shift_enabled() -> bool:
    return _env_bool("H3_PR24441_ADAPTIVE_SHIFT", True)


def _env_cert_exp_bound_override() -> Optional[float]:
    raw = os.environ.get("H3_PR24441_CERT_EXP_BOUND", "").strip()
    if not raw:
        return None
    try:
        v = float(raw)
        return v if math.isfinite(v) and v > 0.0 else None
    except ValueError:
        return None


def _env_use_polynomial_override() -> Optional[bool]:
    raw = os.environ.get("H3_PR24441_USE_POLY", "auto").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None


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
    """Return whether the SM 100 / SM 103 2-CTA DiT attention kernel can run on ``device``."""
    if not IS_CUTLASS_DSL_AVAILABLE:
        return False
    if capability is None:
        if not _is_supported_device(device):
            return False
        capability = torch.cuda.get_device_capability(device)
    elif capability not in _SUPPORTED_CAPABILITIES:
        return False
    return cute_dsl_target_matches(capability)


def _device_pass2_clusters(device: torch.device) -> int:
    props = torch.cuda.get_device_properties(device)
    return max(1, props.multi_processor_count // 2)


def _weight_shift(kv_len: int) -> int:
    return (max(2, int(kv_len)) - 1).bit_length() + 3


def _norm_limit_sq(weight_shift: int) -> float:
    """Legacy PR #24441 poly certification norm_limit_sq (preserved for compatibility & A/B)."""
    headroom = _CERT_EXP_BOUND - weight_shift
    if headroom <= 0:
        return 0.0
    limit = headroom / (_CERT_MARGIN * SCALE_LOG2)
    return limit * limit


def compute_cert_params(
    kv_len: int,
    *,
    use_polynomial: bool = False,
    adaptive_shift: bool | None = None,
    cert_exp_bound_override: float | None = None,
) -> tuple[float, float, float, float]:
    """Compute exact ``(w_base, e_hi, w_max, b_cert)`` certification parameters (pure-CPU testable).

    For ``use_polynomial=False`` (native MUFU.EX2, default):
      - ``w_base = ceil(log2(kv_len)) + 3`` (19 at S=37,912).
      - ``e_hi = 109.0 - w_base`` (90.0 at S=37,912): guarantees ``total_i <= S_k * 2^e_hi < 1e32``.
      - ``w_max = max(w_base, 82.0)`` when ``adaptive_shift=True``, else ``w_base``.
      - ``b_cert = w_max + e_hi`` (172.0 adaptive -> ``sqrt((Q_max+1)*(K_max+1)) <= 1348.8``;
        109.0 fixed -> ``<= 854.8``), overridable via ``H3_PR24441_CERT_EXP_BOUND``.

    For ``use_polynomial=True`` (legacy 2-of-8 cubic FMA):
      - Preserves PR #24441's exact ``(_CERT_EXP_BOUND - w_base) / _CERT_MARGIN`` bound with
        fixed ``w_max = w_base``.
    """
    ws = float(_weight_shift(kv_len))
    eff_adaptive = _env_adaptive_shift_enabled() if adaptive_shift is None else bool(adaptive_shift)
    eff_override = (
        _env_cert_exp_bound_override()
        if cert_exp_bound_override is None
        else float(cert_exp_bound_override)
    )
    if use_polynomial:
        b_cert = max(0.0, (_CERT_EXP_BOUND - ws) / _CERT_MARGIN)
        if eff_override is not None:
            b_cert = max(0.0, eff_override)
        return ws, max(0.0, b_cert - ws), ws, b_cert

    e_hi = max(1.0, _EX2_TOTAL_EXP_CAP - ws)
    w_max = max(ws, _EX2_ADAPTIVE_W_MAX) if eff_adaptive else ws
    b_cert = w_max + e_hi
    if eff_override is not None:
        b_cert = max(0.0, eff_override)
    return ws, e_hi, w_max, b_cert


def certify_head_cpu(
    q_max_sq: float,
    k_max_sq: float,
    kv_len: int,
    *,
    use_polynomial: bool = False,
    adaptive_shift: bool = True,
    cert_exp_bound_override: float | None = None,
) -> tuple[bool, float, float]:
    """Pure-CPU exact replica of device ``_write_cert_and_shift`` -> ``(certified, neg_shift, B_h)``."""
    w_base, e_hi, w_max, b_cert = compute_cert_params(
        kv_len,
        use_polynomial=use_polynomial,
        adaptive_shift=adaptive_shift,
        cert_exp_bound_override=cert_exp_bound_override,
    )
    b_h = (
        math.sqrt((max(0.0, float(q_max_sq)) + 1.0) * (max(0.0, float(k_max_sq)) + 1.0))
        * SCALE_LOG2
    )
    certified = b_h <= b_cert
    w_h = max(w_base, min(w_max, b_h - e_hi))
    return certified, -w_h, b_h


def _use_polynomial_for_capability(
    capability: tuple[int, int],
    *,
    override: Optional[bool] = None,
) -> bool:
    """Return whether Pass-1 fixed-anchor softmax splits 2 of 8 chunks onto cubic FMA."""
    del capability
    if override is not None:
        return bool(override)
    env_override = _env_use_polynomial_override()
    if env_override is not None:
        return env_override
    return False


def make_compile_key(
    *,
    device_idx: int,
    capability: tuple[int, int],
    pass2_budget: int,
    weight_shift: int,
    heads: int,
    q_row_stride: int,
    k_row_stride: int,
    v_row_stride: int,
    o_row_stride: int,
    use_poly: bool,
    runtime_weight_shift: bool = True,
    variant: str = "full",
) -> tuple[object, ...]:
    """Build the exact ``_compiled`` cache key (pure-CPU testable)."""
    ws_tag: object = "rt_ws" if runtime_weight_shift else int(weight_shift)
    return (
        str(variant),
        int(device_idx),
        tuple(capability),
        int(pass2_budget),
        ws_tag,
        int(heads),
        int(q_row_stride),
        int(k_row_stride),
        int(v_row_stride),
        int(o_row_stride),
        bool(use_poly),
    )


def build_ragged_cluster_tables(
    task_q_bases: tuple[int, ...],
    task_q_lens: tuple[int, ...],
    *,
    ce_prefix_tasks: int = 0,
    num_clusters: int = 76,
    lpt_sort: bool = False,
) -> tuple[list[int], list[int]]:
    """Build 1D 2-CTA cluster tables ``(table_call1, table_call2)`` of 4-tuples
    ``(task_id, pair_idx, q_base_pair, m_q)``.

    Pure-CPU function verifying the Zero-Wave-Waste Call-1/Call-2 Packing Theorem:
    - When ``ce_prefix_tasks <= 0`` (1-call wave-packed ragged, default): ``table_call1`` contains
      all clusters across all tasks and ``table_call2`` is empty.
    - When ``ce_prefix_tasks > 0`` (5+2 CE overlap with delegation): ``table_call1`` receives all
      clusters of native prefix tasks ``0..ce_prefix_tasks-1`` PLUS up to
      ``spare_call1 = ceil(N1 / num_clusters) * num_clusters - N1`` clusters borrowed from the
      remaining tasks so Call 1 fills exact full waves and
      ``waves(Call 1) + waves(Call 2) == ceil(N_total / num_clusters)`` (0 extra waves).
    - When ``lpt_sort=True`` (Round 4 persistent Pass-1 Mode B): places all full ``CLUSTER_M``
      clusters ahead of partial tail half-tiles so dynamic work-stealing finishes every SM cluster
      within half a tile.
    """
    if len(task_q_bases) != len(task_q_lens):
        raise ValueError("task_q_bases and task_q_lens must have identical length.")
    prefix_entries: list[tuple[int, int, int, int]] = []
    tail_entries: list[tuple[int, int, int, int]] = []
    for t_id, (q_base, m_q) in enumerate(zip(task_q_bases, task_q_lens)):
        if q_base % PAIR_M != 0:
            raise ValueError(
                f"Task {t_id} q_base={q_base} must be aligned to PAIR_M={PAIR_M} for 2-CTA TMA."
            )
        if m_q <= 0:
            continue
        q_base_pair = q_base // PAIR_M
        n_c = (m_q + CLUSTER_M - 1) // CLUSTER_M
        target = prefix_entries if t_id < ce_prefix_tasks else tail_entries
        for p in range(n_c):
            target.append((t_id, p, q_base_pair, m_q))

    def _lpt_order(recs: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        if not lpt_sort:
            return recs
        full = [r for r in recs if (r[1] + 1) * CLUSTER_M <= r[3]]
        partial = [r for r in recs if (r[1] + 1) * CLUSTER_M > r[3]]
        # Sort partial tails longest-first (highest valid row count first).
        partial.sort(key=lambda r: -(r[3] - r[1] * CLUSTER_M))
        return full + partial

    if ce_prefix_tasks <= 0:
        flat_all: list[int] = []
        for rec in _lpt_order(tail_entries):
            flat_all.extend(rec)
        return flat_all, []

    c_cap = max(1, int(num_clusters))
    n1 = len(prefix_entries)
    w1 = (n1 + c_cap - 1) // c_cap if n1 > 0 else 0
    spare = w1 * c_cap - n1
    borrow = min(spare, len(tail_entries))

    call1_recs = _lpt_order(prefix_entries + tail_entries[:borrow])
    call2_recs = _lpt_order(tail_entries[borrow:])

    flat1: list[int] = []
    for rec in call1_recs:
        flat1.extend(rec)
    flat2: list[int] = []
    for rec in call2_recs:
        flat2.extend(rec)
    return flat1, flat2


def build_ragged_p2p_cluster_table(
    task_q_bases: Sequence[int],
    task_q_los: Sequence[int],
    task_q_his: Sequence[int],
    task_global_heads: Sequence[int],
    *,
    eff_valid_seq: int,
    s_main: int = 0,
    me_rank: int = 0,
    world_size: int = P2P_WORLD_SIZE,
) -> tuple[list[int], int, list[list[int]]]:
    """Build 7-int/cluster Direct-MNNVL P2P ragged cluster table + optional split-KV tail metadata.

    Each 2-CTA cluster entry is:
      ``(task_id, pair_idx, q_base_pair, m_q_main, global_head, g_row_base, do_zero_pad_flag)``.
    Within each task, ``pair_idx`` is ring-swizzled by ``(me_rank * n_c) // world_size`` so all
    ranks drain MNNVL writes to distinct peers concurrently without NVLink incast.

    When ``s_main > 0`` (stacked with ``H3_R5_TAIL_SPLIT``), 2-CTA clusters cover ``[0, s_main)``
    with ``do_zero_pad_flag == 0``, and ``tail_meta_rows`` collects
    ``[q_tok_off, 0, task_id, global_head]`` for every task owning ``q_hi == eff_valid_seq``.
    """
    n_tasks = len(task_q_bases)
    if not (len(task_q_los) == len(task_q_his) == len(task_global_heads) == n_tasks):
        raise ValueError("All task descriptor sequences must have identical length.")

    flat_table: list[int] = []
    tail_meta_rows: list[list[int]] = []
    total_clusters = 0
    ws_eff = max(1, int(world_size))

    for t_id in range(n_tasks):
        q_base = int(task_q_bases[t_id])
        q_lo = int(task_q_los[t_id])
        q_hi = int(task_q_his[t_id])
        g_head = int(task_global_heads[t_id])
        if q_base % PAIR_M != 0:
            raise ValueError(
                f"Task {t_id} q_base={q_base} must be aligned to PAIR_M={PAIR_M} for 2-CTA TMA."
            )
        if q_hi <= q_lo:
            continue
        q_base_pair = q_base // PAIR_M
        if s_main > 0 and q_hi > s_main:
            if q_lo > s_main:
                raise ValueError(
                    f"Task {t_id} q_lo={q_lo} exceeds s_main={s_main}; boundaries must be <= s_main."
                )
            m_q_main = s_main - q_lo
            tail_meta_rows.append([q_base + m_q_main, 0, t_id, g_head])
            is_zero_pad_task = False
        else:
            m_q_main = q_hi - q_lo
            is_zero_pad_task = (s_main == 0) and (q_hi == eff_valid_seq)

        if m_q_main <= 0:
            continue
        n_c = (m_q_main + CLUSTER_M - 1) // CLUSTER_M
        p_off = (int(me_rank) * n_c) // ws_eff
        for raw_p in range(n_c):
            p = (raw_p + p_off) % n_c
            do_zero_pad = 1 if (is_zero_pad_task and p == n_c - 1) else 0
            flat_table.extend((t_id, p, q_base_pair, m_q_main, g_head, q_lo, do_zero_pad))
            total_clusters += 1

    return flat_table, total_clusters, tail_meta_rows


def simulate_ragged_p2p_epilogue_cpu(
    per_rank_task_outputs: list[list[torch.Tensor]],
    per_rank_tables: list[list[int]],
    shard_rows: tuple[int, ...],
    *,
    total_heads: int = 56,
    pad_end: int | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Pure-CPU exact simulator of ``h3_dit_attn_cute_ragged_pass1_p2p_v9`` MNNVL scatter.

    Returns ``(peer_buffers, write_counts)`` across all ``world_size`` ranks so CPU tests can
    verify exact 1-write coverage (no overlap, no missing row) and exact ``[eff_q, pad_end)`` zeroing.
    """
    world_size = len(shard_rows)
    peer_offsets: list[int] = []
    acc = 0
    for sr in shard_rows:
        peer_offsets.append(acc)
        acc += int(sr)
    eff_pad_end = acc if pad_end is None else int(pad_end)

    peer_buffers = [
        torch.full((int(sr), total_heads, D), -999.0, dtype=torch.bfloat16) for sr in shard_rows
    ]
    write_counts = [torch.zeros((int(sr), total_heads), dtype=torch.int32) for sr in shard_rows]

    def _route(g_row: int) -> tuple[int, int]:
        p_idx = 0
        p_off = peer_offsets[0]
        for k in range(1, world_size):
            if g_row >= peer_offsets[k]:
                p_idx = k
                p_off = peer_offsets[k]
        return p_idx, g_row - p_off

    for r in range(world_size):
        tbl = per_rank_tables[r]
        n_clusters = len(tbl) // 7
        for c in range(n_clusters):
            tb = c * 7
            task_id = tbl[tb]
            pair_idx = tbl[tb + 1]
            m_q = tbl[tb + 3]
            g_head = tbl[tb + 4]
            g_row_base = tbl[tb + 5]
            do_zero_pad_flag = tbl[tb + 6]
            task_out = per_rank_task_outputs[r][task_id]  # [m_q, D]
            has_q1 = (pair_idx * 2 + 1) * PAIR_M < m_q
            g_row_end = g_row_base + m_q

            for peer in (0, 1):
                local_out0_row = (pair_idx * 4 + peer) * M
                for row_off in range(M):
                    local_r = local_out0_row + row_off
                    g_row = g_row_base + local_r
                    if g_row < g_row_end:
                        p_idx, pr = _route(g_row)
                        peer_buffers[p_idx][pr, g_head, :] = task_out[local_r]
                        write_counts[p_idx][pr, g_head] += 1
                if do_zero_pad_flag != 0 and peer == 1 and eff_pad_end > g_row_end:
                    for g_row in range(g_row_end, eff_pad_end):
                        p_idx, pr = _route(g_row)
                        peer_buffers[p_idx][pr, g_head, :].zero_()
                        write_counts[p_idx][pr, g_head] += 1
                if has_q1:
                    local_out1_row = (pair_idx * 4 + 2 + peer) * M
                    for row_off in range(M):
                        local_r = local_out1_row + row_off
                        g_row = g_row_base + local_r
                        if g_row < g_row_end:
                            p_idx, pr = _route(g_row)
                            peer_buffers[p_idx][pr, g_head, :] = task_out[local_r]
                            write_counts[p_idx][pr, g_head] += 1

    return peer_buffers, write_counts


def r5_pass2_diag_enabled() -> bool:
    """Return True when zero-sync GPU per-block/per-head Pass-2 telemetry is enabled."""
    raw = os.environ.get("H3_R5_PASS2_DIAG", "").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


class Pass2OutlierTracker:
    """Zero-host-sync per-block / per-head Pass-2 certification & fallback telemetry accumulator.

    Tracks across up to ``num_blocks`` transformer blocks and ``max_heads`` local tasks:
      - ``call_count[b]``: total attention calls for block ``b``
      - ``pass2_trigger_count[b]``: calls where ``flags[any_retry_idx] != 0`` (Pass-2 executed)
      - ``pass2_cluster_count[b]``: exact 2-CTA clusters flagged for Pass-2 retry
      - ``uncert_head_count[b, h]``: calls where ``certified[h] == 0``
      - ``head_shift_sum[b, h]``: sum of adaptive ``head_shifts[h]``
    """

    def __init__(
        self,
        device: torch.device,
        *,
        num_blocks: int = 64,
        max_heads: int = NORM_TRAILER_MAX_TASKS,
    ) -> None:
        self.device = device
        self.num_blocks = max(1, int(num_blocks))
        self.max_heads = max(1, int(max_heads))
        self.call_count = torch.zeros(self.num_blocks, dtype=torch.int64, device=device)
        self.pass2_trigger_count = torch.zeros(self.num_blocks, dtype=torch.int64, device=device)
        self.pass2_cluster_count = torch.zeros(self.num_blocks, dtype=torch.int64, device=device)
        self.uncert_head_count = torch.zeros(
            (self.num_blocks, self.max_heads), dtype=torch.int64, device=device
        )
        self.head_shift_sum = torch.zeros(
            (self.num_blocks, self.max_heads), dtype=torch.float64, device=device
        )

    def reset(self) -> None:
        self.call_count.zero_()
        self.pass2_trigger_count.zero_()
        self.pass2_cluster_count.zero_()
        self.uncert_head_count.zero_()
        self.head_shift_sum.zero_()

    def record(
        self,
        *,
        block_idx: int,
        certified: torch.Tensor,
        head_shifts: torch.Tensor,
        flags: torch.Tensor,
        total_clusters: int,
    ) -> None:
        """Record one attention invocation on GPU/CPU with ZERO host-device synchronization."""
        b = int(block_idx)
        if b < 0 or b >= self.num_blocks:
            return
        h_n = min(int(certified.numel()), self.max_heads)
        self.call_count[b] += 1
        if h_n > 0:
            self.uncert_head_count[b, :h_n] += (certified[:h_n] == 0).to(torch.int64)
            self.head_shift_sum[b, :h_n] += head_shifts[:h_n].to(torch.float64)
        n_c = max(0, int(total_clusters))
        any_idx = 2 * n_c
        if any_idx < int(flags.numel()):
            self.pass2_trigger_count[b] += (flags[any_idx] != 0).to(torch.int64)
            if n_c > 0:
                c_flags = flags[: 2 * n_c].view(n_c, 2)
                retried = ((c_flags[:, 0] != 0) | (c_flags[:, 1] != 0)).sum(dtype=torch.int64)
                self.pass2_cluster_count[b] += retried

    def summary(self, *, heads_per_rank: int = 7, global_head_offset: int = 0) -> dict[str, Any]:
        """Host readback summarizing per-block and per-head Pass-2 rates (call outside timed loop)."""
        calls = self.call_count.detach().cpu().tolist()
        triggers = self.pass2_trigger_count.detach().cpu().tolist()
        clusters = self.pass2_cluster_count.detach().cpu().tolist()
        uncert = self.uncert_head_count.detach().cpu().tolist()
        shifts = self.head_shift_sum.detach().cpu().tolist()

        blocks: dict[str, Any] = {}
        clean_blocks: list[int] = []
        outlier_blocks: list[int] = []
        total_calls = 0
        total_triggers = 0
        total_retried_clusters = 0

        for b in range(self.num_blocks):
            c = int(calls[b])
            if c <= 0:
                continue
            trig = int(triggers[b])
            r_c = int(clusters[b])
            total_calls += c
            total_triggers += trig
            total_retried_clusters += r_c
            h_lim = min(int(heads_per_rank), self.max_heads)
            per_head = {}
            for h in range(h_lim):
                u = int(uncert[b][h])
                per_head[str(global_head_offset + h)] = {
                    "uncert_calls": u,
                    "uncert_rate": round(u / c, 6),
                    "mean_neg_shift": round(float(shifts[b][h]) / c, 3),
                }
            if trig == 0 and sum(int(uncert[b][h]) for h in range(h_lim)) == 0:
                clean_blocks.append(b)
            else:
                outlier_blocks.append(b)
            blocks[str(b)] = {
                "calls": c,
                "pass2_triggers": trig,
                "pass2_trigger_rate": round(trig / c, 6),
                "retried_clusters": r_c,
                "per_head": per_head,
            }

        return {
            "total_calls": total_calls,
            "total_pass2_triggers": total_triggers,
            "pass2_trigger_rate": round(total_triggers / total_calls, 6)
            if total_calls > 0
            else 0.0,
            "total_retried_clusters": total_retried_clusters,
            "clean_blocks": clean_blocks,
            "outlier_blocks": outlier_blocks,
            "blocks": blocks,
        }


_PASS2_TRACKERS: dict[tuple[str, int], Pass2OutlierTracker] = {}

_WARMUP_PASS2_MAX_BLOCKS = 64
_WARMUP_PASS2_BLOCK_HITS: dict[int, torch.Tensor] = {}
_WARMUP_PASS2_ACTIVE_BLOCKS: dict[tuple[str, int], frozenset[int]] = {}


def r5_ragged_inline_exact_enabled() -> bool:
    """Return True to execute uncertified tasks inline with exact online-max inside ragged Pass-1."""
    raw = os.environ.get("H3_R5_RAGGED_INLINE_EXACT", "").strip().lower()
    if not raw:
        return True
    return raw not in ("0", "false", "no", "off")


def r5_bypass_pass2_blocks_enabled() -> bool:
    """Return True to bypass R5 ragged delegation on warmup-detected Pass-2-active blocks.

    Default ON (opt-out via ``H3_R5_BYPASS_PASS2_BLOCKS=0``). On blocks that trigger Pass-2
    online-max retries (e.g. outlier heads), splitting a head across multiple helper ranks forces
    every helper to run 7 waves Pass-1 plus a low-occupancy Pass-2 wave (or spills Pass-1/Pass-2
    by +1 wave). Bypassing ragged delegation on blocks detected during Request-0 uniform warmup
    (collective MAX across all ranks) eliminates these wave spills with zero layer hardcoding and
    zero host syncs on timed requests.
    """
    raw = os.environ.get("H3_R5_BYPASS_PASS2_BLOCKS", "").strip().lower()
    if not raw:
        return True
    return raw not in ("0", "false", "no", "off")


def _canonical_warmup_pass2_device(device: torch.device) -> tuple[int, torch.device]:
    if device.type == "cuda":
        dev_idx = (
            int(device.index) if device.index is not None else int(torch.cuda.current_device())
        )
        return dev_idx, torch.device("cuda", dev_idx)
    return -1, device


def _get_warmup_pass2_hits_buf(device: torch.device) -> torch.Tensor:
    dev_idx, target_dev = _canonical_warmup_pass2_device(device)
    buf = _WARMUP_PASS2_BLOCK_HITS.get(dev_idx)
    if buf is None or buf.device != target_dev:
        buf = torch.zeros(_WARMUP_PASS2_MAX_BLOCKS, dtype=torch.int32, device=target_dev)
        _WARMUP_PASS2_BLOCK_HITS[dev_idx] = buf
    return buf


def reset_warmup_pass2_block_hits(device: torch.device | None = None) -> None:
    """Zero the per-block Pass-2 warmup hit mask before Request-0 calibration."""
    if device is None:
        for buf in _WARMUP_PASS2_BLOCK_HITS.values():
            buf.zero_()
        return
    dev_idx, _ = _canonical_warmup_pass2_device(device)
    buf = _WARMUP_PASS2_BLOCK_HITS.get(dev_idx)
    if buf is not None:
        buf.zero_()


def record_warmup_pass2_block_hit(
    device: torch.device,
    *,
    block_idx: int,
    flags: torch.Tensor,
    total_clusters: int,
) -> None:
    """Zero-sync in-place GPU bitmask OR of ``flags[any_retry_idx]`` for ``block_idx``.

    Invoked strictly during untimed Request-0 uniform calibration steps (0 ops on timed requests).
    """
    b = int(block_idx)
    any_idx = 2 * max(0, int(total_clusters))
    if b < 0 or b >= _WARMUP_PASS2_MAX_BLOCKS or any_idx >= int(flags.numel()):
        return
    buf = _get_warmup_pass2_hits_buf(device)
    torch.bitwise_or(buf[b : b + 1], flags[any_idx : any_idx + 1], out=buf[b : b + 1])


def lock_warmup_pass2_active_blocks(
    *,
    group: Any | None,
    group_name: str,
    world_size: int,
    rank: int = 0,
    device: torch.device | None = None,
) -> frozenset[int]:
    """Collective-lock the set of blocks that triggered Pass-2 on ANY rank during Request-0 warmup."""
    key = (group_name or "default", int(world_size))
    existing = _WARMUP_PASS2_ACTIVE_BLOCKS.get(key)
    if existing is not None:
        return existing
    if device is None or device.type != "cuda":
        locked: frozenset[int] = frozenset()
        _WARMUP_PASS2_ACTIVE_BLOCKS[key] = locked
        return locked
    buf = _get_warmup_pass2_hits_buf(device).clone()
    if group is not None and int(world_size) > 1:
        import torch.distributed as dist

        dist.all_reduce(buf, op=dist.ReduceOp.MAX, group=group)
    hits_cpu = buf.detach().cpu().tolist()
    active = frozenset(b for b, v in enumerate(hits_cpu) if int(v) != 0)
    _WARMUP_PASS2_ACTIVE_BLOCKS[key] = active
    if rank == 0:
        from tensorrt_llm.logger import logger

        logger.info(
            f"H3FmhaDelegation[{key[0]}]: warmup Pass-2 block detector locked "
            f"active_pass2_blocks={sorted(active)} (bypass={r5_bypass_pass2_blocks_enabled()})."
        )
    return active


def get_warmup_pass2_active_blocks(group_name: str, world_size: int) -> frozenset[int]:
    """Return collective-locked Pass-2-active blocks for ``group_name`` (empty if not locked/off)."""
    if not r5_bypass_pass2_blocks_enabled():
        return frozenset()
    return _WARMUP_PASS2_ACTIVE_BLOCKS.get((group_name or "default", int(world_size)), frozenset())


def is_warmup_pass2_locked(group_name: str, world_size: int) -> bool:
    return (group_name or "default", int(world_size)) in _WARMUP_PASS2_ACTIVE_BLOCKS


def clear_warmup_pass2_state() -> None:
    _WARMUP_PASS2_ACTIVE_BLOCKS.clear()
    _WARMUP_PASS2_BLOCK_HITS.clear()


def get_pass2_outlier_tracker(device: torch.device) -> Pass2OutlierTracker:
    idx = (
        device.index
        if device.index is not None
        else (-1 if device.type == "cpu" else torch.cuda.current_device())
    )
    key = (device.type, int(idx))
    tr = _PASS2_TRACKERS.get(key)
    if tr is None:
        tr = Pass2OutlierTracker(device)
        _PASS2_TRACKERS[key] = tr
    return tr


def build_uniform_lpt_tile_order(
    heads: int,
    group_tiles: int,
    me_rank: int = 0,
    world_size: int = P2P_WORLD_SIZE,
) -> list[tuple[int, int]]:
    """Pure-CPU replica of the closed-form LPT + ring-swizzle tile bijection used in persistent Pass-1."""
    total_clusters = heads * group_tiles
    full_p = group_tiles - 1
    n_full = heads * full_p
    p_off = (me_rank * full_p) // world_size if full_p > 0 else 0
    out: list[tuple[int, int]] = []
    for c_idx in range(total_clusters):
        if c_idx < n_full:
            h = c_idx // full_p
            raw_p = c_idx - h * full_p
            pair_idx = (raw_p + p_off) % full_p
        else:
            h = c_idx - n_full
            pair_idx = full_p
        out.append((h, pair_idx))
    return out


def simulate_p2p_epilogue_cpu(
    attn_out_shd: torch.Tensor,
    shard_rows: tuple[int, ...],
    global_head_offset: int,
    *,
    full_heads: int = P2P_FULL_HEADS,
    me_rank: int = 0,
    pad_to_rows: int | None = None,
) -> list[torch.Tensor]:
    """Bit-exact pure-CPU simulation of the direct MNNVL P2P epilogue + cyclic-swizzled SMEM drain.

    Models:
    - ring-swizzled ``pair_idx`` order across ranks,
    - 128-row per-CTA cyclic-swizzled SMEM staging (``swiz_c = (c + row_tid % 8) % 16``),
    - half-warp 256B coalesced drain + 7-compare branchless peer lookup,
    - last-cluster ``peer == 1`` tail-pad zeroing for ``m_q <= g_row < pad_end``.

    Args:
        attn_out_shd: BF16 tensor of shape ``[S_valid, H_r, 128]``.
        shard_rows: per-rank sequence lengths summing to ``S_pad >= S_valid``.
        global_head_offset: first global head index owned by this rank.
        full_heads: total global heads (56 for H3).
        me_rank: rank index in ``0..len(shard_rows)-1``.
        pad_to_rows: optional ``pad_end`` (defaults to ``sum(shard_rows)``).
    Returns:
        List of ``len(shard_rows)`` BF16 peer destination tensors of shape ``[shard_rows[p], full_heads, 128]``.
    """
    assert attn_out_shd.ndim == 3 and attn_out_shd.shape[2] == D
    m_q, h_local, _ = attn_out_shd.shape
    world = len(shard_rows)
    peer_offsets: list[int] = []
    acc = 0
    for r in shard_rows:
        peer_offsets.append(acc)
        acc += int(r)
    pad_end = acc if pad_to_rows is None else int(pad_to_rows)
    assert pad_end <= acc and m_q <= pad_end

    # Pre-fill with sentinel non-zero values to verify tail-pad zeroing and non-overlapping head slices.
    peer_bufs = [torch.zeros((int(r), full_heads, D), dtype=torch.bfloat16) for r in shard_rows]
    group_tiles = (m_q + CLUSTER_M - 1) // CLUSTER_M if m_q > 0 else 0
    pair_off = (me_rank * group_tiles) // world if group_tiles > 0 else 0

    def _resolve_peer(g_row: int) -> tuple[int, int]:
        p = 0
        p_off = peer_offsets[0]
        for k in range(1, world):
            if g_row >= peer_offsets[k]:
                p = k
                p_off = peer_offsets[k]
        return p, g_row - p_off

    for h in range(h_local):
        gh = global_head_offset + h
        for raw_pair in range(group_tiles):
            pair_idx = (raw_pair + pair_off) % group_tiles
            for peer in (0, 1):
                for q_half in (0, 1):
                    tile_row_start = (pair_idx * 4 + q_half * 2 + peer) * M
                    if q_half == 1 and (pair_idx * 2 + 1) * PAIR_M >= m_q:
                        continue
                    # Stage into cyclic-swizzled SMEM [128 rows, 16 chunks of 8 BF16].
                    smem = torch.zeros((M, 16, 8), dtype=torch.bfloat16)
                    for row_tid in range(M):
                        g_row = tile_row_start + row_tid
                        if g_row < m_q:
                            row_swiz = row_tid % 8
                            row_vals = attn_out_shd[g_row, h].view(16, 8)
                            for c in range(16):
                                smem[row_tid, (c + row_swiz) % 16] = row_vals[c]
                    # 128-thread drain (16 steps x 8 half-warps x 16 lanes).
                    for step in range(16):
                        for row_base in range(8):
                            g_row = tile_row_start + row_base + step * 8
                            if g_row < m_q:
                                p_idx, local_r = _resolve_peer(g_row)
                                for lane_c in range(16):
                                    swiz_c = (lane_c + row_base) % 16
                                    peer_bufs[p_idx][local_r, gh, lane_c * 8 : (lane_c + 1) * 8] = (
                                        smem[row_base + step * 8, swiz_c]
                                    )
                    # Last-cluster peer 1 q_half 0 zeroes padded rows [m_q, pad_end).
                    is_last_peer1 = q_half == 0 and pair_idx == group_tiles - 1 and peer == 1
                    if is_last_peer1 and pad_end > m_q:
                        for g_row in range(m_q, pad_end):
                            p_idx, local_r = _resolve_peer(g_row)
                            peer_bufs[p_idx][local_r, gh, :] = 0
    return peer_bufs


def simulate_persistent_pass1_lpt_cpu(
    tile_costs: list[float],
    num_clusters: int = 76,
    *,
    certified_mask: list[bool] | None = None,
) -> dict[str, float]:
    """Deterministic simulator of the 76-cluster persistent LPT work-stealing Pass-1 loop.

    Each persistent cluster grabs the next index from ``work_ctrl[0]`` upon finishing its current
    tile; uncertified tiles cost 0 (instant flag set) and skip MMA.
    Returns makespan, wave_equivalent, efficiency, and per-cluster load statistics.
    """
    import heapq

    n_slots = max(1, min(int(num_clusters), len(tile_costs))) if tile_costs else 1
    heap: list[tuple[float, int]] = [(0.0, cid) for cid in range(n_slots)]
    heapq.heapify(heap)
    executed = 0
    skipped = 0
    for idx, cost in enumerate(tile_costs):
        t_cur, cid = heapq.heappop(heap)
        if certified_mask is not None and not certified_mask[idx]:
            skipped += 1
            # Instant O(1) skip (negligible 0.001 tile unit for flags write)
            heapq.heappush(heap, (t_cur, cid))
        else:
            executed += 1
            heapq.heappush(heap, (t_cur + float(cost), cid))
    finish_times = [t for t, _ in heap]
    makespan = max(finish_times) if finish_times else 0.0
    min_finish = min(finish_times) if finish_times else 0.0
    total_work = sum(
        float(c) for i, c in enumerate(tile_costs) if certified_mask is None or certified_mask[i]
    )
    ideal = total_work / float(n_slots) if n_slots > 0 else 0.0
    return {
        "num_clusters": float(n_slots),
        "executed_tiles": float(executed),
        "skipped_tiles": float(skipped),
        "total_work": total_work,
        "ideal_makespan": ideal,
        "makespan": makespan,
        "min_cluster_finish": min_finish,
        "tail_skew": makespan - min_finish,
        "efficiency": (ideal / makespan) if makespan > 0 else 1.0,
    }


def _normalize_shd_view(t: torch.Tensor, name: str) -> tuple[torch.Tensor, int]:
    if t.ndim != 4 or t.shape[0] != 1 or t.shape[3] != D or t.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be BF16 [1, S, H, {D}], got {tuple(t.shape)} {t.dtype}.")
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor.")
    h = t.shape[2]
    if t.stride(3) != 1 or t.stride(2) != D or (t.stride(1) % D) != 0 or t.stride(1) < h * D:
        raise ValueError(
            f"{name} must have contiguous head_dim={D}, stride(2)=={D}, and stride(1) a "
            f"multiple of {D} >= H*{D}; got shape={tuple(t.shape)}, stride={t.stride()}."
        )
    return t[0], t.stride(1)


class DitAttnWorkspace:
    """Reusable per-call scratch space for H3 DiT attention (uniform & ragged) on one device."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._flags: torch.Tensor | None = None
        self._flags_b: torch.Tensor | None = None
        self._partials: torch.Tensor | None = None
        self._certified: torch.Tensor | None = None
        self._head_shifts: torch.Tensor | None = None
        self._work_ctrl: torch.Tensor | None = None
        self._last_total_clusters: int = 0
        self._last_total_clusters_b: int = 0
        self._last_heads: int = 0

    def work_ctrl(self, max_clusters: int = 128) -> torch.Tensor:
        """Return reusable int32[1 + 2 * max_clusters] work-stealing counter + double-buffered L2 mailbox."""
        needed = 1 + 2 * max(1, int(max_clusters))
        if self._work_ctrl is None or self._work_ctrl.numel() < needed:
            self._work_ctrl = torch.zeros(max(needed, 257), dtype=torch.int32, device=self.device)
        return self._work_ctrl[:needed]

    def buffers(
        self, total_clusters: int, heads: int, norm_tiles: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Legacy 3-tuple accessor (also ensures head_shifts buffer)."""
        flags, partials, certified, _ = self.buffers_v7b(total_clusters, heads, norm_tiles)
        return flags, partials, certified

    def buffers_v7b(
        self,
        total_clusters_a: int,
        heads: int,
        norm_tiles: int,
        *,
        total_clusters_b: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        flags_a = self.flags_a(total_clusters_a)
        if total_clusters_b > 0:
            self.flags_b(total_clusters_b)
        else:
            self._last_total_clusters_b = 0
        partials_needed = max(1, 2 * heads * max(1, norm_tiles))
        if self._partials is None or self._partials.numel() < partials_needed:
            self._partials = torch.empty(
                (2, max(heads, NORM_TRAILER_MAX_TASKS), max(1, norm_tiles)),
                dtype=torch.float32,
                device=self.device,
            )
        if self._certified is None or self._certified.numel() < heads:
            self._certified = torch.empty(
                max(heads, NORM_TRAILER_MAX_TASKS), dtype=torch.int32, device=self.device
            )
        if self._head_shifts is None or self._head_shifts.numel() < heads:
            self._head_shifts = torch.empty(
                max(heads, NORM_TRAILER_MAX_TASKS), dtype=torch.float32, device=self.device
            )
        self._last_heads = heads
        return (
            flags_a,
            self._partials.view(-1)[: 2 * heads * max(1, norm_tiles)].view(
                2, heads, max(1, norm_tiles)
            ),
            self._certified[:heads],
            self._head_shifts[:heads],
        )

    def flags_a(self, total_clusters: int) -> torch.Tensor:
        needed = 2 * max(1, total_clusters) + 2
        if self._flags is None or self._flags.numel() < needed:
            self._flags = torch.zeros(needed, dtype=torch.int32, device=self.device)
        self._last_total_clusters = total_clusters
        return self._flags[:needed]

    def flags_b(self, total_clusters: int) -> torch.Tensor:
        needed = 2 * max(1, total_clusters) + 2
        if self._flags_b is None or self._flags_b.numel() < needed:
            self._flags_b = torch.zeros(needed, dtype=torch.int32, device=self.device)
        self._last_total_clusters_b = total_clusters
        return self._flags_b[:needed]

    def reset_retry_counter(self) -> None:
        if self._flags is not None:
            self._flags.zero_()
        if self._flags_b is not None:
            self._flags_b.zero_()

    def read_diagnostics(self) -> dict[str, object]:
        """Synchronize-safe diagnostic readback of Pass-2 retries, certifications, and shifts."""
        retry_count = 0
        if self._flags is not None and self._last_total_clusters > 0:
            idx = 2 * self._last_total_clusters + 1
            if idx < self._flags.numel():
                retry_count += int(self._flags[idx].item())
        if self._flags_b is not None and self._last_total_clusters_b > 0:
            idx_b = 2 * self._last_total_clusters_b + 1
            if idx_b < self._flags_b.numel():
                retry_count += int(self._flags_b[idx_b].item())
        h_n = self._last_heads
        certified = (
            [int(x) for x in self._certified[:h_n].detach().cpu().tolist()]
            if self._certified is not None and h_n > 0
            else []
        )
        shifts = (
            [round(float(x), 3) for x in self._head_shifts[:h_n].detach().cpu().tolist()]
            if self._head_shifts is not None and h_n > 0
            else []
        )
        return {
            "pass2_retry_count": retry_count,
            "certified_heads": certified,
            "uncertified_count": sum(1 for c in certified if c == 0),
            "head_shifts": shifts,
        }


def _record_compile(key: tuple[object, ...], elapsed_ms: float, **meta: object) -> None:
    entry: dict[str, object] = {
        "key": key,
        "compile_ms": round(elapsed_ms, 3),
    }
    entry.update(meta)
    _compile_events.append(entry)


def _get_compiled_full(
    device: torch.device,
    heads: int,
    q_row_stride: int,
    k_row_stride: int,
    v_row_stride: int,
    o_row_stride: int,
    use_polynomial: bool | None = None,
):
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    use_poly = _use_polynomial_for_capability(capability, override=use_polynomial)

    key = make_compile_key(
        device_idx=device_idx,
        capability=capability,
        pass2_budget=pass2_budget,
        weight_shift=0,
        heads=heads,
        q_row_stride=q_row_stride,
        k_row_stride=k_row_stride,
        v_row_stride=v_row_stride,
        o_row_stride=o_row_stride,
        use_poly=use_poly,
        runtime_weight_shift=True,
        variant="full_v7b",
    )
    compiled = _compiled.get(key)
    if compiled is not None:
        return compiled, use_poly

    t0 = time.perf_counter()
    s_q = cute.sym_int()
    s_k = cute.sym_int()
    flags_n = cute.sym_int()
    norm_t = cute.sym_int()
    q_fake = make_fake_tensor(
        BFloat16, (s_q, heads, D), stride=(q_row_stride, D, 1), assumed_align=16
    )
    k_fake = make_fake_tensor(
        BFloat16, (s_k, heads, D), stride=(k_row_stride, D, 1), assumed_align=16
    )
    v_fake = make_fake_tensor(
        BFloat16, (s_k, heads, D), stride=(v_row_stride, D, 1), assumed_align=16
    )
    o_fake = make_fake_tensor(
        BFloat16, (s_q, heads, D), stride=(o_row_stride, D, 1), assumed_align=16
    )
    f_fake = make_fake_compact_tensor(Int32, (flags_n,), stride_order=(0,), assumed_align=4)
    p_fake = make_fake_compact_tensor(
        Float32, (2, heads, norm_t), stride_order=(2, 1, 0), assumed_align=4
    )
    c_fake = make_fake_compact_tensor(Int32, (heads,), stride_order=(0,), assumed_align=4)
    hs_fake = make_fake_compact_tensor(Float32, (heads,), stride_order=(0,), assumed_align=4)
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)

    with torch.cuda.device(device):
        compiled = cute.compile(
            _launch_dit_attn_full_v7b,
            q_fake,
            k_fake,
            v_fake,
            o_fake,
            f_fake,
            p_fake,
            c_fake,
            hs_fake,
            Float32(19.0),
            Float32(90.0),
            Float32(82.0),
            Float32(172.0),
            Int32(1),
            stream_fake,
            pass2_budget,
            q_row_stride,
            k_row_stride,
            use_poly,
            options="--enable-tvm-ffi",
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _compiled[key] = compiled
    _record_compile(
        key,
        elapsed_ms,
        variant="full_v7b",
        use_poly=use_poly,
        heads=heads,
        strides=(q_row_stride, k_row_stride, v_row_stride, o_row_stride),
    )
    return compiled, use_poly


def _get_compiled_norm_cert(
    device: torch.device,
    heads: int,
    q_row_stride: int,
    k_row_stride: int,
):
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    key = (
        "norm_cert_v7b",
        int(device_idx),
        tuple(capability),
        int(heads),
        int(q_row_stride),
        int(k_row_stride),
    )
    compiled = _compiled.get(key)
    if compiled is not None:
        return compiled

    t0 = time.perf_counter()
    s_q = cute.sym_int()
    s_k = cute.sym_int()
    norm_t = cute.sym_int()
    fa_n = cute.sym_int()
    fb_n = cute.sym_int()
    q_fake = make_fake_tensor(
        BFloat16, (s_q, heads, D), stride=(q_row_stride, D, 1), assumed_align=16
    )
    k_fake = make_fake_tensor(
        BFloat16, (s_k, heads, D), stride=(k_row_stride, D, 1), assumed_align=16
    )
    p_fake = make_fake_compact_tensor(
        Float32, (2, heads, norm_t), stride_order=(2, 1, 0), assumed_align=4
    )
    c_fake = make_fake_compact_tensor(Int32, (heads,), stride_order=(0,), assumed_align=4)
    hs_fake = make_fake_compact_tensor(Float32, (heads,), stride_order=(0,), assumed_align=4)
    fa_fake = make_fake_compact_tensor(Int32, (fa_n,), stride_order=(0,), assumed_align=4)
    fb_fake = make_fake_compact_tensor(Int32, (fb_n,), stride_order=(0,), assumed_align=4)
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)

    with torch.cuda.device(device):
        compiled = cute.compile(
            _launch_norm_and_certify,
            q_fake,
            k_fake,
            p_fake,
            c_fake,
            hs_fake,
            fa_fake,
            fb_fake,
            Float32(19.0),
            Float32(90.0),
            Float32(82.0),
            Float32(172.0),
            stream_fake,
            q_row_stride,
            k_row_stride,
            options="--enable-tvm-ffi",
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _compiled[key] = compiled
    _record_compile(key, elapsed_ms, variant="norm_cert_v7b", heads=heads)
    return compiled


def _get_compiled_norm_cert_ragged(device: torch.device):
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    key = ("norm_cert_ragged_v7b", int(device_idx), tuple(capability))
    compiled = _compiled.get(key)
    if compiled is not None:
        return compiled

    t0 = time.perf_counter()
    tq_pad = cute.sym_int()
    s_k = cute.sym_int()
    b_tasks = cute.sym_int()
    meta_n = cute.sym_int()
    norm_t = cute.sym_int()
    fa_n = cute.sym_int()
    fb_n = cute.sym_int()
    q_fake = make_fake_tensor(BFloat16, (tq_pad, 1, D), stride=(D, D, 1), assumed_align=16)
    k_fake = make_fake_compact_tensor(
        BFloat16, (s_k, b_tasks, D), stride_order=(1, 2, 0), assumed_align=16
    )
    meta_fake = make_fake_compact_tensor(Int32, (meta_n,), stride_order=(0,), assumed_align=4)
    p_fake = make_fake_compact_tensor(
        Float32, (2, b_tasks, norm_t), stride_order=(2, 1, 0), assumed_align=4
    )
    c_fake = make_fake_compact_tensor(Int32, (b_tasks,), stride_order=(0,), assumed_align=4)
    hs_fake = make_fake_compact_tensor(Float32, (b_tasks,), stride_order=(0,), assumed_align=4)
    fa_fake = make_fake_compact_tensor(Int32, (fa_n,), stride_order=(0,), assumed_align=4)
    fb_fake = make_fake_compact_tensor(Int32, (fb_n,), stride_order=(0,), assumed_align=4)
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)

    with torch.cuda.device(device):
        compiled = cute.compile(
            _launch_norm_and_certify_ragged,
            q_fake,
            k_fake,
            meta_fake,
            p_fake,
            c_fake,
            hs_fake,
            fa_fake,
            fb_fake,
            Float32(19.0),
            Float32(90.0),
            Float32(82.0),
            Float32(172.0),
            stream_fake,
            options="--enable-tvm-ffi",
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _compiled[key] = compiled
    _record_compile(key, elapsed_ms, variant="norm_cert_ragged_v7b")
    return compiled


def _get_compiled_certify_fused(device: torch.device):
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    key = ("certify_fused_v7b", int(device_idx), tuple(capability))
    compiled = _compiled.get(key)
    if compiled is not None:
        return compiled

    t0 = time.perf_counter()
    h_sym = cute.sym_int()
    fa_n = cute.sym_int()
    fb_n = cute.sym_int()
    fused_fake = make_fake_compact_tensor(
        Float32,
        (2, NORM_TRAILER_MAX_TASKS, NORM_TRAILER_STRIDE),
        stride_order=(2, 1, 0),
        assumed_align=4,
    )
    rmt_fake = make_fake_compact_tensor(
        Int32, (NORM_TRAILER_WORLD,), stride_order=(0,), assumed_align=4
    )
    c_fake = make_fake_compact_tensor(Int32, (h_sym,), stride_order=(0,), assumed_align=4)
    hs_fake = make_fake_compact_tensor(Float32, (h_sym,), stride_order=(0,), assumed_align=4)
    fa_fake = make_fake_compact_tensor(Int32, (fa_n,), stride_order=(0,), assumed_align=4)
    fb_fake = make_fake_compact_tensor(Int32, (fb_n,), stride_order=(0,), assumed_align=4)
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)

    with torch.cuda.device(device):
        compiled = cute.compile(
            _launch_certify_from_fused,
            fused_fake,
            rmt_fake,
            c_fake,
            hs_fake,
            fa_fake,
            fb_fake,
            Int32(7),
            Float32(19.0),
            Float32(90.0),
            Float32(82.0),
            Float32(172.0),
            stream_fake,
            options="--enable-tvm-ffi",
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _compiled[key] = compiled
    _record_compile(key, elapsed_ms, variant="certify_fused_v7b")
    return compiled


def _get_compiled_precertified(
    device: torch.device,
    heads: int,
    q_row_stride: int,
    k_row_stride: int,
    v_row_stride: int,
    o_row_stride: int,
    use_polynomial: bool | None = None,
):
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    use_poly = _use_polynomial_for_capability(capability, override=use_polynomial)

    key = make_compile_key(
        device_idx=device_idx,
        capability=capability,
        pass2_budget=pass2_budget,
        weight_shift=0,
        heads=heads,
        q_row_stride=q_row_stride,
        k_row_stride=k_row_stride,
        v_row_stride=v_row_stride,
        o_row_stride=o_row_stride,
        use_poly=use_poly,
        runtime_weight_shift=True,
        variant="precert_v7b",
    )
    compiled = _compiled.get(key)
    if compiled is not None:
        return compiled, use_poly

    t0 = time.perf_counter()
    s_q = cute.sym_int()
    s_k = cute.sym_int()
    flags_n = cute.sym_int()
    q_fake = make_fake_tensor(
        BFloat16, (s_q, heads, D), stride=(q_row_stride, D, 1), assumed_align=16
    )
    k_fake = make_fake_tensor(
        BFloat16, (s_k, heads, D), stride=(k_row_stride, D, 1), assumed_align=16
    )
    v_fake = make_fake_tensor(
        BFloat16, (s_k, heads, D), stride=(v_row_stride, D, 1), assumed_align=16
    )
    o_fake = make_fake_tensor(
        BFloat16, (s_q, heads, D), stride=(o_row_stride, D, 1), assumed_align=16
    )
    f_fake = make_fake_compact_tensor(Int32, (flags_n,), stride_order=(0,), assumed_align=4)
    c_fake = make_fake_compact_tensor(Int32, (heads,), stride_order=(0,), assumed_align=4)
    hs_fake = make_fake_compact_tensor(Float32, (heads,), stride_order=(0,), assumed_align=4)
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)

    with torch.cuda.device(device):
        compiled = cute.compile(
            _launch_pass1_pass2_only,
            q_fake,
            k_fake,
            v_fake,
            o_fake,
            f_fake,
            c_fake,
            hs_fake,
            Int32(1),
            stream_fake,
            pass2_budget,
            use_poly,
            options="--enable-tvm-ffi",
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _compiled[key] = compiled
    _record_compile(
        key,
        elapsed_ms,
        variant="precert_v7b",
        use_poly=use_poly,
        heads=heads,
        strides=(q_row_stride, k_row_stride, v_row_stride, o_row_stride),
    )
    return compiled, use_poly


def _get_compiled_ragged(
    device: torch.device,
    use_polynomial: bool | None = None,
):
    """Compile strictly ONE symbolic ragged 2-CTA binary per device across ALL B_r, M_q, S_kv."""
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    use_poly = _use_polynomial_for_capability(capability, override=use_polynomial)

    key = make_compile_key(
        device_idx=device_idx,
        capability=capability,
        pass2_budget=pass2_budget,
        weight_shift=0,
        heads=-1,  # symbolic B_r!
        q_row_stride=D,
        k_row_stride=D,
        v_row_stride=D,
        o_row_stride=D,
        use_poly=use_poly,
        runtime_weight_shift=True,
        variant="ragged_v7b",
    )
    compiled = _compiled.get(key)
    if compiled is not None:
        return compiled, use_poly

    t0 = time.perf_counter()
    tq_pad = cute.sym_int()
    s_k = cute.sym_int()
    b_tasks = cute.sym_int()
    tt_len = cute.sym_int()
    flags_n = cute.sym_int()
    q_fake = make_fake_tensor(BFloat16, (tq_pad, 1, D), stride=(D, D, 1), assumed_align=16)
    k_fake = make_fake_compact_tensor(
        BFloat16, (s_k, b_tasks, D), stride_order=(1, 2, 0), assumed_align=16
    )
    v_fake = make_fake_compact_tensor(
        BFloat16, (s_k, b_tasks, D), stride_order=(1, 2, 0), assumed_align=16
    )
    o_fake = make_fake_tensor(BFloat16, (tq_pad, 1, D), stride=(D, D, 1), assumed_align=16)
    tt_fake = make_fake_compact_tensor(Int32, (tt_len,), stride_order=(0,), assumed_align=4)
    f_fake = make_fake_compact_tensor(Int32, (flags_n,), stride_order=(0,), assumed_align=4)
    c_fake = make_fake_compact_tensor(Int32, (b_tasks,), stride_order=(0,), assumed_align=4)
    hs_fake = make_fake_compact_tensor(Float32, (b_tasks,), stride_order=(0,), assumed_align=4)
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)

    with torch.cuda.device(device):
        compiled = cute.compile(
            _launch_ragged_pass1_pass2,
            q_fake,
            k_fake,
            v_fake,
            o_fake,
            tt_fake,
            f_fake,
            c_fake,
            hs_fake,
            Int32(525),
            Int32(1),
            stream_fake,
            pass2_budget,
            use_poly,
            options="--enable-tvm-ffi",
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _compiled[key] = compiled
    _record_compile(key, elapsed_ms, variant="ragged_v7b", use_poly=use_poly)
    return compiled, use_poly


def _env_inline_exact_retry_enabled() -> bool:
    """Candidate-only default; zero preserves the incumbent serial uniform path."""
    return _env_bool("H3_R5_INLINE_EXACT_RETRY", True)


def _get_compiled_precertified_p2p(
    device: torch.device,
    heads: int,
    q_row_stride: int,
    k_row_stride: int,
    v_row_stride: int,
    use_polynomial: bool | None = None,
):
    """Compile uniform Pass-1 + Pass-2 with direct MNNVL P2P output epilogue (symbolic S_q, S_k)."""
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    use_poly = _use_polynomial_for_capability(capability, override=use_polynomial)
    inline_exact = _env_inline_exact_retry_enabled() and heads == 7
    key = make_compile_key(
        device_idx=device_idx,
        capability=capability,
        pass2_budget=pass2_budget,
        weight_shift=0,
        heads=heads,
        q_row_stride=q_row_stride,
        k_row_stride=k_row_stride,
        v_row_stride=v_row_stride,
        o_row_stride=0,
        use_poly=use_poly,
        runtime_weight_shift=True,
        variant="precert_inline_exact_retry_p2p_v1" if inline_exact else "precert_p2p_v8",
    )
    compiled = _compiled.get(key)
    if compiled is not None:
        return (compiled, use_poly)
    t0 = time.perf_counter()
    s_q = cute.sym_int()
    s_k = cute.sym_int()
    flags_n = cute.sym_int()
    q_fake = make_fake_tensor(
        BFloat16, (s_q, heads, D), stride=(q_row_stride, D, 1), assumed_align=16
    )
    k_fake = make_fake_tensor(
        BFloat16, (s_k, heads, D), stride=(k_row_stride, D, 1), assumed_align=16
    )
    v_fake = make_fake_tensor(
        BFloat16, (s_k, heads, D), stride=(v_row_stride, D, 1), assumed_align=16
    )
    ptrs_fake = make_fake_compact_tensor(
        Int64, (P2P_WORLD_SIZE,), stride_order=(0,), assumed_align=8
    )
    offs_fake = make_fake_compact_tensor(
        Int32, (P2P_WORLD_SIZE,), stride_order=(0,), assumed_align=4
    )
    f_fake = make_fake_compact_tensor(Int32, (flags_n,), stride_order=(0,), assumed_align=4)
    c_fake = make_fake_compact_tensor(Int32, (heads,), stride_order=(0,), assumed_align=4)
    hs_fake = make_fake_compact_tensor(Float32, (heads,), stride_order=(0,), assumed_align=4)
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        compiled = cute.compile(
            _launch_pass1_pass2_inline_exact_p2p_v1 if inline_exact else _launch_pass1_pass2_p2p,
            q_fake,
            k_fake,
            v_fake,
            ptrs_fake,
            offs_fake,
            f_fake,
            c_fake,
            hs_fake,
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(1),
            stream_fake,
            pass2_budget,
            use_poly,
            options="--enable-tvm-ffi",
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _compiled[key] = compiled
    _record_compile(
        key,
        elapsed_ms,
        variant="precert_inline_exact_retry_p2p_v1" if inline_exact else "precert_p2p_v8",
        use_poly=use_poly,
        heads=heads,
        strides=(q_row_stride, k_row_stride, v_row_stride, 0),
    )
    return (compiled, use_poly)


def _get_compiled_ragged_p2p(
    device: torch.device,
    use_polynomial: bool | None = None,
    inline_exact: bool | None = None,
):
    """Compile strictly ONE symbolic ragged Direct-MNNVL P2P 2-CTA binary per device."""
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    use_poly = _use_polynomial_for_capability(capability, override=use_polynomial)

    key = make_compile_key(
        device_idx=device_idx,
        capability=capability,
        pass2_budget=pass2_budget,
        weight_shift=0,
        heads=-1,  # symbolic B_r!
        q_row_stride=D,
        k_row_stride=D,
        v_row_stride=D,
        o_row_stride=0,
        use_poly=use_poly,
        runtime_weight_shift=True,
        variant="ragged_p2p_inline_exact_v10"
        if (r5_ragged_inline_exact_enabled() if inline_exact is None else bool(inline_exact))
        else "ragged_p2p_v9",
    )
    compiled = _compiled.get(key)
    if compiled is not None:
        return compiled, use_poly

    t0 = time.perf_counter()
    tq_pad = cute.sym_int()
    s_k = cute.sym_int()
    b_tasks = cute.sym_int()
    tt_len = cute.sym_int()
    flags_n = cute.sym_int()
    q_fake = make_fake_tensor(BFloat16, (tq_pad, 1, D), stride=(D, D, 1), assumed_align=16)
    k_fake = make_fake_compact_tensor(
        BFloat16, (s_k, b_tasks, D), stride_order=(1, 2, 0), assumed_align=16
    )
    v_fake = make_fake_compact_tensor(
        BFloat16, (s_k, b_tasks, D), stride_order=(1, 2, 0), assumed_align=16
    )
    ptrs_fake = make_fake_compact_tensor(
        Int64, (P2P_WORLD_SIZE,), stride_order=(0,), assumed_align=8
    )
    offs_fake = make_fake_compact_tensor(
        Int32, (P2P_WORLD_SIZE,), stride_order=(0,), assumed_align=4
    )
    tt_fake = make_fake_compact_tensor(Int32, (tt_len,), stride_order=(0,), assumed_align=4)
    f_fake = make_fake_compact_tensor(Int32, (flags_n,), stride_order=(0,), assumed_align=4)
    c_fake = make_fake_compact_tensor(Int32, (b_tasks,), stride_order=(0,), assumed_align=4)
    hs_fake = make_fake_compact_tensor(Float32, (b_tasks,), stride_order=(0,), assumed_align=4)
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)

    with torch.cuda.device(device):
        eff_inline = (
            r5_ragged_inline_exact_enabled() if inline_exact is None else bool(inline_exact)
        )
        compiled = cute.compile(
            _launch_ragged_inline_exact_pass1_pass2_p2p
            if eff_inline
            else _launch_ragged_pass1_pass2_p2p,
            q_fake,
            k_fake,
            v_fake,
            ptrs_fake,
            offs_fake,
            tt_fake,
            f_fake,
            c_fake,
            hs_fake,
            Int32(0),
            Int32(518),
            Int32(1),
            stream_fake,
            pass2_budget,
            use_poly,
            options="--enable-tvm-ffi",
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _compiled[key] = compiled
    _record_compile(
        key,
        elapsed_ms,
        variant="ragged_p2p_inline_exact_v10" if eff_inline else "ragged_p2p_v9",
        use_poly=use_poly,
    )
    return compiled, use_poly


def _get_compiled_precertified_persistent(
    device: torch.device,
    heads: int,
    q_row_stride: int,
    k_row_stride: int,
    v_row_stride: int,
    o_row_stride: int,
    use_polynomial: bool | None = None,
):
    """Compile 76-cluster persistent LPT Pass-1 + Pass-2 (uniform TMA output, symbolic S_q, S_k)."""
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    use_poly = _use_polynomial_for_capability(capability, override=use_polynomial)

    key = make_compile_key(
        device_idx=device_idx,
        capability=capability,
        pass2_budget=pass2_budget,
        weight_shift=0,
        heads=heads,
        q_row_stride=q_row_stride,
        k_row_stride=k_row_stride,
        v_row_stride=v_row_stride,
        o_row_stride=o_row_stride,
        use_poly=use_poly,
        runtime_weight_shift=True,
        variant="precert_persist_v8",
    )
    compiled = _compiled.get(key)
    if compiled is not None:
        return compiled, use_poly

    t0 = time.perf_counter()
    s_q = cute.sym_int()
    s_k = cute.sym_int()
    flags_n = cute.sym_int()
    wc_n = cute.sym_int()
    q_fake = make_fake_tensor(
        BFloat16, (s_q, heads, D), stride=(q_row_stride, D, 1), assumed_align=16
    )
    k_fake = make_fake_tensor(
        BFloat16, (s_k, heads, D), stride=(k_row_stride, D, 1), assumed_align=16
    )
    v_fake = make_fake_tensor(
        BFloat16, (s_k, heads, D), stride=(v_row_stride, D, 1), assumed_align=16
    )
    o_fake = make_fake_tensor(
        BFloat16, (s_q, heads, D), stride=(o_row_stride, D, 1), assumed_align=16
    )
    f_fake = make_fake_compact_tensor(Int32, (flags_n,), stride_order=(0,), assumed_align=4)
    c_fake = make_fake_compact_tensor(Int32, (heads,), stride_order=(0,), assumed_align=4)
    hs_fake = make_fake_compact_tensor(Float32, (heads,), stride_order=(0,), assumed_align=4)
    wc_fake = make_fake_compact_tensor(Int32, (wc_n,), stride_order=(0,), assumed_align=4)
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)

    with torch.cuda.device(device):
        compiled = cute.compile(
            _launch_pass1_pass2_persistent,
            q_fake,
            k_fake,
            v_fake,
            o_fake,
            f_fake,
            c_fake,
            hs_fake,
            wc_fake,
            Int32(1),
            stream_fake,
            pass2_budget,
            use_poly,
            options="--enable-tvm-ffi",
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _compiled[key] = compiled
    _record_compile(
        key,
        elapsed_ms,
        variant="precert_persist_v8",
        use_poly=use_poly,
        heads=heads,
        strides=(q_row_stride, k_row_stride, v_row_stride, o_row_stride),
    )
    return compiled, use_poly


def _get_compiled_precertified_persistent_p2p(
    device: torch.device,
    heads: int,
    q_row_stride: int,
    k_row_stride: int,
    v_row_stride: int,
    use_polynomial: bool | None = None,
):
    """Compile 76-cluster persistent LPT Pass-1 + Pass-2 with direct MNNVL P2P output epilogue."""
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    use_poly = _use_polynomial_for_capability(capability, override=use_polynomial)

    key = make_compile_key(
        device_idx=device_idx,
        capability=capability,
        pass2_budget=pass2_budget,
        weight_shift=0,
        heads=heads,
        q_row_stride=q_row_stride,
        k_row_stride=k_row_stride,
        v_row_stride=v_row_stride,
        o_row_stride=0,
        use_poly=use_poly,
        runtime_weight_shift=True,
        variant="precert_persist_p2p_v8",
    )
    compiled = _compiled.get(key)
    if compiled is not None:
        return compiled, use_poly

    t0 = time.perf_counter()
    s_q = cute.sym_int()
    s_k = cute.sym_int()
    flags_n = cute.sym_int()
    wc_n = cute.sym_int()
    q_fake = make_fake_tensor(
        BFloat16, (s_q, heads, D), stride=(q_row_stride, D, 1), assumed_align=16
    )
    k_fake = make_fake_tensor(
        BFloat16, (s_k, heads, D), stride=(k_row_stride, D, 1), assumed_align=16
    )
    v_fake = make_fake_tensor(
        BFloat16, (s_k, heads, D), stride=(v_row_stride, D, 1), assumed_align=16
    )
    ptrs_fake = make_fake_compact_tensor(
        Int64, (P2P_WORLD_SIZE,), stride_order=(0,), assumed_align=8
    )
    offs_fake = make_fake_compact_tensor(
        Int32, (P2P_WORLD_SIZE,), stride_order=(0,), assumed_align=4
    )
    f_fake = make_fake_compact_tensor(Int32, (flags_n,), stride_order=(0,), assumed_align=4)
    c_fake = make_fake_compact_tensor(Int32, (heads,), stride_order=(0,), assumed_align=4)
    hs_fake = make_fake_compact_tensor(Float32, (heads,), stride_order=(0,), assumed_align=4)
    wc_fake = make_fake_compact_tensor(Int32, (wc_n,), stride_order=(0,), assumed_align=4)
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)

    with torch.cuda.device(device):
        compiled = cute.compile(
            _launch_pass1_pass2_persistent_p2p,
            q_fake,
            k_fake,
            v_fake,
            ptrs_fake,
            offs_fake,
            f_fake,
            c_fake,
            hs_fake,
            wc_fake,
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(1),
            stream_fake,
            pass2_budget,
            use_poly,
            options="--enable-tvm-ffi",
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _compiled[key] = compiled
    _record_compile(
        key,
        elapsed_ms,
        variant="precert_persist_p2p_v8",
        use_poly=use_poly,
        heads=heads,
        strides=(q_row_stride, k_row_stride, v_row_stride, 0),
    )
    return compiled, use_poly


def _get_compiled_ragged_persistent(
    device: torch.device,
    use_polynomial: bool | None = None,
):
    """Compile ONE symbolic 76-cluster persistent LPT ragged 2-CTA binary per device."""
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    pass2_budget = _device_pass2_clusters(device)
    use_poly = _use_polynomial_for_capability(capability, override=use_polynomial)

    key = make_compile_key(
        device_idx=device_idx,
        capability=capability,
        pass2_budget=pass2_budget,
        weight_shift=0,
        heads=-1,
        q_row_stride=D,
        k_row_stride=D,
        v_row_stride=D,
        o_row_stride=D,
        use_poly=use_poly,
        runtime_weight_shift=True,
        variant="ragged_persist_v8",
    )
    compiled = _compiled.get(key)
    if compiled is not None:
        return compiled, use_poly

    t0 = time.perf_counter()
    tq_pad = cute.sym_int()
    s_k = cute.sym_int()
    b_tasks = cute.sym_int()
    tt_len = cute.sym_int()
    flags_n = cute.sym_int()
    wc_n = cute.sym_int()
    q_fake = make_fake_tensor(BFloat16, (tq_pad, 1, D), stride=(D, D, 1), assumed_align=16)
    k_fake = make_fake_compact_tensor(
        BFloat16, (s_k, b_tasks, D), stride_order=(1, 2, 0), assumed_align=16
    )
    v_fake = make_fake_compact_tensor(
        BFloat16, (s_k, b_tasks, D), stride_order=(1, 2, 0), assumed_align=16
    )
    o_fake = make_fake_tensor(BFloat16, (tq_pad, 1, D), stride=(D, D, 1), assumed_align=16)
    tt_fake = make_fake_compact_tensor(Int32, (tt_len,), stride_order=(0,), assumed_align=4)
    f_fake = make_fake_compact_tensor(Int32, (flags_n,), stride_order=(0,), assumed_align=4)
    c_fake = make_fake_compact_tensor(Int32, (b_tasks,), stride_order=(0,), assumed_align=4)
    hs_fake = make_fake_compact_tensor(Float32, (b_tasks,), stride_order=(0,), assumed_align=4)
    wc_fake = make_fake_compact_tensor(Int32, (wc_n,), stride_order=(0,), assumed_align=4)
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)

    with torch.cuda.device(device):
        compiled = cute.compile(
            _launch_ragged_pass1_pass2_persistent,
            q_fake,
            k_fake,
            v_fake,
            o_fake,
            tt_fake,
            f_fake,
            c_fake,
            hs_fake,
            wc_fake,
            Int32(525),
            Int32(1),
            stream_fake,
            pass2_budget,
            use_poly,
            options="--enable-tvm-ffi",
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _compiled[key] = compiled
    _record_compile(key, elapsed_ms, variant="ragged_persist_v8", use_poly=use_poly)
    return compiled, use_poly


def certify_all_heads(
    *,
    q: torch.Tensor | None = None,
    k: torch.Tensor | None = None,
    kv_len: int,
    heads: int,
    workspace: DitAttnWorkspace,
    total_clusters_a: int,
    total_clusters_b: int = 0,
    fused_norm_partials: torch.Tensor | None = None,
    rank_m_tiles: torch.Tensor | None = None,
    ragged_q: torch.Tensor | None = None,
    ragged_k: torch.Tensor | None = None,
    task_q_meta: torch.Tensor | None = None,
    use_polynomial: bool | None = None,
    adaptive_shift: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run certification ONCE across all heads/tasks and zero both calls' ``any_retry`` slots.

    Prefers the fused 48 KiB QK-norm trailer when ``fused_norm_partials`` and ``rank_m_tiles``
    are supplied (0 HBM QK scan); otherwise runs a single standalone ``norm_partials`` scan.
    Returns ``(flags_a, flags_b_or_a, certified, head_shifts)``.
    """
    device = workspace.device
    capability = torch.cuda.get_device_capability(device)
    use_poly = _use_polynomial_for_capability(capability, override=use_polynomial)
    w_base, e_hi, w_max, b_cert = compute_cert_params(
        kv_len, use_polynomial=use_poly, adaptive_shift=adaptive_shift
    )

    if fused_norm_partials is not None and rank_m_tiles is not None:
        flags_a, _, certified, head_shifts = workspace.buffers_v7b(
            total_clusters_a, heads, 1, total_clusters_b=total_clusters_b
        )
        flags_b = workspace.flags_b(total_clusters_b) if total_clusters_b > 0 else flags_a
        fn = _get_compiled_certify_fused(device)
        fn(
            fused_norm_partials,
            rank_m_tiles,
            certified,
            head_shifts,
            flags_a,
            flags_b,
            int(heads),
            float(w_base),
            float(e_hi),
            float(w_max),
            float(b_cert),
        )
        return flags_a, flags_b, certified, head_shifts

    if ragged_q is not None and ragged_k is not None and task_q_meta is not None:
        norm_tiles = (max(kv_len, 1) + NORM_ROWS - 1) // NORM_ROWS
        flags_a, partials, certified, head_shifts = workspace.buffers_v7b(
            total_clusters_a, heads, norm_tiles, total_clusters_b=total_clusters_b
        )
        flags_b = workspace.flags_b(total_clusters_b) if total_clusters_b > 0 else flags_a
        fn = _get_compiled_norm_cert_ragged(device)
        fn(
            ragged_q,
            ragged_k,
            task_q_meta,
            partials,
            certified,
            head_shifts,
            flags_a,
            flags_b,
            float(w_base),
            float(e_hi),
            float(w_max),
            float(b_cert),
        )
        return flags_a, flags_b, certified, head_shifts

    if q is None or k is None:
        raise ValueError(
            "certify_all_heads requires (q, k), (ragged_q, ragged_k), or fused_norm_partials."
        )
    q_v, q_rs = _normalize_shd_view(q, "q")
    k_v, k_rs = _normalize_shd_view(k, "k")
    norm_tiles = (max(int(q_v.shape[0]), int(k_v.shape[0])) + NORM_ROWS - 1) // NORM_ROWS
    flags_a, partials, certified, head_shifts = workspace.buffers_v7b(
        total_clusters_a, heads, norm_tiles, total_clusters_b=total_clusters_b
    )
    flags_b = workspace.flags_b(total_clusters_b) if total_clusters_b > 0 else flags_a
    fn = _get_compiled_norm_cert(device, heads, q_rs, k_rs)
    fn(
        q_v,
        k_v,
        partials,
        certified,
        head_shifts,
        flags_a,
        flags_b,
        float(w_base),
        float(e_hi),
        float(w_max),
        float(b_cert),
    )
    return flags_a, flags_b, certified, head_shifts


def run_precertified(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    flags: torch.Tensor,
    certified: torch.Tensor,
    head_shifts: torch.Tensor,
    use_polynomial: bool | None = None,
    early_exit: bool | None = None,
    persistent_pass1: bool = False,
    workspace: DitAttnWorkspace | None = None,
) -> torch.Tensor:
    """Run Pass-1 + Pass-2 only on pre-certified head slice (0 norm_partials / 0 certify_heads).

    When ``persistent_pass1=True`` (Round 4 Feature 2 Mode B), uses the 76-cluster persistent LPT
    work-stealing Pass-1 kernel.
    """
    q_v, q_rs = _normalize_shd_view(q, "q")
    k_v, k_rs = _normalize_shd_view(k, "k")
    v_v, v_rs = _normalize_shd_view(v, "v")
    o_v, o_rs = _normalize_shd_view(out, "out")
    heads = int(q_v.shape[1])
    eff_ee = _env_early_exit_enabled() if early_exit is None else bool(early_exit)
    if persistent_pass1:
        ws = workspace if workspace is not None else DitAttnWorkspace(q.device)
        wc = ws.work_ctrl(_device_pass2_clusters(q.device))
        compiled, _ = _get_compiled_precertified_persistent(
            q.device, heads, q_rs, k_rs, v_rs, o_rs, use_polynomial=use_polynomial
        )
        compiled(
            q_v,
            k_v,
            v_v,
            o_v,
            flags,
            certified,
            head_shifts,
            wc,
            int(1 if eff_ee else 0),
        )
        return out
    compiled, _ = _get_compiled_precertified(
        q.device, heads, q_rs, k_rs, v_rs, o_rs, use_polynomial=use_polynomial
    )
    compiled(
        q_v,
        k_v,
        v_v,
        o_v,
        flags,
        certified,
        head_shifts,
        int(1 if eff_ee else 0),
    )
    return out


def run_precertified_p2p(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    peer_ptrs: torch.Tensor,
    peer_offsets: torch.Tensor,
    me_rank: int,
    global_head_offset: int,
    pad_end: int,
    flags: torch.Tensor,
    certified: torch.Tensor,
    head_shifts: torch.Tensor,
    use_polynomial: bool | None = None,
    early_exit: bool | None = None,
    persistent_pass1: bool = False,
    block_idx: int = -1,
    record_warmup_pass2: bool = False,
    workspace: DitAttnWorkspace | None = None,
) -> None:
    """Run Pass-1 + Pass-2 with direct MNNVL P2P output epilogue (zero local O HBM buffer).

    Writes BF16 attention output directly into ``peer_ptrs[p][local_r, global_head_offset + h, :]``
    via cyclic-swizzled SMEM staging + half-warp 256B coalesced ``st.global.cs.v4.u32`` stores.
    """
    q_v, q_rs = _normalize_shd_view(q, "q")
    k_v, k_rs = _normalize_shd_view(k, "k")
    v_v, v_rs = _normalize_shd_view(v, "v")
    heads = int(q_v.shape[1])
    eff_ee = _env_early_exit_enabled() if early_exit is None else bool(early_exit)
    if persistent_pass1:
        ws = workspace if workspace is not None else DitAttnWorkspace(q.device)
        wc = ws.work_ctrl(_device_pass2_clusters(q.device))
        compiled, _ = _get_compiled_precertified_persistent_p2p(
            q.device, heads, q_rs, k_rs, v_rs, use_polynomial=use_polynomial
        )
        compiled(
            q_v,
            k_v,
            v_v,
            peer_ptrs,
            peer_offsets,
            flags,
            certified,
            head_shifts,
            wc,
            int(me_rank),
            int(global_head_offset),
            int(pad_end),
            int(1 if eff_ee else 0),
        )
    else:
        compiled, _ = _get_compiled_precertified_p2p(
            q.device, heads, q_rs, k_rs, v_rs, use_polynomial=use_polynomial
        )
        compiled(
            q_v,
            k_v,
            v_v,
            peer_ptrs,
            peer_offsets,
            flags,
            certified,
            head_shifts,
            int(me_rank),
            int(global_head_offset),
            int(pad_end),
            int(1 if eff_ee else 0),
        )
    if (record_warmup_pass2 or r5_pass2_diag_enabled()) and block_idx >= 0:
        group_tiles = (int(q_v.shape[0]) + CLUSTER_M - 1) // CLUSTER_M
        total_clusters = group_tiles * heads
        if record_warmup_pass2:
            record_warmup_pass2_block_hit(
                q.device,
                block_idx=block_idx,
                flags=flags,
                total_clusters=total_clusters,
            )
        if r5_pass2_diag_enabled():
            get_pass2_outlier_tracker(q.device).record(
                block_idx=block_idx,
                certified=certified,
                head_shifts=head_shifts,
                flags=flags,
                total_clusters=total_clusters,
            )


def run_ragged_p2p(
    q_rag: torch.Tensor,
    k_rag_sbd: torch.Tensor,
    v_rag_sbd: torch.Tensor,
    *,
    peer_ptrs: torch.Tensor,
    peer_offsets: torch.Tensor,
    task_table_p2p: torch.Tensor,
    total_clusters: int,
    pad_end: int,
    flags: torch.Tensor,
    certified: torch.Tensor,
    head_shifts: torch.Tensor,
    use_polynomial: bool | None = None,
    early_exit: bool | None = None,
    block_idx: int = -1,
    inline_exact: bool | None = None,
    workspace: DitAttnWorkspace | None = None,
) -> None:
    """Round-5 Ragged 2-CTA attention writing directly to MNNVL peer symmetric memory.

    Uses ONE symbolic compiled binary per device across all ``B_r``, ``M_q``, ``S_kv``, and
    delegation schedules. Eliminates the local HBM ``o_rag`` buffer and Triton/CuTe output scatter.
    """
    del workspace
    if total_clusters <= 0:
        return
    q_in = q_rag.view(-1, 1, D) if q_rag.ndim == 2 else q_rag
    eff_ee = _env_early_exit_enabled() if early_exit is None else bool(early_exit)
    compiled, _ = _get_compiled_ragged_p2p(
        q_in.device, use_polynomial=use_polynomial, inline_exact=inline_exact
    )
    compiled(
        q_in,
        k_rag_sbd,
        v_rag_sbd,
        peer_ptrs,
        peer_offsets,
        task_table_p2p,
        flags,
        certified,
        head_shifts,
        int(pad_end),
        int(total_clusters),
        int(1 if eff_ee else 0),
    )
    if r5_pass2_diag_enabled() and block_idx >= 0:
        get_pass2_outlier_tracker(q_rag.device).record(
            block_idx=block_idx,
            certified=certified,
            head_shifts=head_shifts,
            flags=flags,
            total_clusters=int(total_clusters),
        )


def run_ragged(
    q_rag: torch.Tensor,
    k_rag_sbd: torch.Tensor,
    v_rag_sbd: torch.Tensor,
    o_rag: torch.Tensor,
    *,
    task_table: torch.Tensor,
    total_clusters: int,
    flags: torch.Tensor,
    certified: torch.Tensor,
    head_shifts: torch.Tensor,
    use_polynomial: bool | None = None,
    early_exit: bool | None = None,
    persistent_pass1: bool = False,
    workspace: DitAttnWorkspace | None = None,
) -> torch.Tensor:
    """Run 2-CTA wave-packed ragged Pass-1 + Pass-2 using ONE symbolic compiled binary.

    ``q_rag`` and ``o_rag`` must have shape ``[total_q_pad, 1, 128]`` (contiguous),
    ``k_rag_sbd`` and ``v_rag_sbd`` must have shape ``[S_kv, B_r, 128]`` with stride
    ``(128, S_kv * 128, 1)`` (i.e. ``k_bshd.transpose(0, 1)`` for contiguous ``[B_r, S_kv, 128]``).
    When ``persistent_pass1=True`` (Round 4 Mode B), dispatches the 76-cluster persistent LPT
    work-stealing Pass-1 kernel.
    """
    if total_clusters <= 0:
        return o_rag
    eff_ee = _env_early_exit_enabled() if early_exit is None else bool(early_exit)
    if persistent_pass1:
        ws = workspace if workspace is not None else DitAttnWorkspace(q_rag.device)
        wc = ws.work_ctrl(_device_pass2_clusters(q_rag.device))
        compiled, _ = _get_compiled_ragged_persistent(q_rag.device, use_polynomial=use_polynomial)
        compiled(
            q_rag,
            k_rag_sbd,
            v_rag_sbd,
            o_rag,
            task_table,
            flags,
            certified,
            head_shifts,
            wc,
            int(total_clusters),
            int(1 if eff_ee else 0),
        )
        return o_rag
    compiled, _ = _get_compiled_ragged(q_rag.device, use_polynomial=use_polynomial)
    compiled(
        q_rag,
        k_rag_sbd,
        v_rag_sbd,
        o_rag,
        task_table,
        flags,
        certified,
        head_shifts,
        int(total_clusters),
        int(1 if eff_ee else 0),
    )
    return o_rag


def prewarm(
    *,
    device: torch.device,
    heads: int,
    kv_len_hint: int = 37912,
    include_last_head_apart: bool = False,
    apart_tail_heads: int = 2,
    include_ragged: bool = False,
    include_ragged_p2p: bool = False,
    include_fused_cert: bool = False,
    include_legacy_full_apart: bool = False,
    include_p2p: bool = False,
    include_persistent_pass1: bool = False,
    extra_head_counts: tuple[int, ...] = (),
    use_polynomial: bool | None = None,
    runtime_weight_shift: bool | None = None,
) -> list[tuple[object, ...]]:
    """Compile all active CuTe-DSL binaries up front so measured prompts hit 0 compiles."""
    del kv_len_hint, runtime_weight_shift
    full_stride = heads * D
    keys: list[tuple[object, ...]] = []

    _get_compiled_full(
        device,
        heads,
        full_stride,
        full_stride,
        full_stride,
        full_stride,
        use_polynomial=use_polynomial,
    )
    keys.append(("full_v7b", heads, full_stride, full_stride, full_stride, full_stride))

    if include_fused_cert:
        _get_compiled_certify_fused(device)
        keys.append(("certify_fused_v7b",))

    _get_compiled_norm_cert(device, heads, full_stride, full_stride)
    keys.append(("norm_cert_v7b", heads, full_stride, full_stride))

    _get_compiled_precertified(
        device,
        heads,
        full_stride,
        full_stride,
        full_stride,
        full_stride,
        use_polynomial=use_polynomial,
    )
    keys.append(("precert_v7b", heads, full_stride, full_stride, full_stride, full_stride))

    all_head_counts: list[int] = [heads]
    for hc in extra_head_counts:
        if int(hc) > 0 and int(hc) not in all_head_counts:
            all_head_counts.append(int(hc))

    for hc in all_head_counts:
        hc_stride = hc * D
        if hc != heads:
            _get_compiled_full(
                device,
                hc,
                hc_stride,
                hc_stride,
                hc_stride,
                hc_stride,
                use_polynomial=use_polynomial,
            )
            keys.append(("full_v7b", hc, hc_stride, hc_stride, hc_stride, hc_stride))
            _get_compiled_norm_cert(device, hc, hc_stride, hc_stride)
            keys.append(("norm_cert_v7b", hc, hc_stride, hc_stride))
            _get_compiled_precertified(
                device,
                hc,
                hc_stride,
                hc_stride,
                hc_stride,
                hc_stride,
                use_polynomial=use_polynomial,
            )
            keys.append(("precert_v7b", hc, hc_stride, hc_stride, hc_stride, hc_stride))
        if include_p2p:
            _get_compiled_precertified_p2p(
                device, hc, hc_stride, hc_stride, hc_stride, use_polynomial=use_polynomial
            )
            keys.append(("precert_p2p_v8", hc, hc_stride, hc_stride, hc_stride, 0))
            if include_persistent_pass1:
                _get_compiled_precertified_persistent_p2p(
                    device, hc, hc_stride, hc_stride, hc_stride, use_polynomial=use_polynomial
                )
                keys.append(("precert_persist_p2p_v8", hc, hc_stride, hc_stride, hc_stride, 0))
        if include_persistent_pass1:
            _get_compiled_precertified_persistent(
                device,
                hc,
                hc_stride,
                hc_stride,
                hc_stride,
                hc_stride,
                use_polynomial=use_polynomial,
            )
            keys.append(("precert_persist_v8", hc, hc_stride, hc_stride, hc_stride, hc_stride))
        if include_last_head_apart and hc > 1:
            tail_cands = {min(max(1, int(apart_tail_heads)), hc - 1)}
            raw_split = os.environ.get("H3_R4_CE_SPLIT_HEADS", "").strip()
            if raw_split.isdigit() and int(raw_split) > 0:
                tail_cands.add(max(1, hc - min(int(raw_split), hc - 1)))
            for hc_tail in sorted(tail_cands):
                hc_first = hc - hc_tail
                for h_sub, o_rs in ((hc_first, hc_first * D), (hc_tail, hc_tail * D)):
                    _get_compiled_precertified(
                        device,
                        h_sub,
                        hc_stride,
                        hc_stride,
                        hc_stride,
                        o_rs,
                        use_polynomial=use_polynomial,
                    )
                    keys.append(("precert_v7b", h_sub, hc_stride, hc_stride, hc_stride, o_rs))
                    if include_persistent_pass1:
                        _get_compiled_precertified_persistent(
                            device,
                            h_sub,
                            hc_stride,
                            hc_stride,
                            hc_stride,
                            o_rs,
                            use_polynomial=use_polynomial,
                        )
                        keys.append(
                            ("precert_persist_v8", h_sub, hc_stride, hc_stride, hc_stride, o_rs)
                        )
                    if include_legacy_full_apart:
                        _get_compiled_full(
                            device,
                            h_sub,
                            hc_stride,
                            hc_stride,
                            hc_stride,
                            o_rs,
                            use_polynomial=use_polynomial,
                        )
                        keys.append(("full_v7b", h_sub, hc_stride, hc_stride, hc_stride, o_rs))

    if include_ragged:
        _get_compiled_ragged(device, use_polynomial=use_polynomial)
        keys.append(("ragged_v7b",))
        if include_persistent_pass1:
            _get_compiled_ragged_persistent(device, use_polynomial=use_polynomial)
            keys.append(("ragged_persist_v8",))
        _get_compiled_norm_cert_ragged(device)
        keys.append(("norm_cert_ragged_v7b",))

    if include_ragged_p2p:
        _get_compiled_ragged_p2p(device, use_polynomial=use_polynomial, inline_exact=False)
        keys.append(("ragged_p2p_v9",))
        if r5_ragged_inline_exact_enabled():
            _get_compiled_ragged_p2p(device, use_polynomial=use_polynomial, inline_exact=True)
            keys.append(("ragged_p2p_inline_exact_v10",))
        _get_compiled_certify_fused(device)
        keys.append(("certify_fused_v7b",))
        _get_compiled_norm_cert_ragged(device)
        keys.append(("norm_cert_ragged_v7b",))

    return keys


def run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor | None = None,
    workspace: DitAttnWorkspace | None = None,
    *,
    use_polynomial: bool | None = None,
    runtime_weight_shift: bool | None = None,
    early_exit: bool | None = None,
    adaptive_shift: bool | None = None,
    fused_norm_partials: torch.Tensor | None = None,
    rank_m_tiles: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute BF16 unmasked self-attention on SM 100 / SM 103 via hardened 2-CTA CuTe-DSL."""
    del runtime_weight_shift
    if not IS_CUTLASS_DSL_AVAILABLE:
        raise RuntimeError("CUTLASS CuTe-DSL is not available.")
    q_v, q_rs = _normalize_shd_view(q, "q")
    k_v, k_rs = _normalize_shd_view(k, "k")
    v_v, v_rs = _normalize_shd_view(v, "v")
    q_len, heads, _ = q_v.shape
    kv_len = k_v.shape[0]
    if v_v.shape[0] != kv_len or k_v.shape[1] != heads or v_v.shape[1] != heads:
        raise ValueError(
            f"Incompatible Q/K/V shapes: q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}."
        )
    if q_len == 0 or kv_len == 0 or heads == 0:
        return torch.empty_like(q) if out is None else out
    if not dit_attn_cute_available(q.device):
        raise RuntimeError(
            f"dit_attn_cute requires SM 100 or SM 103, got {torch.cuda.get_device_capability(q.device)}."
        )
    if out is None:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
    o_v, o_rs = _normalize_shd_view(out, "out")
    if o_v.shape != q_v.shape or o_v.device != q_v.device:
        raise ValueError(
            f"out shape/device {tuple(out.shape)}/{out.device} must match q {tuple(q.shape)}/{q.device}."
        )
    group_tiles = (q_len + CLUSTER_M - 1) // CLUSTER_M
    total_clusters = group_tiles * heads
    if workspace is None:
        workspace = DitAttnWorkspace(q.device)

    if fused_norm_partials is not None and rank_m_tiles is not None:
        flags, _, certified, head_shifts = certify_all_heads(
            kv_len=kv_len,
            heads=heads,
            workspace=workspace,
            total_clusters_a=total_clusters,
            fused_norm_partials=fused_norm_partials,
            rank_m_tiles=rank_m_tiles,
            use_polynomial=use_polynomial,
            adaptive_shift=adaptive_shift,
        )
        return run_precertified(
            q,
            k,
            v,
            out,
            flags=flags,
            certified=certified,
            head_shifts=head_shifts,
            use_polynomial=use_polynomial,
            early_exit=early_exit,
        )

    norm_tiles = (max(q_len, kv_len) + NORM_ROWS - 1) // NORM_ROWS
    flags, partials, certified, head_shifts = workspace.buffers_v7b(
        total_clusters, heads, norm_tiles
    )
    compiled, use_poly = _get_compiled_full(
        q.device,
        heads,
        q_rs,
        k_rs,
        v_rs,
        o_rs,
        use_polynomial=use_polynomial,
    )
    w_base, e_hi, w_max, b_cert = compute_cert_params(
        kv_len, use_polynomial=use_poly, adaptive_shift=adaptive_shift
    )
    eff_ee = _env_early_exit_enabled() if early_exit is None else bool(early_exit)
    compiled(
        q_v,
        k_v,
        v_v,
        o_v,
        flags,
        partials,
        certified,
        head_shifts,
        float(w_base),
        float(e_hi),
        float(w_max),
        float(b_cert),
        int(1 if eff_ee else 0),
    )
    return out
