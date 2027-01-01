# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 (4x GB300 NVLink-5 / NVLS) Zero-Fence Lamport Prefill Collectives + RMSNorm.

Implements Step-5 prefill collectives for ``T > 128`` (up to ``8192+``), ``H = 4096``, BF16
activations with FP32 residual accumulation and Zero-Centred RMSNorm
``y = (1 + w) * h * rsqrt(mean(h^2) + eps)``:

  1. ``Step5PrefillDep4RsLamportCute``:
     DEP4 Reduce-Scatter + rank-local Shared-Expert + FP32 Residual + Zero-Centred RMSNorm.
     Zero local staging copy, zero ``st.release.sys`` / ``MEMBAR.SYS`` fences on single-chunk
     prefill, ring-rotated direct P2P push, 16 B SWAR vector polling with immediate local L2
     self-clean, fixed rank-order (0, 1, 2, 3) exact FP32 accumulation, and ``valid_rows``
     guarding for DP-padded batches (including ``valid_rows == 0`` idle DP ranks).

  2. ``Step5PrefillTp4Ar2StageLamportCute``:
     TP4 2-Stage All-Reduce + optional pre-AR Shared-Expert partial + FP32 Residual +
     Zero-Centred RMSNorm. Overlapped 3-stage pipeline (P2P push || exact FP32 reduce +
     NVSwitch ``multimem.st`` or P2P broadcast + own-quarter RMSNorm || 3-peer RMSNorm).
     Produces bit-exact identical outputs across all 4 TP ranks.

  3. ``Step5PrefillTp4Ar1StageLamportCute``:
     TP4 1-Stage Multicast-Push + Local-L2 Exact-FP32 Reduce + RMSNorm for small-to-medium
     prefill ablation or strict-FP32 TP4 prefill verification.

Supports both TRT-LLM native ``Mapping`` initialization (via CUDA Fabric VMM + NVSwitch
``cuMulticast`` with automatic ``IpcMemory`` P2P fallback — works under both MPI and non-MPI
distributed runtimes) and PyTorch ``torch.distributed._symmetric_memory`` for standalone tests.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Optional

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from tensorrt_llm._ipc_utils import IpcMemory, can_access_peer
from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm.mapping import Mapping

from .step5_elementwise_cute import _dev_anchor

WORLD = 4
HIDDEN = 4096
THREADS = 256  # 256 threads * 16 BF16/thread = 4096 (exact 1 row per CTA)
WARPS = THREADS // 32

ROW_BYTES_BF16 = HIDDEN * 2  # 8192 B
ROW_BYTES_FP32 = HIDDEN * 4  # 16384 B

# Zero-fence Lamport workspace geometry:
# 3 slots x 4 rank-quarters x 2048 rows/rank x 8 KiB = 192 MiB per buffer.
# DEP4 allocates sym_in only (192 MiB); TP4 allocates sym_in + sym_ar (384 MiB).
LAMPORT_SLOTS = 3
LAMPORT_CHUNK_RPR = 2048
LAMPORT_CHUNK_1STAGE = 1024
LAMPORT_Q_BYTES = LAMPORT_CHUNK_RPR * ROW_BYTES_BF16  # 16 MiB per quarter
LAMPORT_SLOT_BYTES = WORLD * LAMPORT_Q_BYTES  # 64 MiB per slot
LAMPORT_MAX_CTAS = 608  # supports up to 4 CTAs/SM on 152-SM GB300

BARRIER_SIG_BYTES = 512
NEG_ZERO_U32 = -2147450880  # 0x80008000 = packed (-0.0bf16, -0.0bf16)
_SPIN_LIMIT = 4_000_000_000  # Watchdog trap (~10-20s) to fail loudly instead of hanging GPU


# ---------------------------------------------------------------------------
# Low-level PTX primitives (SM103 NVLink-5 + NVSwitch-5)
# ---------------------------------------------------------------------------


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _asm(ret_ty, args, ptx, constraints, loc, ip, side_effects: bool = True):
    return _llvm.inline_asm(
        ret_ty,
        args,
        ptx,
        constraints,
        has_side_effects=side_effects,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


def _struct(n: int, elem_ty):
    return _llvm.StructType.get_literal([elem_ty] * n)


def _unpack(res, n: int, wrap_cls, elem_ty, loc, ip):
    return tuple(wrap_cls(_llvm.extractvalue(elem_ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ldg_v4_u32(addr: Int64, *, loc=None, ip=None):
    i32 = T.i32()
    res = _asm(
        _struct(4, i32),
        [_v(addr, loc, ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side_effects=False,
    )
    return _unpack(res, 4, Int32, i32, loc, ip)


@dsl_user_op
def _ldg_v4_f32(addr: Int64, *, loc=None, ip=None):
    f32 = T.f32()
    res = _asm(
        _struct(4, f32),
        [_v(addr, loc, ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
        side_effects=False,
    )
    return _unpack(res, 4, Float32, f32, loc, ip)


@dsl_user_op
def _ld_v4_f32(addr: Int64, *, loc=None, ip=None):
    """Read-write coherent 16 B FP32 global load (used for in-place FP32 residual)."""
    f32 = T.f32()
    res = _asm(
        _struct(4, f32),
        [_v(addr, loc, ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
        side_effects=True,
    )
    return _unpack(res, 4, Float32, f32, loc, ip)


@dsl_user_op
def _st_v4_u32(
    addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(w0, loc, ip), _v(w1, loc, ip), _v(w2, loc, ip), _v(w3, loc, ip)],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _st_v4_f32(
    addr: Int64, f0: Float32, f1: Float32, f2: Float32, f3: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(f0, loc, ip), _v(f1, loc, ip), _v(f2, loc, ip), _v(f3, loc, ip)],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        loc,
        ip,
    )


@dsl_user_op
def _st_relaxed_sys_v4_b32(
    addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None
) -> None:
    """Zero-fence relaxed system-scope 16 B peer store (direct NVLink-5 push to peer L2)."""
    _asm(
        None,
        [_v(addr, loc, ip), _v(w0, loc, ip), _v(w1, loc, ip), _v(w2, loc, ip), _v(w3, loc, ip)],
        "st.relaxed.sys.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _multimem_st_relaxed_sys_v4_f32(
    mc_addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None
) -> None:
    """Zero-fence NVSwitch-5 hardware multicast store broadcasting 16 B to all 4 GPUs in 1 TX."""
    _asm(
        None,
        [_v(mc_addr, loc, ip), _v(w0, loc, ip), _v(w1, loc, ip), _v(w2, loc, ip), _v(w3, loc, ip)],
        "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _fence_acq_rel_sys(*, loc=None, ip=None) -> None:
    """System-scope acquire/release fence used only between multi-chunk ring wrap steps."""
    _asm(None, [], "fence.acq_rel.sys;", "~{memory}", loc, ip)


@dsl_user_op
def _sanitize_neg_zero_bf16x2(w: Int32, zero: Int32, *, loc=None, ip=None) -> Int32:
    """Map -0.0bf16 (0x8000) -> +0.0bf16 (0x0000) in 1 cycle via IEEE-754 x + (+0.0)."""
    return Int32(
        _asm(
            T.i32(),
            [_v(w, loc, ip), _v(zero, loc, ip)],
            "add.rn.bf16x2 $0, $1, $2;",
            "=r,r,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _poll_lamport_and_clean_v4_u32(
    addr: Int64, neg_zero: Int32, tag: cutlass.Constexpr[str] = "LP", *, loc=None, ip=None
):
    """Poll 16 B (8 BF16 lanes) via ld.volatile until NO lane is -0.0 (0x8000), then self-clean."""
    i32 = T.i32()
    res = _asm(
        _struct(4, i32),
        [_v(addr, loc, ip), _v(neg_zero, loc, ip)],
        "{\n"
        ".reg .u32 x0, x1, x2, x3, t0, t1, t2, t3, n0, n1, n2, n3, sp;\n"
        ".reg .pred p_wait, p_trap;\n"
        "mov.u32 sp, 0;\n"
        f"L_{tag}:\n"
        "ld.volatile.global.v4.u32 {$0, $1, $2, $3}, [$4];\n"
        "xor.b32 x0, $0, 0x80008000; sub.u32 t0, x0, 0x00010001; not.b32 n0, x0; and.b32 t0, t0, n0;\n"
        "xor.b32 x1, $1, 0x80008000; sub.u32 t1, x1, 0x00010001; not.b32 n1, x1; and.b32 t1, t1, n1;\n"
        "xor.b32 x2, $2, 0x80008000; sub.u32 t2, x2, 0x00010001; not.b32 n2, x2; and.b32 t2, t2, n2;\n"
        "xor.b32 x3, $3, 0x80008000; sub.u32 t3, x3, 0x00010001; not.b32 n3, x3; and.b32 t3, t3, n3;\n"
        "or.b32 t0, t0, t1; or.b32 t2, t2, t3; or.b32 t0, t0, t2;\n"
        "and.b32 t0, t0, 0x80008000;\n"
        "setp.ne.u32 p_wait, t0, 0;\n"
        f"@!p_wait bra L_{tag}_DONE;\n"
        f"add.u32 sp, sp, 1; setp.gt.u32 p_trap, sp, {_SPIN_LIMIT}; @p_trap trap;\n"
        f"bra L_{tag};\n"
        f"L_{tag}_DONE:\n"
        "st.relaxed.sys.global.v4.b32 [$4], {$5, $5, $5, $5};\n"
        "}\n",
        "=r,=r,=r,=r,l,r,~{memory}",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, i32, loc, ip)


@dsl_user_op
def _bf16x2_to_f32x2(packed: Int32, *, loc=None, ip=None):
    f32 = T.f32()
    res = _asm(
        _struct(2, f32),
        [_v(packed, loc, ip)],
        "{\n"
        ".reg .b32 lo, hi;\n"
        "shl.b32 lo, $2, 16;\n"
        "and.b32 hi, $2, 0xFFFF0000;\n"
        "mov.b32 $0, lo;\n"
        "mov.b32 $1, hi;\n"
        "}\n",
        "=f,=f,r",
        loc,
        ip,
        side_effects=False,
    )
    return _unpack(res, 2, Float32, f32, loc, ip)


@dsl_user_op
def _f32x2_to_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(a, loc, ip), _v(b, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _st_release_sys_u32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.release.sys.global.u32 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _ld_b32_volatile(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(addr, loc, ip)],
            "ld.volatile.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_b32_volatile(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.volatile.global.u32 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _poll3_flags_ge(
    addr0: Int64,
    addr1: Int64,
    addr2: Int64,
    target: Int32,
    tag: cutlass.Constexpr[str] = "P",
    *,
    loc=None,
    ip=None,
) -> None:
    _asm(
        None,
        [_v(addr0, loc, ip), _v(addr1, loc, ip), _v(addr2, loc, ip), _v(target, loc, ip)],
        "{\n"
        ".reg .u32 v0, v1, v2;\n"
        ".reg .pred p0, p1, p2;\n"
        f"L_{tag}_0:\n"
        "ld.acquire.sys.global.u32 v0, [$0];\n"
        "setp.lt.u32 p0, v0, $3;\n"
        f"@p0 bra L_{tag}_0;\n"
        f"L_{tag}_1:\n"
        "ld.acquire.sys.global.u32 v1, [$1];\n"
        "setp.lt.u32 p1, v1, $3;\n"
        f"@p1 bra L_{tag}_1;\n"
        f"L_{tag}_2:\n"
        "ld.acquire.sys.global.u32 v2, [$2];\n"
        "setp.lt.u32 p2, v2, $3;\n"
        f"@p2 bra L_{tag}_2;\n"
        "}\n",
        "l,l,l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _shfl_xor_f32(val: Float32, mask: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(val, loc, ip), _v(mask, loc, ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _rsqrt_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(val, loc, ip)],
            "rsqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            loc,
            ip,
            side_effects=False,
        )
    )


# ---------------------------------------------------------------------------
# Fused Row Epilogue: (+ optional post-collective Shared) + Residual + RMSNorm
# ---------------------------------------------------------------------------


@cute.jit
def _add_bf16x2_pair_sanitized(a: Int32, b: Int32, zero: Int32) -> Int32:
    u0, u1 = _bf16x2_to_f32x2(a)
    v0, v1 = _bf16x2_to_f32x2(b)
    return _sanitize_neg_zero_bf16x2(_f32x2_to_bf16x2(u0 + v0, u1 + v1), zero)


@cute.jit
def _fused_res_rmsnorm_row16(
    row_idx: Int32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    s_sums,
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
    s4: Float32,
    s5: Float32,
    s6: Float32,
    s7: Float32,
    s8: Float32,
    s9: Float32,
    s10: Float32,
    s11: Float32,
    s12: Float32,
    s13: Float32,
    s14: Float32,
    s15: Float32,
    shared_base: Int64,
    res_in_base: Int64,
    res_out_base: Int64,
    norm_w_base: Int64,
    norm_out_base: Int64,
    eps: Float32,
    add_shared_after: cutlass.Constexpr[bool],
    res_fp32: cutlass.Constexpr[bool],
) -> None:
    row_bf16 = Int64(row_idx) * Int64(ROW_BYTES_BF16) + Int64(tid) * Int64(32)
    w_fp32 = Int64(tid) * Int64(64)

    if const_expr(add_shared_after):
        sh0, sh1, sh2, sh3 = _ldg_v4_u32(shared_base + row_bf16)
        sh4, sh5, sh6, sh7 = _ldg_v4_u32(shared_base + row_bf16 + Int64(16))
        a0, a1 = _bf16x2_to_f32x2(sh0)
        a2, a3 = _bf16x2_to_f32x2(sh1)
        a4, a5 = _bf16x2_to_f32x2(sh2)
        a6, a7 = _bf16x2_to_f32x2(sh3)
        a8, a9 = _bf16x2_to_f32x2(sh4)
        a10, a11 = _bf16x2_to_f32x2(sh5)
        a12, a13 = _bf16x2_to_f32x2(sh6)
        a14, a15 = _bf16x2_to_f32x2(sh7)
        s0, s1, s2, s3 = s0 + a0, s1 + a1, s2 + a2, s3 + a3
        s4, s5, s6, s7 = s4 + a4, s5 + a5, s6 + a6, s7 + a7
        s8, s9, s10, s11 = s8 + a8, s9 + a9, s10 + a10, s11 + a11
        s12, s13, s14, s15 = s12 + a12, s13 + a13, s14 + a14, s15 + a15

    if const_expr(res_fp32):
        row_fp32 = Int64(row_idx) * Int64(ROW_BYTES_FP32) + w_fp32
        b0, b1, b2, b3 = _ld_v4_f32(res_in_base + row_fp32)
        b4, b5, b6, b7 = _ld_v4_f32(res_in_base + row_fp32 + Int64(16))
        b8, b9, b10, b11 = _ld_v4_f32(res_in_base + row_fp32 + Int64(32))
        b12, b13, b14, b15 = _ld_v4_f32(res_in_base + row_fp32 + Int64(48))

        h0, h1, h2, h3 = s0 + b0, s1 + b1, s2 + b2, s3 + b3
        h4, h5, h6, h7 = s4 + b4, s5 + b5, s6 + b6, s7 + b7
        h8, h9, h10, h11 = s8 + b8, s9 + b9, s10 + b10, s11 + b11
        h12, h13, h14, h15 = s12 + b12, s13 + b13, s14 + b14, s15 + b15

        _st_v4_f32(res_out_base + row_fp32, h0, h1, h2, h3)
        _st_v4_f32(res_out_base + row_fp32 + Int64(16), h4, h5, h6, h7)
        _st_v4_f32(res_out_base + row_fp32 + Int64(32), h8, h9, h10, h11)
        _st_v4_f32(res_out_base + row_fp32 + Int64(48), h12, h13, h14, h15)
    else:
        r0, r1, r2, r3 = _ldg_v4_u32(res_in_base + row_bf16)
        r4, r5, r6, r7 = _ldg_v4_u32(res_in_base + row_bf16 + Int64(16))
        b0, b1 = _bf16x2_to_f32x2(r0)
        b2, b3 = _bf16x2_to_f32x2(r1)
        b4, b5 = _bf16x2_to_f32x2(r2)
        b6, b7 = _bf16x2_to_f32x2(r3)
        b8, b9 = _bf16x2_to_f32x2(r4)
        b10, b11 = _bf16x2_to_f32x2(r5)
        b12, b13 = _bf16x2_to_f32x2(r6)
        b14, b15 = _bf16x2_to_f32x2(r7)

        h0, h1, h2, h3 = s0 + b0, s1 + b1, s2 + b2, s3 + b3
        h4, h5, h6, h7 = s4 + b4, s5 + b5, s6 + b6, s7 + b7
        h8, h9, h10, h11 = s8 + b8, s9 + b9, s10 + b10, s11 + b11
        h12, h13, h14, h15 = s12 + b12, s13 + b13, s14 + b14, s15 + b15

        _st_v4_u32(
            res_out_base + row_bf16,
            _f32x2_to_bf16x2(h0, h1),
            _f32x2_to_bf16x2(h2, h3),
            _f32x2_to_bf16x2(h4, h5),
            _f32x2_to_bf16x2(h6, h7),
        )
        _st_v4_u32(
            res_out_base + row_bf16 + Int64(16),
            _f32x2_to_bf16x2(h8, h9),
            _f32x2_to_bf16x2(h10, h11),
            _f32x2_to_bf16x2(h12, h13),
            _f32x2_to_bf16x2(h14, h15),
        )

    sq = (
        h0 * h0
        + h1 * h1
        + h2 * h2
        + h3 * h3
        + h4 * h4
        + h5 * h5
        + h6 * h6
        + h7 * h7
        + h8 * h8
        + h9 * h9
        + h10 * h10
        + h11 * h11
        + h12 * h12
        + h13 * h13
        + h14 * h14
        + h15 * h15
    )
    sq = sq + _shfl_xor_f32(sq, Int32(16))
    sq = sq + _shfl_xor_f32(sq, Int32(8))
    sq = sq + _shfl_xor_f32(sq, Int32(4))
    sq = sq + _shfl_xor_f32(sq, Int32(2))
    sq = sq + _shfl_xor_f32(sq, Int32(1))
    if lane == Int32(0):
        s_sums[warp] = sq
    cute.arch.sync_threads()

    tot = Float32(0.0)
    for w in cutlass.range_constexpr(WARPS):
        tot = tot + s_sums[w]
    inv_rms = _rsqrt_f32(tot * Float32(1.0 / HIDDEN) + eps)

    w0, w1, w2, w3 = _ldg_v4_f32(norm_w_base + w_fp32)
    w4, w5, w6, w7 = _ldg_v4_f32(norm_w_base + w_fp32 + Int64(16))
    w8, w9, w10, w11 = _ldg_v4_f32(norm_w_base + w_fp32 + Int64(32))
    w12, w13, w14, w15 = _ldg_v4_f32(norm_w_base + w_fp32 + Int64(48))
    one = Float32(1.0)
    _st_v4_u32(
        norm_out_base + row_bf16,
        _f32x2_to_bf16x2(h0 * inv_rms * (one + w0), h1 * inv_rms * (one + w1)),
        _f32x2_to_bf16x2(h2 * inv_rms * (one + w2), h3 * inv_rms * (one + w3)),
        _f32x2_to_bf16x2(h4 * inv_rms * (one + w4), h5 * inv_rms * (one + w5)),
        _f32x2_to_bf16x2(h6 * inv_rms * (one + w6), h7 * inv_rms * (one + w7)),
    )
    _st_v4_u32(
        norm_out_base + row_bf16 + Int64(16),
        _f32x2_to_bf16x2(h8 * inv_rms * (one + w8), h9 * inv_rms * (one + w9)),
        _f32x2_to_bf16x2(h10 * inv_rms * (one + w10), h11 * inv_rms * (one + w11)),
        _f32x2_to_bf16x2(h12 * inv_rms * (one + w12), h13 * inv_rms * (one + w13)),
        _f32x2_to_bf16x2(h14 * inv_rms * (one + w14), h15 * inv_rms * (one + w15)),
    )


@cute.jit
def _sum4_bf16x16_exact_fp32_lr(
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    b0,
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
    b7,
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    c6,
    c7,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
):
    """Exact FP32 4-way sum in strict left-to-right rank order (((r0+r1)+r2)+r3)."""
    u0, u1 = _bf16x2_to_f32x2(a0)
    v0, v1 = _bf16x2_to_f32x2(b0)
    x0, x1 = _bf16x2_to_f32x2(c0)
    y0, y1 = _bf16x2_to_f32x2(d0)
    s0, s1 = ((u0 + v0) + x0) + y0, ((u1 + v1) + x1) + y1

    u0, u1 = _bf16x2_to_f32x2(a1)
    v0, v1 = _bf16x2_to_f32x2(b1)
    x0, x1 = _bf16x2_to_f32x2(c1)
    y0, y1 = _bf16x2_to_f32x2(d1)
    s2, s3 = ((u0 + v0) + x0) + y0, ((u1 + v1) + x1) + y1

    u0, u1 = _bf16x2_to_f32x2(a2)
    v0, v1 = _bf16x2_to_f32x2(b2)
    x0, x1 = _bf16x2_to_f32x2(c2)
    y0, y1 = _bf16x2_to_f32x2(d2)
    s4, s5 = ((u0 + v0) + x0) + y0, ((u1 + v1) + x1) + y1

    u0, u1 = _bf16x2_to_f32x2(a3)
    v0, v1 = _bf16x2_to_f32x2(b3)
    x0, x1 = _bf16x2_to_f32x2(c3)
    y0, y1 = _bf16x2_to_f32x2(d3)
    s6, s7 = ((u0 + v0) + x0) + y0, ((u1 + v1) + x1) + y1

    u0, u1 = _bf16x2_to_f32x2(a4)
    v0, v1 = _bf16x2_to_f32x2(b4)
    x0, x1 = _bf16x2_to_f32x2(c4)
    y0, y1 = _bf16x2_to_f32x2(d4)
    s8, s9 = ((u0 + v0) + x0) + y0, ((u1 + v1) + x1) + y1

    u0, u1 = _bf16x2_to_f32x2(a5)
    v0, v1 = _bf16x2_to_f32x2(b5)
    x0, x1 = _bf16x2_to_f32x2(c5)
    y0, y1 = _bf16x2_to_f32x2(d5)
    s10, s11 = ((u0 + v0) + x0) + y0, ((u1 + v1) + x1) + y1

    u0, u1 = _bf16x2_to_f32x2(a6)
    v0, v1 = _bf16x2_to_f32x2(b6)
    x0, x1 = _bf16x2_to_f32x2(c6)
    y0, y1 = _bf16x2_to_f32x2(d6)
    s12, s13 = ((u0 + v0) + x0) + y0, ((u1 + v1) + x1) + y1

    u0, u1 = _bf16x2_to_f32x2(a7)
    v0, v1 = _bf16x2_to_f32x2(b7)
    x0, x1 = _bf16x2_to_f32x2(c7)
    y0, y1 = _bf16x2_to_f32x2(d7)
    s14, s15 = ((u0 + v0) + x0) + y0, ((u1 + v1) + x1) + y1
    return s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15


# ---------------------------------------------------------------------------
# Lightweight 4-GPU Cross-Rank Barrier (for skew-free benchmarking)
# ---------------------------------------------------------------------------


class Step5GpuBarrierCute:
    def __init__(self, rank: int):
        self.rank = int(rank)
        self.peers = tuple((rank + s) % WORLD for s in (1, 2, 3))

    @cute.jit
    def __call__(
        self,
        sig_self: Int64,
        sig_p0: Int64,
        sig_p1: Int64,
        sig_p2: Int64,
        ep_addr: Int64,
        stream: cuda_drv.CUstream,
    ) -> None:
        self.kernel(sig_self, sig_p0, sig_p1, sig_p2, ep_addr).launch(
            grid=[1, 1, 1], block=[32, 1, 1], stream=stream
        )

    @cute.jit
    def run_tvm_ffi(
        self,
        _dev_anchor: cute.Tensor,
        sig_self: Int64,
        sig_p0: Int64,
        sig_p1: Int64,
        sig_p2: Int64,
        ep_addr: Int64,
        stream: cuda_drv.CUstream,
    ) -> None:
        self(sig_self, sig_p0, sig_p1, sig_p2, ep_addr, stream)

    @cute.kernel
    def kernel(
        self, sig_self: Int64, sig_p0: Int64, sig_p1: Int64, sig_p2: Int64, ep_addr: Int64
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        p0, p1, p2 = self.peers
        my_rank: cutlass.Constexpr = self.rank
        if tid == Int32(0):
            ep = _ld_b32_volatile(ep_addr) + Int32(1)
            _st_b32_volatile(ep_addr, ep)
            _st_release_sys_u32(sig_p0 + Int64(my_rank * 4), ep)
            _st_release_sys_u32(sig_p1 + Int64(my_rank * 4), ep)
            _st_release_sys_u32(sig_p2 + Int64(my_rank * 4), ep)
            _poll3_flags_ge(
                sig_self + Int64(p0 * 4),
                sig_self + Int64(p1 * 4),
                sig_self + Int64(p2 * 4),
                ep,
                tag="GBAR",
            )


Step5GpuBarrierCute.kernel.set_name_prefix(
    Step5GpuBarrierCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# Modular Zero-Fence Lamport Row Primitives
# ---------------------------------------------------------------------------


@cute.jit
def _load_bf16x16_optional_shared(
    row_off: Int64,
    inp_base: Int64,
    shared_base: Int64,
    zero: Int32,
    add_shared_pre: cutlass.Constexpr[bool],
):
    a0, a1, a2, a3 = _ldg_v4_u32(inp_base + row_off)
    a4, a5, a6, a7 = _ldg_v4_u32(inp_base + row_off + Int64(16))
    if const_expr(add_shared_pre):
        sh0, sh1, sh2, sh3 = _ldg_v4_u32(shared_base + row_off)
        sh4, sh5, sh6, sh7 = _ldg_v4_u32(shared_base + row_off + Int64(16))
        a0 = _add_bf16x2_pair_sanitized(a0, sh0, zero)
        a1 = _add_bf16x2_pair_sanitized(a1, sh1, zero)
        a2 = _add_bf16x2_pair_sanitized(a2, sh2, zero)
        a3 = _add_bf16x2_pair_sanitized(a3, sh3, zero)
        a4 = _add_bf16x2_pair_sanitized(a4, sh4, zero)
        a5 = _add_bf16x2_pair_sanitized(a5, sh5, zero)
        a6 = _add_bf16x2_pair_sanitized(a6, sh6, zero)
        a7 = _add_bf16x2_pair_sanitized(a7, sh7, zero)
    else:
        a0 = _sanitize_neg_zero_bf16x2(a0, zero)
        a1 = _sanitize_neg_zero_bf16x2(a1, zero)
        a2 = _sanitize_neg_zero_bf16x2(a2, zero)
        a3 = _sanitize_neg_zero_bf16x2(a3, zero)
        a4 = _sanitize_neg_zero_bf16x2(a4, zero)
        a5 = _sanitize_neg_zero_bf16x2(a5, zero)
        a6 = _sanitize_neg_zero_bf16x2(a6, zero)
        a7 = _sanitize_neg_zero_bf16x2(a7, zero)
    return a0, a1, a2, a3, a4, a5, a6, a7


@cute.jit
def _lamport_push_row_p2p(
    r: Int32,
    base_r: Int32,
    rows_per_rank: Int32,
    my_slot_q: Int64,
    t_off: Int64,
    inp_base: Int64,
    shared_base: Int64,
    sym_in_p0: Int64,
    sym_in_p1: Int64,
    sym_in_p2: Int64,
    zero: Int32,
    p0: cutlass.Constexpr[int],
    p1: cutlass.Constexpr[int],
    p2: cutlass.Constexpr[int],
    add_shared_pre: cutlass.Constexpr[bool],
) -> None:
    """Ring-rotated P2P push with optional pre-AR BF16+BF16 shared-partial fusion."""
    loc_r = base_r + r
    dst_off = my_slot_q + Int64(r) * Int64(ROW_BYTES_BF16) + t_off

    off0 = Int64(Int32(p0) * rows_per_rank + loc_r) * Int64(ROW_BYTES_BF16) + t_off
    a0, a1, a2, a3, a4, a5, a6, a7 = _load_bf16x16_optional_shared(
        off0, inp_base, shared_base, zero, add_shared_pre
    )
    _st_relaxed_sys_v4_b32(sym_in_p0 + dst_off, a0, a1, a2, a3)
    _st_relaxed_sys_v4_b32(sym_in_p0 + dst_off + Int64(16), a4, a5, a6, a7)

    off1 = Int64(Int32(p1) * rows_per_rank + loc_r) * Int64(ROW_BYTES_BF16) + t_off
    b0, b1, b2, b3, b4, b5, b6, b7 = _load_bf16x16_optional_shared(
        off1, inp_base, shared_base, zero, add_shared_pre
    )
    _st_relaxed_sys_v4_b32(sym_in_p1 + dst_off, b0, b1, b2, b3)
    _st_relaxed_sys_v4_b32(sym_in_p1 + dst_off + Int64(16), b4, b5, b6, b7)

    off2 = Int64(Int32(p2) * rows_per_rank + loc_r) * Int64(ROW_BYTES_BF16) + t_off
    c0, c1, c2, c3, c4, c5, c6, c7 = _load_bf16x16_optional_shared(
        off2, inp_base, shared_base, zero, add_shared_pre
    )
    _st_relaxed_sys_v4_b32(sym_in_p2 + dst_off, c0, c1, c2, c3)
    _st_relaxed_sys_v4_b32(sym_in_p2 + dst_off + Int64(16), c4, c5, c6, c7)


@cute.jit
def _lamport_poll_sum4_row(
    r: Int32,
    base_r: Int32,
    rows_per_rank: Int32,
    slot_off: Int64,
    t_off: Int64,
    inp_base: Int64,
    shared_base: Int64,
    sym_in_self: Int64,
    zero: Int32,
    neg0: Int32,
    my_rank: cutlass.Constexpr[int],
    add_shared_pre: cutlass.Constexpr[bool],
    tag_prefix: cutlass.Constexpr[str],
):
    """Poll 3 peer quarters from local L2 (+ .gpu self-clean), read own quarter, exact FP32 sum."""
    loc_r = base_r + r
    r_off = Int64(r) * Int64(ROW_BYTES_BF16) + t_off
    own_off = Int64(Int32(my_rank) * rows_per_rank + loc_r) * Int64(ROW_BYTES_BF16) + t_off

    if const_expr(my_rank == 0):
        a0, a1, a2, a3, a4, a5, a6, a7 = _load_bf16x16_optional_shared(
            own_off, inp_base, shared_base, zero, add_shared_pre
        )
    else:
        q0 = sym_in_self + slot_off + Int64(0 * LAMPORT_Q_BYTES) + r_off
        a0, a1, a2, a3 = _poll_lamport_and_clean_v4_u32(q0, neg0, tag=f"{tag_prefix}_R0A")
        a4, a5, a6, a7 = _poll_lamport_and_clean_v4_u32(
            q0 + Int64(16), neg0, tag=f"{tag_prefix}_R0B"
        )

    if const_expr(my_rank == 1):
        b0, b1, b2, b3, b4, b5, b6, b7 = _load_bf16x16_optional_shared(
            own_off, inp_base, shared_base, zero, add_shared_pre
        )
    else:
        q1 = sym_in_self + slot_off + Int64(1 * LAMPORT_Q_BYTES) + r_off
        b0, b1, b2, b3 = _poll_lamport_and_clean_v4_u32(q1, neg0, tag=f"{tag_prefix}_R1A")
        b4, b5, b6, b7 = _poll_lamport_and_clean_v4_u32(
            q1 + Int64(16), neg0, tag=f"{tag_prefix}_R1B"
        )

    if const_expr(my_rank == 2):
        c0, c1, c2, c3, c4, c5, c6, c7 = _load_bf16x16_optional_shared(
            own_off, inp_base, shared_base, zero, add_shared_pre
        )
    else:
        q2 = sym_in_self + slot_off + Int64(2 * LAMPORT_Q_BYTES) + r_off
        c0, c1, c2, c3 = _poll_lamport_and_clean_v4_u32(q2, neg0, tag=f"{tag_prefix}_R2A")
        c4, c5, c6, c7 = _poll_lamport_and_clean_v4_u32(
            q2 + Int64(16), neg0, tag=f"{tag_prefix}_R2B"
        )

    if const_expr(my_rank == 3):
        d0, d1, d2, d3, d4, d5, d6, d7 = _load_bf16x16_optional_shared(
            own_off, inp_base, shared_base, zero, add_shared_pre
        )
    else:
        q3 = sym_in_self + slot_off + Int64(3 * LAMPORT_Q_BYTES) + r_off
        d0, d1, d2, d3 = _poll_lamport_and_clean_v4_u32(q3, neg0, tag=f"{tag_prefix}_R3A")
        d4, d5, d6, d7 = _poll_lamport_and_clean_v4_u32(
            q3 + Int64(16), neg0, tag=f"{tag_prefix}_R3B"
        )

    return _sum4_bf16x16_exact_fp32_lr(
        a0,
        a1,
        a2,
        a3,
        a4,
        a5,
        a6,
        a7,
        b0,
        b1,
        b2,
        b3,
        b4,
        b5,
        b6,
        b7,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        d0,
        d1,
        d2,
        d3,
        d4,
        d5,
        d6,
        d7,
    )


@cute.jit
def _lamport_tp4_reduce_bcast_own_row(
    r: Int32,
    base_r: Int32,
    rows_per_rank: Int32,
    slot_off: Int64,
    my_slot_q: Int64,
    t_off: Int64,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    s_sums,
    inp_base: Int64,
    sym_in_self: Int64,
    sym_ar_p0: Int64,
    sym_ar_p1: Int64,
    sym_ar_p2: Int64,
    mc_ar_base: Int64,
    shared_base: Int64,
    res_in_base: Int64,
    res_out_base: Int64,
    norm_w_base: Int64,
    norm_out_base: Int64,
    eps: Float32,
    zero: Int32,
    neg0: Int32,
    my_rank: cutlass.Constexpr[int],
    use_mcst: cutlass.Constexpr[bool],
    add_shared_pre: cutlass.Constexpr[bool],
    add_shared_after: cutlass.Constexpr[bool],
    res_fp32: cutlass.Constexpr[bool],
    tag_prefix: cutlass.Constexpr[str],
) -> None:
    """Poll sym_in -> exact FP32 sum -> broadcast -> in-register own-quarter RMSNorm."""
    s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 = _lamport_poll_sum4_row(
        r,
        base_r,
        rows_per_rank,
        slot_off,
        t_off,
        inp_base,
        shared_base,
        sym_in_self,
        zero,
        neg0,
        my_rank,
        add_shared_pre,
        tag_prefix,
    )
    m0 = _sanitize_neg_zero_bf16x2(_f32x2_to_bf16x2(s0, s1), zero)
    m1 = _sanitize_neg_zero_bf16x2(_f32x2_to_bf16x2(s2, s3), zero)
    m2 = _sanitize_neg_zero_bf16x2(_f32x2_to_bf16x2(s4, s5), zero)
    m3 = _sanitize_neg_zero_bf16x2(_f32x2_to_bf16x2(s6, s7), zero)
    m4 = _sanitize_neg_zero_bf16x2(_f32x2_to_bf16x2(s8, s9), zero)
    m5 = _sanitize_neg_zero_bf16x2(_f32x2_to_bf16x2(s10, s11), zero)
    m6 = _sanitize_neg_zero_bf16x2(_f32x2_to_bf16x2(s12, s13), zero)
    m7 = _sanitize_neg_zero_bf16x2(_f32x2_to_bf16x2(s14, s15), zero)

    ar_off = my_slot_q + Int64(r) * Int64(ROW_BYTES_BF16) + t_off
    if const_expr(use_mcst):
        _multimem_st_relaxed_sys_v4_f32(mc_ar_base + ar_off, m0, m1, m2, m3)
        _multimem_st_relaxed_sys_v4_f32(mc_ar_base + ar_off + Int64(16), m4, m5, m6, m7)
    else:
        _st_relaxed_sys_v4_b32(sym_ar_p0 + ar_off, m0, m1, m2, m3)
        _st_relaxed_sys_v4_b32(sym_ar_p0 + ar_off + Int64(16), m4, m5, m6, m7)
        _st_relaxed_sys_v4_b32(sym_ar_p1 + ar_off, m0, m1, m2, m3)
        _st_relaxed_sys_v4_b32(sym_ar_p1 + ar_off + Int64(16), m4, m5, m6, m7)
        _st_relaxed_sys_v4_b32(sym_ar_p2 + ar_off, m0, m1, m2, m3)
        _st_relaxed_sys_v4_b32(sym_ar_p2 + ar_off + Int64(16), m4, m5, m6, m7)

    # Unpack broadcast BF16 values so own-quarter matches all 3 peer ranks bit-for-bit.
    s0, s1 = _bf16x2_to_f32x2(m0)
    s2, s3 = _bf16x2_to_f32x2(m1)
    s4, s5 = _bf16x2_to_f32x2(m2)
    s6, s7 = _bf16x2_to_f32x2(m3)
    s8, s9 = _bf16x2_to_f32x2(m4)
    s10, s11 = _bf16x2_to_f32x2(m5)
    s12, s13 = _bf16x2_to_f32x2(m6)
    s14, s15 = _bf16x2_to_f32x2(m7)
    own_row = Int32(my_rank) * rows_per_rank + (base_r + r)
    _fused_res_rmsnorm_row16(
        own_row,
        tid,
        warp,
        lane,
        s_sums,
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s6,
        s7,
        s8,
        s9,
        s10,
        s11,
        s12,
        s13,
        s14,
        s15,
        shared_base,
        res_in_base,
        res_out_base,
        norm_w_base,
        norm_out_base,
        eps,
        add_shared_after,
        res_fp32,
    )
    cute.arch.sync_threads()


@cute.jit
def _lamport_tp4_norm_quarter_row(
    r: Int32,
    base_r: Int32,
    rows_per_rank: Int32,
    slot_off: Int64,
    t_off: Int64,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    s_sums,
    sym_ar_self: Int64,
    shared_base: Int64,
    res_in_base: Int64,
    res_out_base: Int64,
    norm_w_base: Int64,
    norm_out_base: Int64,
    eps: Float32,
    neg0: Int32,
    q: cutlass.Constexpr[int],
    add_shared_after: cutlass.Constexpr[bool],
    res_fp32: cutlass.Constexpr[bool],
    tag_prefix: cutlass.Constexpr[str],
) -> None:
    loc_r = base_r + r
    out_row = Int32(q) * rows_per_rank + loc_r
    ar_addr = (
        sym_ar_self
        + slot_off
        + Int64(q * LAMPORT_Q_BYTES)
        + Int64(r) * Int64(ROW_BYTES_BF16)
        + t_off
    )
    m0, m1, m2, m3 = _poll_lamport_and_clean_v4_u32(ar_addr, neg0, tag=f"{tag_prefix}_A")
    m4, m5, m6, m7 = _poll_lamport_and_clean_v4_u32(
        ar_addr + Int64(16), neg0, tag=f"{tag_prefix}_B"
    )
    s0, s1 = _bf16x2_to_f32x2(m0)
    s2, s3 = _bf16x2_to_f32x2(m1)
    s4, s5 = _bf16x2_to_f32x2(m2)
    s6, s7 = _bf16x2_to_f32x2(m3)
    s8, s9 = _bf16x2_to_f32x2(m4)
    s10, s11 = _bf16x2_to_f32x2(m5)
    s12, s13 = _bf16x2_to_f32x2(m6)
    s14, s15 = _bf16x2_to_f32x2(m7)
    _fused_res_rmsnorm_row16(
        out_row,
        tid,
        warp,
        lane,
        s_sums,
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s6,
        s7,
        s8,
        s9,
        s10,
        s11,
        s12,
        s13,
        s14,
        s15,
        shared_base,
        res_in_base,
        res_out_base,
        norm_w_base,
        norm_out_base,
        eps,
        add_shared_after,
        res_fp32,
    )
    cute.arch.sync_threads()


# ---------------------------------------------------------------------------
# Kernel 1: ZERO-FENCE LAMPORT DEP4 Reduce-Scatter + Shared + Residual + RMSNorm
# ---------------------------------------------------------------------------


class Step5PrefillDep4RsLamportCute:
    """Zero-fence self-cleaning 3-slot Lamport Direct-Push DEP4 Reduce-Scatter + RMSNorm.

    All 4 DP ranks run over the uniform padded ``rows_per_rank`` (`local_rows`), while
    the fused shared-expert + residual + RMSNorm epilogue executes only for
    ``row < valid_rows`` (supporting arbitrary unequal DP token counts including idle ranks).
    """

    def __init__(
        self,
        rank: int,
        num_ctas: int = 152,
        with_shared: bool = True,
        chunk_rpr: int = LAMPORT_CHUNK_RPR,
        pipelined: bool = True,
        res_fp32: bool = True,
    ):
        assert 0 <= rank < WORLD
        assert 1 <= num_ctas <= LAMPORT_MAX_CTAS
        assert 1 <= chunk_rpr <= LAMPORT_CHUNK_RPR
        self.rank = int(rank)
        self.peers = tuple((rank + s) % WORLD for s in (1, 2, 3))
        self.num_ctas = int(num_ctas)
        self.with_shared = bool(with_shared)
        self.chunk_rpr = int(chunk_rpr)
        self.pipelined = bool(pipelined)
        self.res_fp32 = bool(res_fp32)

    @cute.jit
    def __call__(
        self,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        sym_in_self: Int64,
        sym_in_p0: Int64,
        sym_in_p1: Int64,
        sym_in_p2: Int64,
        ep_base: Int64,
        rows_per_rank: Int32,
        valid_rows: Int32,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ) -> None:
        self.kernel(
            inp_base,
            shared_base,
            res_in_base,
            res_out_base,
            norm_w_base,
            norm_out_base,
            sym_in_self,
            sym_in_p0,
            sym_in_p1,
            sym_in_p2,
            ep_base,
            rows_per_rank,
            valid_rows,
            eps,
        ).launch(grid=[self.num_ctas, 1, 1], block=[THREADS, 1, 1], stream=stream)

    @cute.jit
    def run_tvm_ffi(
        self,
        _dev_anchor: cute.Tensor,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        sym_in_self: Int64,
        sym_in_p0: Int64,
        sym_in_p1: Int64,
        sym_in_p2: Int64,
        ep_base: Int64,
        rows_per_rank: Int32,
        valid_rows: Int32,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ) -> None:
        self(
            inp_base,
            shared_base,
            res_in_base,
            res_out_base,
            norm_w_base,
            norm_out_base,
            sym_in_self,
            sym_in_p0,
            sym_in_p1,
            sym_in_p2,
            ep_base,
            rows_per_rank,
            valid_rows,
            eps,
            stream,
        )

    @cute.kernel
    def kernel(
        self,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        sym_in_self: Int64,
        sym_in_p0: Int64,
        sym_in_p1: Int64,
        sym_in_p2: Int64,
        ep_base: Int64,
        rows_per_rank: Int32,
        valid_rows: Int32,
        eps: Float32,
    ) -> None:
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> 5
        lane = tid & 31

        smem = SmemAllocator()
        s_sums = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)

        p0, p1, p2 = self.peers
        my_rank: cutlass.Constexpr = self.rank
        cpr: cutlass.Constexpr = self.chunk_rpr
        num_ctas: cutlass.Constexpr = self.num_ctas
        t_off = Int64(tid) * Int64(32)
        zero = Int32(0)
        neg0 = Int32(NEG_ZERO_U32)

        ep_addr = ep_base + Int64(bid) * Int64(4)
        ep = _ld_b32_volatile(ep_addr)

        num_chunks = (rows_per_rank + Int32(cpr - 1)) // Int32(cpr)
        chunk = Int32(0)
        while chunk < num_chunks:
            slot = (ep + chunk) % Int32(LAMPORT_SLOTS)
            slot_off = Int64(slot) * Int64(LAMPORT_SLOT_BYTES)
            base_r = chunk * Int32(cpr)
            rem = rows_per_rank - base_r
            chunk_rows = Int32(cpr)
            if rem < chunk_rows:
                chunk_rows = rem

            my_slot_q = slot_off + Int64(my_rank * LAMPORT_Q_BYTES)

            if const_expr(self.pipelined):
                if bid < chunk_rows:
                    _lamport_push_row_p2p(
                        bid,
                        base_r,
                        rows_per_rank,
                        my_slot_q,
                        t_off,
                        inp_base,
                        shared_base,
                        sym_in_p0,
                        sym_in_p1,
                        sym_in_p2,
                        zero,
                        p0,
                        p1,
                        p2,
                        False,
                    )
                r1 = bid + Int32(num_ctas)
                if r1 < chunk_rows:
                    _lamport_push_row_p2p(
                        r1,
                        base_r,
                        rows_per_rank,
                        my_slot_q,
                        t_off,
                        inp_base,
                        shared_base,
                        sym_in_p0,
                        sym_in_p1,
                        sym_in_p2,
                        zero,
                        p0,
                        p1,
                        p2,
                        False,
                    )

                r = bid
                while r < chunk_rows:
                    rp = r + Int32(2 * num_ctas)
                    if rp < chunk_rows:
                        _lamport_push_row_p2p(
                            rp,
                            base_r,
                            rows_per_rank,
                            my_slot_q,
                            t_off,
                            inp_base,
                            shared_base,
                            sym_in_p0,
                            sym_in_p1,
                            sym_in_p2,
                            zero,
                            p0,
                            p1,
                            p2,
                            False,
                        )
                    s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 = (
                        _lamport_poll_sum4_row(
                            r,
                            base_r,
                            rows_per_rank,
                            slot_off,
                            t_off,
                            inp_base,
                            shared_base,
                            sym_in_self,
                            zero,
                            neg0,
                            my_rank,
                            False,
                            "DPP",
                        )
                    )
                    global_r = base_r + r
                    if global_r < valid_rows:
                        _fused_res_rmsnorm_row16(
                            global_r,
                            tid,
                            warp,
                            lane,
                            s_sums,
                            s0,
                            s1,
                            s2,
                            s3,
                            s4,
                            s5,
                            s6,
                            s7,
                            s8,
                            s9,
                            s10,
                            s11,
                            s12,
                            s13,
                            s14,
                            s15,
                            shared_base,
                            res_in_base,
                            res_out_base,
                            norm_w_base,
                            norm_out_base,
                            eps,
                            self.with_shared,
                            self.res_fp32,
                        )
                        cute.arch.sync_threads()
                    r = r + Int32(num_ctas)
            else:
                r = bid
                while r < chunk_rows:
                    _lamport_push_row_p2p(
                        r,
                        base_r,
                        rows_per_rank,
                        my_slot_q,
                        t_off,
                        inp_base,
                        shared_base,
                        sym_in_p0,
                        sym_in_p1,
                        sym_in_p2,
                        zero,
                        p0,
                        p1,
                        p2,
                        False,
                    )
                    r = r + Int32(num_ctas)

                r = bid
                while r < chunk_rows:
                    s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 = (
                        _lamport_poll_sum4_row(
                            r,
                            base_r,
                            rows_per_rank,
                            slot_off,
                            t_off,
                            inp_base,
                            shared_base,
                            sym_in_self,
                            zero,
                            neg0,
                            my_rank,
                            False,
                            "DPB",
                        )
                    )
                    global_r = base_r + r
                    if global_r < valid_rows:
                        _fused_res_rmsnorm_row16(
                            global_r,
                            tid,
                            warp,
                            lane,
                            s_sums,
                            s0,
                            s1,
                            s2,
                            s3,
                            s4,
                            s5,
                            s6,
                            s7,
                            s8,
                            s9,
                            s10,
                            s11,
                            s12,
                            s13,
                            s14,
                            s15,
                            shared_base,
                            res_in_base,
                            res_out_base,
                            norm_w_base,
                            norm_out_base,
                            eps,
                            self.with_shared,
                            self.res_fp32,
                        )
                        cute.arch.sync_threads()
                    r = r + Int32(num_ctas)

            # Ensure all system-scope self-cleans for this chunk are globally visible before
            # the next chunk or subsequent layer's collective can reuse this Lamport slot.
            cute.arch.sync_threads()
            _fence_acq_rel_sys()
            chunk = chunk + Int32(1)

        if tid == Int32(0):
            _st_b32_volatile(ep_addr, ep + num_chunks)


Step5PrefillDep4RsLamportCute.kernel.set_name_prefix(
    Step5PrefillDep4RsLamportCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# Kernel 2: ZERO-FENCE LAMPORT TP4 2-Stage All-Reduce + Residual + RMSNorm
# ---------------------------------------------------------------------------


class Step5PrefillTp4Ar2StageLamportCute:
    """Zero-fence self-cleaning 3-slot Lamport TP4 2-Stage All-Reduce + RMSNorm.

    When ``with_shared=True`` and ``shared_is_partial=True`` (Step-5 TP4 MoE where both routed
    and shared experts are TP-sharded), fuses ``routed + shared`` before AllReduce so all 4
    ranks reduce the exact combined partial sum. When ``shared_is_partial=False``, adds
    replicated ``shared`` after AllReduce.
    """

    def __init__(
        self,
        rank: int,
        num_ctas: int = 152,
        use_mcst: bool = True,
        with_shared: bool = False,
        shared_is_partial: bool = True,
        chunk_rpr: int = LAMPORT_CHUNK_RPR,
        pipelined: bool = True,
        res_fp32: bool = True,
    ):
        assert 0 <= rank < WORLD
        assert 1 <= num_ctas <= LAMPORT_MAX_CTAS
        assert 1 <= chunk_rpr <= LAMPORT_CHUNK_RPR
        self.rank = int(rank)
        self.peers = tuple((rank + s) % WORLD for s in (1, 2, 3))
        self.num_ctas = int(num_ctas)
        self.use_mcst = bool(use_mcst)
        self.with_shared = bool(with_shared)
        self.add_shared_pre = bool(with_shared and shared_is_partial)
        self.add_shared_after = bool(with_shared and not shared_is_partial)
        self.chunk_rpr = int(chunk_rpr)
        self.pipelined = bool(pipelined)
        self.res_fp32 = bool(res_fp32)

    @cute.jit
    def __call__(
        self,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        sym_in_self: Int64,
        sym_in_p0: Int64,
        sym_in_p1: Int64,
        sym_in_p2: Int64,
        sym_ar_self: Int64,
        sym_ar_p0: Int64,
        sym_ar_p1: Int64,
        sym_ar_p2: Int64,
        mc_ar_base: Int64,
        ep_base: Int64,
        rows_per_rank: Int32,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ) -> None:
        self.kernel(
            inp_base,
            shared_base,
            res_in_base,
            res_out_base,
            norm_w_base,
            norm_out_base,
            sym_in_self,
            sym_in_p0,
            sym_in_p1,
            sym_in_p2,
            sym_ar_self,
            sym_ar_p0,
            sym_ar_p1,
            sym_ar_p2,
            mc_ar_base,
            ep_base,
            rows_per_rank,
            eps,
        ).launch(grid=[self.num_ctas, 1, 1], block=[THREADS, 1, 1], stream=stream)

    @cute.jit
    def run_tvm_ffi(
        self,
        _dev_anchor: cute.Tensor,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        sym_in_self: Int64,
        sym_in_p0: Int64,
        sym_in_p1: Int64,
        sym_in_p2: Int64,
        sym_ar_self: Int64,
        sym_ar_p0: Int64,
        sym_ar_p1: Int64,
        sym_ar_p2: Int64,
        mc_ar_base: Int64,
        ep_base: Int64,
        rows_per_rank: Int32,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ) -> None:
        self(
            inp_base,
            shared_base,
            res_in_base,
            res_out_base,
            norm_w_base,
            norm_out_base,
            sym_in_self,
            sym_in_p0,
            sym_in_p1,
            sym_in_p2,
            sym_ar_self,
            sym_ar_p0,
            sym_ar_p1,
            sym_ar_p2,
            mc_ar_base,
            ep_base,
            rows_per_rank,
            eps,
            stream,
        )

    @cute.kernel
    def kernel(
        self,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        sym_in_self: Int64,
        sym_in_p0: Int64,
        sym_in_p1: Int64,
        sym_in_p2: Int64,
        sym_ar_self: Int64,
        sym_ar_p0: Int64,
        sym_ar_p1: Int64,
        sym_ar_p2: Int64,
        mc_ar_base: Int64,
        ep_base: Int64,
        rows_per_rank: Int32,
        eps: Float32,
    ) -> None:
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> 5
        lane = tid & 31

        smem = SmemAllocator()
        s_sums = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)

        p0, p1, p2 = self.peers
        my_rank: cutlass.Constexpr = self.rank
        cpr: cutlass.Constexpr = self.chunk_rpr
        num_ctas: cutlass.Constexpr = self.num_ctas
        t_off = Int64(tid) * Int64(32)
        zero = Int32(0)
        neg0 = Int32(NEG_ZERO_U32)

        ep_addr = ep_base + Int64(bid) * Int64(4)
        ep = _ld_b32_volatile(ep_addr)

        num_chunks = (rows_per_rank + Int32(cpr - 1)) // Int32(cpr)
        chunk = Int32(0)
        while chunk < num_chunks:
            slot = (ep + chunk) % Int32(LAMPORT_SLOTS)
            slot_off = Int64(slot) * Int64(LAMPORT_SLOT_BYTES)
            base_r = chunk * Int32(cpr)
            rem = rows_per_rank - base_r
            chunk_rows = Int32(cpr)
            if rem < chunk_rows:
                chunk_rows = rem

            my_slot_q = slot_off + Int64(my_rank * LAMPORT_Q_BYTES)

            if const_expr(self.pipelined):
                # 3-Stage Software Pipeline: push(k+4) || bcast+own_norm(k+2) || norm3_peers(k)
                if bid < chunk_rows:
                    _lamport_push_row_p2p(
                        bid,
                        base_r,
                        rows_per_rank,
                        my_slot_q,
                        t_off,
                        inp_base,
                        shared_base,
                        sym_in_p0,
                        sym_in_p1,
                        sym_in_p2,
                        zero,
                        p0,
                        p1,
                        p2,
                        self.add_shared_pre,
                    )
                r1 = bid + Int32(num_ctas)
                if r1 < chunk_rows:
                    _lamport_push_row_p2p(
                        r1,
                        base_r,
                        rows_per_rank,
                        my_slot_q,
                        t_off,
                        inp_base,
                        shared_base,
                        sym_in_p0,
                        sym_in_p1,
                        sym_in_p2,
                        zero,
                        p0,
                        p1,
                        p2,
                        self.add_shared_pre,
                    )
                r2 = bid + Int32(2 * num_ctas)
                if r2 < chunk_rows:
                    _lamport_push_row_p2p(
                        r2,
                        base_r,
                        rows_per_rank,
                        my_slot_q,
                        t_off,
                        inp_base,
                        shared_base,
                        sym_in_p0,
                        sym_in_p1,
                        sym_in_p2,
                        zero,
                        p0,
                        p1,
                        p2,
                        self.add_shared_pre,
                    )
                if bid < chunk_rows:
                    _lamport_tp4_reduce_bcast_own_row(
                        bid,
                        base_r,
                        rows_per_rank,
                        slot_off,
                        my_slot_q,
                        t_off,
                        tid,
                        warp,
                        lane,
                        s_sums,
                        inp_base,
                        sym_in_self,
                        sym_ar_p0,
                        sym_ar_p1,
                        sym_ar_p2,
                        mc_ar_base,
                        shared_base,
                        res_in_base,
                        res_out_base,
                        norm_w_base,
                        norm_out_base,
                        eps,
                        zero,
                        neg0,
                        my_rank,
                        self.use_mcst,
                        self.add_shared_pre,
                        self.add_shared_after,
                        self.res_fp32,
                        "TPB0",
                    )
                r3 = bid + Int32(3 * num_ctas)
                if r3 < chunk_rows:
                    _lamport_push_row_p2p(
                        r3,
                        base_r,
                        rows_per_rank,
                        my_slot_q,
                        t_off,
                        inp_base,
                        shared_base,
                        sym_in_p0,
                        sym_in_p1,
                        sym_in_p2,
                        zero,
                        p0,
                        p1,
                        p2,
                        self.add_shared_pre,
                    )
                if r1 < chunk_rows:
                    _lamport_tp4_reduce_bcast_own_row(
                        r1,
                        base_r,
                        rows_per_rank,
                        slot_off,
                        my_slot_q,
                        t_off,
                        tid,
                        warp,
                        lane,
                        s_sums,
                        inp_base,
                        sym_in_self,
                        sym_ar_p0,
                        sym_ar_p1,
                        sym_ar_p2,
                        mc_ar_base,
                        shared_base,
                        res_in_base,
                        res_out_base,
                        norm_w_base,
                        norm_out_base,
                        eps,
                        zero,
                        neg0,
                        my_rank,
                        self.use_mcst,
                        self.add_shared_pre,
                        self.add_shared_after,
                        self.res_fp32,
                        "TPB1",
                    )

                r = bid
                while r < chunk_rows:
                    rp4 = r + Int32(4 * num_ctas)
                    if rp4 < chunk_rows:
                        _lamport_push_row_p2p(
                            rp4,
                            base_r,
                            rows_per_rank,
                            my_slot_q,
                            t_off,
                            inp_base,
                            shared_base,
                            sym_in_p0,
                            sym_in_p1,
                            sym_in_p2,
                            zero,
                            p0,
                            p1,
                            p2,
                            self.add_shared_pre,
                        )
                    rp2 = r + Int32(2 * num_ctas)
                    if rp2 < chunk_rows:
                        _lamport_tp4_reduce_bcast_own_row(
                            rp2,
                            base_r,
                            rows_per_rank,
                            slot_off,
                            my_slot_q,
                            t_off,
                            tid,
                            warp,
                            lane,
                            s_sums,
                            inp_base,
                            sym_in_self,
                            sym_ar_p0,
                            sym_ar_p1,
                            sym_ar_p2,
                            mc_ar_base,
                            shared_base,
                            res_in_base,
                            res_out_base,
                            norm_w_base,
                            norm_out_base,
                            eps,
                            zero,
                            neg0,
                            my_rank,
                            self.use_mcst,
                            self.add_shared_pre,
                            self.add_shared_after,
                            self.res_fp32,
                            "TPBM",
                        )
                    _lamport_tp4_norm_quarter_row(
                        r,
                        base_r,
                        rows_per_rank,
                        slot_off,
                        t_off,
                        tid,
                        warp,
                        lane,
                        s_sums,
                        sym_ar_self,
                        shared_base,
                        res_in_base,
                        res_out_base,
                        norm_w_base,
                        norm_out_base,
                        eps,
                        neg0,
                        p0,
                        self.add_shared_after,
                        self.res_fp32,
                        "TPN0",
                    )
                    _lamport_tp4_norm_quarter_row(
                        r,
                        base_r,
                        rows_per_rank,
                        slot_off,
                        t_off,
                        tid,
                        warp,
                        lane,
                        s_sums,
                        sym_ar_self,
                        shared_base,
                        res_in_base,
                        res_out_base,
                        norm_w_base,
                        norm_out_base,
                        eps,
                        neg0,
                        p1,
                        self.add_shared_after,
                        self.res_fp32,
                        "TPN1",
                    )
                    _lamport_tp4_norm_quarter_row(
                        r,
                        base_r,
                        rows_per_rank,
                        slot_off,
                        t_off,
                        tid,
                        warp,
                        lane,
                        s_sums,
                        sym_ar_self,
                        shared_base,
                        res_in_base,
                        res_out_base,
                        norm_w_base,
                        norm_out_base,
                        eps,
                        neg0,
                        p2,
                        self.add_shared_after,
                        self.res_fp32,
                        "TPN2",
                    )
                    r = r + Int32(num_ctas)
            else:
                r = bid
                while r < chunk_rows:
                    _lamport_push_row_p2p(
                        r,
                        base_r,
                        rows_per_rank,
                        my_slot_q,
                        t_off,
                        inp_base,
                        shared_base,
                        sym_in_p0,
                        sym_in_p1,
                        sym_in_p2,
                        zero,
                        p0,
                        p1,
                        p2,
                        self.add_shared_pre,
                    )
                    r = r + Int32(num_ctas)

                r = bid
                while r < chunk_rows:
                    _lamport_tp4_reduce_bcast_own_row(
                        r,
                        base_r,
                        rows_per_rank,
                        slot_off,
                        my_slot_q,
                        t_off,
                        tid,
                        warp,
                        lane,
                        s_sums,
                        inp_base,
                        sym_in_self,
                        sym_ar_p0,
                        sym_ar_p1,
                        sym_ar_p2,
                        mc_ar_base,
                        shared_base,
                        res_in_base,
                        res_out_base,
                        norm_w_base,
                        norm_out_base,
                        eps,
                        zero,
                        neg0,
                        my_rank,
                        self.use_mcst,
                        self.add_shared_pre,
                        self.add_shared_after,
                        self.res_fp32,
                        "TPDC",
                    )
                    r = r + Int32(num_ctas)

                r = bid
                while r < chunk_rows:
                    _lamport_tp4_norm_quarter_row(
                        r,
                        base_r,
                        rows_per_rank,
                        slot_off,
                        t_off,
                        tid,
                        warp,
                        lane,
                        s_sums,
                        sym_ar_self,
                        shared_base,
                        res_in_base,
                        res_out_base,
                        norm_w_base,
                        norm_out_base,
                        eps,
                        neg0,
                        p0,
                        self.add_shared_after,
                        self.res_fp32,
                        "TPD0",
                    )
                    _lamport_tp4_norm_quarter_row(
                        r,
                        base_r,
                        rows_per_rank,
                        slot_off,
                        t_off,
                        tid,
                        warp,
                        lane,
                        s_sums,
                        sym_ar_self,
                        shared_base,
                        res_in_base,
                        res_out_base,
                        norm_w_base,
                        norm_out_base,
                        eps,
                        neg0,
                        p1,
                        self.add_shared_after,
                        self.res_fp32,
                        "TPD1",
                    )
                    _lamport_tp4_norm_quarter_row(
                        r,
                        base_r,
                        rows_per_rank,
                        slot_off,
                        t_off,
                        tid,
                        warp,
                        lane,
                        s_sums,
                        sym_ar_self,
                        shared_base,
                        res_in_base,
                        res_out_base,
                        norm_w_base,
                        norm_out_base,
                        eps,
                        neg0,
                        p2,
                        self.add_shared_after,
                        self.res_fp32,
                        "TPD2",
                    )
                    r = r + Int32(num_ctas)

            cute.arch.sync_threads()
            _fence_acq_rel_sys()
            chunk = chunk + Int32(1)

        if tid == Int32(0):
            _st_b32_volatile(ep_addr, ep + num_chunks)


Step5PrefillTp4Ar2StageLamportCute.kernel.set_name_prefix(
    Step5PrefillTp4Ar2StageLamportCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# Kernel 3: ZERO-FENCE LAMPORT TP4 1-Stage Multicast-Push (Exact FP32 Sum)
# ---------------------------------------------------------------------------


class Step5PrefillTp4Ar1StageLamportCute:
    """Zero-fence 1-Stage NVSwitch multicast push -> Local-L2 exact FP32 sum + RMSNorm."""

    def __init__(
        self,
        rank: int,
        num_ctas: int = 152,
        with_shared: bool = False,
        shared_is_partial: bool = True,
        res_fp32: bool = True,
    ):
        assert 0 <= rank < WORLD
        assert 1 <= num_ctas <= LAMPORT_MAX_CTAS
        self.rank = int(rank)
        self.peers = tuple((rank + s) % WORLD for s in (1, 2, 3))
        self.num_ctas = int(num_ctas)
        self.with_shared = bool(with_shared)
        self.add_shared_pre = bool(with_shared and shared_is_partial)
        self.add_shared_after = bool(with_shared and not shared_is_partial)
        self.res_fp32 = bool(res_fp32)

    @cute.jit
    def __call__(
        self,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        sym_in_self: Int64,
        mc_in_base: Int64,
        ep_base: Int64,
        total_rows: Int32,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ) -> None:
        self.kernel(
            inp_base,
            shared_base,
            res_in_base,
            res_out_base,
            norm_w_base,
            norm_out_base,
            sym_in_self,
            mc_in_base,
            ep_base,
            total_rows,
            eps,
        ).launch(grid=[self.num_ctas, 1, 1], block=[THREADS, 1, 1], stream=stream)

    @cute.jit
    def run_tvm_ffi(
        self,
        _dev_anchor: cute.Tensor,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        sym_in_self: Int64,
        mc_in_base: Int64,
        ep_base: Int64,
        total_rows: Int32,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ) -> None:
        self(
            inp_base,
            shared_base,
            res_in_base,
            res_out_base,
            norm_w_base,
            norm_out_base,
            sym_in_self,
            mc_in_base,
            ep_base,
            total_rows,
            eps,
            stream,
        )

    @cute.kernel
    def kernel(
        self,
        inp_base: Int64,
        shared_base: Int64,
        res_in_base: Int64,
        res_out_base: Int64,
        norm_w_base: Int64,
        norm_out_base: Int64,
        sym_in_self: Int64,
        mc_in_base: Int64,
        ep_base: Int64,
        total_rows: Int32,
        eps: Float32,
    ) -> None:
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid >> 5
        lane = tid & 31

        smem = SmemAllocator()
        s_sums = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), byte_alignment=16)

        my_rank: cutlass.Constexpr = self.rank
        ctot: cutlass.Constexpr = LAMPORT_CHUNK_1STAGE
        num_ctas: cutlass.Constexpr = self.num_ctas
        t_off = Int64(tid) * Int64(32)
        zero = Int32(0)
        neg0 = Int32(NEG_ZERO_U32)

        ep_addr = ep_base + Int64(bid) * Int64(4)
        ep = _ld_b32_volatile(ep_addr)

        num_chunks = (total_rows + Int32(ctot - 1)) // Int32(ctot)
        chunk = Int32(0)
        while chunk < num_chunks:
            slot = (ep + chunk) % Int32(LAMPORT_SLOTS)
            slot_off = Int64(slot) * Int64(LAMPORT_SLOT_BYTES)
            base_r = chunk * Int32(ctot)
            rem = total_rows - base_r
            chunk_rows = Int32(ctot)
            if rem < chunk_rows:
                chunk_rows = rem

            my_mc_q = mc_in_base + slot_off + Int64(my_rank * LAMPORT_Q_BYTES)
            r = bid
            while r < chunk_rows:
                row = base_r + r
                row_off = Int64(row) * Int64(ROW_BYTES_BF16) + t_off
                dst = my_mc_q + Int64(r) * Int64(ROW_BYTES_BF16) + t_off
                w0, w1, w2, w3, w4, w5, w6, w7 = _load_bf16x16_optional_shared(
                    row_off, inp_base, shared_base, zero, self.add_shared_pre
                )
                _multimem_st_relaxed_sys_v4_f32(dst, w0, w1, w2, w3)
                _multimem_st_relaxed_sys_v4_f32(dst + Int64(16), w4, w5, w6, w7)
                r = r + Int32(num_ctas)

            r = bid
            while r < chunk_rows:
                row = base_r + r
                r_off = Int64(r) * Int64(ROW_BYTES_BF16) + t_off
                own_off = Int64(row) * Int64(ROW_BYTES_BF16) + t_off

                if const_expr(my_rank == 0):
                    a0, a1, a2, a3, a4, a5, a6, a7 = _load_bf16x16_optional_shared(
                        own_off, inp_base, shared_base, zero, self.add_shared_pre
                    )
                else:
                    q0 = sym_in_self + slot_off + Int64(0 * LAMPORT_Q_BYTES) + r_off
                    a0, a1, a2, a3 = _poll_lamport_and_clean_v4_u32(q0, neg0, tag="TP1_R0A")
                    a4, a5, a6, a7 = _poll_lamport_and_clean_v4_u32(
                        q0 + Int64(16), neg0, tag="TP1_R0B"
                    )

                if const_expr(my_rank == 1):
                    b0, b1, b2, b3, b4, b5, b6, b7 = _load_bf16x16_optional_shared(
                        own_off, inp_base, shared_base, zero, self.add_shared_pre
                    )
                else:
                    q1 = sym_in_self + slot_off + Int64(1 * LAMPORT_Q_BYTES) + r_off
                    b0, b1, b2, b3 = _poll_lamport_and_clean_v4_u32(q1, neg0, tag="TP1_R1A")
                    b4, b5, b6, b7 = _poll_lamport_and_clean_v4_u32(
                        q1 + Int64(16), neg0, tag="TP1_R1B"
                    )

                if const_expr(my_rank == 2):
                    c0, c1, c2, c3, c4, c5, c6, c7 = _load_bf16x16_optional_shared(
                        own_off, inp_base, shared_base, zero, self.add_shared_pre
                    )
                else:
                    q2 = sym_in_self + slot_off + Int64(2 * LAMPORT_Q_BYTES) + r_off
                    c0, c1, c2, c3 = _poll_lamport_and_clean_v4_u32(q2, neg0, tag="TP1_R2A")
                    c4, c5, c6, c7 = _poll_lamport_and_clean_v4_u32(
                        q2 + Int64(16), neg0, tag="TP1_R2B"
                    )

                if const_expr(my_rank == 3):
                    d0, d1, d2, d3, d4, d5, d6, d7 = _load_bf16x16_optional_shared(
                        own_off, inp_base, shared_base, zero, self.add_shared_pre
                    )
                else:
                    q3 = sym_in_self + slot_off + Int64(3 * LAMPORT_Q_BYTES) + r_off
                    d0, d1, d2, d3 = _poll_lamport_and_clean_v4_u32(q3, neg0, tag="TP1_R3A")
                    d4, d5, d6, d7 = _poll_lamport_and_clean_v4_u32(
                        q3 + Int64(16), neg0, tag="TP1_R3B"
                    )

                s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 = (
                    _sum4_bf16x16_exact_fp32_lr(
                        a0,
                        a1,
                        a2,
                        a3,
                        a4,
                        a5,
                        a6,
                        a7,
                        b0,
                        b1,
                        b2,
                        b3,
                        b4,
                        b5,
                        b6,
                        b7,
                        c0,
                        c1,
                        c2,
                        c3,
                        c4,
                        c5,
                        c6,
                        c7,
                        d0,
                        d1,
                        d2,
                        d3,
                        d4,
                        d5,
                        d6,
                        d7,
                    )
                )
                _fused_res_rmsnorm_row16(
                    row,
                    tid,
                    warp,
                    lane,
                    s_sums,
                    s0,
                    s1,
                    s2,
                    s3,
                    s4,
                    s5,
                    s6,
                    s7,
                    s8,
                    s9,
                    s10,
                    s11,
                    s12,
                    s13,
                    s14,
                    s15,
                    shared_base,
                    res_in_base,
                    res_out_base,
                    norm_w_base,
                    norm_out_base,
                    eps,
                    self.add_shared_after,
                    self.res_fp32,
                )
                cute.arch.sync_threads()
                r = r + Int32(num_ctas)

            cute.arch.sync_threads()
            _fence_acq_rel_sys()
            chunk = chunk + Int32(1)

        if tid == Int32(0):
            _st_b32_volatile(ep_addr, ep + num_chunks)


Step5PrefillTp4Ar1StageLamportCute.kernel.set_name_prefix(
    Step5PrefillTp4Ar1StageLamportCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# CUDA Fabric VMM + NVSwitch Multicast Allocation Helper (MPI & non-MPI safe)
# ---------------------------------------------------------------------------


def _cu_check(res, op_name: str):
    err = res[0]
    if err != cuda_drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{op_name} failed: {err}")
    return res[1] if len(res) == 2 else res[1:]


class _FabricMulticastArena:
    """Owns a 4-GPU CUDA Fabric symmetric allocation + NVSwitch multicast aperture.

    Provides peer-mapped P2P pointers for all 4 ranks plus a hardware multicast pointer,
    allocated directly over ``Distributed.get(mapping)`` so it works identically under
    MPI and non-MPI launchers without requiring ``torch.distributed``.
    """

    def __init__(
        self,
        *,
        device_id: int,
        size: int,
        local_handle: object,
        peer_handles: list[object],
        peer_ptrs: list[int],
        mc_handle: object,
        mc_ptr: int,
    ) -> None:
        self.device_id = device_id
        self.size = size
        self._local_handle = local_handle
        self._peer_handles = peer_handles
        self.peer_ptrs = peer_ptrs
        self._mc_handle = mc_handle
        self.mc_ptr = mc_ptr
        self._closed = False

    @classmethod
    def try_create(
        cls, mapping: Mapping, nbytes: int, fill_u16: int = 0x8000
    ) -> Optional["_FabricMulticastArena"]:
        rank = mapping.tp_rank
        dev_id = torch.cuda.current_device()
        comm = Distributed.get(mapping)
        fabric = cuda_drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC

        local_handle = None
        peer_handles: list[object] = []
        mapped_ptrs: list[int] = []
        mc_handle = None
        mc_addr = 0
        mc_bound = False

        def _cleanup() -> None:
            if mc_addr:
                cuda_drv.cuMemUnmap(mc_addr, size)
                cuda_drv.cuMemAddressFree(mc_addr, size)
            if mc_bound and mc_handle is not None:
                cuda_drv.cuMulticastUnbind(mc_handle, dev_id, 0, size)
            for ptr in mapped_ptrs:
                if ptr:
                    cuda_drv.cuMemUnmap(ptr, size)
                    cuda_drv.cuMemAddressFree(ptr, size)
            if mc_handle is not None:
                cuda_drv.cuMemRelease(mc_handle)
            for ph in peer_handles:
                cuda_drv.cuMemRelease(ph)
            if local_handle is not None:
                cuda_drv.cuMemRelease(local_handle)

        size = nbytes
        try:
            prop = cuda_drv.CUmemAllocationProp()
            prop.type = cuda_drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            prop.location.type = cuda_drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            prop.location.id = dev_id
            prop.requestedHandleTypes = fabric
            gran = int(
                _cu_check(
                    cuda_drv.cuMemGetAllocationGranularity(
                        prop,
                        cuda_drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
                    ),
                    "cuMemGetAllocationGranularity",
                )
            )
            mc_prop = cuda_drv.CUmulticastObjectProp()
            mc_prop.numDevices = WORLD
            mc_prop.size = nbytes
            mc_prop.handleTypes = int(fabric)
            mc_prop.flags = 0
            mgran = int(
                _cu_check(
                    cuda_drv.cuMulticastGetGranularity(
                        mc_prop,
                        cuda_drv.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_MINIMUM,
                    ),
                    "cuMulticastGetGranularity",
                )
            )
            align = math.lcm(gran, mgran)
            size = ((nbytes + align - 1) // align) * align
            mc_prop.size = size

            local_handle = _cu_check(cuda_drv.cuMemCreate(size, prop, 0), "cuMemCreate")
            exp_local = _cu_check(
                cuda_drv.cuMemExportToShareableHandle(local_handle, fabric, 0),
                "cuMemExportToShareableHandle(local)",
            )
            local_bytes = bytes(exp_local.data)
            ok_stage1 = True
        except Exception:
            local_bytes = b""
            ok_stage1 = False

        all_stage1 = comm.tp_allgather((ok_stage1, local_bytes))
        if not all(x[0] for x in all_stage1):
            _cleanup()
            return None

        acc = cuda_drv.CUmemAccessDesc()
        acc.location.type = cuda_drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        acc.location.id = dev_id
        acc.flags = cuda_drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE

        peer_ptrs = [0] * WORLD
        try:
            for r in range(WORLD):
                if r == rank:
                    h_r = local_handle
                else:
                    h_r = _cu_check(
                        cuda_drv.cuMemImportFromShareableHandle(
                            bytearray(all_stage1[r][1]), fabric
                        ),
                        "cuMemImportFromShareableHandle(peer)",
                    )
                    peer_handles.append(h_r)
                addr = int(
                    _cu_check(
                        cuda_drv.cuMemAddressReserve(size, align, 0, 0), "cuMemAddressReserve"
                    )
                )
                _cu_check(cuda_drv.cuMemMap(addr, size, 0, h_r, 0), "cuMemMap")
                mapped_ptrs.append(addr)
                _cu_check(cuda_drv.cuMemSetAccess(addr, size, [acc], 1), "cuMemSetAccess")
                peer_ptrs[r] = addr

            _cu_check(
                cuda_drv.cuMemsetD16(
                    cuda_drv.CUdeviceptr(peer_ptrs[rank]), int(fill_u16) & 0xFFFF, size // 2
                ),
                "cuMemsetD16",
            )
            mc_bytes = b""
            if rank == 0:
                mc_handle = _cu_check(cuda_drv.cuMulticastCreate(mc_prop), "cuMulticastCreate")
                exp_mc = _cu_check(
                    cuda_drv.cuMemExportToShareableHandle(mc_handle, fabric, 0),
                    "cuMemExportToShareableHandle(mc)",
                )
                mc_bytes = bytes(exp_mc.data)
            ok_stage2 = True
        except Exception:
            mc_bytes = b""
            ok_stage2 = False

        all_stage2 = comm.tp_allgather((ok_stage2, mc_bytes))
        if not all(x[0] for x in all_stage2) or not all_stage2[0][1]:
            _cleanup()
            return None

        try:
            if rank != 0:
                mc_handle = _cu_check(
                    cuda_drv.cuMemImportFromShareableHandle(bytearray(all_stage2[0][1]), fabric),
                    "cuMemImportFromShareableHandle(mc)",
                )
            _cu_check(cuda_drv.cuMulticastAddDevice(mc_handle, dev_id), "cuMulticastAddDevice")
            ok_add = True
        except Exception:
            ok_add = False

        if not all(comm.tp_allgather(ok_add)):
            _cleanup()
            return None

        try:
            _cu_check(
                cuda_drv.cuMulticastBindMem_v2(mc_handle, dev_id, 0, local_handle, 0, size, 0),
                "cuMulticastBindMem_v2",
            )
            mc_bound = True
            mc_addr = int(
                _cu_check(
                    cuda_drv.cuMemAddressReserve(size, align, 0, 0),
                    "cuMemAddressReserve(mc)",
                )
            )
            _cu_check(cuda_drv.cuMemMap(mc_addr, size, 0, mc_handle, 0), "cuMemMap(mc)")
            _cu_check(cuda_drv.cuMemSetAccess(mc_addr, size, [acc], 1), "cuMemSetAccess(mc)")
            ok_bind = True
        except Exception:
            ok_bind = False

        if not all(comm.tp_allgather(ok_bind)):
            _cleanup()
            return None

        torch.cuda.synchronize(dev_id)
        comm.tp_allgather(0)
        return cls(
            device_id=dev_id,
            size=size,
            local_handle=local_handle,
            peer_handles=peer_handles,
            peer_ptrs=peer_ptrs,
            mc_handle=mc_handle,
            mc_ptr=mc_addr,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.mc_ptr:
            cuda_drv.cuMemUnmap(self.mc_ptr, self.size)
            cuda_drv.cuMemAddressFree(self.mc_ptr, self.size)
            self.mc_ptr = 0
        if self._mc_handle is not None:
            cuda_drv.cuMulticastUnbind(self._mc_handle, self.device_id, 0, self.size)
        for ptr in self.peer_ptrs:
            if ptr:
                cuda_drv.cuMemUnmap(ptr, self.size)
                cuda_drv.cuMemAddressFree(ptr, self.size)
        self.peer_ptrs = [0] * WORLD
        if self._mc_handle is not None:
            cuda_drv.cuMemRelease(self._mc_handle)
            self._mc_handle = None
        for ph in self._peer_handles:
            cuda_drv.cuMemRelease(ph)
        self._peer_handles = []
        if self._local_handle is not None:
            cuda_drv.cuMemRelease(self._local_handle)
            self._local_handle = None

    def __del__(self) -> None:
        if not sys.is_finalizing():
            self.close()


# ---------------------------------------------------------------------------
# Runtime Workspace Manager (TRT-LLM Mapping & PyTorch symm_mem)
# ---------------------------------------------------------------------------


def _alloc_ipc_sentinel(
    mapping: Mapping, nbytes: int, label: str, fill_u16: int = 0x8000
) -> IpcMemory:
    ipc = IpcMemory(mapping, nbytes, open_ipc=True, label=label)
    if not ipc.open_ipc or ipc.local_ptr == 0:
        raise RuntimeError(f"Failed to open CUDA IPC workspace {label}")
    (err,) = cuda_drv.cuMemsetD16(
        cuda_drv.CUdeviceptr(ipc.local_ptr), int(fill_u16) & 0xFFFF, nbytes // 2
    )
    if err != cuda_drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuMemsetD16 failed for {label}: {err}")
    return ipc


@dataclass
class Step5PrefillIpcRuntime:
    rank: int
    mode: str  # "dep4", "tp4", or "both"
    device: torch.device
    num_ctas: int
    in_ptrs: tuple[int, int, int, int]  # (self, p0, p1, p2)
    ar_ptrs: Optional[tuple[int, int, int, int]]
    mc_in_ptr: int
    mc_ar_ptr: int
    lp_ep: torch.Tensor
    peers: tuple[int, int, int]
    # Lifetime owners (keep allocations alive until runtime is destroyed)
    owners: list[object] = field(default_factory=list)
    gbar_ptrs: Optional[tuple[int, int, int, int]] = None
    gbar_ep: Optional[torch.Tensor] = None
    cache: dict = field(default_factory=dict)

    @property
    def has_multicast(self) -> bool:
        return self.mc_ar_ptr != 0

    @classmethod
    def create_from_mapping(cls, mapping: Mapping, mode: str) -> Optional["Step5PrefillIpcRuntime"]:
        """Build a 4-GPU prefill Lamport runtime using TRT-LLM ``Mapping`` (MPI or non-MPI)."""
        if mapping.tp_size != WORLD or mapping.tp_size > mapping.gpus_per_node:
            return None
        if not can_access_peer(mapping):
            return None

        rank = mapping.tp_rank
        peers = tuple((rank + s) % WORLD for s in (1, 2, 3))
        dev_id = torch.cuda.current_device()
        device = torch.device("cuda", dev_id)
        num_ctas = min(152, torch.cuda.get_device_properties(dev_id).multi_processor_count)

        def _order(ptrs: list[int], off: int = 0) -> tuple[int, int, int, int]:
            return (
                int(ptrs[rank]) + off,
                int(ptrs[peers[0]]) + off,
                int(ptrs[peers[1]]) + off,
                int(ptrs[peers[2]]) + off,
            )

        lp_buf_bytes = LAMPORT_SLOTS * LAMPORT_SLOT_BYTES  # 192 MiB
        lp_ep = torch.zeros((LAMPORT_MAX_CTAS,), dtype=torch.int32, device=device)
        owners: list[object] = []

        if mode == "dep4":
            ipc_in = _alloc_ipc_sentinel(mapping, lp_buf_bytes, "Step-5 Prefill DEP4 RS", 0x8000)
            owners.append(ipc_in)
            torch.cuda.synchronize(device)
            Distributed.get(mapping).tp_allgather(0)
            rt = cls(
                rank=rank,
                mode="dep4",
                device=device,
                num_ctas=num_ctas,
                in_ptrs=_order(ipc_in.peer_ptrs),
                ar_ptrs=None,
                mc_in_ptr=0,
                mc_ar_ptr=0,
                lp_ep=lp_ep,
                peers=peers,
                owners=owners,
            )
            rt.warmup()
            return rt

        if mode == "tp4":
            arena = _FabricMulticastArena.try_create(mapping, 2 * lp_buf_bytes, fill_u16=0x8000)
            if arena is not None:
                owners.append(arena)
                in_ptrs = _order(arena.peer_ptrs, 0)
                ar_ptrs = _order(arena.peer_ptrs, lp_buf_bytes)
                mc_in_ptr = int(arena.mc_ptr)
                mc_ar_ptr = int(arena.mc_ptr) + lp_buf_bytes
            else:
                ipc_in = _alloc_ipc_sentinel(mapping, lp_buf_bytes, "Step-5 Prefill TP4 RS", 0x8000)
                ipc_ar = _alloc_ipc_sentinel(mapping, lp_buf_bytes, "Step-5 Prefill TP4 AG", 0x8000)
                owners.extend([ipc_in, ipc_ar])
                in_ptrs = _order(ipc_in.peer_ptrs)
                ar_ptrs = _order(ipc_ar.peer_ptrs)
                mc_in_ptr = 0
                mc_ar_ptr = 0
                torch.cuda.synchronize(device)
                Distributed.get(mapping).tp_allgather(0)

            rt = cls(
                rank=rank,
                mode="tp4",
                device=device,
                num_ctas=num_ctas,
                in_ptrs=in_ptrs,
                ar_ptrs=ar_ptrs,
                mc_in_ptr=mc_in_ptr,
                mc_ar_ptr=mc_ar_ptr,
                lp_ep=lp_ep,
                peers=peers,
                owners=owners,
            )
            rt.warmup()
            return rt

        raise ValueError(f"Unsupported prefill IPC mode: {mode!r}")

    @classmethod
    def create(cls, group: dist.ProcessGroup) -> "Step5PrefillIpcRuntime":
        """Build a 4-GPU prefill Lamport runtime over ``torch.distributed._symmetric_memory``."""
        rank = dist.get_rank(group)
        world = dist.get_world_size(group)
        assert world == WORLD, f"Step5PrefillIpcRuntime requires WORLD=4, got {world}"
        device = torch.device(f"cuda:{rank}")
        num_ctas = min(152, torch.cuda.get_device_properties(device).multi_processor_count)

        lp_in_bytes = LAMPORT_SLOTS * LAMPORT_SLOT_BYTES
        lp_ar_bytes = LAMPORT_SLOTS * LAMPORT_SLOT_BYTES
        total_bytes = lp_in_bytes + lp_ar_bytes + BARRIER_SIG_BYTES

        sym_buf = symm_mem.empty((total_bytes,), dtype=torch.uint8, device=device)
        sym_buf[: lp_in_bytes + lp_ar_bytes].view(torch.uint16).fill_(0x8000)
        sym_buf[lp_in_bytes + lp_ar_bytes :].zero_()
        hdl = symm_mem.rendezvous(sym_buf, group=group)

        peers = tuple((rank + s) % WORLD for s in (1, 2, 3))

        def _order(off: int) -> tuple[int, int, int, int]:
            ptrs = hdl.buffer_ptrs
            return (
                int(ptrs[rank]) + off,
                int(ptrs[peers[0]]) + off,
                int(ptrs[peers[1]]) + off,
                int(ptrs[peers[2]]) + off,
            )

        mc_base = int(hdl.multicast_ptr)
        lp_ep = torch.zeros((LAMPORT_MAX_CTAS,), dtype=torch.int32, device=device)
        gbar_ep = torch.zeros((1,), dtype=torch.int32, device=device)
        torch.cuda.synchronize(device)
        dist.barrier(group)
        return cls(
            rank=rank,
            mode="both",
            device=device,
            num_ctas=num_ctas,
            in_ptrs=_order(0),
            ar_ptrs=_order(lp_in_bytes),
            mc_in_ptr=mc_base,
            mc_ar_ptr=(mc_base + lp_in_bytes) if mc_base else 0,
            lp_ep=lp_ep,
            peers=peers,
            owners=[sym_buf, hdl],
            gbar_ptrs=_order(lp_in_bytes + lp_ar_bytes),
            gbar_ep=gbar_ep,
        )

    def warmup(self) -> None:
        """Pre-compile production CuTe kernels eagerly outside any CUDA graph capture."""
        if self.mode in ("dep4", "both"):
            self._get_dep4_fn(
                num_ctas=self.num_ctas,
                with_shared=True,
                chunk_rpr=LAMPORT_CHUNK_RPR,
                pipelined=True,
                res_fp32=True,
            )
        if self.mode in ("tp4", "both"):
            use_mcst = self.has_multicast
            for with_shared in (False, True):
                self._get_tp4_2stage_fn(
                    num_ctas=self.num_ctas,
                    use_mcst=use_mcst,
                    with_shared=with_shared,
                    shared_is_partial=True,
                    chunk_rpr=LAMPORT_CHUNK_RPR,
                    pipelined=True,
                    res_fp32=True,
                )

    def gpu_barrier(self) -> None:
        assert self.gbar_ptrs is not None and self.gbar_ep is not None
        key = ("gbar",)
        anchor = _dev_anchor(self.device)
        fn = self.cache.get(key)
        if fn is None:
            kern = Step5GpuBarrierCute(self.rank)
            fn = cute.compile(
                kern.run_tvm_ffi,
                from_dlpack(anchor, assumed_align=4),
                *[Int64(0)] * 5,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            self.cache[key] = fn
        s, p0, p1, p2 = self.gbar_ptrs
        fn(anchor, s, p0, p1, p2, self.gbar_ep.data_ptr())

    def _get_dep4_fn(
        self,
        *,
        num_ctas: int,
        with_shared: bool,
        chunk_rpr: int,
        pipelined: bool,
        res_fp32: bool,
    ):
        key = ("dep4_lp", num_ctas, with_shared, chunk_rpr, pipelined, res_fp32)
        fn = self.cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"Warm up Step5PrefillDep4RsLamportCute{key} before capture")
            kern = Step5PrefillDep4RsLamportCute(
                self.rank, num_ctas, with_shared, chunk_rpr, pipelined, res_fp32
            )
            fn = cute.compile(
                kern.run_tvm_ffi,
                from_dlpack(_dev_anchor(self.device), assumed_align=4),
                *[Int64(0)] * 11,
                Int32(1),
                Int32(1),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            self.cache[key] = fn
        return fn

    def _get_tp4_2stage_fn(
        self,
        *,
        num_ctas: int,
        use_mcst: bool,
        with_shared: bool,
        shared_is_partial: bool,
        chunk_rpr: int,
        pipelined: bool,
        res_fp32: bool,
    ):
        key = (
            "tp4_2s",
            num_ctas,
            use_mcst,
            with_shared,
            shared_is_partial,
            chunk_rpr,
            pipelined,
            res_fp32,
        )
        fn = self.cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Warm up Step5PrefillTp4Ar2StageLamportCute{key} before capture"
                )
            kern = Step5PrefillTp4Ar2StageLamportCute(
                self.rank,
                num_ctas,
                use_mcst,
                with_shared,
                shared_is_partial,
                chunk_rpr,
                pipelined,
                res_fp32,
            )
            fn = cute.compile(
                kern.run_tvm_ffi,
                from_dlpack(_dev_anchor(self.device), assumed_align=4),
                *[Int64(0)] * 16,
                Int32(1),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            self.cache[key] = fn
        return fn

    def _get_tp4_1stage_fn(
        self,
        *,
        num_ctas: int,
        with_shared: bool,
        shared_is_partial: bool,
        res_fp32: bool,
    ):
        key = ("tp4_1s", num_ctas, with_shared, shared_is_partial, res_fp32)
        fn = self.cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Warm up Step5PrefillTp4Ar1StageLamportCute{key} before capture"
                )
            kern = Step5PrefillTp4Ar1StageLamportCute(
                self.rank, num_ctas, with_shared, shared_is_partial, res_fp32
            )
            fn = cute.compile(
                kern.run_tvm_ffi,
                from_dlpack(_dev_anchor(self.device), assumed_align=4),
                *[Int64(0)] * 9,
                Int32(1),
                Float32(1e-5),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            self.cache[key] = fn
        return fn

    def dep4_rs_rmsnorm(
        self,
        inp: torch.Tensor,
        res_in: torch.Tensor,
        norm_w: torch.Tensor,
        *,
        shared_expert: Optional[torch.Tensor] = None,
        eps: float = 1e-5,
        local_rows: Optional[int] = None,
        valid_rows: Optional[int] = None,
        num_ctas: Optional[int] = None,
        chunk_rpr: int = LAMPORT_CHUNK_RPR,
        pipelined: bool = True,
        out_norm: Optional[torch.Tensor] = None,
        out_res: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """DEP4 Reduce-Scatter + rank-local Shared + Residual (FP32 or BF16) + Zero-Centred RMSNorm."""
        t_total, h = inp.shape
        assert h == HIDDEN and t_total % WORLD == 0
        t_local = t_total // WORLD if local_rows is None else int(local_rows)
        assert t_total == WORLD * t_local and t_local >= 1
        v_rows = res_in.shape[0] if valid_rows is None else int(valid_rows)
        assert 0 <= v_rows <= t_local
        with_shared = shared_expert is not None
        res_fp32 = res_in.dtype == torch.float32
        nc = self.num_ctas if num_ctas is None else int(num_ctas)

        if out_norm is None:
            out_norm = torch.empty((v_rows, HIDDEN), dtype=torch.bfloat16, device=self.device)
        if out_res is None:
            out_res = res_in

        fn = self._get_dep4_fn(
            num_ctas=nc,
            with_shared=with_shared,
            chunk_rpr=chunk_rpr,
            pipelined=pipelined,
            res_fp32=res_fp32,
        )
        in_s, in_p0, in_p1, in_p2 = self.in_ptrs
        sh_ptr = shared_expert.data_ptr() if with_shared else 0
        fn(
            _dev_anchor(self.device),
            inp.data_ptr(),
            sh_ptr,
            res_in.data_ptr(),
            out_res.data_ptr(),
            norm_w.data_ptr(),
            out_norm.data_ptr(),
            in_s,
            in_p0,
            in_p1,
            in_p2,
            self.lp_ep.data_ptr(),
            t_local,
            v_rows,
            float(eps),
        )
        return out_norm, out_res

    def tp4_ar_rmsnorm(
        self,
        inp: torch.Tensor,
        res_in: torch.Tensor,
        norm_w: torch.Tensor,
        *,
        shared_expert: Optional[torch.Tensor] = None,
        shared_is_partial: bool = True,
        eps: float = 1e-5,
        algo: str = "2stage_mcst",  # "2stage_mcst" | "2stage_p2p" | "1stage_mcst"
        num_ctas: Optional[int] = None,
        chunk_rpr: int = LAMPORT_CHUNK_RPR,
        pipelined: bool = True,
        out_norm: Optional[torch.Tensor] = None,
        out_res: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """TP4 All-Reduce + optional Shared + Residual (FP32 or BF16) + Zero-Centred RMSNorm."""
        t_total, h = inp.shape
        assert h == HIDDEN and t_total % WORLD == 0 and t_total >= WORLD
        t_local = t_total // WORLD
        with_shared = shared_expert is not None
        res_fp32 = res_in.dtype == torch.float32
        nc = self.num_ctas if num_ctas is None else int(num_ctas)

        if out_norm is None:
            out_norm = torch.empty((t_total, HIDDEN), dtype=torch.bfloat16, device=self.device)
        if out_res is None:
            out_res = res_in

        sh_ptr = shared_expert.data_ptr() if with_shared else 0
        in_s, in_p0, in_p1, in_p2 = self.in_ptrs
        anchor = _dev_anchor(self.device)

        if algo == "1stage_mcst" and self.mc_in_ptr != 0:
            fn = self._get_tp4_1stage_fn(
                num_ctas=nc,
                with_shared=with_shared,
                shared_is_partial=shared_is_partial,
                res_fp32=res_fp32,
            )
            fn(
                anchor,
                inp.data_ptr(),
                sh_ptr,
                res_in.data_ptr(),
                out_res.data_ptr(),
                norm_w.data_ptr(),
                out_norm.data_ptr(),
                in_s,
                self.mc_in_ptr,
                self.lp_ep.data_ptr(),
                t_total,
                float(eps),
            )
            return out_norm, out_res

        assert self.ar_ptrs is not None
        use_mcst = algo == "2stage_mcst" and self.mc_ar_ptr != 0
        fn = self._get_tp4_2stage_fn(
            num_ctas=nc,
            use_mcst=use_mcst,
            with_shared=with_shared,
            shared_is_partial=shared_is_partial,
            chunk_rpr=chunk_rpr,
            pipelined=pipelined,
            res_fp32=res_fp32,
        )
        ar_s, ar_p0, ar_p1, ar_p2 = self.ar_ptrs
        fn(
            anchor,
            inp.data_ptr(),
            sh_ptr,
            res_in.data_ptr(),
            out_res.data_ptr(),
            norm_w.data_ptr(),
            out_norm.data_ptr(),
            in_s,
            in_p0,
            in_p1,
            in_p2,
            ar_s,
            ar_p0,
            ar_p1,
            ar_p2,
            self.mc_ar_ptr,
            self.lp_ep.data_ptr(),
            t_local,
            float(eps),
        )
        return out_norm, out_res


def build_step5_prefill_ipc_runtime(
    mapping: Mapping, mode: str
) -> Optional[Step5PrefillIpcRuntime]:
    """Construct the layout-specific 4-GPU prefill Lamport IPC runtime, or ``None`` if unsupported."""
    return Step5PrefillIpcRuntime.create_from_mapping(mapping, mode)
