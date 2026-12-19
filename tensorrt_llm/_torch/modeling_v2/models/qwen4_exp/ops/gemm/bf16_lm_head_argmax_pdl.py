# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""High-bandwidth 1..4-row BF16 LM-head GEMV + fused local shard argmax with PDL (SM103).

Tier 5 (CuTe DSL written for GB300 / SM103). Computes the fused BF16 vocabulary-shard
projection and per-row local argmax for ``M in {1, 2, 3, 4}``, ``K % 128 == 0`` (primary
target ``K = 2560``, ``N in {31040, 62080}`` and general ``N >= 1``) without materializing
the ``[M, N]`` logits tensor:

* **256-bit streaming weight loads**: each warp reads ``W`` directly into registers via
  ``ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32`` (32 bytes / 16 BF16 per thread,
  100% coalesced 128-byte cache lines, double-buffered across K-chunks) with zero shared
  memory staging for weights.
* **L1-cached activations**: because ``W`` uses ``L1::no_allocate``, the tiny ``[M, K]``
  activation (5-20 KB) stays resident in SM103's 256 KB L1 cache and is read via
  ``ld.global.ca.v8.b32`` with zero SMEM allocation for ``X`` and zero SMEM occupancy cliff
  across ``M = 1..4``.
* **Register-direct Tensor Core ``m16n8k16``**: K-permuted 64-element chunks feed four
  ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` instructions per 16 vocab rows
  (FP32 accumulation), with split-K across ``SK`` warps per CTA (2 warps/CTA x 12 CTAs/SM =
  24 warps/SM for ``M <= 3`` and ``N <= 48k``; 4 warps/CTA x 4 CTAs/SM at ``M == 4, N > 48k``),
  compile-time grid specialization (zero register spills at ``maxrregcount=64``), and 2-slot
  SMEM reduction (one ``sync_threads`` per 16-row tile with overlapped dynamic tile pre-grab).
* **PDL**: static weights are L2-prefetched before ``griddepcontrol.wait``; ``X``, scratch,
  outputs, and peer-exchange buffers are touched strictly after ``griddepcontrol.wait``.
  Never releases dependents early so back-to-back launches sharing scratch or a
  ``TPKeyExchange`` channel remain race-free.
* **Exact lowest-index tie-breaking & ``TPKeyExchange`` compatibility**:
  - ``bf16_lm_head_argmax_pdl`` returns ``(max_vals [M] fp32, max_ids [M] int32)`` directly
    consumable by ``TPKeyExchange.argmax_tokens(max_vals, max_ids, vocab_offset, ...)``.
  - ``bf16_lm_head_argmax_exchange_pdl`` optionally executes the ``TPKeyExchange`` LL-protocol
    exchange inside the last CTA (same protocol as ``trtllm::lm_head_argmax`` /
    ``ll_exchange.TPKeyExchange.channel_protocol_args``) for single-launch global greedy
    token selection.
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

try:
    from cutlass.memory import SmemAllocator as _SmemAllocator
except ImportError:  # older CuTe DSL
    from cutlass.utils import SmemAllocator as _SmemAllocator

#: Largest row count one launch serves (m16n8k16 n=8 tile; tuned for M in 1..4).
MAX_ROWS = 4
#: Maximum CTAs one launch allocates scratch for (covers up to 16 CTAs/SM on 256 SMs).
MAX_SCRATCH_CTAS = 4096


def _asm(
    res, operands, text: str, constraints: str, side_effects: bool = True, *, loc=None, ip=None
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


def _struct_i32(n: int):
    return llvm.StructType.get_literal([T.i32()] * n)


def _struct_f32(n: int):
    return llvm.StructType.get_literal([T.f32()] * n)


def _unpack_i32(out, n: int, loc=None, ip=None):
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(n))


def _unpack_f32(out, n: int, loc=None, ip=None):
    return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _gdc_wait(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _smem_addr(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(ptr.toint(loc=loc, ip=ip))


@dsl_user_op
def _bulk_prefetch_l2(addr: Int64, nbytes: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(nbytes, loc, ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_v8_evict(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(8),
        [_i64(addr, loc, ip)],
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 8, loc, ip)


@dsl_user_op
def _ld_v8_ca(addr: Int64, *, loc=None, ip=None):
    # side_effects=True prevents LLVM from hoisting activation loads above griddepcontrol.wait.
    out = _asm(
        _struct_i32(8),
        [_i64(addr, loc, ip)],
        "ld.global.ca.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        True,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 8, loc, ip)


@dsl_user_op
def _st_shared_v4_f32(
    addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _f32(a, loc, ip), _f32(b, loc, ip), _f32(c, loc, ip), _f32(d, loc, ip)],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_f32(addr: Int32, *, loc=None, ip=None):
    out = _asm(
        _struct_f32(4),
        [_i32(addr, loc, ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_f32(out, 4, loc, ip)


@dsl_user_op
def _mma_bf16_m16n8k16(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
):
    out = _asm(
        _struct_f32(4),
        [_i32(v, loc, ip) for v in (a0, a1, a2, a3, b0, b1)]
        + [_f32(v, loc, ip) for v in (c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_f32(out, 4, loc, ip)


@dsl_user_op
def _warp_max_u64_stride4(val: Int64, *, loc=None, ip=None) -> Int64:
    """Reduce unsigned 64-bit max across the 8 lanes sharing q = lane & 3 (offsets 16, 8, 4)."""
    return Int64(
        _asm(
            T.i64(),
            [_i64(val, loc, ip)],
            "{\n\t.reg .b32 lo, hi, tlo, thi;\n\t.reg .u64 v, y;\n\t"
            "mov.b64 v, $1;\n\t"
            "mov.b64 {lo, hi}, v;\n\t"
            "shfl.sync.bfly.b32 tlo, lo, 16, 0x1f, 0xffffffff;\n\t"
            "shfl.sync.bfly.b32 thi, hi, 16, 0x1f, 0xffffffff;\n\t"
            "mov.b64 y, {tlo, thi}; max.u64 v, v, y;\n\t"
            "mov.b64 {lo, hi}, v;\n\t"
            "shfl.sync.bfly.b32 tlo, lo, 8, 0x1f, 0xffffffff;\n\t"
            "shfl.sync.bfly.b32 thi, hi, 8, 0x1f, 0xffffffff;\n\t"
            "mov.b64 y, {tlo, thi}; max.u64 v, v, y;\n\t"
            "mov.b64 {lo, hi}, v;\n\t"
            "shfl.sync.bfly.b32 tlo, lo, 4, 0x1f, 0xffffffff;\n\t"
            "shfl.sync.bfly.b32 thi, hi, 4, 0x1f, 0xffffffff;\n\t"
            "mov.b64 y, {tlo, thi}; max.u64 v, v, y;\n\t"
            "mov.b64 $0, v;\n\t}",
            "=l,l",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_max_u64_all(val: Int64, *, loc=None, ip=None) -> Int64:
    """Reduce unsigned 64-bit max across all 32 lanes."""
    return Int64(
        _asm(
            T.i64(),
            [_i64(val, loc, ip)],
            "{\n\t.reg .b32 lo, hi, tlo, thi;\n\t.reg .u64 v, y;\n\t"
            "mov.b64 v, $1;\n\t"
            "mov.b64 {lo, hi}, v;\n\t"
            "shfl.sync.bfly.b32 tlo, lo, 16, 0x1f, 0xffffffff;\n\t"
            "shfl.sync.bfly.b32 thi, hi, 16, 0x1f, 0xffffffff;\n\t"
            "mov.b64 y, {tlo, thi}; max.u64 v, v, y;\n\t"
            "mov.b64 {lo, hi}, v;\n\t"
            "shfl.sync.bfly.b32 tlo, lo, 8, 0x1f, 0xffffffff;\n\t"
            "shfl.sync.bfly.b32 thi, hi, 8, 0x1f, 0xffffffff;\n\t"
            "mov.b64 y, {tlo, thi}; max.u64 v, v, y;\n\t"
            "mov.b64 {lo, hi}, v;\n\t"
            "shfl.sync.bfly.b32 tlo, lo, 4, 0x1f, 0xffffffff;\n\t"
            "shfl.sync.bfly.b32 thi, hi, 4, 0x1f, 0xffffffff;\n\t"
            "mov.b64 y, {tlo, thi}; max.u64 v, v, y;\n\t"
            "mov.b64 {lo, hi}, v;\n\t"
            "shfl.sync.bfly.b32 tlo, lo, 2, 0x1f, 0xffffffff;\n\t"
            "shfl.sync.bfly.b32 thi, hi, 2, 0x1f, 0xffffffff;\n\t"
            "mov.b64 y, {tlo, thi}; max.u64 v, v, y;\n\t"
            "mov.b64 {lo, hi}, v;\n\t"
            "shfl.sync.bfly.b32 tlo, lo, 1, 0x1f, 0xffffffff;\n\t"
            "shfl.sync.bfly.b32 thi, hi, 1, 0x1f, 0xffffffff;\n\t"
            "mov.b64 y, {tlo, thi}; max.u64 v, v, y;\n\t"
            "mov.b64 $0, v;\n\t}",
            "=l,l",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _argmax_key_u64(val: Float32, idx: Int32, round_bf16: int, *, loc=None, ip=None) -> Int64:
    """Unsigned 64-bit argmax key identical to ``lmHeadArgmax.cu:argmaxKey``:
    highest value wins, ties go to lowest ``idx``, ``-0.0 == +0.0``, 0 is below every key."""
    rnd = "cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 vf, h;\n\t" if round_bf16 else "mov.f32 vf, $1;\n\t"
    return Int64(
        _asm(
            T.i64(),
            [_f32(val, loc, ip), _i32(idx, loc, ip)],
            "{\n\t.reg .b16 h;\n\t.reg .f32 vf;\n\t.reg .b32 u, sgn, inv, hi, lo;\n\t"
            ".reg .pred pneg, pnz;\n\t"
            + rnd
            + "mov.b32 u, vf;\n\t"
            "setp.eq.b32 pnz, u, 0x80000000;\n\t"
            "selp.b32 u, 0, u, pnz;\n\t"
            "and.b32 sgn, u, 0x80000000;\n\t"
            "setp.ne.b32 pneg, sgn, 0;\n\t"
            "not.b32 inv, u;\n\t"
            "or.b32 hi, u, 0x80000000;\n\t"
            "selp.b32 hi, inv, hi, pneg;\n\t"
            "sub.u32 lo, 0xffffffff, $2;\n\t"
            "mov.b64 $0, {lo, hi};\n\t}",
            "=l,f,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shift_key_index(local_key: Int64, vocab_offset: Int32, *, loc=None, ip=None) -> Int64:
    """Shift a local argmax key by ``vocab_offset`` (``lo -= vocab_offset``) in one instruction
    outside the hot inner loop."""
    return Int64(
        _asm(
            T.i64(),
            [_i64(local_key, loc, ip), _i32(vocab_offset, loc, ip)],
            "{\n\t.reg .b32 lo, hi;\n\tmov.b64 {lo, hi}, $1;\n\tsub.u32 lo, lo, $2;\n\t"
            "mov.b64 $0, {lo, hi};\n\t}",
            "=l,l,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max_u64(a: Int64, b: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [_i64(a, loc, ip), _i64(b, loc, ip)],
            "max.u64 $0, $1, $2;",
            "=l,l,l",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_u64(addr: Int32, val: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _i64(val, loc, ip)],
        "st.shared.u64 [$0], $1;",
        "r,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_u64(addr: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [_i32(addr, loc, ip)],
            "ld.shared.u64 $0, [$1];",
            "=l,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_i32(addr: Int32, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(val, loc, ip)],
        "st.shared.u32 [$0], $1;",
        "r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_i32(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(addr, loc, ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_u64(addr: Int64, val: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i64(val, loc, ip)],
        "st.global.u64 [$0], $1;",
        "l,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_u64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [_i64(addr, loc, ip)],
            "ld.global.cg.u64 $0, [$1];",
            "=l,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_u64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [_i64(addr, loc, ip)],
            "ld.global.u64 $0, [$1];",
            "=l,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_volatile_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "ld.volatile.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_volatile_u64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [_i64(addr, loc, ip)],
            "ld.volatile.global.u64 $0, [$1];",
            "=l,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_volatile_u64(addr: Int64, val: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i64(val, loc, ip)],
        "st.volatile.global.u64 [$0], $1;",
        "l,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_add_acq_rel_u32(addr: Int64, inc: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip), _i32(inc, loc, ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atomic_add_relaxed_u32(addr: Int64, inc: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip), _i32(inc, loc, ip)],
            "atom.relaxed.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_u32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(val, loc, ip)],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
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
def _decode_key_val_idx(key: Int64, *, loc=None, ip=None):
    """Decode unsigned 64-bit argmax key -> ``(val_fp32, idx_int32)``."""
    out = _asm(
        llvm.StructType.get_literal([T.f32(), T.i32()]),
        [_i64(key, loc, ip)],
        "{\n\t.reg .b32 lo, hi, sgn, inv, u;\n\t.reg .pred ppos;\n\t"
        "mov.b64 {lo, hi}, $2;\n\t"
        "sub.u32 $1, 0xffffffff, lo;\n\t"
        "and.b32 sgn, hi, 0x80000000;\n\t"
        "setp.ne.b32 ppos, sgn, 0;\n\t"
        "and.b32 u, hi, 0x7fffffff;\n\t"
        "not.b32 inv, hi;\n\t"
        "selp.b32 u, u, inv, ppos;\n\t"
        "mov.b32 $0, u;\n\t}",
        "=f,=r,l",
        False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pack_exchange_packets(key: Int64, epoch: Int32, *, loc=None, ip=None):
    """Split unsigned 64-bit key into TPKeyExchange LL packets ``(pkt_lo, pkt_hi)``."""
    out = _asm(
        llvm.StructType.get_literal([T.i64(), T.i64()]),
        [_i64(key, loc, ip), _i32(epoch, loc, ip)],
        "{\n\t.reg .b32 lo, hi;\n\t"
        "mov.b64 {lo, hi}, $2;\n\t"
        "xor.b32 hi, hi, 0x80000000;\n\t"
        "mov.b64 $0, {lo, $3};\n\t"
        "mov.b64 $1, {hi, $3};\n\t}",
        "=l,=l,l,r",
        False,
        loc=loc,
        ip=ip,
    )
    return (
        Int64(llvm.extractvalue(T.i64(), out, [0], loc=loc, ip=ip)),
        Int64(llvm.extractvalue(T.i64(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _unpack_exchange_check(pkt_lo: Int64, pkt_hi: Int64, epoch: Int32, *, loc=None, ip=None):
    """Return ``(ready_i32, unsigned_key_i64)`` from a pair of received TPKeyExchange packets."""
    out = _asm(
        llvm.StructType.get_literal([T.i32(), T.i64()]),
        [_i64(pkt_lo, loc, ip), _i64(pkt_hi, loc, ip), _i32(epoch, loc, ip)],
        "{\n\t.reg .b32 lo, e0, hi, e1;\n\t.reg .pred p0, p1, pok;\n\t"
        "mov.b64 {lo, e0}, $2;\n\t"
        "mov.b64 {hi, e1}, $3;\n\t"
        "setp.eq.u32 p0, e0, $4;\n\t"
        "setp.eq.u32 p1, e1, $4;\n\t"
        "and.pred pok, p0, p1;\n\t"
        "selp.u32 $0, 1, 0, pok;\n\t"
        "xor.b32 hi, hi, 0x80000000;\n\t"
        "mov.b64 $1, {lo, hi};\n\t}",
        "=r,=l,l,l,r",
        False,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), out, [0], loc=loc, ip=ip)),
        Int64(llvm.extractvalue(T.i64(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _key_to_token(key: Int64, *, loc=None, ip=None) -> Int32:
    """Extract global token index ``0xFFFFFFFF - low32(key)``."""
    return Int32(
        _asm(
            T.i32(),
            [_i64(key, loc, ip)],
            "{\n\t.reg .b32 lo, hi;\n\tmov.b64 {lo, hi}, $1;\n\tsub.u32 $0, 0xffffffff, lo;\n\t}",
            "=r,l",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _next_epoch(epoch: Int32, *, loc=None, ip=None) -> Int32:
    """Advance TPKeyExchange epoch skipping 0 (zeroed buffers hold epoch-0 packets)."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(epoch, loc, ip)],
            "{\n\t.reg .b32 nxt;\n\t.reg .pred pz;\n\tadd.u32 nxt, $1, 1;\n\t"
            "setp.eq.u32 pz, nxt, 0;\n\tselp.u32 $0, 2, nxt, pz;\n\t}",
            "=r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


class _Bf16LmHeadArgmaxKernel:
    """Lean local-shard BF16 LM-head GEMV + argmax kernel (compile-time grid -> zero spills)."""

    def __init__(
        self,
        *,
        m: int,
        k: int,
        split_k: int,
        grid: int,
        round_bf16: bool = True,
        pdl: bool = True,
    ) -> None:
        assert 1 <= m <= MAX_ROWS
        assert k % (64 * split_k) == 0 and split_k >= 2 and grid >= 1
        self.m = m
        self.k = k
        self.split_k = split_k
        self.warps = split_k
        self.threads = split_k * 32
        self.grid = grid
        self.chunks_total = k // 64
        self.chunks_per_warp = self.chunks_total // split_k
        self.round_bf16 = 1 if round_bf16 else 0
        self.pdl = pdl

    def smem_bytes(self) -> int:
        sk_bytes = 2 * self.split_k * 32 * 4 * 4
        red_bytes = max(self.warps, 1) * self.m * 8 + 64
        return -(-sk_bytes // 128) * 128 + -(-red_bytes // 128) * 128 + 128

    @cute.jit
    def _gemv_and_cta_reduce(
        self,
        x_ptr: Int64,
        w_ptr: Int64,
        n_rows: Int32,
        parts_ptr: Int64,
        ctrl_ptr: Int64,
        ssk_base: Int32,
        sred_base: Int32,
        sflag_base: Int32,
        tidx,
        bidx,
        warp,
        lane,
    ) -> Int32:
        r = lane // 4
        q = lane % 4

        M: cutlass.Constexpr = self.m
        K: cutlass.Constexpr = self.k
        W: cutlass.Constexpr = self.warps
        G: cutlass.Constexpr = self.grid
        SK: cutlass.Constexpr = self.split_k
        CH_W: cutlass.Constexpr = self.chunks_per_warp
        ROW_BYTES: cutlass.Constexpr = K * 2
        SLOT_STRIDE: cutlass.Constexpr = SK * 32 * 16
        c_start = warp * CH_W

        n_tiles = (n_rows + Int32(15)) // Int32(16)
        m_clamp = cutlass.min(r, Int32(M - 1))
        x_lane_base = x_ptr + Int64(m_clamp) * Int64(ROW_BYTES) + Int64(c_start * 128 + q * 32)

        # PDL pre-wait: prefetch this CTA's first static 16-row weight tile into L2.
        if const_expr(self.pdl):
            if tidx == 0 and bidx < n_tiles:
                pf_rows = cutlass.min(Int32(16), n_rows - bidx * Int32(16))
                if pf_rows > Int32(0):
                    _bulk_prefetch_l2(
                        w_ptr + Int64(bidx * Int32(16)) * Int64(ROW_BYTES),
                        pf_rows * Int32(ROW_BYTES),
                    )
            _gdc_wait()

        best_e = Int64(0)
        best_o = Int64(0)
        slot = Int32(0)
        t_cur = bidx

        while t_cur < n_tiles:
            if tidx == 0:
                tn = Int32(G) + _atomic_add_relaxed_u32(ctrl_ptr + Int64(128), Int32(1))
                _st_shared_i32(sflag_base + Int32(4) + (Int32(1) - slot) * Int32(4), tn)

            row0 = t_cur * Int32(16)
            row_lo = cutlass.min(row0 + r, n_rows - Int32(1))
            row_hi = cutlass.min(row0 + r + Int32(8), n_rows - Int32(1))
            p_lo = w_ptr + Int64(row_lo) * Int64(ROW_BYTES) + Int64(c_start * 128 + q * 32)
            p_hi = w_ptr + Int64(row_hi) * Int64(ROW_BYTES) + Int64(c_start * 128 + q * 32)

            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = _ld_v8_evict(p_lo)
            wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = _ld_v8_evict(p_hi)
            for ci in cutlass.range_constexpr(CH_W):
                if const_expr(ci + 1 < CH_W):
                    off_n: cutlass.Constexpr = (ci + 1) * 128
                    nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7 = _ld_v8_evict(p_lo + Int64(off_n))
                    nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7 = _ld_v8_evict(p_hi + Int64(off_n))
                x0, x1, x2, x3, x4, x5, x6, x7 = _ld_v8_ca(x_lane_base + Int64(ci * 128))
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl0, wh0, wl1, wh1, x0, x1, c0, c1, c2, c3)
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl2, wh2, wl3, wh3, x2, x3, c0, c1, c2, c3)
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl4, wh4, wl5, wh5, x4, x5, c0, c1, c2, c3)
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl6, wh6, wl7, wh7, x6, x7, c0, c1, c2, c3)
                if const_expr(ci + 1 < CH_W):
                    wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = (
                        nl0,
                        nl1,
                        nl2,
                        nl3,
                        nl4,
                        nl5,
                        nl6,
                        nl7,
                    )
                    wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = (
                        nh0,
                        nh1,
                        nh2,
                        nh3,
                        nh4,
                        nh5,
                        nh6,
                        nh7,
                    )

            sb = ssk_base + slot * Int32(SLOT_STRIDE)
            _st_shared_v4_f32(sb + Int32((warp * 32 + lane) * 16), c0, c1, c2, c3)
            cute.arch.sync_threads()

            if warp == 0:
                s0, s1, s2, s3 = _ld_shared_v4_f32(sb + Int32((0 * 32 + lane) * 16))
                for k_i in cutlass.range_constexpr(SK - 1):
                    u0, u1, u2, u3 = _ld_shared_v4_f32(sb + Int32(((k_i + 1) * 32 + lane) * 16))
                    s0 = s0 + u0
                    s1 = s1 + u1
                    s2 = s2 + u2
                    s3 = s3 + u3
                if (2 * q) < M:
                    if (row0 + r) < n_rows:
                        best_e = _max_u64(best_e, _argmax_key_u64(s0, row0 + r, self.round_bf16))
                    if (row0 + r + Int32(8)) < n_rows:
                        best_e = _max_u64(
                            best_e, _argmax_key_u64(s2, row0 + r + Int32(8), self.round_bf16)
                        )
                if (2 * q + 1) < M:
                    if (row0 + r) < n_rows:
                        best_o = _max_u64(best_o, _argmax_key_u64(s1, row0 + r, self.round_bf16))
                    if (row0 + r + Int32(8)) < n_rows:
                        best_o = _max_u64(
                            best_o, _argmax_key_u64(s3, row0 + r + Int32(8), self.round_bf16)
                        )

            t_cur = _ld_shared_i32(sflag_base + Int32(4) + (Int32(1) - slot) * Int32(4))
            slot = Int32(1) - slot

        if warp == 0:
            best_e = _warp_max_u64_stride4(best_e)
            best_o = _warp_max_u64_stride4(best_o)
            if r == 0:
                if (2 * q) < M:
                    _st_global_u64(parts_ptr + Int64((bidx * M + 2 * q) * 8), best_e)
                if (2 * q + 1) < M:
                    _st_global_u64(parts_ptr + Int64((bidx * M + 2 * q + 1) * 8), best_o)
        cute.arch.sync_threads()

        if tidx == 0:
            arrived = _atomic_add_acq_rel_u32(ctrl_ptr, Int32(1))
            is_last = Int32(0)
            if arrived == Int32(G - 1):
                is_last = Int32(1)
            _st_shared_i32(sflag_base, is_last)
        cute.arch.sync_threads()
        return _ld_shared_i32(sflag_base)

    @cute.jit
    def __call__(
        self,
        x_ptr: Int64,
        w_ptr: Int64,
        n_rows: Int32,
        parts_ptr: Int64,
        ctrl_ptr: Int64,
        out_val_ptr: Int64,
        out_id_ptr: Int64,
        stream: cuda_drv.CUstream,
    ) -> None:
        self.kernel(
            x_ptr, w_ptr, n_rows, parts_ptr, ctrl_ptr, out_val_ptr, out_id_ptr
        ).launch(
            grid=[self.grid, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: Int64,
        w_ptr: Int64,
        n_rows: Int32,
        parts_ptr: Int64,
        ctrl_ptr: Int64,
        out_val_ptr: Int64,
        out_id_ptr: Int64,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        M: cutlass.Constexpr = self.m
        W: cutlass.Constexpr = self.warps
        G: cutlass.Constexpr = self.grid
        SK: cutlass.Constexpr = self.split_k

        smem = _SmemAllocator()
        s_sk = smem.allocate_tensor(
            Float32, cute.make_layout((2 * SK * 32 * 4,)), byte_alignment=128
        )
        ssk_base = _smem_addr(s_sk.iterator)
        s_red = smem.allocate_tensor(Int64, cute.make_layout((W * M,)), byte_alignment=16)
        sred_base = _smem_addr(s_red.iterator)
        s_flag = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        sflag_base = _smem_addr(s_flag.iterator)

        is_last = self._gemv_and_cta_reduce(
            x_ptr, w_ptr, n_rows, parts_ptr, ctrl_ptr,
            ssk_base, sred_base, sflag_base, tidx, bidx, warp, lane,
        )
        if is_last != Int32(0):
            if tidx == 0:
                _st_global_u32(ctrl_ptr, Int32(0))
                _st_global_u32(ctrl_ptr + Int64(128), Int32(0))
            for m_i in cutlass.range_constexpr(M):
                lbest = Int64(0)
                for b_i in cutlass.range(tidx, G, W * 32):
                    lbest = _max_u64(
                        lbest, _ld_global_cg_u64(parts_ptr + Int64((b_i * M + m_i) * 8))
                    )
                lbest = _warp_max_u64_all(lbest)
                if lane == 0:
                    _st_shared_u64(sred_base + Int32((warp * M + m_i) * 8), lbest)
            cute.arch.sync_threads()
            if tidx == 0:
                for m_i in cutlass.range_constexpr(M):
                    fkey = _ld_shared_u64(sred_base + Int32(m_i * 8))
                    for w_i in cutlass.range_constexpr(W - 1):
                        fkey = _max_u64(
                            fkey, _ld_shared_u64(sred_base + Int32(((w_i + 1) * M + m_i) * 8))
                        )
                    fval, fid = _decode_key_val_idx(fkey)
                    _st_global_f32(out_val_ptr + Int64(m_i * 4), fval)
                    _st_global_u32(out_id_ptr + Int64(m_i * 4), fid)


class _Bf16LmHeadArgmaxExchangeKernel(_Bf16LmHeadArgmaxKernel):
    """Same hot GEMV+argmax loop with single-launch TPKeyExchange epilogue in the last CTA
    (``vocab_offset`` applied once after local reduction -> zero register overhead in hot loop)."""

    @cute.jit
    def __call__(
        self,
        x_ptr: Int64,
        w_ptr: Int64,
        n_rows: Int32,
        vocab_offset: Int32,
        parts_ptr: Int64,
        ctrl_ptr: Int64,
        out_id_ptr: Int64,
        epoch_ptr: Int64,
        peers_ptr: Int64,
        exch_words: Int32,
        rank: Int32,
        nranks: Int32,
        stream: cuda_drv.CUstream,
    ) -> None:
        self.kernel_exch(
            x_ptr,
            w_ptr,
            n_rows,
            vocab_offset,
            parts_ptr,
            ctrl_ptr,
            out_id_ptr,
            epoch_ptr,
            peers_ptr,
            exch_words,
            rank,
            nranks,
        ).launch(
            grid=[self.grid, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel_exch(
        self,
        x_ptr: Int64,
        w_ptr: Int64,
        n_rows: Int32,
        vocab_offset: Int32,
        parts_ptr: Int64,
        ctrl_ptr: Int64,
        out_id_ptr: Int64,
        epoch_ptr: Int64,
        peers_ptr: Int64,
        exch_words: Int32,
        rank: Int32,
        nranks: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        M: cutlass.Constexpr = self.m
        W: cutlass.Constexpr = self.warps
        G: cutlass.Constexpr = self.grid
        SK: cutlass.Constexpr = self.split_k

        smem = _SmemAllocator()
        s_sk = smem.allocate_tensor(
            Float32, cute.make_layout((2 * SK * 32 * 4,)), byte_alignment=128
        )
        ssk_base = _smem_addr(s_sk.iterator)
        s_red = smem.allocate_tensor(Int64, cute.make_layout((W * M,)), byte_alignment=16)
        sred_base = _smem_addr(s_red.iterator)
        s_flag = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        sflag_base = _smem_addr(s_flag.iterator)

        is_last = self._gemv_and_cta_reduce(
            x_ptr, w_ptr, n_rows, parts_ptr, ctrl_ptr,
            ssk_base, sred_base, sflag_base, tidx, bidx, warp, lane,
        )
        if is_last != Int32(0):
            if tidx == 0:
                _st_global_u32(ctrl_ptr, Int32(0))
                _st_global_u32(ctrl_ptr + Int64(128), Int32(0))
            for m_i in cutlass.range_constexpr(M):
                lbest = Int64(0)
                for b_i in cutlass.range(tidx, G, W * 32):
                    lbest = _max_u64(
                        lbest, _ld_global_cg_u64(parts_ptr + Int64((b_i * M + m_i) * 8))
                    )
                lbest = _warp_max_u64_all(lbest)
                if lane == 0:
                    _st_shared_u64(sred_base + Int32((warp * M + m_i) * 8), lbest)
            cute.arch.sync_threads()
            if tidx == 0:
                for m_i in cutlass.range_constexpr(M):
                    fkey = _ld_shared_u64(sred_base + Int32(m_i * 8))
                    for w_i in cutlass.range_constexpr(W - 1):
                        fkey = _max_u64(
                            fkey, _ld_shared_u64(sred_base + Int32(((w_i + 1) * M + m_i) * 8))
                        )
                    _st_shared_u64(
                        sred_base + Int32(m_i * 8), _shift_key_index(fkey, vocab_offset)
                    )
            cute.arch.sync_threads()

            if nranks <= Int32(1):
                if tidx < M:
                    local_k = _ld_shared_u64(sred_base + Int32(tidx * 8))
                    _st_global_u32(out_id_ptr + Int64(tidx * 4), _key_to_token(local_k))
            else:
                epoch = _ld_volatile_u32(epoch_ptr)
                if tidx < M:
                    local_k = _ld_shared_u64(sred_base + Int32(tidx * 8))
                    pkt_lo, pkt_hi = _pack_exchange_packets(local_k, epoch)
                    slot_words = (epoch & Int32(1)) * nranks * exch_words
                    sent_bytes = Int64(slot_words + rank * exch_words + Int32(2) * tidx) * Int64(8)
                    rr = Int32(0)
                    while rr < nranks:
                        p_base = _ld_global_u64(peers_ptr + Int64(rr) * Int64(8))
                        _st_volatile_u64(p_base + sent_bytes, pkt_lo)
                        _st_volatile_u64(p_base + sent_bytes + Int64(8), pkt_hi)
                        rr = rr + Int32(1)
                    my_base = _ld_global_u64(peers_ptr + Int64(rank) * Int64(8))
                    global_k = Int64(0)
                    rr = Int32(0)
                    while rr < nranks:
                        recv_addr = my_base + Int64(
                            slot_words + rr * exch_words + Int32(2) * tidx
                        ) * Int64(8)
                        ready = Int32(0)
                        rkey = Int64(0)
                        while ready == Int32(0):
                            glo = _ld_volatile_u64(recv_addr)
                            ghi = _ld_volatile_u64(recv_addr + Int64(8))
                            ready, rkey = _unpack_exchange_check(glo, ghi, epoch)
                        global_k = _max_u64(global_k, rkey)
                        rr = rr + Int32(1)
                    _st_global_u32(out_id_ptr + Int64(tidx * 4), _key_to_token(global_k))
                cute.arch.sync_threads()
                if tidx == 0:
                    _st_global_u32(epoch_ptr, _next_epoch(epoch))


def _launch_config(m: int, n: int, k: int, sms: int) -> Tuple[int, int, int]:
    """Return ``(split_k, grid_ctas, maxrregcount)`` tuned for GB300 (152 SMs)."""
    n_tiles = max(1, (n + 15) // 16)
    if m == 4 and n > 48000 and k % 256 == 0:
        split_k, cpsm, maxr = 4, 4, 80
    else:
        split_k, cpsm, maxr = 2, 12, 64
    grid_ctas = min(MAX_SCRATCH_CTAS, min(sms * cpsm, n_tiles))
    return split_k, max(1, grid_ctas), maxr


@functools.lru_cache(maxsize=None)
def _device_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.lru_cache(maxsize=None)
def _default_scratch(device_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-device persistent scratch ``(parts, ctrl)``, always zeroed at launch end."""
    dev = torch.device("cuda", device_index)
    parts = torch.zeros(MAX_SCRATCH_CTAS * MAX_ROWS, dtype=torch.int64, device=dev)
    ctrl = torch.zeros(64, dtype=torch.int32, device=dev)
    return parts, ctrl


def make_scratch(device: torch.device | int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Allocate a dedicated scratch pair ``(parts, ctrl)`` for a head instance."""
    parts = torch.zeros(MAX_SCRATCH_CTAS * MAX_ROWS, dtype=torch.int64, device=device)
    ctrl = torch.zeros(64, dtype=torch.int32, device=device)
    return parts, ctrl


@functools.lru_cache(maxsize=None)
def _compiled_local(m: int, k: int, split_k: int, grid: int, round_bf16: bool, pdl: bool, maxr: int):
    kern = _Bf16LmHeadArgmaxKernel(
        m=m, k=k, split_k=split_k, grid=grid, round_bf16=round_bf16, pdl=pdl
    )
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    z64 = Int64(0)
    return cute_ext.compile(
        kern,
        z64,
        z64,
        Int32(0),
        z64,
        z64,
        z64,
        z64,
        stream,
        options=f"--ptxas-options -maxrregcount={maxr}",
    )


@functools.lru_cache(maxsize=None)
def _compiled_exchange(
    m: int, k: int, split_k: int, grid: int, round_bf16: bool, pdl: bool, maxr: int
):
    kern = _Bf16LmHeadArgmaxExchangeKernel(
        m=m, k=k, split_k=split_k, grid=grid, round_bf16=round_bf16, pdl=pdl
    )
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    z64 = Int64(0)
    z32 = Int32(0)
    return cute_ext.compile(
        kern,
        z64,
        z64,
        z32,
        z32,
        z64,
        z64,
        z64,
        z64,
        z64,
        z32,
        z32,
        z32,
        stream,
        options=f"--ptxas-options -maxrregcount={maxr}",
    )


def _align_input(x: torch.Tensor) -> torch.Tensor:
    if (
        x.stride(-1) != 1
        or x.data_ptr() % 32 != 0
        or (x.shape[0] > 1 and (x.stride(0) * x.element_size()) % 32 != 0)
    ):
        return x.clone(memory_format=torch.contiguous_format)
    return x


def bf16_lm_head_argmax_pdl(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    round_logits: bool = True,
    pdl: bool = True,
    out_vals: Optional[torch.Tensor] = None,
    out_ids: Optional[torch.Tensor] = None,
    scratch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16 LM-head GEMV + local shard argmax with PDL.

    Returns ``(max_vals [M] fp32, max_ids [M] int32)`` with exact lowest-index tie-breaking,
    directly consumable by ``TPKeyExchange.argmax_tokens(max_vals, max_ids, vocab_offset)``.
    """
    m, k = x.shape
    n = weight.shape[0]
    assert 1 <= m <= MAX_ROWS, f"M={m} outside 1..{MAX_ROWS}"
    assert weight.shape == (n, k) and weight.dtype == torch.bfloat16 and weight.is_contiguous()
    assert x.dtype == torch.bfloat16 and k % 128 == 0 and n >= 1
    assert weight.data_ptr() % 32 == 0, "weight must be 32-byte aligned"

    x = _align_input(x)
    dev = x.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = _device_sm_count(dev_idx)
    split_k, grid_ctas, maxr = _launch_config(m, n, k, sms)
    use_pdl = bool(pdl and get_env_enable_pdl())

    parts, ctrl = _default_scratch(dev_idx) if scratch is None else scratch
    if out_vals is None:
        out_vals = torch.empty(m, dtype=torch.float32, device=dev)
    if out_ids is None:
        out_ids = torch.empty(m, dtype=torch.int32, device=dev)

    fn = _compiled_local(m, k, split_k, grid_ctas, bool(round_logits), use_pdl, maxr)
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(
        Int64(x.data_ptr()),
        Int64(weight.data_ptr()),
        Int32(n),
        Int64(parts.data_ptr()),
        Int64(ctrl.data_ptr()),
        Int64(out_vals.data_ptr()),
        Int64(out_ids.data_ptr()),
        stream,
    )
    return out_vals, out_ids


def bf16_lm_head_argmax_exchange_pdl(
    x: torch.Tensor,
    weight: torch.Tensor,
    vocab_offset: int = 0,
    *,
    round_logits: bool = True,
    pdl: bool = True,
    exchange_epoch: Optional[torch.Tensor] = None,
    peers: Optional[torch.Tensor] = None,
    exchange_words: int = 0,
    rank: int = 0,
    nranks: int = 1,
    out: Optional[torch.Tensor] = None,
    scratch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Single-launch fused BF16 LM-head GEMV + argmax + optional ``TPKeyExchange`` LL exchange.

    Drop-in replacement for ``torch.ops.trtllm.lm_head_argmax`` for ``1 <= M <= 4``,
    ``K % 128 == 0``, BF16 weights on SM103.
    """
    m, k = x.shape
    n = weight.shape[0]
    assert 1 <= m <= MAX_ROWS, f"M={m} outside 1..{MAX_ROWS}"
    assert weight.shape == (n, k) and weight.dtype == torch.bfloat16 and weight.is_contiguous()
    assert x.dtype == torch.bfloat16 and k % 128 == 0 and n >= 1
    assert weight.data_ptr() % 32 == 0, "weight must be 32-byte aligned"
    if nranks > 1:
        assert exchange_epoch is not None and peers is not None
        assert exchange_words >= 2 * m and 0 <= rank < nranks

    x = _align_input(x)
    dev = x.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = _device_sm_count(dev_idx)
    split_k, grid_ctas, maxr = _launch_config(m, n, k, sms)
    use_pdl = bool(pdl and get_env_enable_pdl())

    parts, ctrl = _default_scratch(dev_idx) if scratch is None else scratch
    if out is None:
        out = torch.empty(m, dtype=torch.int32, device=dev)

    fn = _compiled_exchange(m, k, split_k, grid_ctas, bool(round_logits), use_pdl, maxr)
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(
        Int64(x.data_ptr()),
        Int64(weight.data_ptr()),
        Int32(n),
        Int32(vocab_offset),
        Int64(parts.data_ptr()),
        Int64(ctrl.data_ptr()),
        Int64(out.data_ptr()),
        Int64(exchange_epoch.data_ptr()) if exchange_epoch is not None else Int64(0),
        Int64(peers.data_ptr()) if peers is not None else Int64(0),
        Int32(exchange_words),
        Int32(rank),
        Int32(nranks),
        stream,
    )
    return out


def _cell(why: str, m: int, n: int, k: int, round_logits: bool = True, pdl: bool = True) -> Cell:
    return Cell(why=why, spec=dict(m=m, n=n, k=k, round_logits=round_logits, pdl=pdl))


class Bf16LmHeadArgmaxPdl(OpWrapper):
    """Fused BF16 LM-head GEMV + local shard argmax (``max_vals [M] fp32, max_ids [M] int32``)."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        _cell("TEP8 draft M=1, N=31040, K=2560, PDL on", 1, 31040, 2560),
        _cell("TEP8 draft M=2, N=31040, K=2560, PDL on", 2, 31040, 2560),
        _cell("TEP8 draft M=3, N=31040, K=2560, PDL on", 3, 31040, 2560),
        _cell("TEP8 verify/draft M=4, N=31040, K=2560, PDL on", 4, 31040, 2560),
        _cell("TEP4 draft M=1, N=62080, K=2560, PDL on", 1, 62080, 2560),
        _cell("TEP4 draft M=2, N=62080, K=2560, PDL on", 2, 62080, 2560),
        _cell("TEP4 verify/draft M=4, N=62080, K=2560, PDL on", 4, 62080, 2560),
        _cell("General N % 128 == 0 small shard M=2, N=1024, K=2560", 2, 1024, 2560),
    )

    note = """
    Fused BF16 LM-head GEMV + local shard argmax with PDL (SM103 CuTe DSL).
    Returns ``(max_vals [M] fp32, max_ids [M] int32)`` with exact lowest-index tie-breaking
    and ``-0.0 == +0.0``, directly compatible with ``TPKeyExchange.argmax_tokens``.
    Also exposes ``bf16_lm_head_argmax_exchange_pdl`` for single-launch fused TPKeyExchange.
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        round_logits: bool = True,
        pdl: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return bf16_lm_head_argmax_pdl(x, weight, round_logits=round_logits, pdl=pdl)

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        round_logits: bool = True,
        pdl: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with true_fp32_matmul():
            logits = x.float() @ weight.float().t()
        if round_logits:
            logits = logits.to(torch.bfloat16).float()
        logits = torch.where(logits == 0.0, torch.zeros_like(logits), logits)
        vals, ids = logits.max(dim=-1)
        return vals, ids.to(torch.int32)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        round_logits: bool = True,
        pdl: bool = True,
    ) -> None:
        assert x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16
        assert x.dim() == 2 and weight.dim() == 2
        assert 1 <= x.shape[0] <= MAX_ROWS
        assert weight.shape[1] == x.shape[1] and x.shape[1] % 128 == 0
        assert weight.is_contiguous() and weight.data_ptr() % 32 == 0 and weight.shape[0] >= 1


bf16_lm_head_argmax_pdl_op = Bf16LmHeadArgmaxPdl()


__all__ = [
    "Bf16LmHeadArgmaxPdl",
    "MAX_ROWS",
    "MAX_SCRATCH_CTAS",
    "bf16_lm_head_argmax_exchange_pdl",
    "bf16_lm_head_argmax_pdl",
    "bf16_lm_head_argmax_pdl_op",
    "make_scratch",
]
