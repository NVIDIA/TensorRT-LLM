# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""High-bandwidth 1..8-row BF16 LM-head GEMV + fused argmax / Philox Gumbel-Max with PDL (SM103).

Tier 5 (CuTe DSL written for GB300 / SM103). Computes the fused BF16 vocabulary-shard
projection and per-row local/global greedy argmax or temperature-sampled Philox4x32-10
Gumbel-Max for ``M in 1..8``, ``K % 128 == 0`` (primary targets ``K = 2560``,
``N in {31040, 62080}`` and general ``N >= 1``) without materializing the ``[M, N]`` logits:

* **Zero-sync independent-warp register-direct Tensor Core ``m16n8k16``**:
  each warp independently computes full ``K`` over its statically balanced contiguous slice
  of 16-row vocabulary tiles (``W = 8`` warps/CTA, zero intra-loop ``__syncthreads()``,
  zero dynamic atomic work-stealing counter, zero register spills at ``maxrregcount=64``).
  The grid is sized to the smallest SM-multiple ``k * SMs`` (``k in 1..4``) with
  ``k * SMs * W >= ceil(N / 16)`` (``304 CTAs`` for TEP8 ``N=31040``; ``608 CTAs`` for TEP4
  ``N=62080``), giving <= 1 tile per active warp and < 8% SM-to-SM skew.
* **256-bit streaming weight loads + bank-conflict-free SMEM activations**:
  each warp streams ``W`` directly into registers via double-buffered
  ``ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32`` (32 B / 16 BF16 per thread, 100%
  coalesced 128 B cache lines), while ``X`` (``[M, K]``, 5-40 KB) is cooperatively loaded
  via 256-bit ``ld.global.ca.v8.b32`` into ``+16 B`` row-padded shared memory strictly after
  ``griddepcontrol.wait`` (eliminating LSU contention with ``W`` and SMEM bank conflicts).
* **Wave-0 L2-safe PDL prefetch**: only CTAs ``bidx < min(G, SMs)`` issue
  ``cp.async.bulk.prefetch.L2.global`` (<= 97 MB < 128 MB GB300 L2) before
  ``griddepcontrol.wait``, preventing L2 self-eviction and predecessor starvation on E2E
  PDL chains. Dependent kernels never start early so persistent scratch, device RNG seed
  advancement, and ``TPKeyExchange`` epoch channels remain strictly race-free.
* **``O(M)`` L2 ``red.max.u64`` + parallel multi-rank ``TPKeyExchange``**:
  every CTA folds its ``M`` keys into ``parts[0..M-1]`` via ``red.relaxed.gpu.global.max.u64``
  and arrives on ``ctrl[0]`` via ``atom.acq_rel.gpu.global.add.u32`` (eliminating the
  1,824-entry uncached last-CTA scan). The last CTA atomically extracts and zeroes
  ``parts[0..M-1]`` and runs the ``TPKeyExchange`` LL-protocol exchange in parallel across
  ``M * nranks`` threads (same protocol as ``trtllm::lm_head_argmax`` /
  ``ll_exchange.TPKeyExchange.channel_protocol_args``).
* **Pure-CuTeDSL ``T=1.0`` Philox4x32-10 Gumbel-Max verify (``bf16_lm_head_gumbel_exchange_pdl``)**:
  computes shard-invariant Philox4x32-10 uniform draws indexed by global vocab ID
  ``(vocab_offset + local_row, 0, 0, 0)`` and a strictly finite FP32 Gumbel transform
  ``-ln(-ln((k + 0.5) / 2^23))`` (max error < 2e-6 across all 2^23 grid points), with
  per-row greedy fallback when ``temperature[m] < greedy_threshold`` and optional
  CUDA-graph-safe device ``seed += 1`` advancement in the last CTA.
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

#: Largest row count one launch serves (m16n8k16 n=8 tile; serves M in 1..8).
MAX_ROWS = 8
_EXCH_OFF = MAX_ROWS
_WARP_RED_OFF = MAX_ROWS + MAX_ROWS * 16
#: Preserved scratch capacity constant for backward compatibility with ``make_scratch`` callers.
MAX_SCRATCH_CTAS = 4096
#: Warps per CTA for the zero-sync independent-warp SMEM-X MMA kernel.
_WARPS_PER_CTA = 8


@functools.lru_cache(maxsize=None)
def _is_sm103(dev_idx: int) -> bool:
    return torch.cuda.get_device_capability(dev_idx) == (10, 3)


# =============================================================================
# Inline PTX primitives
# =============================================================================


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
def _st_shared_v4_b32(
    addr: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [
            _i32(addr, loc, ip),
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
def _ld_shared_v4_b32(addr: Int32, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(4),
        [_i32(addr, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 4, loc, ip)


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
            "{\n\t.reg .b32 lo, hi, tmp_lo, tmp_hi;\n\t.reg .u64 v, y;\n\t"
            "mov.b64 v, $1;\n\t"
            "mov.b64 {lo, hi}, v;\n\t"
            "shfl.sync.bfly.b32 tmp_lo, lo, 16, 0x1f, 0xffffffff;\n\t"
            "shfl.sync.bfly.b32 tmp_hi, hi, 16, 0x1f, 0xffffffff;\n\t"
            "mov.b64 y, {tmp_lo, tmp_hi}; max.u64 v, v, y;\n\t"
            "mov.b64 {lo, hi}, v;\n\t"
            "shfl.sync.bfly.b32 tmp_lo, lo, 8, 0x1f, 0xffffffff;\n\t"
            "shfl.sync.bfly.b32 tmp_hi, hi, 8, 0x1f, 0xffffffff;\n\t"
            "mov.b64 y, {tmp_lo, tmp_hi}; max.u64 v, v, y;\n\t"
            "mov.b64 {lo, hi}, v;\n\t"
            "shfl.sync.bfly.b32 tmp_lo, lo, 4, 0x1f, 0xffffffff;\n\t"
            "shfl.sync.bfly.b32 tmp_hi, hi, 4, 0x1f, 0xffffffff;\n\t"
            "mov.b64 y, {tmp_lo, tmp_hi}; max.u64 v, v, y;\n\t"
            "mov.b64 $0, v;\n\t}",
            "=l,l",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _argmax_key_u64(val: Float32, idx: Int32, round_bf16: int, *, loc=None, ip=None) -> Int64:
    """Unsigned 64-bit argmax key identical to ``lmHeadArgmax.cu:encodeKey``:
    highest value wins, ties go to lowest ``idx``, ``-0.0 == +0.0``, 0 is below every key."""
    rnd = "cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 vf, h;\n\t" if round_bf16 else "mov.f32 vf, $1;\n\t"
    return Int64(
        _asm(
            T.i64(),
            [_f32(val, loc, ip), _i32(idx, loc, ip)],
            "{\n\t.reg .b16 h;\n\t.reg .f32 vf;\n\t.reg .b32 u, sgn, inv, hi, lo;\n\t"
            ".reg .pred pneg, pnz;\n\t" + rnd + "mov.b32 u, vf;\n\t"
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
    """Shift a local argmax key by ``vocab_offset`` (``lo -= vocab_offset``) outside the hot loop."""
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
def _st_shared_f32(addr: Int32, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _f32(val, loc, ip)],
        "st.shared.f32 [$0], $1;",
        "r,f,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i32(addr, loc, ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r,~{memory}",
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
def _ld_global_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l,~{memory}",
            True,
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
def _red_max_relaxed_u64(addr: Int64, val: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i64(val, loc, ip)],
        "red.relaxed.gpu.global.max.u64 [$0], $1;",
        "l,l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_exch_acq_rel_u64(addr: Int64, val: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [_i64(addr, loc, ip), _i64(val, loc, ip)],
            "atom.acq_rel.gpu.global.exch.b64 $0, [$1], $2;",
            "=l,l,l,~{memory}",
            loc=loc,
            ip=ip,
        )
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
def _round_bf16_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(val, loc, ip)],
            "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tcvt.f32.bf16 $0, h;\n\t}",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _split_i64(val: Int64, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(2),
        [_i64(val, loc, ip)],
        "mov.b64 {$0, $1}, $2;",
        "=r,=r,l",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 2, loc, ip)


@dsl_user_op
def _philox4x32_10(
    c0: Int32, c1: Int32, c2: Int32, c3: Int32, k0: Int32, k1: Int32, *, loc=None, ip=None
):
    """Exact 10-round Philox4x32-10 bijection returning four independent uint32 words."""
    lines = [
        "{\n\t.reg .u32 c0, c1, c2, c3, k0, k1, hi0, lo0, hi1, lo1, nc0, nc2;\n\t"
        "mov.b32 c0, $4; mov.b32 c1, $5; mov.b32 c2, $6; mov.b32 c3, $7;\n\t"
        "mov.b32 k0, $8; mov.b32 k1, $9;\n\t"
    ]
    for r in range(10):
        lines.append(
            "mul.hi.u32 hi0, c0, 0xD2511F53;\n\t"
            "mul.lo.u32 lo0, c0, 0xD2511F53;\n\t"
            "mul.hi.u32 hi1, c2, 0xCD9E8D57;\n\t"
            "mul.lo.u32 lo1, c2, 0xCD9E8D57;\n\t"
            "xor.b32 nc0, hi1, c1; xor.b32 nc0, nc0, k0;\n\t"
            "xor.b32 nc2, hi0, c3; xor.b32 nc2, nc2, k1;\n\t"
            "mov.b32 c0, nc0; mov.b32 c1, lo1; mov.b32 c2, nc2; mov.b32 c3, lo0;\n\t"
        )
        if r < 9:
            lines.append("add.u32 k0, k0, 0x9E3779B9;\n\tadd.u32 k1, k1, 0xBB67AE85;\n\t")
    lines.append("mov.b32 $0, c0; mov.b32 $1, c1; mov.b32 $2, c2; mov.b32 $3, c3;\n\t}")
    out = _asm(
        _struct_i32(4),
        [_i32(v, loc, ip) for v in (c0, c1, c2, c3, k0, k1)],
        "".join(lines),
        "=r,=r,=r,=r,r,r,r,r,r,r",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 4, loc, ip)


@dsl_user_op
def _gumbel_from_u32(r: Int32, *, loc=None, ip=None) -> Float32:
    """Strictly-finite FP32 standard Gumbel ``-ln(-ln((k + 0.5) / 2^23))`` (max err < 2e-6)."""
    return Float32(
        _asm(
            T.f32(),
            [_i32(r, loc, ip)],
            "{\n\t.reg .u32 k;\n\t"
            ".reg .f32 fk, u, x, p, neg_ln_u, lg, d, g_poly, g_lg;\n\t"
            ".reg .pred p_hi, p_mid;\n\t"
            "shr.u32 k, $1, 9;\n\t"
            "cvt.rn.f32.u32 fk, k;\n\t"
            "fma.rn.f32 u, fk, 0f34000000, 0f33800000;\n\t"
            "setp.gt.f32 p_hi, u, 0f3f400000;\n\t"
            "sub.f32 x, 0f3f800000, u;\n\t"
            "fma.rn.f32 p, x, 0f3e000000, 0f3e124925;\n\t"
            "fma.rn.f32 p, x, p, 0f3e2aaaab;\n\t"
            "fma.rn.f32 p, x, p, 0f3e4ccccd;\n\t"
            "fma.rn.f32 p, x, p, 0f3e800000;\n\t"
            "fma.rn.f32 p, x, p, 0f3eaaaaab;\n\t"
            "fma.rn.f32 p, x, p, 0f3f000000;\n\t"
            "fma.rn.f32 p, x, p, 0f3f800000;\n\t"
            "mul.f32 p, x, p;\n\t"
            "lg2.approx.f32 lg, u;\n\t"
            "mul.f32 neg_ln_u, lg, 0fbf317218;\n\t"
            "selp.f32 neg_ln_u, p, neg_ln_u, p_hi;\n\t"
            "sub.f32 d, neg_ln_u, 0f3f800000;\n\t"
            "abs.f32 x, d;\n\t"
            "setp.lt.f32 p_mid, x, 0f3e800000;\n\t"
            "fma.rn.f32 p, d, 0fbe000000, 0f3e124925;\n\t"
            "fma.rn.f32 p, d, p, 0fbe2aaaab;\n\t"
            "fma.rn.f32 p, d, p, 0f3e4ccccd;\n\t"
            "fma.rn.f32 p, d, p, 0fbe800000;\n\t"
            "fma.rn.f32 p, d, p, 0f3eaaaaab;\n\t"
            "fma.rn.f32 p, d, p, 0fbf000000;\n\t"
            "fma.rn.f32 p, d, p, 0f3f800000;\n\t"
            "mul.f32 g_poly, d, p;\n\t"
            "neg.f32 g_poly, g_poly;\n\t"
            "lg2.approx.f32 lg, neg_ln_u;\n\t"
            "mul.f32 g_lg, lg, 0fbf317218;\n\t"
            "selp.f32 $0, g_poly, g_lg, p_mid;\n\t}",
            "=f,r",
            False,
            loc=loc,
            ip=ip,
        )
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


# =============================================================================
# Core zero-sync independent-warp SMEM-X MMA kernels (Greedy + Philox Gumbel)
# =============================================================================


class _Bf16LmHeadArgmaxKernel:
    """Zero-sync independent-warp SMEM-X BF16 LM-head GEMV + argmax / Gumbel-Max kernel
    with wave-0 L2 prefetch, ``O(M)`` L2 ``red.max.u64``, and zero register spills at 64 regs."""

    def __init__(
        self,
        *,
        m: int,
        k: int,
        warps: int,
        grid: int,
        pf_cap: int,
        round_bf16: bool = True,
        pdl: bool = True,
        gumbel: bool = False,
        advance_seed: bool = False,
    ) -> None:
        assert 1 <= m <= MAX_ROWS
        assert k % 64 == 0 and warps >= 1 and grid >= 1
        self.m = m
        self.k = k
        self.warps = warps
        self.threads = warps * 32
        self.grid = grid
        self.pf_cap = min(grid, max(0, pf_cap))
        self.chunks = k // 64
        self.smem_row_bytes = (
            k * 2 + 16
        )  # +16 B stride eliminates M=2 and halves M=4 bank conflicts
        self.round_bf16 = 1 if round_bf16 else 0
        self.pdl = pdl
        self.gumbel = gumbel
        self.advance_seed = bool(advance_seed and gumbel)

    def smem_bytes(self) -> int:
        in_bytes = -(-(self.m * self.smem_row_bytes) // 128) * 128
        red_bytes = (self.warps * self.m + _WARP_RED_OFF + 4) * 8 + 128
        return in_bytes + -(-red_bytes // 128) * 128 + 128

    @cute.jit
    def _gemv_and_cta_reduce(
        self,
        x_ptr: Int64,
        w_ptr: Int64,
        n_rows: Int32,
        vocab_offset: Int32,
        parts_ptr: Int64,
        ctrl_ptr: Int64,
        temp_ptr: Int64,
        seed_ptr: Int64,
        greedy_thresh: Float32,
        sin_base: Int32,
        sred_base: Int32,
        sflag_base: Int32,
        sinvt_base: Int32,
        tidx,
        bidx,
        warp,
        lane,
    ) -> Int32:
        r = lane // 4
        q = lane % 4

        M: cutlass.Constexpr = self.m
        K: cutlass.Constexpr = self.k
        CH: cutlass.Constexpr = self.chunks
        W: cutlass.Constexpr = self.warps
        G: cutlass.Constexpr = self.grid
        THREADS: cutlass.Constexpr = self.threads
        ROW_BYTES: cutlass.Constexpr = K * 2
        SROW_BYTES: cutlass.Constexpr = self.smem_row_bytes
        TOT_W: cutlass.Constexpr = G * W
        ROW_VEC8: cutlass.Constexpr = K // 16

        n_tiles = (n_rows + Int32(15)) // Int32(16)
        gw = bidx * Int32(W) + warp
        tile0 = Int32((Int64(n_tiles) * Int64(gw)) // Int64(TOT_W))
        tile1 = Int32((Int64(n_tiles) * Int64(gw + Int32(1))) // Int64(TOT_W))

        # PDL pre-wait: wave-0 capped static weight L2 prefetch (<= 97 MB < 128 MB L2).
        if const_expr(self.pdl):
            if const_expr(self.pf_cap > 0):
                if lane == 0 and tile0 < tile1 and bidx < Int32(self.pf_cap):
                    pf_rows = cutlass.min(Int32(16), n_rows - tile0 * Int32(16))
                    if pf_rows > Int32(0):
                        _bulk_prefetch_l2(
                            w_ptr + Int64(tile0 * Int32(16)) * Int64(ROW_BYTES),
                            pf_rows * Int32(ROW_BYTES),
                        )
            _gdc_wait()

        # Cooperative 256-bit X load into +16 B padded SMEM strictly AFTER _gdc_wait().
        for m_i in cutlass.range_constexpr(M):
            for idx in cutlass.range(tidx, ROW_VEC8, THREADS):
                v0, v1, v2, v3, v4, v5, v6, v7 = _ld_v8_ca(
                    x_ptr + Int64(m_i * ROW_BYTES + idx * 32)
                )
                dst_s = sin_base + Int32(m_i * SROW_BYTES + idx * 32)
                _st_shared_v4_b32(dst_s, v0, v1, v2, v3)
                _st_shared_v4_b32(dst_s + Int32(16), v4, v5, v6, v7)

        if const_expr(self.gumbel):
            if tidx == 0:
                sd = Int64(0)
                if seed_ptr != Int64(0):
                    sd = _ld_global_u64(seed_ptr)
                _st_shared_u64(sred_base + Int32((W * M + _WARP_RED_OFF) * 8), sd)
            if tidx < M:
                it = Float32(1.0)
                if temp_ptr != Int64(0):
                    tv = _ld_global_f32(temp_ptr + Int64(tidx * 4))
                    if tv >= greedy_thresh:
                        it = Float32(1.0) / tv
                    else:
                        it = Float32(0.0)
                _st_shared_f32(sinvt_base + Int32(tidx * 4), it)
        cute.arch.sync_threads()

        seed_lo = Int32(0)
        seed_hi = Int32(0)
        invt_e = Float32(0.0)
        invt_o = Float32(0.0)
        if const_expr(self.gumbel):
            sd = _ld_shared_u64(sred_base + Int32((W * M + _WARP_RED_OFF) * 8))
            seed_lo, seed_hi = _split_i64(sd)
            if (2 * q) < M:
                invt_e = _ld_shared_f32(sinvt_base + Int32((2 * q) * 4))
            if (2 * q + 1) < M:
                invt_o = _ld_shared_f32(sinvt_base + Int32((2 * q + 1) * 4))

        m_clamp = cutlass.min(r, Int32(M - 1))
        x_lane_s = sin_base + Int32(m_clamp * Int32(SROW_BYTES) + q * Int32(32))

        best_e = Int64(0)
        best_o = Int64(0)
        t_cur = tile0
        while t_cur < tile1:
            row0 = t_cur * Int32(16)
            row_lo = cutlass.min(row0 + r, n_rows - Int32(1))
            row_hi = cutlass.min(row0 + r + Int32(8), n_rows - Int32(1))
            p_lo = w_ptr + Int64(row_lo) * Int64(ROW_BYTES) + Int64(q * 32)
            p_hi = w_ptr + Int64(row_hi) * Int64(ROW_BYTES) + Int64(q * 32)

            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = _ld_v8_evict(p_lo)
            wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = _ld_v8_evict(p_hi)
            for ci in cutlass.range_constexpr(CH):
                if const_expr(ci + 1 < CH):
                    off_n: cutlass.Constexpr = (ci + 1) * 128
                    nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7 = _ld_v8_evict(p_lo + Int64(off_n))
                    nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7 = _ld_v8_evict(p_hi + Int64(off_n))
                x0, x1, x2, x3 = _ld_shared_v4_b32(x_lane_s + Int32(ci * 128))
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl0, wh0, wl1, wh1, x0, x1, c0, c1, c2, c3)
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl2, wh2, wl3, wh3, x2, x3, c0, c1, c2, c3)
                x4, x5, x6, x7 = _ld_shared_v4_b32(x_lane_s + Int32(ci * 128 + 16))
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl4, wh4, wl5, wh5, x4, x5, c0, c1, c2, c3)
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl6, wh6, wl7, wh7, x6, x7, c0, c1, c2, c3)
                if const_expr(ci + 1 < CH):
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

            if const_expr(self.gumbel):
                if (2 * q) < M:
                    if (row0 + r) < n_rows:
                        g_lo = vocab_offset + row0 + r
                        if const_expr(self.round_bf16 != 0):
                            c0 = _round_bf16_f32(c0)
                            c1 = _round_bf16_f32(c1)
                        p0, p1, p2, p3 = _philox4x32_10(
                            g_lo, q >> Int32(1), Int32(0), Int32(0), seed_lo, seed_hi
                        )
                        u_even = p0
                        u_odd = p1
                        if (q & Int32(1)) != Int32(0):
                            u_even = p2
                            u_odd = p3
                        sc0 = c0
                        if invt_e > Float32(0.0):
                            sc0 = c0 * invt_e + _gumbel_from_u32(u_even)
                        best_e = _max_u64(best_e, _argmax_key_u64(sc0, g_lo, 0))
                        if (2 * q + 1) < M:
                            sc1 = c1
                            if invt_o > Float32(0.0):
                                sc1 = c1 * invt_o + _gumbel_from_u32(u_odd)
                            best_o = _max_u64(best_o, _argmax_key_u64(sc1, g_lo, 0))
                    if (row0 + r + Int32(8)) < n_rows:
                        g_hi = vocab_offset + row0 + r + Int32(8)
                        if const_expr(self.round_bf16 != 0):
                            c2 = _round_bf16_f32(c2)
                            c3 = _round_bf16_f32(c3)
                        p0, p1, p2, p3 = _philox4x32_10(
                            g_hi, q >> Int32(1), Int32(0), Int32(0), seed_lo, seed_hi
                        )
                        u_even = p0
                        u_odd = p1
                        if (q & Int32(1)) != Int32(0):
                            u_even = p2
                            u_odd = p3
                        sc2 = c2
                        if invt_e > Float32(0.0):
                            sc2 = c2 * invt_e + _gumbel_from_u32(u_even)
                        best_e = _max_u64(best_e, _argmax_key_u64(sc2, g_hi, 0))
                        if (2 * q + 1) < M:
                            sc3 = c3
                            if invt_o > Float32(0.0):
                                sc3 = c3 * invt_o + _gumbel_from_u32(u_odd)
                            best_o = _max_u64(best_o, _argmax_key_u64(sc3, g_hi, 0))
            else:
                if (2 * q) < M:
                    if (row0 + r) < n_rows:
                        best_e = _max_u64(best_e, _argmax_key_u64(c0, row0 + r, self.round_bf16))
                    if (row0 + r + Int32(8)) < n_rows:
                        best_e = _max_u64(
                            best_e, _argmax_key_u64(c2, row0 + r + Int32(8), self.round_bf16)
                        )
                if (2 * q + 1) < M:
                    if (row0 + r) < n_rows:
                        best_o = _max_u64(best_o, _argmax_key_u64(c1, row0 + r, self.round_bf16))
                    if (row0 + r + Int32(8)) < n_rows:
                        best_o = _max_u64(
                            best_o, _argmax_key_u64(c3, row0 + r + Int32(8), self.round_bf16)
                        )

            t_cur = t_cur + Int32(1)

        # Per-warp shuffle reduction -> CTA SMEM reduction -> O(M) L2 red.max.u64 arrival.
        best_e = _warp_max_u64_stride4(best_e)
        best_o = _warp_max_u64_stride4(best_o)
        if r == 0:
            if (2 * q) < M:
                _st_shared_u64(
                    sred_base + Int32((Int32(_WARP_RED_OFF) + warp * M + 2 * q) * 8), best_e
                )
            if (2 * q + 1) < M:
                _st_shared_u64(
                    sred_base + Int32((Int32(_WARP_RED_OFF) + warp * M + 2 * q + 1) * 8), best_o
                )
        cute.arch.sync_threads()

        if tidx < M:
            cta_b = _ld_shared_u64(sred_base + Int32((Int32(_WARP_RED_OFF) + tidx) * 8))
            for w_i in cutlass.range_constexpr(W - 1):
                cta_b = _max_u64(
                    cta_b,
                    _ld_shared_u64(
                        sred_base + Int32((Int32(_WARP_RED_OFF) + (w_i + 1) * M + tidx) * 8)
                    ),
                )
            _st_shared_u64(sred_base + Int32(tidx * 8), cta_b)
        cute.arch.sync_threads()

        if tidx == 0:
            for m_i in cutlass.range_constexpr(M):
                kv = _ld_shared_u64(sred_base + Int32(m_i * 8))
                if kv != Int64(0):
                    _red_max_relaxed_u64(parts_ptr + Int64(m_i * 8), kv)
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
        self.kernel(x_ptr, w_ptr, n_rows, parts_ptr, ctrl_ptr, out_val_ptr, out_id_ptr).launch(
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
        SROW_BYTES: cutlass.Constexpr = self.smem_row_bytes

        smem = _SmemAllocator()
        s_in = smem.allocate_tensor(
            Int32, cute.make_layout(((M * SROW_BYTES) // 4,)), byte_alignment=128
        )
        sin_base = _smem_addr(s_in.iterator)
        s_red = smem.allocate_tensor(
            Int64, cute.make_layout((W * M + _WARP_RED_OFF + 4,)), byte_alignment=16
        )
        sred_base = _smem_addr(s_red.iterator)
        s_flag = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        sflag_base = _smem_addr(s_flag.iterator)
        s_invt = smem.allocate_tensor(Float32, cute.make_layout((MAX_ROWS,)), byte_alignment=16)
        sinvt_base = _smem_addr(s_invt.iterator)

        is_last = self._gemv_and_cta_reduce(
            x_ptr,
            w_ptr,
            n_rows,
            Int32(0),
            parts_ptr,
            ctrl_ptr,
            Int64(0),
            Int64(0),
            Float32(0.0),
            sin_base,
            sred_base,
            sflag_base,
            sinvt_base,
            tidx,
            bidx,
            warp,
            lane,
        )
        if is_last != Int32(0):
            if tidx == 0:
                _st_global_u32(ctrl_ptr, Int32(0))
                for m_i in cutlass.range_constexpr(M):
                    fkey = _atomic_exch_acq_rel_u64(parts_ptr + Int64(m_i * 8), Int64(0))
                    _st_shared_u64(sred_base + Int32(m_i * 8), fkey)
            cute.arch.sync_threads()
            if tidx < M:
                fkey = _ld_shared_u64(sred_base + Int32(tidx * 8))
                fval, fid = _decode_key_val_idx(fkey)
                _st_global_f32(out_val_ptr + Int64(tidx * 4), fval)
                _st_global_u32(out_id_ptr + Int64(tidx * 4), fid)


class _Bf16LmHeadArgmaxExchangeKernel(_Bf16LmHeadArgmaxKernel):
    """Single-launch fused GEMV + greedy argmax / Philox Gumbel-Max + parallel TPKeyExchange."""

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
        temp_ptr: Int64,
        seed_ptr: Int64,
        greedy_thresh: Float32,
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
            temp_ptr,
            seed_ptr,
            greedy_thresh,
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
        temp_ptr: Int64,
        seed_ptr: Int64,
        greedy_thresh: Float32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        M: cutlass.Constexpr = self.m
        W: cutlass.Constexpr = self.warps
        SROW_BYTES: cutlass.Constexpr = self.smem_row_bytes

        smem = _SmemAllocator()
        s_in = smem.allocate_tensor(
            Int32, cute.make_layout(((M * SROW_BYTES) // 4,)), byte_alignment=128
        )
        sin_base = _smem_addr(s_in.iterator)
        s_red = smem.allocate_tensor(
            Int64, cute.make_layout((W * M + _WARP_RED_OFF + 4,)), byte_alignment=16
        )
        sred_base = _smem_addr(s_red.iterator)
        s_flag = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        sflag_base = _smem_addr(s_flag.iterator)
        s_invt = smem.allocate_tensor(Float32, cute.make_layout((MAX_ROWS,)), byte_alignment=16)
        sinvt_base = _smem_addr(s_invt.iterator)

        is_last = self._gemv_and_cta_reduce(
            x_ptr,
            w_ptr,
            n_rows,
            vocab_offset,
            parts_ptr,
            ctrl_ptr,
            temp_ptr,
            seed_ptr,
            greedy_thresh,
            sin_base,
            sred_base,
            sflag_base,
            sinvt_base,
            tidx,
            bidx,
            warp,
            lane,
        )
        if is_last != Int32(0):
            if tidx == 0:
                _st_global_u32(ctrl_ptr, Int32(0))
                for m_i in cutlass.range_constexpr(M):
                    fkey = _atomic_exch_acq_rel_u64(parts_ptr + Int64(m_i * 8), Int64(0))
                    if const_expr(not self.gumbel):
                        fkey = _shift_key_index(fkey, vocab_offset)
                    _st_shared_u64(sred_base + Int32(m_i * 8), fkey)
                if const_expr(self.advance_seed):
                    if seed_ptr != Int64(0):
                        old_sd = _ld_global_u64(seed_ptr)
                        _st_global_u64(seed_ptr, old_sd + Int64(1))
            cute.arch.sync_threads()

            if nranks <= Int32(1):
                if tidx < M:
                    local_k = _ld_shared_u64(sred_base + Int32(tidx * 8))
                    _st_global_u32(out_id_ptr + Int64(tidx * 4), _key_to_token(local_k))
            else:
                epoch = _ld_volatile_u32(epoch_ptr)
                total_ep = Int32(M) * nranks
                slot_words = (epoch & Int32(1)) * nranks * exch_words
                # Parallel push across M * nranks threads (<= 64 threads <= 256 block threads).
                if tidx < total_ep:
                    row_i = tidx // nranks
                    peer_r = tidx % nranks
                    local_k = _ld_shared_u64(sred_base + Int32(row_i * 8))
                    pkt_lo, pkt_hi = _pack_exchange_packets(local_k, epoch)
                    sent_bytes = Int64(slot_words + rank * exch_words + Int32(2) * row_i) * Int64(8)
                    p_base = _ld_global_u64(peers_ptr + Int64(peer_r) * Int64(8))
                    _st_volatile_u64(p_base + sent_bytes, pkt_lo)
                    _st_volatile_u64(p_base + sent_bytes + Int64(8), pkt_hi)
                # Parallel poll across M * nranks threads.
                if tidx < total_ep:
                    row_i = tidx // nranks
                    peer_r = tidx % nranks
                    my_base = _ld_global_u64(peers_ptr + Int64(rank) * Int64(8))
                    recv_addr = my_base + Int64(
                        slot_words + peer_r * exch_words + Int32(2) * row_i
                    ) * Int64(8)
                    ready = Int32(0)
                    rkey = Int64(0)
                    while ready == Int32(0):
                        glo = _ld_volatile_u64(recv_addr)
                        ghi = _ld_volatile_u64(recv_addr + Int64(8))
                        ready, rkey = _unpack_exchange_check(glo, ghi, epoch)
                    _st_shared_u64(sred_base + Int32((Int32(_EXCH_OFF) + tidx) * 8), rkey)
                cute.arch.sync_threads()
                if tidx < M:
                    gk = Int64(0)
                    rr = Int32(0)
                    while rr < nranks:
                        gk = _max_u64(
                            gk,
                            _ld_shared_u64(
                                sred_base + Int32((Int32(_EXCH_OFF) + tidx * nranks + rr) * 8)
                            ),
                        )
                        rr = rr + Int32(1)
                    _st_global_u32(out_id_ptr + Int64(tidx * 4), _key_to_token(gk))
                if tidx == 0:
                    _st_global_u32(epoch_ptr, _next_epoch(epoch))


# =============================================================================
# Launch configuration & compilation caches
# =============================================================================


def _launch_config(m: int, n: int, k: int, sms: int) -> Tuple[int, int, int, int]:
    """Return ``(warps, grid_ctas, pf_cap, maxrregcount)`` tuned for SM103 (GB300, 152 SMs).

    Chooses the smallest SM-multiple ``k * sms`` (``k in 1..4``) with
    ``k * sms * warps >= ceil(n / 16)`` so every active warp runs <= 1 tile (zero 2x tail skew):
      - ``N = 31040`` (1,940 tiles): ``G = 304, W = 8, pf_cap = 152`` (24.5 us / 6.5-6.7 TB/s)
      - ``N = 62080`` (3,880 tiles): ``G = 608, W = 8, pf_cap = 152`` (48.7 us / 6.5 TB/s)
    Wave-0 prefetch cap ``pf_cap = min(G, sms)`` bounds pre-wait L2 prefetch to <= 97 MB (< 128 MB).
    """
    warps = _WARPS_PER_CTA
    n_tiles = max(1, (n + 15) // 16)
    min_ctas = max(1, (n_tiles + warps - 1) // warps)
    if min_ctas <= sms:
        grid_ctas = min_ctas
    else:
        waves = min(4, (min_ctas + sms - 1) // sms)
        grid_ctas = min(MAX_SCRATCH_CTAS, sms * waves)
    pf_cap = min(grid_ctas, sms)
    return warps, grid_ctas, pf_cap, 64


@functools.lru_cache(maxsize=None)
def _device_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _default_scratch(device_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Allocate a fresh scratch pair ``(parts, ctrl)`` on ``device_index`` when caller omits
    ``scratch=``. Production callers should pass a pre-allocated ``make_scratch(device)`` pair."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "bf16_lm_head_argmax_pdl: pass a pre-allocated scratch=make_scratch(device) during CUDA graph capture"
        )
    return make_scratch(torch.device("cuda", device_index))


def make_scratch(device: torch.device | int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Allocate a dedicated scratch pair ``(parts, ctrl)`` for a head instance."""
    parts = torch.zeros(MAX_SCRATCH_CTAS * MAX_ROWS, dtype=torch.int64, device=device)
    ctrl = torch.zeros(64, dtype=torch.int32, device=device)
    return parts, ctrl


@functools.lru_cache(maxsize=None)
def _compiled_local(
    dev_idx: int,
    m: int,
    k: int,
    warps: int,
    grid: int,
    pf_cap: int,
    round_bf16: bool,
    pdl: bool,
    maxr: int,
):
    kern = _Bf16LmHeadArgmaxKernel(
        m=m,
        k=k,
        warps=warps,
        grid=grid,
        pf_cap=pf_cap,
        round_bf16=round_bf16,
        pdl=pdl,
        gumbel=False,
    )
    with torch.cuda.device(dev_idx):
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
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
    dev_idx: int,
    m: int,
    k: int,
    warps: int,
    grid: int,
    pf_cap: int,
    round_bf16: bool,
    pdl: bool,
    gumbel: bool,
    advance_seed: bool,
    maxr: int,
):
    kern = _Bf16LmHeadArgmaxExchangeKernel(
        m=m,
        k=k,
        warps=warps,
        grid=grid,
        pf_cap=pf_cap,
        round_bf16=round_bf16,
        pdl=pdl,
        gumbel=gumbel,
        advance_seed=advance_seed,
    )
    with torch.cuda.device(dev_idx):
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
        z64 = Int64(0)
        z32 = Int32(0)
        zf = Float32(0.0)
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
            z64,
            z64,
            zf,
            stream,
            options=f"--ptxas-options -maxrregcount={maxr}",
        )


def _align_input(x: torch.Tensor) -> torch.Tensor:
    if (
        not x.is_contiguous()
        or x.data_ptr() % 32 != 0
        or (x.shape[0] > 1 and (x.stride(0) * x.element_size()) % 32 != 0)
    ):
        return x.clone(memory_format=torch.contiguous_format)
    return x


def _validate_scratch(
    scratch: Tuple[torch.Tensor, torch.Tensor], dev: torch.device, m: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    parts, ctrl = scratch
    assert (
        parts.is_cuda
        and ctrl.is_cuda
        and parts.device == dev
        and ctrl.device == dev
        and parts.dtype == torch.int64
        and ctrl.dtype == torch.int32
        and parts.is_contiguous()
        and ctrl.is_contiguous()
        and parts.numel() >= m
        and ctrl.numel() >= 1
    ), "invalid scratch pair"
    return parts, ctrl


# =============================================================================
# Public Python entry points
# =============================================================================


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
    assert x.is_cuda and weight.is_cuda and x.device == weight.device
    assert weight.shape == (n, k) and weight.dtype == torch.bfloat16 and weight.is_contiguous()
    assert x.dtype == torch.bfloat16 and k % 128 == 0 and n >= 1
    assert weight.data_ptr() % 32 == 0, "weight must be 32-byte aligned"

    x = _align_input(x)
    dev = x.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if not _is_sm103(dev_idx):
        raise RuntimeError(
            f"bf16_lm_head_argmax_pdl requires SM103, got {torch.cuda.get_device_capability(dev_idx)}"
        )
    sms = _device_sm_count(dev_idx)
    warps, grid_ctas, pf_cap, maxr = _launch_config(m, n, k, sms)
    use_pdl = bool(pdl and get_env_enable_pdl())

    parts, ctrl = (
        _default_scratch(dev_idx) if scratch is None else _validate_scratch(scratch, dev, m)
    )
    if out_vals is None:
        out_vals = torch.empty(m, dtype=torch.float32, device=dev)
    else:
        assert (
            out_vals.is_cuda
            and out_vals.device == dev
            and out_vals.dtype == torch.float32
            and out_vals.is_contiguous()
            and out_vals.numel() >= m
        )
    if out_ids is None:
        out_ids = torch.empty(m, dtype=torch.int32, device=dev)
    else:
        assert (
            out_ids.is_cuda
            and out_ids.device == dev
            and out_ids.dtype == torch.int32
            and out_ids.is_contiguous()
            and out_ids.numel() >= m
        )

    fn = _compiled_local(dev_idx, m, k, warps, grid_ctas, pf_cap, bool(round_logits), use_pdl, maxr)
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

    Drop-in replacement for ``torch.ops.trtllm.lm_head_argmax`` for ``1 <= M <= 8``,
    ``K % 128 == 0``, BF16 weights on SM103.
    """
    m, k = x.shape
    n = weight.shape[0]
    assert 1 <= m <= MAX_ROWS, f"M={m} outside 1..{MAX_ROWS}"
    assert x.is_cuda and weight.is_cuda and x.device == weight.device
    assert weight.shape == (n, k) and weight.dtype == torch.bfloat16 and weight.is_contiguous()
    assert x.dtype == torch.bfloat16 and k % 128 == 0 and n >= 1
    assert weight.data_ptr() % 32 == 0, "weight must be 32-byte aligned"
    dev = x.device
    if nranks > 1:
        assert exchange_epoch is not None and peers is not None
        assert (
            exchange_epoch.is_cuda
            and exchange_epoch.device == dev
            and exchange_epoch.dtype == torch.int32
            and exchange_epoch.numel() >= 1
        )
        assert (
            peers.is_cuda
            and peers.device == dev
            and peers.dtype == torch.int64
            and peers.is_contiguous()
            and peers.numel() >= nranks
        )
        assert exchange_words >= 2 * m and 0 <= rank < nranks and nranks <= 16

    x = _align_input(x)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if not _is_sm103(dev_idx):
        raise RuntimeError(
            f"bf16_lm_head_argmax_exchange_pdl requires SM103, got "
            f"{torch.cuda.get_device_capability(dev_idx)}"
        )
    sms = _device_sm_count(dev_idx)
    warps, grid_ctas, pf_cap, maxr = _launch_config(m, n, k, sms)
    use_pdl = bool(pdl and get_env_enable_pdl())

    parts, ctrl = (
        _default_scratch(dev_idx) if scratch is None else _validate_scratch(scratch, dev, m)
    )
    if out is None:
        out = torch.empty(m, dtype=torch.int32, device=dev)
    else:
        assert (
            out.is_cuda
            and out.device == dev
            and out.dtype == torch.int32
            and out.is_contiguous()
            and out.numel() >= m
        )

    fn = _compiled_exchange(
        dev_idx, m, k, warps, grid_ctas, pf_cap, bool(round_logits), use_pdl, False, False, maxr
    )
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
        Int64(0),
        Int64(0),
        Float32(0.0),
        stream,
    )
    return out


def bf16_lm_head_gumbel_exchange_pdl(
    x: torch.Tensor,
    weight: torch.Tensor,
    vocab_offset: int = 0,
    *,
    temperature: Optional[torch.Tensor] = None,
    seed: Optional[torch.Tensor] = None,
    greedy_threshold: float = 1e-4,
    advance_seed: bool = False,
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
    """Single-launch fused BF16 LM-head GEMV + Philox4x32-10 Gumbel-Max + ``TPKeyExchange``.

    Zero shard-logit HBM writes, zero C++ rebuild, shard-invariant across TP=1..16.
    Any row with ``temperature[m] < greedy_threshold`` falls back to exact greedy argmax.
    Pass ``advance_seed=True`` with a 1-element int64 device ``seed`` tensor (e.g.
    ``worker._gumbel_seed``) so consecutive CUDA-graph replays sample independent draws.
    """
    m, k = x.shape
    n = weight.shape[0]
    assert 1 <= m <= MAX_ROWS, f"M={m} outside 1..{MAX_ROWS}"
    assert x.is_cuda and weight.is_cuda and x.device == weight.device
    assert weight.shape == (n, k) and weight.dtype == torch.bfloat16 and weight.is_contiguous()
    assert x.dtype == torch.bfloat16 and k % 128 == 0 and n >= 1
    assert weight.data_ptr() % 32 == 0, "weight must be 32-byte aligned"
    dev = x.device
    if temperature is not None:
        assert (
            temperature.is_cuda
            and temperature.device == dev
            and temperature.dtype == torch.float32
            and temperature.dim() == 1
        )
        assert temperature.shape[0] >= m and temperature.is_contiguous()
    if seed is not None:
        assert (
            seed.is_cuda and seed.device == dev and seed.dtype == torch.int64 and seed.numel() >= 1
        )
    if advance_seed:
        assert seed is not None, "advance_seed=True requires a device int64 seed tensor"
    if nranks > 1:
        assert exchange_epoch is not None and peers is not None
        assert (
            exchange_epoch.is_cuda
            and exchange_epoch.device == dev
            and exchange_epoch.dtype == torch.int32
            and exchange_epoch.numel() >= 1
        )
        assert (
            peers.is_cuda
            and peers.device == dev
            and peers.dtype == torch.int64
            and peers.is_contiguous()
            and peers.numel() >= nranks
        )
        assert exchange_words >= 2 * m and 0 <= rank < nranks and nranks <= 16

    x = _align_input(x)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if not _is_sm103(dev_idx):
        raise RuntimeError(
            f"bf16_lm_head_gumbel_exchange_pdl requires SM103, got "
            f"{torch.cuda.get_device_capability(dev_idx)}"
        )
    sms = _device_sm_count(dev_idx)
    warps, grid_ctas, pf_cap, maxr = _launch_config(m, n, k, sms)
    use_pdl = bool(pdl and get_env_enable_pdl())

    parts, ctrl = (
        _default_scratch(dev_idx) if scratch is None else _validate_scratch(scratch, dev, m)
    )
    if out is None:
        out = torch.empty(m, dtype=torch.int32, device=dev)
    else:
        assert (
            out.is_cuda
            and out.device == dev
            and out.dtype == torch.int32
            and out.is_contiguous()
            and out.numel() >= m
        )

    fn = _compiled_exchange(
        dev_idx,
        m,
        k,
        warps,
        grid_ctas,
        pf_cap,
        bool(round_logits),
        use_pdl,
        True,
        bool(advance_seed),
        maxr,
    )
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
        Int64(temperature.data_ptr()) if temperature is not None else Int64(0),
        Int64(seed.data_ptr()) if seed is not None else Int64(0),
        Float32(float(greedy_threshold)),
        stream,
    )
    return out


# =============================================================================
# OpWrapper registrations
# =============================================================================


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
        _cell("TEP4 draft M=6, N=62080, K=2560, PDL on", 6, 62080, 2560),
        _cell("TEP4 draft M=8, N=62080, K=2560, PDL on", 8, 62080, 2560),
        _cell("General N % 128 == 0 small shard M=2, N=1024, K=2560", 2, 1024, 2560),
    )

    note = """
    Zero-sync independent-warp SMEM-X BF16 LM-head GEMV + local shard argmax with wave-0 L2
    prefetch PDL (SM103 CuTe DSL). Returns ``(max_vals [M] fp32, max_ids [M] int32)`` with exact
    lowest-index tie-breaking and ``-0.0 == +0.0``, directly compatible with
    ``TPKeyExchange.argmax_tokens``. Also exposes ``bf16_lm_head_argmax_exchange_pdl`` (greedy)
    and ``bf16_lm_head_gumbel_exchange_pdl`` (Philox4x32-10 Gumbel-Max verify) for single-launch
    multi-GPU token selection.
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
        assert x.dim() == 2 and weight.dim() == 2 and x.is_contiguous()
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
    "bf16_lm_head_gumbel_exchange_pdl",
    "make_scratch",
]
